// fnfl-ctx-surgery-test (PoC Stream E): non-destructive context surgery (fn/runtime/ctx_surgery.h) and the QSA
// tombstone mask (fn::qsa::select_args::tombstone_bits).
//   1. CPU, span_registry: pin protection, partial block-4 boundaries (adjacent and overlapping spans), restore,
//      reclaim marking, truncate and reset, the mask against a brute-force recomputation from the spans.
//   2. CPU, simulated coding-agent sessions at 128K, 196K and 262K cells with half the tool outputs evicted (the
//      oldest): tokens, blocks and the reclaimable VMM pages at several page sizes, and the registry's op timings.
//   3. CPU, head_locality_tracker on a synthetic 16-layer x 16-head model: streaming and retrieval heads with noisy
//      samples and class transitions; accuracy, flips with and without hysteresis, the projected KV savings.
//   4. GPU, fn::qsa::select at 64K and 196K cells (B = 1 .. 5) on synthetic summaries with high-scoring needle blocks,
//      half the context evicted: the null mask is deterministic and equal to the CPU top-512 of its keys; with the
//      mask no tombstoned block is ever selected, every live block's key is bitwise the null run's, and the body is
//      the CPU top-min(n_live, 512) of the live blocks; the live < 512 and n_vis <= 512 paths; select's latency with
//      and without the mask at 196K.
// Exit 0 when every check passes. Run on ROCm with HSA_ENABLE_SDMA=0 HSA_USERPTR_FOR_PAGED_MEM=0. Options:
// --cpu-only, --device N, --iters N. Built with FNFL_CTX_BASELINE (a check build against a QSA without the mask),
// only part 4's null-mask runs, printing the hashes the regular build prints for them.

// the standard headers first (GCC 16's <chrono> and the HIP headers' __noinline__, see cow_pool_test.cpp)
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "fn/kernels/qsa/qsa.h"
#include "fn/runtime/ctx_surgery.h"

#include <cuda_runtime.h>

namespace q = fn::qsa;
using fn::runtime::ctx_block_cells;
using fn::runtime::head_class;
using fn::runtime::head_locality_config;
using fn::runtime::head_locality_tracker;
using fn::runtime::span_registry;

namespace {

int n_pass = 0, n_fail = 0;
void expect(bool ok, const char * what) {
    if (ok) {
        ++n_pass;
    } else {
        ++n_fail;
        printf("fnfl-ctx-surgery-test: FAIL: %s\n", what);
    }
}

double now_us() {
    return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

// ---- 1. span_registry ----

// the mask recomputed from the spans alone (no counters): block b dead iff each of its cells is in an evicted span
// and in no live one, and the block is wholly inside the context
bool mask_matches_spans(const span_registry & r) {
    const int32_t len = r.length();
    std::vector<int32_t> live(size_t(len), 0), dead(size_t(len), 0);
    for (const auto & s : r.spans()) {
        for (int32_t c = s.start_tok; c < s.end_tok && c < len; ++c) {
            (s.evicted ? dead : live)[size_t(c)]++;
        }
    }
    const int32_t n_blocks = r.capacity() / ctx_block_cells;
    for (int32_t b = 0; b < n_blocks; ++b) {
        bool want = (b + 1) * ctx_block_cells <= len;
        for (int32_t c = b * ctx_block_cells; want && c < (b + 1) * ctx_block_cells; ++c) {
            want = dead[size_t(c)] > 0 && live[size_t(c)] == 0;
        }
        if (want != r.block_dead(b)) {
            return false;
        }
    }
    return true;
}

void registry_tests() {
    // pin protection
    {
        span_registry r(4096);
        const int32_t sys = r.register_span(0, 100, true, "system");
        const int32_t tool = r.register_span(100, 300, false, "tool");
        expect(sys == 0 && tool == 1 && r.length() == 300, "register: ids and length");
        expect(!r.evict_span(sys) && !r.span(sys)->evicted, "pin: a pinned span refuses eviction");
        expect(r.stats().tombstoned_blocks == 0, "pin: nothing tombstoned after the refusal");
        expect(r.pin_span(sys, false) && r.evict_span(sys) && r.span(sys)->evicted, "pin: unpinned, it evicts");
        expect(r.pin_span(tool, true) && !r.evict_span(tool), "pin: pinning a live span protects it");
        expect(!r.evict_span(99) && !r.pin_span(-1, true), "pin: unknown ids refused");
        expect(mask_matches_spans(r), "pin: mask equals the brute force");
    }
    // partial block-4 boundaries
    {
        span_registry r(4096);
        r.register_span(0, 5, false, "a");                // cells 0..4
        const int32_t s = r.register_span(5, 19, false); // cells 5..18: blocks 2, 3 whole; 1 and 4 partial
        r.register_span(19, 40, false, "c");
        expect(r.evict_span(s), "boundary: evict");
        expect(!r.block_dead(1) && r.block_dead(2) && r.block_dead(3) && !r.block_dead(4),
               "boundary: only the wholly enclosed blocks 2 and 3 are tombstoned");
        const auto st = r.stats();
        expect(st.evicted_tokens == 14 && st.tombstoned_blocks == 2 && st.boundary_tokens == 6,
               "boundary: 14 evicted cells, 2 blocks, 6 cells in live boundary blocks");
        expect(st.live_tokens == 40 - 8, "boundary: live tokens = context - tombstoned cells");
        expect(mask_matches_spans(r), "boundary: mask equals the brute force");
    }
    // adjacent evicted spans share a block: it dies with the second
    {
        span_registry r(4096);
        const int32_t a = r.register_span(0, 6);
        const int32_t b = r.register_span(6, 12);
        r.register_span(12, 20);
        r.evict_span(a);
        expect(r.block_dead(0) && !r.block_dead(1), "adjacent: the shared block lives while one side is live");
        r.evict_span(b);
        expect(r.block_dead(0) && r.block_dead(1) && r.block_dead(2) && !r.block_dead(3),
               "adjacent: the shared block dies with both sides");
        expect(r.restore_span(a) && !r.block_dead(0) && !r.block_dead(1) && r.block_dead(2),
               "adjacent: restoring one side revives the shared block");
        expect(mask_matches_spans(r), "adjacent: mask equals the brute force");
    }
    // a live span inside an evicted one keeps its blocks
    {
        span_registry r(4096);
        const int32_t big = r.register_span(0, 64, false, "tool log");
        r.register_span(10, 14, true, "quoted line"); // cells 10..13: blocks 2, 3 partially
        expect(r.evict_span(big), "overlap: evict the enclosing span");
        expect(r.block_dead(0) && r.block_dead(1) && !r.block_dead(2) && !r.block_dead(3) && r.block_dead(4),
               "overlap: the live span's blocks are not tombstoned");
        expect(!r.cell_dead(10) && !r.cell_dead(13) && r.cell_dead(9) && r.cell_dead(14), "overlap: cells");
        expect(mask_matches_spans(r), "overlap: mask equals the brute force");
    }
    // dirty range
    {
        span_registry r(65536);
        int32_t lo = 0, hi = 0;
        r.take_dirty(lo, hi);
        const int32_t s = r.register_span(4096, 8192);
        r.take_dirty(lo, hi);
        expect(lo == hi, "dirty: registering a live span changes no word");
        r.evict_span(s);
        r.take_dirty(lo, hi);
        expect(lo == 4096 / 4 / 32 && hi == 8192 / 4 / 32, "dirty: evict marks exactly its words");
        r.take_dirty(lo, hi);
        expect(lo == hi, "dirty: cleared after take");
    }
    // reclaim, restore refusal, truncate, reset
    {
        span_registry r(65536);
        r.register_span(0, 1000, true, "system");
        const int32_t t1 = r.register_span(1000, 9000, false, "tool");  // with t2: cells 1000 .. 9499 dead
        const int32_t t2 = r.register_span(9000, 9500, false, "tool2"); // completes page 8 (8192 .. 9215)
        r.register_span(9500, 20000, false, "rest");
        r.evict_span(t1);
        r.evict_span(t2);
        auto p = r.reclaimable_pages(1024);
        bool want = p.pages.size() == 8;
        for (size_t i = 0; want && i < p.pages.size(); ++i) {
            want = p.pages[i] == int32_t(i) + 1;
        }
        expect(want, "reclaim: pages 1 .. 8 of 1024 cells, exactly");
        expect(r.reclaimable_pages(1000).page_cells == 1000 && r.reclaimable_pages(1022).page_cells == 0,
               "reclaim: page_cells must be a multiple of 4");
        expect(r.mark_reclaimed(1024, {1, 2}), "reclaim: mark pages 1, 2");
        expect(!r.mark_reclaimed(1024, {9}) && !r.mark_reclaimed(2048, {1}), "reclaim: a live page or other size refused");
        expect(r.reclaimable_pages(1024).pages.size() == 6 && r.stats().reclaimed_pages == 2,
               "reclaim: reclaimed pages leave the plan");
        expect(!r.restore_span(t1) && r.span(t1)->evicted, "restore: refused once its KV page is reclaimed");
        expect(r.register_span(2000, 2100) == -1, "register: a live span over a reclaimed page is refused");
        expect(r.restore_span(t2) && !r.span(t2)->evicted && r.reclaimable_pages(1024).pages.size() == 5,
               "restore: allowed when no reclaimed page is involved (page 8 lives again)");
        expect(mask_matches_spans(r), "reclaim: mask equals the brute force");
        std::vector<int32_t> remap;
        r.truncate(1500, &remap);
        expect(r.length() == 1500 && remap.size() == 2 && remap[0] == 1 && remap[1] == 2,
               "truncate: reclaimed pages past the cut are returned for remap");
        expect(r.span(t1)->end_tok == 1500 && r.span(t2)->end_tok == r.span(t2)->start_tok,
               "truncate: spans cut and dropped");
        expect(!r.block_dead(1500 / 4) && r.block_dead(1496 / 4) && r.stats().tombstoned_blocks == (1500 - 1000) / 4,
               "truncate: only whole blocks below the cut stay tombstoned");
        expect(mask_matches_spans(r), "truncate: mask equals the brute force");
        r.truncate(1002); // inside block 250 (1000 .. 1003): it is not wholly inside, so live
        expect(r.stats().tombstoned_blocks == 0 && r.stats().evicted_tokens == 2, "truncate: a partial last block is live");
        r.reset();
        const auto st = r.stats();
        expect(r.length() == 0 && st.spans == 0 && st.tombstoned_blocks == 0 && r.spans().empty(), "reset: cleared");
        expect(r.register_span(0, 64) == 0 && r.evict_span(0) && r.stats().tombstoned_blocks == 16,
               "reset: usable again, ids from 0");
    }
    // straddling truncate over a reclaimed page keeps surviving blocks lost and marks partial tail
    {
        span_registry r(64);
        const int32_t s = r.register_span(0, 16, false, "tool");
        expect(s == 0 && r.evict_span(s) && r.mark_reclaimed(16, {0}), "reclaim-straddle: mark page 0");
        std::vector<int32_t> remap;
        r.truncate(8, &remap);
        expect(remap.size() == 1 && remap[0] == 0 && r.block_lost(0) && r.block_lost(1) && !r.block_lost(2) &&
                   !r.tail_lost(),
               "reclaim-straddle: truncate(8) keeps blocks 0..1 lost and clears block 2");
        expect(!r.restore_span(s) && r.register_span(0, 4) == -1 && r.register_span(8, 12) >= 0,
               "reclaim-straddle: restore and register over surviving lost blocks stay refused");
        r.truncate(6);
        expect(r.block_lost(1) && r.tail_lost(), "reclaim-straddle: unaligned cut into lost block sets tail_lost");
        r.truncate(0);
        expect(!r.block_lost(0) && !r.tail_lost() && r.register_span(0, 4) >= 0,
               "reclaim-straddle: truncate(0) clears lost state and allows reuse");
    }
    // randomized: many overlapping spans, evict / restore / truncate, against the brute force
    {
        std::mt19937_64 rng(7);
        span_registry r(16384);
        bool ok = true;
        for (int it = 0; it < 400 && ok; ++it) {
            const int op = int(rng() % 10);
            if (op < 4) {
                const int32_t s = int32_t(rng() % 16000);
                r.register_span(s, s + 1 + int32_t(rng() % 300), rng() % 8 == 0);
            } else if (op < 8 && !r.spans().empty()) {
                r.evict_span(int32_t(rng() % r.spans().size()));
            } else if (op < 9 && !r.spans().empty()) {
                r.restore_span(int32_t(rng() % r.spans().size()));
            } else if (r.length() > 0) {
                r.truncate(r.length() - int32_t(rng() % 500));
            }
            ok = mask_matches_spans(r);
        }
        expect(ok, "random: 400 mixed ops, the mask equals the brute force after each");
    }
}

// ---- 2. simulated coding-agent sessions ----

struct session {
    std::vector<int32_t> tools; // tool-output span ids, oldest first
    int32_t n_spans = 0;
};

// a system prompt (pinned), then turns of user (100 .. 600 tokens), assistant (80 .. 500) and a tool output
// (600 .. 12,000: file reads, test logs, grep output) until n cells; below 64K cells every length is scaled by n / 64K
session build_session(span_registry & r, int32_t n, uint64_t seed) {
    std::mt19937_64 rng(seed);
    session s;
    int32_t pos = 0;
    const double scale = std::min(1.0, double(n) / 65536.0);
    const auto add = [&](int32_t len, bool pin, const char * label) {
        len = std::max(3, int32_t(len * scale));
        len = std::min(len, n - pos);
        if (len <= 0) {
            return -1;
        }
        const int32_t id = r.register_span(pos, pos + len, pin, label);
        pos += len;
        ++s.n_spans;
        return id;
    };
    add(3000 + int32_t(rng() % 1500), true, "system");
    while (pos < n) {
        add(100 + int32_t(rng() % 500), false, "user");
        add(80 + int32_t(rng() % 420), false, "assistant");
        const int32_t t = add(600 + int32_t(rng() % 11400), false, "tool");
        if (t >= 0) {
            s.tools.push_back(t);
        }
    }
    return s;
}

void session_tests() {
    printf("\n== simulated coding-agent sessions: the oldest half of the tool outputs evicted ==\n");
    printf("%-8s %6s %6s %9s %9s %8s %8s %9s | reclaimable pages (of whole pages) by page_cells       | evict  plan16K\n",
           "cells", "spans", "tools", "evicted", "live", "blocks", "bound", "evict%");
    printf("%-8s %6s %6s %9s %9s %8s %8s %9s | %12s %12s %12s %12s | %6s %7s\n", "", "", "", "tokens", "tokens",
           "tomb", "tokens", "", "256", "1024", "4096", "16384", "us", "us");
    for (const int32_t n : {131072, 196608, 262144}) {
        span_registry r(n);
        session s = build_session(r, n, 1000 + uint64_t(n));
        const size_t half = s.tools.size() / 2;
        const double t0 = now_us();
        bool all = true;
        for (size_t i = 0; i < half; ++i) {
            all = r.evict_span(s.tools[i]) && all;
        }
        const double t_evict = now_us() - t0;
        expect(all, "session: every stale tool output evicts");
        expect(mask_matches_spans(r), "session: mask equals the brute force");
        const auto st = r.stats();
        int32_t pages[4] = {0, 0, 0, 0};
        int32_t whole[4] = {0, 0, 0, 0};
        const int32_t pcs[4] = {256, 1024, 4096, 16384};
        double t_plan = 0.0;
        bool plan_ok = true;
        for (int i = 0; i < 4; ++i) {
            const double p0 = now_us();
            const auto p = r.reclaimable_pages(pcs[i]);
            if (pcs[i] == 16384) {
                t_plan = now_us() - p0;
            }
            pages[i] = int32_t(p.pages.size());
            whole[i] = r.length() / pcs[i];
            // each listed page all tombstoned, each other whole page with a live block
            std::vector<uint8_t> listed(size_t(whole[i]), 0);
            for (const int32_t pg : p.pages) {
                listed[size_t(pg)] = 1;
            }
            for (int32_t pg = 0; pg < whole[i]; ++pg) {
                bool dead = true;
                for (int32_t b = pg * pcs[i] / 4; b < (pg + 1) * pcs[i] / 4 && dead; ++b) {
                    dead = r.block_dead(b);
                }
                plan_ok = plan_ok && (dead == (listed[size_t(pg)] != 0));
            }
        }
        expect(plan_ok, "session: reclaim plan lists exactly the all-tombstoned whole pages");
        printf("%-8d %6d %6zu %9lld %9lld %8lld %8lld %8.1f%% | %5d / %-5d %5d / %-5d %5d / %-5d %5d / %-5d | %6.0f %7.0f\n",
               n, s.n_spans, s.tools.size(), (long long) st.evicted_tokens, (long long) st.live_tokens,
               (long long) st.tombstoned_blocks, (long long) st.boundary_tokens,
               100.0 * double(st.evicted_tokens) / double(n), pages[0], whole[0], pages[1], whole[1], pages[2],
               whole[2], pages[3], whole[3], t_evict, t_plan);
        // reclaim the 1024-cell pages, then truncate the newest quarter and reset
        const auto p = r.reclaimable_pages(1024);
        expect(r.mark_reclaimed(1024, p.pages), "session: mark the 1024-cell plan reclaimed");
        const int32_t cut = n - n / 4;
        std::vector<int32_t> remap;
        const double tt = now_us();
        r.truncate(cut, &remap);
        const double t_trunc = now_us() - tt;
        expect(r.length() == cut && mask_matches_spans(r), "session: truncate keeps the mask exact");
        bool remap_ok = true;
        for (const int32_t pg : remap) {
            remap_ok = remap_ok && int64_t(pg + 1) * 1024 > cut;
        }
        expect(remap_ok, "session: remap lists only pages past the cut");
        printf("         reclaimed %zu x 1024-cell pages (%.1f MiB at 2 KiB of KV a cell); truncate to %d: %.0f us, "
               "%zu pages to remap\n",
               p.pages.size(), double(p.pages.size()) * 1024 * 2048 / 1048576.0, cut, t_trunc, remap.size());
        r.reset();
        expect(r.stats().tombstoned_blocks == 0 && r.length() == 0, "session: reset");
    }
}

// ---- 3. head_locality_tracker ----

void head_tests() {
    printf("\n== online per-head locality classifier: synthetic 16 layers x 16 heads ==\n");
    // bucket and observe_attention arithmetic
    {
        head_locality_config c;
        c.n_layers = 1;
        c.n_heads = 1;
        c.warmup = 1;
        head_locality_tracker t(c);
        expect(t.bucket(0, 10000) == 0 && t.bucket(63, 10000) == 0 && t.bucket(64, 10000) == 2 &&
                   t.bucket(7951, 10000) == 2 && t.bucket(7952, 10000) == 1 && t.bucket(9999, 10000) == 1,
               "locality: bucket edges (sink 64, recent 2048)");
        const float p[5] = {0.3f, 0.1f, 0.2f, 0.25f, 0.15f};
        const int32_t pos[5] = {0, 100, 5000, 9000, 9999};
        t.observe_attention(0, 0, p, pos, 5, 10000);
        const auto & h = t.state(0, 0);
        expect(std::fabs(h.ema_sink - 0.3f) < 1e-6f && std::fabs(h.ema_distant - 0.3f) < 1e-6f &&
                   std::fabs(h.ema_recent - 0.4f) < 1e-6f && h.cls == head_class::retrieval,
               "locality: observe_attention buckets the mass");
    }
    constexpr int32_t L = 16, H = 16, steps = 600;
    // ground truth: per layer a mix; 24 heads switch retrieval -> streaming at step 300, 12 streaming -> retrieval at
    // step 360 (the noisy transitions); every head gets noisy samples
    std::mt19937_64 rng(42);
    std::vector<int> gt0(L * H), gt1(L * H), sw(L * H, -1);
    for (int i = 0; i < L * H; ++i) {
        const int layer = i / H;
        // shallow layers mostly streaming, deeper layers more retrieval heads
        const double p_ret = 0.15 + 0.35 * double(layer) / double(L - 1);
        gt0[i] = std::uniform_real_distribution<double>(0, 1)(rng) < p_ret ? 2 : 1;
        gt1[i] = gt0[i];
    }
    int n_r2s = 0, n_s2r = 0;
    for (int i = 0; i < L * H && (n_r2s < 24 || n_s2r < 12); i += 3) {
        if (gt0[i] == 2 && n_r2s < 24) {
            gt1[i] = 1;
            sw[i] = 300;
            ++n_r2s;
        } else if (gt0[i] == 1 && n_s2r < 12) {
            gt1[i] = 2;
            sw[i] = 360;
            ++n_s2r;
        }
    }
    const auto sample = [&](int cls, double & sink, double & recent, double & distant) {
        std::uniform_real_distribution<double> u(0, 1);
        if (cls == 1) { // streaming: little distant mass, a 4% chance of a spike
            distant = u(rng) < 0.04 ? 0.10 + 0.25 * u(rng) : std::fabs(0.006 + 0.004 * std::normal_distribution<double>(0, 1)(rng));
        } else { // retrieval: persistent distant mass, a 12% chance of a quiet step
            distant = u(rng) < 0.12 ? 0.003 * u(rng) : 0.08 + 0.40 * u(rng);
        }
        sink = (1.0 - distant) * (0.2 + 0.5 * u(rng));
        recent = 1.0 - distant - sink;
    };
    struct variant {
        const char * name;
        head_locality_config c;
    };
    head_locality_config hyst;
    hyst.n_layers = L;
    hyst.n_heads = H;
    head_locality_config raw = hyst; // no hysteresis: one threshold, flips at once, on the raw sample
    raw.stream_exit = raw.stream_enter;
    raw.confirm = 1;
    raw.ema_alpha = 1.0f;
    for (const variant & v : {variant{"hysteresis (EMA 0.05, enter 0.03, exit 0.08, confirm 12)", hyst},
                              variant{"no hysteresis (raw sample, one threshold)", raw}}) {
        head_locality_tracker t(v.c);
        std::mt19937_64 keep = rng;
        rng.seed(4242); // both variants see the same samples
        int64_t correct = 0, judged = 0;
        std::vector<int> detect(L * H, -1);
        for (int step = 0; step < steps; ++step) {
            for (int i = 0; i < L * H; ++i) {
                const int cls = sw[i] >= 0 && step >= sw[i] ? gt1[i] : gt0[i];
                double s = 0, r = 0, d = 0;
                sample(cls, s, r, d);
                t.observe(i / H, i % H, float(s), float(r), float(d));
                const head_class got = t.classify(i / H, i % H);
                if (step >= v.c.warmup) {
                    ++judged;
                    correct += int(got) == cls ? 1 : 0;
                }
                if (sw[i] >= 0 && step >= sw[i] && detect[i] < 0 && int(got) == gt1[i]) {
                    detect[i] = step - sw[i];
                }
            }
        }
        rng = keep;
        int final_ok = 0, s_ok = 0, s_n = 0, r_ok = 0, r_n = 0;
        for (int i = 0; i < L * H; ++i) {
            const int got = int(t.classify(i / H, i % H));
            final_ok += got == gt1[i];
            (gt1[i] == 1 ? s_n : r_n)++;
            (gt1[i] == 1 ? s_ok : r_ok) += got == gt1[i];
        }
        // flapping: a head that flips more than its true transitions plus one correction of its warmup call
        int flapping = 0, corrected = 0;
        for (int i = 0; i < L * H; ++i) {
            const int want = sw[i] >= 0 ? 1 : 0;
            const int f = t.state(i / H, i % H).flips;
            flapping += f > want + 1;
            corrected += f == want + 1;
        }
        double lag = 0.0;
        int lag_n = 0, missed = 0;
        for (int i = 0; i < L * H; ++i) {
            if (sw[i] >= 0) {
                if (detect[i] >= 0) {
                    lag += detect[i];
                    ++lag_n;
                } else {
                    ++missed;
                }
            }
        }
        const auto plan128 = t.plan(131072, 512);
        const auto plan262 = t.plan(262144, 512);
        printf("%s:\n", v.name);
        printf("  final accuracy %d / %d (%.1f%%): streaming %d / %d, retrieval %d / %d; running accuracy after warmup "
               "%.2f%%\n",
               final_ok, L * H, 100.0 * final_ok / (L * H), s_ok, s_n, r_ok, r_n, 100.0 * double(correct) / double(judged));
        printf("  transitions: %d r->s + %d s->r, mean detection lag %.1f steps, %d undetected; total flips %lld "
               "(ground-truth flips %d, warmup calls corrected once %d, flapping heads %d)\n",
               n_r2s, n_s2r, lag_n > 0 ? lag / lag_n : 0.0, missed, (long long) plan262.flips, n_r2s + n_s2r,
               corrected, flapping);
        printf("  kv_budget_plan (512 B of K+V a head a cell: head_dim 128, BF16): %d streaming, %d retrieval, %d unknown\n",
               plan262.streaming, plan262.retrieval, plan262.unknown);
        printf("    128K: full %.1f MiB -> %.1f MiB, saves %.1f MiB (%.1f%%); 262K: full %.1f MiB -> %.1f MiB, saves "
               "%.1f MiB (%.1f%%)\n",
               plan128.full_bytes / 1048576.0, plan128.planned_bytes / 1048576.0, plan128.saved_bytes / 1048576.0,
               100.0 * plan128.saved_fraction, plan262.full_bytes / 1048576.0, plan262.planned_bytes / 1048576.0,
               plan262.saved_bytes / 1048576.0, 100.0 * plan262.saved_fraction);
        if (v.c.confirm > 1) {
            expect(final_ok >= L * H * 97 / 100, "locality: >= 97% final accuracy with hysteresis");
            expect(missed == 0, "locality: every transition detected");
            expect(flapping == 0, "locality: with hysteresis no head flaps (flips <= true transitions + 1)");
            expect(plan262.saved_fraction > 0.3, "locality: the plan saves KV");
        }
    }
}

// ---- 4. GPU: fn::qsa::select with the tombstone mask ----

bool cuda_ok(cudaError_t e, const char * what) {
    if (e != cudaSuccess) {
        printf("fnfl-ctx-surgery-test: %s: %s\n", what, cudaGetErrorString(e));
        return false;
    }
    return true;
}

struct dev_buf {
    void * p = nullptr;
    bool alloc(size_t n) { return cuda_ok(cudaMalloc(&p, n), "cudaMalloc"); }
    ~dev_buf() {
        if (p != nullptr) {
            (void) cudaFree(p);
        }
    }
};

uint64_t fnv(const void * d, size_t n, uint64_t h = 1469598103934665603ull) {
    const uint8_t * b = static_cast<const uint8_t *>(d);
    for (size_t i = 0; i < n; ++i) {
        h = (h ^ b[i]) * 1099511628211ull;
    }
    return h;
}

struct gpu_ctx {
    cudaStream_t st = nullptr;
    int32_t n_cells = 0;
    dev_buf summ, qv, qn, depth, ws, body, offs, tomb;
    q::workspace w = {};
};

struct run_out {
    std::vector<uint32_t> body;
    std::vector<int32_t> offs;
    std::vector<uint32_t> keys; // [rows][max_blocks]
    uint32_t error = 0;
};

bool run_select(gpu_ctx & g, int32_t rows, bool masked, run_out & o) {
    q::select_args a = {};
    a.summaries = static_cast<const float *>(g.summ.p);
    a.q = static_cast<const float *>(g.qv.p);
    a.q_norm = static_cast<const float *>(g.qn.p);
    a.depth = static_cast<const int32_t *>(g.depth.p);
    a.max_cells = g.n_cells;
    a.rope = q::model_rope();
    a.ws = g.w;
    a.body = static_cast<uint32_t *>(g.body.p);
    a.offsets = static_cast<int32_t *>(g.offs.p);
#ifndef FNFL_CTX_BASELINE
    a.tombstone_bits = masked ? static_cast<const uint32_t *>(g.tomb.p) : nullptr;
#else
    (void) masked;
#endif
    if (!cuda_ok(cudaMemsetAsync(g.w.error, 0, 4, g.st), "clear error") ||
        !cuda_ok(cudaMemsetAsync(g.body.p, 0xff, size_t(q::max_rows) * q::max_row_words * 4, g.st), "clear body") ||
        !q::select(rows, a, g.st) || !cuda_ok(cudaStreamSynchronize(g.st), "select")) {
        return false;
    }
    o.offs.assign(size_t(rows) + 1, 0);
    o.body.assign(size_t(q::max_rows) * q::max_row_words, 0);
    o.keys.assign(size_t(rows) * q::max_blocks, 0);
    return cuda_ok(cudaMemcpy(o.offs.data(), g.offs.p, o.offs.size() * 4, cudaMemcpyDeviceToHost), "offs") &&
           cuda_ok(cudaMemcpy(o.body.data(), g.body.p, o.body.size() * 4, cudaMemcpyDeviceToHost), "body") &&
           cuda_ok(cudaMemcpy(o.keys.data(), g.w.keys, o.keys.size() * 4, cudaMemcpyDeviceToHost), "keys") &&
           cuda_ok(cudaMemcpy(&o.error, g.w.error, 4, cudaMemcpyDeviceToHost), "error");
}

// the CPU reference: row t's top min(n, 512) blocks of the candidates by (key descending, block ascending), ascending
std::vector<int32_t> cpu_top(const uint32_t * keys, int32_t n_vis, const std::vector<uint8_t> * dead, bool use_keys) {
    std::vector<int32_t> c;
    for (int32_t b = 0; b < n_vis; ++b) {
        if (dead == nullptr || (*dead)[size_t(b)] == 0) {
            c.push_back(b);
        }
    }
    if (use_keys && int32_t(c.size()) > q::top_blocks) {
        std::stable_sort(c.begin(), c.end(), [&](int32_t x, int32_t y) { return keys[x] > keys[y]; });
        c.resize(q::top_blocks);
        std::sort(c.begin(), c.end());
    }
    return c;
}

// a row's parsed body
struct row_view {
    int32_t K = -1, tail = -1;
    std::vector<int32_t> blocks, cells;
    bool ok = false;
};
row_view parse_row(const run_out & o, int32_t t) {
    row_view v;
    const int32_t w0 = o.offs[size_t(t)] / 4, w1 = o.offs[size_t(t) + 1] / 4;
    if (w0 < 0 || w1 > int32_t(o.body.size()) || w1 - w0 < 2) {
        return v;
    }
    v.K = int32_t(o.body[size_t(w0)]);
    v.tail = int32_t(o.body[size_t(w0) + 1]);
    if (v.K < 0 || v.tail < 0 || w0 + 2 + v.K + v.tail != w1) {
        return v;
    }
    for (int32_t i = 0; i < v.K; ++i) {
        v.blocks.push_back(int32_t(o.body[size_t(w0 + 2 + i)]));
    }
    for (int32_t i = 0; i < v.tail; ++i) {
        v.cells.push_back(int32_t(o.body[size_t(w0 + 2 + v.K + i)]));
    }
    v.ok = true;
    return v;
}

struct case_result {
    bool ok = true;
    int64_t dead_in_body = 0;     // tombstoned blocks in the masked bodies (must be 0)
    int64_t dead_in_null = 0;     // tombstoned blocks the null bodies selected (what the mask removes)
    int64_t live_key_mismatch = 0; // live blocks whose key differs from the null run
    int64_t ref_mismatch = 0;     // rows whose body differs from the CPU reference
    int32_t min_K = 1 << 30;
};

// summaries: background blocks small noise; needle blocks a multiple of the shared query base on the columns past the
// rope (64 .. 127, which the rope passes through), so their scores are far above the background
void fill_summaries(std::vector<float> & h, int32_t n_blocks, const std::vector<float> & qb, const std::vector<uint8_t> & needle,
                    uint64_t seed) {
    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<float> u(-0.05f, 0.05f);
    std::uniform_real_distribution<float> sc(0.5f, 2.0f);
    h.assign(q::summary_bytes(n_blocks) / 4, 0.0f);
    for (int32_t b = 0; b < n_blocks; ++b) {
        const float s = needle[size_t(b)] ? sc(rng) : 0.0f;
        for (int32_t e = 0; e < q::head_dim; ++e) {
            float v = u(rng);
            if (s != 0.0f && e >= q::n_rot) {
                v += s * qb[size_t(e)];
            }
            h[size_t(b / 32) * 4096 + size_t(e / 4) * 128 + size_t(b % 32) * 4 + size_t(e % 4)] = v;
        }
    }
}

bool gpu_setup(gpu_ctx & g, int32_t n_cells) {
    g.n_cells = n_cells;
    const int32_t n_blocks = n_cells / 4;
    return cuda_ok(cudaStreamCreate(&g.st), "stream") && g.summ.alloc(q::summary_bytes(n_blocks)) &&
           g.qv.alloc(size_t(q::max_rows) * 4 * 128 * 4) && g.qn.alloc(128 * 4) && g.depth.alloc(16) &&
           g.ws.alloc(q::workspace_bytes()) && g.body.alloc(size_t(q::max_rows) * q::max_row_words * 4) &&
           g.offs.alloc(64) && g.tomb.alloc(size_t(n_cells / 4 + 31) / 32 * 4 + 16) &&
           ((g.w = q::carve(g.ws.p)), true) && cuda_ok(cudaMemset(g.ws.p, 0, q::workspace_bytes()), "ws");
}

// one context of n_cells cells, a session over it with spans evicted until about evict_frac of the cells are dead,
// needles placed 3/4 in tombstoned blocks and 1/4 in live ones; every B in 1 .. 5 at depth n_cells - B
case_result gpu_case(gpu_ctx & g, int32_t n_cells, double evict_frac, int32_t n_needles, uint64_t seed, bool print) {
    case_result cr;
    const int32_t n_blocks = n_cells / 4;
    span_registry reg(std::max(n_cells, 4096));
    session s = build_session(reg, n_cells, seed);
    std::vector<int32_t> order = s.tools;
    std::mt19937_64 rng(seed * 3 + 1);
    // stale tool outputs, oldest first, until the target fraction is dead; with a fraction near 1 every non-pinned
    // span goes
    if (evict_frac > 0.9) {
        reg.pin_span(0, false);
        for (int32_t id = 0; id < int32_t(reg.spans().size()); ++id) {
            reg.evict_span(id);
        }
        reg.register_span(0, 1200, true, "kept instructions"); // revives its blocks: about 300 live
    } else {
        for (size_t i = 0; i < order.size() && reg.stats().evicted_tokens < int64_t(evict_frac * n_cells); ++i) {
            reg.evict_span(order[i]);
        }
    }
    const auto st = reg.stats();
#ifndef FNFL_CTX_BASELINE
    std::vector<uint32_t> words(size_t(q::tomb_words(n_cells)), 0u);
    std::copy(reg.tombstone_words().begin(), reg.tombstone_words().begin() + int64_t(words.size()), words.begin());
    if (!cuda_ok(cudaMemcpy(g.tomb.p, words.data(), words.size() * 4, cudaMemcpyHostToDevice), "tomb")) {
        cr.ok = false;
        return cr;
    }
#endif
    std::vector<uint8_t> dead(size_t(n_blocks), 0), needle(size_t(n_blocks), 0);
    std::vector<int32_t> dead_ids, live_ids;
    for (int32_t b = 0; b < n_blocks; ++b) {
        dead[size_t(b)] = reg.block_dead(b) ? 1 : 0;
        (dead[size_t(b)] ? dead_ids : live_ids).push_back(b);
    }
    for (int32_t i = 0; i < n_needles; ++i) {
        const auto & from = (i % 4 != 3 && !dead_ids.empty()) ? dead_ids : live_ids;
        needle[size_t(from[rng() % from.size()])] = 1;
    }
    std::vector<float> qb(128), qh(size_t(q::max_rows) * 4 * 128), hs;
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (float & x : qb) {
        x = nd(rng);
    }
    for (size_t i = 0; i < qh.size(); ++i) {
        qh[i] = qb[i % 128] + 0.15f * nd(rng);
    }
    fill_summaries(hs, n_blocks, qb, needle, seed + 11);
    const std::vector<float> ones(128, 1.0f);
    if (!cuda_ok(cudaMemcpy(g.summ.p, hs.data(), hs.size() * 4, cudaMemcpyHostToDevice), "summ") ||
        !cuda_ok(cudaMemcpy(g.qv.p, qh.data(), qh.size() * 4, cudaMemcpyHostToDevice), "q") ||
        !cuda_ok(cudaMemcpy(g.qn.p, ones.data(), 512, cudaMemcpyHostToDevice), "qn")) {
        cr.ok = false;
        return cr;
    }
    if (print) {
        printf("  %d cells: %lld of %d blocks tombstoned (%.1f%% of cells evicted), %d needles (3/4 in evicted spans)\n",
               n_cells, (long long) st.tombstoned_blocks, n_blocks, 100.0 * double(st.evicted_tokens) / n_cells,
               n_needles);
    }
    for (int32_t B = 1; B <= 5; ++B) {
        const int32_t depth = n_cells - B;
        if (!cuda_ok(cudaMemcpy(g.depth.p, &depth, 4, cudaMemcpyHostToDevice), "depth")) {
            cr.ok = false;
            return cr;
        }
        run_out o0, o0b, o1;
        if (!run_select(g, B, false, o0) || !run_select(g, B, false, o0b)) {
            cr.ok = false;
            return cr;
        }
        const bool big0 = (depth + B) / 4 > q::top_blocks;
        bool det = o0.error == 0 && o0.offs == o0b.offs && o0.body == o0b.body && (!big0 || o0.keys == o0b.keys);
        // the null run against the CPU reference over its own keys, and its offsets against body_offset
        bool null_ref = true;
        for (int32_t t = 0; t < B; ++t) {
            const row_view v = parse_row(o0, t);
            const int32_t n_vis = (depth + t + 1) / 4;
            const auto want = cpu_top(o0.keys.data() + size_t(t) * q::max_blocks, n_vis, nullptr, big0);
            null_ref = null_ref && v.ok && v.blocks == want && o0.offs[size_t(t)] == q::body_offset(depth, t);
            for (const int32_t b : v.blocks) {
                cr.dead_in_null += dead[size_t(b)];
            }
        }
        null_ref = null_ref && o0.offs[size_t(B)] == q::body_offset(depth, B);
        uint64_t h = fnv(o0.offs.data(), o0.offs.size() * 4);
        h = fnv(o0.body.data(), size_t(q::body_words(depth, B)) * 4, h);
        if (big0) {
            for (int32_t t = 0; t < B; ++t) {
                h = fnv(o0.keys.data() + size_t(t) * q::max_blocks, size_t((depth + t + 1) / 4) * 4, h);
            }
        }
        printf("    B=%d null mask: error %u, deterministic %s, == CPU top-512 %s, body+keys hash %016llx\n", B,
               o0.error, det ? "yes" : "NO", null_ref ? "yes" : "NO", (unsigned long long) h);
        expect(det, "gpu: null mask deterministic");
        expect(null_ref, "gpu: null mask body equals the CPU reference");
#ifndef FNFL_CTX_BASELINE
        if (!run_select(g, B, true, o1)) {
            cr.ok = false;
            return cr;
        }
        int64_t dead_sel = 0, key_mis = 0, ref_mis = 0, kmin = 1 << 30;
        bool tails = true;
        for (int32_t t = 0; t < B; ++t) {
            const row_view v = parse_row(o1, t);
            const int32_t n_vis = (depth + t + 1) / 4;
            const int32_t q_pos = depth + t;
            int32_t n_live = 0;
            for (int32_t b = 0; b < n_vis; ++b) {
                n_live += dead[size_t(b)] == 0;
            }
            if (!v.ok || v.K != std::min(n_live, q::top_blocks)) {
                ++ref_mis;
                continue;
            }
            kmin = std::min<int64_t>(kmin, v.K);
            for (const int32_t b : v.blocks) {
                dead_sel += dead[size_t(b)];
            }
            // live keys bitwise the null run's; dead keys 0 (launch 1 runs only past 512 visible blocks)
            if (big0) {
                const uint32_t * k0 = o0.keys.data() + size_t(t) * q::max_blocks;
                const uint32_t * k1 = o1.keys.data() + size_t(t) * q::max_blocks;
                for (int32_t b = 0; b < n_vis; ++b) {
                    key_mis += dead[size_t(b)] ? (k1[b] != 0u) : (k1[b] != k0[b]);
                }
            }
            const auto want = cpu_top(o0.keys.data() + size_t(t) * q::max_blocks, n_vis, &dead, big0);
            ref_mis += v.blocks == want ? 0 : 1;
            // the tail: cells 4 n_vis .. q, unaffected by the mask
            tails = tails && int32_t(v.cells.size()) == q_pos + 1 - 4 * n_vis;
            for (int32_t i = 0; tails && i < int32_t(v.cells.size()); ++i) {
                tails = v.cells[size_t(i)] == 4 * n_vis + i;
            }
        }
        printf("    B=%d mask: error %u, min K %lld, tombstoned selected %lld (null run took %lld over the rows), live keys differing "
               "%lld, rows != CPU ref %lld, tails %s\n",
               B, o1.error, (long long) kmin, (long long) dead_sel, (long long) cr.dead_in_null, (long long) key_mis,
               (long long) ref_mis, tails ? "ok" : "BAD");
        expect(o1.error == 0, "gpu mask: select's self-check clean");
        expect(dead_sel == 0, "gpu mask: no tombstoned block selected");
        expect(key_mis == 0, "gpu mask: live keys bitwise the null run's, dead keys 0");
        expect(ref_mis == 0, "gpu mask: body equals the CPU top-min(n_live, 512) of the live blocks");
        expect(tails, "gpu mask: tails unchanged");
        cr.dead_in_body += dead_sel;
        cr.live_key_mismatch += key_mis;
        cr.ref_mismatch += ref_mis;
        cr.min_K = std::min<int32_t>(cr.min_K, int32_t(kmin));
#endif
        cr.dead_in_null = 0;
    }
    return cr;
}

#ifndef FNFL_CTX_BASELINE
// the joint round's form: select_lanes over two lanes on the same context, lane 0 with the mask and lane 1 without;
// each lane's body, offsets and keys must equal select()'s with the same mask setting
bool gpu_lanes_check(gpu_ctx & g, int32_t rows) {
    const int32_t depth = g.n_cells - rows;
    dev_buf ws1, body1, offs1;
    if (!cuda_ok(cudaMemcpy(g.depth.p, &depth, 4, cudaMemcpyHostToDevice), "depth") || !ws1.alloc(q::workspace_bytes()) ||
        !body1.alloc(size_t(q::max_rows) * q::max_row_words * 4) || !offs1.alloc(64)) {
        return false;
    }
    run_out want[2];
    if (!run_select(g, rows, true, want[0]) || !run_select(g, rows, false, want[1])) {
        return false;
    }
    q::select_args a[2] = {};
    for (int u = 0; u < 2; ++u) {
        a[u].summaries = static_cast<const float *>(g.summ.p);
        a[u].q = static_cast<const float *>(g.qv.p);
        a[u].q_norm = static_cast<const float *>(g.qn.p);
        a[u].depth = static_cast<const int32_t *>(g.depth.p);
        a[u].max_cells = g.n_cells;
        a[u].rope = q::model_rope();
    }
    a[0].ws = g.w;
    a[0].body = static_cast<uint32_t *>(g.body.p);
    a[0].offsets = static_cast<int32_t *>(g.offs.p);
    a[0].tombstone_bits = static_cast<const uint32_t *>(g.tomb.p);
    a[1].ws = q::carve(ws1.p);
    a[1].body = static_cast<uint32_t *>(body1.p);
    a[1].offsets = static_cast<int32_t *>(offs1.p);
    if (!cuda_ok(cudaMemset(a[0].ws.error, 0, 4), "err") || !cuda_ok(cudaMemset(a[1].ws.error, 0, 4), "err") ||
        !q::select_lanes(2, rows, a, g.st) || !cuda_ok(cudaStreamSynchronize(g.st), "select_lanes")) {
        return false;
    }
    bool ok = true;
    for (int u = 0; u < 2; ++u) {
        run_out o;
        o.offs.assign(size_t(rows) + 1, 0);
        o.body.assign(size_t(q::max_rows) * q::max_row_words, 0);
        uint32_t err = 1;
        ok = ok && cuda_ok(cudaMemcpy(o.offs.data(), a[u].offsets, o.offs.size() * 4, cudaMemcpyDeviceToHost), "o") &&
             cuda_ok(cudaMemcpy(o.body.data(), a[u].body, o.body.size() * 4, cudaMemcpyDeviceToHost), "b") &&
             cuda_ok(cudaMemcpy(&err, a[u].ws.error, 4, cudaMemcpyDeviceToHost), "e");
        const int32_t words = o.offs[size_t(rows)] / 4;
        ok = ok && err == 0 && o.offs == want[u].offs &&
             std::equal(o.body.begin(), o.body.begin() + words, want[u].body.begin());
    }
    printf("    select_lanes (2 lanes, B=%d, lane 0 masked, lane 1 not): %s\n", rows, ok ? "each lane == select()" : "MISMATCH");
    return ok;
}
#endif

void gpu_bench(gpu_ctx & g, int32_t iters) {
    printf("\n  qsa::select latency at %d cells (mean of %d back-to-back launches pairs, best of 5 alternating rounds)\n",
           g.n_cells, iters);
    q::select_args a = {};
    a.summaries = static_cast<const float *>(g.summ.p);
    a.q = static_cast<const float *>(g.qv.p);
    a.q_norm = static_cast<const float *>(g.qn.p);
    a.depth = static_cast<const int32_t *>(g.depth.p);
    a.max_cells = g.n_cells;
    a.rope = q::model_rope();
    a.ws = g.w;
    a.body = static_cast<uint32_t *>(g.body.p);
    a.offsets = static_cast<int32_t *>(g.offs.p);
    cudaEvent_t e0, e1;
    (void) cudaEventCreate(&e0);
    (void) cudaEventCreate(&e1);
    for (int32_t B = 1; B <= 5; ++B) {
        const int32_t depth = g.n_cells - B;
        (void) cudaMemcpy(g.depth.p, &depth, 4, cudaMemcpyHostToDevice);
        float best[2] = {1e30f, 1e30f};
        for (int round = 0; round < 5; ++round) {
            for (int m = 0; m < 2; ++m) {
#ifndef FNFL_CTX_BASELINE
                a.tombstone_bits = m == 1 ? static_cast<const uint32_t *>(g.tomb.p) : nullptr;
#else
                if (m == 1) {
                    continue;
                }
#endif
                for (int i = 0; i < 10; ++i) {
                    q::select(B, a, g.st);
                }
                (void) cudaEventRecord(e0, g.st);
                for (int i = 0; i < iters; ++i) {
                    q::select(B, a, g.st);
                }
                (void) cudaEventRecord(e1, g.st);
                (void) cudaEventSynchronize(e1);
                float ms = 0.0f;
                (void) cudaEventElapsedTime(&ms, e0, e1);
                best[m] = std::min(best[m], 1000.0f * ms / float(iters));
            }
        }
#ifndef FNFL_CTX_BASELINE
        printf("    B=%d: null mask %.2f us, mask %.2f us, overhead %+.2f us (%+.1f%%)\n", B, best[0], best[1],
               best[1] - best[0], 100.0 * (best[1] - best[0]) / best[0]);
#else
        printf("    B=%d: null mask %.2f us (baseline build)\n", B, best[0]);
#endif
    }
    (void) cudaEventDestroy(e0);
    (void) cudaEventDestroy(e1);
}

bool gpu_tests(int device, int32_t iters) {
    if (!cuda_ok(cudaSetDevice(device), "cudaSetDevice")) {
        return false;
    }
    cudaDeviceProp prop = {};
    (void) cudaGetDeviceProperties(&prop, device);
    printf("\n== GPU: fn::qsa::select with the tombstone mask (device %d: %s) ==\n", device, prop.name);
    bool ok = true;
    {
        gpu_ctx g;
        ok = gpu_setup(g, 65536) && ok;
        if (ok) {
            printf("  -- 64K, half the context evicted --\n");
            ok = gpu_case(g, 65536, 0.5, 1536, 64, true).ok && ok;
#ifndef FNFL_CTX_BASELINE
            for (int32_t rows = 2; rows <= 4; ++rows) {
                expect(gpu_lanes_check(g, rows), "gpu mask: select_lanes per lane equals select()");
            }
#endif
            printf("  -- 64K, every unpinned span evicted (live < 512 blocks: K shrinks) --\n");
            const case_result cr = gpu_case(g, 65536, 1.0, 512, 65, true);
            ok = cr.ok && ok;
#ifndef FNFL_CTX_BASELINE
            expect(cr.min_K < q::top_blocks, "gpu mask: live < 512 rows shrink K");
#endif
        }
        (void) cudaStreamDestroy(g.st);
    }
    {
        gpu_ctx g;
        ok = gpu_setup(g, 8192) && ok;
        if (ok) {
            printf("  -- 8K, half evicted (2,048 visible blocks, about 1,000 live) --\n");
            ok = gpu_case(g, 8192, 0.5, 300, 8, true).ok && ok;
        }
        (void) cudaStreamDestroy(g.st);
    }
    {
        gpu_ctx g;
        ok = gpu_setup(g, 1024) && ok;
        if (ok) {
            printf("  -- 1K cells: n_vis <= 512 (launch 1 idle), half evicted --\n");
            ok = gpu_case(g, 1024, 0.5, 40, 2, true).ok && ok;
        }
        (void) cudaStreamDestroy(g.st);
    }
    {
        gpu_ctx g;
        ok = gpu_setup(g, 196608) && ok;
        if (ok) {
            printf("  -- 196K, half the context evicted --\n");
            ok = gpu_case(g, 196608, 0.5, 2048, 196, true).ok && ok;
            gpu_bench(g, iters);
        }
        (void) cudaStreamDestroy(g.st);
    }
    {
        gpu_ctx g;
        ok = gpu_setup(g, 300000) && ok;
        if (ok) {
            printf("  -- 300K (>262K, 18-bit block IDs), half the context evicted --\n");
            ok = gpu_case(g, 300000, 0.5, 2048, 300, true).ok && ok;
#ifndef FNFL_CTX_BASELINE
            expect(gpu_lanes_check(g, 3), "gpu mask >262K: select_lanes per lane equals select()");
#endif
        }
        (void) cudaStreamDestroy(g.st);
    }
    expect(ok, "gpu: every launch and copy succeeded");
    return ok;
}

} // namespace

int main(int argc, char ** argv) {
    bool cpu_only = false;
    int device = 0;
    int32_t iters = 200;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--cpu-only") == 0) {
            cpu_only = true;
        } else if (std::strcmp(argv[i], "--device") == 0 && i + 1 < argc) {
            device = std::atoi(argv[++i]);
        } else if (std::strcmp(argv[i], "--iters") == 0 && i + 1 < argc) {
            iters = std::max(1, std::atoi(argv[++i]));
        }
    }
#ifndef FNFL_CTX_BASELINE
    registry_tests();
    session_tests();
    head_tests();
#endif
    if (!cpu_only) {
        gpu_tests(device, iters);
    }
    printf("\nfnfl-ctx-surgery-test: %d passed, %d failed: %s\n", n_pass, n_fail, n_fail == 0 ? "PASS" : "FAIL");
    return n_fail == 0 ? 0 : 1;
}
