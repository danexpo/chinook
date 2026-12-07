// fnfl-cow-pool-test (Stream C PoC): the copy-on-write forkable KV pool (fn/model/kv_pool.h).
//   1. CPU: kv_pages refcount bookkeeping - fork, a 4-way fork (refcount 4), a partial CoW break, give / rollback,
//      cow_revert, the private-page-aware reclaim choice, and the no-fork shape unchanged.
//   2. GPU: the live VMM aliasing probe on every device (one physical handle at two virtual ranges), then a small
//      pool (128 MiB of pages a card, well under 1 GiB) on the cards: fork latency (zero-copy and forced copy),
//      CoW-break latency, data equality after fork, write isolation after a CoW break, and the physical pages a
//      4-slot fork shares.
// Exit 0 when every check passes. Run on ROCm with HSA_ENABLE_SDMA=0 HSA_USERPTR_FOR_PAGED_MEM=0.

// the standard headers first: GCC 16's <chrono> pulls <format>, whose [[__gnu__::__noinline__]] the HIP headers'
// __noinline__ macro breaks when they come first
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

#include "fn/model/kv_pool.h"

#include <cuda_runtime.h>

using fn::model::kv_pages;
using fn::model::kv_pool;
using fn::model::kv_pool_class;
using fn::model::kv_slot_view;

static int n_pass = 0, n_fail = 0;
static void expect(bool ok, const char * what) {
    if (ok) {
        ++n_pass;
    } else {
        ++n_fail;
        printf("fnfl-cow-pool-test: FAIL: %s\n", what);
    }
}

static double now_us() {
    return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

static void cpu_tests() {
    // ---- the no-fork shape: every older call exactly as before (refcount 1 throughout) ----
    {
        kv_pages p;
        p.init(4, 16);
        std::vector<int32_t> t, out, freed;
        expect(p.take(0, 9, t) && t.size() == 9 && t.front() == 0 && t.back() == 8, "no fork: take lowest first");
        expect(p.refcount(0) == 1 && p.refcount(9) == 0 && p.refcount(16) == -1, "no fork: refcounts 1 / 0 / -1");
        p.give(0, 3, out, &freed);
        expect(out.size() == 6 && out.front() == 8 && out.back() == 3 && freed.size() == 6,
               "no fork: give returns the last pages first and frees them all");
        expect(p.free_pages() == 13 && p.private_pages(0) == 3 && p.shared_pages(0) == 0, "no fork: counts");
        expect(p.take(1, 2, t) && t[0] == 3 && t[1] == 4, "no fork: the free list stays ascending");
    }
    // ---- fork, 4-way fork, partial CoW break, give / rollback ----
    {
        kv_pages p;
        p.init(4, 16);
        std::vector<int32_t> t, out, freed, al;
        expect(p.take(0, 8, t), "fork: slot 0 holds 8 pages");
        expect(!p.fork(0, 0, 4, al), "fork: src == dst refused");
        expect(!p.fork(0, 1, 9, al), "fork: more pages than the source maps refused");
        expect(p.fork(0, 1, 6, al) && al.size() == 6 && p.mapped(1) == 6, "fork: slot 1 aliases 6 pages");
        expect(!p.fork(0, 1, 2, al), "fork: a destination holding pages refused");
        expect(p.refcount(0) == 2 && p.refcount(5) == 2 && p.refcount(6) == 1, "fork: refcount 2 on the shared prefix");
        expect(p.free_pages() == 8, "fork: no physical page taken");
        expect(p.is_shared(1, 0) && p.is_shared(0, 5) && !p.is_shared(0, 6) && !p.is_shared(1, 6), "fork: is_shared");
        expect(p.fork(0, 2, 6, al) && p.fork(0, 3, 6, al), "fork: slots 2 and 3 alias too");
        bool four = true;
        for (int32_t q = 0; q < 6; ++q) {
            four = four && p.refcount(q) == 4;
        }
        expect(four, "4-way fork: refcount 4 on every shared page");
        expect(p.logical_pages() == 26 && p.used_pages() == 8, "4-way fork: 26 logical pages on 8 physical (18 saved)");
        std::vector<kv_slot_view> v;
        fn::model::kv_fill_views(p, v);
        expect(v[1].pages == 6 && v[1].private_pages == 0 && v[0].private_pages == 2, "views: private pages");
        v[1].released = 1;
        v[2].released = 2;
        v[3].released = 3;
        v[0].active = true;
        expect(fn::model::kv_reclaim_victim(v, 3) == 1, "reclaim: the plain rule picks the LRU slot (frees nothing)");
        expect(fn::model::kv_reclaim_victim_private(v, 3) == -1, "reclaim: the COW rule refuses slots that free nothing");
        int32_t o = -1, n = -1;
        expect(p.cow_replace(1, 2, o, n) && o == 2 && n == 8, "CoW: slot 1 page 2 moves to the lowest free page");
        expect(p.refcount(2) == 3 && p.refcount(8) == 1 && !p.is_shared(1, 2) && p.is_shared(0, 2),
               "CoW: the old page loses one holder, the new one is private");
        fn::model::kv_fill_views(p, v);
        v[0].active = true;
        v[1].released = 1;
        v[2].released = 2;
        expect(fn::model::kv_reclaim_victim_private(v, 3) == 1, "reclaim: a slot with a private page is reclaimable");
        p.cow_revert(1, 2, o, n);
        expect(p.physical(1, 2) == 2 && p.refcount(2) == 4 && p.refcount(8) == 0 && p.free_pages() == 8,
               "CoW revert: back on the shared page, the new page free");
        expect(p.cow_replace(1, 2, o, n), "CoW: again");
        int32_t h = -1, hl = -1;
        expect(p.other_holder(2, 1, h, hl) && h != 1 && hl == 2, "CoW: another holder of the shared page found");
        p.give(1, 0, out, &freed);
        expect(out.size() == 6 && freed.size() == 1 && freed[0] == 8, "give: only slot 1's private page is freed");
        expect(p.refcount(0) == 3 && p.refcount(2) == 3, "give: the shared pages lose one holder");
        p.give(2, 0, out, &freed);
        p.give(3, 0, out, &freed);
        expect(freed.empty() && p.refcount(0) == 1, "give: shared pages stay held while slot 0 maps them");
        p.give(0, 4, out, &freed);
        expect(freed.size() == 4 && p.free_pages() == 12, "rollback: slot 0's tail freed");
        p.give(0, 0, out, &freed);
        bool asc = p.free_pages() == 16;
        std::vector<int32_t> t2;
        asc = asc && p.take(0, 16, t2);
        for (int32_t q = 0; asc && q < 16; ++q) {
            asc = t2[size_t(q)] == q;
        }
        expect(asc, "rollback: every page back, the free list ascending");
    }
    // ---- CoW with no free page: refused, nothing changed ----
    {
        kv_pages p;
        p.init(2, 4);
        std::vector<int32_t> t, al;
        p.take(0, 4, t);
        p.fork(0, 1, 4, al);
        int32_t o = -1, n = -1;
        expect(!p.cow_replace(1, 0, o, n) && p.physical(1, 0) == 0 && p.refcount(0) == 2, "CoW: no free page refused");
    }
}

// ---- GPU ----

static uint32_t pattern(int32_t card, int32_t part, int32_t page, uint32_t seed, size_t i) {
    return (uint32_t(card) * 0x9e3779b9u) ^ (uint32_t(part) * 0x85ebca6bu) ^ (uint32_t(page) * 0xc2b2ae35u) ^ seed ^
           uint32_t(i * 2654435761u);
}

struct gpu_ctx {
    kv_pool * pool = nullptr;
    int64_t stride = 0;
    int32_t parts = 2;
};

static bool fill_page(gpu_ctx & g, int32_t slot, int32_t page, uint32_t seed) {
    std::vector<uint32_t> h(size_t(g.stride / 4));
    for (int32_t c = 0; c < 2; ++c) {
        for (int32_t p = 0; p < g.parts; ++p) {
            for (size_t i = 0; i < h.size(); ++i) {
                h[i] = pattern(c, p, page, seed, i);
            }
            uint8_t * b = g.pool->part_base(slot, "kv", p, c);
            if (b == nullptr || cudaMemcpy(b + int64_t(page) * g.stride, h.data(), size_t(g.stride),
                                           cudaMemcpyHostToDevice) != cudaSuccess) {
                return false;
            }
        }
    }
    return true;
}

static bool page_is(gpu_ctx & g, int32_t slot, int32_t page, uint32_t seed) {
    std::vector<uint32_t> h(size_t(g.stride / 4));
    for (int32_t c = 0; c < 2; ++c) {
        for (int32_t p = 0; p < g.parts; ++p) {
            uint8_t * b = g.pool->part_base(slot, "kv", p, c);
            if (b == nullptr || cudaMemcpy(h.data(), b + int64_t(page) * g.stride, size_t(g.stride),
                                           cudaMemcpyDeviceToHost) != cudaSuccess) {
                return false;
            }
            for (size_t i = 0; i < h.size(); ++i) {
                if (h[i] != pattern(c, p, page, seed, i)) {
                    return false;
                }
            }
        }
    }
    return true;
}

static void gpu_tests() {
    int32_t n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev < 1) {
        (void)cudaGetLastError();
        printf("fnfl-cow-pool-test: no GPU: the GPU tests are skipped\n");
        return;
    }
    for (int32_t d = 0; d < n_dev; ++d) {
        cudaDeviceProp pr;
        if (cudaGetDeviceProperties(&pr, d) != cudaSuccess) {
            snprintf(pr.name, sizeof pr.name, "?");
        }
        std::string detail;
        const double t0 = now_us();
        const bool ok = kv_pool::probe_vmm_aliasing(d, detail);
        const double t1 = now_us();
        printf("fnfl-cow-pool-test: probe device %d (%s): VMM handle aliasing %s (%.0f us): %s\n", d, pr.name,
               ok ? "SUPPORTED" : "REFUSED", t1 - t0, detail.c_str());
    }

    // the layout: one class, K and V per cell (one 2 MiB granule a page each), a 4 KiB fixed tail
    const int32_t n_cells = 4096, page_cells = 256, n_pages = n_cells / page_cells, pool_cells = 2 * n_cells;
    const int64_t slice = int64_t(2) << 20;
    kv_pool_class kc;
    kc.name = "kv";
    kc.part = {"K", "V", "fixed"};
    for (int32_t c = 0; c < 2; ++c) {
        kc.full[c] = {slice * n_pages, slice * n_pages, 4096};
        kc.half[c] = {slice * n_pages / 2, slice * n_pages / 2, 4096};
        kc.off[c] = {0, slice * n_pages, 2 * slice * n_pages};
        kc.alloc[c] = 2 * slice * n_pages + 4096;
    }
    const int32_t d0 = 0, d1 = n_dev > 1 ? 1 : 0;
    kv_pool pool;
    std::string err;
    if (!pool.init_layout(d0, d1, {kc}, 4, n_cells, page_cells, err, pool_cells)) {
        printf("fnfl-cow-pool-test: FAIL: pool init: %s\n", err.c_str());
        ++n_fail;
        return;
    }
    gpu_ctx g;
    g.pool = &pool;
    g.stride = slice;
    printf("fnfl-cow-pool-test: pool on devices %d / %d: %d physical pages of %d cells, %lld / %lld bytes a page "
           "(%.0f MiB of pages a card), 4 slots of %d cells\n",
           d0, d1, pool.pages().n_pages(), page_cells, (long long)pool.page_bytes(0), (long long)pool.page_bytes(1),
           double(pool.page_bytes(0)) * pool.pages().n_pages() / 1048576.0, n_cells);

    // slot 0: 12 pages (3072 cells), each page its own pattern
    const int64_t src_cells = 12 * page_cells;
    expect(pool.ensure(0, src_cells, err), "gpu: ensure slot 0");
    bool filled = true;
    for (int32_t l = 0; l < 12; ++l) {
        filled = filled && fill_page(g, 0, l, 1000u + uint32_t(l));
    }
    expect(filled, "gpu: slot 0 written");

    // the zero-copy fork (the first one probes both cards): 11 full pages aliased, the partial 12th copied
    const int64_t keep = 11 * page_cells + 100;
    double t0 = now_us();
    const bool f1 = pool.fork_slot(0, 1, keep, err);
    double t1 = now_us();
    const double first_fork_us = t1 - t0;
    expect(f1, "gpu: fork slot 0 -> 1");
    if (!f1) {
        printf("fnfl-cow-pool-test: fork: %s\n", err.c_str());
        return;
    }
    const bool alias = pool.vmm_aliasing() == 1;
    printf("fnfl-cow-pool-test: forks %s (probe at the first fork)\n",
           alias ? "ALIAS one physical page into both slots (zero copy)" : "COPY the prefix (the driver refused aliasing)");
    bool same = true;
    for (int32_t l = 0; l < 12; ++l) {
        same = same && page_is(g, 1, l, 1000u + uint32_t(l));
    }
    expect(same, "gpu: the fork reads the source's 12 pages");
    expect(pool.pages().mapped(1) == 12 && pool.pages().shared_pages(1) == (alias ? 11 : 0),
           "gpu: fork shares the full pages, copies the partial one");

    // steady-state fork latency (trim + fork, the probe done)
    const int32_t reps = 20;
    double fork_sum = 0;
    bool reps_ok = true;
    for (int32_t r = 0; r < reps; ++r) {
        reps_ok = reps_ok && pool.trim(1, 0, err);
        t0 = now_us();
        reps_ok = reps_ok && pool.fork_slot(0, 1, keep, err);
        fork_sum += now_us() - t0;
    }
    expect(reps_ok, "gpu: repeated forks");
    // the 4-way fork
    t0 = now_us();
    const bool f23 = pool.fork_slot(0, 2, keep, err) && pool.fork_slot(0, 3, keep, err);
    t1 = now_us();
    const double two_fork_us = t1 - t0;
    expect(f23, "gpu: forks 0 -> 2, 0 -> 3");
    const int32_t rc4 = pool.pages().refcount(pool.pages().physical(0, 0));
    expect(rc4 == (alias ? 4 : 1), "gpu: 4-way refcount on a shared page");
    const int64_t saved0 = pool.shared_saved_bytes(0), saved1 = pool.shared_saved_bytes(1);
    printf("fnfl-cow-pool-test: 4 slots x %lld cells: %d logical pages on %d physical (%d pages saved): %.1f MiB "
           "card 0 + %.1f MiB card 1 of KV pages saved\n",
           (long long)keep, pool.pages().logical_pages(), pool.pages().used_pages(),
           pool.pages().logical_pages() - pool.pages().used_pages(), double(saved0) / 1048576.0,
           double(saved1) / 1048576.0);

    if (alias) {
        // the aliasing is real: a write through slot 0's range (a contract breach on purpose) shows in slot 2's
        bool ok = fill_page(g, 0, 5, 7777u) && page_is(g, 2, 5, 7777u) && page_is(g, 3, 5, 7777u);
        expect(ok, "gpu: aliased pages are one physical page (a write through slot 0 is read through slots 2, 3)");
        expect(fill_page(g, 0, 5, 1005u), "gpu: page 5 restored");
    }

    // CoW break: slot 1 writes page 3 -> a private copy, the others untouched
    t0 = now_us();
    const bool br = pool.cow_break(1, 3 * page_cells + 7, err);
    t1 = now_us();
    const double cow_us = t1 - t0;
    expect(br, "gpu: cow_break slot 1 page 3");
    expect(!pool.pages().is_shared(1, 3), "gpu: slot 1 page 3 private after the break");
    expect(page_is(g, 1, 3, 1003u), "gpu: the private copy holds the shared page's data");
    expect(fill_page(g, 1, 3, 4242u) && page_is(g, 1, 3, 4242u), "gpu: slot 1 writes its private page 3");
    expect(page_is(g, 0, 3, 1003u) && page_is(g, 2, 3, 1003u), "gpu: slots 0 and 2 still read the original page 3");
    t0 = now_us();
    expect(pool.cow_break(1, 3 * page_cells, err), "gpu: cow_break of a private page is a no-op");
    const double noop_us = now_us() - t0;
    // more breaks for an average
    double cow_sum = 0;
    int32_t cow_n = 0;
    for (int32_t l = 4; l < 11 && alias; ++l) {
        t0 = now_us();
        const bool b = pool.cow_break(2, int64_t(l) * page_cells, err);
        cow_sum += now_us() - t0;
        cow_n += b ? 1 : 0;
        expect(b && page_is(g, 2, l, 1000u + uint32_t(l)), "gpu: slot 2 CoW break keeps the data");
    }
    // trims free only private pages
    const int32_t free_before = pool.pages().free_pages();
    const int32_t priv3 = pool.pages().private_pages(3);
    expect(pool.trim(3, 0, err), "gpu: trim slot 3");
    expect(pool.pages().free_pages() == free_before + priv3, "gpu: trim frees only slot 3's private pages");

    // forced-copy fallback
    pool.test_force_aliasing(0);
    expect(pool.trim(1, 0, err), "gpu: trim slot 1");
    double copy_sum = 0;
    bool copy_ok = true;
    for (int32_t r = 0; r < reps; ++r) {
        copy_ok = copy_ok && pool.trim(1, 0, err);
        t0 = now_us();
        copy_ok = copy_ok && pool.fork_slot(0, 1, keep, err);
        copy_sum += now_us() - t0;
    }
    expect(copy_ok, "gpu: forced copy forks");
    same = true;
    for (int32_t l = 0; l < 12; ++l) {
        same = same && page_is(g, 1, l, 1000u + uint32_t(l));
    }
    expect(same && pool.pages().shared_pages(1) == 0, "gpu: the copy fork reads the source, shares nothing");
    pool.test_force_aliasing(alias ? 1 : 0);

    printf("fnfl-cow-pool-test: fork latency (12 pages = %lld cells, %.0f MiB of KV a card): first %.0f us (with the "
           "probe), steady %s %.0f us, forced copy %.0f us; 2 more forks %.0f us\n",
           (long long)keep, 12.0 * double(pool.page_bytes(0)) / 1048576.0, first_fork_us,
           alias ? "zero-copy" : "copy", fork_sum / reps, copy_sum / reps, two_fork_us);
    printf("fnfl-cow-pool-test: CoW break latency (one %.0f MiB page a card, both cards): %.0f us first, %.0f us mean "
           "of %d more; no-op break %.1f us\n",
           double(pool.page_bytes(0)) / 1048576.0, cow_us, cow_n > 0 ? cow_sum / cow_n : 0.0, cow_n, noop_us);
    for (int32_t s = 0; s < 4; ++s) {
        pool.trim(s, 0, err);
    }
    expect(pool.pages().free_pages() == pool.pages().n_pages(), "gpu: every page free at the end");
}

int main() {
    cpu_tests();
    gpu_tests();
    printf("fnfl-cow-pool-test: %d pass, %d fail\n", n_pass, n_fail);
    return n_fail == 0 ? 0 : 1;
}
