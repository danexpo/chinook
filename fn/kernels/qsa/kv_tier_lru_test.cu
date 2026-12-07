// fnfl-kv-tier-lru-test (PoC Stream B): the host-backed KV tier's 1M-cell remap and its block-4 clock-LRU cache
// (fn/kernels/qsa/kv_tier.h) against a CPU model and the host history, bitwise, and a decode-trace microbenchmark.
//
//   1. remap (the shared-memory dedup, no 262,144-cell bitmap): random rounds of B = 1 .. 8 rows at lo up to
//      1,000,000, a full 4,096-block round, hash-collision patterns and a refused round: out_body, list and count
//      equal to the CPU model's; every block word of every row then reads the host history's cells (K and V) through
//      the gathered copies, bitwise.
//   2. remap_lru + gather_lru (BF16) and remap_lru + gather_q8 (KV8 codes and FP16 scales): rounds with hits,
//      evictions, full-turnover rounds (clock wraparound), rollbacks (invalidate_from, the host cells rewritten
//      after it) and resets, B = 1 .. 8: every table (block_to_slot, slot_to_block, reference bits, hand, counters,
//      gather list) equal to the one-slot-at-a-time clock's on the CPU, every round; every block word of every row
//      reads the host history (rewritten cells included) through the window or the cache, bitwise.
//   3. 1M-cell stress: 1,048,576 cells (262,144 blocks), lo = 1,000,000, rounds of 8 x 512 distinct blocks spread
//      over the whole history; no refused round (the dedup never overflows), exact remap and data.
//   4. benchmark: a 500-step anchor / needle decode trace at 512K and 1M depth (75 .. 90% of a step's blocks the
//      previous step's): the baseline full gather (remap + gather, BF16) against LRU-BF16 and LRU-Q8: hit rate,
//      PCIe bytes, per-step latency (remap + gather, events).
//
// usage: fnfl-kv-tier-lru-test [DEVICE] [all|quick]. Host backing: 1 GiB pinned (BF16, 1M cells) then 768 MiB (Q8),
// never both; device memory under 64 MiB. Prints "kv-tier-lru-test: PASS" and returns 0 when every check passes.

#include "fn/kernels/qsa/kv_tier.h"
#include "fn/kernels/qsa/qsa.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iterator>
#include <set>
#include <string>
#include <vector>

namespace {

namespace qs = fn::qsa;
namespace tier = fn::qsa::tier;

constexpr int32_t HD = tier::cell_values;
constexpr int64_t bf16_cell_bytes = int64_t(HD) * 2;
constexpr int64_t bf16_block_bytes = qs::ratio * bf16_cell_bytes * 2; // K and V
constexpr int64_t q8_block_bytes = qs::ratio * (int64_t(tier::q8_cell_bytes) + tier::q8_cell_scales * 2) * 2;
constexpr int32_t host_scale_stride = 64; // kv_q8.cuh's scale rows (12 layers x 4 groups, padded)
constexpr int32_t scale_layer = 5;        // the tracked layer's groups at 4 o
constexpr int32_t W = 8192;               // the test window
constexpr uint32_t err_bit = 1u << 27;

int64_t g_checks = 0, g_failed = 0;

void check(bool ok, const std::string & what) {
    ++g_checks;
    if (!ok) {
        ++g_failed;
        if (g_failed <= 30) {
            fprintf(stderr, "kv-tier-lru-test: FAILED: %s\n", what.c_str());
        }
    }
}

bool cu(cudaError_t e, const char * what) {
    if (e != cudaSuccess) {
        fprintf(stderr, "kv-tier-lru-test: %s: %s\n", what, cudaGetErrorString(e));
        ++g_failed;
        return false;
    }
    return true;
}

struct rng {
    uint64_t s;
    uint64_t next() {
        uint64_t z = (s += 0x9e3779b97f4a7c15ull);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
        return z ^ (z >> 31);
    }
    int64_t below(int64_t n) { return n <= 0 ? 0 : int64_t(next() % uint64_t(n)); }
    double unit() { return double(next() >> 11) * (1.0 / 9007199254740992.0); }
};

template <typename T> struct dbuf {
    T * p = nullptr;
    size_t n = 0;
    explicit dbuf(size_t count) : n(count) {
        if (!cu(cudaMalloc(&p, n * sizeof(T)), "device allocation")) {
            p = nullptr;
        } else {
            // synchronous: the legacy stream does not order with the test's non-blocking stream
            cu(cudaMemset(p, 0, n * sizeof(T)), "zero");
            cu(cudaDeviceSynchronize(), "zero");
        }
    }
    ~dbuf() {
        if (p != nullptr) {
            (void)cudaFree(p);
        }
    }
    dbuf(const dbuf &) = delete;
    dbuf & operator=(const dbuf &) = delete;
};

template <typename T> struct hbuf { // mapped pinned host memory (device-visible at the same address)
    T * p = nullptr;
    size_t n = 0;
    explicit hbuf(size_t count) : n(count) {
        if (!cu(cudaHostAlloc(reinterpret_cast<void **>(&p), n * sizeof(T), cudaHostAllocMapped), "host allocation")) {
            p = nullptr;
        }
    }
    ~hbuf() {
        if (p != nullptr) {
            (void)cudaFreeHost(p);
        }
    }
    hbuf(const hbuf &) = delete;
    hbuf & operator=(const hbuf &) = delete;
};

template <typename T> std::vector<T> get(const T * d, size_t n) {
    std::vector<T> h(n);
    cu(cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost), "read back");
    return h;
}

// deterministic contents: 8 bytes at a time from the word index and a generation (a rewrite changes it)
inline uint64_t mix(uint64_t x) {
    x ^= x >> 33;
    x *= 0xff51afd7ed558ccdull;
    x ^= x >> 33;
    x *= 0xc4ceb9fe1a85ec53ull;
    return x ^ (x >> 33);
}

void fill(void * p, int64_t first_word, int64_t words, uint64_t seed) {
    uint64_t * w = static_cast<uint64_t *>(p);
    for (int64_t i = 0; i < words; ++i) {
        w[i] = mix(uint64_t(first_word + i) * 0x9e3779b97f4a7c15ull + seed);
    }
}

// ---------------------------------------------------------------------------------------------------------------
// bodies (qsa.h layout: K, tail count, K block IDs, the tail cells)

struct round_in {
    std::vector<uint32_t> body;
    std::vector<int32_t> offsets;
    int32_t rows = 0;
};

void add_row(round_in & r, const std::vector<int32_t> & blocks, int32_t depth_row) {
    r.offsets.push_back(int32_t(r.body.size()) * 4);
    const int32_t tail = (depth_row + 1) % qs::ratio;
    r.body.push_back(uint32_t(blocks.size()));
    r.body.push_back(uint32_t(tail));
    for (int32_t b : blocks) {
        r.body.push_back(uint32_t(b));
    }
    for (int32_t c = depth_row + 1 - tail; c <= depth_row; ++c) {
        r.body.push_back(uint32_t(c));
    }
}

void finish(round_in & r) {
    r.offsets.push_back(int32_t(r.body.size()) * 4);
    r.rows = int32_t(r.offsets.size()) - 1;
}

// ---------------------------------------------------------------------------------------------------------------
// CPU models

std::vector<uint32_t> distinct_below(const round_in & r, int32_t lo, bool & tail_bad) {
    std::set<uint32_t> s;
    tail_bad = false;
    const uint32_t lb = uint32_t(lo / qs::ratio);
    for (int32_t t = 0; t < r.rows; ++t) {
        const int32_t w0 = r.offsets[size_t(t)] / 4, w1 = r.offsets[size_t(t) + 1] / 4;
        const int32_t K = int32_t(r.body[size_t(w0)]);
        for (int32_t i = w0 + 2; i < w1; ++i) {
            const uint32_t v = r.body[size_t(i)];
            if (i < w0 + 2 + K) {
                if (v < lb) {
                    s.insert(v);
                }
            } else if (v < uint32_t(lo)) {
                tail_bad = true;
            }
        }
    }
    return std::vector<uint32_t>(s.begin(), s.end());
}

template <typename F> std::vector<uint32_t> map_body(const round_in & r, int32_t lo, bool ok, F slot_of) {
    std::vector<uint32_t> out(r.body.size());
    const uint32_t lb = uint32_t(lo / qs::ratio);
    for (int32_t t = 0; t < r.rows; ++t) {
        const int32_t w0 = r.offsets[size_t(t)] / 4, w1 = r.offsets[size_t(t) + 1] / 4;
        const int32_t K = int32_t(r.body[size_t(w0)]);
        for (int32_t i = w0; i < w1; ++i) {
            uint32_t v = r.body[size_t(i)];
            if (i >= w0 + 2 && i < w0 + 2 + K && v < lb) {
                v = ok ? slot_of(v) : lb;
            } else if (i >= w0 + 2 + K && v < uint32_t(lo)) {
                v = uint32_t(lo);
            }
            out[size_t(i)] = v;
        }
    }
    return out;
}

struct cpu_lru {
    int32_t S = 0;
    std::vector<int32_t> b2s, s2b;
    std::vector<uint8_t> ref;
    int32_t hand = 0;
    uint64_t hits = 0, misses = 0, evictions = 0;

    void init(int32_t slots, int32_t n_blocks) {
        S = slots;
        b2s.assign(size_t(n_blocks), -1);
        s2b.assign(size_t(slots), -1);
        ref.assign(size_t(slots), 0);
        hand = 0;
        hits = misses = evictions = 0;
    }
    void reset() {
        std::fill(b2s.begin(), b2s.end(), -1);
        std::fill(s2b.begin(), s2b.end(), -1);
        std::fill(ref.begin(), ref.end(), 0);
        hand = 0;
    }
    void invalidate_from(int32_t b0) {
        for (int32_t s = 0; s < S; ++s) {
            if (s2b[size_t(s)] >= b0) {
                b2s[size_t(s2b[size_t(s)])] = -1;
                s2b[size_t(s)] = -1;
                ref[size_t(s)] = 0;
            }
        }
    }
    // one round over the sorted distinct blocks: the misses and their slots (the one-slot-at-a-time clock)
    void round(const std::vector<uint32_t> & d, std::vector<int32_t> & mb, std::vector<int32_t> & ms) {
        std::vector<uint8_t> pinned(size_t(S), 0);
        mb.clear();
        ms.clear();
        for (uint32_t b : d) {
            const int32_t s = b2s[b];
            if (s >= 0) {
                pinned[size_t(s)] = 1;
                ref[size_t(s)] = 1;
                ++hits;
            } else {
                mb.push_back(int32_t(b));
            }
        }
        while (ms.size() < mb.size()) {
            const int32_t s = hand;
            hand = (hand + 1) % S;
            if (pinned[size_t(s)]) {
                continue;
            }
            if (ref[size_t(s)]) {
                ref[size_t(s)] = 0;
                continue;
            }
            ms.push_back(s);
            pinned[size_t(s)] = 1;
        }
        for (size_t j = 0; j < mb.size(); ++j) {
            const int32_t b = mb[j], v = ms[j];
            if (s2b[size_t(v)] >= 0) {
                b2s[size_t(s2b[size_t(v)])] = -1;
                ++evictions;
            }
            b2s[size_t(b)] = v;
            s2b[size_t(v)] = b;
            ref[size_t(v)] = 1;
        }
        misses += mb.size();
    }
};

// ---------------------------------------------------------------------------------------------------------------
// device verification: every block word (and tail cell) of every row reads the host history's bytes

struct verify_args {
    const uint32_t * body;
    const uint32_t * out_body;
    const int32_t * offsets;
    int32_t rows;
    int32_t lo;
    int32_t words;
    // BF16: the arenas' cell 0 (the launch reads cell c at arena + (c - lo)); Q8 when codes are set
    const uint16_t * arena_k;
    const uint16_t * arena_v;
    const uint16_t * host_k;
    const uint16_t * host_v;
    const int8_t * arena_qk;
    const int8_t * arena_qv;
    const int8_t * host_qk;
    const int8_t * host_qv;
    const uint16_t * arena_sk; // the layer's scale pointers (base + 4 o)
    const uint16_t * arena_sv;
    const uint16_t * host_sk;
    const uint16_t * host_sv;
    int32_t arena_scale_stride;
    unsigned long long * bad;   // [2] mismatching 16-byte words, words checked
};

__global__ void verify_kernel(verify_args a) {
    const int32_t i = static_cast<int32_t>(blockIdx.x);
    if (i >= a.words) {
        return;
    }
    int32_t t = 0;
    while (t + 1 < a.rows + 1 && a.offsets[t + 1] / 4 <= i) {
        ++t;
    }
    const int32_t w0 = a.offsets[t] / 4;
    const int32_t K = static_cast<int32_t>(a.body[w0]);
    const uint32_t orig = a.body[i], now = a.out_body[i];
    unsigned long long bad = 0, n = 0;
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    if (i < w0 + 2) {
        if (tid == 0) {
            bad += orig != now ? 1 : 0;
            ++n;
        }
    } else {
        const bool block = i < w0 + 2 + K;
        const int64_t cells = block ? qs::ratio : 1;
        const int64_t src_cell = block ? int64_t(orig) * qs::ratio : int64_t(orig);
        const int64_t dst_cell = (block ? int64_t(now) * qs::ratio : int64_t(now)) - a.lo;
        if (a.arena_qk == nullptr) {
            const int64_t words = cells * bf16_cell_bytes / 16;
            for (int64_t j = tid; j < words; j += blockDim.x) {
                const uint4 x = reinterpret_cast<const uint4 *>(a.host_k + src_cell * HD)[j];
                const uint4 y = reinterpret_cast<const uint4 *>(a.arena_k + dst_cell * HD)[j];
                const uint4 u = reinterpret_cast<const uint4 *>(a.host_v + src_cell * HD)[j];
                const uint4 v = reinterpret_cast<const uint4 *>(a.arena_v + dst_cell * HD)[j];
                bad += (x.x != y.x || x.y != y.y || x.z != y.z || x.w != y.w) ? 1 : 0;
                bad += (u.x != v.x || u.y != v.y || u.z != v.z || u.w != v.w) ? 1 : 0;
                n += 2;
            }
        } else {
            const int64_t words = cells * tier::q8_cell_bytes / 16;
            for (int64_t j = tid; j < words; j += blockDim.x) {
                const uint4 x = reinterpret_cast<const uint4 *>(a.host_qk + src_cell * tier::q8_cell_bytes)[j];
                const uint4 y = reinterpret_cast<const uint4 *>(a.arena_qk + dst_cell * tier::q8_cell_bytes)[j];
                const uint4 u = reinterpret_cast<const uint4 *>(a.host_qv + src_cell * tier::q8_cell_bytes)[j];
                const uint4 v = reinterpret_cast<const uint4 *>(a.arena_qv + dst_cell * tier::q8_cell_bytes)[j];
                bad += (x.x != y.x || x.y != y.y || x.z != y.z || x.w != y.w) ? 1 : 0;
                bad += (u.x != v.x || u.y != v.y || u.z != v.z || u.w != v.w) ? 1 : 0;
                n += 2;
            }
            for (int64_t j = tid; j < cells * tier::q8_cell_scales; j += blockDim.x) {
                const int64_t c = j / tier::q8_cell_scales, g = j % tier::q8_cell_scales;
                bad += a.host_sk[(src_cell + c) * host_scale_stride + g] !=
                               a.arena_sk[(dst_cell + c) * a.arena_scale_stride + g]
                           ? 1
                           : 0;
                bad += a.host_sv[(src_cell + c) * host_scale_stride + g] !=
                               a.arena_sv[(dst_cell + c) * a.arena_scale_stride + g]
                           ? 1
                           : 0;
                n += 2;
            }
        }
    }
    if (n > 0) {
        atomicAdd(&a.bad[1], n);
    }
    if (bad > 0) {
        atomicAdd(&a.bad[0], bad);
    }
}

// ---------------------------------------------------------------------------------------------------------------
// the world: one layer's host history (BF16 or Q8), its device arena (window W, then the cache or gather area)

struct world {
    bool q8 = false;
    int64_t n_cells = 0;
    cudaStream_t st = nullptr;
    // host history
    hbuf<uint16_t> * hk = nullptr;
    hbuf<uint16_t> * hv = nullptr;
    hbuf<int8_t> * hqk = nullptr;
    hbuf<int8_t> * hqv = nullptr;
    hbuf<uint16_t> * hsk = nullptr; // [cells][64]
    hbuf<uint16_t> * hsv = nullptr;
    // device arena: W window cells, then max(gather_cells, 4 max_cache_slots) cells
    int64_t arena_cells = 0;
    dbuf<uint16_t> * ak = nullptr;
    dbuf<uint16_t> * av = nullptr;
    dbuf<int8_t> * aqk = nullptr;
    dbuf<int8_t> * aqv = nullptr;
    dbuf<uint16_t> * ask = nullptr; // [arena cells][64]
    dbuf<uint16_t> * asv = nullptr;
    int32_t lo = -1; // the window's first cell (-1: not built)
    // remap scratch
    dbuf<uint32_t> * out_body = nullptr;
    dbuf<uint32_t> * body = nullptr;
    dbuf<int32_t> * offsets = nullptr;
    dbuf<int32_t> * list = nullptr;
    dbuf<int32_t> * slot = nullptr;
    dbuf<int32_t> * count = nullptr;
    dbuf<unsigned long long> * total = nullptr;
    dbuf<uint32_t> * err = nullptr;
    dbuf<unsigned long long> * bad = nullptr;
    // LRU
    dbuf<uint8_t> * lru_mem = nullptr;
    tier::lru_tables t;
    cpu_lru model;

    ~world() {
        delete hk; delete hv; delete hqk; delete hqv; delete hsk; delete hsv;
        delete ak; delete av; delete aqk; delete aqv; delete ask; delete asv;
        delete out_body; delete body; delete offsets; delete list; delete slot; delete count; delete total;
        delete err; delete bad; delete lru_mem;
        if (st != nullptr) {
            (void)cudaStreamDestroy(st);
        }
    }

    const uint16_t * sk() const { return hsk->p + 4 * scale_layer; }
    const uint16_t * sv() const { return hsv->p + 4 * scale_layer; }
    uint16_t * ask_l() const { return ask->p + 4 * scale_layer; }
    uint16_t * asv_l() const { return asv->p + 4 * scale_layer; }

    bool build(bool quant, int64_t cells, uint64_t seed) {
        q8 = quant;
        n_cells = cells;
        if (!cu(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking), "stream")) {
            return false;
        }
        const auto t0 = std::chrono::steady_clock::now();
        if (!q8) {
            hk = new hbuf<uint16_t>(size_t(cells) * HD);
            hv = new hbuf<uint16_t>(size_t(cells) * HD);
            if (hk->p == nullptr || hv->p == nullptr) {
                return false;
            }
            fill(hk->p, 0, cells * HD / 4, seed);
            fill(hv->p, 0, cells * HD / 4, seed ^ 0x5555u);
        } else {
            hqk = new hbuf<int8_t>(size_t(cells) * HD);
            hqv = new hbuf<int8_t>(size_t(cells) * HD);
            hsk = new hbuf<uint16_t>(size_t(cells) * host_scale_stride);
            hsv = new hbuf<uint16_t>(size_t(cells) * host_scale_stride);
            if (hqk->p == nullptr || hqv->p == nullptr || hsk->p == nullptr || hsv->p == nullptr) {
                return false;
            }
            fill(hqk->p, 0, cells * HD / 8, seed);
            fill(hqv->p, 0, cells * HD / 8, seed ^ 0x5555u);
            fill(hsk->p, 0, cells * host_scale_stride / 4, seed ^ 0xaaaau);
            fill(hsv->p, 0, cells * host_scale_stride / 4, seed ^ 0x3333u);
        }
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        const double mib = double(q8 ? cells * (2 * HD + 4 * host_scale_stride) : cells * 4 * HD) / 1048576.0;
        printf("kv-tier-lru-test: host history %s, %lld cells, %.0f MiB mapped pinned (filled in %.0f ms)\n",
               q8 ? "Q8 (codes + FP16 scale rows of 64)" : "BF16", (long long)cells, mib, ms);
        arena_cells = W + std::max<int64_t>(tier::gather_cells, int64_t(qs::ratio) * tier::max_cache_slots);
        if (!q8) {
            ak = new dbuf<uint16_t>(size_t(arena_cells) * HD);
            av = new dbuf<uint16_t>(size_t(arena_cells) * HD);
        } else {
            aqk = new dbuf<int8_t>(size_t(arena_cells) * HD);
            aqv = new dbuf<int8_t>(size_t(arena_cells) * HD);
            ask = new dbuf<uint16_t>(size_t(arena_cells) * host_scale_stride);
            asv = new dbuf<uint16_t>(size_t(arena_cells) * host_scale_stride);
        }
        out_body = new dbuf<uint32_t>(size_t(tier::max_body_words));
        body = new dbuf<uint32_t>(size_t(tier::max_body_words));
        offsets = new dbuf<int32_t>(size_t(qs::max_rows) + 1);
        list = new dbuf<int32_t>(size_t(tier::max_gather));
        slot = new dbuf<int32_t>(size_t(tier::max_gather));
        count = new dbuf<int32_t>(1);
        total = new dbuf<unsigned long long>(1);
        err = new dbuf<uint32_t>(1);
        bad = new dbuf<unsigned long long>(2);
        return g_failed == 0;
    }

    // the window: host cells lo .. lo + W - 1 into the arena's first W cells
    bool window(int32_t l) {
        lo = l;
        const int64_t n = std::min<int64_t>(W, n_cells - l);
        if (n <= 0) {
            return true;
        }
        if (!q8) {
            return cu(cudaMemcpyAsync(ak->p, hk->p + int64_t(l) * HD, size_t(n) * bf16_cell_bytes,
                                      cudaMemcpyHostToDevice, st), "window K") &&
                   cu(cudaMemcpyAsync(av->p, hv->p + int64_t(l) * HD, size_t(n) * bf16_cell_bytes,
                                      cudaMemcpyHostToDevice, st), "window V");
        }
        return cu(cudaMemcpyAsync(aqk->p, hqk->p + int64_t(l) * HD, size_t(n) * HD, cudaMemcpyHostToDevice, st),
                  "window K") &&
               cu(cudaMemcpyAsync(aqv->p, hqv->p + int64_t(l) * HD, size_t(n) * HD, cudaMemcpyHostToDevice, st),
                  "window V") &&
               cu(cudaMemcpyAsync(ask->p, hsk->p + int64_t(l) * host_scale_stride,
                                  size_t(n) * host_scale_stride * 2, cudaMemcpyHostToDevice, st), "window K scales") &&
               cu(cudaMemcpyAsync(asv->p, hsv->p + int64_t(l) * host_scale_stride,
                                  size_t(n) * host_scale_stride * 2, cudaMemcpyHostToDevice, st), "window V scales");
    }

    // rewrite host blocks b0 .. b1 - 1 (a new generation of history, after a rollback)
    void rewrite(int32_t b0, int32_t b1, uint64_t seed) {
        (void)cudaStreamSynchronize(st);
        const int64_t c0 = int64_t(b0) * qs::ratio, c1 = std::min<int64_t>(int64_t(b1) * qs::ratio, n_cells);
        if (c1 <= c0) {
            return;
        }
        if (!q8) {
            fill(hk->p + c0 * HD, c0 * HD / 4, (c1 - c0) * HD / 4, seed);
            fill(hv->p + c0 * HD, c0 * HD / 4, (c1 - c0) * HD / 4, seed ^ 0x5555u);
        } else {
            fill(hqk->p + c0 * HD, c0 * HD / 8, (c1 - c0) * HD / 8, seed);
            fill(hqv->p + c0 * HD, c0 * HD / 8, (c1 - c0) * HD / 8, seed ^ 0x5555u);
            fill(hsk->p + c0 * host_scale_stride, c0 * host_scale_stride / 4, (c1 - c0) * host_scale_stride / 4,
                 seed ^ 0xaaaau);
            fill(hsv->p + c0 * host_scale_stride, c0 * host_scale_stride / 4, (c1 - c0) * host_scale_stride / 4,
                 seed ^ 0x3333u);
        }
    }

    bool upload(const round_in & r) {
        return cu(cudaMemcpyAsync(body->p, r.body.data(), r.body.size() * 4, cudaMemcpyHostToDevice, st), "body") &&
               cu(cudaMemcpyAsync(offsets->p, r.offsets.data(), r.offsets.size() * 4, cudaMemcpyHostToDevice, st),
                  "offsets");
    }

    bool enable_lru(int32_t slots) {
        delete lru_mem;
        const int32_t nb = int32_t((n_cells + qs::ratio - 1) / qs::ratio);
        lru_mem = new dbuf<uint8_t>(size_t(tier::lru_table_bytes(slots, nb)));
        if (lru_mem->p == nullptr || !tier::lru_bind(lru_mem->p, slots, nb, t) || !tier::lru_reset(t, st) ||
            !tier::lru_reset_stats(t, st)) {
            return cu(cudaErrorInvalidValue, "LRU tables");
        }
        model.init(slots, nb);
        return true;
    }

    int32_t cache_base() const { return (lo + W) / qs::ratio; }

    // enqueue one round's remap and gather (no checks; the benchmark's form)
    bool enqueue_full(int32_t rows) {
        tier::remap_args r;
        r.body = body->p;
        r.offsets = offsets->p;
        r.rows = rows;
        r.lo = lo;
        r.base = cache_base();
        r.out_body = out_body->p;
        r.table = nullptr;
        r.list = list->p;
        r.count = count->p;
        r.total = total->p;
        r.err = err->p;
        r.err_bit = err_bit;
        tier::gather_args g;
        g.list = list->p;
        g.count = count->p;
        g.host_k = hk->p;
        g.host_v = hv->p;
        g.area_k = ak->p + int64_t(W) * HD;
        g.area_v = av->p + int64_t(W) * HD;
        return tier::remap(r, st) && tier::gather(g, st);
    }

    bool enqueue_lru_remap(int32_t rows) {
        tier::remap_lru_args r;
        r.body = body->p;
        r.offsets = offsets->p;
        r.rows = rows;
        r.lo = lo;
        r.base = cache_base();
        r.out_body = out_body->p;
        r.t = t;
        r.gather_block = list->p;
        r.gather_slot = slot->p;
        r.count = count->p;
        r.total = total->p;
        r.err = err->p;
        r.err_bit = err_bit;
        return tier::remap_lru(r, st);
    }

    bool enqueue_lru_gather() {
        if (!q8) {
            tier::gather_lru_args g;
            g.gather_block = list->p;
            g.gather_slot = slot->p;
            g.count = count->p;
            g.host_k = hk->p;
            g.host_v = hv->p;
            g.cache_k = ak->p + int64_t(W) * HD;
            g.cache_v = av->p + int64_t(W) * HD;
            return tier::gather_lru(g, st);
        }
        tier::gather_q8_args g;
        g.gather_block = list->p;
        g.gather_slot = slot->p;
        g.count = count->p;
        g.host_k = hqk->p;
        g.host_v = hqv->p;
        g.host_k_scale = sk();
        g.host_v_scale = sv();
        g.host_scale_stride = host_scale_stride;
        g.cache_k = aqk->p + int64_t(W) * HD;
        g.cache_v = aqv->p + int64_t(W) * HD;
        g.cache_k_scale = ask_l() + int64_t(W) * host_scale_stride;
        g.cache_v_scale = asv_l() + int64_t(W) * host_scale_stride;
        g.cache_scale_stride = host_scale_stride;
        return tier::gather_q8(g, st);
    }

    // every word of the round reads the host history (bitwise); returns the mismatching 16-byte words
    bool verify(const round_in & r, unsigned long long & bad_words, unsigned long long & words) {
        verify_args v{};
        v.body = body->p;
        v.out_body = out_body->p;
        v.offsets = offsets->p;
        v.rows = r.rows;
        v.lo = lo;
        v.words = int32_t(r.body.size());
        if (!q8) {
            v.arena_k = ak->p;
            v.arena_v = av->p;
            v.host_k = hk->p;
            v.host_v = hv->p;
        } else {
            v.arena_qk = aqk->p;
            v.arena_qv = aqv->p;
            v.host_qk = hqk->p;
            v.host_qv = hqv->p;
            v.arena_sk = ask_l();
            v.arena_sv = asv_l();
            v.host_sk = sk();
            v.host_sv = sv();
            v.arena_scale_stride = host_scale_stride;
        }
        v.bad = bad->p;
        if (!cu(cudaMemsetAsync(bad->p, 0, 16, st), "verify counters")) {
            return false;
        }
        verify_kernel<<<int32_t(r.body.size()), 128, 0, st>>>(v);
        if (!cu(cudaPeekAtLastError(), "verify launch") || !cu(cudaStreamSynchronize(st), "verify")) {
            return false;
        }
        const std::vector<unsigned long long> b = get(bad->p, 2);
        bad_words = b[0];
        words = b[1];
        return true;
    }
};

// ---------------------------------------------------------------------------------------------------------------
// selections

// a row of K distinct ascending blocks below n_vis: m of them from below lo / 4, the rest from the window's blocks
std::vector<int32_t> row_blocks(rng & r, int32_t n_vis, int32_t lo, int32_t K, const std::vector<int32_t> & pool,
                                double from_pool) {
    std::set<int32_t> s;
    const int32_t lb = lo / qs::ratio;
    K = std::min(K, n_vis);
    int32_t guard = 0;
    while (int32_t(s.size()) < K && guard++ < 100000) {
        const double u = r.unit();
        if (!pool.empty() && u < from_pool) {
            s.insert(pool[size_t(r.below(int64_t(pool.size())))]);
        } else if (u < from_pool + 0.08 && n_vis > lb) {
            s.insert(lb + int32_t(r.below(n_vis - lb))); // the window's blocks
        } else {
            s.insert(int32_t(r.below(lb > 0 ? lb : n_vis)));
        }
    }
    return std::vector<int32_t>(s.begin(), s.end());
}

round_in random_round(rng & r, int32_t rows, int32_t depth, int32_t lo, const std::vector<int32_t> & pool,
                      double from_pool, int32_t K = qs::top_blocks) {
    round_in x;
    for (int32_t t = 0; t < rows; ++t) {
        const int32_t q = depth + t, n_vis = (q + 1) / qs::ratio;
        add_row(x, row_blocks(r, n_vis, lo, K, pool, from_pool), q);
    }
    finish(x);
    return x;
}

// ---------------------------------------------------------------------------------------------------------------
// 1. remap (the shared-memory dedup)

void remap_round(world & w, const round_in & x, bool expect_ok, const std::string & what, int32_t & max_n) {
    bool tail_bad = false;
    const std::vector<uint32_t> d = distinct_below(x, w.lo, tail_bad);
    const bool ok = !tail_bad && int32_t(d.size()) <= tier::max_gather;
    const std::vector<uint32_t> want = map_body(x, w.lo, ok, [&](uint32_t v) {
        return uint32_t(w.cache_base() + int32_t(std::lower_bound(d.begin(), d.end(), v) - d.begin()));
    });
    if (!w.upload(x) || !cu(cudaMemsetAsync(w.err->p, 0, 4, w.st), "err") || !w.enqueue_full(x.rows) ||
        !cu(cudaStreamSynchronize(w.st), "remap round")) {
        check(false, what + ": launch");
        return;
    }
    const std::vector<uint32_t> out = get(w.out_body->p, x.body.size());
    const int32_t count = get(w.count->p, 1)[0];
    const uint32_t err = get(w.err->p, 1)[0];
    std::vector<int32_t> list = get(w.list->p, size_t(std::max(count, 1)));
    bool list_ok = count == (ok ? int32_t(d.size()) : 0);
    for (int32_t s = 0; s < count && list_ok; ++s) {
        list_ok = list[size_t(s)] == int32_t(d[size_t(s)]);
    }
    check(ok == expect_ok, what + ": expected " + (expect_ok ? "a remap" : "a refusal"));
    check(out == want, what + ": out_body");
    check(list_ok, what + ": list and count");
    check(err == (ok ? 0u : err_bit), what + ": error word");
    if (ok) {
        max_n = std::max(max_n, int32_t(d.size()));
        unsigned long long bad = 0, words = 0;
        check(w.verify(x, bad, words) && bad == 0 && words > 0, what + ": data (" + std::to_string(bad) + " bad)");
    }
}

void test_remap(world & w, rng & r, int32_t rounds) {
    int32_t max_n = 0;
    const int64_t c0 = g_checks, f0 = g_failed;
    // lo 0 (every cell in the window) and small depths
    for (int32_t depth : {3, 40, 700, 5000}) {
        w.window(0);
        remap_round(w, random_round(r, 1 + int32_t(r.below(8)), depth, 0, {}, 0.0), true, "lo 0", max_n);
    }
    for (int32_t i = 0; i < rounds; ++i) {
        const int32_t rows = 1 + i % qs::max_rows;
        const int32_t lo = int32_t(r.below((1000000 - 64) / 4)) * 4 + 4;
        const int32_t depth = lo + int32_t(r.below(W / 2));
        w.window(lo);
        std::vector<int32_t> pool;
        for (int32_t k = 0; k < 300; ++k) {
            pool.push_back(int32_t(r.below(lo / 4)));
        }
        remap_round(w, random_round(r, rows, depth, lo, pool, 0.5), true, "random round " + std::to_string(i),
                    max_n);
    }
    // a full round: 8 rows x 512 distinct blocks below lo (4,096 = max_gather), lo = 1,000,000
    {
        const int32_t lo = 1000000;
        w.window(lo);
        round_in x;
        std::set<int32_t> used;
        for (int32_t t = 0; t < qs::max_rows; ++t) {
            std::set<int32_t> s;
            while (s.size() < size_t(qs::top_blocks)) {
                const int32_t b = int32_t(r.below(lo / 4));
                if (used.insert(b).second) {
                    s.insert(b);
                }
            }
            add_row(x, std::vector<int32_t>(s.begin(), s.end()), lo + 100 + t);
        }
        finish(x);
        remap_round(w, x, true, "full round (4,096 distinct blocks, lo 1,000,000)", max_n);
    }
    // hash-collision patterns: strided block IDs (low bits equal) and a dense run
    for (int32_t stride : {8192, 65536 / 4, 1 << 15, 1}) {
        const int32_t lo = 1000000;
        w.window(lo);
        round_in x;
        for (int32_t t = 0; t < qs::max_rows; ++t) {
            std::vector<int32_t> b;
            for (int32_t k = 0; k < qs::top_blocks; ++k) {
                const int64_t v = (int64_t(t) * qs::top_blocks + k) * stride % (lo / 4);
                b.push_back(int32_t(v));
            }
            std::sort(b.begin(), b.end());
            b.erase(std::unique(b.begin(), b.end()), b.end());
            add_row(x, b, lo + 50 + t);
        }
        finish(x);
        remap_round(w, x, true, "collision pattern stride " + std::to_string(stride), max_n);
    }
    // refused: a tail cell below lo
    {
        const int32_t lo = 600000;
        w.window(lo);
        round_in x;
        add_row(x, {1, 2, 3, lo / 4 + 1}, lo - 2); // tail cells lo - 4 .. lo - 2: below the window
        finish(x);
        remap_round(w, x, false, "refused round (tail below lo)", max_n);
    }
    printf("kv-tier-lru-test: 1. remap (shared dedup, %d-entry table): %d random rounds B = 1 .. 8 at lo up to "
           "1,000,000, a full round, 4 collision patterns, a refusal; largest round %d distinct blocks; %lld checks, "
           "%lld failed\n",
           tier::dedup_entries, rounds, max_n, (long long)(g_checks - c0), (long long)(g_failed - f0));
}

// ---------------------------------------------------------------------------------------------------------------
// 2. LRU

struct lru_counts {
    int64_t rounds = 0, hits = 0, misses = 0, evictions = 0, invalidations = 0, resets = 0, wraps = 0;
    int64_t verified_words = 0;
};

// one LRU round, checked: tables against the CPU model, data against the host history
bool lru_round(world & w, const round_in & x, const std::string & what, lru_counts & n) {
    bool tail_bad = false;
    const std::vector<uint32_t> d = distinct_below(x, w.lo, tail_bad);
    const bool ok = !tail_bad && int32_t(d.size()) <= std::min(w.t.slots, tier::max_gather);
    std::vector<int32_t> mb, ms;
    const int32_t hand0 = w.model.hand;
    if (ok) {
        w.model.round(d, mb, ms);
    }
    const std::vector<uint32_t> want = map_body(x, w.lo, ok, [&](uint32_t v) {
        return uint32_t(w.cache_base() + w.model.b2s[v]);
    });
    if (!w.upload(x) || !cu(cudaMemsetAsync(w.err->p, 0, 4, w.st), "err") || !w.enqueue_lru_remap(x.rows) ||
        !w.enqueue_lru_gather() || !cu(cudaStreamSynchronize(w.st), "LRU round")) {
        check(false, what + ": launch");
        return false;
    }
    const std::vector<uint32_t> out = get(w.out_body->p, x.body.size());
    const int32_t count = get(w.count->p, 1)[0];
    const uint32_t err = get(w.err->p, 1)[0];
    const std::vector<int32_t> lb = get(w.list->p, size_t(std::max(count, 1)));
    const std::vector<int32_t> ls = get(w.slot->p, size_t(std::max(count, 1)));
    bool lists = count == int32_t(mb.size());
    for (int32_t j = 0; j < count && lists; ++j) {
        lists = lb[size_t(j)] == mb[size_t(j)] && ls[size_t(j)] == ms[size_t(j)];
    }
    const std::vector<int32_t> b2s = get(w.t.block_to_slot, size_t(w.t.n_blocks));
    const std::vector<int32_t> s2b = get(w.t.slot_to_block, size_t(w.t.slots));
    const std::vector<uint8_t> ref = get(w.t.slot_ref, size_t(w.t.slots));
    const int32_t hand = get(w.t.clock_hand, 1)[0];
    const std::vector<unsigned long long> st = get(w.t.stats, 3);
    check(ok, what + ": refused");
    check(err == 0u, what + ": error word");
    check(out == want, what + ": out_body");
    check(lists, what + ": gather list (" + std::to_string(count) + " vs " + std::to_string(mb.size()) + ")");
    check(b2s == w.model.b2s && s2b == w.model.s2b && ref == w.model.ref && hand == w.model.hand,
          what + ": tables");
    check(st[0] == w.model.hits && st[1] == w.model.misses && st[2] == w.model.evictions, what + ": counters");
    unsigned long long bad = 0, words = 0;
    check(w.verify(x, bad, words) && bad == 0 && words > 0, what + ": data (" + std::to_string(bad) + " bad)");
    n.verified_words += int64_t(words);
    ++n.rounds;
    n.wraps += ok && !ms.empty() && w.model.hand <= hand0 ? 1 : 0;
    return true;
}

void lru_invalidate(world & w, int32_t b0, lru_counts & n) {
    (void)tier::lru_invalidate_from(w.t, b0, w.st);
    w.model.invalidate_from(b0);
    ++n.invalidations;
}

void lru_reset(world & w, lru_counts & n) {
    (void)tier::lru_reset(w.t, w.st);
    w.model.reset();
    ++n.resets;
}

void test_lru(world & w, rng & r, int32_t slots, int32_t rounds, const char * label) {
    const int64_t c0 = g_checks, f0 = g_failed;
    if (!w.enable_lru(slots)) {
        return;
    }
    lru_counts n;
    int32_t lo = 400000;
    int32_t depth = lo + 100;
    w.window(lo);
    std::vector<int32_t> pool;
    for (int32_t k = 0; k < 3000; ++k) {
        pool.push_back(int32_t(r.below(lo / 4)));
    }
    uint64_t gen = 1;
    for (int32_t i = 0; i < rounds; ++i) {
        const int32_t rows = 1 + i % qs::max_rows;
        const int32_t kind = int32_t(i % 23);
        std::string what = std::string(label) + " round " + std::to_string(i);
        if (kind == 7) {
            // a rollback below the window: the window moves down, the cached blocks from its new start dropped,
            // and the history from there rewritten (a divergent continuation)
            const int32_t nlo = std::max(4, lo - int32_t(r.below(200000)) / 4 * 4);
            lru_invalidate(w, nlo / qs::ratio, n);
            w.rewrite(nlo / qs::ratio, int32_t(w.n_cells / qs::ratio), 0xbeef0000ull + gen++);
            lo = nlo;
            depth = lo + 50;
            w.window(lo);
            for (int32_t & b : pool) {
                b = int32_t(r.below(lo / 4));
            }
            what += " (after a rollback)";
        } else if (kind == 13) {
            // the window moves up (decode went on); nothing cached is dropped above the old start... except the
            // tier's own rule: invalidate from the new start (no cached block is there)
            lo = std::min(lo + 8192, 1000000);
            depth = lo + 50;
            lru_invalidate(w, lo / qs::ratio, n);
            w.window(lo);
        } else if (kind == 19 && i % 46 == 19) {
            lru_reset(w, n);
            what += " (after a reset)";
        }
        // the round: overlapping selections (hits), every 5th a full-turnover round of fresh blocks
        round_in x;
        if (i % 5 == 4) {
            std::set<int32_t> used;
            for (int32_t t = 0; t < rows; ++t) {
                std::set<int32_t> s;
                // (as many as the blocks below the window allow after a deep rollback)
                const int32_t K = std::min({qs::top_blocks, slots / qs::max_rows, lo / qs::ratio / rows - 1});
                while (int32_t(s.size()) < K) {
                    const int32_t b = int32_t(r.below(lo / 4));
                    if (used.insert(b).second) {
                        s.insert(b);
                    }
                }
                add_row(x, std::vector<int32_t>(s.begin(), s.end()), depth + t);
            }
            finish(x);
        } else {
            x = random_round(r, rows, depth, lo, pool, 0.85);
        }
        if (!lru_round(w, x, what, n)) {
            break;
        }
        // drift the pool: 10% fresh blocks a round
        for (int32_t k = 0; k < 300; ++k) {
            pool[size_t(r.below(int64_t(pool.size())))] = int32_t(r.below(lo / 4));
        }
    }
    printf("kv-tier-lru-test: 2. LRU %s, %d slots: %lld rounds B = 1 .. 8; hits %llu, misses %llu, evictions %llu; "
           "%lld clock wraps, %lld invalidations (rollbacks + window moves, history rewritten), %lld resets; %lld "
           "16-byte words verified; %lld checks, %lld failed\n",
           label, slots, (long long)n.rounds, (unsigned long long)w.model.hits, (unsigned long long)w.model.misses,
           (unsigned long long)w.model.evictions, (long long)n.wraps, (long long)n.invalidations,
           (long long)n.resets, (long long)n.verified_words, (long long)(g_checks - c0), (long long)(g_failed - f0));
}

// 3. 1M-cell stress: lo 1,000,000, 8 x 512 distinct blocks over the whole history a round, every round checked
void test_stress(world & w, rng & r, int32_t slots, int32_t rounds, const char * label) {
    const int64_t c0 = g_checks, f0 = g_failed;
    if (!w.enable_lru(slots)) {
        return;
    }
    const int32_t lo = 1000000;
    w.window(lo);
    lru_counts n;
    std::vector<int32_t> keep; // half of a round's blocks come back next round (hits next to fresh misses)
    for (int32_t i = 0; i < rounds; ++i) {
        round_in x;
        std::set<int32_t> used;
        std::vector<int32_t> next;
        for (int32_t t = 0; t < qs::max_rows; ++t) {
            std::set<int32_t> s;
            while (s.size() < size_t(qs::top_blocks)) {
                int32_t b = 0;
                if (!keep.empty() && r.below(2) == 0) {
                    b = keep[size_t(r.below(int64_t(keep.size())))];
                } else {
                    b = int32_t(r.below(lo / 4));
                }
                if (used.insert(b).second) {
                    s.insert(b);
                }
            }
            next.insert(next.end(), s.begin(), s.end());
            add_row(x, std::vector<int32_t>(s.begin(), s.end()), lo + 1000 + t);
        }
        finish(x);
        keep = next;
        if (!lru_round(w, x, std::string(label) + " 1M stress round " + std::to_string(i), n)) {
            break;
        }
    }
    printf("kv-tier-lru-test: 3. 1M-cell stress %s: %lld cells (%lld blocks), lo 1,000,000, %lld rounds of 4,096 "
           "distinct blocks (the dedup table's limit, no refusal), %d slots: hits %llu, misses %llu, evictions %llu; "
           "%lld checks, %lld failed\n",
           label, (long long)w.n_cells, (long long)(w.n_cells / qs::ratio), (long long)n.rounds, slots,
           (unsigned long long)w.model.hits, (unsigned long long)w.model.misses,
           (unsigned long long)w.model.evictions, (long long)(g_checks - c0), (long long)(g_failed - f0));
}

// ---------------------------------------------------------------------------------------------------------------
// 4. the decode-trace benchmark

struct trace {
    std::vector<round_in> steps;
    double overlap_mean = 0.0, overlap_min = 1.0, overlap_max = 0.0;
    int64_t below_blocks = 0; // distinct blocks below lo, summed over steps
};

// anchors (sink blocks and fixed needles), needle clusters that move now and then, a recency band in the window, and
// a drifting rest: 18 .. 40% of it replaced a step (75 .. 90% of the whole selection kept), a third of the fresh
// ones revisits
trace make_trace(rng & r, int32_t depth, int32_t lo, int32_t rows, int32_t steps) {
    trace tr;
    const int32_t lb = lo / qs::ratio;
    const int32_t K = qs::top_blocks;
    std::vector<int32_t> anchors;
    for (int32_t b = 0; b < 16; ++b) {
        anchors.push_back(b);
    }
    for (int32_t k = 0; k < 16; ++k) {
        anchors.push_back(int32_t(r.below(lb)));
    }
    std::vector<int32_t> clusters(8);
    for (int32_t & c : clusters) {
        c = int32_t(r.below(lb - 16));
    }
    std::vector<int32_t> recent_seen;
    std::set<int32_t> prev, rest;
    for (int32_t s = 0; s < steps; ++s) {
        const int32_t d = depth + s;
        if (s > 0 && s % 50 == 0) {
            clusters[size_t(r.below(8))] = int32_t(r.below(lb - 16));
        }
        std::set<int32_t> sel(anchors.begin(), anchors.end());
        for (int32_t c : clusters) {
            for (int32_t k = 0; k < 16; ++k) {
                sel.insert(c + k);
            }
        }
        for (int32_t k = 0; k < 48; ++k) { // the recency band: the window's newest blocks
            sel.insert(std::max(lb, (d + 1) / qs::ratio - 1 - k));
        }
        // the rest: keep 60 .. 82% of it, refill with fresh (a third revisits)
        const double replace = 0.18 + 0.22 * r.unit();
        std::vector<int32_t> keep;
        for (int32_t b : rest) {
            if (r.unit() >= replace) {
                keep.push_back(b);
            }
        }
        rest = std::set<int32_t>(keep.begin(), keep.end());
        int32_t guard = 0;
        while (int32_t(sel.size() + rest.size()) < K && guard++ < 100000) {
            int32_t b = 0;
            if (!recent_seen.empty() && r.unit() < 0.33) {
                b = recent_seen[size_t(r.below(int64_t(recent_seen.size())))];
            } else {
                b = int32_t(r.below(lb));
            }
            if (sel.count(b) == 0) {
                rest.insert(b);
            }
        }
        for (int32_t b : rest) {
            sel.insert(b);
            if (recent_seen.size() < 8192) {
                recent_seen.push_back(b);
            } else {
                recent_seen[size_t(r.below(8192))] = b;
            }
        }
        while (int32_t(sel.size()) > K) {
            sel.erase(std::prev(sel.end()));
        }
        if (s > 0) {
            int32_t same = 0;
            for (int32_t b : sel) {
                same += prev.count(b) != 0 ? 1 : 0;
            }
            const double o = double(same) / double(sel.size());
            tr.overlap_mean += o;
            tr.overlap_min = std::min(tr.overlap_min, o);
            tr.overlap_max = std::max(tr.overlap_max, o);
        }
        prev = sel;
        // the round: row 0 the trace's selection; rows 1 .. B - 1 swap ~5% of it for fresh blocks
        round_in x;
        std::set<int32_t> all;
        for (int32_t t = 0; t < rows; ++t) {
            std::set<int32_t> row = sel;
            if (t > 0) {
                std::vector<int32_t> v(row.begin(), row.end());
                for (int32_t k = 0; k < K / 20; ++k) {
                    v[size_t(r.below(int64_t(v.size())))] = int32_t(r.below(lb));
                }
                row = std::set<int32_t>(v.begin(), v.end());
            }
            for (int32_t b : row) {
                if (b < lb) {
                    all.insert(b);
                }
            }
            add_row(x, std::vector<int32_t>(row.begin(), row.end()), d + t);
        }
        finish(x);
        tr.below_blocks += int64_t(all.size());
        tr.steps.push_back(std::move(x));
    }
    tr.overlap_mean /= double(std::max(1, steps - 1));
    return tr;
}

struct bench_result {
    double mean_us = 0, p50_us = 0, p99_us = 0, remap_us = 0;
    double hit_rate = 0;
    int64_t blocks = 0, bytes = 0;
    int64_t bad = 0;
};

// mode 0: full gather (remap + gather), 1: LRU (remap_lru + gather_lru / gather_q8)
bench_result run_bench(world & w, const trace & tr, int32_t mode, int32_t slots) {
    bench_result b;
    const int32_t depth_lo = w.lo;
    if (mode == 1 && !w.enable_lru(slots)) {
        return b;
    }
    w.window(depth_lo);
    cu(cudaMemsetAsync(w.total->p, 0, 8, w.st), "total");
    cudaEvent_t e0, e1, e2;
    (void)cudaEventCreate(&e0);
    (void)cudaEventCreate(&e1);
    (void)cudaEventCreate(&e2);
    std::vector<double> lat, rem;
    for (const round_in & x : tr.steps) {
        w.upload(x);
        (void)cudaEventRecord(e0, w.st);
        if (mode == 0) {
            tier::remap_args r;
            r.body = w.body->p;
            r.offsets = w.offsets->p;
            r.rows = x.rows;
            r.lo = w.lo;
            r.base = w.cache_base();
            r.out_body = w.out_body->p;
            r.table = nullptr;
            r.list = w.list->p;
            r.count = w.count->p;
            r.total = w.total->p;
            r.err = w.err->p;
            r.err_bit = err_bit;
            (void)tier::remap(r, w.st);
            (void)cudaEventRecord(e1, w.st);
            tier::gather_args g;
            g.list = w.list->p;
            g.count = w.count->p;
            g.host_k = w.hk->p;
            g.host_v = w.hv->p;
            g.area_k = w.ak->p + int64_t(W) * HD;
            g.area_v = w.av->p + int64_t(W) * HD;
            (void)tier::gather(g, w.st);
        } else {
            w.enqueue_lru_remap(x.rows);
            (void)cudaEventRecord(e1, w.st);
            w.enqueue_lru_gather();
        }
        (void)cudaEventRecord(e2, w.st);
        (void)cudaEventSynchronize(e2);
        float ms = 0.0f, mr = 0.0f;
        (void)cudaEventElapsedTime(&ms, e0, e2);
        (void)cudaEventElapsedTime(&mr, e0, e1);
        lat.push_back(double(ms) * 1000.0);
        rem.push_back(double(mr) * 1000.0);
        unsigned long long bad = 0, words = 0; // outside the timing: every step's rows read the history, bitwise
        if (w.verify(x, bad, words)) {
            b.bad += int64_t(bad);
        } else {
            b.bad += 1;
        }
    }
    cu(cudaStreamSynchronize(w.st), "bench");
    (void)cudaEventDestroy(e0);
    (void)cudaEventDestroy(e1);
    (void)cudaEventDestroy(e2);
    const uint32_t err = get(w.err->p, 1)[0];
    b.bad += err != 0u ? 1 : 0;
    b.blocks = int64_t(get(w.total->p, 1)[0]);
    b.bytes = b.blocks * (w.q8 ? q8_block_bytes : bf16_block_bytes);
    if (mode == 1) {
        const std::vector<unsigned long long> st = get(w.t.stats, 3);
        b.hit_rate = st[0] + st[1] > 0 ? double(st[0]) / double(st[0] + st[1]) : 0.0;
    }
    // drop the first 5 steps (launch warm-up) from the latency statistics
    std::vector<double> l(lat.begin() + std::min<size_t>(5, lat.size()), lat.end());
    std::vector<double> rm(rem.begin() + std::min<size_t>(5, rem.size()), rem.end());
    for (double v : l) {
        b.mean_us += v;
    }
    for (double v : rm) {
        b.remap_us += v;
    }
    b.mean_us /= double(std::max<size_t>(1, l.size()));
    b.remap_us /= double(std::max<size_t>(1, rm.size()));
    std::sort(l.begin(), l.end());
    if (!l.empty()) {
        b.p50_us = l[l.size() / 2];
        b.p99_us = l[std::min(l.size() - 1, size_t(double(l.size()) * 0.99))];
    }
    return b;
}

void print_bench(const char * name, int32_t depth, int32_t rows, int32_t steps, const bench_result & b, bool lru) {
    char hit[32];
    if (lru) {
        snprintf(hit, sizeof(hit), "hit %5.1f%%", 100.0 * b.hit_rate);
    } else {
        snprintf(hit, sizeof(hit), "hit     - ");
    }
    printf("kv-tier-lru-test:   %-16s depth %7d B=%d: %s, PCIe %8.2f MiB (%6lld blocks, %7.1f KiB/step), step "
           "%7.1f us mean, %7.1f p50, %7.1f p99 (remap %6.1f us)%s\n",
           name, depth, rows, hit, double(b.bytes) / 1048576.0, (long long)b.blocks,
           double(b.bytes) / 1024.0 / double(steps), b.mean_us,
           b.p50_us, b.p99_us, b.remap_us, b.bad == 0 ? "" : " DATA MISMATCH");
    check(b.bad == 0, std::string(name) + " benchmark data");
}

} // namespace

int main(int argc, char ** argv) {
    const int device = argc >= 2 ? atoi(argv[1]) : 0;
    const std::string mode = argc >= 3 ? argv[2] : "all";
    const bool quick = mode == "quick";
    if (mode != "all" && !quick) {
        fprintf(stderr, "usage: fnfl-kv-tier-lru-test [DEVICE] [all|quick]\n");
        return 2;
    }
    if (!cu(cudaSetDevice(device), "device")) {
        return 1;
    }
    cudaDeviceProp prop{};
    (void)cudaGetDeviceProperties(&prop, device);
    printf("kv-tier-lru-test: device %d (%s), tier ceiling %d cells (%d blocks), dedup table %d entries (%d KiB "
           "shared), max_gather %d\n",
           device, prop.name, tier::max_tier_cells, tier::max_tier_blocks, tier::dedup_entries,
           tier::dedup_entries * 4 / 1024, tier::max_gather);
    const int64_t cells = tier::max_tier_cells;
    const int32_t steps = 500;
    const int32_t bench_slots = 6144;
    struct cfg {
        int32_t depth, rows;
    };
    const std::vector<cfg> cfgs = {{524288, 1}, {524288, 4}, {1040000, 1}, {1040000, 4}};
    std::vector<trace> traces;
    {
        rng r{424242};
        for (const cfg & c : cfgs) {
            const int32_t lo = (c.depth - W / 2) / 4 * 4;
            traces.push_back(make_trace(r, c.depth, lo, c.rows, steps));
        }
    }
    std::vector<bench_result> res_full, res_bf16, res_q8;
    // phase 1: the BF16 history
    {
        world w;
        if (!w.build(false, cells, 0x1234567ull)) {
            return 1;
        }
        rng r{20261207};
        test_remap(w, r, quick ? 60 : 300);
        test_lru(w, r, tier::max_gather, quick ? 120 : 400, "BF16");
        test_lru(w, r, 6144, quick ? 60 : 200, "BF16");
        test_stress(w, r, 6144, quick ? 10 : 40, "BF16");
        for (size_t i = 0; i < cfgs.size(); ++i) {
            w.window((cfgs[i].depth - W / 2) / 4 * 4);
            res_full.push_back(run_bench(w, traces[i], 0, bench_slots));
            w.window((cfgs[i].depth - W / 2) / 4 * 4);
            res_bf16.push_back(run_bench(w, traces[i], 1, bench_slots));
        }
    }
    // phase 2: the Q8 history
    {
        world w;
        if (!w.build(true, cells, 0x7654321ull)) {
            return 1;
        }
        rng r{20261208};
        test_lru(w, r, tier::max_gather, quick ? 120 : 400, "Q8");
        test_stress(w, r, 6144, quick ? 10 : 40, "Q8");
        for (size_t i = 0; i < cfgs.size(); ++i) {
            w.window((cfgs[i].depth - W / 2) / 4 * 4);
            res_q8.push_back(run_bench(w, traces[i], 1, bench_slots));
        }
    }
    printf("kv-tier-lru-test: 4. decode-trace benchmark: %d steps, window %d cells, LRU %d slots (%d cells) a layer; "
           "one layer's remap + gather a step, events, warm-up 5 steps dropped; every step's rows verified bitwise "
           "outside the timing\n",
           steps, W, bench_slots, bench_slots * qs::ratio);
    for (size_t i = 0; i < cfgs.size(); ++i) {
        const trace & tr = traces[i];
        printf("kv-tier-lru-test:  trace depth %d, B=%d: inter-step block overlap %.1f%% mean (%.1f .. %.1f%%), %.0f "
               "distinct blocks below the window a step\n",
               cfgs[i].depth, cfgs[i].rows, 100.0 * tr.overlap_mean, 100.0 * tr.overlap_min, 100.0 * tr.overlap_max,
               double(tr.below_blocks) / double(steps));
        print_bench("full-gather BF16", cfgs[i].depth, cfgs[i].rows, steps, res_full[i], false);
        print_bench("LRU BF16", cfgs[i].depth, cfgs[i].rows, steps, res_bf16[i], true);
        print_bench("LRU Q8", cfgs[i].depth, cfgs[i].rows, steps, res_q8[i], true);
        const double cut_bf16 = 1.0 - double(res_bf16[i].bytes) / double(std::max<int64_t>(1, res_full[i].bytes));
        const double cut_q8 = 1.0 - double(res_q8[i].bytes) / double(std::max<int64_t>(1, res_full[i].bytes));
        printf("kv-tier-lru-test:   PCIe bytes cut vs full gather: LRU BF16 %.1f%%, LRU Q8 %.1f%%; step latency "
               "LRU BF16 %.2fx, LRU Q8 %.2fx of the full gather's\n",
               100.0 * cut_bf16, 100.0 * cut_q8, res_bf16[i].mean_us / std::max(1e-9, res_full[i].mean_us),
               res_q8[i].mean_us / std::max(1e-9, res_full[i].mean_us));
    }
    printf("kv-tier-lru-test: %lld checks, %lld failed\n", (long long)g_checks, (long long)g_failed);
    printf("kv-tier-lru-test: %s\n", g_failed == 0 ? "PASS" : "FAILED");
    return g_failed == 0 ? 0 : 1;
}
