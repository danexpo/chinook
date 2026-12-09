#pragma once

// fn/xchg device side: the A3 sends, polls and resets (the protocol and its four steps are in xchg.h).

#include "fn/xchg/xchg.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace fn::xchg {

// polls of one spin-wait before it gives up and reports (at about 0.2-1 us a poll, 0.2-1 s)
constexpr uint32_t poll_budget = 1u << 20;

#ifdef FNFL_WAIT_STATS
// Diagnostic build only (off unless FNFL_WAIT_STATS is defined): per poll code (the err bit of a message), lane 0 of
// each polling warp counts its polls, the polls that found the payload not yet landed, the SM cycles it then spun
// and the longest spin. Each translation unit has its own counters; xchg.cu collects them (wait_stats_register).
namespace wait_stats_detail {
constexpr int32_t n_code = 32;
static __device__ unsigned long long g_wait[n_code][4]; // polls, polls that waited, cycles waited, max cycles

__device__ __forceinline__ void note(uint32_t code, bool waited, long long cycles) {
    if ((threadIdx.x & 31u) != 0u || code == 0u) {
        return;
    }
    const int32_t c = __ffs(static_cast<int32_t>(code)) - 1;
    atomicAdd(&g_wait[c][0], 1ull);
    if (waited) {
        atomicAdd(&g_wait[c][1], 1ull);
        atomicAdd(&g_wait[c][2], static_cast<unsigned long long>(cycles));
        atomicMax(&g_wait[c][3], static_cast<unsigned long long>(cycles));
    }
}

static void collect(int32_t dev, unsigned long long (*out)[4]) {
    int32_t prev = 0;
    cudaGetDevice(&prev);
    cudaSetDevice(dev);
    unsigned long long h[n_code][4] = {};
    if (cudaMemcpyFromSymbol(h, g_wait, sizeof h) == cudaSuccess) {
        for (int32_t i = 0; i < n_code; ++i) {
            out[i][0] += h[i][0];
            out[i][1] += h[i][1];
            out[i][2] += h[i][2];
            out[i][3] = h[i][3] > out[i][3] ? h[i][3] : out[i][3];
        }
    }
    cudaSetDevice(prev);
}

struct reg {
    reg() { wait_stats_register(&collect); }
};
static reg reg_inst;
} // namespace wait_stats_detail
#define FNFL_WAIT_NOTE(code, waited, cycles) ::fn::xchg::wait_stats_detail::note((code), (waited), (cycles))
#else
#define FNFL_WAIT_NOTE(code, waited, cycles) ((void)0)
#endif

// The payload rule: every NaN is sent as the canonical NaN, so no payload word equals the sentinel.
__device__ __forceinline__ uint32_t canonical(float v) {
    return v != v ? canonical_nan : __float_as_uint(v);
}

// FMS2 item 7: a joint X-A / X-F value's FP16 bits (xchg.h): round to nearest even; every NaN x16_nan; a finite value
// beyond FP16's range rounds to an infinity and sets over
__device__ __forceinline__ uint16_t x16_bits(float v, bool & over) {
    const uint16_t h = __half_as_ushort(__float2half_rn(v));
    over = over || ((h & 0x7fffu) == 0x7c00u && fabsf(v) <= 3.402823466e38f);
    return v != v ? x16_nan : h;
}

// all eight halves of a 16-byte group landed (none the sentinel half)
__device__ __forceinline__ bool landed16(uint4 v) {
    const uint32_t w[4] = {v.x, v.y, v.z, v.w};
    bool ok = true;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        ok = ok && (w[i] & 0xffffu) != x16_sentinel && (w[i] >> 16) != x16_sentinel;
    }
    return ok;
}

__device__ __forceinline__ bool landed(uint4 v, uint32_t sent = sentinel) {
    return v.x != sent && v.y != sent && v.z != sent && v.w != sent;
}

// one poll: a volatile 16-byte load (bypasses L1, so a later poll sees the peer's store)
__device__ __forceinline__ uint4 load_poll(const uint4 * p) {
#ifdef FNFL_HIP
    return fnfl_hip_load_u128_coherent(p);
#else
    uint4 v;
    asm volatile("ld.volatile.global.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(p)
                 : "memory");
    return v;
#endif
}

// Polls the N 16-byte words p[i] until none holds the sentinel sent; v[i] receives them. Each pass reloads only the
// words still pending. After poll_budget passes it ORs code into *err and returns with v holding what it last saw.
template <int N>
__device__ __forceinline__ void poll(const uint4 * const (&p)[N], uint4 (&v)[N], uint32_t * err, uint32_t code,
                                     uint32_t sent = sentinel) {
    uint32_t pending = (1u << N) - 1u;
#ifdef FNFL_WAIT_STATS
    long long t0 = 0;
#endif
    for (uint32_t n = 0;; ++n) {
#pragma unroll
        for (int i = 0; i < N; ++i) {
            if (pending >> i & 1u) {
                v[i] = load_poll(p[i]);
            }
        }
#pragma unroll
        for (int i = 0; i < N; ++i) {
            if (landed(v[i], sent)) {
                pending &= ~(1u << i);
            }
        }
        if (pending == 0u) {
#ifdef FNFL_WAIT_STATS
            FNFL_WAIT_NOTE(code, n > 0, n > 0 ? clock64() - t0 : 0);
#endif
            return;
        }
#ifdef FNFL_WAIT_STATS
        if (n == 0) {
            t0 = clock64();
        }
#endif
        if (n >= poll_budget) {
            atomicOr(err, code);
            return;
        }
    }
}

// FMS2 item 7: poll's form for 16-bit payloads, one 16-byte group (landed16)
__device__ __forceinline__ void poll16(const uint4 * p, uint4 & v, uint32_t * err, uint32_t code) {
#ifdef FNFL_WAIT_STATS
    long long t0 = 0;
#endif
    for (uint32_t n = 0;; ++n) {
        v = load_poll(p);
        if (landed16(v)) {
#ifdef FNFL_WAIT_STATS
            FNFL_WAIT_NOTE(code, n > 0, n > 0 ? clock64() - t0 : 0);
#endif
            return;
        }
#ifdef FNFL_WAIT_STATS
        if (n == 0) {
            t0 = clock64();
        }
#endif
        if (n >= poll_budget) {
            atomicOr(err, code);
            return;
        }
    }
}

// FMS2 item 5b: poll's form for groups of which only some words are payload: polls the N 16-byte words p[i] until no
// word j of group i with bit j of mask[i] set holds the sentinel (a group with mask 0 is not loaded). Returns 0, or
// after poll_budget passes the groups still pending (bit i: group i), for the caller to report in their lanes' words.
template <int N>
__device__ __forceinline__ uint32_t poll_masked(const uint4 * const (&p)[N], uint4 (&v)[N], const uint32_t (&mask)[N]) {
    uint32_t pending = 0u;
#pragma unroll
    for (int i = 0; i < N; ++i) {
        pending |= mask[i] != 0u ? 1u << i : 0u;
    }
    for (uint32_t n = 0; pending != 0u && n <= poll_budget; ++n) {
#pragma unroll
        for (int i = 0; i < N; ++i) {
            if (pending >> i & 1u) {
                v[i] = load_poll(p[i]);
            }
        }
#pragma unroll
        for (int i = 0; i < N; ++i) {
            const uint32_t m = mask[i];
            if (((m & 1u) == 0u || v[i].x != sentinel) && ((m & 2u) == 0u || v[i].y != sentinel) &&
                ((m & 4u) == 0u || v[i].z != sentinel) && ((m & 8u) == 0u || v[i].w != sentinel)) {
                pending &= ~(1u << i);
            }
        }
    }
    return pending;
}

// FMS2 item 5b: warp-collective send of n words (n <= 120) img[0 .. n-1] (shared memory, canonical bits) to words at ..
// at+n-1 of a 16-byte aligned payload: lane q stores the run's words of the payload's 16-byte group q of it (one
// 16-byte store for a whole group, an 8- or 4-byte store at the run's unaligned ends), to the peer and (if local is
// not null) this card's own copy. Every lane of the warp calls it with the same at and n.
__device__ __forceinline__ void put_words(uint32_t * local, uint32_t * peer, int32_t at, int32_t n,
                                          const uint32_t * img) {
    const int32_t off = at & 3;
    for (int32_t q = threadIdx.x % 32; 4 * q < off + n; q += 32) {
        const int32_t lo = max(4 * q, off) - 4 * q; // the run's words in group q: lo .. hi-1
        const int32_t hi = min(4 * q + 4, off + n) - 4 * q;
        if (lo >= hi) {
            continue;
        }
        const int32_t g0 = at - off + 4 * q; // the group's first word
        const int32_t i0 = 4 * q - off;      // img index of the group's first word
        if (lo == 0 && hi == 4) {
            const uint4 w = make_uint4(img[i0], img[i0 + 1], img[i0 + 2], img[i0 + 3]);
            *reinterpret_cast<uint4 *>(peer + g0) = w; // 16-byte aligned: g0 % 4 == 0 and the payload is aligned
            if (local != nullptr) {
                *reinterpret_cast<uint4 *>(local + g0) = w;
            }
        } else if (hi - lo == 2 && (lo & 1) == 0) {
            // 8-byte aligned (g0 + lo is even): one plain (weak) 8-byte store, as the uint4 one; a C++ uint2 store
            // was split into two words
            const uint32_t w0 = img[i0 + lo];
            const uint32_t w1 = img[i0 + lo + 1];
#ifdef FNFL_HIP
            const uint2 w = make_uint2(w0, w1);
            fnfl_hip_store_u64_coherent(peer + g0 + lo, w);
            if (local != nullptr) {
                fnfl_hip_store_u64_coherent(local + g0 + lo, w);
            }
#else
            asm volatile("st.global.v2.u32 [%0], {%1, %2};" ::"l"(peer + g0 + lo), "r"(w0), "r"(w1) : "memory");
            if (local != nullptr) {
                asm volatile("st.global.v2.u32 [%0], {%1, %2};" ::"l"(local + g0 + lo), "r"(w0), "r"(w1) : "memory");
            }
#endif
        } else { // a lone word or three: rolled, as the joint X-HC runs are even and never reach it
#pragma unroll 1
            for (int32_t i = lo; i < hi; ++i) {
                peer[g0 + i] = img[i0 + i];
                if (local != nullptr) {
                    local[g0 + i] = img[i0 + i];
                }
            }
        }
    }
}

// --fnfl-hc-packed: word j (0 .. 323: u rows, then the q rows) of stream s of row b in a region of the
// joint X-HC layout (xchg.h hcj_run_at; down block vb = 4 g + s holds rows 18 g .. 18 g + 17 of stream s)
__device__ __forceinline__ int32_t hcp_at(int32_t s, int32_t j, int32_t b) {
    return hcj_run_at((j / hcj_rows_block) * 4 + s, b) + j % hcj_rows_block;
}

// one poll of an 8-byte word pair (T-GREEDY), as load_poll
__device__ __forceinline__ uint2 load_poll2(const uint2 * p) {
#ifdef FNFL_HIP
    return fnfl_hip_load_u64_coherent(p);
#else
    uint2 v;
    asm volatile("ld.volatile.global.v2.u32 {%0, %1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(p) : "memory");
    return v;
#endif
}

// Polls the 8-byte pair *p until neither word holds the sentinel, as poll; returns what it last saw.
__device__ __forceinline__ uint2 poll2(const uint2 * p, uint32_t * err, uint32_t code) {
#ifdef FNFL_WAIT_STATS
    long long t0 = 0;
#endif
    for (uint32_t n = 0;; ++n) {
        const uint2 v = load_poll2(p);
        if (v.x != sentinel && v.y != sentinel) {
#ifdef FNFL_WAIT_STATS
            FNFL_WAIT_NOTE(code, n > 0, n > 0 ? clock64() - t0 : 0);
#endif
            return v;
        }
#ifdef FNFL_WAIT_STATS
        if (n == 0) {
            t0 = clock64();
        }
#endif
        if (n >= poll_budget) {
            atomicOr(err, code);
            return v;
        }
    }
}

// --fnfl-hc-packed: poll's form for N4 16-byte words and N2 8-byte pairs together
template <int N4, int N2>
__device__ __forceinline__ void poll_mixed(const uint4 * const (&p4)[N4], uint4 (&v4)[N4], const uint2 * const (&p2)[N2],
                                           uint2 (&v2)[N2], uint32_t * err, uint32_t code) {
    static_assert(N4 + N2 <= 32, "one pending bit a word");
    uint32_t pending = (N4 + N2 == 32) ? ~0u : (1u << (N4 + N2)) - 1u;
#ifdef FNFL_WAIT_STATS
    long long t0 = 0;
#endif
    for (uint32_t n = 0;; ++n) {
#pragma unroll
        for (int i = 0; i < N4; ++i) {
            if (pending >> i & 1u) {
                v4[i] = load_poll(p4[i]);
            }
        }
#pragma unroll
        for (int i = 0; i < N2; ++i) {
            if (pending >> (N4 + i) & 1u) {
                v2[i] = load_poll2(p2[i]);
            }
        }
#pragma unroll
        for (int i = 0; i < N4; ++i) {
            if (landed(v4[i])) {
                pending &= ~(1u << i);
            }
        }
#pragma unroll
        for (int i = 0; i < N2; ++i) {
            if (v2[i].x != sentinel && v2[i].y != sentinel) {
                pending &= ~(1u << (N4 + i));
            }
        }
        if (pending == 0u) {
#ifdef FNFL_WAIT_STATS
            FNFL_WAIT_NOTE(code, n > 0, n > 0 ? clock64() - t0 : 0);
#endif
            return;
        }
#ifdef FNFL_WAIT_STATS
        if (n == 0) {
            t0 = clock64();
        }
#endif
        if (n >= poll_budget) {
            atomicOr(err, code);
            return;
        }
    }
}

__device__ __forceinline__ void reset2(uint2 * p) {
    *p = make_uint2(sentinel, sentinel);
}

__device__ __forceinline__ void reset4(uint4 * p, uint32_t sent = sentinel) {
    *p = make_uint4(sent, sent, sent, sent);
}

// Warp-collective send of a run of len words (len <= 28) starting at word index base of a 16-byte aligned payload:
// lane lane0 + i holds word base + i (as canonical bits). Lane q stores the words of the payload's 16-byte group q of
// the run: one 16-byte store for a whole group, an 8- or 4-byte store at the run's unaligned ends, to the peer slot and
// (if local is not null) to this card's own copy. Every lane of the warp must call it with the same base, len and lane0.
__device__ __forceinline__ void put_run(uint32_t * local, uint32_t * peer, int32_t base, int32_t len, int32_t lane0,
                                        uint32_t bits) {
    const int32_t q = threadIdx.x % 32;
    const int32_t off = base & 3;
    uint32_t v[4];
#pragma unroll
    for (int32_t i = 0; i < 4; ++i) {
        const int32_t src = lane0 + 4 * q + i - off;
        v[i] = __shfl_sync(0xffffffffu, bits, src < 0 ? 0 : src > 31 ? 31 : src);
    }
    const int32_t lo = max(4 * q, off) - 4 * q; // the run's words in group q: lo .. hi-1
    const int32_t hi = min(4 * q + 4, off + len) - 4 * q;
    if (lo >= hi) {
        return;
    }
    const int32_t at = base - off + 4 * q; // the group's first word
    if (lo == 0 && hi == 4) {
        const uint4 w = make_uint4(v[0], v[1], v[2], v[3]);
        *reinterpret_cast<uint4 *>(peer + at) = w; // 16-byte aligned: at % 4 == 0 and the payload is aligned
        if (local != nullptr) {
            *reinterpret_cast<uint4 *>(local + at) = w;
        }
    } else if (hi - lo == 2 && (lo & 1) == 0) {
        const uint2 w = lo == 0 ? make_uint2(v[0], v[1]) : make_uint2(v[2], v[3]); // constant indices: no stack
        *reinterpret_cast<uint2 *>(peer + at + lo) = w; // 8-byte aligned: at + lo is even
        if (local != nullptr) {
            *reinterpret_cast<uint2 *>(local + at + lo) = w;
        }
    } else {
#pragma unroll
        for (int32_t i = 0; i < 4; ++i) {
            if (i >= lo && i < hi) {
                peer[at + i] = v[i];
                if (local != nullptr) {
                    local[at + i] = v[i];
                }
            }
        }
    }
}

// X-HC: a block's finished moments of stream s, rows j0 .. j0+n-1 of the 324 (u rows 0..319, then q rows 320..323),
// lane i holding row j0 + i, for one payload row (local_row and peer_row point at its word 0). Warp-collective.
__device__ __forceinline__ void put_hc_rows(uint32_t * local_row, uint32_t * peer_row, int32_t s, int32_t j0, int32_t n,
                                            uint32_t bits) {
    constexpr int32_t n_u = fn::n_hc_lowrank, u0 = 4, q0 = 4 + 4 * n_u; // the payload layout (xchg.h)
    const int32_t n_lo = j0 >= n_u ? 0 : min(n, n_u - j0);  // rows in the u part
    if (n_lo > 0) {
        put_run(local_row, peer_row, u0 + n_u * s + j0, n_lo, 0, bits);
    }
    if (n_lo < n) {
        put_run(local_row, peer_row, q0 + 4 * s + (j0 + n_lo - n_u), n - n_lo, n_lo, bits);
    }
}

// ---- X-HMIX (HC3): the mixed row in both forms; the slot's regions are xchg.h's hmix_layout ----

// Release (step 4): resets 16-byte group u (0 .. hmix_slot_u4 - 1) of a slot, both halves, to the sentinels (code
// words to code_sentinel). The resetter (hc_down) spreads u over its threads. The own half needs no reset for the
// protocol (it is never polled); resetting the whole slot keeps the resetter free of the card index.
constexpr int32_t hmix_slot_u4 = hmix_layout::slot_words / 4; // 3,360
__device__ __forceinline__ void hmix_reset_slot(float * slot, int32_t u) {
    uint4 * s4 = reinterpret_cast<uint4 *>(slot);
    if (u < hmix_layout::code_at / 4) {
        reset4(s4 + u);
    } else if (u < hmix_layout::scale_at / 4) {
        reset4(s4 + u, code_sentinel);
    } else if (u < hmix_slot_u4) {
        reset4(s4 + u);
    }
}

// Writes (step 1) of one run's codes and scales, row b, run j (0 .. 79) of the row, from the 8 lanes 8m .. 8m + 7 that
// hold it as act::quantize_run8 left it (lane i: codes 4i .. 4i + 3 packed, value 0 in the low byte; ds the same in
// all 8): lanes i % 4 == 0 gather four packed words and store 16 bytes; lane i == 0 stores {d, s} as canonical bits.
// To the peer's slot and (own not null) this card's own. Warp-collective: every lane of the warp calls it (the shuffles name the full
// mask); lanes whose run is not real pass real == false and store nothing.
__device__ __forceinline__ void hmix_put_run(float * own, float * peer, int32_t b, int32_t j, uint32_t packed,
                                             float2 ds, bool real) {
    const int32_t lane = static_cast<int32_t>(threadIdx.x % 32);
    uint32_t w[4];
#pragma unroll
    for (int32_t i = 0; i < 4; ++i) {
        w[i] = __shfl_sync(0xffffffffu, packed, (lane & ~3) + i);
    }
    if (!real) {
        return;
    }
    const int32_t i = lane & 7;
    if ((i & 3) == 0) {
        const int32_t at = hmix_layout::code_at + (b * hmix_layout::width + 32 * j) / 4 + i; // a code word, 16-aligned
        const uint4 v = make_uint4(w[0], w[1], w[2], w[3]);
        *reinterpret_cast<uint4 *>(reinterpret_cast<uint32_t *>(peer) + at) = v;
        if (own != nullptr) {
            *reinterpret_cast<uint4 *>(reinterpret_cast<uint32_t *>(own) + at) = v;
        }
    }
    if (i == 0) {
        const int32_t at = hmix_layout::scale_at + 2 * (b * hmix_layout::runs + j);
        const uint2 v = make_uint2(canonical(ds.x), canonical(ds.y));
        *reinterpret_cast<uint2 *>(reinterpret_cast<uint32_t *>(peer) + at) = v;
        if (own != nullptr) {
            *reinterpret_cast<uint2 *>(reinterpret_cast<uint32_t *>(own) + at) = v;
        }
    }
}

// Acquire (step 3) of run j of row b's codes and scales from this card's slot: c0, c1 the run's 32 codes, sc its
// {d, s}. Polls (volatile) when the run is in the peer's half, else plain loads of this card's own half (written by
// this card's hc_up, which stream order completed). err: err_poll_hmix after poll_budget passes.
__device__ __forceinline__ void hmix_run(const float * slot, int32_t peer_half, int32_t b, int32_t j, uint4 & c0,
                                         uint4 & c1, float2 & sc, uint32_t * err) {
    const uint4 * cp =
        reinterpret_cast<const uint4 *>(slot + hmix_layout::code_at) + (b * hmix_layout::width + 32 * j) / 16;
    const uint2 * sp = reinterpret_cast<const uint2 *>(slot + hmix_layout::scale_at) + b * hmix_layout::runs + j;
    if (j / (words_hmix / 32) == peer_half) {
        const uint4 * const pc[2] = {cp, cp + 1};
        uint4 v[2];
        poll<2>(pc, v, err, err_poll_hmix, code_sentinel);
        c0 = v[0];
        c1 = v[1];
        const uint2 s = poll2(sp, err, err_poll_hmix);
        sc = make_float2(__uint_as_float(s.x), __uint_as_float(s.y));
    } else {
        c0 = __ldg(cp);
        c1 = __ldg(cp + 1);
        const uint2 s = __ldg(sp);
        sc = make_float2(__uint_as_float(s.x), __uint_as_float(s.y));
    }
}

// Acquire (step 3) of the peer half's F32 words of rows 0 .. rows-1, for a launch that reads the F32 row through L1
// after its block barrier: thread t of n polls 16-byte groups t, t + n, ... and discards them.
__device__ __forceinline__ void hmix_acquire_f32(const float * slot, int32_t peer_half, int32_t rows, int32_t t,
                                                 int32_t n, uint32_t * err) {
    const uint4 * s4 = reinterpret_cast<const uint4 *>(slot);
    for (int32_t u = t; u < rows * (words_hmix / 4); u += n) {
        const int32_t b = u / (words_hmix / 4), i = u - b * (words_hmix / 4);
        const uint4 * const p[1] = {s4 + (b * hmix_layout::width + peer_half * words_hmix) / 4 + i};
        uint4 v[1];
        poll<1>(p, v, err, err_poll_hmix);
    }
}

// Acquire (step 3) of the peer half's int8 codes and {d, s} scales of rows 0 .. rows-1, for a stream consumer (such as
// the cached-TP host D2H copy) that reads those regions before gate_up polls them. Does not reset the slot.
__device__ __forceinline__ void hmix_acquire_act(const float * slot, int32_t peer_half, int32_t rows, int32_t t,
                                                 int32_t n, uint32_t * err) {
    constexpr int32_t code_half_u4  = words_hmix / 16;  // 80 uint4s per half-row
    constexpr int32_t scale_half_u4 = words_hmix / 64;  // 20 uint4s per half-row (40 float2s)
    const uint4 * c4  = reinterpret_cast<const uint4 *>(slot + hmix_layout::code_at);
    const uint4 * sc4 = reinterpret_cast<const uint4 *>(slot + hmix_layout::scale_at);
    for (int32_t u = t; u < rows * code_half_u4; u += n) {
        const int32_t b = u / code_half_u4, i = u - b * code_half_u4;
        const uint4 * const p[1] = {c4 + b * (hmix_layout::width / 16) + peer_half * code_half_u4 + i};
        uint4 v[1];
        poll<1>(p, v, err, err_poll_hmix, code_sentinel);
    }
    for (int32_t u = t; u < rows * scale_half_u4; u += n) {
        const int32_t b = u / scale_half_u4, i = u - b * scale_half_u4;
        const uint4 * const p[1] = {sc4 + b * (hmix_layout::runs / 2) + peer_half * scale_half_u4 + i};
        uint4 v[1];
        poll<1>(p, v, err, err_poll_hmix);
    }
}

} // namespace fn::xchg
