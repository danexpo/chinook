#include "fn/xchg/xchg.h"

#include "fn/xchg/xchg.cuh"

#include <cuda_runtime.h>

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#ifdef FNFL_WAIT_STATS
#include <chrono>
#include <string>
#include <thread>
#endif

namespace fn::xchg {
namespace {

// every message's slots_of(m) slots, in msg order
constexpr int64_t words_before(int32_t m) {
    int64_t at = 0;
    for (int32_t i = 0; i < m; ++i) {
        at += int64_t(slots_of(static_cast<msg>(i))) * slot_words(static_cast<msg>(i));
    }
    return at;
}
constexpr int64_t card_words = words_before(n_msg);

bool cuda_ok(cudaError_t e, const char * what) {
    if (e != cudaSuccess) {
        fprintf(stderr, "xchg: %s: %s\n", what, cudaGetErrorString(e));
        return false;
    }
    return true;
}

// sets the current device and restores the previous one when it goes out of scope
struct device_scope {
    int prev = 0;
    bool ok = false;

    explicit device_scope(int32_t dev) { ok = cudaGetDevice(&prev) == cudaSuccess && cudaSetDevice(dev) == cudaSuccess; }

    ~device_scope() { (void) cudaSetDevice(prev); }

    device_scope(const device_scope &) = delete;
    device_scope & operator=(const device_scope &) = delete;
};

} // namespace

namespace {

constexpr int32_t max_peer_devs = 16;
std::atomic<uint16_t> g_peer_enabled[max_peer_devs]{};
std::atomic<uint16_t> g_peer_host_staged[max_peer_devs]{};

bool peer_pair_in_range(int32_t dev0, int32_t dev1) {
    return dev0 >= 0 && dev0 < max_peer_devs && dev1 >= 0 && dev1 < max_peer_devs;
}

bool peer_pair_is_set(const std::atomic<uint16_t> (&tab)[max_peer_devs], int32_t dev0, int32_t dev1) {
    if (!peer_pair_in_range(dev0, dev1)) {
        return false;
    }
    const uint16_t b0 = static_cast<uint16_t>(1u << dev1);
    const uint16_t b1 = static_cast<uint16_t>(1u << dev0);
    return (tab[dev0].load(std::memory_order_acquire) & b0) != 0 &&
           (tab[dev1].load(std::memory_order_acquire) & b1) != 0;
}

void peer_pair_mark(std::atomic<uint16_t> (&tab)[max_peer_devs], int32_t dev0, int32_t dev1) {
    if (!peer_pair_in_range(dev0, dev1)) {
        return;
    }
    tab[dev0].fetch_or(static_cast<uint16_t>(1u << dev1), std::memory_order_release);
    tab[dev1].fetch_or(static_cast<uint16_t>(1u << dev0), std::memory_order_release);
}

bool xchg_force_host_ar() {
    const char * e = std::getenv("FNFL_XCHG_HOST_AR");
    return e != nullptr && e[0] != '\0' && std::strcmp(e, "0") != 0;
}

} // namespace

bool peer_is_host_staged(int32_t dev0, int32_t dev1) {
    if (dev0 == dev1) {
        return false;
    }
    if (xchg_force_host_ar()) {
        return true;
    }
    if (peer_pair_is_set(g_peer_host_staged, dev0, dev1)) {
        return true;
    }
    int can01 = 0, can10 = 0;
    if (cudaDeviceCanAccessPeer(&can01, dev0, dev1) != cudaSuccess ||
        cudaDeviceCanAccessPeer(&can10, dev1, dev0) != cudaSuccess) {
        (void) cudaGetLastError();
        return true;
    }
    return !(can01 && can10);
}

bool enable_peer_access(int32_t dev0, int32_t dev1) {
    // PRD1 (TTTSBS): the directed pairs this process enabled. Peer access is the driver's per-process state, so the
    // record mirrors it; a repeat makes no CUDA call (cudaDeviceEnablePeerAccess's "already enabled" is an API error
    // that compute-sanitizer memcheck reports). When GPUs lack P2P (e.g. consumer GeForce RTX 3090/4090 without NVLink),
    // mark the pair host-staged so rings/joint_rings allocate in mapped pinned host memory instead of failing.
    if (peer_pair_is_set(g_peer_enabled, dev0, dev1)) {
        return true;
    }
    if (dev0 != dev1 && xchg_force_host_ar()) {
        peer_pair_mark(g_peer_host_staged, dev0, dev1);
        peer_pair_mark(g_peer_enabled, dev0, dev1);
        fprintf(stderr, "xchg: devices %d and %d: rings forced to mapped pinned host memory (FNFL_XCHG_HOST_AR)\n",
                dev0, dev1);
        return true;
    }
    const int32_t dev[2] = {dev0, dev1};
    bool host_fallback = false;
    for (int32_t c = 0; c < 2 && !host_fallback; ++c) {
        int can = 0;
        if (!cuda_ok(cudaDeviceCanAccessPeer(&can, dev[c], dev[1 - c]), "cudaDeviceCanAccessPeer")) {
            return false;
        }
        if (can == 0) {
            host_fallback = true;
            break;
        }
        device_scope ds(dev[c]);
        if (!ds.ok) {
            return cuda_ok(cudaGetLastError(), "cudaSetDevice");
        }
        const cudaError_t e = cudaDeviceEnablePeerAccess(dev[1 - c], 0);
        if (e == cudaErrorPeerAccessAlreadyEnabled) {
            (void) cudaGetLastError(); // clears the sticky-free error state; peer access is on
        } else if (e != cudaSuccess) {
            fprintf(stderr, "xchg: cudaDeviceEnablePeerAccess(%d -> %d) failed (%s): falling back to mapped host memory\n",
                    dev[c], dev[1 - c], cudaGetErrorString(e));
            (void) cudaGetLastError();
            if (!peer_pair_in_range(dev0, dev1)) {
                return false;
            }
            host_fallback = true;
        }
    }
    if (host_fallback) {
        peer_pair_mark(g_peer_host_staged, dev0, dev1);
        peer_pair_mark(g_peer_enabled, dev0, dev1);
        fprintf(stderr, "xchg: devices %d and %d have no GPU peer access: rings use mapped pinned host memory\n",
                dev0, dev1);
        return true;
    }
    peer_pair_mark(g_peer_enabled, dev0, dev1);
    return true;
}

int64_t rings_card_bytes() {
    return card_words * int64_t(sizeof(float)) + int64_t(sizeof(uint32_t));
}

rings::rings(int32_t dev0, int32_t dev1) {
    dev_[0] = dev0;
    dev_[1] = dev1;
    host_staged_ = dev0 != dev1 && peer_is_host_staged(dev0, dev1);
    bool ok = true;
    for (int32_t c = 0; c < 2 && ok; ++c) {
        device_scope ds(dev_[c]);
        if (host_staged_) {
            const unsigned fl = cudaHostAllocPortable | cudaHostAllocMapped;
            void * dv_b = nullptr, * dv_e = nullptr;
            ok = ds.ok &&
                 cuda_ok(cudaHostAlloc(&buf_[c], size_t(card_words) * sizeof(float), fl), "cudaHostAlloc rings") &&
                 cuda_ok(cudaHostAlloc(&err_[c], sizeof(uint32_t), fl), "cudaHostAlloc err") &&
                 cuda_ok(cudaHostGetDevicePointer(&dv_b, buf_[c], 0), "rings host view") &&
                 cuda_ok(cudaHostGetDevicePointer(&dv_e, err_[c], 0), "err host view") &&
                 dv_b == buf_[c] && dv_e == err_[c];
        } else {
#ifdef FNFL_HIP
            ok = ds.ok &&
                 cuda_ok(hipExtMallocWithFlags(reinterpret_cast<void **>(&buf_[c]), size_t(card_words) * sizeof(float),
                                               hipDeviceMallocUncached), "hipExtMalloc rings") &&
                 cuda_ok(hipExtMallocWithFlags(reinterpret_cast<void **>(&err_[c]), sizeof(uint32_t),
                                               hipDeviceMallocUncached), "hipExtMalloc err");
#else
            ok = ds.ok && cuda_ok(cudaMalloc(&buf_[c], size_t(card_words) * sizeof(float)), "cudaMalloc rings") &&
                 cuda_ok(cudaMalloc(&err_[c], sizeof(uint32_t)), "cudaMalloc err");
#endif
        }
        if (ok && !host_staged_ && dev_[0] != dev_[1] && hmix_host_enabled()) { // one device: one stream, the landing would deadlock
            ok = cuda_ok(cudaHostAlloc(&hbuf_[c], size_t(n_slot) * slot_bytes(msg::hmix),
                                       cudaHostAllocPortable | cudaHostAllocMapped),
                         "cudaHostAlloc hmix");
        }
        if (ok && !host_staged_ && dev_[0] != dev_[1] && hc_host_enabled()) {
            ok = cuda_ok(cudaHostAlloc(&hcbuf_[c], size_t(n_slot) * hc_own_at * sizeof(float),
                                       cudaHostAllocPortable | cudaHostAllocMapped),
                         "cudaHostAlloc hc");
        }
    }
    ok_ = ok && reset_all();
}

rings::rings(int32_t dev0, int32_t dev1, float * const buf[2], uint32_t * const err[2]) {
    dev_[0] = dev0;
    dev_[1] = dev1;
    owns_ = false;
    host_staged_ = dev0 != dev1 && peer_is_host_staged(dev0, dev1);
    for (int32_t c = 0; c < 2; ++c) {
        buf_[c] = buf[c];
        err_[c] = err[c];
    }
    bool ok = buf_[0] != nullptr && buf_[1] != nullptr && err_[0] != nullptr && err_[1] != nullptr;
    // the host routes' slots are the view's own (pinned host memory, freed by the view): a joint round's lanes take
    // --fnfl-hmix-route host and --fnfl-hc-route host like the lone ring (fn/model/layer.cpp hc_joint)
    for (int32_t c = 0; c < 2 && ok && !host_staged_ && dev_[0] != dev_[1]; ++c) {
        device_scope ds(dev_[c]);
        if (hmix_host_enabled()) {
            ok = ds.ok && cuda_ok(cudaHostAlloc(&hbuf_[c], size_t(n_slot) * slot_bytes(msg::hmix),
                                                cudaHostAllocPortable | cudaHostAllocMapped),
                                  "cudaHostAlloc hmix (view)");
        }
        if (ok && hc_host_enabled()) {
            ok = ds.ok && cuda_ok(cudaHostAlloc(&hcbuf_[c], size_t(n_slot) * hc_own_at * sizeof(float),
                                                cudaHostAllocPortable | cudaHostAllocMapped),
                                  "cudaHostAlloc hc (view)");
        }
    }
    ok_ = ok;
}

rings::~rings() {
    for (int32_t c = 0; c < 2; ++c) {
        if (buf_[c] == nullptr && err_[c] == nullptr && hbuf_[c] == nullptr && hcbuf_[c] == nullptr) {
            continue;
        }
        device_scope ds(dev_[c]);
        if (owns_ && buf_[c] != nullptr) {
            if (host_staged_) {
                (void) cudaFreeHost(buf_[c]);
            } else {
                (void) cudaFree(buf_[c]);
            }
        }
        if (owns_ && err_[c] != nullptr) {
            if (host_staged_) {
                (void) cudaFreeHost(err_[c]);
            } else {
                (void) cudaFree(err_[c]);
            }
        }
        if (hbuf_[c] != nullptr) { // a view's host slots are its own
            (void) cudaFreeHost(hbuf_[c]);
        }
        if (hcbuf_[c] != nullptr) {
            (void) cudaFreeHost(hcbuf_[c]);
        }
    }
}

float * rings::host_hmix(int32_t card, int32_t s) const {
    if (card < 0 || card > 1 || s < 0 || s >= n_slot || hbuf_[card] == nullptr) {
        return nullptr;
    }
    return hbuf_[card] + int64_t(s) * slot_words(msg::hmix);
}

float * rings::host_hc(int32_t card, int32_t s) const {
    if (card < 0 || card > 1 || s < 0 || s >= n_slot || hcbuf_[card] == nullptr) {
        return nullptr;
    }
    return hcbuf_[card] + int64_t(s) * hc_own_at;
}

float * rings::slot(int32_t card, msg m, int32_t s) const {
    if (card < 0 || card > 1 || s < 0 || s >= slots_of(m) || buf_[card] == nullptr) {
        return nullptr;
    }
    return buf_[card] + words_before(static_cast<int32_t>(m)) + int64_t(s) * slot_words(m);
}

bool rings::reset_all() const {
    for (int32_t c = 0; c < 2; ++c) {
        device_scope ds(dev_[c]);
        if (!ds.ok || buf_[c] == nullptr || err_[c] == nullptr) {
            return false;
        }
        if (host_staged_) {
            std::memset(buf_[c], 0xff, size_t(card_words) * sizeof(float));
            *err_[c] = 0u;
            for (int32_t s = 0; s < n_slot; ++s) {
                std::memset(slot(c, msg::hmix, s) + hmix_layout::code_at, 0x80,
                            size_t(hmix_layout::code_words) * sizeof(float));
            }
        } else {
            if (!cuda_ok(cudaMemset(buf_[c], 0xff, size_t(card_words) * sizeof(float)), "prefill") ||
                !cuda_ok(cudaMemset(err_[c], 0, sizeof(uint32_t)), "err clear")) {
                return false;
            }
            // X-HMIX's code words have their own sentinel (HC3): 0x80 bytes
            for (int32_t s = 0; s < n_slot; ++s) {
                if (!cuda_ok(cudaMemset(slot(c, msg::hmix, s) + hmix_layout::code_at, 0x80,
                                        size_t(hmix_layout::code_words) * sizeof(float)),
                             "prefill codes")) {
                    return false;
                }
                if (float * h = host_hc(c, s); h != nullptr) {
                    std::memset(h, 0xff, size_t(hc_own_at) * sizeof(float));
                }
                if (float * h = host_hmix(c, s); h != nullptr) {
                    std::memset(h, 0xff, size_t(slot_bytes(msg::hmix)));
                    std::memset(h + hmix_layout::code_at, 0x80, size_t(hmix_layout::code_words) * sizeof(float));
                }
            }
        }
        if (!cuda_ok(cudaDeviceSynchronize(), "prefill sync")) {
            return false;
        }
    }
    return true;
}

bool rings::read_err(int32_t card, uint32_t & out) const {
    out = ~0u;
    if (card < 0 || card > 1 || err_[card] == nullptr) {
        return false;
    }
    if (host_staged_) {
        // Callers drain both devices before read_err(); volatile prevents host compiler caching.
        out = *static_cast<const volatile uint32_t *>(err_[card]);
        return true;
    }
    device_scope ds(dev_[card]);
    return ds.ok && cuda_ok(cudaMemcpy(&out, err_[card], sizeof(out), cudaMemcpyDeviceToHost), "read err");
}

// ---- FMU2: the joint round's exchange memory ----

namespace {

constexpr int64_t joint_slot_words = int64_t(joint_rows) * words_half;
// a card's buffer: the lane rings, then X-A's slots, then X-F's
constexpr int64_t joint_card_words = max_lanes * card_words + 2 * n_slot * joint_slot_words;
constexpr int32_t joint_err_words = max_lanes + 1;
static_assert(card_words % 4 == 0 && joint_slot_words % 4 == 0, "lane rings and joint slots stay 16-byte aligned");

} // namespace

int64_t joint_rings::lane_floats() {
    return card_words;
}

int64_t joint_rings_card_bytes() {
    return joint_card_words * int64_t(sizeof(float)) + joint_err_words * int64_t(sizeof(uint32_t));
}

joint_rings::joint_rings(int32_t dev0, int32_t dev1) {
    dev_[0] = dev0;
    dev_[1] = dev1;
    host_staged_ = dev0 != dev1 && peer_is_host_staged(dev0, dev1);
    bool ok = true;
    for (int32_t c = 0; c < 2 && ok; ++c) {
        device_scope ds(dev_[c]);
        if (host_staged_) {
            const unsigned fl = cudaHostAllocPortable | cudaHostAllocMapped;
            void * dv_b = nullptr, * dv_e = nullptr;
            ok = ds.ok &&
                 cuda_ok(cudaHostAlloc(&buf_[c], size_t(joint_card_words) * sizeof(float), fl),
                         "cudaHostAlloc joint") &&
                 cuda_ok(cudaHostAlloc(&err_[c], size_t(joint_err_words) * sizeof(uint32_t), fl),
                         "cudaHostAlloc joint err") &&
                 cuda_ok(cudaHostGetDevicePointer(&dv_b, buf_[c], 0), "joint host view") &&
                 cuda_ok(cudaHostGetDevicePointer(&dv_e, err_[c], 0), "joint err host view") &&
                 dv_b == buf_[c] && dv_e == err_[c];
        } else {
#ifdef FNFL_HIP
            ok = ds.ok &&
                 cuda_ok(hipExtMallocWithFlags(reinterpret_cast<void **>(&buf_[c]),
                                               size_t(joint_card_words) * sizeof(float), hipDeviceMallocUncached),
                         "hipExtMalloc joint") &&
                 cuda_ok(hipExtMallocWithFlags(reinterpret_cast<void **>(&err_[c]),
                                               size_t(joint_err_words) * sizeof(uint32_t), hipDeviceMallocUncached),
                         "hipExtMalloc joint err");
#else
            ok = ds.ok && cuda_ok(cudaMalloc(&buf_[c], size_t(joint_card_words) * sizeof(float)), "cudaMalloc joint") &&
                 cuda_ok(cudaMalloc(&err_[c], size_t(joint_err_words) * sizeof(uint32_t)), "cudaMalloc joint err");
#endif
        }
        // --fnfl-hmix-route host: the joint X-A and X-F slots in pinned host memory too (slot() hands them out), so
        // the lanes' destination halves (2 .. 20 rows) stay off the collapsing peer link
        if (ok && !host_staged_ && dev_[0] != dev_[1] && hmix_host_enabled()) {
            ok = cuda_ok(cudaHostAlloc(&hbuf_[c], size_t(2 * n_slot * joint_slot_words) * sizeof(float),
                                       cudaHostAllocPortable | cudaHostAllocMapped),
                         "cudaHostAlloc joint X-A/X-F");
        }
    }
    for (int32_t u = 0; u < max_lanes && ok; ++u) {
        float * const b[2] = {buf_[0] + u * card_words, buf_[1] + u * card_words};
        uint32_t * const e[2] = {err_[0] + u, err_[1] + u};
        lane_[u] = std::make_unique<rings>(dev_[0], dev_[1], b, e);
        ok = lane_[u]->ok();
    }
    ok_ = ok && reset_all();
}

joint_rings::~joint_rings() {
    for (int32_t u = 0; u < max_lanes; ++u) {
        lane_[u].reset();
    }
    for (int32_t c = 0; c < 2; ++c) {
        if (buf_[c] == nullptr && err_[c] == nullptr) {
            continue;
        }
        device_scope ds(dev_[c]);
        if (buf_[c] != nullptr) {
            if (host_staged_) {
                (void) cudaFreeHost(buf_[c]);
            } else {
                (void) cudaFree(buf_[c]);
            }
        }
        if (err_[c] != nullptr) {
            if (host_staged_) {
                (void) cudaFreeHost(err_[c]);
            } else {
                (void) cudaFree(err_[c]);
            }
        }
        if (hbuf_[c] != nullptr) {
            (void) cudaFreeHost(hbuf_[c]);
        }
    }
}

float * joint_rings::slot(int32_t card, msg m, int32_t s) const {
    if (card < 0 || card > 1 || (m != msg::a && m != msg::f) || s < 0 || s >= n_slot || buf_[card] == nullptr) {
        return nullptr;
    }
    const int64_t at = ((m == msg::f ? n_slot : 0) + s) * joint_slot_words;
    return hbuf_[card] != nullptr ? hbuf_[card] + at : buf_[card] + max_lanes * card_words + at;
}

bool joint_rings::reset_all() const {
    for (int32_t c = 0; c < 2; ++c) {
        device_scope ds(dev_[c]);
        if (!ds.ok || buf_[c] == nullptr || err_[c] == nullptr) {
            return false;
        }
        if (host_staged_) {
            std::memset(buf_[c] + max_lanes * card_words, 0xff,
                        size_t(2 * n_slot * joint_slot_words) * sizeof(float));
            std::memset(err_[c], 0, size_t(joint_err_words) * sizeof(uint32_t));
        } else {
            if (!cuda_ok(cudaMemset(buf_[c] + max_lanes * card_words, 0xff,
                                    size_t(2 * n_slot * joint_slot_words) * sizeof(float)),
                         "joint prefill") ||
                !cuda_ok(cudaMemset(err_[c], 0, size_t(joint_err_words) * sizeof(uint32_t)), "joint err clear")) {
                return false;
            }
            if (hbuf_[c] != nullptr) {
                std::memset(hbuf_[c], 0xff, size_t(2 * n_slot * joint_slot_words) * sizeof(float));
            }
        }
    }
    for (int32_t u = 0; u < max_lanes; ++u) {
        if (lane_[u] == nullptr || !lane_[u]->reset_all()) {
            return false;
        }
    }
    return true;
}

// ---- xchg-test stand-ins ----

namespace {

constexpr int32_t n_block = hcj_blocks; // both senders' and the X-HC readers' grids (hc_down, hc_up)
constexpr int32_t hc_rows_per_block = hcj_rows_block;
constexpr int32_t hmix_big_blocks = fn::n_hc_lowrank == 320 ? 56 : 36;
constexpr int32_t hmix_feat_max = hcj_rows_block;

__host__ __device__ __forceinline__ uint32_t test_word(int32_t c, int32_t m, uint32_t k, int32_t w) {
    if (k % 7u == 3u) {
        if (w % 97 == 5) {
            const int32_t i = (w / 97) % 3; // the sentinel pattern itself, then two other NaNs
            return i == 0 ? sentinel : i == 1 ? 0x7fc00001u : 0xffc00000u;
        }
        if (w % 89 == 7) {
            return (w / 89) % 2 != 0 ? 0x7f800000u : 0xff800000u;
        }
    }
    const uint32_t h = (uint32_t(w) * 2654435761u) ^ (k * 0x9e3779b9u) ^ (c != 0 ? 0xa5a5a5a5u : 0x3c3c3c3cu) ^
                       (m != 0 ? 0x5a5a0000u : 0u);
    return (h & 0x807fffffu) | ((107u + (h >> 23 & 31u)) << 23); // a finite normal value
}

__host__ __device__ __forceinline__ uint32_t expected_word(int32_t c, int32_t m, uint32_t k, int32_t w) {
    const uint32_t u = test_word(c, m, k, w);
    const bool nan = (u & 0x7f800000u) == 0x7f800000u && (u & 0x007fffffu) != 0u;
    return nan ? canonical_nan : u;
}

__device__ __forceinline__ uint32_t canon_bits(uint32_t u) {
    return canonical(__uint_as_float(u));
}

// X-HMIX's code and scale test words (HC3), at word indices of their own (code_w0, scale_w0 + ...): code words are
// test_word with every 0x80 byte made 0x81 (act.h never produces -128) and, in the non-finite rounds, every 13th word
// four -1 codes (the F32 sentinel's bits); scale words are F32 test words, canonicalized like the F32 values
constexpr int32_t code_w0 = 100000, scale_w0 = 200000;
__host__ __device__ __forceinline__ uint32_t code_word(int32_t c, uint32_t k, int32_t w) {
    if (k % 7u == 3u && w % 13 == 4) {
        return sentinel;
    }
    uint32_t u = test_word(c, 2, k, code_w0 + w);
    for (int32_t i = 0; i < 4; ++i) {
        u ^= ((u >> (8 * i)) & 0xffu) == 0x80u ? 1u << (8 * i) : 0u;
    }
    return u;
}

// X-HC sender: block (s, g) as hc_down's, rows 18g .. 18g+17 of stream s for every payload row, then g = 0 sends v[s]
template <int B>
__global__ void __launch_bounds__(128) send_hc_kernel(int32_t card, uint32_t k, uint32_t * peer, uint32_t * reset,
                                                      float * hmix_reset) {
    const int32_t s = blockIdx.x % 4;
    const int32_t g = blockIdx.x / 4;
    const int32_t warp = threadIdx.x / 32;
    const int32_t lane = threadIdx.x % 32;
    if (warp < B) {
        const int32_t b = warp;
        const int32_t j = g * hc_rows_per_block + (lane < hc_rows_per_block ? lane : 0);
        constexpr int32_t n_u = fn::n_hc_lowrank;
        const int32_t at = j < n_u ? 4 + n_u * s + j : 4 + 4 * n_u + 4 * s + (j - n_u);
        const uint32_t bits = canon_bits(test_word(card, 0, k, b * words_hc + at));
        put_hc_rows(nullptr, peer + b * words_hc, s, g * hc_rows_per_block, hc_rows_per_block, bits);
    }
    if (g == 0 && threadIdx.x < B) {
        const int32_t b = threadIdx.x;
        peer[b * words_hc + s] = canon_bits(test_word(card, 0, k, b * words_hc + s));
    }
    if (reset != nullptr) {
        const int32_t u = blockIdx.x * blockDim.x + threadIdx.x;
        if (u < B * words_hc / 4) {
            reset4(reinterpret_cast<uint4 *>(reset) + u);
        }
    }
    // HC3: this card's X-HMIX slot of the previous round, after its readers, as hc_down resets it (xchg.h)
    if (hmix_reset != nullptr) {
        for (int32_t u = blockIdx.x * blockDim.x + threadIdx.x; u < hmix_slot_u4; u += gridDim.x * blockDim.x) {
            hmix_reset_slot(hmix_reset, u);
        }
    }
}

// X-HMIX sender (HC3): block g as hc_up's, features c0 .. c0+n_f-1 of every payload row's F32 values; block g < 40
// also sends run g of the card's half (codes and {d, s}) as the block that completes it would (hmix_put_run)
template <int B> __global__ void __launch_bounds__(128) send_hmix_kernel(int32_t card, uint32_t k, float * peer) {
    const int32_t g = blockIdx.x;
    const int32_t n_f = g < hmix_big_blocks ? hmix_feat_max : hmix_feat_max - 1;
    const int32_t c0 = g < hmix_big_blocks ? hmix_feat_max * g
                                           : hmix_big_blocks * hmix_feat_max + (hmix_feat_max - 1) * (g - hmix_big_blocks);
    const int32_t warp = threadIdx.x / 32;
    const int32_t lane = threadIdx.x % 32;
    if (warp < B) {
        const int32_t b = warp;
        const uint32_t bits = canon_bits(test_word(card, 1, k, b * words_hmix + c0 + (lane < n_f ? lane : 0)));
        put_run(nullptr, reinterpret_cast<uint32_t *>(peer) + b * hmix_layout::width + card * words_hmix, c0, n_f, 0,
                bits);
    }
    if (warp == 3 && g < words_hmix / 32) { // lane 8 b + i: code word i of run j of row b
        const int32_t b = lane / 8, i = lane % 8, j = card * (words_hmix / 32) + g;
        const bool real = b < B;
        const uint32_t packed = code_word(card, k, b * (hmix_layout::width / 4) + 8 * j + i);
        const int32_t sw = b * 2 * hmix_layout::runs + 2 * j;
        const float2 ds = make_float2(__uint_as_float(test_word(card, 3, k, scale_w0 + sw)),
                                      __uint_as_float(test_word(card, 3, k, scale_w0 + sw + 1)));
        hmix_put_run(nullptr, peer, b, j, packed, ds, real);
    }
}

__device__ __forceinline__ void count(unsigned long long * mism, uint32_t bad, uint32_t checked) {
#pragma unroll
    for (int32_t o = 16; o > 0; o >>= 1) {
        bad += __shfl_xor_sync(0xffffffffu, bad, o);
        checked += __shfl_xor_sync(0xffffffffu, checked, o);
    }
    if (threadIdx.x % 32 == 0) {
        if (bad != 0u) {
            atomicAdd(mism, static_cast<unsigned long long>(bad));
        }
        atomicAdd(mism + 1, static_cast<unsigned long long>(checked));
    }
}

__device__ __forceinline__ uint32_t bad4(uint4 v, int32_t sender, int32_t m, uint32_t k, int32_t w) {
    return (v.x != expected_word(sender, m, k, w)) + (v.y != expected_word(sender, m, k, w + 1)) +
           (v.z != expected_word(sender, m, k, w + 2)) + (v.w != expected_word(sender, m, k, w + 3));
}

// X-HC reader: every block polls every word of the slot, as each block of hc_up reads all the moments
template <int B> __global__ void __launch_bounds__(480) recv_hc_kernel(int32_t sender, uint32_t k, const uint32_t * slot,
                                                                       uint32_t * err, unsigned long long * mism) {
    uint32_t bad = 0, checked = 0;
    for (int32_t u = threadIdx.x; u < B * words_hc / 4; u += blockDim.x) {
        const uint4 * p[1] = {reinterpret_cast<const uint4 *>(slot) + u};
        uint4 v[1];
        poll<1>(p, v, err, err_poll_test);
        bad += bad4(v[0], sender, 0, k, 4 * u);
        checked += 4;
    }
    count(mism, bad, checked);
}

// X-HMIX reader (HC3): every block polls every word of the sender's half, as each block of a consumer reads it: F32
// (320 groups a row), codes (80) and scales (20); no reset (the next round's X-HC sender resets the slot)
template <int B>
__global__ void __launch_bounds__(480) recv_hmix_kernel(int32_t sender, uint32_t k, const float * slot, uint32_t * err,
                                                        unsigned long long * mism) {
    constexpr int32_t g_f = words_hmix / 4, g_c = words_hmix / 16, g_s = words_hmix / 32 / 2; // groups a row
    const uint4 * s4 = reinterpret_cast<const uint4 *>(slot);
    uint32_t bad = 0, checked = 0;
    for (int32_t u = threadIdx.x; u < B * (g_f + g_c + g_s); u += blockDim.x) {
        const uint4 * p[1];
        uint4 v[1];
        if (u < B * g_f) {
            const int32_t b = u / g_f, i = u - b * g_f;
            p[0] = s4 + (b * hmix_layout::width + sender * words_hmix) / 4 + i;
            poll<1>(p, v, err, err_poll_test);
            bad += bad4(v[0], sender, 1, k, b * words_hmix + 4 * i);
        } else if (u < B * (g_f + g_c)) {
            const int32_t b = (u - B * g_f) / g_c, i = u - B * g_f - b * g_c;
            const int32_t w = b * (hmix_layout::width / 4) + sender * (words_hmix / 4) + 4 * i; // code word index
            p[0] = s4 + hmix_layout::code_at / 4 + w / 4;
            poll<1>(p, v, err, err_poll_test, code_sentinel);
            bad += (v[0].x != code_word(sender, k, w)) + (v[0].y != code_word(sender, k, w + 1)) +
                   (v[0].z != code_word(sender, k, w + 2)) + (v[0].w != code_word(sender, k, w + 3));
        } else {
            const int32_t b = (u - B * (g_f + g_c)) / g_s, i = u - B * (g_f + g_c) - b * g_s;
            const int32_t w = b * 2 * hmix_layout::runs + sender * (words_hmix / 32) * 2 + 4 * i; // scale word index
            p[0] = s4 + hmix_layout::scale_at / 4 + w / 4;
            poll<1>(p, v, err, err_poll_test);
            bad += bad4(v[0], sender, 3, k, scale_w0 + w);
        }
        checked += 4;
    }
    count(mism, bad, checked);
}

template <int B>
bool send(msg m, int32_t card, uint32_t k, uint32_t * peer, uint32_t * reset, float * hmix_reset, cudaStream_t st) {
    if (m == msg::hc) {
        send_hc_kernel<B><<<n_block, 128, 0, st>>>(card, k, peer, reset, hmix_reset);
    } else {
        send_hmix_kernel<B><<<n_block, 128, 0, st>>>(card, k, reinterpret_cast<float *>(peer));
    }
    return cudaPeekAtLastError() == cudaSuccess;
}

template <int B> bool recv(msg m, int32_t sender, uint32_t k, uint32_t * slot, uint32_t * err,
                           unsigned long long * mism, cudaStream_t st) {
    if (m == msg::hc) {
        recv_hc_kernel<B><<<n_block, 480, 0, st>>>(sender, k, slot, err, mism);
    } else {
        recv_hmix_kernel<B><<<n_block, 480, 0, st>>>(sender, k, reinterpret_cast<const float *>(slot), err, mism);
    }
    return cudaPeekAtLastError() == cudaSuccess;
}

bool aligned16(const void * p) {
    return p != nullptr && reinterpret_cast<uintptr_t>(p) % 16 == 0;
}

} // namespace

uint32_t test_word_host(int32_t c, msg m, uint32_t k, int32_t w) {
    return test_word(c, static_cast<int32_t>(m), k, w);
}

uint32_t test_code_word_host(int32_t c, uint32_t k, int32_t w) {
    return code_word(c, k, w);
}

bool test_send(msg m, int32_t rows, int32_t card, uint32_t k, float * peer_slot, float * reset_slot, void * stream,
               float * hmix_reset) {
    if (stream == nullptr || !aligned16(peer_slot) || (reset_slot != nullptr && !aligned16(reset_slot)) ||
        (hmix_reset != nullptr && (m != msg::hc || !aligned16(hmix_reset)))) {
        return false;
    }
    uint32_t * peer = reinterpret_cast<uint32_t *>(peer_slot); // F32 payload words handled as bits
    uint32_t * reset = reinterpret_cast<uint32_t *>(reset_slot);
    cudaStream_t st = static_cast<cudaStream_t>(stream);
    switch (rows) {
        case 1:
            return send<1>(m, card, k, peer, reset, hmix_reset, st);
        case 3:
            return send<3>(m, card, k, peer, reset, hmix_reset, st);
        default: return false;
    }
}

bool test_recv(msg m, int32_t rows, int32_t sender, uint32_t k, float * slot, uint32_t * err,
               unsigned long long * mism, void * stream) {
    if (stream == nullptr || !aligned16(slot) || err == nullptr || mism == nullptr) {
        return false;
    }
    uint32_t * s = reinterpret_cast<uint32_t *>(slot); // F32 payload words handled as bits
    cudaStream_t st = static_cast<cudaStream_t>(stream);
    switch (rows) {
        case 1: return recv<1>(m, sender, k, s, err, mism, st);
        case 3: return recv<3>(m, sender, k, s, err, mism, st);
        default: return false;
    }
}

#ifdef FNFL_WAIT_STATS
namespace {
constexpr int32_t ws_codes = 32;
constexpr int32_t ws_max_units = 256;
wait_collector ws_units[ws_max_units];
std::atomic<int32_t> ws_n{0};

const char * ws_name(int32_t bit) {
    switch (bit) {
        case 0: return "X-HC";
        case 1: return "X-HMIX";
        case 3: return "X-A";
        case 4: return "X-F";
        case 5: return "X-ROUTE";
        case 6: return "X-SELECT";
        case 7: return "X-PLE";
        case 10: return "T-GREEDY";
        case 11: return "round start";
        case 12: return "sampler";
        case 13: return "X-DRAFT-IN";
        case 14: return "X-HC-own";
        default: return "other";
    }
}

void ws_dump(const std::string & dir) {
    std::string path = dir + "/wait-stats.txt";
    FILE * f = fopen(path.c_str(), "w");
    if (f == nullptr) {
        return;
    }
    int32_t n_dev = 0;
    cudaGetDeviceCount(&n_dev);
    fprintf(f, "# lane 0 of each polling warp; cycles at the SM clock\n");
    fprintf(f, "%-4s %-12s %14s %14s %18s %14s\n", "dev", "message", "polls", "waited", "cycles_waited", "max_cycles");
    for (int32_t d = 0; d < n_dev && d < 2; ++d) {
        unsigned long long acc[ws_codes][4] = {};
        const int32_t n = ws_n.load();
        for (int32_t i = 0; i < n && i < ws_max_units; ++i) {
            ws_units[i](d, acc);
        }
        for (int32_t c = 0; c < ws_codes; ++c) {
            if (acc[c][0] != 0) {
                fprintf(f, "%-4d %-12s %14llu %14llu %18llu %14llu\n", d, ws_name(c), acc[c][0], acc[c][1], acc[c][2],
                        acc[c][3]);
            }
        }
    }
    fclose(f);
}

void ws_thread() {
    const char * dir = getenv("FNFL_WAIT_STATS_DIR");
    if (dir == nullptr) {
        return;
    }
    const std::string d = dir, req = d + "/dump-request";
    for (;;) {
        std::this_thread::sleep_for(std::chrono::milliseconds(200));
        FILE * f = fopen(req.c_str(), "r");
        if (f != nullptr) {
            fclose(f);
            ws_dump(d);
            remove(req.c_str());
        }
    }
}
} // namespace

void wait_stats_register(wait_collector c) {
    const int32_t i = ws_n.fetch_add(1);
    if (i < ws_max_units) {
        ws_units[i] = c;
    }
    if (i == 0) {
        std::thread(ws_thread).detach();
    }
}
#endif

} // namespace fn::xchg

// ---- X-HMIX through host memory (xchg.h land_hmix; --fnfl-hmix-route host) ----
namespace fn::xchg {
namespace {
constexpr int32_t land_row_u4 = words_hmix / 4 + words_hmix / 16 + words_hmix / 32 * 2 / 4; // 320 + 80 + 20
static_assert(land_row_u4 == hmix_layout::half_payload_bytes / 16, "the peer half");

__global__ void __launch_bounds__(256) land_hmix_kernel(int32_t rows, int32_t p, float * host, float * slot,
                                                        uint32_t * err) {
    const int32_t n = rows * land_row_u4;
    uint4 * h4 = reinterpret_cast<uint4 *>(host);
    uint4 * s4 = reinterpret_cast<uint4 *>(slot);
    for (int32_t u = blockIdx.x * blockDim.x + threadIdx.x; u < n; u += gridDim.x * blockDim.x) {
        const int32_t b = u / land_row_u4, i = u - b * land_row_u4;
        int32_t at;
        uint32_t sent = sentinel;
        if (i < words_hmix / 4) { // F32
            at = (b * hmix_layout::width + p * words_hmix) / 4 + i;
        } else if (i < words_hmix / 4 + words_hmix / 16) { // codes
            at = (hmix_layout::code_at + (b * hmix_layout::width + p * words_hmix) / 4) / 4 + (i - words_hmix / 4);
            sent = code_sentinel;
        } else { // scales: {d, s} of runs p*40 .. p*40+39
            at = (hmix_layout::scale_at + 2 * (b * hmix_layout::runs + p * (words_hmix / 32))) / 4 +
                 (i - words_hmix / 4 - words_hmix / 16);
        }
        const uint4 * const pp[1] = {h4 + at};
        uint4 v[1];
        poll<1>(pp, v, err, err_poll_hmix, sent);
        s4[at] = v[0];
        reset4(h4 + at, sent);
    }
}
} // namespace

namespace {
// -1: unset (the environment decides on first use), 0 off, 1 on
std::atomic<int32_t> g_hmix_host{-1};
std::atomic<int32_t> g_hc_packed{-1};
std::atomic<int32_t> g_hc_host{-1};

bool switch_on(std::atomic<int32_t> & v, const char * env, const char * what) {
    int32_t cur = v.load();
    if (cur < 0) {
        const char * e = std::getenv(env);
        const int32_t want = e != nullptr && e[0] == '1' ? 1 : 0;
        if (v.compare_exchange_strong(cur, want)) {
            cur = want;
            if (want == 1) {
                std::fprintf(stderr, "fn::xchg: %s on (%s=1)\n", what, env);
            }
        }
    }
    return cur == 1;
}
} // namespace

void set_hmix_host(bool on) {
    g_hmix_host.store(on ? 1 : 0);
}

bool hmix_host_enabled() {
    return switch_on(g_hmix_host, "FNFL_HMIX_HOST", "X-HMIX via host memory");
}

void set_hc_packed(bool on) {
    g_hc_packed.store(on ? 1 : 0);
}

bool hc_packed_enabled() {
    return switch_on(g_hc_packed, "FNFL_HC_PACKED", "X-HC packed");
}

void set_hc_host(bool on) {
    g_hc_host.store(on ? 1 : 0);
}

bool hc_host_enabled() {
    return switch_on(g_hc_host, "FNFL_HC_HOST", "X-HC via host memory");
}

bool land_hmix(int32_t rows, int32_t peer_half, float * host, float * slot, uint32_t * err, void * stream) {
    if (rows < 1 || rows > max_rows || (peer_half != 0 && peer_half != 1) || host == nullptr || slot == nullptr ||
        err == nullptr) {
        return false;
    }
    const int32_t n = rows * land_row_u4;
    land_hmix_kernel<<<(n + 255) / 256, 256, 0, static_cast<cudaStream_t>(stream)>>>(rows, peer_half, host, slot, err);
    return cudaGetLastError() == cudaSuccess;
}
} // namespace fn::xchg
