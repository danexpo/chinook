// fnfl-kv-fwht-test: the KV substrate's gate and microbenchmark (fn/kv/: FWHT, FWHT-Q4 / FWHT-Q3 KV rows, YaRN /
// Dynamic NTK / DCA RoPE), and its opt-in wiring into the Qwen3.5 engine's attention launchers (fn/qwen35/).
//
//   1. FWHT orthogonality, CPU (FP64 / F32) and GPU (warp-register and block layouts), D = 128, 256, 512
//   2. quantizer parity: the device writers (warp-register and thread-per-value) against the CPU reference, bit exact
//   3. outlier-heavy synthetic attention at 32K and 64K: FP16 vs naive Q4 vs FWHT-Q4 vs FWHT-Q3 (L2, max error,
//      needle top-1 recall), plus the GPU decode kernels against the FP64 attention of their own dequantized cache
//   4. RoPE scaling: YaRN / Dynamic NTK through kern::attn_qkv_prep against the FP64 reference at 1x, 2x, 4x;
//      factor 1 bit-identical to the original kernel; DCA index mapping and DCA attention (decode + prefill) at 1x/2x/4x
//   5. engine path: prep -> tiled prefill and split-KV decode on FWHT-Q4 / FWHT-Q3 caches agree (GQA 12 / 2)
//   6. decode latency and KV VRAM at 32K, 64K, 128K: FP16 (engine kernel), FP16 (warp core), FWHT-Q4, FWHT-Q3
//
// usage: fnfl-kv-fwht-test [--device N] [--skip-bench]      exit 0 when every check passes

#include "fn/kv/fwht.cuh"
#include "fn/kv/kv_fwht_q4.cuh"
#include "fn/kv/kv_fwht_ref.h"
#include "fn/kv/rope_scaling.cuh"
#include "fn/qwen35/qwen35_kernels.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace {

namespace kv   = fn::kv;
namespace kern = fn::qwen35::kern;
namespace ref  = fn::kv::ref;

int g_fail = 0;

void check(bool ok, const std::string & what) {
    std::printf("  [%s] %s\n", ok ? "PASS" : "FAIL", what.c_str());
    if (!ok) ++g_fail;
}

#define CK(x)                                                                                            \
    do {                                                                                                 \
        const cudaError_t e_ = (x);                                                                      \
        if (e_ != cudaSuccess) {                                                                         \
            std::fprintf(stderr, "%s:%d: %s: %s\n", __FILE__, __LINE__, #x, cudaGetErrorString(e_));     \
            std::exit(2);                                                                                \
        }                                                                                                \
    } while (0)

template <class T>
struct dbuf {
    T *    p = nullptr;
    size_t n = 0;
    explicit dbuf(size_t n_) : n(n_) { CK(cudaMalloc(&p, std::max<size_t>(n, 1) * sizeof(T))); }
    ~dbuf() {
        if (p != nullptr) (void)cudaFree(p);
    }
    dbuf(const dbuf &)             = delete;
    dbuf & operator=(const dbuf &) = delete;
    void up(const std::vector<T> & h) { CK(cudaMemcpy(p, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice)); }
    std::vector<T> down(size_t cnt = 0) const {
        std::vector<T> h(cnt ? cnt : n);
        CK(cudaMemcpy(h.data(), p, h.size() * sizeof(T), cudaMemcpyDeviceToHost));
        return h;
    }
    template <class U> U * as() const { return reinterpret_cast<U *>(p); }
};

std::vector<float> randn(size_t n, uint64_t seed, float sd = 1.0f) {
    std::mt19937_64                 g(seed);
    std::normal_distribution<float> nd(0.0f, sd);
    std::vector<float>              v(n);
    for (auto & x : v) x = nd(g);
    return v;
}

double rel_l2(const double * a, const double * b, int32_t n) { // |a - b| / |b|
    double e = 0.0, r = 0.0;
    for (int32_t i = 0; i < n; ++i) {
        e += (a[i] - b[i]) * (a[i] - b[i]);
        r += b[i] * b[i];
    }
    return std::sqrt(e / std::max(r, 1e-300));
}

// ---------------------------------------------------------------------------------------------------------------
// Test kernels

template <int E>
__global__ void k_fwht_warp(float * x, int32_t n_vec, int32_t reps) {
    const int32_t lane = static_cast<int32_t>(threadIdx.x & 31);
    const int32_t v    = static_cast<int32_t>(blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32);
    if (v >= n_vec) return; // warp-uniform
    float * p = x + static_cast<int64_t>(v) * 32 * E + lane * E;
    float   r[E];
#pragma unroll
    for (int32_t e = 0; e < E; ++e) r[e] = p[e];
    for (int32_t i = 0; i < reps; ++i) kv::fwht_warp<E>(r, lane);
#pragma unroll
    for (int32_t e = 0; e < E; ++e) p[e] = r[e];
}

template <int D>
__global__ void k_fwht_block(float * x, int32_t reps) {
    __shared__ float s[D];
    const int32_t d = static_cast<int32_t>(threadIdx.x);
    float *       p = x + static_cast<int64_t>(blockIdx.x) * D;
    float         v = p[d];
    for (int32_t i = 0; i < reps; ++i) v = kv::fwht_block<D>(v, d, s);
    p[d] = v;
}

template <int FMT, int E, int G>
__global__ void k_quant_lane(const float * x, uint8_t * rows, int32_t n_rows) {
    const int32_t lane = static_cast<int32_t>(threadIdx.x & 31);
    const int32_t r    = static_cast<int32_t>(blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32);
    if (r >= n_rows) return;
    float v[E];
#pragma unroll
    for (int32_t e = 0; e < E; ++e) v[e] = x[static_cast<int64_t>(r) * 32 * E + lane * E + e];
    kv::kv_store_lane<FMT, E, G>(v, rows + static_cast<int64_t>(r) * kv::kv_row_bytes(FMT, 32 * E, G), lane);
}

template <int FMT, int E, int G>
__global__ void k_dequant_lane(const uint8_t * rows, float * out, int32_t n_rows) {
    const int32_t lane = static_cast<int32_t>(threadIdx.x & 31);
    const int32_t r    = static_cast<int32_t>(blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32);
    if (r >= n_rows) return;
    float v[E];
    kv::kv_load_lane<FMT, E, G>(rows + static_cast<int64_t>(r) * kv::kv_row_bytes(FMT, 32 * E, G), lane, v);
#pragma unroll
    for (int32_t e = 0; e < E; ++e) out[static_cast<int64_t>(r) * 32 * E + lane * E + e] = v[e];
}

template <int FMT>
__global__ void k_quant_elem(const float * x, uint8_t * rows, int32_t d_len) {
    const int32_t d = static_cast<int32_t>(threadIdx.x);
    const int64_t r = blockIdx.x;
    kv::kv_put_elem<FMT>(x[r * d_len + d], d, rows + r * kv::kv_row_bytes(FMT, d_len), d_len);
}

template <int FMT>
__global__ void k_get_elem(const uint8_t * rows, float * out, int32_t d_len) {
    const int32_t d = static_cast<int32_t>(threadIdx.x);
    const int64_t r = blockIdx.x;
    out[r * d_len + d] = kv::kv_get_elem<FMT>(rows + r * kv::kv_row_bytes(FMT, d_len), d, d_len);
}

__global__ void k_rope_theta(kv::rope_cfg c, float base, int32_t n_rot, const int32_t * pos, int32_t n_pos,
                             float * out) {
    const int32_t half = n_rot / 2;
    const int32_t i    = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= n_pos * half) return;
    out[i] = kv::rope_theta(c, base, i % half, n_rot, pos[i / half]);
}

__global__ void k_dca_rel(kv::rope_cfg c, const int32_t * q, const int32_t * k, int32_t n, int32_t * out) {
    const int32_t i = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i < n) out[i] = kv::dca_rel(c, q[i], k[i]);
}

__device__ __forceinline__ float hash_unit(uint32_t a) {
    a ^= a >> 16;
    a *= 0x7feb352du;
    a ^= a >> 15;
    a *= 0x846ca68bu;
    a ^= a >> 16;
    return static_cast<float>(a & 0xffffffu) / 8388608.0f - 1.0f;
}

// benchmark cache fill: n_rows rows of 256 values (warp per row)
template <int FMT>
__global__ void k_fill(uint8_t * cache, int64_t n_rows, uint32_t seed) {
    const int32_t lane = static_cast<int32_t>(threadIdx.x & 31);
    const int64_t r    = static_cast<int64_t>(blockIdx.x) * (blockDim.x / 32) + threadIdx.x / 32;
    if (r >= n_rows) return;
    float v[8];
#pragma unroll
    for (int32_t e = 0; e < 8; ++e) {
        v[e] = 2.0f * hash_unit(seed ^ static_cast<uint32_t>((r * 256 + lane * 8 + e) * 2654435761ull));
    }
    uint8_t * row = cache + r * kv::kv_row_bytes(FMT, 256);
    if constexpr (FMT == kv::kv_f16) {
#pragma unroll
        for (int32_t e = 0; e < 8; ++e) reinterpret_cast<uint16_t *>(row)[lane * 8 + e] = kv::kv_f2h(v[e]);
    } else {
        kv::kv_store_lane<FMT, 8, 32>(v, row, lane);
    }
}

// FP16 rows through the substrate's warp decode core (the benchmark's kernel-design control) + a plain reduce
__global__ void __launch_bounds__(256) k_dec_f16_warp(kv::decode_args a) {
    __shared__ kv::decode_smem<256> sm;
    kv::decode_split_core<kv::kv_f16, 256, false>(a, sm, static_cast<int32_t>(blockIdx.x),
                                                  static_cast<int32_t>(blockIdx.y), static_cast<int32_t>(blockIdx.z));
}

__global__ void k_dec_reduce(const float * part, float * out, int32_t n_head, int32_t n_splits, int32_t hd) {
    const int32_t h = static_cast<int32_t>(blockIdx.x), b = static_cast<int32_t>(blockIdx.y);
    const int32_t d = static_cast<int32_t>(threadIdx.x);
    const float * base = part + (static_cast<int64_t>(b) * n_head + h) * n_splits * (hd + 2);
    float m = -1e30f;
    for (int32_t s = 0; s < n_splits; ++s) m = fmaxf(m, base[s * (hd + 2) + hd]);
    float o = 0.0f, l = 0.0f;
    for (int32_t s = 0; s < n_splits; ++s) {
        const float ls = base[s * (hd + 2) + hd + 1];
        if (ls > 0.0f) {
            const float w = expf(base[s * (hd + 2) + hd] - m);
            o += w * base[s * (hd + 2) + d];
            l += w * ls;
        }
    }
    out[(static_cast<int64_t>(b) * n_head + h) * hd + d] = l > 0.0f ? o / l : 0.0f;
}

// ---------------------------------------------------------------------------------------------------------------
// 1. FWHT orthogonality

void test_fwht() {
    std::printf("\n== 1. FWHT orthogonality: max |H^T(Hx) - x| (H normalized, self-inverse) ==\n");
    for (int32_t D : {128, 256, 512}) {
        const int32_t      nv = 64;
        std::vector<float> x  = randn(static_cast<size_t>(nv) * D, 100 + D, 3.0f);
        // CPU FP64 and F32
        double e64 = 0.0, e32 = 0.0;
        for (int32_t v = 0; v < nv; ++v) {
            std::vector<double> t(x.begin() + v * D, x.begin() + (v + 1) * D);
            ref::fwht(t.data(), D);
            ref::fwht(t.data(), D);
            std::vector<float> f(x.begin() + v * D, x.begin() + (v + 1) * D);
            ref::fwht(f.data(), D);
            ref::fwht(f.data(), D);
            for (int32_t i = 0; i < D; ++i) {
                e64 = std::max(e64, std::fabs(t[i] - x[v * D + i]));
                e32 = std::max(e32, std::fabs(static_cast<double>(f[i]) - x[v * D + i]));
            }
        }
        // GPU: warp-register layout and block layout, once (against the CPU transform) and twice (against x)
        dbuf<float> dw(x.size()), db(x.size());
        double gw1 = 0.0, gw2 = 0.0, gb1 = 0.0, gb2 = 0.0;
        for (int32_t reps : {1, 2}) {
            dw.up(x);
            db.up(x);
            const uint32_t nb = static_cast<uint32_t>((nv + 7) / 8);
            if (D == 128) {
                k_fwht_warp<4><<<nb, 256>>>(dw.p, nv, reps);
                k_fwht_block<128><<<nv, 128>>>(db.p, reps);
            } else if (D == 256) {
                k_fwht_warp<8><<<nb, 256>>>(dw.p, nv, reps);
                k_fwht_block<256><<<nv, 256>>>(db.p, reps);
            } else {
                k_fwht_warp<16><<<nb, 256>>>(dw.p, nv, reps);
                k_fwht_block<512><<<nv, 512>>>(db.p, reps);
            }
            CK(cudaGetLastError());
            const std::vector<float> hw = dw.down(), hb = db.down();
            for (int32_t v = 0; v < nv; ++v) {
                std::vector<double> t(x.begin() + v * D, x.begin() + (v + 1) * D);
                if (reps == 1) ref::fwht(t.data(), D);
                for (int32_t i = 0; i < D; ++i) {
                    const double dwv = std::fabs(hw[v * D + i] - t[i]), dbv = std::fabs(hb[v * D + i] - t[i]);
                    if (reps == 1) {
                        gw1 = std::max(gw1, dwv);
                        gb1 = std::max(gb1, dbv);
                    } else {
                        gw2 = std::max(gw2, dwv);
                        gb2 = std::max(gb2, dbv);
                    }
                }
            }
        }
        std::printf("  D=%3d  CPU fp64 %.3e  CPU f32 %.3e  GPU warp %.3e (vs CPU H: %.3e)  GPU block %.3e (vs CPU H: "
                    "%.3e)   |x| ~ N(0, 3)\n", D, e64, e32, gw2, gw1, gb2, gb1);
        check(e64 < 1e-12 && e32 < 1e-5 && gw2 < 1e-5 && gb2 < 1e-5 && gw1 < 1e-5 && gb1 < 1e-5,
              "FWHT D=" + std::to_string(D) + " orthogonal (< 1e-5) on CPU and GPU, GPU H matches CPU H");
    }
}

// ---------------------------------------------------------------------------------------------------------------
// 2. quantizer parity

template <int FMT, int E, int G>
bool parity_lane(const std::vector<float> & x, int32_t n_rows) {
    constexpr int32_t D  = 32 * E;
    const int32_t     rb = kv::kv_row_bytes(FMT, D, G);
    dbuf<float>   dx(x.size()), dout(x.size());
    dbuf<uint8_t> drows(static_cast<size_t>(n_rows) * rb);
    dx.up(x);
    k_quant_lane<FMT, E, G><<<static_cast<uint32_t>((n_rows + 7) / 8), 256>>>(dx.p, drows.p, n_rows);
    k_dequant_lane<FMT, E, G><<<static_cast<uint32_t>((n_rows + 7) / 8), 256>>>(drows.p, dout.p, n_rows);
    CK(cudaGetLastError());
    const std::vector<uint8_t> g = drows.down();
    const std::vector<float>   o = dout.down();
    std::vector<uint8_t>       c(static_cast<size_t>(rb));
    std::vector<float>         dq(D);
    bool same = true;
    for (int32_t r = 0; r < n_rows && same; ++r) {
        ref::quant_row(FMT, x.data() + static_cast<size_t>(r) * D, D, G, c.data());
        ref::dequant_row(FMT, c.data(), D, G, dq.data());
        same = std::memcmp(c.data(), g.data() + static_cast<size_t>(r) * rb, rb) == 0 &&
               std::memcmp(dq.data(), o.data() + static_cast<size_t>(r) * D, D * sizeof(float)) == 0;
    }
    return same;
}

template <int FMT>
bool parity_elem(const std::vector<float> & x, int32_t n_rows, int32_t D) {
    const int32_t rb = kv::kv_row_bytes(FMT, D);
    dbuf<float>   dx(x.size()), dout(x.size());
    dbuf<uint8_t> drows(static_cast<size_t>(n_rows) * rb);
    dx.up(x);
    k_quant_elem<FMT><<<static_cast<uint32_t>(n_rows), static_cast<uint32_t>(D)>>>(dx.p, drows.p, D);
    k_get_elem<FMT><<<static_cast<uint32_t>(n_rows), static_cast<uint32_t>(D)>>>(drows.p, dout.p, D);
    CK(cudaGetLastError());
    const std::vector<uint8_t> g = drows.down();
    const std::vector<float>   o = dout.down();
    std::vector<uint8_t>       c(static_cast<size_t>(rb));
    std::vector<float>         dq(D);
    bool same = true;
    for (int32_t r = 0; r < n_rows && same; ++r) {
        ref::quant_row(FMT, x.data() + static_cast<size_t>(r) * D, D, kv::kv_group, c.data());
        ref::dequant_row(FMT, c.data(), D, kv::kv_group, dq.data());
        same = std::memcmp(c.data(), g.data() + static_cast<size_t>(r) * rb, rb) == 0 &&
               std::memcmp(dq.data(), o.data() + static_cast<size_t>(r) * D, D * sizeof(float)) == 0;
    }
    return same;
}

void test_parity() {
    std::printf("\n== 2. Quantizer parity: device writers / readers vs CPU reference (bytes and values, bit exact) ==\n");
    const int32_t n = 512;
    for (int32_t D : {128, 256}) {
        std::vector<float> x = randn(static_cast<size_t>(n) * D, 7 + D, 2.0f);
        for (int32_t i = 0; i < n * D; i += 97) x[i] *= 30.0f; // outliers
        for (int32_t i = 0; i < D; ++i) x[i] = 0.0f;           // an all-zero row (scale 0)
        const std::string ds = " D=" + std::to_string(D);
        if (D == 128) {
            check(parity_lane<kv::kv_q4, 4, 32>(x, n), "q4 G32 warp-register" + ds);
            check(parity_lane<kv::kv_q4, 4, 64>(x, n), "q4 G64 warp-register" + ds);
            check(parity_lane<kv::kv_q3, 4, 32>(x, n), "q3 G32 warp-register" + ds);
            check(parity_lane<kv::kv_q3, 4, 64>(x, n), "q3 G64 warp-register" + ds);
        } else {
            check(parity_lane<kv::kv_q4, 8, 32>(x, n), "q4 G32 warp-register" + ds);
            check(parity_lane<kv::kv_q4, 8, 64>(x, n), "q4 G64 warp-register" + ds);
            check(parity_lane<kv::kv_q3, 8, 32>(x, n), "q3 G32 warp-register" + ds);
            check(parity_lane<kv::kv_q3, 8, 64>(x, n), "q3 G64 warp-register" + ds);
        }
        check(parity_elem<kv::kv_q4>(x, n, D), "q4 G32 thread-per-value (engine prep writer)" + ds);
        check(parity_elem<kv::kv_q3>(x, n, D), "q3 G32 thread-per-value (engine prep writer)" + ds);
    }
}

// ---------------------------------------------------------------------------------------------------------------
// 3. outlier-heavy synthetic attention

struct fmt_desc {
    int32_t     fmt;   // kv_format
    bool        rot;   // FWHT-rotated
    const char *name;
    kern::kv_fmt engine; // the engine format for the GPU kernel (f16 for f16, none for naive)
    bool        gpu;
};

void test_accuracy(int32_t N, double margin) {
    constexpr int32_t D = 256, H = 16; // 16 query heads (GQA 16:1), one needle each
    const int32_t     outl[4] = {7, 70, 161, 230};
    std::printf("\n== 3. Outlier-heavy attention, N=%d keys, D=%d, %d queries (GQA %d:1), 30x outliers in channels "
                "7/70/161/230 of K and V, needle score exactly +%.0f sd ==\n", N, D, H, H, margin);
    std::vector<float> K = randn(static_cast<size_t>(N) * D, 11 + N), V = randn(static_cast<size_t>(N) * D, 12 + N);
    for (int64_t j = 0; j < N; ++j) {
        for (int32_t c : outl) {
            K[j * D + c] *= 30.0f;
            V[j * D + c] *= 30.0f;
        }
    }
    std::vector<float> Q = randn(static_cast<size_t>(H) * D, 13 + N);
    int64_t needle[H];
    for (int32_t h = 0; h < H; ++h) {
        float * q = Q.data() + h * D;
        for (int32_t c : outl) q[c] = 0.0f;
        double qq = 0.0;
        for (int32_t i = 0; i < D; ++i) qq += static_cast<double>(q[i]) * q[i];
        needle[h] = static_cast<int64_t>(h + 1) * N / (H + 1) + 11;
        // the needle key: its own random part with the component along q removed (so it adds nothing to the score),
        // plus exactly margin standard deviations of the random scores (q . k / sqrt(D) ~ N(0, |q|^2 / D))
        float * kn = K.data() + needle[h] * D;
        double  kq = 0.0;
        for (int32_t i = 0; i < D; ++i) kq += static_cast<double>(kn[i]) * q[i];
        const double c = margin * std::sqrt(qq / D) * std::sqrt(static_cast<double>(D)) / qq;
        for (int32_t i = 0; i < D; ++i) kn[i] = static_cast<float>(kn[i] + (c - kq / qq) * q[i]);
    }
    // exact FP64 reference
    std::vector<double> o_ref(static_cast<size_t>(H) * D);
    for (int32_t h = 0; h < H; ++h) {
        std::vector<double> q(Q.begin() + h * D, Q.begin() + (h + 1) * D);
        ref::attend(q.data(), K.data(), V.data(), N, D, o_ref.data() + h * D);
    }

    const fmt_desc fmts[] = {
        {kv::kv_f16, false, "FP16     ", kern::kv_fmt::f16, true},
        {kv::kv_nq4, false, "naive Q4 ", kern::kv_fmt::f16, false},
        {kv::kv_q4, true, "FWHT-Q4  ", kern::kv_fmt::fwht_q4, true},
        {kv::kv_q3, true, "FWHT-Q3  ", kern::kv_fmt::fwht_q3, true},
    };
    std::printf("  %-9s %8s %12s %12s %12s %8s %14s\n", "format", "row B", "rel L2 mean", "rel L2 max", "max |err|",
                "top-1", "GPU vs CPU");
    for (const fmt_desc & f : fmts) {
        const int32_t        rb = kv::kv_row_bytes(f.fmt, D);
        std::vector<uint8_t> kr(static_cast<size_t>(N) * rb), vr(static_cast<size_t>(N) * rb);
        std::vector<float>   kd(static_cast<size_t>(N) * D), vd(static_cast<size_t>(N) * D);
        std::vector<float>   t(D);
        for (int64_t j = 0; j < N; ++j) {
            for (int32_t w = 0; w < 2; ++w) {
                const float * src = (w == 0 ? K : V).data() + j * D;
                std::copy(src, src + D, t.begin());
                if (f.rot) ref::fwht(t.data(), D);
                uint8_t * row = (w == 0 ? kr : vr).data() + j * rb;
                ref::quant_row(f.fmt, t.data(), D, kv::kv_group, row);
                ref::dequant_row(f.fmt, row, D, kv::kv_group, (w == 0 ? kd : vd).data() + j * D);
            }
        }
        // CPU attention of the dequantized cache (in its own domain), inverse-rotated
        std::vector<double> o_deq(static_cast<size_t>(H) * D), q_dom(static_cast<size_t>(H) * D);
        int32_t hits = 0;
        for (int32_t h = 0; h < H; ++h) {
            double * q = q_dom.data() + h * D;
            for (int32_t i = 0; i < D; ++i) q[i] = Q[h * D + i];
            if (f.rot) ref::fwht(q, D);
            int64_t top = -1;
            ref::attend(q, kd.data(), vd.data(), N, D, o_deq.data() + h * D, &top);
            if (f.rot) ref::fwht(o_deq.data() + h * D, D);
            hits += top == needle[h] ? 1 : 0;
        }
        double l2m = 0.0, l2x = 0.0, mx = 0.0;
        for (int32_t h = 0; h < H; ++h) {
            const double e = rel_l2(o_deq.data() + h * D, o_ref.data() + h * D, D);
            l2m += e / H;
            l2x = std::max(l2x, e);
            for (int32_t i = 0; i < D; ++i) mx = std::max(mx, std::fabs(o_deq[h * D + i] - o_ref[h * D + i]));
        }
        // the engine's decode kernel on the same cache rows (gate 30: sigmoid == 1.0f)
        std::string gpu = "-";
        if (f.gpu) {
            dbuf<uint8_t> dk(kr.size()), dv(vr.size());
            dk.up(kr);
            dv.up(vr);
            std::vector<float> qh(static_cast<size_t>(H) * D), gh(static_cast<size_t>(H) * D, 30.0f);
            for (size_t i = 0; i < qh.size(); ++i) qh[i] = static_cast<float>(q_dom[i]);
            dbuf<float>   dq(qh.size()), dg(gh.size()), dout(qh.size()), dpart(static_cast<size_t>(H) * 16 * (D + 2));
            dbuf<int32_t> dpos(1);
            dq.up(qh);
            dg.up(gh);
            dpos.up({N - 1});
            kern::attn_cfg cfg;
            cfg.fmt = f.engine;
            kern::attn_decode(dq.p, dg.p, dk.as<uint16_t>(), dv.as<uint16_t>(), dpart.p, dout.p, dpos.p, 1, H, 1, D,
                              nullptr, cfg);
            CK(cudaDeviceSynchronize());
            const std::vector<float> og = dout.down();
            std::vector<double>      ogd(og.begin(), og.end());
            double ge = 0.0;
            for (int32_t h = 0; h < H; ++h) ge = std::max(ge, rel_l2(ogd.data() + h * D, o_deq.data() + h * D, D));
            char b[32];
            std::snprintf(b, sizeof(b), "%.2e", ge);
            gpu = b;
            check(ge < 1e-4, std::string("GPU decode kernel matches FP64 attention of its cache: ") + f.name);
        }
        std::printf("  %-9s %8d %12.4e %12.4e %12.4e %5d/%d %14s\n", f.name, rb, l2m, l2x, mx, hits, H, gpu.c_str());
        if (f.fmt == kv::kv_f16 || f.fmt == kv::kv_q4) {
            check(hits == H, std::string(f.name) + " needle top-1 recall 100% at N=" + std::to_string(N) + ", margin " +
                                 std::to_string(static_cast<int>(margin)) + " sd");
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------
// 4. RoPE scaling

struct prep_out {
    std::vector<float>    q;  // q_out [n_head][D]
    std::vector<uint16_t> k;  // the K row written at pos (FP16 cache)
};

// one token at host_pos through kern::attn_qkv_prep (FP16 cache), n_head = n_kv = 1, D = 256
prep_out run_prep(const kern::attn_cfg & cfg, int32_t pos, const std::vector<float> & qf, const std::vector<float> & kin,
                  const std::vector<float> & vin, const std::vector<float> & qn, const std::vector<float> & kn,
                  int32_t n_rot, float base, dbuf<uint16_t> & kc, dbuf<uint16_t> & vc) {
    constexpr int32_t D = 256;
    dbuf<float> dqf(qf.size()), dk(kin.size()), dv(vin.size()), dqn(qn.size()), dkn(kn.size()), dq(D), dg(D);
    dqf.up(qf);
    dk.up(kin);
    dv.up(vin);
    dqn.up(qn);
    dkn.up(kn);
    kern::attn_qkv_prep(dqf.p, dk.p, dv.p, dqn.p, dkn.p, dq.p, dg.p, kc.p, vc.p, nullptr, pos, false, 1, 1, 1, D, n_rot,
                        base, 1e-6f, nullptr, cfg);
    CK(cudaDeviceSynchronize());
    prep_out o;
    o.q = dq.down();
    o.k.resize(D);
    CK(cudaMemcpy(o.k.data(), kc.p + static_cast<size_t>(pos) * D, D * 2, cudaMemcpyDeviceToHost));
    return o;
}

void rms_ref(const std::vector<float> & x, const std::vector<float> & w, double * out) {
    double ss = 0.0;
    for (size_t i = 0; i < x.size(); ++i) ss += static_cast<double>(x[i]) * x[i];
    const double r = 1.0 / std::sqrt(ss / static_cast<double>(x.size()) + 1e-6);
    for (size_t i = 0; i < x.size(); ++i) out[i] = x[i] * r * w[i];
}

void test_rope() {
    constexpr int32_t D = 256, n_rot = 64, orig = 4096;
    const float       base = 10000000.0f; // Qwen3.5 rope.freq_base
    std::printf("\n== 4. RoPE scaling (head_dim %d, n_rot %d, base %.0e, orig_ctx %d) through kern::attn_qkv_prep ==\n",
                D, n_rot, static_cast<double>(base), orig);
    std::vector<float> qf = randn(2 * D, 21), kin = randn(D, 22), vin = randn(D, 23);
    for (int32_t i = D; i < 2 * D; ++i) qf[i] = 30.0f;
    std::vector<float> qn = randn(D, 24, 0.2f), kn = randn(D, 25, 0.2f);
    for (auto & w : qn) w += 1.0f;
    for (auto & w : kn) w += 1.0f;
    const int32_t  max_pos = 4 * orig + 8;
    dbuf<uint16_t> kc(static_cast<size_t>(max_pos) * D), vc(static_cast<size_t>(max_pos) * D);
    std::vector<double> qr(D), kr(D);
    rms_ref(std::vector<float>(qf.begin(), qf.begin() + D), qn, qr.data());
    rms_ref(kin, kn, kr.data());

    // (a) factor 1 is bit-identical to the original NeoX kernel
    {
        const int32_t ps[] = {0, 1, 777, orig - 1, orig, 3 * orig + 5};
        bool same = true;
        for (int32_t mode : {kv::rope_yarn, kv::rope_ntk}) {
            for (int32_t p : ps) {
                kern::attn_cfg c0, c1;
                c1.rope.mode     = mode;
                c1.rope.factor   = 1.0f;
                c1.rope.orig_ctx = orig;
                kv::rope_cfg_finalize(c1.rope, base, n_rot);
                const prep_out a = run_prep(c0, p, qf, kin, vin, qn, kn, n_rot, base, kc, vc);
                const prep_out b = run_prep(c1, p, qf, kin, vin, qn, kn, n_rot, base, kc, vc);
                same = same && std::memcmp(a.q.data(), b.q.data(), D * 4) == 0 &&
                       std::memcmp(a.k.data(), b.k.data(), D * 2) == 0;
            }
        }
        // Dynamic NTK x4 inside the original context is the standard rotation too
        for (int32_t p : {0, 100, orig - 1}) {
            kern::attn_cfg c0, c1;
            c1.rope.mode     = kv::rope_ntk;
            c1.rope.factor   = 4.0f;
            c1.rope.orig_ctx = orig;
            const prep_out a = run_prep(c0, p, qf, kin, vin, qn, kn, n_rot, base, kc, vc);
            const prep_out b = run_prep(c1, p, qf, kin, vin, qn, kn, n_rot, base, kc, vc);
            same = same && std::memcmp(a.q.data(), b.q.data(), D * 4) == 0 &&
                   std::memcmp(a.k.data(), b.k.data(), D * 2) == 0;
        }
        check(same, "YaRN x1 / NTK x1 (and NTK x4 below orig_ctx) bit-identical to standard NeoX RoPE (q f32, k f16)");
    }

    // (b) YaRN / NTK at 1x, 2x, 4x against FP64
    std::printf("  %-6s %4s %12s %12s %12s %12s %10s\n", "mode", "ext", "theta relerr", "q max err", "k max err", "bound",
                "mscale");
    for (int32_t mode : {kv::rope_yarn, kv::rope_ntk}) {
        for (int32_t ext : {1, 2, 4}) {
            kern::attn_cfg c;
            c.rope.mode     = mode;
            c.rope.factor   = static_cast<float>(ext);
            c.rope.orig_ctx = orig;
            kv::rope_cfg_finalize(c.rope, base, n_rot);
            std::vector<int32_t> ps = {0, 1, 333, orig / 2, orig - 1};
            if (ext > 1) {
                for (int32_t p : {orig, orig + 1, ext * orig / 2 + 7, ext * orig - 1}) ps.push_back(p);
            }
            // theta on the device vs FP64
            dbuf<int32_t> dps(ps.size());
            dbuf<float>   dth(ps.size() * (n_rot / 2));
            dps.up(ps);
            k_rope_theta<<<static_cast<uint32_t>((dth.n + 127) / 128), 128>>>(c.rope, base, n_rot, dps.p,
                                                                               static_cast<int32_t>(ps.size()), dth.p);
            CK(cudaDeviceSynchronize());
            const std::vector<float> th = dth.down();
            double te = 0.0;
            for (size_t i = 0; i < ps.size(); ++i) {
                for (int32_t p = 0; p < n_rot / 2; ++p) {
                    const double t = ref::rope_theta(c.rope, base, p, n_rot, ps[i]);
                    te = std::max(te, std::fabs(th[i * (n_rot / 2) + p] - t) / t);
                }
            }
            // the full prep output vs FP64 (rmsnorm -> rope)
            double qe = 0.0, ke = 0.0, bound = 0.0;
            for (int32_t p : ps) {
                const prep_out o = run_prep(c, p, qf, kin, vin, qn, kn, n_rot, base, kc, vc);
                std::vector<double> qx(D), kx(D);
                ref::rope_apply(c.rope, base, n_rot, p, p, qr.data(), qx.data(), D);
                ref::rope_apply(c.rope, base, n_rot, p, p, kr.data(), kx.data(), D);
                double xm = 0.0;
                for (int32_t i = 0; i < D; ++i) {
                    qe = std::max(qe, std::fabs(o.q[i] - qx[i]));
                    ke = std::max(ke, std::fabs(ref::f16_to_f32(o.k[i]) - kx[i]));
                    xm = std::max({xm, std::fabs(qx[i]), std::fabs(kx[i])});
                }
                // F32 angle: pos * theta rounded (a few ulp of the angle), plus the F16 store of k
                const double ang = static_cast<double>(p) * ref::rope_theta(c.rope, base, 0, n_rot, p);
                bound = std::max(bound, xm * (1e-5 + 4.0 * 5.96e-8 * ang) + xm * 9.8e-4);
            }
            std::printf("  %-6s %3dx %12.3e %12.3e %12.3e %12.3e %10.5f\n", mode == kv::rope_yarn ? "yarn" : "ntk", ext,
                        te, qe, ke, bound, static_cast<double>(kv::rope_mscale(c.rope)));
            check(te < 2e-6 && qe <= bound && ke <= bound,
                  std::string(mode == kv::rope_yarn ? "YaRN " : "Dynamic NTK ") + std::to_string(ext) +
                      "x: theta and q/k rotation match FP64 reference");
        }
    }

    // (c) DCA index mapping, device vs independent integer reference
    {
        const int32_t chunk = 2048, local = 256;
        kv::rope_cfg  c;
        c.mode      = kv::rope_dca;
        c.dca_chunk = chunk;
        c.dca_local = local;
        std::mt19937_64      g(31);
        std::vector<int32_t> qs, ks;
        for (int32_t i = 0; i < 200000; ++i) {
            const int32_t q = static_cast<int32_t>(g() % (4 * chunk));
            const int32_t k = static_cast<int32_t>(g() % (q + 1));
            qs.push_back(q);
            ks.push_back(k);
        }
        for (int32_t q = 0; q < 4 * chunk; q += 37) {
            for (int32_t k : {0, q / 2, q > 0 ? q - 1 : 0, q}) {
                qs.push_back(q);
                ks.push_back(k);
            }
        }
        dbuf<int32_t> dq(qs.size()), dk(ks.size()), dr(qs.size());
        dq.up(qs);
        dk.up(ks);
        k_dca_rel<<<static_cast<uint32_t>((qs.size() + 255) / 256), 256>>>(c, dq.p, dk.p, static_cast<int32_t>(qs.size()),
                                                                          dr.p);
        CK(cudaDeviceSynchronize());
        const std::vector<int32_t> r = dr.down();
        bool    ok = true, exact = true;
        int32_t rmax = 0;
        for (size_t i = 0; i < qs.size(); ++i) {
            const int32_t e = ref::dca_rel(chunk, local, qs[i], ks[i]);
            ok   = ok && r[i] == e && r[i] >= 0 && r[i] <= chunk;
            rmax = std::max(rmax, r[i]);
            if (qs[i] - ks[i] <= local) exact = exact && r[i] == qs[i] - ks[i]; // the local window is exact
        }
        std::printf("  DCA chunk %d local %d: %zu (q, k) pairs up to 4x chunk, max relative distance %d\n", chunk, local,
                    qs.size(), rmax);
        check(ok && exact, "DCA mapping matches reference, distances in [0, chunk], exact within the local window");
    }
}

// DCA attention end to end: prep (GPU) writes K at k mod Lc; decode / prefill rotate the query three ways
void test_dca_attention() {
    constexpr int32_t D = 256, H = 2, n_rot = 64, chunk = 2048, local = 256;
    const float       base = 10000000.0f;
    std::printf("\n== 4b. DCA attention (chunk %d, local %d) through attn_qkv_prep + attn_decode / attn_prefill ==\n",
                chunk, local);
    std::printf("  %-8s %4s %8s %14s %14s %16s\n", "format", "ext", "keys", "decode relL2", "prefill relL2",
                "prefill==decode");
    for (kern::kv_fmt fmt : {kern::kv_fmt::f16, kern::kv_fmt::fwht_q4}) {
        for (int32_t ext : {1, 2, 4}) {
            const int32_t  N = ext * chunk;
            kern::attn_cfg cfg;
            cfg.fmt            = fmt;
            cfg.rope.mode      = kv::rope_dca;
            cfg.rope.dca_chunk = chunk;
            cfg.rope.dca_local = local;
            const int32_t rb   = kern::kv_row_bytes(fmt, D);
            std::vector<float> qf = randn(static_cast<size_t>(N) * H * 2 * D, 41 + ext), kin = randn(
                static_cast<size_t>(N) * D, 42 + ext), vin = randn(static_cast<size_t>(N) * D, 43 + ext);
            for (int32_t t = 0; t < N; ++t) {
                for (int32_t h = 0; h < H; ++h) {
                    for (int32_t i = 0; i < D; ++i) qf[(static_cast<size_t>(t) * H + h) * 2 * D + D + i] = 30.0f;
                }
            }
            std::vector<float> ones(D, 1.0f);
            dbuf<float>   dqf(qf.size()), dk(kin.size()), dv(vin.size()), dn(D), dq(static_cast<size_t>(N) * H * D),
                          dg(static_cast<size_t>(N) * H * D), dout(static_cast<size_t>(N) * H * D),
                          dout2(static_cast<size_t>(N) * H * D), dpart(static_cast<size_t>(16) * H * 16 * (D + 2));
            dbuf<uint8_t> kc(static_cast<size_t>(N) * rb), vc(static_cast<size_t>(N) * rb);
            dbuf<int32_t> dpos(1);
            dqf.up(qf);
            dk.up(kin);
            dv.up(vin);
            dn.up(ones);
            kern::attn_qkv_prep(dqf.p, dk.p, dv.p, dn.p, dn.p, dq.p, dg.p, kc.as<uint16_t>(), vc.as<uint16_t>(), nullptr,
                                0, false, N, H, 1, D, n_rot, base, 1e-6f, nullptr, cfg);
            // decode the last 2 rows; prefill the last 32 rows
            dpos.up({N - 2});
            const size_t r2 = static_cast<size_t>(N - 2) * H * D, r32 = static_cast<size_t>(N - 32) * H * D;
            kern::attn_decode(dq.p + r2, dg.p + r2, kc.as<uint16_t>(), vc.as<uint16_t>(), dpart.p, dout.p + r2, dpos.p,
                              2, H, 1, D, nullptr, cfg, n_rot, base);
            kern::attn_prefill(dq.p + r32, dg.p + r32, kc.as<uint16_t>(), vc.as<uint16_t>(), dout2.p + r32, N - 32, 32,
                               H, 1, D, nullptr, cfg, dpart.p, n_rot, base);
            CK(cudaDeviceSynchronize());
            const std::vector<float>   q  = dq.down(), o = dout.down(), o2 = dout2.down();
            const std::vector<uint8_t> kh = kc.down(), vh = vc.down();
            // the cache in the unrotated domain (K RoPE'd at k mod Lc)
            std::vector<float> K(static_cast<size_t>(N) * D), V(static_cast<size_t>(N) * D);
            for (int32_t j = 0; j < N; ++j) {
                ref::dequant_row(static_cast<int32_t>(fmt), kh.data() + static_cast<size_t>(j) * rb, D, kv::kv_group,
                                 K.data() + static_cast<size_t>(j) * D);
                ref::dequant_row(static_cast<int32_t>(fmt), vh.data() + static_cast<size_t>(j) * rb, D, kv::kv_group,
                                 V.data() + static_cast<size_t>(j) * D);
                if (fmt != kern::kv_fmt::f16) {
                    ref::fwht(K.data() + static_cast<size_t>(j) * D, D);
                    ref::fwht(V.data() + static_cast<size_t>(j) * D, D);
                }
            }
            double e_dec = 0.0, e_pf = 0.0, e_same = 0.0;
            for (int32_t b = 0; b < 2; ++b) {
                const int32_t qpos = N - 2 + b;
                for (int32_t h = 0; h < H; ++h) {
                    const float * qn = q.data() + (static_cast<size_t>(qpos) * H + h) * D;
                    std::vector<double> qd(qn, qn + D), qrot(D), out(D, 0.0), s(static_cast<size_t>(qpos) + 1);
                    // reference: query rotated so that (query angle) - (key angle k mod Lc) = ref::dca_rel(q, k)
                    double mx = -1e300;
                    for (int32_t k = 0; k <= qpos; ++k) {
                        const int32_t ap = ref::dca_rel(chunk, local, qpos, k) + k % (chunk - local);
                        ref::rope_apply(cfg.rope, base, n_rot, qpos, ap, qd.data(), qrot.data(), D);
                        double dot = 0.0;
                        for (int32_t i = 0; i < D; ++i) dot += qrot[i] * K[static_cast<size_t>(k) * D + i];
                        s[k] = dot / 16.0;
                        mx   = std::max(mx, s[k]);
                    }
                    double l = 0.0;
                    for (int32_t k = 0; k <= qpos; ++k) {
                        const double p = std::exp(s[k] - mx);
                        l += p;
                        for (int32_t i = 0; i < D; ++i) out[i] += p * V[static_cast<size_t>(k) * D + i];
                    }
                    for (auto & x : out) x /= l;
                    const size_t        off = (static_cast<size_t>(qpos) * H + h) * D;
                    std::vector<double> g(o.begin() + off, o.begin() + off + D), g2(o2.begin() + off, o2.begin() + off + D);
                    e_dec  = std::max(e_dec, rel_l2(g.data(), out.data(), D));
                    e_pf   = std::max(e_pf, rel_l2(g2.data(), out.data(), D));
                    e_same = std::max(e_same, rel_l2(g2.data(), g.data(), D));
                }
            }
            const char * fn = fmt == kern::kv_fmt::f16 ? "fp16" : "fwht_q4";
            std::printf("  %-8s %3dx %8d %14.3e %14.3e %16.3e\n", fn, ext, N, e_dec, e_pf, e_same);
            check(e_dec < 2e-3 && e_pf < 2e-3 && e_same < 1e-6,
                  std::string("DCA ") + fn + " " + std::to_string(ext) + "x: decode and prefill match FP64 DCA attention");
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------
// 5. engine path: prep -> prefill (tiled, packed tiles) vs split-KV decode on the same cache

void test_engine_path() {
    constexpr int32_t D = 256, H = 12, NKV = 2, n_rot = 64, N = 1024, T = 64, B = 8;
    const float       base = 10000000.0f;
    std::printf("\n== 5. Engine path (GQA %d/%d, head_dim %d, %d positions): attn_qkv_prep -> attn_prefill (tiled) and "
                "attn_decode (B=%d) ==\n", H, NKV, D, N, B);
    std::vector<float> qf = randn(static_cast<size_t>(N) * H * 2 * D, 51), kin = randn(static_cast<size_t>(N) * NKV * D, 52),
                       vin = randn(static_cast<size_t>(N) * NKV * D, 53), qn = randn(D, 54, 0.1f), kn = randn(D, 55, 0.1f);
    for (auto & w : qn) w += 1.0f;
    for (auto & w : kn) w += 1.0f;
    for (size_t i = 0; i < kin.size(); i += D) kin[i + 19] *= 30.0f; // an outlier channel
    dbuf<float> dqf(qf.size()), dk(kin.size()), dv(vin.size()), dqn(D), dkn(D);
    dqf.up(qf);
    dk.up(kin);
    dv.up(vin);
    dqn.up(qn);
    dkn.up(kn);
    std::vector<std::vector<float>> outs;
    std::printf("  %-8s %10s %18s %18s %18s\n", "format", "KV MiB", "prefill vs decode", "vs fp16 (decode)",
                "q un-rotated err");
    std::vector<float> q_f16;
    for (kern::kv_fmt fmt : {kern::kv_fmt::f16, kern::kv_fmt::fwht_q4, kern::kv_fmt::fwht_q3}) {
        kern::attn_cfg cfg;
        cfg.fmt = fmt;
        const size_t  u16 = kern::kv_layer_u16(fmt, N, NKV, D);
        dbuf<uint16_t> kc(u16), vc(u16);
        dbuf<float>    dq(static_cast<size_t>(N) * H * D), dg(dq.n), dpf(dq.n), ddec(dq.n),
                       dpart(static_cast<size_t>(B) * H * 16 * (D + 2));
        dbuf<int32_t>  dpos(1);
        // two prep calls (the engine's prefill chunks)
        kern::attn_qkv_prep(dqf.p, dk.p, dv.p, dqn.p, dkn.p, dq.p, dg.p, kc.p, vc.p, nullptr, 0, false, N - T, H, NKV, D,
                            n_rot, base, 1e-6f, nullptr, cfg);
        const size_t qo = static_cast<size_t>(N - T) * H, ko = static_cast<size_t>(N - T) * NKV;
        kern::attn_qkv_prep(dqf.p + qo * 2 * D, dk.p + ko * D, dv.p + ko * D, dqn.p, dkn.p, dq.p + qo * D, dg.p + qo * D,
                            kc.p, vc.p, nullptr, N - T, false, T, H, NKV, D, n_rot, base, 1e-6f, nullptr, cfg);
        kern::attn_prefill(dq.p + qo * D, dg.p + qo * D, kc.p, vc.p, dpf.p + qo * D, N - T, T, H, NKV, D, nullptr, cfg);
        dpos.up({N - B});
        const size_t bo = static_cast<size_t>(N - B) * H * D;
        kern::attn_decode(dq.p + bo, dg.p + bo, kc.p, vc.p, dpart.p, ddec.p + bo, dpos.p, B, H, NKV, D, nullptr, cfg);
        CK(cudaDeviceSynchronize());
        const std::vector<float> pf = dpf.down(), dc = ddec.down(), qq = dq.down();
        double e_pd = 0.0, e_16 = 0.0, e_q = 0.0;
        for (int32_t r = 0; r < B * H; ++r) {
            std::vector<double> a(pf.begin() + bo + r * D, pf.begin() + bo + (r + 1) * D);
            std::vector<double> b(dc.begin() + bo + r * D, dc.begin() + bo + (r + 1) * D);
            e_pd = std::max(e_pd, rel_l2(a.data(), b.data(), D));
            if (!outs.empty()) {
                std::vector<double> c(outs[0].begin() + bo + r * D, outs[0].begin() + bo + (r + 1) * D);
                e_16 = std::max(e_16, rel_l2(b.data(), c.data(), D));
            }
        }
        if (fmt == kern::kv_fmt::f16) {
            q_f16 = qq;
        } else {
            // the rotated query, transformed back, is the FP16 run's RoPE'd query
            for (int32_t r = 0; r < N * H; r += 97) {
                std::vector<double> a(qq.begin() + static_cast<size_t>(r) * D, qq.begin() + static_cast<size_t>(r + 1) * D);
                ref::fwht(a.data(), D);
                for (int32_t i = 0; i < D; ++i) e_q = std::max(e_q, std::fabs(a[i] - q_f16[static_cast<size_t>(r) * D + i]));
            }
        }
        outs.push_back(dc);
        const char * fn = fmt == kern::kv_fmt::f16 ? "fp16" : (fmt == kern::kv_fmt::fwht_q4 ? "fwht_q4" : "fwht_q3");
        std::printf("  %-8s %10.3f %18.3e %18.3e %18.3e\n", fn, 2.0 * u16 * 2 / 1048576.0, e_pd, e_16, e_q);
        check(e_pd < 2e-3 && e_q < 1e-5,
              std::string(fn) + ": tiled prefill agrees with split-KV decode; prep's rotated q inverts to the RoPE'd q");
    }
}

// ---------------------------------------------------------------------------------------------------------------
// 6. decode latency + KV footprint

void test_bench() {
    constexpr int32_t D = 256, H = 12, NKV = 2, n_layers = 17; // Qwen3.5-27B-class TP=2 card: 16 attention + MTP
    std::printf("\n== 6. Decode attention latency (B=1, GQA %d/%d per card, head_dim %d, %d splits) and KV VRAM ==\n", H,
                NKV, D, 16);
    std::printf("  %-7s %-22s %10s %12s %14s %10s\n", "ctx", "kernel", "us/call", "KV MiB/lyr", "KV MiB x17 lyr",
                "KV GB/s");
    cudaEvent_t e0, e1;
    CK(cudaEventCreate(&e0));
    CK(cudaEventCreate(&e1));
    for (int32_t N : {32768, 65536, 131072}) {
        std::vector<float> qh = randn(static_cast<size_t>(H) * D, 61, 0.5f), gh(static_cast<size_t>(H) * D, 1.0f);
        dbuf<float>   dq(qh.size()), dg(gh.size()), dout(qh.size()), dpart(static_cast<size_t>(H) * 16 * (D + 2));
        dbuf<int32_t> dpos(1);
        dq.up(qh);
        dg.up(gh);
        dpos.up({N - 1});
        double base_us = 0.0;
        for (int32_t variant = 0; variant < 4; ++variant) {
            const kern::kv_fmt fmt = variant == 2 ? kern::kv_fmt::fwht_q4
                                     : variant == 3 ? kern::kv_fmt::fwht_q3 : kern::kv_fmt::f16;
            const size_t   u16 = kern::kv_layer_u16(fmt, N, NKV, D);
            dbuf<uint16_t> kc(u16), vc(u16);
            const int64_t  rows = static_cast<int64_t>(N) * NKV;
            const uint32_t nb   = static_cast<uint32_t>((rows + 7) / 8);
            if (fmt == kern::kv_fmt::f16) {
                k_fill<kv::kv_f16><<<nb, 256>>>(kc.as<uint8_t>(), rows, 1u);
                k_fill<kv::kv_f16><<<nb, 256>>>(vc.as<uint8_t>(), rows, 2u);
            } else if (fmt == kern::kv_fmt::fwht_q4) {
                k_fill<kv::kv_q4><<<nb, 256>>>(kc.as<uint8_t>(), rows, 1u);
                k_fill<kv::kv_q4><<<nb, 256>>>(vc.as<uint8_t>(), rows, 2u);
            } else {
                k_fill<kv::kv_q3><<<nb, 256>>>(kc.as<uint8_t>(), rows, 1u);
                k_fill<kv::kv_q3><<<nb, 256>>>(vc.as<uint8_t>(), rows, 2u);
            }
            CK(cudaDeviceSynchronize());
            kern::attn_cfg cfg;
            cfg.fmt = fmt;
            kv::decode_args a{};
            a.q = dq.p;
            a.k_cache = kc.as<uint8_t>();
            a.v_cache = vc.as<uint8_t>();
            a.part = dpart.p;
            a.d_pos = dpos.p;
            a.n_head = H;
            a.n_kv = NKV;
            a.n_splits = 16;
            a.row_bytes = 2 * D;
            auto launch = [&]() {
                if (variant == 1) {
                    k_dec_f16_warp<<<dim3(16, H, 1), 256>>>(a);
                    k_dec_reduce<<<dim3(H, 1), D>>>(dpart.p, dout.p, H, 16, D);
                } else {
                    kern::attn_decode(dq.p, dg.p, kc.p, vc.p, dpart.p, dout.p, dpos.p, 1, H, NKV, D, nullptr, cfg);
                }
            };
            for (int32_t i = 0; i < 5; ++i) launch();
            CK(cudaDeviceSynchronize());
            const int32_t iters = 50;
            CK(cudaEventRecord(e0, nullptr));
            for (int32_t i = 0; i < iters; ++i) launch();
            CK(cudaEventRecord(e1, nullptr));
            CK(cudaEventSynchronize(e1));
            CK(cudaGetLastError());
            float ms = 0.0f;
            CK(cudaEventElapsedTime(&ms, e0, e1));
            const double us    = 1000.0 * ms / iters;
            const double mib   = 2.0 * static_cast<double>(u16) * 2.0 / 1048576.0;
            const double bytes = 2.0 * static_cast<double>(u16) * 2.0; // the layer's K and V once (unique bytes)
            if (variant == 0) base_us = us;
            const char * names[4] = {"fp16 (engine kernel)", "fp16 (warp core)", "fwht_q4 (warp core)",
                                     "fwht_q3 (warp core)"};
            std::printf("  %-7d %-22s %10.1f %12.2f %14.1f %10.1f   x%.2f vs engine fp16\n", N, names[variant], us, mib,
                        mib * n_layers, bytes / (us * 1e-6) / 1e9, base_us / us);
        }
    }
    CK(cudaEventDestroy(e0));
    CK(cudaEventDestroy(e1));
}

} // namespace

int main(int argc, char ** argv) {
    int32_t dev = 0;
    bool    bench = true;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--device") == 0 && i + 1 < argc) {
            dev = std::atoi(argv[++i]);
        } else if (std::strcmp(argv[i], "--skip-bench") == 0) {
            bench = false;
        } else {
            std::fprintf(stderr, "usage: %s [--device N] [--skip-bench]\n", argv[0]);
            return 2;
        }
    }
    CK(cudaSetDevice(dev));
    cudaDeviceProp prop;
    CK(cudaGetDeviceProperties(&prop, dev));
    std::printf("fnfl-kv-fwht-test on device %d: %s\n", dev, prop.name);

    test_fwht();
    test_parity();
    for (double margin : {8.0, 6.0}) {
        test_accuracy(32768, margin);
        test_accuracy(65536, margin);
    }
    test_rope();
    test_dca_attention();
    test_engine_path();
    if (bench) test_bench();

    std::printf("\n%s: %d failure(s)\n", g_fail == 0 ? "ALL PASS" : "FAILED", g_fail);
    return g_fail == 0 ? 0 : 1;
}
