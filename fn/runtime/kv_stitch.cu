// PoC Stream F: pre-RoPE KV chunk stitching and the CacheBlend divergence scorer (see fn/runtime/kv_stitch.h).
#include "fn/runtime/kv_stitch.h"

#include <algorithm>
#include <cmath>
#include <cstring>

#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace fn::runtime {

namespace {

// ---- element access ----

__device__ __forceinline__ float2 ld2(const __half * p) {
    return __half22float2(*reinterpret_cast<const __half2 *>(p));
}
__device__ __forceinline__ float2 ld2(const float * p) {
    return *reinterpret_cast<const float2 *>(p);
}
__device__ __forceinline__ void st2(__half * p, float2 v) {
    *reinterpret_cast<__half2 *>(p) = __floats2half2_rn(v.x, v.y);
}
__device__ __forceinline__ void st2(float * p, float2 v) {
    *reinterpret_cast<float2 *>(p) = v;
}
__device__ __forceinline__ float ld1(const __half * p) { return __half2float(*p); }
__device__ __forceinline__ float ld1(const float * p) { return *p; }

// four elements' bits, copied without conversion (V and the dims past n_rot)
template <class T> struct quad_bits;
template <> struct quad_bits<__half> { using type = uint2; };
template <> struct quad_bits<float> { using type = uint4; };
template <class T>
__device__ __forceinline__ void copy4(const T * src, T * dst) {
    using Q = typename quad_bits<T>::type;
    *reinterpret_cast<Q *>(dst) = *reinterpret_cast<const Q *>(src);
}

// ---- stitch ----

struct stitch_args {
    const void * k[stitch_max_chunks_per_launch];
    const void * v[stitch_max_chunks_per_launch];
    int32_t      start[stitch_max_chunks_per_launch];  // first flattened token of chunk c
    int32_t      dst[stitch_max_chunks_per_launch];
    int32_t      n_chunks;
    int32_t      total;
    int32_t      n_kv, head_dim, n_rot, dca_len;
    int32_t      pos_base;
    float        mscale;
    float        theta[stitch_max_rot / 2];
};

// sin and cos of (pos * th) with the product's rounding error folded back in (see the header), times ms
__device__ __forceinline__ void rot_sc(int32_t pos, float th, float ms, float & s, float & c) {
    const float fp = static_cast<float>(pos);  // exact below 2^24
    const float hi = fp * th;
    const float lo = fmaf(fp, th, -hi);  // fp * th - hi exactly; |lo| <= ulp(hi) / 2
    float sh, ch, sl, cl;
    sincosf(hi, &sh, &ch);
    sincosf(lo, &sl, &cl);  // small argument: the fast path
    s = fmaf(sh, cl, ch * sl) * ms;     // sin(hi + lo)
    c = fmaf(ch, cl, -(sh * sl)) * ms;  // cos(hi + lo)
}

template <class T>
__global__ void __launch_bounds__(256) stitch_kernel(const stitch_args a, T * __restrict__ kd, T * __restrict__ vd) {
    __shared__ const void * sk[stitch_max_chunks_per_launch];
    __shared__ const void * sv[stitch_max_chunks_per_launch];
    __shared__ int32_t      sstart[stitch_max_chunks_per_launch];
    __shared__ int32_t      sdst[stitch_max_chunks_per_launch];
    __shared__ float        sth[stitch_max_rot / 2];
    // constant indices only: a dynamically indexed kernel parameter would be copied to local memory per thread on CUDA
#pragma unroll
    for (int32_t i = 0; i < stitch_max_chunks_per_launch; ++i) {
        if (int32_t(threadIdx.x) == i) {
            sk[i] = a.k[i];
            sv[i] = a.v[i];
            sstart[i] = a.start[i];
            sdst[i] = a.dst[i];
        }
    }
#pragma unroll
    for (int32_t i = 0; i < stitch_max_rot / 2; ++i) {
        if (int32_t(threadIdx.x) == (i + stitch_max_chunks_per_launch) % 256) {
            sth[i] = a.theta[i];
        }
    }
    __syncthreads();

    const int32_t q        = a.head_dim >> 2;   // quads a head
    const int32_t rq       = a.n_rot >> 2;      // rotary quads (two NeoX pairs each)
    const int32_t half_rot = a.n_rot >> 1;
    const int64_t per_tok  = int64_t(a.n_kv) * q;
    const int64_t n_items  = int64_t(a.total) * per_tok;
    for (int64_t w = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; w < n_items; w += int64_t(gridDim.x) * blockDim.x) {
        const int32_t t = int32_t(w / per_tok);
        const int32_t r = int32_t(w - int64_t(t) * per_tok);
        const int32_t h = r / q;
        const int32_t j = r - h * q;
        int32_t lo = 0, hi = a.n_chunks - 1;
        while (lo < hi) {
            const int32_t mid = (lo + hi + 1) >> 1;
            if (sstart[mid] <= t) lo = mid; else hi = mid - 1;
        }
        const int32_t local = t - sstart[lo];
        const int32_t pos   = sdst[lo] + local;
        const size_t  so    = (size_t(local) * a.n_kv + h) * a.head_dim;
        const size_t  dof   = (size_t(pos) * a.n_kv + h) * a.head_dim;
        const T *     ks    = static_cast<const T *>(sk[lo]) + so;
        T *           kdst  = kd + dof;
        if (j < rq) {
            const int32_t p  = 2 * j;
            const float2  x0 = ld2(ks + p);
            const float2  x1 = ld2(ks + p + half_rot);
            const int32_t ap = a.pos_base + pos;  // absolute position
            const int32_t rp = a.dca_len > 0 ? ap % a.dca_len : ap;
            float s0, c0, s1, c1;
            rot_sc(rp, sth[p], a.mscale, s0, c0);
            rot_sc(rp, sth[p + 1], a.mscale, s1, c1);
            st2(kdst + p, make_float2(fmaf(x0.x, c0, -(x1.x * s0)), fmaf(x0.y, c1, -(x1.y * s1))));
            st2(kdst + p + half_rot, make_float2(fmaf(x0.x, s0, x1.x * c0), fmaf(x0.y, s1, x1.y * c1)));
        } else {
            const int32_t d = a.n_rot + 4 * (j - rq);
            copy4(ks + d, kdst + d);
        }
        if (sv[lo] != nullptr) {
            copy4(static_cast<const T *>(sv[lo]) + so + 4 * j, vd + dof + 4 * j);
        }
    }
}

// ---- divergence ----

// correctly rounded sqrt and division (the CPU replay's std::sqrt and /). HIP's __fsqrt_rn is the native (approximate)
// sqrt unless OCML_BASIC_ROUNDED_OPERATIONS is defined, while sqrtf and / are correctly rounded under hipcc's default
// -fhip-fp32-correctly-rounded-divide-sqrt; CUDA's __fsqrt_rn / __fdiv_rn are IEEE whatever the math flags.
__device__ __forceinline__ float sqrt_rn(float x) {
#if defined(__HIPCC__)
    return sqrtf(x);
#else
    return __fsqrt_rn(x);
#endif
}
__device__ __forceinline__ float div_rn(float x, float y) {
#if defined(__HIPCC__)
    return x / y;
#else
    return __fdiv_rn(x, y);
#endif
}

constexpr int32_t kScoreBlock = 256;  // 8 groups of 32 lanes, one token a group
constexpr int32_t kGroup      = 32;

template <class T>
__global__ void __launch_bounds__(kScoreBlock)
score_kernel(const T * __restrict__ a, const T * __restrict__ b, int32_t n_tok, int32_t dim, int32_t metric,
             float * __restrict__ scores) {
    __shared__ float s0[kScoreBlock], s1[kScoreBlock], s2[kScoreBlock];
    const int32_t tid = threadIdx.x, g = tid / kGroup, l = tid % kGroup;
    constexpr int32_t gpb = kScoreBlock / kGroup;
    for (int32_t base = blockIdx.x * gpb; base < n_tok; base += gridDim.x * gpb) {  // uniform trip count a block
        const int32_t t = base + g;
        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f;
        if (t < n_tok) {
            const T * ra = a + size_t(t) * dim;
            const T * rb = b + size_t(t) * dim;
            if (metric == 0) {
                for (int32_t d = l; d < dim; d += kGroup) {
                    const float df = ld1(ra + d) - ld1(rb + d);
                    acc0 = fmaf(df, df, acc0);
                }
            } else {
                for (int32_t d = l; d < dim; d += kGroup) {
                    const float x = ld1(ra + d), y = ld1(rb + d);
                    acc0 = fmaf(x, y, acc0);
                    acc1 = fmaf(x, x, acc1);
                    acc2 = fmaf(y, y, acc2);
                }
            }
        }
        s0[tid] = acc0;
        s1[tid] = acc1;
        s2[tid] = acc2;
        __syncthreads();
        for (int32_t off = kGroup / 2; off > 0; off >>= 1) {
            if (l < off) {
                s0[tid] = s0[tid] + s0[tid + off];
                s1[tid] = s1[tid] + s1[tid + off];
                s2[tid] = s2[tid] + s2[tid + off];
            }
            __syncthreads();
        }
        if (l == 0 && t < n_tok) {
            float sc;
            if (metric == 0) {
                sc = s0[tid];
            } else {
                const float den = sqrt_rn(s1[tid]) * sqrt_rn(s2[tid]);
                sc = den > 0.0f ? 1.0f - div_rn(s0[tid], den) : ((s1[tid] == 0.0f && s2[tid] == 0.0f) ? 0.0f : 1.0f);
            }
            scores[t] = sc;
        }
        __syncthreads();
    }
}

// order-preserving float key (ascending float -> ascending uint32)
__host__ __device__ __forceinline__ uint32_t fkey(float f) {
    uint32_t u;
    memcpy(&u, &f, 4);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

constexpr int32_t kSelBlock = 1024;
constexpr int32_t kSubHist  = 8;  // private histogram copies: lanes hitting one hot bin spread over 8 addresses

// exclusive scan of v over the block (Hillis-Steele, kSelBlock threads); returns the block total
__device__ int32_t block_excl_scan(int32_t v, int32_t * buf, int32_t & total) {
    const int32_t tid = threadIdx.x;
    buf[tid] = v;
    __syncthreads();
    for (int32_t off = 1; off < kSelBlock; off <<= 1) {
        const int32_t add = tid >= off ? buf[tid - off] : 0;
        __syncthreads();
        buf[tid] += add;
        __syncthreads();
    }
    const int32_t incl = buf[tid];
    total = buf[kSelBlock - 1];
    __syncthreads();
    return incl - v;
}

__global__ void __launch_bounds__(kSelBlock)
select_kernel(const float * __restrict__ scores, int32_t n, int32_t k, int32_t * __restrict__ sel) {
    __shared__ uint32_t hist[kSubHist][256];
    __shared__ int32_t  scan_buf[kSelBlock];
    __shared__ uint32_t sh_prefix, sh_mask;
    __shared__ int32_t  sh_rem;
    const int32_t tid = threadIdx.x;
    if (k >= n) {
        for (int32_t i = tid; i < n; i += kSelBlock) sel[i] = i;
        return;
    }
    if (tid == 0) {
        sh_prefix = 0;
        sh_mask = 0;
        sh_rem = k;
    }
    __syncthreads();
    // radix select of the k-th largest key, 8 bits a pass from the top
    for (int32_t shift = 24; shift >= 0; shift -= 8) {
        for (int32_t i = tid; i < kSubHist * 256; i += kSelBlock) (&hist[0][0])[i] = 0;
        __syncthreads();
        const uint32_t prefix = sh_prefix, mask = sh_mask;
        uint32_t * my = hist[tid % kSubHist];
#pragma unroll 8
        for (int32_t i = tid; i < n; i += kSelBlock) {
            const uint32_t key = fkey(scores[i]);
            if ((key & mask) == prefix) atomicAdd(&my[(key >> shift) & 255u], 1u);
        }
        __syncthreads();
        // bins summed over the copies, then a suffix scan: the bin whose keys above stay under rem and whose own
        // count reaches it holds the k-th largest (exactly one bin qualifies)
        const int32_t rem_now = sh_rem;
        int32_t       cnt     = 0;
        if (tid < 256) {
            uint32_t s = 0;
            for (int32_t c = 0; c < kSubHist; ++c) s += hist[c][tid];
            cnt = int32_t(s);
            scan_buf[tid] = cnt;
        }
        __syncthreads();
        for (int32_t off = 1; off < 256; off <<= 1) {
            const int32_t add = (tid < 256 && tid + off < 256) ? scan_buf[tid + off] : 0;
            __syncthreads();
            if (tid < 256) scan_buf[tid] += add;
            __syncthreads();
        }
        if (tid < 256) {
            const int32_t above = scan_buf[tid] - cnt;  // keys in higher bins under this prefix
            if (above < rem_now && above + cnt >= rem_now) {
                sh_prefix = prefix | (uint32_t(tid) << shift);
                sh_rem = rem_now - above;  // keys equal to the prefix still to take, at this depth
            }
        }
        if (tid == 0) sh_mask = mask | (255u << shift);
        __syncthreads();
    }
    const uint32_t thr = sh_prefix;
    const int32_t  rem = sh_rem;  // ties at thr to take, lowest index first
    // in-order compaction: thread tid owns indices [tid * seg, (tid + 1) * seg), seg a multiple of 8 (two 16-byte
    // loads a step, independent, so the L2 latency overlaps). Pass 1 counts keys above and at thr; one scan places the
    // ties (the first rem in index order are taken), a second scan places every thread's output; pass 2 writes.
    const int32_t seg = (((n + kSelBlock - 1) / kSelBlock) + 7) & ~7;
    const int32_t i0 = min(n, tid * seg), i1 = min(n, i0 + seg);
    const bool scores_aligned16 = (reinterpret_cast<uintptr_t>(scores) & 15u) == 0;
    auto load8 = [&](int32_t i, uint32_t (&k8)[8]) {
        if (scores_aligned16 && i + 8 <= i1) {
            const float4 a4 = *reinterpret_cast<const float4 *>(scores + i);
            const float4 b4 = *reinterpret_cast<const float4 *>(scores + i + 4);
            k8[0] = fkey(a4.x); k8[1] = fkey(a4.y); k8[2] = fkey(a4.z); k8[3] = fkey(a4.w);
            k8[4] = fkey(b4.x); k8[5] = fkey(b4.y); k8[6] = fkey(b4.z); k8[7] = fkey(b4.w);
        } else {
#pragma unroll
            for (int32_t u = 0; u < 8; ++u) k8[u] = i + u < i1 ? fkey(scores[i + u]) : 0u;
        }
    };
    int32_t n_gt = 0, n_eq = 0;
    for (int32_t i = i0; i < i1; i += 8) {
        uint32_t k8[8];
        load8(i, k8);
#pragma unroll
        for (int32_t u = 0; u < 8; ++u) {
            const bool in = i + u < i1;
            n_gt += (in && k8[u] > thr) ? 1 : 0;
            n_eq += (in && k8[u] == thr) ? 1 : 0;
        }
    }
    int32_t tot = 0;
    const int32_t eq_before = block_excl_scan(n_eq, scan_buf, tot);
    const int32_t eq_take   = max(0, min(n_eq, rem - eq_before));
    int32_t       out       = block_excl_scan(n_gt + eq_take, scan_buf, tot);
    int32_t       e         = 0;
    for (int32_t i = i0; i < i1; i += 8) {
        uint32_t k8[8];
        load8(i, k8);
#pragma unroll
        for (int32_t u = 0; u < 8; ++u) {
            if (i + u >= i1) continue;
            bool take = k8[u] > thr;
            if (k8[u] == thr) {
                take = e < eq_take;
                ++e;
            }
            if (take) sel[out++] = i + u;
        }
    }
}

int32_t sm_count() {
    int32_t dev = 0, n = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess) {
        return 32;
    }
    return std::max(1, n);
}

float half_to_float(uint16_t h) {
    const uint32_t s = uint32_t(h >> 15) << 31;
    const uint32_t e = (h >> 10) & 31u;
    uint32_t       m = h & 1023u;
    uint32_t       u;
    if (e == 0) {
        if (m == 0) {
            u = s;
        } else {  // subnormal: normalize
            int32_t ee = -1;
            do { m <<= 1; ++ee; } while ((m & 1024u) == 0);
            u = s | (uint32_t(127 - 15 - ee) << 23) | ((m & 1023u) << 13);
        }
    } else if (e == 31) {
        u = s | 0x7f800000u | (m << 13);
    } else {
        u = s | ((e + 112u) << 23) | (m << 13);
    }
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

}  // namespace

// ---- kv_stitcher ----

bool kv_stitcher::init(const stitch_geom & g, std::string & err) {
    if (g.n_kv < 1 || g.head_dim < 4 || g.head_dim % 4 != 0 || g.n_rot < 0 || g.n_rot % 4 != 0 ||
        g.n_rot > g.head_dim || g.n_rot > stitch_max_rot) {
        err = "kv_stitch: head_dim and n_rot multiples of 4, n_rot <= head_dim and <= " + std::to_string(stitch_max_rot);
        return false;
    }
    if (g.rope.mode == fn::kv::rope_ntk && g.rope.factor != 1.0f) {
        err = "kv_stitch: Dynamic NTK rotates by the sequence length, which a stitched chunk does not carry";
        return false;
    }
    if (g.rope.mode == fn::kv::rope_dca && fn::kv::dca_len(g.rope) < 1) {
        err = "kv_stitch: DCA chunk must exceed local";
        return false;
    }
    g_ = g;
    fn::kv::rope_cfg_finalize(g_.rope, g_.freq_base, g_.n_rot);
    theta_.assign(size_t(g_.n_rot / 2), 0.0f);
    for (int32_t p = 0; p < g_.n_rot / 2; ++p) {
        theta_[size_t(p)] = fn::kv::rope_theta(g_.rope, g_.freq_base, p, g_.n_rot, 0);
    }
    mscale_ = fn::kv::rope_mscale(g_.rope);
    return true;
}

int32_t kv_stitcher::rot_pos(int32_t pos) const {
    return g_.rope.mode == fn::kv::rope_dca ? fn::kv::dca_k_pos(g_.rope, pos) : pos;
}

bool kv_stitcher::apply(const std::vector<stitch_chunk> & chunks, void * k_dst, void * v_dst, int64_t cap, void * stream,
                        std::string & err, int32_t pos_base) const {
    if (theta_.size() != size_t(g_.n_rot / 2)) {
        err = "kv_stitch: not initialized";
        return false;
    }
    if (k_dst == nullptr || cap < 0 || pos_base < 0 || int64_t(pos_base) + cap > (int64_t(1) << 24)) {
        err = "kv_stitch: no destination, or positions past 2^24 (fp32-exact positions)";
        return false;
    }
    const size_t esz = g_.dtype == stitch_dtype::f16 ? 2 : 4;
    const size_t align = 4 * esz;
    auto misaligned = [&](const void * p) { return (reinterpret_cast<uintptr_t>(p) % align) != 0; };
    bool has_v = false;
    std::vector<std::pair<int64_t, int64_t>> spans;
    for (const stitch_chunk & c : chunks) {
        if (c.n_tok < 0 || c.dst_pos < 0 || int64_t(c.dst_pos) + c.n_tok > cap || (c.n_tok > 0 && c.k_raw == nullptr)) {
            err = "kv_stitch: a chunk outside the destination";
            return false;
        }
        if (misaligned(c.k_raw) || misaligned(c.v)) {
            err = "kv_stitch: chunk pointers must be 4-element aligned";
            return false;
        }
        has_v = has_v || c.v != nullptr;
        if (c.n_tok > 0) spans.emplace_back(c.dst_pos, int64_t(c.dst_pos) + c.n_tok);
    }
    if (misaligned(k_dst) || misaligned(v_dst) || (has_v && v_dst == nullptr)) {
        err = "kv_stitch: destination pointers must be 4-element aligned (and V given when a chunk has V)";
        return false;
    }
    std::sort(spans.begin(), spans.end());
    for (size_t i = 1; i < spans.size(); ++i) {
        if (spans[i].first < spans[i - 1].second) {
            err = "kv_stitch: two chunks overlap in the destination";
            return false;
        }
    }
    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    const int32_t      max_grid = sm_count() * 16;
    size_t c0 = 0;
    while (c0 < chunks.size()) {
        stitch_args a;
        std::memset(&a, 0, sizeof a);
        a.n_kv = g_.n_kv;
        a.head_dim = g_.head_dim;
        a.n_rot = g_.n_rot;
        a.dca_len = g_.rope.mode == fn::kv::rope_dca ? fn::kv::dca_len(g_.rope) : 0;
        a.mscale = mscale_;
        a.pos_base = pos_base;
        std::copy(theta_.begin(), theta_.end(), a.theta);
        int32_t total = 0, nc = 0;
        for (; c0 < chunks.size() && nc < stitch_max_chunks_per_launch; ++c0) {
            const stitch_chunk & c = chunks[c0];
            if (c.n_tok == 0) continue;
            a.k[nc] = c.k_raw;
            a.v[nc] = c.v;
            a.start[nc] = total;
            a.dst[nc] = c.dst_pos;
            total += c.n_tok;
            ++nc;
        }
        if (nc == 0) break;
        a.n_chunks = nc;
        a.total = total;
        const int64_t items = int64_t(total) * g_.n_kv * (g_.head_dim / 4);
        const int32_t grid = int32_t(std::min<int64_t>((items + 255) / 256, max_grid));
        if (g_.dtype == stitch_dtype::f16) {
            stitch_kernel<__half><<<grid, 256, 0, st>>>(a, static_cast<__half *>(k_dst), static_cast<__half *>(v_dst));
        } else {
            stitch_kernel<float><<<grid, 256, 0, st>>>(a, static_cast<float *>(k_dst), static_cast<float *>(v_dst));
        }
        const cudaError_t e = cudaGetLastError();
        if (e != cudaSuccess) {
            err = std::string("kv_stitch: launch: ") + cudaGetErrorString(e);
            return false;
        }
    }
    return true;
}

// ---- divergence ----

int32_t stitch_topk_count(int32_t n_tok, float frac) {
    if (n_tok <= 0 || !(frac > 0.0f)) return 0;
    if (frac >= 1.0f) return n_tok;
    // frac at 1e-6 resolution first: 0.15f is 0.15000000596, and ceil(0.15000000596 * 100) would be 16, not 15
    const double f = std::round(double(frac) * 1e6) / 1e6;
    const double k = std::ceil(f * double(n_tok) - 1e-9);
    return int32_t(std::min<double>(std::max<double>(k, 0.0), double(n_tok)));
}

bool score_stitch_divergence(const void * cached, const void * fresh, stitch_dtype dtype, int32_t n_tok, int32_t dim,
                             diverge_metric metric, int32_t k, float * scores, int32_t * sel, void * stream,
                             std::string & err) {
    if (n_tok < 0 || n_tok > (1 << 24) || dim < 1 || k < 0 || k > n_tok || (n_tok > 0 && (!cached || !fresh || !scores)) ||
        (k > 0 && !sel)) {
        err = "divergence: bad arguments";
        return false;
    }
    if (n_tok == 0) return true;
    const cudaStream_t st   = static_cast<cudaStream_t>(stream);
    const int32_t      gpb  = kScoreBlock / kGroup;
    const int32_t      grid = std::min<int32_t>((n_tok + gpb - 1) / gpb, sm_count() * 32);
    if (dtype == stitch_dtype::f16) {
        score_kernel<__half><<<grid, kScoreBlock, 0, st>>>(static_cast<const __half *>(cached),
                                                            static_cast<const __half *>(fresh), n_tok, dim,
                                                            int32_t(metric), scores);
    } else {
        score_kernel<float><<<grid, kScoreBlock, 0, st>>>(static_cast<const float *>(cached),
                                                           static_cast<const float *>(fresh), n_tok, dim,
                                                           int32_t(metric), scores);
    }
    if (k > 0) {
        select_kernel<<<1, kSelBlock, 0, st>>>(scores, n_tok, k, sel);
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        err = std::string("divergence: launch: ") + cudaGetErrorString(e);
        return false;
    }
    return true;
}

void score_stitch_divergence_ref(const void * cached, const void * fresh, stitch_dtype dtype, int32_t n_tok,
                                 int32_t dim, diverge_metric metric, std::vector<float> & scores) {
    scores.assign(size_t(std::max(n_tok, 0)), 0.0f);
    auto get = [&](const void * base, size_t i) -> float {
        if (dtype == stitch_dtype::f16) return half_to_float(static_cast<const uint16_t *>(base)[i]);
        return static_cast<const float *>(base)[i];
    };
    float s0[kGroup], s1[kGroup], s2[kGroup];
    for (int32_t t = 0; t < n_tok; ++t) {
        const size_t row = size_t(t) * size_t(dim);
        for (int32_t l = 0; l < kGroup; ++l) {
            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f;
            for (int32_t d = l; d < dim; d += kGroup) {
                const float x = get(cached, row + size_t(d)), y = get(fresh, row + size_t(d));
                if (metric == diverge_metric::l2) {
                    const float df = x - y;
                    a0 = std::fma(df, df, a0);
                } else {
                    a0 = std::fma(x, y, a0);
                    a1 = std::fma(x, x, a1);
                    a2 = std::fma(y, y, a2);
                }
            }
            s0[l] = a0;
            s1[l] = a1;
            s2[l] = a2;
        }
        for (int32_t off = kGroup / 2; off > 0; off >>= 1) {
            for (int32_t l = 0; l < off; ++l) {
                s0[l] = s0[l] + s0[l + off];
                s1[l] = s1[l] + s1[l + off];
                s2[l] = s2[l] + s2[l + off];
            }
        }
        float sc;
        if (metric == diverge_metric::l2) {
            sc = s0[0];
        } else {
            const float den = std::sqrt(s1[0]) * std::sqrt(s2[0]);
            sc = den > 0.0f ? 1.0f - s0[0] / den : ((s1[0] == 0.0f && s2[0] == 0.0f) ? 0.0f : 1.0f);
        }
        scores[size_t(t)] = sc;
    }
}

void select_topk_ref(const std::vector<float> & scores, int32_t k, std::vector<int32_t> & sel) {
    const int32_t n = int32_t(scores.size());
    k = std::max(0, std::min(k, n));
    std::vector<int32_t> idx(static_cast<size_t>(n));
    for (int32_t i = 0; i < n; ++i) idx[size_t(i)] = i;
    std::stable_sort(idx.begin(), idx.end(),
                     [&](int32_t a, int32_t b) { return fkey(scores[size_t(a)]) > fkey(scores[size_t(b)]); });
    sel.assign(idx.begin(), idx.begin() + k);
    std::sort(sel.begin(), sel.end());
}

}  // namespace fn::runtime
