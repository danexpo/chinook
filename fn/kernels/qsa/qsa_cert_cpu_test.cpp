// Feature #13: CPU-only verification test for SYM_INT8 + Seeded 16-Subset Certified Exact QSA Rejection.
// Runs with zero GPU calls (safe with HIP_VISIBLE_DEVICES="" / CUDA_VISIBLE_DEVICES="").

#include "fn/kernels/qsa/qsa.h"
#include "fn/model/shapes.h"
#include "fn/model/state.h"

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <string>
#include <vector>

#define QSA_CHECK(cond, msg)                                                                  \
    do {                                                                                      \
        if (!(cond)) {                                                                        \
            std::fprintf(stderr, "FAIL %s:%d: %s (%s)\n", __FILE__, __LINE__, (msg), #cond);  \
            std::exit(1);                                                                     \
        }                                                                                     \
    } while (0)

namespace {

namespace q = fn::qsa;

constexpr int32_t HD = q::head_dim;
constexpr int32_t NH = q::n_idx_head;
constexpr int32_t TOP_K = q::top_blocks;

float ftz(float x) {
    return std::fabs(x) < FLT_MIN ? std::copysign(0.0f, x) : x;
}
float fadd(float a, float b) { return ftz(ftz(a) + ftz(b)); }
float ffma(float a, float b, float c) { return ftz(std::fma(ftz(a), ftz(b), ftz(c))); }

uint32_t f32_bits(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    return u;
}
float bits_f32(uint32_t u) {
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

uint32_t select_key(float v) {
    if (!(v > -INFINITY)) return 0u;
    uint32_t b = f32_bits(v);
    if ((b & 0x7f800000u) == 0) b = 0;
    return b ^ ((b >> 31) ? 0xffffffffu : 0x80000000u);
}

uint64_t order_value(uint32_t key, int32_t blk) {
    constexpr int32_t blk_bits = 18;
    constexpr uint32_t blk_mask = (1u << blk_bits) - 1u;
    return (static_cast<uint64_t>(key) << blk_bits) | static_cast<uint64_t>(blk_mask - static_cast<uint32_t>(blk));
}

float score_ref(const float * s, const float * q_row) {
    float d[NH];
    for (int h = 0; h < NH; ++h) {
        const float * qq = q_row + h * HD;
        float acc = 0.0f;
        for (int e = 0; e < HD; ++e) {
            acc = ffma(s[e], qq[e], acc);
        }
        d[h] = acc > 0.0f ? acc : 0.0f;
    }
    return fadd(fadd(fadd(d[0], d[1]), d[2]), d[3]);
}

float f16_to_f32(uint16_t h) {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1fu;
    const uint32_t mant = h & 0x03ffu;
    if (exp == 0) {
        if (mant == 0) return bits_f32(sign);
        float v = std::ldexp(static_cast<float>(mant), -24);
        return sign ? -v : v;
    }
    if (exp == 31) return bits_f32(sign | 0x7f800000u | (mant << 13));
    return bits_f32(sign | ((exp + 112u) << 23) | (mant << 13));
}

uint16_t f32_to_f16_rn(float f) {
    const uint32_t u = f32_bits(f);
    const uint32_t sign = (u >> 16) & 0x8000u;
    const uint32_t mag = u & 0x7fffffffu;
    if (mag > 0x7f800000u) return static_cast<uint16_t>(sign | 0x7e00u);
    if (mag >= 0x477ff000u) return static_cast<uint16_t>(sign | 0x7c00u);
    if (mag < 0x38800000u) {
        float a = std::fabs(f);
        uint32_t m = static_cast<uint32_t>(std::nearbyint(std::ldexp(a, 24)));
        return static_cast<uint16_t>(sign | m);
    }
    const uint32_t h_exp = ((mag >> 23) - 112u) << 10;
    const uint32_t mant = (mag >> 13) & 0x3ffu;
    const uint32_t rem = mag & 0x1fffu;
    uint32_t h = h_exp | mant;
    if (rem > 0x1000u || (rem == 0x1000u && (h & 1u))) ++h;
    return static_cast<uint16_t>(sign | h);
}

// Mirrors qsa.cu f32_to_f16_up_nonneg
uint16_t f32_to_f16_up_nonneg(float x) {
    if (!(x > 0.0f)) return std::isnan(x) ? 0x7c00u : 0x0000u;
    if (x > 65504.0f) return 0x7c00u;
    uint16_t h = f32_to_f16_rn(x);
    if (f16_to_f32(h) < x && h < 0x7c00u) ++h;
    return h;
}

// Mirrors qsa.cu write_coarse_warp tiled SYM_INT8 packing
void pack_coarse_block(const float * k, uint8_t * coarse_base, int32_t b) {
    bool bad = false;
    float amax = 0.0f;
    for (int e = 0; e < HD; ++e) {
        if (!std::isfinite(k[e])) bad = true;
        amax = std::fmax(amax, std::fabs(k[e]));
    }
    const uint16_t scale_f16 = bad ? 0x0000u : f32_to_f16_up_nonneg(amax * (1.0f / 127.0f) * 1.000002f);
    const float s = f16_to_f32(scale_f16);
    int8_t qm[HD] = {};
    float err_sq = 0.0f;
    bool any_diff = false;
    if (!bad && s > 0.0f && std::isfinite(s)) {
        const float inv_s = 1.0f / s;
        for (int e = 0; e < HD; ++e) {
            int32_t qi = static_cast<int32_t>(std::nearbyint(k[e] * inv_s));
            qi = std::max(-127, std::min(127, qi));
            qm[e] = static_cast<int8_t>(qi);
            const float diff = std::fma(-s, static_cast<float>(qi), k[e]);
            if (diff != 0.0f) any_diff = true;
            err_sq = std::fma(diff, diff, err_sq);
        }
    } else if (!bad && amax > 0.0f) {
        bad = true;
    }
    const float eps_val = (bad || !std::isfinite(err_sq))
                              ? INFINITY
                              : (err_sq > 0.0f ? std::fma(std::sqrt(err_sq), 1.0001f, 1e-6f * amax) : 0.0f);
    uint16_t eps_f16 = f32_to_f16_up_nonneg(eps_val);
    if (!bad && any_diff && eps_f16 == 0u) eps_f16 = 1u;

    const int32_t tile = b / q::tile_blocks;
    const int32_t lb = b % q::tile_blocks;
    uint32_t * coarse_tile = reinterpret_cast<uint32_t *>(coarse_base + static_cast<size_t>(tile) * q::coarse_tile_bytes);
    for (int c = 0; c < q::coarse_chunks; ++c) {
        for (int g = 0; g < 4; ++g) {
            const int e = c * 16 + g * 4;
            const uint32_t packed = static_cast<uint32_t>(static_cast<uint8_t>(qm[e])) |
                                    (static_cast<uint32_t>(static_cast<uint8_t>(qm[e + 1])) << 8) |
                                    (static_cast<uint32_t>(static_cast<uint8_t>(qm[e + 2])) << 16) |
                                    (static_cast<uint32_t>(static_cast<uint8_t>(qm[e + 3])) << 24);
            coarse_tile[c * (q::tile_blocks * 4) + lb * 4 + g] = packed;
        }
    }
    coarse_tile[q::coarse_chunks * (q::tile_blocks * 4) + lb] =
        static_cast<uint32_t>(scale_f16) | (static_cast<uint32_t>(eps_f16) << 16);
}

// Mirrors qsa.cu cert_coarse_kernel + cert_seed_filter_kernel + cert_exact_score_kernel + cert_select_kernel
struct CertCpuResult {
    std::vector<int32_t> top_blocks;
    int32_t n_surv = 0;
    int64_t bound_violations = 0;
    bool fell_back = false;
};

CertCpuResult run_cert_cpu_model(const std::vector<float> & summaries, const uint8_t * coarse, int32_t n_blocks,
                                 const float * q_row, const std::vector<uint32_t> & exact_keys) {
    CertCpuResult res;
    // Query norms
    float norm_qm[16] = {};
    float q_norm_sum = 0.0f;
    bool q_bad = false;
    for (int i = 0; i < NH * HD; ++i) {
        if (!std::isfinite(q_row[i])) q_bad = true;
    }
    for (int mask = 1; mask < 16; ++mask) {
        float sq = 0.0f;
        for (int e = 0; e < HD; ++e) {
            float acc = 0.0f;
            for (int h = 0; h < NH; ++h) {
                if ((mask >> h) & 1) acc += q_row[h * HD + e];
            }
            sq = std::fma(acc, acc, sq);
        }
        norm_qm[mask] = (q_bad || !std::isfinite(sq)) ? INFINITY : (sq > 0.0f ? std::fma(std::sqrt(sq), 1.0001f, 1e-30f) : 0.0f);
        if (mask == 1 || mask == 2 || mask == 4 || mask == 8) q_norm_sum += norm_qm[mask];
    }
    q_norm_sum = (q_bad || !std::isfinite(q_norm_sum)) ? INFINITY : q_norm_sum * 1.0001f;

    // Pass 1: coarse scan
    std::vector<uint32_t> u_keys(static_cast<size_t>(n_blocks));
    std::vector<uint16_t> s_hi(static_cast<size_t>(n_blocks));
    for (int32_t b = 0; b < n_blocks; ++b) {
        const int32_t tile = b / q::tile_blocks;
        const int32_t lb = b % q::tile_blocks;
        const uint32_t * coarse_tile = reinterpret_cast<const uint32_t *>(coarse + static_cast<size_t>(tile) * q::coarse_tile_bytes);
        const uint32_t meta = coarse_tile[q::coarse_chunks * (q::tile_blocks * 4) + lb];
        const float scale = f16_to_f32(static_cast<uint16_t>(meta & 0xffffu));
        const float eps = f16_to_f32(static_cast<uint16_t>(meta >> 16));
        const bool meta_ok = std::isfinite(scale) && std::isfinite(eps);
        float acc[NH] = {};
        for (int c = 0; c < q::coarse_chunks; ++c) {
            for (int g = 0; g < 4; ++g) {
                const uint32_t w = coarse_tile[c * (q::tile_blocks * 4) + lb * 4 + g];
                const float sv[4] = {
                    static_cast<float>(static_cast<int8_t>(w)),
                    static_cast<float>(static_cast<int8_t>(w >> 8)),
                    static_cast<float>(static_cast<int8_t>(w >> 16)),
                    static_cast<float>(static_cast<int8_t>(w >> 24)),
                };
                const int e0 = c * 16 + g * 4;
                for (int h = 0; h < NH; ++h) {
                    const float * qq = q_row + h * HD + e0;
                    acc[h] = std::fma(sv[0], qq[0], acc[h]);
                    acc[h] = std::fma(sv[1], qq[1], acc[h]);
                    acc[h] = std::fma(sv[2], qq[2], acc[h]);
                    acc[h] = std::fma(sv[3], qq[3], acc[h]);
                }
            }
        }
        const float d0 = scale * acc[0], d1 = scale * acc[1], d2 = scale * acc[2], d3 = scale * acc[3];
        const float s01 = d0 + d1, s02 = d0 + d2, s12 = d1 + d2, s012 = s01 + d2;
        const float ss[16] = {0.0f, d0, d1, s01, d2, s02, s12, s012,
                              d3, d0 + d3, d1 + d3, s01 + d3, d2 + d3, s02 + d3, s12 + d3, s012 + d3};
        float u = 0.0f;
        for (int m = 1; m < 16; ++m) u = std::fmax(u, std::fma(norm_qm[m], eps, ss[m]));
        const float knorm_ub = std::fma(1436.8415f, scale, eps);
        const float fp_margin = (knorm_ub == 0.0f) ? 0.0f : std::fma(6.0e-5f * q_norm_sum, knorm_ub, 1.0e-30f);
        const float u_safe = (!meta_ok || !std::isfinite(q_norm_sum) || !std::isfinite(fp_margin) || !std::isfinite(u))
                                 ? INFINITY
                                 : (u + fp_margin);
        u_keys[static_cast<size_t>(b)] = select_key(u_safe);
        const float stilde = ((std::fmax(0.0f, d0) + std::fmax(0.0f, d1)) + std::fmax(0.0f, d2)) + std::fmax(0.0f, d3);
        s_hi[static_cast<size_t>(b)] = static_cast<uint16_t>(select_key(stilde) >> 16);
        if (exact_keys[static_cast<size_t>(b)] > u_keys[static_cast<size_t>(b)]) {
            ++res.bound_violations;
        }
    }

    // Pass 2: 12-bit histogram seeding + exact tau_seed + survivor filtering
    uint32_t hist[4096] = {};
    for (int32_t b = 0; b < n_blocks; ++b) {
        const uint16_t h = s_hi[static_cast<size_t>(b)];
        const int bn = h >= 0x8000u ? std::min(4095, static_cast<int>((h - 0x8000u) >> 3)) : 0;
        ++hist[bn];
    }
    int seed_bin = 0, acc_cnt = 0;
    for (int bn = 4095; bn >= 0; --bn) {
        acc_cnt += static_cast<int>(hist[bn]);
        if (acc_cnt >= TOP_K) {
            seed_bin = bn;
            break;
        }
    }
    std::vector<int32_t> seeds;
    seeds.reserve(TOP_K);
    for (int32_t b = 0; b < n_blocks; ++b) {
        const uint16_t h = s_hi[static_cast<size_t>(b)];
        const int bn = h >= 0x8000u ? std::min(4095, static_cast<int>((h - 0x8000u) >> 3)) : 0;
        if (bn > seed_bin) seeds.push_back(b);
    }
    for (int32_t b = 0; b < n_blocks && static_cast<int32_t>(seeds.size()) < TOP_K; ++b) {
        const uint16_t h = s_hi[static_cast<size_t>(b)];
        const int bn = h >= 0x8000u ? std::min(4095, static_cast<int>((h - 0x8000u) >> 3)) : 0;
        if (bn == seed_bin) seeds.push_back(b);
    }
    QSA_CHECK(static_cast<int32_t>(seeds.size()) == TOP_K, "seed count == 512");

    uint64_t tau_seed = ~0ull;
    for (int32_t sb : seeds) {
        const float sc = score_ref(&summaries[static_cast<size_t>(sb) * HD], q_row);
        const uint64_t ov = order_value(select_key(sc), sb);
        if (ov < tau_seed) tau_seed = ov;
    }

    const int32_t surv_cap = std::max<int32_t>(2048, n_blocks / 4);
    std::vector<int32_t> surv_ids;
    for (int32_t b = 0; b < n_blocks; ++b) {
        if (order_value(u_keys[static_cast<size_t>(b)], b) >= tau_seed) {
            surv_ids.push_back(b);
        }
    }
    res.n_surv = static_cast<int32_t>(surv_ids.size());
    if (res.n_surv > surv_cap) {
        res.fell_back = true;
        // Fallback: exact top-512 over all blocks
        std::vector<std::pair<uint64_t, int32_t>> all(static_cast<size_t>(n_blocks));
        for (int32_t b = 0; b < n_blocks; ++b) {
            all[static_cast<size_t>(b)] = {order_value(exact_keys[static_cast<size_t>(b)], b), b};
        }
        std::nth_element(all.begin(), all.begin() + TOP_K, all.end(),
                         [](const auto & a, const auto & b) { return a.first > b.first; });
        res.top_blocks.resize(TOP_K);
        for (int i = 0; i < TOP_K; ++i) res.top_blocks[i] = all[i].second;
        std::sort(res.top_blocks.begin(), res.top_blocks.end());
        return res;
    }

    // Pass 3 & 4: exact score on survivors only + top-512 + bitonic sort ascending
    std::vector<std::pair<uint64_t, int32_t>> scands;
    scands.reserve(surv_ids.size());
    for (int32_t b : surv_ids) {
        const float sc = score_ref(&summaries[static_cast<size_t>(b) * HD], q_row);
        scands.emplace_back(order_value(select_key(sc), b), b);
    }
    std::nth_element(scands.begin(), scands.begin() + TOP_K, scands.end(),
                     [](const auto & a, const auto & b) { return a.first > b.first; });
    std::vector<uint32_t> sel(TOP_K);
    for (int i = 0; i < TOP_K; ++i) sel[i] = static_cast<uint32_t>(scands[i].second);
    // Bitonic sort ascending (exact mirror of cert_select_kernel)
    for (int k = 2; k <= TOP_K; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            for (int tid = 0; tid < TOP_K; ++tid) {
                const int ixj = tid ^ j;
                if (ixj > tid) {
                    const bool asc = (tid & k) == 0;
                    if ((asc && sel[tid] > sel[ixj]) || (!asc && sel[tid] < sel[ixj])) {
                        std::swap(sel[tid], sel[ixj]);
                    }
                }
            }
        }
    }
    res.top_blocks.resize(TOP_K);
    for (int i = 0; i < TOP_K; ++i) res.top_blocks[i] = static_cast<int32_t>(sel[i]);
    return res;
}

std::vector<int32_t> exact_top_k(const std::vector<uint32_t> & exact_keys) {
    const int32_t n = static_cast<int32_t>(exact_keys.size());
    std::vector<std::pair<uint64_t, int32_t>> cand(static_cast<size_t>(n));
    for (int32_t b = 0; b < n; ++b) {
        cand[static_cast<size_t>(b)] = {order_value(exact_keys[static_cast<size_t>(b)], b), b};
    }
    std::nth_element(cand.begin(), cand.begin() + TOP_K, cand.end(),
                     [](const auto & a, const auto & b) { return a.first > b.first; });
    std::vector<int32_t> out(TOP_K);
    for (int i = 0; i < TOP_K; ++i) out[i] = cand[i].second;
    std::sort(out.begin(), out.end());
    return out;
}

} // namespace

int main() {
    printf("== Feature #13 CPU-only QSA Cert Unit Test ==\n");

    // 1. Default OFF invariant & zero-byte allocation when OFF
    QSA_CHECK(!q::cert_enabled(), "cert_enabled must default to OFF");
    QSA_CHECK(q::coarse_bytes(32) == 4224, "1 tile = 4,224 B (132 B/block)");
    QSA_CHECK(q::coarse_bytes(33) == 8448, "2 tiles = 8,448 B");
    QSA_CHECK(q::coarse_bytes(65536) == 65536ull * 132ull, "65536 blocks = 132 B/block exact");

    const size_t ws_off = q::workspace_bytes(262144, false);
    const size_t ws_on = q::workspace_bytes(262144, true);
    QSA_CHECK(ws_on > ws_off, "cert workspace must be larger when enabled");
    std::vector<uint8_t> mem(ws_on + 32, 0);
    void * aligned_mem = reinterpret_cast<void *>((reinterpret_cast<uintptr_t>(mem.data()) + 15u) & ~uintptr_t(15u));
    const q::workspace w0 = q::carve(aligned_mem, 262144, false);
    QSA_CHECK(w0.cert_s_hi == nullptr && w0.cert_surv_ids == nullptr && w0.stride_surv == 0, "carve(off) null cert");
    const q::workspace w1 = q::carve(aligned_mem, 262144, true);
    QSA_CHECK(w1.cert_s_hi != nullptr && w1.cert_surv_ids != nullptr && w1.cert_surv_keys != nullptr &&
                  w1.cert_q != nullptr && w1.cert_surv_cnt != nullptr && w1.cert_fallback != nullptr,
              "carve(on) non-null cert");
    QSA_CHECK((reinterpret_cast<uintptr_t>(w1.cert_s_hi) & 15u) == 0, "cert_s_hi 16B aligned");
    QSA_CHECK((reinterpret_cast<uintptr_t>(w1.cert_surv_ids) & 15u) == 0, "cert_surv_ids 16B aligned");
    QSA_CHECK((reinterpret_cast<uintptr_t>(w1.cert_surv_keys) & 15u) == 0, "cert_surv_keys 16B aligned");
    QSA_CHECK((reinterpret_cast<uintptr_t>(w1.cert_q) & 15u) == 0, "cert_q 16B aligned");
    QSA_CHECK(w1.stride_surv == 16384, "stride_surv == 16384 for 65536 blocks");

    // 2. state_classes: 0 extra bytes when qsa_cert=false; non-pooled slot_class when qsa_cert=true
    fn::model::state_params sp;
    sp.n_cells = 262144;
    sp.chunk_rows = 3072;
    sp.ple_conv_kernel = 4;
    sp.ple_ngram = 1;
    sp.qsa_cert = false;
    const auto cls_off = fn::model::state_classes(sp);
    for (const auto & c : cls_off) {
        QSA_CHECK(c.name.find("QSA_CERT") == std::string::npos, "no QSA_CERT class when off");
    }
    sp.qsa_cert = true;
    const auto cls_on = fn::model::state_classes(sp);
    bool found_target_coarse = false, found_draft_coarse = false;
    for (const auto & c : cls_on) {
        if (c.name == "target index coarse (QSA_CERT)") {
            found_target_coarse = true;
            QSA_CHECK(fn::model::slot_class(c.name) && !fn::model::pooled_class(c.name),
                      "target coarse must be non-pooled slot_class");
        }
        if (c.name == "draft index coarse (QSA_CERT)") {
            found_draft_coarse = true;
            QSA_CHECK(fn::model::slot_class(c.name) && !fn::model::pooled_class(c.name),
                      "draft coarse must be non-pooled slot_class");
        }
    }
    QSA_CHECK(found_target_coarse && found_draft_coarse, "both coarse classes present when qsa_cert=true");
    printf("  [PASS] storage layout, zero-cost default OFF, and state_classes wiring\n");

    // 3. Test f32_to_f16_up_nonneg on boundary probes
    const float probes[] = {0.0f, 1e-35f, 1e-25f, std::ldexp(1.0f, -24), 1e-5f, 0.123456f, 1.0f, 65504.0f, 65505.0f,
                            1e10f, INFINITY, NAN};
    for (float x : probes) {
        uint16_t h = f32_to_f16_up_nonneg(x);
        float back = f16_to_f32(h);
        if (std::isnan(x)) {
            QSA_CHECK(h == 0x7c00u, "NaN maps to +Inf");
        } else {
            QSA_CHECK(back >= x, "f32_to_f16_up_nonneg >= x");
        }
    }
    printf("  [PASS] f32_to_f16_up_nonneg directed ceiling probes\n");

    // 4. End-to-end exactness on anisotropic clustered, all_tied, ulp_tie_stress, and extreme values
    const int32_t N = 16384; // 64K context
    std::mt19937 rng(42);
    std::normal_distribution<float> norm01(0.0f, 1.0f);

    for (int mode = 0; mode < 4; ++mode) {
        const char * name = mode == 0 ? "aniso_clustered" : mode == 1 ? "all_tied" : mode == 2 ? "ulp_tie_stress" : "extreme_edge";
        std::vector<float> sums(static_cast<size_t>(N) * HD, 0.0f);
        std::vector<float> q_row(static_cast<size_t>(NH) * HD, 0.0f);
        for (float & v : q_row) v = norm01(rng);

        if (mode == 0) {
            std::vector<float> drift(HD);
            for (float & v : drift) v = 0.5f * norm01(rng);
            for (int32_t b = 0; b < N; ++b) {
                const bool hot = (b % 37 == 0);
                for (int e = 0; e < HD; ++e) {
                    sums[static_cast<size_t>(b) * HD + e] = drift[e] + (hot ? 2.5f * q_row[e] : 0.6f * norm01(rng));
                }
            }
        } else if (mode == 1) {
            std::vector<float> k0(HD);
            for (float & v : k0) v = norm01(rng);
            for (int32_t b = 0; b < N; ++b) {
                std::memcpy(&sums[static_cast<size_t>(b) * HD], k0.data(), HD * sizeof(float));
            }
        } else if (mode == 2) {
            std::vector<float> k0(HD);
            for (float & v : k0) v = norm01(rng);
            std::uniform_int_distribution<int> ulp(-3, 3);
            for (int32_t b = 0; b < N; ++b) {
                for (int e = 0; e < HD; ++e) {
                    float v = (b < 1024) ? k0[e] : norm01(rng);
                    if (b < 1024) {
                        int d = ulp(rng);
                        while (d > 0) { v = std::nextafter(v, INFINITY); --d; }
                        while (d < 0) { v = std::nextafter(v, -INFINITY); ++d; }
                    }
                    sums[static_cast<size_t>(b) * HD + e] = v;
                }
            }
        } else {
            // Mix normal, all-zero, subnormal-underflow (1e-25f), huge FP16-overflow (1e7f), and NaN blocks
            for (int32_t b = 0; b < N; ++b) {
                for (int e = 0; e < HD; ++e) {
                    if (b < 10) sums[static_cast<size_t>(b) * HD + e] = 0.0f;
                    else if (b < 20) sums[static_cast<size_t>(b) * HD + e] = 1e-25f * norm01(rng);
                    else if (b < 30) sums[static_cast<size_t>(b) * HD + e] = 1e7f * std::fabs(norm01(rng));
                    else if (b == 30 && e == 0) sums[static_cast<size_t>(b) * HD + e] = NAN;
                    else sums[static_cast<size_t>(b) * HD + e] = norm01(rng);
                }
            }
        }

        std::vector<uint8_t> coarse(q::coarse_bytes(N), 0);
        std::vector<uint32_t> exact_keys(static_cast<size_t>(N));
        for (int32_t b = 0; b < N; ++b) {
            pack_coarse_block(&sums[static_cast<size_t>(b) * HD], coarse.data(), b);
            exact_keys[static_cast<size_t>(b)] = select_key(score_ref(&sums[static_cast<size_t>(b) * HD], q_row.data()));
        }
        const auto ref = exact_top_k(exact_keys);
        const auto got = run_cert_cpu_model(sums, coarse.data(), N, q_row.data(), exact_keys);
        QSA_CHECK(got.bound_violations == 0, "certified upper bound violated");
        QSA_CHECK(got.top_blocks == ref, "top-512 mismatch");
        if (mode == 1) {
            QSA_CHECK(got.fell_back, "all_tied must trigger >25% survivor fallback");
        } else {
            QSA_CHECK(!got.fell_back, "normal distribution must take certified fast path");
        }
        const double rej = 100.0 * (1.0 - static_cast<double>(got.n_surv) / N);
        printf("  [PASS] %-16s N=%d surv=%5d rej=%6.2f%% fallback=%d bound_viol=%lld mismatches=0\n",
               name, N, got.n_surv, rej, got.fell_back ? 1 : 0, static_cast<long long>(got.bound_violations));
    }

    // 5. QSD1 dump header check
    q::dump_header hdr;
    QSA_CHECK(sizeof(hdr) == 32 && hdr.magic == 0x31445351u && hdr.head_dim_val == 128 && hdr.n_idx_head_val == 4,
              "QSD1 header layout");
    QSA_CHECK(!q::dump_enabled(), "dump_enabled must default to OFF");
    printf("  [PASS] QSD1 dump header layout (32 B) and default OFF\n");

    printf("fnfl-qsa-cert-cpu-test: PASS\n");
    return 0;
}
