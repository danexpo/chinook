#include "fn/dflash2/dflash2.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <sys/stat.h>
#include <unistd.h>
#include <fstream>
#include <functional>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

static float bf16_to_f32(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

struct st_info {
    std::vector<int64_t> shape;
    uint64_t off0 = 0;
    uint64_t off1 = 0;
};

struct st_reader {
    std::ifstream f;
    uint64_t base = 0;
    std::unordered_map<std::string, st_info> tensors;

    bool open(const std::string & path) {
        f.open(path, std::ios::binary);
        if (!f) return false;
        uint64_t hlen = 0;
        f.read(reinterpret_cast<char *>(&hlen), 8);
        std::string hdr(hlen, '\0');
        f.read(hdr.data(), static_cast<std::streamsize>(hlen));
        base = 8 + hlen;

        size_t i = 0;
        auto skip_ws = [&]() {
            while (i < hdr.size() && (hdr[i] == ' ' || hdr[i] == '\n' || hdr[i] == '\r' || hdr[i] == '\t')) ++i;
        };
        auto parse_str = [&]() -> std::string {
            skip_ws();
            if (i >= hdr.size() || hdr[i] != '"') return {};
            ++i;
            std::string out;
            while (i < hdr.size() && hdr[i] != '"') {
                if (hdr[i] == '\\' && i + 1 < hdr.size()) ++i;
                out.push_back(hdr[i++]);
            }
            if (i < hdr.size()) ++i;
            return out;
        };
        auto parse_u64 = [&]() -> uint64_t {
            skip_ws();
            uint64_t v = 0;
            while (i < hdr.size() && hdr[i] >= '0' && hdr[i] <= '9') {
                v = v * 10 + static_cast<uint64_t>(hdr[i++] - '0');
            }
            return v;
        };
        auto skip_val = [&](auto && self) -> void {
            skip_ws();
            if (i >= hdr.size()) return;
            if (hdr[i] == '"') { parse_str(); return; }
            if (hdr[i] == '{') {
                ++i;
                while (i < hdr.size()) {
                    skip_ws();
                    if (hdr[i] == '}') { ++i; return; }
                    parse_str(); skip_ws(); if (i < hdr.size() && hdr[i] == ':') ++i;
                    self(self); skip_ws(); if (i < hdr.size() && hdr[i] == ',') ++i;
                }
                return;
            }
            if (hdr[i] == '[') {
                ++i;
                while (i < hdr.size()) {
                    skip_ws();
                    if (hdr[i] == ']') { ++i; return; }
                    self(self); skip_ws(); if (i < hdr.size() && hdr[i] == ',') ++i;
                }
                return;
            }
            while (i < hdr.size() && hdr[i] != ',' && hdr[i] != '}' && hdr[i] != ']') ++i;
        };

        skip_ws();
        if (i < hdr.size() && hdr[i] == '{') ++i;
        while (i < hdr.size()) {
            skip_ws();
            if (hdr[i] == '}') break;
            std::string key = parse_str();
            skip_ws();
            if (i < hdr.size() && hdr[i] == ':') ++i;
            if (key == "__metadata__") {
                skip_val(skip_val);
            } else {
                st_info info;
                skip_ws();
                if (i < hdr.size() && hdr[i] == '{') ++i;
                while (i < hdr.size()) {
                    skip_ws();
                    if (hdr[i] == '}') { ++i; break; }
                    std::string fk = parse_str();
                    skip_ws();
                    if (i < hdr.size() && hdr[i] == ':') ++i;
                    if (fk == "shape") {
                        skip_ws(); if (hdr[i] == '[') ++i;
                        while (i < hdr.size()) {
                            skip_ws(); if (hdr[i] == ']') { ++i; break; }
                            info.shape.push_back(static_cast<int64_t>(parse_u64()));
                            skip_ws(); if (hdr[i] == ',') ++i;
                        }
                    } else if (fk == "data_offsets") {
                        skip_ws(); if (hdr[i] == '[') ++i;
                        info.off0 = parse_u64();
                        skip_ws(); if (hdr[i] == ',') ++i;
                        info.off1 = parse_u64();
                        skip_ws(); if (hdr[i] == ']') ++i;
                    } else {
                        skip_val(skip_val);
                    }
                    skip_ws(); if (i < hdr.size() && hdr[i] == ',') ++i;
                }
                tensors[key] = std::move(info);
            }
            skip_ws(); if (i < hdr.size() && hdr[i] == ',') ++i;
        }
        return !tensors.empty();
    }

    std::vector<float> read_f32(const std::string & name) {
        const auto & info = tensors.at(name);
        const size_t n = (info.off1 - info.off0) / 2;
        std::vector<uint16_t> raw(n);
        f.seekg(static_cast<std::streamoff>(base + info.off0));
        f.read(reinterpret_cast<char *>(raw.data()), static_cast<std::streamsize>(n * 2));
        std::vector<float> out(n);
        for (size_t i = 0; i < n; ++i) out[i] = bf16_to_f32(raw[i]);
        return out;
    }
};

static void round_fp16(std::vector<float> & values);

static void cpu_matmul(const std::vector<float> & W_mk, std::vector<float> X_nk,
                       std::vector<float> & Y_nm, int M, int N, int K) {
    // Each GPU projection reads half inputs. Keep the original FP32 residuals intact.
    round_fp16(X_nk);
    Y_nm.assign(static_cast<size_t>(N) * M, 0.0f);
    for (int n = 0; n < N; ++n) {
        const float * xn = X_nk.data() + static_cast<size_t>(n) * K;
        float * yn = Y_nm.data() + static_cast<size_t>(n) * M;
        for (int m = 0; m < M; ++m) {
            const float * wm = W_mk.data() + static_cast<size_t>(m) * K;
            if (N <= 8 && K % 8 == 0) {
                // Match the projection kernel's FP32 accumulation and warp reduction order.
                float lanes[32] = {};
                for (int k = 0; k < K; k += 8) {
                    float & lane = lanes[(k / 8) % 32];
                    for (int i = 0; i < 8; ++i) lane += wm[k + i] * xn[k + i];
                }
                for (int step = 16; step > 0; step /= 2) {
                    for (int j = 0; j < step; ++j) lanes[j] += lanes[j + step];
                }
                yn[m] = lanes[0];
                continue;
            }
            double acc = 0.0;
            for (int k = 0; k < K; ++k) acc += static_cast<double>(wm[k]) * static_cast<double>(xn[k]);
            yn[m] = static_cast<float>(acc);
        }
    }
}

static void cpu_rmsnorm(const std::vector<float> & x, const std::vector<float> & w,
                        std::vector<float> & y, int rows, int D, float eps) {
    y.resize(static_cast<size_t>(rows) * D);
    for (int r = 0; r < rows; ++r) {
        double ss = 0.0;
        for (int c = 0; c < D; ++c) {
            double v = x[static_cast<size_t>(r) * D + c];
            ss += v * v;
        }
        float inv = 1.0f / std::sqrt(static_cast<float>(ss / D) + eps);
        for (int c = 0; c < D; ++c) {
            y[static_cast<size_t>(r) * D + c] = x[static_cast<size_t>(r) * D + c] * inv * w[c];
        }
    }
}

static void cpu_head_norm_rope(std::vector<float> & x, const std::vector<float> & w,
                               int rows, int n_heads, int pos0, float eps, float theta) {
    const int hd = 128;
    std::vector<double> inv_freq(64);
    for (int j = 0; j < 64; ++j) {
        inv_freq[j] = 1.0 / std::pow(static_cast<double>(theta), static_cast<double>(2 * j) / 128.0);
    }
    for (int r = 0; r < rows; ++r) {
        for (int h = 0; h < n_heads; ++h) {
            float * p = x.data() + (static_cast<size_t>(r) * n_heads + h) * hd;
            double ss = 0.0;
            for (int d = 0; d < hd; ++d) ss += static_cast<double>(p[d]) * p[d];
            float inv = 1.0f / std::sqrt(static_cast<float>(ss / hd) + eps);
            float tmp[128];
            for (int d = 0; d < hd; ++d) tmp[d] = p[d] * inv * w[d];
            for (int j = 0; j < 64; ++j) {
                double ang = static_cast<double>(pos0 + r) * inv_freq[j];
                float cs = static_cast<float>(std::cos(ang));
                float sn = static_cast<float>(std::sin(ang));
                p[j]      = tmp[j] * cs - tmp[j + 64] * sn;
                p[j + 64] = tmp[j + 64] * cs + tmp[j] * sn;
            }
        }
    }
}

static void cpu_conv(const std::vector<float> & x, const std::vector<float> & dyn,
                     const std::vector<float> & base, std::vector<float> & out,
                     int B, int D, int group, int side) {
    out.resize(static_cast<size_t>(B) * D);
    const int ng = D / group;
    for (int t = 0; t < B; ++t) {
        for (int c = 0; c < D; ++c) {
            int g = c / group;
            float b0 = base[(side * 2 + 0) * D + c];
            float b1 = base[(side * 2 + 1) * D + c];
            float d0 = dyn[((t * 2 + side) * 2 + 0) * ng + g];
            float d1 = dyn[((t * 2 + side) * 2 + 1) * ng + g];
            float acc = (b0 + d0) * x[static_cast<size_t>(t) * D + c];
            if (t > 0) acc += (b1 + d1) * x[static_cast<size_t>(t - 1) * D + c];
            out[static_cast<size_t>(t) * D + c] = acc;
        }
    }
}

static float det_val(uint64_t seed) {
    seed ^= seed >> 33;
    seed *= 0xff51afd7ed558ccdULL;
    seed ^= seed >> 33;
    seed *= 0xc4ceb9fe1a85ec53ULL;
    seed ^= seed >> 33;
    return (static_cast<float>(seed & 0xffffff) / static_cast<float>(0x1000000) - 0.5f) * 0.4f;
}


// ---- Far-KV retrieval tests (no checkpoint): resident 32K path, flat brute force, 2-level hierarchical index ----

static uint64_t mix64(uint64_t x) {
    x ^= x >> 33;
    x *= 0xff51afd7ed558ccdULL;
    x ^= x >> 33;
    x *= 0xc4ceb9fe1a85ec53ULL;
    x ^= x >> 33;
    return x;
}

// Approximately N(0, 1): sum of 4 uniforms from one 64-bit hash, scaled to unit variance.
static float gauss(uint64_t seed) {
    const uint64_t h = mix64(seed);
    float s = 0.0f;
    for (int i = 0; i < 4; ++i) s += static_cast<float>((h >> (16 * i)) & 0xffff) * (1.0f / 65536.0f);
    return (s - 2.0f) * 1.7320508f;
}

static uint16_t f32_to_f16(float f) {
    uint32_t x = 0;
    std::memcpy(&x, &f, 4);
    const uint32_t sign = (x >> 16) & 0x8000u;
    int32_t exp = static_cast<int32_t>((x >> 23) & 0xff) - 127 + 15;
    uint32_t man = x & 0x7fffffu;
    if (exp <= 0) {
        const float subnormal = std::nearbyint(std::ldexp(std::fabs(f), 24));
        return static_cast<uint16_t>(sign | static_cast<uint32_t>(subnormal));
    }
    if (exp >= 31) return static_cast<uint16_t>(sign | 0x7c00u);
    uint32_t h = sign | (static_cast<uint32_t>(exp) << 10) | (man >> 13);
    const uint32_t rem = man & 0x1fffu;
    if (rem > 0x1000u || (rem == 0x1000u && (h & 1u))) ++h;
    return static_cast<uint16_t>(h);
}

static float f16_to_f32(uint16_t h) {
    const uint32_t sign = (h & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1fu;
    const uint32_t man = h & 0x3ffu;
    uint32_t x = 0;
    if (exp == 0) {
        if (man == 0) {
            x = sign;
        } else {
            float f = std::ldexp(static_cast<float>(man), -24);
            return sign ? -f : f;
        }
    } else if (exp == 31) {
        x = sign | 0x7f800000u | (man << 13);
    } else {
        x = sign | ((exp - 15 + 127) << 23) | (man << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &x, 4);
    return f;
}

static void round_fp16(std::vector<float> & values) {
    for (float & v : values) v = f16_to_f32(f32_to_f16(v));
}

// Synthetic long-context keys with locality, like real KV: k = 0.5 bias + 0.6 topic(segment) + 0.35 smooth drift
// (interpolated every 8 chunks) + 0.2 per-chunk + 0.6 per-token noise. Topic segments run 1K..12K tokens. Needle
// chunks (16 tokens) replace the topic/drift part with a needle direction.
struct far_synth {
    static constexpr int kTopics = 512;
    static constexpr int kD = 128;
    int     n_kv = 2;
    int64_t n_tok = 0;
    std::vector<float>   bias;      // [n_kv][128]
    std::vector<float>   topics;    // [kTopics][n_kv][128]
    std::vector<int64_t> seg_start; // ascending
    std::vector<int32_t> seg_topic;
    std::vector<int64_t> needle_pos;  // chunk-aligned token positions
    std::vector<float>   needle_dir;  // [n_needles][n_kv][128]

    void build(int64_t tokens, const std::vector<int64_t> & needles) {
        n_tok = tokens;
        bias.resize(static_cast<size_t>(n_kv) * kD);
        for (size_t i = 0; i < bias.size(); ++i) bias[i] = gauss(0xB1A5ULL * 1000003ULL + i);
        topics.resize(static_cast<size_t>(kTopics) * n_kv * kD);
        for (size_t i = 0; i < topics.size(); ++i) topics[i] = gauss(0x7091CULL * 1000003ULL + i);
        seg_start.clear();
        seg_topic.clear();
        int64_t p = 0;
        for (uint64_t k = 0; p < tokens; ++k) {
            seg_start.push_back(p);
            seg_topic.push_back(static_cast<int32_t>(mix64(0x5E6ULL + k * 7919ULL) % kTopics));
            p += 1024 + static_cast<int64_t>(mix64(0x1E7ULL + k * 104729ULL) % 11264);
        }
        needle_pos.clear();
        for (int64_t n : needles) {
            if (n + 16 <= tokens) needle_pos.push_back(n / 16 * 16);
        }
        needle_dir.resize(needle_pos.size() * n_kv * kD);
        for (size_t i = 0; i < needle_dir.size(); ++i) needle_dir[i] = gauss(0x4EED1EULL * 1000003ULL + i);
    }

    int32_t topic_at(int64_t t) const {
        const auto it = std::upper_bound(seg_start.begin(), seg_start.end(), t);
        return seg_topic[static_cast<size_t>(it - seg_start.begin()) - 1];
    }

    int needle_at(int64_t chunk) const {
        for (size_t i = 0; i < needle_pos.size(); ++i) {
            if (needle_pos[i] / 16 == chunk) return static_cast<int>(i);
        }
        return -1;
    }

    // chunk-level part of the key for every (kvh, d) of chunk c: [n_kv][128]
    void chunk_part(int64_t c, float * out) const {
        const int nd = needle_at(c);
        const int32_t tp = topic_at(c * 16);
        const int64_t a = c / 8;
        const float w = static_cast<float>(c % 8) / 8.0f;
        for (int h = 0; h < n_kv; ++h) {
            for (int d = 0; d < kD; ++d) {
                const size_t hd = static_cast<size_t>(h) * kD + d;
                float v = 0.5f * bias[hd];
                if (nd >= 0) {
                    v += 1.0f * needle_dir[(static_cast<size_t>(nd) * n_kv + h) * kD + d];
                } else {
                    const float s0 = gauss((static_cast<uint64_t>(a) * 64 + h) * 131ULL + d + 0xD1F7ULL * 7ULL);
                    const float s1 = gauss((static_cast<uint64_t>(a + 1) * 64 + h) * 131ULL + d + 0xD1F7ULL * 7ULL);
                    v += 0.6f * topics[(static_cast<size_t>(tp) * n_kv + h) * kD + d];
                    v += 0.35f * ((1.0f - w) * s0 + w * s1);
                    v += 0.2f * gauss((static_cast<uint64_t>(c) * 64 + h) * 131ULL + d + 0xC4A7ULL);
                }
                out[hd] = v;
            }
        }
    }

    float v_val(int64_t t, int h, int d) const {
        return 0.5f * gauss((static_cast<uint64_t>(t) * 8 + h) * 131ULL + d + 0x7A1ULL * 977ULL);
    }

    // rows [p0, p0 + n): K16 [n][n_kv][128] FP16 bits, V [n][n_kv][128] F32
    void rows(int64_t p0, int n, uint16_t * k16, float * v) const {
        std::vector<float> cp(static_cast<size_t>(n_kv) * kD);
        int64_t cur_c = -1;
        for (int r = 0; r < n; ++r) {
            const int64_t t = p0 + r;
            if (t / 16 != cur_c) {
                cur_c = t / 16;
                chunk_part(cur_c, cp.data());
            }
            for (int h = 0; h < n_kv; ++h) {
                for (int d = 0; d < kD; ++d) {
                    const size_t o = (static_cast<size_t>(r) * n_kv + h) * kD + d;
                    const float noise = 0.6f * gauss((static_cast<uint64_t>(t) * 8 + h) * 131ULL + d + 0x70CE5ULL);
                    k16[o] = f32_to_f16(cp[static_cast<size_t>(h) * kD + d] + noise);
                    v[o]   = v_val(t, h, d);
                }
            }
        }
    }
};

struct far_query {
    const char * name;
    int target; // needle index, -1 = none, -2 = every needle
    std::vector<float> q; // [n_q][128]
};

static std::vector<far_query> far_make_queries(const far_synth & sy, int n_q) {
    const int D = far_synth::kD;
    const int gqa = n_q / sy.n_kv;
    std::vector<far_query> out;
    const int n_needles = static_cast<int>(sy.needle_pos.size());
    const size_t ns = sy.seg_topic.size();
    // two different segments' topics (aligned background regions that exist in the sequence)
    auto build = [&](const char * name, int target, size_t sx, size_t sy_, float a_topic, uint64_t salt) {
        sx %= ns;
        sy_ %= ns;
        if (sy_ == sx) sy_ = (sx + 1) % ns;
        const int32_t tx = sy.seg_topic[sx];
        const int32_t ty = sy.seg_topic[sy_];
        far_query fq{name, target, std::vector<float>(static_cast<size_t>(n_q) * D)};
        for (int h = 0; h < sy.n_kv; ++h) {
            for (int d = 0; d < D; ++d) {
                float base = a_topic * (sy.topics[(static_cast<size_t>(tx) * sy.n_kv + h) * D + d] +
                                        sy.topics[(static_cast<size_t>(ty) * sy.n_kv + h) * D + d]);
                if (target >= 0) {
                    base += sy.needle_dir[(static_cast<size_t>(target) * sy.n_kv + h) * D + d];
                } else if (target == -2) {
                    for (int n = 0; n < n_needles; ++n) {
                        base += sy.needle_dir[(static_cast<size_t>(n) * sy.n_kv + h) * D + d];
                    }
                }
                for (int g = 0; g < gqa; ++g) {
                    fq.q[static_cast<size_t>(h * gqa + g) * D + d] =
                        base + 0.1f * gauss(salt * 1000003ULL + (static_cast<uint64_t>(h * gqa + g) * D + d));
                }
            }
        }
        out.push_back(std::move(fq));
    };
    static const char * kNeedleNames[] = {"needle#0", "needle#1", "needle#2", "needle#3", "needle#4", "needle#5"};
    for (int n = 0; n < n_needles && n < 6; ++n) {
        build(kNeedleNames[n], n, n * 7 + 3, n * 13 + ns / 2, 0.7f, 100 + n);
    }
    if (n_needles > 0) build("all-needles", -2, 1, (ns * 2) / 3, 0.3f, 200);
    build("topic-only#0", -1, ns / 4, (ns * 3) / 4, 0.7f, 300);
    build("topic-only#1", -1, ns / 5, (ns * 4) / 5, 0.7f, 301);
    return out;
}

// Fill [0, n_tok) into layer 0 (8192-row batches through device staging).
static bool far_fill(fn::dflash2::far_index & idx, const far_synth & sy, int64_t p_begin, int64_t p_end,
                     cudaStream_t s, std::string & err) {
    const int kBatch = 8192;
    const size_t el = static_cast<size_t>(kBatch) * sy.n_kv * far_synth::kD;
    std::vector<uint16_t> hk(el);
    std::vector<float> hv(el);
    uint16_t * dk = nullptr;
    float * dv = nullptr;
    if (cudaMalloc(&dk, el * sizeof(uint16_t)) != cudaSuccess || cudaMalloc(&dv, el * sizeof(float)) != cudaSuccess) {
        err = "far_fill: cudaMalloc";
        return false;
    }
    bool ok = true;
    for (int64_t p = p_begin; p < p_end && ok; p += kBatch) {
        const int n = static_cast<int>(std::min<int64_t>(kBatch, p_end - p));
        sy.rows(p, n, hk.data(), hv.data());
        const size_t ne = static_cast<size_t>(n) * sy.n_kv * far_synth::kD;
        ok = cudaMemcpyAsync(dk, hk.data(), ne * sizeof(uint16_t), cudaMemcpyHostToDevice, s) == cudaSuccess &&
             cudaMemcpyAsync(dv, hv.data(), ne * sizeof(float), cudaMemcpyHostToDevice, s) == cudaSuccess &&
             idx.write(0, p, n, dk, dv, s, err) && cudaStreamSynchronize(s) == cudaSuccess;
    }
    (void) cudaFree(dk);
    (void) cudaFree(dv);
    if (!ok && err.empty()) err = "far_fill: copy / write failed";
    return ok;
}

// CPU exact scores of every chunk for one KV head (query = GQA mean, chunk mean keys as stored in FP16).
static void far_cpu_scores(const std::vector<float> & ksum, const std::vector<int64_t> & cpos, const float * qmean,
                           int n_kv, int kvh, int64_t far_cut, std::vector<float> & sc) {
    const size_t nc = cpos.size();
    sc.assign(nc, -FLT_MAX);
    for (size_t c = 0; c < nc; ++c) {
        if (cpos[c] < 0 || cpos[c] >= far_cut) continue;
        const float * k = ksum.data() + (c * n_kv + kvh) * 128;
        float acc = 0.0f;
        for (int d = 0; d < 128; ++d) acc += qmean[d] * k[d];
        sc[c] = acc;
    }
}

struct far_eval {
    double recall_sum = 0.0, soft_sum = 0.0;
    int    n = 0, needle_hits = 0, needle_total = 0, needle_in_exact = 0;
};

static int far_count(const std::vector<int32_t> & nsel, int kvh) { return nsel[static_cast<size_t>(kvh)]; }

// Run the query set through `mode` and score it against the flat brute force (and the flat against the CPU).
static bool far_eval_queries(fn::dflash2::far_index & idx, const far_synth & sy, std::vector<far_query> & qs,
                             int n_q, int top_k, int win, int64_t pos, fn::dflash2::far_mode mode, float * d_q,
                             cudaStream_t s, far_eval & ev, bool & cpu_exact_ok, bool verbose, std::string & err) {
    using fn::dflash2::far_mode;
    const int NKV = sy.n_kv;
    const int64_t far_cut = pos - std::max(0, win - std::min(top_k, fn::dflash2::k_far_max_select) * 16);
    std::vector<uint16_t> ksum;
    std::vector<int64_t> cpos;
    if (!idx.read_chunk_means(0, ksum, cpos, s, err)) return false;
    std::vector<float> ksum_f(ksum.size());
    for (size_t i = 0; i < ksum.size(); ++i) ksum_f[i] = f16_to_f32(ksum[i]);
    for (auto & fq : qs) {
        (void) cudaMemcpy(d_q, fq.q.data(), fq.q.size() * sizeof(float), cudaMemcpyHostToDevice);
        std::vector<int32_t> bsel, bn, hsel, hn;
        if (!idx.retrieve(0, far_mode::flat, d_q, n_q, top_k, win, pos, false, s, err) ||
            !idx.read_selection(bsel, bn, s, err) ||
            !idx.retrieve(0, mode, d_q, n_q, top_k, win, pos, false, s, err) ||
            !idx.read_selection(hsel, hn, s, err)) {
            return false;
        }
        const int gqa = n_q / NKV;
        for (int h = 0; h < NKV; ++h) {
            float qm[128];
            for (int d = 0; d < 128; ++d) {
                float sum = 0.0f;
                for (int g = 0; g < gqa; ++g) sum += fq.q[static_cast<size_t>(h * gqa + g) * 128 + d];
                qm[d] = sum / static_cast<float>(gqa);
            }
            std::vector<float> sc;
            far_cpu_scores(ksum_f, cpos, qm, NKV, h, far_cut, sc);
            // CPU exact top-k threshold
            std::vector<float> sorted;
            for (float v : sc) if (v > -1e37f) sorted.push_back(v);
            const int k_exp = std::min<int>(top_k, static_cast<int>(sorted.size()));
            std::nth_element(sorted.begin(), sorted.begin() + std::max(0, k_exp - 1), sorted.end(), std::greater<float>());
            const float kth = k_exp > 0 ? sorted[static_cast<size_t>(k_exp - 1)] : 0.0f;
            const int nb = far_count(bn, h);
            if (nb != k_exp) cpu_exact_ok = false;
            float smax = -FLT_MAX;
            for (int i = 0; i < nb; ++i) {
                const float v = sc[static_cast<size_t>(bsel[static_cast<size_t>(h) * 32 + i])];
                if (v < kth - 1e-3f * (1.0f + std::fabs(kth))) cpu_exact_ok = false;
                smax = std::max(smax, v);
            }
            // set recall + softmax-mass recall (attention temperature 1/sqrt(128) on the mean-key score)
            const int nh = far_count(hn, h);
            int inter = 0;
            double mass_b = 0.0, mass_h = 0.0;
            for (int i = 0; i < nb; ++i) {
                const int32_t c = bsel[static_cast<size_t>(h) * 32 + i];
                mass_b += std::exp((sc[static_cast<size_t>(c)] - smax) / std::sqrt(128.0));
                for (int j = 0; j < nh; ++j) {
                    if (hsel[static_cast<size_t>(h) * 32 + j] == c) { ++inter; break; }
                }
            }
            for (int j = 0; j < nh; ++j) {
                const int32_t c = hsel[static_cast<size_t>(h) * 32 + j];
                if (c >= 0 && c < static_cast<int32_t>(sc.size()) && sc[static_cast<size_t>(c)] > -1e37f) {
                    mass_h += std::exp((sc[static_cast<size_t>(c)] - smax) / std::sqrt(128.0));
                }
            }
            const double rec = nb > 0 ? static_cast<double>(inter) / nb : 1.0;
            const double soft = mass_b > 0.0 ? std::min(1.0, mass_h / mass_b) : 1.0;
            ev.recall_sum += rec;
            ev.soft_sum += soft;
            ++ev.n;
            // needles this query aims at (that are old enough to be far)
            for (size_t n = 0; n < sy.needle_pos.size(); ++n) {
                if (!(fq.target == static_cast<int>(n) || fq.target == -2)) continue;
                const int64_t nc = sy.needle_pos[n] / 16;
                if (nc >= static_cast<int64_t>(cpos.size()) || cpos[static_cast<size_t>(nc)] < 0 ||
                    cpos[static_cast<size_t>(nc)] >= far_cut) {
                    continue;
                }
                ++ev.needle_total;
                bool in_b = false, in_h = false;
                for (int i = 0; i < nb; ++i) in_b |= bsel[static_cast<size_t>(h) * 32 + i] == nc;
                for (int j = 0; j < nh; ++j) in_h |= hsel[static_cast<size_t>(h) * 32 + j] == nc;
                ev.needle_in_exact += in_b ? 1 : 0;
                ev.needle_hits += in_h ? 1 : 0;
            }
            if (verbose) {
                std::printf("    %-13s kvh=%d exact=%2d sel=%2d recall=%.3f soft=%.4f\n", fq.name, h, nb, nh, rec, soft);
            }
        }
    }
    return true;
}

// us per retrieve() call over `iters` back-to-back calls on one stream.
static double far_time_us(fn::dflash2::far_index & idx, fn::dflash2::far_mode mode, const float * d_q, int n_q,
                          int top_k, int win, int64_t pos, bool gather, cudaStream_t s, std::string & err) {
    const int warm = 20, iters = 200;
    for (int i = 0; i < warm; ++i) {
        if (!idx.retrieve(0, mode, d_q, n_q, top_k, win, pos, gather, s, err)) return -1.0;
    }
    cudaEvent_t e0, e1;
    (void) cudaEventCreate(&e0);
    (void) cudaEventCreate(&e1);
    (void) cudaStreamSynchronize(s);
    (void) cudaEventRecord(e0, s);
    for (int i = 0; i < iters; ++i) idx.retrieve(0, mode, d_q, n_q, top_k, win, pos, gather, s, err);
    (void) cudaEventRecord(e1, s);
    (void) cudaEventSynchronize(e1);
    float ms = 0.0f;
    (void) cudaEventElapsedTime(&ms, e0, e1);
    (void) cudaEventDestroy(e0);
    (void) cudaEventDestroy(e1);
    return 1000.0 * ms / iters;
}

static double far_now_s() {
    timespec ts{};
    timespec_get(&ts, TIME_UTC);
    return static_cast<double>(ts.tv_sec) + 1e-9 * static_cast<double>(ts.tv_nsec);
}

static double mib(size_t b) { return static_cast<double>(b) / (1024.0 * 1024.0); }

// Check the gathered V rows of the last retrieve(gather = true) against the generator (int8 round trip error bound).
static bool far_check_gather(fn::dflash2::far_index & idx, const far_synth & sy, const std::vector<int32_t> & sel,
                             const std::vector<int32_t> & nsel, cudaStream_t s, int & rows_checked, double & max_err,
                             std::string & err) {
    std::vector<uint16_t> k16, v16;
    std::vector<int8_t> valid;
    if (!idx.read_gather(k16, v16, valid, s, err)) return false;
    rows_checked = 0;
    max_err = 0.0;
    bool ok = true;
    for (int h = 0; h < sy.n_kv; ++h) {
        for (int fi = 0; fi < nsel[static_cast<size_t>(h)]; ++fi) {
            const int32_t ci = sel[static_cast<size_t>(h) * 32 + fi];
            for (int lt = 0; lt < 16; ++lt) {
                const size_t row = (static_cast<size_t>(h) * 32 + fi) * 16 + lt;
                if (!valid[row]) { ok = false; continue; }
                const int64_t t = static_cast<int64_t>(ci) * 16 + lt; // filled once from 0: slot == position
                float vmax = 0.0f;
                for (int d = 0; d < 128; ++d) vmax = std::max(vmax, std::fabs(sy.v_val(t, h, d)));
                const double tol = vmax / 127.0 * 0.5 + 2e-3 * vmax + 1e-3;
                for (int d = 0; d < 128; ++d) {
                    const double e = std::fabs(f16_to_f32(v16[row * 128 + d]) - sy.v_val(t, h, d));
                    max_err = std::max(max_err, e);
                    if (e > tol) ok = false;
                }
                ++rows_checked;
            }
        }
    }
    return ok;
}

static int run_far_tests() {
    using fn::dflash2::far_index;
    using fn::dflash2::far_mode;
    using fn::dflash2::far_placement;
    const int NKV = 2, NQ = 16, TOPK = 32, WIN = 2048;
    std::string err;
    (void) cudaSetDevice(0);
    cudaStream_t s = nullptr;
    (void) cudaStreamCreate(&s);
    float * d_q = nullptr;
    (void) cudaMalloc(&d_q, static_cast<size_t>(NQ) * 128 * sizeof(float));
    bool all_ok = true;
    auto check = [&](bool c, const char * what) {
        std::printf("  [%s] %s\n", c ? "PASS" : "FAIL", what);
        all_ok = all_ok && c;
    };

    std::printf("=== Far-KV retrieval tests (Qwen4 drafter geometry: n_kv=%d n_q=%d top_k=%d W=%d) ===\n", NKV, NQ,
                TOPK, WIN);

    // ---- 32K: the existing resident single-level path (VRAM) vs the flat scan vs the CPU, + hierarchical, + wrap
    {
        const int64_t CAP = 32768;
        far_synth sy;
        sy.build(CAP + 8192, {10000, 20000, 30000});
        far_index idx;
        if (!idx.init(1, NKV, static_cast<int32_t>(CAP), 0, far_placement::automatic, false, err) ||
            !far_fill(idx, sy, 0, CAP, s, err)) {
            std::fprintf(stderr, "far 32K setup failed: %s\n", err.c_str());
            return 1;
        }
        std::printf("-- capacity 32768: level 1 on %s, VRAM %.2f MiB, host %.2f MiB\n",
                    idx.level1_on_host() ? "host" : "VRAM", mib(idx.vram_bytes()), mib(idx.host_bytes()));
        check(!idx.level1_on_host(), "32K stays resident in VRAM by default");
        auto qs = far_make_queries(sy, NQ);
        bool same = true;
        for (auto & fq : qs) {
            std::vector<int32_t> a, an, b, bn;
            (void) cudaMemcpy(d_q, fq.q.data(), fq.q.size() * sizeof(float), cudaMemcpyHostToDevice);
            const bool ok = idx.retrieve(0, far_mode::resident, d_q, NQ, TOPK, WIN, CAP, false, s, err) &&
                            idx.read_selection(a, an, s, err) &&
                            idx.retrieve(0, far_mode::flat, d_q, NQ, TOPK, WIN, CAP, false, s, err) &&
                            idx.read_selection(b, bn, s, err);
            same = same && ok && a == b && an == bn && an[0] > 0;
        }
        check(same, "resident (existing kernels) == flat radix-select scan, identical selections");
        far_eval ev;
        bool cpu_ok = true;
        idx.set_super_select(fn::dflash2::k_far_hier_def_select);
        if (!far_eval_queries(idx, sy, qs, NQ, TOPK, WIN, CAP, far_mode::hier, d_q, s, ev, cpu_ok, false, err)) {
            std::fprintf(stderr, "far 32K eval failed: %s\n", err.c_str());
            return 1;
        }
        check(cpu_ok, "flat scan == CPU exact top-k");
        std::printf("  hier S=%d gamma=%.2f: recall=%.4f soft=%.4f needles %d/%d (exact %d/%d)\n", idx.super_select(),
                    idx.gamma(), ev.recall_sum / ev.n, ev.soft_sum / ev.n, ev.needle_hits, ev.needle_total,
                    ev.needle_in_exact, ev.needle_total);
        check(ev.needle_hits == ev.needle_total, "32K hierarchical needle hit rate 100%");
        const double t_res = far_time_us(idx, far_mode::resident, d_q, NQ, TOPK, WIN, CAP, false, s, err);
        const double t_flat = far_time_us(idx, far_mode::flat, d_q, NQ, TOPK, WIN, CAP, false, s, err);
        const double t_hier = far_time_us(idx, far_mode::hier, d_q, NQ, TOPK, WIN, CAP, false, s, err);
        std::printf("  latency/layer: resident %.1f us | flat %.1f us | hier %.1f us\n", t_res, t_flat, t_hier);

        // ring wrap: 8192 more tokens overwrite the oldest quarter
        if (!far_fill(idx, sy, CAP, CAP + 8192, s, err)) {
            std::fprintf(stderr, "far 32K wrap fill failed: %s\n", err.c_str());
            return 1;
        }
        far_eval ew;
        bool cpu_ok_w = true;
        if (!far_eval_queries(idx, sy, qs, NQ, TOPK, WIN, CAP + 8192, far_mode::hier, d_q, s, ew, cpu_ok_w, false,
                              err)) {
            std::fprintf(stderr, "far 32K wrap eval failed: %s\n", err.c_str());
            return 1;
        }
        check(cpu_ok_w, "after ring wrap: flat scan == CPU exact top-k");
        std::printf("  after wrap (40960 tokens into 32768): hier recall=%.4f needles %d/%d (positions 0..8191 overwritten)\n",
                    ew.recall_sum / ew.n, ew.needle_hits, ew.needle_total);
        check(ew.needle_hits == ew.needle_total, "after ring wrap: surviving needles all hit");
    }

    // ---- 512K and 1M: hierarchical host-backed index vs flat brute force
    const int64_t kNeedles[] = {10000, 100000, 250000, 500000, 990000};
    for (int64_t CAP : {int64_t(524288), int64_t(1048576)}) {
        far_synth sy;
        sy.build(CAP, std::vector<int64_t>(std::begin(kNeedles), std::end(kNeedles)));
        auto qs = far_make_queries(sy, NQ);
        std::printf("-- capacity %lld (%zu needles at", static_cast<long long>(CAP), sy.needle_pos.size());
        for (int64_t p : sy.needle_pos) std::printf(" %lld", static_cast<long long>(p));
        std::printf(")\n");
        for (int pass = 0; pass < 2; ++pass) {
            const bool ksum_vram = pass == 1;
            far_index idx;
            if (!idx.init(1, NKV, static_cast<int32_t>(CAP), 0, far_placement::automatic, ksum_vram, err)) {
                std::fprintf(stderr, "far init failed: %s\n", err.c_str());
                return 1;
            }
            const double t0 = far_now_s();
            if (!far_fill(idx, sy, 0, CAP, s, err)) {
                std::fprintf(stderr, "far fill failed: %s\n", err.c_str());
                return 1;
            }
            const double fill_s = far_now_s() - t0;
            std::printf("  [%s] level 1 on %s, chunk means on %s: VRAM %.2f MiB, pinned host %.2f MiB (fill %.1f s)\n",
                        ksum_vram ? "ksum-vram" : "default", idx.level1_on_host() ? "host" : "VRAM",
                        idx.ksum_on_host() ? "host" : "VRAM", mib(idx.vram_bytes()), mib(idx.host_bytes()), fill_s);
            const int64_t pos = CAP;
            if (pass == 0) {
                check(idx.level1_on_host(), "capacity > 32K moves level 1 to mapped host RAM");
                // recall grid: S x gamma
                bool cpu_ok = true;
                for (float g : {0.0f, 0.25f, 1.0f}) {
                    for (int S : {8, 16, 32, 64}) {
                        idx.set_gamma(g);
                        idx.set_super_select(S);
                        far_eval ev;
                        if (!far_eval_queries(idx, sy, qs, NQ, TOPK, WIN, pos, far_mode::hier, d_q, s, ev, cpu_ok,
                                              false, err)) {
                            std::fprintf(stderr, "far eval failed: %s\n", err.c_str());
                            return 1;
                        }
                        std::printf("  hier S=%2d gamma=%.2f: recall=%.4f soft-recall=%.4f needles %d/%d "
                                    "(in exact %d/%d)\n", S, g, ev.recall_sum / ev.n, ev.soft_sum / ev.n,
                                    ev.needle_hits, ev.needle_total, ev.needle_in_exact, ev.needle_total);
                    }
                }
                check(cpu_ok, "flat brute force == CPU exact top-k (all queries)");
                idx.set_gamma(fn::dflash2::k_far_hier_def_gamma);
                idx.set_super_select(fn::dflash2::k_far_hier_def_select);
                far_eval ev;
                if (!far_eval_queries(idx, sy, qs, NQ, TOPK, WIN, pos, far_mode::hier, d_q, s, ev, cpu_ok, true,
                                      err)) {
                    std::fprintf(stderr, "far eval failed: %s\n", err.c_str());
                    return 1;
                }
                std::printf("  DEFAULT hier S=%d gamma=%.2f: top-%d recall vs exact %.4f (target >= 0.95: %s), "
                            "softmax-mass recall %.4f, needle hit rate %d/%d\n",
                            idx.super_select(), idx.gamma(), TOPK, ev.recall_sum / ev.n,
                            ev.recall_sum / ev.n >= 0.95 ? "MET" : "NOT MET", ev.soft_sum / ev.n, ev.needle_hits,
                            ev.needle_total);
                check(ev.needle_hits == ev.needle_total && ev.needle_total > 0, "implanted needle hit rate 100%");

                // gather from mapped host memory into VRAM staging, checked against the generator
                (void) cudaMemcpy(d_q, qs[qs.size() - 3].q.data(), qs[0].q.size() * sizeof(float), cudaMemcpyHostToDevice);
                std::vector<int32_t> sel, nsel;
                int rows = 0;
                double max_e = 0.0;
                const bool g_ok = idx.retrieve(0, far_mode::hier, d_q, NQ, TOPK, WIN, pos, true, s, err) &&
                                  idx.read_selection(sel, nsel, s, err) &&
                                  far_check_gather(idx, sy, sel, nsel, s, rows, max_e, err);
                std::printf("  gather: %d rows dequantized from host into VRAM staging, max |V err| %.5f\n", rows,
                            max_e);
                check(g_ok && rows > 0, "gathered V rows match the archived values (int8 round trip)");
            }
            // latency + bytes
            (void) cudaMemcpy(d_q, qs[0].q.data(), qs[0].q.size() * sizeof(float), cudaMemcpyHostToDevice);
            idx.set_gamma(fn::dflash2::k_far_hier_def_gamma);
            idx.set_super_select(fn::dflash2::k_far_hier_def_select);
            const double t_flat = far_time_us(idx, far_mode::flat, d_q, NQ, TOPK, WIN, pos, false, s, err);
            std::printf("  latency/layer: flat brute force %8.1f us, reads %7.2f MiB\n", t_flat,
                        mib(idx.bytes_per_retrieve(far_mode::flat, TOPK, false)));
            for (int S : {16, 32, 64}) {
                for (float g : {0.0f, 0.25f}) {
                    idx.set_super_select(S);
                    idx.set_gamma(g);
                    const double t_h = far_time_us(idx, far_mode::hier, d_q, NQ, TOPK, WIN, pos, false, s, err);
                    const double t_hg = far_time_us(idx, far_mode::hier, d_q, NQ, TOPK, WIN, pos, true, s, err);
                    std::printf("  latency/layer: hier S=%2d gamma=%.2f %6.1f us (reads %5.2f MiB) | + gather "
                                "%6.1f us (reads %5.2f MiB)\n", S, g, t_h,
                                mib(idx.bytes_per_retrieve(far_mode::hier, TOPK, false)), t_hg,
                                mib(idx.bytes_per_retrieve(far_mode::hier, TOPK, true)));
                }
            }
            idx.set_gamma(fn::dflash2::k_far_hier_def_gamma);
            idx.set_super_select(fn::dflash2::k_far_hier_def_select);
            const double t_def = far_time_us(idx, far_mode::hier, d_q, NQ, TOPK, WIN, pos, true, s, err);
            std::printf("  DEFAULT end-to-end 2-stage retrieval + gather: %.1f us/call/layer (target < 100 us: %s), "
                        "flat/hier speedup %.1fx\n", t_def, t_def < 100.0 ? "MET" : "NOT MET",
                        t_flat / std::max(1e-3, far_time_us(idx, far_mode::hier, d_q, NQ, TOPK, WIN, pos, false, s,
                                                            err)));

            if (pass == 0 && CAP == 524288) {
                // truncate below the 500000 needle: its chunk and super summaries must drop out
                const int64_t n_keep = 400000;
                far_eval ev;
                bool cpu_ok = true;
                const bool t_ok = idx.truncate(n_keep, s, err) &&
                                  far_eval_queries(idx, sy, qs, NQ, TOPK, WIN, n_keep, far_mode::hier, d_q, s, ev,
                                                   cpu_ok, false, err);
                std::printf("  truncate to %lld: hier recall=%.4f needles %d/%d\n", static_cast<long long>(n_keep),
                            ev.recall_sum / std::max(1, ev.n), ev.needle_hits, ev.needle_total);
                check(t_ok && cpu_ok && ev.needle_hits == ev.needle_total && ev.needle_total == 2 * 2 * 3,
                      "truncate drops later chunks + rebuilds super summaries (3 surviving needles hit)");
            }
            (void) cudaStreamSynchronize(s);
        }
    }
    (void) cudaFree(d_q);
    (void) cudaStreamDestroy(s);
    std::printf("FAR-KV: %s\n", all_ok ? "PASS" : "FAIL");
    return all_ok ? 0 : 1;
}

// ---- Engine-level A/B on a tiny synthetic checkpoint: resident 32K archive vs hierarchical host-backed archive ----

static uint16_t f32_to_bf16(float f) {
    uint32_t x = 0;
    std::memcpy(&x, &f, 4);
    x += 0x7fffu + ((x >> 16) & 1u);
    return static_cast<uint16_t>(x >> 16);
}

// Writes config.json + model.safetensors of a 2-layer DFlash2 drafter (hidden 1024, 8 q / 2 kv heads, 3 taps).
static bool far_write_synth_ckpt(const std::string & dir, std::string & err) {
    const int L = 2, D = 1024, F = 2048, NQ = 8, NKV = 2, V = 2048, R = 256, NT = 3, CO = 2 * 2 * (D / 16);
    {
        std::ofstream c(dir + "/config.json");
        c << "{\"num_hidden_layers\": " << L << ", \"hidden_size\": " << D << ", \"intermediate_size\": " << F
          << ", \"num_attention_heads\": " << NQ << ", \"num_key_value_heads\": " << NKV
          << ", \"head_dim\": 128, \"vocab_size\": " << V << ", \"sliding_window\": 2048, \"rms_norm_eps\": 1e-06,"
          << " \"rope_parameters\": {\"rope_theta\": 10000000, \"rope_type\": \"default\"},"
          << " \"num_target_layers\": 8, \"dflash_config\": {\"block_size\": 8, \"mask_token_id\": 2000,"
          << " \"conv_kernel_size\": 2, \"conv_group_size\": 16, \"selector_rank\": " << R
          << ", \"selector_top_k\": 16, \"target_layer_ids\": [1, 3, 5]}}\n";
        if (!c) { err = "cannot write synthetic config.json"; return false; }
    }
    struct tdesc { std::string name; std::vector<int64_t> shape; int kind; }; // kind: 0 weight, 1 ones, 2 conv base
    std::vector<tdesc> ts = {
        {"fc.weight", {D, NT * D}, 0}, {"hidden_norm.weight", {D}, 1}, {"norm.weight", {D}, 1},
        {"candidate_selector.hidden_projection.weight", {R, D}, 0},
        {"candidate_selector.predecessor_codebook", {V, R}, 0}, {"candidate_selector.successor_codebook", {V, R}, 0}};
    for (int l = 0; l < L; ++l) {
        const std::string p = "layers." + std::to_string(l) + ".";
        ts.push_back({p + "input_layernorm.weight", {D}, 1});
        ts.push_back({p + "post_attention_layernorm.weight", {D}, 1});
        ts.push_back({p + "self_attn.q_proj.weight", {NQ * 128, D}, 0});
        ts.push_back({p + "self_attn.k_proj.weight", {NKV * 128, D}, 0});
        ts.push_back({p + "self_attn.v_proj.weight", {NKV * 128, D}, 0});
        ts.push_back({p + "self_attn.o_proj.weight", {D, NQ * 128}, 0});
        ts.push_back({p + "self_attn.q_norm.weight", {128}, 1});
        ts.push_back({p + "self_attn.k_norm.weight", {128}, 1});
        ts.push_back({p + "mlp.gate_proj.weight", {F, D}, 0});
        ts.push_back({p + "mlp.up_proj.weight", {F, D}, 0});
        ts.push_back({p + "mlp.down_proj.weight", {D, F}, 0});
        ts.push_back({p + "attention_conv.base_kernel", {2, 2, D}, 2});
        ts.push_back({p + "attention_conv.kernel_projection.weight", {CO, D}, 0});
        ts.push_back({p + "mlp_conv.base_kernel", {2, 2, D}, 2});
        ts.push_back({p + "mlp_conv.kernel_projection.weight", {CO, D}, 0});
    }
    std::string hdr = "{";
    uint64_t off = 0;
    for (size_t i = 0; i < ts.size(); ++i) {
        uint64_t n = 1;
        std::string shp;
        for (size_t k = 0; k < ts[i].shape.size(); ++k) {
            n *= static_cast<uint64_t>(ts[i].shape[k]);
            shp += (k ? "," : "") + std::to_string(ts[i].shape[k]);
        }
        hdr += (i ? "," : "") + std::string("\"") + ts[i].name + "\":{\"dtype\":\"BF16\",\"shape\":[" + shp +
               "],\"data_offsets\":[" + std::to_string(off) + "," + std::to_string(off + 2 * n) + "]}";
        off += 2 * n;
    }
    hdr += "}";
    while (hdr.size() % 8 != 0) hdr += ' ';
    std::ofstream f(dir + "/model.safetensors", std::ios::binary);
    const uint64_t hl = hdr.size();
    f.write(reinterpret_cast<const char *>(&hl), 8);
    f.write(hdr.data(), static_cast<std::streamsize>(hdr.size()));
    for (size_t i = 0; i < ts.size(); ++i) {
        uint64_t n = 1;
        for (int64_t d : ts[i].shape) n *= static_cast<uint64_t>(d);
        const int64_t fan_in = ts[i].shape.back();
        const float sc = 1.0f / std::sqrt(static_cast<float>(fan_in));
        std::vector<uint16_t> buf(n);
        for (uint64_t j = 0; j < n; ++j) {
            float v = 1.0f;
            if (ts[i].kind == 0) v = sc * gauss(0xC4ECULL * 7919ULL * (i + 1) + j);
            if (ts[i].kind == 2) v = (j / static_cast<uint64_t>(fan_in)) % 2 == 0 ? 1.0f : 0.25f;
            buf[j] = f32_to_bf16(v);
        }
        f.write(reinterpret_cast<const char *>(buf.data()), static_cast<std::streamsize>(2 * n));
    }
    if (!f) { err = "cannot write synthetic model.safetensors"; return false; }
    return true;
}

// Inject n_ctx positions of deterministic taps, then draft at n_ctx (eager, then graph replay); returns out_hidden.
static bool far_engine_draft(fn::dflash2::engine & eng, int64_t n_ctx, bool refill, cudaStream_t s,
                             std::vector<float> & out, std::vector<float> & out_graph, std::string & err) {
    const auto & cfg = eng.cfg();
    const int D = cfg.hidden_size, NT = eng.n_taps(), W = cfg.sliding_window;
    std::vector<float *> taps(static_cast<size_t>(NT), nullptr);
    std::vector<float> h(static_cast<size_t>(W) * D);
    for (int t = 0; t < NT; ++t) (void) cudaMalloc(&taps[static_cast<size_t>(t)], h.size() * sizeof(float));
    bool ok = true;
    if (refill) {
        ok = eng.reset_slot(0, s, err);
        for (int64_t p = 0; p < n_ctx && ok; p += W) {
            const int n = static_cast<int>(std::min<int64_t>(W, n_ctx - p));
            for (int t = 0; t < NT; ++t) {
                for (int r = 0; r < n; ++r) {
                    for (int c = 0; c < D; ++c) {
                        h[static_cast<size_t>(r) * D + c] =
                            gauss((static_cast<uint64_t>(p + r) * 8 + t) * 4099ULL + c + 0x7A95ULL);
                    }
                }
                (void) cudaMemcpy(taps[static_cast<size_t>(t)], h.data(), static_cast<size_t>(n) * D * sizeof(float),
                                  cudaMemcpyHostToDevice);
            }
            ok = eng.inject_f32(0, p, n, taps.data(), s, err);
        }
    }
    std::vector<float> emb(static_cast<size_t>(D));
    for (int c = 0; c < D; ++c) emb[static_cast<size_t>(c)] = gauss(0xA4C40ULL + c);
    (void) cudaMemcpy(eng.anchor_embd_dev(), emb.data(), emb.size() * sizeof(float), cudaMemcpyHostToDevice);
    for (int c = 0; c < D; ++c) emb[static_cast<size_t>(c)] = gauss(0x3A5CULL + c);
    (void) cudaMemcpy(eng.mask_embd_dev(), emb.data(), emb.size() * sizeof(float), cudaMemcpyHostToDevice);
    const int d_want = 4;
    out.assign(static_cast<size_t>(d_want) * D, 0.0f);
    out_graph.assign(out.size(), 0.0f);
    for (int rep = 0; rep < 3 && ok; ++rep) { // run 0 eager, later runs replay the captured block graph
        ok = eng.run_block(0, n_ctx, eng.anchor_embd_dev(), eng.mask_embd_dev(), d_want, eng.draft_hidden_dev(),
                           eng.hp_pinned_host(), s, err) &&
             cudaStreamSynchronize(s) == cudaSuccess &&
             cudaMemcpy(rep == 0 ? out.data() : out_graph.data(), eng.draft_hidden_dev(), out.size() * sizeof(float),
                        cudaMemcpyDeviceToHost) == cudaSuccess;
    }
    for (float * p : taps) (void) cudaFree(p);
    return ok;
}

static double far_max_diff(const std::vector<float> & a, const std::vector<float> & b) {
    double m = 0.0;
    for (size_t i = 0; i < a.size() && i < b.size(); ++i) m = std::max(m, static_cast<double>(std::fabs(a[i] - b[i])));
    return m;
}

static int run_engine_far_ab() {
    std::string err;
    const char * tmp = std::getenv("TMPDIR");
    const std::string dir = std::string(tmp && *tmp ? tmp : "/tmp") + "/fnfl-dflash2-synth-" + std::to_string(getpid());
    if (mkdir(dir.c_str(), 0700) != 0 || !far_write_synth_ckpt(dir, err)) {
        std::fprintf(stderr, "engine A/B: cannot write synthetic checkpoint in %s: %s\n", dir.c_str(), err.c_str());
        return 1;
    }
    std::printf("=== Engine A/B (synthetic 2-layer drafter, retrieve_chunks=32): resident 32K vs hierarchical 64K ===\n");
    bool all_ok = true;
    auto check = [&](bool c, const char * what) {
        std::printf("  [%s] %s\n", c ? "PASS" : "FAIL", what);
        all_ok = all_ok && c;
    };
    cudaStream_t s = nullptr;
    (void) cudaSetDevice(0);
    (void) cudaStreamCreate(&s);
    {
        fn::dflash2::engine res, hier, none;
        if (!res.init(dir, 1, 0, false, err, -1, 32, 1, 0) || !hier.init(dir, 1, 0, false, err, -1, 32, 1, 65536) ||
            !none.init(dir, 1, 0, false, err, -1, 0, 1, 0)) {
            std::fprintf(stderr, "engine A/B init failed: %s\n", err.c_str());
            all_ok = false;
        } else {
            std::printf("  resident: far_capacity=%d hierarchical=%d VRAM ws %.1f MiB | hier: far_capacity=%d "
                        "hierarchical=%d VRAM ws %.1f MiB, pinned host %.1f MiB\n",
                        res.far_capacity(), res.far_hierarchical() ? 1 : 0, mib(res.workspace_bytes()),
                        hier.far_capacity(), hier.far_hierarchical() ? 1 : 0, mib(hier.workspace_bytes()),
                        mib(hier.far_host_bytes()));
            check(!res.far_hierarchical() && res.far_capacity() == 32768 && hier.far_hierarchical() &&
                      hier.far_capacity() == 65536 && hier.far_host_bytes() > 0,
                  "far_capacity <= 32768 stays resident; 65536 selects the hierarchical host-backed archive");
            // 12000 tokens: <= S super-chunks are eligible, so stage 1 keeps all and the selection must be exact.
            std::vector<float> a, ag, b, bg, c, cg;
            const bool ok = far_engine_draft(res, 12000, true, s, a, ag, err) &&
                            far_engine_draft(hier, 12000, true, s, b, bg, err) &&
                            far_engine_draft(none, 12000, true, s, c, cg, err);
            if (!ok) std::fprintf(stderr, "engine A/B run failed: %s\n", err.c_str());
            const double d_ab = far_max_diff(a, b), d_g = far_max_diff(bg, b), d_ag = far_max_diff(ag, a);
            const double d_ac = far_max_diff(a, c);
            std::printf("  ctx 12000: max|resident - hier| = %.3g (graph replay: resident %.3g, hier %.3g), "
                        "max|retrieval on - off| = %.3g\n", d_ab, d_ag, d_g, d_ac);
            check(ok && d_ab == 0.0 && d_g == 0.0 && d_ag == 0.0, "hierarchical draft == resident draft (bitwise)");
            check(ok && d_ac > 1e-4, "far retrieval is active (draft differs from retrieval off)");
            // truncate to 8000 on both and draft again without refilling
            const bool tok = res.truncate_slot(0, 8000, s, err) && hier.truncate_slot(0, 8000, s, err) &&
                             far_engine_draft(res, 8000, false, s, a, ag, err) &&
                             far_engine_draft(hier, 8000, false, s, b, bg, err);
            std::printf("  after truncate_slot(8000): max|resident - hier| = %.3g\n", far_max_diff(a, b));
            check(tok && far_max_diff(a, b) == 0.0, "truncate_slot keeps the hierarchical draft == resident draft");
        }
    }
    (void) cudaStreamDestroy(s);
    std::remove((dir + "/config.json").c_str());
    std::remove((dir + "/model.safetensors").c_str());
    (void) rmdir(dir.c_str());
    std::printf("ENGINE A/B: %s\n", all_ok ? "PASS" : "FAIL");
    return all_ok ? 0 : 1;
}

// Checkpoint parity and microbenchmark for DFlash2 draft checkpoints.
static int run_model_test(const std::string & model_dir) {

    fn::dflash2::engine eng;
    std::string err;
    if (!eng.init(model_dir, /*n_slots=*/2, /*device=*/0, /*tap_output=*/false, err)) {
        std::fprintf(stderr, "init failed: %s\n", err.c_str());
        return 1;
    }
    const auto & cfg = eng.cfg();
    std::printf("Loaded DFlash2: L=%d D=%d FFN=%d nq=%d nkv=%d B=%d W=%d taps=%zu (first=%d last=%d)\n",
                cfg.n_layers, cfg.hidden_size, cfg.intermediate, cfg.n_q_heads, cfg.n_kv_heads,
                cfg.block_size, cfg.sliding_window, cfg.tap_layers.size(),
                cfg.tap_layers.front(), cfg.tap_layers.back());

    const int N_ctx  = 12;
    const int B      = cfg.block_size;
    const int D      = cfg.hidden_size;
    const int FFN    = cfg.intermediate;
    const int NQ     = cfg.n_q_heads;
    const int QD     = NQ * cfg.head_dim;
    const int conv_rows = 2 * cfg.conv_kernel * (D / cfg.conv_group);
    const int NKV    = cfg.n_kv_heads;
    const int NT     = static_cast<int>(cfg.tap_layers.size());
    const int R      = cfg.selector_rank;
    const int d_want = 4;

    std::vector<std::vector<float>> h_taps(NT, std::vector<float>(static_cast<size_t>(N_ctx) * D));
    std::vector<float> h_feats(static_cast<size_t>(N_ctx) * NT * D);
    for (int r = 0; r < N_ctx; ++r) {
        for (int t = 0; t < NT; ++t) {
            for (int c = 0; c < D; ++c) {
                float v = det_val(static_cast<uint64_t>(r) * 1000003ULL + t * 10007ULL + c + 17ULL);
                h_taps[t][static_cast<size_t>(r) * D + c] = v;
                h_feats[(static_cast<size_t>(r) * NT + t) * D + c] = v;
            }
        }
    }
    std::vector<float> h_anchor(D), h_mask(D);
    for (int c = 0; c < D; ++c) {
        h_anchor[c] = det_val(900001ULL + c);
        h_mask[c]   = det_val(950001ULL + c);
    }

    cudaStream_t stream = nullptr;
    cudaSetDevice(0);
    cudaStreamCreate(&stream);

    std::vector<float *> d_taps(NT, nullptr);
    for (int t = 0; t < NT; ++t) {
        cudaMalloc(&d_taps[t], static_cast<size_t>(N_ctx) * D * sizeof(float));
        cudaMemcpy(d_taps[t], h_taps[t].data(), static_cast<size_t>(N_ctx) * D * sizeof(float), cudaMemcpyHostToDevice);
    }
    cudaMemcpy(eng.anchor_embd_dev(), h_anchor.data(), D * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(eng.mask_embd_dev(),   h_mask.data(),   D * sizeof(float), cudaMemcpyHostToDevice);

    float * d_out_h = nullptr;
    cudaMalloc(&d_out_h, static_cast<size_t>(d_want) * D * sizeof(float));
    std::vector<float> gpu_hp(static_cast<size_t>(d_want) * R, 0.0f);

    if (!eng.reset_slot(0, stream, err) ||
        !eng.inject_f32(0, 0, N_ctx, d_taps.data(), stream, err) ||
        !eng.run_block(0, N_ctx, eng.anchor_embd_dev(), eng.mask_embd_dev(), d_want, d_out_h, gpu_hp.data(), stream, err)) {
        std::fprintf(stderr, "GPU run failed: %s\n", err.c_str());
        return 1;
    }
    cudaStreamSynchronize(stream);
    std::vector<float> gpu_h(static_cast<size_t>(d_want) * D, 0.0f);
    cudaMemcpy(gpu_h.data(), d_out_h, gpu_h.size() * sizeof(float), cudaMemcpyDeviceToHost);

    st_reader st;
    if (!st.open(model_dir + "/model.safetensors")) {
        std::fprintf(stderr, "st open failed\n");
        return 1;
    }

    std::vector<float> ctx_fc, ctx_h;
    cpu_matmul(st.read_f32("fc.weight"), h_feats, ctx_fc, D, N_ctx, NT * D);
    cpu_rmsnorm(ctx_fc, st.read_f32("hidden_norm.weight"), ctx_h, N_ctx, D, cfg.rms_eps);

    std::vector<float> h(static_cast<size_t>(B) * D);
    std::memcpy(h.data(), h_anchor.data(), D * sizeof(float));
    for (int b = 1; b < B; ++b) {
        std::memcpy(h.data() + static_cast<size_t>(b) * D, h_mask.data(), D * sizeof(float));
    }

    for (int l = 0; l < cfg.n_layers; ++l) {
        std::string pfx = "layers." + std::to_string(l) + ".";
        auto k_w = st.read_f32(pfx + "self_attn.k_proj.weight");
        auto v_w = st.read_f32(pfx + "self_attn.v_proj.weight");
        auto kn  = st.read_f32(pfx + "self_attn.k_norm.weight");

        std::vector<float> K_ctx, V_ctx;
        cpu_matmul(k_w, ctx_h, K_ctx, NKV * 128, N_ctx, D);
        cpu_head_norm_rope(K_ctx, kn, N_ctx, NKV, 0, cfg.rms_eps, cfg.rope_theta);
        cpu_matmul(v_w, ctx_h, V_ctx, NKV * 128, N_ctx, D);
        // The context KV ring stores half values. The current block stays in FP32.
        round_fp16(K_ctx);
        round_fp16(V_ctx);

        std::vector<float> xn, adyn, xc, Q, K, V, ao, o_proj_out, oc;
        cpu_rmsnorm(h, st.read_f32(pfx + "input_layernorm.weight"), xn, B, D, cfg.rms_eps);
        cpu_matmul(st.read_f32(pfx + "attention_conv.kernel_projection.weight"), xn, adyn, conv_rows, B, D);
        auto abase = st.read_f32(pfx + "attention_conv.base_kernel");
        cpu_conv(xn, adyn, abase, xc, B, D, cfg.conv_group, 0);

        cpu_matmul(st.read_f32(pfx + "self_attn.q_proj.weight"), xc, Q, NQ * 128, B, D);
        cpu_matmul(k_w, xc, K, NKV * 128, B, D);
        cpu_matmul(v_w, xc, V, NKV * 128, B, D);
        cpu_head_norm_rope(Q, st.read_f32(pfx + "self_attn.q_norm.weight"), B, NQ, N_ctx, cfg.rms_eps, cfg.rope_theta);
        cpu_head_norm_rope(K, kn, B, NKV, N_ctx, cfg.rms_eps, cfg.rope_theta);

        ao.assign(static_cast<size_t>(B) * QD, 0.0f);
        const float scale = 1.0f / std::sqrt(128.0f);
        const int gqa = NQ / NKV;
        for (int bi = 0; bi < B; ++bi) {
            for (int qh = 0; qh < NQ; ++qh) {
                int kvh = qh / gqa;
                const float * qp = Q.data() + (bi * NQ + qh) * 128;
                std::vector<float> sc(N_ctx + B);
                float mx = -1e30f;
                for (int j = 0; j < N_ctx; ++j) {
                    const float * kp = K_ctx.data() + (j * NKV + kvh) * 128;
                    double dot = 0.0;
                    for (int d = 0; d < 128; ++d) dot += qp[d] * kp[d];
                    sc[j] = static_cast<float>(dot) * scale;
                    mx = std::max(mx, sc[j]);
                }
                for (int j = 0; j < B; ++j) {
                    const float * kp = K.data() + (j * NKV + kvh) * 128;
                    double dot = 0.0;
                    for (int d = 0; d < 128; ++d) dot += qp[d] * kp[d];
                    sc[N_ctx + j] = static_cast<float>(dot) * scale;
                    mx = std::max(mx, sc[N_ctx + j]);
                }
                double lsum = 0.0;
                for (float & v : sc) { v = std::exp(v - mx); lsum += v; }
                float * op = ao.data() + (bi * NQ + qh) * 128;
                for (int d = 0; d < 128; ++d) {
                    double acc = 0.0;
                    for (int j = 0; j < N_ctx; ++j) acc += sc[j] * V_ctx[(j * NKV + kvh) * 128 + d];
                    for (int j = 0; j < B; ++j) acc += sc[N_ctx + j] * V[(j * NKV + kvh) * 128 + d];
                    op[d] = static_cast<float>(acc / lsum);
                }
            }
        }
        cpu_matmul(st.read_f32(pfx + "self_attn.o_proj.weight"), ao, o_proj_out, D, B, QD);
        cpu_conv(o_proj_out, adyn, abase, oc, B, D, cfg.conv_group, 1);
        for (size_t i = 0; i < h.size(); ++i) h[i] += oc[i];

        std::vector<float> pn, mdyn, mc, gate, up, act, dp, mc2;
        cpu_rmsnorm(h, st.read_f32(pfx + "post_attention_layernorm.weight"), pn, B, D, cfg.rms_eps);
        cpu_matmul(st.read_f32(pfx + "mlp_conv.kernel_projection.weight"), pn, mdyn, conv_rows, B, D);
        auto mbase = st.read_f32(pfx + "mlp_conv.base_kernel");
        cpu_conv(pn, mdyn, mbase, mc, B, D, cfg.conv_group, 0);
        cpu_matmul(st.read_f32(pfx + "mlp.gate_proj.weight"), mc, gate, FFN, B, D);
        cpu_matmul(st.read_f32(pfx + "mlp.up_proj.weight"),   mc, up,   FFN, B, D);
        act.resize(gate.size());
        for (size_t i = 0; i < gate.size(); ++i) {
            float g = gate[i];
            act[i] = (g / (1.0f + std::exp(-g))) * up[i];
        }
        cpu_matmul(st.read_f32(pfx + "mlp.down_proj.weight"), act, dp, D, B, FFN);
        cpu_conv(dp, mdyn, mbase, mc2, B, D, cfg.conv_group, 1);
        for (size_t i = 0; i < h.size(); ++i) h[i] += mc2[i];
    }

    std::vector<float> cpu_h_all;
    cpu_rmsnorm(h, st.read_f32("norm.weight"), cpu_h_all, B, D, cfg.rms_eps);
    std::vector<float> cpu_h(cpu_h_all.begin() + D, cpu_h_all.begin() + static_cast<size_t>(d_want + 1) * D);
    std::vector<float> cpu_hp;
    cpu_matmul(st.read_f32("candidate_selector.hidden_projection.weight"), cpu_h, cpu_hp, R, d_want, D);

    double max_err_h = 0.0, rms_h = 0.0, ref_rms_h = 0.0;
    for (size_t i = 0; i < cpu_h.size(); ++i) {
        double e = std::abs(gpu_h[i] - cpu_h[i]);
        max_err_h = std::max(max_err_h, e);
        rms_h += e * e;
        ref_rms_h += static_cast<double>(cpu_h[i]) * cpu_h[i];
    }
    rms_h = std::sqrt(rms_h / cpu_h.size());
    ref_rms_h = std::sqrt(ref_rms_h / cpu_h.size());

    double max_err_hp = 0.0, rms_hp = 0.0;
    for (size_t i = 0; i < cpu_hp.size(); ++i) {
        double e = std::abs(gpu_hp[i] - cpu_hp[i]);
        max_err_hp = std::max(max_err_hp, e);
        rms_hp += e * e;
    }
    rms_hp = std::sqrt(rms_hp / cpu_hp.size());
    std::printf("Parity out_hidden: max_abs=%.6f rms=%.6f (ref_rms=%.6f rel_rms=%.5f)\n",
                max_err_h, rms_h, ref_rms_h, rms_h / ref_rms_h);
    std::printf("Parity out_hp:     max_abs=%.6f rms=%.6f\n", max_err_hp, rms_hp);

    const int V0 = 124160, V1 = 124160;
    std::vector<float> logits0(static_cast<size_t>(d_want) * V0), logits1(static_cast<size_t>(d_want) * V1);
    for (int r = 0; r < d_want; ++r) {
        for (int c = 0; c < V0; ++c) logits0[static_cast<size_t>(r) * V0 + c] = det_val(1000000ULL * r + c) * 20.0f;
        for (int c = 0; c < V1; ++c) logits1[static_cast<size_t>(r) * V1 + c] = det_val(5000000ULL * r + c) * 20.0f;
        for (int k = 0; k < 10; ++k) {
            logits0[static_cast<size_t>(r) * V0 + (r * 997 + k * 7919) % V0] = 10.0f + k * 0.5f;
            logits1[static_cast<size_t>(r) * V1 + (r * 1301 + k * 6131) % V1] = 10.25f + k * 0.5f;
        }
    }
    float *d_l0 = nullptr, *d_l1 = nullptr, *d_v0 = nullptr, *d_v1 = nullptr;
    int32_t *d_i0 = nullptr, *d_i1 = nullptr;
    cudaMalloc(&d_l0, logits0.size() * sizeof(float));
    cudaMalloc(&d_l1, logits1.size() * sizeof(float));
    cudaMalloc(&d_v0, d_want * 16 * sizeof(float));
    cudaMalloc(&d_v1, d_want * 16 * sizeof(float));
    cudaMalloc(&d_i0, d_want * 16 * sizeof(int32_t));
    cudaMalloc(&d_i1, d_want * 16 * sizeof(int32_t));
    cudaMemcpy(d_l0, logits0.data(), logits0.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_l1, logits1.data(), logits1.size() * sizeof(float), cudaMemcpyHostToDevice);

    if (!fn::dflash2::engine::top16_reduce(d_l0, d_want, V0, 0,  d_v0, d_i0, stream, err) ||
        !fn::dflash2::engine::top16_reduce(d_l1, d_want, V1, V0, d_v1, d_i1, stream, err)) {
        std::fprintf(stderr, "top16_reduce failed: %s\n", err.c_str());
        return 1;
    }
    cudaStreamSynchronize(stream);
    std::vector<float> hv0(d_want * 16), hv1(d_want * 16), hm_v(d_want * 16);
    std::vector<int32_t> hi0(d_want * 16), hi1(d_want * 16), hm_i(d_want * 16);
    cudaMemcpy(hv0.data(), d_v0, hv0.size() * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(hv1.data(), d_v1, hv1.size() * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(hi0.data(), d_i0, hi0.size() * sizeof(int32_t), cudaMemcpyDeviceToHost);
    cudaMemcpy(hi1.data(), d_i1, hi1.size() * sizeof(int32_t), cudaMemcpyDeviceToHost);
    fn::dflash2::engine::merge_top_k(d_want, 16, hv0.data(), hi0.data(), hv1.data(), hi1.data(), hm_v.data(), hm_i.data());

    bool top16_ok = true;
    for (int r = 0; r < d_want; ++r) {
        std::vector<std::pair<float, int32_t>> all;
        all.reserve(V0 + V1);
        for (int c = 0; c < V0; ++c) all.emplace_back(logits0[static_cast<size_t>(r) * V0 + c], c);
        for (int c = 0; c < V1; ++c) all.emplace_back(logits1[static_cast<size_t>(r) * V1 + c], V0 + c);
        std::partial_sort(all.begin(), all.begin() + 16, all.end(),
                          [](const auto & a, const auto & b) {
                              return a.first > b.first || (a.first == b.first && a.second < b.second);
                          });
        for (int k = 0; k < 16; ++k) {
            if (hm_i[r * 16 + k] != all[k].second || std::abs(hm_v[r * 16 + k] - all[k].first) > 1e-6f) {
                std::fprintf(stderr, "top16 mismatch row=%d k=%d gpu=(%d,%.6f) cpu=(%d,%.6f)\n",
                             r, k, hm_i[r * 16 + k], hm_v[r * 16 + k], all[k].second, all[k].first);
                top16_ok = false;
            }
        }
    }
    int32_t prop[4] = {};
    float probs[4] = {};
    eng.select_tokens(/*anchor=*/42, d_want, gpu_hp.data(), hm_v.data(), hm_i.data(), prop, probs);
    std::printf("top16 exact match: %s | selected tokens: [%d (%.3f), %d (%.3f), %d (%.3f), %d (%.3f)]\n",
                top16_ok ? "PASS" : "FAIL",
                prop[0], probs[0], prop[1], probs[1], prop[2], probs[2], prop[3], probs[3]);

    // Quick V100 microbenchmark (with 512 context tokens in ring)
    std::vector<float *> d_bench_taps(NT, nullptr);
    for (int t = 0; t < NT; ++t) {
        cudaMalloc(&d_bench_taps[t], static_cast<size_t>(512) * D * sizeof(float));
        cudaMemset(d_bench_taps[t], 0, static_cast<size_t>(512) * D * sizeof(float));
    }
    eng.reset_slot(1, stream, err);
    eng.inject_f32(1, 0, 512, d_bench_taps.data(), stream, err);
    cudaStreamSynchronize(stream);

    cudaEvent_t e0, e1;
    cudaEventCreate(&e0);
    cudaEventCreate(&e1);
    const int iters = 50;
    for (int i = 0; i < 5; ++i) {
        eng.inject_f32(1, 512, 4, d_bench_taps.data(), stream, err);
        eng.run_block(1, 516, eng.anchor_embd_dev(), eng.mask_embd_dev(), 4, eng.draft_hidden_dev(), eng.hp_pinned_host(), stream, err);
        fn::dflash2::engine::top16_reduce(d_l0, 4, V0, 0, d_v0, d_i0, stream, err);
    }
    cudaStreamSynchronize(stream);

    cudaEventRecord(e0, stream);
    for (int i = 0; i < iters; ++i) eng.inject_f32(1, 512, 4, d_bench_taps.data(), stream, err);
    cudaEventRecord(e1, stream);
    cudaEventSynchronize(e1);
    float ms_inj = 0; cudaEventElapsedTime(&ms_inj, e0, e1);

    cudaEventRecord(e0, stream);
    for (int i = 0; i < iters; ++i) {
        eng.run_block(1, 516, eng.anchor_embd_dev(), eng.mask_embd_dev(), 4, eng.draft_hidden_dev(), eng.hp_pinned_host(), stream, err);
    }
    cudaEventRecord(e1, stream);
    cudaEventSynchronize(e1);
    float ms_blk = 0; cudaEventElapsedTime(&ms_blk, e0, e1);

    cudaEventRecord(e0, stream);
    for (int i = 0; i < iters; ++i) fn::dflash2::engine::top16_reduce(d_l0, 4, V0, 0, d_v0, d_i0, stream, err);
    cudaEventRecord(e1, stream);
    cudaEventSynchronize(e1);
    float ms_top16 = 0; cudaEventElapsedTime(&ms_top16, e0, e1);

    // Also bench ctx=0 (GEMMs only) and ctx=2048 (full window)
    eng.reset_slot(1, stream, err);
    cudaStreamSynchronize(stream);
    cudaEventRecord(e0, stream);
    for (int i = 0; i < iters; ++i) eng.run_block(1, 0, eng.anchor_embd_dev(), eng.mask_embd_dev(), 4, eng.draft_hidden_dev(), eng.hp_pinned_host(), stream, err);
    cudaEventRecord(e1, stream); cudaEventSynchronize(e1);
    float ms_blk0 = 0; cudaEventElapsedTime(&ms_blk0, e0, e1);

    for (int c = 0; c < 4; ++c) eng.inject_f32(1, c * 512, 512, d_bench_taps.data(), stream, err);
    cudaStreamSynchronize(stream);
    cudaEventRecord(e0, stream);
    for (int i = 0; i < iters; ++i) eng.run_block(1, 2048, eng.anchor_embd_dev(), eng.mask_embd_dev(), 4, eng.draft_hidden_dev(), eng.hp_pinned_host(), stream, err);
    cudaEventRecord(e1, stream); cudaEventSynchronize(e1);
    float ms_blk2048 = 0; cudaEventElapsedTime(&ms_blk2048, e0, e1);
    std::printf("V100 run_block scaling: ctx=0 %.3f ms | ctx=512 %.3f ms | ctx=2048 %.3f ms\n",
                ms_blk0 / iters, ms_blk / iters, ms_blk2048 / iters);
    std::printf("V100 bench (ctx=512, B=8, d=4): inject(4)=%.3f ms | run_block(B=8)=%.3f ms | top16(4x124k)=%.3f ms\n",
                ms_inj / iters, ms_blk / iters, ms_top16 / iters);

    const bool q8_mode = eng.q8_weights();
    const bool finite_err = std::isfinite(max_err_h) && std::isfinite(rms_h) &&
                            std::isfinite(ref_rms_h) && ref_rms_h > 0.0 &&
                            std::isfinite(max_err_hp) && std::isfinite(rms_hp);
    const bool ok = top16_ok && finite_err &&
                    (q8_mode ? ((rms_h / ref_rms_h < 0.06) && (max_err_h < 0.8) && (max_err_hp < 2.0))
                             : ((rms_h / ref_rms_h < 0.005) && (max_err_h < 0.05) && (max_err_hp < 0.05)));
    std::printf("OVERALL: %s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}

} // namespace

// Usage: fnfl-dflash2-test [model_dir] [--far-only | --no-far]
// The far-KV retrieval tests need no checkpoint. The model test runs when model_dir is given or ./models/dflash2
// holds a config.json.
int main(int argc, char ** argv) {
    std::string model_dir = "./models/dflash2";
    bool model_given = false, far = true, model = true;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--far-only") {
            model = false;
        } else if (a == "--no-far") {
            far = false;
        } else {
            model_dir = a;
            model_given = true;
        }
    }
    int rc = 0;
    if (far) rc |= run_far_tests();
    if (far) rc |= run_engine_far_ab();
    if (model) {
        if (!model_given && !std::ifstream(model_dir + "/config.json").good()) {
            std::printf("model test: SKIP (no checkpoint at %s; pass a DFlash2 checkpoint dir)\n", model_dir.c_str());
        } else {
            rc |= run_model_test(model_dir);
        }
    }
    return rc;
}
