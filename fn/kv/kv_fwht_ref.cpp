#include "fn/kv/kv_fwht_ref.h"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace fn::kv::ref {

namespace {
// the format constants of fn/kv/kv_fwht_q4.cuh, restated so this file needs no GPU header
constexpr int32_t f16 = 0, q3 = 2;
int32_t code_bits(int32_t fmt) { return fmt == q3 ? 3 : 4; }
int32_t qmax(int32_t fmt) { return fmt == q3 ? 3 : 7; }
} // namespace

void fwht(double * x, int32_t n) {
    for (int32_t h = 1; h < n; h <<= 1) {
        for (int32_t i = 0; i < n; i += 2 * h) {
            for (int32_t j = i; j < i + h; ++j) {
                const double a = x[j];
                const double b = x[j + h];
                x[j]     = a + b;
                x[j + h] = a - b;
            }
        }
    }
    const double s = 1.0 / std::sqrt(static_cast<double>(n));
    for (int32_t i = 0; i < n; ++i) x[i] *= s;
}

void fwht(float * x, int32_t n) {
    std::vector<double> t(x, x + n);
    fwht(t.data(), n);
    for (int32_t i = 0; i < n; ++i) x[i] = static_cast<float>(t[i]);
}

uint16_t f32_to_f16(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    const uint32_t sign = (u >> 16) & 0x8000u;
    const uint32_t ex   = (u >> 23) & 0xffu;
    uint32_t       man  = u & 0x7fffffu;
    if (ex == 0xffu) return static_cast<uint16_t>(sign | 0x7c00u | (man ? 0x200u : 0u));
    int32_t e = static_cast<int32_t>(ex) - 127 + 15;
    if (e >= 31) return static_cast<uint16_t>(sign | 0x7c00u);
    if (e <= 0) {
        if (e < -10) return static_cast<uint16_t>(sign);
        man |= 0x800000u;
        const int32_t  shift = 14 - e;
        uint32_t       hm    = man >> shift;
        const uint32_t rem   = man & ((1u << shift) - 1u);
        const uint32_t half  = 1u << (shift - 1);
        if (rem > half || (rem == half && (hm & 1u))) ++hm;
        return static_cast<uint16_t>(sign | hm);
    }
    uint32_t       hm  = man >> 13;
    const uint32_t rem = man & 0x1fffu;
    if (rem > 0x1000u || (rem == 0x1000u && (hm & 1u))) {
        ++hm;
        if (hm == 0x400u) {
            hm = 0;
            ++e;
            if (e >= 31) return static_cast<uint16_t>(sign | 0x7c00u);
        }
    }
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(e) << 10) | hm);
}

float f16_to_f32(uint16_t h) {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t ex   = (h >> 10) & 0x1fu;
    uint32_t       man  = h & 0x3ffu;
    uint32_t       u;
    if (ex == 0) {
        if (man == 0) {
            u = sign;
        } else {
            int32_t e = -1;
            do {
                man <<= 1;
                ++e;
            } while ((man & 0x400u) == 0);
            u = sign | (static_cast<uint32_t>(127 - 15 - e) << 23) | ((man & 0x3ffu) << 13);
        }
    } else if (ex == 0x1fu) {
        u = sign | 0x7f800000u | (man << 13);
    } else {
        u = sign | ((ex - 15 + 127) << 23) | (man << 13);
    }
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

int32_t row_bytes(int32_t fmt, int32_t d, int32_t g) {
    return fmt == f16 ? 2 * d : (d / g) * 2 + d * code_bits(fmt) / 8;
}

void quant_row(int32_t fmt, const float * x, int32_t d, int32_t g, uint8_t * row) {
    if (fmt == f16) {
        for (int32_t i = 0; i < d; ++i) {
            const uint16_t h = f32_to_f16(x[i]);
            std::memcpy(row + 2 * i, &h, 2);
        }
        return;
    }
    const int32_t bits = code_bits(fmt);
    const int32_t qm   = qmax(fmt);
    uint8_t *     codes = row + (d / g) * 2;
    std::memset(codes, 0, static_cast<size_t>(d * bits / 8));
    for (int32_t gi = 0; gi < d / g; ++gi) {
        float a = 0.0f;
        for (int32_t i = 0; i < g; ++i) a = std::max(a, std::fabs(x[gi * g + i]));
        const uint16_t sb = f32_to_f16(a / static_cast<float>(qm));
        std::memcpy(row + 2 * gi, &sb, 2);
        const float s = f16_to_f32(sb);
        for (int32_t i = 0; i < g; ++i) {
            const int32_t idx = gi * g + i;
            int32_t       q   = 0;
            if (s > 0.0f) {
                q = static_cast<int32_t>(std::nearbyint(x[idx] / s));
                q = std::min(std::max(q, -qm), qm);
            }
            const uint32_t c  = static_cast<uint32_t>(q) & ((1u << bits) - 1u);
            const int32_t  bp = idx * bits;
            codes[bp >> 3] = static_cast<uint8_t>(codes[bp >> 3] | ((c << (bp & 7)) & 0xffu));
            if ((bp & 7) + bits > 8) {
                codes[(bp >> 3) + 1] = static_cast<uint8_t>(codes[(bp >> 3) + 1] | (c >> (8 - (bp & 7))));
            }
        }
    }
}

void dequant_row(int32_t fmt, const uint8_t * row, int32_t d, int32_t g, float * out) {
    if (fmt == f16) {
        for (int32_t i = 0; i < d; ++i) {
            uint16_t h;
            std::memcpy(&h, row + 2 * i, 2);
            out[i] = f16_to_f32(h);
        }
        return;
    }
    const int32_t   bits  = code_bits(fmt);
    const uint8_t * codes = row + (d / g) * 2;
    for (int32_t i = 0; i < d; ++i) {
        uint16_t sb;
        std::memcpy(&sb, row + 2 * (i / g), 2);
        const int32_t bp = i * bits;
        uint32_t      w  = codes[bp >> 3];
        if ((bp & 7) + bits > 8) w |= static_cast<uint32_t>(codes[(bp >> 3) + 1]) << 8;
        uint32_t c = (w >> (bp & 7)) & ((1u << bits) - 1u);
        int32_t  q = static_cast<int32_t>(c);
        if (q >= (1 << (bits - 1))) q -= (1 << bits);
        out[i] = static_cast<float>(q) * f16_to_f32(sb);
    }
}

// Hugging Face convention, recomputed in FP64 from the raw fields (not from rope_cfg_finalize's floats)
double rope_theta(const rope_cfg & c, double freq_base, int32_t pair, int32_t n_rot, int32_t pos) {
    const double theta = std::pow(freq_base, -2.0 * pair / n_rot);
    if (c.mode == rope_yarn && c.factor > 1.0f) {
        const double kPi = 3.14159265358979323846;
        auto cd = [&](double b) {
            return n_rot * std::log(c.orig_ctx / (b * 2.0 * kPi)) / (2.0 * std::log(freq_base));
        };
        double lo = std::max(std::floor(cd(c.beta_fast)), 0.0);
        double hi = std::min(std::ceil(cd(c.beta_slow)), static_cast<double>(n_rot - 1));
        if (lo == hi) hi += 0.001;
        const double r = std::min(std::max((pair - lo) / (hi - lo), 0.0), 1.0);
        return theta / c.factor * r + theta * (1.0 - r);
    }
    if (c.mode == rope_ntk && c.factor > 1.0f && pos + 1 > c.orig_ctx) {
        const double s    = c.factor;
        const double base = freq_base * std::pow(s * (pos + 1) / c.orig_ctx - (s - 1.0),
                                                 static_cast<double>(n_rot) / (n_rot - 2));
        return std::pow(base, -2.0 * pair / n_rot);
    }
    return theta;
}

double rope_mscale(const rope_cfg & c) {
    return (c.mode == rope_yarn && c.factor > 1.0f) ? 0.1 * std::log(static_cast<double>(c.factor)) + 1.0 : 1.0;
}

void rope_apply(const rope_cfg & c, double freq_base, int32_t n_rot, int32_t pos, int32_t angle_pos,
                const double * in, double * out, int32_t d) {
    std::vector<double> t(in, in + d);
    const int32_t half = n_rot / 2;
    const double  ms   = ref::rope_mscale(c);
    for (int32_t p = 0; p < half; ++p) {
        const double ang = static_cast<double>(angle_pos) * ref::rope_theta(c, freq_base, p, n_rot, pos);
        const double cs = std::cos(ang) * ms, sn = std::sin(ang) * ms;
        out[p]        = t[p] * cs - t[p + half] * sn;
        out[p + half] = t[p] * sn + t[p + half] * cs;
    }
    for (int32_t i = n_rot; i < d; ++i) out[i] = t[i];
}

int32_t dca_rel(int32_t chunk, int32_t local, int32_t q, int32_t k) {
    const int32_t lc = chunk - local;
    const int32_t kp = k % lc;
    const int32_t cq = q / lc, ck = k / lc;
    if (cq == ck) return (q % lc) - kp;
    if (cq == ck + 1) return std::min(q % lc + lc, chunk) - kp;
    return chunk - kp;
}

void attend(const double * q, const float * k, const float * v, int64_t n, int32_t d, double * out,
            int64_t * top1) {
    std::vector<double> s(static_cast<size_t>(n));
    const double scale = 1.0 / std::sqrt(static_cast<double>(d));
    double       mx    = -1e300;
    int64_t      arg   = 0;
    for (int64_t j = 0; j < n; ++j) {
        double dot = 0.0;
        for (int32_t i = 0; i < d; ++i) dot += q[i] * static_cast<double>(k[j * d + i]);
        s[j] = dot * scale;
        if (s[j] > mx) {
            mx  = s[j];
            arg = j;
        }
    }
    double l = 0.0;
    for (int32_t i = 0; i < d; ++i) out[i] = 0.0;
    for (int64_t j = 0; j < n; ++j) {
        const double p = std::exp(s[j] - mx);
        l += p;
        for (int32_t i = 0; i < d; ++i) out[i] += p * static_cast<double>(v[j * d + i]);
    }
    for (int32_t i = 0; i < d; ++i) out[i] /= l;
    if (top1 != nullptr) *top1 = arg;
}

} // namespace fn::kv::ref
