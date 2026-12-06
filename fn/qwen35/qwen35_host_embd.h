#pragma once

// Exact CPU row dequantizer for the host-RAM token_embd (--fnfl-host-embd / CHINOOK_HOST_EMBD=1).
//
// Every element is computed with the SAME float operations, in the same order, as decode_elem() in
// qwen35_kernels.cu (the GPU embed_lookup path), so a host-dequantized row is bit-identical to the GPU one:
//   F32/BF16       exact bit moves
//   Q8_0/Q4_0/IQ4_NL/IQ4_XS/Q6_K   products only (left to right), no adds -> nothing for a compiler to contract
//   Q4_K/Q5_K      fma(d * sc, q, -(dmin * m)): an explicit fused multiply-add on both sides (fmaf on the GPU,
//                  std::fma here), so -ffp-contract / --fmad / -mfma cannot change the rounding on either side
//   generic (F16, Q2_0, Q5_0, Q4_1, Q5_1, Q2_K, Q3_K, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S): the 32-value
//                  sub-block decode sub32() below mirrors gen::decode_sub32 in qwen35_kernels.cu: a value is
//                  s * float(code) (one product) or, for the formats with a min term (Q4_1, Q5_1, Q2_K),
//                  fma(s, float(code), o) on both sides
// FP16 scales are widened with an exact software conversion (subnormals included), matching __half2float.

#include "fn/qwen35/qwen35_types.h"
#include "fn/kernels/experts/grids.h"

#include <cmath>
#include <cstdint>
#include <cstring>

namespace fn::qwen35::host {

inline float f16_to_f32(uint16_t h) {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    uint32_t       exp  = (h >> 10) & 0x1Fu;
    uint32_t       mant = h & 0x3FFu;
    uint32_t       bits = 0;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            // FP16 subnormal -> normal FP32: renormalize the mantissa
            exp = 113;
            while ((mant & 0x400u) == 0) {
                mant <<= 1;
                --exp;
            }
            bits = sign | (exp << 23) | ((mant & 0x3FFu) << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

inline uint16_t ld_u16(const uint8_t * p) {
    uint16_t v;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

inline constexpr int8_t k_iq4_nl[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
};

inline void scale_min_k4(int32_t j, const uint8_t * q, uint8_t & d, uint8_t & m) {
    if (j < 4) {
        d = q[j] & 63;
        m = q[j + 4] & 63;
    } else {
        d = static_cast<uint8_t>((q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4));
        m = static_cast<uint8_t>((q[j + 4] >> 4) | ((q[j] >> 6) << 4));
    }
}

// ---- Generic 32-value sub-block decode (host mirror of gen::decode_sub32 in qwen35_kernels.cu) ----
// value j (0..31) = s[j >> 4] * float(code[j]) + (has_min ? o[j >> 4] : nothing; fused as one fma)
struct sub32 {
    int8_t code[32];
    float  s[2];
    float  o[2];
    bool   has_min;
};

inline uint32_t ld_u32(const uint8_t * p) {
    uint32_t v;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

inline uint32_t ksigns(uint32_t i) {
    uint32_t pc = 0;
    for (uint32_t t = i; t != 0; t &= t - 1) ++pc;
    return i | ((pc & 1u) << 7);
}

inline int32_t q3k_scale(const uint8_t * sc, int32_t is) {
    const int32_t lo = is < 8 ? (sc[is] & 0xF) : (sc[is - 8] >> 4);
    const int32_t hi = (sc[8 + (is & 3)] >> (2 * (is >> 2))) & 3;
    return (lo | (hi << 4)) - 32;
}

// sub-block sbi (32 values) of a row in format f
inline void decode_sub32(const uint8_t * row, qfmt f, int32_t sbi, sub32 & o) {
    o.has_min = false;
    o.o[0] = o.o[1] = 0.0f;
    const int32_t ib = sbi & 7; // sub-block of a 256-value superblock
    switch (f) {
        case qfmt::q5_0: {
            const uint8_t * b  = row + static_cast<size_t>(sbi) * 22;
            const float     d  = f16_to_f32(ld_u16(b));
            const uint32_t  qh = ld_u32(b + 2);
            for (int32_t i = 0; i < 16; ++i) {
                const int32_t lo = (b[6 + i] & 0xF) | (((qh >> i) & 1) << 4);
                const int32_t hi = (b[6 + i] >> 4) | (((qh >> (i + 16)) & 1) << 4);
                o.code[i]      = static_cast<int8_t>(lo - 16);
                o.code[i + 16] = static_cast<int8_t>(hi - 16);
            }
            o.s[0] = o.s[1] = d;
            return;
        }
        case qfmt::q4_1:
        case qfmt::q5_1: {
            const bool      q5 = f == qfmt::q5_1;
            const uint8_t * b  = row + static_cast<size_t>(sbi) * (q5 ? 24 : 20);
            const float     d  = f16_to_f32(ld_u16(b));
            const float     m  = f16_to_f32(ld_u16(b + 2));
            const uint32_t  qh = q5 ? ld_u32(b + 4) : 0u;
            const uint8_t * qs = b + (q5 ? 8 : 4);
            for (int32_t i = 0; i < 16; ++i) {
                o.code[i]      = static_cast<int8_t>((qs[i] & 0xF) | (((qh >> i) & 1) << 4));
                o.code[i + 16] = static_cast<int8_t>((qs[i] >> 4) | (((qh >> (i + 16)) & 1) << 4));
            }
            o.s[0] = o.s[1] = d;
            o.o[0] = o.o[1] = m;
            o.has_min = true;
            return;
        }
        case qfmt::q2_0: {
            const uint8_t * b = row + static_cast<size_t>(sbi >> 1) * 18;
            const float     d = f16_to_f32(ld_u16(b));
            const uint8_t * qs = b + 2 + 8 * (sbi & 1);
            for (int32_t j = 0; j < 32; ++j) {
                o.code[j] = static_cast<int8_t>(static_cast<int32_t>((qs[j >> 2] >> (2 * (j & 3))) & 3) - 1);
            }
            o.s[0] = o.s[1] = d;
            return;
        }
        case qfmt::q2_k: {
            const uint8_t * b    = row + static_cast<size_t>(sbi >> 3) * 84;
            const float     d    = f16_to_f32(ld_u16(b + 80));
            const float     dmin = f16_to_f32(ld_u16(b + 82));
            const int32_t   n = ib >> 2, j = ib & 3;
            for (int32_t l = 0; l < 32; ++l) o.code[l] = static_cast<int8_t>((b[16 + 32 * n + l] >> (2 * j)) & 3);
            for (int32_t h = 0; h < 2; ++h) {
                const uint8_t sc = b[8 * n + 2 * j + h];
                o.s[h] = d * static_cast<float>(sc & 0xF);
                o.o[h] = -(dmin * static_cast<float>(sc >> 4));
            }
            o.has_min = true;
            return;
        }
        case qfmt::q3_k: {
            const uint8_t * b = row + static_cast<size_t>(sbi >> 3) * 110;
            const float     d = f16_to_f32(ld_u16(b + 108));
            const int32_t   n = ib >> 2, j = ib & 3;
            for (int32_t l = 0; l < 32; ++l) {
                const int32_t q2 = (b[32 + 32 * n + l] >> (2 * j)) & 3;
                const int32_t hb = (b[l] >> (4 * n + j)) & 1;
                o.code[l] = static_cast<int8_t>(q2 + 4 * hb - 4);
            }
            for (int32_t h = 0; h < 2; ++h) o.s[h] = d * static_cast<float>(q3k_scale(b + 96, 8 * n + 2 * j + h));
            return;
        }
        case qfmt::iq2_xxs: {
            const uint8_t * b    = row + static_cast<size_t>(sbi >> 3) * 66;
            const float     d    = f16_to_f32(ld_u16(b));
            const uint32_t  aux0 = ld_u32(b + 2 + 8 * ib);
            const uint32_t  aux1 = ld_u32(b + 6 + 8 * ib);
            const float     db   = d * (0.5f + static_cast<float>(aux1 >> 28)) * 0.25f;
            for (int32_t l = 0; l < 4; ++l) {
                const uint64_t g  = fn::experts::iq2xxs_grid[(aux0 >> (8 * l)) & 0xFF];
                const uint32_t sg = ksigns((aux1 >> (7 * l)) & 127);
                for (int32_t k = 0; k < 8; ++k) {
                    const int32_t v = static_cast<int32_t>((g >> (8 * k)) & 0xFF);
                    o.code[8 * l + k] = static_cast<int8_t>(((sg >> k) & 1) ? -v : v);
                }
            }
            o.s[0] = o.s[1] = db;
            return;
        }
        case qfmt::iq2_xs: {
            const uint8_t * b  = row + static_cast<size_t>(sbi >> 3) * 74;
            const float     d  = f16_to_f32(ld_u16(b));
            const uint8_t   sc = b[66 + ib];
            for (int32_t l = 0; l < 4; ++l) {
                const uint32_t q16 = ld_u16(b + 2 + 2 * (4 * ib + l));
                const uint64_t g   = fn::experts::iq2xs_grid[q16 & 511];
                const uint32_t sg  = ksigns(q16 >> 9);
                for (int32_t k = 0; k < 8; ++k) {
                    const int32_t v = static_cast<int32_t>((g >> (8 * k)) & 0xFF);
                    o.code[8 * l + k] = static_cast<int8_t>(((sg >> k) & 1) ? -v : v);
                }
            }
            o.s[0] = d * (0.5f + static_cast<float>(sc & 0xF)) * 0.25f;
            o.s[1] = d * (0.5f + static_cast<float>(sc >> 4)) * 0.25f;
            return;
        }
        case qfmt::iq2_s: {
            const uint8_t * b  = row + static_cast<size_t>(sbi >> 3) * 82;
            const float     d  = f16_to_f32(ld_u16(b));
            const uint8_t   qh = b[66 + ib];
            const uint8_t   sc = b[74 + ib];
            for (int32_t l = 0; l < 4; ++l) {
                const uint32_t idx = b[2 + 4 * ib + l] | ((static_cast<uint32_t>(qh) << (8 - 2 * l)) & 0x300u);
                const uint64_t g   = fn::experts::iq2s_grid[idx];
                const uint32_t sg  = b[34 + 4 * ib + l];
                for (int32_t k = 0; k < 8; ++k) {
                    const int32_t v = static_cast<int32_t>((g >> (8 * k)) & 0xFF);
                    o.code[8 * l + k] = static_cast<int8_t>(((sg >> k) & 1) ? -v : v);
                }
            }
            o.s[0] = d * (0.5f + static_cast<float>(sc & 0xF)) * 0.25f;
            o.s[1] = d * (0.5f + static_cast<float>(sc >> 4)) * 0.25f;
            return;
        }
        case qfmt::iq3_xxs: {
            const uint8_t * b   = row + static_cast<size_t>(sbi >> 3) * 98;
            const float     d   = f16_to_f32(ld_u16(b));
            const uint32_t  aux = ld_u32(b + 66 + 4 * ib);
            const float     db  = d * (0.5f + static_cast<float>(aux >> 28)) * 0.5f;
            for (int32_t l = 0; l < 4; ++l) {
                const uint32_t sg = ksigns((aux >> (7 * l)) & 127);
                const uint32_t g1 = fn::experts::iq3xxs_grid[b[2 + 8 * ib + 2 * l]];
                const uint32_t g2 = fn::experts::iq3xxs_grid[b[2 + 8 * ib + 2 * l + 1]];
                for (int32_t k = 0; k < 4; ++k) {
                    const int32_t v1 = static_cast<int32_t>((g1 >> (8 * k)) & 0xFF);
                    const int32_t v2 = static_cast<int32_t>((g2 >> (8 * k)) & 0xFF);
                    o.code[8 * l + k]     = static_cast<int8_t>(((sg >> k) & 1) ? -v1 : v1);
                    o.code[8 * l + 4 + k] = static_cast<int8_t>(((sg >> (k + 4)) & 1) ? -v2 : v2);
                }
            }
            o.s[0] = o.s[1] = db;
            return;
        }
        case qfmt::iq3_s: {
            const uint8_t * b   = row + static_cast<size_t>(sbi >> 3) * 110;
            const float     d   = f16_to_f32(ld_u16(b));
            const uint32_t  qhb = b[66 + ib];
            const int32_t   nib = (b[106 + (ib >> 1)] >> (4 * (ib & 1))) & 0xF;
            for (int32_t l = 0; l < 4; ++l) {
                const uint32_t g1 = fn::experts::iq3s_grid[b[2 + 8 * ib + 2 * l] | ((qhb << (8 - 2 * l)) & 256u)];
                const uint32_t g2 = fn::experts::iq3s_grid[b[2 + 8 * ib + 2 * l + 1] | ((qhb << (7 - 2 * l)) & 256u)];
                const uint32_t sg = b[74 + 4 * ib + l];
                for (int32_t k = 0; k < 4; ++k) {
                    const int32_t v1 = static_cast<int32_t>((g1 >> (8 * k)) & 0xFF);
                    const int32_t v2 = static_cast<int32_t>((g2 >> (8 * k)) & 0xFF);
                    o.code[8 * l + k]     = static_cast<int8_t>(((sg >> k) & 1) ? -v1 : v1);
                    o.code[8 * l + 4 + k] = static_cast<int8_t>(((sg >> (k + 4)) & 1) ? -v2 : v2);
                }
            }
            o.s[0] = o.s[1] = d * static_cast<float>(1 + 2 * nib);
            return;
        }
        default:
            for (int32_t j = 0; j < 32; ++j) o.code[j] = 0;
            o.s[0] = o.s[1] = 0.0f;
            return;
    }
}

inline void dequant_row_generic(const uint8_t * row, qfmt f, int32_t n, float * out) {
    for (int32_t sbi = 0; sbi < n / 32; ++sbi) {
        sub32 w;
        decode_sub32(row, f, sbi, w);
        for (int32_t j = 0; j < 32; ++j) {
            const float s = w.s[j >> 4];
            const float q = static_cast<float>(w.code[j]);
            out[32 * sbi + j] = w.has_min ? std::fma(s, q, w.o[j >> 4]) : s * q;
        }
    }
}

// Dequantize one full row of n elements (n a multiple of the format's block size) into out[0..n-1].
inline void dequant_row(const uint8_t * row, qfmt f, int32_t n, float * out) {
    switch (f) {
        case qfmt::f32:
            std::memcpy(out, row, static_cast<size_t>(n) * sizeof(float));
            return;
        case qfmt::bf16:
            for (int32_t i = 0; i < n; ++i) {
                const uint32_t bits = static_cast<uint32_t>(ld_u16(row + 2 * i)) << 16;
                std::memcpy(out + i, &bits, sizeof(float));
            }
            return;
        case qfmt::f16:
            for (int32_t i = 0; i < n; ++i) out[i] = f16_to_f32(ld_u16(row + 2 * i));
            return;
        case qfmt::q5_0:
        case qfmt::q4_1:
        case qfmt::q5_1:
        case qfmt::q2_0:
        case qfmt::q2_k:
        case qfmt::q3_k:
        case qfmt::iq2_xxs:
        case qfmt::iq2_xs:
        case qfmt::iq2_s:
        case qfmt::iq3_xxs:
        case qfmt::iq3_s:
            dequant_row_generic(row, f, n, out);
            return;
        case qfmt::q8_0:
            for (int32_t ib = 0; ib < n / 32; ++ib) {
                const uint8_t * b = row + ib * 34;
                const float     d = f16_to_f32(ld_u16(b));
                const int8_t *  q = reinterpret_cast<const int8_t *>(b + 2);
                for (int32_t i = 0; i < 32; ++i) out[ib * 32 + i] = d * static_cast<float>(q[i]);
            }
            return;
        case qfmt::q4_0:
            for (int32_t ib = 0; ib < n / 32; ++ib) {
                const uint8_t * b = row + ib * 18;
                const float     d = f16_to_f32(ld_u16(b));
                for (int32_t i = 0; i < 16; ++i) {
                    const uint8_t byte = b[2 + i];
                    out[ib * 32 + i]      = d * static_cast<float>(static_cast<int32_t>(byte & 0xF) - 8);
                    out[ib * 32 + i + 16] = d * static_cast<float>(static_cast<int32_t>(byte >> 4) - 8);
                }
            }
            return;
        case qfmt::iq4_nl:
            for (int32_t ib = 0; ib < n / 32; ++ib) {
                const uint8_t * b = row + ib * 18;
                const float     d = f16_to_f32(ld_u16(b));
                for (int32_t i = 0; i < 16; ++i) {
                    const uint8_t byte = b[2 + i];
                    out[ib * 32 + i]      = d * static_cast<float>(k_iq4_nl[byte & 0xF]);
                    out[ib * 32 + i + 16] = d * static_cast<float>(k_iq4_nl[byte >> 4]);
                }
            }
            return;
        case qfmt::q4_k:
            for (int32_t sb = 0; sb < n / 256; ++sb) {
                const uint8_t * b    = row + sb * 144;
                const float     d    = f16_to_f32(ld_u16(b));
                const float     dmin = f16_to_f32(ld_u16(b + 2));
                const uint8_t * sc   = b + 4;
                const uint8_t * qs   = b + 16;
                float *         y    = out + sb * 256;
                for (int32_t chunk = 0; chunk < 4; ++chunk) {
                    for (int32_t half = 0; half < 2; ++half) {
                        uint8_t s, m;
                        scale_min_k4(2 * chunk + half, sc, s, m);
                        const float ds = d * static_cast<float>(s);
                        const float dm = dmin * static_cast<float>(m);
                        for (int32_t l = 0; l < 32; ++l) {
                            const uint8_t byte = qs[32 * chunk + l];
                            const int32_t q    = half == 0 ? (byte & 0xF) : (byte >> 4);
                            y[64 * chunk + 32 * half + l] = std::fma(ds, static_cast<float>(q), -dm);
                        }
                    }
                }
            }
            return;
        case qfmt::q5_k:
            for (int32_t sb = 0; sb < n / 256; ++sb) {
                const uint8_t * b    = row + sb * 176;
                const float     d    = f16_to_f32(ld_u16(b));
                const float     dmin = f16_to_f32(ld_u16(b + 2));
                const uint8_t * sc   = b + 4;
                const uint8_t * qh   = b + 16;
                const uint8_t * qs   = b + 48;
                float *         y    = out + sb * 256;
                for (int32_t chunk = 0; chunk < 4; ++chunk) {
                    for (int32_t half = 0; half < 2; ++half) {
                        const int32_t is = 2 * chunk + half;
                        uint8_t s, m;
                        scale_min_k4(is, sc, s, m);
                        const float ds = d * static_cast<float>(s);
                        const float dm = dmin * static_cast<float>(m);
                        for (int32_t l = 0; l < 32; ++l) {
                            const uint8_t byte = qs[32 * chunk + l];
                            const int32_t ql   = half == 0 ? (byte & 0xF) : (byte >> 4);
                            const int32_t q    = ql | (((qh[l] >> is) & 1) << 4);
                            y[64 * chunk + 32 * half + l] = std::fma(ds, static_cast<float>(q), -dm);
                        }
                    }
                }
            }
            return;
        case qfmt::q6_k:
            for (int32_t sb = 0; sb < n / 256; ++sb) {
                const uint8_t * b  = row + sb * 210;
                const uint8_t * ql = b;
                const uint8_t * qh = b + 128;
                const int8_t *  sc = reinterpret_cast<const int8_t *>(b + 192);
                const float     d  = f16_to_f32(ld_u16(b + 208));
                float *         y  = out + sb * 256;
                for (int32_t nh = 0; nh < 2; ++nh) {
                    const uint8_t * qln = ql + 64 * nh;
                    const uint8_t * qhn = qh + 32 * nh;
                    for (int32_t q_idx = 0; q_idx < 4; ++q_idx) {
                        for (int32_t l = 0; l < 32; ++l) {
                            const int32_t is   = 8 * nh + 2 * q_idx + (l >> 4);
                            const uint8_t lo_b = qln[l + ((q_idx & 1) ? 32 : 0)];
                            const int32_t lo4  = (q_idx < 2) ? (lo_b & 0xF) : (lo_b >> 4);
                            const int32_t hi2  = (qhn[l] >> (2 * q_idx)) & 3;
                            const int32_t q    = (lo4 | (hi2 << 4)) - 32;
                            y[128 * nh + 32 * q_idx + l] = d * static_cast<float>(sc[is]) * static_cast<float>(q);
                        }
                    }
                }
            }
            return;
        case qfmt::iq4_xs:
            for (int32_t sb = 0; sb < n / 256; ++sb) {
                const uint8_t * b  = row + sb * 136;
                const float     d  = f16_to_f32(ld_u16(b));
                const uint16_t  sh = ld_u16(b + 2);
                const uint8_t * sl = b + 4;
                const uint8_t * qs = b + 8;
                float *         y  = out + sb * 256;
                for (int32_t ib = 0; ib < 8; ++ib) {
                    const int32_t ls = ((sl[ib >> 1] >> (4 * (ib & 1))) & 0xF) | (((sh >> (2 * ib)) & 3) << 4);
                    const float   dl = d * static_cast<float>(ls - 32);
                    for (int32_t j = 0; j < 16; ++j) {
                        const uint8_t byte = qs[16 * ib + j];
                        y[32 * ib + j]      = dl * static_cast<float>(k_iq4_nl[byte & 0xF]);
                        y[32 * ib + j + 16] = dl * static_cast<float>(k_iq4_nl[byte >> 4]);
                    }
                }
            }
            return;
        default:
            std::memset(out, 0, static_cast<size_t>(n) * sizeof(float));
            return;
    }
}

// Gather + dequantize rows tokens[0..n-1] into out[n, cols] (an out-of-range ID yields a zero row, never a host
// out-of-bounds read).
inline void gather_rows(const host_embd_table & t, const int32_t * tokens, int32_t n, float * out) {
    for (int32_t r = 0; r < n; ++r) {
        float *       dst = out + static_cast<size_t>(r) * t.cols;
        const int32_t tok = tokens[r];
        if (tok < 0 || tok >= t.rows) {
            std::memset(dst, 0, static_cast<size_t>(t.cols) * sizeof(float));
            continue;
        }
        dequant_row(t.data.data() + static_cast<size_t>(tok) * static_cast<size_t>(t.row_bytes), t.fmt, t.cols, dst);
    }
}

} // namespace fn::qwen35::host
