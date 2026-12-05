#pragma once

// Exact CPU row dequantizer for the host-RAM token_embd (--fnfl-host-embd / CHINOOK_HOST_EMBD=1).
//
// Every element is computed with the SAME float operations, in the same order, as decode_elem() in
// qwen35_kernels.cu (the GPU embed_lookup path), so a host-dequantized row is bit-identical to the GPU one:
//   F32/BF16       exact bit moves
//   Q8_0/Q4_0/IQ4_NL/IQ4_XS/Q6_K   products only (left to right), no adds -> nothing for a compiler to contract
//   Q4_K/Q5_K      fma(d * sc, q, -(dmin * m)): an explicit fused multiply-add on both sides (fmaf on the GPU,
//                  std::fma here), so -ffp-contract / --fmad / -mfma cannot change the rounding on either side
// FP16 scales are widened with an exact software conversion (subnormals included), matching __half2float.

#include "fn/qwen35/qwen35_types.h"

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
