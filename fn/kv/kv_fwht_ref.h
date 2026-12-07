#pragma once

// CPU reference for the KV substrate (fn/kv/): the normalized FWHT in FP64, the FWHT-Q4 / FWHT-Q3 row format
// (bit-exact with fn/kv/kv_fwht_q4.cuh, FP32 arithmetic and a software FP16 round-to-nearest-even), RoPE with YaRN /
// Dynamic NTK / DCA scaling in FP64, and single-query softmax attention in FP64. Host only, no GPU headers.

#include "fn/kv/rope_scaling.cuh"

#include <cstdint>
#include <vector>

namespace fn::kv::ref {

// in-place normalized Walsh-Hadamard transform, n a power of two (its own inverse)
void fwht(double * x, int32_t n);
void fwht(float * x, int32_t n); // FP64 internally, rounded back to F32

uint16_t f32_to_f16(float f); // round to nearest even (subnormals, inf and nan handled)
float    f16_to_f32(uint16_t h);

// row bytes of d values, format fmt (fn::kv::kv_format), group g
int32_t row_bytes(int32_t fmt, int32_t d, int32_t g);

// quantize d values (no rotation here; the caller rotates for the FWHT formats) / dequantize one row
void quant_row(int32_t fmt, const float * x, int32_t d, int32_t g, uint8_t * row);
void dequant_row(int32_t fmt, const uint8_t * row, int32_t d, int32_t g, float * out);

// FP64 RoPE (NeoX pairs over the first n_rot of d dims) at position pos with scaling cfg c; out may alias in.
// dca_pos >= 0 replaces pos for the angle (the caller maps it with dca_k_pos / dca_q_pos).
double rope_theta(const rope_cfg & c, double freq_base, int32_t pair, int32_t n_rot, int32_t pos);
double rope_mscale(const rope_cfg & c);
void   rope_apply(const rope_cfg & c, double freq_base, int32_t n_rot, int32_t pos, int32_t angle_pos,
                  const double * in, double * out, int32_t d);

// DCA mapping in plain integer arithmetic (independent of the device header's helpers)
int32_t dca_rel(int32_t chunk, int32_t local, int32_t q, int32_t k);

// out[d] = softmax(q . K^T / sqrt(d)) V over keys [0, n) (rows of d floats), all arithmetic in FP64.
// top1 (optional): the key with the largest score.
void attend(const double * q, const float * k, const float * v, int64_t n, int32_t d, double * out,
            int64_t * top1 = nullptr);

} // namespace fn::kv::ref
