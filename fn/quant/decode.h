#pragma once

// FNFL's CPU decoders of the deployed weight formats (formats.h), written from the GGUF format's definition (ggml at
// 66e11c3; decode.cpp names each decoder's source). The reference every FNFL test and mock decodes weights with.
// Plain F32 arithmetic in the definition's order, so the output is bitwise the definition's on any IEEE host without
// contracted multiply-adds. No GPU code.

#include "fn/quant/formats.h"

#include <cstdint>

namespace fn::quant {

// one block (info(f).block_bytes bytes, no alignment required) to info(f).block_values F32 values
void decode_block(wfmt f, const uint8_t * block, float * out);

// n values (a positive multiple of the block's values) from consecutive blocks; false otherwise
bool decode_row(wfmt f, const void * src, float * dst, int64_t n);

// nb Q4_K super-blocks (144 bytes) as nb Q5_K ones (176 bytes), exactly: Q5_K is Q4_K's super-block (FP16 d and
// dmin, the 12 bytes of packed 6-bit scales and mins, the 128 bytes of low nibbles in the same order) with 32 bytes of
// fifth bits after the scales, all zero here since every Q4_K code is below 16; both decode to the same values. The
// loader's src_conv::q4_k_q5_k (the routed down on resident TP)
void widen_q4_k_q5_k(const uint8_t * src, int64_t nb, uint8_t * dst);

// GSQ-RCO: IQ1_S (50 bytes: FP16 d, 32 index bytes, 8 u16 of index-high, scale and delta sign) and IQ1_M (56 bytes: 32
// index bytes, 16 bytes of index-high and delta signs, 8 bytes of 3-bit scales with the FP16 d in their top nibbles),
// 256 values a block. Not deployed formats (no wfmt, no kernel): the loader's load-time conversions to Q8_0 decode
// them (fn/loader resolve_format)
constexpr int32_t iq1_block_values = 256, iq1_s_block_bytes = 50, iq1_m_block_bytes = 56;
void decode_iq1_s_block(const uint8_t * block, float * out);
void decode_iq1_m_block(const uint8_t * block, float * out);

} // namespace fn::quant
