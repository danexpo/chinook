// VISH: put the projector's weights into the width the host encoder's graphs multiply. No BLAS and no ggml
// here: the f32 path is the same widening M1's port did, so a parity failure says something about the graphs
// rather than about this file.
//
// Cost, measured for f32: 1,707 MiB of pinned host memory, about 0.9 s to widen once at load. f16 keeps the six
// big operands (qkv, o, up, down, mm0, mm2) at the half-width the file already stores them in -- converted from
// BF16 to F16, which is exact for values in F16's normal range and F16 carries more mantissa than BF16 does --
// for about 853 MiB. ggml dots F16 against the F32 activations itself (ggml_vec_dot_f16_f32 and its type-traits
// entry), so the graphs differ only in the type they are told. Bias, LayerNorm gain, the patch kernel and the
// position table stay F32 either way: they are small and they are read directly.
//
// The BF16 -> F16 conversion is hand-rolled (round-to-nearest-even, subnormals and overflow included) so the
// fork does not depend on an x86 intrinsic on boxes that may not have one. It is measured, not assumed: every
// element of the six converted operands is round-tripped, and the load reports the worst single movement, how
// many weights moved at all, how many sit below F16's smallest normal, and the error's share of the weight set's
// energy. Only that last one can fail the load -- a per-element bar would reject f16 for the subnormal tail,
// which is a handful of weights whose absolute contribution is negligible next to the GEMMs they sit in.
// ggml dots the F16 weights against the F32 activations itself, so the graphs only differ in the type they
// are told; whether the half-width operands are good enough is settled by encoder parity, not by this file.
#include "fn/vision/host_encode.h"

#include "fn/vision/profile.h"
#include "fn/vision/weights.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <utility>
#include <vector>

namespace fn {
namespace vision {
namespace host {
namespace {

// Round-to-nearest-even F32 -> F16, no intrinsics: steamer has F16C and a community box may not.
uint16_t f32_to_f16(float f) {
    uint32_t u;
    std::memcpy(&u, &f, sizeof(u));
    const uint32_t sign = (u >> 16) & 0x8000u;
    const uint32_t mag  = u & 0x7fffffffu;
    const uint32_t exp32 = (mag >> 23) & 0xffu;
    const int32_t  e     = int32_t(exp32) - 127 + 15;               // F32 bias 127 -> F16 bias 15
    uint32_t       m     = mag & 0x7fffffu;                         // 23 mantissa bits

    if (e >= 31) {                                                  // overflow, or already inf/NaN
        return uint16_t(sign | 0x7c00u | (exp32 == 0xffu && m != 0 ? 0x200u : 0u));
    }
    if (e <= 0) {                                                   // F16 subnormal
        if (e < -10) {
            return uint16_t(sign);                                  // underflow to a signed zero
        }
        m |= 0x800000u;                                             // the implicit leading one
        const uint32_t shift = uint32_t(14 - e);
        uint32_t       half  = m >> shift;
        const uint32_t rem   = m & ((1u << shift) - 1u);
        const uint32_t halfway = 1u << (shift - 1u);
        if (rem > halfway || (rem == halfway && (half & 1u))) {
            ++half;
        }
        return uint16_t(sign | half);
    }
    uint32_t half = (uint32_t(e) << 10) | (m >> 13);
    const uint32_t rem     = m & 0x1fffu;                           // the 13 bits we drop
    if (rem > 0x1000u || (rem == 0x1000u && (half & 1u))) {
        ++half;                                                     // ties to even
    }
    return uint16_t(sign | half);
}

// Back the other way, for the self-check below.
float f16_to_f32(uint16_t h) {
    const uint32_t sign = uint32_t(h & 0x8000u) << 16;
    const uint32_t e    = (h >> 10) & 0x1fu;
    const uint32_t m    = h & 0x3ffu;
    uint32_t       u;
    if (e == 0) {
        if (m == 0) {
            u = sign;
        } else {                                                    // subnormal: normalise it
            int32_t sh = 0;
            uint32_t mm = m;
            while ((mm & 0x400u) == 0) {
                mm <<= 1;
                ++sh;
            }
            u = sign | (uint32_t(127 - 14 - sh) << 23) | ((mm & 0x3ffu) << 13);
        }
    } else if (e == 0x1f) {
        u = sign | 0x7f800000u | (m << 13);
    } else {
        u = sign | ((e + 127 - 15) << 23) | (m << 13);
    }
    float f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

}  // namespace

bool convert_weights(const host_weights & w, enc_weights & f, std::string & err, bool f16) {
    f.blk.clear();
    f.blk.reserve(w.blk.size());
    f.f16 = f16;

    // What the width change costs, measured over every element we touch: worst single movement, how many moved
    // at all, how many are in F16's subnormal range, and the error's share of the weight set's energy.
    struct {
        double worst = 0.0, es2 = 0.0, ws2 = 0.0;
        size_t over = 0, tiny = 0, n = 0;
    } conv;

    auto widen = [&](const std::vector<uint16_t> & h, std::vector<uint8_t> & out) {
        if (!f16) {
            out.resize(h.size() * 4);
            float * d = reinterpret_cast<float *>(out.data());
            for (size_t i = 0; i < h.size(); ++i) {
                d[i] = bf16_f32(h[i]);
            }
            return;
        }
        out.resize(h.size() * 2);
        uint16_t * d = reinterpret_cast<uint16_t *>(out.data());
        for (size_t i = 0; i < h.size(); ++i) {
            const float    src = bf16_f32(h[i]);
            d[i]                 = f32_to_f16(src);
            const float    got   = f16_to_f32(d[i]);
            const double   dlt   = double(got) - double(src);
            conv.es2 += dlt * dlt;
            conv.ws2 += double(src) * double(src);
            const double scale = std::fabs(src) < 1e-30 ? 1e-30 : std::fabs(src);
            const double rel   = std::fabs(dlt) / scale;
            if (rel > conv.worst) {
                conv.worst = rel;
            }
            if (rel > 1e-3) {
                ++conv.over;
            }
            if (std::fabs(src) < 6.1e-5) {  // F16's smallest normal: below it the spacing is fixed, not relative
                ++conv.tiny;
            }
        }
        conv.n += h.size();
    };

    for (const block_host & b : w.blk) {
        enc_block d;
        d.ln1_w  = b.ln1_w;
        d.ln1_b  = b.ln1_b;
        d.qkv_b  = b.qkv_b;
        d.o_b    = b.o_b;
        d.ln2_w  = b.ln2_w;
        d.ln2_b  = b.ln2_b;
        d.up_b   = b.up_b;
        d.down_b = b.down_b;
        widen(b.qkv, d.qkv);
        widen(b.o, d.o);
        widen(b.up, d.up);
        widen(b.down, d.down);
        f.blk.push_back(std::move(d));
    }
    f.patch   = w.patch;   // already F32 [1152][768]
    f.patch_b = w.patch_b;
    f.pos     = w.pos;
    f.post_w  = w.post_w;
    f.post_b  = w.post_b;
    f.mm0_b   = w.mm0_b;
    f.mm2_b   = w.mm2_b;
    widen(w.mm0, f.mm0);
    widen(w.mm2, f.mm2);

    const size_t mult = f16 ? 2u : 4u;  // bytes per element of the half- or full-width operands
    if (f.blk.size() != size_t(vision_profiles[w.profile].n_block) ||
        f.mm0.size() != size_t(merged) * merged * mult || f.mm2.size() != size_t(out_width) * merged * mult) {
        err = "host weights: block or merger size does not match the profile";
        return false;
    }
    f.conv_worst  = conv.worst;
    f.conv_over   = conv.over;
    f.conv_tiny   = conv.tiny;
    f.conv_n      = conv.n;
    f.conv_rel_l2 = conv.ws2 > 0.0 ? std::sqrt(conv.es2 / conv.ws2) : 0.0;
    // The aggregate is the gate, and it catches a converter that is wrong outright (a bit-slip lands orders of
    // magnitude above this bar) without rejecting f16 for the subnormal tail every F16 weight set has.
    if (f16 && !(f.conv_rel_l2 <= 2e-3)) {
        err = "host weights: the BF16 -> F16 conversion moves the weight set by more than 2e-3 relative L2";
        return false;
    }
    return true;
}

}  // namespace host
}  // namespace fn::vision
}  // namespace fn
