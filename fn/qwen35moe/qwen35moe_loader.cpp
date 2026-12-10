// Multi-shard GGUF loader for the Qwen3.5 / Qwen3.6 MoE-hybrid engine (TP=1 and TP=2). The weights of each card are
// planned into one contiguous slab, then streamed up tensor by tensor through two pinned staging buffers (host RAM
// holds at most one tensor slice at a time, whatever the model size).

#include "fn/qwen35moe/qwen35moe_types.h"
#include "fn/borrowed/gguf_tensors.h"
#include "fn/borrowed/lora_merge.h"
#include "fn/kernels/experts/grids.h"

#include <cuda_runtime.h>
#include <cublas_v2.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <fcntl.h>
#include <fstream>
#include <functional>
#include <memory>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <unordered_map>

namespace fn::qwen35moe {
namespace {

using ranges_t = std::vector<std::pair<int32_t, int32_t>>;

bool cuda_ok(cudaError_t e, const char * what, std::string & err) {
    if (e == cudaSuccess) return true;
    err = std::string("qwen35moe: ") + what + ": " + cudaGetErrorString(e);
    return false;
}

struct mapped_shard {
    int             fd   = -1;
    const uint8_t * base = nullptr;
    size_t          size = 0;

    mapped_shard() = default;
    mapped_shard(const mapped_shard &) = delete;
    mapped_shard & operator=(const mapped_shard &) = delete;
    ~mapped_shard() {
        if (base != nullptr && base != MAP_FAILED) munmap(const_cast<uint8_t *>(base), size);
        if (fd >= 0) close(fd);
    }
};

struct tensor_loc {
    const uint8_t *  data = nullptr; // mapped tensor bytes
    fnfl_gguf_tensor info;
    qfmt             fmt  = qfmt::unknown;
    mutable bool     used = false;
};

constexpr size_t align256(size_t n) {
    return (n + 255u) & ~size_t(255u);
}

// ---- Host-side scalar conversions (load-time only) ----

float h2f(uint16_t h) {
    const uint32_t s = (h >> 15) & 1u, e = (h >> 10) & 0x1Fu, m = h & 0x3FFu;
    uint32_t f;
    if (e == 0) {
        if (m == 0) {
            f = s << 31;
        } else {
            int32_t  ex = -1;
            uint32_t mm = m;
            do { ++ex; mm <<= 1; } while ((mm & 0x400u) == 0);
            f = (s << 31) | (static_cast<uint32_t>(127 - 15 - ex) << 23) | ((mm & 0x3FFu) << 13);
        }
    } else if (e == 31) {
        f = (s << 31) | 0x7F800000u | (m << 13);
    } else {
        f = (s << 31) | ((e + 112u) << 23) | (m << 13);
    }
    float r;
    std::memcpy(&r, &f, 4);
    return r;
}

uint16_t f2h(float v) {
    uint32_t x;
    std::memcpy(&x, &v, 4);
    const uint32_t s = (x >> 16) & 0x8000u;
    int32_t        e = static_cast<int32_t>((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t       m = x & 0x7FFFFFu;
    if (((x >> 23) & 0xFFu) == 0xFFu) return static_cast<uint16_t>(s | 0x7C00u | (m ? 0x200u : 0u));
    if (e >= 31) return static_cast<uint16_t>(s | 0x7C00u);
    if (e <= 0) {
        if (e < -10) return static_cast<uint16_t>(s);
        m |= 0x800000u;
        const int32_t  sh   = 14 - e;
        uint32_t       hm   = m >> sh;
        const uint32_t rem  = m & ((1u << sh) - 1u);
        const uint32_t half = 1u << (sh - 1);
        if (rem > half || (rem == half && (hm & 1u))) ++hm;
        return static_cast<uint16_t>(s | hm);
    }
    uint32_t       hm  = m >> 13;
    const uint32_t rem = m & 0x1FFFu;
    uint32_t       r   = s | (static_cast<uint32_t>(e) << 10) | hm;
    if (rem > 0x1000u || (rem == 0x1000u && (hm & 1u))) ++r; // carries into the exponent correctly
    return static_cast<uint16_t>(r);
}

float bf2f(uint16_t b) {
    const uint32_t f = static_cast<uint32_t>(b) << 16;
    float r;
    std::memcpy(&r, &f, 4);
    return r;
}

// n float-format values starting at element c0 of a row -> F32
void row_floats(const uint8_t * row, qfmt f, int64_t c0, int64_t n, float * out) {
    for (int64_t i = 0; i < n; ++i) {
        const int64_t c = c0 + i;
        if (f == qfmt::f32) {
            std::memcpy(&out[i], row + c * 4, 4);
        } else {
            uint16_t h;
            std::memcpy(&h, row + c * 2, 2);
            out[i] = f == qfmt::f16 ? h2f(h) : bf2f(h);
        }
    }
}

// F32 [n] (n a multiple of 32) -> Q8_0 blocks (round to nearest, as ggml's quantize_row_q8_0_ref)
void quantize_q8_0(const float * x, int64_t n, uint8_t * dst) {
    for (int64_t b = 0; b < n / 32; ++b) {
        const float * v    = x + b * 32;
        float         amax = 0.0f;
        for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(v[i]));
        const float    d  = amax / 127.0f;
        const float    id = d != 0.0f ? 1.0f / d : 0.0f;
        const uint16_t dh = f2h(d);
        uint8_t *      o  = dst + b * 34;
        std::memcpy(o, &dh, 2);
        for (int i = 0; i < 32; ++i) {
            o[2 + i] = static_cast<uint8_t>(static_cast<int8_t>(std::lrintf(v[i] * id)));
        }
    }
}

// ---- Slab plan: every copy is an offset in the card's slab + a producer of its bytes ----

struct copy_op {
    size_t                                dst   = 0;
    size_t                                bytes = 0;
    const uint8_t *                       src   = nullptr; // contiguous source (mmap), or
    std::function<void(uint8_t * out)>    fill;            // a producer of the bytes (sliced / converted tensors)
};

struct slab_builder {
    size_t               cursor = 0;
    std::vector<copy_op> ops;

    size_t add_raw(const uint8_t * src, size_t bytes) {
        const size_t off = align256(cursor);
        cursor = off + bytes;
        ops.push_back({off, bytes, src, nullptr});
        return off;
    }
    size_t add_fill(size_t bytes, std::function<void(uint8_t *)> fill) {
        const size_t off = align256(cursor);
        cursor = off + bytes;
        ops.push_back({off, bytes, nullptr, std::move(fill)});
        return off;
    }
};

// rows of a tensor (2D, or 3D flattened: ne[1] * ne[2] rows of ne[0])
int64_t t_rows(const tensor_loc & tl) {
    return tl.info.ne[1] * std::max<int64_t>(1, tl.info.ne[2]);
}

// whole tensor, or any row ranges of its flattened rows, keeping the format
qmat plan_rows(slab_builder & sb, const tensor_loc & tl, const ranges_t & rr, size_t & off) {
    tl.used = true;
    const int32_t cols = static_cast<int32_t>(tl.info.ne[0]);
    const int64_t rb   = qfmt_row_bytes(tl.fmt, cols);
    int64_t       n    = 0;
    for (auto [r0, rn] : rr) n += rn;
    if (rr.size() == 1) {
        off = sb.add_raw(tl.data + static_cast<size_t>(rr[0].first) * rb, static_cast<size_t>(n * rb));
    } else {
        const uint8_t * src = tl.data;
        off = sb.add_fill(static_cast<size_t>(n * rb), [src, rr, rb](uint8_t * out) {
            size_t d = 0;
            for (auto [r0, rn] : rr) {
                std::memcpy(out + d, src + static_cast<size_t>(r0) * rb, static_cast<size_t>(rn) * rb);
                d += static_cast<size_t>(rn) * rb;
            }
        });
    }
    return {nullptr, tl.fmt, static_cast<int32_t>(n), cols, static_cast<int32_t>(rb), nullptr};
}

// every flattened row, keeping the column ranges (row-parallel splits); rows: the flattened row count
qmat plan_cols(slab_builder & sb, const tensor_loc & tl, const ranges_t & cr, size_t & off) {
    tl.used = true;
    const int32_t total_cols = static_cast<int32_t>(tl.info.ne[0]);
    const int64_t rows       = t_rows(tl);
    const int64_t src_rb     = qfmt_row_bytes(tl.fmt, total_cols);
    int32_t       dst_cols   = 0;
    for (auto [c0, cn] : cr) dst_cols += cn;
    const int64_t dst_rb = qfmt_row_bytes(tl.fmt, dst_cols);
    if (cr.size() == 1 && cr[0].first == 0 && cr[0].second == total_cols) {
        off = sb.add_raw(tl.data, static_cast<size_t>(rows * src_rb));
    } else {
        const uint8_t * src = tl.data;
        const qfmt      f   = tl.fmt;
        off = sb.add_fill(static_cast<size_t>(rows * dst_rb), [src, cr, f, rows, src_rb, dst_rb](uint8_t * out) {
            for (int64_t r = 0; r < rows; ++r) {
                const uint8_t * s = src + r * src_rb;
                uint8_t *       d = out + r * dst_rb;
                size_t          o = 0;
                for (auto [c0, cn] : cr) {
                    const size_t so = static_cast<size_t>(qfmt_row_bytes(f, c0));
                    const size_t sl = static_cast<size_t>(qfmt_row_bytes(f, cn));
                    std::memcpy(d + o, s + so, sl);
                    o += sl;
                }
            }
        });
    }
    return {nullptr, tl.fmt, static_cast<int32_t>(rows), dst_cols, static_cast<int32_t>(dst_rb), nullptr};
}

// float-format rows / column ranges converted to Q8_0 (routed experts stored as F32 / F16 / BF16)
qmat plan_q8_0(slab_builder & sb, const tensor_loc & tl, const ranges_t & rr, const ranges_t & cr, size_t & off) {
    tl.used = true;
    const int32_t total_cols = static_cast<int32_t>(tl.info.ne[0]);
    const int64_t src_rb     = qfmt_row_bytes(tl.fmt, total_cols);
    int64_t       n          = 0;
    for (auto [r0, rn] : rr) n += rn;
    int32_t dst_cols = 0;
    for (auto [c0, cn] : cr) dst_cols += cn;
    const int64_t dst_rb = qfmt_row_bytes(qfmt::q8_0, dst_cols);
    const uint8_t * src = tl.data;
    const qfmt      f   = tl.fmt;
    off = sb.add_fill(static_cast<size_t>(n * dst_rb), [src, rr, cr, f, src_rb, dst_rb, dst_cols](uint8_t * out) {
        std::vector<float> tmp(static_cast<size_t>(dst_cols));
        int64_t            o = 0;
        for (auto [r0, rn] : rr) {
            for (int64_t r = r0; r < r0 + rn; ++r, ++o) {
                int64_t c = 0;
                for (auto [c0, cn] : cr) {
                    row_floats(src + r * src_rb, f, c0, cn, tmp.data() + c);
                    c += cn;
                }
                quantize_q8_0(tmp.data(), dst_cols, out + o * dst_rb);
            }
        }
    });
    return {nullptr, qfmt::q8_0, static_cast<int32_t>(n), dst_cols, static_cast<int32_t>(dst_rb), nullptr};
}

// 1D float-format tensor ranges -> F32
size_t plan_f32_ranges(slab_builder & sb, const tensor_loc & tl, const ranges_t & rr) {
    tl.used = true;
    int32_t total = 0;
    for (auto [i0, n] : rr) total += n;
    const uint8_t * src = tl.data;
    const qfmt      f   = tl.fmt;
    return sb.add_fill(static_cast<size_t>(total) * 4, [src, f, rr](uint8_t * out) {
        size_t d = 0;
        for (auto [i0, n] : rr) {
            row_floats(src, f, i0, n, reinterpret_cast<float *>(out + d));
            d += static_cast<size_t>(n) * 4;
        }
    });
}

size_t plan_f32(slab_builder & sb, const tensor_loc & tl, int32_t n) {
    tl.used = true;
    if (tl.fmt == qfmt::f32) return sb.add_raw(tl.data, static_cast<size_t>(n) * 4);
    return plan_f32_ranges(sb, tl, {{0, n}});
}

// ssm_conv1d [d_conv, conv_ch] -> the channel ranges, F32 [ch][d_conv]
size_t plan_conv1d(slab_builder & sb, const tensor_loc & tl, int32_t d_conv, const ranges_t & cr) {
    tl.used = true;
    int32_t total = 0;
    for (auto [c0, cn] : cr) total += cn;
    const uint8_t * src = tl.data;
    const qfmt      f   = tl.fmt;
    return sb.add_fill(static_cast<size_t>(total) * d_conv * 4, [src, f, cr, d_conv](uint8_t * out) {
        float * o = reinterpret_cast<float *>(out);
        for (auto [c0, cn] : cr) {
            row_floats(src, f, static_cast<int64_t>(c0) * d_conv, static_cast<int64_t>(cn) * d_conv, o);
            o += static_cast<size_t>(cn) * d_conv;
        }
    });
}

// the router F32 [n_expert (+1), D]: ffn_gate_inp rows, then the shared expert's gate row (ffn_gate_inp_shexp)
qmat plan_router(slab_builder & sb, const tensor_loc & gi, const tensor_loc * gs, int32_t n_exp, int32_t D,
                 size_t & off) {
    gi.used = true;
    if (gs != nullptr) gs->used = true;
    const int32_t rows = n_exp + (gs != nullptr ? 1 : 0);
    const uint8_t * gsrc = gi.data;
    const qfmt      gf   = gi.fmt;
    const uint8_t * ssrc = gs != nullptr ? gs->data : nullptr;
    const qfmt      sf   = gs != nullptr ? gs->fmt : qfmt::f32;
    off = sb.add_fill(static_cast<size_t>(rows) * D * 4, [=](uint8_t * out) {
        float *       o  = reinterpret_cast<float *>(out);
        const int64_t rb = qfmt_row_bytes(gf, D);
        for (int32_t e = 0; e < n_exp; ++e) row_floats(gsrc + e * rb, gf, 0, D, o + static_cast<size_t>(e) * D);
        if (ssrc != nullptr) row_floats(ssrc, sf, 0, D, o + static_cast<size_t>(n_exp) * D);
    });
    return {nullptr, qfmt::f32, rows, D, D * 4, nullptr};
}

// V-head stripes of card c (modulo-grouped over ssm_n_group: local head l reads group l % g_card)
ranges_t gdn_v_head_ranges(const hparams & hp, int32_t c, int32_t n_cards, int32_t scale) {
    if (n_cards == 1) return {{0, hp.ssm_dt_rank * scale}};
    const int32_t g_card = hp.ssm_n_group / n_cards;
    const int32_t mult   = hp.ssm_dt_rank / hp.ssm_n_group;
    ranges_t      out;
    for (int32_t m = 0; m < mult; ++m) {
        const int32_t h0 = m * hp.ssm_n_group + c * g_card;
        out.push_back({h0 * scale, g_card * scale});
    }
    return out;
}

// QKV channel ranges of card c: [Q_card | K_card | V_card]
ranges_t gdn_qkv_ranges(const hparams & hp, int32_t c, int32_t n_cards) {
    const int32_t kd = hp.ssm_n_group * hp.ssm_d_state;
    if (n_cards == 1) return {{0, 2 * kd + hp.ssm_d_inner}};
    const int32_t kd_card = kd / n_cards;
    ranges_t      out;
    out.push_back({c * kd_card, kd_card});
    out.push_back({kd + c * kd_card, kd_card});
    for (auto [v0, vn] : gdn_v_head_ranges(hp, c, n_cards, hp.ssm_d_state)) out.push_back({2 * kd + v0, vn});
    return out;
}

// the expert-sliced rows of a [cols, rows_per_expert, n_expert] tensor: rows [r0, r0 + rn) of every expert
ranges_t expert_row_ranges(int32_t n_exp, int32_t rows_per_expert, int32_t r0, int32_t rn) {
    ranges_t out;
    out.reserve(static_cast<size_t>(n_exp));
    for (int32_t e = 0; e < n_exp; ++e) out.push_back({e * rows_per_expert + r0, rn});
    return out;
}

// adjacent ranges joined (one contiguous copy when a card holds every row, e.g. TP=1)
ranges_t merge_ranges(const ranges_t & in) {
    ranges_t out;
    for (auto [r0, rn] : in) {
        if (!out.empty() && out.back().first + out.back().second == r0) {
            out.back().second += rn;
        } else {
            out.push_back({r0, rn});
        }
    }
    return out;
}

struct layer_offs {
    size_t attn_norm = 0, post_attn_norm = 0;
    size_t attn_q = 0, attn_k = 0, attn_v = 0, attn_out = 0, attn_q_norm = 0, attn_k_norm = 0;
    size_t attn_qkv = 0, attn_gate = 0, ssm_alpha = 0, ssm_beta = 0;
    size_t ssm_a = 0, ssm_dt = 0, ssm_conv1d = 0, ssm_norm = 0, ssm_out = 0;
    size_t router = 0, exp_gate = 0, exp_up = 0, exp_down = 0;
    size_t sh_gate = 0, sh_up = 0, sh_down = 0;
};

struct mtp_offs {
    size_t enorm = 0, hnorm = 0, eh_proj = 0, shared_head_norm = 0;
    layer_offs block;
};

// Streams the planned ops into the slab through two pinned staging buffers (copy of buffer i overlaps the fill of
// buffer i ^ 1)
bool upload_slab(const slab_builder & sb, uint8_t * slab, cudaStream_t st, std::string & err) {
    constexpr size_t k_stage = size_t(64) << 20;
    uint8_t *        pin[2]  = {nullptr, nullptr};
    cudaEvent_t      ev[2]   = {nullptr, nullptr};
    bool             ok      = true;
    for (int i = 0; i < 2 && ok; ++i) {
        ok = cuda_ok(cudaMallocHost(&pin[i], k_stage), "cudaMallocHost staging", err) &&
             cuda_ok(cudaEventCreateWithFlags(&ev[i], cudaEventDisableTiming), "cudaEventCreate", err);
    }
    int32_t              cur = 0;
    bool                 used[2] = {false, false};
    std::vector<uint8_t> tmp;
    for (size_t k = 0; ok && k < sb.ops.size(); ++k) {
        const copy_op & op  = sb.ops[k];
        const uint8_t * src = op.src;
        if (src == nullptr) {
            tmp.resize(op.bytes);
            op.fill(tmp.data());
            src = tmp.data();
        }
        for (size_t o = 0; ok && o < op.bytes; o += k_stage) {
            const size_t n = std::min(k_stage, op.bytes - o);
            if (used[cur]) ok = cuda_ok(cudaEventSynchronize(ev[cur]), "cudaEventSynchronize", err);
            if (!ok) break;
            std::memcpy(pin[cur], src + o, n);
            ok = cuda_ok(cudaMemcpyAsync(slab + op.dst + o, pin[cur], n, cudaMemcpyHostToDevice, st),
                         "cudaMemcpyAsync weights", err) &&
                 cuda_ok(cudaEventRecord(ev[cur], st), "cudaEventRecord", err);
            used[cur] = true;
            cur ^= 1;
        }
    }
    if (ok) ok = cuda_ok(cudaStreamSynchronize(st), "cudaStreamSynchronize weights", err);
    for (int i = 0; i < 2; ++i) {
        if (ev[i]) (void)cudaEventDestroy(ev[i]);
        if (pin[i]) (void)cudaFreeHost(pin[i]);
    }
    return ok;
}

// the IQ grid tables packed in k_grid_* order
std::vector<uint8_t> grid_bytes() {
    std::vector<uint8_t> g(static_cast<size_t>(k_grid_bytes));
    std::memcpy(g.data() + k_grid_iq2xxs, fn::experts::iq2xxs_grid, 256 * 8);
    std::memcpy(g.data() + k_grid_iq2xs, fn::experts::iq2xs_grid, 512 * 8);
    std::memcpy(g.data() + k_grid_iq2s, fn::experts::iq2s_grid, 1024 * 8);
    std::memcpy(g.data() + k_grid_iq3xxs, fn::experts::iq3xxs_grid, 256 * 4);
    std::memcpy(g.data() + k_grid_iq3s, fn::experts::iq3s_grid, 512 * 4);
    return g;
}

bool cols_split_ok(qfmt f, int32_t cols) {
    const int32_t be = qfmt_block_elems(f);
    return be > 0 && cols % be == 0;
}

} // namespace

void free_card(card_ctx & c) {
    (void)cudaSetDevice(c.device);
    for (int32_t b = 1; b <= k_max_verify; ++b) {
        if (c.graph_exec[b]) {
            (void)cudaGraphExecDestroy(static_cast<cudaGraphExec_t>(c.graph_exec[b]));
            c.graph_exec[b] = nullptr;
        }
    }
    if (c.mtp_exec) {
        (void)cudaGraphExecDestroy(static_cast<cudaGraphExec_t>(c.mtp_exec));
        c.mtp_exec = nullptr;
    }
    if (c.ev_route) {
        (void)cudaEventDestroy(static_cast<cudaEvent_t>(c.ev_route));
        c.ev_route = nullptr;
    }
    if (c.blas) {
        cublasDestroy(static_cast<cublasHandle_t>(c.blas));
        c.blas = nullptr;
    }
    if (c.stream) {
        (void)cudaStreamDestroy(static_cast<cudaStream_t>(c.stream));
        c.stream = nullptr;
    }
    auto dfree = [](auto *& p) { if (p) { (void)cudaFree(p); p = nullptr; } };
    auto hfree = [](auto *& p) { if (p) { (void)cudaFreeHost(p); p = nullptr; } };
    dfree(c.weight_slab);
    dfree(c.grid);
    dfree(c.draft_subset_ids);
    dfree(c.k_cache);
    dfree(c.v_cache);
    dfree(c.gdn_state);
    dfree(c.gdn_conv);
    dfree(c.gdn_rec_k);
    dfree(c.gdn_rec_v);
    dfree(c.gdn_rec_gb);
    dfree(c.gdn_rec_conv);
    dfree(c.x_buf);
    dfree(c.x_norm);
    dfree(c.h_nextn);
    dfree(c.mtp_x);
    dfree(c.mtp_eh);
    dfree(c.q_full);
    dfree(c.q_buf);
    dfree(c.gate_buf);
    dfree(c.k_tmp);
    dfree(c.v_tmp);
    dfree(c.attn_out);
    dfree(c.qkv_buf);
    dfree(c.z_buf);
    dfree(c.ab_buf);
    dfree(c.ffn_g);
    dfree(c.ffn_u);
    dfree(c.partial);
    dfree(c.logits);
    dfree(c.x_q8);
    dfree(c.sh_q8);
    dfree(c.w_f16);
    dfree(c.a_f16);
    dfree(c.attn_part);
    dfree(c.gdn_prefill_ws);
    dfree(c.router_logits);
    dfree(c.moe_sel_e);
    dfree(c.moe_sel_w);
    dfree(c.moe_sh_w);
    dfree(c.moe_tiles);
    dfree(c.moe_tiles_n);
    dfree(c.moe_exp_cnt);
    dfree(c.moe_exp_off);
    dfree(c.moe_grp_tok);
    dfree(c.moe_grp_slot);
    dfree(c.moe_h);
    dfree(c.moe_hq8);
    dfree(c.moe_y);
    dfree(c.d_tokens);
    dfree(c.d_pos);
    dfree(c.d_mtp_pos);
    dfree(c.d_n_accept);
    dfree(c.d_argmax_id);
    dfree(c.d_argmax_v);
    dfree(c.d_prefill_tok);
    if (c.p2p.host_staged) {
        hfree(c.p2p.send_buf);
        hfree(c.p2p.flag_loc);
    } else {
        dfree(c.p2p.send_buf);
        dfree(c.p2p.flag_loc);
    }
    dfree(c.p2p.seq_dev);
    hfree(c.h_tokens);
    hfree(c.h_argmax_id);
    hfree(c.h_argmax_v);
    hfree(c.h_moe_cnt);
    hfree(c.h_moe_off);
}

bool load_weights(const std::string & model_path,
                  const std::string & draft_subset_path,
                  int32_t n_cards,
                  const int32_t * devices,
                  int32_t n_ctx,
                  bool load_mtp,
                  hparams & hp,
                  std::vector<card_ctx> & cards,
                  uint64_t & total_params,
                  uint64_t & total_file_bytes,
                  std::string & err,
                  const std::vector<fnfl_lora_adapter> * lora_adapters) {
    if (n_cards != 1 && n_cards != 2) {
        err = "qwen35moe: only 1 or 2 cards supported";
        return false;
    }

    // 1. GGUF shards and hyperparameters
    std::vector<std::string> shard_paths;
    if (!fnfl_gguf_shard_paths(model_path, shard_paths, err)) return false;

    const std::string & p0 = shard_paths[0];
    auto read_i = [&](const char * k, int32_t def) -> int32_t {
        const int64_t v = fnfl_gguf_read_int(p0, std::string("qwen35moe.") + k);
        return v >= 0 ? static_cast<int32_t>(v) : def;
    };
    auto read_f = [&](const char * k, float def) -> float {
        double v = 0.0;
        return fnfl_gguf_read_float(p0, std::string("qwen35moe.") + k, v) ? static_cast<float>(v) : def;
    };

    const int32_t block_count = read_i("block_count", -1);
    if (block_count <= 0) {
        err = "qwen35moe: missing qwen35moe.block_count";
        return false;
    }
    hp.n_nextn        = std::max(0, read_i("nextn_predict_layers", 0));
    hp.n_layer        = block_count - hp.n_nextn;
    hp.n_ctx_train    = read_i("context_length", 262144);
    hp.n_embd         = read_i("embedding_length", 2048);
    hp.n_head         = read_i("attention.head_count", 16);
    hp.n_head_kv      = read_i("attention.head_count_kv", 2);
    hp.head_dim       = read_i("attention.key_length", 256);
    hp.n_rot          = read_i("rope.dimension_count", 64);
    hp.rope_freq_base = read_f("rope.freq_base", 10000000.0f);
    hp.rms_eps        = read_f("attention.layer_norm_rms_epsilon", 1e-6f);
    hp.full_attn_int  = read_i("full_attention_interval", 4);
    hp.ssm_d_conv     = read_i("ssm.conv_kernel", 4);
    hp.ssm_d_state    = read_i("ssm.state_size", 128);
    hp.ssm_n_group    = read_i("ssm.group_count", 16);
    hp.ssm_dt_rank    = read_i("ssm.time_step_rank", 32);
    hp.ssm_d_inner    = read_i("ssm.inner_size", hp.ssm_dt_rank * hp.ssm_d_state);
    hp.n_expert       = read_i("expert_count", 0);
    hp.n_expert_used  = read_i("expert_used_count", 0);
    hp.n_ff_exp       = read_i("expert_feed_forward_length", 0);
    hp.n_ff_shexp     = read_i("expert_shared_feed_forward_length", 0);
    {
        // llama.cpp's qwen35moe graph always renormalizes the top-k weights (norm_w = true), whatever the key says
        hp.expert_norm = true;
        const float sc = read_f("expert_weights_scale", 0.0f);
        hp.expert_scale = sc != 0.0f ? sc : 1.0f;
    }
    hp.recurrent.clear();
    {
        std::vector<bool>    rb;
        std::vector<int64_t> ri;
        if (fnfl_gguf_read_bools(p0, "qwen35moe.attention.recurrent_layers", rb) &&
            static_cast<int32_t>(rb.size()) >= hp.n_layer) {
            for (int32_t i = 0; i < hp.n_layer; ++i) hp.recurrent.push_back(rb[static_cast<size_t>(i)] ? 1 : 0);
        } else if (fnfl_gguf_read_ints(p0, "qwen35moe.attention.recurrent_layers", ri) &&
                   static_cast<int32_t>(ri.size()) >= hp.n_layer) {
            for (int32_t i = 0; i < hp.n_layer; ++i) hp.recurrent.push_back(ri[static_cast<size_t>(i)] != 0 ? 1 : 0);
        }
    }

    if (hp.n_expert <= 0 || hp.n_expert > k_max_expert || hp.n_expert_used <= 0 ||
        hp.n_expert_used > k_max_top_k || hp.n_expert_used > hp.n_expert) {
        err = "qwen35moe: unsupported expert_count / expert_used_count (" + std::to_string(hp.n_expert) + " / " +
              std::to_string(hp.n_expert_used) + "; at most " + std::to_string(k_max_expert) + " / " +
              std::to_string(k_max_top_k) + ")";
        return false;
    }
    if (hp.head_dim != 256 || hp.ssm_d_state != 128 || hp.ssm_d_conv != 4 || hp.n_rot > hp.head_dim ||
        hp.n_embd % 32 != 0 || hp.n_embd > 8192) {
        err = "qwen35moe: unsupported head geometry (head_dim must be 256, ssm state 128, conv kernel 4)";
        return false;
    }
    if (hp.n_embd % (n_cards * 32) != 0 || hp.n_head % n_cards != 0 || hp.n_head_kv % n_cards != 0 ||
        hp.ssm_n_group % n_cards != 0 || hp.ssm_dt_rank % hp.ssm_n_group != 0 || hp.n_ff_exp % n_cards != 0 ||
        hp.n_ff_shexp % n_cards != 0 || (hp.n_ff_exp / n_cards) % 32 != 0 || (hp.n_ff_shexp / n_cards) % 32 != 0) {
        err = "qwen35moe: model dimensions not cleanly divisible for TP=" + std::to_string(n_cards);
        return false;
    }

    // 2. Index all tensors across shards (mmap)
    std::vector<std::unique_ptr<mapped_shard>> shards;
    std::unordered_map<std::string, tensor_loc> tmap;
    total_params     = 0;
    total_file_bytes = 0;
    for (size_t s = 0; s < shard_paths.size(); ++s) {
        fnfl_gguf_dir dir;
        if (!fnfl_gguf_read_dir(shard_paths[s], dir, err)) return false;
        auto ms = std::make_unique<mapped_shard>();
        struct stat st{};
        ms->fd = open(shard_paths[s].c_str(), O_RDONLY);
        if (ms->fd < 0 || fstat(ms->fd, &st) != 0) {
            err = "qwen35moe: cannot open " + shard_paths[s];
            return false;
        }
        void * mem = mmap(nullptr, static_cast<size_t>(st.st_size), PROT_READ, MAP_PRIVATE, ms->fd, 0);
        if (mem == MAP_FAILED) {
            err = "qwen35moe: mmap failed on " + shard_paths[s];
            return false;
        }
        ms->base = static_cast<const uint8_t *>(mem);
        ms->size = static_cast<size_t>(st.st_size);
        total_file_bytes += static_cast<uint64_t>(st.st_size);
        for (const auto & t : dir.tensors) {
            const qfmt f = qfmt_from_name(t.type_name);
            if (f == qfmt::unknown) {
                err = "qwen35moe: unsupported quant type '" + t.type_name + "' on tensor " + t.name;
                return false;
            }
            if (t.offset + t.bytes > ms->size) {
                err = "qwen35moe: tensor " + t.name + " lies past the end of " + shard_paths[s];
                return false;
            }
            uint64_t nel = 1;
            for (int d = 0; d < 4; ++d) nel *= static_cast<uint64_t>(std::max<int64_t>(1, t.ne[d]));
            total_params += nel;
            tmap[t.name] = tensor_loc{ms->base + t.offset, t, f};
        }
        shards.push_back(std::move(ms));
    }

    auto find_t = [&](const std::string & name, const tensor_loc *& out) -> bool {
        auto it = tmap.find(name);
        if (it == tmap.end()) {
            err = "qwen35moe: missing tensor '" + name + "'";
            return false;
        }
        out = &it->second;
        return true;
    };
    auto opt_t = [&](const std::string & name) -> const tensor_loc * {
        auto it = tmap.find(name);
        return it == tmap.end() ? nullptr : &it->second;
    };

    const tensor_loc * tl_embd = nullptr;
    if (!find_t("token_embd.weight", tl_embd)) return false;
    hp.n_vocab = static_cast<int32_t>(tl_embd->info.ne[1]);

    // Is the bundled MTP block blk.<n_layer> present? (and wanted: load_mtp = false leaves it in the file, with no
    // weights and no KV layer on the cards)
    const bool file_mtp = hp.n_nextn > 0 && opt_t("blk." + std::to_string(hp.n_layer) + ".nextn.eh_proj.weight");
    if (!file_mtp) hp.n_nextn = 0;
    const bool has_mtp = file_mtp && load_mtp;

    std::vector<std::unique_ptr<std::vector<uint8_t>>> lora_owned;
    std::vector<std::string>                           lora_merged_names;
    if (lora_adapters != nullptr && !lora_adapters->empty()) {
        timespec lora_ts0{};
        clock_gettime(CLOCK_MONOTONIC, &lora_ts0);
        fnfl_lora_set loras;
        if (!loras.open(*lora_adapters, "qwen35moe", err)) {
            return false;
        }
        const int64_t conv_dim = 2 * static_cast<int64_t>(hp.ssm_n_group) * hp.ssm_d_state + hp.ssm_d_inner;
        for (int32_t il = 0; il <= hp.n_layer; ++il) {
            const std::string pfx = "blk." + std::to_string(il) + ".";
            if (!loras.split_target_rows(pfx + "attn_qkv_gate.weight", pfx + "attn_qkv.weight", conv_dim,
                                         pfx + "attn_gate.weight", hp.ssm_d_inner, err) ||
                !loras.split_target_rows(pfx + "ssm_beta_alpha.weight", pfx + "ssm_beta.weight", hp.ssm_dt_rank,
                                         pfx + "ssm_alpha.weight", hp.ssm_dt_rank, err)) {
                return false;
            }
        }
        const std::string mtp_pfx = "blk." + std::to_string(hp.n_layer) + ".";
        for (const std::string & tname : loras.target_names()) {
            if (!has_mtp && tname.rfind(mtp_pfx, 0) == 0) {
                err = "qwen35moe: LoRA targets MTP draft tensor '" + tname + "' while MTP drafting is disabled";
                return false;
            }
            if (tmap.find(tname) == tmap.end()) {
                err = "qwen35moe: LoRA adapter targets missing tensor '" + tname + "'";
                return false;
            }
        }
        int32_t n_promoted = 0;
        size_t  n_merged   = 0;
        for (auto & kv : tmap) {
            tensor_loc & tl = kv.second;
            if (!loras.has_target(kv.first)) {
                continue;
            }
            const std::string src_type = tl.info.type_name;
            std::string       dst_type = src_type;
            if (fnfl_lora_set::dst_format_requires_imatrix(dst_type)) {
                dst_type = "Q8_0";
                ++n_promoted;
            }
            auto buf = std::make_unique<std::vector<uint8_t>>();
            if (!loras.merge_tensor(kv.first, tl.data, src_type, dst_type, tl.info.ne[0], tl.info.ne[1],
                                    std::max<int64_t>(1, tl.info.ne[2]), *buf, err)) {
                return false;
            }
            tl.data       = buf->data();
            tl.info.bytes = buf->size();
            if (dst_type != src_type) {
                tl.fmt              = qfmt::q8_0;
                tl.info.type_name   = dst_type;
                tl.info.block_elems = 32;
                tl.info.block_bytes = 34;
            }
            lora_owned.push_back(std::move(buf));
            lora_merged_names.push_back(kv.first);
            ++n_merged;
        }
        if (!loras.verify_all_consumed(err)) {
            return false;
        }
        timespec lora_ts1{};
        clock_gettime(CLOCK_MONOTONIC, &lora_ts1);
        const double sec = (lora_ts1.tv_sec - lora_ts0.tv_sec) + (lora_ts1.tv_nsec - lora_ts0.tv_nsec) * 1e-9;
        std::fprintf(stderr, "FNFL qwen35moe: LoRA merged %zu tensor(s) in %.2f s%s (%s)\n", n_merged, sec,
                     n_promoted > 0 ? " (promoted imatrix-required tensors to Q8_0)" : "", loras.summary().c_str());
        std::fflush(stderr);
    }
    // the shared expert: present when blk.0 has it
    const bool has_shexp = hp.n_ff_shexp > 0 && opt_t("blk.0.ffn_up_shexp.weight") != nullptr;
    if (!has_shexp) hp.n_ff_shexp = 0;

    // Optional draft subset IDs (MTP / DFlash2 draft head)
    std::vector<int32_t> subset_ids;
    if (!draft_subset_path.empty()) {
        std::ifstream ifs(draft_subset_path);
        int32_t id = 0;
        while (ifs >> id) {
            if (id >= 0 && id < hp.n_vocab) subset_ids.push_back(id);
        }
        std::sort(subset_ids.begin(), subset_ids.end());
        subset_ids.erase(std::unique(subset_ids.begin(), subset_ids.end()), subset_ids.end());
    }

    // TP=2 exchange: direct P2P when both GPUs reach each other, else both cards' exchange buffers in mapped pinned
    // host memory (CHINOOK_Q35MOE_HOST_XCHG=1 forces it)
    bool host_xchg = false;
    if (n_cards == 2) {
        const char * fx = std::getenv("CHINOOK_Q35MOE_HOST_XCHG");
        host_xchg = fx != nullptr && *fx != '\0' && std::strcmp(fx, "0") != 0;
        for (int c = 0; c < 2 && !host_xchg; ++c) {
            if (!cuda_ok(cudaSetDevice(devices[c]), "cudaSetDevice", err)) return false;
            int can = 0;
            (void)cudaDeviceCanAccessPeer(&can, devices[c], devices[1 - c]);
            if (!can) {
                host_xchg = true;
                break;
            }
            const cudaError_t pe = cudaDeviceEnablePeerAccess(devices[1 - c], 0);
            if (pe != cudaSuccess && pe != cudaErrorPeerAccessAlreadyEnabled) host_xchg = true;
            (void)cudaGetLastError();
        }
        if (host_xchg) {
            std::fprintf(stderr, "FNFL qwen35moe: no GPU peer access between devices %d and %d: the TP=2 all-reduce "
                                 "exchanges through mapped host memory\n", devices[0], devices[1]);
        }
    }

    cards.clear();
    cards.resize(n_cards);

    const int32_t D            = hp.n_embd;
    const int32_t D_card       = D / n_cards;
    const int32_t n_head_card  = hp.n_head / n_cards;
    const int32_t n_kv_card    = hp.n_head_kv / n_cards;
    const int32_t v_head_card  = hp.ssm_dt_rank / n_cards;
    const int32_t g_card       = hp.ssm_n_group / n_cards;
    const int32_t v_dim_card   = v_head_card * hp.ssm_d_state;
    const int32_t conv_ch_card = 2 * g_card * hp.ssm_d_state + v_dim_card;
    const int32_t n_ff_card    = hp.n_ff_exp / n_cards;
    const int32_t n_ff_sh_card = hp.n_ff_shexp / n_cards;
    const int32_t n_full       = hp.n_full_layers();
    const int32_t n_gdn        = hp.n_gdn_layers();
    const int32_t n_kv_layers  = n_full + (has_mtp ? 1 : 0);
    const int32_t top_k        = hp.n_expert_used;

    if (!cols_split_ok(tl_embd->fmt, D_card)) {
        err = "qwen35moe: token_embd (" + std::string(qfmt_name(tl_embd->fmt)) + ") cannot be split into " +
              std::to_string(n_cards) + " column halves of " + std::to_string(D_card);
        return false;
    }

    const std::vector<uint8_t> grids = grid_bytes();

    // 3. Plan & upload each card
    for (int32_t c = 0; c < n_cards; ++c) {
        card_ctx & cc = cards[c];
        cc.device   = devices[c];
        cc.card_idx = c;
        cc.n_cards  = n_cards;
        cc.n_ctx    = n_ctx;
        if (!cuda_ok(cudaSetDevice(cc.device), "cudaSetDevice", err)) return false;

        slab_builder sb;

        size_t off_embd = 0;
        cc.tok_embd = plan_cols(sb, *tl_embd, {{c * D_card, D_card}}, off_embd);

        const tensor_loc * tl_onorm = nullptr;
        if (!find_t("output_norm.weight", tl_onorm)) return false;
        const size_t off_onorm = plan_f32(sb, *tl_onorm, D);

        const tensor_loc * tl_out = opt_t("output.weight");
        if (tl_out == nullptr) tl_out = tl_embd;
        const int32_t v0 = (hp.n_vocab / n_cards) * c;
        const int32_t vn = (c == n_cards - 1) ? (hp.n_vocab - v0) : (hp.n_vocab / n_cards);
        cc.vocab_off = v0;
        cc.vocab_n   = vn;
        size_t off_head = 0;
        cc.lm_head = plan_rows(sb, *tl_out, {{v0, vn}}, off_head);

        size_t off_dhead = 0;
        std::vector<int32_t> card_sub_ids;
        if (!subset_ids.empty()) {
            ranges_t rr;
            for (int32_t id : subset_ids) {
                if (id < v0 || id >= v0 + vn) continue;
                card_sub_ids.push_back(id);
                if (!rr.empty() && rr.back().first + rr.back().second == id) {
                    rr.back().second += 1;
                } else {
                    rr.push_back({id, 1});
                }
            }
            if (!card_sub_ids.empty()) {
                cc.draft_lm_head  = plan_rows(sb, *tl_out, rr, off_dhead);
                cc.draft_subset_n = static_cast<int32_t>(card_sub_ids.size());
            }
        }

        // One decoder block (target layer il, or the MTP block)
        auto plan_block = [&](int32_t il, bool is_full, int32_t attn_i, int32_t gdn_i, layer_weights & lw,
                              layer_offs & lo) -> bool {
            lw.is_full  = is_full;
            lw.attn_idx = attn_i;
            lw.gdn_idx  = gdn_i;
            const std::string p = "blk." + std::to_string(il) + ".";
            const tensor_loc * tl = nullptr;

            if (!find_t(p + "attn_norm.weight", tl)) return false;
            lo.attn_norm = plan_f32(sb, *tl, D);
            if (!find_t(p + "post_attention_norm.weight", tl)) return false;
            lo.post_attn_norm = plan_f32(sb, *tl, D);

            if (is_full) {
                const int32_t q_rows_c  = n_head_card * 2 * hp.head_dim;
                const int32_t kv_rows_c = n_kv_card * hp.head_dim;
                const int32_t o_cols_c  = n_head_card * hp.head_dim;
                if (!find_t(p + "attn_q.weight", tl)) return false;
                lw.attn_q = plan_rows(sb, *tl, {{c * q_rows_c, q_rows_c}}, lo.attn_q);
                if (!find_t(p + "attn_k.weight", tl)) return false;
                lw.attn_k = plan_rows(sb, *tl, {{c * kv_rows_c, kv_rows_c}}, lo.attn_k);
                if (!find_t(p + "attn_v.weight", tl)) return false;
                lw.attn_v = plan_rows(sb, *tl, {{c * kv_rows_c, kv_rows_c}}, lo.attn_v);
                if (!find_t(p + "attn_output.weight", tl)) return false;
                if (!cols_split_ok(tl->fmt, o_cols_c)) {
                    err = "qwen35moe: " + p + "attn_output (" + qfmt_name(tl->fmt) + ") cannot be column-split";
                    return false;
                }
                lw.attn_out = plan_cols(sb, *tl, {{c * o_cols_c, o_cols_c}}, lo.attn_out);
                if (!find_t(p + "attn_q_norm.weight", tl)) return false;
                lo.attn_q_norm = plan_f32(sb, *tl, hp.head_dim);
                if (!find_t(p + "attn_k_norm.weight", tl)) return false;
                lo.attn_k_norm = plan_f32(sb, *tl, hp.head_dim);
            } else {
                const ranges_t qkv_r = gdn_qkv_ranges(hp, c, n_cards);
                const ranges_t vh_r  = gdn_v_head_ranges(hp, c, n_cards, 1);
                const ranges_t vc_r  = gdn_v_head_ranges(hp, c, n_cards, hp.ssm_d_state);
                if (!find_t(p + "attn_qkv.weight", tl)) return false;
                lw.attn_qkv = plan_rows(sb, *tl, qkv_r, lo.attn_qkv);
                if (!find_t(p + "attn_gate.weight", tl)) return false;
                lw.attn_gate = plan_rows(sb, *tl, vc_r, lo.attn_gate);
                if (!find_t(p + "ssm_alpha.weight", tl)) return false;
                lw.ssm_alpha = plan_rows(sb, *tl, vh_r, lo.ssm_alpha);
                if (!find_t(p + "ssm_beta.weight", tl)) return false;
                lw.ssm_beta = plan_rows(sb, *tl, vh_r, lo.ssm_beta);
                if (!find_t(p + "ssm_a", tl)) return false;
                lo.ssm_a = plan_f32_ranges(sb, *tl, vh_r);
                if (!find_t(p + "ssm_dt.bias", tl)) return false;
                lo.ssm_dt = plan_f32_ranges(sb, *tl, vh_r);
                if (!find_t(p + "ssm_conv1d.weight", tl)) return false;
                lo.ssm_conv1d = plan_conv1d(sb, *tl, hp.ssm_d_conv, qkv_r);
                if (!find_t(p + "ssm_norm.weight", tl)) return false;
                lo.ssm_norm = plan_f32(sb, *tl, hp.ssm_d_state);
                if (!find_t(p + "ssm_out.weight", tl)) return false;
                for (auto [v0r, vnr] : vc_r) {
                    (void)v0r;
                    if (!cols_split_ok(tl->fmt, vnr)) {
                        err = "qwen35moe: " + p + "ssm_out (" + qfmt_name(tl->fmt) + ") cannot be column-split";
                        return false;
                    }
                }
                lw.ssm_out = plan_cols(sb, *tl, vc_r, lo.ssm_out);
            }

            // MoE: router (+ shared gate row), routed experts (FFN channels split), shared expert
            const tensor_loc * t_gi = nullptr;
            if (!find_t(p + "ffn_gate_inp.weight", t_gi)) return false;
            const tensor_loc * t_gs = nullptr;
            if (has_shexp && !find_t(p + "ffn_gate_inp_shexp.weight", t_gs)) return false;
            if (t_gs != nullptr && t_gs->info.ne[0] != D) {
                err = "qwen35moe: " + p + "ffn_gate_inp_shexp must hold n_embd values";
                return false;
            }
            if (!qfmt_is_float(t_gi->fmt) || (t_gs != nullptr && !qfmt_is_float(t_gs->fmt)) ||
                t_gi->info.ne[0] != D || t_gi->info.ne[1] != hp.n_expert) {
                err = "qwen35moe: " + p + "ffn_gate_inp must be a float [n_embd, n_expert] tensor";
                return false;
            }
            lw.router = plan_router(sb, *t_gi, t_gs, hp.n_expert, D, lo.router);

            // routed experts: separate gate / up tensors [D, n_ff, E], or one fused ffn_gate_up_exps [D, 2 n_ff, E]
            // (per expert: the n_ff gate rows, then the n_ff up rows)
            const tensor_loc * t_eg  = opt_t(p + "ffn_gate_exps.weight");
            const tensor_loc * t_eu  = opt_t(p + "ffn_up_exps.weight");
            const tensor_loc * t_egu = (t_eg == nullptr || t_eu == nullptr) ? opt_t(p + "ffn_gate_up_exps.weight")
                                                                            : nullptr;
            const tensor_loc * t_ed  = nullptr;
            if (!find_t(p + "ffn_down_exps.weight", t_ed)) return false;
            if (t_egu == nullptr && (t_eg == nullptr || t_eu == nullptr)) {
                err = "qwen35moe: missing tensor '" + p + "ffn_gate_exps.weight' / 'ffn_up_exps.weight'";
                return false;
            }
            auto shape_ok = [&](const tensor_loc * t, int64_t n0, int64_t n1) {
                return t->info.ne[0] == n0 && t->info.ne[1] == n1 && t->info.ne[2] == hp.n_expert;
            };
            const bool shapes_ok = t_egu != nullptr ? shape_ok(t_egu, D, 2 * static_cast<int64_t>(hp.n_ff_exp))
                                                    : shape_ok(t_eg, D, hp.n_ff_exp) && shape_ok(t_eu, D, hp.n_ff_exp);
            if (!shapes_ok || !shape_ok(t_ed, hp.n_ff_exp, D)) {
                err = "qwen35moe: " + p + "ffn_*_exps have unexpected shapes";
                return false;
            }
            // rows_per_e: rows per expert in the source tensor; r_base: first row of this projection in each expert
            auto plan_exp = [&](const tensor_loc & t, bool down, int32_t rows_per_e, int32_t r_base, qexp & out,
                                size_t & off) -> bool {
                const int32_t E  = hp.n_expert;
                const int32_t rw = down ? D : n_ff_card;
                ranges_t      rr, cr;
                if (down) {
                    rr = {{0, E * D}};
                    cr = {{c * n_ff_card, n_ff_card}};
                } else {
                    rr = merge_ranges(expert_row_ranges(E, rows_per_e, r_base + c * n_ff_card, n_ff_card));
                    cr = {{0, D}};
                }
                qmat m;
                if (qfmt_is_float(t.fmt)) {
                    m = plan_q8_0(sb, t, rr, cr, off);
                } else if (down) {
                    if (!cols_split_ok(t.fmt, n_ff_card)) {
                        err = "qwen35moe: " + p + "ffn_down_exps (" + qfmt_name(t.fmt) + ", block " +
                              std::to_string(qfmt_block_elems(t.fmt)) + ") cannot be split into " +
                              std::to_string(n_cards) + " column parts of " + std::to_string(n_ff_card) +
                              " (use --fnfl-single-card)";
                        return false;
                    }
                    m = plan_cols(sb, t, cr, off);
                } else {
                    m = plan_rows(sb, t, rr, off);
                }
                out.fmt       = m.fmt;
                out.n_expert  = E;
                out.rows      = rw;
                out.cols      = m.cols;
                out.row_bytes = m.row_bytes;
                out.stride    = static_cast<int64_t>(m.row_bytes) * rw;
                return true;
            };
            const int32_t nff = hp.n_ff_exp;
            const bool    ok_gu =
                t_egu != nullptr
                    ? plan_exp(*t_egu, false, 2 * nff, 0, lw.exp_gate, lo.exp_gate) &&
                          plan_exp(*t_egu, false, 2 * nff, nff, lw.exp_up, lo.exp_up)
                    : plan_exp(*t_eg, false, nff, 0, lw.exp_gate, lo.exp_gate) &&
                          plan_exp(*t_eu, false, nff, 0, lw.exp_up, lo.exp_up);
            if (!ok_gu || !plan_exp(*t_ed, true, D, 0, lw.exp_down, lo.exp_down)) return false;

            lw.has_shexp = has_shexp;
            if (has_shexp) {
                if (!find_t(p + "ffn_gate_shexp.weight", tl)) return false;
                lw.sh_gate = plan_rows(sb, *tl, {{c * n_ff_sh_card, n_ff_sh_card}}, lo.sh_gate);
                if (!find_t(p + "ffn_up_shexp.weight", tl)) return false;
                lw.sh_up = plan_rows(sb, *tl, {{c * n_ff_sh_card, n_ff_sh_card}}, lo.sh_up);
                if (!find_t(p + "ffn_down_shexp.weight", tl)) return false;
                if (!cols_split_ok(tl->fmt, n_ff_sh_card)) {
                    err = "qwen35moe: " + p + "ffn_down_shexp (" + qfmt_name(tl->fmt) +
                          ") cannot be column-split (use --fnfl-single-card)";
                    return false;
                }
                lw.sh_down = plan_cols(sb, *tl, {{c * n_ff_sh_card, n_ff_sh_card}}, lo.sh_down);
            }
            return true;
        };

        cc.layers.resize(static_cast<size_t>(hp.n_layer));
        std::vector<layer_offs> loffs(static_cast<size_t>(hp.n_layer));
        int32_t ai = 0, gi = 0;
        for (int32_t il = 0; il < hp.n_layer; ++il) {
            const bool is_full = hp.is_full_attn(il);
            if (!plan_block(il, is_full, is_full ? ai++ : -1, is_full ? -1 : gi++, cc.layers[il], loffs[il])) {
                return false;
            }
        }

        mtp_offs moffs{};
        if (has_mtp) {
            cc.mtp.present = true;
            const std::string mp = "blk." + std::to_string(hp.n_layer) + ".";
            const tensor_loc * tl = nullptr;
            if (!find_t(mp + "nextn.enorm.weight", tl)) return false;
            moffs.enorm = plan_f32(sb, *tl, D);
            if (!find_t(mp + "nextn.hnorm.weight", tl)) return false;
            moffs.hnorm = plan_f32(sb, *tl, D);
            if (!find_t(mp + "nextn.eh_proj.weight", tl)) return false;
            cc.mtp.eh_proj = plan_rows(sb, *tl, {{0, D}}, moffs.eh_proj); // replicated [D, 2D]
            const tensor_loc * shn = opt_t(mp + "nextn.shared_head_norm.weight");
            moffs.shared_head_norm = shn != nullptr ? plan_f32(sb, *shn, D) : off_onorm;
            if (!plan_block(hp.n_layer, true, n_full, -1, cc.mtp.block, moffs.block)) return false;
        }

        if (c == 0 && !lora_merged_names.empty()) {
            for (const std::string & tname : lora_merged_names) {
                if (!tmap[tname].used) {
                    err = "qwen35moe: LoRA target '" + tname + "' exists in GGUF but is not loaded by this engine";
                    return false;
                }
            }
        }

        // Allocate the slab and stream it up
        cc.weight_bytes = align256(sb.cursor);
        if (!cuda_ok(cudaMalloc(&cc.weight_slab, cc.weight_bytes), "cudaMalloc weight_slab", err)) return false;
        if (!cuda_ok(cudaStreamCreate(reinterpret_cast<cudaStream_t *>(&cc.stream)), "cudaStreamCreate", err)) return false;
        if (cublasCreate(reinterpret_cast<cublasHandle_t *>(&cc.blas)) != CUBLAS_STATUS_SUCCESS ||
            cublasSetStream(static_cast<cublasHandle_t>(cc.blas), static_cast<cudaStream_t>(cc.stream)) !=
                CUBLAS_STATUS_SUCCESS) {
            err = "qwen35moe: blas handle init failed";
            return false;
        }
#ifdef FNFL_PASCAL
        (void) cublasSetMathMode(static_cast<cublasHandle_t>(cc.blas), CUBLAS_DEFAULT_MATH);
#else
        (void) cublasSetMathMode(static_cast<cublasHandle_t>(cc.blas), CUBLAS_TENSOR_OP_MATH);
#endif
        const cudaStream_t st = static_cast<cudaStream_t>(cc.stream);
        if (!upload_slab(sb, cc.weight_slab, st, err)) return false;

        if (!cuda_ok(cudaMalloc(&cc.grid, static_cast<size_t>(k_grid_bytes)), "cudaMalloc grid", err) ||
            !cuda_ok(cudaMemcpy(cc.grid, grids.data(), grids.size(), cudaMemcpyHostToDevice), "upload grid", err)) {
            return false;
        }

        // Bind device pointers
        auto ptr  = [&](size_t off) -> const uint8_t * { return cc.weight_slab + off; };
        auto fptr = [&](size_t off) -> const float * { return reinterpret_cast<const float *>(cc.weight_slab + off); };
        auto bind = [&](qmat & m, size_t off) {
            m.data = ptr(off);
            m.grid = cc.grid;
        };
        auto bind_e = [&](qexp & m, size_t off) {
            m.data = ptr(off);
            m.grid = cc.grid;
        };

        bind(cc.tok_embd, off_embd);
        cc.output_norm = fptr(off_onorm);
        bind(cc.lm_head, off_head);
        if (cc.draft_subset_n > 0) {
            bind(cc.draft_lm_head, off_dhead);
            if (!cuda_ok(cudaMalloc(&cc.draft_subset_ids, static_cast<size_t>(cc.draft_subset_n) * sizeof(int32_t)),
                         "cudaMalloc draft_subset_ids", err) ||
                !cuda_ok(cudaMemcpy(cc.draft_subset_ids, card_sub_ids.data(),
                                    static_cast<size_t>(cc.draft_subset_n) * sizeof(int32_t), cudaMemcpyHostToDevice),
                         "cudaMemcpy draft_subset_ids", err)) {
                return false;
            }
        }

        auto bind_block = [&](layer_weights & lw, const layer_offs & lo) {
            lw.attn_norm      = fptr(lo.attn_norm);
            lw.post_attn_norm = fptr(lo.post_attn_norm);
            if (lw.is_full) {
                bind(lw.attn_q, lo.attn_q);
                bind(lw.attn_k, lo.attn_k);
                bind(lw.attn_v, lo.attn_v);
                bind(lw.attn_out, lo.attn_out);
                lw.attn_q_norm = fptr(lo.attn_q_norm);
                lw.attn_k_norm = fptr(lo.attn_k_norm);
            } else {
                bind(lw.attn_qkv, lo.attn_qkv);
                bind(lw.attn_gate, lo.attn_gate);
                bind(lw.ssm_alpha, lo.ssm_alpha);
                bind(lw.ssm_beta, lo.ssm_beta);
                lw.ssm_a       = fptr(lo.ssm_a);
                lw.ssm_dt_bias = fptr(lo.ssm_dt);
                lw.ssm_conv1d  = fptr(lo.ssm_conv1d);
                lw.ssm_norm    = fptr(lo.ssm_norm);
                bind(lw.ssm_out, lo.ssm_out);
            }
            bind(lw.router, lo.router);
            bind_e(lw.exp_gate, lo.exp_gate);
            bind_e(lw.exp_up, lo.exp_up);
            bind_e(lw.exp_down, lo.exp_down);
            if (lw.has_shexp) {
                bind(lw.sh_gate, lo.sh_gate);
                bind(lw.sh_up, lo.sh_up);
                bind(lw.sh_down, lo.sh_down);
            }
        };
        for (int32_t il = 0; il < hp.n_layer; ++il) bind_block(cc.layers[il], loffs[il]);
        if (has_mtp) {
            cc.mtp.enorm            = fptr(moffs.enorm);
            cc.mtp.hnorm            = fptr(moffs.hnorm);
            bind(cc.mtp.eh_proj, moffs.eh_proj);
            cc.mtp.shared_head_norm = fptr(moffs.shared_head_norm);
            bind_block(cc.mtp.block, moffs.block);
        }

        // 4. KV cache, GDN state, scratch, MoE scratch, exchange buffers
        auto alloc = [&](auto *& p, size_t count, const char * name) -> bool {
            if (count == 0) { p = nullptr; return true; }
            return cuda_ok(cudaMalloc(&p, count * sizeof(*p)), name, err);
        };

        const size_t kv_elems = static_cast<size_t>(n_kv_layers) * n_ctx * n_kv_card * hp.head_dim;
        if (!alloc(cc.k_cache, kv_elems, "k_cache") || !alloc(cc.v_cache, kv_elems, "v_cache")) return false;

        const size_t gdn_s_elems = static_cast<size_t>(n_gdn) * v_head_card * hp.ssm_d_state * hp.ssm_d_state;
        const size_t gdn_c_elems = static_cast<size_t>(n_gdn) * (hp.ssm_d_conv - 1) * conv_ch_card;
        if (!alloc(cc.gdn_state, gdn_s_elems, "gdn_state") || !alloc(cc.gdn_conv, gdn_c_elems, "gdn_conv")) return false;
        if (gdn_s_elems) (void)cudaMemset(cc.gdn_state, 0, gdn_s_elems * sizeof(float));
        if (gdn_c_elems) (void)cudaMemset(cc.gdn_conv, 0, gdn_c_elems * sizeof(float));

        constexpr size_t vb = static_cast<size_t>(k_max_verify);
        if (!alloc(cc.gdn_rec_k, static_cast<size_t>(n_gdn) * vb * g_card * hp.ssm_d_state, "gdn_rec_k") ||
            !alloc(cc.gdn_rec_v, static_cast<size_t>(n_gdn) * vb * v_dim_card, "gdn_rec_v") ||
            !alloc(cc.gdn_rec_gb, static_cast<size_t>(n_gdn) * vb * v_head_card * 2, "gdn_rec_gb") ||
            !alloc(cc.gdn_rec_conv, static_cast<size_t>(n_gdn) * vb * conv_ch_card, "gdn_rec_conv")) {
            return false;
        }

        const size_t mr        = static_cast<size_t>(k_prefill_chunk);
        const size_t attn_cols = static_cast<size_t>(std::max(n_head_card * hp.head_dim, v_dim_card));
        const size_t max_k     = std::max({static_cast<size_t>(2 * D), attn_cols, static_cast<size_t>(conv_ch_card),
                                           static_cast<size_t>(std::max({n_ff_sh_card, n_ff_card, 32}))});
        const size_t max_w_f16 = std::max({
            static_cast<size_t>(n_head_card * 2 * hp.head_dim) * D,  // attn_q
            static_cast<size_t>(conv_ch_card) * D,                   // attn_qkv
            static_cast<size_t>(D) * attn_cols,                      // attn_out / ssm_out
            static_cast<size_t>(D) * (2 * D),                        // MTP eh_proj
            static_cast<size_t>(std::max(n_ff_sh_card, 1)) * D,      // shared gate / up
            static_cast<size_t>(D) * std::max(n_ff_sh_card, 1),      // shared down
            2 * static_cast<size_t>(n_ff_card) * D,                  // routed gate+up
            static_cast<size_t>(D) * n_ff_card,                      // routed down
        });
        const size_t q8_row  = (max_k / 32) * 36;
        const size_t ff_q8   = (static_cast<size_t>(n_ff_card) / 32) * 36;
        const size_t sh_q8   = (static_cast<size_t>(std::max(n_ff_sh_card, 32)) / 32) * 36;
        const size_t pairs   = mr * static_cast<size_t>(top_k);
        const size_t m_tiles = static_cast<size_t>(moe_max_tiles(k_prefill_chunk, top_k, hp.n_expert, k_moe_nb));
        const size_t n_rl    = static_cast<size_t>(hp.n_expert + 1);

        if (!alloc(cc.x_buf, mr * D, "x_buf") ||
            !alloc(cc.x_norm, mr * D, "x_norm") ||
            !alloc(cc.h_nextn, vb * D, "h_nextn") ||
            !alloc(cc.mtp_x, mr * D, "mtp_x") ||
            !alloc(cc.mtp_eh, mr * 2 * D, "mtp_eh") ||
            !alloc(cc.q_full, mr * n_head_card * 2 * hp.head_dim, "q_full") ||
            !alloc(cc.q_buf, mr * n_head_card * hp.head_dim, "q_buf") ||
            !alloc(cc.gate_buf, mr * n_head_card * hp.head_dim, "gate_buf") ||
            !alloc(cc.k_tmp, mr * n_kv_card * hp.head_dim, "k_tmp") ||
            !alloc(cc.v_tmp, mr * n_kv_card * hp.head_dim, "v_tmp") ||
            !alloc(cc.attn_out, mr * attn_cols, "attn_out") ||
            !alloc(cc.qkv_buf, mr * conv_ch_card, "qkv_buf") ||
            !alloc(cc.z_buf, mr * v_dim_card, "z_buf") ||
            !alloc(cc.ab_buf, mr * 2 * v_head_card, "ab_buf") ||
            !alloc(cc.ffn_g, mr * std::max(n_ff_sh_card, 1), "ffn_g") ||
            !alloc(cc.ffn_u, mr * std::max(n_ff_sh_card, 1), "ffn_u") ||
            !alloc(cc.partial, mr * D, "partial") ||
            !alloc(cc.logits, vb * std::max(vn, 1), "logits") ||
            !alloc(cc.x_q8, mr * q8_row, "x_q8") ||
            !alloc(cc.sh_q8, mr * sh_q8, "sh_q8") ||
            !alloc(cc.w_f16, max_w_f16, "w_f16") ||
            !alloc(cc.a_f16, mr * max_k, "a_f16") ||
            !alloc(cc.attn_part, vb * n_head_card * 32 * (hp.head_dim + 2), "attn_part") ||
            !alloc(cc.gdn_prefill_ws, n_gdn > 0 ? gdn_prefill_ws_floats(k_prefill_chunk, conv_ch_card, v_head_card) : 0, "gdn_prefill_ws") ||
            !alloc(cc.router_logits, mr * n_rl, "router_logits") ||
            !alloc(cc.moe_sel_e, pairs, "moe_sel_e") ||
            !alloc(cc.moe_sel_w, pairs, "moe_sel_w") ||
            !alloc(cc.moe_sh_w, mr, "moe_sh_w") ||
            !alloc(cc.moe_tiles, m_tiles * k_tile_ints, "moe_tiles") ||
            !alloc(cc.moe_tiles_n, 1, "moe_tiles_n") ||
            !alloc(cc.moe_exp_cnt, static_cast<size_t>(hp.n_expert + 1), "moe_exp_cnt") ||
            !alloc(cc.moe_exp_off, static_cast<size_t>(hp.n_expert), "moe_exp_off") ||
            !alloc(cc.moe_grp_tok, pairs, "moe_grp_tok") ||
            !alloc(cc.moe_grp_slot, pairs, "moe_grp_slot") ||
            !alloc(cc.moe_h, std::max(pairs, 2 * mr) * n_ff_card, "moe_h") ||
            !alloc(cc.moe_hq8, pairs * ff_q8, "moe_hq8") ||
            !alloc(cc.moe_y, pairs * D, "moe_y") ||
            !alloc(cc.d_tokens, vb, "d_tokens") ||
            !alloc(cc.d_pos, 1, "d_pos") ||
            !alloc(cc.d_mtp_pos, 1, "d_mtp_pos") ||
            !alloc(cc.d_n_accept, 1, "d_n_accept") ||
            !alloc(cc.d_argmax_id, vb, "d_argmax_id") ||
            !alloc(cc.d_argmax_v, vb, "d_argmax_v") ||
            !alloc(cc.d_prefill_tok, mr + 1, "d_prefill_tok")) {
            return false;
        }
        (void)cudaMemset(cc.moe_tiles_n, 0, sizeof(int32_t));
        (void)cudaMemset(cc.moe_sh_w, 0, mr * sizeof(float));

        cudaEvent_t ev = nullptr;
        if (!cuda_ok(cudaMallocHost(&cc.h_tokens, vb * sizeof(int32_t)), "h_tokens", err) ||
            !cuda_ok(cudaMallocHost(&cc.h_argmax_id, vb * sizeof(int32_t)), "h_argmax_id", err) ||
            !cuda_ok(cudaMallocHost(&cc.h_argmax_v, vb * sizeof(float)), "h_argmax_v", err) ||
            !cuda_ok(cudaMallocHost(&cc.h_moe_cnt, static_cast<size_t>(hp.n_expert + 1) * sizeof(int32_t)), "h_moe_cnt",
                     err) ||
            !cuda_ok(cudaMallocHost(&cc.h_moe_off, static_cast<size_t>(hp.n_expert) * sizeof(int32_t)), "h_moe_off",
                     err) ||
            !cuda_ok(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming), "ev_route", err)) {
            return false;
        }
        cc.ev_route = ev;

        if (n_cards == 2) {
            cc.p2p.slot_stride = static_cast<int32_t>(mr * D);
            cc.p2p.host_staged = host_xchg;
            if (!alloc(cc.p2p.seq_dev, 32, "p2p.seq_dev")) return false;
            (void)cudaMemset(cc.p2p.seq_dev, 0, 32 * sizeof(uint32_t));
            if (host_xchg) {
                void * sb_h = nullptr;
                void * fl_h = nullptr;
                if (!cuda_ok(cudaHostAlloc(&sb_h, 4 * mr * D * sizeof(float), cudaHostAllocPortable | cudaHostAllocMapped),
                             "cudaHostAlloc p2p.send_buf", err)) {
                    return false;
                }
                cc.p2p.send_buf = static_cast<float *>(sb_h);
                if (!cuda_ok(cudaHostAlloc(&fl_h, 2048, cudaHostAllocPortable | cudaHostAllocMapped),
                             "cudaHostAlloc p2p.flag_loc", err)) {
                    return false;
                }
                cc.p2p.flag_loc = static_cast<uint32_t *>(fl_h);
                std::memset(fl_h, 0, 2048);
            } else {
                if (!alloc(cc.p2p.send_buf, 4 * mr * D, "p2p.send_buf")) return false; // 4 slots (see the kernels)
#ifdef FNFL_HIP
                if (!cuda_ok(hipExtMallocWithFlags(reinterpret_cast<void **>(&cc.p2p.flag_loc), 2048,
                                                   hipDeviceMallocUncached),
                             "hipExtMallocWithFlags p2p.flag_loc", err)) {
                    return false;
                }
#else
                if (!alloc(cc.p2p.flag_loc, 512, "p2p.flag_loc")) return false;
#endif
                (void)cudaMemset(cc.p2p.flag_loc, 0, 2048);
            }
        }
        if (!cuda_ok(cudaDeviceSynchronize(), "cudaDeviceSynchronize", err)) return false;
    }

    // Wire the cross-card exchange pointers (host-staged: device views of the peer's mapped host buffers)
    if (n_cards == 2) {
        for (int32_t c = 0; c < 2; ++c) {
            card_ctx & me = cards[c];
            card_ctx & pe = cards[1 - c];
            if (host_xchg) {
                (void)cudaSetDevice(me.device);
                void * pb = nullptr;
                void * pf = nullptr;
                if (!cuda_ok(cudaHostGetDevicePointer(&pb, pe.p2p.send_buf, 0), "cudaHostGetDevicePointer", err) ||
                    !cuda_ok(cudaHostGetDevicePointer(&pf, pe.p2p.flag_loc, 0), "cudaHostGetDevicePointer", err)) {
                    return false;
                }
                me.p2p.peer_buf = static_cast<float *>(pb);
                me.p2p.flag_rem = static_cast<uint32_t *>(pf);
            } else {
                me.p2p.peer_buf = pe.p2p.send_buf;
                me.p2p.flag_rem = pe.p2p.flag_loc;
            }
        }
        if (host_xchg) {
            // the local views too (UVA: the same addresses, but ask the runtime)
            for (int32_t c = 0; c < 2; ++c) {
                card_ctx & me = cards[c];
                (void)cudaSetDevice(me.device);
                void * sb_d = nullptr;
                void * fl_d = nullptr;
                if (!cuda_ok(cudaHostGetDevicePointer(&sb_d, me.p2p.send_buf, 0), "cudaHostGetDevicePointer", err) ||
                    !cuda_ok(cudaHostGetDevicePointer(&fl_d, me.p2p.flag_loc, 0), "cudaHostGetDevicePointer", err)) {
                    return false;
                }
                if (sb_d != me.p2p.send_buf || fl_d != me.p2p.flag_loc) {
                    err = "qwen35moe: mapped host exchange buffers need unified addressing";
                    return false;
                }
            }
        }
    }
    return true;
}

} // namespace fn::qwen35moe
