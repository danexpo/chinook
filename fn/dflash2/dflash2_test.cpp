#include "fn/dflash2/dflash2.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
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

static void cpu_matmul(const std::vector<float> & W_mk, const std::vector<float> & X_nk,
                       std::vector<float> & Y_nm, int M, int N, int K) {
    Y_nm.assign(static_cast<size_t>(N) * M, 0.0f);
    for (int n = 0; n < N; ++n) {
        const float * xn = X_nk.data() + static_cast<size_t>(n) * K;
        float * yn = Y_nm.data() + static_cast<size_t>(n) * M;
        for (int m = 0; m < M; ++m) {
            const float * wm = W_mk.data() + static_cast<size_t>(m) * K;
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

} // namespace

int main(int argc, char ** argv) {
    const std::string model_dir = (argc > 1) ? argv[1] : "/data/localai/models/qwen4-35b-a3b-q8/dflash2";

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

        std::vector<float> xn, adyn, xc, Q, K, V, ao, o_proj_out, oc;
        cpu_rmsnorm(h, st.read_f32(pfx + "input_layernorm.weight"), xn, B, D, cfg.rms_eps);
        cpu_matmul(st.read_f32(pfx + "attention_conv.kernel_projection.weight"), xn, adyn, 512, B, D);
        auto abase = st.read_f32(pfx + "attention_conv.base_kernel");
        cpu_conv(xn, adyn, abase, xc, B, D, cfg.conv_group, 0);

        cpu_matmul(st.read_f32(pfx + "self_attn.q_proj.weight"), xc, Q, NQ * 128, B, D);
        cpu_matmul(k_w, xc, K, NKV * 128, B, D);
        cpu_matmul(v_w, xc, V, NKV * 128, B, D);
        cpu_head_norm_rope(Q, st.read_f32(pfx + "self_attn.q_norm.weight"), B, NQ, N_ctx, cfg.rms_eps, cfg.rope_theta);
        cpu_head_norm_rope(K, kn, B, NKV, N_ctx, cfg.rms_eps, cfg.rope_theta);

        ao.assign(static_cast<size_t>(B) * D, 0.0f);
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
        cpu_matmul(st.read_f32(pfx + "self_attn.o_proj.weight"), ao, o_proj_out, D, B, D);
        cpu_conv(o_proj_out, adyn, abase, oc, B, D, cfg.conv_group, 1);
        for (size_t i = 0; i < h.size(); ++i) h[i] += oc[i];

        std::vector<float> pn, mdyn, mc, gate, up, act, dp, mc2;
        cpu_rmsnorm(h, st.read_f32(pfx + "post_attention_layernorm.weight"), pn, B, D, cfg.rms_eps);
        cpu_matmul(st.read_f32(pfx + "mlp_conv.kernel_projection.weight"), pn, mdyn, 512, B, D);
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

    const bool ok = top16_ok && (rms_h / ref_rms_h < 0.005) && (max_err_h < 0.05) && (max_err_hp < 0.05);
    std::printf("OVERALL: %s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
