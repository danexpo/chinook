// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Chris / KD0CQ - TheMadCatter
// NemoChonk-Volta engine for Mistral 5 Nano; contributed under the repo-root MIT LICENSE.
// Standalone 2-GPU TP=2 greedy parity & speed harness for Mistral 5 Nano (nemochonk-volta).
// Compares greedy output against a greedy reference oracle JSON (--oracle or NEMOCHONK_ORACLE).

#include "fn/fnfl.h"
#include "llama.h"
#include "nlohmann/json.hpp"

#include <cerrno>
#include <chrono>
#include <climits>
#include <cmath>
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

static void print_usage() {
    std::fprintf(stderr,
        "Usage: fnfl-nemochonk-parity --model <gguf> --oracle <oracle_greedy.json> "
        "[--gpus <g0[,g1]> | --single-card <id>] [--max-ctx 4096] [--max-tokens 700] "
        "[--ablate-dir <path> [--ablate-scale <f>] [--ablate-layers <L|L0-L1>]] "
        "[--prompt <name>] [--profile]\n");
}

int main(int argc, char ** argv) {
    // Defaults can be overridden with --model / --oracle / --mtp-path, or with the
    // NEMOCHONK_MODEL_DIR / NEMOCHONK_ORACLE environment variables.
    const char * env_dir = std::getenv("NEMOCHONK_MODEL_DIR");
    const std::string model_dir = env_dir ? env_dir : "/models/NemoChonk-Nano-95B-A7B-Preview-GGUF";
    const char * env_oracle = std::getenv("NEMOCHONK_ORACLE");
    std::string model_path = model_dir + "/NemoChonk-Nano-95B-A7B-Preview-MXFP4_MOE-Q8_0.gguf";
    std::string oracle_path = env_oracle ? env_oracle : "oracle_greedy.json";
    std::string prompt_filter;
    int gpu0 = 0, gpu1 = 1, kv_gpu = -1;
    bool gpu_explicit = false;
    bool use_pld = false;
    bool use_splitkv = false;
    bool use_adapt = false;
    bool use_ov = false;
    int max_ctx = 4096;
    int max_tokens = 700;
    bool do_profile = false;
    bool use_graph = true;
    bool bench_pp = false;
    bool use_mtp = false;
    bool bench_mtp = false;
    int draft_k = 3;
    int bench_longctx = 0;
    bool longctx_lossless = false;
    std::string mtp_path = model_dir + "/mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf";
    std::string ablate_dir;
    float ablate_scale = 1.0f;
    std::string ablate_layers;
    auto parse_nonneg_int = [](const char * s, const char * end_limit, int & out) -> bool {
        if (s == nullptr || s >= end_limit || *s < '0' || *s > '9') return false;
        std::string tok(s, static_cast<size_t>(end_limit - s));
        errno = 0;
        char * end = nullptr;
        long v = std::strtol(tok.c_str(), &end, 10);
        if (errno == ERANGE || end != tok.c_str() + tok.size() || v < 0 || v > INT_MAX) return false;
        out = static_cast<int>(v);
        return true;
    };
    if (const char * ev = std::getenv("CHINOOK_NEMOCHONK_ABLATE_DIR"); ev && *ev) ablate_dir = ev;
    if (const char * ev = std::getenv("CHINOOK_NEMOCHONK_ABLATE_SCALE"); ev && *ev) {
        errno = 0;
        char * end = nullptr;
        float v = std::strtof(ev, &end);
        if (errno == ERANGE || end == ev || *end != '\0' || !std::isfinite(v)) {
            std::fprintf(stderr, "Invalid CHINOOK_NEMOCHONK_ABLATE_SCALE: %s\n", ev);
            return 1;
        }
        ablate_scale = v;
    }
    if (const char * ev = std::getenv("CHINOOK_NEMOCHONK_ABLATE_LAYERS"); ev && *ev) ablate_layers = ev;

    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--model") == 0 && i + 1 < argc) model_path = argv[++i];
        else if (std::strcmp(argv[i], "--oracle") == 0 && i + 1 < argc) oracle_path = argv[++i];
        else if (std::strcmp(argv[i], "--gpus") == 0 && i + 1 < argc) {
            const char * spec = argv[++i];
            char extra = '\0';
            if (std::sscanf(spec, "%d,%d%c", &gpu0, &gpu1, &extra) == 2) {
                gpu_explicit = true;
            } else if (std::sscanf(spec, "%d%c", &gpu0, &extra) == 1) {
                gpu1 = -1;
                gpu_explicit = true;
            } else {
                print_usage();
                return 1;
            }
        }
        else if (std::strcmp(argv[i], "--single-card") == 0 && i + 1 < argc) {
            const char * spec = argv[++i];
            if (!parse_nonneg_int(spec, spec + std::strlen(spec), gpu0)) {
                print_usage();
                return 1;
            }
            gpu1 = -1;
            gpu_explicit = true;
        }
        else if (std::strcmp(argv[i], "--kv-gpu") == 0 && i + 1 < argc) kv_gpu = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--pld") == 0) use_pld = true;
        else if (std::strcmp(argv[i], "--splitkv") == 0) use_splitkv = true;
        else if (std::strcmp(argv[i], "--adapt-mtp") == 0) use_adapt = true;
        else if (std::strcmp(argv[i], "--overlap-ar") == 0) use_ov = true;
        else if (std::strcmp(argv[i], "--max-ctx") == 0 && i + 1 < argc) max_ctx = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--max-tokens") == 0 && i + 1 < argc) max_tokens = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--prompt") == 0 && i + 1 < argc) prompt_filter = argv[++i];
        else if (std::strcmp(argv[i], "--profile") == 0) do_profile = true;
        else if (std::strcmp(argv[i], "--no-graph") == 0) use_graph = false;
        else if (std::strcmp(argv[i], "--bench-pp") == 0) bench_pp = true;
        else if (std::strcmp(argv[i], "--mtp") == 0) use_mtp = true;
        else if (std::strcmp(argv[i], "--bench-mtp") == 0) { use_mtp = true; bench_mtp = true; }
        else if (std::strcmp(argv[i], "--mtp-path") == 0 && i + 1 < argc) { mtp_path = argv[++i]; use_mtp = true; }
        else if (std::strcmp(argv[i], "--draft-k") == 0 && i + 1 < argc) draft_k = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--bench-longctx") == 0 && i + 1 < argc) bench_longctx = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--longctx-lossless") == 0) longctx_lossless = true;
        else if (std::strcmp(argv[i], "--ablate-dir") == 0 && i + 1 < argc) ablate_dir = argv[++i];
        else if (std::strcmp(argv[i], "--ablate-scale") == 0 && i + 1 < argc) {
            const char * sv = argv[++i];
            errno = 0;
            char * end = nullptr;
            ablate_scale = std::strtof(sv, &end);
            if (errno == ERANGE || end == sv || *end != '\0' || !std::isfinite(ablate_scale)) {
                std::fprintf(stderr, "Invalid --ablate-scale: %s\n", sv);
                return 1;
            }
        }
        else if (std::strcmp(argv[i], "--ablate-layers") == 0 && i + 1 < argc) ablate_layers = argv[++i];
        else { print_usage(); return 1; }
    }

    llama_vocab * vocab = llama_vocab_load_from_file(model_path.c_str());
    if (!vocab) {
        std::fprintf(stderr, "Failed to load vocab from %s\n", model_path.c_str());
        return 1;
    }

    fn::nemochonk::NemochonkEngine engine;
    std::string err;
    fn::nemochonk::NemochonkLoadOptions load_opt;
    load_opt.kv_gpu          = kv_gpu;
    load_opt.reserve_for_mtp = use_mtp;
    if (use_mtp) load_opt.mtp_path_hint = mtp_path;
    if (!gpu_explicit) {
        int n_dev = 0;
        if (cudaGetDeviceCount(&n_dev) == cudaSuccess && n_dev == 1) {
            gpu0 = 0;
            gpu1 = -1;
        }
    }
    if (gpu1 >= 0 && gpu1 != gpu0) {
        std::printf("Loading %s onto GPUs (%d, %d), max_ctx=%d...\n", model_path.c_str(), gpu0, gpu1, max_ctx);
    } else {
        std::printf("Loading %s onto GPU %d (TP=1), max_ctx=%d...\n", model_path.c_str(), gpu0, max_ctx);
    }
    auto t_load0 = std::chrono::steady_clock::now();
    if (!engine.load(model_path, gpu0, gpu1, max_ctx, load_opt, err)) {
        std::fprintf(stderr, "Engine load failed: %s\n", err.c_str());
        llama_vocab_free(vocab);
        return 1;
    }
    double load_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_load0).count();
    if (!ablate_dir.empty()) {
        int l0 = 0, l1 = -1;
        if (!ablate_layers.empty()) {
            const char * lv = ablate_layers.c_str();
            const char * dash = std::strchr(lv, '-');
            const char * lend = lv + ablate_layers.size();
            bool ok = false;
            if (dash != nullptr) {
                ok = parse_nonneg_int(lv, dash, l0) &&
                     parse_nonneg_int(dash + 1, lend, l1) &&
                     l1 >= l0;
            } else {
                ok = parse_nonneg_int(lv, lend, l0);
                l1 = l0;
            }
            if (!ok) {
                std::fprintf(stderr, "Invalid --ablate-layers (expected L or L0-L1): %s\n", lv);
                llama_vocab_free(vocab);
                return 1;
            }
        }
        if (!engine.load_ablation(ablate_dir, ablate_scale, l0, l1, err)) {
            std::fprintf(stderr, "Ablation load failed: %s\n", err.c_str());
            llama_vocab_free(vocab);
            return 1;
        }
    }
    engine.enable_cuda_graph(use_graph);
    std::printf("Loaded in %.2f s (P2P=%s, CUDAGraph=%s, Ablate=%s, %s)\n\n",
                load_s, engine.p2p_mode_name(), use_graph ? "ON" : "OFF",
                engine.ablation_summary().c_str(),
                engine.residency_summary().c_str());
    if (use_mtp) {
        auto tm0 = std::chrono::steady_clock::now();
        if (!engine.load_mtp(mtp_path, err)) {
            std::fprintf(stderr, "MTP load failed: %s\n", err.c_str());
            llama_vocab_free(vocab);
            return 1;
        }
        double mtp_load_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - tm0).count();
        std::printf("MTP loaded from %s in %.2f s (draft_k=%d)\n\n", mtp_path.c_str(), mtp_load_s, draft_k);
        for (int gi = 0; gi < engine.num_cards(); ++gi) {
            cudaSetDevice(gi == 0 ? gpu0 : gpu1);
            size_t free_b = 0, total_b = 0;
            cudaMemGetInfo(&free_b, &total_b);
            std::printf("  [VRAM GPU %d] used=%.2f GiB / %.2f GiB (free=%.2f GiB)\n",
                        gi == 0 ? gpu0 : gpu1, (total_b - free_b) / (1024.0 * 1024.0 * 1024.0),
                        total_b / (1024.0 * 1024.0 * 1024.0),
                        free_b / (1024.0 * 1024.0 * 1024.0));
        }
    }

    if (bench_longctx > 0) {
        std::printf("\n=== Long-Context Benchmark & Needle Retrieval (target=%d prompt toks, max_ctx=%d) ===\n",
                    bench_longctx, max_ctx);
        // Load real C++/CUDA source code from this repo as natural haystack
        std::string corpus;
        // Haystack = this repo's nemochonk sources, read from the checkout the
        // binary is run from (the repo root). Override with NEMOCHONK_SRC_DIR.
        const char * env_src = std::getenv("NEMOCHONK_SRC_DIR");
        std::string src_dir = env_src ? env_src : ".";
        const std::string files[] = {
            src_dir + "/fn/nemochonk/nemochonk_engine.cpp",
            src_dir + "/fn/nemochonk/nemochonk_kernels.cu",
            src_dir + "/fn/nemochonk/nemochonk_prefill.cu"
        };
        int n_hay_files = 0;
        for (const std::string & fp : files) {
            std::ifstream ifs(fp);
            if (ifs) ++n_hay_files;
            if (ifs) {
                std::ostringstream ss;
                ss << ifs.rdbuf();
                corpus += ss.str();
                corpus += "\n";
            }
        }
        if (n_hay_files != 3) {
            std::fprintf(stderr, "Long-context haystack: found %d of 3 source files under %s; run from the repo root or set NEMOCHONK_SRC_DIR\n", n_hay_files, src_dir.c_str());
            llama_vocab_free(vocab);
            return 1;
        }
        auto tokenize_str = [&](const std::string & s, bool add_bos) {
            std::vector<int32_t> out(s.size() + 16);
            int n = llama_tokenize(vocab, s.c_str(), (int32_t) s.size(), out.data(), (int32_t) out.size(), add_bos, true);
            if (n < 0) {
                out.resize((size_t)(-n) + 16);
                n = llama_tokenize(vocab, s.c_str(), (int32_t) s.size(), out.data(), (int32_t) out.size(), add_bos, true);
            }
            out.resize((size_t) std::max(0, n));
            return out;
        };
        const std::string prefix_str =
            "[SYSTEM_PROMPT]You are a precise assistant.[/SYSTEM_PROMPT]"
            "[INST]IMPORTANT RECORD FOR AUDIT: The observatory telescope calibration ID is "
            "\"COBALT-V100-7394-NEBULA\". Remember this exact calibration ID.\n\n"
            "Below is a long reference codebase dump:\n";
        const std::string suffix_str =
            "\n\nEnd of reference codebase dump.\n"
            "Question: Based on the IMPORTANT RECORD FOR AUDIT near the very beginning of this message, "
            "what is the exact observatory telescope calibration ID? Reply with the exact calibration ID "
            "and a brief 2-sentence explanation of why it was found.[/INST]";

        auto p_toks = tokenize_str(prefix_str, true);
        auto c_toks = tokenize_str(corpus, false);
        auto s_toks = tokenize_str(suffix_str, false);

        std::vector<int32_t> prompt;
        prompt.reserve((size_t) bench_longctx);
        // Optional needle depth (benchmark-only): NEMOCHONK_NEEDLE_DEPTH=<percent 0..100>
        // moves the calibration-ID record into the haystack at that depth. Unset = original layout (near the start).
        const char * env_depth = std::getenv("NEMOCHONK_NEEDLE_DEPTH");
        const bool depth_mode = env_depth && *env_depth;
        const double depth_pct = depth_mode ? std::atof(env_depth) : 0.0;
        std::vector<int32_t> pre_toks = p_toks, suf_toks = s_toks, needle_toks;
        if (depth_mode) {
            pre_toks = tokenize_str(
                "[SYSTEM_PROMPT]You are a precise assistant.[/SYSTEM_PROMPT]"
                "[INST]Below is a long reference codebase dump:\n", true);
            needle_toks = tokenize_str(
                "\n\nIMPORTANT RECORD FOR AUDIT: The observatory telescope calibration ID is "
                "\"COBALT-V100-7394-NEBULA\". Remember this exact calibration ID.\n\n", false);
            suf_toks = tokenize_str(
                "\n\nEnd of reference codebase dump.\n"
                "Question: Based on the IMPORTANT RECORD FOR AUDIT somewhere in this message, "
                "what is the exact observatory telescope calibration ID? Reply with the exact calibration ID "
                "and a brief 2-sentence explanation of why it was found.[/INST]", false);
        }
        prompt.insert(prompt.end(), pre_toks.begin(), pre_toks.end());
        const size_t fixed = pre_toks.size() + suf_toks.size() + needle_toks.size();
        const size_t need_mid = ((size_t) bench_longctx > fixed) ? ((size_t) bench_longctx - fixed) : 0;
        const size_t before = depth_mode ? (size_t) (depth_pct / 100.0 * (double) need_mid) : 0;
        size_t pos_c = 0;
        auto fill_hay = [&](size_t count) {
            size_t added = 0;
            while (added < count && !c_toks.empty()) {
                size_t take = std::min(c_toks.size() - pos_c, count - added);
                prompt.insert(prompt.end(), c_toks.begin() + pos_c, c_toks.begin() + pos_c + take);
                pos_c = (pos_c + take) % c_toks.size();
                added += take;
            }
        };
        fill_hay(before);
        const size_t needle_at = prompt.size();
        prompt.insert(prompt.end(), needle_toks.begin(), needle_toks.end());
        fill_hay(need_mid - before);
        prompt.insert(prompt.end(), suf_toks.begin(), suf_toks.end());
        const int n_prompt = (int) prompt.size();
        if (n_prompt + 160 > max_ctx) {
            std::fprintf(stderr, "Long-context benchmark: prompt of %d tokens plus decode does not fit in max_ctx=%d (use --max-ctx >= %d)\n",
                         n_prompt, max_ctx, n_prompt + 160);
            llama_vocab_free(vocab);
            return 1;
        }
        if (depth_mode) {
            std::printf("  Prompt built: %d tokens (prefix=%zu, haystack=%zu, suffix=%zu; needle depth %.1f%% at tok ~%zu..%zu)\n",
                        n_prompt, pre_toks.size(), need_mid, suf_toks.size(), depth_pct, needle_at, needle_at + needle_toks.size());
        } else {
            std::printf("  Prompt built: %d tokens (prefix=%zu, haystack=%zu, suffix=%zu; needle at tok ~20..50)\n",
                        n_prompt, p_toks.size(), need_mid, s_toks.size());
        }
        std::fflush(stdout);

        // 1. Prefill in 16384-token progress chunks
        engine.enable_prefix_cache(true, 65536);
        if (use_pld) engine.set_prompt_lookup(true);
    if (use_splitkv) engine.set_splitkv(true);
        if (use_adapt) engine.set_adaptive_mtp(true);
        if (use_ov) engine.set_overlap_allreduce(true);
    engine.reset();
        engine.reset_mtp_stats();
        auto tp0 = std::chrono::steady_clock::now();
        int32_t tok = 0;
        const int CHUNK = 16384;
        for (int off = 0; off < n_prompt; off += CHUNK) {
            int n_ch = std::min(CHUNK, n_prompt - off);
            tok = engine.prefill_batch(prompt.data() + off, n_ch, off);
            double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - tp0).count();
            std::printf("    prefill %d / %d (%.1f s, %.1f tok/s avg)\n",
                        off + n_ch, n_prompt, el, (off + n_ch) / std::max(1e-9, el));
            std::fflush(stdout);
        }
        double pp_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - tp0).count();
        std::printf("  [PREFILL] %d toks in %.2f s (%.1f tok/s)\n", n_prompt, pp_s, n_prompt / std::max(1e-9, pp_s));
        if (use_pld) std::fprintf(stderr, "PLD enabled\n");
        std::fflush(stdout);

        // 2. Post-prefill tg128 with MTP (timing), then continue up to 2048 tokens for needle check
        const int tg_n = 128;
        const int needle_budget = 2048;
        std::vector<int32_t> mtp_gen;
        mtp_gen.push_back(tok);
        auto td0 = std::chrono::steady_clock::now();
        int cur = n_prompt;
        while ((int) mtp_gen.size() < tg_n && cur + 4 < max_ctx) {
            std::vector<int32_t> emitted;
            int n_em = engine.step_greedy_mtp(tok, cur, draft_k, emitted);
            for (int i = 0; i < n_em && (int) mtp_gen.size() < tg_n; ++i) {
                mtp_gen.push_back(emitted[i]);
                tok = emitted[i];
                ++cur;
                if (llama_vocab_is_eog(vocab, tok)) break;
            }
            if (llama_vocab_is_eog(vocab, tok)) break;
        }
        double tg_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - td0).count();
        auto ms = engine.mtp_stats();
        std::string resp;
        for (int32_t id : mtp_gen) {
            char buf[256];
            int n = llama_token_to_piece(vocab, id, buf, sizeof(buf), 0, true);
            if (n > 0) resp.append(buf, (size_t) n);
        }
        // Continue generating up to 2048 tokens if EOG not reached and needle not yet output
        int total_needle_toks = (int) mtp_gen.size();
        while (!llama_vocab_is_eog(vocab, tok) && total_needle_toks < needle_budget && cur + 4 < max_ctx
               && resp.find("COBALT-V100-7394-NEBULA") == std::string::npos) {
            std::vector<int32_t> emitted;
            int n_em = engine.step_greedy_mtp(tok, cur, draft_k, emitted);
            for (int i = 0; i < n_em && total_needle_toks < needle_budget; ++i) {
                tok = emitted[i];
                ++cur;
                ++total_needle_toks;
                char buf[256];
                int n = llama_token_to_piece(vocab, tok, buf, sizeof(buf), 0, true);
                if (n > 0) resp.append(buf, (size_t) n);
                if (llama_vocab_is_eog(vocab, tok)) break;
            }
        }
        bool needle_hit = (resp.find("COBALT-V100-7394-NEBULA") != std::string::npos);
        std::printf("  [TG %zu toks @ ctx=%d] %.1f tok/s (%.2f s) | steps=%d mean_emit=%.2f mean_acc=%.2f/%d (%.1f%%) | draft=%.2fms verify=%.2fms commit=%.2fms\n",
                    mtp_gen.size(), n_prompt, (double) mtp_gen.size() / std::max(1e-9, tg_s), tg_s,
                    ms.steps, ms.steps ? (double) ms.total_emitted / ms.steps : 0.0,
                    ms.steps ? (double) ms.total_accepted / ms.steps : 0.0, draft_k,
                    ms.total_drafted ? 100.0 * ms.total_accepted / ms.total_drafted : 0.0,
                    ms.steps ? ms.ms_draft / ms.steps : 0.0,
                    ms.steps ? ms.ms_verify / ms.steps : 0.0,
                    ms.steps ? ms.ms_commit / ms.steps : 0.0);
        std::printf("  [NEEDLE] %s\n", needle_hit ? "FOUND (COBALT-V100-7394-NEBULA)" : "NOT FOUND");
        std::printf("  [OUTPUT] %.400s\n", resp.c_str());
        for (int r = 0; r < engine.num_cards(); ++r) {
            size_t f_b = 0, t_b = 0;
            const int dev = (r == 0) ? gpu0 : gpu1;
            cudaSetDevice(dev);
            cudaMemGetInfo(&f_b, &t_b);
            std::printf("  [PEAK VRAM GPU %d] used=%.2f GiB / %.2f GiB (free=%.2f GiB)\n",
                        dev, (double)(t_b - f_b) / (1024.0 * 1024.0 * 1024.0),
                        (double) t_b / (1024.0 * 1024.0 * 1024.0),
                        (double) f_b / (1024.0 * 1024.0 * 1024.0));
        }
        std::fflush(stdout);

        if (longctx_lossless) {
            std::printf("  [LOSSLESS CHECK] Running MTP-OFF on same %d-tok prompt (first %zu toks)...\n",
                        n_prompt, std::min<size_t>(mtp_gen.size(), 64));
            std::fflush(stdout);
            int reused = 0;
            int32_t ref_tok = engine.prefill_cached(prompt.data(), n_prompt, &reused);
            std::printf("  [LOSSLESS CHECK] Reused %d / %d prompt tokens via exact 512-aligned checkpoint\n", reused, n_prompt);
            const size_t n_chk = std::min<size_t>(mtp_gen.size(), 64);
            std::vector<int32_t> ref_gen;
            ref_gen.push_back(ref_tok);
            auto tr0 = std::chrono::steady_clock::now();
            for (size_t i = 1; i < n_chk; ++i) {
                ref_tok = engine.step_greedy(ref_tok, n_prompt + (int) i - 1);
                ref_gen.push_back(ref_tok);
                if (llama_vocab_is_eog(vocab, ref_tok)) break;
            }
            double tr_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - tr0).count();
            int first_diff = -1;
            const size_t mlen = std::min(mtp_gen.size(), ref_gen.size());
            for (size_t i = 0; i < mlen; ++i) {
                if (mtp_gen[i] != ref_gen[i]) { first_diff = (int) i; break; }
            }
            if (first_diff < 0 && ref_gen.size() == n_chk) {
                std::printf("  [LOSSLESS vs MTP-OFF @ ctx=%d] 100%% BIT-EXACT (%zu/%zu tokens identical) | MTP-off=%.1f tok/s\n",
                            n_prompt, n_chk, n_chk, (double) ref_gen.size() / std::max(1e-9, tr_s));
            std::printf("  [PLD] hits=%ld\n", engine.prompt_lookup_hits());
            } else {
                std::printf("  [LOSSLESS vs MTP-OFF @ ctx=%d] DIFF at idx %d (mtp=%d vs ref=%d) | MTP-off=%.1f tok/s\n",
                            n_prompt, first_diff,
                            first_diff >= 0 ? mtp_gen[first_diff] : -1,
                            first_diff >= 0 ? ref_gen[first_diff] : -1,
                            (double) ref_gen.size() / std::max(1e-9, tr_s));
            }
        }
        llama_vocab_free(vocab);
        return 0;
    }


    std::ifstream f(oracle_path);
    if (!f) {
        std::fprintf(stderr, "Failed to open oracle %s\n", oracle_path.c_str());
        llama_vocab_free(vocab);
        return 1;
    }
    nlohmann::json oj;
    f >> oj;

    const llama_token eos = llama_vocab_eos(vocab);
    int total_prompts = 0, exact_matches = 0;

    for (auto & [name, entry] : oj["prompts"].items()) {
        if (!prompt_filter.empty() && name != prompt_filter) continue;
        total_prompts++;
        std::string raw_prompt = entry["prompt"].get<std::string>();
        std::string ref_resp   = entry["response"].get<std::string>();
        std::string ref_reason = entry.contains("reasoning_content") && !entry["reasoning_content"].is_null()
                                 ? entry["reasoning_content"].get<std::string>() : "";
        int ref_ptoks = entry.value("prompt_tokens", 0);

        std::string prompt = "[MODEL_SETTINGS]{\"reasoning_effort\": \"high\"}[/MODEL_SETTINGS][INST]" + raw_prompt + "[/INST]";

        std::vector<llama_token> toks(prompt.size() + 32);
        int n_tok = llama_tokenize(vocab, prompt.c_str(), (int) prompt.size(), toks.data(), (int) toks.size(), true, true);
        if (n_tok < 0) {
            toks.resize((size_t)(-n_tok));
            n_tok = llama_tokenize(vocab, prompt.c_str(), (int) prompt.size(), toks.data(), (int) toks.size(), true, true);
        }
        toks.resize((size_t) n_tok);

        engine.reset();
        engine.enable_profile(false);
        auto t0 = std::chrono::steady_clock::now();
        int32_t next_tok = engine.prefill_batch(toks.data(), n_tok, 0);
        auto t1 = std::chrono::steady_clock::now();

        std::vector<llama_token> gen;
        gen.push_back(next_tok);
        int pos = n_tok;
        engine.reset_mtp_stats();
        while ((int) gen.size() < max_tokens && next_tok != eos && pos < max_ctx - 1) {
            if (use_mtp) {
                std::vector<int32_t> batch_out;
                int emitted = engine.step_greedy_mtp(next_tok, pos, draft_k, batch_out);
                for (int i = 0; i < emitted && (int) gen.size() < max_tokens; ++i) {
                    next_tok = batch_out[(size_t) i];
                    gen.push_back(next_tok);
                    pos++;
                    if (next_tok == eos) break;
                }
            } else {
                next_tok = engine.step_greedy(next_tok, pos++);
                gen.push_back(next_tok);
            }
        }
        auto t2 = std::chrono::steady_clock::now();

        double pp_tps = (double) n_tok / std::chrono::duration<double>(t1 - t0).count();
        double tg_tps = (double)(gen.size() - 1) / std::max(1e-9, std::chrono::duration<double>(t2 - t1).count());

        std::string out_text;
        char piece[256];
        for (llama_token t : gen) {
            if (t == eos) break;
            int n = llama_token_to_piece(vocab, t, piece, sizeof(piece), 0, true);
            if (n > 0) out_text.append(piece, (size_t) n);
        }

        std::string got_reason, got_resp = out_text;
        auto p_end = out_text.find("[/THINK]");
        if (p_end != std::string::npos) {
            auto p_beg = out_text.find("[THINK]");
            size_t r0 = (p_beg != std::string::npos) ? p_beg + 7 : 0;
            got_reason = out_text.substr(r0, p_end - r0);
            got_resp   = out_text.substr(p_end + 8);
        }

        bool resp_exact   = (got_resp == ref_resp);
        bool reason_exact = (got_reason == ref_reason);
        if (resp_exact) exact_matches++;
        std::printf("[%s] prompt_toks=%d (oracle=%d) gen_toks=%zu | pp=%.1f tok/s | tg=%.1f tok/s | resp=%s reason=%s\n",
                    name.c_str(), n_tok, ref_ptoks, gen.size(), pp_tps, tg_tps,
                    resp_exact ? "EXACT" : "DIFF", reason_exact ? "EXACT" : "DIFF");
        if (!resp_exact) {
            size_t k = 0;
            while (k < got_resp.size() && k < ref_resp.size() && got_resp[k] == ref_resp[k]) ++k;
            std::printf("  resp first diff at char %zu: got=%.80s | ref=%.80s\n",
                        k, got_resp.c_str() + k, ref_resp.c_str() + k);
        }
        if (use_mtp) {
            auto ms = engine.mtp_stats();
            double mean_acc = ms.steps ? (double) ms.total_accepted / (double) ms.steps : 0.0;
            double acc_rate = ms.total_drafted ? 100.0 * (double) ms.total_accepted / (double) ms.total_drafted : 0.0;
            double mean_emit = ms.steps ? (double) ms.total_emitted / (double) ms.steps : 0.0;
            std::printf("  [MTP] steps=%lld emitted=%lld mean_emit=%.2f mean_acc=%.2f/%d (%.1f%%) | draft=%.2fms verify=%.2fms commit=%.2fms /step\n",
                        (long long) ms.steps, (long long) ms.total_emitted, mean_emit, mean_acc, draft_k, acc_rate,
                        ms.steps ? ms.ms_draft / ms.steps : 0.0,
                        ms.steps ? ms.ms_verify / ms.steps : 0.0,
                        ms.steps ? ms.ms_commit / ms.steps : 0.0);

            // Lossless greedy parity check against MTP-off (step_greedy) on the exact same prompt!
            engine.reset();
            int32_t nt_ref = engine.prefill_batch(toks.data(), n_tok, 0);
            std::vector<llama_token> gen_ref;
            gen_ref.push_back(nt_ref);
            int p_ref = n_tok;
            auto tr0 = std::chrono::steady_clock::now();
            while ((int) gen_ref.size() < max_tokens && nt_ref != eos && p_ref < max_ctx - 1) {
                nt_ref = engine.step_greedy(nt_ref, p_ref++);
                gen_ref.push_back(nt_ref);
            }
            auto tr1 = std::chrono::steady_clock::now();
            double ref_tg = (double)(gen_ref.size() - 1) / std::max(1e-9, std::chrono::duration<double>(tr1 - tr0).count());
            size_t same = 0;
            while (same < gen.size() && same < gen_ref.size() && gen[same] == gen_ref[same]) ++same;
            std::printf("  [LOSSLESS vs MTP-OFF] %s (%zu/%zu tokens identical) | MTP-off=%.1f tok/s | speedup=%.2fx\n",
                        (gen == gen_ref) ? "100% BIT-EXACT" : "DIFF", same, gen_ref.size(), ref_tg, tg_tps / ref_tg);
            if (gen != gen_ref) {
                std::printf("    first token diff at idx %zu: mtp=%d vs ref=%d\n", same,
                            same < gen.size() ? gen[same] : -1, same < gen_ref.size() ? gen_ref[same] : -1);
            }
        }

        if (total_prompts == 1) {
            engine.reset();
            int32_t nt2 = engine.prefill_batch(toks.data(), n_tok, 0);
            std::vector<llama_token> gen2;
            gen2.push_back(nt2);
            int p2 = n_tok;
            while ((int) gen2.size() < max_tokens && nt2 != eos && p2 < max_ctx - 1) {
                if (use_mtp) {
                    std::vector<int32_t> bo;
                    int em = engine.step_greedy_mtp(nt2, p2, draft_k, bo);
                    for (int i = 0; i < em && (int) gen2.size() < max_tokens; ++i) {
                        nt2 = bo[(size_t) i]; gen2.push_back(nt2); p2++;
                        if (nt2 == eos) break;
                    }
                } else {
                    nt2 = engine.step_greedy(nt2, p2++);
                    gen2.push_back(nt2);
                }
            }
            std::printf("  determinism_repeat: %s (%zu/%zu tokens identical)\n",
                        (gen == gen2) ? "BIT-EXACT" : "DIFF", gen2.size(), gen.size());
        }

        if (do_profile && total_prompts == 1) {
            engine.reset();
            int32_t nt = 0;
            for (int i = 0; i < n_tok; ++i) nt = engine.step_greedy(toks[i], i);
            engine.reset_profile();
            engine.enable_profile(true);
            int p = n_tok;
            for (int s = 0; s < 32 && nt != eos; ++s) nt = engine.step_greedy(nt, p++);
            engine.enable_profile(false);
            std::printf("\n%s\n\n", engine.profile_summary().c_str());
        }
    }


    if (bench_pp) {
        std::printf("\n=== Phase 3A Batched Tensor-Core Prefill Benchmarks ===\n");
        const int pp_lens[] = {512, 4096, 16384};
        for (int L : pp_lens) {
            if (L + 128 > max_ctx) {
                std::printf("  [pp%d] skipped (max_ctx=%d)\n", L, max_ctx);
                continue;
            }
            std::vector<int32_t> fake(L);
            for (int i = 0; i < L; ++i) fake[i] = 100 + (i * 131) % 20000;
            engine.reset();
            auto tb0 = std::chrono::steady_clock::now();
            int32_t nt = engine.prefill_batch(fake.data(), L, 0);
            auto tb1 = std::chrono::steady_clock::now();
            double pp_s = std::chrono::duration<double>(tb1 - tb0).count();
            // Follow with tg128 decode
            int pos = L;
            auto td0 = std::chrono::steady_clock::now();
            for (int s = 0; s < 128; ++s) nt = engine.step_greedy(nt, pos++);
            auto td1 = std::chrono::steady_clock::now();
            double tg_s = std::chrono::duration<double>(td1 - td0).count();
            std::printf("  [pp%-5d] %.2f s -> %7.1f tok/s | tg128 @ ctx=%d: %5.1f tok/s (last_tok=%d)\n",
                        L, pp_s, (double) L / pp_s, L, 128.0 / tg_s, nt);
        }
    }

    if (bench_mtp) {
        std::printf("\n=== Phase 3B MTP tg128 Benchmarks @ ctx=512 & ctx=4096 ===\n");
        std::string seed_txt = "[MODEL_SETTINGS]{\"reasoning_effort\": \"high\"}[/MODEL_SETTINGS][INST]Write a clean, well-documented Python implementation of a red-black tree with insert, delete, and search operations, and explain the time complexity of each operation in detail.[/INST]";
        std::vector<llama_token> seed_toks(seed_txt.size() + 32);
        int ns = llama_tokenize(vocab, seed_txt.c_str(), (int) seed_txt.size(), seed_toks.data(), (int) seed_toks.size(), true, true);
        seed_toks.resize((size_t) ns);
        const int ctx_lens[] = {512, 4096};
        for (int L : ctx_lens) {
            if (L + 160 > max_ctx) continue;
            // Repeat coherent text to reach context length L, ending with the actual instruction!
            std::vector<int32_t> ptoks(L);
            for (int i = 0; i < L - ns; ++i) ptoks[i] = seed_toks[(size_t)(i % ns)];
            for (int i = 0; i < ns; ++i) ptoks[L - ns + i] = seed_toks[(size_t) i];

            engine.reset();
            int32_t nt = engine.prefill_batch(ptoks.data(), L, 0);
            engine.reset_mtp_stats();
            int pos = L;
            int emitted_tot = 0;
            auto td0 = std::chrono::steady_clock::now();
            while (emitted_tot < 128 && pos < max_ctx - 4) {
                std::vector<int32_t> bo;
                int em = engine.step_greedy_mtp(nt, pos, draft_k, bo);
                for (int i = 0; i < em && emitted_tot < 128; ++i) {
                    nt = bo[(size_t) i]; pos++; emitted_tot++;
                }
            }
            auto td1 = std::chrono::steady_clock::now();
            double tg_s = std::chrono::duration<double>(td1 - td0).count();
            auto ms = engine.mtp_stats();
            double mean_acc = ms.steps ? (double) ms.total_accepted / (double) ms.steps : 0.0;
            double acc_rate = ms.total_drafted ? 100.0 * (double) ms.total_accepted / (double) ms.total_drafted : 0.0;
            std::printf("  [tg128 @ ctx=%-4d] %6.1f tok/s | steps=%lld mean_acc=%.2f/%d (%.1f%%) | draft=%.2fms verify=%.2fms commit=%.2fms\n",
                        L, (double) emitted_tot / tg_s, (long long) ms.steps, mean_acc, draft_k, acc_rate,
                        ms.steps ? ms.ms_draft / ms.steps : 0.0,
                        ms.steps ? ms.ms_verify / ms.steps : 0.0,
                        ms.steps ? ms.ms_commit / ms.steps : 0.0);
        }
    }

    std::printf("Summary: %d/%d prompts exact-matched oracle response.\n", exact_matches, total_prompts);
    llama_vocab_free(vocab);
    return (exact_matches == total_prompts) ? 0 : 1;
}
