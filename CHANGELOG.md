# Changelog

All notable changes to **Chinook** are documented in this file.
This project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Performance
- **Muse Glimmer decode +9.5% on 2x RX 6900 XT: the DFlash-2 drafter runs only the block rows a draft needs** (`fn/dflash2/dflash2.cu`). A draft now runs its anchor and masks rounded up to the kernels' next row class (8 or 16) instead of the whole 16-row trained block, which averaged about 3 drafts a step. Greedy text is unchanged (6 of 6 prompts); 256-token greedy `69.2 -> 75.8 t/s`, 512-token sampled (`T=1.0`, `top_p 0.95`, `top_k 64`) `60.8 -> 66.6 t/s`. `CHINOOK_DFLASH2_BLOCK_MIN=16` restores the full block. Drafters trained at `block_size` 8 (Qwen4, Qwen3.8) already ran 8 rows and are unaffected.
- **Muse Glimmer prefill +3-6% on ROCm HIP, +14% on a 700-token prompt** (`fn/kernels/common/blas_prefill.cuh`, `fn/muse_glimmer/`). A prefill GEMM too large for the FP16 staging buffer now runs as equal 512-row calls instead of one large tile and a slow remainder (832 + 192 rows at `M = 9984`), and the default prompt chunk on HIP is 1024 rows (was 512): `595 -> 676 t/s` at 700 tokens, `626 -> 647 t/s` at 4K, and `596 -> 633 t/s` at 12K, for 0.2 GiB more VRAM a card. `--fnfl-prompt-chunk 512` restores the old size. Prompt states saved to RAM or disk at the old size are not reused (the ring size is part of their identity): the first turn after the upgrade reads its prompt again. A different chunk size rounds differently, so greedy text can part at a near-tie.
- **Host sampling without a top-k sorts only the candidates it needs** (`fn/runtime/sampling_host.h`, `fn/muse_glimmer/muse_glimmer_engine.cpp`): over a 202,048-token vocabulary `top_p 0.95` takes `5.6 ms` a row (was `13.2`) and `min_p 0.05` takes `1.2 ms` (was `12.4`), with the same pick in every tested row. Applies to the engines that serve `top_k 0`.

### Fixed
- **Two-slot rounds no longer train the single-slot depth controller** (`fn/runtime/runtime.cpp`). A joint round is capped at depth 2, but with `--fnfl-mtp-tau ev` it was recorded as a deeper draft whose last rows all missed, so a conversation drafted too shallow for a while after its neighbour finished. The same holds for a member that leaves the round and verifies alone, including under `--fnfl-hybrid`. Qwen4 on 2x RX 6900 XT with `--fnfl-deterministic` (same text before and after): `192.1 -> 196.3 t/s` over the solo tail, about +8% in its first second.

### Verification and compatibility
- **AMD ROCm HIP (2x RX 6900 XT `gfx1030`):** clean `llama-server` build; `fnfl-adaptive-test`, `fnfl-host-decode-test`, `fnfl-lora-test`, and `fnfl-ple-host-test` pass; single-slot Qwen4 greedy and sampled text identical before and after.
- **NVIDIA CUDA Volta (`sm_70`, 2x Tesla V100 32GB, CUDA 12.9):** clean `llama-server` build; `fnfl-adaptive-test` and `fnfl-host-decode-test` pass; Qwen4 `UD-Q8_K_XL` with `-np 4` gives identical single-slot greedy and sampled text before and after, and identical two-slot text with `--fnfl-deterministic` (solo tail `248.5 -> 251.4 t/s`). Muse Glimmer was not run on CUDA: its 8-row drafts are **experimental** there. The prompt chunk default and the GEMM tiling do not change on CUDA.

## [0.16.1] - 2026-12-21

### Changed
- **Unified `fn::standalone_engine` interface and static `fn::engine_descriptor` registry** (`fn/runtime/engine_iface.{h,cpp}`, `fn/glue/builtin_engines.{h,cpp}`, `fn/glue/fnfl_glue.cpp`, `fn/CMakeLists.txt`) (#52).
  - Migrated all 8 standalone engines (`qwen35`, `qwen35moe`, `gemma4`, `glm4moe`, `bailingmoe3`, `inkling2`, `muse_glimmer`, `nemochonk`) behind `fn::standalone_engine`, replacing 8 per-architecture `std::unique_ptr` members and 15+ repeated `if/else` dispatch chains in `fn/glue/fnfl_glue.cpp` with a single `std::unique_ptr<fn::standalone_engine> ext;` (-545 net lines) while leaving core Qwen4 (`rt` / `split`) and all `fn/<arch>/` hot kernels untouched.
  - Moved Muse Glimmer host-CPU ViT-G/14 vision encoder ownership into `fn::muse_glimmer::engine` behind optional `standalone_engine` vision hooks, with owner-tagged image handles and explicit argument validation.
  - Removed all `#ifdef FNFL_HAVE_NEMOCHONK` dispatch guards from `fn/glue/fnfl_glue.cpp` via `fnfl-nemochonk-stub` (`fn/nemochonk/nemochonk_stub.cpp`), preserving `CHINOOK_PLAN` recognition and load-time refusal on ROCm HIP and non-Volta CUDA builds.
  - Published immutable `std::shared_ptr<const fn::engine_descriptor>` entries in the thread-safe registry with atomic cleanup of superseded aliases/entries on replacement.

### Fixed
- **Zero-flag launches across all single-slot standalone engines:** Running `llama-server -m <model.gguf>` without `-np 1` now auto-clamps unset `-np` (`n_parallel_auto`) to `1` for `qwen35moe`, `gemma4`, `glm4moe`, `bailingmoe3`, `inkling2`, and `muse-glimmer` (previously only `nemochonk` did this). Explicit `-np > 1` is still rejected on single-slot engines (except `qwen35`, which keeps its legacy permissive `-np` behavior).
- **Consistent `CHINOOK_NO_AUTO_DRAFT=1` and hardened sibling GGUF discovery:** Gemma 4 now respects `CHINOOK_NO_AUTO_DRAFT=1`, and `fn::find_sibling_ggufs()` uses isolated `std::error_code` checks plus `std::filesystem::equivalent()` so bare relative filenames, symlinks to the model itself, and dangling symlinks do not cause false matches or abort scans.
- **Fail-loud image rejection on text-only standalone engines:** Passing image inputs to standalone engines without vision support now returns `FNFL_BAD_REQUEST` with a clear error message instead of silently ignoring them.

### Documentation
- Updated `docs/fnfl/engine-registry-plan.md` to document the implemented design and added the new-architecture developer checklist in `docs/fnfl/adding-an-architecture.md` (#52).

### Verification and compatibility
- **Unit and sanitizer checks:** `python3 fn/tools/check-includes.py .` and `fnfl-engine-iface-test` pass under GCC `-Wall -Wextra -Werror` with both `-fsanitize=thread` and `-fsanitize=address,undefined`; `fnfl-host-decode-test` and `fnfl-splice-test` pass on both backends.
- **AMD ROCm HIP (`-DFNFL_HIP=ON`, 2x RX 6900 XT `gfx1030`):** Clean `llama-server` build; byte-for-byte identical `CHINOOK_PLAN`/`CHINOOK_EXPLAIN` output across `qwen35`, `qwen35moe`, `gemma4`, `muse-glimmer`, `nemochonk` (including HIP load refusal), and `qwen4exp`; exact greedy parity verified on `qwen35`, `qwen35moe`, `gemma4`, and `muse-glimmer`, plus end-to-end `muse-glimmer` vision smoke and `fn/tools/check-server-budgets.py` on `qwen35`.
- **NVIDIA CUDA Volta (`sm_70`, 2x Tesla V100 32GB, CUDA 12.9):** Clean `llama-server` and `fnfl-nemochonk-test` build; byte-for-byte identical `CHINOOK_PLAN`/`CHINOOK_EXPLAIN` output for `nemochonk` and `qwen4exp`; exact greedy parity verified on `nemochonk` (zero-flag `-np` auto + sibling MTP) and core `qwen4` (`UD-Q8_K_XL`).

## [0.16.0] - 2026-12-21

### Added
- **Native Mistral 5 Nano (`nemochonk`, 95B-A7B) integration inside unified `llama-server`** (`fn/nemochonk/`, `common/parsers/nemochonk.cpp`, `src/llama-arch.{h,cpp}`, `src/llama-vocab.{h,cpp}`, `fn/glue/fnfl_glue.cpp`) (#51; supersedes #49, core Volta engine contributed under MIT by Chris / KD0CQ - TheMadCatter from `theMadCatter/NemoChonk-Volta`).
  - Registers `LLM_ARCH_NEMOCHONK` (`"nemochonk"`) and linear-time `LLAMA_VOCAB_PRE_TYPE_TEKKEN_NUM3` (`"tekken-num3"`, 2-pass `\p{N}+` + `\p{AFMoE_digits}` splitting; 32,000-digit pre-tokenization runs in `3.75 ms`).
  - Adds dedicated PEG chat, reasoning, and tool-call parser (`common/parsers/nemochonk.cpp`) supporting `[MODEL_SETTINGS]`, `[THINK]...[/THINK]` streaming deltas (including unfinished thinking on length stops), parallel `[TOOL_CALLS]<name>[ARGS]<json>` with whitespace handling and JSON object arguments, and `reasoning_effort` alias normalization (`medium -> high`, `xhigh -> max`, `none/off/minimal -> low` + synthetic `[THINK][/THINK]` consumed outside content).
  - Wraps `fn::nemochonk::NemochonkEngine` in `fn::nemochonk::engine` (`nemochonk_fnfl.{h,cpp}`) with auto-dispatch, zero-flag `-np 1` autoconfig (`n_parallel_auto`), support for both bundled trunk+MTP single GGUFs and separate `--no-mtp` trunk + sibling `mtp-*.gguf` auto-discovery, exact `fn::runtime::host_sampler` distribution matching (`top_k -> top_p -> min_p -> temperature`, including fast unlimited `top_k=0`), `--reasoning-budget` enforcement (including `reasoning_budget=0`), prefill chunk cancellation, `n_tokens=0` prefix replay, GGUF file/shape/quant/MTP validation, non-P2P safe fallback (disables MTP with warning), and fail-loud rejection of `-np > 1`, `--lora`, and image inputs.
  - Auto-enables `CHINOOK_NEMOCHONK` on CUDA builds that include `sm_70` (pinning NemoChonk targets to Volta architectures for clean mixed-arch builds) while cleanly skipping on ROCm HIP (`FNFL_HIP=ON`) and non-Volta CUDA builds. Optional `fnfl-nemochonk-test` and `fnfl-nemochonk-parity` targets remain `EXCLUDE_FROM_ALL`.

### Documentation
- Added native `llama-server` usage, hardware/P2P requirements, and env-var docs in `docs/fnfl/nemochonk.md`, updated `README.md`, and recorded the follow-up `fn::standalone_engine` registry refactor plan in `docs/fnfl/engine-registry-plan.md` (#51).

### Verification and compatibility
- **Mistral 5 Nano (`NemoChonk-Nano-95B-A7B-Preview-MXFP4_MOE-Q8_0.gguf` + `mtp-*-Q8_0.gguf`) on 2x NVIDIA Tesla V100 32GB (CUDA 12.9 `sm_70`, `-c 131072`, `draft_k=3`, P2P ON):**
  - `fnfl-nemochonk-test`: **ALL PASS** (trunk/MTP manifests, MXFP4 LatentMoE, Q8_0 GEMV/GEMM4 bit-exact, DSA MQA, 4 layer types, GDP verify4 rollback).
  - Unified `llama-server` zero-flag verification: **12/12 API checks PASS** (auto-adjusted `n_slots 4 -> 1`, auto-discovered sibling MTP, greedy & sampled `min_p` MTP, `reasoning_effort` normalization, parallel tool calls + `[TOOL_RESULTS]` followup, `reasoning_budget=32` & `0`, unfinished `[THINK]` on length stop, `top_k=0` sampled MTP, SSE streaming, invalid `repeat_penalty=0` HTTP 400).
  - Head-to-head SSE benchmark vs standalone `NemoChonk-Volta` on identical 2x V100 hardware: **100% character-for-character greedy parity** across short math (`133.2 t/s`), C++20 LRU (`108.9 t/s`), 4.7K prefill (`806.8 pp / 117.0 dec`, exact needle recall), and 19.2K prefill (`1,042.2 pp / 112.9 dec`, exact needle recall); default sampled `top_k=40, min_p=0.05` hit `85.5 t/s` (`+5.8%` vs standalone's `80.8 t/s`); unlimited `top_k=0, min_p=0.05` hit `66.3 t/s` with `0.000e+00` max diff vs `host_sampler`.
- **AMD ROCm HIP (`-DFNFL_HIP=ON`) & regression checks:** Clean `llama-server` build (NemoChonk cleanly skipped with clear load-time refusal message), `python3 fn/tools/check-includes.py .`, parser + linear `tekken-num3` regression suite, and `lint-and-hygiene` CI all pass.
- NemoChonk-Volta requires 2x NVIDIA Volta (`sm_70`) GPUs and is currently single-slot (`-np 1`), text-only, and without `--lora`. Non-P2P single-token fallback and bundled single-file GGUF loading are compile/path-verified; physical verification on non-P2P pairs and bundled single-file weights remains **experimental**.

## [0.15.0] - 2026-12-20

### Added
- **Muse Glimmer 1.5 (30B) engine, DFlash-2 (`B=16`, `d_max=15`) speculative decoding, hybrid KV cache, CPU ViT-G/14 vision, and ATEM chat/tool parser** (`fn/muse_glimmer/`, `fn/dflash2/`, `fn/vision/muse_vision.*`, `common/parsers/muse-glimmer.cpp`) (#50).
  - Self-contained TP=2 and TP=1 (`--fnfl-single-card`) Muse Glimmer engine across 21 GGUF quant formats, load-time GGUF LoRA merges, `--fnfl-host-embd`, CUDA/HIP graph capture for `B = 1..16`, posted-flag + batched-load P2P all-reduce, and 8-warp x 2-row LDS-staged Q4_K GEMV/SwiGLU kernels for `B = 5..16`.
  - Hybrid KV cache: FP16 SWA-2048 rings (39 layers) + selectable `fp16` / `q8` (`-ctk q8_0`) / `fwht_q4` (`-ctk q4_1`) Global NoPE KV (13 layers) with 16-byte aligned split-KV partials, batch-invariant splits for exact greedy parity, safe SWA-evicted long-prefix rewind replay, per-slot image identity tracking, and FSB1 v2 RAM / `--fnfl-pc-dir` NVMe state blobs with a 16-token SWA rewind cushion.
  - Native DFlash-2 GGUF loader (`general.architecture == "dflash"`), widened `max_draft_out = 15` (`B=16`), BF16 selector codebooks, GPU greedy selector, `softcap_post` handling, lossless rejection sampling at `T > 0`, adaptive depth control, shared greedy/sampled graph replay, and sanitized slot KV ring persistence.
  - Host-CPU 50-layer ViT-G/14 vision encoder keeping quantized `mmproj` weights in host RAM (0 MiB VRAM) with sparse 32x32 window + global attention, 2D NORM RoPE, 2x2 pixel-shuffle, 3-layer MLP projector, and `vision_embedding_cache` LRU reuse.
  - Drop-in CLI and chat support: registered `LLM_ARCH_MUSE_GLIMMER` and `LLM_ARCH_DFLASH`, added `--spec-type draft-dflash`, per-architecture `--spec-draft-n-max`, `--cache-type-k-swa` / `--cache-type-v-swa`, sibling `dflash-*.gguf` / `mmproj-*.gguf` auto-discovery, ATEM tool-call parser with required/optional parameter rules, Jinja `| unique` array filter, `reasoning_effort: "none"` normalization, and multi-token forced-close tails for `--reasoning-budget`.
- **Runtime `--fnfl-prompt-chunk` flag for VRAM headroom on `qwen4exp`** (`--fnfl-prompt-chunk <N>` / `CHINOOK_PROMPT_CHUNK`, `0` for build default or `512..8192` in multiples of 256) (#48; refs #47, thanks to @hermannroettger-hash). Sizes PF1 staging, PB1 prefill arena, MU1 other-reader lane, and VIS1 vision lane buffers at startup without recompiling (e.g., `4096` frees ~0.49 GiB/card and `2048` frees ~0.74 GiB/card on 2x 16 GiB GPUs), fixes `vision_params::lane_rows[0]` for arbitrary chunk sizes, hashes `prompt_chunk_rows` into FSB1 v2 fingerprints, and adds CPU unit test target `fnfl-prompt-chunk-test`.

### Documentation
- **Refreshed `v0.14.0` README numbers, graphics, hardware matrix, and configuration guide** (#46).

### Verification and compatibility
- **Muse Glimmer 1.5 + DFlash-2 on AMD ROCm HIP (`gfx1030`, 2x RX 6900 XT 16GB, headless):**
  - Target-only TP=2 (`d=0`, 128K Q8 KV): `44.3 t/s` code / `44.4 t/s` prose (`0.48 GiB/card` KV, `7.63 / 7.63 GiB` free).
  - DFlash-2 Q4_K `d=7` / `d=15` / `adaptive+lookup` (128K Q8 KV): `162.5 / 203.0 / 157.5 t/s` code refactor (`205.8 t/s` with Q8_0 drafter); `58.6 / 38.6 / 55.3 t/s` prose; `157.9 t/s` code at 256K FWHT-Q4 KV (`0.50 GiB/card` KV); `101.8 t/s` sampled (`T=1.0, top_p=0.95, top_k=64`).
  - 18K-token NIAH recall passed on both 128K Q8 (`573.5 t/s` prefill) and 256K FWHT-Q4 (`569.9 t/s` prefill); CPU ViT-G/14 vision measured `2.67 s` cold -> `0.38 s` LRU cache hit; NVMe FSB1 v2 cold-restart adoption restored 3,549 cached tokens in `0.691 s` (28 new tokens processed, 100% verbatim match).
  - Live `--fnfl-check-state` regression suite passed for SWA-evicted long-prefix rewind, greedy/sampled graph switching, alternating identical-grid images, and `enable_thinking=false` + `tool_choice=required` ATEM tool calls.
- **Muse Glimmer 1.5 + DFlash-2 on NVIDIA CUDA 12.9 (`sm_70`, Tesla V100 32GB, TP=2 and TP=1):**
  - 100% verbatim greedy parity across `TP=2 target == TP=2 DFlash-2 d=15 == TP=2 DFlash-2 d=7`: target-only `46.2 t/s` (code & math), DFlash-2 Q4_K `d=15` up to `82.2 t/s` math (16K FP16), `80.5 t/s` (128K Q8), and `91.6 t/s` math / `59.6 t/s` code `T=1.0` (256K FWHT-Q4); single-card TP=1 (`--fnfl-single-card 0`, no `--fnfl-host-embd`) reached `54.6 t/s` math / `40.6 t/s` code `T=1.0`.
  - Full CUDA TP=2 regression suite (including `0.702 s` NVMe FSB1 v2 restart adoption) and `compute-sanitizer --tool memcheck` at `B=16` (`d=15`) passed with 0 errors.
- **Unit & boundary checks:** `fnfl-host-decode-test`, `fnfl-lora-test`, `fnfl-symbolic-draft-test`, `fnfl-vision-cache-test`, `python3 fn/tools/check-includes.py .`, and `lint-and-hygiene` CI all pass.
- Physical runtime verification on NVIDIA Pascal (`sm_61` Tesla P40 24 GB and GTX 1080 Ti for Muse Glimmer), Turing/Ampere/Ada (`sm_75..sm_89`), and AMD RDNA3/3.5/4 (`gfx11xx`/`gfx12xx`) remains **experimental**.

## [0.14.0] - 2026-12-14

### Added
- **Native in-place BF16 PLE tables and `--fnfl-ple-gguf` override** (#41). Reads lossless BF16 PLE tables directly in-place via mmap without load-time re-quantization and allows pointing `--fnfl-ple-gguf` at an external BF16 PLE shard alongside a quantized Qwen4 trunk.
- **Hardened FSB1 v2 prompt-cache fingerprints, exact metrics, and opt-in same-host NVMe restart persistence** (`--fnfl-pc-dir <DIR>` / `CHINOOK_PC_DIR`, `--fnfl-pc-disk-gb <GB>` / `CHINOOK_PC_DISK_GB`) (#42). Adds 256-bit SHA-256 `engine_fp` + 128-bit prefix checks (`FNV-1a` + `XXH64`), exact `uint64` `llamacpp:fnfl_pc_*` Prometheus counters, bounded zero-copy async NVMe writes, lock-free eviction, header-before-XXH64 validation, process-lifetime verification cache, and automatic quarantine + fallback on mismatch or corruption.
- **Host-RAM LRU embedding cache for `--fnfl-vision-host`** (`--fnfl-vision-host-cache-mb <MB>` / `CHINOOK_VISION_HOST_CACHE_MB`, range `0..16384`, default `1024`, `0` disables) (#45). Caches merged `[nx * ny][out_width]` F32 image embeddings in host RAM (0 B VRAM) keyed by a 128-bit content digest (encoded-bytes digest + normalized patch-row hash) and token geometry `(nx, ny)`, preserving exact stream ordering across direct hits, multi-image cached chunks, queued hits behind uncached images, and duplicate images within one prompt. Adds CPU unit test target `fnfl-vision-cache-test`.

### Fixed
- **HIP QSA prompt scorer scratch growth and VGPR spills** (`fn/kernels/qsa/qsa.cu`) (#44, closes #36; thanks to @hermannroettger-hash for the `HSA_SCRATCH_SINGLE_LIMIT` root-cause analysis). Streams `q16` per k-step with `#pragma unroll 2` on HIP instead of holding `af[16]` across a 16x-unrolled emulated `mma884` loop, dropping `.private_segment_fixed_size` from `2,000 B` (`> 1,792 B` `HSA_SCRATCH_SINGLE_LIMIT`) to `20 B` and `.vgpr_spill_count` from `599` to `0` (`109` VGPRs), eliminating growing per-grid scratch VRAM spikes during prefill while keeping CUDA bit-for-bit unchanged.
- **Decoupled 6-gram `lookup_cap` from `--fnfl-symbolic-draft`** (`fn/runtime/runtime.cpp`) (#43). Keeps regular 6-gram lookup at `model::draft_max_steps` (`4`, `B=5` verify) when `--fnfl-symbolic-draft` is active without DFlash2, preventing ~20 t/s regressions on regular traffic while keeping `W<=7` proposals intact for symbolic refactors.

### Verification and compatibility
- **HIP QSA prompt scorer (`#44`, dual RX 6900 XT `gfx1030`, ROCm 7.2.4):** 62-step growing-grid sweep (`4K..128K`, `rows=2048`) dropped peak VRAM growth from `+72 MiB` spike (`+18 MiB` retained) to `+13 MiB` flat, cut `qsp_select` total GPU time from `3,458.96 ms` to `828.03 ms` (`4.18x` faster), and matched baseline output checksums (`209bbe98f1bfa514`) 100% bit-exact.
- **Host vision embedding cache (`#45`):** `fnfl-vision-cache-test` passed 22/22 under ASan/UBSan and Release builds on both ROCm HIP (`gfx1030`) and CUDA 12.9 (`sm_70`). Live dual RX 6900 XT `Qwen4-35B-A3B` + `mmproj-BF16.gguf` (`--fnfl-vision-host`, `640x480` images) reduced repeated image embeds from `1,744-1,858 ms` CPU encode to `0.3-3.0 ms` cache-hit upload with 100% bit-exact greedy parity across direct hits, duplicate-in-prompt hits, and multi-image cached chunks.
- **FSB1 v2 + NVMe persistence (`#42`):** `state-blob-test` (10/10), `cartridge-store-test` (4/4), and `fnfl-cartridge-test` (15/15) passed under ASan/UBSan; live dual RX 6900 XT 4-stage verification measured `88.2 ms` cold-restart NVMe restore at 7.9K tokens (`0.36 s` vs `2.94 s` wall), 100% bit-exact parity after corruption quarantine, and fail-safe rejection on quantization/format mismatch.
- **Native BF16 PLE (`#41`):** Verified live on dual RX 6900 XT (`gfx1030`) against `IQ4_NL` PLE baseline.
- Physical runtime verification on NVIDIA Pascal (`sm_61` Tesla P40 24 GB), Turing/Ampere/Ada (`sm_75..sm_89`), and AMD RDNA3/3.5/4 (`gfx11xx`/`gfx12xx`) remains **experimental**.

## [0.13.0] - 2026-12-13

### Added
- **Opt-in bit-exact `W<=7` CPU symbolic refactor drafter** (`--fnfl-symbolic-draft` / `CHINOOK_SYMBOLIC_DRAFT=1`, default OFF) (#37). Infers mechanical code refactors (symbol renames, member/declared field renames, parameter additions with wrapper propagation, and parameter reorders) strictly from the prompt source and committed output prefix, running ahead of `--fnfl-lookup` and MTP on single-slot `B<=8` decode verify with automatic anti-false-positive disengagement and O(1) amortized incremental line/fence scanning. Includes CPU test target `fnfl-symbolic-draft-test` (22 mechanical + 24 negative-control cases).
- **Opt-in `SYM_INT8` certified exact 16-subset QSA block selection** (`--fnfl-qsa-cert` / `CHINOOK_QSA_CERT=1`, default OFF) (#39). Stores tiled `SYM_INT8` coarse summaries (`132 B/block`, 3.88x smaller than FP32) via a fused epilogue in `summary_update_kernel` / `summary_update_lanes_kernel` and runs a graph-safe 4-pass certified rejection pipeline (`cert_coarse_kernel`, two-level tile-pruned `cert_seed_filter_kernel`, `cert_exact_score_kernel`, `cert_select_kernel`) with automatic device-side FP32 fallback on degenerate/tied inputs and zero VRAM/graph overhead when disabled. Adds opt-in graph-safe real-key capture (`CHINOOK_QSA_DUMP_PATH`, `QSD1` format), standalone `fnfl-qsa-bench`, and CPU test target `fnfl-qsa-cert-cpu-test`.
- **Configurable vision request limits** (`--fnfl-max-images <N>`, range `1..1024`, default `16`, env `CHINOOK_MAX_IMAGES`; `--fnfl-max-image-body-mb <MB>`, range `0..4096`, default `0` = auto capped at `512 MiB`, env `CHINOOK_MAX_IMAGE_BODY_MB`) (#40). Defaults preserve the exact previous 16-image / ~415 MiB behavior while allowing long vision/agent sessions without local patches.

### Fixed
- Decoupled shared-expert quad-reduction from `gu_red_bufs` in `fn/kernels/experts/experts_gu.cuh` so HIP, Pascal, and Turing (`FNFL_SMEM_64K`) use the same reduction order across all `B=1..8`, preserving bitwise greedy `B`-invariance on RDNA2 (#37).
- Extended 64 KiB single-buffered reduction and launch guards in `experts_gu.cuh` to `FNFL_SMEM_64K` (Turing `sm_75`), added per-layer format clamping (`fn::experts::gate_up_max_rows()`), and guarded split `draft_catchup` (`rows=6..8`) carry re-snapshots in `fn/runtime/target.cpp` (#37).

### Verification and compatibility
- **Symbolic drafter (`--fnfl-symbolic-draft`, #37):** 12/12 (100%) SHA-256 bit-exact parity against baseline on both dual Radeon RX 6900 XT (ROCm HIP `gfx1030`: mechanical aggregate `321.2 -> 455.6 t/s`, `1.42x`, control `1.01x`) and dual Tesla V100 (CUDA `sm_70`), plus `fnfl-symbolic-draft-test` (46/46), `fnfl-adaptive-test` (1666/0), and `fnfl-host-decode-test` passing on both toolchains.
- **Certified `SYM_INT8` QSA (`--fnfl-qsa-cert`, #39):** `fnfl-drive qa-test 0` passed 27/27 cases (0 failed checks) on Tesla V100 (`sm_70`) and `fnfl-qsa-cert-cpu-test` passed on both HIP and CUDA. Live `fnfl-qsa-bench` measured 0 top-512 mismatches across all synthetic cases and captured real Qwen4 Layer-3 63K `B=5` fixtures (95.46% rejection): RX 6900 XT `aniso_1M_B1` `2.54x` (`319.4 -> 125.6 us`), `aniso_1M_B3` `1.83x`, `aniso_256K_B1` `1.67x`; Tesla V100 `aniso_1M_B1` `1.37x` (`192.3 -> 140.8 us`), `aniso_256K_B1` `0.99x`.
- **Vision request limits (#40):** Verified CLI `--help`, out-of-range rejection, CLI and env-var parsing, and live `llama-server` startup logging (`--fnfl-max-images 128, HTTP body limit 512.0 MiB`) on both HIP and CUDA.
- Turing (`sm_75`) and Pascal (`sm_61`) `B=6..8` guards are **experimental** (compile/guard-verified; runtime tested on `sm_70` and `gfx1030`).

## [0.12.0] - 2026-12-13

### Added
- Opt-in compile-time MoE routed top-k for Qwen4 (`-DFNFL_QWEN4_TOPK=<1..16>`, default `8`, Volta `sm_70` only when above `8`) and runtime Watch Your Norms Eq. 4 routing rescale (`--fnfl-route-norm-k <N>`, default `0` off) (#33, contributed by @theMadCatter). When `--fnfl-route-norm-k` is set (for example `8` on a `k=16` build), routed expert weights are normalized by the sum of the top-N probabilities instead of all K so primary experts stay at their trained scale while extra experts mix in cleanly. With the default `FNFL_QWEN4_TOPK=8` and flag off, compiled decode and prefill router paths match `v0.11.0` bit-for-bit.
- Added standalone GPU numerical and metadata tests (`fn/kernels/dense/route_norm_test.cu`, `fn/kernels/dense/route_prefill_test.cu`, `fn/kernels/experts/meta_test.cu`) and parameterized `fn/xchg/xchg2_test.cpp` route widths by `fn::n_expert_used`.

### Fixed
- Fixed 2-GPU CUDA graph launch deadlocks under `compute-sanitizer` and launch-blocking env vars (`CUDA_LAUNCH_BLOCKING`, `HIP_LAUNCH_BLOCKING`, `FNFL_PARALLEL_GRAPH_LAUNCH`) by launching card 0 and card 1 graphs concurrently from two host threads when a blocking launch environment is detected (`fn/runtime/graph_launch.h`). Normal production launches remain single-threaded with zero thread overhead.
- Fixed tight KV pool serialization in `tu_kv_can_admit` (`tools/server/server-tu.h`) by capping the per-writer spare-page reserve at `max(0, total_pages - n_slots)`, allowing configurations like `-np 2 -c 32768` (2 pages) to overlap 1-page requests in joint decode while keeping full headroom on larger pools.
- Added cross-backend and safety guards across extended top-k paths: HIP-compatible `__builtin_trap()`, Flash-Next (`k=10`) expert-cache and 4-lane fused gate/up preservation, upfront row-limit checks, DFlash2 graph capture and adaptive depth clamping to `fn::experts::max_rows`, canonical decimal `FNFL_QWEN4_TOPK` validation (`1..16`), and fail-loud rejection of `--fnfl-route-norm-k` on non-core model architectures and split-layer runs.

### Verification and compatibility
- On dual Tesla V100 (`sm_70`, `-DFNFL_QWEN4_TOPK=16`), `route_norm_test`, `route_prefill_test` (`0.000e+00` max diff), `meta_test` (`4000/4000` across `B=1..5`), `fnfl-splice-test`, and `fnfl-host-decode-test` passed with 0 errors under `compute-sanitizer --tool memcheck`. Live 2-GPU Q8_K_XL runs under `compute-sanitizer --tool memcheck` with default CUDA graphs (`--fnfl-route-norm-k 8 --fnfl-spec-d 4 -np 2 -c 32768`) overlapped both slots in joint decode (18 joint rounds, 451 graph nodes per card) with 0 errors.
- Contributor 40-prompt eval on Qwen4-35B-A3B: Q8_0 on dual V100 improved from 29/40 at stock `k=8` to 36/40 at `k=16` with Eq. 4 (code 11/16 to 15/16), while `k=24` regressed to 25/40; Q4_K_M on single V100 was flat at 31/40 vs 31/40.
- On dual Radeon RX 6900 XT (ROCm HIP `gfx1030`, `k=8`), full `llama-server` builds for Qwen4 and Flash-Next Coder, `fnfl-splice-test`, `fnfl-host-decode-test`, router/meta GPU tests, CLI rejection checks, and live Qwen4 smoke tests passed.
- Extended test-time top-k (`FNFL_QWEN4_TOPK > 8`) is **experimental**: it is supported only on NVIDIA Volta (`sm_70`) resident builds, caps speculative verify/decode to 5 rows (`spec_d <= 4`), disables expert-cache mode when `max_slots > 64`, and falls back from 4-lane fused gate/up to per-lane when 4 slots decode together.

## [0.11.0] - 2026-12-12

### Added
- Qwen4 supports up to 1,048,576 context positions per slot with 18-bit block selection (#32). Available context still depends on memory and the model configuration.

### Fixed
- Standalone engines apply top-k, top-p and min-p before temperature. A zero top-p keeps the highest logit, ties favour the lower token ID, and disabling top-k allows the full vocabulary.
- Cache-only requests finish after prefill with zero generated tokens. Standalone engines can return one token when the prompt leaves exactly one context position free.
- Split mode rejects load-time LoRA adapters because the follower cannot apply them.
- The context surgery test now reports GPU setup failures through its exit status.
- Prefix checks include retained tokens that need replay after a rewind. This prevents a false HTTP 500 with `--fnfl-check-state`.
- Sampler and state replay tests now cover all eight verification rows and use the configured model dimensions.
- The DFlash2 test uses the checkpoint's convolution and attention dimensions and models FP16 projection inputs in its CPU reference.

### Performance
- Long prompts use a per-slot n-gram index. Standalone engines update penalty counts incrementally and roll back speculative tokens after each verification row.
- Dense Qwen3.5 and Qwen3.8 skip bundled MTP weights, KV storage and scratch buffers when drafting is disabled or only DFlash2 is active.

### Verification and compatibility
- Across dual Tesla V100 and dual Radeon RX 6900 XT systems, all 72 greedy comparisons produced identical tokens against the pre-fix build at `cbb422e9`. The standalone Qwen sampler passed 576 of 576 synthetic probability checks, up from 353. These checks measure adherence to sampling settings. Answer quality was not evaluated.
- With full-history penalties and 512-token prompts on the V100 pair, median sampled decode rose from 66.64 to 71.62 tokens/s for Qwen3.8-27B MTP and from 87.35 to 97.00 tokens/s for Qwen3.6-35B-A3B. Each comparison used three prompts with 128 output tokens. The 27B model used 568 to 573 MiB less VRAM with drafting disabled and 304 MiB less with DFlash2 across both cards.
- Seeded results can change after upgrading. The six sampled Radeon comparisons produced different tokens, so those timings are excluded from the speed claims.
- Full 1M-token generation, production GLM-4 MoE checkpoints and hardware outside the two tested GPU configurations remain **experimental** for this release. The 27B DFlash2 FP16 reference test on V100 exceeded the 0.05 hidden-state tolerance (0.052426), although the top 16 selections and end-to-end greedy tokens matched. Q8 checkpoint parity against the unquantized reference remains unverified.

## [0.10.0] - 2026-12-11

### Added
- **Load-time GGUF LoRA adapter merging (`--lora` / `--lora-scaled`, multi-adapter stacking) (`fn/borrowed/lora_merge.{h,cpp}`, `fn/loader/`, `fn/qwen35/`, `fn/inkling2/`, `fn/gemma4/`, `fn/qwen35moe/`, `fn/glue/`, `tools/server/`):**
  - Added a shared CPU GGUF v3 LoRA parser and merger (`fnfl_lora_set` in `fn/borrowed/`) supporting standard `adapter.type = "lora"` adapters (`F32`/`F16`/`BF16`), optional `adapter.lora.alpha` (`eff_scale = alpha ? scale * alpha / rank : scale`), multiple stacked adapters (overlapping and disjoint targets), 2D/3D expert weights, `token_embd.weight` orientation, merged GGUF row splits (`split_target_rows`), multi-threaded merging, and streaming block-aligned 2D slice merging (`merge_2d_slice`).
  - Wired `--lora` and `--lora-scaled` across `tools/server/server-context.cpp`, `fn/glue/fnfl_glue.cpp` (logging `lora=` in `CHINOOK_PLAN`), the core `qwen4exp` loader (`fn/loader/loader.cpp`, supporting both split and merged GGUF tensor names and including adapter stamps in `source_fingerprint()` for `--hash-cache`), `qwen35` (streaming per-slice upload with ~60 MiB peak extra host RAM and `host_embd` support), `inkling2` / `inkling2_loop`, `gemma4`, and `qwen35moe`.
  - Enforced fail-loud validation: refuses `--lora-init-without-apply`, runtime `/lora-adapters` HTTP endpoints, ALoRA (`adapter.alora.invocation_tokens`), architecture mismatches, non-finite scale/alpha, quantized LoRA tensors, `.scale`-bearing targets, shape mismatches, missing/unused targets, and unwired engines (`glm4moe`, `bailingmoe3`). Automatically promotes imatrix-required base tensors to `Q8_0` in standalone engines when merged.
  - Added CPU unit test target `fnfl-lora-test` (`fn/borrowed/lora_merge_test.cpp`, wired into `fn/CMakeLists.txt` and `tools/install.sh`) covering refusals, `(alpha / r) * scale` math, stacking, 3D experts, `token_embd.weight`, `split_target_rows`, quantize-merge-requantize accuracy, and `merge_2d_slice` bitwise identity.
  - Verified live on NVIDIA CUDA (`2x Tesla V100 32GB`, `sm_70`, CUDA 12.9): `Qwen4-35B-A3B-UD-Q8_K_XL` + MTP `Q8_0` with real Pi LoRAs (`harness-hub/Qwen4-35B-A3B-pi-adapted`, `AtomicChat/Qwen4-35B-A3B-Pi-LoRA`, and stacked `--lora-scaled` overlapping `blk.39`) merged in `0.03-0.64 s`, achieved `267/267` and `311/311` exact greedy parity vs stock CUDA `llama-server`, preserved identical VRAM (`17.959/17.957 GiB/card`), and decoded at `247.6-368.8 t/s` vs `62.8-65.9 t/s` on stock (zero regression vs `292.5-312.2 t/s` base).
  - Verified live on AMD ROCm HIP (`2x RX 6900 XT`, `gfx1030`): `Qwen3.8-27B-UD-Q5_K_XL` + 305 MB 512-tensor Pi LoRA (`158/158` and `295/295` exact greedy match vs stock, `28.6 t/s` vs `28.6 t/s` base, `103.0 / 48.3 t/s` with DFlash2 bitwise identical to draft-off), `Inkling-2-Mini` + 96-pair LoRA (`105/105` and `206/206` exact match at scale 2.5, `53.2 / 85.7 t/s`), and `Qwen4-35B-A3B-UD-Q4_K_XL` + MTP (`199.3-213.5 t/s`, `247/247` exact match on prompt 0, plus merged-name `attn_qkv_gate.weight` split verification). All self-tests (`check-includes.py`, `fnfl-lora-test` 5/0, `fnfl-adaptive-test` 1666/0, `fnfl-safety state-blob-test` PASS) passed on both HIP and CUDA.
  - **Experimental note:** Load-time LoRA merging on `gemma4` and `qwen35moe` (wired via the shared merger, not yet GPU-tested on live adapters), as well as physical runtime execution on NVIDIA Pascal (`sm_61`), Tesla P40 24 GB, Turing/Ampere/Ada (`sm_75`..`sm_89`), and AMD RDNA3/3.5/4 (`gfx11xx`/`gfx12xx`), remain **experimental**.

## [0.9.4] - 2026-12-10

### Added & Improved
- **`--spec-type none` / `--fnfl-spec-d 0` draft-off support, skipped MTP weight loading, and load-time format conversion logs (`common/arg.cpp`, `fn/glue/fnfl_glue.cpp`, `fn/loader/`, `fn/model/`, `fn/runtime/runtime.cpp`, standalone engines; PR #29, Issue #4):**
  - Wired `--spec-type none` and `--fnfl-spec-d 0` to cleanly disable speculative drafting (`spec_d=0 (off)`, `adaptive_d=off`, auto `lookup=0`, auto `-md` skipped, core `draft off` running direct `t.generate()`, and standalone engines skipping bundled MTP / DFlash2 / DSpark / assistant drafting).
  - Skipped loading, converting, repacking, and VRAM-allocating the MTP draft block (`blk.<n_layer>`, including `blk.40` routed experts and separate `-md` MTP files) in `fn/loader/loader.cpp` and `core_device_estimate()` when MTP drafting is disabled (`--spec-type none`, `--fnfl-spec-d 0`, or DFlash2-only without `--fnfl-hybrid`). Saves ~323-440 MiB/card in weight VRAM plus ~32 MiB/card in capture graphs (~710-944 MiB total across two cards) and logs `MTP draft weights: skipped (drafting off)`.
  - Added `fn::loader::conversion_lines()` printing explicit `FNFL: load conversions (target / draft blk.<N>): <src> -> <dst> (K tensors)` summaries at startup for non-PLE tensor conversions (such as `IQ1_S`/`IQ2_*`/`IQ3_XXS` -> `Q8_0` and `blk.40` `Q4_K`/`Q5_K` -> `Q8_0`), and updated `draft_expert_line()` to report actual load-time draft expert conversions instead of labeling converted tensors `(the draft file's)`.
  - Verified live on AMD ROCm HIP (`2x RX 6900 XT`, `gfx1030`): `Qwen4-35B-A3B-UD-Q4_K_XL` default MTP (`199.1 t/s`, `12.389/12.386 GiB` weights, `1.676/1.678 GiB` free) vs `--spec-type none` (`120.7 t/s`, `12.074/12.074 GiB` weights, `1.992/1.990 GiB` free, `+323 MiB/card` free before graphs, `-32 MiB/card` graphs, `draft blk.40` skipped) produced 100% bit-exact SHA-256 greedy parity; `Inkling-2-Mini` `--spec-type none` skipped auto-DSpark cleanly (`54.4 t/s`, `md=off`, `lookup=0`, `graphs=on`); unit tests (`fnfl-adaptive-test` 1666/0, `fnfl-safety state-blob-test` PASS) and CUDA 12.9 `sm_70` / `sm_61` (`-DFNFL_PASCAL=1`) compile checks passed.
  - Community-verified on 2x GTX 1080 Ti (`sm_61`, CUDA 12.9, `Qwen4-35B-A3B-GSQ-RCO-Q2_K_XL`): `--spec-type none`, `--fnfl-spec-d 0`, `load conversions` lines, and 100% bit-exact greedy parity between MTP on and MTP off with `--fnfl-deterministic` (`92/93 t/s` vs `63/59.6 t/s`, 12/12 short and 9/9 long).
  - **Experimental note:** Skipping `blk.<n_layer>` loading when drafting is off on physical NVIDIA Pascal (`sm_61`) / Volta (`sm_70`), as well as physical runtime execution on NVIDIA Tesla P40 24 GB, Turing/Ampere/Ada (`sm_75`..`sm_89`), and AMD RDNA3/3.5/4 (`gfx11xx`/`gfx12xx`), remain **experimental**.

## [0.9.3] - 2026-12-10

### Fixed & Improved
- **`inkling2` per-card DSpark reserve & right-sized auto LRU cache (`fn/inkling2/inkling2_types.h`, `fn/inkling2/inkling2_engine.cpp`, `fn/inkling2/inkling2_loader.cpp`; PR #28):**
  - Split `draft_reserve_mib` out of `reserve_mib` and applied it to card 0 only (`max(384, file_mib + 256)` instead of adding `file_mib + 512` on top of the existing `768 MiB` reserve across every GPU), stopping tight dual-GPU setups (such as 2x 11 GB GPUs with auto-discovered DSpark) from unnecessarily spilling experts to host RAM.
  - Computed per-card expert budgets (`free_c`, `exp_budget_c`, `cache_bytes_c`) and capped auto `FNFL_INK_EXP_CACHE_MIB` to `min(2048 MiB, exp_budget_c / 2, max(256 MiB, overflow))` so cards that fit stay 100% VRAM-resident with decode graphs enabled and small overflows do not evict a full 2 GiB of static experts per card.
  - Verified on 2x RX 6900 XT (`gfx1030`, ROCm HIP) at `--fnfl-device-cap-mib 11160` (`10.9 GiB`, `-c 32768`, `Inkling-2-Mini NVFP4` + `dspark-Q8_0`): eliminated `4.21 GiB` of host-expert spill (`0.00 GiB` host, `graphs=on`), lifting short decode `+21.0%` (`67.7 -> 81.9 t/s`), 4.3K prefill `+39.8%` (`452.4 -> 632.6 t/s`), and 4.3K decode `+10.0%` (`97.1 -> 106.8 t/s`) with 100% bit-exact greedy parity; also verified tight asymmetric overflow (`--fnfl-device-cap-mib 10240`, `6.76/7.93 GiB` weights, `694/253 MiB` per-card LRU caches, 100% exact parity), unit tests (`fnfl-adaptive-test` 1666/0, `fnfl-safety state-blob-test` PASS), and CUDA 12.9 `sm_70` / `sm_61` (`-DFNFL_PASCAL=1`) compilation.

### Documentation
- **NVIDIA Pascal GP102 (`sm_61`) live verification & `inkling2` host-spill note (`README.md`, Issue #3; PR #28):**
  - Recorded community-verified live `sm_61` results on 2x GTX 1080 Ti (10.9 GiB each, CUDA 12.9, `-DFNFL_PASCAL=ON`) across `qwen4exp`, `gemma4` (+ MTP), `qwen35` (27B & 2B, including opt-in `FNFL_PASCAL_SGEMM=1` +8.5% dense prefill), and `inkling2` (`Inkling-2-Mini-UD-IQ4_XS` `Q5_0`/`NVFP4`/`IQ4_NL` + DSpark), while keeping physical Tesla P40 24 GB runs noted as pending.
  - Documented the `inkling2` single-card host-expert spill prefill caveat (~3 t/s on 4K prompts on 11 GB GPUs) and updated the `README.md` release badge to `v0.9.3`.
  - **Experimental note:** Physical runtime execution on NVIDIA Tesla P40 24 GB, Turing/Ampere/Ada (`sm_75`..`sm_89`), and AMD RDNA3/3.5/4 (`gfx11xx`/`gfx12xx`), plus `inkling2` per-card DSpark reserve tuning on physical Pascal `sm_61`, remain **experimental**.

## [0.9.2] - 2026-12-10

### Added & Improved
- **`inkling2` `Q5_0` support & loader diagnostics, standalone VRAM pre-check, and opt-in Pascal SGEMM prefill (`fn/inkling2/`, `fn/glue/fnfl_glue.cpp`, `fn/kernels/common/blas_prefill.cuh`; PR #27):**
  - Added full `qfmt::q5_0` (`GGML_TYPE_Q5_0`, 22-byte 32-weight block) decoding across `inkling2` GPU F32 (`dec32`/`dec8`), `Q8_1` `dp4a` (`dec8_i8`), CPU experts, and DSpark LM head using 2-byte aligned loads so mixed-quant GGUFs such as Unsloth's `Inkling-2-Mini-UD-IQ4_XS` (`NVFP4` + `Q5_0` + `IQ4_NL`) load directly.
  - Updated `inkling2_loader.cpp` errors to distinguish missing tensors from unsupported types / wrong shapes and include tensor name, GGML type ID/name, dimensions, and `layer N:` prefixes.
  - Added a conservative lower-bound per-card VRAM pre-check (`standalone_weight_floor()` + 256 MiB floor, `CHINOOK_VRAM_ADMIT=0` opt-out, `CHINOOK_EXPLAIN=1` dry-run line) for standalone engines (`gemma4`, `qwen35`, `qwen35moe`, `glm4moe`, `bailingmoe3`, `inkling2`, excluding `inkling2` `_exps` for host spill) so obvious single-card OOMs fail early with actionable GiB estimates before `cudaMalloc`.
  - Added an opt-in `#if defined(FNFL_PASCAL) && !defined(FNFL_HIP)` FP32 `cublasSgemm` / `cublasSgemmStridedBatched` prefill path (`FNFL_PASCAL_SGEMM=1`, default off; `FNFL_PASCAL_SGEMM_MIB` defaults to 48 MiB) in `blas_prefill.cuh` with bounded tiled FP16 -> FP32 widening, `cudaPointerGetAttributes` device guard, stream-event synchronization, outer-loop selection to avoid weight re-widening, and clean `cublasGemmEx` fallback.
  - Verified on AMD ROCm HIP (`2x RX 6900 XT`, `gfx1030`: build, `fnfl-adaptive-test`, `fnfl-safety state-blob-test`, and standalone VRAM pre-check across `gemma4`, `qwen35` 27B, and `inkling2`), NVIDIA CUDA (`2x Tesla V100`, `sm_70`, CUDA 12.9: build + unit tests), and `nvcc -arch=sm_61 -DFNFL_PASCAL=1` across all 7 standalone engine `.cu` files.
  - **Experimental note:** `inkling2` `Q5_0` runtime execution, opt-in `FNFL_PASCAL_SGEMM=1`, and physical runtime execution on NVIDIA Pascal (`sm_61`), Turing/Ampere/Ada (`sm_75`..`sm_89`), and AMD RDNA3/3.5/4 (`gfx11xx`/`gfx12xx`) remain **experimental**.

## [0.9.1] - 2026-12-09

### Fixed
- **Two-device cached-TP `X-HMIX` race, CPU `Q5_1` FP16 clamp, and readable error-word decoding (`fn/xchg/`, `fn/kernels/experts/`, `fn/runtime/`; PR #26):**
  - Added `fn::xchg::hmix_acquire_act` and wired `resolve_kernel` (`fn/kernels/experts/experts_cache.cu`, `fn/runtime/cache_window.cpp`) to poll the peer half of `X-HMIX` int8 codes and `{d, s}` scales on card 0 when `dv.nd == 2` before issuing D2H `cudaMemcpyAsync` for CPU misses (`ffn_router` only acquires the F32 region of `X-HMIX`), eliminating a race where unlanded `0x80` code sentinels or `0xffffffff` NaN scale sentinels could corrupt CPU expert outputs and trigger `err_all_nan`.
  - Clamped `block_q8_1::s` (`d * sum`) in `quantize_q8_1` (`fn/kernels/experts/cpu_kq_avx2.cpp`) to `[-65504.0f, 65504.0f]` so unnormalized MoE activation outliers cannot overflow FP16 to `+/-inf` and produce `0 * inf = NaN` in `q5_1_dot`.
  - Decoded runtime error-word bitmasks into readable hex + bit/source names in `fn/runtime/target.cpp` across all four error sites (`round`, `front round`, `bootstrap`, `draft round`), printing e.g. `131072 (0x20000: all NaN)`.
  - Verified live on 2x Tesla V100 32GB (`sm_70`, CUDA 12.9) in 2-card auto cached-TP (`Qwen4-35B-A3B-UD-Q6_K_XL`, `-c 32768 --fnfl-device-cap-mib 14336`, 4x 512-token requests across 1,113 decode steps and ~115k CPU / ~75k GPU misses, 69.3-73.4 tok/s, zero error words), on 2x RX 6900 XT (`gfx1030`, ROCm HIP: `ex-cpu-test`, `fnfl-adaptive-test`, `fnfl-safety state-blob-test`), plus Pascal `sm_61` (`-DFNFL_PASCAL=1`) compile check.
  - **Experimental note:** Physical runtime execution on NVIDIA Pascal (`sm_61`), Turing/Ampere/Ada (`sm_75`..`sm_89`), and AMD RDNA3/3.5/4 (`gfx11xx`/`gfx12xx`) remains **experimental**.

## [0.9.0] - 2026-12-09

### Added & Improved
- **GPU sampling penalties with MTP drafting and opt-in reasoning loop detection (`fn/`, `common/`, `tools/server/`; PR #25):**
  - Enabled `presence_penalty`, `frequency_penalty`, `repeat_penalty`, and `repeat_last_n` (`-1` for full slot context, `0` off, or `1..n_ctx` clamped automatically) across the server, glue, split-box wire protocol, core FNFL GPU sampler, and all 6 standalone engines (`qwen35`, `qwen35moe`, `gemma4`, `glm4moe`, `bailingmoe3`, `inkling2` via `fn/runtime/penalty_host.h`).
  - Always included `fn::samp::stage::apply` on the top-k decision graph path (1-thread no-op when penalties are off, zero extra VRAM or graph variants), guarded `apply_kernel` with `skip(a)` on forced prefill rounds, and ran `stage::apply` before MTP draft step 0 (both single-slot and joint) so draft proposals see the exact committed penalty window plus per-step `dtok` deltas.
  - Fixed `tk_decide_kernel` greedy-mode verify rejection leaving `res.resid` unset (`-1`) when `temp == 0` is combined with penalties, and routed `temp == 0` with penalties through the sampled MTP pick path.
  - Added opt-in reasoning loop detection (`--reasoning-loop-detect` / `--no-reasoning-loop-detect` CLI flags, `LLAMA_ARG_REASONING_LOOP_DETECT`, and per-request `reasoning_loop_detect` including Anthropic `/v1/messages` passthrough) in `fn::think::tracker`: tracks a 2,048-token sliding ring of free reasoning tokens to detect exact periodic tails (`period 1..512`, `>= 3` periods and `>= 64` tokens), 12-token refrains (`>= 6` non-overlapping hits in 1,024 tokens), and 24-token plan re-draft blocks (`>= 4` hits in 2,048 tokens), forcing a clean closing sequence (respecting UTF-8 boundaries and keeping full MTP speed for the final answer) without capping productive long reasoning.
  - Verified live on 2x Tesla V100 32GB (`sm_70`, CUDA 12.9, `Qwen4-35B-A3B-UD-Q8_K_XL` + MTP, `-np 4 -c 1048576`): `268.3 t/s` baseline vs `260.2 t/s` at `presence_penalty=1.5`, deterministic `temp=0` penalty suppression, `313.7 agg t/s` across 4 concurrent mixed-penalty joint slots (`closing check checked` on all slots), and `fnfl-drive samp-test` penalties top-k/full `chi2 p=0.72/0.67` (0 errors, bitwise repeatable); also verified on 2x RX 6900 XT (`gfx1030`, ROCm HIP) including live `--reasoning-loop-detect` loop break and full MTP answer recovery (`225.1 t/s`).

### Fixed
- **Per-card 2-GPU VRAM autoconfig & automatic cached-TP fallback (`fn/glue/fnfl_glue.cpp`, `common/common.h`, `fn/fnfl.h`, `tools/server/`; PR #24):**
  - Replaced single-card-only `sr1_device_estimate` with shared `core_device_estimate` using `fn::model::tensors` placement metadata to check per-card VRAM across 2+ GPUs, updated native codec byte sizing (`Q4_K`/`IQ3_S`/`IQ4_XS` down, `Q6_K`/`IQ4_XS` gate/up, `FNFL_DRAFT_EXPERTS_Q5K=1`), honored `--fnfl-device-cap-mib`, and added `resident_tp=...` to `CHINOOK_PLAN`.
  - Tracked auto-defaulted `-np` (`n_parallel_auto`) so zero-flag launches clamp `-np` to `1` to stay in resident TP when possible, or automatically fall back to `--fnfl-cached-tp` on CUDA (`spec_d=2`, `adaptive_d=on`, `CUDA_MODULE_LOADING=EAGER`) when 2-card resident TP still overflows VRAM; prints a clear VRAM warning on HIP instead of enabling unsupported HIP cached TP.
  - **Experimental note:** Verified live on 2x Tesla V100 (`sm_70`, CUDA 12.9) and 2x RX 6900 XT (`gfx1030`, ROCm HIP); CUDA dual-GPU auto-`cached_tp` execution and physical runtime execution on NVIDIA Pascal (`sm_61`), Turing/Ampere/Ada (`sm_75`..`sm_89`), and AMD RDNA3/3.5/4 (`gfx11xx`/`gfx12xx`) remain **experimental**.

## [0.8.1] - 2026-12-08

### Added & Improved
- **Optimal zero-flag presets for Volta MoE BLAS, SWA FA2, and auto `adaptive_d` (`fn/kernels/common/`, `fn/bailingmoe3/`, `fn/qwen35moe/`, `fn/glue/`; PR #23):**
  - Gated grouped BLAS MoE prefill in `bailingmoe3` and `qwen35moe` on `n_expert <= 128` by default (explicit `FNFL_BM3_MOE_BLAS=1` / `FNFL_Q35M_MOE_BLAS=1` still overrides), recovering **+10.6%** 5K prefill (`665.8 -> 736.2 t/s`) and **+7.4%** 12K prefill (`562.4 -> 603.8 t/s`) on 256-expert `Ling-3.2-Air IQ2_S` on 2x Tesla V100 while keeping grouped BLAS MoE active on `gemma4` (+14.3% on V100) and `glm4moe`.
  - Added `fn::arch_caps::is_volta_sm70()` and tri-state `FNFL_FATTN_WMMA` (`0` off, `1` on, unset auto) in `fattn_prefill.cuh`: under auto mode, `HD=256` head-major SWA ring-buffer layers (`gemma4`) use the faster `dot2` FA2 kernel on Volta (`sm_70`), lifting `Gemma-4 26B-A4B` 5K/12K prefill to `1,528.1 / 1,354.7 t/s` (+2.1% / +1.5%) and 12K decode to `206.8 t/s`, while full-context `qwen35` keeps Volta WMMA (+2.0%).
  - Auto-enabled `adaptive_d` in `CHINOOK_PLAN` across all speculative engines when zero-flag autoconfig is active (opt-out with `--fnfl-adaptive-d 0`), lifting zero-flag prose decode on 2x Tesla V100 by **+23.1%** on `Swift-1.5 Qwen3.8-27B` (`58.0 -> 71.4 t/s`, LRU `86.3 t/s`) and **+27.4%** on `Inkling-2-Mini UD-Q8_K_XL + DSpark` (`58.3 -> 74.3 t/s`, LRU `80.6 t/s`).
  - **Experimental note:** Verified live on 2x Tesla V100 (`sm_70`, CUDA 12.9) and 2x RX 6900 XT (`gfx1030`, ROCm HIP); physical runtime execution on NVIDIA Pascal (`sm_61`), Turing/Ampere/Ada (`sm_75`..`sm_89`), and AMD RDNA3/3.5/4 (`gfx11xx`/`gfx12xx`) remains **experimental**.

## [0.8.0] - 2026-12-08

### Added & Improved
- **Native `Q6_K` gate/up, `Q4_K` down, and `IQ4_XS` down routed expert codecs (`fn/kernels/experts/`, `fn/loader/`, `fn/quant/`; PR #21):**
  - Added native GPU decode, GPU prefill, and CPU AVX2 routed expert codecs for `Q6_K` gate/up (`210 B` vs `272 B` `Q8_0`, -22.8% VRAM/PCIe, saving ~4.5 to 5.2 GB on 35B `Q6_K`/`UD-Q6_K_XL` models), `Q4_K` down (`20 B/32` weights vs `28 B/32` `Q5_K` down, -28.6%), and `IQ4_XS` down (`18 B/32` weights vs `34 B/32` `Q8_0`, -47.1%).
  - Kept target `Q6_K` gate/up and 256-aligned (`n_ff_card % 256 == 0 && !is_draft`) `Q4_K` and `IQ4_XS` down native in `loader.cpp`, while keeping `Q8_0` fallback for drafts and unaligned `n_ff_card` (such as Flash-Next `320`).
  - Updated `experts_gu_u_body.inc` and `experts_gu.cuh` to check `gu_codec<F>::split` instead of hardcoding `iq2_xs`/`iq2_s`, fixing the `xb3` (`map=3`) path for `Q6_K`.
  - Verified on AMD ROCm HIP (`2x RX 6900 XT`, `gfx1030`: `ex-cpu-test`, `me4_cpu_calls.py`, `ex-test`, and live `Qwen4-35B-A3B-UD-Q4_K_XL` A/B greedy parity) and NVIDIA CUDA Volta (`2x Tesla V100`, `sm_70`: `ex-cpu-test`, `Q6_K` decode `ex-test`, `ep-test`, and `UD-Q6_K_XL` 1054-tensor `load-plan`), plus Pascal (`sm_61`, `FNFL_PASCAL=ON`) compile check.

### Fixed
- **Multi-subsystem bug sweep (`fn/`, `common/`, `tools/server/`; PR #22):**
  - **Core experts, loader, and xchg:** Fixed silent wrong-batch `B=5` dispatch for Qwen4 CUDA `B=6..8` in `gate_up_deployed()` and added `IQ2` `B=6..8` cases; guarded 64-bit shift UB in `down()` at Qwen4 `B=8` (`n_used * rows == 64`); raised `resolve()`/`combine()`/`combine_finish()` `rows` cap to `max_rows`; wired draft `Q2_0` down in `down_lanes_send()`; added `n_ff_card % 256 == 0` guard for `Q5_K`/`Q6_K` in `ep_down()`; derived `experts_cpu.h` dimensions and `scratch_bytes` from `fn::n_embd`/`fn::n_ff_expert` (fixing Flash-Next CPU experts); added a stride loop and 64-thread launch to `recv_route_kernel()` to fix multi-GPU routing corruption on 6-8 row batches; fixed `loader.cpp` 256-block down conversion for drafts/Flash-Next, quantized `router_f16_line()`, `hash_gguf_slices()` error propagation, and `build_perms()` cached/converted handling; fixed Qwen4/HIP test harness overflows and dimension assumptions in `experts_test.cpp` and `experts_prompt_test.cpp`.
  - **Multi-arch engines and common primitives:** Ported the 4-slot wrap-safe P2P ring with CUDA `__threadfence_system()` acquire fences from `qwen35moe` to `qwen35` (eliminating the TP=2 lane-0 vs lanes-1..16 race), preallocated `qwen35` `d_prefill_tok` and prefill-sized `mtp_eh`, and added GGUF shard bounds checking; reset `budget`/`gen_count` on `reset_gpu_state()` and guarded `pending < 0` in `qwen35`/`qwen35moe` `step()`; fixed `qwen35moe` host-staged P2P allocation leak; added missing CUDA `__threadfence_system()` acquire fences and wrap-safe sequence checks in `gemma4`, `inkling2`, and `bailingmoe3`; fixed `inkling2` DSpark `fold_head()` cross-GPU VRAM access via `cudaMemcpyPeerAsync` staging (and applied `lm_head.scale`), fixed DSpark SWA `ring_lo` handling across `truncate()`/prefix reuse, and wired `FNFL_LOOKUP` in `inkling2`; fixed `prefill()` `FNFL_NO_CONTEXT` returns, cancelled `*n_processed`, and `state_load()` `pos == n_ctx` in `bailingmoe3`/`glm4moe`/`inkling2`; fixed `FNFL_GLM_HOST_AR=0`, `gemma4_loader.cpp` tensor validation, `fnfl_glue.cpp` standalone engine dispatch order and `read_begin` error propagation, and broadened RDNA3/4 WMMA guards in `warp_mma.cuh` to `__GFX11__`/`__GFX12__`.
  - **Long-context, DFlash2, KV, QSA, runtime, and model:** Fixed integer EMA truncation deadband in `adaptive_depth.h` so `adaptive_depth` and `adaptive_cascade` step back up cleanly; guarded out-of-range `pred` in `dflash2` `select_tokens_sampled()`, fixed top-16 scratch realloc sync/double-free, added RAII cleanup on `engine::init()` failure, added missing `cudaSetDevice()` in `far_index` read helpers, and switched `k_far_gather_rerope()` to `double` `sincos` for 256K-1M context precision; fixed `cudaMemcpyDefault` for pinned host checkpoints in `prefill.cpp`, rejected negative/missing card sections in `state_blob.cpp`, restricted DCA FWHT rotation to rotated formats in `kv_fwht_q4.cuh`, and guarded QSA `attend` `plan_of()`/`finish()` against `NaN` when all visible blocks are tombstoned with `tail == 0`; fixed `ctx_surgery` straddling-truncate lost-block guard, `kv_pool` `ensure()`/`cow_break()` error rollbacks, `kv_tier::enable_lru()` validation order, `target.cpp` `cudaGraphExec_t` leak on upload failure, and `cartridge_store` stale `errno`.
  - **Vision, server, CLI, and link:** Fixed inverted `fng_g_finish()` error checks and leaked/poisoned graphs in `host_vision.cpp`, added `~encoder_host()`, fixed F16 subnormal decoding and F32 finite overflow-to-NaN in `host_weights.cpp`, and cleaned up host resources on `vision_service` init/attach errors; fixed `tc1_heal_args()` whitespace-before-colon JSON corruption and `size_t` underflow, reported `modalities.vision` accurately in `GET /props`, exposed `fnfl_pool_cells` for all 8 slots in `/slots`, moved prompt-cache `evict` dump after validation and `splice_answers()`, rejected `NaN` on `--fnfl-dflash2-tau`/`--fnfl-mtp-tau`, cleared `vision_host_f16` on `--fnfl-vision-host-weights f32`, aligned `refill-batch-layers` max to `48`, and force-closed UCX endpoints on X-HELLO cancel/stop in `link.cpp`.
  - **Experimental note:** Verified on AMD ROCm HIP (`2x RX 6900 XT`, `gfx1030`) and NVIDIA CUDA Volta (`2x Tesla V100`, `sm_70`), plus clean compile checks on NVIDIA Pascal (`sm_61`, `FNFL_PASCAL=ON`) and Flash-Next (`FNFL_MODEL=flash_next`); physical execution on NVIDIA Pascal (`sm_61`), Turing/Ampere/Ada (`sm_75`..`sm_89`), and AMD RDNA3/3.5/4 (`gfx11xx`/`gfx12xx`) remains **experimental**.

## [0.7.0] - 2026-12-07

### Added & Improved
- **Multi-architecture prefill BLAS, FlashAttention-2, grouped MoE, KDA WY, and adaptive lookup depth (`fn/kernels/common/`, `fn/gemma4/`, `fn/qwen35/`, `fn/qwen35moe/`, `fn/glm4moe/`, `fn/bailingmoe3/`, `fn/inkling2/`, `fn/glue/`; PR #20):**
  - Added shared `fn/kernels/common/` primitives: register-packed ALU IQ4_NL/IQ4_XS lookup (`iq4nl.cuh`), shared FP16 -> F32 prefill BLAS helper (`blas_prefill.cuh`: HIP HSH staging with exact `alpha=0.125f` + fused vectorized `uint2 -> float4` widen/rescale and `FNFL_HIP_HSH=0` opt-out; CUDA `CUBLAS_GEMM_DEFAULT_TENSOR_OP` with `#ifdef FNFL_PASCAL` safe default math/algo fallback), batched coherent 16-byte P2P loads (`p2p_batch.cuh`), zero-OOB 2-byte aligned loads (`load_2al.cuh`), atomic-cached runtime GPU capability detection (`arch_caps.h`, with `[UMA]` reporting in `CHINOOK_PLAN` and skipping auto `host_embd` on unified-memory APUs), and unified warp-level `16x16x16` FP16 -> F32 matrix multiply (`warp_mma.cuh`).
  - Added shared FlashAttention-2 prefill (`fattn_prefill.cuh`) supporting `HD = 128, 256, 512`, head-major KV (including ring buffers and SWA), and token-major KV with fused sigmoid output gate (preserving `qwen35` DCA RoPE and FWHT-Q4/Q3 KV paths): paired-V `uint4` LDS + `v_dot2_f32_f16` on RDNA2 and `HD = 512` (`FNFL_FATTN_PREFILL=0` opt-out), plus `fn::wmma16` on RDNA3/3.5/4 and CUDA `sm_70+` (`FNFL_FATTN_WMMA=0` opt-out and defensive non-WMMA fallback).
  - Added matrix-core grouped BLAS MoE prefill (`moe_route_grouped`, overlapped router D2H copy, fused gather/activation/scatter) across `gemma4`, `qwen35moe`, `glm4moe`, and `bailingmoe3`, auto-gated on `has_fp16_matrix_cores()` so RDNA2 and Pascal stay on faster `dp4a` tiles (`FNFL_*_MOE_BLAS` overrides).
  - Added `bailingmoe3` 2D-tiled conv1d + chunk-32 WY KDA prefill with exact prompt checkpointing (`FNFL_BM3_KDA_WY=0` opt-out) and 18 KiB LDS `v_dot2_f32_f16` MLA prefill, and wired `--fnfl-adaptive-d` (`fn::dflash2::depth_policy`) into `glm4moe` and `bailingmoe3`.
  - Verified on 2x RX 6900 XT (`gfx1030`): Gemma 4 26B 5K/12K prefill **1.41x / 1.51x** (`1,830 / 1,625 t/s`), Qwen 3.6 35B-A3B 5K/12K **1.16x / 1.15x** (`1,501 / 1,359 t/s`), Qwen 3.8 27B 5K/12K **1.41x / 1.40x** (`305 / 292 t/s`), single-card Qwen 3.5 9B 5K **1.90x** (`803 t/s`), BailingMoE3 KDA WY **1.16x-1.22x** (`max_diff <= 1.19e-7`), and MLA dot2 **1.08x**.
  - **Experimental note:** All 6 `.cu` engines compile cleanly with zero warnings across 5 AMD HIP targets (`gfx1030`, `gfx1100`, `gfx1151`, `gfx1200`, `gfx1201`); NVIDIA CUDA (`sm_61`..`sm_89`) paths and AMD RDNA3/3.5/4 (`gfx11xx`/`gfx12xx`) runtime execution remain **experimental** pending live hardware testing.
- **6-stream long-context enhancements, `qwen35` warp FP16 decode, and CLI flags (`fn/kv/`, `fn/qwen35/`, `fn/kernels/qsa/`, `fn/model/`, `fn/dflash2/`, `fn/runtime/`, `common/`, `tools/server/`; PR #17):**
  - Promoted the faster warp FP16 decode attention kernel to default in `qwen35` (`CHINOOK_QWEN35_LEGACY_ATTN=1` fallback) and added opt-in FWHT-rotated 4-bit/3-bit KV cache (`--fnfl-kv-format fwht_q4|fwht_q3`) plus unified YaRN / Dynamic NTK / DCA RoPE scaling.
  - Added 1M-cell Qwen4 host-tier Q8 gather with GPU block-4 clock-LRU cache, VMM CoW forkable contexts, context-aware adaptive depth, 1M-token suffix automaton drafter, 2-level hierarchical far-KV retrieval for DFlash2, non-destructive QSA context surgery, and persistent NVMe `FSB1` cartridges with pre-RoPE KV stitching (all opt-in, off by default).
- **Native `IQ3_S` down and `IQ4_XS` gate/up expert codecs (`fn/kernels/experts/`, `fn/loader/`, `fn/model/`, `fn/quant/`; PR #19):**
  - Added native `IQ3_S` routed down (`128 B/256` vs `272 B/256` for `Q8_0`, guarded by `n_ff_card % 256 == 0`) and native `IQ4_XS` routed gate/up across GPU decode, GPU prefill, and CPU AVX2 (with direct ME4 native reads) without expanding shared-memory budgets.
- **Tiled direct packed CPU kernels & Pascal cuBLAS prefill (`fn/kernels/experts/`, `fn/kernels/dense/`, `fn/kernels/hc/`, `fn/model/`; PR #18):**
  - Added cache-line-tiled direct packed-layout AVX2 CPU kernels (`kq_down_direct_q5k_rows`, `kq_down_direct_q8_0_rows`, `kq_gu_direct_q8_0_tile`) eliminating per-miss unpack overhead on load-converted routed tensors.
  - Enabled cuBLAS F32 prefill on Pascal (`sm_61`, `-DFNFL_PASCAL=1`) for `dense_prompt` and `hc_prompt`, replacing slow software-emulated HMMA.884 (**experimental** pending physical P40 hardware benchmarks).

## [0.6.2] - 2026-12-07

### Added & Improved
- **Expert-cache low-VRAM defaults, adaptive MTP depth & deterministic greedy mode (`fn/runtime/`, `fn/loader/`, `fn/glue/`, `common/`, `tools/server/`; PR #16):**
  - Kept `chinook_autoconfig` starting `spec_d` at `2` under expert cache (instead of `3` on CUDA / `4` on HIP) and auto-enabled `--fnfl-adaptive-d` under expert cache (unless `--fnfl-adaptive-d 0` is explicitly passed), propagating `adaptive_d` through `fnfl_model_meta` for server metrics.
  - Added proportional per-row cost pricing (`k_cached_row_frac_pm = 650`) to `adaptive_depth::row_cost(j)` under expert cache so slow miss-bound steps step down from `d=2` to `d=1` on low-acceptance streams while holding `d=2` or widening to `d=3` on predictable streams (resident GPU runs keep `row_frac_pm = 0` and remain bit-identical).
  - Auto-enabled `Q8_0 -> Q5_K` MTP draft routed expert conversion under expert cache (`n_ff_card % 256 == 0`), freeing ~300 MiB of VRAM for target expert-cache slots (`FNFL_DRAFT_EXPERTS_Q5K=0` opts out; `=1` forces on resident runs).
  - Added `--fnfl-deterministic` for repeatable `temperature=0` outputs across repeated requests: forces GPU-only expert misses (`split_fixed=1.0`, `split_auto=0`, `prompt_cpu_share=0.0`, `cpu_workers=0` when unset) under expert cache and disables tensor-core joint routing (`joint_router_tc = false`) on multi-slot batches.
  - **Experimental note:** Unit tests (`fnfl-adaptive-test`: 1652 pass / 0 fail, `fnfl-drive ex-cpu-test`, `me4_cpu_calls.py`), autoconfig dry runs, and 2x RX 6900 XT resident TP regression tests passed; live single-card CUDA expert-cache tuning remains **experimental** pending live hardware benchmarks.
- **Qwen4 Dec 7 MTP tuning & zero-dependency graft script (`fn/glue/`, `fn/runtime/`, `scripts/graft-qwen4-mtp.py`; PR #14):**
  - Raised CUDA resident default `spec_d` to `3` for 40-layer `Qwen4-35B-A3B` (and guarded HIP's `d=4` default to 40-layer Qwen4), raised hybrid DFlash2+MTP's MTP arm cap to `3`, and updated `fnfl-qwen4-run.sh` default `SPEC_D` to `3`.
  - Added `scripts/graft-qwen4-mtp.py` for SHA-256 verified in-place `blk.40` MTP grafting and atomic standalone `mtp-*.gguf` updates.

### Fixed
- **Prompt CPU share partial native view crash (`fn/runtime/prompt_share.cpp`; PR #15):**
  - Always populate `x.gu[0..1]` and `x.dn[0..1]` from `res_->entry_src(layer, e, 0)` before calling `set_native()` in `prompt_share::pick()`, preventing a null-pointer dereference on `< 1024`-token single-card prompt chunks hitting load-converted routed tensors (`Q4_K -> Q5_K`, `IQ3_S`/`IQ4_XS -> Q8_0`).
- **Single-card `--mmproj` vision lane check & model-constant unit tests (`fn/runtime/admission_test.cpp`, `fn/runtime/miss_split_test.cpp`; PR #13 by `@theMadCatter`):**
  - Derived `admission_test` and `miss_split_test` bounds from `fn::n_layer`, `fn::n_expert`, `fn::n_expert_used`, and `split::max_misses`, and gated the two-lane vision reader check on `!m_->single`.

## [0.6.1] - 2026-12-07

### Fixed & Improved
- **Expert cache CPU quant widening & converted-tensor fallback (`fn/kernels/experts/`, `fn/loader/`, `fn/runtime/`, `fn/glue/`):**
  - Widened `fn::experts::cpu::down_supported()` to accept `Q5_K` and `Q6_K` routed down tensors (guarded by `n_ff_card % 256 == 0`) and `gate_up_supported()` to accept `Q8_0`, with new AVX2 kernels (`q6k_dot`, `q5k_packed_dot`, `q8_0_q8_k_dot`), corresponding unpackers, and expanded scratch (`139,264` bytes for `Q8_0` gate/up tiles).
  - Enabled exact `Q4_K -> Q5_K` routed down widening on the expert cache path as well as resident TP, and updated `loader::native_expert_layer()` and `residency::init_native()` to support partial native views so load-converted tensors (`Q4_K -> Q5_K` down, `IQ4_XS`/`IQ*`/`Q6_K`/`BF16` -> `Q8_0`) serve CPU misses from the pinned backing without duplicating file pages in RAM.
  - Updated `cache_host_bytes()` host-RAM admission accounting for packed `Q5_K`/`Q6_K` down and converted tensors, added missing `ep_gate_up_attr_q8_0()` to the CUDA `ep_prompt_attributes()` path, zeroed `bsums` on all-zero blocks in `quantize_q8_k`, and expanded `ex-cpu-test` to cover `Q8_0` gate/up, `Q5_K`/`Q6_K` down, and partial native views.
  - Unblocks single-card and cached-TP expert-cache runs for `Qwen4-35B-A3B` quants including `UD-Q4_K_XL`, `UD-IQ4_NL`, `UD-IQ3_S`, `Q4_K_M`, `Q6_K`, `Q8_0`, and `GSQ-RCO`.
  - **Experimental note:** CPU AVX2 kernels, round trips, FP64 bounds, and partial native views passed `fnfl-drive ex-cpu-test` and `me4_cpu_calls.py`; physical NVIDIA Pascal (`sm_61`) single-card expert-cache execution remains **experimental** pending live hardware retest.

## [0.6.0] - 2026-12-07

### Added & Improved
- **Experimental RDNA3/4, Turing/Ampere/Ada & automatic host-staged P2P support (`fn/`; PR #11):**
  - Broadened AMD Wave32 support to **experimental** RDNA3 (`gfx1100`/`gfx1101`/`gfx1151`) and RDNA4 (`gfx1200`/`gfx1201`) with `__builtin_amdgcn_sudot4` for `__dp4a`, centralized coherent global load/store/fence helpers in `fn/hip_shim/cuda_runtime.h` (including `GFX12` system-scope atomics, `global_load_b128` batched P2P reads in `gemma4`, and `s_wait_storecnt`), and `fnfl_hip_store_fence()` across all engines.
  - Added **experimental** NVIDIA Turing (`sm_75`, `FNFL_TURING` / `FNFL_SMEM_64K` 64 KiB shared-memory tier with startup `sharedMemPerBlockOptin` guard), Ampere (`sm_80`/`sm_86`), and Ada (`sm_89`) support, dynamic SM co-residency / non-cooperative split fallbacks (`hc.cu`, `attend.cu`, `datc.cu`), and unified `cublasGemmEx` / `cublasGemmStridedBatchedEx` prefill fast paths for `sm_75+`.
  - Added automatic mapped pinned-host P2P fallback across all 7 engines when direct GPU P2P is unavailable (e.g. consumer GeForce pairs without NVLink), verified 100% exact greedy parity vs direct P2P on 2x RX 6900 XT (`qwen4exp`, `inkling2`, `qwen35`, `qwen35moe`) and 2x Tesla V100 (`qwen4exp`, `gemma4`, `bailingmoe3`).
  - **Experimental note:** RDNA3 (`gfx1100`), RDNA4 (`gfx1200`), Turing (`sm_75`), Ampere (`sm_86`), and Ada (`sm_89`) compile cleanly across all modified kernels, but physical hardware execution on those GPUs remains **experimental**.

## [0.5.0] - 2026-12-07

### Added & Improved
- **Single-card resident V100 engine & multi-slot batched decode (`fn/runtime/`, `fn/loader/`, `fn/glue/`, `fn/model/`, `fn/quant/`; PR #8 & PR #9 by `@theMadCatter`):**
  - Added `--fnfl-single-resident on|off|auto` (`SR1`, default `auto` with `--fnfl-single-card`) to keep all routed experts resident on a single 32 GB GPU without expert-cache host copies, with in-place `Q5_0`/`Q5_1` PLE decoding, exact `Q4_K -> Q5_K` routed-down widening, single-card `KV8` default, single-card `--mmproj` vision projector support, and host-RAM admission accounting for expert-cache backing.
  - Added multi-slot single-card batched decode (`MS1`, `-np 2..4` sharing one pooled KV cache) through unified single-stream joint graphs (`verify`, `draft`, `catch-up`), resident scheduling (`--fnfl-writer-pause-ms 0` auto = `20 ms` on single-resident, 11 cached joint graph pairs via `FNFL_JOINT_CACHE`), and opt-in headroom switches (`FNFL_SINGLE_CHUNK=4096`, `FNFL_DRAFT_EXPERTS_Q5K=1`, `FNFL_CKPT_PER_SLOT=N`).
  - Verified on 1x Tesla V100 32GB (`Qwen4-35B-A3B Q4_K_M` + MTP `Q8_0`, 229K KV8): **172.5 / 183.8 tok/s** single-slot decode, **217.8 / 224.7 tok/s** total across 4 concurrent slots (vs 131 / 135 stock `llama.cpp`), **4,231 tok/s** 29.8K prefill, and 100K/200K needle retrieval.
- **`qwen35` & `qwen35moe` prefill acceleration (`fn/qwen35/`, `fn/qwen35moe/`; PR #10):**
  - Replaced serial GDN conv1d prefill with 2D-tiled `float4` conv1d + race-free state epilogue (inspired by `sunjeewa/amperegen`, clean-room MIT).
  - Added chunk-32 WY GDN prefill (`T >= 32`, modulo grouping `g = h % n_group`, `<= 45 KiB` SMEM, 0 spills) and tiled GQA FlashAttention-2 prefill (`BC=32` FP16 K/V tiles shared across `BQ=16` flattened queries, `<= 32 KiB` SMEM, 0 spills).
  - Lifted `Qwen3.8-27B` (`qwen35`) prefill with 100% exact greedy parity on 2x Tesla V100 to **787.1 tok/s** at 2K (**1.31x**), **719.3 tok/s** at 8K (**2.01x**), and **660.8 tok/s** at 13K (**2.48x**, `50.1 s -> 20.2 s`), and on 2x RX 6900 XT to **216.1 / 211.6 / 205.7 tok/s** (**1.08x / 1.37x / 1.59x**). Lifted `Qwen3.6-35B-A3B` (`qwen35moe`) on 2x RX 6900 XT to **1313.5 / 1238.3 / 1172.1 tok/s** at 2K / 8K / 13K (**1.29x / 1.99x / 2.50x**, 100% exact).
- **Inkling-2 fast bitwise NVFP4 unpack & branchless UE4M3 scales (`fn/inkling2/`; PR #10):**
  - Replaced table-driven `E2M1` and `UE4M3` decode with bit-exact branchless `ue4m3_to_f32_fast`, bitwise `E2M1 -> FP16` unpack (inspired by `sunjeewa/amperegen`, clean-room MIT) with hoisted scale in exact F32, and opt-in `NVFP4` `Q8_1` `dp4a` (`FNFL_INK_NVFP4_DP4A=1`, 0 spills).
  - Defaulted NVFP4 MoE experts to the faster exact bitwise F32 path while keeping `Q8_0` dense projections on `dp4a`, lifting `Inkling-2-Mini NVFP4` + DSpark on 2x RX 6900 XT by **+12.6% fact / +8.7% code / +15.5% prefill** (`59.8 -> 67.3 t/s` fact, `92.8 -> 100.9 t/s` code; up to `68.8 / 102.8 t/s` with `FNFL_INK_DP4A=0`) and `Inkling-2-Mini UD-Q8_K_XL` + DSpark on 2x V100 by **+6.4% fact / +11.5% code / +19.1% prefill** (`51.2 -> 54.5 t/s` fact, `81.9 -> 91.3 t/s` code).
- **DFlash2 zero-VRAM GPU selector & opt-in lossless draft Q4_0 `lm_head` (`fn/dflash2/`, `fn/runtime/target.cpp`; PR #10):**
  - Added zero-VRAM mapped pinned host-RAM selector codebooks with GPU TP2 bitonic top-16 merge and greedy selector walk (`CHINOOK_DFLASH2_GPU_SEL=1`, default on; inspired by `sunjeewa/amperegen`, clean-room MIT), cutting `Qwen4-35B-A3B` DFlash2 draft step time by **-16.7%** (`2.71 -> 2.26 ms`) and lifting decode **+4.0% prose / +3.3% code** (`228.5 -> 237.7 t/s`, `370.4 -> 382.7 t/s`) on 2x V100 with 0 extra VRAM and 100% exact greedy parity.
  - Added lossless opt-in draft-only `Q4_0` `lm_head` + fused top-16 (`CHINOOK_DFLASH2_Q4_HEAD=1`, default off on `D=2048` Q8 targets where target `lm_head` is already faster) and fixed `parse_config_json` to accept `null` `num_target_layers`, `sliding_window`, and `rope_theta` fields.
- **Opt-in `qwen4exp` BQ=8 union-bitmask sparse QSA prefill (`fn/kernels/qsa/qsa_prompt_attn.cu`; PR #10):**
  - Added 8-row x 4-head union-bitmask sparse QSA prefill kernel (`<= 64K` ctx, 44.4 KiB static SMEM, 0 spills, Volta 96 KiB SMEM carveout; inspired by `sunjeewa/amperegen`, clean-room MIT), gated opt-in via `FNFL_QSA_UNION=1` (default off after 2x V100 13K-24K benchmarks showed `attend_kernel` already saturates HBM2 L2).
- **Experimental note:** NVIDIA Pascal (`sm_61`, `-DFNFL_PASCAL=1`) SMEM bounds (`<= 48 KiB`) and portability are maintained across all new kernels, but physical Tesla P40 hardware testing remains **experimental**.

## [0.4.0] - 2026-12-06

### Added & Improved
- **Inkling-2 `Q8_1` + `__dp4a` / `sdot4` integer GEMV & MoE (`fn/inkling2/`):**
  - Added batch-invariant `Q8_1` activation quantization and 4-lanes/sub-block coalesced `__dp4a` (CUDA `sm_70`/`sm_61`) / `v_dot4c_i32_i8` (ROCm HIP `gfx1030`, 0 register spills) kernels for `Q8_0`, `Q4_0`, `IQ4_NL`, `IQ4_XS`, `Q4_K`, `Q5_K`, and `Q6_K`, with exact integer lane min-sum (`__dp4a(x, 0x01010101)`) eliminating FP16 `ds.y` overflow on unnormalized MoE activations and all-or-nothing scratch allocation across TP cards.
  - Auto-enables on `Q8_0`/`K`-quant MoE models (keeping `NVFP4`/`IQ2`/`IQ3` on exact F32; override with `FNFL_INK_DP4A=0/1`), cutting `Inkling-2-Mini Q8_0` verify latency **-11.2%** (`33.46 → 29.71 ms`), LM head **-34.4%** (`0.96 → 0.63 ms`), and boosting end-to-end throughput **+8.2–8.4%** (`63.1 → 68.3 t/s` fact, `82.2 → 89.1 t/s` code) on 2× Tesla V100.
- **ROCm HIP DFlash2 default-on graph capture, wave32 `top16_reduce`, & Hybrid MTP+DFlash2 (`fn/dflash2/`, `fn/qwen35/`, `fn/qwen35moe/`):**
  - Enabled `CHINOOK_DFLASH2_HIP_GRAPH` by default on `B <= 8` (`=0`/`off`/`false`/`no` to disable) with `blas_free` (`K <= k_max`) validation, eager warm-up, and graceful eager fallback on capture failure.
  - Rewrote `top16_reduce` stages 1 & 2 using wave32 shuffles + 1 barrier per pass (48 VGPRs, 0 spills, 128 B LDS, 0/54 CPU edge-case mismatches), trimming DFlash2 draft latency on both 2× 6900 XT and 2× V100 with 100% exact parity.
  - Wired `--fnfl-hybrid` (online MTP-vs-DFlash2 throughput bandit keeping DFlash2 taps and MTP KV strictly synced across switches) and `--fnfl-adaptive-d 1` into `fn/qwen35/` and `fn/qwen35moe/` (with clean policy resets in `state_adopt`).
  - Lifted `Qwen3.8-27B` (`Swift-1.5 Q5_K_M`) C++20 LRU by **+31.6%** (`52.2 → 68.7 t/s`, 100% exact) and `T=1.0` prose by **+43.8%** (`39.3 → 56.5 t/s`) on 2× V100, and **+7.1%** LRU / **+27.4%** prose (`29.9 → 38.1 t/s`) on 2× RX 6900 XT.
- **Gemma 4 adaptive MTP depth & batched P2P peer reads (`fn/gemma4/`):**
  - Added throughput-aware `--fnfl-adaptive-d 1` (`FNFL_G4_ADAPTIVE_D=1`) with per-depth chained verify+MTP graphs (`graph_spec[1..spec_d]`) and profile telemetry.
  - Batched all peer `global_load_dwordx4 glc slc dlc` loads per row before a single `s_waitcnt vmcnt(0)` on HIP (and 8-byte `argmax_exchange` loads), collapsing 3–6 serialized PCIe round-trips per AllReduce into 1 (0 spills in `gfx1030` asm).
  - Lifted `Gemma 4 26B` (`UD-IQ4_XS` + 4L MTP) with 100% exact greedy parity to **`237.5 t/s`** `fib20`, **`212.4 t/s`** `lru` (+3.2% vs fixed, +5.9% vs `v0.2.0`), **`128.9 t/s`** `T=1.0` prose (+4.5%) on 2× 6900 XT, and **`160.9 t/s`** `lru` (+4.0%) / **`106.4 t/s`** `T=1.0` prose (+10.1%) on 2× V100.
- **Unified `T<=8` coalesced MoE & lower-VGPR 8-token tiles (`fn/qwen35moe/`, `fn/glm4moe/`, `fn/bailingmoe3/`):**
  - Unified `qwen35moe` `moe_q_kernel` across `T = 1..8` for all K/Q/IQ formats via grouped 4-token activation staging (eliminating prefill chunk-size numerical drift) and lowered 8-token HIP MoE VGPR usage in `glm4moe` & `bailingmoe3` (+1 wave/SIMD across Q4_K/Q6_K/IQ2/IQ3, 0 spills, 184,048/184,048 CPU bit-exact checks). Verified live on `Qwen3.6-35B-A3B` (2× 6900 XT: `99.5 t/s` decode / `1,184 t/s` prefill) and `Ling-3.2-Air` (2× V100: `76.7 t/s` decode / `879 t/s` prefill).
- **Experimental note:** NVIDIA Pascal (`sm_61`, `-DFNFL_PASCAL=1`) passes clean compilation across all 6 modified `.cu` files; runtime behavior on physical Tesla P40 hardware remains **experimental**.

## [0.3.0] - 2026-12-06

### Added & Improved
- **Inkling-2 unified 4-lanes/block coalesced GEMV & MoE (`fn/inkling2/inkling2_kernels.cu`):**
  - Extended zero-LDS 4-lanes/sub-block `dec8<F>` decode (with `__ldg` grid reads and register-packed `IQ4_NL` table) to **all 18 quant formats** (`Q4_K`, `Q5_K`, `Q6_K`, `IQ3_S`, `IQ3_XXS`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ1_S`, `IQ1_M`, `Q4_0`, `IQ4_NL`, `IQ4_XS`, `Q2_0`, `F16`, `BF16`, `F32`, `Q8_0`, `NVFP4`), verified 0 bit mismatches against `dec32<F>` and 100% bitwise-identical across `NB=1..8`.
  - Lifted `Inkling-2-Mini IQ3_S` on 2× RX 6900 XT to **`108.2 t/s`** (fact) / **`92.1 t/s`** (code, **+23%** over `v0.2.0`) and `Inkling-2-Mini NVFP4` on 2× V100 to **`99.9 t/s`** (fact, **+41.5%** over `v0.2.0`) / **`68.2 t/s`** (code, **+41%**).
- **DSpark graph capture, coalesced `BF16`/`F16`/`K` GEMV, & fused Markov argmax (`fn/inkling2/inkling2_dspark.*`):**
  - Added CUDA/HIP graph capture for `forward_block` (bucketed split counts, device-side `d_meta` prep) and `markov_draft_async` (`FNFL_INK_DSPARK_GRAPHS=0` to disable), fused `k_gemv_am` Markov argmax (eliminating the 200K-float `mbias` buffer write/read — cutting V100 `mk` from `1.87 ms → 0.58 ms`, **-69%**), and coalesced `uint4` `BF16`/`F16` + `K`-quant `k_gemv` (cutting 5-layer `Inkling-2-Small-MTP-BF16` `fwd` from `44.66 ms → 11.86 ms`, **3.77× faster**).
  - Lifted `Inkling-2-Mini Q8_0` on 2× V100 to **`111.1 t/s`** (fact, **+12%**) / **`72.5 t/s`** (code; **`77.3 t/s`** with adaptive `d`).
- **Inkling-2 adaptive DSpark `spec_d`, async TP2 events, & LRU GPU expert cache (`fn/inkling2/inkling2_{engine,loader,types}.*`):**
  - Added throughput-aware adaptive draft-depth controller (`--fnfl-adaptive-d 1` / `FNFL_INK_ADAPTIVE_D=1`), event-ordered async TP2 DSpark (`ev_done` + `cudaMemcpyPeerAsync`, removing 2 host round-trip stalls/step and post-ingest sync), and per-card **LRU GPU Expert Cache** (`FNFL_INK_EXP_CACHE_MIB`, auto `2048 MiB` when experts overflow VRAM, `0` to disable).
  - Lifted 594B `Inkling-2-Small-IQ2_XXS-mix` on 2× V100 from `4.4 t/s` (`3.7 t/s` mapped) to **`7.9 t/s`** (**2.1× faster**, `49.1%` hit rate, 100% exact greedy parity) and synthetic host-overflow `Inkling-2-Mini` on 2× 6900 XT from `8.6 → 36.5 t/s` (**4.24×**, `89.6%` hit rate).
- **`qwen35moe`, `glm4moe`, & `bailingmoe3` Tier 1 kernel & correctness pass:**
  - Added 4-lane coalesced `iq_quarter` decode across all 3 engines, coalesced `moe_q_kernel` in `qwen35moe`, 8-lane `Q2_0` decode in `bailingmoe3`, decode MoE tile cap `tb <= 4`, and active-token loop guards eliminating wasted empty-slot FMAs.
  - Fixed a P2P send-slot race in `qwen35moe` (separate slots + 4× buffer), 32-bit wrap-safe P2P sequence waits with CUDA `__threadfence_system()` acquire barriers across all 3 engines, and pageable-copy sync in `glm4moe` / `bailingmoe3` `state_load`.

## [0.2.0] - 2026-12-06

### Added
- **`qwen4exp` GSQ-RCO & `Q6_K` / `Q8_K_XL` support:** Added `IQ1_S`/`IQ1_M` host decoders (verified bit-exact against `libggml-base`), `IQ1`/`IQ2`/`IQ3` routed-down and `IQ1` gate/up load conversions to `Q8_0`, unconditional `(iq2/iq3, q8_0, q8_0)` gate/up triples, `Q6_K` and `GSQ-RCO` expert profiles, `BF16` draft expert conversion, and `BF16` host n-gram/PLE table support (`UD-Q6_K_XL`, `UD-Q8_K_XL`, `ggml-org` `Q4_K_M`/`Q6_K` verified on GPU; `ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF` real-file loading is **experimental** until tested on a downloaded GSQ-RCO checkpoint).
- **`qwen35moe` engine (`fn/qwen35moe/`):** Dedicated TP1/TP2 engine for `Qwen3.5/3.6-35B-A3B` and `122B-A10B` with bundled MTP and external DFlash2 (`--fnfl-dflash2`) speculative decoding (skips unused MTP VRAM upload when DFlash2 is active).
- **`glm4moe` engine (`fn/glm4moe/`):** Dedicated TP1/TP2 engine for `GLM-4.5`, `GLM-4.5-Air`, `GLM-4.6`, and `GLM-4.7`.
- **`bailingmoe3` engine (`fn/bailingmoe3/`):** Dedicated TP1/TP2 engine for `Ling-3.2-Air` (KDA + absorbed MLA + grouped sigmoid MoE + SwiGLU clamps).
- **`inkling2` / `inkling2_loop` engine (`fn/inkling2/`):** Dedicated TP1/TP2 engine for Thinking Machines `Inkling-2-Mini` (`inkling2_loop`) and `Inkling-2-Small` (`inkling2`, 594B with host-RAM expert overflow), including:
  - Standalone DSpark drafter (`fn/inkling2/inkling2_dspark.*`) supporting both `dflash` (`dspark-*-Q8_0.gguf`) and `inkling2-mtp` (`*-MTP-BF16.gguf` folded head) drafters with sibling auto-discovery and 100% lossless greedy parity.
  - Native `NVFP4` (`GGML_TYPE_NVFP4`) weight & per-expert `.scale` support (`Inkling-2-Mini-UD-Q8_K_XL.gguf`, verified on 2× V100 CUDA).
  - Zero-LDS direct `float4` GPU decode/verify GEMV & MoE kernels across `B=1..8`, 4-lanes/block coalesced `Q8_0` and `NVFP4`, fused Q/K/V/gate/rel/sink projections, fused route+tile & mix+RMSNorm, and decode MoE tile width `tb<=4`.
  - Opt-in multi-threaded AVX2/F16C CPU host-expert GEMV (`FNFL_INK_CPU_EXPERTS=1`; defaults to `0` for GPU-mapped PCIe kernels + CUDA graphs).
  - Automatic unfolding of legacy PR #32187 `shortconv_*` GGUFs (`Inkling-2-Small-IQ2_XXS-mix`).
- **Full `qwen35` dense lineup:** Added `2B` (tied `output.weight`), `9B` (no MTP), `27B` (`Q2_0`–`Q8_0`, `Q6_K_L`, `recurrent_layers`), and explicit refusal of Prism Hadamard-rotated (`prism.hadamard.*`) GGUFs.
- **Tokenizer, Jinja & CLI fixes:** Added `inkling2` and `glm5` pre-tokenizers, unparenthesized single-argument Jinja tests, `test_is_sameas`, and a missing `<arch>.block_count` guard in `common_spec_types_from_gguf` for `inkling2-mtp` draft GGUFs.
- **CI workflow:** Added `.github/workflows/ci.yml` covering `check-includes.py` and privacy/path hygiene.
- **Experimental note:** NVIDIA Pascal (`sm_61`, `-DFNFL_PASCAL=1`) compiles cleanly but has not yet been live-tested on physical P40 hardware (**experimental**).

## [0.1.0] - 2026-12-05

### Added
- Initial public release of Chinook with unified CUDA (`sm_70` Volta, experimental `sm_61` Pascal) and ROCm HIP (`gfx1030` RDNA2) backends for `qwen4exp`, `gemma4`, and `qwen35`.
