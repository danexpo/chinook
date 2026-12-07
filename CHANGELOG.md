# Changelog

All notable changes to **Chinook** are documented in this file.
This project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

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
