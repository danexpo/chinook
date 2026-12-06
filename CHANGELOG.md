# Changelog

All notable changes to **Chinook** are documented in this file.
This project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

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
