# Changelog

All notable changes to **Chinook** are documented in this file.
This project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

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
