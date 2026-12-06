# Changelog

All notable changes to **Chinook** are documented in this file.
This project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- **`qwen4exp` GSQ-RCO & `Q6_K` / `Q8_K_XL` support:** Added `IQ1_S`/`IQ1_M` host decoders, `IQ1`/`IQ2`/`IQ3` routed-down and `IQ1` gate/up load conversions to `Q8_0`, unconditional `(iq2/iq3, q8_0, q8_0)` gate/up triples, `Q6_K` and `GSQ-RCO` expert profiles, `BF16` draft expert conversion, and `BF16` host n-gram/PLE table support for `ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF`, `UD-Q6_K_XL`, `UD-Q8_K_XL`, and `ggml-org` `Q4_K_M`/`Q6_K`.
- **`qwen35moe` engine (`fn/qwen35moe/`):** Dedicated TP1/TP2 engine for `Qwen3.5/3.6-35B-A3B` and `122B-A10B` with bundled MTP and external DFlash2 (`--fnfl-dflash2`) speculative decoding (skips unused MTP upload when DFlash2 is active).
- **`glm4moe` engine (`fn/glm4moe/`):** Dedicated TP1/TP2 engine for `GLM-4.5`, `GLM-4.5-Air`, `GLM-4.6`, and `GLM-4.7`.
- **`bailingmoe3` engine (`fn/bailingmoe3/`):** Dedicated TP1/TP2 engine for `Ling-3.2-Air` (KDA + absorbed MLA + grouped sigmoid MoE + SwiGLU clamps).
- **`inkling2` / `inkling2_loop` engine (`fn/inkling2/`):** Dedicated TP1/TP2 engine for Thinking Machines `Inkling-2-Mini` (`inkling2_loop`) and `Inkling-2-Small` (`inkling2`, 594B with host-RAM expert overflow), including:
  - Standalone DSpark drafter (`fn/inkling2/inkling2_dspark.*`) supporting both `dflash` (`dspark-*-Q8_0.gguf`) and `inkling2-mtp` (`*-MTP-BF16.gguf`) drafters with auto-discovery.
  - Native `NVFP4` (`GGML_TYPE_NVFP4`) weight & per-expert `.scale` support (`Inkling-2-Mini-UD-Q8_K_XL.gguf`).
  - Fused/vectorized GPU decode GEMV & MoE kernels (`B<=2` zero-smem path, fused Q/K/V/gate/rel/sink projections, fused route+tile & mix+RMSNorm).
  - Multi-threaded AVX2/F16C CPU host-expert GEMV (`FNFL_INK_CPU_EXPERTS`) for host-overflow layers.
  - Automatic unfolding of legacy PR #32187 `shortconv_*` GGUFs (`Inkling-2-Small-IQ2_XXS-mix`).
- **Full `qwen35` dense lineup:** Added `2B` (tied `output.weight`), `9B` (no MTP), `27B` (`Q2_0`–`Q8_0`, `Q6_K_L`, `recurrent_layers`), and explicit refusal of Prism Hadamard-rotated (`prism.hadamard.*`) GGUFs.
- **Tokenizer & Jinja upgrades:** Added `inkling2` and `glm5` pre-tokenizers, unparenthesized single-argument Jinja tests, and `test_is_sameas`.
- **CI workflow:** Added `.github/workflows/ci.yml` covering `check-includes.py` and privacy/path hygiene.

## [0.1.0] - 2026-12-05

### Added
- Initial public release of Chinook with unified CUDA (`sm_70` Volta, experimental `sm_61` Pascal) and ROCm HIP (`gfx1030` RDNA2) backends for `qwen4exp`, `gemma4`, and `qwen35`.
