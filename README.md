<p align="center">
  <img src="media/chinook-hero.png" alt="Chinook: High-Speed Speculative LLM Engine for NVIDIA Tesla V100 (CUDA sm_70), Pascal (sm_61), and AMD Radeon RX 6900 XT (HIP gfx1030)" width="100%">
</p>

<p align="center">
  <img src="https://img.shields.io/badge/NVIDIA_CUDA-sm__70_Volta_%7C_sm__61_Pascal-5B6E84?style=flat-square&labelColor=171C25&logo=nvidia&logoColor=EDE7DA" alt="NVIDIA CUDA sm_70 Volta and sm_61 Pascal">
  <img src="https://img.shields.io/badge/AMD_ROCm_HIP-gfx1030_RDNA2-D95B32?style=flat-square&labelColor=171C25&logo=amd&logoColor=EDE7DA" alt="AMD ROCm HIP gfx1030">
  <img src="https://img.shields.io/badge/Models-Qwen4_%7C_Gemma_4_%7C_Qwen3.5--3.8_%7C_Inkling--2_%7C_GLM--4_%7C_Ling--3.2-283140?style=flat-square&labelColor=171C25" alt="Supported Models">
  <img src="https://img.shields.io/badge/Parity-100%25_Greedy_Exact-283140?style=flat-square&labelColor=171C25" alt="100% Greedy Parity">
  <a href="https://github.com/danexpo/chinook/actions/workflows/ci.yml"><img src="https://img.shields.io/github/actions/workflow/status/danexpo/chinook/ci.yml?branch=main&style=flat-square&label=CI&labelColor=171C25" alt="CI Status"></a>
  <a href="https://github.com/danexpo/chinook/releases/tag/v0.14.0"><img src="https://img.shields.io/badge/Release-v0.14.0-283140?style=flat-square&labelColor=171C25" alt="Release v0.14.0"></a>
  <img src="https://img.shields.io/badge/License-MIT-283140?style=flat-square&labelColor=171C25" alt="MIT License">
</p>

<p align="center">
  <strong>Run Qwen4-35B-A3B (204–380 t/s; 455.6 t/s symbolic refactor), Gemma 4 26B-A4B (164–243 t/s), Qwen3.8-27B (85–145 t/s), Qwen3.6-35B-A3B (105 t/s), and Inkling-2-Mini + DSpark (92–111 t/s) on used workhorse GPUs.</strong><br>
  A drop-in <code>llama-server</code> replacement for standard GGUF models supporting zero-flag auto-configuration, single-GPU resident/cached serving (<code>--fnfl-single-card</code>, <code>--fnfl-single-resident</code>), dual-GPU tensor/expert parallelism, and multi-node split stages, pushing <strong>2.1–5.6× stock <code>llama.cpp</code></strong> on <strong>NVIDIA Tesla V100</strong> and <strong>AMD RX 6900 XT</strong> (plus live-verified <strong>NVIDIA Pascal GP102 <code>sm_61</code></strong> 30-SM / 48 KiB support on 2× GTX 1080 Ti; Tesla P40 24 GB pending) with <strong>100% lossless greedy parity</strong>.
</p>

<p align="center">
  <a href="#why-chinook">Why Chinook?</a> ·
  <a href="#supported-hardware">Hardware</a> ·
  <a href="#performance">Performance</a> ·
  <a href="#architecture">Architecture</a> ·
  <a href="#quick-start">Quick Start</a> ·
  <a href="docs/configuration.md">Configuration</a> ·
  <a href="#credits--upstream-lineage">Credits</a>
</p>

---

## Why Chinook?

Older workhorse GPUs like used **Tesla V100 32GB** and **Radeon RX 6900 XT 16GB** cards still pack serious memory bandwidth, but stock inference engines leave most of it on the table on modern sparse MoE + hybrid-attention models. Chinook replaces the hot path end to end:

- **Drop-in `llama-server` replacement:** Speaks the same OpenAI and Anthropic APIs with Jinja tool calling, load-time GGUF LoRA adapters (`--lora` / `--lora-scaled`, including stacked multi-adapter merges with zero decode regression), and multi-slot serving, auto-dispatching **Qwen4-35B-A3B** (`UD-Q4_K_XL` / `UD-Q6_K_XL` / `UD-Q8_K_XL` / `ggml-org` `Q4_K_M`–`Q6_K`, plus experimental `GSQ-RCO`), **Gemma 4 26B-A4B (+ `-md` MTP)**, **Qwen3.8-27B / Qwen3.5 (2B/9B/27B)**, **Qwen3.5/3.6-MoE (35B-A3B & 122B-A10B)**, **Thinking Machines Inkling-2-Mini & Inkling-2-Small (594B, + DSpark & native NVFP4)**, **GLM-4.5/4.6/4.7 MoE**, **Ling-3.2-Air (`bailingmoe3`)**, and **Qwen3.8-Flash-Next Coder** straight from standard GGUF files with zero model conversion.
- **2.1–5.6× lossless speedups on older workhorse silicon:** Hand-tuned CUDA and ROCm HIP kernels paired with built-in speculative decoding (bundled MTP, 6-gram lookup, opt-in `W<=7` symbolic refactor drafting, and native Q8 **DFlash2** block drafting) scale from single-card (`--fnfl-single-card`, hitting **172.5–183.8 t/s** 1-slot and **217.8–224.7 t/s** 4-slot on 1× V100 `Q4_K_M`) to dual-GPU parallelism: **337.5 t/s** mean / **364.4 t/s** math / **380.6 t/s** edit (**524.3 t/s** agg / **553.5 t/s** peak opt-in symbolic refactor, **6,316 t/s** prefill) on Qwen4-35B-A3B, **164–221 t/s** on Gemma 4 26B-A4B (**1,528 t/s** 5K prefill), and **110–145 t/s** on dense Qwen3.8-27B (**787 t/s** 2K prefill) on 2× Tesla V100, plus **252.3 t/s** mean / **273.1 t/s** math / **321.2 t/s** lk6 refactor (**455.6 t/s** opt-in symbolic refactor) on Qwen4-35B-A3B, **190–243 t/s** on Gemma 4 26B-A4B (**1,830 t/s** 5K prefill), and **85–110 t/s** on dense Qwen3.8-27B on 2× RX 6900 XT.
- **Built for real multi-user & coding-agent workloads:** Simultaneous multi-slot serving with live 2 MiB VMM KV reclaim, up to **1,048,576 context positions per slot** on Qwen4, GPU sampling penalties under MTP + opt-in `--reasoning-loop-detect`, instant host-RAM prompt restore (**11.9 ms** on 2.2K Qwen3.8-27B turns, **~123 ms** on evicted 12K Qwen4 conversations with 0 ms/turn steady-state tax) with opt-in **FSB1 v2 same-host NVMe restart persistence** (**88.2 ms** cold-restart restore at 7.9K tokens via `--fnfl-pc-dir`), shared-prefix checkpoints & in-flight prefill coalescing, `/proc/meminfo` host-RAM admission, structured `context_over_budget` errors, and 0 GiB VRAM host-CPU vision (`mmproj-BF16.gguf`) with a **host-RAM LRU embedding cache** (**0.3–3.0 ms** repeat hits vs **1.8 s** CPU encode).
- **One unified codebase across NVIDIA and AMD:** Over **97% shared** across NVIDIA Volta (`sm_70`), AMD RDNA2 (`gfx1030`), and NVIDIA Pascal (`sm_61` via auto-enabled `-DFNFL_PASCAL=ON`: 30 SMs, ≤48 KiB shared memory, native GP102 `dp4a`, FP32 MMA emulation), with automatic host-staged P2P fallback when direct GPU P2P is unavailable plus experimental compile-verified paths for RDNA3/4 (`gfx11xx`/`gfx12xx`) and Turing/Ampere/Ada (`sm_75..sm_89`). **Qwen4-35B-A3B**, **Gemma 4 26B-A4B**, **Qwen3.8-27B**, and **Inkling-2-Mini (+ DSpark)** are verified live on 2× Tesla V100 (CUDA), 2× RX 6900 XT (ROCm HIP), and 2× GTX 1080 Ti (`sm_61` Pascal, CUDA 12.9). Pairs naturally with [Tarmac](https://github.com/danexpo/tarmac) when pooling mixed NVIDIA, AMD, and Intel Arc machines behind one local endpoint.

---

## Supported Hardware

| GPU Family | Backend & Arch | Status | Build Target / Notes |
|---|---|---|---|
| **NVIDIA Volta** (Tesla V100 32GB, 1x & 2x) | CUDA `sm_70` | **Verified** | `./tools/install.sh --cuda --arch 70` (CUDA 12.x; full tensor-core + VMM + single-card `SR1`/`MS1`) |
| **AMD RDNA2** (Radeon RX 6900 XT 16GB, 1x & 2x) | ROCm HIP `gfx1030` | **Verified** | `./tools/install.sh --hip --arch gfx1030` (ROCm 7.2+; set `HSA_ENABLE_SDMA=0 HSA_USERPTR_FOR_PAGED_MEM=0`) |
| **NVIDIA Pascal GP102** (2x GTX 1080 Ti 11GB) | CUDA `sm_61` | **Verified** *(community)* | `./tools/install.sh --cuda --arch 61` (auto `-DFNFL_PASCAL=ON`: 30-SM / `<=48 KiB` SMEM, `dp4a`, FP32 MMA) |
| **NVIDIA Pascal GP102** (Tesla P40 24GB) | CUDA `sm_61` | **Experimental** | Shares GP102 `sm_61` path; physical P40 verification pending ([#3](https://github.com/danexpo/chinook/issues/3)) |
| **NVIDIA Turing** (RTX 20xx / T4) | CUDA `sm_75` | **Experimental** | `./tools/install.sh --cuda --arch 75` (auto `-DFNFL_TURING=ON`: `64 KiB` SMEM tier; compile-verified, physical runs pending) |
| **NVIDIA Ampere & Ada** (RTX 30xx / 40xx, A100 / L40) | CUDA `sm_80` / `sm_86` / `sm_89` | **Experimental** | `./tools/install.sh --cuda --arch 86` (cuBLAS TensorOp + `wmma` FA2 + auto host-staged P2P for non-NVLink pairs; compile-verified, physical runs pending) |
| **AMD RDNA3 / RDNA3.5** (RX 7000, Strix Halo APU) | ROCm HIP `gfx1100` / `gfx1101` / `gfx1151` | **Experimental** | `./tools/install.sh --hip --arch gfx1100` (Wave32 WMMA + grouped BLAS MoE + UMA APU detection on `gfx1151`; compile-verified, physical runs pending) |
| **AMD RDNA4** (RX 9000) | ROCm HIP `gfx1200` / `gfx1201` | **Experimental** | `./tools/install.sh --hip --arch gfx1200` (`GFX12` system-scope atomics + Wave32 WMMA; compile-verified, physical runs pending) |

Consumer dual-GPU pairs without direct P2P / NVLink automatically fall back to mapped pinned host-RAM P2P across all 7 engines (exact greedy parity). See [`docs/configuration.md`](docs/configuration.md) for recommended per-GPU presets and flags.

---

## Performance

<p align="center">
  <img src="media/chinook-v014-infographic.png" alt="Chinook v0.14.0 Full-Lineup Speculative LLM Performance on 2x NVIDIA Tesla V100 32GB (CUDA), 2x AMD RX 6900 XT 16GB (HIP), and 2x GTX 1080 Ti (Pascal sm_61)" width="100%">
</p>

### AMD RDNA2 — 2× Radeon RX 6900 XT 16GB (`UD-Q4_K_XL`, `-DFNFL_HIP=ON`)

Measured on 2× RX 6900 XT 16GB PCIe (`gfx1030`, ROCm 7.2.4, `HSA_ENABLE_SDMA=0 HSA_USERPTR_FOR_PAGED_MEM=0`, bundled `blk.40` MTP, `--fnfl-spec-d 4 --fnfl-adaptive-d 1 --fnfl-mtp-tau ev --fnfl-lookup 6`):

| Workload | Stock `llama.cpp` (ROCm) | Initial HIP Port | **Chinook (`-DFNFL_HIP=ON`)** | Speedup vs Stock |
|---|---:|---:|---:|---:|
| **Dec 7 MTP Suite (`d=4`, PR #14)** | — | 204.4 t/s mean *(206.1 LRU / 217.1 math)* | **252.3 t/s mean** · **269.3 LRU** · **273.1 math** · **258.6 refactor** | **+23.4% to +30.7%** vs old MTP |
| **Mechanical Refactor (`--fnfl-symbolic-draft`)** | — | **321.2 t/s** *(MTP + `--fnfl-lookup 6`)* | **455.6 t/s** *(opt-in `W<=7` CPU drafter)* | **1.42×** *(100% SHA-256 exact)* |
| **Short Code (Fibonacci, greedy, pre-Dec-7 MTP)** | 58.8 t/s | — | **224.1 t/s** | **3.81×** |
| **256-tok Python Code (LRU Cache)** | ~59.0 t/s | 160.5 t/s | **204.0 t/s** | **3.46×** *(12.0 ms verify)* |
| **256-tok Code Refactor / Edit** | ~81.0 t/s | 213.0 t/s | **228–238 t/s** | **2.82–2.94×** *(100% exact)* |
| **Long Context Decode (21.4K–44.6K ctx)** | ~70.0 t/s *(40K)* | — | **154.8 t/s** *(21.4K)* / **145.0 t/s** *(44.6K)* | **2.07–2.21×** |
| **2-Way Simultaneous Joint Decode (`-np 2 -c 49152`)** | — | — | **232.3 t/s agg** *(143–145/slot)* | Joint MTP graph & eager |
| **4-Way Concurrent (`-np 4 -c 32768`)** | — | — | **188–219 t/s / slot** | Live 2 MiB VMM reclaim |
| **Evicted 3.7K / Cold-Restart 7.9K Restore** | — | — | **201.3 ms** *(RAM)* / **88.2 ms** *(NVMe)* | **9.8×** RAM / **8.2×** wall NVMe |
| **CPU Vision + LRU Cache (`mmproj-BF16.gguf`)** | — | 1,744–1,858 ms *(cold)* | **0.3–3.0 ms** *(repeat hit, 0 GiB VRAM)* | `148.7 t/s` post-encode |
| **5K–21.4K Prefill** | 2,380 t/s *(20K)* | 376.6 t/s | **2,909–2,960 t/s** *(QSA `qsp_select` 4.18×)* | **1.24×** vs stock *(0 VGPR spills)* |

- **100% VRAM-resident:** ~21.7 GiB weights (~11 GiB/card), zero host-RAM engram offloading; remaining ~5 GiB/card supports `-np 2` / `-np 4` at `-c 32768` (pooled 2 MiB ROCm VMM KV pages) or up to `-c 49152` single-slot.
- **100% greedy parity:** Verified character-for-character identical to stock `llama.cpp` across arithmetic, Fibonacci, and multi-block code generation.

#### Qwen3.8-Flash-Next Coder (`-DFNFL_HIP=ON -DFNFL_MODEL=flash_next_coder`)

48-layer Qwen3.8-Flash-Next (`D=2560`, 256 routed experts + Q2_0 MTP draft `blk.48`, `IQ1_M` / `IQ2_S` / `IQ3_XXS` / `IQ3_S`) running **100% VRAM-resident** on 2× RX 6900 XT 16GB (`14.43 GiB/card` weights, `0.37 GiB/card` free at `-c 32768`, zero CPU expert offload, `--fnfl-spec-d 2`):

| Workload | Prefill (`pp`) | Decode (`tg`) | MTP Acceptance | Verification |
|---|---:|---:|---:|---|
| **Code / Math (`fib(20)`)** | — | **64.7 t/s** | 80.7% (`260/322`) | Exact Python output (`6765`) |
| **Greedy Determinism (2 runs)** | — | **68.6 t/s** | `2.78 tok/step` | 100% token-identical |
| **C++20 LRU Cache (512t)** | — | **55.8 t/s** | 62.1% (`283/456`) | Clean C++20 implementation |
| **Needle-in-Haystack (2K / 13K / 24K)** | **878 / 1,044 / 1,036 t/s** | **60.4 / 65.4 / 67.3 t/s** | **77.3% / 90.3% / 93.3%** | **100% needle recall** (all 3 depths) |

#### Gemma 4 26B-A4B (`general.architecture = "gemma4"`, auto-dispatched)

30-layer Gemma 4 MoE (`D=2816`, 25 SWA-1024 + 5 Global 512-dim layers, 128 experts top-8 + parallel shared MLP, `UD-IQ4_XS`) with optional 4-layer `-md` MTP assistant (`mtp-gemma-4-26B-A4B-it-Q8_0.gguf`) chained inside a single HIP/CUDA verify graph (`6.56 GiB/card` weights, `8.41 GiB/card` free at `-c 32768`, `0.00 ms` host overhead; also fits single-card via `--fnfl-single-card 0` at `12.65 GiB`, `1.66 GiB` free):

| Workload (2× RX 6900 XT, `UD-IQ4_XS`) | Stock `llama.cpp` (ROCm) | Chinook 1× GPU (no MTP) | **Chinook 2× GPU + MTP (`d=3` / `d=4`)** | Speedup vs Stock |
|---|---:|---:|---:|---:|
| **Short Code (`fib(20)`, greedy)** | 78.5 t/s | 93.0 t/s | **226.6 / 243.1 t/s** *(94.0% / 91.3% MTP)* | **2.89–3.10×** *(100% exact)* |
| **Math Step-by-Step (160t, greedy)** | 79.3 t/s | — | **222.8 t/s** *(`d=3`)* | **2.81×** *(100% exact)* |
| **C++20 LRU Cache (384t, greedy)** | 79.0 t/s | 92.6 t/s | **200.5 t/s** *(fixed `d=4`)* / **212.4 t/s** *(v0.4 batched P2P + adaptive-d)* | **2.54–2.69×** *(100% exact)* |
| **Python Refactor (384t, greedy)** | 78.1 t/s | 91.6 t/s | **218.1 / 214.8 t/s** *(83.7% / 79.1% MTP)* | **2.75–2.79×** |
| **Long Prefill (5K / 12K, FA2 + HSH)** | — | — | **1,830 / 1,625 t/s** *(v0.7.0 prefill)* | **1.41× / 1.51×** vs v0.3.0 |
| **Needle-in-Haystack (2K / 13K / 24K)** | 62.0 t/s *(13K)* | — | **208.6 / 197.5 / 174.5 t/s** *(pre-v0.7 `1,205 / 907 / 760` pp)* | **3.19×** *(100% recall, all 3 depths)* |

#### Qwen3.8-27B & Qwen3.5 Dense-Hybrid Family (`general.architecture = "qwen35"`, auto-dispatched)

Dynamic-GGUF dense-hybrid engine (64L `D=5120`, `FFN=17408`, 48 GDN + 16 Full Attn + bundled `blk.64` MTP + native Q8 **DFlash2** `--fnfl-dflash2` block drafting, supporting `Q4_0 / Q8_0 / Q4_K / Q5_K / Q6_K / IQ4_NL / IQ4_XS / BF16 / F32`) running 100% VRAM-resident on 2× RX 6900 XT (`9.60 GiB/card` with auto `--fnfl-host-embd`, `2.50 / 5.00 GiB` free at `-c 32768` even with 1.84 GiB Q8 DFlash2 loaded on GPU0; also supports `--fnfl-pc` host-RAM state blobs & shared-prefix checkpoints — **11.9 ms** warm adopt on 2.2K tokens vs 11.3 s cold — and scales dynamically to smaller dense models like `Qwen3.5-9B` single-card):

| Workload (2× RX 6900 XT, `Q5_K_M`) | Stock `llama.cpp` (ROCm) | Chinook Bundled MTP (`d=3`) | **Chinook + DFlash2 Q8 (`d=7`, default)** | Speedup vs Stock | Verification |
|---|---:|---:|---:|---:|---|
| **Code Edit / Refactor (`edit`, greedy)** | ~20.1 t/s | **75.8 t/s** *(80.7 w/ lk6)* | **110.4 t/s** | **5.49×** | **100% exact** |
| **Short Code (`fib(20)`, greedy)** | 20.8 t/s | **74.4 t/s** | **103.8 t/s** *(87.2% DF2)* | **4.99×** | **100% exact** |
| **Math Step-by-Step (256t, greedy)** | 20.9 t/s | **72.7 t/s** | **93.5 t/s** *(84.9% DF2)* | **4.47×** | **100% exact** |
| **Python Refactor (384t, greedy)** | 20.8 t/s | **70.5 t/s** | **90.0 t/s** | **4.33×** | **100% exact** |
| **C++20 LRU Cache (384t, greedy)** | 20.9 t/s | **67.0 t/s** | **84.5 t/s** | **4.04×** | **100% exact** |
| **Multi-Turn Prefix Adopt (`--fnfl-pc`, 2.2K)** | 11,324 ms *(cold)* | — | **11.9 ms** *(287 MiB RAM adopt)* | **950×** *(prefill)* | **100% exact** |
| **22.4 GiB `Q6_K_L` (`orcarouter`)** | — | **64.1 t/s** *(`11.22 GiB/card`, `3.68 GiB` free)* | — | — | Verified `Q6_K`/`Q4_0`/`Q8_0` |
| **Long Prefill (5K / 12K, WY GDN + FA2 + HSH)** | — | **305.3 / 292.2 t/s** *(v0.7.0)* | — | **1.41× / 1.40×** vs v0.5.0 | **100% exact** |
| **Long-Context 22.5K NIAH (`--fnfl-kv-format fwht_q4`)** | — | **51.0 t/s** *(vs `26.1` FP16; 128K fits w/ `4.14/4.46 GiB` free)* | — | **+95%** *(v0.7.0)* | **100% verbatim recall** |
| **Needle-in-Haystack (2K / 13K / 24K)** | 19.8 t/s *(13K)* | **47.0 / 32.6 / 24.2 t/s** *(pre-v0.5 `199 / 125 / 91` pp)* | — | **1.65×** *(13K)* | **100% recall** (all 3 depths) |
| **`Qwen3.5-9B` (`Q4_K_M`, 1× 6900 XT)** | — | **73.1 t/s** *(15.5K warp FP16, +40%)* · **79.8 t/s** *(44K `fwht_q4`)* · **812.3 t/s** *(5K pp)* | — | **1.92×** *(5K pp)* | Verified TP=1 (`128K` fits w/ `9 GiB` free) |

#### Inkling-2-Mini (+ DSpark) & Qwen3.6-35B-A3B on 2× RX 6900 XT (auto-dispatched)

| Model (2× RX 6900 XT, ROCm HIP) | No Draft | **With Auto DSpark (`d=3`)** | Speedup | Verification |
|---|---:|---:|---:|---|
| **`Inkling-2-Mini` (`GSQ-RCO-IQ3_S`)** | `57.0 t/s` *(`17.5 ms/step`)* | **`108.2 t/s`** *(fact, `3.17 tok/step`)* / **`92.1 t/s`** *(code; **`100.9 t/s`** `NVFP4` code)* | **1.90×** | **100% exact** *(with `dspark-*-Q8_0`; 0 GiB spill at 10.9 GiB cap in v0.9.3)* |
| **`Qwen3.6-35B-A3B` (`UD-IQ3_XXS`)** | **`104.7 t/s`** *(5K/12K pp: **`1,501 / 1,359 t/s`**)* | — *(supports bundled MTP & `--fnfl-dflash2`)* | **1.16× / 1.15×** *(pp)* | Verified TP=2 |

### NVIDIA Volta — 2× Tesla V100 32GB PCIe (`UD-Q8_K_XL`, `-DFNFL_HIP=OFF`)

Measured on 2× V100 32GB PCIe (`sm_70`, CUDA 12.9, `-np 4 -c 1048576`, pooled Q8 KV, sparse draft, `--fnfl-adaptive-d 1`, `--fnfl-lookup 6`, `--fnfl-pc-evict-only --fnfl-pc-min-tokens 1024 --cache-ram 8192`; default `SPEC_D=3` since v0.6.2 with Dec 7 MTP weights, earlier rows noted at `d=2`):

| Workload | Stock `llama.cpp` Q8 | Base / Fixed FNFL Qwen4 | **Chinook (`-DFNFL_HIP=OFF`)** |
|---|---:|---:|---:|
| **Dec 7 MTP Suite (`d=3` default, PR #14)** | — | 293.7 t/s mean *(pre-Dec-7 `d=2`)* | **337.5 t/s mean** · **364.4 math** · **354.8 LRU** · **347.1 refactor** *(**+14.9%**)* |
| **Mechanical Refactor (`--fnfl-symbolic-draft`)** | — | 424.4 t/s *(MTP + `--fnfl-lookup 6`)* | **524.3 t/s agg** *(peak **553.5 t/s**, **1.24–1.32×**, 100% SHA-256 exact)* |
| **Code Edit / Refactor (`--fnfl-lookup`)** | 68.3 t/s | ~280 t/s | **380.6 t/s** *(5.57× vs stock; **382.7 t/s** w/ DFlash2 GPU sel)* |
| **Math + Thinking (1-slot, `d=2`)** | ~86 t/s | 318.3 t/s | **318–323 t/s** *(holds `d=2`, 0% loss)* |
| **Greedy Code Decode (1-slot, `d=2`)** | 68.3 t/s | 286.0 t/s | **286.8 t/s** *(4.2× vs stock, holds `d=2`)* |
| **High-Temp Prose `T=1.3` (`--fnfl-adaptive-d 1`)** | — | 189.5 t/s *(fixed `d=2`)* | **206.2 t/s** *(**+8.8%**, drops `d=2 → d=1`)* |
| **4-Way Concurrent Decode (`-np 4`)** | 105 t/s agg | 292.5–338.7 t/s agg | **357.9–377.4 t/s agg** *(Dec 7 MTP `d=3`/`d=2`; up to **406 t/s** w/ lookup)* |
| **1× V100 Single-Card Resident (`SR1`/`MS1`, `Q4_K_M`)** | 131–135 t/s *(4-slot)* | — | **172.5–183.8 t/s** *(1-slot)* · **217.8–224.7 t/s** *(4-slot)* · **4,231 t/s** *(29.8K pp)* |
| **13K Multi-Chunk Prefill** | 1,224 t/s | 6,010 t/s | **6,316 t/s** *(5.2× vs stock)* |
| **Evicted 12K Conv TTFT (`--fnfl-pc`)** | 1,899 ms | 1,899 ms | **123 ms** *(15.4× faster, 61.7 ms RAM adopt)* |
| **Per-Turn State Cache Tax (`--fnfl-pc-evict-only`)** | — | ~224 ms/turn | **0 ms/turn** *(snapshots only evicted slots ≥1024t)* |

VRAM footprint: **~28.9 / 32 GiB per V100** (~2.2 GiB/card free after CUDA graphs) with **1,048,576 pooled Q8 KV cells** (64 pages = 4× full 262K slots simultaneously), mlocked host-RAM PLE, and CPU vision (`0.0171` mean KLD / `95.49%` top-1 agreement vs BF16).

#### Gemma 4 26B-A4B on 2× Tesla V100 (`UD-IQ4_XS` + 4L `-md` MTP, auto-dispatched)

Measured on 2× Tesla V100 32GB PCIe (`sm_70`, CUDA 12.9, `-c 32768 -np 1`, `6.56 GiB/card` weights, `24.06 GiB/card` free; single-card via `--fnfl-single-card 0` uses `13.06 GiB` with `16.60 GiB` free):

| Workload (2× Tesla V100, `UD-IQ4_XS`) | Stock `llama.cpp` (CUDA) | Chinook 1× V100 + MTP (`d=4`) | **Chinook 2× V100 + MTP (`d=3` / `d=4`)** | Speedup vs Stock |
|---|---:|---:|---:|---:|
| **C++20 LRU Cache (384t, greedy)** | 93.1 t/s | **140.0 t/s** *(1.50× 2× stock!)* | **193.6 t/s** *(v0.3)* / **220.8 t/s** *(v0.8.1 auto SWA FA2)* | **2.08–2.37×** |
| **Math Step-by-Step (256t, greedy)** | 93.2 t/s | — | **184.5 / 173.0 t/s** *(82.3% / 73.9% MTP)* | **1.86–1.98×** |
| **Short Code (`fib(20)`, greedy)** | 93.6 t/s | 115.9 t/s | **171.1 / 161.0 t/s** *(73.2% / 66.5% MTP)* | **1.72–1.83×** *(100% exact)* |
| **Python Refactor (384t, greedy)** | 93.0 t/s | 113.8 t/s | **163.8 / 161.1 t/s** *(69.2% / 66.7% MTP)* | **1.73–1.76×** |
| **Long Prefill & 12K Decode (v0.8.1 SWA FA2)** | — | — | **1,528.1 / 1,354.7 t/s** *(5K / 12K pp)* · **206.8 t/s** *(12K decode)* | v0.7 FA2 + v0.8.1 `dot2` |
| **Needle-in-Haystack (2K / 13K / 24K)** | 85.6 t/s *(13K)* | — | **164.3 / 146.6 / 133.1 t/s** *(pre-v0.7 `1,046 / 835 / 724` pp)* | **1.71×** *(100% recall, all 3 depths)* |

#### Qwen3.8-27B on 2× Tesla V100 (`Q5_K_M` + bundled MTP or native DFlash2 Q8, auto-dispatched)

Measured on 2× Tesla V100 32GB PCIe (`sm_70`, CUDA 12.9, `Swift-1.5-Qwen3.8-27B-Q5_K_M.gguf`, `-c 32768 -np 1`, `10.01 GiB/card` weights, `17.73 / 20.2 GiB` free with Q8 DFlash2 loaded; single-card via `--fnfl-single-card 0` uses `19.73 GiB` with `8.71 GiB` free; `--fnfl-pc` adopts 2.2K-token state blobs in **28.9 ms** with exact parity):

| Workload (2× Tesla V100, `Q5_K_M`) | Stock `llama.cpp` (CUDA) | Chinook 1× V100 + MTP | Chinook 2× V100 + MTP (`d=4`) | **Chinook 2× V100 + DFlash2 Q8 (`d=7`)** | Speedup vs Stock | Verification |
|---|---:|---:|---:|---:|---:|---|
| **Code Edit / Refactor (`edit`, greedy)** | 33.3 t/s | — | **123.7 t/s** | **144.7 t/s** | **4.35×** | **100% exact** |
| **Short Code (`fib(20)`, greedy)** | 33.3 t/s | **59.8 t/s** *(1.80× 2× stock!)* | **124.7 t/s** | **135.1 t/s** *(87.2% DF2)* | **4.06×** | **100% exact** |
| **Math Step-by-Step (256t, greedy)** | 33.3 t/s | — | **110.6 t/s** | **121.8 t/s** *(84.9% DF2)* | **3.66×** | **100% exact** |
| **Python Refactor (384t, greedy)** | 33.3 t/s | **55.1 t/s** *(1.65× 2× stock!)* | **105.9 t/s** | **115.6 t/s** | **3.47×** | **100% exact** |
| **C++20 LRU Cache (384t, greedy)** | 33.3 t/s | **53.3 t/s** *(1.60× 2× stock!)* | **102.8 t/s** | **110.2 t/s** | **3.31×** | **100% exact** |
| **Long Prefill (2K / 8K / 13K, WY GDN + FA2)** | — | — | **787.1 / 719.3 / 660.8 t/s** *(v0.5.0)* | — | **1.31–2.48×** *(vs pre-v0.5)* | **100% exact** |
| **Long-Context Decode (13K / 24K / 128K `fwht_q4`)** | 29.6 t/s *(13K)* | — | **67.4 t/s** *(13K, 1.90×)* · **58.7 t/s** *(24K, 2.45×)* · **69.5 t/s** *(128K `fwht_q4`, 2.90×)* | **68.1 t/s** *(128K DF2)* | **1.90–2.90×** *(vs legacy FP16)* | **100% recall** |
| **Needle-in-Haystack (2K / 13K / 24K, pre-v0.5)** | 29.6 t/s *(13K)* | — | **73.5 / 46.1 / 33.6 t/s** *(pre-v0.5 `607 / 266 / 169` pp)* | — | **1.56×** *(13K)* | **100% recall** (all 3 depths) |

#### Inkling-2-Mini (Q8_0 & Native NVFP4 + DSpark), Inkling-2-Small (594B) & Ling-3.2-Air on 2× Tesla V100

Measured on 2× Tesla V100 32GB PCIe (`sm_70`, CUDA 12.9, auto-discovered sibling `dspark-Inkling-2-Mini-Q8_0.gguf`, 4-lanes/sub-block coalesced `dec8` + `dp4a` across quant formats, bitwise NVFP4 unpack, DSpark CUDA graph capture + fused `k_gemv_am`, auto `adaptive_d`, and auto 2 GiB GPU LRU expert cache):

| Model (2× Tesla V100, CUDA) | No Draft | **With Auto DSpark / LRU Cache (`d=4`)** | Speedup | Verification |
|---|---:|---:|---:|---|
| **`Inkling-2-Mini-Q8_0`** | `67.6 t/s` *(`14.8 ms/step`)* | **`111.1 t/s`** *(fact, `3.96 tok/step`, `mk 0.58 ms`)* / **`72.5 t/s`** *(code; **`77.3 t/s`** adaptive; `dp4a` -11.2% verify)* | **1.64×** | **100% exact** |
| **`Inkling-2-Mini-UD-Q8_K_XL` (Native NVFP4 + `.scale`)** | `58.0 t/s` *(`17.2 ms/step`)* | **`99.9 t/s`** *(fact, `3.80 tok/step`)* / **`68.2 t/s`** *(code; v0.5 bitwise NVFP4 +11.5% code, v0.8 auto `adaptive_d` +27.4% prose)* | **1.72×** | **100% exact** |
| **`Inkling-2-Small-IQ2_XXS-mix` (594B, 139.7 GiB)** | `3.7 t/s` *(mapped PCIe)* | **`7.9 t/s`** *(auto 2 GiB LRU cache, `49.1%` hit, `MTP-BF16 fwd 11.86 ms`, 3.77×)* | **2.1×** | **100% exact** *(5L folded head)* |
| **`Ling-3.2-Air` (`bailingmoe3`, `IQ2_S`)** | **`76.7 t/s`** *(5K/12K pp: **`736.2 / 603.8 t/s`**)* | — | **+10.6% / +7.4%** *(v0.8 pp)* | Verified TP=2 |
| **`Qwen4-35B-A3B-UD-Q6_K_XL`** | — | **`266.6 t/s`** *(bundled MTP + lookup; native `Q6_K` gu saves ~4.5–5.2 GB)* | — | Verified TP=2 |

### NVIDIA Pascal (`sm_61`): 2× GTX 1080 Ti 11GB (`GP102`, `-DFNFL_PASCAL=ON`)

Community-verified live on 2× GTX 1080 Ti (`sm_61`, 10.9 GiB each, CUDA 12.9, `-c 32768 -np 1`, `T=0`, zero Xids/wedges; Tesla P40 24 GB shares the same GP102 silicon and `sm_61` path and remains pending physical verification in [#3](https://github.com/danexpo/chinook/issues/3)):

| Model (`sm_61`, 32K ctx, `-np 1`) | Config | Decode (short / ~4K) | Prefill (~4K) | VRAM / Notes |
|---|---|---:|---:|---|
| **`Qwen4-35B-A3B` (`UD-IQ4_NL`)** | 2× GPU (auto cached-TP) | **50–52 / 44–47 t/s** | **878–1,058 t/s** | `10.5 GiB/card` (46/46 clean on `v0.9.1+`) |
| **`Qwen4-35B-A3B` (`GSQ-RCO-Q2_K_XL`)** | 2× GPU (`--fnfl-deterministic`) | **92–93 t/s** *(MTP)* · **59.6–63 t/s** *(off)* | — | 100% bit-exact MTP on vs `--spec-type none` (`v0.9.4`) |
| **`Qwen4-35B-A3B` (`UD-IQ4_NL`)** | 1× GPU (`--fnfl-single-card 0`) | **22–31 / 23–35 t/s** | **526–587 t/s** | Single-card expert cache |
| **`Gemma 4 26B-A4B` (`UD-IQ4_XS` + MTP `Q8_0`)** | 2× GPU | **44.7 / 47.1 t/s** | **288 t/s** | `7.7 GiB/card` (1× GPU refused early by VRAM pre-check) |
| **`Qwen3.8-27B` (`UD-Q5_K_M`)** | 2× GPU | **35.0 / 41.5 t/s** | **182 t/s** *(**198 t/s** w/ `FNFL_PASCAL_SGEMM=1`)* | `10.9–11.1 GiB/card` (+8.5% pp, ~48 MiB/card w/ SGEMM) |
| **`Qwen3.5-2B` (`Q4_K_M`)** | 1× GPU | **160 / 144 t/s** | **2,150 t/s** | `2.2 GiB` |
| **`Inkling-2-Mini` (`UD-IQ4_XS` + DSpark `Q8_0`)** | 2× / 1× GPU | **14.6 / 14.9 t/s** *(2×)* · **5.6 t/s** *(1×)* | **53 t/s** *(2×)* · **~3 t/s** *(1× host spill)* | `Q5_0`/`NVFP4`/`IQ4_NL` mixed quant; see host-spill note below |

---

## Architecture

```mermaid
flowchart LR
    API["llama-server<br/>OpenAI + Anthropic API · Jinja · Slots"] --> RT["Chinook Runtime<br/>Adaptive MTP · EV-tau · 6-gram Lookup · DFlash2 · State Cache"]
    RT --> CORE["Shared Engine Core (97%+ shared)<br/>40L Qwen4 (GDN + QSA + MoE + HC + PLE) · Pooled Q8 VMM KV · P2P Rings"]
    CORE -->|"-DFNFL_HIP=OFF"| CUDA["NVIDIA Volta Backend (sm_70)<br/>PTX mma.m8n8k4 · CUDA Graphs · 1.05M VMM KV · UD-Q8_K_XL"]
    CORE -->|"-DFNFL_HIP=ON"| HIP["AMD RDNA2 Backend (gfx1030)<br/>fn/hip_shim · fdot2 MMA · 0-Spill Experts · hipBLAS Prefill<br/>global_load_dwordx4 P2P · 2 MiB VMM KV · UD-Q4_K_XL"]
```

### Unified AMD RDNA2 HIP Backend (`-DFNFL_HIP=ON`)
- **Zero-regression single codebase (`fn/hip_shim/`):** Thin Wave32 (`gfx1030`) compatibility shim keeping NVIDIA V100 CUDA (`-DFNFL_HIP=OFF`) 100% untouched while sharing 97%+ of the engine.
- **Native `UD-Q4_K_XL` quant pipeline:** Native `IQ4_NL` embeddings, `Q5_K` & `Q6_K` routed experts and output head, load-time `Q5_K → Q8_0` conversion for `blk.40` draft tensors, and bundled MTP loading without a separate `-md` file.
- **ROCm KFD VMM multi-slot KV pool (`fn/model/kv_pool.cpp`):** Clamps allocation granularity to `≥ 2 MiB` and splits per-cell slices and fixed tails into uniform 2 MiB chunks to satisfy ROCm `hipMemSetAccess`, enabling `-np 2` / `-np 4` with live page reclaim.
- **RDNA2 prefill optimizations (`7.8×` vs initial port, `1.24×` faster than stock `llama.cpp`):**
  - Zero-LDS Wave32 DPP (`__builtin_amdgcn_mov_dpp`) + 2×-rate `v_dot2_f32_f16` (`__builtin_amdgcn_fdot2`) emulation for `mma884` & `mma884_rr`, with hoisted A/B fragment permutations across MoE, GDN, and QSA prefill (`ex_gu` 2.31×, `ex_dn` 2.23×, `gdn_recur` 1.28× faster, bit-exact against reference).
  - Exact head-tile sizing `m_blocks = (NH + 7) / 8` for QSA prompt attention and draft attention (`qsa_attend` 1.62× faster).
  - Eliminated 12.4 KB/thread (`ep_down_kernel`), 2.9 KB/thread (`ep_gate_up_kernel`), and `599` VGPR spills in `prompt_score_tc_kernel` (`fn/kernels/qsa/qsa.cu`) down to **0 B / 0 VGPR spills** (cutting `qsp_select` GPU time **4.18×** and holding VRAM flat at `+13 MiB` across `4K..128K` growing grids).
  - Cliff-safe `rocBLAS` Tensile HSH (`HIP_R_16F` output + `HIPBLAS_COMPUTE_32F`) fast paths for dense prefill (`pd_tc`, 2.5–2.7× faster) and HC (`hct_down`/`hct_up`, 1.96× faster) using exact power-of-2 `alpha` scaling to prevent FP16 range overflow, aliased small-row F32 staging, and OOM-safe fallback.
- **RDNA2 decode, joint multi-user & 2× GPU P2P optimizations:**
  - Direct non-cooperative `hc_sub_kernel` launch (`B ≥ 3` dynamic LDS union keeps `B = 1..6` under 32 KiB so all 52 blocks fit co-resident on 40 WGPs), eliminating ~20 µs/call of ROCm GWS cooperative dispatch overhead (`hc.sub` 1.48× faster: `4.54 → 3.07 ms` across 80 calls/step).
  - Full RDNA2 simultaneous multi-slot joint decode (`-np 2 -c 49152` → `232.3 t/s` aggregate, graph & eager): uncached `hipDeviceMallocUncached` allocation for `joint_rings` (`fn/xchg/xchg.cu`), WGP-aware cooperative grid capping in `attend.cu`, and non-cooperative split `down_wide`/`up_wide` launch for `hc_sub_joint` when LDS exceeds 32 KiB (`bps = 1`).
  - 80-CU decode grid widening across dense, MoE experts, QSA, and output head (`#ifdef FNFL_HIP`, keeping 3-lane joint grids at 72).
  - Single-instruction `global_load_dwordx4/x2 glc slc dlc + s_waitcnt vmcnt(0)` polling and `global_store_dwordx2 glc slc dlc` writes in `fn/xchg/xchg.cuh`, cutting two-card P2P round latency from `42 µs` to `34 µs`.

### Additional Auto-Dispatched Model Engines
- **Gemma 4 MoE + MTP Assistant (`fn/gemma4/`):** Automatically handles `general.architecture == "gemma4"` from the same `llama-server` binary on 1 or 2 GPUs (CUDA + ROCm HIP). Combines expert-parallel (`EP=2`) top-8 MoE (`IQ3_S`/`IQ4_XS`/`IQ4_NL`/`Q8_0`) with tensor-parallel shared MLP and fused `2·D` P2P AllReduce, ring-buffered SWA-1024 KV (<80 MiB/card at 32K ctx), proportional global RoPE, logit softcapping, and single-graph chained `-md` `gemma4-assistant` MTP drafting (`0.00 ms` host overhead).
- **Qwen3.8-27B / Qwen3.5 Dense-Hybrid (`fn/qwen35/`):** Automatically handles `general.architecture == "qwen35"` across the full 2B / 9B / 27B lineup and quant formats (`Q2_0`–`Q8_0`, `Q4_K`/`Q5_K`/`Q6_K`/`Q6_K_L`, `IQ4_NL`/`IQ4_XS`, `BF16`, `F32`) on 1 or 2 GPUs, with tied-head support, 16-lane/superblock `uint2` coalesced GEMV + fused SwiGLU, modulo-striped lossless TP=2 GDN sharding, bundled `blk.64` MTP, native DFlash2, and `--fnfl-lookup`.
- **Qwen3.5 / 3.6 MoE (`fn/qwen35moe/`):** Dedicated TP1/TP2 engine for `Qwen3.5/3.6-35B-A3B` and `122B-A10B` with coalesced `iq_quarter` IQ2/IQ3 decode, 4-warp `moe_q_kernel` across Q/K/IQ formats, bundled MTP, and external DFlash2 (`--fnfl-dflash2`, automatically skipping unused MTP VRAM upload).
- **Thinking Machines Inkling-2 (`fn/inkling2/`, `inkling2` & `inkling2_loop`):** Dedicated TP1/TP2 engine for **Inkling-2-Mini** (looped 24L → 48 visits) and **Inkling-2-Small** (594B with pinned host-RAM expert overflow, auto 2 GiB GPU LRU expert cache via `FNFL_INK_EXP_CACHE_MIB`, and legacy PR #32187 `shortconv_*` unfolding). Features standalone **DSpark** speculative decoding (`fn/inkling2/inkling2_dspark.*`, supporting both `dflash` `dspark-*-Q8_0.gguf` and `inkling2-mtp` `*-MTP-BF16.gguf` folded heads with sibling auto-discovery, CUDA/HIP graph capture, fused `k_gemv_am` argmax, coalesced BF16/K GEMV, adaptive `spec_d` via `FNFL_INK_ADAPTIVE_D=1`, and async H2D overlap), native **`NVFP4`** + per-expert `.scale` kernels, zero-LDS direct `float4` GEMV/MoE across `B=1..8`, unified 4-lanes/sub-block `dec8` coalesced decode across all 18 quant formats, and opt-in multi-threaded AVX2/F16C CPU host-expert GEMV (`FNFL_INK_CPU_EXPERTS=1`). Note: single-card runs that spill experts to host RAM work as a fits-or-not fallback, but prefill over host-spilled experts is very slow (~3 t/s on 4K prompts on 11 GB GPUs), so 2 GPUs (or keeping experts resident in VRAM) are recommended for long prompts.
- **GLM-4 MoE (`fn/glm4moe/`) & Bailing MoE 3 (`fn/bailingmoe3/`):** Dedicated TP1/TP2 engines for `GLM-4.5 / 4.5-Air / 4.6 / 4.7` and `Ling-3.2-Air` (KDA + absorbed MLA + grouped sigmoid MoE) with coalesced `Q8_0` / `Q4_0` / `IQ4_NL` / `Q4_K`–`Q6_K` GEMV kernels.

### Optional Dedicated NemoChonk-Volta Engine (`fn/nemochonk/`, Mistral 5 Nano, 2× V100)
- **Opt-in model-specific engine (`-DCHINOOK_NEMOCHONK=ON`):** Builds `fn/nemochonk/` plus a dedicated `fnfl-nemochonk-server` (OpenAI-compatible: `/v1/chat/completions` with streaming, tools and `reasoning_effort`, `/v1/completions`, `/v1/models`, `/health`) and `fnfl-nemochonk-parity` driver *alongside* the default Chinook `llama-server`. The regular Qwen4 / Gemma 4 / Qwen3.5[moe] / GLM 4 / BailingMoE3 / Inkling-2 dispatch is untouched. Volta-only (sm_70 `mma.sync.m8n8k4` Tensor Cores); `CHINOOK_NEMOCHONK=ON` is incompatible with `FNFL_HIP=ON`. NemoChonk files are licensed under the MIT + NO CLAUDE License (MITNC-1.0) in [`fn/nemochonk/LICENSE`](fn/nemochonk/LICENSE) — source-available, not OSI, with Anthropic / Claude expressly excluded from the grant per section 2; Chinook's root `LICENSE` stays unchanged MIT and is up to the upstream maintainer to accept or not.
- **Mistral 5 Nano (`NemoChonk-Nano-95B-A7B-Preview`):** 95B MoE / about 6.7B active per token, 40 trunk layers (32 GDP 3-step Householder + 8 DSA MQA with Lightning-Indexer top-2048) plus a depth-3 MTP block (`blk.40`), 512 routed experts top-10 + 1 shared, 3 static Hyper-Connection streams, MXFP4 (`block-32` E2M1 + UE8M0) experts over a Q8_0 trunk. Loads `NemoChonk-Nano-95B-A7B-Preview-MXFP4_MOE-Q8_0.gguf` + `mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf`. Trained for 1,048,576 context; bit-exact greedy MTP (64/64 at 8K, 64K and 125K) and lossless speculative-rejection sampling.
- **Headline perf on 2× Tesla V100 32GB (TP=2):** about **2,988 tok/s** pp4096 prefill by default (**3,315 tok/s** with the opt-in FP16 all-reduce, `NEMOCHONK_PF_AR_FP16=1`), about **124 tok/s** greedy MTP decode at 512 ctx, about **118 tok/s** at 8K, about **109 tok/s** at 64K, and **up to 352 K** context on two cards (1.06 GiB free at 256K, 0.05 GiB free at 352K; 368K does not fit). The parity tool's `--kv-gpu <id>` option moves the KV + indexer caches onto an optional third V100 and extends the usable context to **1,000,000** tokens at about 1,321 tok/s prefill.
- **Bit-exact default prefill and opt-in FP16 all-reduce:** The default path keeps the MXFP4 `mma.sync` MoE prefill with its GPU tile plan, chunkwise WY GDP and flash-style WMMA MQA kernels all on; it is bit-exact against the previous FP32-reduction default (0 differing logits out of 262,144 at 64 / 512 / 2,048 / 4,096 prompts). `NEMOCHONK_PF_AR_FP16=1` trades bit-exact for an extra 10% prefill and stays off by default. See [`docs/fnfl/nemochonk.md`](docs/fnfl/nemochonk.md) for the full flag table, long-context measurements and the on-GPU validation checklist.

### Qwen4-35B-A3B Core, Speculation & Multi-Slot Features
- **Full 40-layer Qwen4 architecture & 1M context:** `n_layer=40`, `D=2048`, `route_used=8`, `n_qsa=10`, `n_gdn=30`, PLE/engram, native `Q6_K`/`Q4_K`/`IQ4_XS`/`IQ3_S` routed expert codecs, single-card resident serving (`--fnfl-single-resident`), and up to **1,048,576 context positions per slot** via 18-bit QSA block selection (`v0.11.0`). Opt-in `--fnfl-qsa-cert` adds `SYM_INT8` certified exact 16-subset block selection (up to **2.54×** at 1M ctx on 6900 XT).
- **Native in-place BF16 PLE & `--fnfl-ple-gguf` override:** Keeps `per_layer_token_embd.weight` mapped directly in native `BF16` (no load-time `Q8_0` conversion or ~20 GiB anonymous heap copy, 0 VRAM impact; ~38.15 GiB host page cache on Qwen4-35B-A3B with `--fnfl-ple-table lazy` and `--fnfl-ple-warm on|off`), and supports pairing any `qwen4exp` GGUF quant with a standalone PLE shard of matching table shape via `--fnfl-ple-gguf <path>`.
- **FSB1 v2 Prompt State Cache & NVMe Persistence (`--fnfl-pc`, `--fnfl-pc-evict-only`, `--fnfl-pc-dir`):** Snapshots evicted slots (`≥ 1024` tokens) to host RAM with 0 ms/turn steady-state overhead and ~123 ms warm restore, protected by 256-bit SHA-256 engine identity fingerprints and 128-bit prefix checks. Opt-in `--fnfl-pc-dir <DIR>` / `--fnfl-pc-disk-gb <GB>` adds same-host NVMe restart persistence (**88.2 ms** cold-restart restore at 7.9K tokens) with quarantine-on-mismatch and `llamacpp:fnfl_pc_*` Prometheus counters.
- **Host-CPU Vision + LRU Embedding Cache (`--fnfl-vision-host-cache-mb`, `--fnfl-max-images`, `--fnfl-max-image-body-mb`):** Runs `mmproj-BF16.gguf` at 0 GiB VRAM with a 128-bit content-keyed host-RAM LRU cache (default `1024 MiB`, cutting repeated `640x480` image embeds from `1,744–1,858 ms` to `0.3–3.0 ms` with 100% bit-exact parity) and configurable request image/body limits.
- **Adaptive MTP + EV-tau + Lookup + Symbolic Refactor Drafter (`--fnfl-adaptive-d 1`, `--fnfl-mtp-tau ev`, `--fnfl-lookup 6`, `--fnfl-symbolic-draft`):** Per-step expected-throughput gating, zero-cost 6-gram lookup, opt-in bit-exact `W<=7` CPU symbolic refactor drafting (**1.42×** on mechanical code refactors: `321.2 -> 455.6 t/s` on 2× 6900 XT), GPU sampling penalties under MTP, opt-in `--reasoning-loop-detect`, and `--spec-type none` / `--fnfl-spec-d 0` MTP weight skipping (freeing ~323–440 MiB/card).
- **Native CUDA/HIP DFlash2, Hybrid Dual-Drafter & Experimental Volta Top-K (`--fnfl-dflash2`, `--fnfl-dflash2-retrieve 32`, `--fnfl-hybrid`, `-DFNFL_QWEN4_TOPK`, `--fnfl-route-norm-k`):** `B ≤ 8` (`d ≤ 7`) single-slot verify, zero-VRAM GPU selector (-16.7% draft step), 32K int8 far-KV passage retrieval, online per-request bandit routing between MTP and DFlash2, and experimental Volta `sm_70` extended top-k routing with Watch Your Norms Eq. 4 rescaling.

---

## Quick Start

For full hardware presets, workload recommendations (coding agents, NVMe prompt cache, vision LRU, 128K-1M context, LoRA, symbolic draft), and gotchas, see the **[Configuration Guide (`docs/configuration.md`)](docs/configuration.md)**.

### One-Command Installer (CUDA & ROCm)

```bash
# Auto-detects CUDA (sm_70 / sm_61 / ...) or ROCm HIP (gfx1030), builds pinned CPU ggml, llama-server, and runs unit tests:
./tools/install.sh

# Explicit target overrides:
./tools/install.sh --hip --arch gfx1030     # AMD RX 6900 XT (ROCm)
./tools/install.sh --cuda --arch 70         # NVIDIA Tesla V100 (Volta)
./tools/install.sh --cuda --arch 61         # NVIDIA Tesla P40 (Pascal — auto-enables -DFNFL_PASCAL=ON: 30-SM / <=48 KiB)

# Preview Chinook's zero-flag auto-config plan without loading weights:
CHINOOK_EXPLAIN=1 ./build-chinook-*/bin/llama-server -m /path/to/model.gguf
```

> **NVIDIA Pascal (`sm_61`, GP102 / GTX 1080 Ti / Tesla P40) note:** Building with `--arch 61` (CUDA 12.x) automatically enables `-DFNFL_PASCAL=ON` (30-SM grids, ≤48 KiB shared memory across every kernel, non-cooperative HC launches, capped cooperative attention grids, `%globaltimer` poll deadlines, native GP102 `dp4a` INT8 dot products, and FP32 FMA MMA emulation in `fn/kernels/mma_sm61.cuh`). Verified live on 2× GTX 1080 Ti (`sm_61`, CUDA 12.9) across **Qwen4-35B-A3B**, **Gemma 4 26B-A4B (+ MTP)**, **Qwen3.8-27B / Qwen3.5**, and **Inkling-2-Mini (+ DSpark)**; physical Tesla P40 24 GB verification is still pending ([#3](https://github.com/danexpo/chinook/issues/3)). Pass `-np 1` on `qwen4exp` if your driver does not expose CUDA VMM (`cuMemCreate`). Opt-in `FNFL_PASCAL_SGEMM=1` widens FP16 prefill GEMMs to native FP32 `cublasSgemm` (~48 MiB extra VRAM/card, **+8.5%** prefill on dense `Qwen3.8-27B`; no gain on `gemma4` MoE). For `inkling2`, single-card host-expert spill works for short prompts (~5.6 t/s) but is very slow on long prefills (~3 t/s on 4K prompts), so use 2 cards when experts do not fit in a single card's VRAM.

### Option A: Build & Run on 2× AMD RX 6900 XT (ROCm HIP)

```bash
# 1. Build the symbol-prefixed CPU ggml helper library (one-time, fetches pinned ggml via tools/get-ggml.sh)
./tools/build-ggml-cpu.sh

# 2. Configure and build for RDNA2 (gfx1030)
# FNFL_MODEL also accepts flash_next_coder and flash_next.
# ROCM_PATH / -DCMAKE_HIP_FLAGS prevent Clang from mis-detecting /opt/rocm/lib/lib on Arch/ROCm 7.2+
ROCM_PATH=/opt/rocm HIP_PATH=/opt/rocm PATH="/opt/rocm/bin:$PATH" \
cmake -S . -B build-chinook-hip \
  -DCMAKE_BUILD_TYPE=Release \
  -DFNFL_HIP=ON \
  -DFNFL_MODEL=qwen4 \
  -DCMAKE_HIP_ARCHITECTURES=gfx1030 \
  -DCMAKE_HIP_FLAGS="--rocm-path=/opt/rocm -L/opt/rocm/lib" \
  -DLLAMA_BUILD_UI=OFF \
  -DLLAMA_USE_PREBUILT_UI=OFF \
  -DFNFL_GGML_DIR="$(pwd)/build-fnflggml"

cmake --build build-chinook-hip --target llama-server fnfl-adaptive-test fnfl-host-decode-test fnfl-safety -j "$(nproc)"
./build-chinook-hip/bin/fnfl-adaptive-test
./build-chinook-hip/bin/fnfl-host-decode-test
./build-chinook-hip/bin/fnfl-safety state-blob-test

# Launch Qwen4-35B-A3B (includes mandatory HSA_ENABLE_SDMA=0 HSA_USERPTR_FOR_PAGED_MEM=0 and --fnfl-pc-evict-only)
MODEL_PATH=/path/to/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf \
CHINOOK_MMPROJ=/path/to/mmproj-BF16.gguf \
  ./chinook-hip-run.sh

# Launch Gemma 4 26B-A4B + MTP Assistant (auto-dispatched by the same binary; add --fnfl-single-card 0 for 1 GPU)
HSA_ENABLE_SDMA=0 HSA_USERPTR_FOR_PAGED_MEM=0 \
  ./build-chinook-hip/bin/llama-server \
  -m /path/to/gemma-4-26B-A4B-it-UD-IQ4_XS.gguf \
  -md /path/to/mtp-gemma-4-26B-A4B-it-Q8_0.gguf \
  -np 1 -c 32768 --fnfl-spec-d 4 --host 127.0.0.1 --port 8080

# Launch Qwen3.8-27B with bundled MTP or native Q8 DFlash2 (auto-dispatched; auto-enables --fnfl-host-embd on 16GB cards & draft subset)
HSA_ENABLE_SDMA=0 HSA_USERPTR_FOR_PAGED_MEM=0 \
  ./build-chinook-hip/bin/llama-server \
  -m /path/to/Qwen3.8-27B-Q5_K_M.gguf \
  --fnfl-dflash2 /path/to/qwen38-27b-dflash2 \
  --fnfl-pc -np 1 -c 32768 --host 127.0.0.1 --port 8080

# Launch Inkling-2-Mini with DSpark (auto-discovers sibling dspark-*.gguf, or pass -md explicitly)
HSA_ENABLE_SDMA=0 HSA_USERPTR_FOR_PAGED_MEM=0 \
  ./build-chinook-hip/bin/llama-server \
  -m /path/to/Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf \
  -md /path/to/dspark-Inkling-2-Mini-Q8_0.gguf \
  -np 1 -c 8192 --host 127.0.0.1 --port 8080
```

Useful overrides for `chinook-hip-run.sh`:
- `CHINOOK_HOST` / `CHINOOK_PORT` (default `127.0.0.1` / `8080`)
- `CHINOOK_PARALLEL` / `CHINOOK_CTX` (default `2` slots / `32768`; `-np 4 -c 32768` and `-np 1 -c 49152` also verified)
- `CHINOOK_MMPROJ` / `CHINOOK_VISION_THREADS` (optional; requires **`mmproj-BF16.gguf`**, runs 100% on host CPU with 0 GiB VRAM)
- `CHINOOK_PC` / `CHINOOK_CACHE_RAM` / `CHINOOK_PC_MIN_TOKENS` (default `evict` / `8192` MiB / `1024` tokens; set `CHINOOK_PC=off` to disable)
- `CHINOOK_SPEC_D` / `CHINOOK_ADAPTIVE_D` / `CHINOOK_MTP_TAU` / `CHINOOK_LOOKUP` (default `4` / `1` / `ev` / `6`)

### Option B: Build & Run on 2× NVIDIA Tesla V100 (CUDA 12.x)

```bash
# 1. Build the symbol-prefixed CPU ggml helper library (one-time)
./tools/build-ggml-cpu.sh

# 2. Configure and build for Volta (sm_70)
cmake -S . -B build-fnfl-dev -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DFNFL_HIP=OFF \
  -DCMAKE_CUDA_ARCHITECTURES=70 \
  -DLLAMA_BUILD_UI=OFF \
  -DLLAMA_USE_PREBUILT_UI=OFF \
  -DFNFL_GGML_DIR="$(pwd)/build-fnflggml"

ninja -C build-fnfl-dev -j "$(nproc)" llama-server fnfl-safety fnfl-adaptive-test fnfl-host-decode-test
./build-fnfl-dev/bin/fnfl-safety state-blob-test
./build-fnfl-dev/bin/fnfl-adaptive-test
./build-fnfl-dev/bin/fnfl-host-decode-test

# Launch Qwen4-35B-A3B (UD-Q8_K_XL + MTP Q8_0 + CPU vision, defaults to SPEC_D=3)
MODEL_DIR=/path/to/qwen4-35b-a3b-q8 ./fnfl-qwen4-run.sh

# Update existing Unsloth Qwen4-35B-A3B GGUF / standalone mtp-*.gguf files with the Dec 7 MTP weights
# (zero pip dependencies; downloads only blk.40.* bytes and verifies SHA-256 before writing in place)
python3 scripts/graft-qwen4-mtp.py /path/to/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf
python3 scripts/graft-qwen4-mtp.py /path/to/mtp-Qwen4-35B-A3B-Q8_0.gguf

# Launch Gemma 4 26B-A4B + MTP Assistant (auto-dispatched; add --fnfl-single-card 0 for 1× V100)
./build-fnfl-dev/bin/llama-server \
  -m /path/to/gemma-4-26B-A4B-it-UD-IQ4_XS.gguf \
  -md /path/to/mtp-gemma-4-26B-A4B-it-Q8_0.gguf \
  -np 1 -c 32768 --fnfl-spec-d 3 --host 127.0.0.1 --port 8080

# Launch Qwen3.8-27B with bundled MTP (auto-dispatched; add --fnfl-single-card 0 for 1× V100)
./build-fnfl-dev/bin/llama-server \
  -m /path/to/Qwen3.8-27B-Q5_K_M.gguf \
  -np 1 -c 32768 --fnfl-spec-d 4 --host 127.0.0.1 --port 8080

# Launch Inkling-2-Mini (Q8_0 or NVFP4 UD-Q8_K_XL; auto-discovers sibling dspark-Inkling-2-Mini-Q8_0.gguf)
./build-fnfl-dev/bin/llama-server \
  -m /path/to/Inkling-2-Mini-Q8_0.gguf \
  -np 1 -c 8192 --host 127.0.0.1 --port 8080
```

---

## Native CUDA DFlash2 & Hybrid Dual-Drafter (2× V100)

Chinook includes a native CUDA implementation of the **DFlash2** parallel block speculative drafter (`fn/dflash2/`), tested against [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) (`L=5`, `D=2048`, `FFN=6144`, `16Q/2KV` GQA, `W=2048` sliding-window FP16 KV ring, dynamic grouped causal conv `k=2, g=16`, and host-resident BF16 rank-256 top-16 candidate selector):

- **Pure MTP (default):** `./fnfl-qwen4-run.sh` (`SPEC_D=3`, `ADAPTIVE_D=1`, `MTP_TAU=ev`, `LOOKUP=6`; updated Dec 7 MTP weights push 2x V100 single-slot decode from 293.7 to 337.5 t/s mean across code/math/refactor/prose, and 2x RX 6900 XT `UD-Q4_K_XL` at `d=4` from 204.4 to 252.3 t/s mean).
- **Pure DFlash2 + 32K Retrieval:** `FNFL_DFLASH2=/path/to/dflash2 ./fnfl-qwen4-run.sh` (`SPEC_D=7`, `DFLASH2_TAU=ev`, `DFLASH2_RETRIEVE=32`).
- **Hybrid Dual-Drafter:** `FNFL_DFLASH2=/path/to/dflash2 FNFL_HYBRID=1 ./fnfl-qwen4-run.sh` (online bandit routing between MTP and DFlash2 per request).

| Workload (512t / 32K Context / 4×256t, `lookup=6` unless noted) | MTP (`d=2`, adapt+`ev`) | DFlash2 (`d=7`, `ev`, `ret=0`, `lk=0`) | DFlash2 (`d=7`, `ev`, `ret=32`, `lk=0`) | **Hybrid (`MTP + DF2 + ret=32 + ev + lk=6`)** | Parity |
| --- | ---: | ---: | ---: | ---: | --- |
| **Greedy Math** | 295.6 t/s | — | — | **339.5 t/s** *(**+14.9%** vs MTP)* | Bit-exact |
| **Greedy Code** | **280.7 t/s** | 258.1 t/s | 256.8 t/s | 268.8 t/s | Bit-exact |
| **Greedy Think** | **299.7 t/s** | — | — | 285.6 t/s | Bit-exact |
| **Code Edit (`lookup=6`)** | **316.0 t/s** | — | — | 299.8 t/s | Bit-exact |
| **T=1.0 Think (3× avg)** | 247.5 t/s | — | — | **251.4 t/s** *(**+1.6%** vs MTP)* | Lossless |
| **T=1.0 Prose (3× avg)** | **219.8 t/s** | — | — | 214.8 t/s *(**+20.7%** vs DF2-only)* | Lossless |
| **32K Code Recall Greedy** | 405.1 t/s | 280.6 t/s *(AL 4.08)* | 328.7 t/s *(AL 5.26, **+17.1%**)* | **439.0 t/s** *(**+8.4%** vs MTP, 7-tok lk)* | Bit-exact |
| **32K Code Recall Think** | **265.4 t/s** | 233.2 t/s | 229.6 t/s | 249.0 t/s | Bit-exact |
| **4-way Concurrent (4×256t)** | **349.3 t/s** *(102–108/slot)* | — | — | **334.6 t/s** *(97–102/slot, joint MTP)* | Bit-exact |

---

## Credits & Upstream Lineage

Chinook builds directly on the FNFL ecosystem and wider open-source inference community:

- **[`bitexploder/fnfl-v100`](https://github.com/bitexploder/fnfl-v100)** — Created the original from-scratch **FNFL** ("Flash Next For Life") Volta inference engine (`v0.1`–`v0.5.0`): custom `sm_70` CUDA kernels for GEMM, MoE, GDN, QSA, and PLE; 2-card tensor-parallel CUDA graphs and ring exchange; pooled 8-bit multi-slot KV caching; speculative MTP decoding; and concurrent reader-beside-writer scheduling.
- **[`apschaefer/fnfl-v100-cpuvision-ablit`](https://github.com/apschaefer/fnfl-v100-cpuvision-ablit)** — Added `--fnfl-vision-host` (host-CPU vision projection reclaiming ~0.8 GiB/card), image-handling fixes based on upstream reports by [@odyssey1794](https://github.com/bitexploder/fnfl-v100/issues/4), `tools/get-ggml.sh`, and Docker tooling.
- **[`random25252/fnfl-v100`](https://github.com/random25252/fnfl-v100)** (`iq3s-swift` branch) — Authored the exchange-route switches, prefill optimizations, and zero-cost n-gram lookup drafting (`--fnfl-lookup N`).
- **[`keberhart/fnfl-v100-draft-substitution`](https://github.com/keberhart/fnfl-v100-draft-substitution)** — Authored the host-RAM prompt state cache (`--fnfl-pc`), OpenAI/Prometheus draft telemetry, and per-slot AIMD adaptive draft depth controller.
- **[`danexpo/fnfl-v100-qwen4`](https://github.com/danexpo/fnfl-v100-qwen4)** — Original Qwen4-35B-A3B V100 port, DFlash2/Hybrid drafter, and initial RDNA2 HIP lineage.
- **[`ggml-org/llama.cpp`](https://github.com/ggml-org/llama.cpp)** — HTTP server (`llama-server`), OpenAI/Anthropic API layers, Jinja chat templating, tokenizer, and `ggml` foundation.
- **Qwen Team**, **Thinking Machines**, & **Unsloth** — For `Qwen4-35B-A3B`, `Inkling-2` / `DSpark`, and the `UD-Q8_K_XL` / `UD-Q4_K_XL` / `NVFP4` / `MTP` / `mmproj` releases.
- **[`theMadCatter/NemoChonk-Volta`](https://github.com/theMadCatter/NemoChonk-Volta)** (**Chris / KD0CQ - TheMadCatter**) — Authored the dedicated Volta (sm_70) inference engine for **Mistral 5 Nano** (`NemoChonk-Nano-95B-A7B-Preview`, 95B MoE, MXFP4 experts + Q8_0 trunk + depth-3 MTP), ported into Chinook under `fn/nemochonk/` and the `fnfl-nemochonk-{server,parity}` tools behind `-DCHINOOK_NEMOCHONK=ON`. The NemoChonk-authored files carry the MIT + NO CLAUDE License (MITNC-1.0, `LicenseRef-MITNC-1.0`) in [`fn/nemochonk/LICENSE`](fn/nemochonk/LICENSE); Chinook's root `LICENSE` stays unchanged MIT. The tile-planned MXFP4 `mma.sync` MoE prefill, chunkwise WY GDP prefill and flash-style WMMA MQA attention kernels cited by that project are inspired by published work by [IKISUGI](https://github.com/kuraneko1/IKISUGI) and [Strata](https://github.com/Niko1221/Strata); other V100 engines for this model include [Project Maya](https://github.com/mw00/project-maya) and [ninfer TP2](https://github.com/odyssey1794/ninfer-all-nemochonk-tp2).
- **Mistral AI** — For releasing **Mistral 5 Nano** (`mistralai/NemoChonk-Nano-95B-A7B-Preview`) under the Mistral 5 Ecosystem Open-Weight License.

---

## Documentation
- Recommended presets, workload flags, and hardware tuning: [`docs/configuration.md`](docs/configuration.md)
- Release history and experimental status notes: [`CHANGELOG.md`](CHANGELOG.md)
- Detailed upstream FNFL engine architecture, kernel design, and internals: [`docs/fnfl/`](docs/fnfl/)
- Optional NemoChonk-Volta engine (Mistral 5 Nano, `-DCHINOOK_NEMOCHONK=ON`): [`docs/fnfl/nemochonk.md`](docs/fnfl/nemochonk.md)

<p align="center">
  <img src="media/chinook-mark.svg" alt="Chinook Emblem" width="76">
</p>
