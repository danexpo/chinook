# Chinook

**A unified dual-GPU CUDA & ROCm HIP speculative LLM inference engine** built for older workhorse silicon — running **Qwen4-35B-A3B** at **3–5.6× stock `llama.cpp`** on both **2× NVIDIA Tesla V100 32GB (`sm_70`, CUDA 12.9)** and **2× AMD Radeon RX 6900 XT 16GB (`gfx1030`, ROCm 7.2+)** from a single codebase (`-DFNFL_HIP=OFF` / `-DFNFL_HIP=ON`).

Chinook evolves out of [`danexpo/fnfl-v100-qwen4`](https://github.com/danexpo/fnfl-v100-qwen4) and the Volta **FNFL** ("Flash Next For Life") engine lineage, unifying custom tensor-parallel P2P ring kernels, pooled VMM Q8 KV caching, adaptive MTP + EV-tau speculation, 6-gram lookup drafting, host-RAM prompt state caching, and native DFlash2/Hybrid drafting across both NVIDIA and AMD hardware.

---

## Performance

### 1. AMD RDNA2 — 2× Radeon RX 6900 XT 16GB (`UD-Q4_K_XL`, `-DFNFL_HIP=ON`)

All measurements on 2× RX 6900 XT 16GB PCIe (`gfx1030`, ROCm 7.2.4, `HSA_ENABLE_SDMA=0 HSA_USERPTR_FOR_PAGED_MEM=0`, bundled `blk.40` MTP, `--fnfl-spec-d 4 --fnfl-adaptive-d 1 --fnfl-mtp-tau ev --fnfl-lookup 6`):

| Workload | Stock `llama.cpp` (ROCm) | Initial HIP Port | **Chinook (`-DFNFL_HIP=ON`)** | Speedup vs Stock |
|---|---:|---:|---:|---:|
| **Short Code (Fibonacci, greedy)** | 58.8 t/s | — | **207.5 t/s** | **3.53×** *(100% exact parity)* |
| **256-tok Python Code (LRU Cache)** | ~59.0 t/s | 160.5 t/s | **202.3 t/s** | **3.43×** *(+26% vs port v1)* |
| **256-tok Code Refactor / Edit** | ~81.0 t/s | 213.0 t/s | **238.0 t/s** | **2.94×** *(+12% vs port v1)* |
| **Long Context Decode (44.6K ctx)** | ~70.0 t/s *(40K)* | — | **145.0 t/s** | **2.07×** |
| **4-Way Concurrent (`-np 4 -c 32768`)** | — | — | **146–181 t/s / slot** | Live VMM page reclaim |
| **20K-Token Prefill** | 2,380 t/s | 376.6 t/s | **1,884.3 t/s** | **5.00×** vs port v1 *(10.74 s)* |

- **100% VRAM-resident:** ~21.7 GiB weights (~11 GiB/card), zero host-RAM engram offloading required; remaining ~5 GiB/card supports `-np 2` / `-np 4` at `-c 32768` (pooled 2 MiB ROCm VMM KV pages) or up to `-c 49152` single-slot.
- **100% greedy parity:** Verified character-for-character identical to stock `llama.cpp` across arithmetic, Fibonacci, and multi-block code generation.

### 2. NVIDIA Volta — 2× Tesla V100 32GB PCIe (`UD-Q8_K_XL`, `-DFNFL_HIP=OFF`)

<p align="center">
  <img src="media/fnfl-qwen4-improvements.png" alt="2x V100 headline improvements: 380.6 t/s code editing, 6,316 t/s prefill, 123 ms evicted TTFT, 1.05M pooled Q8 KV cells, +8.8% adaptive depth, 0.017 KLD near-BF16 UD-Q8_K_XL" width="100%">
</p>

All measurements on 2× V100 32GB PCIe (`sm_70`, CUDA 12.9, `-np 4 -c 1048576`, pooled Q8 KV, sparse draft, `SPEC_D=2`, `--fnfl-adaptive-d 1`, `--fnfl-lookup 6`, `--fnfl-pc-evict-only --fnfl-pc-min-tokens 1024 --cache-ram 8192`):

| Workload | Stock `llama.cpp` Q8 | Base / Fixed FNFL Qwen4 | **Chinook (`-DFNFL_HIP=OFF`)** |
|---|---:|---:|---:|
| **Code Edit / Refactor (`--fnfl-lookup`)** | 68.3 t/s | ~280 t/s | **380.6 t/s** *(5.6× vs stock, 0.000 ms draft)* |
| **Math + Thinking (1-slot)** | ~86 t/s | 318.3 t/s | **318–323 t/s** *(holds `d=2`, 0% loss)* |
| **Greedy Code Decode (1-slot)** | 68.3 t/s | 286.0 t/s | **286.8 t/s** *(4.2× vs stock, holds `d=2`)* |
| **High-Temp Prose `T=1.3` (`--fnfl-adaptive-d 1`)** | — | 189.5 t/s *(fixed `d=2`)* | **206.2 t/s** *(**+8.8%**, drops `d=2 → d=1`)* |
| **4-Way Concurrent Decode (`-np 4`)** | 105 t/s agg | 292.5–338.7 t/s agg | **306.7–406 t/s agg** *(**349.3 t/s** pure MTP)* |
| **13K Multi-Chunk Prefill** | 1,224 t/s | 6,010 t/s | **6,316 t/s** *(5.2× vs stock)* |
| **Evicted 12K Conv TTFT (`--fnfl-pc`)** | 1,899 ms | 1,899 ms | **123 ms** *(15.4× faster, 61.7 ms RAM adopt)* |
| **Per-Turn State Cache Tax (`--fnfl-pc-evict-only`)** | — | ~224 ms/turn | **0 ms/turn** *(snapshots only evicted slots ≥1024t)* |

VRAM footprint: **~28.9 / 32 GiB per V100** (~2.2 GiB/card free after CUDA graphs) with **1,048,576 pooled Q8 KV cells** (64 pages = 4× full 262K slots simultaneously) and CPU vision.

---

## Architecture Highlights

### Unified AMD RDNA2 HIP Backend (`-DFNFL_HIP=ON`)
- **Zero-regression single codebase (`fn/hip_shim/`):** Thin Wave32 (`gfx1030`) compatibility shim keeping NVIDIA V100 CUDA (`-DFNFL_HIP=OFF`) 100% untouched while sharing 97%+ of the engine.
- **Native `UD-Q4_K_XL` quant pipeline:** Native `IQ4_NL` embeddings, `Q5_K` & `Q6_K` routed experts and output head, load-time `Q5_K → Q8_0` conversion for `blk.40` draft tensors, and bundled MTP loading without a separate `-md` file.
- **ROCm KFD VMM multi-slot KV pool (`fn/model/kv_pool.cpp`):** Clamps allocation granularity to `≥ 2 MiB` and splits per-cell slices and fixed tails into uniform 2 MiB chunks to satisfy ROCm `hipMemSetAccess`, enabling `-np 2` / `-np 4` with live page reclaim.
- **RDNA2 prefill optimizations (`5.0×` speedup over initial port):**
  - Native 2×-rate RDNA2 `v_dot2_f32_f16` (`__builtin_amdgcn_fdot2`) + quad XOR shuffles for Wave32 `mma884` emulation.
  - Eliminated 12.4 KB/thread (`ep_down_kernel`) and 2.9 KB/thread (`ep_gate_up_kernel`) scratch spills down to **0 B spills** (`ex_dn` 36.6× faster, `ex_gu` 3.6× faster).
  - Stream-safe `hipBLAS` FP16 GEMM fast paths for dense prefill (`pd_tc`, with FP16 Inf/NaN overflow checking) and HC (`hct_down`/`hct_up`), plus fused HC for small chunks (`≤ 32` rows).
- **2× GPU P2P ring optimization (`fn/xchg/xchg.cuh`):** Single-instruction `global_load_dwordx4/x2 glc slc dlc + s_waitcnt vmcnt(0)` polling and `global_store_dwordx2 glc slc dlc` writes replace 4× scalar acquire-system loads (eliminating 8× L0/L1 cache flushes per 16 B poll), cutting two-card P2P round latency from `42 µs` to `34 µs`.

### Qwen4-35B-A3B Core, Speculation & Multi-Slot Features
- **Full 40-layer Qwen4 architecture:** `n_layer=40`, `D=2048`, `route_used=8`, `n_qsa=10`, `n_gdn=30`, PLE/engram, and MTP layer 40 (`UD-Q8_K_XL` and `UD-Q4_K_XL`).
- **Pooled-KV Prompt State Cache (`--fnfl-pc` / `--fnfl-pc-evict-only`):** Snapshots evicted slots (`≥ 1024` tokens) to host RAM with 0 ms/turn steady-state overhead and ~123 ms warm restore on re-entry.
- **Adaptive MTP + EV-tau + Lookup (`--fnfl-adaptive-d 1`, `--fnfl-mtp-tau ev`, `--fnfl-lookup 6`):** Per-step expected-throughput gating plus zero-cost n-gram lookup drafting.
- **Native CUDA DFlash2 & Hybrid Dual-Drafter (`--fnfl-dflash2`, `--fnfl-dflash2-retrieve 32`, `--fnfl-hybrid`):** `B ≤ 8` (`d ≤ 7`) single-slot verify, 32K int8 far-KV passage retrieval, and online per-request bandit routing between MTP and DFlash2 on V100.

---

## Quick Start

### Option A: Build & Run on 2× AMD RX 6900 XT (ROCm HIP)

```bash
# Configure and build for RDNA2 (gfx1030)
cmake -S . -B build-fnfl-hip \
  -DCMAKE_BUILD_TYPE=Release \
  -DFNFL_HIP=ON \
  -DCMAKE_HIP_ARCHITECTURES=gfx1030 \
  -DLLAMA_BUILD_UI=OFF \
  -DLLAMA_USE_PREBUILT_UI=OFF \
  -DFNFL_GGML_DIR=/path/to/prefixed-fnflggml

cmake --build build-fnfl-hip --target llama-server fnfl-adaptive-test -j "$(nproc)"
./build-fnfl-hip/bin/fnfl-adaptive-test

# Launch (includes mandatory HSA_ENABLE_SDMA=0 HSA_USERPTR_FOR_PAGED_MEM=0)
MODEL_PATH=/path/to/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf ./chinook-hip-run.sh
```

Useful overrides for `chinook-hip-run.sh`:
- `CHINOOK_HOST` / `CHINOOK_PORT` (default `127.0.0.1` / `8080`)
- `CHINOOK_PARALLEL` / `CHINOOK_CTX` (default `2` slots / `32768`; `-np 4 -c 32768` and `-np 1 -c 49152` also verified)
- `CHINOOK_SPEC_D` / `CHINOOK_ADAPTIVE_D` / `CHINOOK_MTP_TAU` / `CHINOOK_LOOKUP` (default `4` / `1` / `ev` / `6`)

### Option B: Build & Run on 2× NVIDIA Tesla V100 (CUDA 12.x)

```bash
# Fetch pinned ggml subtree if not already present
./tools/get-ggml.sh

cmake -S . -B build-fnfl-dev -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DFNFL_HIP=OFF \
  -DCMAKE_CUDA_ARCHITECTURES=70 \
  -DLLAMA_BUILD_UI=OFF \
  -DLLAMA_USE_PREBUILT_UI=OFF

ninja -C build-fnfl-dev -j "$(nproc)" llama-server fnfl-safety fnfl-adaptive-test
./build-fnfl-dev/bin/fnfl-safety state-blob-test
./build-fnfl-dev/bin/fnfl-adaptive-test

# Launch (UD-Q8_K_XL + MTP Q8_0 + CPU vision)
MODEL_DIR=/path/to/qwen4-35b-a3b-q8 ./fnfl-qwen4-run.sh
```

---

## Native CUDA DFlash2 & Hybrid Dual-Drafter (2× V100)

Chinook includes a native CUDA implementation of the **DFlash2** parallel block speculative drafter (`fn/dflash2/`), tested against [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) (`L=5`, `D=2048`, `FFN=6144`, `16Q/2KV` GQA, `W=2048` sliding-window FP16 KV ring, dynamic grouped causal conv `k=2, g=16`, and host-resident BF16 rank-256 top-16 candidate selector):

- **Pure MTP (default):** `./fnfl-qwen4-run.sh` (`SPEC_D=2`, `ADAPTIVE_D=1`, `MTP_TAU=ev`, `LOOKUP=6`).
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

Chinook stands on the shoulders of the FNFL ecosystem and wider open-source inference community:

- **[`bitexploder/fnfl-v100`](https://github.com/bitexploder/fnfl-v100)** — Created the original from-scratch **FNFL** ("Flash Next For Life") Volta inference engine (`v0.1`–`v0.5.0`): custom `sm_70` CUDA kernels for GEMM, MoE, GDN, QSA, and PLE; 2-card tensor-parallel CUDA graphs and ring exchange; pooled 8-bit multi-slot KV caching; speculative MTP decoding; and concurrent reader-beside-writer scheduling.
- **[`apschaefer/fnfl-v100-cpuvision-ablit`](https://github.com/apschaefer/fnfl-v100-cpuvision-ablit)** — Added `--fnfl-vision-host` (host-CPU vision projection reclaiming ~0.8 GiB/card), image-handling fixes based on upstream reports by [@odyssey1794](https://github.com/bitexploder/fnfl-v100/issues/4), `tools/get-ggml.sh`, and Docker tooling.
- **[`random25252/fnfl-v100`](https://github.com/random25252/fnfl-v100)** (`iq3s-swift` branch) — Authored the exchange-route switches, prefill optimizations, and zero-cost n-gram lookup drafting (`--fnfl-lookup N`).
- **[`keberhart/fnfl-v100-draft-substitution`](https://github.com/keberhart/fnfl-v100-draft-substitution)** — Authored the host-RAM prompt state cache (`--fnfl-pc`), OpenAI/Prometheus draft telemetry, and per-slot AIMD adaptive draft depth controller.
- **[`ggml-org/llama.cpp`](https://github.com/ggml-org/llama.cpp)** — HTTP server (`llama-server`), OpenAI/Anthropic API layers, Jinja chat templating, tokenizer, and `ggml` foundation.
- **Qwen Team** & **Unsloth** — For `Qwen/Qwen4-35B-A3B` and the `UD-Q8_K_XL` / `UD-Q4_K_XL` / `MTP` / `mmproj` releases.

---

## Documentation
Detailed engine architecture, kernel design, and server docs live under [`docs/fnfl/`](docs/fnfl/).
