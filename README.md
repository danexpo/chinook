<p align="center">
  <img src="media/fnfl-logo.jpg" alt="FNFL logo: a mascot in a cowboy hat riding a Tesla V100 like a rocket" width="420">
</p>

# fnfl-v100-qwen4

**Qwen4-35B-A3B (`UD-Q8_K_XL` + `MTP Q8_0` + CPU vision) running on 2× Tesla V100 32GB PCIe** via the custom Volta **FNFL** CUDA engine — with 4 pooled Q8 KV slots (1,048,576 total = 4× full 262K slots simultaneously), 6-gram lookup drafting, host-RAM prompt state caching (`--fnfl-pc`), draft telemetry, and adaptive draft depth.

> **Status:** Tested end-to-end on 2× Tesla V100 32GB PCIe (CUDA 12.9, sm_70) against `Qwen/Qwen4-35B-A3B` `UD-Q8_K_XL` + `mtp-Qwen4-35B-A3B-Q8_0.gguf` + `mmproj-BF16.gguf`.

---

## Performance (2× Tesla V100 32GB PCIe, `UD-Q8_K_XL`)

<p align="center">
  <img src="media/fnfl-qwen4-improvements.png" alt="fnfl-v100-qwen4 headline improvements: 380.6 t/s code editing, 6,316 t/s prefill, 123 ms evicted TTFT, 1.05M pooled Q8 KV cells, +8.8% adaptive depth, 0.017 KLD near-BF16 UD-Q8_K_XL quant fidelity (8.84 bpw, 95.5% BF16 top-1)" width="100%">
</p>

All measurements taken on the same 2× V100 32GB PCIe machine (`-np 4 -c 1048576`, pooled Q8 KV, sparse draft, `SPEC_D=2`, `--fnfl-adaptive-d 1`, `--fnfl-lookup 6`, `--fnfl-pc-evict-only --fnfl-pc-min-tokens 1024 --cache-ram 8192`):

| Workload | Stock `llama.cpp` Q8 | Base / Fixed FNFL Qwen4 | **`fnfl-v100-qwen4`** |
|---|---:|---:|---:|
| **Code Edit / Refactor (`--fnfl-lookup`)** | 68.3 t/s | ~280 t/s | **380.6 t/s** *(5.6× vs stock, 0.000 ms draft)* |
| **Math + Thinking (1-slot)** | ~86 t/s | 318.3 t/s | **318–323 t/s** *(holds `d=2`, 0% loss)* |
| **Greedy Code Decode (1-slot)** | 68.3 t/s | 286.0 t/s | **286.8 t/s** *(4.2× vs stock, holds `d=2`)* |
| **High-Temp Prose `T=1.3` (`--fnfl-adaptive-d 1`)** | — | 189.5 t/s *(fixed `d=2`)* | **206.2 t/s** *(**+8.8%**, drops `d=2 → d=1`)* |
| **4-Way Concurrent Decode (`-np 4`)** | 105 t/s agg | 292.5–338.7 t/s agg | **306.7–406 t/s agg** *(**+4.9%** mixed via adaptive `d`)* |
| **13K Multi-Chunk Prefill** | 1,224 t/s | 6,010 t/s | **6,316 t/s** *(5.2× vs stock, +5.1% vs base)* |
| **Evicted 12K Conv TTFT (`--fnfl-pc`)** | 1,899 ms | 1,899 ms | **123 ms** *(15.4× faster, 61.7 ms RAM adopt)* |
| **Per-Turn State Cache Tax (`--fnfl-pc-evict-only`)** | — | ~224 ms/turn | **0 ms/turn** *(snapshots only evicted slots ≥1024t)* |

VRAM footprint: **~28.9 / 32 GiB per V100** (~2.2 GiB/card free after CUDA graphs) with **1,048,576 pooled Q8 KV cells** (64 pages = 4× full 262K slots simultaneously) and mlocked 20.27 GiB host-RAM engram/PLE + CPU vision.

Quant fidelity (**`UD-Q8_K_XL`**, 62.28 GB, **8.84 bpw**): **zero sub-8-bit weights** — 100% of tensors are `Q8_0` (91.9%, 235 tensors) or full `BF16`/`F32` (8.0%, 676 tensors), paired with `Q8_0` MTP and full `BF16` vision. Published `UD-Q8_K_XL` vs `BF16` evaluation reports **0.0171 mean KLD** and **95.49% top-1 token agreement** with native BF16.

---

## What This Fork Adds

### 1. Full Qwen4-35B-A3B (`UD-Q8_K_XL` + `MTP Q8_0`) Port
- **40-layer Qwen4 architecture & placement** (`fn/model/shapes.h`, `fn/tools/gen_placement_qwen4.py`, `fn/model/placement.{h,cpp}`): adapted shapes (`n_layer=40`, `D=2048`, `route_used=8`, `n_qsa=10`, `n_gdn=30`, Qwen4 PLE/engram & MTP layer 40) and loader support for all 1,054 `UD-Q8_K_XL` tensors (bit-exact verified via `load-check`).
- **81-sublayer X-HC slot collision fix** (`fn/model/layer.cpp`): fixed 3-slot cyclic HC buffer collision specific to 40-layer target graphs (`(graph_subs - 2) % 3 == 1`) that otherwise caused NaN/poll errors.
- **`Q8_0` expert decode kernels (`B=4,5`) & `route_used=8` exchange fixes**: fixed `experts_gu_u_body.inc` `B=4,5` OOB/uninit bugs (0 register spills) and `layer_xchg.cu` routing bounds so speculative depths `d=1..4` all run bit-exact.

### 2. Pooled-KV Prompt State Cache (`--fnfl-pc`) & Multi-Slot Hardening
- **Pooled `-np 4` Q8 KV + sparse draft support** (`fn/runtime/state_blob.{h,cpp}`, `fn/runtime/prefill.cpp`, `fn/runtime/runtime.cpp`, `tools/server/server-context.cpp`):
  - Dumps QSA summary tables by populated 16 KiB tile prefix (`summaries_n` via `rows.n` for target layers, `summaries_index` via `rows.index_n` for sparse draft) and fixes target index keys to dump through `rows.n` instead of draft `index_n_`.
  - Maps pooled physical KV pages via `ensure_cells` before `state_adopt`, guards `state_dump` when `draft_n` lags `target n` (e.g., budget-cut 1-token `generate` steps), and aligns cached token keys to `fnfl_slot_held`.
- **KV pool & VRAM OOM resilience**: defers `tu_admit` on transient KV pool contention instead of failing requests, falls back to eager execution on `cudaGraphInstantiate` OOM, enforces a 128 MiB VRAM floor for prompt graphs, and guards per-writer KV reserves.

### 3. Community Ports Adapted for Qwen4
- **`random25252` exchange, prefill & lookup opts** adapted to Qwen4 block shapes (`hcj_rows_block=20`, `n_block=52`, `n_up_block=32`, `words_hmix=1024`). Direct `peer` P2P remains the default on healthy PCIe P2P systems; `host` routes are available for X299/non-P2P boards.
- **`keberhart` draft telemetry + adaptive draft depth**: populates `timings.draft_n` / `draft_n_accepted` and Prometheus `/metrics` (`spec_decode_*`, `fnfl_adaptive_*`), enforces uniform joint depth `dd` across joint-decode lanes (including `think_cut`), and decouples `--fnfl-adaptive-d` observations from `--fnfl-lookup` steps so n-gram hits do not skew MTP acceptance EMAs.

---

## Quick Start

### 1. Build (2× Tesla V100 / CUDA 12.x)

```bash
# Fetch pinned ggml subtree if not already present
./tools/get-ggml.sh

cmake -B build-fnfl-dev -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DFNFL=ON \
  -DGGML_CUDA=OFF
ninja -C build-fnfl-dev -j "$(nproc)" llama-server fnfl-safety fnfl-adaptive-test
```

Run the CPU unit tests to verify the build:
```bash
./build-fnfl-dev/bin/fnfl-safety state-blob-test
./build-fnfl-dev/bin/fnfl-adaptive-test
```

### 2. Required Model Files

Place these files in your `MODEL_DIR`:
- `Qwen4-35B-A3B-UD-Q8_K_XL-00001-of-00002.gguf` (+ part `00002`)
- `mtp-Qwen4-35B-A3B-Q8_0.gguf`
- `mmproj-BF16.gguf` (for `--fnfl-vision-host`)

### 3. Launch `llama-server`

```bash
MODEL_DIR=/path/to/qwen4-35b-a3b-q8 ./fnfl-qwen4-run.sh
```

Useful environment overrides for `fnfl-qwen4-run.sh`:
- `FNFL_HOST` / `FNFL_PORT` (default `127.0.0.1` / `8082`)
- `FNFL_PARALLEL` / `FNFL_CTX` (default `4` slots / `1048576` pooled Q8 KV cells = 4× full 262K slots)
- `FNFL_SPEC_D` (default `2`; best general throughput on 40-layer Qwen4)
- `FNFL_LOOKUP` (default `6`; 6-gram lookup drafting, `0` to disable)
- `FNFL_PC` / `FNFL_CACHE_RAM` / `FNFL_PC_MIN_TOKENS` (default `evict` / `8192` MiB / `1024` tokens; `evict` snapshots only evicted slots ≥1024 tokens with zero per-turn overhead, `1`/`all` snapshots on release + eviction, `0` disables)
- `FNFL_ADAPTIVE_D` (default `1`; Qwen4-calibrated AIMD depth — holds `d=2` on code/math with 0% regression, drops to `d=1` on high-temp prose for +8.8% speedup, resets cleanly per new conversation; set `0` for fixed `--fnfl-spec-d`)
- Pass `--fnfl-hmix-route host --fnfl-hc-route host` on boards with slow/disabled PCIe P2P (e.g., X299).

---

## Credits & Upstream Lineage

This repository is a community fork built directly on the remarkable engineering of the FNFL ecosystem and wider open-source inference community:

### Core Engine & Forks
- **[`bitexploder/fnfl-v100`](https://github.com/bitexploder/fnfl-v100)** — Created the original from-scratch **FNFL** ("Flash Next For Life") Volta inference engine (`v0.1`–`v0.5.0`): custom sm_70 CUDA kernels for GEMM, MoE, Gated DeltaNet (GDN), Qwen Sparse Attention (QSA), and Per-Layer Embeddings (PLE); 2-card tensor-parallel CUDA graphs and ring exchange; pooled 8-bit multi-slot KV caching; speculative MTP decoding; concurrent reader-beside-writer scheduling; and per-request reasoning budgets. Almost the entire core engine lives here.
- **[`apschaefer/fnfl-v100-cpuvision-ablit`](https://github.com/apschaefer/fnfl-v100-cpuvision-ablit)** — Direct fork base of this repo. Added `--fnfl-vision-host` (host-CPU vision projection reclaiming ~0.8 GiB/card of VRAM for KV pages), image-handling fixes based on upstream bug reports by **[@odyssey1794](https://github.com/bitexploder/fnfl-v100/issues/4)**, `tools/get-ggml.sh`, Docker build tooling, and thorough fork write-ups.
- **[`random25252/fnfl-v100`](https://github.com/random25252/fnfl-v100)** (`iq3s-swift` branch) — Authored the exchange-route switches (`--fnfl-hmix-route`, `--fnfl-hc-route`, `--fnfl-hc-packed`), prompt/prefill optimizations (`--fnfl-graph-copy-skip`, `--fnfl-prompt-graphs`, `--fnfl-hc-up-staged`, `--fnfl-dense-grouped`), and zero-cost n-gram lookup drafting (`--fnfl-lookup N`) ported and adapted to Qwen4 shapes here.
- **[`keberhart/fnfl-v100-draft-substitution`](https://github.com/keberhart/fnfl-v100-draft-substitution)** — Authored the host-RAM prompt state cache wire format and server integration (`--fnfl-pc`, `fnfl_state_bytes/dump/adopt`, `state_blob.{h,cpp}`), OpenAI/Prometheus draft telemetry (`606b9bf`), and per-slot AIMD adaptive draft depth controller (`adaptive_depth.h`, `adaptive_depth_test.cpp`) ported and upgraded for pooled `-np 4` Q8 KV here.

### Server, Models & Quantization
- **[`ggml-org/llama.cpp`](https://github.com/ggml-org/llama.cpp)** — Provides the HTTP server (`llama-server`), OpenAI/Anthropic API layers, Jinja chat templating, tokenizer, and `ggml` reference foundation.
- **Qwen Team** — For releasing **`Qwen/Qwen4-35B-A3B`** (hybrid GDN + QSA MoE with built-in MTP and engram/PLE).
- **Unsloth** — For the **`UD-Q8_K_XL`** dynamic quantization, **`mtp-Qwen4-35B-A3B-Q8_0`**, and **`mmproj-BF16`** GGUF releases that this port targets.

---

## Documentation

Detailed upstream engine architecture, kernel design, and server docs remain under [`docs/fnfl/`](docs/fnfl/).

## Native CUDA DFlash2 (`--fnfl-dflash2`)

FNFL now includes a native CUDA implementation of the **DFlash2** parallel block speculative drafter (`fn/dflash2/`), tested against [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) (`L=5`, `D=2048`, `FFN=6144`, `16Q/2KV` GQA, `W=2048` sliding-window FP16 KV ring, dynamic grouped causal conv `k=2, g=16`, and host-resident BF16 rank-256 top-16 candidate selector):

- **Zero-copy target tapping (`block-input` default):** captures Card 0 `mixed_attn` (`hmix_in` F32 during decode/verify/joint verify; `mixed16` FP16 during single- and multi-slot prefill) at target layers `[20, 24, 28, 32, 36]`, with optional `--fnfl-dflash2-tap output` for `hc_stream_mean` checkpoints.
- **CUDA-graphed block forward (`B=8`):** custom 2-row-per-warp FP16 GEMM + Split-K shared-KV GQA attention (`1.83 ms` at full `W=2048` context on Tesla V100) + parallel target `lm_head` + 2-stage GPU top-16 reduction + host-side selector with `top_p`/`min_p` nucleus filtering and lossless target rejection sampling (`q_list` / `q_shard`).
- **Calibrated adaptive depth (`k_delta_ms_dflash2`):** keeps `d=4` pinned on high-acceptance thinking/math streams and steps down cleanly on high-entropy prose.
- **Usage:** `FNFL_DFLASH2=/path/to/Qwen4-35B-A3B-Dflash2 ./fnfl-qwen4-run.sh` (or pass `--fnfl-dflash2 PATH --fnfl-spec-d 4`).

### Head-to-Head on 2× Tesla V100 32GB PCIe (`UD-Q8_K_XL`, `d <= 4`)

| Workload (512t / 4×256t) | MTP (`d=2`, adapt) | DFlash2 (`d=4`, adapt) | Delta / Notes |
| --- | ---: | ---: | --- |
| **T=1.0 Think (`k=20`, `p=0.95`)** | 277.0 t/s (`AL 2.31`) | **338.5 t/s (`AL 4.03`)** | **+22.2%** (77.2% accept across `d=4`) |
| **Greedy Math + Think** | 307.7 t/s (`AL 2.55`) | **319.9 t/s (`AL 3.71`)** | **+4.0%** (bit-exact greedy match) |
| **Greedy Code (no-think)** | **291.4 t/s** (`AL 2.38`) | 279.5 t/s (`AL 3.35`) | -4.1% (bit-exact greedy match) |
| **T=1.0 Prose (`k=20`, `p=0.95`)** | **235.6 t/s** (`AL 1.95`) | 190.3 t/s (`AL 2.17`) | MTP 1-layer draft wins low-AL prose |
| **4-way Concurrent (4×256t)** | **352.5 t/s** (`AL 2.20`) | 261.6 t/s (`AL 2.86`) | Joint verify active; MTP batches 4 drafts in 1 pass |

*Note: FNFL verify is currently capped at `B <= 5` (`d <= 4`); DFlash2 shines most on single-stream reasoning/thinking (`+22%` today, with further headroom if verify is widened to `B=8` / `d=7`), while MTP remains stronger for high-concurrency multi-slot batches and low-AL prose.*
