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
- **Widened `B <= 8` (`d <= 7`) single-slot verify + lookup:** all target kernels (`embed`, `ple`, `gdn`, `qsa`, `dense`, `hc`, `experts`, `head`, `round`, `xchg`) support `B=1..8` (`d=1..7`) with **100% bit-exact greedy parity** across every depth `d=1..7`. `B=6..8` CUDA graphs are captured only when `--fnfl-dflash2` is enabled (zero VRAM/startup cost to MTP, which stays at `B<=5` with `2.065 / 2.129 GiB` free; DFlash2 uses `274 / 276 MiB` graphs and leaves `1.303 / 2.067 GiB` free on 2× V100 32GB). Multi-slot joint verify stays compact at `joint_max_rows=5` (`d<=4`).
- **CUDA-graphed block forward (`B=8`):** custom 2-row-per-warp FP16 GEMM + Split-K shared-KV GQA attention (`1.88 ms` at full `W=2048` context on Tesla V100) + parallel target `lm_head` + 2-stage GPU top-16 reduction + host-side selector with `top_p`/`min_p` nucleus filtering and lossless target rejection sampling (`q_list` / `q_shard`).
- **Per-step EV confidence gating (`--fnfl-dflash2-tau ev`, `--fnfl-mtp-tau ev`):** after drafting, chooses the per-step verify depth `d_eff ∈ [1..d]` that maximizes expected throughput `(1 + Σ Π p_i) / W(k)` against exact measured V100 verify costs (`+0.89 / +0.76 / +1.18 / +1.19 / +1.22 / +1.05 ms` for DFlash2 `d=1..7`; `+0.80 / +0.93 / +0.95 ms` for MTP `d=1..4` via a 15 µs in-graph `row_softmax_stats` kernel). Zero lag, 100% bit-exact greedy parity, and multi-slot MTP joint verify auto-caps at `d <= 2` to avoid MoE saturation.
- **Long-context passage retrieval (`--fnfl-dflash2-retrieve K`, `0..32`, default `32` via `fnfl-qwen4-run.sh`):** archives up to 32K tokens/slot of DFlash2 KV outside the `W=2048` sliding window in symmetric int8 (`~86 MiB/slot`) plus 16-token FP16 mean-key chunk summaries. During `run_block`, 64-block parallel scoring (`k_far_score_chunks`) + register-resident top-`K` (`k_far_topk_chunks`) select the top `K` far chunks (`K=32` -> 512 tokens), sort them chronologically, and pre-gather + delta-RoPE rotate them into `[pos - 2048, pos - recent - 1]` (`k_far_gather_rerope`) so DFlash2 attends to far passages completely in-distribution (`+0.46 ms` draft latency at 32K context, `~0.03 ms` short-context overhead). Pinned host staging handles 8,192-row prefill chunks with zero extra VRAM. On 32K-token real codebase recall (`lookup=0`), `retrieve=32` boosts DFlash2 from **280.6 t/s (`AL 4.08`) → 328.7 t/s (`AL 5.26`, +17.1%)** with 100% bit-exact greedy parity.
- **Hybrid Dual-Drafter (`--fnfl-hybrid`):** keeps both MTP (`d=1..4` adaptive + `mtp-tau ev`) and DFlash2 (`d=1..7` + `dflash2-tau ev` + `retrieve=32`) active in one server (`0.920 / 2.026 GiB` free VRAM on 2× V100 32GB; `0.799 / 1.914 GiB` free after all 5 joint graph captures):
  - **Single-slot decode:** per-request online bandit (`hybrid_pick`, 3+3 step warmup, 2-step re-probe every 96 steps) routes each request to whichever drafter delivers higher tok/s (DFlash2 on high-acceptance math/recall, MTP on low-acceptance/sampled prose), with 7-token n-gram lookup (`cap_d=7`) active across both arms and split 6..8-row MTP catchup (`<=4`-row chunks over the 8-row hidden carry).
  - **Multi-slot concurrent decode (`-np 4`):** uses MTP `joint_->draft` (`dd=2`) + `joint_->verify` + `joint_->catchup` (with fixed `fn::qsa::max_rows` in `summary_update_lanes`) + async DFlash2 KV inject, reaching **334.6 t/s** aggregate (`97–102 t/s`/slot) in Hybrid and **349.3 t/s** (`102–108 t/s`/slot) in pure MTP.
- **Usage:**
  - Pure MTP (default): `./fnfl-qwen4-run.sh` (`SPEC_D=2`, `ADAPTIVE_D=1`, `MTP_TAU=ev`, `LOOKUP=6`).
  - Pure DFlash2 + Retrieval: `FNFL_DFLASH2=/path/to/dflash2 ./fnfl-qwen4-run.sh` (`SPEC_D=7`, `DFLASH2_TAU=ev`, `DFLASH2_RETRIEVE=32`).
  - Hybrid Dual-Drafter: `FNFL_DFLASH2=/path/to/dflash2 FNFL_HYBRID=1 ./fnfl-qwen4-run.sh` (adds `--fnfl-hybrid --fnfl-mtp-tau ev --fnfl-dflash2-retrieve 32`).

### Head-to-Head on 2× Tesla V100 32GB PCIe (`UD-Q8_K_XL`, `d <= 7`)

| Workload (256t / 4×256t; `T=1.0` 3× avg) | MTP (`d=2`, adapt) | MTP (`d=2`, adapt+`tau=ev`) | DFlash2 (`d=4`, adapt) | DFlash2 (`d=7`, `tau=ev`) | Notes |
| --- | ---: | ---: | ---: | ---: | --- |
| **Greedy Math + Think** | 285.0 t/s | 281.6 t/s | 289.7 t/s | **298.0 t/s** | **+4.6%** over MTP; bit-exact SHA |
| **Greedy Code (no-think)** | 254.9 t/s | **256.6 t/s** | 226.8 t/s | 236.7 t/s | DFlash2 **+22.1%** vs fixed `d=7`; bit-exact |
| **Greedy Code + Think** | 262.8 t/s | **265.1 t/s** | 210.6 t/s | 223.2 t/s | DFlash2 **+31.9%** vs fixed `d=7`; bit-exact |
| **T=1.0 Think (`k=20`, `p=0.95`)** | 254.9 t/s | **258.8 t/s** | 193.5 t/s | 201.4 t/s | Both EV-gated paths beat baselines |
| **T=1.0 Prose (`k=20`, `p=0.95`)** | 215.9 t/s | **218.0 t/s** | 159.3 t/s | 164.9 t/s | DFlash2 **+34.9%** vs fixed `d=7` |
| **Code Edit (lookup)** | 342.2 t/s | 344.2 t/s | 329.2 t/s | **353.3 t/s** | **+3.2%** over MTP; 7-tok lookup; bit-exact |
| **4-way Concurrent (4×256t)** | 227.1 t/s | 225.9 t/s | 243.0 t/s | **252.0 t/s** | **+11.0%** over MTP; joint verify clean |

### Long-Context Retrieval & Hybrid Dual-Drafter (512t / 32K Context / 4×256t, `lookup=6` unless noted)

| Workload | MTP (`d=2`, adapt+`ev`, fixed joint) | DFlash2 (`d=7`, `ev`, `ret=0`, `lk=0`) | DFlash2 (`d=7`, `ev`, `ret=32`, `lk=0`) | **Hybrid (`MTP + DF2 + ret=32 + ev + lk=6`)** | Parity |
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

*Takeaway on V100:* With the `summary_update_lanes` joint-catchup fix (`fn::qsa::max_rows`), both **pure MTP (349.3 t/s 4-way, 2.0 GiB/card free)** and **Hybrid (334.6 t/s 4-way, 339.5 t/s Math, 439.0 t/s 32K Recall, 251.4 t/s T=1.0 Think, 214.8 t/s T=1.0 Prose, 0.80 / 1.91 GiB free)** run cleanly across all 4 slots with 100% bit-exact greedy parity.*
