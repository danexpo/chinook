# Chinook Configuration Guide

This guide covers recommended launch presets, zero-flag autoconfig behavior, workload-specific flags, per-model notes, and experimental hardware switches in Chinook (`v0.14.0`).

For build instructions and benchmark tables, see [`README.md`](../README.md). For deep internal engine architecture, see [`docs/fnfl/`](fnfl/).

---

## 1. Zero-Flag Autoconfig (`CHINOOK_EXPLAIN=1`)

By default, Chinook inspects visible GPUs, free VRAM, host RAM, and GGUF metadata before loading weights and automatically chooses sensible defaults:

- **Single vs dual GPU:** Auto-selects `--fnfl-single-card 0` when 1 GPU is visible, or resident 2-GPU TP/EP when 2 GPUs are visible. On CUDA, if 2-card resident TP overflows VRAM, autoconfig clamps `-np` to `1` or falls back to `--fnfl-cached-tp` (`spec_d=2`, `adaptive_d=on`). On HIP, it prints a VRAM warning instead of enabling unsupported HIP cached TP.
- **Drafting & speculation:** Auto-sets `spec_d` (`3` on CUDA 40L Qwen4, `4` on HIP 40L Qwen4, `2` on Flash-Next and expert-cache runs), auto-enables `--fnfl-adaptive-d 1`, resolves bundled draft vocab subsets, and auto-discovers sibling draft files (`dspark-*.gguf` for Inkling-2) and `mmproj-BF16.gguf` (on Qwen4 when host RAM allows).
- **Memory headroom:** Auto-enables `--fnfl-host-embd` on `qwen35` when weights crowd 16 GB discrete GPUs (skipped automatically on unified-memory APUs) and checks per-card VRAM floors (`CHINOOK_VRAM_ADMIT=0` opts out) plus `/proc/meminfo` host-RAM admission (`CHINOOK_HOST_ADMIT=0` opts out).

Preview the exact plan without loading any weights:

```bash
CHINOOK_EXPLAIN=1 ./build-chinook-*/bin/llama-server -m /path/to/model.gguf
```

Useful autoconfig environment overrides:

| Env Var | Effect |
|---|---|
| `CHINOOK_EXPLAIN=1` | Print `CHINOOK_PLAN` and admission checks, then exit without loading weights |
| `CHINOOK_AUTOCONFIG=0` (or `--fnfl-no-autoconfig`) | Disable zero-flag autoconfig (still prints `CHINOOK_PLAN`) |
| `CHINOOK_NO_AUTO_DRAFT=1` | Skip sibling `-md` / DSpark auto-discovery |
| `CHINOOK_NO_AUTO_MMPROJ=1` | Skip sibling `mmproj-BF16.gguf` auto-discovery |
| `CHINOOK_HOST_EMBD=1` / `0` | Force or disable `--fnfl-host-embd` on `qwen35` |
| `CHINOOK_VRAM_ADMIT=0` / `CHINOOK_HOST_ADMIT=0` | Bypass pre-load VRAM or host-RAM admission checks |

---

## 2. Recommended Presets by Hardware

### 2x NVIDIA Tesla V100 32GB (CUDA `sm_70`, Volta)

Best paired with `UD-Q8_K_XL` (Qwen4) or `Q5_K_M` / `UD-IQ4_XS` / `Q8_0` across standalone engines. Set `CUDA_SCALE_LAUNCH_QUEUES=4x` for +4-10% prefill on dual V100.

```bash
# Production 4-slot Qwen4-35B-A3B UD-Q8_K_XL (1M pooled Q8 KV, Dec 7 MTP d=3, vision LRU, NVMe prompt cache)
CUDA_SCALE_LAUNCH_QUEUES=4x \
./build-fnfl-dev/bin/llama-server \
  --host 127.0.0.1 --port 8080 --alias qwen4-35b-a3b \
  -m /path/to/Qwen4-35B-A3B-UD-Q8_K_XL-00001-of-00002.gguf \
  -md /path/to/mtp-Qwen4-35B-A3B-Q8_0.gguf \
  --mmproj /path/to/mmproj-BF16.gguf \
  --fnfl-vision-host --fnfl-vision-host-threads 8 --fnfl-vision-host-cache-mb 1024 \
  --fnfl-spec-d 3 --fnfl-adaptive-d 1 --fnfl-mtp-tau ev --fnfl-lookup 6 \
  --fnfl-draft-attention sparse --fnfl-ple-table lazy \
  --fnfl-pc-evict-only --cache-ram 8192 --fnfl-pc-min-tokens 1024 \
  --fnfl-pc-dir /var/cache/chinook-pc --fnfl-pc-disk-gb 16 \
  --reasoning-loop-detect --reasoning-budget 16384 \
  --jinja -np 4 -c 1048576 --metrics --slots
```

Or use `./fnfl-qwen4-run.sh` (pass extra flags like `--reasoning-loop-detect` or `--fnfl-pc-dir` at the end).

### 1x NVIDIA Tesla V100 32GB (`--fnfl-single-card 0`, Resident `SR1` / `MS1`)

Use `Q4_K_M` (or `UD-Q4_K_XL`) with `--fnfl-single-resident auto` (default when `--fnfl-single-card` is set). Keeps all routed experts resident in VRAM with zero expert-cache host copies, supporting 1 to 4 concurrent slots (`229K` Q8 KV).

```bash
./build-fnfl-dev/bin/llama-server \
  --host 127.0.0.1 --port 8080 \
  -m /path/to/Qwen4-35B-A3B-Q4_K_M-00001-of-00002.gguf \
  -md /path/to/mtp-Qwen4-35B-A3B-Q8_0.gguf \
  --fnfl-single-card 0 --fnfl-single-resident on \
  --fnfl-kv-format q8 --fnfl-adaptive-d 1 --fnfl-mtp-tau ev --fnfl-lookup 6 \
  --jinja -np 4 -c 229376 --metrics --slots
```

Optional single-card headroom knobs: `--fnfl-prompt-chunk 4096` (or `2048`; legacy single-card resident 4096-only env `FNFL_SINGLE_CHUNK=4096`), `FNFL_DRAFT_EXPERTS_Q5K=1` (saves ~300 MiB VRAM), and `FNFL_CKPT_PER_SLOT=N`.

### 2x AMD Radeon RX 6900 XT 16GB (ROCm HIP `gfx1030`, RDNA2)

Always export `HSA_ENABLE_SDMA=0` and `HSA_USERPTR_FOR_PAGED_MEM=0` on 2x RX 6900 XT for coherent PCIe P2P ring exchanges. Best paired with `UD-Q4_K_XL` (bundled `blk.40` MTP, 100% VRAM-resident).

```bash
# Production 2-slot Qwen4-35B-A3B UD-Q4_K_XL (Dec 7 bundled MTP d=4, 2 MiB VMM KV, vision LRU, NVMe cache)
HSA_ENABLE_SDMA=0 HSA_USERPTR_FOR_PAGED_MEM=0 \
./build-chinook-hip/bin/llama-server \
  --host 127.0.0.1 --port 8080 --alias qwen4-35b-a3b \
  -m /path/to/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf \
  --mmproj /path/to/mmproj-BF16.gguf \
  --fnfl-vision-host --fnfl-vision-host-threads 8 --fnfl-vision-host-cache-mb 1024 \
  --fnfl-spec-d 4 --fnfl-adaptive-d 1 --fnfl-mtp-tau ev --fnfl-lookup 6 \
  --fnfl-draft-attention sparse --fnfl-ple-table lazy \
  --fnfl-pc-evict-only --cache-ram 8192 --fnfl-pc-min-tokens 1024 \
  --fnfl-pc-dir /var/cache/chinook-pc --fnfl-pc-disk-gb 16 \
  --reasoning-loop-detect --reasoning-budget 16384 \
  --jinja -np 2 -c 32768 --metrics --slots
```

Context sizing on 2x 16 GB cards: `-np 2 -c 32768` (or `-np 4 -c 32768` / `-np 2 -c 98304` with Q8 KV / `-np 1 -c 49152` depending on model and graph reserve). When one GPU drives displays or you run very long contexts (`-c 196608`), pass `--fnfl-prompt-chunk 4096` (or `2048`, env `CHINOOK_PROMPT_CHUNK`) to free ~0.49 GiB/card (~0.74 GiB/card at `2048`) from the prefill arena and staging buffers and avoid display-card VRAM evictions. Or use `./chinook-hip-run.sh`.

### NVIDIA Pascal GP102 (`sm_61`: 2x GTX 1080 Ti 11GB / Tesla P40 24GB)

Build with `./tools/install.sh --cuda --arch 61` (auto-enables `-DFNFL_PASCAL=ON`: 30-SM grids, `<= 48 KiB` shared memory, native GP102 `dp4a`, FP32 MMA emulation).

- **Qwen4-35B-A3B on 2x 11 GB cards:** Use `UD-IQ4_NL` or `GSQ-RCO-Q2_K_XL` with `-np 1 -c 32768`. Autoconfig engages `--fnfl-cached-tp` (`spec_d=2`, `adaptive_d=1`). Pass `-np 1` if your driver does not expose CUDA VMM (`cuMemCreate`).
- **Qwen3.8-27B (`UD-Q5_K_M`) on 2x 11 GB cards:** Set `FNFL_PASCAL_SGEMM=1` (~48 MiB extra VRAM/card) for **+8.5%** prefill (`182 -> 198 t/s`); leave off for `gemma4` MoE where it adds no gain.
- **Inkling-2-Mini (`UD-IQ4_XS` + DSpark):** Run on 2 GPUs so experts stay resident in VRAM. Single-card host-expert spill works for short prompts (~5.6 t/s) but prefills very slowly (~3 t/s on 4K prompts).

### Experimental GPUs (Turing / Ampere / Ada / RDNA3 / RDNA4 / Non-NVLink Pairs)

Build explicitly for your architecture with `./tools/install.sh --cuda --arch <75|80|86|89>` or `--hip --arch <gfx1100|gfx1151|gfx1200|gfx1201>`:

- **Turing (`sm_75`):** Automatically enables `-DFNFL_TURING=ON` (`FNFL_SMEM_64K=1`). Build Turing separately rather than mixing `75` with `70`/`80`/`86`/`89` in one `CMAKE_CUDA_ARCHITECTURES` list.
- **Consumer GPU pairs without NVLink / direct P2P:** Chinook automatically falls back to mapped pinned host-RAM P2P across all 7 engines (exact greedy parity, lower throughput than direct P2P).

---

## 3. Recommended Flags by Workload

### Coding Agents & Interactive Multi-Turn Serving
- **Speculation defaults:** `--fnfl-adaptive-d 1 --fnfl-mtp-tau ev --fnfl-lookup 6` (enabled automatically by autoconfig on supported engines).
- **Updated Qwen4 MTP weights:** If you downloaded Unsloth Qwen4 GGUFs before Dec 7, run `python3 scripts/graft-qwen4-mtp.py /path/to/model-or-mtp.gguf` (+14.9% mean on 2x V100, +23.4% mean / +30.7% LRU on 2x RX 6900 XT).
- **Reasoning loop guard:** Add `--reasoning-loop-detect` (or per-request `"reasoning_loop_detect": true`) on thinking models to break periodic `<think>` loops cleanly without capping legitimate long reasoning.
- **Sampling penalties:** `presence_penalty`, `frequency_penalty`, `repeat_penalty`, and `repeat_last_n` (`-1` for full slot context) run natively on GPU with MTP drafting intact.

### Mechanical Code Refactors (`--fnfl-symbolic-draft`)
- **Flag / Env:** `--fnfl-symbolic-draft` / `CHINOOK_SYMBOLIC_DRAFT=1` (opt-in, default OFF).
- **When to use:** Heavy code-editing and refactoring workloads (symbol renames, field renames, parameter additions/reorders). Runs ahead of `--fnfl-lookup` and MTP on single-slot `B<=8` verify with automatic disengagement on misses and 100% SHA-256 bit-exact greedy parity (`1.42x` on 2x 6900 XT: `321.2 -> 455.6 t/s`; `1.24-1.32x` on 2x V100: `424.4 -> 524.3 t/s` agg, `553.5 t/s` peak).
- **Trade-off:** Captures extra `B=6..8` verify graphs (small VRAM increase); inactive on joint multi-slot rounds.

### Prompt State Caching & NVMe Restart Persistence
- **In-RAM restore (0 ms/turn steady-state tax):** `--fnfl-pc-evict-only --cache-ram 8192 --fnfl-pc-min-tokens 1024`. Snapshots slots only on eviction (`>= 1024` tokens) so multi-turn resident chats pay zero dump latency while evicted conversations restore in ~123 ms (V100 12K) or ~201 ms (6900 XT 3.7K). Use `--fnfl-pc` instead if you want every completed turn cached immediately.
- **Same-host NVMe restart persistence:** Add `--fnfl-pc-dir /path/to/cache --fnfl-pc-disk-gb 16` (`CHINOOK_PC_DIR` / `CHINOOK_PC_DISK_GB`, default `16` GiB, `0` = unlimited). Directory must be user-owned and not group/world-writable (`0700`). Blobs are verified by a 256-bit SHA-256 engine/model/LoRA/build fingerprint + 128-bit prefix check, restoring 7.9K contexts in ~88.2 ms across server restarts. Set `CHINOOK_PC_DISK_SYNC=0` to relax `fsync` if you prefer lower write latency over crash durability. Monitor via `llamacpp:fnfl_pc_*` Prometheus counters (`--metrics`).

### Multimodal / Vision Sessions (0 GiB VRAM)
- **Host-CPU projector:** `--mmproj /path/to/mmproj-BF16.gguf --fnfl-vision-host --fnfl-vision-host-threads 8` (requires `mmproj-BF16.gguf`).
- **Host-RAM LRU embedding cache:** `--fnfl-vision-host-cache-mb 1024` (`CHINOOK_VISION_HOST_CACHE_MB`, range `0..16384`, default `1024`, `0` disables). Cuts repeated `640x480` image encodes from ~1.8 s to `0.3-3.0 ms` with 0 B VRAM and bit-exact parity.
- **Multi-image agent sessions:** Raise `--fnfl-max-images <N>` (`CHINOOK_MAX_IMAGES`, `1..1024`, default `16`) and optionally `--fnfl-max-image-body-mb <MB>` (`CHINOOK_MAX_IMAGE_BODY_MB`, `0..4096`, default `0` = auto up to `512 MiB`).
- **Host RAM reduction:** Pass `--fnfl-vision-host-weights f16` to halve pinned projector RAM (~1.7 GiB -> ~853 MiB).

### Long Context (128K to 1M Tokens)
- **Qwen4-35B-A3B (`qwen4exp`):** Supports up to `-c 1048576` per slot via 18-bit QSA block selection (`--fnfl-kv-format q8` recommended on large pools; `--fnfl-kv-host` moves KV history to pinned host RAM on single-card sparse-draft setups).
- **Certified exact QSA (`--fnfl-qsa-cert`):** Opt-in (`CHINOOK_QSA_CERT=1`, default OFF). Uses `SYM_INT8` coarse summaries + exact 16-subset rejection with automatic FP32 fallback (up to `2.54x` at 1M ctx on RX 6900 XT, `1.37x` on V100; break-even below ~128K on V100).
- **Qwen3.8-27B / Qwen3.5 (`qwen35`):** Use `--fnfl-kv-format fwht_q4` (or `fwht_q3`) paired with `--fnfl-rope-scale yarn --fnfl-rope-factor 2.0 --fnfl-rope-orig-ctx 65536 -c 131072` to fit 128K context with large VRAM headroom and boost long-context decode (+95% at 22.5K on 2x 6900 XT; up to 2.90x on 2x V100).

### Muse Glimmer 1.5 (`muse-glimmer`)
- **Prompt chunk:** `--fnfl-prompt-chunk <N>` (`512..2048` for this engine). The default is 1024 on ROCm HIP and 512 on CUDA; `512` saves about 0.2 GiB a card, and 2048 is no faster than 1024 on 2x RX 6900 XT.
- **DFlash-2 block rows:** a draft runs 8 rows, or 16 when it proposes more than 7 tokens. `CHINOOK_DFLASH2_BLOCK_MIN=16` always runs the whole trained block: slightly better acceptance, slower drafts.

### Load-Time LoRA Adapters & External BF16 PLE
- **LoRA merging:** `--lora /path/to/adapter.gguf` or `--lora-scaled /path/to/adapter.gguf 0.75` (repeatable for stacked adapters). Merges at load time with zero decode/prefill regression and full graph/MTP/DFlash2 compatibility. Supported on `qwen4exp`, `qwen35`, `inkling2`, and experimentally wired on `gemma4` and `qwen35moe`. Refused on split-box launches and unwired engines (`glm4moe`, `bailingmoe3`).
- **External BF16 PLE shard (Qwen4):** `--fnfl-ple-gguf /path/to/ple-bf16.gguf` pairs any `qwen4exp` quant with a standalone BF16 PLE table mapped in-place (`--fnfl-ple-table lazy`, optional `--fnfl-ple-warm on|off`).

### Low-VRAM, Draft-Off & Deterministic Runs
- **Disable drafting & reclaim VRAM:** Pass `--spec-type none` (or `--fnfl-spec-d 0`). Skips loading and converting MTP/DSpark weights and draft graphs, freeing ~323-440 MiB/card on Qwen4 and ~568 MiB across both cards on Qwen3.8-27B.
- **Strict greedy repeatability:** Pass `--fnfl-deterministic` with `temperature=0` (disables variable CPU/GPU miss splitting under expert cache and tensor-core joint routing so repeated runs are bit-identical).

### Experimental Volta Extended Top-K (Qwen4 Only)
- Build with `-DFNFL_QWEN4_TOPK=16` (Volta `sm_70` resident builds only) and launch with `--fnfl-route-norm-k 8` (Watch Your Norms Eq. 4 rescaling). Caps verify width to 5 rows (`spec_d <= 4`) and disables expert cache when `max_slots > 64`.

---

## 4. Per-Model Recommendations

| Engine (`general.architecture`) | Recommended Quants | Recommended Drafting | Notes |
|---|---|---|---|
| **`qwen4exp`** (`Qwen4-35B-A3B`) | `UD-Q8_K_XL` (2x V100), `UD-Q4_K_XL` (2x 6900 XT / 1x V100), `UD-IQ4_NL` or `GSQ-RCO-Q2_K_XL` (2x 1080 Ti) | Bundled/standalone Dec 7 MTP (`d=3` CUDA, `d=4` HIP) + `lookup=6`; optional `--fnfl-dflash2` / `--fnfl-hybrid` / `--fnfl-symbolic-draft` | Native `Q6_K`/`Q4_K`/`IQ4_XS`/`IQ3_S` expert codecs; `BF16` PLE mapped in-place |
| **`gemma4`** (`Gemma 4 26B-A4B`) | `UD-IQ4_XS` (fits 2x or 1x card) | `-md mtp-gemma-4-26B-A4B-it-Q8_0.gguf` (`d=3..4`) + `adaptive_d=1` | Auto uses `dot2` SWA FA2 on V100 and HSH+FA2 on RDNA2 |
| **`qwen35`** (`Qwen3.8-27B`, `Qwen3.5-2B/9B/27B`) | `Q5_K_M` / `UD-Q5_K_XL` / `Q6_K_L` | `--fnfl-dflash2` Q8 (`d=7`) or bundled `blk.64` MTP (`d=3..4`) + `--fnfl-hybrid` | Auto-enables `--fnfl-host-embd` on 16 GB cards; use `--fnfl-kv-format fwht_q4` for 128K |
| **`qwen35moe`** (`Qwen3.5/3.6-35B-A3B`, `122B-A10B`) | `UD-IQ3_XXS`, `Q4_K_M` | Bundled MTP or `--fnfl-dflash2` (skips unused MTP VRAM) | Grouped BLAS MoE prefill auto-gated to `n_expert <= 128` |
| **`inkling2`** (`Inkling-2-Mini`, `Inkling-2-Small 594B`) | `Q8_0`, `UD-Q8_K_XL` (native NVFP4), `GSQ-RCO-IQ3_S`, `UD-IQ4_XS` (`Q5_0`+`NVFP4`) | Auto-discovered sibling `dspark-*-Q8_0.gguf` (`d=3` HIP, `d=4` CUDA) or `*-MTP-BF16.gguf` | Keep experts VRAM-resident (2 GPUs) for long prompts; `FNFL_INK_EXP_CACHE_MIB` tunes LRU overflow cache |
| **`bailingmoe3` / `glm4moe`** (`Ling-3.2-Air`, `GLM-4.5/4.6/4.7`) | `IQ2_S`, `Q4_K_M`, `Q8_0` | `--fnfl-adaptive-d 1` (if draft present) | `bailingmoe3` uses chunk-32 WY KDA + dot2 MLA prefill |
| **`flash_next_coder`** (compile `-DFNFL_MODEL=flash_next_coder`) | `IQ1_M` / `IQ2_S` / `IQ3_XXS` / `IQ3_S` | Bundled `blk.48` Q2_0 MTP (`d=2`) | 100% VRAM-resident on 2x 16 GB cards at `-c 32768` |

---

## 5. Common Gotchas

- **ROCm 2-GPU P2P hangs or slowdowns on RX 6900 XT:** Always set `HSA_ENABLE_SDMA=0 HSA_USERPTR_FOR_PAGED_MEM=0`.
- **ROCm 7.2+ Clang library path on Arch Linux:** Pass `ROCM_PATH=/opt/rocm HIP_PATH=/opt/rocm` and `-DCMAKE_HIP_FLAGS="--rocm-path=/opt/rocm -L/opt/rocm/lib"`.
- **V100 driver / CUDA version:** CUDA 13 dropped Volta (`sm_70`); use CUDA 12.x (12.8/12.9 tested) with NVIDIA driver 580 series or earlier.
- **2-GPU CUDA graph deadlock under `compute-sanitizer` or `CUDA_LAUNCH_BLOCKING=1`:** Handled automatically since `v0.12.0` (`FNFL_PARALLEL_GRAPH_LAUNCH=1` forces concurrent card launch if needed).
- **Refused GGUFs / adapters:** Prism Hadamard-rotated (`prism.hadamard.*`) GGUFs, runtime `/lora-adapters` HTTP endpoints, ALoRA adapters, and quantized LoRA tensors fail loudly at load time by design.
