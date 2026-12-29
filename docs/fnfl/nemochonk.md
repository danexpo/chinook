# NemoChonk Engine (Mistral 5 Nano, Volta CUDA & ROCm HIP, TP=1/TP=2)

Chinook integrates the **NemoChonk-Volta** engine for **Mistral 5 Nano**
(`NemoChonk-Nano-95B-A7B-Preview`, 95B total / ~6.7B active parameters)
directly into `llama-server`. Loading any `general.architecture = "nemochonk"`
GGUF auto-dispatches into `fn/nemochonk/` through `fnfl_engine` just like
Qwen4, Gemma 4, Qwen3.5/3.6, Inkling-2, and Muse Glimmer.

The core CUDA engine (`fn/nemochonk/`) and parity/test tools were originally
developed by **Chris / KD0CQ - TheMadCatter** and ported from
[`theMadCatter/NemoChonk-Volta@4b42a14`](https://github.com/theMadCatter/NemoChonk-Volta/tree/4b42a140eea1353aebad2158be5a633ad93301f3)
under Chinook's repo-root **MIT** license (every NemoChonk-authored source file
carries an `SPDX-License-Identifier: MIT` header).

---

## Native `llama-server` Integration

Unlike a standalone server binary, NemoChonk runs inside Chinook's unified
`llama-server` and inherits its full feature set:

- **Zero-flag auto-dispatch:** `llama-server -m <nemochonk.gguf> -c 131072 --jinja` detects `general.architecture = "nemochonk"`, automatically sets `-np 1` when `-np` is omitted, and loads the Volta engine.
- **Bundled or separate MTP weights:** Supports both upstream `llama.cpp`'s default bundled-MTP single GGUF (layers `0..39` + `blk.40` in one file) and separate `--no-mtp` trunk + sibling `mtp-*.gguf` files (auto-discovered beside the trunk when unambiguous or passed explicitly via `-md`).
- **Native tokenizer & parser:** Includes the linear-time `tekken-num3` pre-tokenizer (`src/llama-vocab.cpp`) and a dedicated PEG chat/reasoning/tool-call parser (`common/parsers/nemochonk.cpp`) supporting `[MODEL_SETTINGS]`, `[THINK]...[/THINK]` streaming deltas (including unfinished thinking on token limits), and parallel `[TOOL_CALLS]<name>[ARGS]<json>` (note: FNFL does not enforce constrained grammar decoding or `response_format` JSON schemas).
- **Client-friendly `reasoning_effort`:** Mistral 5 Nano's embedded Jinja template accepts only `"low"`, `"high"`, and `"max"`. Chinook normalizes standard aliases (`"medium" -> "high"`, `"xhigh" -> "max"`, `"none"/"off"/"minimal" -> "low"` with empty `[THINK][/THINK]` prefill) so standard OpenAI clients never trigger template errors.
- **`--reasoning-budget` & exact sampled MTP:** Supports Chinook's server-side thinking-budget enforcement (`--reasoning-budget`, `--reasoning-budget-message`) and matches `fn::runtime::host_sampler`'s exact `top_k -> top_p -> min_p -> temperature` distribution inside speculative rejection sampling.
- **Multi-slot serving (`-np 1..4`):** Defaults to `-np 1` when `-np` is omitted; passing `-np 2`..`-np 4` partitions `-c` into fixed per-slot contexts (`n_ctx_slot = n_ctx / np`) with isolated per-slot GDP/KV/MTP states, bounded prefix checkpoints (`CHINOOK_NEMOCHONK_MAX_CP`, default unlimited for `-np 1` and `8`/slot for `-np > 1`), lazy per-slot CUDA/HIP graphs, and resumable chunked `read_step` interleaving (one `pf_max_b` chunk per turn between writer decode steps; tune chunk latency with `CHINOOK_NEMOCHONK_PF_MAX_B`).
- **Host-CPU Pixtral vision (`--mmproj`):** Loads compatible `clip.projector_type = "pixtral"` projector GGUFs (such as `mmproj-BF16.gguf`) in host RAM (0 MiB VRAM) with an LRU embedding cache (`--fnfl-vision-host-threads`, `--fnfl-vision-host-cache-mb`), automatic sibling `mmproj-*.gguf` discovery, Tekken `[IMG]` / `[IMG_BREAK]` / `[IMG_END]` alignment, per-slot image digest validation for prefix checkpoints, and full `-np 1..4` multimodal prefill + MTP continuity. Vision encoding runs synchronously on admission and defaults to a `1024`-merged-token cap (`CHINOOK_NEMOCHONK_VISION_MAX_TOKENS`, `0` for uncapped `1540` longest edge) to keep cold CPU encode latency bounded under `-np > 1`.
- **Opt-in 3-stream directional ablation:** Disabled by default (zero runtime overhead). Setting `CHINOOK_NEMOCHONK_ABLATE_DIR=<path>` (or `--ablate-dir` in `fnfl-nemochonk-parity`) loads a unit-normalized direction vector (raw little-endian float32 `[D]`, `[3*D]`, `[n_layer, D]`, `[n_layer, 3*D]` or GGUF `ablate.direction` / `blk.{il}.ablate.direction` in `F32`/`F16`/`BF16`) and applies `S <- S - scale * (S . r) * r` after each attention/GDP and FFN/MoE `hc_write` across the selected trunk layers, preserving CUDA/HIP Graph capture and bit-exact greedy MTP parity.
- **Scope & constraints:** `--lora` adapters are not supported and return a clear refusal error.

---

## Model

| Property | Value |
| --- | --- |
| GGUF `general.architecture` | `nemochonk` |
| Parameters | 95B total, ~6.7B active per token |
| Layers (trunk + MTP) | 40 trunk (`0..39`) + 1 MTP block (`40`) |
| Mix of layers | 32 GDP (Gated Delta Product, 3-step Householder) + 8 DSA MQA (sparse Lightning-Indexer) + 4 dense FFN (layers 0, 1, 38, 39) |
| Embedding dim | 3,072 |
| Vocab | 262,144 (`tekken-num3`) |
| Trained context | 1,048,576 |
| Experts | 512 routed, top-10 active + 1 shared expert (LatentMoE) |
| Expert quant | MXFP4 (`ffn_{up,down}_exps`), block-32 E2M1 + UE8M0 scale |
| Trunk quant | Q8_0 (other quantizable weights) |
| Static Hyper-Connections | 3 streams |
| Activation | Soft-capped ReLU^2 (`tanh` cap, `clamp = 16.0`) |
| Expert gating | Sigmoid, score-space bias, `expert_weights_norm = true`, `expert_weights_scale = 3.16` |
| MTP (block 40) | DSA MQA + LatentMoE + `nextn.{enorm,hnorm,eh_proj}` + `shared_head_norm` |

Full architecture, tensor inventory, and math specification:
[NemoChonk-Volta/ARCHITECTURE.md](https://github.com/theMadCatter/NemoChonk-Volta/blob/4b42a140eea1353aebad2158be5a633ad93301f3/ARCHITECTURE.md).

## Weight Files

The engine supports either:

1. **Separate trunk + MTP GGUFs** (converted with `--no-mtp` + `--mtp`):

| File | Size | SHA-256 |
| --- | ---: | --- |
| `NemoChonk-Nano-95B-A7B-Preview-MXFP4_MOE-Q8_0.gguf` | 53,382,819,040 B | `188e0f2573a92891b2f8d58adb7a0878ae96839352e162ae42003c08caa4fe67` |
| `mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf` | 3,530,486,560 B | `93eb27bb2847894d3fe7763ba2683af3610735c9a413a26b0eaaa3d135a9422a` |

2. **Bundled trunk + MTP single GGUF** (current upstream `llama.cpp` `convert_hf_to_gguf.py` default, containing both layers `0..39` and `blk.40` MTP tensors in one file).

3. **Quantized GGUF checkpoints (experimental; `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ2_M`, `IQ3_XXS`, `IQ3_XS`, `IQ3_S`, `IQ4_XS`, `Q2_K`, `Q3_K`, `Q4_K_M`, `Q5_K_M`, `Q6_K`):**
   Routed LatentMoE experts (`ffn_up_exps.weight`, `ffn_down_exps.weight`) run
   natively in `mxfp4`, `iq2_xxs`, `iq2_xs`, `iq2_s`, `iq3_xxs`, `iq3_s`,
   `iq4_xs`, `q2_k`, `q3_k`, `q4_k`, `q5_k`, and `q6_k` (including per-layer
   mixed/hybrid up/down formats across both resident VRAM and pointer-table
   offload). Non-`q8_0` trunk projections (`q6_k`, `q5_k`, `q4_k`, `q3_k`,
   `q2_k`, `q5_0`, `q5_1`, `q4_0`, `q4_1`, `iq4_xs`, `iq4_nl`, `iq3_s`,
   `iq3_xxs`, `iq2_s`, `iq2_xs`, `iq2_xxs`, `f16`, `bf16`, `f32`) are decoded
   to repacked `Q8_0` at load time. Kernel bit-exactness and a synthetic
   mixed-GGUF end-to-end run are verified on both HIP and Volta; full 95B
   quantized GGUF runs remain **experimental** until validated on published
   95B quant checkpoints.

Weights are converted from
[mistralai/NemoChonk-Nano-95B-A7B-Preview](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview)
and fall under the **Mistral 5 Ecosystem Open-Weight License**, not Chinook's
MIT license.

---

## Supported Hardware

- **2x NVIDIA Tesla V100 32 GB** (CUDA compute capability 7.0, `sm_70`). The
  MXFP4 MoE and GDP/DSA kernels are tuned for Volta `sm_70`.
- **AMD ROCm HIP Wave32 (`gfx1030`, e.g. 2x RX 6900 XT 16 GB + 128 GB RAM,
  experimental):** `fn/nemochonk/` builds natively with `-DFNFL_HIP=ON` and runs
  the full 95B model + pinned VRAM MTP `blk.40` in TP=2 using automatic
  host-RAM expert offload, hot-expert VRAM caching (~50-52% of trunk experts
  resident on 2x 16 GB), mapped host `token_embd`, and whole-step HIP graphs.
  On RDNA2, set `HSA_ENABLE_SDMA=0 HSA_USERPTR_FOR_PAGED_MEM=0`. Offloading
  MXFP4 experts + mapped `token_embd` requires ~45.5 GiB of ROCm GTT aperture
  (128 GB RAM default `amdgpu` GTT is ~62.8 GiB; smaller-RAM hosts need
  `amdgpu.gttsize` / `ttm.pages_limit` tuned accordingly).
- **Single-GPU TP=1 mode (`--fnfl-single-card <id>`, or automatic when 1 GPU is visible):**
  Runs the full 95B trunk + pinned VRAM MTP `blk.40` on a single GPU (e.g.
  1x V100 32 GB + RAM with ~54% hot-expert VRAM cache, or 1x RX 6900 XT 16 GB
  + RAM with ~19% hot-expert VRAM cache) with zero P2P allreduces, full
  whole-step CUDA/HIP graph capture, and bit-exact greedy MTP parity. Under
  host-RAM expert offload (1x V100, 1x/2x RX 6900 XT), passing `--fnfl-spec-d 0`
  disables MTP, returns ~1.0-1.9 GiB to the hot-expert VRAM cache, and can
  deliver ~18-33% higher single-stream decode speed when PCIe misses dominate.
- PCIe peer-to-peer (P2P) between the two cards is used when available, with an
  automatic coherent mapped-host P2P fallback when direct PCIe P2P is
  unavailable (override via `CHINOOK_NEMOCHONK_P2P=direct|mapped|off`).
- Host-RAM expert offload activates automatically whenever trunk + MTP + KV
  exceed free VRAM (or `--fnfl-device-cap-mib`); on 2x 32 GB V100 the
  100%-VRAM resident path runs unchanged up to ~320K context with zero host
  expert allocations, and larger contexts (`352K+`, including `416K` with 100%
  hot-expert residency) switch automatically instead of OOMing.
- Optional third V100 for the KV + indexer caches (`fnfl-nemochonk-parity --kv-gpu`)
  enables 100%-VRAM resident contexts above ~320K up to 1M tokens.

VRAM headroom (100%-resident trunk + MTP, TP=2):

| Context | Peak per card | Fits 100% resident on 2x V100 32 GB? |
| --- | ---: | --- |
| 128K | 29.2 GiB | yes |
| 256K | 30.7 GiB | yes |
| 320K | 31.3 GiB | yes (tight) |
| 352K-416K+ | auto-offload | switches automatically to host-RAM offload (`100%` hot cache through 416K, or use `--kv-gpu`) |
| 1M | - | needs third-card `--kv-gpu` (or host-RAM offload) |

---

## Build

`CHINOOK_NEMOCHONK` defaults to `ON` and automatically enables itself when
building Chinook for CUDA Volta (`-DFNFL_HIP=OFF -DCMAKE_CUDA_ARCHITECTURES=70`)
or AMD ROCm HIP Wave32 (`-DFNFL_HIP=ON`, experimental). On non-Volta CUDA builds
(such as Pascal `sm_61` or Ampere `sm_86`), `fnfl-nemochonk` is skipped cleanly
with no build errors; attempting to load a `nemochonk` GGUF on those builds
returns a clear error.

```bash
cmake -S . -B build-v100 \
    -DCMAKE_BUILD_TYPE=Release \
    -DFNFL_HIP=OFF \
    -DCMAKE_CUDA_ARCHITECTURES=70 \
    -DGGML_CUDA=OFF

cmake --build build-v100 --target llama-server -j"$(nproc)"
```

To also build the optional kernel self-test and parity/benchmark driver
(`EXCLUDE_FROM_ALL`):

```bash
cmake --build build-v100 \
    --target fnfl-nemochonk-test fnfl-nemochonk-parity \
    -j"$(nproc)"
```

Pass `-DCHINOOK_NEMOCHONK=OFF` if you want to omit NemoChonk from a Volta build.

---

## Running `llama-server`

```bash
export NEMOCHONK_MODEL_DIR=/path/to/models
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=0,1

./build-v100/bin/llama-server \
    -m "$NEMOCHONK_MODEL_DIR/NemoChonk-Nano-95B-A7B-Preview-MXFP4_MOE-Q8_0.gguf" \
    -c 131072 -np 1 --jinja \
    --fnfl-spec-d 3 \
    --host 127.0.0.1 --port 8080
```

Notes:

- If a sibling `mtp-*.gguf` with `general.architecture = "nemochonk"` sits in
  the same directory as the trunk, Chinook discovers it automatically. Pass
  `-md /path/to/mtp-*.gguf` to specify it explicitly, or `--fnfl-spec-d 0` to
  disable speculative MTP decoding.
- If the GGUF already bundles `blk.40` MTP tensors, no separate `-md` file is
  needed.
- If a sibling `mmproj-*.gguf` with `clip.projector_type = "pixtral"` and
  matching `projection_dim = 3072` sits beside the trunk, Chinook discovers it
  automatically (0 MiB VRAM, host-CPU encoding). Pass `--mmproj <path>` to
  select a specific projector, or set `CHINOOK_NO_AUTO_MMPROJ=1` to disable
  automatic sibling discovery. By default large photos are capped to `1024`
  merged vision tokens (`CHINOOK_NEMOCHONK_VISION_MAX_TOKENS=0` uses the full
  `1540` longest edge).
- Use `--reasoning-budget N` (or per-request `reasoning_budget`) to cap
  thinking tokens cleanly at `[/THINK]`.

---

## Environment Flags

NemoChonk reads its own env vars; none clash with Chinook's `CHINOOK_*` or
`FNFL_*` names.

| Flag | Default | Effect |
| --- | --- | --- |
| `NEMOCHONK_MOE_WMMA=0` | on | Use the bit-exact MXFP4 MoE prefill kernels instead of the WMMA ones |
| `NEMOCHONK_GDP_WY=0` | on | Use the earlier GDP Householder prefill instead of the chunkwise WY Tensor Core path |
| `NEMOCHONK_MQA_WMMA=0` | on | Use the earlier MQA prefill attention instead of the flash-style WMMA kernel |
| `NEMOCHONK_MOE_MMA=0` | on | Use the earlier WMMA MXFP4 MoE prefill instead of the `mma.sync` kernels with the GPU tile plan |
| `NEMOCHONK_PF_OVERLAP=0` | on | Run the routed MoE branch in sequence instead of overlapping it with attention/GDP, the attention all-reduce and the shared expert |
| `NEMOCHONK_PF_AR_FP16=1` | **off** | Opt in to the FP16 P2P all-reduce for prefill (faster, not bit-exact) |
| `NEMOCHONK_PF_AR_DB=0/1` | follows FP16 | Double-buffered single-barrier all-reduce (on by default only with FP16) |
| `NEMOCHONK_NEEDLE_DEPTH=<0..100>` | unset | Parity tool only: put the long-context needle at that depth |
| `NEMOCHONK_GPU0_BOOST=0` | on | Turn off the KV-GPU boost keeper (only used with `--kv-gpu`) |
| `CHINOOK_NEMOCHONK_KV_GPU=<id>` | `-1` (off) | Optional third Volta GPU index for KV + indexer caches (contexts > 352K up to 1M) |
| `CHINOOK_NEMOCHONK_P2P=direct\|mapped\|off` | auto | Select TP=2 P2P transport (defaults to `direct`, falling back to coherent `mapped-host`) |
| `CHINOOK_NEMOCHONK_GRAPH=0` | on | Disable CUDA/HIP graph capture in the `llama-server` adapter |
| `CHINOOK_NEMOCHONK_PREFIX_CACHE=0` | on | Disable GDP/DSA prefix checkpoint caching in the `llama-server` adapter |
| `CHINOOK_NEMOCHONK_CP_STRIDE=<N>` | `4096` | Prefix checkpoint stride in tokens (rounded to multiples of `pf_max_b`) |
| `CHINOOK_NEMOCHONK_MAX_CP=<N>` | `0` (`-np 1`) / `8` (`-np > 1`) | Max host prefix checkpoints retained per slot (`0` = unlimited) |
| `CHINOOK_NEMOCHONK_OFFLOAD=1` | auto | Force host-RAM expert offload + hot-VRAM pool even when experts fit in VRAM |
| `CHINOOK_NEMOCHONK_EXPERT_CACHE_MIB=<N>` | auto | Cap per-card hot-expert VRAM pool in MiB (any value `>= 0` forces offload; `0` = all experts in mapped host RAM) |
| `CHINOOK_NEMOCHONK_PF_MAX_B=<N>` | `2048` resident / `512` offload | Override prefill chunk batch size (`[64, 2048]`, multiple of 64) |
| `CHINOOK_NEMOCHONK_ADAPT_EVERY=<N>` | `4` | Decode steps between heat-ranked hot-expert swaps (`0` = disable dynamic swaps and trace D2H) |
| `CHINOOK_NEMOCHONK_ADAPT_MAX_SWAPS=<N>` | `16` (decode) / auto up to `128` (prefill warmup) | Maximum hot-expert VRAM swaps per round (when set explicitly, caps both decode and prefill warmup) |
| `CHINOOK_NEMOCHONK_VISION_MAX_TOKENS=<N>` | `1024` | Max merged vision tokens per image for host-CPU Pixtral encoding (`0` = full `preproc_image_size` edge) |
| `CHINOOK_NEMOCHONK_ABLATE_DIR=<path>` | unset (off) | Opt-in 3-stream wide residual ablation direction file (raw F32 `[D]`/`[3*D]`/`[L,D]`/`[L,3*D]` or GGUF `ablate.direction` / `blk.{il}.ablate.direction`) |
| `CHINOOK_NEMOCHONK_ABLATE_SCALE=<float>` | `1.0` | Projection scale `alpha` for `S <- S - alpha * (S . r) * r` (`0` = no-op) |
| `CHINOOK_NEMOCHONK_ABLATE_LAYERS=<L\|L0-L1>` | unset (`0-39`) | Inclusive trunk layer range to ablate (default: all trunk layers) |

The default prefill path (with all three Tensor Core kernels on) is bit-exact
against the FP32-reduction reference (64/64 at 8K and 64K). `NEMOCHONK_PF_AR_FP16=1`
is off by default because it is not bit-exact.

---

## Performance (2x V100 32 GB, TP=2)

Measured upstream with `fnfl-nemochonk-parity` at `4b42a14`:

### Prefill

| Test | Default | FP16 all-reduce opt-in |
| --- | ---: | ---: |
| pp512 | 2,502 tok/s | 2,742 tok/s |
| pp4096 | **2,988 tok/s** | **3,315 tok/s** |
| pp16384 | 2,498 tok/s | 2,748 tok/s |
| 8K long-context | 2,437 tok/s | 2,654 tok/s |
| 64K long-context | 2,175 tok/s | 2,365 tok/s |

### Decode (greedy MTP, `tg128`)

| Context | Decode |
| --- | ---: |
| 512 | **~124 tok/s** |
| 4K | ~89 tok/s |
| 8K | ~118 tok/s |
| 16K | ~89 tok/s |
| 64K | ~109 tok/s |

Greedy MTP decode is bit-exact vs MTP-off (64/64 identical tokens at 8K, 64K,
and 125K).

### Long Context

| Prompt | Setup | Prefill | MTP decode (`tg128`) | Peak free VRAM / compute card | Needle |
| ---: | --- | ---: | ---: | ---: | --- |
| 65,536 | 2 GPUs | 2,104 tok/s | 107.5 tok/s | 3.26 GiB | found |
| 131,072 | 2 GPUs | 1,937 tok/s | 111.8 tok/s | 2.53 GiB | found |
| 200,000 | 2 GPUs | 1,790 tok/s | 104.1 tok/s | 1.75 GiB | found |
| 262,144 | 2 GPUs | 1,677 tok/s | 97.3 tok/s | 1.06 GiB | found |
| 320,000 | 2 GPUs | 1,585 tok/s | 99.3 tok/s | 0.41 GiB | found |
| 352,000 | 2 GPUs | 1,538 tok/s | 101.3 tok/s | 0.05 GiB | found |
| 368,000 | 2 GPUs | - | does not fit (OOM on load) | 0 | - |
| 131,072 | 3 GPUs, `--kv-gpu` | 2,039 tok/s | 90.8 tok/s | 4.06 GiB | found |
| 524,288 | 3 GPUs, `--kv-gpu` | 1,630 tok/s | 94.4 tok/s | 4.06 GiB | found |
| 1,000,000 | 3 GPUs, `--kv-gpu` | 1,321 tok/s | 72.5 tok/s | 4.06 GiB | found |

---

## GPU Validation Checklist

### 1. Single-GPU kernel self-tests

```bash
./build-v100/bin/fnfl-nemochonk-test
```

### 2. Parity and MTP benchmarks

`fnfl-nemochonk-parity` expects an oracle JSON file (pass `--oracle /path/to/oracle_greedy.json`,
generated from reference `llama.cpp`; no oracle file is tracked in this repo):

```bash
export NEMOCHONK_MODEL_DIR=/path/to/models
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=0,1

./build-v100/bin/fnfl-nemochonk-parity --oracle /path/to/oracle_greedy.json --gpus 0,1 --max-ctx 16640 --bench-pp
./build-v100/bin/fnfl-nemochonk-parity --oracle /path/to/oracle_greedy.json --gpus 0,1 --max-ctx 4608 --draft-k 3 --bench-mtp
```

### 3. Unified `llama-server` smoke test

```bash
./build-v100/bin/llama-server \
    -m "$NEMOCHONK_MODEL_DIR/NemoChonk-Nano-95B-A7B-Preview-MXFP4_MOE-Q8_0.gguf" \
    -c 131072 -np 1 --jinja --host 127.0.0.1 --port 8080

curl http://127.0.0.1:8080/health
curl http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"Say hello in one sentence."}],"max_tokens":64,"temperature":0}'
```

---

## Credits

- The NemoChonk-Volta engine (`fn/nemochonk/`, `tools/fnfl-nemochonk-parity`)
  is by **Chris / KD0CQ - TheMadCatter**, Copyright (c) 2026 Chris / KD0CQ -
  TheMadCatter, contributed under Chinook's root MIT [`LICENSE`](../../LICENSE).
- The engine borrows the GGUF reader (`fn/borrowed/`) and Volta groundwork from
  Chinook ([danexpo/chinook](https://github.com/danexpo/chinook)) and
  FNFL ([bitexploder/fnfl-v100](https://github.com/bitexploder/fnfl-v100)),
  which stay under their original MIT notices.
- The tokenizer and GGUF CPU library are from
  [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp) (MIT). The
  `nemochonk` architecture and `tekken-num3` pre-tokenizer reference
  llama.cpp PR #35028.
- Tile-plan / dual-stream ideas are inspired by
  [IKISUGI](https://github.com/kuraneko1/IKISUGI) and
  [Strata](https://github.com/Niko1221/Strata).
- Model weights are by **Mistral AI** under the Mistral 5 Ecosystem Open-Weight
  License.

Upstream engine source and full engineering notes:
[`theMadCatter/NemoChonk-Volta`](https://github.com/theMadCatter/NemoChonk-Volta).
