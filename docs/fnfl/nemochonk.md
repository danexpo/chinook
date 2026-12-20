# NemoChonk-Volta engine (Mistral 5 Nano, 2× V100)

Chinook's optional dedicated engine for **Mistral 5 Nano**
(`NemoChonk-Nano-95B-A7B-Preview`), a 95B-parameter Mixture-of-Experts model with
about 6.7B active parameters per token. The engine lives under `fn/nemochonk/`
and ships with its own OpenAI-compatible server and parity/benchmark driver.

It is **opt-in** behind the CMake flag `-DCHINOOK_NEMOCHONK=ON` so the default
Chinook build (Qwen4 FNFL plus `llama-server` auto-dispatching Gemma 4,
Qwen3.5/3.6-dense & MoE, GLM 4 MoE, BailingMoE3 and Inkling-2) is unchanged.

The engine was originally developed in a dedicated repository by
**Chris / KD0CQ - TheMadCatter** and is ported here from
[`theMadCatter/NemoChonk-Volta@4b42a14`](https://github.com/theMadCatter/NemoChonk-Volta/tree/4b42a140eea1353aebad2158be5a633ad93301f3)
without numerical changes.

### Licensing note

Everything under `fn/nemochonk/` and `tools/fnfl-nemochonk-{parity,server}/`
is covered by [`fn/nemochonk/LICENSE`](../../fn/nemochonk/LICENSE), the
**MIT + NO CLAUDE License (MITNC-1.0, SPDX
`LicenseRef-MITNC-1.0`)** authored by *The Shop* at
[`the-shop/mitnc`](https://github.com/the-shop/mitnc). MITNC-1.0 keeps MIT
terms for every person and entity *except* a named Excluded Party
(Anthropic, PBC, its affiliates, and systems operated for their benefit:
Claude, Claude Code, ClaudeBot and related crawlers / training pipelines
are explicitly carved out from the grant, Section 2). The license is
**source-available, not an OSI-approved open-source licence**. It is
applied here as a per-directory licence inside an MIT repository — the
rest of Chinook (including the root `LICENSE`) is unchanged MIT. It is up
to the upstream maintainer whether Chinook accepts a sub-tree under that
licence; if not, the engine can stay in its dedicated repository and this
page can be treated as the integration recipe. Borrowed code under
`fn/borrowed/` and the rest of the Chinook / ggml / llama.cpp tree keeps
its MIT notices.

---

## Why a separate engine?

NemoChonk uses a bespoke model-specific API:

```cpp
fn::nemochonk::NemochonkEngine engine;
engine.load(gguf_path, gpu0, gpu1, max_ctx, err);
engine.load_mtp(mtp_gguf_path, err);
int32_t tok = engine.step_greedy(prev_tok, pos);
// or:
int32_t next = engine.prefill_batch(prompt, n, 0);
std::vector<int32_t> out;
engine.step_greedy_mtp(last_tok, pos, draft_k, out);
```

This is incompatible with Chinook's `fnfl_engine` slot/pool/stage seam used by
`llama-server`, so NemoChonk runs through its own dedicated binaries rather
than through `tools/server/`. The existing `llama-server` dispatch and every
load-time-dispatched architecture (`qwen4`, `qwen35`, `qwen35moe`, `gemma4`,
`glm4moe`, `bailingmoe3`, `inkling2`, `inkling2_loop`) behave exactly as
before — NemoChonk rides alongside, not through, the main server.

---

## Model

| Property | Value |
| --- | --- |
| GGUF `general.architecture` | `nemochonk` |
| Parameters | 95B total, about 6.7B active per token |
| Layers (trunk + MTP) | 40 trunk (`0..39`) + 1 MTP block (`40`) |
| Mix of layers | 32 GDP (Gated Delta Product, 3-step Householder) + 8 DSA MQA (sparse Lightning-Indexer) + 4 dense FFN (layers 0, 1, 38, 39) |
| Embedding dim | 3,072 |
| Vocab | 262,144 (`tekken-num3`) |
| Trained context | 1,048,576 |
| Experts | 512 routed, top-10 active + 1 shared expert (LatentMoE) |
| Expert quant | MXFP4 (`ffn_{up,down}_exps`), block-32 E2M1 + UE8M0 scale |
| Trunk quant | Q8_0 (everything else that is quantizable) |
| Static Hyper-Connections | 3 streams |
| Activation | Soft-capped ReLU² (`tanh` cap, `clamp = 16.0`) |
| Expert gating | Sigmoid, score-space bias, `expert_weights_norm = true`, `expert_weights_scale = 3.16` |
| MTP (block 40) | DSA MQA + LatentMoE + `nextn.{enorm,hnorm,eh_proj}` + `shared_head_norm` |

Full architecture, exact tensor inventory and mathematical specification:
[NemoChonk-Volta/ARCHITECTURE.md](https://github.com/theMadCatter/NemoChonk-Volta/blob/4b42a140eea1353aebad2158be5a633ad93301f3/ARCHITECTURE.md).

## Weight files

The engine needs two GGUFs:

| File | Size | SHA-256 |
| --- | ---: | --- |
| `NemoChonk-Nano-95B-A7B-Preview-MXFP4_MOE-Q8_0.gguf` | 53,382,819,040 B | `188e0f2573a92891b2f8d58adb7a0878ae96839352e162ae42003c08caa4fe67` |
| `mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf` | 3,530,486,560 B | `93eb27bb2847894d3fe7763ba2683af3610735c9a413a26b0eaaa3d135a9422a` |

These are locally converted from
[mistralai/NemoChonk-Nano-95B-A7B-Preview](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview)
with `convert_hf_to_gguf.py` from llama.cpp PR #35028. The exact conversion
steps are in
[`NemoChonk-Volta/QUICKSTART.md`](https://github.com/theMadCatter/NemoChonk-Volta/blob/4b42a140eea1353aebad2158be5a633ad93301f3/QUICKSTART.md).
Weights fall under the **Mistral 5 Ecosystem Open-Weight License**, not Chinook's MIT.

---

## Supported hardware

* 2× **NVIDIA Tesla V100 32 GB** (compute capability 7.0, `sm_70`). Tuned for
  this exact pair. Other arches are not supported.
* PCIe peer-to-peer (P2P) between the two cards is recommended; without P2P
  the engine falls back to host-staged transfers.
* Optional third V100 for the KV + indexer caches (`--kv-gpu`) to enable
  contexts above ~352 K tokens up to 1 M.

VRAM headroom (trunk + MTP, TP=2):

| Context | Peak per card | Fits on 2× V100 32 GB? |
| --- | ---: | --- |
| 128 K | 29.2 GiB | yes |
| 256 K | 30.7 GiB | yes |
| 352 K | 31.7 GiB | just (≈0.05 GiB free) |
| 368 K | — | no, load fails with OOM |
| 1 M | — | needs third-card `--kv-gpu` |

---

## Build

Build everything the engine needs in one go:

```bash
cmake -S . -B build-chinook-nemochonk \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_CUDA_ARCHITECTURES=70 \
    -DGGML_CUDA=OFF \
    -DCHINOOK_NEMOCHONK=ON

cmake --build build-chinook-nemochonk \
    --target fnfl-nemochonk fnfl-nemochonk-server fnfl-nemochonk-parity fnfl-nemochonk-test \
    -j"$(nproc)"
```

Notes:

* `CHINOOK_NEMOCHONK=ON` is incompatible with `FNFL_HIP=ON` (hard CMake error).
  Build the NemoChonk engine on a CUDA toolchain, separately from the ROCm/HIP
  Chinook build if you want both.
* The build warns — does not fail — when `CMAKE_CUDA_ARCHITECTURES` does not
  include `70`, so you can at least verify it compiles on non-Volta CI. Running
  the kernels on real hardware still needs an sm_70 GPU.
* `FNFL_GGML_DIR` (the prefixed-symbol pinned ggml used for CPU vision) is **not**
  required for NemoChonk — it does not use the vision module. If you are not
  also building `llama-server`, you can skip the ggml-prefix stage and the
  `--fnfl-vision-host` path.
* Binaries land in `build-chinook-nemochonk/bin/`.

---

## Running the server

```bash
export NEMOCHONK_MODEL_DIR=/path/to/models
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=0,1
./build-chinook-nemochonk/bin/fnfl-nemochonk-server \
    --model    "$NEMOCHONK_MODEL_DIR/NemoChonk-Nano-95B-A7B-Preview-MXFP4_MOE-Q8_0.gguf" \
    --mtp-path "$NEMOCHONK_MODEL_DIR/mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf" \
    --gpus 0,1 --max-ctx 131072 --draft-k 3 \
    --host 127.0.0.1 --port 8099
```

`--gpus` are indices inside `CUDA_VISIBLE_DEVICES`. The server binds to
localhost by default and has no API-key option, so keep it on 127.0.0.1 or
behind your own authenticated proxy. Prefix caching is on by default
(`--no-prefix-cache` turns it off), `--no-mtp` disables speculative decoding.

Supported endpoints: `/v1/chat/completions` (streaming + tools +
`reasoning_effort`), `/v1/completions`, `/v1/models`, `/health`.

The NemoChonk server is distinct from the main Chinook `llama-server`. Run
them on different ports when you want both engines live on one box.

---

## Environment flags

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

The default prefill path (with all three Tensor Core kernels on) is
**bit-exact against the previous FP32-reduction default** per the engine's
own `--longctx-lossless` parity (64/64 at 8K and 64K). The FP16 all-reduce
(`NEMOCHONK_PF_AR_FP16=1`) is intentionally off by default because it is not
bit-exact — logits can move by up to ~0.44 and the top-1 token can flip when
the top two logits are tied to within ~0.003.

---

## Performance (2× V100 32 GB, TP=2)

Measured by the engine authors with the parity tool at
`4b42a14`; reproduce with the commands under
[GPU validation checklist](#gpu-validation-checklist).

### Prefill

| Test | Default | FP16 all-reduce opt-in |
| --- | ---: | ---: |
| pp512 | 2,502 tok/s | 2,742 tok/s |
| pp4096 | **2,988 tok/s** | **3,315 tok/s** |
| pp16384 | 2,498 tok/s | 2,748 tok/s |
| 8K long-context | 2,437 tok/s | 2,654 tok/s |
| 64K long-context | 2,175 tok/s | 2,365 tok/s |

### Decode (greedy MTP, `tg128`)

| Context | Decode | Acceptance |
| --- | ---: | ---: |
| 512 | **~124 tok/s** | — |
| 4K | ~89 tok/s | — |
| 8K | ~118 tok/s | — |
| 16K | ~89 tok/s | — |
| 64K | ~109 tok/s | — |

Greedy MTP decode is bit-exact vs MTP-off: 64/64 identical tokens at 8K, 64K and
125K per NemoChonk-Volta parity runs.

### Long context

| Prompt | Setup | Prefill | MTP decode (`tg128`) | Peak free VRAM / compute card | Needle |
| ---: | --- | ---: | ---: | ---: | --- |
| 65,536 | 2 GPUs | 2,104 tok/s | 107.5 tok/s | 3.26 GiB | found |
| 131,072 | 2 GPUs | 1,937 tok/s | 111.8 tok/s | 2.53 GiB | found |
| 200,000 | 2 GPUs | 1,790 tok/s | 104.1 tok/s | 1.75 GiB | found |
| 262,144 | 2 GPUs | 1,677 tok/s | 97.3 tok/s | 1.06 GiB | found |
| 320,000 | 2 GPUs | 1,585 tok/s | 99.3 tok/s | 0.41 GiB | found |
| 352,000 | 2 GPUs | 1,538 tok/s | 101.3 tok/s | 0.05 GiB | found |
| 368,000 | 2 GPUs | — | does not fit (OOM on load) | 0 | — |
| 131,072 | 3 GPUs, `--kv-gpu` | 2,039 tok/s | 90.8 tok/s | 4.06 GiB | found |
| 524,288 | 3 GPUs, `--kv-gpu` | 1,630 tok/s | 94.4 tok/s | 4.06 GiB | found |
| 1,000,000 | 3 GPUs, `--kv-gpu` | 1,321 tok/s | 72.5 tok/s | 4.06 GiB | found |

---

## GPU validation checklist

Run on a host with 2× Tesla V100 32 GB PCIe (`sm_70`, CUDA 12.x, P2P between
the two cards when available; without P2P the engine falls back to host-staged
transfers). All commands assume `$NEMOCHONK_MODEL_DIR` points to the directory
holding the two GGUFs and that the build above exists in
`build-chinook-nemochonk/`.

### 1. Single-GPU kernel self-tests

```bash
./build-chinook-nemochonk/bin/fnfl-nemochonk-test
```

**Expected:** every kernel test prints `OK`; the process exits 0.

### 2. Lossless greedy parity + pp4096 prefill

```bash
export NEMOCHONK_MODEL_DIR=/path/to/models
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=0,1   # the two V100s to use; adjust to your host

./build-chinook-nemochonk/bin/fnfl-nemochonk-parity \
    --gpus 0,1 --max-ctx 16640 --bench-pp
```

**Expected per NemoChonk-Volta at 4b42a14, defaults:**

* pp4096 ≈ **2,988 tok/s** (± a few percent; Volta clocking varies run-to-run).
* `tg128` greedy decode ≈ **124 tok/s** at 512 context.
* Oracle parity: when `--oracle oracle_greedy.json` is supplied, 100% greedy
  tokens identical.

Optional FP16 all-reduce speedup (opt-in, not bit-exact):

```bash
NEMOCHONK_PF_AR_FP16=1 \
./build-chinook-nemochonk/bin/fnfl-nemochonk-parity --gpus 0,1 --max-ctx 16640 --bench-pp
```

**Expected:** pp4096 ≈ **3,315 tok/s**.

### 3. Depth-3 MTP decode benchmark

```bash
./build-chinook-nemochonk/bin/fnfl-nemochonk-parity \
    --gpus 0,1 --max-ctx 4608 --draft-k 3 --bench-mtp
```

**Expected:** greedy MTP decode ≈ **123 tok/s** at 512 context; MTP-on vs
MTP-off 100 % identical for 64/64 tokens.

### 4. Long-context needle + lossless check

Run from the Chinook repo root (the long-context prompt is built from the
repository's own source files):

```bash
./build-chinook-nemochonk/bin/fnfl-nemochonk-parity \
    --gpus 0,1 --max-ctx 131072 --draft-k 3 \
    --bench-longctx 125000 --longctx-lossless
```

**Expected:** needle `COBALT-V100-7394-NEBULA` found; prefill ≈ **1,937 tok/s**
at 128 K; MTP decode ≈ **112 tok/s**; `MTP-on == MTP-off` 64/64 tokens.

### 5. Serve

```bash
./build-chinook-nemochonk/bin/fnfl-nemochonk-server \
    --model    "$NEMOCHONK_MODEL_DIR/NemoChonk-Nano-95B-A7B-Preview-MXFP4_MOE-Q8_0.gguf" \
    --mtp-path "$NEMOCHONK_MODEL_DIR/mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf" \
    --gpus 0,1 --max-ctx 131072 --draft-k 3 \
    --host 127.0.0.1 --port 8099

curl http://127.0.0.1:8099/health
curl http://127.0.0.1:8099/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"Say hello in one sentence."}],"max_tokens":64,"temperature":0}'
```

**Expected:** `/health` returns 200; the chat completion returns one short
sentence. Server-side logs show a `draft_k=3` MTP-accepting decode.

---

## Credits

* The NemoChonk-Volta engine (`fn/nemochonk/`, `tools/fnfl-nemochonk-*`) is by
  **Chris / KD0CQ - TheMadCatter**, Copyright (c) 2026 Chris / KD0CQ -
  TheMadCatter, under the MIT + NO CLAUDE License (MITNC-1.0) in
  [`fn/nemochonk/LICENSE`](../../fn/nemochonk/LICENSE).
* The engine borrows the GGUF reader (`fn/borrowed/`) and Volta groundwork from
  Chinook ([danexpo/chinook](https://github.com/danexpo/chinook)) and
  FNFL ([bitexploder/fnfl-v100](https://github.com/bitexploder/fnfl-v100)),
  which stay under their original MIT notices.
* The tokenizer and GGUF CPU library are from
  [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp) (MIT). The
  `nemochonk` architecture reference is llama.cpp PR #35028.
* Tile-plan / dual-stream ideas are inspired by
  [IKISUGI](https://github.com/kuraneko1/IKISUGI) and
  [Strata](https://github.com/Niko1221/Strata).
* Model weights are by **Mistral AI** under the Mistral 5 Ecosystem Open-Weight
  License.
* Published comparisons include
  [Project Maya](https://github.com/mw00/project-maya) and
  [ninfer TP2](https://github.com/odyssey1794/ninfer-all-nemochonk-tp2).

Upstream engine source and full engineering notes:
[`theMadCatter/NemoChonk-Volta`](https://github.com/theMadCatter/NemoChonk-Volta).
