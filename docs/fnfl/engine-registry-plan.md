# `fn::standalone_engine` Interface and Registry

Status: **Implemented**. See [adding-an-architecture.md](adding-an-architecture.md)
for the step-by-step developer checklist.

## Motivation

`fn/glue/fnfl_glue.cpp` previously grew past 4,000 lines because each non-Qwen4
architecture (`qwen35`, `qwen35moe`, `gemma4`, `glm4moe`, `bailingmoe3`,
`inkling2`, `muse_glimmer`, and `nemochonk`) was wired manually:

- `struct fnfl_engine` carried a dedicated `std::unique_ptr<...>` per
  architecture (plus `mg_vision` for Muse Glimmer).
- Every C API dispatch point (`prefill`, `step`, `truncate`, `slot_tokens`,
  `release_slot`, `held`, `last_error`, `resident_tp`, `read_begin`,
  `read_step`, `read_cancel`, `read_info`, `pool`, `set_sampling`, state blobs,
  and vision hooks) repeated an N-way `if (engine->X != nullptr)` chain.
- `chinook_autoconfig()` spread per-architecture capability checks across ad-hoc
  booleans and duplicated sibling-file finders.
- Optional or backend-gated engines (such as Volta-only `CHINOOK_NEMOCHONK`)
  required `#ifdef FNFL_HAVE_NEMOCHONK` guards at every dispatch site.

Per-architecture engine directories (`fn/<arch>/`) remain the right structure
for peak decode speed: each model keeps its own hand-fused hot path while
reusing shared utilities (`fn/borrowed/`, `fn/kernels/`, `fn/dflash2/`,
`fn/runtime/sampling_host.h`, `fn/runtime/think_budget.h`). Only the glue seam
needed to stop scaling linearly with model count.

## Implemented Architecture

1. **`fn/runtime/engine_iface.{h,cpp}` (`fnfl-engine-iface`):**
   - Pure C++17 host library (zero CUDA/HIP, ggml, or UCX dependencies) defining:
     - `fn::standalone_engine`: virtual base class covering the common engine
       contract (`load`, `set_sampling`, `prefill`, `step`, `truncate`,
       `slot_tokens`, `release_slot`, `held`, `last_error`, `resident_tp`,
       `read_begin`, `read_step`, `read_cancel`, `read_info`, `pool`) plus safe
       default optional hooks for state blobs (`state_size`, `state_dump`,
       `state_adopt`, `state_adoptable`, `state_fingerprint`) and multimodal
       vision (`has_vision`, `image_token`, `image_start_tag`, `image_end_tag`,
       `prepare_image`, `prefill_with_embeds`, `read_begin_with_embeds`,
       `prefill_images`, `read_begin_images`).
     - `fn::engine_descriptor` and thread-safe registry (`fn::register_engine`,
       `fn::find_engine`, `fn::registered_engines`, `fn::check_engine_available`,
       `fn::find_sibling_ggufs`).
   - Covered by the CPU-only `fnfl-engine-iface-test` target.

2. **Linker-safe registration (`fn/glue/builtin_engines.{h,cpp}`):**
   - Each standalone engine defines `namespace fn::<arch> { void register_engine(); }`.
   - `fn::register_builtin_engines()` calls each engine's `register_engine()`
     once via `std::call_once`, ensuring descriptors are never dead-stripped
     from static archives (`.a`) by the linker.
   - When `CHINOOK_NEMOCHONK` is disabled or the build does not target Volta
     `sm_70` (e.g., ROCm HIP), `fn/CMakeLists.txt` links `fnfl-nemochonk-stub`
     (`fn/nemochonk/nemochonk_stub.cpp`), which registers the same `nemochonk`
     descriptor with `create = nullptr` and `unsupported_reason` set.

3. **Simplified `fn/glue/fnfl_glue.cpp`:**
   - Replaced all 8 per-architecture `std::unique_ptr` members and `mg_vision`
     with a single `std::unique_ptr<fn::standalone_engine> ext;` and
     `const fn::engine_descriptor * desc;` (leaving core Qwen4 `rt` and `split`
     untouched).
   - Collapsed every dispatch function to a single `if (engine->ext != nullptr)`
     call and removed all `#ifdef FNFL_HAVE_NEMOCHONK` blocks from
     `fnfl_glue.cpp`.
   - Moved Muse Glimmer's host-CPU vision encoder ownership into
     `fn::muse_glimmer::engine`.
   - Drove sibling draft/mmproj discovery, `default_spec_d`, `dflash2_spec_d`,
     `single_slot_only`, `supports_lora`, `supports_host_embd`,
     `supports_rope_cli`, `supports_prompt_chunk`, and VRAM admission hints in
     `chinook_autoconfig()` and `fnfl_load_impl()` from the matched
     `engine_descriptor`.
