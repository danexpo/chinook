# Follow-up Plan: `fn::standalone_engine` Interface and Registry

## Motivation

`fn/glue/fnfl_glue.cpp` has grown past 4,000 lines because each non-Qwen4
architecture (`qwen35`, `qwen35moe`, `gemma4`, `glm4moe`, `bailingmoe3`,
`inkling2`, `muse_glimmer`, and `nemochonk`) is wired manually:

- `struct fnfl_engine` carries a dedicated `std::unique_ptr<...>` per
  architecture.
- Every C API dispatch point (`prefill`, `step`, `truncate`, `slot_tokens`,
  `release_slot`, `held`, `last_error`, `resident_tp`, `read_begin`,
  `read_step`, `read_cancel`, `read_info`, `pool`, `set_sampling`) repeats an
  N-way `if (engine->X != nullptr)` chain.
- `fnfl_plan()` spreads per-architecture capability checks across ad-hoc
  booleans and duplicated `find_<arch>_<draft>()` sibling-file helpers.
- Optional or backend-gated engines (such as Volta-only `CHINOOK_NEMOCHONK`)
  require `#ifdef` guards at every dispatch site.

Per-architecture engine directories (`fn/<arch>/`) remain the right structure
for peak decode speed: each model keeps its own hand-fused hot path while
reusing shared utilities (`fn/borrowed/`, `fn/kernels/`, `fn/dflash2/`,
`fn/runtime/host_sampler`, `fn/runtime/think_budget`). Only the glue seam
needs to stop scaling linearly with model count.

## Proposed Design (Standalone Follow-up PR)

1. **Add `fn/runtime/engine_iface.h` (`fn::standalone_engine`):**
   Define a minimal virtual interface matching the methods all standalone
   engines already expose:
   - `load(const fnfl_load_params &, fnfl_model_meta *, std::string & err)`
   - `set_sampling(int32_t slot, const fnfl_sampling &)`
   - `prefill(int32_t slot, const int32_t * tokens, int32_t n_tokens, int32_t n_past, fnfl_step_result *)`
   - `step(int32_t slot, fnfl_step_result *)`
   - `truncate(int32_t slot, int32_t n_keep)`
   - `slot_tokens(int32_t slot)`
   - `release_slot(int32_t slot)`
   - `held()`
   - `last_error()`
   - `resident_tp()`
   - `read_begin`, `read_step`, `read_cancel`, `read_info`
   - `pool(fnfl_pool_info *)`
   - Optional hooks with safe defaults: `set_vision(...)`, `apply_lora(...)`

2. **Add static `fn::engine_descriptor` registry:**
   Each architecture registers one small descriptor (linked in via
   `fn/CMakeLists.txt` only when enabled for the target backend):
   - `arch_names` (for example `{"inkling2", "inkling2_loop"}` or `{"nemochonk"}`)
   - `draft_kind` (`none`, `bundled_mtp`, `sibling_mtp`, `sibling_dspark`, `sibling_dflash2`) + optional `find_sibling_draft(model_path)` callback
   - `default_spec_d`, `max_slots`, `supports_lookup`, `supports_host_embd`
   - `cuda_only` / `min_sm` / `max_sm` metadata for clear refusal errors on unsupported builds
   - `create()` factory returning `std::unique_ptr<fn::standalone_engine>`

3. **Simplify `struct fnfl_engine` and `fn/glue/fnfl_glue.cpp`:**
   - Replace the 8 per-architecture `std::unique_ptr` members with a single
     `std::unique_ptr<fn::standalone_engine> ext;` (keeping `rt` and `split`
     for the core Qwen4 multi-slot/pipeline engine).
   - Collapse all 15+ dispatch functions to `if (engine->ext) return engine->ext->...;`.
   - Replace `#ifdef FNFL_HAVE_<ARCH>` blocks in `fnfl_glue.cpp` with descriptor
     lookup, so disabled or hardware-gated engines never pollute the glue file.
   - Drive draft discovery, `spec_d` defaults, and planner hints in `fnfl_plan()`
     from the matched `engine_descriptor`.

4. **Migration Plan:**
   - Ship as a dedicated, zero-behavior-change refactor PR after NemoChonk
     native integration lands.
   - Migrate all 8 standalone engines in one pass and verify greedy parity and
     `CHINOOK_PLAN` output remain identical across CUDA (`sm_70`) and ROCm HIP
     (`gfx1030`) builds.
   - Add a brief "Adding a new architecture" checklist referencing the
     descriptor interface, `src/llama-arch.{h,cpp}`, `common/parsers/`, and
     `fn/tools/check-includes.py`.
