# Adding a New Standalone Architecture

Per-architecture engine directories under `fn/<arch>/` keep each model's fused
decode and prefill kernels independent while sharing the server glue seam via
`fn::standalone_engine` and the static `fn::engine_descriptor` registry. Adding
a new architecture requires no edits to `fn/glue/fnfl_glue.cpp`.

## Checklist

1. **GGUF architecture metadata (`src/llama-arch.{h,cpp}`):**
   - Add the `LLM_ARCH_<NAME>` enum value in `src/llama-arch.h` and register its
     `general.architecture` string and tensor names in `src/llama-arch.cpp` so
     the CPU tokenizer and metadata loader accept the GGUF.

2. **Chat / tool-call / reasoning parser (`common/parsers/` and `common/chat.cpp`):**
   - If the model uses custom thinking tags or tool-call syntax, add a parser
     under `common/parsers/<arch>.cpp`, list it in `common/parsers/sources.cmake`
     and `common/parsers/parsers.h`, and wire detection in `common/chat.cpp`.

3. **Standalone engine implementation (`fn/<arch>/`):**
   - Create `fn/<arch>/<arch>.h`, `fn/<arch>/<arch>_engine.cpp`, loader, and
     kernels.
   - Inherit `class engine final : public fn::standalone_engine` (include
     `fn/runtime/engine_iface.h`).
   - Implement the required lifecycle, decode, and async read-job methods:
     `load`, `set_sampling`, `prefill`, `step`, `truncate`, `slot_tokens`,
     `release_slot`, `held`, `last_error`, `resident_tp`, `read_begin`,
     `read_step`, `read_cancel`, `read_info`, and `pool`.
   - Override optional hooks as needed:
     - Prompt-cache state blobs: `state_size`, `state_dump`, `state_adopt`
       (plus `state_adoptable` and `state_fingerprint` for FSB1 v2 NVMe
       cartridges).
     - Multimodal / vision (`--mmproj`): `has_vision`, `image_token`,
       `image_start_tag`, `image_end_tag`, `prepare_image`,
       `prefill_with_embeds`, `read_begin_with_embeds`, `prefill_images`, and
       `read_begin_images`.

4. **Descriptor registration (`fn/<arch>/<arch>_engine.cpp` + `fn/glue/builtin_engines.cpp`):**
   - Define `namespace fn::<arch> { void register_engine(); }` and call
     `fn::register_engine(desc)` with:
     - `arch_names` (all GGUF `general.architecture` strings handled),
       `err_prefix`, `display_name`, and optional `plan_name`.
     - Draft metadata (`draft`, `find_sibling_draft`, `has_spec_draft`,
       `default_spec_d_cuda`, `default_spec_d_hip`, `dflash2_spec_d`). Use
       `fn::find_sibling_ggufs()` for directory scanning.
     - Planner and capability flags: `single_slot_only`, `supports_lora`,
       `supports_vision`, `supports_lookup`, `supports_host_embd`,
       `supports_rope_cli`, `supports_prompt_chunk`, `uses_draft_subset`,
       `vram_skip_experts`, and optional `autoconfig_hook`.
     - `create` factory returning `std::make_unique<engine>()`.
   - For backend- or SM-gated engines, provide a small `<arch>_stub.cpp`
     defining the same `fn::<arch>::register_engine()` with `create = nullptr`
     and `unsupported_reason` set, so `CHINOOK_PLAN` still recognizes the model
     and load fails with a clear refusal message without `#ifdef` guards in
     `fnfl_glue.cpp`.
   - Call `fn::<arch>::register_engine()` inside `fn::register_builtin_engines()`
     in `fn/glue/builtin_engines.cpp`. Explicit registration guarantees the
     engine's descriptor object file is never dead-stripped from its static
     archive (`.a`).

5. **CMake wiring (`fn/CMakeLists.txt`):**
   - Add `add_library(fnfl-<arch> STATIC ...)`, call `fnfl_target_flags()`,
     link `fnfl-engine-iface` (directly or via `fnfl-runtime`) and required
     shared libs, and add `add_dependencies(fnfl-<arch> fnfl-check-includes)`.
   - Link `fnfl-<arch>` (or its stub library on unsupported backends) into
     `fnfl-glue`.

6. **Verification:**
   - Run `python3 fn/tools/check-includes.py .` to enforce the hub-header and
     no-borrowed-kernel rules (only `fn/fnfl.h` is included outside `fn/`; no
     `ggml-cuda` headers or symbols inside `fn/`).
   - Build and run CPU unit tests (`fnfl-engine-iface-test`,
     `fnfl-host-decode-test`, `fnfl-splice-test`).
   - Check dry-run planning with `CHINOOK_EXPLAIN=1 llama-server -m <model.gguf>`.
   - Verify greedy parity against a reference build and run
     `python3 fn/tools/check-server-budgets.py --port <port> --ctx 1024 --full-vocab`
     against `llama-server -np 1 -c 1024 --fnfl-check-state`.
