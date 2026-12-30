# FNFL: our engine (fnfl/STANDARDS.md). The server reaches it through fn/fnfl.h only; borrowed llama.cpp and ggml CPU
# code is reached through fn/borrowed/ only, no fn/ target links ggml-cuda, and fn/tools/check-includes.py fails the
# build otherwise.

option(FNFL_HIP "FNFL: build for AMD ROCm HIP instead of NVIDIA CUDA" OFF)
option(CHINOOK_NEMOCHONK "Chinook: build the NemoChonk engine for Mistral 5 Nano (CUDA sm_70 or ROCm HIP Wave32)" ON)
option(FNFL_PASCAL "FNFL: Pascal (sm_61) 30-SM / 48 KiB shared-memory mode (auto-ON when CMAKE_CUDA_ARCHITECTURES includes 60 or 61)" OFF)
option(FNFL_TURING "FNFL: Turing (sm_75) 64 KiB shared-memory mode (auto-ON when CMAKE_CUDA_ARCHITECTURES includes 75)" OFF)
set(FNFL_MODEL "qwen4" CACHE STRING "FNFL target model: qwen4 (default), flash_next (512-expert IQ3_XXS), flash_next_coder (256-expert IQ1_M)")
if (FNFL_MODEL STREQUAL "qwen4")
    # Test-time routed top-k (e.g. 16 on the k=8 checkpoint); pair a value above 8 with --fnfl-route-norm-k 8
    # ("Watch Your Norms" Eq. 4). Compile time: the router epilogue, expert kernels and X-ROUTE are sized by it.
    set(FNFL_QWEN4_TOPK "8" CACHE STRING "FNFL qwen4: routed experts a token (checkpoint: 8)")
    if (NOT FNFL_QWEN4_TOPK MATCHES "^([1-9]|1[0-6])$")
        message(FATAL_ERROR "FNFL_QWEN4_TOPK must be 1..16 (down's 5-row dn_smem fits Volta's 96 KiB up to 16), got: ${FNFL_QWEN4_TOPK}")
    endif()
    if (FNFL_QWEN4_TOPK GREATER 8 AND (FNFL_HIP OR FNFL_PASCAL OR FNFL_TURING OR NOT CMAKE_CUDA_ARCHITECTURES MATCHES "^70(-real|-virtual)?$"))
        message(FATAL_ERROR "FNFL_QWEN4_TOPK above 8 is experimental and Volta-only (CMAKE_CUDA_ARCHITECTURES=70: "
                            "96 KiB shared memory a block for down's 5-row routing capacity)")
    endif()
    set(FNFL_MODEL_DEFS FNFL_MODEL_QWEN4=1 FNFL_QWEN4_TOPK=${FNFL_QWEN4_TOPK})
    message(STATUS "FNFL qwen4 routed top-k: ${FNFL_QWEN4_TOPK}")
    set(FNFL_PLACEMENT_SRC model/placement.cpp)
elseif (FNFL_MODEL STREQUAL "flash_next")
    set(FNFL_MODEL_DEFS FNFL_MODEL_FLASH_NEXT=1 FNFL_MODEL_FN=1)
    set(FNFL_PLACEMENT_SRC model/placement_flash_next.cpp)
elseif (FNFL_MODEL STREQUAL "flash_next_coder")
    set(FNFL_MODEL_DEFS FNFL_MODEL_FLASH_NEXT_CODER=1 FNFL_MODEL_FN=1)
    set(FNFL_PLACEMENT_SRC model/placement_flash_next_coder.cpp)
else()
    message(FATAL_ERROR "FNFL_MODEL must be qwen4, flash_next, or flash_next_coder, got: ${FNFL_MODEL}")
endif()
message(STATUS "FNFL model: ${FNFL_MODEL} (${FNFL_PLACEMENT_SRC})")

add_library(fnfl-gpu-rt INTERFACE)
add_library(fnfl-gpu-blas INTERFACE)
add_library(fnfl-gpu-nvtx INTERFACE)
add_library(fnfl-gpu-devrt INTERFACE)

if (FNFL_HIP)
    enable_language(HIP)
    find_package(hip REQUIRED)
    find_package(hipblas REQUIRED)
    set(FNFL_ROCM_PATH "$ENV{ROCM_PATH}")
    if (NOT FNFL_ROCM_PATH)
        set(FNFL_ROCM_PATH "/opt/rocm")
    endif()
    target_include_directories(fnfl-gpu-rt INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/hip_shim)
    target_compile_definitions(fnfl-gpu-rt INTERFACE FNFL_HIP=1 FNFL_SMEM_64K=1 __HIP_PLATFORM_AMD__=1)
    target_link_directories(fnfl-gpu-rt INTERFACE ${FNFL_ROCM_PATH}/lib)
    target_link_libraries(fnfl-gpu-rt INTERFACE hip::host)
    target_link_libraries(fnfl-gpu-blas INTERFACE roc::hipblas)
    set(FNFL_GPU_STRICT_FLAGS "$<$<COMPILE_LANGUAGE:HIP>:-gline-tables-only>")
    # Mirror nvcc --use_fast_math (FMA + reciprocal + no-errno) without Clang's -ffinite-math-only / -fassociative-math
    set(FNFL_GPU_FAST_FLAGS   "$<$<COMPILE_LANGUAGE:HIP>:-gline-tables-only;-ffp-contract=fast;-freciprocal-math;-fno-math-errno>")
else()
    enable_language(CUDA)
    find_package(CUDAToolkit REQUIRED)
    target_link_libraries(fnfl-gpu-rt INTERFACE CUDA::cudart)
    target_link_libraries(fnfl-gpu-blas INTERFACE CUDA::cublas)
    target_link_libraries(fnfl-gpu-nvtx INTERFACE CUDA::nvtx3)
    find_library(FNFL_CUDADEVRT cudadevrt HINTS ${CUDAToolkit_LIBRARY_DIR} REQUIRED)
    target_link_libraries(fnfl-gpu-devrt INTERFACE ${FNFL_CUDADEVRT})
    set(FNFL_GPU_STRICT_FLAGS "$<$<COMPILE_LANGUAGE:CUDA>:-lineinfo;--ftz=false;--prec-div=true;--prec-sqrt=true;--fmad=true>")
    set(FNFL_GPU_FAST_FLAGS   "$<$<COMPILE_LANGUAGE:CUDA>:-lineinfo;--use_fast_math>")
    set(_fnfl_has_pascal OFF)
    set(_fnfl_has_non_pascal OFF)
    set(_fnfl_has_turing OFF)
    set(_fnfl_has_non_turing_70plus OFF)
    foreach(_arch IN LISTS CMAKE_CUDA_ARCHITECTURES)
        if (_arch MATCHES "^(60|61)(-real|-virtual)?$")
            set(_fnfl_has_pascal ON)
        elseif (_arch MATCHES "^75(-real|-virtual)?$")
            set(_fnfl_has_turing ON)
            set(_fnfl_has_non_pascal ON)
        elseif (_arch)
            set(_fnfl_has_non_pascal ON)
            set(_fnfl_has_non_turing_70plus ON)
        endif()
    endforeach()
    if (FNFL_PASCAL OR (_fnfl_has_pascal AND NOT _fnfl_has_non_pascal))
        set(FNFL_PASCAL_ACTIVE ON)
        set(FNFL_TURING_ACTIVE OFF)
        target_compile_definitions(fnfl-gpu-rt INTERFACE FNFL_PASCAL=1)
        message(STATUS "FNFL Pascal (sm_61) 30-SM / 48 KiB mode: ON")
    else()
        set(FNFL_PASCAL_ACTIVE OFF)
        if (_fnfl_has_pascal AND _fnfl_has_non_pascal)
            message(WARNING "FNFL: CMAKE_CUDA_ARCHITECTURES (${CMAKE_CUDA_ARCHITECTURES}) mixes Pascal (60/61) with sm_70+; FNFL_PASCAL stays OFF so sm_70+ keeps full 72-SM/tensor-core speed. Build Pascal separately with -DCMAKE_CUDA_ARCHITECTURES=61 or pass -DFNFL_PASCAL=ON.")
        endif()
        if (FNFL_TURING OR (_fnfl_has_turing AND NOT _fnfl_has_non_turing_70plus))
            set(FNFL_TURING_ACTIVE ON)
            target_compile_definitions(fnfl-gpu-rt INTERFACE FNFL_TURING=1 FNFL_SMEM_64K=1)
            message(STATUS "FNFL Turing (sm_75) 64 KiB shared-memory mode: ON")
        else()
            set(FNFL_TURING_ACTIVE OFF)
            if (_fnfl_has_turing AND _fnfl_has_non_turing_70plus)
                message(WARNING "FNFL: CMAKE_CUDA_ARCHITECTURES (${CMAKE_CUDA_ARCHITECTURES}) mixes Turing (75) with Volta/Ampere/Ada (70/80/86/89+); FNFL_TURING stays OFF so 96+ KiB GPUs keep full shared-memory tiles. Build Turing separately with -DCMAKE_CUDA_ARCHITECTURES=75 or pass -DFNFL_TURING=ON.")
            endif()
        endif()
    endif()
endif()

set(FNFL_WARNINGS -Wall -Wextra)

function(fnfl_target_flags target)
    target_compile_features(${target} PRIVATE cxx_std_17)
    target_include_directories(${target} PUBLIC ${PROJECT_SOURCE_DIR})
    target_compile_definitions(${target} PUBLIC ${FNFL_MODEL_DEFS})
    if (FNFL_HIP)
        get_target_property(_srcs ${target} SOURCES)
        if (_srcs)
            foreach(_f ${_srcs})
                if (_f MATCHES "\\.cu$")
                    set_source_files_properties(${_f} PROPERTIES LANGUAGE HIP)
                endif()
            endforeach()
        endif()
        target_include_directories(${target} PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/hip_shim)
        target_compile_definitions(${target} PUBLIC FNFL_HIP=1 FNFL_SMEM_64K=1 __HIP_PLATFORM_AMD__=1)
        target_compile_options(${target} PRIVATE
            "$<$<COMPILE_LANGUAGE:CXX>:${FNFL_WARNINGS};-isystem;${FNFL_ROCM_PATH}/include>"
            "$<$<COMPILE_LANGUAGE:HIP>:${FNFL_WARNINGS};-Wno-unused-function;--rocm-path=${FNFL_ROCM_PATH};-isystem;${FNFL_ROCM_PATH}/include>")
        if (FNFL_WERROR)
            target_compile_options(${target} PRIVATE
                "$<$<COMPILE_LANGUAGE:CXX>:-Werror>"
                "$<$<COMPILE_LANGUAGE:HIP>:-Werror>")
        endif()
    else()
        if (FNFL_PASCAL_ACTIVE)
            target_compile_definitions(${target} PUBLIC FNFL_PASCAL=1)
        endif()
        if (FNFL_TURING_ACTIVE)
            target_compile_definitions(${target} PUBLIC FNFL_TURING=1 FNFL_SMEM_64K=1)
        endif()
        target_compile_options(${target} PRIVATE
            "$<$<COMPILE_LANGUAGE:CXX>:${FNFL_WARNINGS}>"
            "$<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-Wall,-Wextra>")
        if (FNFL_WERROR)
            target_compile_options(${target} PRIVATE
                "$<$<COMPILE_LANGUAGE:CXX>:-Werror>"
                "$<$<COMPILE_LANGUAGE:CUDA>:-Werror=all-warnings;-Xcompiler=-Werror>")
        endif()
    endif()
    set_target_properties(${target} PROPERTIES POSITION_INDEPENDENT_CODE ON)
endfunction()

# the hub-header and no-borrowed-kernel rules, checked on every build of the targets below
find_package(Python3 REQUIRED COMPONENTS Interpreter)
add_custom_target(fnfl-check-includes
    COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tools/check-includes.py ${PROJECT_SOURCE_DIR}
    COMMENT "FNFL: checking the hub-header and no-borrowed-kernel rules"
    VERBATIM)

# the draft block's own kernels (DR1 Stage C: X-DRAFT-IN, DA-TC and eh_proj's B_c adapter over fn::dense). Math
# flags are declared: no fast math; sqrtf, the divisions, expf, sincosf and the F16 conversions are the precise forms
# (the contract's arithmetic), and the quantized outputs are fn::act's rule (act_warp.cuh), bitwise to act_ref
add_library(fnfl-kernels-draft STATIC
    kernels/act/act_warp.cuh
    kernels/draft/datc.cu
    kernels/draft/draft.h
    kernels/draft/draft_eh.cpp
    kernels/draft/draft_in.cu
    kernels/draft/draft_lanes.cu
    kernels/draft/draft_prompt.cu
    kernels/draft/draft_prompt.h)
fnfl_target_flags(fnfl-kernels-draft)
target_compile_options(fnfl-kernels-draft PRIVATE
    ${FNFL_GPU_STRICT_FLAGS})
target_link_libraries(fnfl-kernels-draft PUBLIC fnfl-kernels-dense fnfl-xchg fnfl-gpu-rt)
add_dependencies(fnfl-kernels-draft fnfl-check-includes)

# the model: the S2 placement (generated by tools/gen_placement.py), the state sizes and the loaded model's owners (R1)
add_library(fnfl-model STATIC
    model/draft.cpp
    model/draft.h
    model/graph_rec.cpp
    model/graph_rec.h
    model/kv_pool.cpp
    model/kv_pool.h
    model/kv_tier.cpp
    model/kv_tier.h
    model/ladder.cpp
    model/ladder.h
    model/ladder_table.inc
    model/layer.cpp
    model/layer.h
    model/model.cpp
    model/model.h
    model/pass.cpp
    model/pass.h
    ${FNFL_PLACEMENT_SRC}
    model/placement.h
    model/prompt.cpp
    model/prompt.h
    model/shapes.h
    model/state.cpp
    model/state.h)
fnfl_target_flags(fnfl-model)
target_link_libraries(fnfl-model PUBLIC fnfl-kernels-act fnfl-kernels-dense fnfl-kernels-gdn fnfl-kernels-hc
    fnfl-kernels-qsa fnfl-kernels-qsa-attn fnfl-kernels-experts fnfl-kernels-experts-ladder fnfl-kernels-embed
    fnfl-kernels-ple fnfl-kernels-head fnfl-kernels-samp fnfl-kernels-round fnfl-kernels-draft fnfl-grids fnfl-xchg
    fnfl-gpu-rt)
# APF2: the prompt unit graphs' capture-once replay (model/graph_rec.h): the runtime's stream operations wrapped in
# every link of fnfl-model, and graph_rec.o pulled from the archive before the kernel libraries name the wraps
if (FNFL_HIP)
    target_link_options(fnfl-model INTERFACE
        "LINKER:--wrap=hipLaunchKernel,--wrap=hipLaunchCooperativeKernel,--wrap=hipMemcpyAsync"
        "LINKER:--wrap=hipMemcpyPeerAsync,--wrap=hipMemcpy2DAsync,--wrap=hipMemsetAsync,--wrap=hipMemset2DAsync"
        "LINKER:--wrap=hipEventRecord,--wrap=hipStreamWaitEvent,--undefined=__wrap_hipLaunchKernel")
else()
    target_link_options(fnfl-model INTERFACE
        "LINKER:--wrap=cudaLaunchKernel,--wrap=cudaLaunchCooperativeKernel,--wrap=cudaMemcpyAsync"
        "LINKER:--wrap=cudaMemcpyPeerAsync,--wrap=cudaMemcpy2DAsync,--wrap=cudaMemsetAsync,--wrap=cudaMemset2DAsync"
        "LINKER:--wrap=cudaEventRecord,--wrap=cudaStreamWaitEvent,--undefined=__wrap_cudaLaunchKernel")
endif()
add_dependencies(fnfl-model fnfl-check-includes)

# DFlash2: native CUDA parallel block speculative drafter (RadixArk/Qwen4-35B-A3B-Dflash2)
add_library(fnfl-dflash2 STATIC
    dflash2/dflash2.cu
    dflash2/dflash2.h)
fnfl_target_flags(fnfl-dflash2)
target_compile_options(fnfl-dflash2 PRIVATE
    ${FNFL_GPU_STRICT_FLAGS})
target_link_libraries(fnfl-dflash2 PUBLIC fnfl-borrowed fnfl-grids fnfl-gpu-rt fnfl-gpu-blas)
add_dependencies(fnfl-dflash2 fnfl-check-includes)

# Standalone engine virtual interface and static descriptor registry (pure C++17 host code, zero GPU/ggml deps)
add_library(fnfl-engine-iface STATIC
    runtime/engine_iface.cpp
    runtime/engine_iface.h)
fnfl_target_flags(fnfl-engine-iface)
add_dependencies(fnfl-engine-iface fnfl-check-includes)

# the runtime: request flow per slot; it holds the loaded model (R1)
add_library(fnfl-runtime STATIC
    runtime/expert_policy.cpp
    runtime/expert_policy.h
    runtime/image_rows.cpp
    runtime/image_rows.h
    runtime/joint.cpp
    runtime/joint.h
    runtime/nvtx.h
    runtime/layer_run.cpp
    runtime/layer_run.h
    runtime/page_cache.cpp
    runtime/page_cache.h
    runtime/penalty_host.h
    runtime/ple_host.cpp
    runtime/ple_host.h
    runtime/prefill.cpp
    runtime/prefill.h
    runtime/runtime.cpp
    runtime/runtime.h
    runtime/symbolic_draft.cpp
    runtime/symbolic_draft.h
    runtime/target.cpp
    runtime/target.h
    runtime/think_budget.cpp
    runtime/think_budget.h
    runtime/versions.cpp
    runtime/versions.h
    runtime/vision_cache.h
    runtime/vision_service.cpp
    runtime/vision_service.h
    runtime/stage.cpp
    runtime/stage.h
    runtime/stage_msg.h
    runtime/stage_wire.cpp
    runtime/stage_wire.h
    runtime/pace.cpp
    runtime/pace.h
    runtime/pace_test.cpp
    runtime/pipe.cpp
    runtime/pipe.h
    runtime/cartridge_store.cpp
    runtime/cartridge_store.h
    runtime/state_blob.cpp
    runtime/state_blob.h)
fnfl_target_flags(fnfl-runtime)
target_link_libraries(fnfl-runtime PUBLIC fnfl-engine-iface fnfl-model fnfl-dflash2 fnfl-vision fnfl-borrowed fnfl-quant fnfl-kernels-embed fnfl-link
    fnfl-gpu-nvtx)  # TTTS7: the host phases' ranges (header-only NVTX 3)

# borrowed llama.cpp and ggml CPU code, behind plain interfaces: the GGUF reader only. No GPU code
add_library(fnfl-borrowed STATIC
    borrowed/gguf_meta.cpp
    borrowed/gguf_meta.h
    borrowed/gguf_tensors.cpp
    borrowed/gguf_tensors.h
    borrowed/lora_merge.cpp
    borrowed/lora_merge.h)
fnfl_target_flags(fnfl-borrowed)
target_link_libraries(fnfl-borrowed PRIVATE llama ggml-base)
# borrowed headers are third-party code here: their own warnings are not fn/'s
target_include_directories(fnfl-borrowed SYSTEM PRIVATE ${PROJECT_SOURCE_DIR}/ggml/src ${PROJECT_SOURCE_DIR}/ggml/include
    ${PROJECT_SOURCE_DIR}/include)

# the card-to-card protocol (HC2: X-HC and X-HMIX). Math flags are declared: no fast math (it moves bits only)
add_library(fnfl-xchg STATIC
    xchg/layer_xchg.cu
    xchg/prompt_xchg.cu
    xchg/prompt_xchg.h
    xchg/xchg.cu
    xchg/xchg.cuh
    xchg/xchg.h)
fnfl_target_flags(fnfl-xchg)
target_compile_options(fnfl-xchg PRIVATE
    ${FNFL_GPU_STRICT_FLAGS})
add_dependencies(fnfl-xchg fnfl-check-includes)

# TTTS1: the box-to-box link of the split, over UCX's UCP (the operator's "reuse commms libraries"; Ubuntu's libucx-dev,
# the dispatch's Setup). Host code only, no model constants
find_package(PkgConfig REQUIRED)
find_package(Threads REQUIRED)
pkg_check_modules(UCX REQUIRED IMPORTED_TARGET ucx)
add_library(fnfl-link STATIC
    xchg/life.cpp
    xchg/life.h
    xchg/link.cpp
    xchg/link.h
    xchg/link_fault.h
    xchg/slow.cpp
    xchg/slow.h)
fnfl_target_flags(fnfl-link)
target_link_libraries(fnfl-link PUBLIC PkgConfig::UCX Threads::Threads)
add_dependencies(fnfl-link fnfl-check-includes)

# CPU-only regression test for fn::standalone_engine defaults and fn::engine_descriptor registry
add_executable(fnfl-engine-iface-test EXCLUDE_FROM_ALL
    runtime/engine_iface_test.cpp)
target_compile_features(fnfl-engine-iface-test PRIVATE cxx_std_17)
target_include_directories(fnfl-engine-iface-test PRIVATE "${CMAKE_SOURCE_DIR}")
target_compile_options(fnfl-engine-iface-test PRIVATE ${FNFL_WARNINGS})
target_link_libraries(fnfl-engine-iface-test PRIVATE fnfl-engine-iface Threads::Threads)
add_dependencies(fnfl-engine-iface-test fnfl-check-includes)

# CPU regression tests for standalone sampling, penalty history and lookup drafting.
add_executable(fnfl-host-decode-test EXCLUDE_FROM_ALL runtime/host_decode_test.cpp)
target_compile_features(fnfl-host-decode-test PRIVATE cxx_std_17)
target_include_directories(fnfl-host-decode-test PRIVATE "${CMAKE_SOURCE_DIR}")

# CPU regression tests for W<=7 symbolic refactor drafter (fn/runtime/symbolic_draft.{h,cpp}).
add_executable(fnfl-symbolic-draft-test EXCLUDE_FROM_ALL
    runtime/symbolic_draft_test.cpp
    runtime/symbolic_draft.cpp
    runtime/symbolic_draft.h)
target_compile_features(fnfl-symbolic-draft-test PRIVATE cxx_std_17)
target_include_directories(fnfl-symbolic-draft-test PRIVATE "${CMAKE_SOURCE_DIR}")
target_compile_options(fnfl-symbolic-draft-test PRIVATE ${FNFL_WARNINGS})
add_dependencies(fnfl-symbolic-draft-test fnfl-check-includes)

# Host-RAM LRU embedding cache unit test for --fnfl-vision-host (CPU-only, no CUDA/HIP)
add_executable(fnfl-vision-cache-test EXCLUDE_FROM_ALL
    runtime/vision_cache_test.cpp
    runtime/vision_cache.h)
target_compile_features(fnfl-vision-cache-test PRIVATE cxx_std_17)
target_include_directories(fnfl-vision-cache-test PRIVATE "${CMAKE_SOURCE_DIR}")
target_compile_options(fnfl-vision-cache-test PRIVATE ${FNFL_WARNINGS})
add_dependencies(fnfl-vision-cache-test fnfl-check-includes)

# TTTSBS: the host safety build (no CUDA, no card), outside the default build: the split's buffer lifetimes on the
# failure paths (safety-test), the link-test's host-buffer mode and pipe-test, with the lifetime ledger and the link's
# test hooks compiled in (FNFL_LIFETIME, FNFL_TEST_HOOKS; never in serving). FNFL_SANITIZE on its own build directory:
# address (ASan + UBSan, use-after-scope and use-after-return instrumented) or thread (TSan)
set(FNFL_SANITIZE "" CACHE STRING "fnfl-safety's sanitizer: address, thread or empty")
# J12: adaptive-depth controller CPU-only unit test (pure integer logic, fn/runtime/adaptive_depth.h)
add_executable(fnfl-adaptive-test EXCLUDE_FROM_ALL
    runtime/adaptive_depth_test.cpp
    runtime/adaptive_depth.h
)
target_include_directories(fnfl-adaptive-test PRIVATE "${CMAKE_SOURCE_DIR}")
target_compile_definitions(fnfl-adaptive-test PRIVATE ${FNFL_MODEL_DEFS})

# Load-time GGUF LoRA parser and merger CPU-only unit test (fn/borrowed/lora_merge.{h,cpp})
add_executable(fnfl-lora-test EXCLUDE_FROM_ALL
    borrowed/lora_merge_test.cpp
)
fnfl_target_flags(fnfl-lora-test)
target_link_libraries(fnfl-lora-test PRIVATE fnfl-borrowed ggml-base)
target_include_directories(fnfl-lora-test SYSTEM PRIVATE ${PROJECT_SOURCE_DIR}/ggml/include)
add_dependencies(fnfl-lora-test fnfl-check-includes)

# Native in-place BF16 PLE decode/gather/prefetch and --fnfl-ple-gguf validation CPU-only unit test
add_executable(fnfl-ple-host-test EXCLUDE_FROM_ALL
    runtime/ple_host_test.cpp
    runtime/ple_host.cpp
    runtime/ple_host.h
)
fnfl_target_flags(fnfl-ple-host-test)
target_link_libraries(fnfl-ple-host-test PRIVATE fnfl-quant fnfl-borrowed fnfl-kernels-embed fnfl-gpu-rt Threads::Threads)
add_dependencies(fnfl-ple-host-test fnfl-check-includes)

add_executable(fnfl-safety EXCLUDE_FROM_ALL
    tools/fnfl_safety.cpp
    xchg/life.cpp
    xchg/link.cpp
    xchg/link_test.cpp
    xchg/slow.cpp
    runtime/pace.cpp
    runtime/pace_test.cpp
    runtime/pipe.cpp
    runtime/safety_test.cpp
    runtime/safety_test.h
    runtime/cartridge_store.cpp
    runtime/cartridge_store.h
    runtime/stage_wire.cpp
    runtime/state_blob.cpp
    runtime/state_blob.h)
fnfl_target_flags(fnfl-safety)
target_compile_definitions(fnfl-safety PRIVATE FNFL_LIFETIME=1 FNFL_TEST_HOOKS=1 FNFL_LINK_TEST_HOST_ONLY=1)
target_link_libraries(fnfl-safety PRIVATE PkgConfig::UCX Threads::Threads)
add_dependencies(fnfl-safety fnfl-check-includes)
if (FNFL_SANITIZE STREQUAL "address")
    set(FNFL_SAN_FLAGS -fsanitize=address,undefined -fno-sanitize-recover=undefined -fsanitize-address-use-after-scope
        -fno-omit-frame-pointer -g)
elseif (FNFL_SANITIZE STREQUAL "thread")
    set(FNFL_SAN_FLAGS -fsanitize=thread -fno-omit-frame-pointer -g)
elseif (NOT FNFL_SANITIZE STREQUAL "")
    message(FATAL_ERROR "FNFL_SANITIZE is address, thread or empty, not ${FNFL_SANITIZE}")
endif()
if (FNFL_SAN_FLAGS)
    target_compile_options(fnfl-safety PRIVATE ${FNFL_SAN_FLAGS})
    target_link_options(fnfl-safety PRIVATE ${FNFL_SAN_FLAGS})
endif()

# FNFL's decode activation format and its quantize kernel (C2). Math flags are declared: no fast math; the divisions
# are __fdiv_rn and the output is bitwise against the CPU reference (fn/quant/act_ref)
add_library(fnfl-kernels-act STATIC
    kernels/act/act.cu
    kernels/act/act.h
    kernels/act/act_device.cuh)
fnfl_target_flags(fnfl-kernels-act)
target_compile_options(fnfl-kernels-act PRIVATE
    ${FNFL_GPU_STRICT_FLAGS})
add_dependencies(fnfl-kernels-act fnfl-check-includes)

# the GDN layer's math between its products (GD1: gdn_core). Math flags are declared: no fast math; expf, logf, sqrtf
# and the divisions are the precise forms, and the epilogue's quantize is fn::act's rule (act_device.cuh), bitwise to
# act_ref
add_library(fnfl-kernels-gdn STATIC
    kernels/act/act_device.cuh
    kernels/gdn/gdn.cu
    kernels/gdn/gdn.h
    kernels/gdn/gdn_prompt.cu
    kernels/gdn/gdn_prompt.h)
fnfl_target_flags(fnfl-kernels-gdn)
target_compile_options(fnfl-kernels-gdn PRIVATE
    ${FNFL_GPU_STRICT_FLAGS})
add_dependencies(fnfl-kernels-gdn fnfl-check-includes)

# the IQ grid tables and IQ4_NL values (C1's FNFL constants): the experts' kernels and fn/quant's decoders share them
add_library(fnfl-grids STATIC
    kernels/experts/grids.cpp
    kernels/experts/grids.h)
fnfl_target_flags(fnfl-grids)
add_dependencies(fnfl-grids fnfl-check-includes)

# FNFL's CPU references of its own formats (C2: the decode activation format) and of the deployed weight formats (C1b:
# decoders and seeded synthetic blocks). No GPU code
add_library(fnfl-quant STATIC
    quant/act_ref.cpp
    quant/act_ref.h
    quant/decode.cpp
    quant/decode.h
    quant/formats.cpp
    quant/formats.h
    quant/kv_q8_ref.cpp
    quant/kv_q8_ref.h
    quant/synth.cpp
    quant/synth.h)
fnfl_target_flags(fnfl-quant)
target_link_libraries(fnfl-quant PUBLIC fnfl-grids)
add_dependencies(fnfl-quant fnfl-check-includes)

# the HC kernels (HC1; HC2's two-card sublayer through fn/xchg/). Math flags are declared: no fast math
add_library(fnfl-kernels-hc STATIC
    kernels/hc/hc.cu
    kernels/hc/hc.h
    kernels/hc/hc_prompt.cu
    kernels/hc/hc_prompt.h)
fnfl_target_flags(fnfl-kernels-hc)
target_compile_options(fnfl-kernels-hc PRIVATE
    ${FNFL_GPU_STRICT_FLAGS})
target_link_libraries(fnfl-kernels-hc PUBLIC fnfl-gpu-rt fnfl-gpu-blas)
add_dependencies(fnfl-kernels-hc fnfl-check-includes)

# the QSA indexer summaries, scoring and selection (QA1). Math flags are declared: -use_fast_math, because the summaries
# repeat ggml-cuda's pooling (built with it) bit for bit; the scores and selection use only FFMA, FADD and integer ops
add_library(fnfl-kernels-qsa STATIC
    kernels/qsa/qsa.cu
    kernels/qsa/qsa.h
    kernels/qsa/qsa_prompt.h)
fnfl_target_flags(fnfl-kernels-qsa)
target_compile_options(fnfl-kernels-qsa PRIVATE ${FNFL_GPU_FAST_FLAGS})
add_dependencies(fnfl-kernels-qsa fnfl-check-includes)

# QSA attention at decode rows (QA2: attend). Math flags are declared: no fast math; sqrtf, the divisions, expf, sinf
# and cosf are the precise forms (the contract's F32 arithmetic), and the finish's quantize is fn::act's rule
# (act_warp.cuh), bitwise to act_ref
add_library(fnfl-kernels-qsa-attn STATIC
    kernels/act/act_warp.cuh
    kernels/qsa/attend.cu
    kernels/qsa/attend.h
    kernels/qsa/kv_q8.cuh
    kernels/qsa/kv_tier.cu
    kernels/qsa/kv_tier.h
    kernels/qsa/qsa_prompt_attn.cu)
fnfl_target_flags(fnfl-kernels-qsa-attn)
target_compile_options(fnfl-kernels-qsa-attn PRIVATE
    ${FNFL_GPU_STRICT_FLAGS})
target_link_libraries(fnfl-kernels-qsa-attn PUBLIC fnfl-kernels-qsa fnfl-gpu-rt)
add_dependencies(fnfl-kernels-qsa-attn fnfl-check-includes)

# the routed-expert kernels (EX1; their machine-rate calibration is fnfl-bench's, TFC). Math flags are declared: no
# fast math; the GLU's expf and the GLU epilogue's quantize division are the precise forms (fn::act's rule, bitwise
# to act_ref)
add_library(fnfl-kernels-experts STATIC
    kernels/dense/dense_dec.cuh
    kernels/experts/experts.cu
    kernels/experts/experts.h
    kernels/experts/experts_cache.cu
    kernels/experts/experts_cache.h
    kernels/experts/experts_dev.cuh
    kernels/experts/experts_gu.cuh
    kernels/experts/experts_gu_u_body.inc
    kernels/experts/experts_gu_iq2.cu
    kernels/experts/experts_gu_iq3.cu
    kernels/experts/experts_gu_lanes.cu
    kernels/experts/experts_gu_q8_0.cu
    kernels/experts/experts_gu_q2_0.cu
    kernels/experts/experts_gu_q4_k.cu
    kernels/experts/experts_gu_q5_k.cu
    kernels/experts/experts_gu_q6_k.cu
    kernels/experts/experts_gu_iq4_xs.cu
    kernels/experts/experts_gu_nvfp4.cu
    kernels/experts/experts_gu_body_q4_k.cu
    kernels/experts/experts_gu_body_q5_k.cu
    kernels/experts/experts_inst.h
    kernels/experts/experts_meta.cuh
    kernels/experts/experts_prompt.cu
    kernels/experts/experts_prompt.h
    kernels/experts/experts_prompt_dev.cuh
    kernels/experts/experts_prompt_inst.h
    kernels/experts/experts_prompt_gu.cuh
    kernels/experts/experts_prompt_dn.cuh
    kernels/experts/experts_prompt_gu_iq2_xxs.cu
    kernels/experts/experts_prompt_gu_iq2_xs.cu
    kernels/experts/experts_prompt_gu_iq2_s.cu
    kernels/experts/experts_prompt_gu_iq3_xxs.cu
    kernels/experts/experts_prompt_gu_iq3_s.cu
    kernels/experts/experts_prompt_gu_q4_k.cu
    kernels/experts/experts_prompt_gu_q5_k.cu
    kernels/experts/experts_prompt_gu_q6_k.cu
    kernels/experts/experts_prompt_gu_q8_0.cu
    kernels/experts/experts_prompt_gu_iq4_xs.cu
    kernels/experts/experts_prompt_gu_nvfp4.cu
    kernels/experts/experts_prompt_dn_q2_0.cu
    kernels/experts/experts_prompt_dn_iq4_nl.cu
    kernels/experts/experts_prompt_dn_q5_1.cu
    kernels/experts/experts_prompt_dn_q4_k.cu
    kernels/experts/experts_prompt_dn_q5_k.cu
    kernels/experts/experts_prompt_dn_q6_k.cu
    kernels/experts/experts_prompt_dn_q8_0.cu
    kernels/experts/experts_prompt_dn_iq3_s.cu
    kernels/experts/experts_prompt_dn_iq4_xs.cu
    kernels/experts/experts_prompt_dn_nvfp4.cu
    kernels/experts/experts_share.cu
    kernels/experts/experts_share.h
    kernels/experts/experts_cpu.cpp
    kernels/experts/experts_cpu.h
    kernels/experts/cpu_kernels.h
    kernels/experts/cpu_iq_avx2.cpp
    kernels/experts/cpu_kq_avx2.cpp
    kernels/experts/cpu_q2_avx2.cpp)
fnfl_target_flags(fnfl-kernels-experts)
target_link_libraries(fnfl-kernels-experts PUBLIC fnfl-grids fnfl-quant)
# ME2: the CPU miss path, Strata-V100 3d4ce4e0's AVX2 expert kernels and pool (experts_cpu.h, cpu_kernels.h), with
# Strata's GCC flags for them (its CMakeLists.txt: -mavx2 -mfma -mf16c)
set_source_files_properties(kernels/experts/experts_cpu.cpp kernels/experts/cpu_iq_avx2.cpp
    kernels/experts/cpu_kq_avx2.cpp kernels/experts/cpu_q2_avx2.cpp PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma;-mf16c")
target_compile_options(fnfl-kernels-experts PRIVATE
    ${FNFL_GPU_STRICT_FLAGS})
add_dependencies(fnfl-kernels-experts fnfl-check-includes)

# APF2: the ladder's grouped experts (experts_ladder.h). Relocatable device code for the launcher's device launch
# (cudaStreamTailLaunch), device-linked inside this library, so no other target's code or link changes
add_library(fnfl-kernels-experts-ladder STATIC
    kernels/experts/experts_ladder.cu
    kernels/experts/experts_ladder.h)
fnfl_target_flags(fnfl-kernels-experts-ladder)
# the device runtime the device-linked code names (every final link: the drive's and the server's shared library)
target_link_libraries(fnfl-kernels-experts-ladder PUBLIC fnfl-kernels-experts fnfl-gpu-devrt)
if (NOT FNFL_HIP)
    set_target_properties(fnfl-kernels-experts-ladder PROPERTIES CUDA_SEPARABLE_COMPILATION ON
        CUDA_RESOLVE_DEVICE_SYMBOLS ON)
endif()
target_compile_options(fnfl-kernels-experts-ladder PRIVATE
    ${FNFL_GPU_STRICT_FLAGS})
add_dependencies(fnfl-kernels-experts-ladder fnfl-check-includes)

# the dense quantized products (DP1, DP2). Math flags are declared: no fast math; the GLU's and the router's expf,
# the GLU epilogue's quantize divisions and the GDN convolution epilogue's expf and division (LP1, gdn_conv.cuh) are
# the precise forms (fn::act's rule, bitwise to act_ref)
add_library(fnfl-kernels-dense STATIC
    kernels/act/act_warp.cuh
    kernels/gdn/gdn_conv.cuh
    kernels/dense/dense.cu
    kernels/dense/dense.h
    kernels/dense/dense_inst.h
    kernels/dense/dense_dev.cuh
    kernels/dense/dense_prod_lo.cu
    kernels/dense/dense_prod_hi.cu
    kernels/dense/dense_joint_u2.cu
    kernels/dense/dense_joint_u3_lo.cu
    kernels/dense/dense_joint_u3_hi.cu
    kernels/dense/dense_joint_u4_lo.cu
    kernels/dense/dense_joint_u4_hi_i.cu
    kernels/dense/dense_joint_u4_hi_f.cu
    kernels/dense/dense_router_tc.cu
    kernels/dense/dense_steps.h
    kernels/dense/dense_dec.cuh
    kernels/dense/dense_prompt.cu
    kernels/dense/dense_prompt.h
    kernels/dense/dense_prompt_dec.cuh
    kernels/dense/dense_ladder.cu
    kernels/dense/dense_ladder.cuh
    kernels/dense/dense_ladder.h
    kernels/dense/dense_ladder_inst.cuh
    kernels/dense/dense_ladder_iq.cu
    kernels/dense/iq3s.cuh
    kernels/tc/ladder.h
    kernels/tc/tc_ladder.cuh)
fnfl_target_flags(fnfl-kernels-dense)
target_compile_options(fnfl-kernels-dense PRIVATE
    ${FNFL_GPU_STRICT_FLAGS})
target_link_libraries(fnfl-kernels-dense PUBLIC fnfl-gpu-rt fnfl-gpu-blas)
add_dependencies(fnfl-kernels-dense fnfl-check-includes)

# the token embedding (E1): DP2's IQ3_S decode (dense/iq3s.cuh). Math flags are declared: no fast math (one product a
# value, bitwise fn/quant's decode)
add_library(fnfl-kernels-embed STATIC
    kernels/dense/iq3s.cuh
    kernels/embed/embed.cu
    kernels/embed/embed.h
    kernels/embed/embed_prompt.cu)
fnfl_target_flags(fnfl-kernels-embed)
target_compile_options(fnfl-kernels-embed PRIVATE
    ${FNFL_GPU_STRICT_FLAGS})
add_dependencies(fnfl-kernels-embed fnfl-check-includes)

# the PLE layer (E1): DP2's BF16 product, the statistics with X-PLE-STATS, the update with the history versions. Math
# flags are declared: no fast math; sqrtf, expf and the divisions are the precise forms
add_library(fnfl-kernels-ple STATIC
    kernels/ple/ple.cu
    kernels/ple/ple.h
    kernels/ple/ple_prompt.cu
    kernels/ple/ple_prompt.h)
fnfl_target_flags(fnfl-kernels-ple)
target_compile_options(fnfl-kernels-ple PRIVATE
    ${FNFL_GPU_STRICT_FLAGS})
target_link_libraries(fnfl-kernels-ple PUBLIC fnfl-kernels-dense fnfl-xchg fnfl-gpu-rt)
add_dependencies(fnfl-kernels-ple fnfl-check-includes)

# the sampler (SM1): the exact sampler over the two-card vocabulary, the accept step and the decision hash (FC-DEC2,
# FC-DEC3, FC-RD2). Math flags are declared: no fast math (expf, logf and the transform are the precise forms).
add_library(fnfl-kernels-samp STATIC
    kernels/samp/samp.cu
    kernels/samp/samp.h
    kernels/samp/philox.h)
fnfl_target_flags(fnfl-kernels-samp)
target_compile_options(fnfl-kernels-samp PRIVATE
    ${FNFL_GPU_STRICT_FLAGS})
target_link_libraries(fnfl-kernels-samp PUBLIC fnfl-xchg fnfl-gpu-rt)
add_dependencies(fnfl-kernels-samp fnfl-check-includes)

# the output end (V1): the vocabulary logits and greedy with T-GREEDY (the HC head is a mode of fnfl-kernels-hc). Math
# flags are declared: no fast math; greedy compares F32 bit patterns only, and the logits are fnfl-kernels-act's and
# fnfl-kernels-dense's launches
add_library(fnfl-kernels-head STATIC
    kernels/head/head.cu
    kernels/head/head.h)
fnfl_target_flags(fnfl-kernels-head)
target_compile_options(fnfl-kernels-head PRIVATE
    ${FNFL_GPU_STRICT_FLAGS})
target_link_libraries(fnfl-kernels-head PUBLIC fnfl-kernels-act fnfl-kernels-dense fnfl-xchg fnfl-gpu-rt)
add_dependencies(fnfl-kernels-head fnfl-check-includes)

# the round's device frame (TG1): the descriptor's copy behind the start flag, the stamp, the commit and the completion
# record. Math flags are declared: no fast math (copies, a poll and timer reads only)
add_library(fnfl-kernels-round STATIC
    kernels/round/round.cu
    kernels/round/round.h
    kernels/round/version.h)
fnfl_target_flags(fnfl-kernels-round)
target_compile_options(fnfl-kernels-round PRIVATE
    ${FNFL_GPU_STRICT_FLAGS})
target_link_libraries(fnfl-kernels-round PUBLIC fnfl-xchg fnfl-gpu-rt)
add_dependencies(fnfl-kernels-round fnfl-check-includes)

# the loader: the deployed GGUF onto both cards, the placement check and load-check (R1); ME1's expert cache, which
# packs its backing through the loader (ME3's cleanup: its units, cache_*.h, service_loop.h)
add_library(fnfl-loader STATIC
    loader/load_check.cpp
    loader/load_check.h
    loader/loader.cpp
    loader/loader.h
    loader/run_load.cpp
    loader/run_load.h
    loader/sha256.cpp
    loader/sha256.h
    runtime/cache_counters.h
    runtime/cache_loan.cpp
    runtime/cache_loan.h
    runtime/cache_parts.h
    runtime/cache_passes.h
    runtime/cache_report.cpp
    runtime/cache_residency.cpp
    runtime/cache_residency.h
    runtime/cache_service.cpp
    runtime/miss_split.cpp
    runtime/miss_split.h
    runtime/admission.cpp
    runtime/admission.h
    runtime/json_check.cpp
    runtime/json_check.h
    runtime/cache_service.h
    runtime/cache_util.cpp
    runtime/cache_util.h
    runtime/cache_window.cpp
    runtime/expert_cache.cpp
    runtime/expert_cache.h
    runtime/loan.h
    runtime/native_pages.cpp
    runtime/native_pages.h
    runtime/mx7_shadow.cpp
    runtime/mx7_shadow.h
    runtime/prompt_share.cpp
    runtime/prompt_share.h
    runtime/service_loop.cpp
    runtime/service_loop.h)
fnfl_target_flags(fnfl-loader)
target_link_libraries(fnfl-loader PUBLIC fnfl-model fnfl-runtime fnfl-vision-cpu fnfl-borrowed fnfl-kernels-experts
    fnfl-kernels-hc
    fnfl-xchg fnfl-gpu-rt)
add_dependencies(fnfl-loader fnfl-check-includes)

# PRD1: the build stamp (fnfl_build_commit: the source commit and a dirty flag), generated on every build by
# tools/stamp.cmake (a target that always runs; the file is rewritten only when its text changes)
set(FNFL_STAMP_CPP ${CMAKE_CURRENT_BINARY_DIR}/fnfl_stamp.cpp)
add_custom_target(fnfl-stamp-gen ALL
    COMMAND ${CMAKE_COMMAND} -DSRC=${PROJECT_SOURCE_DIR} -DOUT=${FNFL_STAMP_CPP} -P
            ${CMAKE_CURRENT_SOURCE_DIR}/tools/stamp.cmake
    BYPRODUCTS ${FNFL_STAMP_CPP}
    COMMENT "FNFL: the build stamp"
    VERBATIM)
add_library(fnfl-stamp STATIC ${FNFL_STAMP_CPP})
fnfl_target_flags(fnfl-stamp)
add_dependencies(fnfl-stamp fnfl-stamp-gen)

# the server's adapter to the runtime (fn/fnfl.h)
add_library(fnfl-glue STATIC
    fnfl.h
    glue/builtin_engines.h
    glue/builtin_engines.cpp
    glue/fnfl_glue.cpp)
# Self-contained Qwen3.5 / Qwen3.8 dense-hybrid engine (GDN + GQA + Dense SwiGLU + bundled MTP)
add_library(fnfl-qwen35 STATIC
    qwen35/qwen35.h
    qwen35/qwen35_types.h
    qwen35/qwen35_host_embd.h
    qwen35/qwen35_kernels.cuh
    qwen35/qwen35_kernels.cu
    qwen35/qwen35_loader.cpp
    qwen35/qwen35_engine.cpp)
fnfl_target_flags(fnfl-qwen35)
target_compile_options(fnfl-qwen35 PRIVATE ${FNFL_GPU_STRICT_FLAGS})
target_link_libraries(fnfl-qwen35 PUBLIC fnfl-engine-iface fnfl-borrowed fnfl-dflash2 fnfl-grids fnfl-gpu-rt fnfl-gpu-blas)
add_dependencies(fnfl-qwen35 fnfl-check-includes)
# Self-contained Qwen3.5 / Qwen3.6 MoE-hybrid engine (general.architecture "qwen35moe": GDN + FullAttn + routed MoE +
# shared expert + optional bundled MTP / DFlash2); TP=2 or one card
add_library(fnfl-qwen35moe STATIC
    qwen35moe/qwen35moe.h
    qwen35moe/qwen35moe_types.h
    qwen35moe/qwen35moe_kernels.cuh
    qwen35moe/qwen35moe_kernels.cu
    qwen35moe/qwen35moe_loader.cpp
    qwen35moe/qwen35moe_engine.cpp)
fnfl_target_flags(fnfl-qwen35moe)
target_compile_options(fnfl-qwen35moe PRIVATE ${FNFL_GPU_STRICT_FLAGS})
target_link_libraries(fnfl-qwen35moe PUBLIC fnfl-borrowed fnfl-dflash2 fnfl-grids fnfl-runtime fnfl-gpu-rt fnfl-gpu-blas)
add_dependencies(fnfl-qwen35moe fnfl-check-includes)
# Self-contained Gemma 4 engine (general.architecture "gemma4": iSWA + p-RoPE, shared GEGLU MLP + 128-expert top-8
# MoE, soft-capped head) with the optional gemma4-assistant MTP drafter (-md); TP=2 or one card
add_library(fnfl-gemma4 STATIC
    gemma4/gemma4.h
    gemma4/gemma4_types.h
    gemma4/gemma4_kernels.cuh
    gemma4/gemma4_kernels.cu
    gemma4/gemma4_loader.cpp
    gemma4/gemma4_engine.cpp)
fnfl_target_flags(fnfl-gemma4)
target_compile_options(fnfl-gemma4 PRIVATE ${FNFL_GPU_STRICT_FLAGS})
target_link_libraries(fnfl-gemma4 PUBLIC fnfl-borrowed fnfl-grids fnfl-runtime fnfl-gpu-rt fnfl-gpu-blas)
add_dependencies(fnfl-gemma4 fnfl-check-includes)
# Self-contained GLM-4.5 / GLM-4.6 / GLM-4.7 MoE engine (general.architecture "glm4moe": GQA + partial NeoX RoPE +
# leading dense SwiGLU + sigmoid-routed top-k MoE + shared expert); TP=2 or one card
add_library(fnfl-glm4moe STATIC
    glm4moe/glm4moe.h
    glm4moe/glm4moe_types.h
    glm4moe/glm4moe_kernels.cuh
    glm4moe/glm4moe_kernels.cu
    glm4moe/glm4moe_loader.cpp
    glm4moe/glm4moe_engine.cpp)
fnfl_target_flags(fnfl-glm4moe)
target_compile_options(fnfl-glm4moe PRIVATE ${FNFL_GPU_STRICT_FLAGS})
target_link_libraries(fnfl-glm4moe PUBLIC fnfl-borrowed fnfl-grids fnfl-runtime fnfl-gpu-rt fnfl-gpu-blas)
add_dependencies(fnfl-glm4moe fnfl-check-includes)
# Self-contained BailingMoE3 engine (general.architecture "bailingmoe3": Ling-3.2-Air KDA + absorbed MLA + grouped
# sigmoid-routed MoE + SwiGLU clamps); TP=2 or one card
add_library(fnfl-bailingmoe3 STATIC
    bailingmoe3/bailingmoe3.h
    bailingmoe3/bailingmoe3_types.h
    bailingmoe3/bailingmoe3_kernels.cuh
    bailingmoe3/bailingmoe3_kernels.cu
    bailingmoe3/bailingmoe3_loader.cpp
    bailingmoe3/bailingmoe3_engine.cpp)
fnfl_target_flags(fnfl-bailingmoe3)
target_compile_options(fnfl-bailingmoe3 PRIVATE ${FNFL_GPU_STRICT_FLAGS})
target_link_libraries(fnfl-bailingmoe3 PUBLIC fnfl-borrowed fnfl-grids fnfl-runtime fnfl-gpu-rt fnfl-gpu-blas)
add_dependencies(fnfl-bailingmoe3 fnfl-check-includes)
# Self-contained Inkling 2 engine (general.architecture "inkling2" and "inkling2_loop": AttnRes + shortconv + NoPE with
# relpos & sinks + SITU MoE + optional looped core + host expert overflow); TP=2 or one card
add_library(fnfl-inkling2 STATIC
    inkling2/inkling2.h
    inkling2/inkling2_types.h
    inkling2/inkling2_kernels.cuh
    inkling2/inkling2_kernels.cu
    inkling2/inkling2_dspark.h
    inkling2/inkling2_dspark.cu
    inkling2/inkling2_dspark.cpp
    inkling2/inkling2_loader.cpp
    inkling2/inkling2_engine.cpp)
fnfl_target_flags(fnfl-inkling2)
target_compile_options(fnfl-inkling2 PRIVATE ${FNFL_GPU_STRICT_FLAGS})
target_link_libraries(fnfl-inkling2 PUBLIC fnfl-borrowed fnfl-grids fnfl-runtime fnfl-gpu-rt fnfl-gpu-blas)
add_dependencies(fnfl-inkling2 fnfl-check-includes)

# Self-contained Muse Glimmer 1.5 engine (general.architecture "muse-glimmer": 52L dense, 3:1 SWA-2048 NORM-RoPE /
# Global-NoPE hybrid attention, sigmoid attn gate, dual-eps sandwich norms, native DFlash-2 up to d=15 / B=16); TP=2 or 1
add_library(fnfl-muse-glimmer STATIC
    muse_glimmer/muse_glimmer.h
    muse_glimmer/muse_glimmer_types.h
    muse_glimmer/muse_glimmer_kernels.cuh
    muse_glimmer/muse_glimmer_kernels.cu
    muse_glimmer/muse_glimmer_loader.cpp
    muse_glimmer/muse_glimmer_engine.cpp)
fnfl_target_flags(fnfl-muse-glimmer)
target_compile_options(fnfl-muse-glimmer PRIVATE ${FNFL_GPU_STRICT_FLAGS})
target_link_libraries(fnfl-muse-glimmer PUBLIC fnfl-borrowed fnfl-dflash2 fnfl-grids fnfl-runtime fnfl-vision-cpu fnfl-gpu-rt fnfl-gpu-blas)
add_dependencies(fnfl-muse-glimmer fnfl-check-includes)

set(FNFL_NEMOCHONK_LIBS "")
if (CHINOOK_NEMOCHONK)
    set(_fnfl_nemochonk_enable OFF)
    set(_fnfl_sm70_archs "")
    if (FNFL_HIP)
        set(_fnfl_nemochonk_enable ON)
        message(STATUS "CHINOOK_NEMOCHONK: NemoChonk engine ON (Mistral 5 Nano, ROCm HIP Wave32)")
    else()
        foreach(_arch IN LISTS CMAKE_CUDA_ARCHITECTURES)
            if (_arch MATCHES "^70(-real|-virtual)?$")
                list(APPEND _fnfl_sm70_archs "${_arch}")
            endif()
        endforeach()
        if (_fnfl_sm70_archs)
            set(_fnfl_nemochonk_enable ON)
            message(STATUS "CHINOOK_NEMOCHONK: NemoChonk-Volta engine ON (Mistral 5 Nano, CUDA_ARCHITECTURES=${_fnfl_sm70_archs})")
        else()
            message(STATUS "CHINOOK_NEMOCHONK: skipped (Volta sm_70 not in CMAKE_CUDA_ARCHITECTURES=${CMAKE_CUDA_ARCHITECTURES})")
        endif()
    endif()
    if (_fnfl_nemochonk_enable)
        add_library(fnfl-nemochonk STATIC
            nemochonk/nemochonk.h
            nemochonk/nemochonk_desc.h
            nemochonk/nemochonk_fnfl.h
            nemochonk/nemochonk_fnfl.cpp
            nemochonk/nemochonk_types.h
            nemochonk/nemochonk_kernels.cuh
            nemochonk/nemochonk_kernels.cu
            nemochonk/nemochonk_iq_moe.cuh
            nemochonk/nemochonk_iq_moe.cu
            nemochonk/nemochonk_prefill.cuh
            nemochonk/nemochonk_prefill.cu
            nemochonk/nemochonk_mtp.cuh
            nemochonk/nemochonk_mtp.cu
            nemochonk/nemochonk_loader.cpp
            nemochonk/nemochonk_engine.cpp)
        fnfl_target_flags(fnfl-nemochonk)
        if (FNFL_HIP)
            set_source_files_properties(nemochonk/nemochonk_iq_moe.cu PROPERTIES COMPILE_OPTIONS "-ffp-contract=off")
        else()
            set_target_properties(fnfl-nemochonk PROPERTIES CUDA_ARCHITECTURES "${_fnfl_sm70_archs}")
        endif()
        target_compile_options(fnfl-nemochonk PRIVATE ${FNFL_GPU_STRICT_FLAGS})
        target_link_libraries(fnfl-nemochonk PUBLIC fnfl-borrowed fnfl-grids fnfl-runtime fnfl-vision-cpu fnfl-gpu-rt fnfl-gpu-blas)
        add_dependencies(fnfl-nemochonk fnfl-check-includes)
        set(FNFL_NEMOCHONK_LIBS fnfl-nemochonk)

        add_executable(fnfl-nemochonk-test EXCLUDE_FROM_ALL
            nemochonk/nemochonk_test.cu)
        fnfl_target_flags(fnfl-nemochonk-test)
        if (FNFL_HIP)
            set_target_properties(fnfl-nemochonk-test PROPERTIES LINKER_LANGUAGE CXX)
        else()
            set_target_properties(fnfl-nemochonk-test PROPERTIES CUDA_ARCHITECTURES "${_fnfl_sm70_archs}")
        endif()
        target_compile_options(fnfl-nemochonk-test PRIVATE ${FNFL_GPU_STRICT_FLAGS})
        target_link_libraries(fnfl-nemochonk-test PRIVATE fnfl-nemochonk fnfl-borrowed fnfl-gpu-rt)
        add_dependencies(fnfl-nemochonk-test fnfl-check-includes)
    endif()
endif()
if (NOT FNFL_NEMOCHONK_LIBS)
    add_library(fnfl-nemochonk-stub STATIC
        nemochonk/nemochonk_desc.h
        nemochonk/nemochonk_stub.cpp)
    fnfl_target_flags(fnfl-nemochonk-stub)
    target_link_libraries(fnfl-nemochonk-stub PUBLIC fnfl-engine-iface fnfl-borrowed)
    add_dependencies(fnfl-nemochonk-stub fnfl-check-includes)
    set(FNFL_NEMOCHONK_LIBS fnfl-nemochonk-stub)
endif()

fnfl_target_flags(fnfl-glue)
target_link_libraries(fnfl-glue PUBLIC fnfl-engine-iface fnfl-loader fnfl-runtime fnfl-qwen35 fnfl-qwen35moe fnfl-gemma4 fnfl-glm4moe
    fnfl-bailingmoe3 fnfl-inkling2 fnfl-muse-glimmer ${FNFL_NEMOCHONK_LIBS} fnfl-borrowed fnfl-stamp)

add_dependencies(fnfl-runtime  fnfl-check-includes)
add_dependencies(fnfl-borrowed fnfl-check-includes)
add_dependencies(fnfl-glue     fnfl-check-includes)

# XP1's timing helpers (round stamps, clock probes, the L2 flush), used by model-bench and draft-bench. Math flags are
# declared: no fast math
add_library(fnfl-proto-timing STATIC
    proto/xp1/timing.cu
    proto/xp1/timing.h)
fnfl_target_flags(fnfl-proto-timing)
target_compile_options(fnfl-proto-timing PRIVATE
    ${FNFL_GPU_STRICT_FLAGS})
target_link_libraries(fnfl-proto-timing PUBLIC fnfl-xchg fnfl-gpu-rt)
add_dependencies(fnfl-proto-timing fnfl-check-includes)

# XP1: the cross-card coordination prototype's load stand-ins (fnfl-bench only, TFC). Math flags are declared: no fast
# math (the stand-ins' output function is __fmul_rn then __fadd_rn)
add_library(fnfl-proto-xp1 STATIC EXCLUDE_FROM_ALL
    proto/xp1/standin.cu
    proto/xp1/standin.h)
fnfl_target_flags(fnfl-proto-xp1)
target_compile_options(fnfl-proto-xp1 PRIVATE
    ${FNFL_GPU_STRICT_FLAGS})
target_link_libraries(fnfl-proto-xp1 PUBLIC fnfl-proto-timing fnfl-xchg fnfl-gpu-rt)
add_dependencies(fnfl-proto-xp1 fnfl-check-includes)

# TFC item 4: the checks' units, shared by fnfl-drive (the default correctness driver) and fnfl-bench
add_library(fnfl-drive-checks OBJECT
    tools/cases.cpp
    tools/cases.h
    tools/test_dump.cpp
    tools/test_dump.h
    kernels/act/act_test.cpp
    kernels/act/act_test.h
    kernels/hc/hc_test.cpp
    kernels/hc/hc_test.h
    kernels/qsa/qsa_test.cpp
    kernels/qsa/qsa_test.h
    kernels/qsa/qsaj_test.cpp
    kernels/qsa/qsaj_test.h
    kernels/qsa/qa2_test.cpp
    kernels/qsa/qa2_test.h
    kernels/draft/draft_test.cpp
    kernels/draft/draft_test.h
    kernels/experts/experts_cpu_test.cpp
    kernels/experts/experts_cpu_test.h
    kernels/experts/experts_test.cpp
    kernels/experts/experts_test.h
    kernels/experts/experts_prompt_test.cpp
    kernels/experts/experts_prompt_test.h
    kernels/experts/grids_test.cpp
    kernels/experts/grids_test.h
    kernels/experts/grids_dev_test.cu
    kernels/gdn/gdn_ref.cu
    kernels/gdn/gdn_ref.h
    kernels/gdn/gdn_test.cpp
    kernels/gdn/gdn_test.h
    kernels/gdn/gdnj_test.cpp
    kernels/gdn/gdnj_test.h
    kernels/ple/ple_test.cpp
    kernels/ple/ple_test.h
    runtime/ple_pin_test.cpp
    runtime/ple_pin_test.h
    quant/quant_test.cpp
    quant/quant_test.h
    kernels/dense/dense_cold.cu
    kernels/dense/dense_cold.h
    kernels/dense/dense_test.cpp
    kernels/dense/dense_test.h
    kernels/dense/dense_joint_test.cpp
    kernels/dense/dense_joint_test.h
    kernels/dense/dense_prompt_test.cpp
    kernels/dense/dense_prompt_test.h
    kernels/hc/hc_prompt_test.cpp
    kernels/hc/hc_prompt_test.h
    kernels/gdn/gdn_prompt_ref.cu
    kernels/gdn/gdn_prompt_test.cpp
    kernels/gdn/gdn_prompt_test.h
    kernels/qsa/qsa_prompt_test.cpp
    kernels/qsa/qsa_prompt_test.h
    kernels/ple/ple_prompt_test.cpp
    kernels/ple/ple_prompt_test.h
    kernels/draft/draft_prompt_test.cpp
    kernels/draft/draft_prompt_test.h
    tools/prompt_test_util.h
    kernels/head/head_test.cpp
    kernels/head/head_test.h
    kernels/samp/samp_harness.cpp
    kernels/samp/samp_harness.h
    kernels/samp/samp_joint_test.cpp
    kernels/samp/samp_joint_test.h
    kernels/samp/samp_ref.cpp
    kernels/samp/samp_ref.h
    kernels/samp/samp_test.cpp
    kernels/samp/samp_test.h
    xchg/link_test.cpp
    xchg/link_test.h
    xchg/xchg_test.cpp
    xchg/xchg_test.h
    xchg/xchg2_test.cpp
    xchg/xchg2_test.h
    xchg/x16_test.cpp
    xchg/x16_test.h
    runtime/layer_test.cpp
    runtime/layer_test.h
    runtime/prefill_cmds.cpp
    runtime/prompt_plan_test.cpp
    runtime/prompt_plan_test.h
    runtime/miss_split_test.cpp
    runtime/miss_split_test.h
    runtime/admission_test.cpp
    runtime/admission_test.h
    model/kv_tier_test.cpp
    model/kv_tier_test.h
    model/ladder_test.cpp
    model/ladder_test.h
    tools/prompt_tune.cpp
    tools/prompt_tune.h
    tools/think_test.cpp
    tools/think_test.h
    runtime/rollback_test.cpp
    runtime/mx7_check.cpp
    runtime/mx7_check.h
    runtime/spec_cmds.cpp
    runtime/split_stage_test.cpp
    runtime/split_stage_test.h
    runtime/stage_cmds.cpp
    runtime/stage_cmds.h
    runtime/split_test.cpp
    runtime/split_test.h
    runtime/state_test.cpp
    runtime/slots_gpu_test.cpp
    runtime/rollback_mu1_test.cpp
    runtime/joint_kl.cpp
    runtime/state_test.h
    runtime/draft_cmds.cpp
    runtime/target_cmds.cpp
    runtime/target_cmds.h
    runtime/slots_test.cpp
    runtime/slots_test.h
    runtime/vision_service_test.cpp
    runtime/vision_service_test.h
    runtime/vis_kl.cpp
    runtime/vis_kl.h)
fnfl_target_flags(fnfl-drive-checks)
target_link_libraries(fnfl-drive-checks PUBLIC fnfl-glue fnfl-loader fnfl-runtime fnfl-borrowed fnfl-quant
    fnfl-kernels-act fnfl-kernels-gdn fnfl-kernels-hc fnfl-kernels-qsa fnfl-kernels-qsa-attn fnfl-kernels-experts
    fnfl-kernels-dense fnfl-xchg fnfl-proto-timing fnfl-kernels-embed fnfl-kernels-ple fnfl-kernels-head
    fnfl-kernels-draft fnfl-kernels-samp fnfl-link fnfl-gpu-rt)
add_dependencies(fnfl-drive-checks fnfl-check-includes)
# TFC: the check inventory's fixture defaults name this source tree (the grid header)
set_source_files_properties(tools/cases.cpp PROPERTIES COMPILE_DEFINITIONS "FNFL_SOURCE_DIR=\"${PROJECT_SOURCE_DIR}\"")

# the driver: FNFL's checks and model commands with no server and no HTTP
add_executable(fnfl-drive tools/fnfl_drive.cpp)
fnfl_target_flags(fnfl-drive)
if (FNFL_HIP)
    set_target_properties(fnfl-drive PROPERTIES LINKER_LANGUAGE CXX)
endif()
target_link_libraries(fnfl-drive PRIVATE fnfl-drive-checks)
add_dependencies(fnfl-drive fnfl-check-includes)

# TFC item 4: the optional tools, outside the default build (cmake --build DIR --target fnfl-bench): fnfl-drive's
# commands plus the benches, EX1's machine-rate calibration and the XP1/PX1 prototypes, with fnfl-drive's arguments
add_executable(fnfl-bench EXCLUDE_FROM_ALL
    tools/fnfl_drive.cpp
    kernels/experts/experts_calib.cu
    kernels/experts/experts_calib.h
    kernels/act/act_bench.cpp
    kernels/hc/hc_bench.cpp
    kernels/hc/hc_bench.h
    kernels/qsa/qsa_bench.cpp
    kernels/qsa/qsa_bench.h
    kernels/qsa/qa2_bench.cu
    kernels/qsa/qa2_bench.h
    kernels/draft/draft_bench.cu
    kernels/draft/draft_bench.h
    kernels/experts/experts_bench.cpp
    kernels/experts/experts_bench.h
    kernels/experts/experts_prompt_bench.cpp
    kernels/experts/experts_prompt_bench.h
    kernels/gdn/gdn_bench.cu
    kernels/gdn/gdn_bench.h
    kernels/ple/ple_bench.cpp
    kernels/ple/ple_bench.h
    kernels/dense/dense_bench.cpp
    kernels/dense/dense_bench.h
    kernels/dense/layer_stand.cu
    kernels/dense/layer_stand.h
    kernels/head/head_bench.cpp
    kernels/head/head_bench.h
    kernels/samp/samp_bench.cpp
    kernels/samp/samp_bench.h
    runtime/layer_bench.cpp
    proto/px1/px1_link.cu
    proto/px1/px1_link.h
    proto/xp1/hx7.cpp
    proto/xp1/hx7.h
    proto/xp1/pair.cpp
    proto/xp1/pair.h
    proto/xp1/xp1_bench.cpp
    proto/xp1/xp1_bench.h
    proto/xp1/xp1_test.cpp
    proto/xp1/xp1_test.h)
fnfl_target_flags(fnfl-bench)
target_compile_definitions(fnfl-bench PRIVATE FNFL_DRIVE_BENCH=1)
# EX1's calibration keeps fnfl-kernels-experts' declared math flags: no fast math
set_source_files_properties(kernels/experts/experts_calib.cu PROPERTIES COMPILE_OPTIONS
    "${FNFL_GPU_STRICT_FLAGS}")
target_link_libraries(fnfl-bench PRIVATE fnfl-drive-checks fnfl-proto-xp1)
add_dependencies(fnfl-bench fnfl-check-includes)
# PX1's link bench moves bits only. Math flags are declared: no fast math
set_source_files_properties(proto/px1/px1_link.cu PROPERTIES COMPILE_OPTIONS
    "${FNFL_GPU_STRICT_FLAGS}")
# dp-bench's cold state (DP2 R17): the flush moves bits only, the eviction's FFMA chain is never read. Math flags are
# declared: no fast math
set_source_files_properties(kernels/dense/dense_cold.cu PROPERTIES COMPILE_OPTIONS
    "${FNFL_GPU_STRICT_FLAGS}")
# CR3's layer-traffic load stand-in moves bits only. Math flags are declared: no fast math
set_source_files_properties(kernels/dense/layer_stand.cu PROPERTIES COMPILE_OPTIONS
    "${FNFL_GPU_STRICT_FLAGS}")
# GD1's bench: its fill kernel and the copied instruction-cache evictor (scaffolding). Math flags are declared: no fast
# math
# ME11's test reference (the pre-ME11 gdn_core and the host replay; gd-test, gdp-test, state-test, rollback-test,
# prefill-test). Math flags are declared: no fast math, the production kernel's flags
set_source_files_properties(kernels/gdn/gdn_ref.cu PROPERTIES COMPILE_OPTIONS
    "${FNFL_GPU_STRICT_FLAGS}")
# PB1's gdp-test FP64 reference recurrence (test support). Math flags are declared: no fast math
set_source_files_properties(kernels/gdn/gdn_prompt_ref.cu PROPERTIES COMPILE_OPTIONS
    "${FNFL_GPU_STRICT_FLAGS}")
# QA2's bench: its fill kernels (scaffolding). Math flags are declared: no fast math
set_source_files_properties(kernels/qsa/qa2_bench.cu PROPERTIES COMPILE_OPTIONS
    "${FNFL_GPU_STRICT_FLAGS}")
set_source_files_properties(kernels/gdn/gdn_bench.cu PROPERTIES COMPILE_OPTIONS
    "${FNFL_GPU_STRICT_FLAGS}")
# DR1's draft-kernel bench: its fill kernels (scaffolding). Math flags are declared: no fast math
set_source_files_properties(kernels/draft/draft_bench.cu PROPERTIES COMPILE_OPTIONS
    "${FNFL_GPU_STRICT_FLAGS}")

# VIS1: the vision module (fn/vision/), separate from the text model. fnfl-vision-cpu is its host half: the bounded
# JPEG and PNG decode (fn/borrowed/image_decode, stb_image), the preprocessing, the projector profile and its weights'
# host side. fnfl-vision adds the encoder's kernels and the encoder over the prompt path's products (fnfl-kernels-dense).
# Math flags are declared: no fast math; sqrtf, the divisions, tanhf, exp2f and sincosf are the precise forms
add_library(fnfl-vision-cpu STATIC
    borrowed/image_decode.cpp
    borrowed/image_decode.h
    vision/image.cpp
    vision/image.h
    vision/profile.h
    vision/sizes.cpp
    vision/sizes.h
    vision/weights.cpp
    vision/weights.h
    # VISH: the projector on the host's CPU. bridge.cpp is the only file in the fork that knows the imported ggml
    # exists - it lives under fn/borrowed/, which is where check-includes.py lets a ggml header be - and it names
    # nothing but fng_* entry points. host_vision.cpp builds the graphs; host_weights.cpp widens (or narrows) the
    # BF16 weights to the width the graphs multiply; host_affinity.cpp is --fnfl-vision-host-cpus.
    borrowed/ggml/bridge.cpp
    borrowed/ggml/bridge.h
    borrowed/ggml/fng_prefix.h
    vision/host_affinity.cpp
    vision/host_affinity.h
    vision/host_vision.cpp
    vision/host_vision.h
    vision/muse_vision.cpp
    vision/muse_vision.h
    vision/pixtral_vision.cpp
    vision/pixtral_vision.h
    vision/host_encode.h
    vision/host_weights.cpp)
fnfl_target_flags(fnfl-vision-cpu)
target_include_directories(fnfl-vision-cpu SYSTEM PRIVATE ${PROJECT_SOURCE_DIR}/vendor)
# VISH: the imported ggml - upstream at 0f72a86 (ggml 1.1.1), CPU-only, static, then renamed with
# `objcopy --prefix-symbols=fng_`. Prefixing is not hygiene, it is the collision: the vendored ggml the rest of
# the fork statically links exports 451 ggml_*/gguf_* names, 341 of them shared with this version, including
# ggml_init and ggml_new_tensor_2d, and ggml_tensor's layout differs between 0.24.0 and 1.1.1, so a mis-bound
# call is memory corruption rather than a link error. The build stage fails if any unprefixed definition
# survives; libllama never imports these names dynamically, so the two versions coexist in one binary.
# gomp: ggml-cpu's static archive is built with OpenMP and the runtime image carries libgomp1.
set(FNFL_GGML_DIR "/work/fnflggml" CACHE PATH "imported ggml: include/ plus lib/libggml*.a (VISH, --fnfl-vision-host)")
foreach(_fnfl_ggml libggml.a libggml-cpu.a libggml-base.a)
    if (NOT EXISTS "${FNFL_GGML_DIR}/lib/${_fnfl_ggml}")
        message(FATAL_ERROR "FNFL: FNFL_GGML_DIR=${FNFL_GGML_DIR} has no lib/${_fnfl_ggml}: build the pinned ggml and prefix it (the Dockerfile's ggml stage)")
    endif()
endforeach()
target_include_directories(fnfl-vision-cpu SYSTEM PRIVATE ${FNFL_GGML_DIR}/include)
target_link_libraries(fnfl-vision-cpu PUBLIC ${FNFL_GGML_DIR}/lib/libggml.a ${FNFL_GGML_DIR}/lib/libggml-cpu.a
                                             ${FNFL_GGML_DIR}/lib/libggml-base.a gomp)
target_link_libraries(fnfl-vision-cpu PUBLIC fnfl-borrowed)
add_dependencies(fnfl-vision-cpu fnfl-check-includes)

add_library(fnfl-vision STATIC
    vision/encoder.cpp
    vision/encoder.h
    vision/kernels.cu
    vision/kernels.h
    vision/weights_dev.cpp)
fnfl_target_flags(fnfl-vision)
target_compile_options(fnfl-vision PRIVATE
    ${FNFL_GPU_STRICT_FLAGS})
target_link_libraries(fnfl-vision PUBLIC fnfl-vision-cpu fnfl-kernels-dense fnfl-gpu-rt)
add_dependencies(fnfl-vision fnfl-check-includes)

# VIS1's tests: fnfl-vision-test (host and GPU commands) and fnfl-vision-host (host only, no CUDA), which takes
# FNFL_SANITIZE's flags like fnfl-safety for the decoders under the sanitizers
add_executable(fnfl-vision-test
    runtime/image_rows.cpp
    runtime/image_rows_test.cpp
    runtime/image_rows_test.h
    tools/fnfl_vision.cpp
    vision/vision_ref.cpp
    vision/vision_ref.h
    vision/vision_test.h
    vision/vision_test_gpu.cpp
    vision/vision_test_host.cpp)
fnfl_target_flags(fnfl-vision-test)
target_link_libraries(fnfl-vision-test PRIVATE fnfl-vision Threads::Threads)
add_dependencies(fnfl-vision-test fnfl-check-includes)

# VISH: fnfl-host-vision-test is the host projector's own gate. It compares the imported ggml's graphs with
# fn/vision/vision_ref.cpp's FP64 oracle stage by stage, and compares the block-range chain that
# vision_service::advance_host really runs (patch embed, three ranges through the residual, merger) with the
# whole-encoder graph whose oracle parity is proven. Host-only, no CUDA. It needs the projector file, which is
# not in the image, so the build stage only compiles it and it is run inside the container with /models
# mounted after a restart - the fnfl-splice-test precedent.
add_executable(fnfl-host-vision-test
    tools/fnfl_host_vision.cpp
    vision/vision_ref.cpp
    vision/vision_ref.h)
fnfl_target_flags(fnfl-host-vision-test)
target_link_libraries(fnfl-host-vision-test PRIVATE fnfl-vision-cpu Threads::Threads)
add_dependencies(fnfl-host-vision-test fnfl-check-includes)

add_executable(fnfl-vision-host
    borrowed/image_decode.cpp
    runtime/image_rows.cpp
    runtime/image_rows_test.cpp
    runtime/image_rows_test.h
    tools/fnfl_vision.cpp
    vision/image.cpp
    vision/vision_ref.cpp
    vision/vision_test_host.cpp
    vision/sizes.cpp
    vision/weights.cpp)
fnfl_target_flags(fnfl-vision-host)
target_compile_definitions(fnfl-vision-host PRIVATE FNFL_VISION_HOST_ONLY=1)
target_include_directories(fnfl-vision-host SYSTEM PRIVATE ${PROJECT_SOURCE_DIR}/vendor)
target_link_libraries(fnfl-vision-host PRIVATE fnfl-borrowed Threads::Threads)
add_dependencies(fnfl-vision-host fnfl-check-includes)
if (FNFL_SAN_FLAGS)
    target_compile_options(fnfl-vision-host PRIVATE ${FNFL_SAN_FLAGS})
    target_link_options(fnfl-vision-host PRIVATE ${FNFL_SAN_FLAGS})
endif()

add_executable(fnfl-dflash2-test
    dflash2/dflash2_test.cpp)
fnfl_target_flags(fnfl-dflash2-test)
target_link_libraries(fnfl-dflash2-test PRIVATE fnfl-dflash2 fnfl-gpu-rt)
add_dependencies(fnfl-dflash2-test fnfl-check-includes)

# fn/kv/ (FWHT-rotated 4-bit / 3-bit KV + YaRN / Dynamic NTK / DCA RoPE): the substrate's gate and decode
# microbenchmark, also driving fn/qwen35/'s opt-in attention launchers (CHINOOK_QWEN35_KV_FMT, CHINOOK_ROPE_*)
add_executable(fnfl-kv-fwht-test EXCLUDE_FROM_ALL
    kv/fwht.cuh
    kv/kv_fwht_q4.cuh
    kv/kv_fwht_ref.cpp
    kv/kv_fwht_ref.h
    kv/kv_fwht_test.cu
    kv/rope_scaling.cuh)
fnfl_target_flags(fnfl-kv-fwht-test)
target_compile_options(fnfl-kv-fwht-test PRIVATE ${FNFL_GPU_STRICT_FLAGS})
target_link_libraries(fnfl-kv-fwht-test PRIVATE fnfl-qwen35 fnfl-gpu-rt)
add_dependencies(fnfl-kv-fwht-test fnfl-check-includes)

# PoC Stream B: the host-backed KV tier's 1M-cell remap and block-4 clock-LRU cache (fn/kernels/qsa/kv_tier.h)
# against a CPU model and the host history, bitwise, and its decode-trace benchmark (outside the default build)
add_executable(fnfl-kv-tier-lru-test EXCLUDE_FROM_ALL
    kernels/qsa/kv_tier_lru_test.cu)
fnfl_target_flags(fnfl-kv-tier-lru-test)
target_compile_options(fnfl-kv-tier-lru-test PRIVATE ${FNFL_GPU_STRICT_FLAGS})
target_link_libraries(fnfl-kv-tier-lru-test PRIVATE fnfl-kernels-qsa-attn fnfl-gpu-rt)
add_dependencies(fnfl-kv-tier-lru-test fnfl-check-includes)

# Stream C PoC: copy-on-write forkable KV pool test (fn/model/kv_pool.h kv_pages refcounts on the CPU, plus a live VMM
# handle-aliasing probe and fork / CoW-break timings on the cards). kv_pool.cpp is compiled standalone (no fn::model::model,
# no state sizes: FNFL_KV_POOL_STANDALONE) so the test links the GPU runtime alone.
add_executable(fnfl-cow-pool-test EXCLUDE_FROM_ALL
    model/cow_pool_test.cpp
    model/kv_pool.cpp
    model/kv_pool.h)
fnfl_target_flags(fnfl-cow-pool-test)
target_compile_definitions(fnfl-cow-pool-test PRIVATE FNFL_KV_POOL_STANDALONE=1)
target_link_libraries(fnfl-cow-pool-test PRIVATE fnfl-gpu-rt)

# Stream C PoC: the zero-VRAM host suffix automaton drafter (fn/runtime/suffix_draft.h) and its 1M-token benchmark
add_executable(fnfl-suffix-draft-test EXCLUDE_FROM_ALL
    runtime/suffix_draft_test.cpp
    runtime/suffix_draft.cpp
    runtime/suffix_draft.h)
target_compile_features(fnfl-suffix-draft-test PRIVATE cxx_std_17)
target_include_directories(fnfl-suffix-draft-test PRIVATE "${PROJECT_SOURCE_DIR}")
target_compile_options(fnfl-suffix-draft-test PRIVATE ${FNFL_WARNINGS})

# PoC Stream E: non-destructive context surgery (fn/runtime/ctx_surgery.h: the span registry, the tombstone mask and
# VMM page reclaim plan, the per-head locality classifier) and fn::qsa::select's opt-in tombstone mask on the cards
add_executable(fnfl-ctx-surgery-test EXCLUDE_FROM_ALL
    runtime/ctx_surgery.cpp
    runtime/ctx_surgery.h
    runtime/ctx_surgery_test.cpp)
fnfl_target_flags(fnfl-ctx-surgery-test)
target_link_libraries(fnfl-ctx-surgery-test PRIVATE fnfl-kernels-qsa fnfl-gpu-rt)
add_dependencies(fnfl-ctx-surgery-test fnfl-check-includes)

# PoC Stream F: the persistent NVMe FSB1 cartridge store (fn/runtime/cartridge_store.h) and the pre-RoPE KV chunk
# stitcher + CacheBlend divergence scorer (fn/runtime/kv_stitch.h): store, stitch and scorer tests and their benchmarks
# (outside the default build)
add_executable(fnfl-cartridge-test EXCLUDE_FROM_ALL
    runtime/cartridge_test.cpp
    runtime/cartridge_store.cpp
    runtime/cartridge_store.h
    runtime/kv_stitch.cu
    runtime/kv_stitch.h
    runtime/state_blob.cpp
    runtime/state_blob.h
    kv/rope_scaling.cuh)
fnfl_target_flags(fnfl-cartridge-test)
target_compile_options(fnfl-cartridge-test PRIVATE ${FNFL_GPU_STRICT_FLAGS})
target_link_libraries(fnfl-cartridge-test PRIVATE fnfl-gpu-rt)
add_dependencies(fnfl-cartridge-test fnfl-check-includes)

# Feature #13: CPU-only verification test for SYM_INT8 + Seeded 16-Subset Certified Exact QSA Rejection
add_executable(fnfl-qsa-cert-cpu-test EXCLUDE_FROM_ALL
    kernels/qsa/qsa_cert_cpu_test.cpp)
fnfl_target_flags(fnfl-qsa-cert-cpu-test)
target_link_libraries(fnfl-qsa-cert-cpu-test PRIVATE fnfl-model fnfl-kernels-qsa fnfl-gpu-rt)
add_dependencies(fnfl-qsa-cert-cpu-test fnfl-check-includes)

# CPU-only regression test for runtime --fnfl-prompt-chunk sizing and split/half clamping
add_executable(fnfl-prompt-chunk-test EXCLUDE_FROM_ALL
    runtime/prompt_chunk_test.cpp)
fnfl_target_flags(fnfl-prompt-chunk-test)
target_link_libraries(fnfl-prompt-chunk-test PRIVATE fnfl-model fnfl-gpu-rt)
add_dependencies(fnfl-prompt-chunk-test fnfl-check-includes)

# Feature #13: standalone HIP/CUDA QSA benchmark binary (--cert, --dump-file, all, acceptance)
add_executable(fnfl-qsa-bench EXCLUDE_FROM_ALL
    kernels/qsa/qsa_bench.cpp
    kernels/qsa/qsa_bench.h
    kernels/qsa/qsa_bench_main.cpp)
fnfl_target_flags(fnfl-qsa-bench)
if (FNFL_HIP)
    set_target_properties(fnfl-qsa-bench PROPERTIES LINKER_LANGUAGE CXX)
endif()
target_link_libraries(fnfl-qsa-bench PRIVATE fnfl-kernels-qsa fnfl-quant fnfl-gpu-rt)
add_dependencies(fnfl-qsa-bench fnfl-check-includes)
