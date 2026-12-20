# dependencies

find_package(Threads REQUIRED)

# third-party

# ...

# flags

llama_add_compile_flags()

# tools

# FNFL (FL2): the server and its web UI only; the tools that drove the old engine are gone
if (LLAMA_BUILD_SERVER)
    add_subdirectory(ui)
    add_subdirectory(server)
    add_subdirectory(fnfl-chat-replay)
    add_subdirectory(fnfl-chat-check)
    add_subdirectory(fnfl-queue-check)
    add_subdirectory(fnfl-splice-test)
endif()

# CHINOOK_NEMOCHONK: the NemoChonk-Volta OpenAI-compatible server and the lossless parity /
# benchmark driver. They link directly to fnfl-nemochonk (no fnfl_engine indirection) plus llama
# (for the GGUF tokenizer / chat template) and the vendored cpp-httplib + nlohmann/json.
if (CHINOOK_NEMOCHONK)
    add_subdirectory(fnfl-nemochonk-parity)
    add_subdirectory(fnfl-nemochonk-server)
endif()
