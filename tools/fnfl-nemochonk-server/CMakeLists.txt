# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Chris / KD0CQ - TheMadCatter
# NemoChonk-Volta tool; contributed under the repo-root MIT LICENSE.
set(TARGET fnfl-nemochonk-server)
add_executable(${TARGET} fnfl-nemochonk-server.cpp)
install(TARGETS ${TARGET} RUNTIME)
target_include_directories(${TARGET} PRIVATE ${CMAKE_SOURCE_DIR}/vendor ${CUDAToolkit_INCLUDE_DIRS})
target_link_libraries(${TARGET} PRIVATE fnfl-nemochonk llama cpp-httplib ${CMAKE_THREAD_LIBS_INIT})
target_compile_features(${TARGET} PRIVATE cxx_std_17)
