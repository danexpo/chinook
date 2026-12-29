# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Chris / KD0CQ - TheMadCatter
# NemoChonk-Volta tool; contributed under the repo-root MIT LICENSE.
set(TARGET fnfl-nemochonk-parity)
add_executable(${TARGET} EXCLUDE_FROM_ALL fnfl-nemochonk-parity.cpp)
target_include_directories(${TARGET} PRIVATE ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/vendor)
target_link_libraries(${TARGET} PRIVATE fnfl-nemochonk llama ${CMAKE_THREAD_LIBS_INIT})
target_compile_features(${TARGET} PRIVATE cxx_std_17)
if (FNFL_HIP)
    set_target_properties(${TARGET} PROPERTIES LINKER_LANGUAGE CXX)
endif()
