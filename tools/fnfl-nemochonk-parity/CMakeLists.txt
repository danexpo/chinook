# SPDX-License-Identifier: LicenseRef-MITNC-1.0
# Copyright (c) 2026 Chris / KD0CQ - TheMadCatter
# NemoChonk-Volta tool; see fn/nemochonk/LICENSE for the full MITNC-1.0 text.
set(TARGET fnfl-nemochonk-parity)
add_executable(${TARGET} fnfl-nemochonk-parity.cpp)
target_include_directories(${TARGET} PRIVATE ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/vendor)
target_link_libraries(${TARGET} PRIVATE fnfl-nemochonk llama ${CMAKE_THREAD_LIBS_INIT})
target_compile_features(${TARGET} PRIVATE cxx_std_17)
