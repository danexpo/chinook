# SPDX-License-Identifier: LicenseRef-MITNC-1.0
# Copyright (c) 2026 Chris / KD0CQ - TheMadCatter
# NemoChonk-Volta tool; see fn/nemochonk/LICENSE for the full MITNC-1.0 text.
set(TARGET fnfl-nemochonk-server)
add_executable(${TARGET} fnfl-nemochonk-server.cpp)
install(TARGETS ${TARGET} RUNTIME)
target_include_directories(${TARGET} PRIVATE ${CMAKE_SOURCE_DIR}/vendor ${CUDAToolkit_INCLUDE_DIRS})
target_link_libraries(${TARGET} PRIVATE fnfl-nemochonk llama cpp-httplib ${CMAKE_THREAD_LIBS_INIT})
target_compile_features(${TARGET} PRIVATE cxx_std_17)
