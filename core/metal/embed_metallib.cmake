# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 kojimako.

# Generates a C++ translation unit embedding a compiled `.metallib` binary so
# the Metal 4 backend loads its shader library in-process without external files.
if(NOT DEFINED INPUT_FILE OR NOT DEFINED OUTPUT_FILE)
    message(FATAL_ERROR "embed_metallib.cmake requires -DINPUT_FILE=... -DOUTPUT_FILE=...")
endif()

if(NOT EXISTS "${INPUT_FILE}")
    message(FATAL_ERROR "Input metallib not found: ${INPUT_FILE}")
endif()

file(SIZE "${INPUT_FILE}" METALLIB_SIZE)

find_program(XXD_EXECUTABLE NAMES xxd PATHS /usr/bin /bin)
if(NOT XXD_EXECUTABLE)
    message(FATAL_ERROR "xxd tool not found; cannot embed ${INPUT_FILE}")
endif()

execute_process(
    COMMAND "${XXD_EXECUTABLE}" -i -c 16
    INPUT_FILE "${INPUT_FILE}"
    OUTPUT_VARIABLE HEX_BYTES
    RESULT_VARIABLE XXD_RC
)
if(NOT XXD_RC EQUAL 0)
    message(FATAL_ERROR "xxd failed to encode ${INPUT_FILE} (rc=${XXD_RC})")
endif()

get_filename_component(OUT_DIR "${OUTPUT_FILE}" DIRECTORY)
file(MAKE_DIRECTORY "${OUT_DIR}")

file(WRITE "${OUTPUT_FILE}"
"// Auto-generated from ax620a_kernels.metallib -- do not edit.\n"
"#include <cstddef>\n"
"#include <cstdint>\n\n"
"namespace axjoint::metal {\n\n"
"extern const std::uint8_t kEmbeddedMetallibData[] = {\n"
"${HEX_BYTES}\n"
"};\n\n"
"extern const std::size_t kEmbeddedMetallibSize = ${METALLIB_SIZE}u;\n\n"
"}  // namespace axjoint::metal\n"
)
