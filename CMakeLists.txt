# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 kojimako.

cmake_minimum_required(VERSION 3.20)

project(axjoint_emu LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

include(CheckCXXSourceCompiles)
find_package(Threads REQUIRED)

option(AXJOINT_ENABLE_METAL "Build and statically link the Apple Metal 4 backend when available" ON)
option(AXJOINT_BUILD_TESTS "Build the C++ unit tests and probe tools" ON)

function(axjoint_apply_strict_flags target_name)
    if(MSVC)
        target_compile_options(${target_name} PRIVATE /W4 /WX /fp:precise)
    else()
        target_compile_options(${target_name} PRIVATE
            -O2
            -Wall
            -Wextra
            -Wpedantic
            -Werror
            -Wconversion
            -Wno-sign-conversion
            -Wno-double-promotion
            -ffp-contract=off
            -fno-fast-math
            -fno-associative-math
            -fno-reciprocal-math
        )
    endif()
endfunction()

set(AXJOINT_CPU_SOURCES
    core/src/axir_model.cpp
    core/src/axir_asm.cpp
    core/src/axir_asm_nd.cpp
    core/src/axir_run.cpp
    core/src/axir_api.cpp
    core/src/kernels_conv.cpp
    core/src/kernels_conv_simd.cpp
    core/src/kernels_simd_dispatch.cpp
    core/src/kernels_ops.cpp
)

# --- Architecture-specific SIMD kernels (per-file ISA flags + runtime probe) -
set(AXJOINT_SIMD_SUMMARY "portable-scalar")
if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(arm64|aarch64|ARM64)$")
    list(APPEND AXJOINT_CPU_SOURCES
        core/src/kernels_arm64_pack.cpp
        core/src/kernels_arm64_ops.cpp
        core/src/kernels_conv_arm64_sme.cpp
    )
    set(AXJOINT_SME_TEST_CODE "
        #include <arm_sme.h>
        __arm_new(\"za\") __arm_locally_streaming
        void probe(const uint8_t* a, const int8_t* b, int32_t* out) {
            svbool_t pg = svptrue_b8();
            svzero_za();
            svusmopa_za32_u8_m(0, pg, pg, svld1_u8(pg, a), svld1_s8(pg, b));
            svst1_hor_za32(0, 0, svptrue_b32(), out);
        }
        int main() { return 0; }
    ")
    # armv8.5-a+sme2 enables streaming SVE2 + SME2 without emitting non-streaming
    # SVE instructions (which trap with SIGILL on Apple Silicon M4/M5).
    set(CMAKE_REQUIRED_FLAGS "-std=c++20 -march=armv8.5-a+sme2")
    check_cxx_source_compiles("${AXJOINT_SME_TEST_CODE}" AXJOINT_HAS_ARM64_SME2_V85)
    if(AXJOINT_HAS_ARM64_SME2_V85)
        set_source_files_properties(core/src/kernels_conv_arm64_sme.cpp PROPERTIES
            COMPILE_OPTIONS "-march=armv8.5-a+sme2"
        )
        set(AXJOINT_SIMD_SUMMARY "arm64-neon+sme2 (-march=armv8.5-a+sme2)")
    else()
        set(CMAKE_REQUIRED_FLAGS "-std=c++20 -mcpu=native")
        check_cxx_source_compiles("${AXJOINT_SME_TEST_CODE}" AXJOINT_HAS_ARM64_SME2_NATIVE)
        if(AXJOINT_HAS_ARM64_SME2_NATIVE)
            set_source_files_properties(core/src/kernels_conv_arm64_sme.cpp PROPERTIES
                COMPILE_OPTIONS "-mcpu=native"
            )
            set(AXJOINT_SIMD_SUMMARY "arm64-neon+sme2 (-mcpu=native)")
        else()
            set(AXJOINT_SIMD_SUMMARY "arm64-neon")
        endif()
    endif()
    set(CMAKE_REQUIRED_FLAGS "")
elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64)$")
    list(APPEND AXJOINT_CPU_SOURCES
        core/src/kernels_x86_pack.cpp
        core/src/kernels_x86_ops.cpp
        core/src/kernels_conv_x86_avx2.cpp
        core/src/kernels_conv_x86_avx512.cpp
    )
    set(AXJOINT_AVX2_TEST_CODE "
        #include <immintrin.h>
        int main() {
            __m256i v = _mm256_setzero_si256();
            return _mm256_extract_epi32(v, 0);
        }
    ")
    set(CMAKE_REQUIRED_FLAGS "-std=c++20 -mavx2")
    check_cxx_source_compiles("${AXJOINT_AVX2_TEST_CODE}" AXJOINT_HAS_X86_AVX2)
    if(AXJOINT_HAS_X86_AVX2)
        set_source_files_properties(
            core/src/kernels_x86_pack.cpp
            core/src/kernels_x86_ops.cpp
            core/src/kernels_conv_x86_avx2.cpp
            PROPERTIES COMPILE_OPTIONS "-mavx2"
        )
        set(AXJOINT_SIMD_SUMMARY "x86_64-avx2")
    endif()

    set(AXJOINT_AVX512_TEST_CODE "
        #include <immintrin.h>
        int main() {
            __m512i z = _mm512_setzero_si512();
            z = _mm512_dpbusd_epi32(z, z, z);
            return _mm_cvtsi128_si32(_mm512_castsi512_si128(z));
        }
    ")
    set(CMAKE_REQUIRED_FLAGS "-std=c++20 -mavx512f -mavx512bw -mavx512dq -mavx512vl -mavx512vnni")
    check_cxx_source_compiles("${AXJOINT_AVX512_TEST_CODE}" AXJOINT_HAS_X86_AVX512_VNNI)
    if(AXJOINT_HAS_X86_AVX512_VNNI)
        set_source_files_properties(core/src/kernels_conv_x86_avx512.cpp PROPERTIES
            COMPILE_OPTIONS "-mavx512f;-mavx512bw;-mavx512dq;-mavx512vl;-mavx512vnni"
        )
        set(AXJOINT_SIMD_SUMMARY "${AXJOINT_SIMD_SUMMARY}+avx512-vnni")
    endif()
    set(CMAKE_REQUIRED_FLAGS "")
endif()
message(STATUS "axjoint-emu: CPU SIMD kernels = ${AXJOINT_SIMD_SUMMARY}")

# Pure CPU C ABI object library (shared by the static engine and C ABI shared lib).
add_library(axjoint_cpu_objects OBJECT ${AXJOINT_CPU_SOURCES})
target_include_directories(axjoint_cpu_objects
    PUBLIC  "${CMAKE_CURRENT_LIST_DIR}/core/include"
    PRIVATE "${CMAKE_CURRENT_LIST_DIR}/core/src"
)
set_target_properties(axjoint_cpu_objects PROPERTIES POSITION_INDEPENDENT_CODE ON)
axjoint_apply_strict_flags(axjoint_cpu_objects)

# Apple Metal 4 backend (static in-process + optional C ABI dylib)
set(AXJOINT_METAL_ENABLED FALSE)
if(APPLE AND AXJOINT_ENABLE_METAL)
    execute_process(
        COMMAND xcrun -f metal
        OUTPUT_VARIABLE AXJOINT_METAL_COMPILER
        OUTPUT_STRIP_TRAILING_WHITESPACE
        RESULT_VARIABLE AXJOINT_METAL_COMPILER_RC
        ERROR_QUIET
    )
    execute_process(
        COMMAND xcrun -f metallib
        OUTPUT_VARIABLE AXJOINT_METALLIB_LINKER
        OUTPUT_STRIP_TRAILING_WHITESPACE
        RESULT_VARIABLE AXJOINT_METALLIB_LINKER_RC
        ERROR_QUIET
    )

    if(AXJOINT_METAL_COMPILER_RC EQUAL 0 AND AXJOINT_METALLIB_LINKER_RC EQUAL 0)
        # Probe whether the installed Metal compiler supports -std=metal4.0 + MPP.
        set(AXJOINT_METAL_PROBE_SRC "${CMAKE_CURRENT_BINARY_DIR}/metal4_probe.metal")
        set(AXJOINT_METAL_PROBE_AIR "${CMAKE_CURRENT_BINARY_DIR}/metal4_probe.air")
        file(WRITE "${AXJOINT_METAL_PROBE_SRC}"
            "#include <metal_stdlib>\n"
            "#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>\n"
            "kernel void probe() {}\n"
        )
        execute_process(
            COMMAND "${AXJOINT_METAL_COMPILER}" -std=metal4.0 -c
                    "${AXJOINT_METAL_PROBE_SRC}" -o "${AXJOINT_METAL_PROBE_AIR}"
            RESULT_VARIABLE AXJOINT_METAL4_PROBE_RC
            ERROR_QUIET OUTPUT_QUIET
        )
        file(REMOVE "${AXJOINT_METAL_PROBE_SRC}" "${AXJOINT_METAL_PROBE_AIR}")

        if(AXJOINT_METAL4_PROBE_RC EQUAL 0)
            enable_language(OBJCXX)

            set(AXJOINT_METAL_SOURCE "${CMAKE_CURRENT_LIST_DIR}/core/metal/ax620a_kernels.metal")
            set(AXJOINT_METAL_AIR "${CMAKE_CURRENT_BINARY_DIR}/ax620a_kernels.air")
            set(AXJOINT_METALLIB "${CMAKE_CURRENT_BINARY_DIR}/ax620a_kernels.metallib")
            set(AXJOINT_EMBEDDED_CPP "${CMAKE_CURRENT_BINARY_DIR}/generated/metal_kernels_embedded.cpp")

            add_custom_command(
                OUTPUT "${AXJOINT_METALLIB}"
                COMMAND "${AXJOINT_METAL_COMPILER}"
                        -std=metal4.0 -fno-fast-math -ffp-contract=off -O2
                        -c "${AXJOINT_METAL_SOURCE}" -o "${AXJOINT_METAL_AIR}"
                COMMAND "${AXJOINT_METALLIB_LINKER}"
                        "${AXJOINT_METAL_AIR}" -o "${AXJOINT_METALLIB}"
                COMMAND "${CMAKE_COMMAND}" -E remove -f "${AXJOINT_METAL_AIR}"
                DEPENDS "${AXJOINT_METAL_SOURCE}"
                COMMENT "Compiling AX620A Metal 4 kernels -> ax620a_kernels.metallib"
                VERBATIM
            )
            add_custom_command(
                OUTPUT "${AXJOINT_EMBEDDED_CPP}"
                COMMAND "${CMAKE_COMMAND}"
                        "-DINPUT_FILE=${AXJOINT_METALLIB}"
                        "-DOUTPUT_FILE=${AXJOINT_EMBEDDED_CPP}"
                        -P "${CMAKE_CURRENT_LIST_DIR}/core/metal/embed_metallib.cmake"
                DEPENDS "${AXJOINT_METALLIB}"
                        "${CMAKE_CURRENT_LIST_DIR}/core/metal/embed_metallib.cmake"
                COMMENT "Embedding ax620a_kernels.metallib -> metal_kernels_embedded.cpp"
                VERBATIM
            )
            add_custom_target(axjoint_metallib ALL
                DEPENDS "${AXJOINT_METALLIB}" "${AXJOINT_EMBEDDED_CPP}")

            add_library(axjoint_metal_static STATIC
                core/metal/metal_backend.mm
                "${AXJOINT_EMBEDDED_CPP}"
            )
            add_dependencies(axjoint_metal_static axjoint_metallib)
            target_include_directories(axjoint_metal_static
                PUBLIC  "${CMAKE_CURRENT_LIST_DIR}/core/include"
                PRIVATE "${CMAKE_CURRENT_LIST_DIR}/core/src"
            )
            set_source_files_properties(core/metal/metal_backend.mm PROPERTIES
                COMPILE_OPTIONS "-fobjc-arc;-O2;-Wall;-Wextra;-Werror;-Wno-unused-parameter;-Wno-unused-function;-ffp-contract=off;-fno-fast-math"
            )
            set_source_files_properties("${AXJOINT_EMBEDDED_CPP}" PROPERTIES
                COMPILE_OPTIONS "-O2;-Wall;-Wextra;-Werror;-ffp-contract=off;-fno-fast-math"
            )
            set_target_properties(axjoint_metal_static PROPERTIES
                POSITION_INDEPENDENT_CODE ON
                CXX_STANDARD 20
                CXX_STANDARD_REQUIRED ON
                OBJCXX_STANDARD 20
                OBJCXX_STANDARD_REQUIRED ON
            )
            target_link_libraries(axjoint_metal_static PUBLIC
                "-framework Metal"
                "-framework Foundation"
            )

            add_library(axjoint_metal SHARED core/metal/metal_c_api.cpp)
            target_include_directories(axjoint_metal
                PUBLIC  "${CMAKE_CURRENT_LIST_DIR}/core/include"
                PRIVATE "${CMAKE_CURRENT_LIST_DIR}/core/src"
            )
            target_link_libraries(axjoint_metal PRIVATE axjoint_metal_static)
            axjoint_apply_strict_flags(axjoint_metal)
            set_target_properties(axjoint_metal PROPERTIES POSITION_INDEPENDENT_CODE ON)

            set(AXJOINT_METAL_ENABLED TRUE)
            message(STATUS "axjoint-emu: Metal 4 static in-process backend enabled (embedded metallib)")
        else()
            message(STATUS "axjoint-emu: Metal 4 / MPP SDK not supported by host Xcode (CPU only)")
        endif()
    else()
        message(STATUS "axjoint-emu: Metal toolchain not found (CPU only)")
    endif()
endif()

# Unified static engine (CPU C ABI + C++ Runtime facade + optional static Metal 4).
add_library(axjoint_engine STATIC
    $<TARGET_OBJECTS:axjoint_cpu_objects>
    core/src/runtime_api.cpp
)
target_include_directories(axjoint_engine
    PUBLIC  "${CMAKE_CURRENT_LIST_DIR}/core/include"
    PRIVATE "${CMAKE_CURRENT_LIST_DIR}/core/src"
)
target_link_libraries(axjoint_engine PUBLIC Threads::Threads)
if(AXJOINT_METAL_ENABLED)
    target_compile_definitions(axjoint_engine PRIVATE AXJOINT_HAS_METAL=1)
    target_link_libraries(axjoint_engine PUBLIC axjoint_metal_static)
endif()
axjoint_apply_strict_flags(axjoint_engine)

# CPU-only C ABI shared library (`libaxjoint_cpu.{so,dylib}`).
add_library(axjoint_cpu SHARED $<TARGET_OBJECTS:axjoint_cpu_objects>)
target_include_directories(axjoint_cpu
    PUBLIC  "${CMAKE_CURRENT_LIST_DIR}/core/include"
    PRIVATE "${CMAKE_CURRENT_LIST_DIR}/core/src"
)
target_link_libraries(axjoint_cpu PUBLIC Threads::Threads)
axjoint_apply_strict_flags(axjoint_cpu)

if(AXJOINT_BUILD_TESTS)
    add_executable(axir_probe tools/axir_probe.cpp)
    target_include_directories(axir_probe PRIVATE "${CMAKE_CURRENT_LIST_DIR}/core/include")
    target_link_libraries(axir_probe PRIVATE axjoint_engine)
    axjoint_apply_strict_flags(axir_probe)

    if(EXISTS "${CMAKE_CURRENT_LIST_DIR}/tests/cpp_unit_test.cpp")
        add_executable(axjoint_cpp_test tests/cpp_unit_test.cpp)
        target_include_directories(axjoint_cpp_test PRIVATE "${CMAKE_CURRENT_LIST_DIR}/core/include")
        target_link_libraries(axjoint_cpp_test PRIVATE axjoint_engine)
        axjoint_apply_strict_flags(axjoint_cpp_test)
        enable_testing()
        add_test(NAME axjoint_cpp_test COMMAND axjoint_cpp_test)
    endif()

    if(AXJOINT_METAL_ENABLED)
        add_executable(axir_probe_metal tools/axir_probe.cpp)
        target_include_directories(axir_probe_metal PRIVATE "${CMAKE_CURRENT_LIST_DIR}/core/include")
        target_link_libraries(axir_probe_metal PRIVATE axjoint_metal)
        axjoint_apply_strict_flags(axir_probe_metal)
        set_target_properties(axir_probe_metal PROPERTIES
            BUILD_RPATH "${CMAKE_CURRENT_BINARY_DIR}"
        )
    endif()
endif()

message(STATUS "axjoint-emu: ${CMAKE_CXX_COMPILER_ID} ${CMAKE_CXX_COMPILER_VERSION} "
               "on ${CMAKE_SYSTEM_NAME} ${CMAKE_SYSTEM_PROCESSOR}")
