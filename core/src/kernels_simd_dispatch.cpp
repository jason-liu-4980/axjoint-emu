// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 kojimako.

// Runtime CPU ISA capability detection and SubIP SIMD dispatch wrappers:
//   * ARM64 Apple Silicon SME2/SVE2 + NEON (`arm64-sme2`)
//   * ARM64 NEON baseline (`arm64-neon`)
//   * x86_64 AVX-512 VNNI (`x86_64-avx512-vnni`)
//   * x86_64 AVX2 (`x86_64-avx2`)
//   * Portable scalar fallback (`portable-scalar`, ARM32 / generic targets)
//
#include "kernels_simd.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>

#include "kernels_common.hpp"
#include "worker_pool.hpp"

#if defined(__aarch64__) && defined(__APPLE__)
#include <sys/sysctl.h>
#elif defined(__aarch64__) && defined(__linux__)
#include <sys/auxv.h>
#endif

namespace axjoint::detail {
namespace {

bool ProbeArm64Sme() {
#if defined(__aarch64__)
    if (!Arm64SmeCompiled()) {
        return false;
    }
#if defined(__APPLE__)
    int has_sme = 0;
    std::size_t size = sizeof(has_sme);
    if (sysctlbyname("hw.optional.arm.FEAT_SME", &has_sme, &size, nullptr, 0) == 0 &&
        has_sme != 0) {
        return true;
    }
    return false;
#elif defined(__linux__)
    // Linux arm64 HWCAP2_SME = (1ULL << 23).
    const unsigned long hwcap2 = getauxval(AT_HWCAP2);
    return (hwcap2 & (1ul << 23)) != 0ul;
#else
    return false;
#endif
#else
    return false;
#endif
}

bool ProbeX86Avx2() {
#if defined(__x86_64__)
    if (!X86Avx2Compiled()) {
        return false;
    }
#if defined(__GNUC__) || defined(__clang__)
    __builtin_cpu_init();
    return __builtin_cpu_supports("avx2") != 0;
#else
    return false;
#endif
#else
    return false;
#endif
}

bool ProbeX86Avx512Vnni() {
#if defined(__x86_64__)
    if (!X86Avx512Compiled()) {
        return false;
    }
#if defined(__GNUC__) || defined(__clang__)
    __builtin_cpu_init();
    return __builtin_cpu_supports("avx512f") != 0 &&
           __builtin_cpu_supports("avx512bw") != 0 &&
           __builtin_cpu_supports("avx512dq") != 0 &&
           __builtin_cpu_supports("avx512vl") != 0 &&
           __builtin_cpu_supports("avx512vnni") != 0;
#else
    return false;
#endif
#else
    return false;
#endif
}


}  // namespace

bool CpuSupportsArm64Sme() {
    static const bool supported = ProbeArm64Sme();
    return supported;
}

bool CpuSupportsX86Avx2() {
    static const bool supported = ProbeX86Avx2();
    return supported;
}

bool CpuSupportsX86Avx512Vnni() {
    static const bool supported = ProbeX86Avx512Vnni();
    return supported;
}

const char* CpuBackendName() {
#if defined(__aarch64__)
    return CpuSupportsArm64Sme() ? "arm64-sme2" : "arm64-neon";
#elif defined(__x86_64__)
    if (CpuSupportsX86Avx512Vnni()) {
        return "x86_64-avx512-vnni";
    }
    if (CpuSupportsX86Avx2()) {
        return "x86_64-avx2";
    }
    return "portable-scalar";
#else
    return "portable-scalar";
#endif
}

bool SimdCopyConvertU8ToF32(float* dst, const std::uint8_t* src,
                            std::size_t count) {
#if defined(__aarch64__)
    Arm64CopyConvertU8ToF32(dst, src, count);
    return true;
#elif defined(__x86_64__)
    if (CpuSupportsX86Avx2()) {
        X86Avx2CopyConvertU8ToF32(dst, src, count);
        return true;
    }
    return false;
#else
    (void)dst;
    (void)src;
    (void)count;
    return false;
#endif
}

bool SimdCopyConvertU16ToF32(float* dst, const std::uint16_t* src,
                             std::size_t count) {
#if defined(__aarch64__)
    Arm64CopyConvertU16ToF32(dst, src, count);
    return true;
#elif defined(__x86_64__)
    if (CpuSupportsX86Avx2()) {
        X86Avx2CopyConvertU16ToF32(dst, src, count);
        return true;
    }
    return false;
#else
    (void)dst;
    (void)src;
    (void)count;
    return false;
#endif
}

bool SimdFillScalarU16(std::uint16_t* dst, std::uint16_t value,
                       std::size_t count) {
#if defined(__aarch64__)
    Arm64FillScalarU16(dst, value, count);
    return true;
#elif defined(__x86_64__)
    if (CpuSupportsX86Avx2()) {
        X86Avx2FillScalarU16(dst, value, count);
        return true;
    }
    return false;
#else
    (void)dst;
    (void)value;
    (void)count;
    return false;
#endif
}

bool SimdFillScalarU32(std::uint32_t* dst, std::uint32_t value,
                       std::size_t count) {
#if defined(__aarch64__)
    Arm64FillScalarU32(dst, value, count);
    return true;
#elif defined(__x86_64__)
    if (CpuSupportsX86Avx2()) {
        X86Avx2FillScalarU32(dst, value, count);
        return true;
    }
    return false;
#else
    (void)dst;
    (void)value;
    (void)count;
    return false;
#endif
}

bool SimdDepthwiseRowU8(const std::uint8_t* x_n, std::uint8_t* out_row,
                        const ConvGeometry& geometry, int oh,
                        const std::int8_t* weights, const std::int32_t* offset,
                        const float* scale, const float* bias,
                        std::uint8_t pad_value) {
#if defined(__aarch64__)
    Arm64DepthwiseRowU8(x_n, out_row, geometry, oh, weights, offset, scale,
                        bias, pad_value);
    return true;
#elif defined(__x86_64__)
    if (CpuSupportsX86Avx2()) {
        X86Avx2DepthwiseRowU8(x_n, out_row, geometry, oh, weights, offset,
                              scale, bias, pad_value);
        return true;
    }
    return false;
#else
    (void)x_n;
    (void)out_row;
    (void)geometry;
    (void)oh;
    (void)weights;
    (void)offset;
    (void)scale;
    (void)bias;
    (void)pad_value;
    return false;
#endif
}

bool SimdMaxPoolRowU8(const std::uint8_t* x_n, std::uint8_t* y_row,
                      int in_w, int channels, int oh, int out_w,
                      int pool_h, int pool_w) {
#if defined(__aarch64__)
    Arm64MaxPoolRowU8(x_n, y_row, in_w, channels, oh, out_w, pool_h, pool_w);
    return true;
#elif defined(__x86_64__)
    if (CpuSupportsX86Avx2()) {
        X86Avx2MaxPoolRowU8(x_n, y_row, in_w, channels, oh, out_w, pool_h,
                            pool_w);
        return true;
    }
    return false;
#else
    (void)x_n;
    (void)y_row;
    (void)in_w;
    (void)channels;
    (void)oh;
    (void)out_w;
    (void)pool_h;
    (void)pool_w;
    return false;
#endif
}

bool SimdYuvCcmRow(const std::uint8_t* y_row, const std::uint8_t* uv_row,
                   std::uint8_t* dst, int width, int chroma_format,
                   const std::int32_t matrix[4][3],
                   const std::int32_t offset[4]) {
#if defined(__aarch64__)
    Arm64YuvCcmRow(y_row, uv_row, dst, width, chroma_format, matrix, offset);
    return true;
#else
    (void)y_row;
    (void)uv_row;
    (void)dst;
    (void)width;
    (void)chroma_format;
    (void)matrix;
    (void)offset;
    return false;
#endif
}

bool SimdFmaBinop(int wire_op, float* dst, const float* src_a,
                  const float* src_b, bool b_scalar, float scalar_b,
                  int count) {
#if defined(__aarch64__)
    Arm64FmaBinop(wire_op, dst, src_a, src_b, b_scalar, scalar_b, count);
    return true;
#elif defined(__x86_64__)
    if (CpuSupportsX86Avx2()) {
        X86Avx2FmaBinop(wire_op, dst, src_a, src_b, b_scalar, scalar_b, count);
        return true;
    }
    return false;
#else
    (void)wire_op;
    (void)dst;
    (void)src_a;
    (void)src_b;
    (void)b_scalar;
    (void)scalar_b;
    (void)count;
    return false;
#endif
}

bool SimdFmaQuantizeU8(std::uint8_t* dst, const float* src, int count) {
#if defined(__aarch64__)
    Arm64FmaQuantizeU8(dst, src, count);
    return true;
#elif defined(__x86_64__)
    if (CpuSupportsX86Avx2()) {
        X86Avx2FmaQuantizeU8(dst, src, count);
        return true;
    }
    return false;
#else
    (void)dst;
    (void)src;
    (void)count;
    return false;
#endif
}

bool SimdFmaQuantizeU16(std::uint16_t* dst, const float* src, int count) {
#if defined(__aarch64__)
    Arm64FmaQuantizeU16(dst, src, count);
    return true;
#elif defined(__x86_64__)
    if (CpuSupportsX86Avx2()) {
        X86Avx2FmaQuantizeU16(dst, src, count);
        return true;
    }
    return false;
#else
    (void)dst;
    (void)src;
    (void)count;
    return false;
#endif
}

bool SimdPackU8ToU16(std::uint16_t* dst, const std::uint8_t* src,
                     std::size_t count, int mode) {
#if defined(__aarch64__)
    Arm64PackU8ToU16(dst, src, count, mode);
    return true;
#elif defined(__x86_64__)
    if (CpuSupportsX86Avx2()) {
        X86Avx2PackU8ToU16(dst, src, count, mode);
        return true;
    }
    return false;
#else
    (void)dst;
    (void)src;
    (void)count;
    (void)mode;
    return false;
#endif
}

bool SimdUnpackU16ToU8(std::uint8_t* dst, const std::uint16_t* src,
                       std::size_t count, int mode) {
#if defined(__aarch64__)
    Arm64UnpackU16ToU8(dst, src, count, mode);
    return true;
#else
    (void)dst;
    (void)src;
    (void)count;
    (void)mode;
    return false;
#endif
}


}  // namespace axjoint::detail
