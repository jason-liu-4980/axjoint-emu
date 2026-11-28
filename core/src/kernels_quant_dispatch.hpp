// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 kojimako.

// Shared post-quantisation dispatch ladders and unsupported-ISA stub
// scaffolding for the per-ISA convolution / packing microkernels.
//
// The ladders only map the runtime quantisation code (`OpDesc::i[21]`) onto a
// compile-time kernel instantiation; they never reorder, merge or rewrite the
// SIMD arithmetic inside `kernel<Mode>(...)`.  The two ladder shapes match the
// three-way `if` chains used by the AX620A runtime exactly:
//
//   AXJOINT_DISPATCH_U8_U16_F32 : u8 -> u16 -> f32 (default)
//   AXJOINT_DISPATCH_U16_F32_U8 : u16 -> f32 -> u8 (default)
//
#pragma once

#include <cstdlib>

#include "kernels_common.hpp"

// Dispatch a templated microkernel on the runtime post-quantisation mode.
#define AXJOINT_DISPATCH_U8_U16_F32(kernel, ...)      \
    do {                                              \
        if (quant_mode == kQuantModeU8) {             \
            kernel<kQuantModeU8>(__VA_ARGS__);        \
        } else if (quant_mode == kQuantModeU16) {     \
            kernel<kQuantModeU16>(__VA_ARGS__);       \
        } else if (quant_mode == kQuantModeI16) {     \
            kernel<kQuantModeI16>(__VA_ARGS__);       \
        } else {                                      \
            kernel<kQuantModeF32>(__VA_ARGS__);       \
        }                                             \
    } while (false)

#define AXJOINT_DISPATCH_U16_F32_U8(kernel, ...)      \
    do {                                              \
        if (quant_mode == kQuantModeU16) {            \
            kernel<kQuantModeU16>(__VA_ARGS__);       \
        } else if (quant_mode == kQuantModeI16) {     \
            kernel<kQuantModeI16>(__VA_ARGS__);       \
        } else if (quant_mode == kQuantModeF32) {     \
            kernel<kQuantModeF32>(__VA_ARGS__);       \
        } else {                                      \
            kernel<kQuantModeU8>(__VA_ARGS__);        \
        }                                             \
    } while (false)

// Define the four convolution entry points of an ISA backend that the host
// compiler did not enable.  They are never reachable: the runtime probe
// (`*Compiled()` / `CpuSupports*`) keeps the dispatcher on the scalar path.
#define AXJOINT_DEFINE_UNSUPPORTED_CONV_KERNELS(prefix)                      \
    void prefix##Conv3x3StripU8(int, int, int, int, int, int,                \
                                const std::uint8_t* const*,                  \
                                const std::int8_t*, const std::int32_t*,     \
                                const float*, const float*, std::uint8_t*,   \
                                int, float) {                                \
        std::abort();                                                        \
    }                                                                        \
    void prefix##GemmPackedU8(int, int, int, int, const std::uint8_t*,       \
                              const std::int8_t*, const std::int32_t*,       \
                              const float*, const float*, std::uint8_t*,     \
                              int, float) {                                  \
        std::abort();                                                        \
    }                                                                        \
    void prefix##Conv3x3RowU16(int, int, int, int, int,                      \
                               const std::uint8_t*, const std::uint8_t*,     \
                               const std::uint8_t*, const std::uint8_t*,     \
                               const std::uint8_t*, const std::uint8_t*,     \
                               const std::int8_t*, const std::int64_t*,      \
                               const float*, const float*, std::uint8_t*,    \
                               int, float) {                                 \
        std::abort();                                                        \
    }                                                                        \
    void prefix##GemmPackedU16(int, int, int, int, const std::uint8_t*,      \
                               const std::uint8_t*, const std::int8_t*,      \
                               const std::int64_t*, const float*,            \
                               const float*, std::uint8_t*, int, float) {    \
        std::abort();                                                        \
    }

// Define one unreachable kernel stub with its exact public signature.
#define AXJOINT_DEFINE_UNSUPPORTED_KERNEL(return_type, name, ...) \
    return_type name(__VA_ARGS__) { std::abort(); }
