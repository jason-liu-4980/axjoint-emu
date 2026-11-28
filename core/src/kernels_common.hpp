// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 kojimako.

// Element-type helpers shared by every executor and kernel file.
//
// All arithmetic follows the deterministic IEEE-754 policy: no fused
// multiply-add, no fast-math, exact `float`/`double` widths and a single
// round-to-nearest-even step before integer quantisation (matching the
// `vrintn`/`_MM_FROUND_TO_NEAREST_INT` epilogues of the AX620A hardware contract).
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

#include "axjoint/axir_format.h"

namespace axjoint::detail {

// `_r`/`mode` values stored in `OpDesc::i[21]` (post-quantisation mode).
inline constexpr int kQuantModeU8 = 20;
inline constexpr int kQuantModeU16 = 23;
inline constexpr int kQuantModeF32 = 26;
// Internal runtime code for `OpDesc::i[21] == 23` with signed 16-bit flag (`OpDesc::l[0] & 1`).
inline constexpr int kQuantModeI16 = 230;

bool SimdCopyConvertU8ToF32(float* dst, const std::uint8_t* src,
                            std::size_t count);
bool SimdCopyConvertU16ToF32(float* dst, const std::uint16_t* src,
                             std::size_t count);
bool SimdFillScalarU16(std::uint16_t* dst, std::uint16_t value,
                       std::size_t count);
bool SimdFillScalarU32(std::uint32_t* dst, std::uint32_t value,
                       std::size_t count);

inline std::size_t DtypeBytes(std::uint32_t dtype) {
    return axir::DtypeBytes(dtype);
}

// IEEE-754 round-to-nearest-even, ties to even (default fenv rounding mode).
inline float RoundEvenF32(float value) { return std::nearbyint(value); }
inline double RoundEvenF64(double value) { return std::nearbyint(value); }

inline float ReadElemF32(const std::uint8_t* base, std::uint32_t src_dtype,
                         std::int64_t index) {
    if (src_dtype == axir::kDtypeF32) {
        return reinterpret_cast<const float*>(base)[index];
    }
    if (src_dtype == axir::kDtypeU8) {
        return static_cast<float>(base[index]);
    }
    return static_cast<float>(reinterpret_cast<const std::uint16_t*>(base)[index]);
}

inline void WriteElemFromBits(std::uint8_t* dst, std::uint32_t dst_dtype,
                              std::int64_t index, std::uint32_t bits) {
    if (dst_dtype == axir::kDtypeU8) {
        dst[index] = static_cast<std::uint8_t>(bits & 0xFFu);
    } else if (dst_dtype == axir::kDtypeU16) {
        reinterpret_cast<std::uint16_t*>(dst)[index] =
            static_cast<std::uint16_t>(bits & 0xFFFFu);
    } else {
        reinterpret_cast<std::uint32_t*>(dst)[index] = bits;
    }
}

inline void CopyConvert1d(std::uint8_t* dst, std::uint32_t dst_dtype,
                          const std::uint8_t* src, std::uint32_t src_dtype,
                          std::size_t count) {
    if (dst_dtype == src_dtype) {
        std::memcpy(dst, src, count * DtypeBytes(dst_dtype));
        return;
    }
    if (dst_dtype == axir::kDtypeF32 && src_dtype == axir::kDtypeU8) {
        float* out = reinterpret_cast<float*>(dst);
        if (SimdCopyConvertU8ToF32(out, src, count)) {
            return;
        }
        for (std::size_t i = 0; i < count; ++i) {
            out[i] = static_cast<float>(src[i]);
        }
        return;
    }
    if (dst_dtype == axir::kDtypeF32 && src_dtype == axir::kDtypeU16) {
        float* out = reinterpret_cast<float*>(dst);
        const std::uint16_t* in = reinterpret_cast<const std::uint16_t*>(src);
        if (SimdCopyConvertU16ToF32(out, in, count)) {
            return;
        }
        for (std::size_t i = 0; i < count; ++i) {
            out[i] = static_cast<float>(in[i]);
        }
        return;
    }
    for (std::size_t i = 0; i < count; ++i) {
        const float value = ReadElemF32(src, src_dtype, static_cast<std::int64_t>(i));
        if (dst_dtype == axir::kDtypeU8) {
            dst[i] = static_cast<std::uint8_t>(value);
        } else if (dst_dtype == axir::kDtypeU16) {
            reinterpret_cast<std::uint16_t*>(dst)[i] = static_cast<std::uint16_t>(value);
        } else {
            reinterpret_cast<float*>(dst)[i] = value;
        }
    }
}

inline void FillScalar1d(std::uint8_t* dst, std::uint32_t dst_dtype,
                         std::uint32_t bits, std::size_t count) {
    if (dst_dtype == axir::kDtypeU8) {
        std::memset(dst, static_cast<int>(bits & 0xFFu), count);
        return;
    }
    if (dst_dtype == axir::kDtypeU16) {
        const std::uint16_t value = static_cast<std::uint16_t>(bits & 0xFFFFu);
        std::uint16_t* out = reinterpret_cast<std::uint16_t*>(dst);
        if ((value & 0xFFu) == (value >> 8)) {
            std::memset(dst, static_cast<int>(value & 0xFFu), count * 2u);
            return;
        }
        if (SimdFillScalarU16(out, value, count)) {
            return;
        }
        for (std::size_t i = 0; i < count; ++i) {
            out[i] = value;
        }
        return;
    }
    std::uint32_t* out = reinterpret_cast<std::uint32_t*>(dst);
    if (SimdFillScalarU32(out, bits, count)) {
        return;
    }
    for (std::size_t i = 0; i < count; ++i) {
        out[i] = bits;
    }
}

// One quantised-store epilogue element (post-conv / DW / FMA output).
inline void StoreQuantized(std::uint8_t* dst, int quant_mode, float value,
                           float qmax) {
    if (quant_mode == kQuantModeU8) {
        float rounded = RoundEvenF32(value);
        if (!(rounded >= 0.0f)) {
            rounded = 0.0f;
        } else if (rounded > qmax) {
            rounded = qmax;
        }
        dst[0] = static_cast<std::uint8_t>(rounded);
        return;
    }
    if (quant_mode == kQuantModeU16) {
        float rounded = RoundEvenF32(value);
        if (!(rounded >= 0.0f)) {
            rounded = 0.0f;
        } else if (rounded > 65535.0f) {
            rounded = 65535.0f;
        }
        reinterpret_cast<std::uint16_t*>(dst)[0] = static_cast<std::uint16_t>(rounded);
        return;
    }
    if (quant_mode == kQuantModeI16) {
        float rounded = RoundEvenF32(value);
        if (std::isnan(rounded)) {
            rounded = 0.0f;
        } else if (rounded < -32768.0f) {
            rounded = -32768.0f;
        } else if (rounded > 32767.0f) {
            rounded = 32767.0f;
        }
        reinterpret_cast<std::int16_t*>(dst)[0] = static_cast<std::int16_t>(rounded);
        return;
    }
    reinterpret_cast<float*>(dst)[0] = value;
}

// `qmax` used by the u8/u16/f32 epilogues: (1 << out_bit) - 1.
inline float QuantMax(int out_bit) {
    return static_cast<float>((1 << out_bit) - 1);
}

}  // namespace axjoint::detail
