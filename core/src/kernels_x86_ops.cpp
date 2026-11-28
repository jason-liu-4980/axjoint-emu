// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 kojimako.

// x86_64 AVX2 bit-exact SubIP & pooling kernels (depthwise conv, NHWC
// max-pool, FMA vector ops, PACK, and 1D conversions/fills).
//
// Compiled per-file with `-mavx2` on x86_64 and only entered after a runtime
// `CpuSupportsX86Avx2()` check.
//
#include "kernels_simd.hpp"

#if defined(__x86_64__)

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>

#include "kernels_common.hpp"
#include "kernels_quant_dispatch.hpp"

#if defined(__AVX2__)
#include <immintrin.h>

namespace axjoint::detail {
namespace {

inline float RoundEvenSse(float value) {
    const __m128 scalar = _mm_set_ss(value);
    return _mm_cvtss_f32(
        _mm_round_ss(scalar, scalar, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
}

}  // namespace


void X86Avx2DepthwiseRowU8(const std::uint8_t* x_n, std::uint8_t* out_row,
                           const ConvGeometry& geometry, int oh,
                           const std::int8_t* weights,
                           const std::int32_t* offset, const float* scale,
                           const float* bias, std::uint8_t pad_value) {
    const std::size_t out_bpe = static_cast<std::size_t>(geometry.out_bpe);
    const __m128i pad_vec = _mm_set1_epi8(static_cast<char>(pad_value));
    const __m256 vzero = _mm256_setzero_ps();
    const __m256 vqmax = _mm256_set1_ps(geometry.qmax);

    for (int ow = 0; ow < geometry.out_w; ++ow) {
        std::uint8_t* out_pixel =
            out_row + static_cast<std::size_t>(ow) * geometry.in_c * out_bpe;
        const int ih0 = oh * geometry.stride_h - geometry.pad_top;
        const int iw0 = ow * geometry.stride_w - geometry.pad_left;

        for (int c_base = 0; c_base < geometry.in_c; c_base += 16) {
            const int lanes = std::min(16, geometry.in_c - c_base);
            __m256i acc_lo = _mm256_setzero_si256();
            __m256i acc_hi = _mm256_setzero_si256();
            for (int dy = 0; dy < geometry.kernel_h; ++dy) {
                const int ih = ih0 + dy;
                const bool row_ok = (ih >= 0 && ih < geometry.in_h);
                for (int dx = 0; dx < geometry.kernel_w; ++dx) {
                    const int iw = iw0 + dx;
                    __m128i xv;
                    if (row_ok && iw >= 0 && iw < geometry.in_w) {
                        const std::uint8_t* xp =
                            x_n +
                            (static_cast<std::size_t>(ih) * geometry.in_w + iw) *
                                geometry.in_c +
                            c_base;
                        if (lanes == 16) {
                            xv = _mm_loadu_si128(
                                reinterpret_cast<const __m128i*>(xp));
                        } else {
                            std::uint8_t tail[16] = {};
                            std::memcpy(tail, xp, static_cast<std::size_t>(lanes));
                            xv = _mm_loadu_si128(
                                reinterpret_cast<const __m128i*>(tail));
                        }
                    } else {
                        xv = pad_vec;
                    }
                    const __m128i wv = _mm_loadu_si128(
                        reinterpret_cast<const __m128i*>(
                            weights +
                            static_cast<std::size_t>(dy * geometry.kernel_w + dx) *
                                geometry.channel_pad16 +
                            c_base));
                    const __m256i x16 = _mm256_cvtepu8_epi16(xv);
                    const __m256i w16 = _mm256_cvtepi8_epi16(wv);
                    const __m256i x_l32 =
                        _mm256_cvtepi16_epi32(_mm256_castsi256_si128(x16));
                    const __m256i w_l32 =
                        _mm256_cvtepi16_epi32(_mm256_castsi256_si128(w16));
                    const __m256i x_h32 =
                        _mm256_cvtepi16_epi32(_mm256_extracti128_si256(x16, 1));
                    const __m256i w_h32 =
                        _mm256_cvtepi16_epi32(_mm256_extracti128_si256(w16, 1));
                    acc_lo = _mm256_add_epi32(acc_lo, _mm256_mullo_epi32(x_l32, w_l32));
                    acc_hi = _mm256_add_epi32(acc_hi, _mm256_mullo_epi32(x_h32, w_h32));
                }
            }

            auto store8 = [&](__m256i acc, int ch_off, int rem8) {
                if (rem8 <= 0) {
                    return;
                }
                const __m256i ah = _mm256_add_epi32(
                    _mm256_slli_epi32(acc, 1),
                    _mm256_loadu_si256(
                        reinterpret_cast<const __m256i*>(offset + ch_off)));
                const __m256 yf = _mm256_add_ps(
                    _mm256_mul_ps(_mm256_cvtepi32_ps(ah),
                                  _mm256_loadu_ps(scale + ch_off)),
                    _mm256_loadu_ps(bias + ch_off));
                std::uint8_t* dst =
                    out_pixel + static_cast<std::size_t>(ch_off) * out_bpe;
                if (geometry.quant_mode == kQuantModeU8) {
                    const __m256 yr = _mm256_min_ps(
                        _mm256_max_ps(
                            _mm256_round_ps(yf, _MM_FROUND_TO_NEAREST_INT |
                                                    _MM_FROUND_NO_EXC),
                            vzero),
                        vqmax);
                    const __m256i yi = _mm256_cvtps_epi32(yr);
                    const __m128i p16 =
                        _mm_packus_epi32(_mm256_castsi256_si128(yi),
                                         _mm256_extracti128_si256(yi, 1));
                    const __m128i p8 = _mm_packus_epi16(p16, p16);
                    if (rem8 >= 8) {
                        _mm_storel_epi64(reinterpret_cast<__m128i*>(dst), p8);
                    } else {
                        const std::uint64_t packed =
                            static_cast<std::uint64_t>(_mm_cvtsi128_si64(p8));
                        std::memcpy(dst, &packed, static_cast<std::size_t>(rem8));
                    }
                } else if (geometry.quant_mode == kQuantModeU16) {
                    const __m256 yr = _mm256_min_ps(
                        _mm256_max_ps(
                            _mm256_round_ps(yf, _MM_FROUND_TO_NEAREST_INT |
                                                    _MM_FROUND_NO_EXC),
                            vzero),
                        _mm256_set1_ps(65535.0f));
                    const __m256i yi = _mm256_cvtps_epi32(yr);
                    const __m128i p16 =
                        _mm_packus_epi32(_mm256_castsi256_si128(yi),
                                         _mm256_extracti128_si256(yi, 1));
                    if (rem8 >= 8) {
                        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst), p16);
                    } else {
                        alignas(16) std::uint16_t tail[8];
                        _mm_store_si128(reinterpret_cast<__m128i*>(tail), p16);
                        std::memcpy(dst, tail, static_cast<std::size_t>(rem8) * 2u);
                    }
                } else if (geometry.quant_mode == kQuantModeI16) {
                    const __m256 yr = _mm256_min_ps(
                        _mm256_max_ps(
                            _mm256_round_ps(yf, _MM_FROUND_TO_NEAREST_INT |
                                                    _MM_FROUND_NO_EXC),
                            _mm256_set1_ps(-32768.0f)),
                        _mm256_set1_ps(32767.0f));
                    const __m256i yi = _mm256_cvtps_epi32(yr);
                    const __m128i p16 =
                        _mm_packs_epi32(_mm256_castsi256_si128(yi),
                                        _mm256_extracti128_si256(yi, 1));
                    if (rem8 >= 8) {
                        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst), p16);
                    } else {
                        alignas(16) std::int16_t tail[8];
                        _mm_store_si128(reinterpret_cast<__m128i*>(tail), p16);
                        std::memcpy(dst, tail, static_cast<std::size_t>(rem8) * 2u);
                    }
                } else {
                    if (rem8 >= 8) {
                        _mm256_storeu_ps(reinterpret_cast<float*>(dst), yf);
                    } else {
                        alignas(32) float tail[8];
                        _mm256_store_ps(tail, yf);
                        std::memcpy(dst, tail, static_cast<std::size_t>(rem8) * 4u);
                    }
                }
            };
            store8(acc_lo, c_base, std::min(8, lanes));
            store8(acc_hi, c_base + 8, std::min(8, lanes - 8));
        }
    }
}

void X86Avx2MaxPoolRowU8(const std::uint8_t* x_n, std::uint8_t* y_row,
                         int in_w, int channels, int oh, int out_w,
                         int pool_h, int pool_w) {
    if (pool_h == 2 && pool_w == 2) {
        const std::uint8_t* row0 =
            x_n + static_cast<std::size_t>(2 * oh) * in_w * channels;
        const std::uint8_t* row1 =
            x_n + static_cast<std::size_t>(2 * oh + 1) * in_w * channels;
        for (int ow = 0; ow < out_w; ++ow) {
            const std::uint8_t* p00 =
                row0 + static_cast<std::size_t>(2 * ow) * channels;
            const std::uint8_t* p01 = p00 + channels;
            const std::uint8_t* p10 =
                row1 + static_cast<std::size_t>(2 * ow) * channels;
            const std::uint8_t* p11 = p10 + channels;
            std::uint8_t* dst = y_row + static_cast<std::size_t>(ow) * channels;
            int c = 0;
            for (; c + 32 <= channels; c += 32) {
                const __m256i m0 = _mm256_max_epu8(
                    _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p00 + c)),
                    _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p01 + c)));
                const __m256i m1 = _mm256_max_epu8(
                    _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p10 + c)),
                    _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p11 + c)));
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + c),
                                    _mm256_max_epu8(m0, m1));
            }
            for (; c < channels; ++c) {
                dst[c] = std::max(std::max(p00[c], p01[c]),
                                  std::max(p10[c], p11[c]));
            }
        }
    } else {
        for (int ow = 0; ow < out_w; ++ow) {
            std::uint8_t* dst = y_row + static_cast<std::size_t>(ow) * channels;
            std::memset(dst, 0, static_cast<std::size_t>(channels));
            for (int dy = 0; dy < pool_h; ++dy) {
                const std::uint8_t* x_row =
                    x_n + static_cast<std::size_t>(oh * pool_h + dy) * in_w *
                              channels;
                for (int dx = 0; dx < pool_w; ++dx) {
                    const std::uint8_t* src =
                        x_row + static_cast<std::size_t>(ow * pool_w + dx) *
                                    channels;
                    int c = 0;
                    for (; c + 32 <= channels; c += 32) {
                        _mm256_storeu_si256(
                            reinterpret_cast<__m256i*>(dst + c),
                            _mm256_max_epu8(
                                _mm256_loadu_si256(
                                    reinterpret_cast<const __m256i*>(dst + c)),
                                _mm256_loadu_si256(
                                    reinterpret_cast<const __m256i*>(src + c))));
                    }
                    for (; c < channels; ++c) {
                        if (src[c] > dst[c]) {
                            dst[c] = src[c];
                        }
                    }
                }
            }
        }
    }
}

void X86Avx2FmaBinop(int wire_op, float* dst, const float* src_a,
                     const float* src_b, bool b_scalar, float scalar_b,
                     int count) {
    int i = 0;
    if (!b_scalar) {
        if (wire_op == 6) {
            for (; i + 8 <= count; i += 8) {
                _mm256_storeu_ps(dst + i,
                                 _mm256_add_ps(_mm256_loadu_ps(src_a + i),
                                               _mm256_loadu_ps(src_b + i)));
            }
            for (; i < count; ++i) {
                dst[i] = src_a[i] + src_b[i];
            }
        } else if (wire_op == 7) {
            for (; i + 8 <= count; i += 8) {
                _mm256_storeu_ps(dst + i,
                                 _mm256_sub_ps(_mm256_loadu_ps(src_a + i),
                                               _mm256_loadu_ps(src_b + i)));
            }
            for (; i < count; ++i) {
                dst[i] = src_a[i] - src_b[i];
            }
        } else if (wire_op == 11) {
            for (; i + 8 <= count; i += 8) {
                _mm256_storeu_ps(dst + i,
                                 _mm256_mul_ps(_mm256_loadu_ps(src_a + i),
                                               _mm256_loadu_ps(src_b + i)));
            }
            for (; i < count; ++i) {
                dst[i] = src_a[i] * src_b[i];
            }
        } else {
            for (; i + 8 <= count; i += 8) {
                _mm256_storeu_ps(dst + i,
                                 _mm256_div_ps(_mm256_loadu_ps(src_a + i),
                                               _mm256_loadu_ps(src_b + i)));
            }
            for (; i < count; ++i) {
                dst[i] = src_a[i] / src_b[i];
            }
        }
    } else {
        const __m256 vc = _mm256_set1_ps(scalar_b);
        if (wire_op == 6) {
            for (; i + 8 <= count; i += 8) {
                _mm256_storeu_ps(dst + i,
                                 _mm256_add_ps(_mm256_loadu_ps(src_a + i), vc));
            }
            for (; i < count; ++i) {
                dst[i] = src_a[i] + scalar_b;
            }
        } else if (wire_op == 7) {
            for (; i + 8 <= count; i += 8) {
                _mm256_storeu_ps(dst + i,
                                 _mm256_sub_ps(_mm256_loadu_ps(src_a + i), vc));
            }
            for (; i < count; ++i) {
                dst[i] = src_a[i] - scalar_b;
            }
        } else if (wire_op == 11) {
            for (; i + 8 <= count; i += 8) {
                _mm256_storeu_ps(dst + i,
                                 _mm256_mul_ps(_mm256_loadu_ps(src_a + i), vc));
            }
            for (; i < count; ++i) {
                dst[i] = src_a[i] * scalar_b;
            }
        } else {
            for (; i + 8 <= count; i += 8) {
                _mm256_storeu_ps(dst + i,
                                 _mm256_div_ps(_mm256_loadu_ps(src_a + i), vc));
            }
            for (; i < count; ++i) {
                dst[i] = src_a[i] / scalar_b;
            }
        }
    }
}

void X86Avx2FmaQuantizeU8(std::uint8_t* dst, const float* src, int count) {
    const __m256 vzero = _mm256_setzero_ps();
    const __m256 vmax = _mm256_set1_ps(255.0f);
    int i = 0;
    for (; i + 8 <= count; i += 8) {
        const __m256 yr = _mm256_min_ps(
            _mm256_max_ps(
                _mm256_round_ps(_mm256_loadu_ps(src + i),
                                _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC),
                vzero),
            vmax);
        const __m256i yi = _mm256_cvtps_epi32(yr);
        const __m128i p16 =
            _mm_packus_epi32(_mm256_castsi256_si128(yi),
                             _mm256_extracti128_si256(yi, 1));
        _mm_storel_epi64(reinterpret_cast<__m128i*>(dst + i),
                         _mm_packus_epi16(p16, p16));
    }
    for (; i < count; ++i) {
        float rounded = RoundEvenSse(src[i]);
        if (std::isnan(rounded) || rounded < 0.0f) {
            rounded = 0.0f;
        } else if (rounded > 255.0f) {
            rounded = 255.0f;
        }
        dst[i] = static_cast<std::uint8_t>(rounded);
    }
}

void X86Avx2FmaQuantizeU16(std::uint16_t* dst, const float* src, int count) {
    const __m256 vzero = _mm256_setzero_ps();
    const __m256 vmax = _mm256_set1_ps(65535.0f);
    int i = 0;
    for (; i + 8 <= count; i += 8) {
        const __m256 yr = _mm256_min_ps(
            _mm256_max_ps(
                _mm256_round_ps(_mm256_loadu_ps(src + i),
                                _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC),
                vzero),
            vmax);
        const __m256i yi = _mm256_cvtps_epi32(yr);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i),
                         _mm_packus_epi32(_mm256_castsi256_si128(yi),
                                          _mm256_extracti128_si256(yi, 1)));
    }
    for (; i < count; ++i) {
        float rounded = RoundEvenSse(src[i]);
        if (std::isnan(rounded) || rounded < 0.0f) {
            rounded = 0.0f;
        } else if (rounded > 65535.0f) {
            rounded = 65535.0f;
        }
        dst[i] = static_cast<std::uint16_t>(rounded);
    }
}

void X86Avx2PackU8ToU16(std::uint16_t* dst, const std::uint8_t* src,
                        std::size_t count, int mode) {
    std::size_t i = 0u;
    if (mode == 0) {
        for (; i + 16u <= count; i += 16u) {
            const __m256i widened = _mm256_cvtepu8_epi16(
                _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i)));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i),
                                _mm256_slli_epi16(widened, 8));
        }
        for (; i < count; ++i) {
            dst[i] = static_cast<std::uint16_t>(
                static_cast<std::uint16_t>(src[i]) << 8);
        }
    } else {
        for (; i + 16u <= count; i += 16u) {
            _mm256_storeu_si256(
                reinterpret_cast<__m256i*>(dst + i),
                _mm256_cvtepu8_epi16(
                    _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i))));
        }
        for (; i < count; ++i) {
            dst[i] = static_cast<std::uint16_t>(src[i]);
        }
    }
}

void X86Avx2CopyConvertU8ToF32(float* dst, const std::uint8_t* src,
                               std::size_t count) {
    std::size_t i = 0u;
    for (; i + 8u <= count; i += 8u) {
        const __m128i b8 =
            _mm_loadl_epi64(reinterpret_cast<const __m128i*>(src + i));
        _mm256_storeu_ps(dst + i, _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(b8)));
    }
    for (; i < count; ++i) {
        dst[i] = static_cast<float>(src[i]);
    }
}

void X86Avx2CopyConvertU16ToF32(float* dst, const std::uint16_t* src,
                                std::size_t count) {
    std::size_t i = 0u;
    for (; i + 8u <= count; i += 8u) {
        const __m128i words =
            _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i));
        _mm256_storeu_ps(dst + i,
                         _mm256_cvtepi32_ps(_mm256_cvtepu16_epi32(words)));
    }
    for (; i < count; ++i) {
        dst[i] = static_cast<float>(src[i]);
    }
}

void X86Avx2FillScalarU16(std::uint16_t* dst, std::uint16_t value,
                          std::size_t count) {
    const __m256i pattern = _mm256_set1_epi16(static_cast<short>(value));
    std::size_t i = 0u;
    for (; i + 16u <= count; i += 16u) {
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i), pattern);
    }
    for (; i < count; ++i) {
        dst[i] = value;
    }
}

void X86Avx2FillScalarU32(std::uint32_t* dst, std::uint32_t value,
                          std::size_t count) {
    const __m256i pattern = _mm256_set1_epi32(static_cast<int>(value));
    std::size_t i = 0u;
    for (; i + 8u <= count; i += 8u) {
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i), pattern);
    }
    for (; i < count; ++i) {
        dst[i] = value;
    }
}

}  // namespace axjoint::detail

#else  // !defined(__AVX2__)

namespace axjoint::detail {

AXJOINT_DEFINE_UNSUPPORTED_KERNEL(void, X86Avx2DepthwiseRowU8,
                                  const std::uint8_t*, std::uint8_t*,
                                  const ConvGeometry&, int, const std::int8_t*,
                                  const std::int32_t*, const float*,
                                  const float*, std::uint8_t)
AXJOINT_DEFINE_UNSUPPORTED_KERNEL(void, X86Avx2MaxPoolRowU8, std::uint8_t*,
                                  std::uint8_t*, int, int, int, int, int, int)
AXJOINT_DEFINE_UNSUPPORTED_KERNEL(void, X86Avx2FmaBinop, int, float*,
                                  const float*, const float*, bool, float, int)
AXJOINT_DEFINE_UNSUPPORTED_KERNEL(void, X86Avx2FmaQuantizeU8, std::uint8_t*,
                                  const float*, int)
AXJOINT_DEFINE_UNSUPPORTED_KERNEL(void, X86Avx2FmaQuantizeU16, std::uint16_t*,
                                  const float*, int)
AXJOINT_DEFINE_UNSUPPORTED_KERNEL(void, X86Avx2PackU8ToU16, std::uint16_t*,
                                  const std::uint8_t*, std::size_t, int)
AXJOINT_DEFINE_UNSUPPORTED_KERNEL(void, X86Avx2CopyConvertU8ToF32, float*,
                                  const std::uint8_t*, std::size_t)
AXJOINT_DEFINE_UNSUPPORTED_KERNEL(void, X86Avx2CopyConvertU16ToF32, float*,
                                  const std::uint16_t*, std::size_t)
AXJOINT_DEFINE_UNSUPPORTED_KERNEL(void, X86Avx2FillScalarU16, std::uint16_t*,
                                  std::uint16_t, std::size_t)
AXJOINT_DEFINE_UNSUPPORTED_KERNEL(void, X86Avx2FillScalarU32, std::uint32_t*,
                                  std::uint32_t, std::size_t)

}  // namespace axjoint::detail

#endif  // defined(__AVX2__)
#endif  // defined(__x86_64__)
