// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 kojimako.

// x86_64 Pure AVX2 convolution microkernels (3x3 row-T strip + packed GEMM,
// u8 and u16 hi/lo split).
//
// Uses `cvtepu8_epi16` + `cvtepi8_epi16` + `madd_epi16` for exact zero-overflow
// INT32 accumulation without AVX-512. Compiled per-file with `-mavx2`.
//
#include "kernels_simd.hpp"

#if defined(__x86_64__)

#include <algorithm>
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

inline __m256i Avx2ReducePairTo8(__m256i acc0, __m256i acc1) {
    const __m256i horiz = _mm256_hadd_epi32(acc0, acc1);
    const __m256i perm = _mm256_setr_epi32(0, 1, 4, 5, 2, 3, 6, 7);
    return _mm256_permutevar8x32_epi32(horiz, perm);
}

template <int kQuantMode>
inline void Avx2Epilogue8(__m256i acc, __m256i voff, __m256 vsc, __m256 vbi,
                          __m256 vzero, __m256 vqmax, int rem,
                          std::uint8_t* dst) {
    const __m256i ah = _mm256_add_epi32(_mm256_slli_epi32(acc, 1), voff);
    const __m256 af = _mm256_cvtepi32_ps(ah);
    const __m256 yf = _mm256_add_ps(_mm256_mul_ps(af, vsc), vbi);
    if constexpr (kQuantMode == kQuantModeU8) {
        __m256 yr =
            _mm256_round_ps(yf, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        yr = _mm256_min_ps(_mm256_max_ps(yr, vzero), vqmax);
        const __m256i yi = _mm256_cvtps_epi32(yr);
        const __m128i p16 =
            _mm_packus_epi32(_mm256_castsi256_si128(yi),
                             _mm256_extracti128_si256(yi, 1));
        const __m128i p8 = _mm_packus_epi16(p16, p16);
        if (rem >= 8) {
            _mm_storel_epi64(reinterpret_cast<__m128i*>(dst), p8);
        } else {
            const std::uint64_t packed =
                static_cast<std::uint64_t>(_mm_cvtsi128_si64(p8));
            std::memcpy(dst, &packed, static_cast<std::size_t>(rem));
        }
    } else if constexpr (kQuantMode == kQuantModeU16) {
        __m256 yr =
            _mm256_round_ps(yf, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        yr = _mm256_min_ps(_mm256_max_ps(yr, vzero), _mm256_set1_ps(65535.0f));
        const __m256i yi = _mm256_cvtps_epi32(yr);
        const __m128i p16 =
            _mm_packus_epi32(_mm256_castsi256_si128(yi),
                             _mm256_extracti128_si256(yi, 1));
        if (rem >= 8) {
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dst), p16);
        } else {
            alignas(16) std::uint16_t tail[8];
            _mm_store_si128(reinterpret_cast<__m128i*>(tail), p16);
            std::memcpy(dst, tail, static_cast<std::size_t>(rem) * 2u);
        }
    } else if constexpr (kQuantMode == kQuantModeI16) {
        __m256 yr =
            _mm256_round_ps(yf, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        yr = _mm256_min_ps(_mm256_max_ps(yr, _mm256_set1_ps(-32768.0f)),
                           _mm256_set1_ps(32767.0f));
        const __m256i yi = _mm256_cvtps_epi32(yr);
        const __m128i p16 =
            _mm_packs_epi32(_mm256_castsi256_si128(yi),
                            _mm256_extracti128_si256(yi, 1));
        if (rem >= 8) {
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dst), p16);
        } else {
            alignas(16) std::int16_t tail[8];
            _mm_store_si128(reinterpret_cast<__m128i*>(tail), p16);
            std::memcpy(dst, tail, static_cast<std::size_t>(rem) * 2u);
        }
    } else {
        if (rem >= 8) {
            _mm256_storeu_ps(reinterpret_cast<float*>(dst), yf);
        } else {
            alignas(32) float tail[8];
            _mm256_store_ps(tail, yf);
            std::memcpy(dst, tail, static_cast<std::size_t>(rem) * 4u);
        }
    }
}

template <int kQuantMode>
inline void Avx2Epilogue8U16(__m256i hi8, __m256i lo8,
                             const std::int64_t* off_g, const float* sc_g,
                             const float* bi_g, float qmax, int rem,
                             std::uint8_t* dst) {
    alignas(32) std::int32_t hi_arr[8];
    alignas(32) std::int32_t lo_arr[8];
    _mm256_store_si256(reinterpret_cast<__m256i*>(hi_arr), hi8);
    _mm256_store_si256(reinterpret_cast<__m256i*>(lo_arr), lo8);
    for (int lane = 0; lane < rem; ++lane) {
        const std::int64_t combined =
            (static_cast<std::int64_t>(hi_arr[lane]) << 8) +
            static_cast<std::int64_t>(lo_arr[lane]);
        const float af = static_cast<float>(2 * combined + off_g[lane]);
        const float yf = af * sc_g[lane] + bi_g[lane];
        if constexpr (kQuantMode == kQuantModeU8) {
            float rounded = RoundEvenSse(yf);
            if (!(rounded >= 0.0f)) {
                rounded = 0.0f;
            } else if (rounded > qmax) {
                rounded = qmax;
            }
            dst[lane] = static_cast<std::uint8_t>(rounded);
        } else if constexpr (kQuantMode == kQuantModeU16) {
            float rounded = RoundEvenSse(yf);
            if (!(rounded >= 0.0f)) {
                rounded = 0.0f;
            } else if (rounded > 65535.0f) {
                rounded = 65535.0f;
            }
            reinterpret_cast<std::uint16_t*>(dst)[lane] =
                static_cast<std::uint16_t>(rounded);
        } else if constexpr (kQuantMode == kQuantModeI16) {
            float rounded = RoundEvenSse(yf);
            if (!(rounded >= -32768.0f)) {
                rounded = (rounded < -32768.0f) ? -32768.0f : 0.0f;
            } else if (rounded > 32767.0f) {
                rounded = 32767.0f;
            }
            reinterpret_cast<std::int16_t*>(dst)[lane] =
                static_cast<std::int16_t>(rounded);
        } else {
            reinterpret_cast<float*>(dst)[lane] = yf;
        }
    }
}

template <int kQuantMode>
void Avx2Conv3x3StripU8Impl(int strip_rows, int pre_ow, int oc_g, int k4_c,
                            int width_stride,
                            const std::uint8_t* const* row_ptrs,
                            const std::int8_t* b_pack_g,
                            const std::int32_t* off_g, const float* sc_g,
                            const float* bi_g, std::uint8_t* out_strip_g,
                            int out_ch_total, float qmax) {
    const std::size_t out_bpe =
        (kQuantMode == kQuantModeU8)
            ? 1u
            : ((kQuantMode == kQuantModeU16 || kQuantMode == kQuantModeI16) ? 2u : 4u);
    const std::size_t row_stride_b = static_cast<std::size_t>(out_ch_total) * out_bpe;
    const std::size_t out_line_b = static_cast<std::size_t>(pre_ow) * row_stride_b;
    const std::size_t panel_bytes = static_cast<std::size_t>(9 * k4_c) * 64u;
    const std::size_t w_stride_b = static_cast<std::size_t>(width_stride) * 4u;
    const __m256 vzero = _mm256_setzero_ps();
    const __m256 vqmax = _mm256_set1_ps(qmax);

    for (int sr = 0; sr < strip_rows; ++sr) {
        const std::uint8_t* rows[3] = {row_ptrs[sr], row_ptrs[sr + 1],
                                       row_ptrs[sr + 2]};
        std::uint8_t* out_row_g =
            out_strip_g + static_cast<std::size_t>(sr) * out_line_b;

        for (int oc = 0; oc < oc_g; oc += 8) {
            const int rem = std::min(8, oc_g - oc);
            const __m256i voff =
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(off_g + oc));
            const __m256 vsc = _mm256_loadu_ps(sc_g + oc);
            const __m256 vbi = _mm256_loadu_ps(bi_g + oc);
            const std::int8_t* bp_base =
                b_pack_g + static_cast<std::size_t>(oc / 16) * panel_bytes +
                ((oc & 8) ? 32u : 0u);

            int ow = 0;
            for (; ow + 4 <= pre_ow; ow += 4) {
                __m256i c00 = _mm256_setzero_si256();
                __m256i c01 = _mm256_setzero_si256();
                __m256i c10 = _mm256_setzero_si256();
                __m256i c11 = _mm256_setzero_si256();
                __m256i c20 = _mm256_setzero_si256();
                __m256i c21 = _mm256_setzero_si256();
                __m256i c30 = _mm256_setzero_si256();
                __m256i c31 = _mm256_setzero_si256();

                const std::int8_t* bp = bp_base;
                for (int dy = 0; dy < 3; ++dy) {
                    const std::uint8_t* rbase_y =
                        rows[dy] + static_cast<std::size_t>(ow) * 4u;
                    for (int dx = 0; dx < 3; ++dx) {
                        const std::uint8_t* rp =
                            rbase_y + static_cast<std::size_t>(dx) * 4u;
                        for (int k = 0; k < k4_c; ++k) {
                            const std::int32_t* ap =
                                reinterpret_cast<const std::int32_t*>(rp);
                            const __m256i b0 = _mm256_cvtepi8_epi16(
                                _mm_loadu_si128(reinterpret_cast<const __m128i*>(bp)));
                            const __m256i b1 = _mm256_cvtepi8_epi16(_mm_loadu_si128(
                                reinterpret_cast<const __m128i*>(bp + 16)));
                            __m256i act = _mm256_cvtepu8_epi16(_mm_set1_epi32(ap[0]));
                            c00 = _mm256_add_epi32(c00, _mm256_madd_epi16(act, b0));
                            c01 = _mm256_add_epi32(c01, _mm256_madd_epi16(act, b1));
                            act = _mm256_cvtepu8_epi16(_mm_set1_epi32(ap[1]));
                            c10 = _mm256_add_epi32(c10, _mm256_madd_epi16(act, b0));
                            c11 = _mm256_add_epi32(c11, _mm256_madd_epi16(act, b1));
                            act = _mm256_cvtepu8_epi16(_mm_set1_epi32(ap[2]));
                            c20 = _mm256_add_epi32(c20, _mm256_madd_epi16(act, b0));
                            c21 = _mm256_add_epi32(c21, _mm256_madd_epi16(act, b1));
                            act = _mm256_cvtepu8_epi16(_mm_set1_epi32(ap[3]));
                            c30 = _mm256_add_epi32(c30, _mm256_madd_epi16(act, b0));
                            c31 = _mm256_add_epi32(c31, _mm256_madd_epi16(act, b1));
                            rp += w_stride_b;
                            bp += 64;
                        }
                    }
                }
                std::uint8_t* dst = out_row_g +
                                    static_cast<std::size_t>(ow) * row_stride_b +
                                    static_cast<std::size_t>(oc) * out_bpe;
                Avx2Epilogue8<kQuantMode>(Avx2ReducePairTo8(c00, c01), voff, vsc,
                                          vbi, vzero, vqmax, rem,
                                          &dst[0u * row_stride_b]);
                Avx2Epilogue8<kQuantMode>(Avx2ReducePairTo8(c10, c11), voff, vsc,
                                          vbi, vzero, vqmax, rem,
                                          &dst[1u * row_stride_b]);
                Avx2Epilogue8<kQuantMode>(Avx2ReducePairTo8(c20, c21), voff, vsc,
                                          vbi, vzero, vqmax, rem,
                                          &dst[2u * row_stride_b]);
                Avx2Epilogue8<kQuantMode>(Avx2ReducePairTo8(c30, c31), voff, vsc,
                                          vbi, vzero, vqmax, rem,
                                          &dst[3u * row_stride_b]);
            }
            for (; ow < pre_ow; ++ow) {
                __m256i c0 = _mm256_setzero_si256();
                __m256i c1 = _mm256_setzero_si256();
                const std::int8_t* bp = bp_base;
                for (int dy = 0; dy < 3; ++dy) {
                    const std::uint8_t* rbase_y =
                        rows[dy] + static_cast<std::size_t>(ow) * 4u;
                    for (int dx = 0; dx < 3; ++dx) {
                        const std::uint8_t* rp =
                            rbase_y + static_cast<std::size_t>(dx) * 4u;
                        for (int k = 0; k < k4_c; ++k) {
                            const __m256i act = _mm256_cvtepu8_epi16(
                                _mm_set1_epi32(*reinterpret_cast<const std::int32_t*>(rp)));
                            const __m256i b0 = _mm256_cvtepi8_epi16(
                                _mm_loadu_si128(reinterpret_cast<const __m128i*>(bp)));
                            const __m256i b1 = _mm256_cvtepi8_epi16(_mm_loadu_si128(
                                reinterpret_cast<const __m128i*>(bp + 16)));
                            c0 = _mm256_add_epi32(c0, _mm256_madd_epi16(act, b0));
                            c1 = _mm256_add_epi32(c1, _mm256_madd_epi16(act, b1));
                            rp += w_stride_b;
                            bp += 64;
                        }
                    }
                }
                std::uint8_t* dst = out_row_g +
                                    static_cast<std::size_t>(ow) * row_stride_b +
                                    static_cast<std::size_t>(oc) * out_bpe;
                Avx2Epilogue8<kQuantMode>(Avx2ReducePairTo8(c0, c1), voff, vsc,
                                          vbi, vzero, vqmax, rem, dst);
            }
        }
    }
}

template <int kQuantMode>
void Avx2GemmPackedU8Impl(int row_count, int oc_g, int k4,
                          const std::uint8_t* a_pack,
                          const std::int8_t* b_pack_g,
                          const std::int32_t* off_g, const float* sc_g,
                          const float* bi_g, std::uint8_t* out_base,
                          int out_ch_total, float qmax) {
    const std::size_t out_bpe =
        (kQuantMode == kQuantModeU8)
            ? 1u
            : ((kQuantMode == kQuantModeU16 || kQuantMode == kQuantModeI16) ? 2u : 4u);
    const std::size_t row_stride_b = static_cast<std::size_t>(out_ch_total) * out_bpe;
    const std::size_t b_panel_bytes = static_cast<std::size_t>(k4) * 64u;
    const std::size_t a_block_bytes = static_cast<std::size_t>(k4) * 128u;
    const __m256 vzero = _mm256_setzero_ps();
    const __m256 vqmax = _mm256_set1_ps(qmax);

    for (int oc = 0; oc < oc_g; oc += 8) {
        const int rem = std::min(8, oc_g - oc);
        const __m256i voff =
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(off_g + oc));
        const __m256 vsc = _mm256_loadu_ps(sc_g + oc);
        const __m256 vbi = _mm256_loadu_ps(bi_g + oc);
        const std::int8_t* bp_base =
            b_pack_g + static_cast<std::size_t>(oc / 16) * b_panel_bytes +
            ((oc & 8) ? 32u : 0u);

        for (int m = 0; m < row_count; m += 32) {
            const std::uint8_t* ap_blk =
                a_pack + static_cast<std::size_t>(m / 32) * a_block_bytes;
            const int m_rem = std::min(32, row_count - m);
            for (int half = 0; half < 2; ++half) {
                const int half_rem = std::min(16, std::max(0, m_rem - half * 16));
                if (half_rem == 0) {
                    break;
                }
                int r = 0;
                for (; r + 4 <= half_rem; r += 4) {
                    __m256i c00 = _mm256_setzero_si256();
                    __m256i c01 = _mm256_setzero_si256();
                    __m256i c10 = _mm256_setzero_si256();
                    __m256i c11 = _mm256_setzero_si256();
                    __m256i c20 = _mm256_setzero_si256();
                    __m256i c21 = _mm256_setzero_si256();
                    __m256i c30 = _mm256_setzero_si256();
                    __m256i c31 = _mm256_setzero_si256();
                    const std::uint8_t* ap =
                        ap_blk + static_cast<std::size_t>(half) * 64u +
                        static_cast<std::size_t>(r) * 4u;
                    const std::int8_t* bp = bp_base;
                    for (int k = 0; k < k4; ++k) {
                        const std::int32_t* a32 =
                            reinterpret_cast<const std::int32_t*>(ap);
                        const __m256i b0 = _mm256_cvtepi8_epi16(
                            _mm_loadu_si128(reinterpret_cast<const __m128i*>(bp)));
                        const __m256i b1 = _mm256_cvtepi8_epi16(_mm_loadu_si128(
                            reinterpret_cast<const __m128i*>(bp + 16)));
                        __m256i act = _mm256_cvtepu8_epi16(_mm_set1_epi32(a32[0]));
                        c00 = _mm256_add_epi32(c00, _mm256_madd_epi16(act, b0));
                        c01 = _mm256_add_epi32(c01, _mm256_madd_epi16(act, b1));
                        act = _mm256_cvtepu8_epi16(_mm_set1_epi32(a32[1]));
                        c10 = _mm256_add_epi32(c10, _mm256_madd_epi16(act, b0));
                        c11 = _mm256_add_epi32(c11, _mm256_madd_epi16(act, b1));
                        act = _mm256_cvtepu8_epi16(_mm_set1_epi32(a32[2]));
                        c20 = _mm256_add_epi32(c20, _mm256_madd_epi16(act, b0));
                        c21 = _mm256_add_epi32(c21, _mm256_madd_epi16(act, b1));
                        act = _mm256_cvtepu8_epi16(_mm_set1_epi32(a32[3]));
                        c30 = _mm256_add_epi32(c30, _mm256_madd_epi16(act, b0));
                        c31 = _mm256_add_epi32(c31, _mm256_madd_epi16(act, b1));
                        ap += 128;
                        bp += 64;
                    }
                    std::uint8_t* dst =
                        out_base +
                        static_cast<std::size_t>(m + half * 16 + r) * row_stride_b +
                        static_cast<std::size_t>(oc) * out_bpe;
                    Avx2Epilogue8<kQuantMode>(Avx2ReducePairTo8(c00, c01), voff,
                                              vsc, vbi, vzero, vqmax, rem,
                                              &dst[0u * row_stride_b]);
                    Avx2Epilogue8<kQuantMode>(Avx2ReducePairTo8(c10, c11), voff,
                                              vsc, vbi, vzero, vqmax, rem,
                                              &dst[1u * row_stride_b]);
                    Avx2Epilogue8<kQuantMode>(Avx2ReducePairTo8(c20, c21), voff,
                                              vsc, vbi, vzero, vqmax, rem,
                                              &dst[2u * row_stride_b]);
                    Avx2Epilogue8<kQuantMode>(Avx2ReducePairTo8(c30, c31), voff,
                                              vsc, vbi, vzero, vqmax, rem,
                                              &dst[3u * row_stride_b]);
                }
                for (; r < half_rem; ++r) {
                    __m256i c0 = _mm256_setzero_si256();
                    __m256i c1 = _mm256_setzero_si256();
                    const std::uint8_t* ap =
                        ap_blk + static_cast<std::size_t>(half) * 64u +
                        static_cast<std::size_t>(r) * 4u;
                    const std::int8_t* bp = bp_base;
                    for (int k = 0; k < k4; ++k) {
                        const __m256i act = _mm256_cvtepu8_epi16(
                            _mm_set1_epi32(*reinterpret_cast<const std::int32_t*>(ap)));
                        const __m256i b0 = _mm256_cvtepi8_epi16(
                            _mm_loadu_si128(reinterpret_cast<const __m128i*>(bp)));
                        const __m256i b1 = _mm256_cvtepi8_epi16(_mm_loadu_si128(
                            reinterpret_cast<const __m128i*>(bp + 16)));
                        c0 = _mm256_add_epi32(c0, _mm256_madd_epi16(act, b0));
                        c1 = _mm256_add_epi32(c1, _mm256_madd_epi16(act, b1));
                        ap += 128;
                        bp += 64;
                    }
                    std::uint8_t* dst =
                        out_base +
                        static_cast<std::size_t>(m + half * 16 + r) * row_stride_b +
                        static_cast<std::size_t>(oc) * out_bpe;
                    Avx2Epilogue8<kQuantMode>(Avx2ReducePairTo8(c0, c1), voff,
                                              vsc, vbi, vzero, vqmax, rem, dst);
                }
            }
        }
    }
}

template <int kQuantMode>
void Avx2Conv3x3RowU16Impl(int pre_ow, int oc_g, int k4_c, int width_stride,
                           const std::uint8_t* r0_hi, const std::uint8_t* r1_hi,
                           const std::uint8_t* r2_hi, const std::uint8_t* r0_lo,
                           const std::uint8_t* r1_lo, const std::uint8_t* r2_lo,
                           const std::int8_t* b_pack_g,
                           const std::int64_t* off_g, const float* sc_g,
                           const float* bi_g, std::uint8_t* out_row_g,
                           int out_ch_total, float qmax) {
    const std::size_t out_bpe =
        (kQuantMode == kQuantModeU8)
            ? 1u
            : ((kQuantMode == kQuantModeU16 || kQuantMode == kQuantModeI16) ? 2u : 4u);
    const std::size_t row_stride_b = static_cast<std::size_t>(out_ch_total) * out_bpe;
    const std::size_t panel_bytes = static_cast<std::size_t>(9 * k4_c) * 64u;
    const std::size_t w_stride_b = static_cast<std::size_t>(width_stride) * 4u;
    const std::uint8_t* rows_hi[3] = {r0_hi, r1_hi, r2_hi};
    const std::uint8_t* rows_lo[3] = {r0_lo, r1_lo, r2_lo};

    for (int oc = 0; oc < oc_g; oc += 8) {
        const int rem = std::min(8, oc_g - oc);
        const std::int8_t* bp_base =
            b_pack_g + static_cast<std::size_t>(oc / 16) * panel_bytes +
            ((oc & 8) ? 32u : 0u);
        for (int ow = 0; ow < pre_ow; ++ow) {
            __m256i h0 = _mm256_setzero_si256();
            __m256i h1 = _mm256_setzero_si256();
            __m256i l0 = _mm256_setzero_si256();
            __m256i l1 = _mm256_setzero_si256();
            const std::int8_t* bp = bp_base;
            for (int dy = 0; dy < 3; ++dy) {
                for (int dx = 0; dx < 3; ++dx) {
                    const std::uint8_t* rph =
                        rows_hi[dy] + static_cast<std::size_t>(ow + dx) * 4u;
                    const std::uint8_t* rpl =
                        rows_lo[dy] + static_cast<std::size_t>(ow + dx) * 4u;
                    for (int k = 0; k < k4_c; ++k) {
                        const __m256i b0 = _mm256_cvtepi8_epi16(
                            _mm_loadu_si128(reinterpret_cast<const __m128i*>(bp)));
                        const __m256i b1 = _mm256_cvtepi8_epi16(_mm_loadu_si128(
                            reinterpret_cast<const __m128i*>(bp + 16)));
                        const __m256i ah = _mm256_cvtepu8_epi16(
                            _mm_set1_epi32(*reinterpret_cast<const std::int32_t*>(rph)));
                        const __m256i al = _mm256_cvtepu8_epi16(
                            _mm_set1_epi32(*reinterpret_cast<const std::int32_t*>(rpl)));
                        h0 = _mm256_add_epi32(h0, _mm256_madd_epi16(ah, b0));
                        h1 = _mm256_add_epi32(h1, _mm256_madd_epi16(ah, b1));
                        l0 = _mm256_add_epi32(l0, _mm256_madd_epi16(al, b0));
                        l1 = _mm256_add_epi32(l1, _mm256_madd_epi16(al, b1));
                        rph += w_stride_b;
                        rpl += w_stride_b;
                        bp += 64;
                    }
                }
            }
            std::uint8_t* dst = out_row_g +
                                static_cast<std::size_t>(ow) * row_stride_b +
                                static_cast<std::size_t>(oc) * out_bpe;
            Avx2Epilogue8U16<kQuantMode>(
                Avx2ReducePairTo8(h0, h1), Avx2ReducePairTo8(l0, l1),
                off_g + oc, sc_g + oc, bi_g + oc, qmax, rem, dst);
        }
    }
}

template <int kQuantMode>
void Avx2GemmPackedU16Impl(int row_count, int oc_g, int k4,
                           const std::uint8_t* a_hi_pack,
                           const std::uint8_t* a_lo_pack,
                           const std::int8_t* b_pack_g,
                           const std::int64_t* off_g, const float* sc_g,
                           const float* bi_g, std::uint8_t* out_base,
                           int out_ch_total, float qmax) {
    const std::size_t out_bpe =
        (kQuantMode == kQuantModeU8)
            ? 1u
            : ((kQuantMode == kQuantModeU16 || kQuantMode == kQuantModeI16) ? 2u : 4u);
    const std::size_t row_stride_b = static_cast<std::size_t>(out_ch_total) * out_bpe;
    const std::size_t b_panel_bytes = static_cast<std::size_t>(k4) * 64u;
    const std::size_t a_block_bytes = static_cast<std::size_t>(k4) * 128u;

    for (int oc = 0; oc < oc_g; oc += 8) {
        const int rem = std::min(8, oc_g - oc);
        const std::int8_t* bp_base =
            b_pack_g + static_cast<std::size_t>(oc / 16) * b_panel_bytes +
            ((oc & 8) ? 32u : 0u);
        for (int m = 0; m < row_count; m += 32) {
            const std::uint8_t* ah_blk =
                a_hi_pack + static_cast<std::size_t>(m / 32) * a_block_bytes;
            const std::uint8_t* al_blk =
                a_lo_pack + static_cast<std::size_t>(m / 32) * a_block_bytes;
            const int m_rem = std::min(32, row_count - m);
            for (int half = 0; half < 2; ++half) {
                const int half_rem = std::min(16, std::max(0, m_rem - half * 16));
                if (half_rem == 0) {
                    break;
                }
                for (int r = 0; r < half_rem; ++r) {
                    __m256i h0 = _mm256_setzero_si256();
                    __m256i h1 = _mm256_setzero_si256();
                    __m256i l0 = _mm256_setzero_si256();
                    __m256i l1 = _mm256_setzero_si256();
                    const std::uint8_t* aph =
                        ah_blk + static_cast<std::size_t>(half) * 64u +
                        static_cast<std::size_t>(r) * 4u;
                    const std::uint8_t* apl =
                        al_blk + static_cast<std::size_t>(half) * 64u +
                        static_cast<std::size_t>(r) * 4u;
                    const std::int8_t* bp = bp_base;
                    for (int k = 0; k < k4; ++k) {
                        const __m256i b0 = _mm256_cvtepi8_epi16(
                            _mm_loadu_si128(reinterpret_cast<const __m128i*>(bp)));
                        const __m256i b1 = _mm256_cvtepi8_epi16(_mm_loadu_si128(
                            reinterpret_cast<const __m128i*>(bp + 16)));
                        const __m256i ah = _mm256_cvtepu8_epi16(
                            _mm_set1_epi32(*reinterpret_cast<const std::int32_t*>(aph)));
                        const __m256i al = _mm256_cvtepu8_epi16(
                            _mm_set1_epi32(*reinterpret_cast<const std::int32_t*>(apl)));
                        h0 = _mm256_add_epi32(h0, _mm256_madd_epi16(ah, b0));
                        h1 = _mm256_add_epi32(h1, _mm256_madd_epi16(ah, b1));
                        l0 = _mm256_add_epi32(l0, _mm256_madd_epi16(al, b0));
                        l1 = _mm256_add_epi32(l1, _mm256_madd_epi16(al, b1));
                        aph += 128;
                        apl += 128;
                        bp += 64;
                    }
                    std::uint8_t* dst =
                        out_base +
                        static_cast<std::size_t>(m + half * 16 + r) * row_stride_b +
                        static_cast<std::size_t>(oc) * out_bpe;
                    Avx2Epilogue8U16<kQuantMode>(
                        Avx2ReducePairTo8(h0, h1), Avx2ReducePairTo8(l0, l1),
                        off_g + oc, sc_g + oc, bi_g + oc, qmax, rem, dst);
                }
            }
        }
    }
}

}  // namespace

void X86Avx2Conv3x3StripU8(int quant_mode, int strip_rows, int pre_ow,
                           int oc_g, int k4_c, int width_stride,
                           const std::uint8_t* const* row_ptrs,
                           const std::int8_t* b_pack_g,
                           const std::int32_t* off_g, const float* sc_g,
                           const float* bi_g, std::uint8_t* out_strip_g,
                           int out_ch_total, float qmax) {
    AXJOINT_DISPATCH_U8_U16_F32(
        Avx2Conv3x3StripU8Impl, strip_rows, pre_ow, oc_g, k4_c, width_stride,
        row_ptrs, b_pack_g, off_g, sc_g, bi_g, out_strip_g, out_ch_total, qmax);
}

void X86Avx2GemmPackedU8(int quant_mode, int row_count, int oc_g, int k4,
                         const std::uint8_t* a_pack,
                         const std::int8_t* b_pack_g,
                         const std::int32_t* off_g, const float* sc_g,
                         const float* bi_g, std::uint8_t* out_base,
                         int out_ch_total, float qmax) {
    AXJOINT_DISPATCH_U8_U16_F32(Avx2GemmPackedU8Impl, row_count, oc_g, k4,
                                a_pack, b_pack_g, off_g, sc_g, bi_g, out_base,
                                out_ch_total, qmax);
}

void X86Avx2Conv3x3RowU16(int quant_mode, int pre_ow, int oc_g, int k4_c,
                          int width_stride, const std::uint8_t* r0_hi,
                          const std::uint8_t* r1_hi,
                          const std::uint8_t* r2_hi,
                          const std::uint8_t* r0_lo,
                          const std::uint8_t* r1_lo,
                          const std::uint8_t* r2_lo,
                          const std::int8_t* b_pack_g,
                          const std::int64_t* off_g, const float* sc_g,
                          const float* bi_g, std::uint8_t* out_row_g,
                          int out_ch_total, float qmax) {
    AXJOINT_DISPATCH_U16_F32_U8(Avx2Conv3x3RowU16Impl, pre_ow, oc_g, k4_c,
                                width_stride, r0_hi, r1_hi, r2_hi, r0_lo,
                                r1_lo, r2_lo, b_pack_g, off_g, sc_g, bi_g,
                                out_row_g, out_ch_total, qmax);
}

void X86Avx2GemmPackedU16(int quant_mode, int row_count, int oc_g, int k4,
                          const std::uint8_t* a_hi_pack,
                          const std::uint8_t* a_lo_pack,
                          const std::int8_t* b_pack_g,
                          const std::int64_t* off_g, const float* sc_g,
                          const float* bi_g, std::uint8_t* out_base,
                          int out_ch_total, float qmax) {
    AXJOINT_DISPATCH_U16_F32_U8(Avx2GemmPackedU16Impl, row_count, oc_g, k4,
                                a_hi_pack, a_lo_pack, b_pack_g, off_g, sc_g,
                                bi_g, out_base, out_ch_total, qmax);
}

}  // namespace axjoint::detail

#else  // !defined(__AVX2__)

namespace axjoint::detail {

AXJOINT_DEFINE_UNSUPPORTED_CONV_KERNELS(X86Avx2)

}  // namespace axjoint::detail

#endif  // defined(__AVX2__)
#endif  // defined(__x86_64__)
