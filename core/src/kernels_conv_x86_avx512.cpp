// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 kojimako.

// x86_64 AVX-512 VNNI convolution microkernels (`_mm512_dpbusd_epi32`, 8x32
// register tile for u8, 4x16 hi/lo split with exact int64 epilogue for u16).
//
// Compiled per-file with `-mavx512f -mavx512bw -mavx512dq -mavx512vl
// -mavx512vnni` when supported by the host x86_64 compiler and only entered
// after a runtime `CpuSupportsX86Avx512Vnni()` check.
//
#include "kernels_simd.hpp"

#if defined(__x86_64__)

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>

#include "kernels_common.hpp"
#include "kernels_quant_dispatch.hpp"

#if defined(__AVX512VNNI__) && defined(__AVX512F__) && defined(__AVX512BW__) && \
    defined(__AVX512DQ__) && defined(__AVX512VL__)
#include <immintrin.h>

// GCC 12's `<avx512fintrin.h>` implements `_mm512_undefined_*()` as
// `__m512 __Y = __Y;`, which triggers `-Wmaybe-uninitialized` when inlined
// under `-Wall -Werror` (GCC PR 105593).
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wmaybe-uninitialized"
#endif

namespace axjoint::detail {
namespace {

template <int kQuantMode>
inline void Avx512Epilogue16(__m512i acc, __m512i voff, __m512 vsc, __m512 vbi,
                             __m512 vzero, __m512 vqmax, __mmask16 mask,
                             std::uint8_t* dst) {
    const __m512i ah = _mm512_add_epi32(_mm512_slli_epi32(acc, 1), voff);
    const __m512 af = _mm512_cvtepi32_ps(ah);
    const __m512 yf = _mm512_add_ps(_mm512_mul_ps(af, vsc), vbi);
    if constexpr (kQuantMode == kQuantModeU8) {
        __m512 yr = _mm512_roundscale_ps(
            yf, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        yr = _mm512_min_ps(_mm512_max_ps(yr, vzero), vqmax);
        const __m128i y8 = _mm512_cvtepi32_epi8(_mm512_cvtps_epi32(yr));
        _mm_mask_storeu_epi8(dst, mask, y8);
    } else if constexpr (kQuantMode == kQuantModeU16) {
        __m512 yr = _mm512_roundscale_ps(
            yf, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        yr = _mm512_min_ps(_mm512_max_ps(yr, vzero), _mm512_set1_ps(65535.0f));
        const __m256i y16 = _mm512_cvtepi32_epi16(_mm512_cvtps_epi32(yr));
        _mm256_mask_storeu_epi16(dst, mask, y16);
    } else if constexpr (kQuantMode == kQuantModeI16) {
        __m512 yr = _mm512_roundscale_ps(
            yf, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        yr = _mm512_min_ps(_mm512_max_ps(yr, _mm512_set1_ps(-32768.0f)),
                           _mm512_set1_ps(32767.0f));
        const __m256i y16 = _mm512_cvtepi32_epi16(_mm512_cvtps_epi32(yr));
        _mm256_mask_storeu_epi16(dst, mask, y16);
    } else {
        _mm512_mask_storeu_ps(dst, mask, yf);
    }
}

template <int kQuantMode>
inline void Avx512Epilogue16U16(__m512i hi32, __m512i lo32, __m512i off_lo64,
                                __m512i off_hi64, __m512 vsc, __m512 vbi,
                                __m512 vzero, __m512 vqmax, __mmask16 mask,
                                std::uint8_t* dst) {
    const __m256i h_lo = _mm512_castsi512_si256(hi32);
    const __m256i h_hi = _mm512_extracti64x4_epi64(hi32, 1);
    const __m256i l_lo = _mm512_castsi512_si256(lo32);
    const __m256i l_hi = _mm512_extracti64x4_epi64(lo32, 1);

    __m512i acc_lo =
        _mm512_add_epi64(_mm512_slli_epi64(_mm512_cvtepi32_epi64(h_lo), 8),
                         _mm512_cvtepi32_epi64(l_lo));
    __m512i acc_hi =
        _mm512_add_epi64(_mm512_slli_epi64(_mm512_cvtepi32_epi64(h_hi), 8),
                         _mm512_cvtepi32_epi64(l_hi));
    acc_lo = _mm512_add_epi64(_mm512_slli_epi64(acc_lo, 1), off_lo64);
    acc_hi = _mm512_add_epi64(_mm512_slli_epi64(acc_hi, 1), off_hi64);

    const __m256 f_lo = _mm512_cvtepi64_ps(acc_lo);
    const __m256 f_hi = _mm512_cvtepi64_ps(acc_hi);
    const __m512 af = _mm512_insertf32x8(_mm512_castps256_ps512(f_lo), f_hi, 1);
    const __m512 yf = _mm512_add_ps(_mm512_mul_ps(af, vsc), vbi);
    if constexpr (kQuantMode == kQuantModeU8) {
        __m512 yr = _mm512_roundscale_ps(
            yf, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        yr = _mm512_min_ps(_mm512_max_ps(yr, vzero), vqmax);
        _mm_mask_storeu_epi8(dst, mask,
                             _mm512_cvtepi32_epi8(_mm512_cvtps_epi32(yr)));
    } else if constexpr (kQuantMode == kQuantModeU16) {
        __m512 yr = _mm512_roundscale_ps(
            yf, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        yr = _mm512_min_ps(_mm512_max_ps(yr, vzero), _mm512_set1_ps(65535.0f));
        _mm256_mask_storeu_epi16(dst, mask,
                                 _mm512_cvtepi32_epi16(_mm512_cvtps_epi32(yr)));
    } else if constexpr (kQuantMode == kQuantModeI16) {
        __m512 yr = _mm512_roundscale_ps(
            yf, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        yr = _mm512_min_ps(_mm512_max_ps(yr, _mm512_set1_ps(-32768.0f)),
                           _mm512_set1_ps(32767.0f));
        _mm256_mask_storeu_epi16(dst, mask,
                                 _mm512_cvtepi32_epi16(_mm512_cvtps_epi32(yr)));
    } else {
        _mm512_mask_storeu_ps(dst, mask, yf);
    }
}

template <int kQuantMode>
void Avx512Conv3x3StripU8Impl(int strip_rows, int pre_ow, int oc_g, int k4_c,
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
    const std::size_t hi_off_b = 16u * out_bpe;
    const __m512 vzero = _mm512_setzero_ps();
    const __m512 vqmax = _mm512_set1_ps(qmax);

    for (int sr = 0; sr < strip_rows; ++sr) {
        const std::uint8_t* rows[3] = {row_ptrs[sr], row_ptrs[sr + 1],
                                       row_ptrs[sr + 2]};
        std::uint8_t* out_row_g =
            out_strip_g + static_cast<std::size_t>(sr) * out_line_b;

        for (int oc = 0; oc < oc_g; oc += 32) {
            const bool has_hi = (oc + 16 < oc_g);
            const int rem0 = std::min(16, oc_g - oc);
            const int rem1 = has_hi ? std::min(16, oc_g - oc - 16) : 0;
            const __mmask16 mask0 = static_cast<__mmask16>((1u << rem0) - 1u);
            const __mmask16 mask1 =
                has_hi ? static_cast<__mmask16>((1u << rem1) - 1u) : 0u;

            const __m512i off0 = _mm512_loadu_si512(off_g + oc);
            const __m512 sc0 = _mm512_loadu_ps(sc_g + oc);
            const __m512 bi0 = _mm512_loadu_ps(bi_g + oc);
            const __m512i off1 = has_hi ? _mm512_loadu_si512(off_g + oc + 16)
                                        : _mm512_setzero_si512();
            const __m512 sc1 = has_hi ? _mm512_loadu_ps(sc_g + oc + 16) : vzero;
            const __m512 bi1 = has_hi ? _mm512_loadu_ps(bi_g + oc + 16) : vzero;

            const std::int8_t* bp0_base =
                b_pack_g + static_cast<std::size_t>(oc / 16) * panel_bytes;
            const std::int8_t* bp1_base = bp0_base + panel_bytes;

            int ow = 0;
            if (has_hi) {
                for (; ow + 8 <= pre_ow; ow += 8) {
                    __m512i acc_lo[8];
                    __m512i acc_hi[8];
                    for (int lane = 0; lane < 8; ++lane) {
                        acc_lo[lane] = _mm512_setzero_si512();
                        acc_hi[lane] = _mm512_setzero_si512();
                    }
                    const std::int8_t* bp0 = bp0_base;
                    const std::int8_t* bp1 = bp1_base;
                    for (int dy = 0; dy < 3; ++dy) {
                        const std::uint8_t* rbase_y =
                            rows[dy] + static_cast<std::size_t>(ow) * 4u;
                        for (int dx = 0; dx < 3; ++dx) {
                            const std::uint8_t* rp =
                                rbase_y + static_cast<std::size_t>(dx) * 4u;
                            for (int k = 0; k < k4_c; ++k) {
                                const std::int32_t* ap =
                                    reinterpret_cast<const std::int32_t*>(rp);
                                const __m512i b0 = _mm512_loadu_si512(bp0);
                                const __m512i b1 = _mm512_loadu_si512(bp1);
                                for (int lane = 0; lane < 8; ++lane) {
                                    const __m512i act = _mm512_set1_epi32(ap[lane]);
                                    acc_lo[lane] =
                                        _mm512_dpbusd_epi32(acc_lo[lane], act, b0);
                                    acc_hi[lane] =
                                        _mm512_dpbusd_epi32(acc_hi[lane], act, b1);
                                }
                                rp += w_stride_b;
                                bp0 += 64;
                                bp1 += 64;
                            }
                        }
                    }
                    std::uint8_t* dst = out_row_g +
                                        static_cast<std::size_t>(ow) * row_stride_b +
                                        static_cast<std::size_t>(oc) * out_bpe;
                    for (int lane = 0; lane < 8; ++lane) {
                        std::uint8_t* row_dst =
                            dst + static_cast<std::size_t>(lane) * row_stride_b;
                        Avx512Epilogue16<kQuantMode>(acc_lo[lane], off0, sc0, bi0,
                                                     vzero, vqmax, mask0, row_dst);
                        Avx512Epilogue16<kQuantMode>(acc_hi[lane], off1, sc1, bi1,
                                                     vzero, vqmax, mask1,
                                                     row_dst + hi_off_b);
                    }
                }
            }
            for (; ow < pre_ow; ++ow) {
                __m512i c0 = _mm512_setzero_si512();
                __m512i c1 = _mm512_setzero_si512();
                const std::int8_t* bp0 = bp0_base;
                const std::int8_t* bp1 = bp1_base;
                for (int dy = 0; dy < 3; ++dy) {
                    const std::uint8_t* rbase_y =
                        rows[dy] + static_cast<std::size_t>(ow) * 4u;
                    for (int dx = 0; dx < 3; ++dx) {
                        const std::uint8_t* rp =
                            rbase_y + static_cast<std::size_t>(dx) * 4u;
                        for (int k = 0; k < k4_c; ++k) {
                            const __m512i act = _mm512_set1_epi32(
                                *reinterpret_cast<const std::int32_t*>(rp));
                            c0 = _mm512_dpbusd_epi32(c0, act,
                                                     _mm512_loadu_si512(bp0));
                            if (has_hi) {
                                c1 = _mm512_dpbusd_epi32(
                                    c1, act, _mm512_loadu_si512(bp1));
                                bp1 += 64;
                            }
                            rp += w_stride_b;
                            bp0 += 64;
                        }
                    }
                }
                std::uint8_t* dst = out_row_g +
                                    static_cast<std::size_t>(ow) * row_stride_b +
                                    static_cast<std::size_t>(oc) * out_bpe;
                Avx512Epilogue16<kQuantMode>(c0, off0, sc0, bi0, vzero, vqmax,
                                             mask0, dst);
                if (has_hi) {
                    Avx512Epilogue16<kQuantMode>(c1, off1, sc1, bi1, vzero,
                                                 vqmax, mask1, dst + hi_off_b);
                }
            }
        }
    }
}

template <int kQuantMode>
void Avx512GemmPackedU8Impl(int row_count, int oc_g, int k4,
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
    const std::size_t hi_off_b = 16u * out_bpe;
    const __m512 vzero = _mm512_setzero_ps();
    const __m512 vqmax = _mm512_set1_ps(qmax);

    for (int oc = 0; oc < oc_g; oc += 32) {
        const bool has_hi = (oc + 16 < oc_g);
        const int rem0 = std::min(16, oc_g - oc);
        const int rem1 = has_hi ? std::min(16, oc_g - oc - 16) : 0;
        const __mmask16 mask0 = static_cast<__mmask16>((1u << rem0) - 1u);
        const __mmask16 mask1 =
            has_hi ? static_cast<__mmask16>((1u << rem1) - 1u) : 0u;

        const __m512i off0 = _mm512_loadu_si512(off_g + oc);
        const __m512 sc0 = _mm512_loadu_ps(sc_g + oc);
        const __m512 bi0 = _mm512_loadu_ps(bi_g + oc);
        const __m512i off1 = has_hi ? _mm512_loadu_si512(off_g + oc + 16)
                                    : _mm512_setzero_si512();
        const __m512 sc1 = has_hi ? _mm512_loadu_ps(sc_g + oc + 16) : vzero;
        const __m512 bi1 = has_hi ? _mm512_loadu_ps(bi_g + oc + 16) : vzero;

        const std::int8_t* bp0_base =
            b_pack_g + static_cast<std::size_t>(oc / 16) * b_panel_bytes;
        const std::int8_t* bp1_base = bp0_base + b_panel_bytes;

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
                if (has_hi) {
                    for (; r + 8 <= half_rem; r += 8) {
                        __m512i acc_lo[8];
                        __m512i acc_hi[8];
                        for (int lane = 0; lane < 8; ++lane) {
                            acc_lo[lane] = _mm512_setzero_si512();
                            acc_hi[lane] = _mm512_setzero_si512();
                        }
                        const std::uint8_t* ap =
                            ap_blk + static_cast<std::size_t>(half) * 64u +
                            static_cast<std::size_t>(r) * 4u;
                        const std::int8_t* bp0 = bp0_base;
                        const std::int8_t* bp1 = bp1_base;
                        for (int k = 0; k < k4; ++k) {
                            const std::int32_t* a32 =
                                reinterpret_cast<const std::int32_t*>(ap);
                            const __m512i b0 = _mm512_loadu_si512(bp0);
                            const __m512i b1 = _mm512_loadu_si512(bp1);
                            for (int lane = 0; lane < 8; ++lane) {
                                const __m512i act = _mm512_set1_epi32(a32[lane]);
                                acc_lo[lane] =
                                    _mm512_dpbusd_epi32(acc_lo[lane], act, b0);
                                acc_hi[lane] =
                                    _mm512_dpbusd_epi32(acc_hi[lane], act, b1);
                            }
                            ap += 128;
                            bp0 += 64;
                            bp1 += 64;
                        }
                        std::uint8_t* dst =
                            out_base +
                            static_cast<std::size_t>(m + half * 16 + r) * row_stride_b +
                            static_cast<std::size_t>(oc) * out_bpe;
                        for (int lane = 0; lane < 8; ++lane) {
                            std::uint8_t* row_dst =
                                dst + static_cast<std::size_t>(lane) * row_stride_b;
                            Avx512Epilogue16<kQuantMode>(acc_lo[lane], off0, sc0, bi0,
                                                         vzero, vqmax, mask0, row_dst);
                            Avx512Epilogue16<kQuantMode>(acc_hi[lane], off1, sc1, bi1,
                                                         vzero, vqmax, mask1,
                                                         row_dst + hi_off_b);
                        }
                    }
                }
                for (; r < half_rem; ++r) {
                    __m512i c0 = _mm512_setzero_si512();
                    __m512i c1 = _mm512_setzero_si512();
                    const std::uint8_t* ap =
                        ap_blk + static_cast<std::size_t>(half) * 64u +
                        static_cast<std::size_t>(r) * 4u;
                    const std::int8_t* bp0 = bp0_base;
                    const std::int8_t* bp1 = bp1_base;
                    for (int k = 0; k < k4; ++k) {
                        const __m512i act = _mm512_set1_epi32(
                            *reinterpret_cast<const std::int32_t*>(ap));
                        c0 = _mm512_dpbusd_epi32(c0, act, _mm512_loadu_si512(bp0));
                        if (has_hi) {
                            c1 = _mm512_dpbusd_epi32(c1, act,
                                                     _mm512_loadu_si512(bp1));
                            bp1 += 64;
                        }
                        ap += 128;
                        bp0 += 64;
                    }
                    std::uint8_t* dst =
                        out_base +
                        static_cast<std::size_t>(m + half * 16 + r) * row_stride_b +
                        static_cast<std::size_t>(oc) * out_bpe;
                    Avx512Epilogue16<kQuantMode>(c0, off0, sc0, bi0, vzero,
                                                 vqmax, mask0, dst);
                    if (has_hi) {
                        Avx512Epilogue16<kQuantMode>(c1, off1, sc1, bi1, vzero,
                                                     vqmax, mask1,
                                                     dst + hi_off_b);
                    }
                }
            }
        }
    }
}

template <int kQuantMode>
void Avx512Conv3x3RowU16Impl(int pre_ow, int oc_g, int k4_c, int width_stride,
                             const std::uint8_t* r0_hi,
                             const std::uint8_t* r1_hi,
                             const std::uint8_t* r2_hi,
                             const std::uint8_t* r0_lo,
                             const std::uint8_t* r1_lo,
                             const std::uint8_t* r2_lo,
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
    const __m512 vzero = _mm512_setzero_ps();
    const __m512 vqmax = _mm512_set1_ps(qmax);

    for (int oc = 0; oc < oc_g; oc += 16) {
        const int rem = std::min(16, oc_g - oc);
        const __mmask16 mask = static_cast<__mmask16>((1u << rem) - 1u);
        const __m512i off_lo = _mm512_loadu_si512(off_g + oc);
        const __m512i off_hi = _mm512_loadu_si512(off_g + oc + 8);
        const __m512 sc0 = _mm512_loadu_ps(sc_g + oc);
        const __m512 bi0 = _mm512_loadu_ps(bi_g + oc);
        const std::int8_t* bp_base =
            b_pack_g + static_cast<std::size_t>(oc / 16) * panel_bytes;

        int ow = 0;
        for (; ow + 4 <= pre_ow; ow += 4) {
            __m512i h0 = _mm512_setzero_si512();
            __m512i h1 = _mm512_setzero_si512();
            __m512i h2 = _mm512_setzero_si512();
            __m512i h3 = _mm512_setzero_si512();
            __m512i l0 = _mm512_setzero_si512();
            __m512i l1 = _mm512_setzero_si512();
            __m512i l2 = _mm512_setzero_si512();
            __m512i l3 = _mm512_setzero_si512();
            const std::int8_t* bp = bp_base;
            for (int dy = 0; dy < 3; ++dy) {
                for (int dx = 0; dx < 3; ++dx) {
                    const std::uint8_t* rph =
                        rows_hi[dy] + static_cast<std::size_t>(ow + dx) * 4u;
                    const std::uint8_t* rpl =
                        rows_lo[dy] + static_cast<std::size_t>(ow + dx) * 4u;
                    for (int k = 0; k < k4_c; ++k) {
                        const __m512i w = _mm512_loadu_si512(bp);
                        const std::int32_t* ah =
                            reinterpret_cast<const std::int32_t*>(rph);
                        const std::int32_t* al =
                            reinterpret_cast<const std::int32_t*>(rpl);
                        h0 = _mm512_dpbusd_epi32(h0, _mm512_set1_epi32(ah[0]), w);
                        h1 = _mm512_dpbusd_epi32(h1, _mm512_set1_epi32(ah[1]), w);
                        h2 = _mm512_dpbusd_epi32(h2, _mm512_set1_epi32(ah[2]), w);
                        h3 = _mm512_dpbusd_epi32(h3, _mm512_set1_epi32(ah[3]), w);
                        l0 = _mm512_dpbusd_epi32(l0, _mm512_set1_epi32(al[0]), w);
                        l1 = _mm512_dpbusd_epi32(l1, _mm512_set1_epi32(al[1]), w);
                        l2 = _mm512_dpbusd_epi32(l2, _mm512_set1_epi32(al[2]), w);
                        l3 = _mm512_dpbusd_epi32(l3, _mm512_set1_epi32(al[3]), w);
                        rph += w_stride_b;
                        rpl += w_stride_b;
                        bp += 64;
                    }
                }
            }
            std::uint8_t* dst = out_row_g +
                                static_cast<std::size_t>(ow) * row_stride_b +
                                static_cast<std::size_t>(oc) * out_bpe;
            Avx512Epilogue16U16<kQuantMode>(h0, l0, off_lo, off_hi, sc0, bi0,
                                            vzero, vqmax, mask,
                                            &dst[0u * row_stride_b]);
            Avx512Epilogue16U16<kQuantMode>(h1, l1, off_lo, off_hi, sc0, bi0,
                                            vzero, vqmax, mask,
                                            &dst[1u * row_stride_b]);
            Avx512Epilogue16U16<kQuantMode>(h2, l2, off_lo, off_hi, sc0, bi0,
                                            vzero, vqmax, mask,
                                            &dst[2u * row_stride_b]);
            Avx512Epilogue16U16<kQuantMode>(h3, l3, off_lo, off_hi, sc0, bi0,
                                            vzero, vqmax, mask,
                                            &dst[3u * row_stride_b]);
        }
        for (; ow < pre_ow; ++ow) {
            __m512i h0 = _mm512_setzero_si512();
            __m512i l0 = _mm512_setzero_si512();
            const std::int8_t* bp = bp_base;
            for (int dy = 0; dy < 3; ++dy) {
                for (int dx = 0; dx < 3; ++dx) {
                    const std::uint8_t* rph =
                        rows_hi[dy] + static_cast<std::size_t>(ow + dx) * 4u;
                    const std::uint8_t* rpl =
                        rows_lo[dy] + static_cast<std::size_t>(ow + dx) * 4u;
                    for (int k = 0; k < k4_c; ++k) {
                        const __m512i w = _mm512_loadu_si512(bp);
                        h0 = _mm512_dpbusd_epi32(
                            h0,
                            _mm512_set1_epi32(*reinterpret_cast<const std::int32_t*>(rph)),
                            w);
                        l0 = _mm512_dpbusd_epi32(
                            l0,
                            _mm512_set1_epi32(*reinterpret_cast<const std::int32_t*>(rpl)),
                            w);
                        rph += w_stride_b;
                        rpl += w_stride_b;
                        bp += 64;
                    }
                }
            }
            std::uint8_t* dst = out_row_g +
                                static_cast<std::size_t>(ow) * row_stride_b +
                                static_cast<std::size_t>(oc) * out_bpe;
            Avx512Epilogue16U16<kQuantMode>(h0, l0, off_lo, off_hi, sc0, bi0,
                                            vzero, vqmax, mask, dst);
        }
    }
}

template <int kQuantMode>
void Avx512GemmPackedU16Impl(int row_count, int oc_g, int k4,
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
    const __m512 vzero = _mm512_setzero_ps();
    const __m512 vqmax = _mm512_set1_ps(qmax);

    for (int oc = 0; oc < oc_g; oc += 16) {
        const int rem = std::min(16, oc_g - oc);
        const __mmask16 mask = static_cast<__mmask16>((1u << rem) - 1u);
        const __m512i off_lo = _mm512_loadu_si512(off_g + oc);
        const __m512i off_hi = _mm512_loadu_si512(off_g + oc + 8);
        const __m512 sc0 = _mm512_loadu_ps(sc_g + oc);
        const __m512 bi0 = _mm512_loadu_ps(bi_g + oc);
        const std::int8_t* bp_base =
            b_pack_g + static_cast<std::size_t>(oc / 16) * b_panel_bytes;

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
                int r = 0;
                for (; r + 4 <= half_rem; r += 4) {
                    __m512i h0 = _mm512_setzero_si512();
                    __m512i h1 = _mm512_setzero_si512();
                    __m512i h2 = _mm512_setzero_si512();
                    __m512i h3 = _mm512_setzero_si512();
                    __m512i l0 = _mm512_setzero_si512();
                    __m512i l1 = _mm512_setzero_si512();
                    __m512i l2 = _mm512_setzero_si512();
                    __m512i l3 = _mm512_setzero_si512();
                    const std::uint8_t* aph =
                        ah_blk + static_cast<std::size_t>(half) * 64u +
                        static_cast<std::size_t>(r) * 4u;
                    const std::uint8_t* apl =
                        al_blk + static_cast<std::size_t>(half) * 64u +
                        static_cast<std::size_t>(r) * 4u;
                    const std::int8_t* bp = bp_base;
                    for (int k = 0; k < k4; ++k) {
                        const __m512i w = _mm512_loadu_si512(bp);
                        const std::int32_t* ah =
                            reinterpret_cast<const std::int32_t*>(aph);
                        const std::int32_t* al =
                            reinterpret_cast<const std::int32_t*>(apl);
                        h0 = _mm512_dpbusd_epi32(h0, _mm512_set1_epi32(ah[0]), w);
                        h1 = _mm512_dpbusd_epi32(h1, _mm512_set1_epi32(ah[1]), w);
                        h2 = _mm512_dpbusd_epi32(h2, _mm512_set1_epi32(ah[2]), w);
                        h3 = _mm512_dpbusd_epi32(h3, _mm512_set1_epi32(ah[3]), w);
                        l0 = _mm512_dpbusd_epi32(l0, _mm512_set1_epi32(al[0]), w);
                        l1 = _mm512_dpbusd_epi32(l1, _mm512_set1_epi32(al[1]), w);
                        l2 = _mm512_dpbusd_epi32(l2, _mm512_set1_epi32(al[2]), w);
                        l3 = _mm512_dpbusd_epi32(l3, _mm512_set1_epi32(al[3]), w);
                        aph += 128;
                        apl += 128;
                        bp += 64;
                    }
                    std::uint8_t* dst =
                        out_base +
                        static_cast<std::size_t>(m + half * 16 + r) * row_stride_b +
                        static_cast<std::size_t>(oc) * out_bpe;
                    Avx512Epilogue16U16<kQuantMode>(h0, l0, off_lo, off_hi, sc0,
                                                    bi0, vzero, vqmax, mask,
                                                    &dst[0u * row_stride_b]);
                    Avx512Epilogue16U16<kQuantMode>(h1, l1, off_lo, off_hi, sc0,
                                                    bi0, vzero, vqmax, mask,
                                                    &dst[1u * row_stride_b]);
                    Avx512Epilogue16U16<kQuantMode>(h2, l2, off_lo, off_hi, sc0,
                                                    bi0, vzero, vqmax, mask,
                                                    &dst[2u * row_stride_b]);
                    Avx512Epilogue16U16<kQuantMode>(h3, l3, off_lo, off_hi, sc0,
                                                    bi0, vzero, vqmax, mask,
                                                    &dst[3u * row_stride_b]);
                }
                for (; r < half_rem; ++r) {
                    __m512i h0 = _mm512_setzero_si512();
                    __m512i l0 = _mm512_setzero_si512();
                    const std::uint8_t* aph =
                        ah_blk + static_cast<std::size_t>(half) * 64u +
                        static_cast<std::size_t>(r) * 4u;
                    const std::uint8_t* apl =
                        al_blk + static_cast<std::size_t>(half) * 64u +
                        static_cast<std::size_t>(r) * 4u;
                    const std::int8_t* bp = bp_base;
                    for (int k = 0; k < k4; ++k) {
                        const __m512i w = _mm512_loadu_si512(bp);
                        h0 = _mm512_dpbusd_epi32(
                            h0,
                            _mm512_set1_epi32(*reinterpret_cast<const std::int32_t*>(aph)),
                            w);
                        l0 = _mm512_dpbusd_epi32(
                            l0,
                            _mm512_set1_epi32(*reinterpret_cast<const std::int32_t*>(apl)),
                            w);
                        aph += 128;
                        apl += 128;
                        bp += 64;
                    }
                    std::uint8_t* dst =
                        out_base +
                        static_cast<std::size_t>(m + half * 16 + r) * row_stride_b +
                        static_cast<std::size_t>(oc) * out_bpe;
                    Avx512Epilogue16U16<kQuantMode>(h0, l0, off_lo, off_hi, sc0,
                                                    bi0, vzero, vqmax, mask, dst);
                }
            }
        }
    }
}

}  // namespace

bool X86Avx512Compiled() { return true; }

void X86Avx512Conv3x3StripU8(int quant_mode, int strip_rows, int pre_ow,
                             int oc_g, int k4_c, int width_stride,
                             const std::uint8_t* const* row_ptrs,
                             const std::int8_t* b_pack_g,
                             const std::int32_t* off_g, const float* sc_g,
                             const float* bi_g, std::uint8_t* out_strip_g,
                             int out_ch_total, float qmax) {
    AXJOINT_DISPATCH_U8_U16_F32(
        Avx512Conv3x3StripU8Impl, strip_rows, pre_ow, oc_g, k4_c, width_stride,
        row_ptrs, b_pack_g, off_g, sc_g, bi_g, out_strip_g, out_ch_total, qmax);
}

void X86Avx512GemmPackedU8(int quant_mode, int row_count, int oc_g, int k4,
                           const std::uint8_t* a_pack,
                           const std::int8_t* b_pack_g,
                           const std::int32_t* off_g, const float* sc_g,
                           const float* bi_g, std::uint8_t* out_base,
                           int out_ch_total, float qmax) {
    AXJOINT_DISPATCH_U8_U16_F32(Avx512GemmPackedU8Impl, row_count, oc_g, k4,
                                a_pack, b_pack_g, off_g, sc_g, bi_g, out_base,
                                out_ch_total, qmax);
}

void X86Avx512Conv3x3RowU16(int quant_mode, int pre_ow, int oc_g, int k4_c,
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
    AXJOINT_DISPATCH_U16_F32_U8(Avx512Conv3x3RowU16Impl, pre_ow, oc_g, k4_c,
                                width_stride, r0_hi, r1_hi, r2_hi, r0_lo,
                                r1_lo, r2_lo, b_pack_g, off_g, sc_g, bi_g,
                                out_row_g, out_ch_total, qmax);
}

void X86Avx512GemmPackedU16(int quant_mode, int row_count, int oc_g, int k4,
                            const std::uint8_t* a_hi_pack,
                            const std::uint8_t* a_lo_pack,
                            const std::int8_t* b_pack_g,
                            const std::int64_t* off_g, const float* sc_g,
                            const float* bi_g, std::uint8_t* out_base,
                            int out_ch_total, float qmax) {
    AXJOINT_DISPATCH_U16_F32_U8(Avx512GemmPackedU16Impl, row_count, oc_g, k4,
                                a_hi_pack, a_lo_pack, b_pack_g, off_g, sc_g,
                                bi_g, out_base, out_ch_total, qmax);
}

}  // namespace axjoint::detail

#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic pop
#endif

#else  // !AVX512VNNI

namespace axjoint::detail {

bool X86Avx512Compiled() { return false; }

AXJOINT_DEFINE_UNSUPPORTED_CONV_KERNELS(X86Avx512)

}  // namespace axjoint::detail

#endif  // AVX512VNNI
#endif  // defined(__x86_64__)
