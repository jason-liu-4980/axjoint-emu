// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 kojimako.

// ARM64 SME2 + SVE2 convolution microkernels (u8 INT32 and u16 hi/lo INT64).
//
// Compiled with per-file SME2 target flags when `<arm_sme.h>` is supported and
// entered only after a runtime `CpuSupportsArm64Sme()` check.
//
#include "kernels_simd.hpp"

#if defined(__aarch64__)

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>

#include "kernels_common.hpp"
#include "kernels_quant_dispatch.hpp"

#if defined(__ARM_FEATURE_SME)
#include <arm_sme.h>

namespace axjoint::detail {
namespace {

template <int kQuantMode, int kTile0, int kTile1>
inline void DrainZaTile16Rows(int row_count, bool has_hi_oc,
                              svbool_t pg0, svbool_t pg1,
                              svint32_t off0, svfloat32_t sc0, svfloat32_t bi0,
                              svint32_t off1, svfloat32_t sc1, svfloat32_t bi1,
                              std::uint8_t* out_base, std::size_t row_stride_b,
                              float qmax) __arm_streaming __arm_inout("za") {
    const std::size_t hi_off_b =
        (kQuantMode == kQuantModeU8)
            ? 16u
            : ((kQuantMode == kQuantModeU16 || kQuantMode == kQuantModeI16) ? 32u : 64u);
    for (int row = 0; row < row_count; ++row) {
        std::uint8_t* dst = out_base + static_cast<std::size_t>(row) * row_stride_b;
        {
            const svint32_t acc = svread_hor_za32_s32_m(
                svundef_s32(), pg0, kTile0, static_cast<std::uint32_t>(row));
            const svint32_t acc_half =
                svadd_s32_x(pg0, svlsl_n_s32_x(pg0, acc, 1), off0);
            svfloat32_t yf = svadd_f32_x(
                pg0, svmul_f32_x(pg0, svcvt_f32_s32_x(pg0, acc_half), sc0), bi0);
            if constexpr (kQuantMode == kQuantModeU8) {
                yf = svmin_n_f32_x(pg0, svmax_n_f32_x(pg0, svrintn_f32_x(pg0, yf), 0.0f),
                                   qmax);
                svst1b_u32(pg0, dst, svcvt_u32_f32_x(pg0, yf));
            } else if constexpr (kQuantMode == kQuantModeU16) {
                yf = svmin_n_f32_x(pg0, svmax_n_f32_x(pg0, svrintn_f32_x(pg0, yf), 0.0f),
                                   65535.0f);
                svst1h_u32(pg0, reinterpret_cast<std::uint16_t*>(dst),
                           svcvt_u32_f32_x(pg0, yf));
            } else if constexpr (kQuantMode == kQuantModeI16) {
                yf = svmin_n_f32_x(pg0, svmax_n_f32_x(pg0, svrintn_f32_x(pg0, yf), -32768.0f),
                                   32767.0f);
                svst1h_s32(pg0, reinterpret_cast<std::int16_t*>(dst),
                           svcvt_s32_f32_x(pg0, yf));
            } else {
                svst1_f32(pg0, reinterpret_cast<float*>(dst), yf);
            }
        }
        if (has_hi_oc) {
            const svint32_t acc = svread_hor_za32_s32_m(
                svundef_s32(), pg1, kTile1, static_cast<std::uint32_t>(row));
            const svint32_t acc_half =
                svadd_s32_x(pg1, svlsl_n_s32_x(pg1, acc, 1), off1);
            svfloat32_t yf = svadd_f32_x(
                pg1, svmul_f32_x(pg1, svcvt_f32_s32_x(pg1, acc_half), sc1), bi1);
            if constexpr (kQuantMode == kQuantModeU8) {
                yf = svmin_n_f32_x(pg1, svmax_n_f32_x(pg1, svrintn_f32_x(pg1, yf), 0.0f),
                                   qmax);
                svst1b_u32(pg1, dst + hi_off_b, svcvt_u32_f32_x(pg1, yf));
            } else if constexpr (kQuantMode == kQuantModeU16) {
                yf = svmin_n_f32_x(pg1, svmax_n_f32_x(pg1, svrintn_f32_x(pg1, yf), 0.0f),
                                   65535.0f);
                svst1h_u32(pg1, reinterpret_cast<std::uint16_t*>(dst + hi_off_b),
                           svcvt_u32_f32_x(pg1, yf));
            } else if constexpr (kQuantMode == kQuantModeI16) {
                yf = svmin_n_f32_x(pg1, svmax_n_f32_x(pg1, svrintn_f32_x(pg1, yf), -32768.0f),
                                   32767.0f);
                svst1h_s32(pg1, reinterpret_cast<std::int16_t*>(dst + hi_off_b),
                           svcvt_s32_f32_x(pg1, yf));
            } else {
                svst1_f32(pg1, reinterpret_cast<float*>(dst + hi_off_b), yf);
            }
        }
    }
}

template <int kQuantMode, int kTile0, int kTile1, int kRowOffset>
inline void DrainZaTile16RowsU16(int row_count, bool has_hi_oc,
                                 svbool_t pg0, svbool_t pg1,
                                 const std::int32_t acc_hi[32][32],
                                 svint64_t off0_lo, svint64_t off0_hi,
                                 svfloat32_t sc0, svfloat32_t bi0,
                                 svint64_t off1_lo, svint64_t off1_hi,
                                 svfloat32_t sc1, svfloat32_t bi1,
                                 std::uint8_t* out_base,
                                 std::size_t row_stride_b,
                                 float qmax) __arm_streaming __arm_inout("za") {
    const std::size_t hi_off_b =
        (kQuantMode == kQuantModeU8)
            ? 16u
            : ((kQuantMode == kQuantModeU16 || kQuantMode == kQuantModeI16) ? 32u : 64u);
    const svbool_t pg0_lo = svunpklo_b(pg0);
    const svbool_t pg0_hi = svunpkhi_b(pg0);
    const svbool_t pg1_lo = svunpklo_b(pg1);
    const svbool_t pg1_hi = svunpkhi_b(pg1);

    for (int row = 0; row < row_count; ++row) {
        std::uint8_t* dst = out_base + static_cast<std::size_t>(row) * row_stride_b;
        {
            const svint32_t lo32 = svread_hor_za32_s32_m(
                svundef_s32(), pg0, kTile0, static_cast<std::uint32_t>(row));
            const svint32_t hi32 = svld1_s32(pg0, &acc_hi[kRowOffset + row][0]);
            svint64_t acc_lo = svadd_s64_x(
                pg0_lo, svlsl_n_s64_x(pg0_lo, svunpklo_s64(hi32), 8),
                svunpklo_s64(lo32));
            svint64_t acc_hi64 = svadd_s64_x(
                pg0_hi, svlsl_n_s64_x(pg0_hi, svunpkhi_s64(hi32), 8),
                svunpkhi_s64(lo32));
            acc_lo = svadd_s64_x(pg0_lo, svlsl_n_s64_x(pg0_lo, acc_lo, 1), off0_lo);
            acc_hi64 =
                svadd_s64_x(pg0_hi, svlsl_n_s64_x(pg0_hi, acc_hi64, 1), off0_hi);
            const svfloat32_t af = svuzp1_f32(svcvt_f32_s64_x(pg0_lo, acc_lo),
                                              svcvt_f32_s64_x(pg0_hi, acc_hi64));
            svfloat32_t yf = svadd_f32_x(pg0, svmul_f32_x(pg0, af, sc0), bi0);
            if constexpr (kQuantMode == kQuantModeU16) {
                yf = svmin_n_f32_x(pg0, svmax_n_f32_x(pg0, svrintn_f32_x(pg0, yf), 0.0f),
                                   65535.0f);
                svst1h_u32(pg0, reinterpret_cast<std::uint16_t*>(dst),
                           svcvt_u32_f32_x(pg0, yf));
            } else if constexpr (kQuantMode == kQuantModeI16) {
                yf = svmin_n_f32_x(pg0, svmax_n_f32_x(pg0, svrintn_f32_x(pg0, yf), -32768.0f),
                                   32767.0f);
                svst1h_s32(pg0, reinterpret_cast<std::int16_t*>(dst),
                           svcvt_s32_f32_x(pg0, yf));
            } else if constexpr (kQuantMode == kQuantModeF32) {
                svst1_f32(pg0, reinterpret_cast<float*>(dst), yf);
            } else {
                yf = svmin_n_f32_x(pg0, svmax_n_f32_x(pg0, svrintn_f32_x(pg0, yf), 0.0f),
                                   qmax);
                svst1b_u32(pg0, dst, svcvt_u32_f32_x(pg0, yf));
            }
        }
        if (has_hi_oc) {
            const svint32_t lo32 = svread_hor_za32_s32_m(
                svundef_s32(), pg1, kTile1, static_cast<std::uint32_t>(row));
            const svint32_t hi32 = svld1_s32(pg1, &acc_hi[kRowOffset + row][16]);
            svint64_t acc_lo = svadd_s64_x(
                pg1_lo, svlsl_n_s64_x(pg1_lo, svunpklo_s64(hi32), 8),
                svunpklo_s64(lo32));
            svint64_t acc_hi64 = svadd_s64_x(
                pg1_hi, svlsl_n_s64_x(pg1_hi, svunpkhi_s64(hi32), 8),
                svunpkhi_s64(lo32));
            acc_lo = svadd_s64_x(pg1_lo, svlsl_n_s64_x(pg1_lo, acc_lo, 1), off1_lo);
            acc_hi64 =
                svadd_s64_x(pg1_hi, svlsl_n_s64_x(pg1_hi, acc_hi64, 1), off1_hi);
            const svfloat32_t af = svuzp1_f32(svcvt_f32_s64_x(pg1_lo, acc_lo),
                                              svcvt_f32_s64_x(pg1_hi, acc_hi64));
            svfloat32_t yf = svadd_f32_x(pg1, svmul_f32_x(pg1, af, sc1), bi1);
            if constexpr (kQuantMode == kQuantModeU16) {
                yf = svmin_n_f32_x(pg1, svmax_n_f32_x(pg1, svrintn_f32_x(pg1, yf), 0.0f),
                                   65535.0f);
                svst1h_u32(pg1, reinterpret_cast<std::uint16_t*>(dst + hi_off_b),
                           svcvt_u32_f32_x(pg1, yf));
            } else if constexpr (kQuantMode == kQuantModeI16) {
                yf = svmin_n_f32_x(pg1, svmax_n_f32_x(pg1, svrintn_f32_x(pg1, yf), -32768.0f),
                                   32767.0f);
                svst1h_s32(pg1, reinterpret_cast<std::int16_t*>(dst + hi_off_b),
                           svcvt_s32_f32_x(pg1, yf));
            } else if constexpr (kQuantMode == kQuantModeF32) {
                svst1_f32(pg1, reinterpret_cast<float*>(dst + hi_off_b), yf);
            } else {
                yf = svmin_n_f32_x(pg1, svmax_n_f32_x(pg1, svrintn_f32_x(pg1, yf), 0.0f),
                                   qmax);
                svst1b_u32(pg1, dst + hi_off_b, svcvt_u32_f32_x(pg1, yf));
            }
        }
    }
}

__attribute__((always_inline))
inline void SmeAccum3x3Tile(const std::uint8_t* const rows[3], int ow, int k4_c,
                            std::size_t w_stride_b, int m1, bool has_hi,
                            const std::int8_t* bp0,
                            const std::int8_t* bp1) __arm_streaming
    __arm_inout("za") {
    const svbool_t ptrue = svptrue_b8();
    svzero_za();
    if (m1 > 0 && has_hi) {
        for (int dy = 0; dy < 3; ++dy) {
            const std::uint8_t* rbase_y = rows[dy] + static_cast<std::size_t>(ow) * 4u;
            for (int dx = 0; dx < 3; ++dx) {
                const std::uint8_t* rp = rbase_y + static_cast<std::size_t>(dx) * 4u;
                int k = 0;
                for (; k + 1 < k4_c; k += 2) {
                    const svuint8_t a0 = svld1_u8(ptrue, rp);
                    const svuint8_t a1 = svld1_u8(ptrue, rp + 64);
                    const svint8_t b0 = svld1_s8(ptrue, bp0);
                    const svint8_t b1 = svld1_s8(ptrue, bp1);
                    svusmopa_za32_u8_m(0, ptrue, ptrue, a0, b0);
                    svusmopa_za32_u8_m(1, ptrue, ptrue, a0, b1);
                    svusmopa_za32_u8_m(2, ptrue, ptrue, a1, b0);
                    svusmopa_za32_u8_m(3, ptrue, ptrue, a1, b1);

                    rp += w_stride_b;
                    const svuint8_t a2 = svld1_u8(ptrue, rp);
                    const svuint8_t a3 = svld1_u8(ptrue, rp + 64);
                    const svint8_t b2 = svld1_s8(ptrue, bp0 + 64);
                    const svint8_t b3 = svld1_s8(ptrue, bp1 + 64);
                    svusmopa_za32_u8_m(0, ptrue, ptrue, a2, b2);
                    svusmopa_za32_u8_m(1, ptrue, ptrue, a2, b3);
                    svusmopa_za32_u8_m(2, ptrue, ptrue, a3, b2);
                    svusmopa_za32_u8_m(3, ptrue, ptrue, a3, b3);

                    rp += w_stride_b;
                    bp0 += 128;
                    bp1 += 128;
                }
                for (; k < k4_c; ++k) {
                    const svuint8_t a0 = svld1_u8(ptrue, rp);
                    const svuint8_t a1 = svld1_u8(ptrue, rp + 64);
                    const svint8_t b0 = svld1_s8(ptrue, bp0);
                    const svint8_t b1 = svld1_s8(ptrue, bp1);
                    svusmopa_za32_u8_m(0, ptrue, ptrue, a0, b0);
                    svusmopa_za32_u8_m(1, ptrue, ptrue, a0, b1);
                    svusmopa_za32_u8_m(2, ptrue, ptrue, a1, b0);
                    svusmopa_za32_u8_m(3, ptrue, ptrue, a1, b1);
                    rp += w_stride_b;
                    bp0 += 64;
                    bp1 += 64;
                }
            }
        }
    } else {
        for (int dy = 0; dy < 3; ++dy) {
            const std::uint8_t* rbase_y = rows[dy] + static_cast<std::size_t>(ow) * 4u;
            for (int dx = 0; dx < 3; ++dx) {
                const std::uint8_t* rp = rbase_y + static_cast<std::size_t>(dx) * 4u;
                for (int k = 0; k < k4_c; ++k) {
                    const svuint8_t a0 = svld1_u8(ptrue, rp);
                    const svint8_t b0 = svld1_s8(ptrue, bp0);
                    svusmopa_za32_u8_m(0, ptrue, ptrue, a0, b0);
                    if (has_hi) {
                        const svint8_t b1 = svld1_s8(ptrue, bp1);
                        svusmopa_za32_u8_m(1, ptrue, ptrue, a0, b1);
                        if (m1 > 0) {
                            const svuint8_t a1 = svld1_u8(ptrue, rp + 64);
                            svusmopa_za32_u8_m(2, ptrue, ptrue, a1, b0);
                            svusmopa_za32_u8_m(3, ptrue, ptrue, a1, b1);
                        }
                        bp1 += 64;
                    } else if (m1 > 0) {
                        const svuint8_t a1 = svld1_u8(ptrue, rp + 64);
                        svusmopa_za32_u8_m(2, ptrue, ptrue, a1, b0);
                    }
                    rp += w_stride_b;
                    bp0 += 64;
                }
            }
        }
    }
}

__attribute__((always_inline))
inline void SmeAccumPackedTile(const std::uint8_t* ap, int k4, int m1,
                               bool has_hi, const std::int8_t* bp0,
                               const std::int8_t* bp1) __arm_streaming
    __arm_inout("za") {
    const svbool_t ptrue = svptrue_b8();
    svzero_za();
    if (m1 > 0 && has_hi) {
        int k = 0;
        for (; k + 1 < k4; k += 2) {
            const svuint8_t a0 = svld1_u8(ptrue, ap);
            const svuint8_t a1 = svld1_u8(ptrue, ap + 64);
            const svint8_t b0 = svld1_s8(ptrue, bp0);
            const svint8_t b1 = svld1_s8(ptrue, bp1);
            svusmopa_za32_u8_m(0, ptrue, ptrue, a0, b0);
            svusmopa_za32_u8_m(1, ptrue, ptrue, a0, b1);
            svusmopa_za32_u8_m(2, ptrue, ptrue, a1, b0);
            svusmopa_za32_u8_m(3, ptrue, ptrue, a1, b1);
            const svuint8_t a2 = svld1_u8(ptrue, ap + 128);
            const svuint8_t a3 = svld1_u8(ptrue, ap + 192);
            const svint8_t b2 = svld1_s8(ptrue, bp0 + 64);
            const svint8_t b3 = svld1_s8(ptrue, bp1 + 64);
            svusmopa_za32_u8_m(0, ptrue, ptrue, a2, b2);
            svusmopa_za32_u8_m(1, ptrue, ptrue, a2, b3);
            svusmopa_za32_u8_m(2, ptrue, ptrue, a3, b2);
            svusmopa_za32_u8_m(3, ptrue, ptrue, a3, b3);
            ap += 256;
            bp0 += 128;
            bp1 += 128;
        }
        for (; k < k4; ++k) {
            const svuint8_t a0 = svld1_u8(ptrue, ap);
            const svuint8_t a1 = svld1_u8(ptrue, ap + 64);
            const svint8_t b0 = svld1_s8(ptrue, bp0);
            const svint8_t b1 = svld1_s8(ptrue, bp1);
            svusmopa_za32_u8_m(0, ptrue, ptrue, a0, b0);
            svusmopa_za32_u8_m(1, ptrue, ptrue, a0, b1);
            svusmopa_za32_u8_m(2, ptrue, ptrue, a1, b0);
            svusmopa_za32_u8_m(3, ptrue, ptrue, a1, b1);
            ap += 128;
            bp0 += 64;
            bp1 += 64;
        }
    } else {
        for (int k = 0; k < k4; ++k) {
            const svuint8_t a0 = svld1_u8(ptrue, ap);
            const svint8_t b0 = svld1_s8(ptrue, bp0);
            svusmopa_za32_u8_m(0, ptrue, ptrue, a0, b0);
            if (has_hi) {
                const svint8_t b1 = svld1_s8(ptrue, bp1);
                svusmopa_za32_u8_m(1, ptrue, ptrue, a0, b1);
                if (m1 > 0) {
                    const svuint8_t a1 = svld1_u8(ptrue, ap + 64);
                    svusmopa_za32_u8_m(2, ptrue, ptrue, a1, b0);
                    svusmopa_za32_u8_m(3, ptrue, ptrue, a1, b1);
                }
                bp1 += 64;
            } else if (m1 > 0) {
                const svuint8_t a1 = svld1_u8(ptrue, ap + 64);
                svusmopa_za32_u8_m(2, ptrue, ptrue, a1, b0);
            }
            ap += 128;
            bp0 += 64;
        }
    }
}

template <int kQuantMode>
__arm_new("za") __arm_locally_streaming
void SmeConv3x3StripU8Impl(int strip_rows, int pre_ow, int oc_g, int k4_c,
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

    for (int sr = 0; sr < strip_rows; ++sr) {
        const std::uint8_t* rows[3] = {row_ptrs[sr], row_ptrs[sr + 1],
                                       row_ptrs[sr + 2]};
        std::uint8_t* out_row_g =
            out_strip_g + static_cast<std::size_t>(sr) * out_line_b;

        for (int ow = 0; ow < pre_ow; ow += 32) {
            const int m_rem = std::min(32, pre_ow - ow);
            const int m0 = std::min(16, m_rem);
            const int m1 = std::max(0, m_rem - 16);

            for (int oc = 0; oc < oc_g; oc += 32) {
                const bool has_hi = (oc + 16 < oc_g);
                const svbool_t pg0 = svwhilelt_b32(oc, oc_g);
                const svbool_t pg1 =
                    has_hi ? svwhilelt_b32(oc + 16, oc_g) : svpfalse_b();

                const std::int8_t* bp0 =
                    b_pack_g + static_cast<std::size_t>(oc / 16) * panel_bytes;
                const std::int8_t* bp1 = bp0 + panel_bytes;

                SmeAccum3x3Tile(rows, ow, k4_c, w_stride_b, m1, has_hi, bp0, bp1);

                const svint32_t off0 = svld1_s32(pg0, off_g + oc);
                const svfloat32_t sc0 = svld1_f32(pg0, sc_g + oc);
                const svfloat32_t bi0 = svld1_f32(pg0, bi_g + oc);
                const svint32_t off1 =
                    has_hi ? svld1_s32(pg1, off_g + oc + 16) : svdup_n_s32(0);
                const svfloat32_t sc1 =
                    has_hi ? svld1_f32(pg1, sc_g + oc + 16) : svdup_n_f32(0.0f);
                const svfloat32_t bi1 =
                    has_hi ? svld1_f32(pg1, bi_g + oc + 16) : svdup_n_f32(0.0f);

                std::uint8_t* dst0 = out_row_g +
                                     static_cast<std::size_t>(ow) * row_stride_b +
                                     static_cast<std::size_t>(oc) * out_bpe;
                DrainZaTile16Rows<kQuantMode, 0, 1>(
                    m0, has_hi, pg0, pg1, off0, sc0, bi0, off1, sc1, bi1, dst0,
                    row_stride_b, qmax);
                if (m1 > 0) {
                    DrainZaTile16Rows<kQuantMode, 2, 3>(
                        m1, has_hi, pg0, pg1, off0, sc0, bi0, off1, sc1, bi1,
                        dst0 + 16u * row_stride_b, row_stride_b, qmax);
                }
            }
        }
    }
}

template <int kQuantMode>
__arm_new("za") __arm_locally_streaming
void SmeGemmPackedU8Impl(int row_count, int oc_g, int k4,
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

    for (int m = 0; m < row_count; m += 32) {
        const int m_rem = std::min(32, row_count - m);
        const int m0 = std::min(16, m_rem);
        const int m1 = std::max(0, m_rem - 16);
        const std::uint8_t* ap_base =
            a_pack + static_cast<std::size_t>(m / 32) * a_block_bytes;

        for (int oc = 0; oc < oc_g; oc += 32) {
            const bool has_hi = (oc + 16 < oc_g);
            const svbool_t pg0 = svwhilelt_b32(oc, oc_g);
            const svbool_t pg1 =
                has_hi ? svwhilelt_b32(oc + 16, oc_g) : svpfalse_b();
            const std::int8_t* bp0 =
                b_pack_g + static_cast<std::size_t>(oc / 16) * b_panel_bytes;
            const std::int8_t* bp1 = bp0 + b_panel_bytes;

            SmeAccumPackedTile(ap_base, k4, m1, has_hi, bp0, bp1);

            const svint32_t off0 = svld1_s32(pg0, off_g + oc);
            const svfloat32_t sc0 = svld1_f32(pg0, sc_g + oc);
            const svfloat32_t bi0 = svld1_f32(pg0, bi_g + oc);
            const svint32_t off1 =
                has_hi ? svld1_s32(pg1, off_g + oc + 16) : svdup_n_s32(0);
            const svfloat32_t sc1 =
                has_hi ? svld1_f32(pg1, sc_g + oc + 16) : svdup_n_f32(0.0f);
            const svfloat32_t bi1 =
                has_hi ? svld1_f32(pg1, bi_g + oc + 16) : svdup_n_f32(0.0f);

            std::uint8_t* dst0 = out_base +
                                 static_cast<std::size_t>(m) * row_stride_b +
                                 static_cast<std::size_t>(oc) * out_bpe;
            DrainZaTile16Rows<kQuantMode, 0, 1>(
                m0, has_hi, pg0, pg1, off0, sc0, bi0, off1, sc1, bi1, dst0,
                row_stride_b, qmax);
            if (m1 > 0) {
                DrainZaTile16Rows<kQuantMode, 2, 3>(
                    m1, has_hi, pg0, pg1, off0, sc0, bi0, off1, sc1, bi1,
                    dst0 + 16u * row_stride_b, row_stride_b, qmax);
            }
        }
    }
}

template <int kQuantMode>
__arm_new("za") __arm_locally_streaming
void SmeConv3x3RowU16Impl(int pre_ow, int oc_g, int k4_c, int width_stride,
                          const std::uint8_t* r0_hi, const std::uint8_t* r1_hi,
                          const std::uint8_t* r2_hi, const std::uint8_t* r0_lo,
                          const std::uint8_t* r1_lo, const std::uint8_t* r2_lo,
                          const std::int8_t* b_pack_g,
                          const std::int64_t* off_g, const float* sc_g,
                          const float* bi_g, std::uint8_t* out_row_g,
                          int out_ch_total, float qmax) {
    const svbool_t ptrue32 = svptrue_b32();
    const std::size_t out_bpe =
        (kQuantMode == kQuantModeU8)
            ? 1u
            : ((kQuantMode == kQuantModeU16 || kQuantMode == kQuantModeI16) ? 2u : 4u);
    const std::size_t row_stride_b = static_cast<std::size_t>(out_ch_total) * out_bpe;
    const std::size_t panel_bytes = static_cast<std::size_t>(9 * k4_c) * 64u;
    const std::size_t w_stride_b = static_cast<std::size_t>(width_stride) * 4u;
    const std::uint8_t* rows_hi[3] = {r0_hi, r1_hi, r2_hi};
    const std::uint8_t* rows_lo[3] = {r0_lo, r1_lo, r2_lo};

    alignas(64) std::int32_t acc_hi[32][32];

    for (int ow = 0; ow < pre_ow; ow += 32) {
        const int m_rem = std::min(32, pre_ow - ow);
        const int m0 = std::min(16, m_rem);
        const int m1 = std::max(0, m_rem - 16);
        for (int oc = 0; oc < oc_g; oc += 32) {
            const bool has_hi = (oc + 16 < oc_g);
            const svbool_t pg0 = svwhilelt_b32(oc, oc_g);
            const svbool_t pg1 =
                has_hi ? svwhilelt_b32(oc + 16, oc_g) : svpfalse_b();
            const std::int8_t* bp0 =
                b_pack_g + static_cast<std::size_t>(oc / 16) * panel_bytes;
            const std::int8_t* bp1 = bp0 + panel_bytes;

            SmeAccum3x3Tile(rows_hi, ow, k4_c, w_stride_b, m1, has_hi, bp0, bp1);
            for (int row = 0; row < m0; ++row) {
                svst1_hor_za32(0, static_cast<std::uint32_t>(row), ptrue32,
                               &acc_hi[row][0]);
                if (has_hi) {
                    svst1_hor_za32(1, static_cast<std::uint32_t>(row), ptrue32,
                                   &acc_hi[row][16]);
                }
            }
            for (int row = 0; row < m1; ++row) {
                svst1_hor_za32(2, static_cast<std::uint32_t>(row), ptrue32,
                               &acc_hi[16 + row][0]);
                if (has_hi) {
                    svst1_hor_za32(3, static_cast<std::uint32_t>(row), ptrue32,
                                   &acc_hi[16 + row][16]);
                }
            }

            SmeAccum3x3Tile(rows_lo, ow, k4_c, w_stride_b, m1, has_hi, bp0, bp1);

            const svint64_t off0_lo = svld1_s64(svunpklo_b(pg0), off_g + oc);
            const svint64_t off0_hi = svld1_s64(svunpkhi_b(pg0), off_g + oc + 8);
            const svfloat32_t sc0 = svld1_f32(pg0, sc_g + oc);
            const svfloat32_t bi0 = svld1_f32(pg0, bi_g + oc);
            const svint64_t off1_lo =
                has_hi ? svld1_s64(svunpklo_b(pg1), off_g + oc + 16)
                       : svdup_n_s64(0);
            const svint64_t off1_hi =
                has_hi ? svld1_s64(svunpkhi_b(pg1), off_g + oc + 24)
                       : svdup_n_s64(0);
            const svfloat32_t sc1 =
                has_hi ? svld1_f32(pg1, sc_g + oc + 16) : svdup_n_f32(0.0f);
            const svfloat32_t bi1 =
                has_hi ? svld1_f32(pg1, bi_g + oc + 16) : svdup_n_f32(0.0f);

            std::uint8_t* dst0 = out_row_g +
                                 static_cast<std::size_t>(ow) * row_stride_b +
                                 static_cast<std::size_t>(oc) * out_bpe;
            DrainZaTile16RowsU16<kQuantMode, 0, 1, 0>(
                m0, has_hi, pg0, pg1, acc_hi, off0_lo, off0_hi, sc0, bi0,
                off1_lo, off1_hi, sc1, bi1, dst0, row_stride_b, qmax);
            if (m1 > 0) {
                DrainZaTile16RowsU16<kQuantMode, 2, 3, 16>(
                    m1, has_hi, pg0, pg1, acc_hi, off0_lo, off0_hi, sc0, bi0,
                    off1_lo, off1_hi, sc1, bi1, dst0 + 16u * row_stride_b,
                    row_stride_b, qmax);
            }
        }
    }
}

template <int kQuantMode>
__arm_new("za") __arm_locally_streaming
void SmeGemmPackedU16Impl(int row_count, int oc_g, int k4,
                          const std::uint8_t* a_hi_pack,
                          const std::uint8_t* a_lo_pack,
                          const std::int8_t* b_pack_g,
                          const std::int64_t* off_g, const float* sc_g,
                          const float* bi_g, std::uint8_t* out_base,
                          int out_ch_total, float qmax) {
    const svbool_t ptrue32 = svptrue_b32();
    const std::size_t out_bpe =
        (kQuantMode == kQuantModeU8)
            ? 1u
            : ((kQuantMode == kQuantModeU16 || kQuantMode == kQuantModeI16) ? 2u : 4u);
    const std::size_t row_stride_b = static_cast<std::size_t>(out_ch_total) * out_bpe;
    const std::size_t b_panel_bytes = static_cast<std::size_t>(k4) * 64u;
    const std::size_t a_block_bytes = static_cast<std::size_t>(k4) * 128u;

    alignas(64) std::int32_t acc_hi[32][32];

    for (int m = 0; m < row_count; m += 32) {
        const int m_rem = std::min(32, row_count - m);
        const int m0 = std::min(16, m_rem);
        const int m1 = std::max(0, m_rem - 16);
        const std::uint8_t* ap_hi =
            a_hi_pack + static_cast<std::size_t>(m / 32) * a_block_bytes;
        const std::uint8_t* ap_lo =
            a_lo_pack + static_cast<std::size_t>(m / 32) * a_block_bytes;

        for (int oc = 0; oc < oc_g; oc += 32) {
            const bool has_hi = (oc + 16 < oc_g);
            const svbool_t pg0 = svwhilelt_b32(oc, oc_g);
            const svbool_t pg1 =
                has_hi ? svwhilelt_b32(oc + 16, oc_g) : svpfalse_b();
            const std::int8_t* bp0 =
                b_pack_g + static_cast<std::size_t>(oc / 16) * b_panel_bytes;
            const std::int8_t* bp1 = bp0 + b_panel_bytes;

            SmeAccumPackedTile(ap_hi, k4, m1, has_hi, bp0, bp1);
            for (int row = 0; row < m0; ++row) {
                svst1_hor_za32(0, static_cast<std::uint32_t>(row), ptrue32,
                               &acc_hi[row][0]);
                if (has_hi) {
                    svst1_hor_za32(1, static_cast<std::uint32_t>(row), ptrue32,
                                   &acc_hi[row][16]);
                }
            }
            for (int row = 0; row < m1; ++row) {
                svst1_hor_za32(2, static_cast<std::uint32_t>(row), ptrue32,
                               &acc_hi[16 + row][0]);
                if (has_hi) {
                    svst1_hor_za32(3, static_cast<std::uint32_t>(row), ptrue32,
                                   &acc_hi[16 + row][16]);
                }
            }

            SmeAccumPackedTile(ap_lo, k4, m1, has_hi, bp0, bp1);

            const svint64_t off0_lo = svld1_s64(svunpklo_b(pg0), off_g + oc);
            const svint64_t off0_hi = svld1_s64(svunpkhi_b(pg0), off_g + oc + 8);
            const svfloat32_t sc0 = svld1_f32(pg0, sc_g + oc);
            const svfloat32_t bi0 = svld1_f32(pg0, bi_g + oc);
            const svint64_t off1_lo =
                has_hi ? svld1_s64(svunpklo_b(pg1), off_g + oc + 16)
                       : svdup_n_s64(0);
            const svint64_t off1_hi =
                has_hi ? svld1_s64(svunpkhi_b(pg1), off_g + oc + 24)
                       : svdup_n_s64(0);
            const svfloat32_t sc1 =
                has_hi ? svld1_f32(pg1, sc_g + oc + 16) : svdup_n_f32(0.0f);
            const svfloat32_t bi1 =
                has_hi ? svld1_f32(pg1, bi_g + oc + 16) : svdup_n_f32(0.0f);

            std::uint8_t* dst0 = out_base +
                                 static_cast<std::size_t>(m) * row_stride_b +
                                 static_cast<std::size_t>(oc) * out_bpe;
            DrainZaTile16RowsU16<kQuantMode, 0, 1, 0>(
                m0, has_hi, pg0, pg1, acc_hi, off0_lo, off0_hi, sc0, bi0,
                off1_lo, off1_hi, sc1, bi1, dst0, row_stride_b, qmax);
            if (m1 > 0) {
                DrainZaTile16RowsU16<kQuantMode, 2, 3, 16>(
                    m1, has_hi, pg0, pg1, acc_hi, off0_lo, off0_hi, sc0, bi0,
                    off1_lo, off1_hi, sc1, bi1, dst0 + 16u * row_stride_b,
                    row_stride_b, qmax);
            }
        }
    }
}

}  // namespace

bool Arm64SmeCompiled() { return true; }

void Arm64SmeConv3x3StripU8(int quant_mode, int strip_rows, int pre_ow,
                            int oc_g, int k4_c, int width_stride,
                            const std::uint8_t* const* row_ptrs,
                            const std::int8_t* b_pack_g,
                            const std::int32_t* off_g, const float* sc_g,
                            const float* bi_g, std::uint8_t* out_strip_g,
                            int out_ch_total, float qmax) {
    AXJOINT_DISPATCH_U8_U16_F32(
        SmeConv3x3StripU8Impl, strip_rows, pre_ow, oc_g, k4_c, width_stride,
        row_ptrs, b_pack_g, off_g, sc_g, bi_g, out_strip_g, out_ch_total, qmax);
}

void Arm64SmeGemmPackedU8(int quant_mode, int row_count, int oc_g, int k4,
                          const std::uint8_t* a_pack,
                          const std::int8_t* b_pack_g,
                          const std::int32_t* off_g, const float* sc_g,
                          const float* bi_g, std::uint8_t* out_base,
                          int out_ch_total, float qmax) {
    AXJOINT_DISPATCH_U8_U16_F32(SmeGemmPackedU8Impl, row_count, oc_g, k4,
                                a_pack, b_pack_g, off_g, sc_g, bi_g, out_base,
                                out_ch_total, qmax);
}

void Arm64SmeConv3x3RowU16(int quant_mode, int pre_ow, int oc_g, int k4_c,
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
    AXJOINT_DISPATCH_U16_F32_U8(SmeConv3x3RowU16Impl, pre_ow, oc_g, k4_c,
                                width_stride, r0_hi, r1_hi, r2_hi, r0_lo,
                                r1_lo, r2_lo, b_pack_g, off_g, sc_g, bi_g,
                                out_row_g, out_ch_total, qmax);
}

void Arm64SmeGemmPackedU16(int quant_mode, int row_count, int oc_g, int k4,
                           const std::uint8_t* a_hi_pack,
                           const std::uint8_t* a_lo_pack,
                           const std::int8_t* b_pack_g,
                           const std::int64_t* off_g, const float* sc_g,
                           const float* bi_g, std::uint8_t* out_base,
                           int out_ch_total, float qmax) {
    AXJOINT_DISPATCH_U16_F32_U8(SmeGemmPackedU16Impl, row_count, oc_g, k4,
                                a_hi_pack, a_lo_pack, b_pack_g, off_g, sc_g,
                                bi_g, out_base, out_ch_total, qmax);
}

}  // namespace axjoint::detail

#else  // !defined(__ARM_FEATURE_SME)

namespace axjoint::detail {

bool Arm64SmeCompiled() { return false; }

AXJOINT_DEFINE_UNSUPPORTED_CONV_KERNELS(Arm64Sme)

}  // namespace axjoint::detail

#endif  // defined(__ARM_FEATURE_SME)
#endif  // defined(__aarch64__)
