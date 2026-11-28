// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 kojimako.

// ARM64 NEON SubIP and pooling kernels (depthwise conv, NHWC max-pool,
// YUV_CCM, FMA vector ops, PACK/UNPACK, and 1D conversions/fills).
//
// Floating-point epilogues use `vrndnq_f32` (round-to-nearest-even) under
// `-ffp-contract=off -fno-fast-math`.
//
#include "kernels_simd.hpp"

#if defined(__aarch64__)

#include <arm_neon.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

#include "kernels_common.hpp"

namespace axjoint::detail {
namespace {

inline void DepthwiseEpilogue16(int32x4_t acc0, int32x4_t acc1,
                                int32x4_t acc2, int32x4_t acc3,
                                const std::int32_t* offset, const float* scale,
                                const float* bias, std::uint8_t* dst,
                                int quant_mode, float qmax, int lanes) {
    const int32x4_t h0 = vaddq_s32(vshlq_n_s32(acc0, 1), vld1q_s32(offset + 0));
    const int32x4_t h1 = vaddq_s32(vshlq_n_s32(acc1, 1), vld1q_s32(offset + 4));
    const int32x4_t h2 = vaddq_s32(vshlq_n_s32(acc2, 1), vld1q_s32(offset + 8));
    const int32x4_t h3 = vaddq_s32(vshlq_n_s32(acc3, 1), vld1q_s32(offset + 12));
    const float32x4_t y0 =
        vaddq_f32(vmulq_f32(vcvtq_f32_s32(h0), vld1q_f32(scale + 0)),
                  vld1q_f32(bias + 0));
    const float32x4_t y1 =
        vaddq_f32(vmulq_f32(vcvtq_f32_s32(h1), vld1q_f32(scale + 4)),
                  vld1q_f32(bias + 4));
    const float32x4_t y2 =
        vaddq_f32(vmulq_f32(vcvtq_f32_s32(h2), vld1q_f32(scale + 8)),
                  vld1q_f32(bias + 8));
    const float32x4_t y3 =
        vaddq_f32(vmulq_f32(vcvtq_f32_s32(h3), vld1q_f32(scale + 12)),
                  vld1q_f32(bias + 12));

    if (quant_mode == kQuantModeU8) {
        const float32x4_t zero = vdupq_n_f32(0.0f);
        const float32x4_t limit = vdupq_n_f32(qmax);
        const uint32x4_t u0 =
            vcvtq_u32_f32(vminq_f32(vmaxq_f32(vrndnq_f32(y0), zero), limit));
        const uint32x4_t u1 =
            vcvtq_u32_f32(vminq_f32(vmaxq_f32(vrndnq_f32(y1), zero), limit));
        const uint32x4_t u2 =
            vcvtq_u32_f32(vminq_f32(vmaxq_f32(vrndnq_f32(y2), zero), limit));
        const uint32x4_t u3 =
            vcvtq_u32_f32(vminq_f32(vmaxq_f32(vrndnq_f32(y3), zero), limit));
        const uint16x8_t pack01 = vcombine_u16(vqmovn_u32(u0), vqmovn_u32(u1));
        const uint16x8_t pack23 = vcombine_u16(vqmovn_u32(u2), vqmovn_u32(u3));
        const uint8x16_t packed =
            vcombine_u8(vqmovn_u16(pack01), vqmovn_u16(pack23));
        if (lanes >= 16) {
            vst1q_u8(dst, packed);
        } else {
            std::uint8_t tail[16];
            vst1q_u8(tail, packed);
            std::memcpy(dst, tail, static_cast<std::size_t>(lanes));
        }
    } else if (quant_mode == kQuantModeU16) {
        const float32x4_t zero = vdupq_n_f32(0.0f);
        const float32x4_t limit = vdupq_n_f32(65535.0f);
        const uint16x8_t pack01 = vcombine_u16(
            vqmovn_u32(vcvtq_u32_f32(vminq_f32(vmaxq_f32(vrndnq_f32(y0), zero), limit))),
            vqmovn_u32(vcvtq_u32_f32(vminq_f32(vmaxq_f32(vrndnq_f32(y1), zero), limit))));
        const uint16x8_t pack23 = vcombine_u16(
            vqmovn_u32(vcvtq_u32_f32(vminq_f32(vmaxq_f32(vrndnq_f32(y2), zero), limit))),
            vqmovn_u32(vcvtq_u32_f32(vminq_f32(vmaxq_f32(vrndnq_f32(y3), zero), limit))));
        if (lanes >= 16) {
            std::uint16_t* dst16 = reinterpret_cast<std::uint16_t*>(dst);
            vst1q_u16(dst16, pack01);
            vst1q_u16(dst16 + 8, pack23);
        } else {
            std::uint16_t tail[16];
            vst1q_u16(tail, pack01);
            vst1q_u16(tail + 8, pack23);
            std::memcpy(dst, tail, static_cast<std::size_t>(lanes) * 2u);
        }
    } else if (quant_mode == kQuantModeI16) {
        const float32x4_t lo_lim = vdupq_n_f32(-32768.0f);
        const float32x4_t hi_lim = vdupq_n_f32(32767.0f);
        const int16x8_t pack01 = vcombine_s16(
            vqmovn_s32(vcvtq_s32_f32(vminq_f32(vmaxq_f32(vrndnq_f32(y0), lo_lim), hi_lim))),
            vqmovn_s32(vcvtq_s32_f32(vminq_f32(vmaxq_f32(vrndnq_f32(y1), lo_lim), hi_lim))));
        const int16x8_t pack23 = vcombine_s16(
            vqmovn_s32(vcvtq_s32_f32(vminq_f32(vmaxq_f32(vrndnq_f32(y2), lo_lim), hi_lim))),
            vqmovn_s32(vcvtq_s32_f32(vminq_f32(vmaxq_f32(vrndnq_f32(y3), lo_lim), hi_lim))));
        if (lanes >= 16) {
            std::int16_t* dst16 = reinterpret_cast<std::int16_t*>(dst);
            vst1q_s16(dst16, pack01);
            vst1q_s16(dst16 + 8, pack23);
        } else {
            std::int16_t tail[16];
            vst1q_s16(tail, pack01);
            vst1q_s16(tail + 8, pack23);
            std::memcpy(dst, tail, static_cast<std::size_t>(lanes) * 2u);
        }
    } else {
        if (lanes >= 16) {
            float* dst_f32 = reinterpret_cast<float*>(dst);
            vst1q_f32(dst_f32 + 0, y0);
            vst1q_f32(dst_f32 + 4, y1);
            vst1q_f32(dst_f32 + 8, y2);
            vst1q_f32(dst_f32 + 12, y3);
        } else {
            float tail[16];
            vst1q_f32(tail + 0, y0);
            vst1q_f32(tail + 4, y1);
            vst1q_f32(tail + 8, y2);
            vst1q_f32(tail + 12, y3);
            std::memcpy(dst, tail, static_cast<std::size_t>(lanes) * 4u);
        }
    }
}

}  // namespace


void Arm64DepthwiseRowU8(const std::uint8_t* x_n, std::uint8_t* out_row,
                         const ConvGeometry& geometry, int oh,
                         const std::int8_t* weights,
                         const std::int32_t* offset, const float* scale,
                         const float* bias, std::uint8_t pad_value) {
    const uint8x16_t pad_vec = vdupq_n_u8(pad_value);
    const std::size_t out_bpe = static_cast<std::size_t>(geometry.out_bpe);

    for (int ow = 0; ow < geometry.out_w; ++ow) {
        std::uint8_t* out_pixel =
            out_row + static_cast<std::size_t>(ow) * geometry.in_c * out_bpe;
        const int ih0 = oh * geometry.stride_h - geometry.pad_top;
        const int iw0 = ow * geometry.stride_w - geometry.pad_left;

        for (int c_base = 0; c_base < geometry.in_c; c_base += 16) {
            const int lanes = std::min(16, geometry.in_c - c_base);
            int32x4_t acc0 = vdupq_n_s32(0);
            int32x4_t acc1 = vdupq_n_s32(0);
            int32x4_t acc2 = vdupq_n_s32(0);
            int32x4_t acc3 = vdupq_n_s32(0);

            for (int dy = 0; dy < geometry.kernel_h; ++dy) {
                const int ih = ih0 + dy;
                const bool row_ok = (ih >= 0 && ih < geometry.in_h);
                for (int dx = 0; dx < geometry.kernel_w; ++dx) {
                    const int iw = iw0 + dx;
                    uint8x16_t xv;
                    if (row_ok && iw >= 0 && iw < geometry.in_w) {
                        const std::uint8_t* xp =
                            x_n +
                            (static_cast<std::size_t>(ih) * geometry.in_w + iw) *
                                geometry.in_c +
                            c_base;
                        if (lanes == 16) {
                            xv = vld1q_u8(xp);
                        } else {
                            std::uint8_t tail[16] = {};
                            std::memcpy(tail, xp, static_cast<std::size_t>(lanes));
                            xv = vld1q_u8(tail);
                        }
                    } else {
                        xv = pad_vec;
                    }
                    const int8x16_t wv = vld1q_s8(
                        weights +
                        static_cast<std::size_t>(dy * geometry.kernel_w + dx) *
                            geometry.channel_pad16 +
                        c_base);
                    const int16x8_t x_lo =
                        vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(xv)));
                    const int16x8_t x_hi =
                        vreinterpretq_s16_u16(vmovl_u8(vget_high_u8(xv)));
                    const int16x8_t w_lo = vmovl_s8(vget_low_s8(wv));
                    const int16x8_t w_hi = vmovl_s8(vget_high_s8(wv));
                    acc0 = vmlal_s16(acc0, vget_low_s16(x_lo), vget_low_s16(w_lo));
                    acc1 = vmlal_s16(acc1, vget_high_s16(x_lo), vget_high_s16(w_lo));
                    acc2 = vmlal_s16(acc2, vget_low_s16(x_hi), vget_low_s16(w_hi));
                    acc3 = vmlal_s16(acc3, vget_high_s16(x_hi), vget_high_s16(w_hi));
                }
            }
            DepthwiseEpilogue16(acc0, acc1, acc2, acc3, offset + c_base,
                                scale + c_base, bias + c_base,
                                out_pixel + static_cast<std::size_t>(c_base) * out_bpe,
                                geometry.quant_mode, geometry.qmax, lanes);
        }
    }
}

void Arm64MaxPoolRowU8(const std::uint8_t* x_n, std::uint8_t* y_row,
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
            for (; c + 16 <= channels; c += 16) {
                const uint8x16_t m0 =
                    vmaxq_u8(vld1q_u8(p00 + c), vld1q_u8(p01 + c));
                const uint8x16_t m1 =
                    vmaxq_u8(vld1q_u8(p10 + c), vld1q_u8(p11 + c));
                vst1q_u8(dst + c, vmaxq_u8(m0, m1));
            }
            for (; c < channels; ++c) {
                const std::uint8_t top = std::max(p00[c], p01[c]);
                const std::uint8_t bot = std::max(p10[c], p11[c]);
                dst[c] = std::max(top, bot);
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
                    for (; c + 16 <= channels; c += 16) {
                        vst1q_u8(dst + c,
                                 vmaxq_u8(vld1q_u8(dst + c), vld1q_u8(src + c)));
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

void Arm64YuvCcmRow(const std::uint8_t* y_row, const std::uint8_t* uv_row,
                    std::uint8_t* dst, int width, int chroma_format,
                    const std::int32_t matrix[4][3],
                    const std::int32_t offset[4]) {
    int col = 0;
    if (chroma_format == 0) {
        const int32x4_t m00 = vdupq_n_s32(matrix[0][0]);
        const int32x4_t m01 = vdupq_n_s32(matrix[0][1]);
        const int32x4_t m02 = vdupq_n_s32(matrix[0][2]);
        const int32x4_t o0 = vdupq_n_s32(offset[0]);
        const int32x4_t m10 = vdupq_n_s32(matrix[1][0]);
        const int32x4_t m11 = vdupq_n_s32(matrix[1][1]);
        const int32x4_t m12 = vdupq_n_s32(matrix[1][2]);
        const int32x4_t o1 = vdupq_n_s32(offset[1]);
        const int32x4_t m20 = vdupq_n_s32(matrix[2][0]);
        const int32x4_t m21 = vdupq_n_s32(matrix[2][1]);
        const int32x4_t m22 = vdupq_n_s32(matrix[2][2]);
        const int32x4_t o2 = vdupq_n_s32(offset[2]);
        const int32x4_t m30 = vdupq_n_s32(matrix[3][0]);
        const int32x4_t m31 = vdupq_n_s32(matrix[3][1]);
        const int32x4_t m32 = vdupq_n_s32(matrix[3][2]);
        const int32x4_t o3 = vdupq_n_s32(offset[3]);

        auto calc4 = [](int32x4_t yv, int32x4_t uv, int32x4_t vv, int32x4_t c0,
                        int32x4_t c1, int32x4_t c2, int32x4_t ov) {
            const int32x4_t sum =
                vmlaq_s32(vmlaq_s32(vmlaq_s32(ov, yv, c0), uv, c1), vv, c2);
            return vshrq_n_s32(sum, 12);
        };
        auto pack8 = [](int32x4_t lo, int32x4_t hi) {
            return vqmovun_s16(vcombine_s16(vqmovn_s32(lo), vqmovn_s32(hi)));
        };

        for (; col + 8 <= width; col += 8) {
            const uint8x8_t y8 = vld1_u8(y_row + col);
            const uint8x8_t uv8 = vld1_u8(uv_row + col);
            const uint8x8x2_t unzipped = vuzp_u8(uv8, uv8);
            const uint8x8_t chroma_u8 =
                vzip_u8(unzipped.val[0], unzipped.val[0]).val[0];
            const uint8x8_t chroma_v8 =
                vzip_u8(unzipped.val[1], unzipped.val[1]).val[0];

            const uint16x8_t y16 = vmovl_u8(y8);
            const uint16x8_t chroma_u16 = vmovl_u8(chroma_u8);
            const uint16x8_t chroma_v16 = vmovl_u8(chroma_v8);
            const int32x4_t ylo =
                vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(y16)));
            const int32x4_t yhi =
                vreinterpretq_s32_u32(vmovl_u16(vget_high_u16(y16)));
            const int32x4_t ulo =
                vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(chroma_u16)));
            const int32x4_t uhi =
                vreinterpretq_s32_u32(vmovl_u16(vget_high_u16(chroma_u16)));
            const int32x4_t vlo =
                vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(chroma_v16)));
            const int32x4_t vhi =
                vreinterpretq_s32_u32(vmovl_u16(vget_high_u16(chroma_v16)));

            uint8x8x4_t out4;
            out4.val[0] = pack8(calc4(ylo, ulo, vlo, m00, m01, m02, o0),
                                calc4(yhi, uhi, vhi, m00, m01, m02, o0));
            out4.val[1] = pack8(calc4(ylo, ulo, vlo, m10, m11, m12, o1),
                                calc4(yhi, uhi, vhi, m10, m11, m12, o1));
            out4.val[2] = pack8(calc4(ylo, ulo, vlo, m20, m21, m22, o2),
                                calc4(yhi, uhi, vhi, m20, m21, m22, o2));
            out4.val[3] = pack8(calc4(ylo, ulo, vlo, m30, m31, m32, o3),
                                calc4(yhi, uhi, vhi, m30, m31, m32, o3));
            vst4_u8(dst + static_cast<std::size_t>(col) * 4u, out4);
        }
    }

    for (; col < width; ++col) {
        const std::int32_t luma = y_row[col];
        const std::int32_t first = uv_row[col & ~1];
        const std::int32_t second = uv_row[(col & ~1) + 1];
        const std::int32_t u_sample = (chroma_format == 0) ? first : second;
        const std::int32_t v_sample = (chroma_format == 0) ? second : first;
        for (int channel = 0; channel < 4; ++channel) {
            const std::int32_t accumulated =
                matrix[channel][0] * luma + matrix[channel][1] * u_sample +
                matrix[channel][2] * v_sample + offset[channel];
            const std::int32_t value = accumulated >> 12;
            dst[col * 4 + channel] =
                static_cast<std::uint8_t>(std::clamp(value, 0, 255));
        }
    }
}

void Arm64FmaBinop(int wire_op, float* dst, const float* src_a,
                   const float* src_b, bool b_scalar, float scalar_b,
                   int count) {
    int i = 0;
    if (!b_scalar) {
        if (wire_op == 6) {
            for (; i + 4 <= count; i += 4) {
                vst1q_f32(dst + i, vaddq_f32(vld1q_f32(src_a + i), vld1q_f32(src_b + i)));
            }
            for (; i < count; ++i) {
                dst[i] = src_a[i] + src_b[i];
            }
        } else if (wire_op == 7) {
            for (; i + 4 <= count; i += 4) {
                vst1q_f32(dst + i, vsubq_f32(vld1q_f32(src_a + i), vld1q_f32(src_b + i)));
            }
            for (; i < count; ++i) {
                dst[i] = src_a[i] - src_b[i];
            }
        } else if (wire_op == 11) {
            for (; i + 4 <= count; i += 4) {
                vst1q_f32(dst + i, vmulq_f32(vld1q_f32(src_a + i), vld1q_f32(src_b + i)));
            }
            for (; i < count; ++i) {
                dst[i] = src_a[i] * src_b[i];
            }
        } else {
            for (; i + 4 <= count; i += 4) {
                vst1q_f32(dst + i, vdivq_f32(vld1q_f32(src_a + i), vld1q_f32(src_b + i)));
            }
            for (; i < count; ++i) {
                dst[i] = src_a[i] / src_b[i];
            }
        }
    } else {
        const float32x4_t vc = vdupq_n_f32(scalar_b);
        if (wire_op == 6) {
            for (; i + 4 <= count; i += 4) {
                vst1q_f32(dst + i, vaddq_f32(vld1q_f32(src_a + i), vc));
            }
            for (; i < count; ++i) {
                dst[i] = src_a[i] + scalar_b;
            }
        } else if (wire_op == 7) {
            for (; i + 4 <= count; i += 4) {
                vst1q_f32(dst + i, vsubq_f32(vld1q_f32(src_a + i), vc));
            }
            for (; i < count; ++i) {
                dst[i] = src_a[i] - scalar_b;
            }
        } else if (wire_op == 11) {
            for (; i + 4 <= count; i += 4) {
                vst1q_f32(dst + i, vmulq_f32(vld1q_f32(src_a + i), vc));
            }
            for (; i < count; ++i) {
                dst[i] = src_a[i] * scalar_b;
            }
        } else {
            for (; i + 4 <= count; i += 4) {
                vst1q_f32(dst + i, vdivq_f32(vld1q_f32(src_a + i), vc));
            }
            for (; i < count; ++i) {
                dst[i] = src_a[i] / scalar_b;
            }
        }
    }
}

void Arm64FmaQuantizeU8(std::uint8_t* dst, const float* src, int count) {
    const float32x4_t zero = vdupq_n_f32(0.0f);
    const float32x4_t limit = vdupq_n_f32(255.0f);
    int i = 0;
    for (; i + 16 <= count; i += 16) {
        const uint32x4_t u0 = vcvtq_u32_f32(
            vminq_f32(vmaxq_f32(vrndnq_f32(vld1q_f32(src + i + 0)), zero), limit));
        const uint32x4_t u1 = vcvtq_u32_f32(
            vminq_f32(vmaxq_f32(vrndnq_f32(vld1q_f32(src + i + 4)), zero), limit));
        const uint32x4_t u2 = vcvtq_u32_f32(
            vminq_f32(vmaxq_f32(vrndnq_f32(vld1q_f32(src + i + 8)), zero), limit));
        const uint32x4_t u3 = vcvtq_u32_f32(
            vminq_f32(vmaxq_f32(vrndnq_f32(vld1q_f32(src + i + 12)), zero), limit));
        const uint16x8_t pack01 = vcombine_u16(vqmovn_u32(u0), vqmovn_u32(u1));
        const uint16x8_t pack23 = vcombine_u16(vqmovn_u32(u2), vqmovn_u32(u3));
        vst1q_u8(dst + i, vcombine_u8(vqmovn_u16(pack01), vqmovn_u16(pack23)));
    }
    for (; i < count; ++i) {
        float rounded = RoundEvenF32(src[i]);
        if (std::isnan(rounded) || rounded < 0.0f) {
            rounded = 0.0f;
        } else if (rounded > 255.0f) {
            rounded = 255.0f;
        }
        dst[i] = static_cast<std::uint8_t>(rounded);
    }
}

void Arm64FmaQuantizeU16(std::uint16_t* dst, const float* src, int count) {
    const float32x4_t zero = vdupq_n_f32(0.0f);
    const float32x4_t limit = vdupq_n_f32(65535.0f);
    int i = 0;
    for (; i + 8 <= count; i += 8) {
        const uint32x4_t u0 = vcvtq_u32_f32(
            vminq_f32(vmaxq_f32(vrndnq_f32(vld1q_f32(src + i + 0)), zero), limit));
        const uint32x4_t u1 = vcvtq_u32_f32(
            vminq_f32(vmaxq_f32(vrndnq_f32(vld1q_f32(src + i + 4)), zero), limit));
        vst1q_u16(dst + i, vcombine_u16(vqmovn_u32(u0), vqmovn_u32(u1)));
    }
    for (; i < count; ++i) {
        float rounded = RoundEvenF32(src[i]);
        if (std::isnan(rounded) || rounded < 0.0f) {
            rounded = 0.0f;
        } else if (rounded > 65535.0f) {
            rounded = 65535.0f;
        }
        dst[i] = static_cast<std::uint16_t>(rounded);
    }
}

void Arm64PackU8ToU16(std::uint16_t* dst, const std::uint8_t* src,
                      std::size_t count, int mode) {
    std::size_t i = 0u;
    if (mode == 0) {
        for (; i + 16u <= count; i += 16u) {
            const uint8x16_t bytes = vld1q_u8(src + i);
            vst1q_u16(dst + i + 0u, vshlq_n_u16(vmovl_u8(vget_low_u8(bytes)), 8));
            vst1q_u16(dst + i + 8u, vshlq_n_u16(vmovl_u8(vget_high_u8(bytes)), 8));
        }
        for (; i < count; ++i) {
            dst[i] = static_cast<std::uint16_t>(
                static_cast<std::uint16_t>(src[i]) << 8);
        }
    } else {
        for (; i + 16u <= count; i += 16u) {
            const uint8x16_t bytes = vld1q_u8(src + i);
            vst1q_u16(dst + i + 0u, vmovl_u8(vget_low_u8(bytes)));
            vst1q_u16(dst + i + 8u, vmovl_u8(vget_high_u8(bytes)));
        }
        for (; i < count; ++i) {
            dst[i] = static_cast<std::uint16_t>(src[i]);
        }
    }
}

void Arm64UnpackU16ToU8(std::uint8_t* dst, const std::uint16_t* src,
                        std::size_t count, int mode) {
    std::size_t i = 0u;
    if (mode == 0) {
        for (; i + 16u <= count; i += 16u) {
            const uint8x8_t lo = vshrn_n_u16(vld1q_u16(src + i + 0u), 8);
            const uint8x8_t hi = vshrn_n_u16(vld1q_u16(src + i + 8u), 8);
            vst1q_u8(dst + i, vcombine_u8(lo, hi));
        }
        for (; i < count; ++i) {
            dst[i] = static_cast<std::uint8_t>(src[i] >> 8);
        }
    } else {
        for (; i + 16u <= count; i += 16u) {
            const uint8x8_t lo = vmovn_u16(vld1q_u16(src + i + 0u));
            const uint8x8_t hi = vmovn_u16(vld1q_u16(src + i + 8u));
            vst1q_u8(dst + i, vcombine_u8(lo, hi));
        }
        for (; i < count; ++i) {
            dst[i] = static_cast<std::uint8_t>(src[i] & 0xFFu);
        }
    }
}

void Arm64CopyConvertU8ToF32(float* dst, const std::uint8_t* src,
                             std::size_t count) {
    std::size_t i = 0u;
    for (; i + 16u <= count; i += 16u) {
        const uint8x16_t bytes = vld1q_u8(src + i);
        const uint16x8_t lo16 = vmovl_u8(vget_low_u8(bytes));
        const uint16x8_t hi16 = vmovl_u8(vget_high_u8(bytes));
        vst1q_f32(dst + i + 0u, vcvtq_f32_u32(vmovl_u16(vget_low_u16(lo16))));
        vst1q_f32(dst + i + 4u, vcvtq_f32_u32(vmovl_u16(vget_high_u16(lo16))));
        vst1q_f32(dst + i + 8u, vcvtq_f32_u32(vmovl_u16(vget_low_u16(hi16))));
        vst1q_f32(dst + i + 12u, vcvtq_f32_u32(vmovl_u16(vget_high_u16(hi16))));
    }
    for (; i < count; ++i) {
        dst[i] = static_cast<float>(src[i]);
    }
}

void Arm64CopyConvertU16ToF32(float* dst, const std::uint16_t* src,
                              std::size_t count) {
    std::size_t i = 0u;
    for (; i + 8u <= count; i += 8u) {
        const uint16x8_t words = vld1q_u16(src + i);
        vst1q_f32(dst + i + 0u, vcvtq_f32_u32(vmovl_u16(vget_low_u16(words))));
        vst1q_f32(dst + i + 4u, vcvtq_f32_u32(vmovl_u16(vget_high_u16(words))));
    }
    for (; i < count; ++i) {
        dst[i] = static_cast<float>(src[i]);
    }
}

void Arm64FillScalarU16(std::uint16_t* dst, std::uint16_t value,
                        std::size_t count) {
    const uint16x8_t pattern = vdupq_n_u16(value);
    std::size_t i = 0u;
    for (; i + 8u <= count; i += 8u) {
        vst1q_u16(dst + i, pattern);
    }
    for (; i < count; ++i) {
        dst[i] = value;
    }
}

void Arm64FillScalarU32(std::uint32_t* dst, std::uint32_t value,
                        std::size_t count) {
    const uint32x4_t pattern = vdupq_n_u32(value);
    std::size_t i = 0u;
    for (; i + 4u <= count; i += 4u) {
        vst1q_u32(dst + i, pattern);
    }
    for (; i < count; ++i) {
        dst[i] = value;
    }
}

}  // namespace axjoint::detail

#endif  // defined(__aarch64__)
