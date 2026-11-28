// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 kojimako.

// Portable scalar convolution kernels (u8 general, u16 hi/lo split, depthwise)
// plus NHWC max-pool and the `OP_CONV` dispatcher.
//
// Numeric contract (bit-exact AX620A/AX630A/AX720 hardware arithmetic):
//   * integer products/accumulation use 32-bit two's-complement wraparound;
//   * u16 inputs are split into hi/lo bytes and recombined in exact int64;
//   * the epilogue is `(2 * acc + offset) -> float -> *scale + bias`, one
//     round-to-nearest-even, then clamp and narrow to u8/u16 (or keep f32);
//   * no FP contraction, no reassociation, no fused multiply-add.
//
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>

#include "axir_engine.hpp"
#include "kernels_common.hpp"
#include "kernels_simd.hpp"
#include "worker_pool.hpp"

namespace axjoint::detail {
namespace {

constexpr int kOcBlock = 16;

void ConvDirectU8(const std::uint8_t* x, std::uint8_t* out,
                  const ConvGeometry& geometry, const std::int8_t* weights,
                  const std::int32_t* offset, const float* scale,
                  const float* bias, std::uint8_t pad_value, int num_threads) {
    const int output_plane = geometry.out_h * geometry.out_w;
    const int total_rows = geometry.batch * output_plane;
    const std::int64_t total_macs =
        static_cast<std::int64_t>(total_rows) * geometry.out_channels_total *
        geometry.kernel_h * geometry.kernel_w * geometry.channels_per_group;
    const int requested_threads = (total_macs < 600000) ? 1 : num_threads;

    GlobalPool().ParallelFor(total_rows, requested_threads,
                             [&](int begin, int end, int /*worker*/) {
        for (int row = begin; row < end; ++row) {
            const int n = row / output_plane;
            const int rem = row % output_plane;
            const int oh = rem / geometry.out_w;
            const int ow = rem % geometry.out_w;
            const int ih0 = oh * geometry.stride_h - geometry.pad_top;
            const int iw0 = ow * geometry.stride_w - geometry.pad_left;
            const std::uint8_t* x_n =
                x + static_cast<std::size_t>(n) * geometry.in_h *
                        geometry.in_w * geometry.in_c;

            for (int grp = 0; grp < geometry.groups; ++grp) {
                const std::int8_t* weight_group =
                    weights + static_cast<std::size_t>(grp) * geometry.weight_group_bytes;
                const std::int32_t* offset_group =
                    offset + static_cast<std::size_t>(grp) * geometry.out_ch_pad16;
                const float* scale_group =
                    scale + static_cast<std::size_t>(grp) * geometry.out_ch_pad16;
                const float* bias_group =
                    bias + static_cast<std::size_t>(grp) * geometry.out_ch_pad16;
                std::uint8_t* out_group =
                    out + (static_cast<std::size_t>(row) * geometry.out_channels_total +
                           static_cast<std::size_t>(grp) *
                               geometry.out_channels_per_group) *
                              static_cast<std::size_t>(geometry.out_bpe);

                for (int oc_base = 0; oc_base < geometry.out_channels_per_group;
                     oc_base += kOcBlock) {
                    const int lanes =
                        std::min(kOcBlock, geometry.out_channels_per_group - oc_base);
                    const std::int8_t* panel =
                        weight_group +
                        static_cast<std::size_t>(oc_base / kOcBlock) *
                            geometry.weight_panel_bytes;
                    std::uint32_t accumulator[kOcBlock] = {};
                    std::int64_t acc_x = 0;

                    for (int dy = 0; dy < geometry.kernel_h; ++dy) {
                        const int ih = ih0 + dy;
                        const bool row_ok = (ih >= 0 && ih < geometry.in_h);
                        for (int dx = 0; dx < geometry.kernel_w; ++dx) {
                            const int iw = iw0 + dx;
                            const bool in_bounds =
                                row_ok && iw >= 0 && iw < geometry.in_w;
                            const std::uint8_t* pixel =
                                in_bounds
                                    ? (x_n +
                                       (static_cast<std::size_t>(ih) * geometry.in_w + iw) *
                                           geometry.in_c +
                                       static_cast<std::size_t>(grp) *
                                           geometry.channels_per_group)
                                    : nullptr;
                            const int k_base =
                                (dy * geometry.kernel_w + dx) *
                                geometry.channels_per_group;
                            for (int kc = 0; kc < geometry.channels_per_group; ++kc) {
                                const std::int32_t xv =
                                    in_bounds ? static_cast<std::int32_t>(pixel[kc])
                                              : static_cast<std::int32_t>(pad_value);
                                if (geometry.ftr_offset0) {
                                    acc_x += xv;
                                }
                                const int k = k_base + kc;
                                const std::int8_t* weight_lane =
                                    panel + static_cast<std::size_t>((k >> 2) * 64 +
                                                                     (k & 3));
                                for (int lane = 0; lane < lanes; ++lane) {
                                    accumulator[lane] += static_cast<std::uint32_t>(
                                        xv * static_cast<std::int32_t>(
                                                 weight_lane[lane * 4]));
                                }
                            }
                        }
                    }

                    const std::int64_t k_vol =
                        static_cast<std::int64_t>(geometry.kernel_h) *
                        geometry.kernel_w * geometry.channels_per_group;
                    for (int lane = 0; lane < lanes; ++lane) {
                        const int oc = oc_base + lane;
                        float af = 0.0f;
                        if (geometry.ftr_offset0) {
                            const std::int64_t acc_s = static_cast<std::int64_t>(
                                static_cast<std::int32_t>(accumulator[lane]));
                            const std::int64_t acc_full =
                                4 * acc_s + 2 * acc_x +
                                2 * static_cast<std::int64_t>(offset_group[oc]) -
                                k_vol * 255;
                            af = static_cast<float>(acc_full / 2);
                        } else {
                            const std::uint32_t doubled = accumulator[lane] << 1u;
                            const std::int32_t shifted = static_cast<std::int32_t>(
                                doubled + static_cast<std::uint32_t>(offset_group[oc]));
                            af = static_cast<float>(shifted);
                        }
                        const float value = af * scale_group[oc] + bias_group[oc];
                        StoreQuantized(
                            out_group + static_cast<std::size_t>(oc) *
                                            static_cast<std::size_t>(geometry.out_bpe),
                            geometry.quant_mode, value, geometry.qmax);
                    }
                }
            }
        }
    });
}

void ConvDirectU16(const std::uint16_t* x, std::uint8_t* out,
                   const ConvGeometry& geometry, const std::int8_t* weights,
                   const std::int64_t* offset, const float* scale,
                   const float* bias, std::uint16_t pad_value, int num_threads) {
    const int output_plane = geometry.out_h * geometry.out_w;
    const int total_rows = geometry.batch * output_plane;
    const std::int64_t total_macs =
        static_cast<std::int64_t>(total_rows) * geometry.out_channels_total *
        geometry.kernel_h * geometry.kernel_w * geometry.channels_per_group;
    const int requested_threads = (total_macs < 600000) ? 1 : num_threads;

    GlobalPool().ParallelFor(total_rows, requested_threads,
                             [&](int begin, int end, int /*worker*/) {
        for (int row = begin; row < end; ++row) {
            const int n = row / output_plane;
            const int rem = row % output_plane;
            const int oh = rem / geometry.out_w;
            const int ow = rem % geometry.out_w;
            const int ih0 = oh * geometry.stride_h - geometry.pad_top;
            const int iw0 = ow * geometry.stride_w - geometry.pad_left;
            const std::uint16_t* x_n =
                x + static_cast<std::size_t>(n) * geometry.in_h *
                        geometry.in_w * geometry.in_c;

            for (int grp = 0; grp < geometry.groups; ++grp) {
                const std::int8_t* weight_group =
                    weights + static_cast<std::size_t>(grp) * geometry.weight_group_bytes;
                const std::int64_t* offset_group =
                    offset + static_cast<std::size_t>(grp) * geometry.out_ch_pad16;
                const float* scale_group =
                    scale + static_cast<std::size_t>(grp) * geometry.out_ch_pad16;
                const float* bias_group =
                    bias + static_cast<std::size_t>(grp) * geometry.out_ch_pad16;
                std::uint8_t* out_group =
                    out + (static_cast<std::size_t>(row) * geometry.out_channels_total +
                           static_cast<std::size_t>(grp) *
                               geometry.out_channels_per_group) *
                              static_cast<std::size_t>(geometry.out_bpe);

                for (int oc_base = 0; oc_base < geometry.out_channels_per_group;
                     oc_base += kOcBlock) {
                    const int lanes =
                        std::min(kOcBlock, geometry.out_channels_per_group - oc_base);
                    const std::int8_t* panel =
                        weight_group +
                        static_cast<std::size_t>(oc_base / kOcBlock) *
                            geometry.weight_panel_bytes;
                    std::uint32_t acc_high[kOcBlock] = {};
                    std::uint32_t acc_low[kOcBlock] = {};
                    std::int64_t acc_x = 0;

                    for (int dy = 0; dy < geometry.kernel_h; ++dy) {
                        const int ih = ih0 + dy;
                        const bool row_ok = (ih >= 0 && ih < geometry.in_h);
                        for (int dx = 0; dx < geometry.kernel_w; ++dx) {
                            const int iw = iw0 + dx;
                            const bool in_bounds =
                                row_ok && iw >= 0 && iw < geometry.in_w;
                            const std::uint16_t* pixel =
                                in_bounds
                                    ? (x_n +
                                       (static_cast<std::size_t>(ih) * geometry.in_w + iw) *
                                           geometry.in_c +
                                       static_cast<std::size_t>(grp) *
                                           geometry.channels_per_group)
                                    : nullptr;
                            const int k_base =
                                (dy * geometry.kernel_w + dx) *
                                geometry.channels_per_group;
                            for (int kc = 0; kc < geometry.channels_per_group; ++kc) {
                                const std::uint16_t sample =
                                    in_bounds ? pixel[kc] : pad_value;
                                if (geometry.ftr_offset0) {
                                    acc_x += static_cast<std::int64_t>(sample);
                                }
                                const std::int32_t high =
                                    static_cast<std::int32_t>(sample >> 8);
                                const std::int32_t low =
                                    static_cast<std::int32_t>(sample & 0xFFu);
                                const int k = k_base + kc;
                                const std::int8_t* weight_lane =
                                    panel + static_cast<std::size_t>((k >> 2) * 64 +
                                                                     (k & 3));
                                for (int lane = 0; lane < lanes; ++lane) {
                                    const std::int32_t weight_value =
                                        static_cast<std::int32_t>(
                                            weight_lane[lane * 4]);
                                    acc_high[lane] += static_cast<std::uint32_t>(
                                        high * weight_value);
                                    acc_low[lane] += static_cast<std::uint32_t>(
                                        low * weight_value);
                                }
                            }
                        }
                    }

                    const std::int64_t k_vol =
                        static_cast<std::int64_t>(geometry.kernel_h) *
                        geometry.kernel_w * geometry.channels_per_group;
                    for (int lane = 0; lane < lanes; ++lane) {
                        const int oc = oc_base + lane;
                        const std::int64_t combined =
                            (static_cast<std::int64_t>(
                                 static_cast<std::int32_t>(acc_high[lane]))
                             << 8) +
                            static_cast<std::int64_t>(
                                static_cast<std::int32_t>(acc_low[lane]));
                        const std::int64_t shifted =
                            geometry.ftr_offset0
                                ? ((4 * combined + 2 * acc_x +
                                    2 * offset_group[oc] - k_vol * 65535) /
                                   2)
                                : (2 * combined + offset_group[oc]);
                        const float value = static_cast<float>(shifted) *
                                                scale_group[oc] +
                                            bias_group[oc];
                        StoreQuantized(
                            out_group + static_cast<std::size_t>(oc) *
                                            static_cast<std::size_t>(geometry.out_bpe),
                            geometry.quant_mode, value, geometry.qmax);
                    }
                }
            }
        }
    });
}

void ConvDepthwiseU8(const std::uint8_t* x, std::uint8_t* out,
                     const ConvGeometry& geometry, const std::int8_t* weights,
                     const std::int32_t* offset, const float* scale,
                     const float* bias, std::uint8_t pad_value, int num_threads) {
    const int total_h_rows = geometry.batch * geometry.out_h;
    const std::int64_t total_macs =
        static_cast<std::int64_t>(total_h_rows) * geometry.out_w *
        geometry.out_channels_total * geometry.kernel_h * geometry.kernel_w;
    const int requested_threads = (total_macs < 400000) ? 1 : num_threads;
    const std::size_t out_bpe = static_cast<std::size_t>(geometry.out_bpe);

    GlobalPool().ParallelFor(total_h_rows, requested_threads,
                             [&](int begin, int end, int /*worker*/) {
        for (int h_row = begin; h_row < end; ++h_row) {
            const int n = h_row / geometry.out_h;
            const int oh = h_row % geometry.out_h;
            const std::uint8_t* x_n =
                x + static_cast<std::size_t>(n) * geometry.in_h *
                        geometry.in_w * geometry.in_c;
            std::uint8_t* out_row =
                out + static_cast<std::size_t>(h_row) * geometry.out_w *
                          geometry.in_c * out_bpe;

            if (SimdDepthwiseRowU8(x_n, out_row, geometry, oh, weights, offset,
                                   scale, bias, pad_value)) {
                continue;
            }

            const int ih0 = oh * geometry.stride_h - geometry.pad_top;
            for (int ow = 0; ow < geometry.out_w; ++ow) {
                const int iw0 = ow * geometry.stride_w - geometry.pad_left;
                std::uint8_t* out_pixel =
                    out_row + static_cast<std::size_t>(ow) * geometry.in_c * out_bpe;

                for (int c_base = 0; c_base < geometry.in_c; c_base += kOcBlock) {
                    const int lanes = std::min(kOcBlock, geometry.in_c - c_base);
                    std::uint32_t accumulator[kOcBlock] = {};

                    for (int dy = 0; dy < geometry.kernel_h; ++dy) {
                        const int ih = ih0 + dy;
                        const bool row_ok = (ih >= 0 && ih < geometry.in_h);
                        for (int dx = 0; dx < geometry.kernel_w; ++dx) {
                            const int iw = iw0 + dx;
                            const bool in_bounds =
                                row_ok && iw >= 0 && iw < geometry.in_w;
                            const std::uint8_t* pixel =
                                in_bounds
                                    ? (x_n +
                                       (static_cast<std::size_t>(ih) * geometry.in_w + iw) *
                                           geometry.in_c +
                                       static_cast<std::size_t>(c_base))
                                    : nullptr;
                            const std::int8_t* weight_lane =
                                weights +
                                static_cast<std::size_t>(dy * geometry.kernel_w + dx) *
                                    static_cast<std::size_t>(geometry.channel_pad16) +
                                static_cast<std::size_t>(c_base);
                            for (int lane = 0; lane < lanes; ++lane) {
                                const std::int32_t sample =
                                    in_bounds ? static_cast<std::int32_t>(pixel[lane])
                                              : static_cast<std::int32_t>(pad_value);
                                accumulator[lane] += static_cast<std::uint32_t>(
                                    sample * static_cast<std::int32_t>(
                                                 weight_lane[lane]));
                            }
                        }
                    }

                    for (int lane = 0; lane < lanes; ++lane) {
                        const int channel = c_base + lane;
                        const std::uint32_t doubled = accumulator[lane] << 1u;
                        const std::int32_t shifted = static_cast<std::int32_t>(
                            doubled + static_cast<std::uint32_t>(offset[channel]));
                        const float value =
                            static_cast<float>(shifted) * scale[channel] + bias[channel];
                        StoreQuantized(
                            out_pixel + static_cast<std::size_t>(channel) * out_bpe,
                            geometry.quant_mode, value, geometry.qmax);
                    }
                }
            }
        }
    });
}

}  // namespace

void MaxPoolU8(const std::uint8_t* x, std::uint8_t* y, int batch, int in_h,
               int in_w, int channels, int pool_h, int pool_w,
               int num_threads) {
    const int out_h = in_h / pool_h;
    const int out_w = in_w / pool_w;
    const int total_rows = batch * out_h;
    const std::int64_t work = static_cast<std::int64_t>(total_rows) * out_w * channels;
    const int requested_threads = (work < 250000) ? 1 : num_threads;

    GlobalPool().ParallelFor(total_rows, requested_threads,
                             [&](int begin, int end, int /*worker*/) {
        for (int row = begin; row < end; ++row) {
            const int n = row / out_h;
            const int oh = row % out_h;
            const std::uint8_t* x_n =
                x + static_cast<std::size_t>(n) * in_h * in_w * channels;
            std::uint8_t* y_row =
                y + static_cast<std::size_t>(row) * out_w * channels;
            if (SimdMaxPoolRowU8(x_n, y_row, in_w, channels, oh, out_w, pool_h,
                                 pool_w)) {
                continue;
            }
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
                    for (int channel = 0; channel < channels; ++channel) {
                        const std::uint8_t a = std::max(p00[channel], p01[channel]);
                        const std::uint8_t b = std::max(p10[channel], p11[channel]);
                        dst[channel] = std::max(a, b);
                    }
                }
            } else {
                for (int ow = 0; ow < out_w; ++ow) {
                    std::uint8_t* dst = y_row + static_cast<std::size_t>(ow) * channels;
                    std::memset(dst, 0, static_cast<std::size_t>(channels));
                    for (int dy = 0; dy < pool_h; ++dy) {
                        const std::uint8_t* x_row =
                            x_n + static_cast<std::size_t>(oh * pool_h + dy) *
                                      in_w * channels;
                        for (int dx = 0; dx < pool_w; ++dx) {
                            const std::uint8_t* src =
                                x_row + static_cast<std::size_t>(ow * pool_w + dx) *
                                            channels;
                            for (int channel = 0; channel < channels; ++channel) {
                                if (src[channel] > dst[channel]) {
                                    dst[channel] = src[channel];
                                }
                            }
                        }
                    }
                }
            }
        }
    });
}

void ExecMaxPoolOp(const ModelPlan& plan, ExecContext& context,
                   const axir::OpDesc& op, std::uint8_t* out, int num_threads) {
    const std::uint8_t* x =
        EvalAsmRoot(plan, context, op.i[0], context.asm_scratch[0]);
    MaxPoolU8(x, out, op.i[1], op.i[2], op.i[3], op.i[4], op.i[5], op.i[6],
              num_threads);
}

void ExecConvOp(const ModelPlan& plan, ExecContext& context,
                const axir::OpDesc& op, std::uint8_t* out, int num_threads) {
    ConvGeometry geometry;
    geometry.batch = op.i[1];
    geometry.in_h = op.i[2];
    geometry.in_w = op.i[3];
    geometry.in_c = op.i[4];
    geometry.out_channels_total = op.i[7];
    geometry.out_h = op.i[8];
    geometry.out_w = op.i[9];
    geometry.kernel_h = op.i[10];
    geometry.kernel_w = op.i[11];
    geometry.stride_h = op.i[12];
    geometry.stride_w = op.i[13];
    geometry.pad_top = op.i[14];
    geometry.pad_bottom = op.i[15];
    geometry.pad_left = op.i[16];
    geometry.pad_right = op.i[17];
    geometry.groups = op.i[18];
    const int pad_raw = op.i[19];
    const int if_bit = op.i[20];
    const int quant_mode = op.i[21];
    const int out_bit = op.i[22];
    const int pool_h = op.i[23];
    const int pool_w = op.i[24];
    const int weight_layout = op.i[25];

    const std::uint8_t* x_ptr =
        EvalAsmRoot(plan, context, op.i[0], context.asm_scratch[0]);
    const std::int8_t* weights =
        reinterpret_cast<const std::int8_t*>(plan.BlobPtr(op.i[26]));
    const float* scale = reinterpret_cast<const float*>(plan.BlobPtr(op.i[27]));
    const float* bias = reinterpret_cast<const float*>(plan.BlobPtr(op.i[28]));
    const std::uint8_t* offset_bytes = plan.BlobPtr(op.i[29]);

    const bool oftr_signed = (static_cast<std::uint64_t>(op.l[0]) & 1u) != 0u;
    const bool ftr_offset0 = (static_cast<std::uint64_t>(op.l[0]) & 2u) != 0u;
    geometry.quant_mode =
        (quant_mode == kQuantModeU16 && oftr_signed) ? kQuantModeI16 : quant_mode;
    geometry.ftr_offset0 = ftr_offset0;
    geometry.qmax = QuantMax(out_bit);
    geometry.out_bpe =
        (geometry.quant_mode == kQuantModeU8)
            ? 1
            : ((geometry.quant_mode == kQuantModeU16 ||
                geometry.quant_mode == kQuantModeI16)
                   ? 2
                   : 4);
    const bool has_pool = (quant_mode == kQuantModeU8 && (pool_h > 1 || pool_w > 1));
    std::uint8_t* conv_out =
        has_pool
            ? context.pre_pool_buffer.ensure(
                  static_cast<std::size_t>(geometry.batch) * geometry.out_h *
                  geometry.out_w * geometry.out_channels_total)
            : out;

    geometry.channel_pad16 = (geometry.in_c + 15) & ~15;

    if (weight_layout == static_cast<int>(axir::kWeightLayoutDwHwc)) {
        ConvDepthwiseU8(x_ptr, conv_out, geometry, weights,
                        reinterpret_cast<const std::int32_t*>(offset_bytes), scale,
                        bias, static_cast<std::uint8_t>(pad_raw & 0xFF),
                        num_threads);
    } else {
        geometry.channels_per_group = geometry.in_c / geometry.groups;
        geometry.out_channels_per_group =
            geometry.out_channels_total / geometry.groups;
        geometry.out_ch_pad16 = (geometry.out_channels_per_group + 15) & ~15;
        const int kernel_volume =
            geometry.kernel_h * geometry.kernel_w * geometry.channels_per_group;
        const int k4 = (kernel_volume + 3) / 4;
        geometry.weight_panel_bytes = static_cast<std::size_t>(k4) * 64u;
        geometry.weight_group_bytes =
            static_cast<std::size_t>(geometry.out_ch_pad16 / 16) *
            geometry.weight_panel_bytes;

        if (geometry.ftr_offset0 ||
            !TryExecConvSimd(geometry, x_ptr, conv_out, weights, offset_bytes,
                             scale, bias, pad_raw, if_bit, context,
                             num_threads)) {
            if (if_bit == 8) {
                ConvDirectU8(x_ptr, conv_out, geometry, weights,
                             reinterpret_cast<const std::int32_t*>(offset_bytes),
                             scale, bias, static_cast<std::uint8_t>(pad_raw & 0xFF),
                             num_threads);
            } else {
                ConvDirectU16(reinterpret_cast<const std::uint16_t*>(x_ptr),
                              conv_out, geometry, weights,
                              reinterpret_cast<const std::int64_t*>(offset_bytes),
                              scale, bias,
                              static_cast<std::uint16_t>(pad_raw & 0xFFFF),
                              num_threads);
            }
        }
    }

    if (has_pool) {
        MaxPoolU8(conv_out, out, geometry.batch, geometry.out_h, geometry.out_w,
                  geometry.out_channels_total, pool_h, pool_w, num_threads);
    }
}

}  // namespace axjoint::detail
