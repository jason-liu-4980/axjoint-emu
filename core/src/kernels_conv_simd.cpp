// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 kojimako.

// Tiled SIMD convolution driver (3x3 row-T strip, 1x1 packed, general
// im2col) routing to ARM64 SME2/SVE2, x86_64 AVX-512 VNNI, or x86_64 AVX2.
//
#include "kernels_simd.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>

#include "kernels_common.hpp"
#include "worker_pool.hpp"


namespace axjoint::detail {
namespace {

#if defined(__aarch64__) || defined(__x86_64__)
void PackIm2colChunkU8(const std::uint8_t* x, const ConvGeometry& geometry,
                       int channel_offset, std::uint8_t pad_value, int m_start,
                       int m_count, std::uint8_t* a_pack,
                       AlignedBuffer& row_tmp_buf) {
    const int c_g = geometry.channels_per_group;
    const int kernel_volume = geometry.kernel_h * geometry.kernel_w * c_g;
    const int k4 = (kernel_volume + 3) / 4;
    const std::size_t block_bytes = static_cast<std::size_t>(k4) * 128u;
    const int hw_out = geometry.out_h * geometry.out_w;

    std::uint8_t* row_tmp = row_tmp_buf.ensure(static_cast<std::size_t>(k4) * 4u);
    std::memset(row_tmp, 0, static_cast<std::size_t>(k4) * 4u);

    for (int bm = 0; bm < m_count; bm += 32) {
        const int rem = std::min(32, m_count - bm);
        std::uint8_t* dst_blk =
            a_pack + static_cast<std::size_t>(bm / 32) * block_bytes;
        std::memset(dst_blk, 0, block_bytes);

        for (int r = 0; r < rem; ++r) {
            const int m = m_start + bm + r;
            const int n = m / hw_out;
            const int rem_hw = m % hw_out;
            const int oh = rem_hw / geometry.out_w;
            const int ow = rem_hw % geometry.out_w;
            const int ih0 = oh * geometry.stride_h - geometry.pad_top;
            const int iw0 = ow * geometry.stride_w - geometry.pad_left;
            const std::uint8_t* x_n =
                x + static_cast<std::size_t>(n) * geometry.in_h *
                        geometry.in_w * geometry.in_c;

            std::uint8_t* cursor = row_tmp;
            for (int dy = 0; dy < geometry.kernel_h; ++dy) {
                const int ih = ih0 + dy;
                const bool row_ok = (ih >= 0 && ih < geometry.in_h);
                for (int dx = 0; dx < geometry.kernel_w; ++dx) {
                    const int iw = iw0 + dx;
                    if (row_ok && iw >= 0 && iw < geometry.in_w) {
                        std::memcpy(cursor,
                                    x_n +
                                        (static_cast<std::size_t>(ih) * geometry.in_w +
                                         iw) *
                                            geometry.in_c +
                                        channel_offset,
                                    static_cast<std::size_t>(c_g));
                    } else {
                        std::memset(cursor, pad_value,
                                    static_cast<std::size_t>(c_g));
                    }
                    cursor += c_g;
                }
            }
            const int half = r >> 4;
            const int lane = r & 15;
            const std::uint32_t* src32 =
                reinterpret_cast<const std::uint32_t*>(row_tmp);
            for (int k = 0; k < k4; ++k) {
                reinterpret_cast<std::uint32_t*>(
                    dst_blk + static_cast<std::size_t>(k) * 128u +
                    static_cast<std::size_t>(half) * 64u)[lane] = src32[k];
            }
        }
    }
}

void PackIm2colChunkU16(const std::uint16_t* x, const ConvGeometry& geometry,
                        int channel_offset, std::uint16_t pad_value,
                        int m_start, int m_count, std::uint8_t* a_hi_pack,
                        std::uint8_t* a_lo_pack, AlignedBuffer& hi_tmp_buf,
                        AlignedBuffer& lo_tmp_buf) {
    const int c_g = geometry.channels_per_group;
    const int kernel_volume = geometry.kernel_h * geometry.kernel_w * c_g;
    const int k4 = (kernel_volume + 3) / 4;
    const std::size_t block_bytes = static_cast<std::size_t>(k4) * 128u;
    const int hw_out = geometry.out_h * geometry.out_w;
    const std::uint8_t pad_hi = static_cast<std::uint8_t>(pad_value >> 8);
    const std::uint8_t pad_lo = static_cast<std::uint8_t>(pad_value & 0xFFu);

    std::uint8_t* hi_tmp = hi_tmp_buf.ensure(static_cast<std::size_t>(k4) * 4u);
    std::uint8_t* lo_tmp = lo_tmp_buf.ensure(static_cast<std::size_t>(k4) * 4u);
    std::memset(hi_tmp, 0, static_cast<std::size_t>(k4) * 4u);
    std::memset(lo_tmp, 0, static_cast<std::size_t>(k4) * 4u);

    for (int bm = 0; bm < m_count; bm += 32) {
        const int rem = std::min(32, m_count - bm);
        std::uint8_t* dst_hi =
            a_hi_pack + static_cast<std::size_t>(bm / 32) * block_bytes;
        std::uint8_t* dst_lo =
            a_lo_pack + static_cast<std::size_t>(bm / 32) * block_bytes;
        std::memset(dst_hi, 0, block_bytes);
        std::memset(dst_lo, 0, block_bytes);

        for (int r = 0; r < rem; ++r) {
            const int m = m_start + bm + r;
            const int n = m / hw_out;
            const int rem_hw = m % hw_out;
            const int oh = rem_hw / geometry.out_w;
            const int ow = rem_hw % geometry.out_w;
            const int ih0 = oh * geometry.stride_h - geometry.pad_top;
            const int iw0 = ow * geometry.stride_w - geometry.pad_left;
            const std::uint16_t* x_n =
                x + static_cast<std::size_t>(n) * geometry.in_h *
                        geometry.in_w * geometry.in_c;

            std::uint8_t* ph = hi_tmp;
            std::uint8_t* pl = lo_tmp;
            for (int dy = 0; dy < geometry.kernel_h; ++dy) {
                const int ih = ih0 + dy;
                const bool row_ok = (ih >= 0 && ih < geometry.in_h);
                for (int dx = 0; dx < geometry.kernel_w; ++dx) {
                    const int iw = iw0 + dx;
                    if (row_ok && iw >= 0 && iw < geometry.in_w) {
                        const std::uint16_t* src =
                            x_n +
                            (static_cast<std::size_t>(ih) * geometry.in_w + iw) *
                                geometry.in_c +
                            channel_offset;
#if defined(__aarch64__)
                        Arm64DeinterleaveU16Row(src, pl, ph, c_g);
#elif defined(__x86_64__)
                        X86Avx2DeinterleaveU16Row(src, pl, ph, c_g);
#endif
                    } else {
                        std::memset(ph, pad_hi, static_cast<std::size_t>(c_g));
                        std::memset(pl, pad_lo, static_cast<std::size_t>(c_g));
                    }
                    ph += c_g;
                    pl += c_g;
                }
            }
            const int half = r >> 4;
            const int lane = r & 15;
            const std::uint32_t* sh32 =
                reinterpret_cast<const std::uint32_t*>(hi_tmp);
            const std::uint32_t* sl32 =
                reinterpret_cast<const std::uint32_t*>(lo_tmp);
            for (int k = 0; k < k4; ++k) {
                reinterpret_cast<std::uint32_t*>(
                    dst_hi + static_cast<std::size_t>(k) * 128u +
                    static_cast<std::size_t>(half) * 64u)[lane] = sh32[k];
                reinterpret_cast<std::uint32_t*>(
                    dst_lo + static_cast<std::size_t>(k) * 128u +
                    static_cast<std::size_t>(half) * 64u)[lane] = sl32[k];
            }
        }
    }
}
#endif  // defined(__aarch64__) || defined(__x86_64__)

}  // namespace


bool TryExecConvSimd(const ConvGeometry& geometry, const std::uint8_t* x_ptr,
                     std::uint8_t* conv_out, const std::int8_t* weights,
                     const std::uint8_t* offset_bytes, const float* scale,
                     const float* bias, int pad_raw, int if_bit,
                     ExecContext& context, int num_threads) {
#if defined(__aarch64__)
    if (!CpuSupportsArm64Sme()) {
        return false;
    }
#elif defined(__x86_64__)
    const bool use_avx512 = CpuSupportsX86Avx512Vnni();
    const bool use_avx2 = use_avx512 || CpuSupportsX86Avx2();
    if (!use_avx2) {
        return false;
    }
#else
    (void)geometry;
    (void)x_ptr;
    (void)conv_out;
    (void)weights;
    (void)offset_bytes;
    (void)scale;
    (void)bias;
    (void)pad_raw;
    (void)if_bit;
    (void)context;
    (void)num_threads;
    return false;
#endif

#if defined(__aarch64__) || defined(__x86_64__)
    const int c_g = geometry.channels_per_group;
    const int oc_g = geometry.out_channels_per_group;
    const int kernel_volume = geometry.kernel_h * geometry.kernel_w * c_g;
    const int k4 = (kernel_volume + 3) / 4;
    const std::size_t out_bpe = static_cast<std::size_t>(geometry.out_bpe);
    const std::int64_t total_macs =
        static_cast<std::int64_t>(geometry.batch) * geometry.out_h *
        geometry.out_w * geometry.out_channels_total * kernel_volume;
    const int requested_threads = (total_macs < 600000) ? 1 : num_threads;

    const bool can_row_t_3x3 =
        (geometry.kernel_h == 3 && geometry.kernel_w == 3 &&
         geometry.stride_h == 1 && geometry.stride_w == 1 &&
         (c_g % 4 == 0));

    if (if_bit == 8) {
        const std::int32_t* off_i32 =
            reinterpret_cast<const std::int32_t*>(offset_bytes);
        const std::uint8_t pad_u8 = static_cast<std::uint8_t>(pad_raw & 0xFF);

        if (can_row_t_3x3) {
            const int k4_c = c_g / 4;
            const int w_pad = geometry.pad_left + geometry.in_w + geometry.pad_right;
            const int width_stride = (w_pad + 32 + 15) & ~15;
            const std::uint32_t pad_word =
                static_cast<std::uint32_t>(pad_u8) * 0x01010101u;
            const int total_rows = geometry.batch * geometry.out_h;
            const std::size_t row_t_bytes =
                static_cast<std::size_t>(k4_c) * width_stride * 4u;

            for (int grp = 0; grp < geometry.groups; ++grp) {
                const std::int8_t* weight_group =
                    weights + static_cast<std::size_t>(grp) * geometry.weight_group_bytes;
                const std::int32_t* offset_group =
                    off_i32 + static_cast<std::size_t>(grp) * geometry.out_ch_pad16;
                const float* scale_group =
                    scale + static_cast<std::size_t>(grp) * geometry.out_ch_pad16;
                const float* bias_group =
                    bias + static_cast<std::size_t>(grp) * geometry.out_ch_pad16;

                GlobalPool().ParallelFor(total_rows, requested_threads,
                                         [&](int row_begin, int row_end, int worker) {
                    ThreadScratch& scratch =
                        context.thread_scratch[static_cast<std::size_t>(worker)];
                    constexpr int kStrip = 8;
                    constexpr int kRingSlots = kStrip + 2;
                    std::uint32_t* pad_row = reinterpret_cast<std::uint32_t*>(
                        scratch.pad_row.ensure(row_t_bytes));
                    std::memset(pad_row, pad_u8, row_t_bytes);
                    std::uint32_t* ring = reinterpret_cast<std::uint32_t*>(
                        scratch.ring_buf.ensure(
                            static_cast<std::size_t>(kRingSlots) * row_t_bytes));

                    int current_n = -1;
                    int cached_ih[kRingSlots];
                    for (int s = 0; s < kRingSlots; ++s) {
                        cached_ih[s] = -999999;
                    }
                    auto get_row = [&](int n, int ih) -> const std::uint8_t* {
                        if (ih < 0 || ih >= geometry.in_h) {
                            return reinterpret_cast<const std::uint8_t*>(pad_row);
                        }
                        if (n != current_n) {
                            current_n = n;
                            for (int s = 0; s < kRingSlots; ++s) {
                                cached_ih[s] = -999999;
                            }
                        }
                        const int slot = ih % kRingSlots;
                        if (cached_ih[slot] != ih) {
                            const std::uint8_t* src_row =
                                x_ptr +
                                (static_cast<std::size_t>(n) * geometry.in_h + ih) *
                                    geometry.in_w * geometry.in_c;
                            std::uint32_t* ring_dst =
                                ring + static_cast<std::size_t>(slot) * k4_c *
                                           width_stride;
#if defined(__aarch64__)
                            Arm64PackRowU8ToT(src_row, geometry.in_w, geometry.in_c,
                                              grp * c_g, k4_c, geometry.pad_left,
                                              geometry.pad_right, width_stride,
                                              pad_word, ring_dst);
#elif defined(__x86_64__)
                            X86Avx2PackRowU8ToT(src_row, geometry.in_w, geometry.in_c,
                                                grp * c_g, k4_c, geometry.pad_left,
                                                geometry.pad_right, width_stride,
                                                pad_word, ring_dst);
#endif
                            cached_ih[slot] = ih;
                        }
                        return reinterpret_cast<const std::uint8_t*>(
                            ring + static_cast<std::size_t>(slot) * k4_c *
                                       width_stride);
                    };

                    const std::uint8_t* row_ptrs[kStrip + 2];
                    int row = row_begin;
                    while (row < row_end) {
                        const int n = row / geometry.out_h;
                        const int oh0 = row % geometry.out_h;
                        const int strip_rows = std::min(
                            {kStrip, row_end - row, geometry.out_h - oh0});
                        for (int k = 0; k < strip_rows + 2; ++k) {
                            row_ptrs[k] = get_row(n, oh0 - geometry.pad_top + k);
                        }
                        std::uint8_t* out_strip =
                            conv_out +
                            (static_cast<std::size_t>(row) * geometry.out_w *
                                 geometry.out_channels_total +
                             static_cast<std::size_t>(grp) * oc_g) *
                                out_bpe;
#if defined(__aarch64__)
                        Arm64SmeConv3x3StripU8(
                            geometry.quant_mode, strip_rows, geometry.out_w, oc_g,
                            k4_c, width_stride, row_ptrs, weight_group,
                            offset_group, scale_group, bias_group, out_strip,
                            geometry.out_channels_total, geometry.qmax);
#elif defined(__x86_64__)
                        if (use_avx512) {
                            X86Avx512Conv3x3StripU8(
                                geometry.quant_mode, strip_rows, geometry.out_w,
                                oc_g, k4_c, width_stride, row_ptrs, weight_group,
                                offset_group, scale_group, bias_group, out_strip,
                                geometry.out_channels_total, geometry.qmax);
                        } else {
                            X86Avx2Conv3x3StripU8(
                                geometry.quant_mode, strip_rows, geometry.out_w,
                                oc_g, k4_c, width_stride, row_ptrs, weight_group,
                                offset_group, scale_group, bias_group, out_strip,
                                geometry.out_channels_total, geometry.qmax);
                        }
#endif
                        row += strip_rows;
                    }
                });
            }
            return true;
        }

        const int total_pixels = geometry.batch * geometry.out_h * geometry.out_w;
        const bool is_1x1_nopad =
            (geometry.kernel_h == 1 && geometry.kernel_w == 1 &&
             geometry.stride_h == 1 && geometry.stride_w == 1 &&
             geometry.pad_top == 0 && geometry.pad_bottom == 0 &&
             geometry.pad_left == 0 && geometry.pad_right == 0);
        constexpr int kChunkM = 128;
        const int num_chunks = (total_pixels + kChunkM - 1) / kChunkM;

        for (int grp = 0; grp < geometry.groups; ++grp) {
            const std::int8_t* weight_group =
                weights + static_cast<std::size_t>(grp) * geometry.weight_group_bytes;
            const std::int32_t* offset_group =
                off_i32 + static_cast<std::size_t>(grp) * geometry.out_ch_pad16;
            const float* scale_group =
                scale + static_cast<std::size_t>(grp) * geometry.out_ch_pad16;
            const float* bias_group =
                bias + static_cast<std::size_t>(grp) * geometry.out_ch_pad16;

            GlobalPool().ParallelFor(num_chunks, requested_threads,
                                     [&](int chunk_begin, int chunk_end, int worker) {
                ThreadScratch& scratch =
                    context.thread_scratch[static_cast<std::size_t>(worker)];
                std::uint8_t* a_pack = scratch.a_pack.ensure(
                    static_cast<std::size_t>((kChunkM + 31) / 32) * k4 * 128u);

                for (int chunk = chunk_begin; chunk < chunk_end; ++chunk) {
                    const int m0 = chunk * kChunkM;
                    const int mc = std::min(kChunkM, total_pixels - m0);
                    if (is_1x1_nopad) {
#if defined(__aarch64__)
                        Arm64Pack1x1ChunkU8(x_ptr, m0, mc, geometry.in_c,
                                            grp * c_g, c_g, a_pack);
#elif defined(__x86_64__)
                        X86Avx2Pack1x1ChunkU8(x_ptr, m0, mc, geometry.in_c,
                                              grp * c_g, c_g, a_pack);
#endif
                    } else {
                        PackIm2colChunkU8(x_ptr, geometry, grp * c_g, pad_u8,
                                          m0, mc, a_pack, scratch.row_tmp);
                    }
                    std::uint8_t* dst =
                        conv_out +
                        (static_cast<std::size_t>(m0) * geometry.out_channels_total +
                         static_cast<std::size_t>(grp) * oc_g) *
                            out_bpe;
#if defined(__aarch64__)
                    Arm64SmeGemmPackedU8(geometry.quant_mode, mc, oc_g, k4,
                                         a_pack, weight_group, offset_group,
                                         scale_group, bias_group, dst,
                                         geometry.out_channels_total,
                                         geometry.qmax);
#elif defined(__x86_64__)
                    if (use_avx512) {
                        X86Avx512GemmPackedU8(geometry.quant_mode, mc, oc_g, k4,
                                              a_pack, weight_group, offset_group,
                                              scale_group, bias_group, dst,
                                              geometry.out_channels_total,
                                              geometry.qmax);
                    } else {
                        X86Avx2GemmPackedU8(geometry.quant_mode, mc, oc_g, k4,
                                            a_pack, weight_group, offset_group,
                                            scale_group, bias_group, dst,
                                            geometry.out_channels_total,
                                            geometry.qmax);
                    }
#endif
                }
            });
        }
        return true;
    }

    // if_bit == 16 (exact hi/lo byte split + INT64 recombination).
    const std::uint16_t* x16 = reinterpret_cast<const std::uint16_t*>(x_ptr);
    const std::int64_t* off_i64 =
        reinterpret_cast<const std::int64_t*>(offset_bytes);
    const std::uint16_t pad_u16 = static_cast<std::uint16_t>(pad_raw & 0xFFFF);

    if (can_row_t_3x3) {
        const int k4_c = c_g / 4;
        const int w_pad = geometry.pad_left + geometry.in_w + geometry.pad_right;
        const int width_stride = (w_pad + 32 + 15) & ~15;
        const std::uint8_t pad_hi8 = static_cast<std::uint8_t>(pad_u16 >> 8);
        const std::uint8_t pad_lo8 = static_cast<std::uint8_t>(pad_u16 & 0xFFu);
        const std::uint32_t pad_hi4 =
            static_cast<std::uint32_t>(pad_hi8) * 0x01010101u;
        const std::uint32_t pad_lo4 =
            static_cast<std::uint32_t>(pad_lo8) * 0x01010101u;
        const int total_rows = geometry.batch * geometry.out_h;
        const std::size_t row_t_bytes =
            static_cast<std::size_t>(k4_c) * width_stride * 4u;

        for (int grp = 0; grp < geometry.groups; ++grp) {
            const std::int8_t* weight_group =
                weights + static_cast<std::size_t>(grp) * geometry.weight_group_bytes;
            const std::int64_t* offset_group =
                off_i64 + static_cast<std::size_t>(grp) * geometry.out_ch_pad16;
            const float* scale_group =
                scale + static_cast<std::size_t>(grp) * geometry.out_ch_pad16;
            const float* bias_group =
                bias + static_cast<std::size_t>(grp) * geometry.out_ch_pad16;

            GlobalPool().ParallelFor(total_rows, requested_threads,
                                     [&](int row_begin, int row_end, int worker) {
                ThreadScratch& scratch =
                    context.thread_scratch[static_cast<std::size_t>(worker)];
                std::uint32_t* pad_hi = reinterpret_cast<std::uint32_t*>(
                    scratch.pad_row.ensure(row_t_bytes));
                std::uint32_t* pad_lo = reinterpret_cast<std::uint32_t*>(
                    scratch.pad_row_lo.ensure(row_t_bytes));
                std::memset(pad_hi, pad_hi8, row_t_bytes);
                std::memset(pad_lo, pad_lo8, row_t_bytes);
                std::uint32_t* ring_hi = reinterpret_cast<std::uint32_t*>(
                    scratch.ring_buf.ensure(3u * row_t_bytes));
                std::uint32_t* ring_lo = reinterpret_cast<std::uint32_t*>(
                    scratch.ring_buf_lo.ensure(3u * row_t_bytes));

                int current_n = -1;
                int cached_ih[3] = {-999999, -999999, -999999};

                auto get_row = [&](int n, int ih, const std::uint8_t*& out_hi,
                                   const std::uint8_t*& out_lo) {
                    if (ih < 0 || ih >= geometry.in_h) {
                        out_hi = reinterpret_cast<const std::uint8_t*>(pad_hi);
                        out_lo = reinterpret_cast<const std::uint8_t*>(pad_lo);
                        return;
                    }
                    if (n != current_n) {
                        current_n = n;
                        cached_ih[0] = cached_ih[1] = cached_ih[2] = -999999;
                    }
                    const int slot = ih % 3;
                    if (cached_ih[slot] != ih) {
                        const std::uint16_t* src_row =
                            x16 +
                            (static_cast<std::size_t>(n) * geometry.in_h + ih) *
                                geometry.in_w * geometry.in_c;
                        std::uint32_t* dst_hi =
                            ring_hi + static_cast<std::size_t>(slot) * k4_c *
                                          width_stride;
                        std::uint32_t* dst_lo =
                            ring_lo + static_cast<std::size_t>(slot) * k4_c *
                                          width_stride;
#if defined(__aarch64__)
                        Arm64PackRowU16ToHiLoT(src_row, geometry.in_w,
                                               geometry.in_c, grp * c_g, k4_c,
                                               geometry.pad_left,
                                               geometry.pad_right, width_stride,
                                               pad_hi4, pad_lo4, dst_hi, dst_lo);
#elif defined(__x86_64__)
                        X86Avx2PackRowU16ToHiLoT(src_row, geometry.in_w,
                                                 geometry.in_c, grp * c_g, k4_c,
                                                 geometry.pad_left,
                                                 geometry.pad_right,
                                                 width_stride, pad_hi4, pad_lo4,
                                                 dst_hi, dst_lo);
#endif
                        cached_ih[slot] = ih;
                    }
                    out_hi = reinterpret_cast<const std::uint8_t*>(
                        ring_hi +
                        static_cast<std::size_t>(slot) * k4_c * width_stride);
                    out_lo = reinterpret_cast<const std::uint8_t*>(
                        ring_lo +
                        static_cast<std::size_t>(slot) * k4_c * width_stride);
                };

                for (int row = row_begin; row < row_end; ++row) {
                    const int n = row / geometry.out_h;
                    const int oh = row % geometry.out_h;
                    const std::uint8_t* h0 = nullptr;
                    const std::uint8_t* h1 = nullptr;
                    const std::uint8_t* h2 = nullptr;
                    const std::uint8_t* l0 = nullptr;
                    const std::uint8_t* l1 = nullptr;
                    const std::uint8_t* l2 = nullptr;
                    get_row(n, oh - geometry.pad_top + 0, h0, l0);
                    get_row(n, oh - geometry.pad_top + 1, h1, l1);
                    get_row(n, oh - geometry.pad_top + 2, h2, l2);
                    std::uint8_t* out_row_g =
                        conv_out +
                        (static_cast<std::size_t>(row) * geometry.out_w *
                             geometry.out_channels_total +
                         static_cast<std::size_t>(grp) * oc_g) *
                            out_bpe;
#if defined(__aarch64__)
                    Arm64SmeConv3x3RowU16(geometry.quant_mode, geometry.out_w,
                                          oc_g, k4_c, width_stride, h0, h1, h2,
                                          l0, l1, l2, weight_group, offset_group,
                                          scale_group, bias_group, out_row_g,
                                          geometry.out_channels_total,
                                          geometry.qmax);
#elif defined(__x86_64__)
                    if (use_avx512) {
                        X86Avx512Conv3x3RowU16(
                            geometry.quant_mode, geometry.out_w, oc_g, k4_c,
                            width_stride, h0, h1, h2, l0, l1, l2, weight_group,
                            offset_group, scale_group, bias_group, out_row_g,
                            geometry.out_channels_total, geometry.qmax);
                    } else {
                        X86Avx2Conv3x3RowU16(
                            geometry.quant_mode, geometry.out_w, oc_g, k4_c,
                            width_stride, h0, h1, h2, l0, l1, l2, weight_group,
                            offset_group, scale_group, bias_group, out_row_g,
                            geometry.out_channels_total, geometry.qmax);
                    }
#endif
                }
            });
        }
        return true;
    }

    const int total_pixels = geometry.batch * geometry.out_h * geometry.out_w;
    constexpr int kChunkM = 128;
    const int num_chunks = (total_pixels + kChunkM - 1) / kChunkM;

    for (int grp = 0; grp < geometry.groups; ++grp) {
        const std::int8_t* weight_group =
            weights + static_cast<std::size_t>(grp) * geometry.weight_group_bytes;
        const std::int64_t* offset_group =
            off_i64 + static_cast<std::size_t>(grp) * geometry.out_ch_pad16;
        const float* scale_group =
            scale + static_cast<std::size_t>(grp) * geometry.out_ch_pad16;
        const float* bias_group =
            bias + static_cast<std::size_t>(grp) * geometry.out_ch_pad16;

        GlobalPool().ParallelFor(num_chunks, requested_threads,
                                 [&](int chunk_begin, int chunk_end, int worker) {
            ThreadScratch& scratch =
                context.thread_scratch[static_cast<std::size_t>(worker)];
            const std::size_t pack_bytes =
                static_cast<std::size_t>((kChunkM + 31) / 32) * k4 * 128u;
            std::uint8_t* a_hi = scratch.a_pack.ensure(pack_bytes);
            std::uint8_t* a_lo = scratch.a_pack_lo.ensure(pack_bytes);

            for (int chunk = chunk_begin; chunk < chunk_end; ++chunk) {
                const int m0 = chunk * kChunkM;
                const int mc = std::min(kChunkM, total_pixels - m0);
                PackIm2colChunkU16(x16, geometry, grp * c_g, pad_u16, m0, mc,
                                   a_hi, a_lo, scratch.row_tmp,
                                   scratch.row_tmp_lo);
                std::uint8_t* dst =
                    conv_out +
                    (static_cast<std::size_t>(m0) * geometry.out_channels_total +
                     static_cast<std::size_t>(grp) * oc_g) *
                        out_bpe;
#if defined(__aarch64__)
                Arm64SmeGemmPackedU16(geometry.quant_mode, mc, oc_g, k4, a_hi,
                                      a_lo, weight_group, offset_group,
                                      scale_group, bias_group, dst,
                                      geometry.out_channels_total,
                                      geometry.qmax);
#elif defined(__x86_64__)
                if (use_avx512) {
                    X86Avx512GemmPackedU16(geometry.quant_mode, mc, oc_g, k4,
                                           a_hi, a_lo, weight_group,
                                           offset_group, scale_group,
                                           bias_group, dst,
                                           geometry.out_channels_total,
                                           geometry.qmax);
                } else {
                    X86Avx2GemmPackedU16(geometry.quant_mode, mc, oc_g, k4,
                                         a_hi, a_lo, weight_group, offset_group,
                                         scale_group, bias_group, dst,
                                         geometry.out_channels_total,
                                         geometry.qmax);
                }
#endif
            }
        });
    }
    return true;
#endif  // defined(__aarch64__) || defined(__x86_64__)
}

}  // namespace axjoint::detail
