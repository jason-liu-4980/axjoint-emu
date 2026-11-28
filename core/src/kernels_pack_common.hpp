// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 kojimako.

// Shared scalar tiling and padding loops for per-ISA tensor packing kernels
// (3x3 row transpose, 1x1 GEMM packing, and u16 byte deinterleave).
//
// Each ISA translation unit provides the vector primitives (4x4 uint32
// transpose load/store, 16-lane u16 byte deinterleave, and strided
// deinterleaving store) via `SimdTraits`, while boundary, pad-fill, tail, and
// block addressing loops live here once.
//
// `SimdTraits` must provide the following static functions:
//
//   LoadTransposeStore4x4(p0, p1, p2, p3, k, out, stride_words)
//       Load lane `k` of four rows, transpose the 4x4 uint32 tile and store
//       the four columns at `out + column * stride_words`.
//
//   DeinterleaveTransposeStore4x4(p0, p1, p2, p3, k, dst_lo, dst_hi,
//                                 stride_words)
//       Deinterleave the low/high bytes of 16 u16 samples per row, transpose
//       both 4x4 tiles and store them at `dst_lo` / `dst_hi`.
//
//   Deinterleave16Bytes(src, dst_lo, dst_hi)
//       Split 16 u16 samples into 16 low bytes and 16 high bytes.
//
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace axjoint::detail {

// 16 output lanes of a 32-row packing block, in uint32 words.
inline constexpr int kPackHalfBlockStrideWords = 32;

// Fill the left/right halo of one transposed row-tile plane.
inline void PackFillRowHalo(std::uint32_t* dst_t, int k4_c, int pad_left,
                            int width, int width_stride, std::uint32_t pad_word) {
    if (pad_left > 0) {
        for (int k = 0; k < k4_c; ++k) {
            std::uint32_t* dst_row =
                dst_t + static_cast<std::size_t>(k) * width_stride;
            for (int col = 0; col < pad_left; ++col) {
                dst_row[col] = pad_word;
            }
        }
    }
    const int right_start = pad_left + width;
    if (right_start < width_stride) {
        for (int k = 0; k < k4_c; ++k) {
            std::uint32_t* dst_row =
                dst_t + static_cast<std::size_t>(k) * width_stride;
            for (int col = right_start; col < width_stride; ++col) {
                dst_row[col] = pad_word;
            }
        }
    }
}

// 3x3 row-T packing of interleaved u8 pixels.
template <class SimdTraits>
void PackRowU8ToTShared(const std::uint8_t* src_row, int width, int channels,
                        int channel_offset, int k4_c, int pad_left,
                        int width_stride, std::uint32_t pad_word,
                        std::uint32_t* dst_t) {
    PackFillRowHalo(dst_t, k4_c, pad_left, width, width_stride, pad_word);

    int col = 0;
    for (; col + 4 <= width; col += 4) {
        const std::uint32_t* p0 = reinterpret_cast<const std::uint32_t*>(
            src_row + static_cast<std::size_t>(col + 0) * channels +
            channel_offset);
        const std::uint32_t* p1 = reinterpret_cast<const std::uint32_t*>(
            src_row + static_cast<std::size_t>(col + 1) * channels +
            channel_offset);
        const std::uint32_t* p2 = reinterpret_cast<const std::uint32_t*>(
            src_row + static_cast<std::size_t>(col + 2) * channels +
            channel_offset);
        const std::uint32_t* p3 = reinterpret_cast<const std::uint32_t*>(
            src_row + static_cast<std::size_t>(col + 3) * channels +
            channel_offset);
        int k = 0;
        for (; k + 4 <= k4_c; k += 4) {
            std::uint32_t* out =
                dst_t + static_cast<std::size_t>(k) * width_stride + pad_left +
                col;
            SimdTraits::LoadTransposeStore4x4(p0, p1, p2, p3, k, out,
                                             width_stride);
        }
        for (; k < k4_c; ++k) {
            std::uint32_t* out =
                dst_t + static_cast<std::size_t>(k) * width_stride + pad_left +
                col;
            out[0] = p0[k];
            out[1] = p1[k];
            out[2] = p2[k];
            out[3] = p3[k];
        }
    }
    for (; col < width; ++col) {
        const std::uint32_t* pixel = reinterpret_cast<const std::uint32_t*>(
            src_row + static_cast<std::size_t>(col) * channels +
            channel_offset);
        for (int k = 0; k < k4_c; ++k) {
            dst_t[static_cast<std::size_t>(k) * width_stride + pad_left + col] =
                pixel[k];
        }
    }
}

// 3x3 row-T packing of u16 pixels split into high/low byte planes.
template <class SimdTraits>
void PackRowU16ToHiLoTShared(const std::uint16_t* src_row, int width,
                             int channels, int channel_offset, int k4_c,
                             int pad_left, int width_stride,
                             std::uint32_t pad_hi_word,
                             std::uint32_t pad_lo_word,
                             std::uint32_t* dst_hi_t,
                             std::uint32_t* dst_lo_t) {
    PackFillRowHalo(dst_hi_t, k4_c, pad_left, width, width_stride,
                    pad_hi_word);
    PackFillRowHalo(dst_lo_t, k4_c, pad_left, width, width_stride,
                    pad_lo_word);

    int col = 0;
    for (; col + 4 <= width; col += 4) {
        const std::uint8_t* p0 = reinterpret_cast<const std::uint8_t*>(
            src_row + static_cast<std::size_t>(col + 0) * channels +
            channel_offset);
        const std::uint8_t* p1 = reinterpret_cast<const std::uint8_t*>(
            src_row + static_cast<std::size_t>(col + 1) * channels +
            channel_offset);
        const std::uint8_t* p2 = reinterpret_cast<const std::uint8_t*>(
            src_row + static_cast<std::size_t>(col + 2) * channels +
            channel_offset);
        const std::uint8_t* p3 = reinterpret_cast<const std::uint8_t*>(
            src_row + static_cast<std::size_t>(col + 3) * channels +
            channel_offset);
        int k = 0;
        for (; k + 4 <= k4_c; k += 4) {
            std::uint32_t* dl =
                dst_lo_t + static_cast<std::size_t>(k) * width_stride +
                pad_left + col;
            std::uint32_t* dh =
                dst_hi_t + static_cast<std::size_t>(k) * width_stride +
                pad_left + col;
            SimdTraits::DeinterleaveTransposeStore4x4(p0, p1, p2, p3, k, dl,
                                                      dh, width_stride);
        }
        for (; k < k4_c; ++k) {
            for (int r = 0; r < 4; ++r) {
                const std::uint16_t* q =
                    src_row + static_cast<std::size_t>(col + r) * channels +
                    channel_offset + k * 4;
                dst_lo_t[static_cast<std::size_t>(k) * width_stride + pad_left +
                         col + r] =
                    static_cast<std::uint32_t>(q[0] & 0xFFu) |
                    (static_cast<std::uint32_t>(q[1] & 0xFFu) << 8) |
                    (static_cast<std::uint32_t>(q[2] & 0xFFu) << 16) |
                    (static_cast<std::uint32_t>(q[3] & 0xFFu) << 24);
                dst_hi_t[static_cast<std::size_t>(k) * width_stride + pad_left +
                         col + r] =
                    static_cast<std::uint32_t>(q[0] >> 8) |
                    (static_cast<std::uint32_t>(q[1] >> 8) << 8) |
                    (static_cast<std::uint32_t>(q[2] >> 8) << 16) |
                    (static_cast<std::uint32_t>(q[3] >> 8) << 24);
            }
        }
    }
    for (; col < width; ++col) {
        const std::uint16_t* pixel =
            src_row + static_cast<std::size_t>(col) * channels + channel_offset;
        for (int k = 0; k < k4_c; ++k) {
            const std::uint16_t* q = pixel + k * 4;
            dst_lo_t[static_cast<std::size_t>(k) * width_stride + pad_left + col] =
                static_cast<std::uint32_t>(q[0] & 0xFFu) |
                (static_cast<std::uint32_t>(q[1] & 0xFFu) << 8) |
                (static_cast<std::uint32_t>(q[2] & 0xFFu) << 16) |
                (static_cast<std::uint32_t>(q[3] & 0xFFu) << 24);
            dst_hi_t[static_cast<std::size_t>(k) * width_stride + pad_left + col] =
                static_cast<std::uint32_t>(q[0] >> 8) |
                (static_cast<std::uint32_t>(q[1] >> 8) << 8) |
                (static_cast<std::uint32_t>(q[2] >> 8) << 16) |
                (static_cast<std::uint32_t>(q[3] >> 8) << 24);
        }
    }
}

// 1x1 packed-GEMM activation packing (32 rows per block, two 16-row halves).
template <class SimdTraits>
void Pack1x1ChunkU8Shared(const std::uint8_t* x, int m_start, int m_count,
                          int channels, int channel_offset,
                          int channels_per_group, std::uint8_t* a_pack) {
    const int k4 = (channels_per_group + 3) / 4;
    const std::size_t block_bytes = static_cast<std::size_t>(k4) * 128u;
    const bool channels_mod4 = (channels_per_group % 4 == 0);

    for (int bm = 0; bm < m_count; bm += 32) {
        const int rem = std::min(32, m_count - bm);
        std::uint8_t* dst_blk =
            a_pack + static_cast<std::size_t>(bm / 32) * block_bytes;
        if (channels_mod4) {
            for (int half = 0; half < 2; ++half) {
                const int half_offset = half * 16;
                const int half_rem = std::max(0, std::min(16, rem - half_offset));
                if (half_rem == 0) {
                    for (int k = 0; k < k4; ++k) {
                        std::memset(dst_blk + static_cast<std::size_t>(k) * 128u +
                                        static_cast<std::size_t>(half) * 64u,
                                    0, 64u);
                    }
                    continue;
                }
                int r = 0;
                for (; r + 4 <= half_rem; r += 4) {
                    const std::uint32_t* p0 = reinterpret_cast<const std::uint32_t*>(
                        x + static_cast<std::size_t>(m_start + bm + half_offset + r + 0) *
                                channels +
                        channel_offset);
                    const std::uint32_t* p1 = reinterpret_cast<const std::uint32_t*>(
                        x + static_cast<std::size_t>(m_start + bm + half_offset + r + 1) *
                                channels +
                        channel_offset);
                    const std::uint32_t* p2 = reinterpret_cast<const std::uint32_t*>(
                        x + static_cast<std::size_t>(m_start + bm + half_offset + r + 2) *
                                channels +
                        channel_offset);
                    const std::uint32_t* p3 = reinterpret_cast<const std::uint32_t*>(
                        x + static_cast<std::size_t>(m_start + bm + half_offset + r + 3) *
                                channels +
                        channel_offset);
                    int k = 0;
                    for (; k + 4 <= k4; k += 4) {
                        std::uint32_t* out = reinterpret_cast<std::uint32_t*>(
                                                 dst_blk +
                                                 static_cast<std::size_t>(k) * 128u +
                                                 static_cast<std::size_t>(half) * 64u) +
                                             r;
                        SimdTraits::LoadTransposeStore4x4(
                            p0, p1, p2, p3, k, out,
                            kPackHalfBlockStrideWords);
                    }
                    for (; k < k4; ++k) {
                        std::uint32_t* out = reinterpret_cast<std::uint32_t*>(
                                                 dst_blk +
                                                 static_cast<std::size_t>(k) * 128u +
                                                 static_cast<std::size_t>(half) * 64u) +
                                             r;
                        out[0] = p0[k];
                        out[1] = p1[k];
                        out[2] = p2[k];
                        out[3] = p3[k];
                    }
                }
                for (; r < half_rem; ++r) {
                    const std::uint32_t* pixel = reinterpret_cast<const std::uint32_t*>(
                        x + static_cast<std::size_t>(m_start + bm + half_offset + r) *
                                channels +
                        channel_offset);
                    for (int k = 0; k < k4; ++k) {
                        reinterpret_cast<std::uint32_t*>(
                            dst_blk + static_cast<std::size_t>(k) * 128u +
                            static_cast<std::size_t>(half) * 64u)[r] = pixel[k];
                    }
                }
                if (half_rem < 16) {
                    for (int k = 0; k < k4; ++k) {
                        std::uint32_t* out = reinterpret_cast<std::uint32_t*>(
                            dst_blk + static_cast<std::size_t>(k) * 128u +
                            static_cast<std::size_t>(half) * 64u);
                        for (int rr = half_rem; rr < 16; ++rr) {
                            out[rr] = 0u;
                        }
                    }
                }
            }
        } else {
            std::memset(dst_blk, 0, block_bytes);
            for (int r = 0; r < rem; ++r) {
                const std::uint8_t* src =
                    x + static_cast<std::size_t>(m_start + bm + r) * channels +
                    channel_offset;
                const int half = r >> 4;
                const int lane = r & 15;
                int k = 0;
                for (; k + 4 <= channels_per_group; k += 4) {
                    std::memcpy(dst_blk + static_cast<std::size_t>(k >> 2) * 128u +
                                    static_cast<std::size_t>(half) * 64u +
                                    static_cast<std::size_t>(lane) * 4u,
                                src + k, 4u);
                }
                if (k < channels_per_group) {
                    std::memcpy(dst_blk + static_cast<std::size_t>(k >> 2) * 128u +
                                    static_cast<std::size_t>(half) * 64u +
                                    static_cast<std::size_t>(lane) * 4u,
                                src + k,
                                static_cast<std::size_t>(channels_per_group - k));
                }
            }
        }
    }
}

// Low/high byte split of a contiguous u16 row.
template <class SimdTraits>
void DeinterleaveU16RowShared(const std::uint16_t* src, std::uint8_t* dst_lo,
                              std::uint8_t* dst_hi, int count) {
    int c = 0;
    for (; c + 16 <= count; c += 16) {
        SimdTraits::Deinterleave16Bytes(
            reinterpret_cast<const std::uint8_t*>(src + c), dst_lo + c,
            dst_hi + c);
    }
    for (; c < count; ++c) {
        const std::uint16_t sample = src[c];
        dst_lo[c] = static_cast<std::uint8_t>(sample & 0xFFu);
        dst_hi[c] = static_cast<std::uint8_t>(sample >> 8);
    }
}

}  // namespace axjoint::detail
