// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 kojimako.

// ARM64 NEON tensor packing and transpose primitives (3x3 row-T, 1x1 GEMM
// packing, and u16 byte deinterleave). Shared tiling/padding/tail loops live
// in `kernels_pack_common.hpp`.
//
#include "kernels_simd.hpp"

#if defined(__aarch64__)

#include <arm_neon.h>

#include <cstddef>
#include <cstdint>

#include "kernels_common.hpp"
#include "kernels_pack_common.hpp"

namespace axjoint::detail {
namespace {

inline void Transpose4x4U32(uint32x4_t& row0, uint32x4_t& row1,
                            uint32x4_t& row2, uint32x4_t& row3) {
    const uint32x4_t pair0 = vtrn1q_u32(row0, row1);
    const uint32x4_t pair1 = vtrn2q_u32(row0, row1);
    const uint32x4_t pair2 = vtrn1q_u32(row2, row3);
    const uint32x4_t pair3 = vtrn2q_u32(row2, row3);
    row0 = vreinterpretq_u32_u64(
        vtrn1q_u64(vreinterpretq_u64_u32(pair0), vreinterpretq_u64_u32(pair2)));
    row2 = vreinterpretq_u32_u64(
        vtrn2q_u64(vreinterpretq_u64_u32(pair0), vreinterpretq_u64_u32(pair2)));
    row1 = vreinterpretq_u32_u64(
        vtrn1q_u64(vreinterpretq_u64_u32(pair1), vreinterpretq_u64_u32(pair3)));
    row3 = vreinterpretq_u32_u64(
        vtrn2q_u64(vreinterpretq_u64_u32(pair1), vreinterpretq_u64_u32(pair3)));
}

// NEON microkernel primitives consumed by the shared packing scaffolding.
struct Arm64PackTraits {
    static void LoadTransposeStore4x4(const std::uint32_t* p0,
                                      const std::uint32_t* p1,
                                      const std::uint32_t* p2,
                                      const std::uint32_t* p3, int k,
                                      std::uint32_t* out, int stride_words) {
        uint32x4_t row0 = vld1q_u32(p0 + k);
        uint32x4_t row1 = vld1q_u32(p1 + k);
        uint32x4_t row2 = vld1q_u32(p2 + k);
        uint32x4_t row3 = vld1q_u32(p3 + k);
        Transpose4x4U32(row0, row1, row2, row3);
        vst1q_u32(out + 0 * stride_words, row0);
        vst1q_u32(out + 1 * stride_words, row1);
        vst1q_u32(out + 2 * stride_words, row2);
        vst1q_u32(out + 3 * stride_words, row3);
    }

    static void DeinterleaveTransposeStore4x4(
        const std::uint8_t* p0, const std::uint8_t* p1, const std::uint8_t* p2,
        const std::uint8_t* p3, int k, std::uint32_t* dst_lo,
        std::uint32_t* dst_hi, int stride_words) {
        const uint8x16x2_t d0 = vld2q_u8(p0 + static_cast<std::size_t>(k) * 8u);
        const uint8x16x2_t d1 = vld2q_u8(p1 + static_cast<std::size_t>(k) * 8u);
        const uint8x16x2_t d2 = vld2q_u8(p2 + static_cast<std::size_t>(k) * 8u);
        const uint8x16x2_t d3 = vld2q_u8(p3 + static_cast<std::size_t>(k) * 8u);

        uint32x4_t l0 = vreinterpretq_u32_u8(d0.val[0]);
        uint32x4_t l1 = vreinterpretq_u32_u8(d1.val[0]);
        uint32x4_t l2 = vreinterpretq_u32_u8(d2.val[0]);
        uint32x4_t l3 = vreinterpretq_u32_u8(d3.val[0]);
        Transpose4x4U32(l0, l1, l2, l3);
        vst1q_u32(dst_lo + 0 * stride_words, l0);
        vst1q_u32(dst_lo + 1 * stride_words, l1);
        vst1q_u32(dst_lo + 2 * stride_words, l2);
        vst1q_u32(dst_lo + 3 * stride_words, l3);

        uint32x4_t h0 = vreinterpretq_u32_u8(d0.val[1]);
        uint32x4_t h1 = vreinterpretq_u32_u8(d1.val[1]);
        uint32x4_t h2 = vreinterpretq_u32_u8(d2.val[1]);
        uint32x4_t h3 = vreinterpretq_u32_u8(d3.val[1]);
        Transpose4x4U32(h0, h1, h2, h3);
        vst1q_u32(dst_hi + 0 * stride_words, h0);
        vst1q_u32(dst_hi + 1 * stride_words, h1);
        vst1q_u32(dst_hi + 2 * stride_words, h2);
        vst1q_u32(dst_hi + 3 * stride_words, h3);
    }

    static void Deinterleave16Bytes(const std::uint8_t* src,
                                    std::uint8_t* dst_lo,
                                    std::uint8_t* dst_hi) {
        const uint8x16x2_t split = vld2q_u8(src);
        vst1q_u8(dst_lo, split.val[0]);
        vst1q_u8(dst_hi, split.val[1]);
    }
};

}  // namespace

void Arm64PackRowU8ToT(const std::uint8_t* src_row, int width, int channels,
                       int channel_offset, int k4_c, int pad_left,
                       int /*pad_right*/, int width_stride,
                       std::uint32_t pad_word, std::uint32_t* dst_t) {
    PackRowU8ToTShared<Arm64PackTraits>(src_row, width, channels,
                                        channel_offset, k4_c, pad_left,
                                        width_stride, pad_word, dst_t);
}

void Arm64PackRowU16ToHiLoT(const std::uint16_t* src_row, int width,
                            int channels, int channel_offset, int k4_c,
                            int pad_left, int /*pad_right*/, int width_stride,
                            std::uint32_t pad_hi_word,
                            std::uint32_t pad_lo_word,
                            std::uint32_t* dst_hi_t, std::uint32_t* dst_lo_t) {
    PackRowU16ToHiLoTShared<Arm64PackTraits>(
        src_row, width, channels, channel_offset, k4_c, pad_left, width_stride,
        pad_hi_word, pad_lo_word, dst_hi_t, dst_lo_t);
}

void Arm64Pack1x1ChunkU8(const std::uint8_t* x, int m_start, int m_count,
                         int channels, int channel_offset,
                         int channels_per_group, std::uint8_t* a_pack) {
    Pack1x1ChunkU8Shared<Arm64PackTraits>(x, m_start, m_count, channels,
                                          channel_offset, channels_per_group,
                                          a_pack);
}

void Arm64DeinterleaveU16Row(const std::uint16_t* src, std::uint8_t* dst_lo,
                             std::uint8_t* dst_hi, int count) {
    DeinterleaveU16RowShared<Arm64PackTraits>(src, dst_lo, dst_hi, count);
}

}  // namespace axjoint::detail

#endif  // defined(__aarch64__)
