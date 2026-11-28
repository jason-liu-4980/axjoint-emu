// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 kojimako.

// x86_64 AVX2 bit-exact tensor packing & transpose kernels (3x3 row-T,
// 1x1 GEMM packing, and u16 byte deinterleave).
//
// Compiled per-file with `-mavx2` on x86_64 and only entered after a runtime
// `CpuSupportsX86Avx2()` check.  Only the SSE/AVX2 primitives live here; the
// shared tiling / padding / tail scaffolding is in `kernels_pack_common.hpp`.
//
#include "kernels_simd.hpp"

#if defined(__x86_64__)

#include <cstddef>
#include <cstdint>

#include "kernels_quant_dispatch.hpp"
#include "kernels_pack_common.hpp"

#if defined(__AVX2__)
#include <immintrin.h>

namespace axjoint::detail {
namespace {

inline void Transpose4x4U32(__m128i& row0, __m128i& row1, __m128i& row2,
                            __m128i& row3) {
    const __m128i pair0 = _mm_unpacklo_epi32(row0, row1);
    const __m128i pair1 = _mm_unpackhi_epi32(row0, row1);
    const __m128i pair2 = _mm_unpacklo_epi32(row2, row3);
    const __m128i pair3 = _mm_unpackhi_epi32(row2, row3);
    row0 = _mm_unpacklo_epi64(pair0, pair2);
    row1 = _mm_unpackhi_epi64(pair0, pair2);
    row2 = _mm_unpacklo_epi64(pair1, pair3);
    row3 = _mm_unpackhi_epi64(pair1, pair3);
}

inline void Deinterleave16U16(const std::uint8_t* src32, __m128i& lo_bytes,
                              __m128i& hi_bytes) {
    const __m128i shuf_lo =
        _mm_setr_epi8(0, 2, 4, 6, 8, 10, 12, 14, -1, -1, -1, -1, -1, -1, -1, -1);
    const __m128i shuf_hi =
        _mm_setr_epi8(1, 3, 5, 7, 9, 11, 13, 15, -1, -1, -1, -1, -1, -1, -1, -1);
    const __m128i first =
        _mm_loadu_si128(reinterpret_cast<const __m128i*>(src32));
    const __m128i second =
        _mm_loadu_si128(reinterpret_cast<const __m128i*>(src32 + 16));
    lo_bytes = _mm_unpacklo_epi64(_mm_shuffle_epi8(first, shuf_lo),
                                  _mm_shuffle_epi8(second, shuf_lo));
    hi_bytes = _mm_unpacklo_epi64(_mm_shuffle_epi8(first, shuf_hi),
                                  _mm_shuffle_epi8(second, shuf_hi));
}

// AVX2 microkernel primitives consumed by the shared packing scaffolding.
struct X86Avx2PackTraits {
    static void LoadTransposeStore4x4(const std::uint32_t* p0,
                                      const std::uint32_t* p1,
                                      const std::uint32_t* p2,
                                      const std::uint32_t* p3, int k,
                                      std::uint32_t* out, int stride_words) {
        __m128i row0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p0 + k));
        __m128i row1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p1 + k));
        __m128i row2 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p2 + k));
        __m128i row3 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p3 + k));
        Transpose4x4U32(row0, row1, row2, row3);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(out + 0 * stride_words), row0);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(out + 1 * stride_words), row1);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(out + 2 * stride_words), row2);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(out + 3 * stride_words), row3);
    }

    static void DeinterleaveTransposeStore4x4(
        const std::uint8_t* p0, const std::uint8_t* p1, const std::uint8_t* p2,
        const std::uint8_t* p3, int k, std::uint32_t* dst_lo,
        std::uint32_t* dst_hi, int stride_words) {
        __m128i l0, h0, l1, h1, l2, h2, l3, h3;
        Deinterleave16U16(p0 + static_cast<std::size_t>(k) * 8u, l0, h0);
        Deinterleave16U16(p1 + static_cast<std::size_t>(k) * 8u, l1, h1);
        Deinterleave16U16(p2 + static_cast<std::size_t>(k) * 8u, l2, h2);
        Deinterleave16U16(p3 + static_cast<std::size_t>(k) * 8u, l3, h3);

        Transpose4x4U32(l0, l1, l2, l3);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst_lo + 0 * stride_words), l0);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst_lo + 1 * stride_words), l1);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst_lo + 2 * stride_words), l2);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst_lo + 3 * stride_words), l3);

        Transpose4x4U32(h0, h1, h2, h3);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst_hi + 0 * stride_words), h0);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst_hi + 1 * stride_words), h1);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst_hi + 2 * stride_words), h2);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst_hi + 3 * stride_words), h3);
    }

    static void Deinterleave16Bytes(const std::uint8_t* src,
                                    std::uint8_t* dst_lo,
                                    std::uint8_t* dst_hi) {
        __m128i lo_bytes;
        __m128i hi_bytes;
        Deinterleave16U16(src, lo_bytes, hi_bytes);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst_lo), lo_bytes);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst_hi), hi_bytes);
    }
};

}  // namespace

bool X86Avx2Compiled() { return true; }

void X86Avx2PackRowU8ToT(const std::uint8_t* src_row, int width, int channels,
                         int channel_offset, int k4_c, int pad_left,
                         int /*pad_right*/, int width_stride,
                         std::uint32_t pad_word, std::uint32_t* dst_t) {
    PackRowU8ToTShared<X86Avx2PackTraits>(src_row, width, channels,
                                          channel_offset, k4_c, pad_left,
                                          width_stride, pad_word, dst_t);
}

void X86Avx2PackRowU16ToHiLoT(const std::uint16_t* src_row, int width,
                              int channels, int channel_offset, int k4_c,
                              int pad_left, int /*pad_right*/, int width_stride,
                              std::uint32_t pad_hi_word,
                              std::uint32_t pad_lo_word,
                              std::uint32_t* dst_hi_t,
                              std::uint32_t* dst_lo_t) {
    PackRowU16ToHiLoTShared<X86Avx2PackTraits>(
        src_row, width, channels, channel_offset, k4_c, pad_left, width_stride,
        pad_hi_word, pad_lo_word, dst_hi_t, dst_lo_t);
}

void X86Avx2Pack1x1ChunkU8(const std::uint8_t* x, int m_start, int m_count,
                           int channels, int channel_offset,
                           int channels_per_group, std::uint8_t* a_pack) {
    Pack1x1ChunkU8Shared<X86Avx2PackTraits>(x, m_start, m_count, channels,
                                            channel_offset, channels_per_group,
                                            a_pack);
}

void X86Avx2DeinterleaveU16Row(const std::uint16_t* src, std::uint8_t* dst_lo,
                               std::uint8_t* dst_hi, int count) {
    DeinterleaveU16RowShared<X86Avx2PackTraits>(src, dst_lo, dst_hi, count);
}

}  // namespace axjoint::detail

#else  // !defined(__AVX2__)

namespace axjoint::detail {

bool X86Avx2Compiled() { return false; }

AXJOINT_DEFINE_UNSUPPORTED_KERNEL(void, X86Avx2PackRowU8ToT,
                                  const std::uint8_t*, int, int, int, int, int,
                                  int, int, std::uint32_t, std::uint32_t*)
AXJOINT_DEFINE_UNSUPPORTED_KERNEL(void, X86Avx2PackRowU16ToHiLoT,
                                  const std::uint16_t*, int, int, int, int, int,
                                  int, int, std::uint32_t, std::uint32_t,
                                  std::uint32_t*, std::uint32_t*)
AXJOINT_DEFINE_UNSUPPORTED_KERNEL(void, X86Avx2Pack1x1ChunkU8,
                                  const std::uint8_t*, int, int, int, int, int,
                                  std::uint8_t*)
AXJOINT_DEFINE_UNSUPPORTED_KERNEL(void, X86Avx2DeinterleaveU16Row,
                                  const std::uint16_t*, std::uint8_t*,
                                  std::uint8_t*, int)

}  // namespace axjoint::detail

#endif  // defined(__AVX2__)
#endif  // defined(__x86_64__)
