// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 kojimako.

// Architecture-specific SIMD capability checks and kernel dispatch hooks.
//
// Each ISA lives in its own translation unit compiled with per-file flags
// (ARM64 NEON, ARM64 SME2/SVE2, x86_64 AVX2, x86_64 AVX-512 VNNI) and guarded
// by runtime feature probes, falling back to the portable scalar executor on
// ARM32 and generic targets.
//
#pragma once

#include <cstddef>
#include <cstdint>

#include "axir_engine.hpp"

namespace axjoint::detail {

// Parsed `OP_CONV` geometry shared by scalar and SIMD convolution paths.
struct ConvGeometry {
    int batch = 0;
    int in_h = 0;
    int in_w = 0;
    int in_c = 0;
    int out_h = 0;
    int out_w = 0;
    int kernel_h = 0;
    int kernel_w = 0;
    int stride_h = 1;
    int stride_w = 1;
    int pad_top = 0;
    int pad_bottom = 0;
    int pad_left = 0;
    int pad_right = 0;
    int groups = 1;
    int channels_per_group = 0;
    int out_channels_per_group = 0;
    int out_channels_total = 0;
    std::size_t weight_panel_bytes = 0u;  // bytes per 16-output-channel panel
    std::size_t weight_group_bytes = 0u;  // bytes per convolution group
    int out_ch_pad16 = 0;                 // per-group epilogue parameter stride
    int channel_pad16 = 0;                // depthwise weight channel stride
    int out_bpe = 1;
    int quant_mode = 20;
    float qmax = 0.0f;
    bool ftr_offset0 = false;
};

// Runtime ISA capability probes and human-readable CPU backend identifier.
bool CpuSupportsArm64Sme();
bool CpuSupportsX86Avx2();
bool CpuSupportsX86Avx512Vnni();
const char* CpuBackendName();

// 1D conversion / fill fast paths (returns true when handled by SIMD).
bool SimdCopyConvertU8ToF32(float* dst, const std::uint8_t* src, std::size_t count);
bool SimdCopyConvertU16ToF32(float* dst, const std::uint16_t* src, std::size_t count);
bool SimdFillScalarU16(std::uint16_t* dst, std::uint16_t value, std::size_t count);
bool SimdFillScalarU32(std::uint32_t* dst, std::uint32_t value, std::size_t count);

// Row-level SubIP / pooling fast paths (returns true when handled by SIMD).
bool SimdDepthwiseRowU8(const std::uint8_t* x_n, std::uint8_t* out_row,
                        const ConvGeometry& geometry, int oh,
                        const std::int8_t* weights, const std::int32_t* offset,
                        const float* scale, const float* bias,
                        std::uint8_t pad_value);

bool SimdMaxPoolRowU8(const std::uint8_t* x_n, std::uint8_t* y_row,
                      int in_w, int channels, int oh, int out_w,
                      int pool_h, int pool_w);

bool SimdYuvCcmRow(const std::uint8_t* y_row, const std::uint8_t* uv_row,
                   std::uint8_t* dst, int width, int chroma_format,
                   const std::int32_t matrix[4][3],
                   const std::int32_t offset[4]);

bool SimdFmaBinop(int wire_op, float* dst, const float* src_a,
                  const float* src_b, bool b_scalar, float scalar_b, int count);

bool SimdFmaQuantizeU8(std::uint8_t* dst, const float* src, int count);
bool SimdFmaQuantizeU16(std::uint16_t* dst, const float* src, int count);
bool SimdPackU8ToU16(std::uint16_t* dst, const std::uint8_t* src,
                     std::size_t count, int mode);
bool SimdUnpackU16ToU8(std::uint8_t* dst, const std::uint16_t* src,
                       std::size_t count, int mode);

// Tiled SIMD convolution driver (3x3 row-T strip, 1x1 packed, general im2col).
// Returns false when no accelerated conv microkernel is active on this CPU.
bool TryExecConvSimd(const ConvGeometry& geometry, const std::uint8_t* x_ptr,
                     std::uint8_t* conv_out, const std::int8_t* weights,
                     const std::uint8_t* offset_bytes, const float* scale,
                     const float* bias, int pad_raw, int if_bit,
                     ExecContext& context, int num_threads);

// Architecture-specific microkernel declarations
#if defined(__aarch64__)
void Arm64PackRowU8ToT(const std::uint8_t* src_row, int width, int channels,
                       int channel_offset, int k4_c, int pad_left,
                       int pad_right, int width_stride, std::uint32_t pad_word,
                       std::uint32_t* dst_t);

void Arm64PackRowU16ToHiLoT(const std::uint16_t* src_row, int width,
                            int channels, int channel_offset, int k4_c,
                            int pad_left, int pad_right, int width_stride,
                            std::uint32_t pad_hi_word,
                            std::uint32_t pad_lo_word,
                            std::uint32_t* dst_hi_t, std::uint32_t* dst_lo_t);

void Arm64Pack1x1ChunkU8(const std::uint8_t* x, int m_start, int m_count,
                         int channels, int channel_offset,
                         int channels_per_group, std::uint8_t* a_pack);

void Arm64DeinterleaveU16Row(const std::uint16_t* src, std::uint8_t* dst_lo,
                             std::uint8_t* dst_hi, int count);

void Arm64DepthwiseRowU8(const std::uint8_t* x_n, std::uint8_t* out_row,
                         const ConvGeometry& geometry, int oh,
                         const std::int8_t* weights,
                         const std::int32_t* offset, const float* scale,
                         const float* bias, std::uint8_t pad_value);

void Arm64MaxPoolRowU8(const std::uint8_t* x_n, std::uint8_t* y_row,
                       int in_w, int channels, int oh, int out_w,
                       int pool_h, int pool_w);

void Arm64YuvCcmRow(const std::uint8_t* y_row, const std::uint8_t* uv_row,
                    std::uint8_t* dst, int width, int chroma_format,
                    const std::int32_t matrix[4][3],
                    const std::int32_t offset[4]);

void Arm64FmaBinop(int wire_op, float* dst, const float* src_a,
                   const float* src_b, bool b_scalar, float scalar_b,
                   int count);

void Arm64FmaQuantizeU8(std::uint8_t* dst, const float* src, int count);
void Arm64FmaQuantizeU16(std::uint16_t* dst, const float* src, int count);
void Arm64PackU8ToU16(std::uint16_t* dst, const std::uint8_t* src,
                      std::size_t count, int mode);
void Arm64UnpackU16ToU8(std::uint8_t* dst, const std::uint16_t* src,
                        std::size_t count, int mode);
void Arm64CopyConvertU8ToF32(float* dst, const std::uint8_t* src,
                             std::size_t count);
void Arm64CopyConvertU16ToF32(float* dst, const std::uint16_t* src,
                              std::size_t count);
void Arm64FillScalarU16(std::uint16_t* dst, std::uint16_t value,
                        std::size_t count);
void Arm64FillScalarU32(std::uint32_t* dst, std::uint32_t value,
                        std::size_t count);

bool Arm64SmeCompiled();

void Arm64SmeConv3x3StripU8(int quant_mode, int strip_rows, int pre_ow,
                            int oc_g, int k4_c, int width_stride,
                            const std::uint8_t* const* row_ptrs,
                            const std::int8_t* b_pack_g,
                            const std::int32_t* off_g, const float* sc_g,
                            const float* bi_g, std::uint8_t* out_strip_g,
                            int out_ch_total, float qmax);

void Arm64SmeGemmPackedU8(int quant_mode, int row_count, int oc_g, int k4,
                          const std::uint8_t* a_pack,
                          const std::int8_t* b_pack_g,
                          const std::int32_t* off_g, const float* sc_g,
                          const float* bi_g, std::uint8_t* out_base,
                          int out_ch_total, float qmax);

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
                           int out_ch_total, float qmax);

void Arm64SmeGemmPackedU16(int quant_mode, int row_count, int oc_g, int k4,
                           const std::uint8_t* a_hi_pack,
                           const std::uint8_t* a_lo_pack,
                           const std::int8_t* b_pack_g,
                           const std::int64_t* off_g, const float* sc_g,
                           const float* bi_g, std::uint8_t* out_base,
                           int out_ch_total, float qmax);
#endif  // defined(__aarch64__)

#if defined(__x86_64__)
bool X86Avx2Compiled();
bool X86Avx512Compiled();

void X86Avx2PackRowU8ToT(const std::uint8_t* src_row, int width, int channels,
                         int channel_offset, int k4_c, int pad_left,
                         int pad_right, int width_stride,
                         std::uint32_t pad_word, std::uint32_t* dst_t);

void X86Avx2PackRowU16ToHiLoT(const std::uint16_t* src_row, int width,
                              int channels, int channel_offset, int k4_c,
                              int pad_left, int pad_right, int width_stride,
                              std::uint32_t pad_hi_word,
                              std::uint32_t pad_lo_word,
                              std::uint32_t* dst_hi_t,
                              std::uint32_t* dst_lo_t);

void X86Avx2Pack1x1ChunkU8(const std::uint8_t* x, int m_start, int m_count,
                           int channels, int channel_offset,
                           int channels_per_group, std::uint8_t* a_pack);

void X86Avx2DeinterleaveU16Row(const std::uint16_t* src, std::uint8_t* dst_lo,
                               std::uint8_t* dst_hi, int count);

void X86Avx2Conv3x3StripU8(int quant_mode, int strip_rows, int pre_ow,
                           int oc_g, int k4_c, int width_stride,
                           const std::uint8_t* const* row_ptrs,
                           const std::int8_t* b_pack_g,
                           const std::int32_t* off_g, const float* sc_g,
                           const float* bi_g, std::uint8_t* out_strip_g,
                           int out_ch_total, float qmax);

void X86Avx2GemmPackedU8(int quant_mode, int row_count, int oc_g, int k4,
                         const std::uint8_t* a_pack,
                         const std::int8_t* b_pack_g,
                         const std::int32_t* off_g, const float* sc_g,
                         const float* bi_g, std::uint8_t* out_base,
                         int out_ch_total, float qmax);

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
                          int out_ch_total, float qmax);

void X86Avx2GemmPackedU16(int quant_mode, int row_count, int oc_g, int k4,
                          const std::uint8_t* a_hi_pack,
                          const std::uint8_t* a_lo_pack,
                          const std::int8_t* b_pack_g,
                          const std::int64_t* off_g, const float* sc_g,
                          const float* bi_g, std::uint8_t* out_base,
                          int out_ch_total, float qmax);

void X86Avx2DepthwiseRowU8(const std::uint8_t* x_n, std::uint8_t* out_row,
                           const ConvGeometry& geometry, int oh,
                           const std::int8_t* weights,
                           const std::int32_t* offset, const float* scale,
                           const float* bias, std::uint8_t pad_value);

void X86Avx2MaxPoolRowU8(const std::uint8_t* x_n, std::uint8_t* y_row,
                         int in_w, int channels, int oh, int out_w,
                         int pool_h, int pool_w);

void X86Avx2FmaBinop(int wire_op, float* dst, const float* src_a,
                     const float* src_b, bool b_scalar, float scalar_b,
                     int count);

void X86Avx2FmaQuantizeU8(std::uint8_t* dst, const float* src, int count);
void X86Avx2FmaQuantizeU16(std::uint16_t* dst, const float* src, int count);
void X86Avx2PackU8ToU16(std::uint16_t* dst, const std::uint8_t* src,
                        std::size_t count, int mode);
void X86Avx2CopyConvertU8ToF32(float* dst, const std::uint8_t* src,
                               std::size_t count);
void X86Avx2CopyConvertU16ToF32(float* dst, const std::uint16_t* src,
                                std::size_t count);
void X86Avx2FillScalarU16(std::uint16_t* dst, std::uint16_t value,
                          std::size_t count);
void X86Avx2FillScalarU32(std::uint32_t* dst, std::uint32_t value,
                          std::size_t count);

void X86Avx512Conv3x3StripU8(int quant_mode, int strip_rows, int pre_ow,
                             int oc_g, int k4_c, int width_stride,
                             const std::uint8_t* const* row_ptrs,
                             const std::int8_t* b_pack_g,
                             const std::int32_t* off_g, const float* sc_g,
                             const float* bi_g, std::uint8_t* out_strip_g,
                             int out_ch_total, float qmax);

void X86Avx512GemmPackedU8(int quant_mode, int row_count, int oc_g, int k4,
                           const std::uint8_t* a_pack,
                           const std::int8_t* b_pack_g,
                           const std::int32_t* off_g, const float* sc_g,
                           const float* bi_g, std::uint8_t* out_base,
                           int out_ch_total, float qmax);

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
                            int out_ch_total, float qmax);

void X86Avx512GemmPackedU16(int quant_mode, int row_count, int oc_g, int k4,
                            const std::uint8_t* a_hi_pack,
                            const std::uint8_t* a_lo_pack,
                            const std::int8_t* b_pack_g,
                            const std::int64_t* off_g, const float* sc_g,
                            const float* bi_g, std::uint8_t* out_base,
                            int out_ch_total, float qmax);
#endif  // defined(__x86_64__)

}  // namespace axjoint::detail
