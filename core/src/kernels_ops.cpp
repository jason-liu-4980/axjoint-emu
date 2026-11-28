// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 kojimako.

// Portable scalar implementations of SubIP opcodes: YUV_CCM, FMA (stats,
// IDRC LUT, and crossbar wiring), PACK, UNPACK, AREA_RESIZE, and AFFINE.
//
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <utility>
#include <vector>

#include "axir_engine.hpp"
#include "kernels_common.hpp"
#include "kernels_simd.hpp"
#include "worker_pool.hpp"

namespace axjoint::detail {
namespace {

// YUV 4:2:x chroma sample layout selector stored in `OP_YUV_CCM::i[4]`.
constexpr int kChromaUvOrder = 0;

constexpr int kFmaOutModeU8 = 1;
constexpr int kFmaOutModeI8 = 2;
constexpr int kFmaOutModeU16 = 3;
constexpr int kFmaOutModeI16 = 4;
constexpr int kFmaOutModeCopyF32 = 5;

inline float FlushSubnormalF32(float value) {
    std::uint32_t bits = 0u;
    std::memcpy(&bits, &value, sizeof(bits));
    if ((bits & 0x7F800000u) == 0u && (bits & 0x007FFFFFu) != 0u) {
        bits &= 0x80000000u;
        std::memcpy(&value, &bits, sizeof(bits));
    }
    return value;
}

inline double QuantFmaQ16(float value) {
    const double d = static_cast<double>(value);
    if (std::isnan(d) || std::isinf(d)) {
        return std::signbit(d) ? -65536.0 : 65535.0;
    }
    return std::clamp(RoundEvenF64(d), -65536.0, 65535.0);
}

// Crossbar-right operand codes.  0..3 are channel inputs, 4 is the stats
// output, 6/7/11/12 are add/sub/mul/div, 13 is the IDRC LUT stage and 14 is a
// constant table.
constexpr int kWireStats = 4;
constexpr int kWireAdd = 6;
constexpr int kWireSub = 7;
constexpr int kWireMul = 11;
constexpr int kWireDiv = 12;
constexpr int kWireIdrc = 13;
constexpr int kWireConstant = 14;
constexpr int kWireCount = 16;

struct WireSource {
    int right = -1;
    int const_index = 0;
    int const_len = 0;
};

}  // namespace

void ExecYuvCcmOp(const ModelPlan& plan, ExecContext& context,
                  const axir::OpDesc& op, std::uint8_t* out, int num_threads) {
    const std::uint8_t* y_in =
        EvalAsmRoot(plan, context, op.i[0], context.asm_scratch[0]);
    const std::uint8_t* uv_in =
        EvalAsmRoot(plan, context, op.i[1], context.asm_scratch[1]);
    const int height = op.i[2];
    const int width = op.i[3];
    const int chroma_format = op.i[4];
    const int shift = (op.i[21] > 0) ? op.i[21] : 12;
    const int qmax = (op.i[22] > 0) ? op.i[22] : 255;
    const bool is_u16 = (op.out_dtype == axir::kDtypeU16);
    const std::int64_t half_round = static_cast<std::int64_t>(1) << (shift - 1);

    std::int32_t matrix[4][3];
    for (int row = 0; row < 4; ++row) {
        for (int col = 0; col < 3; ++col) {
            matrix[row][col] = op.i[5 + row * 3 + col];
        }
    }
    std::int32_t offset[4];
    std::int64_t offset64[4];
    for (int row = 0; row < 4; ++row) {
        offset[row] = op.i[17 + row] + static_cast<std::int32_t>(half_round);
        offset64[row] = static_cast<std::int64_t>(op.i[17 + row]) + half_round;
    }

    const int requested_threads = (height * width < 65536) ? 1 : num_threads;
    const bool use_fast_q12_u8 = (!is_u16 && shift == 12 && qmax == 255);
    GlobalPool().ParallelFor(height, requested_threads,
                             [&](int begin, int end, int /*worker*/) {
        for (int row = begin; row < end; ++row) {
            if (use_fast_q12_u8) {
                const std::uint8_t* y_row =
                    y_in + static_cast<std::size_t>(row) * width;
                const std::uint8_t* uv_row =
                    uv_in + static_cast<std::size_t>(row >> 1) * width;
                std::uint8_t* dst =
                    out + static_cast<std::size_t>(row) * width * 4u;
                if (SimdYuvCcmRow(y_row, uv_row, dst, width, chroma_format, matrix,
                                  offset)) {
                    continue;
                }
                for (int col = 0; col < width; ++col) {
                    const std::int32_t luma = y_row[col];
                    const std::int32_t first = uv_row[col & ~1];
                    const std::int32_t second = uv_row[(col & ~1) + 1];
                    const std::int32_t u_sample =
                        (chroma_format == kChromaUvOrder) ? first : second;
                    const std::int32_t v_sample =
                        (chroma_format == kChromaUvOrder) ? second : first;
                    for (int channel = 0; channel < 4; ++channel) {
                        const std::int32_t accumulated =
                            matrix[channel][0] * luma +
                            matrix[channel][1] * u_sample +
                            matrix[channel][2] * v_sample + offset[channel];
                        const std::int32_t value = accumulated >> 12;
                        dst[col * 4 + channel] = static_cast<std::uint8_t>(
                            std::clamp(value, 0, 255));
                    }
                }
            } else if (is_u16) {
                const std::uint16_t* y_row =
                    reinterpret_cast<const std::uint16_t*>(y_in) +
                    static_cast<std::size_t>(row) * width;
                const std::uint16_t* uv_row =
                    reinterpret_cast<const std::uint16_t*>(uv_in) +
                    static_cast<std::size_t>(row >> 1) * width;
                std::uint16_t* dst =
                    reinterpret_cast<std::uint16_t*>(out) +
                    static_cast<std::size_t>(row) * width * 4u;
                for (int col = 0; col < width; ++col) {
                    const std::int64_t luma = y_row[col];
                    const std::int64_t first = uv_row[col & ~1];
                    const std::int64_t second = uv_row[(col & ~1) + 1];
                    const std::int64_t u_sample =
                        (chroma_format == kChromaUvOrder) ? first : second;
                    const std::int64_t v_sample =
                        (chroma_format == kChromaUvOrder) ? second : first;
                    for (int channel = 0; channel < 4; ++channel) {
                        const std::int64_t accumulated =
                            static_cast<std::int64_t>(matrix[channel][0]) * luma +
                            static_cast<std::int64_t>(matrix[channel][1]) * u_sample +
                            static_cast<std::int64_t>(matrix[channel][2]) * v_sample +
                            offset64[channel];
                        const std::int64_t value = accumulated >> shift;
                        dst[col * 4 + channel] = static_cast<std::uint16_t>(
                            std::clamp<std::int64_t>(value, 0, qmax));
                    }
                }
            } else {
                const std::uint8_t* y_row =
                    y_in + static_cast<std::size_t>(row) * width;
                const std::uint8_t* uv_row =
                    uv_in + static_cast<std::size_t>(row >> 1) * width;
                std::uint8_t* dst =
                    out + static_cast<std::size_t>(row) * width * 4u;
                for (int col = 0; col < width; ++col) {
                    const std::int64_t luma = y_row[col];
                    const std::int64_t first = uv_row[col & ~1];
                    const std::int64_t second = uv_row[(col & ~1) + 1];
                    const std::int64_t u_sample =
                        (chroma_format == kChromaUvOrder) ? first : second;
                    const std::int64_t v_sample =
                        (chroma_format == kChromaUvOrder) ? second : first;
                    for (int channel = 0; channel < 4; ++channel) {
                        const std::int64_t accumulated =
                            static_cast<std::int64_t>(matrix[channel][0]) * luma +
                            static_cast<std::int64_t>(matrix[channel][1]) * u_sample +
                            static_cast<std::int64_t>(matrix[channel][2]) * v_sample +
                            offset64[channel];
                        const std::int64_t value = accumulated >> shift;
                        dst[col * 4 + channel] = static_cast<std::uint8_t>(
                            std::clamp<std::int64_t>(value, 0, qmax));
                    }
                }
            }
        }
    });
}

void ExecFmaOp(const ModelPlan& plan, ExecContext& context,
               const axir::OpDesc& op, std::uint8_t* out, int num_threads) {
    const float* channel_ptr[4] = {nullptr, nullptr, nullptr, nullptr};
    int channel_len[4] = {0, 0, 0, 0};
    const std::uint64_t fma_flags = static_cast<std::uint64_t>(op.l[0]);
    const bool ftz = ((fma_flags >> 8u) & 1u) != 0u;

    for (int channel = 0; channel < 4; ++channel) {
        const int asm_index = op.i[channel];
        if (asm_index < 0) {
            continue;
        }
        const float* source = reinterpret_cast<const float*>(
            EvalAsmRoot(plan, context, asm_index, context.asm_scratch[channel]));
        const int count = op.i[4 + channel];
        const int offset_index = op.i[8 + channel];
        const int offset_len = op.i[12 + channel];
        const int decode_mode = static_cast<int>((fma_flags >> (2u * channel)) & 3u);
        if (offset_len > 0 || decode_mode != 0 || ftz) {
            float* adjusted = reinterpret_cast<float*>(
                context.fma_scratch[channel].ensure(static_cast<std::size_t>(count) *
                                                    sizeof(float)));
            const float* offsets =
                (offset_len > 0) ? (plan.float_aux.data() + offset_index) : nullptr;
            for (int index = 0; index < count; ++index) {
                float value = source[index];
                if (decode_mode == 1 && value >= 128.0f) {
                    value -= 256.0f;
                } else if (decode_mode == 2 && value >= 32768.0f) {
                    value -= 65536.0f;
                } else if (decode_mode == 3) {
                    const int byte_val = static_cast<int>(value);
                    value = static_cast<float>(
                        ((index & 1) == 0) ? (byte_val & 0xF) : ((byte_val >> 4) & 0xF));
                }
                if (ftz) {
                    value = FlushSubnormalF32(value);
                }
                if (offsets != nullptr) {
                    value -= offsets[(index & 7) % offset_len];
                }
                adjusted[index] = value;
            }
            source = adjusted;
        }
        channel_ptr[channel] = source;
        channel_len[channel] = count;
    }

    // Stats unit reads channel 3 and broadcasts one value per pixel group.
    const float* stats_ptr = nullptr;
    int stats_len = 0;
    if (op.i[16] != 0) {
        const int group_len = op.i[17];
        const int times = op.i[18];
        const bool take_abs = (op.i[19] != 0);
        const int method = op.i[20];
        const int pixel_repeat = op.i[21];
        float scale = 0.0f;
        std::memcpy(&scale, &op.i[22], sizeof(scale));
        const float* source = channel_ptr[3];
        stats_len = times * pixel_repeat;
        float* stats_out = reinterpret_cast<float*>(
            context.fma_scratch[4].ensure(static_cast<std::size_t>(stats_len) *
                                          sizeof(float)));
        const int requested_threads = (times * group_len < 65536) ? 1 : num_threads;
        GlobalPool().ParallelFor(times, requested_threads,
                                 [&](int begin, int end, int /*worker*/) {
            for (int row = begin; row < end; ++row) {
                const float* values =
                    source + static_cast<std::size_t>(row) * group_len;
                float result = 0.0f;
                if (method == 0) {
                    double sum = 0.0;
                    for (int index = 0; index < group_len; ++index) {
                        sum += take_abs ? std::fabs(static_cast<double>(values[index]))
                                        : static_cast<double>(values[index]);
                    }
                    result = static_cast<float>(sum);
                } else if (method == 1) {
                    float maximum = take_abs ? std::fabs(values[0]) : values[0];
                    for (int index = 1; index < group_len; ++index) {
                        const float value =
                            take_abs ? std::fabs(values[index]) : values[index];
                        if (value > maximum) {
                            maximum = value;
                        }
                    }
                    result = maximum;
                } else if (method == 2) {
                    float maximum = take_abs ? std::fabs(values[0]) : values[0];
                    int best_idx = 0;
                    for (int index = 1; index < group_len; ++index) {
                        const float value =
                            take_abs ? std::fabs(values[index]) : values[index];
                        if (value > maximum) {
                            maximum = value;
                            best_idx = index;
                        }
                    }
                    result = static_cast<float>(best_idx);
                } else if (method == 3) {
                    float minimum = take_abs ? std::fabs(values[0]) : values[0];
                    for (int index = 1; index < group_len; ++index) {
                        const float value =
                            take_abs ? std::fabs(values[index]) : values[index];
                        if (value < minimum) {
                            minimum = value;
                        }
                    }
                    result = minimum;
                } else if (method == 4) {
                    float minimum = take_abs ? std::fabs(values[0]) : values[0];
                    int best_idx = 0;
                    for (int index = 1; index < group_len; ++index) {
                        const float value =
                            take_abs ? std::fabs(values[index]) : values[index];
                        if (value < minimum) {
                            minimum = value;
                            best_idx = index;
                        }
                    }
                    result = static_cast<float>(best_idx);
                }
                if (scale != 1.0f && method != 2 && method != 4) {
                    result = static_cast<float>(static_cast<double>(result) *
                                                static_cast<double>(scale));
                }
                for (int repeat = 0; repeat < pixel_repeat; ++repeat) {
                    stats_out[row * pixel_repeat + repeat] = result;
                }
            }
        });
        stats_ptr = stats_out;
    }

    // Crossbar wiring: left port -> (right operand, const table index/length).
    WireSource wiring[kWireCount];
    const int wire_count = op.i[28];
    const std::int32_t* wiring_aux = plan.int32_aux.data() + op.i[29];
    for (int index = 0; index < wire_count; ++index) {
        const int left = wiring_aux[4 * index + 0];
        if (left < 0 || left >= kWireCount) {
            continue;
        }
        wiring[left] = WireSource{wiring_aux[4 * index + 1],
                                  wiring_aux[4 * index + 2],
                                  wiring_aux[4 * index + 3]};
    }

    const float* memo_ptr[kWireCount] = {};
    int memo_len[kWireCount] = {};
    bool memo_set[kWireCount] = {};
    int scratch_next = 5;
    std::vector<AlignedBuffer> extra_buffers;

    auto allocate_f32 = [&](int count) -> float* {
        if (scratch_next < 8) {
            return reinterpret_cast<float*>(
                context.fma_scratch[scratch_next++].ensure(
                    static_cast<std::size_t>(count) * sizeof(float)));
        }
        extra_buffers.emplace_back();
        return reinterpret_cast<float*>(
            extra_buffers.back().ensure(static_cast<std::size_t>(count) *
                                        sizeof(float)));
    };

    std::function<std::pair<const float*, int>(int)> eval_right =
        [&](int right) -> std::pair<const float*, int> {
        if (right >= 0 && right < kWireCount && right != kWireConstant &&
            memo_set[right]) {
            return {memo_ptr[right], memo_len[right]};
        }
        std::pair<const float*, int> result{nullptr, 0};
        if (right >= 0 && right <= 3) {
            result = {channel_ptr[right], channel_len[right]};
        } else if (right == kWireStats) {
            result = {stats_ptr, stats_len};
        } else if (right == kWireAdd || right == kWireSub || right == kWireMul ||
                   right == kWireDiv) {
            const int left_a = (right == kWireAdd || right == kWireSub)
                                   ? 2
                                   : (right == kWireMul ? 4 : 6);
            const int left_b = left_a + 1;
            const WireSource wire_a = wiring[left_a];
            const WireSource wire_b = wiring[left_b];
            const bool a_constant = (wire_a.right == kWireConstant);
            const bool b_constant = (wire_b.right == kWireConstant);
            const float* ptr_a = nullptr;
            const float* ptr_b = nullptr;
            int count = 0;
            if (a_constant) {
                std::pair<const float*, int> operand = eval_right(wire_b.right);
                ptr_b = operand.first;
                count = operand.second;
            } else if (b_constant) {
                std::pair<const float*, int> operand = eval_right(wire_a.right);
                ptr_a = operand.first;
                count = operand.second;
            } else {
                std::pair<const float*, int> operand_a = eval_right(wire_a.right);
                std::pair<const float*, int> operand_b = eval_right(wire_b.right);
                ptr_a = operand_a.first;
                ptr_b = operand_b.first;
                count = std::min(operand_a.second, operand_b.second);
            }
            float* dst = allocate_f32(count);
            const float* const_a =
                a_constant ? (plan.float_aux.data() + wire_a.const_index) : nullptr;
            const float* const_b =
                b_constant ? (plan.float_aux.data() + wire_b.const_index) : nullptr;
            const int const_a_len = wire_a.const_len;
            const int const_b_len = wire_b.const_len;
            const int requested_threads = (count < 65536) ? 1 : num_threads;
            const int block_count = (count + 1023) / 1024;
            GlobalPool().ParallelFor(
                block_count, requested_threads,
                [&](int begin, int end, int /*worker*/) {
                    const int first = begin * 1024;
                    const int last = std::min(count, end * 1024);
                    const int block_len = last - first;
                    if (!ftz && !a_constant && !b_constant &&
                        SimdFmaBinop(right, dst + first, ptr_a + first,
                                     ptr_b + first, false, 0.0f, block_len)) {
                        return;
                    }
                    if (!ftz && !a_constant && b_constant && const_b_len == 1 &&
                        SimdFmaBinop(right, dst + first, ptr_a + first, nullptr,
                                     true, const_b[0], block_len)) {
                        return;
                    }
                    for (int index = first; index < last; ++index) {
                        float value_a =
                            a_constant ? const_a[index % const_a_len]
                                       : ptr_a[index];
                        float value_b =
                            b_constant ? const_b[index % const_b_len]
                                       : ptr_b[index];
                        if (ftz) {
                            value_a = FlushSubnormalF32(value_a);
                            value_b = FlushSubnormalF32(value_b);
                        }
                        float out_val = 0.0f;
                        if (right == kWireAdd) {
                            out_val = value_a + value_b;
                        } else if (right == kWireSub) {
                            out_val = value_a - value_b;
                        } else if (right == kWireMul) {
                            out_val = value_a * value_b;
                        } else {
                            out_val = value_a / value_b;
                        }
                        dst[index] = ftz ? FlushSubnormalF32(out_val) : out_val;
                    }
                });
            result = {dst, count};
        } else if (right == kWireIdrc) {
            std::pair<const float*, int> operand = eval_right(wiring[8].right);
            const float* source = operand.first;
            const int count = operand.second;
            float* dst = allocate_f32(count);
            const int exponent_offset = op.i[24];
            const bool input_signed = (op.i[25] != 0);
            const float* lut =
                reinterpret_cast<const float*>(plan.BlobPtr(op.i[26]));
            const double scale = std::ldexp(1.0, exponent_offset);
            const int requested_threads = (count < 32768) ? 1 : num_threads;
            const int block_count = (count + 1023) / 1024;
            GlobalPool().ParallelFor(
                block_count, requested_threads,
                [&](int begin, int end, int /*worker*/) {
                    const int first = begin * 1024;
                    const int last = std::min(count, end * 1024);
                    if (input_signed) {
                        for (int index = first; index < last; ++index) {
                            double rounded = RoundEvenF64(
                                static_cast<double>(source[index]) * scale);
                            if (std::isnan(rounded)) {
                                rounded = 0.0;
                            } else if (rounded < -32768.0) {
                                rounded = -32768.0;
                            } else if (rounded > 32767.0) {
                                rounded = 32767.0;
                            }
                            const std::int32_t quantised =
                                static_cast<std::int32_t>(rounded);
                            const std::uint32_t lut_index =
                                static_cast<std::uint32_t>(quantised & 0xFFFF) ^
                                0x8000u;
                            dst[index] = lut[lut_index];
                        }
                    } else {
                        for (int index = first; index < last; ++index) {
                            double rounded = RoundEvenF64(
                                static_cast<double>(source[index]) * scale);
                            if (std::isnan(rounded) || rounded < 0.0) {
                                rounded = 0.0;
                            } else if (rounded > 65535.0) {
                                rounded = 65535.0;
                            }
                            dst[index] = lut[static_cast<std::uint32_t>(
                                static_cast<std::int32_t>(rounded))];
                        }
                    }
                });
            result = {dst, count};
        } else {
            std::abort();
        }
        if (right >= 0 && right < kWireCount && right != kWireConstant) {
            memo_ptr[right] = result.first;
            memo_len[right] = result.second;
            memo_set[right] = true;
        }
        return result;
    };

    const std::pair<const float*, int> root = eval_right(wiring[0].right);
    const float* source = root.first;
    const int source_len = root.second;
    const int target_len = static_cast<int>(op.out_elems);
    const int copy_count = std::min(source_len, target_len);
    const int out_mode = op.i[27];

    if (out_mode == kFmaOutModeCopyF32) {
        float* dst = reinterpret_cast<float*>(out);
        if (dst != source) {
            std::memcpy(dst, source,
                        static_cast<std::size_t>(copy_count) * sizeof(float));
        }
        if (target_len > copy_count) {
            std::memset(dst + copy_count, 0,
                        static_cast<std::size_t>(target_len - copy_count) *
                            sizeof(float));
        }
    } else if (out_mode == kFmaOutModeU8) {
        const int requested_threads = (copy_count < 65536) ? 1 : num_threads;
        const int block_count = (copy_count + 4095) / 4096;
        GlobalPool().ParallelFor(
            block_count, requested_threads, [&](int begin, int end, int /*worker*/) {
                const int first = begin * 4096;
                const int last = std::min(copy_count, end * 4096);
                if (SimdFmaQuantizeU8(out + first, source + first,
                                      last - first)) {
                    return;
                }
                for (int index = first; index < last; ++index) {
                    float rounded = RoundEvenF32(source[index]);
                    if (std::isnan(rounded) || rounded < 0.0f) {
                        rounded = 0.0f;
                    } else if (rounded > 255.0f) {
                        rounded = 255.0f;
                    }
                    out[index] = static_cast<std::uint8_t>(rounded);
                }
            });
        if (target_len > copy_count) {
            std::memset(out + copy_count, 0,
                        static_cast<std::size_t>(target_len - copy_count));
        }
    } else if (out_mode == kFmaOutModeI8) {
        for (int index = 0; index < copy_count; ++index) {
            const double q = std::clamp(QuantFmaQ16(source[index]), -128.0, 127.0);
            out[index] = static_cast<std::uint8_t>(static_cast<std::int8_t>(q));
        }
        if (target_len > copy_count) {
            std::memset(out + copy_count, 0,
                        static_cast<std::size_t>(target_len - copy_count));
        }
    } else if (out_mode == kFmaOutModeU16) {
        std::uint16_t* dst = reinterpret_cast<std::uint16_t*>(out);
        if (!SimdFmaQuantizeU16(dst, source, copy_count)) {
            for (int index = 0; index < copy_count; ++index) {
                float rounded = RoundEvenF32(source[index]);
                if (std::isnan(rounded) || rounded < 0.0f) {
                    rounded = 0.0f;
                } else if (rounded > 65535.0f) {
                    rounded = 65535.0f;
                }
                dst[index] = static_cast<std::uint16_t>(rounded);
            }
        }
        if (target_len > copy_count) {
            std::memset(dst + copy_count, 0,
                        static_cast<std::size_t>(target_len - copy_count) *
                            sizeof(std::uint16_t));
        }
    } else if (out_mode == kFmaOutModeI16) {
        std::int16_t* dst = reinterpret_cast<std::int16_t*>(out);
        for (int index = 0; index < copy_count; ++index) {
            const double q = std::clamp(QuantFmaQ16(source[index]), -32768.0, 32767.0);
            dst[index] = static_cast<std::int16_t>(q);
        }
        if (target_len > copy_count) {
            std::memset(dst + copy_count, 0,
                        static_cast<std::size_t>(target_len - copy_count) *
                            sizeof(std::int16_t));
        }
    }
}

void ExecPackOp(const ModelPlan& plan, ExecContext& context,
                const axir::OpDesc& op, std::uint8_t* out) {
    const std::uint8_t* source =
        EvalAsmRoot(plan, context, op.i[0], context.asm_scratch[0]);
    std::uint16_t* dst = reinterpret_cast<std::uint16_t*>(out);
    const std::size_t count = static_cast<std::size_t>(op.out_elems);
    const int mode = op.i[1];
    if (SimdPackU8ToU16(dst, source, count, mode)) {
        return;
    }
    if (mode == 0) {
        for (std::size_t index = 0; index < count; ++index) {
            dst[index] = static_cast<std::uint16_t>(
                static_cast<std::uint16_t>(source[index]) << 8);
        }
    } else {
        for (std::size_t index = 0; index < count; ++index) {
            dst[index] = static_cast<std::uint16_t>(source[index]);
        }
    }
}

void ExecUnpackOp(const ModelPlan& plan, ExecContext& context,
                  const axir::OpDesc& op, std::uint8_t* out) {
    const std::uint16_t* source = reinterpret_cast<const std::uint16_t*>(
        EvalAsmRoot(plan, context, op.i[0], context.asm_scratch[0]));
    const std::size_t count = static_cast<std::size_t>(op.out_elems);
    const int mode = op.i[1];
    if (SimdUnpackU16ToU8(out, source, count, mode)) {
        return;
    }
    if (mode == 0) {
        for (std::size_t index = 0; index < count; ++index) {
            out[index] = static_cast<std::uint8_t>(source[index] >> 8);
        }
    } else {
        for (std::size_t index = 0; index < count; ++index) {
            out[index] = static_cast<std::uint8_t>(source[index] & 0xFFu);
        }
    }
}

void ExecAreaResizeOp(const ModelPlan& plan, ExecContext& context,
                      const axir::OpDesc& op, std::uint8_t* out) {
    const std::uint16_t* source = reinterpret_cast<const std::uint16_t*>(
        EvalAsmRoot(plan, context, op.i[0], context.asm_scratch[0]));
    std::uint16_t* dst = reinterpret_cast<std::uint16_t*>(out);
    const int in_h = op.i[1];
    const int in_w = op.i[2];
    const int out_h = op.i[3];
    const int out_w = op.i[4];
    const int channels = op.i[5];
    const int kw = op.i[6];
    const int kh = op.i[7];
    const bool input_signed = (op.i[8] != 0);
    const bool output_signed = (op.i[9] != 0);
    const int shift = __builtin_ctz(static_cast<unsigned>(kw)) +
                      __builtin_ctz(static_cast<unsigned>(kh));
    const std::int64_t bias = (static_cast<std::int64_t>(1) << shift) >> 1;

    for (int oh = 0; oh < out_h; ++oh) {
        for (int ow = 0; ow < out_w; ++ow) {
            std::uint16_t* pixel =
                dst + (static_cast<std::size_t>(oh) * out_w + ow) * channels;
            for (int channel = 0; channel < channels; ++channel) {
                std::int64_t sum = 0;
                for (int dy = 0; dy < kh; ++dy) {
                    const int ih = oh * kh + dy;
                    if (ih >= in_h) {
                        continue;
                    }
                    for (int dx = 0; dx < kw; ++dx) {
                        const int iw = ow * kw + dx;
                        if (iw >= in_w) {
                            continue;
                        }
                        std::uint16_t value =
                            source[(static_cast<std::size_t>(ih) * in_w + iw) *
                                       channels +
                                   channel];
                        if (input_signed) {
                            value = static_cast<std::uint16_t>(value ^ 0x8000u);
                        }
                        sum += value;
                    }
                }
                std::int64_t value = (sum + bias) >> shift;
                if (output_signed) {
                    value ^= 0x8000;
                }
                pixel[channel] =
                    static_cast<std::uint16_t>(value & 0xFFFF);
            }
        }
    }
}

void ExecAffineOp(const ModelPlan& plan, ExecContext& context,
                  const axir::OpDesc& op, std::uint8_t* out) {
    const std::uint16_t* source = reinterpret_cast<const std::uint16_t*>(
        EvalAsmRoot(plan, context, op.i[0], context.asm_scratch[0]));
    std::uint16_t* dst = reinterpret_cast<std::uint16_t*>(out);
    const std::size_t count = static_cast<std::size_t>(op.out_elems);
    const bool input_signed = (op.i[1] != 0);
    std::int64_t slope[4];
    std::int64_t threshold[4];
    std::int64_t intercept[4];
    for (int lane = 0; lane < 4; ++lane) {
        slope[lane] = op.i[2 + lane];
        threshold[lane] = op.i[6 + lane];
        intercept[lane] = op.l[lane];
    }
    for (std::size_t index = 0; index < count; ++index) {
        std::int64_t value = source[index];
        if (input_signed && (value & 0x8000) != 0) {
            value = 0;
        }
        const int lane = static_cast<int>(index & 3u);
        const std::int64_t accumulated = value * slope[lane] + intercept[lane];
        if (accumulated < 0) {
            dst[index] = 0;
        } else {
            const std::int64_t rounded = (accumulated + 128) >> 8;
            dst[index] =
                static_cast<std::uint16_t>(std::min(rounded, threshold[lane]));
        }
    }
}

void ExecBilinearResizeOp(const ModelPlan& plan, ExecContext& context,
                          const axir::OpDesc& op, std::uint8_t* out,
                          int num_threads) {
    const std::uint16_t* source = reinterpret_cast<const std::uint16_t*>(
        EvalAsmRoot(plan, context, op.i[0], context.asm_scratch[0]));
    std::uint16_t* dst = reinterpret_cast<std::uint16_t*>(out);
    const int in_h = op.i[1];
    const int in_w = op.i[2];
    const int out_h = op.i[3];
    const int out_w = op.i[4];
    const int channels = op.i[5];
    const bool input_signed = (op.i[6] != 0);
    const bool output_signed = (op.i[7] != 0);
    const std::uint64_t start_h = static_cast<std::uint64_t>(op.l[0]);
    const std::uint64_t step_h = static_cast<std::uint64_t>(op.l[1]);
    const std::uint64_t start_w = static_cast<std::uint64_t>(op.l[2]);
    const std::uint64_t step_w = static_cast<std::uint64_t>(op.l[3]);

    std::vector<int> x0_tab(static_cast<std::size_t>(out_w));
    std::vector<int> x1_tab(static_cast<std::size_t>(out_w));
    std::vector<std::uint64_t> wx0_tab(static_cast<std::size_t>(out_w));
    std::vector<std::uint64_t> wx1_tab(static_cast<std::size_t>(out_w));
    for (int ow = 0; ow < out_w; ++ow) {
        const std::uint64_t px =
            start_w + static_cast<std::uint64_t>(ow) * step_w;
        const std::uint64_t ix = px >> 32u;
        const int x0 = (ix >= static_cast<std::uint64_t>(in_w - 1))
                           ? (in_w - 1)
                           : static_cast<int>(ix);
        const int x1 = (x0 + 1 < in_w) ? (x0 + 1) : (in_w - 1);
        const std::uint64_t wx1 = ((px & 0xFFFFFFFFull) + 0x8000ull) >> 16u;
        x0_tab[static_cast<std::size_t>(ow)] = x0;
        x1_tab[static_cast<std::size_t>(ow)] = x1;
        wx0_tab[static_cast<std::size_t>(ow)] = 0x10000ull - wx1;
        wx1_tab[static_cast<std::size_t>(ow)] = wx1;
    }

    const std::size_t in_row_stride =
        static_cast<std::size_t>(in_w) * static_cast<std::size_t>(channels);
    const std::size_t out_row_stride =
        static_cast<std::size_t>(out_w) * static_cast<std::size_t>(channels);
    const std::uint16_t in_xor = input_signed ? 0x8000u : 0u;
    const std::uint16_t out_xor = output_signed ? 0x8000u : 0u;

    auto run_rows = [&](int row_begin, int row_end, int) {
        for (int oh = row_begin; oh < row_end; ++oh) {
            const std::uint64_t py =
                start_h + static_cast<std::uint64_t>(oh) * step_h;
            const std::uint64_t iy = py >> 32u;
            const int y0 = (iy >= static_cast<std::uint64_t>(in_h - 1))
                               ? (in_h - 1)
                               : static_cast<int>(iy);
            const int y1 = (y0 + 1 < in_h) ? (y0 + 1) : (in_h - 1);
            const std::uint64_t wy1 = ((py & 0xFFFFFFFFull) + 0x8000ull) >> 16u;
            const std::uint64_t wy0 = 0x10000ull - wy1;

            const std::uint16_t* row0 =
                source + static_cast<std::size_t>(y0) * in_row_stride;
            const std::uint16_t* row1 =
                source + static_cast<std::size_t>(y1) * in_row_stride;
            std::uint16_t* dst_row =
                dst + static_cast<std::size_t>(oh) * out_row_stride;

            for (int ow = 0; ow < out_w; ++ow) {
                const std::size_t off0 =
                    static_cast<std::size_t>(
                        x0_tab[static_cast<std::size_t>(ow)]) *
                    static_cast<std::size_t>(channels);
                const std::size_t off1 =
                    static_cast<std::size_t>(
                        x1_tab[static_cast<std::size_t>(ow)]) *
                    static_cast<std::size_t>(channels);
                const std::uint64_t wx0 = wx0_tab[static_cast<std::size_t>(ow)];
                const std::uint64_t wx1 = wx1_tab[static_cast<std::size_t>(ow)];
                std::uint16_t* out_px =
                    dst_row + static_cast<std::size_t>(ow) *
                                  static_cast<std::size_t>(channels);
                for (int c = 0; c < channels; ++c) {
                    const std::uint64_t p00 =
                        static_cast<std::uint64_t>(row0[off0 + c] ^ in_xor);
                    const std::uint64_t p01 =
                        static_cast<std::uint64_t>(row0[off1 + c] ^ in_xor);
                    const std::uint64_t p10 =
                        static_cast<std::uint64_t>(row1[off0 + c] ^ in_xor);
                    const std::uint64_t p11 =
                        static_cast<std::uint64_t>(row1[off1 + c] ^ in_xor);
                    const std::uint64_t v0 = wy0 * p00 + wy1 * p10;
                    const std::uint64_t v1 = wy0 * p01 + wy1 * p11;
                    const std::uint64_t h = wx0 * v0 + wx1 * v1;
                    const std::uint16_t val = static_cast<std::uint16_t>(
                        ((h + 0x80000000ull) >> 32u) & 0xFFFFull);
                    out_px[c] = static_cast<std::uint16_t>(val ^ out_xor);
                }
            }
        }
    };

    const std::size_t total_work =
        static_cast<std::size_t>(out_h) * out_row_stride;
    if (num_threads > 1 && out_h >= 4 && total_work >= 4096u) {
        GlobalPool().ParallelFor(out_h, num_threads, run_rows);
    } else {
        run_rows(0, out_h, 0);
    }
}

}  // namespace axjoint::detail
