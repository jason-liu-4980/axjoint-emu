// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 kojimako.

// N-dimensional tensor assembly helpers (strided copy, fill, affine, and
// block-repeat evaluation for `AsmNode` trees).
#include <cstddef>
#include <cstdint>
#include <cstring>

#include "axir_engine.hpp"
#include "kernels_common.hpp"

namespace axjoint::detail {

bool IsContiguousView(int ndim, const std::int32_t* shape,
                      const std::int64_t* strides) {
    std::int64_t expected = 1;
    for (int dim = ndim - 1; dim >= 0; --dim) {
        if (shape[dim] > 1 && strides[dim] != expected) {
            return false;
        }
        expected *= shape[dim];
    }
    return true;
}

void FillScalarNd(std::uint8_t* dst, std::uint32_t dst_dtype,
                  std::uint32_t bits, int ndim, const std::int32_t* shape,
                  const std::int64_t* strides) {
    if (IsContiguousView(ndim, shape, strides)) {
        std::size_t total = 1u;
        for (int dim = 0; dim < ndim; ++dim) {
            total *= static_cast<std::size_t>(shape[dim]);
        }
        FillScalar1d(dst, dst_dtype, bits, total);
        return;
    }
    const std::int64_t bpe = static_cast<std::int64_t>(DtypeBytes(dst_dtype));
    if (ndim == 1) {
        if (strides[0] == 1) {
            FillScalar1d(dst, dst_dtype, bits,
                         static_cast<std::size_t>(shape[0]));
        } else {
            for (int index = 0; index < shape[0]; ++index) {
                WriteElemFromBits(dst, dst_dtype,
                                  static_cast<std::int64_t>(index) * strides[0], bits);
            }
        }
        return;
    }
    for (int index = 0; index < shape[0]; ++index) {
        FillScalarNd(dst + static_cast<std::int64_t>(index) * strides[0] * bpe,
                     dst_dtype, bits, ndim - 1, shape + 1, strides + 1);
    }
}

void CopyFlatToStrided(std::uint8_t* dst, std::uint32_t dst_dtype,
                       const std::int64_t* dst_strides, const std::uint8_t* src,
                       std::uint32_t src_dtype, int ndim,
                       const std::int32_t* shape, std::int64_t& src_position) {
    const std::int64_t dst_bpe = static_cast<std::int64_t>(DtypeBytes(dst_dtype));
    const std::int64_t src_bpe = static_cast<std::int64_t>(DtypeBytes(src_dtype));
    if (IsContiguousView(ndim, shape, dst_strides)) {
        std::size_t total = 1u;
        for (int dim = 0; dim < ndim; ++dim) {
            total *= static_cast<std::size_t>(shape[dim]);
        }
        CopyConvert1d(dst, dst_dtype, src + src_position * src_bpe, src_dtype, total);
        src_position += static_cast<std::int64_t>(total);
        return;
    }
    if (ndim == 1) {
        if (dst_strides[0] == 1) {
            CopyConvert1d(dst, dst_dtype, src + src_position * src_bpe, src_dtype,
                          static_cast<std::size_t>(shape[0]));
        } else {
            for (int index = 0; index < shape[0]; ++index) {
                CopyConvert1d(dst + static_cast<std::int64_t>(index) * dst_strides[0] * dst_bpe,
                              dst_dtype,
                              src + (src_position + index) * src_bpe, src_dtype, 1u);
            }
        }
        src_position += static_cast<std::int64_t>(shape[0]);
        return;
    }
    // Fast path for the common NHWC channel-slice concat: innermost dim is
    // contiguous and the outer dims follow a regular row stride.
    if (ndim >= 2 && dst_strides[ndim - 1] == 1) {
        const int inner = shape[ndim - 1];
        bool outer_regular = true;
        std::int64_t expected = dst_strides[ndim - 2];
        for (int dim = ndim - 2; dim >= 0; --dim) {
            if (shape[dim] > 1 && dst_strides[dim] != expected) {
                outer_regular = false;
                break;
            }
            expected *= shape[dim];
        }
        if (outer_regular) {
            std::size_t outer = 1u;
            for (int dim = 0; dim < ndim - 1; ++dim) {
                outer *= static_cast<std::size_t>(shape[dim]);
            }
            const std::int64_t row_dst_bytes = dst_strides[ndim - 2] * dst_bpe;
            const std::int64_t row_src_bytes =
                static_cast<std::int64_t>(inner) * src_bpe;
            const std::uint8_t* source = src + src_position * src_bpe;
            for (std::size_t row = 0; row < outer; ++row) {
                std::uint8_t* dst_row =
                    dst + static_cast<std::int64_t>(row) * row_dst_bytes;
                const std::uint8_t* src_row =
                    source + static_cast<std::int64_t>(row) * row_src_bytes;
                if (dst_dtype == src_dtype) {
                    std::memcpy(dst_row, src_row,
                                static_cast<std::size_t>(row_src_bytes));
                } else {
                    CopyConvert1d(dst_row, dst_dtype, src_row, src_dtype,
                                  static_cast<std::size_t>(inner));
                }
            }
            src_position += static_cast<std::int64_t>(outer) * inner;
            return;
        }
    }
    for (int index = 0; index < shape[0]; ++index) {
        CopyFlatToStrided(
            dst + static_cast<std::int64_t>(index) * dst_strides[0] * dst_bpe,
            dst_dtype, dst_strides + 1, src, src_dtype, ndim - 1, shape + 1,
            src_position);
    }
}

void EvalAffineRec(std::uint8_t* dst, std::uint32_t dst_dtype,
                   const std::int64_t* dst_strides, const std::uint8_t* src,
                   std::uint32_t src_dtype, std::int64_t src_offset,
                   const std::int32_t* src_strides, int ndim,
                   const std::int32_t* shape) {
    const std::int64_t dst_bpe = static_cast<std::int64_t>(DtypeBytes(dst_dtype));
    const std::int64_t src_bpe = static_cast<std::int64_t>(DtypeBytes(src_dtype));
    if (ndim == 1) {
        const int count = shape[0];
        const std::int32_t src_step = src_strides[0];
        const std::int64_t dst_step = dst_strides[0];
        if (src_step == 1 && dst_step == 1) {
            CopyConvert1d(dst, dst_dtype, src + src_offset * src_bpe, src_dtype,
                          static_cast<std::size_t>(count));
        } else if (src_step == 0 && dst_step == 1) {
            if (src_dtype == dst_dtype) {
                std::uint32_t bits = 0u;
                if (src_dtype == axir::kDtypeU8) {
                    bits = src[src_offset];
                } else if (src_dtype == axir::kDtypeU16) {
                    bits = reinterpret_cast<const std::uint16_t*>(src)[src_offset];
                } else {
                    bits = reinterpret_cast<const std::uint32_t*>(src)[src_offset];
                }
                FillScalar1d(dst, dst_dtype, bits, static_cast<std::size_t>(count));
            } else {
                const float value = ReadElemF32(src, src_dtype, src_offset);
                std::uint32_t bits = 0u;
                std::memcpy(&bits, &value, sizeof(bits));
                FillScalar1d(dst, dst_dtype, bits, static_cast<std::size_t>(count));
            }
        } else if (dst_dtype == src_dtype) {
            if (dst_dtype == axir::kDtypeU8) {
                for (int index = 0; index < count; ++index) {
                    dst[index * dst_step] =
                        src[src_offset + static_cast<std::int64_t>(index) * src_step];
                }
            } else if (dst_dtype == axir::kDtypeU16) {
                auto* out = reinterpret_cast<std::uint16_t*>(dst);
                auto* in = reinterpret_cast<const std::uint16_t*>(src);
                for (int index = 0; index < count; ++index) {
                    out[index * dst_step] =
                        in[src_offset + static_cast<std::int64_t>(index) * src_step];
                }
            } else {
                auto* out = reinterpret_cast<std::uint32_t*>(dst);
                auto* in = reinterpret_cast<const std::uint32_t*>(src);
                for (int index = 0; index < count; ++index) {
                    out[index * dst_step] =
                        in[src_offset + static_cast<std::int64_t>(index) * src_step];
                }
            }
        } else {
            for (int index = 0; index < count; ++index) {
                CopyConvert1d(
                    dst + static_cast<std::int64_t>(index) * dst_step * dst_bpe,
                    dst_dtype,
                    src + (src_offset + static_cast<std::int64_t>(index) * src_step) *
                              src_bpe,
                    src_dtype, 1u);
            }
        }
        return;
    }
    const int outer = shape[0];
    const std::int64_t dst_step_bytes = dst_strides[0] * dst_bpe;
    const std::int32_t src_step = src_strides[0];
    for (int index = 0; index < outer; ++index) {
        EvalAffineRec(dst + static_cast<std::int64_t>(index) * dst_step_bytes,
                      dst_dtype, dst_strides + 1, src, src_dtype,
                      src_offset + static_cast<std::int64_t>(index) * src_step,
                      src_strides + 1, ndim - 1, shape + 1);
    }
}

void EvalBlockRepeatRec(std::uint8_t* dst, std::uint32_t dst_dtype,
                        const std::int64_t* dst_strides,
                        const std::uint8_t* core,
                        const std::int64_t* core_strides,
                        const std::int32_t* core_shape,
                        const std::int32_t* repeats, int ndim) {
    const std::int64_t bpe = static_cast<std::int64_t>(DtypeBytes(dst_dtype));
    if (ndim == 1) {
        const int core_count = core_shape[0];
        const int repeat = repeats[0];
        const std::int64_t dst_step = dst_strides[0];
        if (repeat == 1 && dst_step == 1) {
            std::memcpy(dst, core,
                        static_cast<std::size_t>(
                            static_cast<std::int64_t>(core_count) * bpe));
        } else if (dst_step == 1) {
            for (int index = 0; index < core_count; ++index) {
                std::uint32_t bits = 0u;
                if (dst_dtype == axir::kDtypeU8) {
                    bits = core[index];
                } else if (dst_dtype == axir::kDtypeU16) {
                    bits = reinterpret_cast<const std::uint16_t*>(core)[index];
                } else {
                    bits = reinterpret_cast<const std::uint32_t*>(core)[index];
                }
                FillScalar1d(dst + static_cast<std::int64_t>(index * repeat) * bpe,
                             dst_dtype, bits, static_cast<std::size_t>(repeat));
            }
        } else {
            for (int index = 0; index < core_count; ++index) {
                for (int repeat_index = 0; repeat_index < repeat; ++repeat_index) {
                    std::memcpy(
                        dst + static_cast<std::int64_t>(index * repeat + repeat_index) *
                                  dst_step * bpe,
                        core + static_cast<std::int64_t>(index) * bpe,
                        static_cast<std::size_t>(bpe));
                }
            }
        }
        return;
    }
    const int core_count = core_shape[0];
    const int repeat = repeats[0];
    const std::int64_t dst_step_bytes = dst_strides[0] * bpe;
    const std::int64_t core_step_bytes = core_strides[0] * bpe;
    for (int index = 0; index < core_count; ++index) {
        for (int repeat_index = 0; repeat_index < repeat; ++repeat_index) {
            EvalBlockRepeatRec(
                dst + static_cast<std::int64_t>(index * repeat + repeat_index) *
                          dst_step_bytes,
                dst_dtype, dst_strides + 1,
                core + static_cast<std::int64_t>(index) * core_step_bytes,
                core_strides + 1, core_shape + 1, repeats + 1, ndim - 1);
        }
    }
}

}  // namespace axjoint::detail
