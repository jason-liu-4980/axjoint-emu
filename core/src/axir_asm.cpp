// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 kojimako.

// Tensor-assembly node evaluator (AXIR `AsmNode` tree).
//
// Returns a direct view without copying when dtypes match; all other node kinds
// write directly into the caller's destination strides.
//
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "axir_engine.hpp"
#include "kernels_common.hpp"

namespace axjoint::detail {

void EvalAsmInto(const ModelPlan& plan, ExecContext& context,
                 std::int32_t node_index, std::uint8_t* dst,
                 const std::int64_t* dst_strides) {
    const axir::AsmNode& node = plan.asm_nodes[static_cast<std::size_t>(node_index)];
    const std::uint32_t dst_dtype = node.dst_dtype;
    const std::int64_t dst_bpe = static_cast<std::int64_t>(DtypeBytes(dst_dtype));
    const int ndim = node.ndim;

    switch (node.kind) {
        case axir::kAsmDirectView: {
            const std::int32_t slot = node.src_slot;
            const std::uint32_t src_dtype =
                plan.ops[static_cast<std::size_t>(slot)].out_dtype;
            const std::uint8_t* src =
                context.slot_pointers[static_cast<std::size_t>(slot)] +
                static_cast<std::int64_t>(node.param0) *
                    static_cast<std::int64_t>(DtypeBytes(src_dtype));
            std::int64_t position = 0;
            CopyFlatToStrided(dst, dst_dtype, dst_strides, src, src_dtype, ndim,
                              node.shape, position);
            break;
        }
        case axir::kAsmFillScalar: {
            FillScalarNd(dst, dst_dtype, node.const_bits, ndim, node.shape,
                         dst_strides);
            break;
        }
        case axir::kAsmFillPeriodic: {
            const std::uint8_t* pattern = plan.BlobPtr(node.blob_id);
            const std::size_t period = static_cast<std::size_t>(node.param0);
            const std::size_t total = static_cast<std::size_t>(node.total_elems);
            if (period == 0u) {
                break;
            }
            if (IsContiguousView(ndim, node.shape, dst_strides)) {
                const std::size_t period_bytes =
                    period * static_cast<std::size_t>(dst_bpe);
                for (std::size_t offset = 0; offset < total; offset += period) {
                    std::memcpy(dst + offset * static_cast<std::size_t>(dst_bpe),
                                pattern, period_bytes);
                }
            } else {
                std::vector<std::uint8_t> temporary(
                    total * static_cast<std::size_t>(dst_bpe));
                const std::size_t period_bytes =
                    period * static_cast<std::size_t>(dst_bpe);
                for (std::size_t offset = 0; offset < total; offset += period) {
                    std::memcpy(temporary.data() +
                                    offset * static_cast<std::size_t>(dst_bpe),
                                pattern, period_bytes);
                }
                std::int64_t position = 0;
                CopyFlatToStrided(dst, dst_dtype, dst_strides, temporary.data(),
                                  dst_dtype, ndim, node.shape, position);
            }
            break;
        }
        case axir::kAsmFillBlob: {
            const std::uint8_t* source = plan.BlobPtr(node.blob_id);
            std::int64_t position = 0;
            CopyFlatToStrided(dst, dst_dtype, dst_strides, source, dst_dtype,
                              ndim, node.shape, position);
            break;
        }
        case axir::kAsmAffineNd: {
            const std::int32_t slot = node.src_slot;
            const std::uint32_t src_dtype =
                plan.ops[static_cast<std::size_t>(slot)].out_dtype;
            const std::uint8_t* src = context.slot_pointers[static_cast<std::size_t>(slot)];
            const std::int32_t* src_strides =
                plan.int32_aux.data() + node.aux_idx;
            EvalAffineRec(dst, dst_dtype, dst_strides, src, src_dtype,
                          node.param0, src_strides, ndim, node.shape);
            break;
        }
        case axir::kAsmPadNd: {
            FillScalarNd(dst, dst_dtype, node.const_bits, ndim, node.shape,
                         dst_strides);
            const std::int32_t* low = plan.int32_aux.data() + node.aux_idx;
            std::int64_t element_offset = 0;
            for (int dim = 0; dim < ndim; ++dim) {
                element_offset +=
                    static_cast<std::int64_t>(low[dim]) * dst_strides[dim];
            }
            EvalAsmInto(plan, context, node.src_slot,
                        dst + element_offset * dst_bpe, dst_strides);
            break;
        }
        case axir::kAsmSplitAxis: {
            const int axis = node.src_slot;
            const int child_count = node.param0;
            const std::int32_t* triples = plan.int32_aux.data() + node.aux_idx;
            const std::int64_t axis_stride_bytes = dst_strides[axis] * dst_bpe;
            for (int child = 0; child < child_count; ++child) {
                const std::int32_t child_node = triples[3 * child + 0];
                const std::int32_t start = triples[3 * child + 1];
                EvalAsmInto(plan, context, child_node,
                            dst + static_cast<std::int64_t>(start) * axis_stride_bytes,
                            dst_strides);
            }
            break;
        }
        case axir::kAsmBlockRepeat: {
            const std::int32_t child_node = node.src_slot;
            const axir::AsmNode& child =
                plan.asm_nodes[static_cast<std::size_t>(child_node)];
            const std::int32_t* repeats = plan.int32_aux.data() + node.aux_idx;
            std::vector<std::uint8_t> core_buffer(
                static_cast<std::size_t>(child.total_elems) *
                static_cast<std::size_t>(dst_bpe));
            std::int64_t core_strides[axir::kMaxDims];
            core_strides[ndim - 1] = 1;
            for (int dim = ndim - 2; dim >= 0; --dim) {
                core_strides[dim] = core_strides[dim + 1] * child.shape[dim + 1];
            }
            EvalAsmInto(plan, context, child_node, core_buffer.data(), core_strides);
            EvalBlockRepeatRec(dst, dst_dtype, dst_strides, core_buffer.data(),
                               core_strides, child.shape, repeats, ndim);
            break;
        }
        case axir::kAsmRuns1d: {
            const int run_count = node.param0;
            const std::int32_t* triples = plan.int32_aux.data() + node.aux_idx;
            const bool contiguous = IsContiguousView(ndim, node.shape, dst_strides);
            std::vector<std::uint8_t> temporary;
            std::uint8_t* out = dst;
            if (!contiguous) {
                temporary.resize(static_cast<std::size_t>(node.total_elems) *
                                 static_cast<std::size_t>(dst_bpe));
                out = temporary.data();
            }
            std::size_t cursor = 0u;
            for (int run = 0; run < run_count; ++run) {
                const std::int32_t slot = triples[3 * run + 0];
                const std::int32_t offset = triples[3 * run + 1];
                const std::int32_t length = triples[3 * run + 2];
                if (slot < 0) {
                    const std::uint32_t bits = static_cast<std::uint32_t>(offset);
                    FillScalar1d(out + cursor * static_cast<std::size_t>(dst_bpe),
                                 dst_dtype, bits,
                                 static_cast<std::size_t>(length));
                } else {
                    const std::uint32_t src_dtype =
                        plan.ops[static_cast<std::size_t>(slot)].out_dtype;
                    const std::uint8_t* src =
                        context.slot_pointers[static_cast<std::size_t>(slot)] +
                        static_cast<std::int64_t>(offset) *
                            static_cast<std::int64_t>(DtypeBytes(src_dtype));
                    CopyConvert1d(out + cursor * static_cast<std::size_t>(dst_bpe),
                                  dst_dtype, src, src_dtype,
                                  static_cast<std::size_t>(length));
                }
                cursor += static_cast<std::size_t>(length);
            }
            if (!contiguous) {
                std::int64_t position = 0;
                CopyFlatToStrided(dst, dst_dtype, dst_strides, temporary.data(),
                                  dst_dtype, ndim, node.shape, position);
            }
            break;
        }
        case axir::kAsmGather: {
            const int constant_count = node.src_slot;
            const int pool_count = node.param0;
            const std::uint8_t* constant_table =
                (node.blob_id >= 0) ? plan.BlobPtr(node.blob_id) : nullptr;
            const std::int32_t* gather_index =
                reinterpret_cast<const std::int32_t*>(plan.BlobPtr(node.blob_id2));
            const std::int32_t* pool_aux = plan.int32_aux.data() + node.aux_idx;
            const std::size_t element_count =
                static_cast<std::size_t>(node.total_elems);
            const bool contiguous = IsContiguousView(ndim, node.shape, dst_strides);
            std::vector<std::uint8_t> temporary;
            std::uint8_t* out = dst;
            if (!contiguous) {
                temporary.resize(element_count * static_cast<std::size_t>(dst_bpe));
                out = temporary.data();
            }

            if (pool_count == 1) {
                // Zero-copy single-source gather: constants (if any) occupy the
                // low `base` index range, the tensor occupies the remainder.
                const std::int32_t slot = pool_aux[0];
                const std::int32_t base = pool_aux[1];
                const std::uint32_t src_dtype =
                    plan.ops[static_cast<std::size_t>(slot)].out_dtype;
                const std::uint8_t* src =
                    context.slot_pointers[static_cast<std::size_t>(slot)];
                if (src_dtype == dst_dtype && constant_count == 0) {
                    if (dst_dtype == axir::kDtypeU8) {
                        for (std::size_t index = 0; index < element_count; ++index) {
                            out[index] = src[gather_index[index]];
                        }
                    } else if (dst_dtype == axir::kDtypeU16) {
                        const std::uint16_t* source =
                            reinterpret_cast<const std::uint16_t*>(src);
                        std::uint16_t* target = reinterpret_cast<std::uint16_t*>(out);
                        for (std::size_t index = 0; index < element_count; ++index) {
                            target[index] = source[gather_index[index]];
                        }
                    } else {
                        const std::uint32_t* source =
                            reinterpret_cast<const std::uint32_t*>(src);
                        std::uint32_t* target = reinterpret_cast<std::uint32_t*>(out);
                        for (std::size_t index = 0; index < element_count; ++index) {
                            target[index] = source[gather_index[index]];
                        }
                    }
                } else if (src_dtype == dst_dtype) {
                    if (dst_dtype == axir::kDtypeU8) {
                        for (std::size_t index = 0; index < element_count; ++index) {
                            const std::int32_t gi = gather_index[index];
                            out[index] = (gi < base) ? constant_table[gi]
                                                    : src[gi - base];
                        }
                    } else if (dst_dtype == axir::kDtypeU16) {
                        const std::uint16_t* constants =
                            reinterpret_cast<const std::uint16_t*>(constant_table);
                        const std::uint16_t* source =
                            reinterpret_cast<const std::uint16_t*>(src);
                        std::uint16_t* target = reinterpret_cast<std::uint16_t*>(out);
                        for (std::size_t index = 0; index < element_count; ++index) {
                            const std::int32_t gi = gather_index[index];
                            target[index] =
                                (gi < base) ? constants[gi] : source[gi - base];
                        }
                    } else {
                        const std::uint32_t* constants =
                            reinterpret_cast<const std::uint32_t*>(constant_table);
                        const std::uint32_t* source =
                            reinterpret_cast<const std::uint32_t*>(src);
                        std::uint32_t* target = reinterpret_cast<std::uint32_t*>(out);
                        for (std::size_t index = 0; index < element_count; ++index) {
                            const std::int32_t gi = gather_index[index];
                            target[index] =
                                (gi < base) ? constants[gi] : source[gi - base];
                        }
                    }
                } else {
                    // Cross-dtype single-source gather: materialise in float,
                    // matching the AXIR f32 destination contract.
                    float* target = reinterpret_cast<float*>(out);
                    const float* constants =
                        reinterpret_cast<const float*>(constant_table);
                    for (std::size_t index = 0; index < element_count; ++index) {
                        const std::int32_t gi = gather_index[index];
                        target[index] =
                            (gi < base)
                                ? constants[gi]
                                : ReadElemF32(src, src_dtype, gi - base);
                    }
                }
            } else {
                // Multi-source gather (only emitted for tiny tensors).
                std::size_t pool_total = static_cast<std::size_t>(constant_count);
                for (int pool = 0; pool < pool_count; ++pool) {
                    const std::int32_t slot = pool_aux[2 * pool + 0];
                    pool_total += static_cast<std::size_t>(
                        plan.ops[static_cast<std::size_t>(slot)].out_elems);
                }
                std::vector<std::uint8_t> pool(
                    pool_total * static_cast<std::size_t>(dst_bpe));
                if (constant_count > 0 && constant_table != nullptr) {
                    std::memcpy(pool.data(), constant_table,
                                static_cast<std::size_t>(constant_count) *
                                    static_cast<std::size_t>(dst_bpe));
                }
                for (int source_index = 0; source_index < pool_count;
                     ++source_index) {
                    const std::int32_t slot = pool_aux[2 * source_index + 0];
                    const std::int32_t base = pool_aux[2 * source_index + 1];
                    CopyConvert1d(
                        pool.data() +
                            static_cast<std::size_t>(base) *
                                static_cast<std::size_t>(dst_bpe),
                        dst_dtype,
                        context.slot_pointers[static_cast<std::size_t>(slot)],
                        plan.ops[static_cast<std::size_t>(slot)].out_dtype,
                        static_cast<std::size_t>(
                            plan.ops[static_cast<std::size_t>(slot)].out_elems));
                }
                if (dst_dtype == axir::kDtypeU8) {
                    for (std::size_t index = 0; index < element_count; ++index) {
                        out[index] = pool[gather_index[index]];
                    }
                } else if (dst_dtype == axir::kDtypeU16) {
                    const std::uint16_t* source =
                        reinterpret_cast<const std::uint16_t*>(pool.data());
                    std::uint16_t* target = reinterpret_cast<std::uint16_t*>(out);
                    for (std::size_t index = 0; index < element_count; ++index) {
                        target[index] = source[gather_index[index]];
                    }
                } else {
                    const std::uint32_t* source =
                        reinterpret_cast<const std::uint32_t*>(pool.data());
                    std::uint32_t* target = reinterpret_cast<std::uint32_t*>(out);
                    for (std::size_t index = 0; index < element_count; ++index) {
                        target[index] = source[gather_index[index]];
                    }
                }
            }
            if (!contiguous) {
                std::int64_t position = 0;
                CopyFlatToStrided(dst, dst_dtype, dst_strides, temporary.data(),
                                  dst_dtype, ndim, node.shape, position);
            }
            break;
        }
        default:
            std::abort();
    }
}

const std::uint8_t* EvalAsmRoot(const ModelPlan& plan, ExecContext& context,
                                std::int32_t node_index, AlignedBuffer& scratch) {
    const axir::AsmNode& node = plan.asm_nodes[static_cast<std::size_t>(node_index)];
    if (node.kind == axir::kAsmDirectView) {
        const std::int32_t slot = node.src_slot;
        if (plan.ops[static_cast<std::size_t>(slot)].out_dtype == node.dst_dtype) {
            return context.slot_pointers[static_cast<std::size_t>(slot)] +
                   static_cast<std::int64_t>(node.param0) *
                       static_cast<std::int64_t>(DtypeBytes(node.dst_dtype));
        }
    }
    std::uint8_t* dst =
        scratch.ensure(static_cast<std::size_t>(node.total_elems) *
                       DtypeBytes(node.dst_dtype));
    std::int64_t strides[axir::kMaxDims];
    strides[node.ndim - 1] = 1;
    for (int dim = node.ndim - 2; dim >= 0; --dim) {
        strides[dim] = strides[dim + 1] * node.shape[dim + 1];
    }
    EvalAsmInto(plan, context, node_index, dst, strides);
    return dst;
}

void EvalAsmDirectDest(const ModelPlan& plan, ExecContext& context,
                       std::int32_t node_index, std::uint8_t* dst) {
    const axir::AsmNode& node = plan.asm_nodes[static_cast<std::size_t>(node_index)];
    std::int64_t strides[axir::kMaxDims];
    strides[node.ndim - 1] = 1;
    for (int dim = node.ndim - 2; dim >= 0; --dim) {
        strides[dim] = strides[dim + 1] * node.shape[dim + 1];
    }
    EvalAsmInto(plan, context, node_index, dst, strides);
}

}  // namespace axjoint::detail
