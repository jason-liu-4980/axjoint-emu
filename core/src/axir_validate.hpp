// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 kojimako.

// Shared `.axir` container validation used by both the CPU and Metal backends.
//
// Header-only because the Metal static library does not link the CPU object
// library.
//
// Two phases:
//   1. `ValidateAxirLayout` runs before any section allocation, checking
//      magic/version, slot/section counts, and file bounds with overflow-safe
//      subtraction.
//   2. `ValidateAxirPlan` runs after sections are read, checking string
//      termination, blob ranges, op indices/dimensions, and AsmNode acyclicity.
//
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>

#include "axjoint/axir_format.h"

namespace axjoint::detail {

// Byte ranges of the seven container sections plus the 64 B-aligned blob arena.
struct AxirSectionLayout {
    std::uint64_t ops_offset = 0u;
    std::uint64_t outputs_offset = 0u;
    std::uint64_t asm_offset = 0u;
    std::uint64_t blobs_offset = 0u;
    std::uint64_t strings_offset = 0u;
    std::uint64_t int32_aux_offset = 0u;
    std::uint64_t float_aux_offset = 0u;
    std::uint64_t blob_arena_offset = 0u;
    std::uint64_t ops_bytes = 0u;
    std::uint64_t outputs_bytes = 0u;
    std::uint64_t asm_bytes = 0u;
    std::uint64_t blobs_bytes = 0u;
    std::uint64_t strings_bytes = 0u;
    std::uint64_t int32_aux_bytes = 0u;
    std::uint64_t float_aux_bytes = 0u;
    std::uint64_t blob_arena_bytes = 0u;
};

namespace axir_detail {

inline bool Fail(std::string* error, const char* message) {
    if (error != nullptr) {
        *error = message;
    }
    return false;
}

// `a * b` without wrapping.
inline bool MulFits(std::uint64_t a, std::uint64_t b, std::uint64_t* product) {
    if (a != 0u && b > std::numeric_limits<std::uint64_t>::max() / a) {
        return false;
    }
    *product = a * b;
    return true;
}

inline bool ValidDtype(std::uint32_t dtype) {
    return dtype == axir::kDtypeU8 || dtype == axir::kDtypeU16 ||
           dtype == axir::kDtypeF32;
}

// Product of the leading `ndim` extents; every extent must be strictly positive.
inline bool ShapeProduct(const std::int32_t* shape, std::uint32_t ndim,
                         std::uint64_t* elements) {
    std::uint64_t product = 1u;
    for (std::uint32_t dim = 0u; dim < ndim; ++dim) {
        if (shape[dim] <= 0) {
            return false;
        }
        if (!MulFits(product, static_cast<std::uint64_t>(shape[dim]), &product)) {
            return false;
        }
    }
    *elements = product;
    return true;
}

inline bool DtypeProductFitsSize(std::uint64_t elements, std::uint32_t dtype) {
    std::uint64_t bytes = 0u;
    if (!MulFits(elements, static_cast<std::uint64_t>(axir::DtypeBytes(dtype)), &bytes)) {
        return false;
    }
    return bytes <= static_cast<std::uint64_t>(std::numeric_limits<std::size_t>::max());
}

}  // namespace axir_detail

// Phase 1: container identity + section ranges, before allocation.
inline bool ValidateAxirLayout(const axir::FileHeader& header, std::uint64_t file_size,
                               AxirSectionLayout* layout, std::string* error) {
    if (std::memcmp(header.magic, axir::kMagic, 8u) != 0) {
        return axir_detail::Fail(error, "bad AXIR magic");
    }
    if (header.version != axir::kVersion) {
        return axir_detail::Fail(error, "unsupported AXIR version");
    }
    if (file_size < sizeof(axir::FileHeader)) {
        return axir_detail::Fail(error, "file smaller than AXIR header");
    }
    if (header.num_inputs > header.num_slots) {
        return axir_detail::Fail(error, "num_inputs exceeds num_slots");
    }
    // Note: `num_outputs` may legitimately exceed `num_slots` when batch/slice
    // merging produces multiple `OutputDesc` views from one compute slot.

    struct Section {
        std::uint64_t count;
        std::uint64_t element_size;
        std::uint64_t* offset;
        std::uint64_t* bytes;
        const char* overflow_message;
        const char* size_message;
    };
    Section sections[] = {
        {header.num_slots, sizeof(axir::OpDesc), &layout->ops_offset, &layout->ops_bytes,
         "AXIR slot table size overflow", "AXIR slot table exceeds file size"},
        {header.num_outputs, sizeof(axir::OutputDesc), &layout->outputs_offset,
         &layout->outputs_bytes, "AXIR output table size overflow",
         "AXIR output table exceeds file size"},
        {header.num_asm_nodes, sizeof(axir::AsmNode), &layout->asm_offset, &layout->asm_bytes,
         "AXIR assembly table size overflow", "AXIR assembly table exceeds file size"},
        {header.num_blobs, sizeof(axir::BlobDesc), &layout->blobs_offset, &layout->blobs_bytes,
         "AXIR blob table size overflow", "AXIR blob table exceeds file size"},
        {header.string_table_bytes, 1u, &layout->strings_offset, &layout->strings_bytes,
         "AXIR string table size overflow", "AXIR string table exceeds file size"},
        {header.num_int32_aux, sizeof(std::int32_t), &layout->int32_aux_offset,
         &layout->int32_aux_bytes, "AXIR int32 aux size overflow",
         "AXIR int32 aux exceeds file size"},
        {header.num_f32_aux, sizeof(float), &layout->float_aux_offset,
         &layout->float_aux_bytes, "AXIR f32 aux size overflow",
         "AXIR f32 aux exceeds file size"},
    };

    std::uint64_t position = sizeof(axir::FileHeader);
    for (const Section& section : sections) {
        std::uint64_t bytes = 0u;
        if (!axir_detail::MulFits(section.count, section.element_size, &bytes)) {
            return axir_detail::Fail(error, section.overflow_message);
        }
        // `file_size - position` is safe: `position <= file_size` is the loop
        // invariant, and the check itself never forms `position + bytes`.
        if (bytes > file_size - position) {
            return axir_detail::Fail(error, section.size_message);
        }
        *section.offset = position;
        *section.bytes = bytes;
        position += bytes;
    }

    const std::uint64_t padding = (64u - (position % 64u)) % 64u;
    if (padding > file_size - position) {
        return axir_detail::Fail(error, "blob arena offset beyond end of file");
    }
    layout->blob_arena_offset = position + padding;
    if (header.blob_data_bytes > file_size - layout->blob_arena_offset) {
        return axir_detail::Fail(error, "blob arena exceeds file size");
    }
    layout->blob_arena_bytes = header.blob_data_bytes;
    return true;
}

// Phase 2: parsed-graph invariants.
inline bool ValidateAxirPlan(const axir::FileHeader& header, const axir::OpDesc* ops,
                             const axir::OutputDesc* outputs, const axir::AsmNode* asm_nodes,
                             const axir::BlobDesc* blobs, const char* strings,
                             const std::int32_t* int32_aux, std::uint64_t int32_aux_count,
                             std::uint64_t float_aux_count, std::uint64_t blob_arena_bytes,
                             std::string* error) {
    using axir_detail::Fail;
    const std::uint64_t slot_count = header.num_slots;
    const std::uint64_t node_count = header.num_asm_nodes;
    const std::uint64_t blob_count = header.num_blobs;
    const std::uint64_t string_bytes = header.string_table_bytes;

    // String offsets must point inside the table AND terminate before its end.
    auto name_ok = [strings, string_bytes](std::int32_t offset) {
        if (offset < 0 || static_cast<std::uint64_t>(offset) >= string_bytes) {
            return false;
        }
        const std::size_t remaining =
            static_cast<std::size_t>(string_bytes - static_cast<std::uint64_t>(offset));
        return std::memchr(strings + static_cast<std::size_t>(offset), 0, remaining) != nullptr;
    };
    auto blob_id_ok = [blob_count](std::int32_t id) {
        return id >= 0 && static_cast<std::uint64_t>(id) < blob_count;
    };

    // Blob descriptor ranges inside the arena (overflow-safe).
    for (std::uint64_t index = 0u; index < blob_count; ++index) {
        const axir::BlobDesc& blob = blobs[index];
        if (blob.offset > blob_arena_bytes || blob.size > blob_arena_bytes - blob.offset) {
            return Fail(error, "blob range exceeds the blob arena");
        }
    }

    // Input binding names (`OP_INPUT` i[0]/i[1]) + every slot's tensor shape.
    for (std::uint64_t slot = 0u; slot < slot_count; ++slot) {
        const axir::OpDesc& op = ops[slot];
        if (!axir_detail::ValidDtype(op.out_dtype)) {
            return Fail(error, "slot has an invalid dtype");
        }
        if (op.out_ndim < 1u || op.out_ndim > static_cast<std::uint32_t>(axir::kMaxDims)) {
            return Fail(error, "slot output rank out of range");
        }
        std::uint64_t elements = 0u;
        if (!axir_detail::ShapeProduct(op.out_shape, op.out_ndim, &elements) ||
            !axir_detail::DtypeProductFitsSize(elements, op.out_dtype)) {
            return Fail(error, "slot tensor extent overflow");
        }
        if (slot < header.num_inputs) {
            if (op.op_type != static_cast<std::uint32_t>(axir::kOpInput)) {
                return Fail(error, "input slot is not OP_INPUT");
            }
            if (!name_ok(op.i[0]) || !name_ok(op.i[1])) {
                return Fail(error, "input name offset outside string table");
            }
        }
    }

    // Output bindings.
    for (std::uint64_t index = 0u; index < header.num_outputs; ++index) {
        const axir::OutputDesc& output = outputs[index];
        if (!name_ok(static_cast<std::int32_t>(output.gname_off)) ||
            !name_ok(static_cast<std::int32_t>(output.neu_name_off))) {
            return Fail(error, "output name offset outside string table");
        }
        if (!axir_detail::ValidDtype(output.out_dtype)) {
            return Fail(error, "output has an invalid dtype");
        }
        if (output.out_ndim < 1u ||
            output.out_ndim > static_cast<std::uint32_t>(axir::kMaxDims)) {
            return Fail(error, "output rank out of range");
        }
        std::uint64_t elements = 0u;
        if (!axir_detail::ShapeProduct(output.out_shape, output.out_ndim, &elements) ||
            !axir_detail::DtypeProductFitsSize(elements, output.out_dtype)) {
            return Fail(error, "output tensor extent overflow");
        }
        if (output.asm_idx < 0 || static_cast<std::uint64_t>(output.asm_idx) >= node_count) {
            return Fail(error, "output asm_idx out of range");
        }
    }

    auto asm_index_in_range = [node_count](std::int32_t index) {
        return index < 0 || static_cast<std::uint64_t>(index) < node_count;
    };
    auto aux_range_ok = [int32_aux_count](std::int32_t offset, std::uint64_t count) {
        if (offset < 0) {
            return false;
        }
        const std::uint64_t start = static_cast<std::uint64_t>(offset);
        return start <= int32_aux_count && count <= int32_aux_count - start;
    };
    auto f32_range_ok = [float_aux_count](std::int32_t offset, std::int64_t count) {
        if (offset < 0 || count < 0) {
            return false;
        }
        const std::uint64_t start = static_cast<std::uint64_t>(offset);
        return start <= float_aux_count &&
               static_cast<std::uint64_t>(count) <= float_aux_count - start;
    };

    for (std::uint64_t slot = header.num_inputs; slot < slot_count; ++slot) {
        const axir::OpDesc& op = ops[slot];
        switch (op.op_type) {
            case axir::kOpConv: {
                if (!asm_index_in_range(op.i[0])) {
                    return Fail(error, "conv input asm index out of range");
                }
                const std::int32_t n = op.i[1], h = op.i[2], w = op.i[3], c = op.i[4];
                const std::int32_t out_h = op.i[5], out_w = op.i[6], out_ch = op.i[7];
                const std::int32_t kh = op.i[10], kw = op.i[11];
                const std::int32_t stride_h = op.i[12], stride_w = op.i[13];
                const std::int32_t group = op.i[18];
                if (n <= 0 || h <= 0 || w <= 0 || c <= 0 || out_h <= 0 || out_w <= 0 ||
                    out_ch <= 0 || kh <= 0 || kw <= 0) {
                    return Fail(error, "conv tensor dims must be positive");
                }
                if (stride_h == 0 || stride_w == 0 || group <= 0 || c % group != 0 ||
                    out_ch % group != 0) {
                    return Fail(error, "conv group/stride invalid");
                }
                if (op.i[25] != static_cast<std::int32_t>(axir::kWeightLayoutSme16x4) &&
                    op.i[25] != static_cast<std::int32_t>(axir::kWeightLayoutDwHwc)) {
                    return Fail(error, "conv weight layout unknown");
                }
                for (int field = 26; field < 30; ++field) {
                    if (op.i[field] < -1) {
                        return Fail(error, "conv blob id invalid");
                    }
                    if (op.i[field] >= 0 && !blob_id_ok(op.i[field])) {
                        return Fail(error, "conv blob id out of range");
                    }
                }
                break;
            }
            case axir::kOpMaxPool: {
                if (!asm_index_in_range(op.i[0])) {
                    return Fail(error, "maxpool input asm index out of range");
                }
                for (int field = 1; field <= 4; ++field) {
                    if (op.i[field] <= 0) {
                        return Fail(error, "maxpool tensor dims must be positive");
                    }
                }
                break;
            }
            case axir::kOpYuvCcm: {
                if (!asm_index_in_range(op.i[0]) || !asm_index_in_range(op.i[1])) {
                    return Fail(error, "yuv/ccm asm index out of range");
                }
                if (op.i[21] < 0 || op.i[21] > 30 || op.i[22] < 0) {
                    return Fail(error, "yuv/ccm shift or clamp max invalid");
                }
                break;
            }
            case axir::kOpFma: {
                for (int channel = 0; channel < 4; ++channel) {
                    if (!asm_index_in_range(op.i[channel])) {
                        return Fail(error, "fma channel asm index out of range");
                    }
                    const std::int32_t offset_index = op.i[8 + channel];
                    const std::int32_t offset_len = op.i[12 + channel];
                    if (offset_len < 0 ||
                        (offset_len > 0 && !f32_range_ok(offset_index, offset_len))) {
                        return Fail(error, "fma float offset out of range");
                    }
                }
                const std::int32_t wire_count = op.i[28];
                if (wire_count < 0 || !aux_range_ok(op.i[29], 4u * static_cast<std::uint64_t>(wire_count))) {
                    return Fail(error, "fma wiring aux out of range");
                }
                if (op.i[23] != 0 && !blob_id_ok(op.i[26])) {
                    return Fail(error, "fma IDRC LUT blob out of range");
                }
                break;
            }
            case axir::kOpPack:
            case axir::kOpUnpack:
            case axir::kOpAreaResize:
            case axir::kOpAffine: {
                if (!asm_index_in_range(op.i[0])) {
                    return Fail(error, "operator input asm index out of range");
                }
                break;
            }
            case axir::kOpBilinearResize: {
                if (!asm_index_in_range(op.i[0])) {
                    return Fail(error, "bilinear_resize input asm index out of range");
                }
                if (op.i[1] <= 0 || op.i[2] <= 0 || op.i[3] <= 0 || op.i[4] <= 0 || op.i[5] <= 0) {
                    return Fail(error, "bilinear_resize dimensions must be positive");
                }
                if (op.out_dtype != static_cast<std::uint32_t>(axir::kDtypeU16) ||
                    asm_nodes[op.i[0]].dst_dtype != static_cast<std::uint8_t>(axir::kDtypeU16)) {
                    return Fail(error, "bilinear_resize requires uint16 input and output");
                }
                const std::uint64_t expected_in =
                    static_cast<std::uint64_t>(op.i[1]) * static_cast<std::uint64_t>(op.i[2]) *
                    static_cast<std::uint64_t>(op.i[5]);
                const std::uint64_t expected_out =
                    static_cast<std::uint64_t>(op.i[3]) * static_cast<std::uint64_t>(op.i[4]) *
                    static_cast<std::uint64_t>(op.i[5]);
                if (asm_nodes[op.i[0]].total_elems != expected_in || op.out_elems != expected_out) {
                    return Fail(error, "bilinear_resize tensor element count mismatch");
                }
                if (op.l[0] < 0 || op.l[1] < 0 || op.l[2] < 0 || op.l[3] < 0) {
                    return Fail(error, "bilinear_resize Q32.32 step/start must be non-negative");
                }
                break;
            }
            default:
                return Fail(error, "unknown opcode");
        }
        // -1 marks "never consumed"; the emitter writes `num_slots` when an
        // output binding keeps the tensor alive through the end of the plan.
        if (op.last_use_op < -1 ||
            static_cast<std::uint64_t>(op.last_use_op) > slot_count) {
            return Fail(error, "slot last_use_op out of range");
        }
    }

    // Assembly nodes: enum/dtype/rank/shape, reference bounds and acyclicity.
    for (std::uint64_t node_index = 0u; node_index < node_count; ++node_index) {
        const axir::AsmNode& node = asm_nodes[node_index];
        if (node.kind > static_cast<std::uint8_t>(axir::kAsmGather)) {
            return Fail(error, "assembly node kind unknown");
        }
        if (!axir_detail::ValidDtype(node.dst_dtype)) {
            return Fail(error, "assembly node dtype invalid");
        }
        if (node.ndim < 1u || node.ndim > static_cast<std::uint8_t>(axir::kMaxDims)) {
            return Fail(error, "assembly node rank out of range");
        }
        std::uint64_t shape_elements = 0u;
        if (!axir_detail::ShapeProduct(node.shape, node.ndim, &shape_elements) ||
            !axir_detail::DtypeProductFitsSize(shape_elements, node.dst_dtype)) {
            return Fail(error, "assembly node extent overflow");
        }
        if (!axir_detail::DtypeProductFitsSize(node.total_elems, node.dst_dtype)) {
            return Fail(error, "assembly node total_elems overflow");
        }
        auto child_before = [node_index](std::int32_t child) {
            return child >= 0 && static_cast<std::uint64_t>(child) < node_index;
        };
        auto slot_in_range = [slot_count](std::int32_t slot) {
            return slot >= 0 && static_cast<std::uint64_t>(slot) < slot_count;
        };
        switch (node.kind) {
            case axir::kAsmDirectView:
            case axir::kAsmAffineNd: {
                if (!slot_in_range(node.src_slot)) {
                    return Fail(error, "assembly node slot reference out of range");
                }
                if (node.param0 < 0) {
                    return Fail(error, "assembly node negative base offset");
                }
                if (node.kind == axir::kAsmAffineNd && !aux_range_ok(node.aux_idx, node.ndim)) {
                    return Fail(error, "assembly aux index out of range");
                }
                break;
            }
            case axir::kAsmFillScalar:
                break;
            case axir::kAsmFillPeriodic:
                if (!blob_id_ok(node.blob_id) || node.param0 <= 0) {
                    return Fail(error, "assembly periodic fill invalid");
                }
                break;
            case axir::kAsmFillBlob:
                if (!blob_id_ok(node.blob_id)) {
                    return Fail(error, "assembly blob fill invalid");
                }
                break;
            case axir::kAsmPadNd:
            case axir::kAsmBlockRepeat: {
                if (!child_before(node.src_slot)) {
                    return Fail(error, "assembly dependency is not acyclic");
                }
                if (!aux_range_ok(node.aux_idx, node.ndim)) {
                    return Fail(error, "assembly aux index out of range");
                }
                break;
            }
            case axir::kAsmSplitAxis: {
                if (node.src_slot < 0 || node.src_slot >= node.ndim || node.param0 <= 0) {
                    return Fail(error, "assembly split axis invalid");
                }
                std::uint64_t aux_count = 0u;
                if (!axir_detail::MulFits(static_cast<std::uint64_t>(node.param0), 3u, &aux_count) ||
                    !aux_range_ok(node.aux_idx, aux_count)) {
                    return Fail(error, "assembly split aux out of range");
                }
                const std::int32_t* triples =
                    int32_aux + static_cast<std::size_t>(node.aux_idx);
                for (std::int32_t child = 0; child < node.param0; ++child) {
                    if (!child_before(triples[3 * child + 0])) {
                        return Fail(error, "assembly dependency is not acyclic");
                    }
                }
                break;
            }
            case axir::kAsmRuns1d: {
                if (node.param0 <= 0) {
                    return Fail(error, "assembly runs count invalid");
                }
                std::uint64_t aux_count = 0u;
                if (!axir_detail::MulFits(static_cast<std::uint64_t>(node.param0), 3u, &aux_count) ||
                    !aux_range_ok(node.aux_idx, aux_count)) {
                    return Fail(error, "assembly runs aux out of range");
                }
                const std::int32_t* triples =
                    int32_aux + static_cast<std::size_t>(node.aux_idx);
                for (std::int32_t run = 0; run < node.param0; ++run) {
                    const std::int32_t slot = triples[3 * run + 0];
                    if (slot >= 0 && !slot_in_range(slot)) {
                        return Fail(error, "assembly run slot reference out of range");
                    }
                    if (triples[3 * run + 2] < 0) {
                        return Fail(error, "assembly run length invalid");
                    }
                }
                break;
            }
            case axir::kAsmGather: {
                if (!blob_id_ok(node.blob_id2) || node.param0 <= 0) {
                    return Fail(error, "assembly gather blob/aux invalid");
                }
                if (node.blob_id >= 0 && !blob_id_ok(node.blob_id)) {
                    return Fail(error, "assembly gather constant blob out of range");
                }
                std::uint64_t aux_count = 0u;
                if (!axir_detail::MulFits(static_cast<std::uint64_t>(node.param0), 2u, &aux_count) ||
                    !aux_range_ok(node.aux_idx, aux_count)) {
                    return Fail(error, "assembly gather aux out of range");
                }
                const std::int32_t* pairs =
                    int32_aux + static_cast<std::size_t>(node.aux_idx);
                for (std::int32_t pool = 0; pool < node.param0; ++pool) {
                    if (!slot_in_range(pairs[2 * pool + 0])) {
                        return Fail(error, "assembly gather slot reference out of range");
                    }
                }
                break;
            }
            default:
                return Fail(error, "assembly node kind unknown");
        }
    }
    return true;
}

}  // namespace axjoint::detail
