// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 kojimako.

// Internal plan representation, execution context, and kernel entry points.
//
// Holds the greedy lifetime-based slot-arena layout and per-model re-entrant
// execution context pool shared across the SIMD and portable scalar executors.
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include "aligned_buffer.hpp"
#include "axjoint/axir_format.h"

namespace axjoint::detail {

// Per-worker scratch buffers used by the SIMD convolution packing paths.
struct ThreadScratch {
    AlignedBuffer a_pack;
    AlignedBuffer a_pack_lo;
    AlignedBuffer ring_buf;
    AlignedBuffer ring_buf_lo;
    AlignedBuffer pad_row;
    AlignedBuffer pad_row_lo;
    AlignedBuffer row_tmp;
    AlignedBuffer row_tmp_lo;
};

// One reusable execution context: pooled slot buffers plus per-call scratch.
struct ExecContext {
    std::vector<AlignedBuffer> arena_buffers;   // pooled compute-slot storage
    std::vector<std::uint8_t*> slot_pointers;   // caller input or arena buffer
    AlignedBuffer asm_scratch[4];               // tensor-assembly roots
    AlignedBuffer pre_pool_buffer;              // conv output before max-pool
    AlignedBuffer fma_scratch[8];               // FMA wiring intermediate values
    AlignedBuffer gather_pool;                  // reserved gather staging
    std::vector<ThreadScratch> thread_scratch;  // per-worker SIMD packing scratch

    ExecContext() : thread_scratch(64u) {}
};

// A fully loaded, immutable `.axir` plan plus its mutable execution pools.
struct ModelPlan {
    axir::FileHeader header{};
    std::vector<axir::OpDesc> ops;
    std::vector<axir::OutputDesc> outputs;
    std::vector<axir::AsmNode> asm_nodes;
    std::vector<axir::BlobDesc> blobs;
    std::vector<char> strings;
    std::vector<std::int32_t> int32_aux;
    std::vector<float> float_aux;
    AlignedBuffer blob_arena;

    // Greedy arena plan: compute slot -> arena buffer index, and buffer sizes.
    std::vector<std::int32_t> slot_arena_index;
    std::vector<std::size_t> arena_sizes;

    std::mutex context_mutex;
    std::vector<std::unique_ptr<ExecContext>> context_pool;

    // Parses + validates the container and builds the arena plan.
    bool LoadFromFile(const std::string& path, std::string* error);

    const char* StringAt(std::uint32_t offset) const {
        return strings.data() + offset;
    }

    const std::uint8_t* BlobPtr(std::int32_t blob_id) const {
        if (blob_id < 0) {
            return nullptr;
        }
        return blob_arena.data() + blobs[static_cast<std::size_t>(blob_id)].offset;
    }

    std::size_t BlobSize(std::int32_t blob_id) const {
        if (blob_id < 0) {
            return 0u;
        }
        return static_cast<std::size_t>(blobs[static_cast<std::size_t>(blob_id)].size);
    }

    std::unique_ptr<ExecContext> AcquireContext();
    void ReleaseContext(std::unique_ptr<ExecContext> context);
};

// Structured tensor-assembly evaluator
bool IsContiguousView(int ndim, const std::int32_t* shape,
                      const std::int64_t* strides);

void FillScalarNd(std::uint8_t* dst, std::uint32_t dst_dtype,
                  std::uint32_t bits, int ndim, const std::int32_t* shape,
                  const std::int64_t* strides);

void CopyFlatToStrided(std::uint8_t* dst, std::uint32_t dst_dtype,
                       const std::int64_t* dst_strides, const std::uint8_t* src,
                       std::uint32_t src_dtype, int ndim,
                       const std::int32_t* shape, std::int64_t& src_position);

void EvalAffineRec(std::uint8_t* dst, std::uint32_t dst_dtype,
                   const std::int64_t* dst_strides, const std::uint8_t* src,
                   std::uint32_t src_dtype, std::int64_t src_offset,
                   const std::int32_t* src_strides, int ndim,
                   const std::int32_t* shape);

void EvalBlockRepeatRec(std::uint8_t* dst, std::uint32_t dst_dtype,
                        const std::int64_t* dst_strides,
                        const std::uint8_t* core,
                        const std::int64_t* core_strides,
                        const std::int32_t* core_shape,
                        const std::int32_t* repeats, int ndim);

void EvalAsmInto(const ModelPlan& plan, ExecContext& context,
                 std::int32_t node_index, std::uint8_t* dst,
                 const std::int64_t* dst_strides);

// Zero-copy root when the node is a direct dtype-preserving view, else the
// assembled tensor in `scratch`.
const std::uint8_t* EvalAsmRoot(const ModelPlan& plan, ExecContext& context,
                                std::int32_t node_index, AlignedBuffer& scratch);

void EvalAsmDirectDest(const ModelPlan& plan, ExecContext& context,
                       std::int32_t node_index, std::uint8_t* dst);

// Kernel entry points
void ExecMaxPoolOp(const ModelPlan& plan, ExecContext& context,
                   const axir::OpDesc& op, std::uint8_t* out, int num_threads);

void ExecConvOp(const ModelPlan& plan, ExecContext& context,
                const axir::OpDesc& op, std::uint8_t* out, int num_threads);

void ExecYuvCcmOp(const ModelPlan& plan, ExecContext& context,
                  const axir::OpDesc& op, std::uint8_t* out, int num_threads);

void ExecFmaOp(const ModelPlan& plan, ExecContext& context,
               const axir::OpDesc& op, std::uint8_t* out, int num_threads);

void ExecPackOp(const ModelPlan& plan, ExecContext& context,
                const axir::OpDesc& op, std::uint8_t* out);

void ExecUnpackOp(const ModelPlan& plan, ExecContext& context,
                  const axir::OpDesc& op, std::uint8_t* out);

void ExecAreaResizeOp(const ModelPlan& plan, ExecContext& context,
                      const axir::OpDesc& op, std::uint8_t* out);

void ExecAffineOp(const ModelPlan& plan, ExecContext& context,
                  const axir::OpDesc& op, std::uint8_t* out);

void ExecBilinearResizeOp(const ModelPlan& plan, ExecContext& context,
                          const axir::OpDesc& op, std::uint8_t* out,
                          int num_threads);

// Executes the whole topological op stream and writes the output bindings.
int RunPlan(ModelPlan& plan, const void* const* input_ptrs,
            void* const* output_ptrs, int num_threads, double* op_times_us,
            std::uint32_t* op_types);

}  // namespace axjoint::detail
