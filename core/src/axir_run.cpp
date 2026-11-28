// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 kojimako.

// Topological plan executor: binds caller memory, runs the op stream, and
// materializes model outputs into the caller's buffers. Output bindings may run
// in parallel since each binding only reads compute slots and writes its own
// destination.
//
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <utility>

#include "axir_engine.hpp"
#include "worker_pool.hpp"

namespace axjoint::detail {

int RunPlan(ModelPlan& plan, const void* const* input_ptrs,
            void* const* output_ptrs, int num_threads, double* op_times_us,
            std::uint32_t* op_types) {
    std::unique_ptr<ExecContext> context_holder = plan.AcquireContext();
    ExecContext& context = *context_holder;

    for (std::uint32_t index = 0; index < plan.header.num_inputs; ++index) {
        context.slot_pointers[index] = const_cast<std::uint8_t*>(
            static_cast<const std::uint8_t*>(input_ptrs[index]));
        if (op_times_us != nullptr) {
            op_times_us[index] = 0.0;
        }
        if (op_types != nullptr) {
            op_types[index] = axir::kOpInput;
        }
    }
    for (std::uint32_t slot = plan.header.num_inputs; slot < plan.header.num_slots;
         ++slot) {
        const std::int32_t arena_index =
            plan.slot_arena_index[static_cast<std::size_t>(slot)];
        if (arena_index < 0) {
            plan.ReleaseContext(std::move(context_holder));
            return -2;
        }
        context.slot_pointers[slot] =
            context.arena_buffers[static_cast<std::size_t>(arena_index)].data();
    }

    for (std::uint32_t slot = plan.header.num_inputs; slot < plan.header.num_slots;
         ++slot) {
        const axir::OpDesc& op = plan.ops[static_cast<std::size_t>(slot)];
        std::uint8_t* dst = context.slot_pointers[slot];
        const auto start = (op_times_us != nullptr)
                               ? std::chrono::steady_clock::now()
                               : std::chrono::steady_clock::time_point{};

        switch (op.op_type) {
            case axir::kOpConv:
                ExecConvOp(plan, context, op, dst, num_threads);
                break;
            case axir::kOpMaxPool:
                ExecMaxPoolOp(plan, context, op, dst, num_threads);
                break;
            case axir::kOpYuvCcm:
                ExecYuvCcmOp(plan, context, op, dst, num_threads);
                break;
            case axir::kOpFma:
                ExecFmaOp(plan, context, op, dst, num_threads);
                break;
            case axir::kOpPack:
                ExecPackOp(plan, context, op, dst);
                break;
            case axir::kOpUnpack:
                ExecUnpackOp(plan, context, op, dst);
                break;
            case axir::kOpAreaResize:
                ExecAreaResizeOp(plan, context, op, dst);
                break;
            case axir::kOpAffine:
                ExecAffineOp(plan, context, op, dst);
                break;
            case axir::kOpBilinearResize:
                ExecBilinearResizeOp(plan, context, op, dst, num_threads);
                break;
            default:
                plan.ReleaseContext(std::move(context_holder));
                return -1;
        }

        if (op_times_us != nullptr) {
            const auto finish = std::chrono::steady_clock::now();
            op_times_us[slot] =
                std::chrono::duration<double, std::micro>(finish - start).count();
        }
        if (op_types != nullptr) {
            op_types[slot] = op.op_type;
        }
    }

    if (plan.header.num_outputs <= 1u || num_threads <= 1) {
        for (std::uint32_t index = 0; index < plan.header.num_outputs; ++index) {
            const axir::OutputDesc& output = plan.outputs[index];
            EvalAsmDirectDest(plan, context, output.asm_idx,
                              static_cast<std::uint8_t*>(output_ptrs[index]));
        }
    } else {
        GlobalPool().ParallelFor(
            static_cast<int>(plan.header.num_outputs), num_threads,
            [&](int begin, int end, int /*worker*/) {
                for (int index = begin; index < end; ++index) {
                    const axir::OutputDesc& output =
                        plan.outputs[static_cast<std::size_t>(index)];
                    EvalAsmDirectDest(
                        plan, context, output.asm_idx,
                        static_cast<std::uint8_t*>(output_ptrs[index]));
                }
            });
    }

    plan.ReleaseContext(std::move(context_holder));
    return 0;
}

}  // namespace axjoint::detail
