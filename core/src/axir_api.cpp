// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 kojimako.

// Public C ABI for the portable CPU engine.
//
#include <cstddef>
#include <cstdint>
#include <new>

#include "axjoint/axir_format.h"

#include "axir_engine.hpp"
#include "kernels_common.hpp"
#include "kernels_simd.hpp"
#include "worker_pool.hpp"

struct AxirModel {
    axjoint::detail::ModelPlan plan;
};

extern "C" {

AxirModel* axir_load(const char* path) {
    if (path == nullptr) {
        return nullptr;
    }
    AxirModel* model = new (std::nothrow) AxirModel();
    if (model == nullptr) {
        return nullptr;
    }
    if (!model->plan.LoadFromFile(path, nullptr)) {
        delete model;
        return nullptr;
    }
    return model;
}

void axir_free(AxirModel* model) { delete model; }

std::uint32_t axir_num_inputs(const AxirModel* model) {
    return (model == nullptr) ? 0u : model->plan.header.num_inputs;
}

std::uint32_t axir_num_outputs(const AxirModel* model) {
    return (model == nullptr) ? 0u : model->plan.header.num_outputs;
}

std::uint32_t axir_num_ops(const AxirModel* model) {
    return (model == nullptr) ? 0u : model->plan.header.num_slots;
}

const char* axir_input_gname(const AxirModel* model, std::uint32_t index) {
    if (model == nullptr || index >= model->plan.header.num_inputs) {
        return "";
    }
    return model->plan.StringAt(
        static_cast<std::uint32_t>(model->plan.ops[index].i[0]));
}

const char* axir_input_neu_name(const AxirModel* model, std::uint32_t index) {
    if (model == nullptr || index >= model->plan.header.num_inputs) {
        return "";
    }
    return model->plan.StringAt(
        static_cast<std::uint32_t>(model->plan.ops[index].i[1]));
}

std::uint32_t axir_input_dtype(const AxirModel* model, std::uint32_t index) {
    if (model == nullptr || index >= model->plan.header.num_inputs) {
        return 0u;
    }
    return model->plan.ops[index].out_dtype;
}

std::uint64_t axir_input_elems(const AxirModel* model, std::uint32_t index) {
    if (model == nullptr || index >= model->plan.header.num_inputs) {
        return 0u;
    }
    return model->plan.ops[index].out_elems;
}

std::uint32_t axir_input_shape(const AxirModel* model, std::uint32_t index,
                               std::int32_t* shape_out) {
    if (model == nullptr || index >= model->plan.header.num_inputs) {
        return 0u;
    }
    const axir::OpDesc& op = model->plan.ops[index];
    for (int dim = 0; dim < axir::kMaxDims; ++dim) {
        shape_out[dim] = op.out_shape[dim];
    }
    return op.out_ndim;
}

const char* axir_output_gname(const AxirModel* model, std::uint32_t index) {
    if (model == nullptr || index >= model->plan.header.num_outputs) {
        return "";
    }
    return model->plan.StringAt(model->plan.outputs[index].gname_off);
}

const char* axir_output_neu_name(const AxirModel* model, std::uint32_t index) {
    if (model == nullptr || index >= model->plan.header.num_outputs) {
        return "";
    }
    return model->plan.StringAt(model->plan.outputs[index].neu_name_off);
}

std::uint32_t axir_output_dtype(const AxirModel* model, std::uint32_t index) {
    if (model == nullptr || index >= model->plan.header.num_outputs) {
        return 0u;
    }
    return model->plan.outputs[index].out_dtype;
}

std::uint64_t axir_output_elems(const AxirModel* model, std::uint32_t index) {
    if (model == nullptr || index >= model->plan.header.num_outputs) {
        return 0u;
    }
    return model->plan.outputs[index].out_elems;
}

std::uint32_t axir_output_shape(const AxirModel* model, std::uint32_t index,
                                std::int32_t* shape_out) {
    if (model == nullptr || index >= model->plan.header.num_outputs) {
        return 0u;
    }
    const axir::OutputDesc& output = model->plan.outputs[index];
    for (int dim = 0; dim < axir::kMaxDims; ++dim) {
        shape_out[dim] = output.out_shape[dim];
    }
    return output.out_ndim;
}

int axir_run(AxirModel* model, const void* const* input_ptrs,
             void* const* output_ptrs, int num_threads) {
    if (model == nullptr || input_ptrs == nullptr || output_ptrs == nullptr) {
        return -3;
    }
    return axjoint::detail::RunPlan(model->plan, input_ptrs, output_ptrs,
                                     num_threads, nullptr, nullptr);
}

int axir_run_profiled(AxirModel* model, const void* const* input_ptrs,
                      void* const* output_ptrs, int num_threads,
                      double* op_times_us, std::uint32_t* op_types) {
    if (model == nullptr || input_ptrs == nullptr || output_ptrs == nullptr) {
        return -3;
    }
    return axjoint::detail::RunPlan(model->plan, input_ptrs, output_ptrs,
                                     num_threads, op_times_us, op_types);
}

void axir_set_pool_threads(int num_threads) {
    axjoint::detail::GlobalPool().Resize(num_threads);
}

const char* axir_backend_name(void) {
    return axjoint::detail::CpuBackendName();
}

}  // extern "C"
