// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 kojimako.

// `extern "C" axir_*` shared-library wrapper over the static Metal 4 engine
// (`axjoint::metal::*`).
//
// Used by the optional `libaxjoint_metal.dylib` target so C ABI callers
// (Python session, `axir_probe_metal`) do not collide with the CPU `axir_*`
// symbols.
//
#include <cstdint>

#include "axjoint/axir_format.h"
#include "metal_backend_api.hpp"

struct AxirModel {
    axjoint::metal::MetalModel* inner = nullptr;
};

extern "C" {

const char* axir_backend_name(void) { return axjoint::metal::BackendName(); }

int axir_metal_available(void) { return axjoint::metal::IsAvailable() ? 1 : 0; }

AxirModel* axir_load(const char* path) {
    axjoint::metal::MetalModel* inner = axjoint::metal::Load(path);
    if (inner == nullptr) {
        return nullptr;
    }
    return new AxirModel{inner};
}

void axir_free(AxirModel* model) {
    if (model == nullptr) {
        return;
    }
    axjoint::metal::Free(model->inner);
    delete model;
}

std::uint32_t axir_num_inputs(const AxirModel* model) {
    return (model != nullptr) ? axjoint::metal::NumInputs(model->inner) : 0u;
}

std::uint32_t axir_num_outputs(const AxirModel* model) {
    return (model != nullptr) ? axjoint::metal::NumOutputs(model->inner) : 0u;
}

std::uint32_t axir_num_ops(const AxirModel* model) {
    return (model != nullptr) ? axjoint::metal::NumOps(model->inner) : 0u;
}

const char* axir_input_gname(const AxirModel* model, std::uint32_t index) {
    return (model != nullptr) ? axjoint::metal::InputGname(model->inner, index)
                              : "";
}

const char* axir_input_neu_name(const AxirModel* model, std::uint32_t index) {
    return (model != nullptr)
               ? axjoint::metal::InputNeuName(model->inner, index)
               : "";
}

std::uint32_t axir_input_dtype(const AxirModel* model, std::uint32_t index) {
    return (model != nullptr) ? axjoint::metal::InputDtype(model->inner, index)
                              : 0u;
}

std::uint64_t axir_input_elems(const AxirModel* model, std::uint32_t index) {
    return (model != nullptr) ? axjoint::metal::InputElems(model->inner, index)
                              : 0u;
}

std::uint32_t axir_input_shape(const AxirModel* model, std::uint32_t index,
                               std::int32_t* out_shape6) {
    return (model != nullptr)
               ? axjoint::metal::InputShape(model->inner, index, out_shape6)
               : 0u;
}

const char* axir_output_gname(const AxirModel* model, std::uint32_t index) {
    return (model != nullptr)
               ? axjoint::metal::OutputGname(model->inner, index)
               : "";
}

const char* axir_output_neu_name(const AxirModel* model, std::uint32_t index) {
    return (model != nullptr)
               ? axjoint::metal::OutputNeuName(model->inner, index)
               : "";
}

std::uint32_t axir_output_dtype(const AxirModel* model, std::uint32_t index) {
    return (model != nullptr)
               ? axjoint::metal::OutputDtype(model->inner, index)
               : 0u;
}

std::uint64_t axir_output_elems(const AxirModel* model, std::uint32_t index) {
    return (model != nullptr)
               ? axjoint::metal::OutputElems(model->inner, index)
               : 0u;
}

std::uint32_t axir_output_shape(const AxirModel* model, std::uint32_t index,
                                std::int32_t* out_shape6) {
    return (model != nullptr)
               ? axjoint::metal::OutputShape(model->inner, index, out_shape6)
               : 0u;
}

int axir_run(AxirModel* model, const void* const* in_ptrs,
             void* const* out_ptrs, int /*num_threads*/) {
    if (model == nullptr) {
        return -3;
    }
    return axjoint::metal::Run(model->inner, in_ptrs, out_ptrs);
}

int axir_run_profiled(AxirModel* model, const void* const* in_ptrs,
                      void* const* out_ptrs, int /*num_threads*/,
                      double* op_times_us, std::uint32_t* op_types) {
    if (model == nullptr) {
        return -3;
    }
    return axjoint::metal::RunProfiled(model->inner, in_ptrs, out_ptrs,
                                        op_times_us, op_types);
}

void axir_set_pool_threads(int /*n_threads*/) {}

}  // extern "C"
