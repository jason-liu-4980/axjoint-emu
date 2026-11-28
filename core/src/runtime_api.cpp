// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 kojimako.

// RAII wrapper implementation over the statically linked CPU and Metal 4
// `.axir` execution engines.
//

#include "axjoint/runtime.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>

#include "axir_engine.hpp"
#include "axjoint/axir_format.h"
#if defined(AXJOINT_HAS_METAL)
#include "metal_backend_api.hpp"
#endif

namespace axjoint {
namespace {

TensorInfo ReadCpuInputInfo(const AxirModel* handle, std::uint32_t index) {
    TensorInfo info;
    const char* global_name = axir_input_gname(handle, index);
    const char* neu_name = axir_input_neu_name(handle, index);
    info.global_name = (global_name != nullptr) ? global_name : "";
    info.neu_name = (neu_name != nullptr) ? neu_name : "";
    info.dtype = axir_input_dtype(handle, index);
    info.element_count = axir_input_elems(handle, index);
    std::int32_t shape[axir::kMaxDims] = {};
    info.ndim = axir_input_shape(handle, index, shape);
    if (info.ndim > axir::kMaxDims) {
        info.ndim = axir::kMaxDims;
    }
    for (std::uint32_t dim = 0; dim < info.ndim; ++dim) {
        info.shape[dim] = shape[dim];
    }
    return info;
}

TensorInfo ReadCpuOutputInfo(const AxirModel* handle, std::uint32_t index) {
    TensorInfo info;
    const char* global_name = axir_output_gname(handle, index);
    const char* neu_name = axir_output_neu_name(handle, index);
    info.global_name = (global_name != nullptr) ? global_name : "";
    info.neu_name = (neu_name != nullptr) ? neu_name : "";
    info.dtype = axir_output_dtype(handle, index);
    info.element_count = axir_output_elems(handle, index);
    std::int32_t shape[axir::kMaxDims] = {};
    info.ndim = axir_output_shape(handle, index, shape);
    if (info.ndim > axir::kMaxDims) {
        info.ndim = axir::kMaxDims;
    }
    for (std::uint32_t dim = 0; dim < info.ndim; ++dim) {
        info.shape[dim] = shape[dim];
    }
    return info;
}

#if defined(AXJOINT_HAS_METAL)
TensorInfo ReadMetalInputInfo(const metal::MetalModel* handle,
                              std::uint32_t index) {
    TensorInfo info;
    const char* global_name = metal::InputGname(handle, index);
    const char* neu_name = metal::InputNeuName(handle, index);
    info.global_name = (global_name != nullptr) ? global_name : "";
    info.neu_name = (neu_name != nullptr) ? neu_name : "";
    info.dtype = metal::InputDtype(handle, index);
    info.element_count = metal::InputElems(handle, index);
    std::int32_t shape[axir::kMaxDims] = {};
    info.ndim = metal::InputShape(handle, index, shape);
    if (info.ndim > axir::kMaxDims) {
        info.ndim = axir::kMaxDims;
    }
    for (std::uint32_t dim = 0; dim < info.ndim; ++dim) {
        info.shape[dim] = shape[dim];
    }
    return info;
}

TensorInfo ReadMetalOutputInfo(const metal::MetalModel* handle,
                               std::uint32_t index) {
    TensorInfo info;
    const char* global_name = metal::OutputGname(handle, index);
    const char* neu_name = metal::OutputNeuName(handle, index);
    info.global_name = (global_name != nullptr) ? global_name : "";
    info.neu_name = (neu_name != nullptr) ? neu_name : "";
    info.dtype = metal::OutputDtype(handle, index);
    info.element_count = metal::OutputElems(handle, index);
    std::int32_t shape[axir::kMaxDims] = {};
    info.ndim = metal::OutputShape(handle, index, shape);
    if (info.ndim > axir::kMaxDims) {
        info.ndim = axir::kMaxDims;
    }
    for (std::uint32_t dim = 0; dim < info.ndim; ++dim) {
        info.shape[dim] = shape[dim];
    }
    return info;
}
#endif

}  // namespace

std::unique_ptr<Runtime> Runtime::Load(const std::string& axir_path,
                                                 std::string* error,
                                                 ExecutionBackend backend) {
    return Load(axir_path, backend, error);
}

std::unique_ptr<Runtime> Runtime::Load(const std::string& axir_path,
                                                 ExecutionBackend backend,
                                                 std::string* error) {
    const bool metal_ready = MetalAvailable();
    bool use_metal = false;
    if (backend == ExecutionBackend::kMetal) {
        if (!metal_ready) {
            if (error != nullptr) {
                *error = "Apple Metal 4 backend is not available on this host";
            }
            return nullptr;
        }
        use_metal = true;
    } else if (backend == ExecutionBackend::kAuto) {
        use_metal = metal_ready;
    }

    std::unique_ptr<Runtime> runtime(new Runtime());
    if (use_metal) {
#if defined(AXJOINT_HAS_METAL)
        runtime->metal_handle_ = metal::Load(axir_path.c_str());
        if (runtime->metal_handle_ == nullptr) {
            if (error != nullptr) {
                *error = "failed to load AXIR plan '" + axir_path +
                         "' on Metal 4 backend";
            }
            return nullptr;
        }
        runtime->active_backend_ = ExecutionBackend::kMetal;
        runtime->path_ = axir_path;
        runtime->input_count_ = metal::NumInputs(runtime->metal_handle_);
        runtime->output_count_ = metal::NumOutputs(runtime->metal_handle_);
        runtime->inputs_.reserve(runtime->input_count_);
        for (std::uint32_t index = 0; index < runtime->input_count_; ++index) {
            runtime->inputs_.push_back(
                ReadMetalInputInfo(runtime->metal_handle_, index));
        }
        runtime->outputs_.reserve(runtime->output_count_);
        for (std::uint32_t index = 0; index < runtime->output_count_; ++index) {
            runtime->outputs_.push_back(
                ReadMetalOutputInfo(runtime->metal_handle_, index));
        }
        return runtime;
#endif
    }

    runtime->cpu_handle_ = axir_load(axir_path.c_str());
    if (runtime->cpu_handle_ == nullptr) {
        if (error != nullptr) {
            *error = "failed to load AXIR plan '" + axir_path + "'";
        }
        return nullptr;
    }
    runtime->active_backend_ = ExecutionBackend::kCpu;
    runtime->path_ = axir_path;
    runtime->input_count_ = axir_num_inputs(runtime->cpu_handle_);
    runtime->output_count_ = axir_num_outputs(runtime->cpu_handle_);
    runtime->inputs_.reserve(runtime->input_count_);
    for (std::uint32_t index = 0; index < runtime->input_count_; ++index) {
        runtime->inputs_.push_back(
            ReadCpuInputInfo(runtime->cpu_handle_, index));
    }
    runtime->outputs_.reserve(runtime->output_count_);
    for (std::uint32_t index = 0; index < runtime->output_count_; ++index) {
        runtime->outputs_.push_back(
            ReadCpuOutputInfo(runtime->cpu_handle_, index));
    }
    return runtime;
}

Runtime::~Runtime() {
#if defined(AXJOINT_HAS_METAL)
    if (metal_handle_ != nullptr) {
        metal::Free(metal_handle_);
        metal_handle_ = nullptr;
    }
#endif
    if (cpu_handle_ != nullptr) {
        axir_free(cpu_handle_);
        cpu_handle_ = nullptr;
    }
}

std::uint32_t Runtime::num_ops() const {
#if defined(AXJOINT_HAS_METAL)
    if (metal_handle_ != nullptr) {
        return metal::NumOps(metal_handle_);
    }
#endif
    return (cpu_handle_ != nullptr) ? axir_num_ops(cpu_handle_) : 0u;
}

const char* Runtime::backend_name() const {
#if defined(AXJOINT_HAS_METAL)
    if (active_backend_ == ExecutionBackend::kMetal) {
        return metal::BackendName();
    }
#endif
    return axir_backend_name();
}

bool Runtime::Run(const void* const* inputs, void* const* outputs,
                       int num_threads, std::string* error) {
    if (cpu_handle_ == nullptr && metal_handle_ == nullptr) {
        if (error != nullptr) {
            *error = "no AXIR plan loaded";
        }
        return false;
    }
    if (inputs == nullptr || outputs == nullptr) {
        if (error != nullptr) {
            *error = "null tensor pointer array";
        }
        return false;
    }
    for (std::uint32_t index = 0; index < input_count_; ++index) {
        if (inputs[index] == nullptr) {
            if (error != nullptr) {
                *error = "null input buffer at index " + std::to_string(index);
            }
            return false;
        }
    }
    for (std::uint32_t index = 0; index < output_count_; ++index) {
        if (outputs[index] == nullptr) {
            if (error != nullptr) {
                *error = "null output buffer at index " + std::to_string(index);
            }
            return false;
        }
    }
    const void* null_input = nullptr;
    void* null_output = nullptr;
    const void* const* input_array =
        (input_count_ == 0u) ? &null_input : inputs;
    void* const* output_array =
        (output_count_ == 0u) ? &null_output : outputs;

    int status = -3;
#if defined(AXJOINT_HAS_METAL)
    if (metal_handle_ != nullptr) {
        status = metal::Run(metal_handle_, input_array, output_array);
    } else
#endif
    {
        status = axir_run(cpu_handle_, input_array, output_array, num_threads);
    }
    if (status != 0) {
        if (error != nullptr) {
            *error = std::string(backend_name()) + " run failed with status " +
                     std::to_string(status);
        }
        return false;
    }
    return true;
}

bool Runtime::MetalAvailable() {
#if defined(AXJOINT_HAS_METAL)
    return metal::IsAvailable();
#else
    return false;
#endif
}

const char* Runtime::CpuBackendName() { return axir_backend_name(); }

const char* Runtime::BackendName(ExecutionBackend backend) {
#if defined(AXJOINT_HAS_METAL)
    if (backend == ExecutionBackend::kMetal ||
        (backend == ExecutionBackend::kAuto && metal::IsAvailable())) {
        return metal::BackendName();
    }
#else
    (void)backend;
#endif
    return axir_backend_name();
}

}  // namespace axjoint
