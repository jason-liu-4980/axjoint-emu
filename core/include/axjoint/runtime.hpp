// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 kojimako.

// C++20 RAII wrapper over the statically linked `.axir` execution engines
// (CPU SIMD/scalar and optional in-process Apple Metal 4 GPU).
//
// Both engines are linked statically into `axjoint_engine` (with the compiled
// `.metallib` embedded at build time on Apple Silicon). Callers select
// `ExecutionBackend::kAuto` (Metal 4 when available, else CPU), `kMetal`, or
// `kCpu`.
//
// `Runtime` owns one model handle (non-copyable). `Run` is re-entrant: both
// engines keep per-model execution-context pools so multiple threads can run
// concurrently on the same instance.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "axjoint/axir_format.h"

namespace axjoint {

namespace metal {
struct MetalModel;
}  // namespace metal

// Static in-process execution engine selection (zero `dlopen`).
enum class ExecutionBackend : std::uint8_t {
    kAuto = 0,   // Metal 4 on Apple Silicon when available, else CPU SIMD/scalar
    kMetal = 1,  // Apple Metal 4 GPU (Load fails if unavailable on this host)
    kCpu = 2,    // In-process CPU (ARM64 SME2/NEON, x86_64 AVX-512/AVX2, scalar)
};

// Descriptor of one model input or output slot.
struct TensorInfo {
    std::string global_name;   // graph-level tensor name (`.axir` string table)
    std::string neu_name;      // SoC NEU op name (`data`, `outputlayer`, ...)
    std::uint32_t dtype = axir::kDtypeF32;
    std::uint32_t ndim = 0u;
    std::array<std::int32_t, axir::kMaxDims> shape{};  // leading `ndim` entries valid
    std::uint64_t element_count = 0u;

    std::size_t ByteSize() const {
        return static_cast<std::size_t>(element_count) * axir::DtypeBytes(dtype);
    }
};

class Runtime final {
public:
    // Loads and validates an `.axir` plan on the requested static backend.
    // Returns nullptr on failure.
    static std::unique_ptr<Runtime> Load(
        const std::string& axir_path, std::string* error = nullptr,
        ExecutionBackend backend = ExecutionBackend::kAuto);
    static std::unique_ptr<Runtime> Load(const std::string& axir_path,
                                              ExecutionBackend backend,
                                              std::string* error = nullptr);

    ~Runtime();
    Runtime(const Runtime&) = delete;
    Runtime& operator=(const Runtime&) = delete;

    std::uint32_t input_count() const { return input_count_; }
    std::uint32_t output_count() const { return output_count_; }
    std::uint32_t num_ops() const;
    const std::vector<TensorInfo>& inputs() const { return inputs_; }
    const std::vector<TensorInfo>& outputs() const { return outputs_; }
    const std::string& path() const { return path_; }

    ExecutionBackend active_backend() const { return active_backend_; }
    const char* backend_name() const;

    // Raw CPU C ABI handle (non-owning); returns nullptr when running on Metal.
    AxirModel* handle() const { return cpu_handle_; }

    // `inputs[i]` / `outputs[i]` must be non-null and at least
    // `ByteSize()` bytes.  Returns false and fills `error` on failure.
    bool Run(const void* const* inputs, void* const* outputs, int num_threads,
             std::string* error = nullptr);

    // Process-wide engine availability and identifiers.
    static bool MetalAvailable();
    static const char* CpuBackendName();
    static const char* BackendName(
        ExecutionBackend backend = ExecutionBackend::kAuto);

private:
    Runtime() = default;

    AxirModel* cpu_handle_ = nullptr;
    metal::MetalModel* metal_handle_ = nullptr;
    ExecutionBackend active_backend_ = ExecutionBackend::kCpu;
    std::string path_;
    std::uint32_t input_count_ = 0u;
    std::uint32_t output_count_ = 0u;
    std::vector<TensorInfo> inputs_;
    std::vector<TensorInfo> outputs_;
};

}  // namespace axjoint
