// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 kojimako.

// Internal C++ interface to the statically linked Apple Metal 4 MPP backend.
//
// Uses `axjoint::metal::*` symbols so the CPU `axir_*` C ABI and the Metal 4
// engine link into one static library (`axjoint_engine`) without symbol clashes.
//
#pragma once

#include <cstddef>
#include <cstdint>

namespace axjoint::metal {

struct MetalModel;

// Compiled `ax620a_kernels.metallib` embedded at build time.
extern const std::uint8_t kEmbeddedMetallibData[];
extern const std::size_t kEmbeddedMetallibSize;

const char* BackendName();
bool IsAvailable();

MetalModel* Load(const char* path);
void Free(MetalModel* model);

std::uint32_t NumInputs(const MetalModel* model);
std::uint32_t NumOutputs(const MetalModel* model);
std::uint32_t NumOps(const MetalModel* model);

const char* InputGname(const MetalModel* model, std::uint32_t index);
const char* InputNeuName(const MetalModel* model, std::uint32_t index);
std::uint32_t InputDtype(const MetalModel* model, std::uint32_t index);
std::uint64_t InputElems(const MetalModel* model, std::uint32_t index);
std::uint32_t InputShape(const MetalModel* model, std::uint32_t index,
                         std::int32_t* out_shape6);

const char* OutputGname(const MetalModel* model, std::uint32_t index);
const char* OutputNeuName(const MetalModel* model, std::uint32_t index);
std::uint32_t OutputDtype(const MetalModel* model, std::uint32_t index);
std::uint64_t OutputElems(const MetalModel* model, std::uint32_t index);
std::uint32_t OutputShape(const MetalModel* model, std::uint32_t index,
                          std::int32_t* out_shape6);

int Run(MetalModel* model, const void* const* input_ptrs,
        void* const* output_ptrs);
int RunProfiled(MetalModel* model, const void* const* input_ptrs,
                void* const* output_ptrs, double* op_times_us,
                std::uint32_t* op_types);

}  // namespace axjoint::metal
