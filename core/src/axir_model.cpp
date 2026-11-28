// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 kojimako.

// `.axir` container loader, validator, and greedy lifetime-based slot-arena
// planner.
//
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <limits>
#include <memory>
#include <string>
#include <vector>

#include "axir_engine.hpp"
#include "axir_validate.hpp"
#include "kernels_common.hpp"

namespace axjoint::detail {
namespace {

bool ReadWholeFile(const std::string& path, std::vector<std::uint8_t>* bytes,
                   std::string* error) {
    std::FILE* file = std::fopen(path.c_str(), "rb");
    if (file == nullptr) {
        if (error != nullptr) {
            *error = "cannot open '" + path + "'";
        }
        return false;
    }
    if (std::fseek(file, 0, SEEK_END) != 0) {
        std::fclose(file);
        if (error != nullptr) {
            *error = "cannot seek '" + path + "'";
        }
        return false;
    }
    const long length = std::ftell(file);
    if (length < 0) {
        std::fclose(file);
        if (error != nullptr) {
            *error = "cannot determine size of '" + path + "'";
        }
        return false;
    }
    std::rewind(file);
    bytes->resize(static_cast<std::size_t>(length));
    const std::size_t got =
        (length == 0) ? 0u : std::fread(bytes->data(), 1u, bytes->size(), file);
    std::fclose(file);
    if (got != bytes->size()) {
        if (error != nullptr) {
            *error = "short read from '" + path + "'";
        }
        return false;
    }
    return true;
}

// Sequential little-endian reader over the in-memory container image.
class ByteCursor final {
public:
    ByteCursor(const std::uint8_t* base, std::size_t size)
        : base_(base), size_(size) {}

    template <typename T>
    bool Read(T* dst, std::size_t count) {
        const std::size_t bytes = count * sizeof(T);
        if (bytes > size_ - position_) {
            return false;
        }
        if (bytes != 0u) {
            std::memcpy(dst, base_ + position_, bytes);
        }
        position_ += bytes;
        return true;
    }

    std::size_t position() const { return position_; }
    void set_position(std::size_t value) { position_ = value; }
    std::size_t remaining() const { return size_ - position_; }

private:
    const std::uint8_t* base_;
    std::size_t size_;
    std::size_t position_ = 0u;
};

}  // namespace

bool ModelPlan::LoadFromFile(const std::string& path, std::string* error) {
    std::vector<std::uint8_t> image;
    if (!ReadWholeFile(path, &image, error)) {
        return false;
    }
    if (image.size() < sizeof(axir::FileHeader)) {
        if (error != nullptr) {
            *error = "file smaller than AXIR header";
        }
        return false;
    }

    ByteCursor cursor(image.data(), image.size());
    if (!cursor.Read(&header, 1u)) {
        return false;
    }
    // Shared pre-allocation validation: magic/version, slot-count relations and
    // every section range checked with overflow-safe subtraction BEFORE any
    // vector is resized from an attacker-controlled count.
    AxirSectionLayout layout{};
    if (!ValidateAxirLayout(header, static_cast<std::uint64_t>(image.size()), &layout, error)) {
        return false;
    }

    ops.resize(header.num_slots);
    outputs.resize(header.num_outputs);
    asm_nodes.resize(header.num_asm_nodes);
    blobs.resize(header.num_blobs);
    strings.resize(header.string_table_bytes);
    int32_aux.resize(header.num_int32_aux);
    float_aux.resize(header.num_f32_aux);

    bool ok = cursor.Read(ops.data(), ops.size());
    ok = ok && cursor.Read(outputs.data(), outputs.size());
    ok = ok && cursor.Read(asm_nodes.data(), asm_nodes.size());
    ok = ok && cursor.Read(blobs.data(), blobs.size());
    ok = ok && cursor.Read(strings.data(), strings.size());
    ok = ok && cursor.Read(int32_aux.data(), int32_aux.size());
    ok = ok && cursor.Read(float_aux.data(), float_aux.size());
    if (!ok) {
        if (error != nullptr) {
            *error = "truncated AXIR section";
        }
        return false;
    }

    // The blob arena starts on the next 64-byte boundary after the aux tables;
    // `ValidateAxirLayout` already proved the range fits the file.
    const std::uint64_t arena_offset = layout.blob_arena_offset;
    if (header.blob_data_bytes > 0u) {
        std::uint8_t* arena = blob_arena.ensure(
            static_cast<std::size_t>(header.blob_data_bytes));
        std::memcpy(arena,
                    image.data() + static_cast<std::size_t>(arena_offset),
                    static_cast<std::size_t>(header.blob_data_bytes));
    }

    // Shared graph validation (names, blob ranges, operator indices/dims,
    // assembly acyclicity) before the arena planner dereferences anything.
    if (!ValidateAxirPlan(header, ops.data(), outputs.data(), asm_nodes.data(), blobs.data(),
                          strings.data(), int32_aux.data(), int32_aux.size(), float_aux.size(),
                          layout.blob_arena_bytes, error)) {
        return false;
    }

    // Greedy lifetime-based arena planner.  `last_use_op` is the final slot
    // index that reads this tensor; a buffer may be reused once its owner has
    // been fully consumed.
    slot_arena_index.assign(header.num_slots, -1);
    std::vector<std::int32_t> free_after;
    for (std::uint32_t slot = header.num_inputs; slot < header.num_slots; ++slot) {
        const std::uint64_t need64 =
            ops[slot].out_elems * static_cast<std::uint64_t>(DtypeBytes(ops[slot].out_dtype));
        if constexpr (sizeof(std::size_t) < sizeof(std::uint64_t)) {
            if (need64 > static_cast<std::uint64_t>(
                             std::numeric_limits<std::size_t>::max())) {
                if (error != nullptr) {
                    *error = "slot buffer exceeds address space";
                }
                return false;
            }
        }
        const std::size_t need = static_cast<std::size_t>(need64);

        std::int32_t best = -1;
        std::size_t best_difference = std::numeric_limits<std::size_t>::max();
        for (std::size_t buffer = 0; buffer < free_after.size(); ++buffer) {
            if (free_after[buffer] < static_cast<std::int32_t>(slot)) {
                const std::size_t current = arena_sizes[buffer];
                const std::size_t difference =
                    (current >= need) ? (current - need)
                                      : (need - current) + (std::size_t{1u} << 20);
                if (difference < best_difference) {
                    best_difference = difference;
                    best = static_cast<std::int32_t>(buffer);
                }
            }
        }
        const std::int32_t end_op =
            std::max(ops[slot].last_use_op, static_cast<std::int32_t>(slot));
        if (best < 0) {
            best = static_cast<std::int32_t>(free_after.size());
            free_after.push_back(end_op);
            arena_sizes.push_back(need);
        } else {
            const std::size_t index = static_cast<std::size_t>(best);
            free_after[index] = end_op;
            if (need > arena_sizes[index]) {
                arena_sizes[index] = need;
            }
        }
        slot_arena_index[slot] = best;
    }
    return true;
}

std::unique_ptr<ExecContext> ModelPlan::AcquireContext() {
    {
        std::lock_guard<std::mutex> lock(context_mutex);
        if (!context_pool.empty()) {
            std::unique_ptr<ExecContext> context = std::move(context_pool.back());
            context_pool.pop_back();
            return context;
        }
    }
    auto context = std::make_unique<ExecContext>();
    context->arena_buffers.resize(arena_sizes.size());
    for (std::size_t index = 0; index < arena_sizes.size(); ++index) {
        context->arena_buffers[index].ensure(arena_sizes[index]);
    }
    context->slot_pointers.resize(header.num_slots, nullptr);
    return context;
}

void ModelPlan::ReleaseContext(std::unique_ptr<ExecContext> context) {
    std::lock_guard<std::mutex> lock(context_mutex);
    context_pool.push_back(std::move(context));
}

}  // namespace axjoint::detail
