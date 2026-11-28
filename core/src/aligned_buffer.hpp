// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 kojimako.

// 64-byte aligned scratch storage used by the plan executor.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>

namespace axjoint::detail {

class AlignedBuffer final {
public:
    AlignedBuffer() = default;
    ~AlignedBuffer() { std::free(ptr_); }

    AlignedBuffer(const AlignedBuffer&) = delete;
    AlignedBuffer& operator=(const AlignedBuffer&) = delete;

    AlignedBuffer(AlignedBuffer&& other) noexcept
        : ptr_(other.ptr_), capacity_(other.capacity_) {
        other.ptr_ = nullptr;
        other.capacity_ = 0u;
    }

    AlignedBuffer& operator=(AlignedBuffer&& other) noexcept {
        if (this != &other) {
            std::free(ptr_);
            ptr_ = other.ptr_;
            capacity_ = other.capacity_;
            other.ptr_ = nullptr;
            other.capacity_ = 0u;
        }
        return *this;
    }

    // Grows to at least `bytes`; keeps the existing contents if already large
    // enough.  Aborts on allocation failure (the engine cannot continue).
    std::uint8_t* ensure(std::size_t bytes) {
        const std::size_t need = std::max<std::size_t>(bytes, 64u);
        if (need > capacity_) {
            std::free(ptr_);
            void* allocation = nullptr;
            const std::size_t rounded = (need + 63u) & ~std::size_t{63u};
            if (posix_memalign(&allocation, 64u, rounded) != 0) {
                std::abort();
            }
            ptr_ = static_cast<std::uint8_t*>(allocation);
            capacity_ = rounded;
        }
        return ptr_;
    }

    std::uint8_t* data() { return ptr_; }
    const std::uint8_t* data() const { return ptr_; }
    std::size_t capacity() const { return capacity_; }

private:
    std::uint8_t* ptr_ = nullptr;
    std::size_t capacity_ = 0u;
};

}  // namespace axjoint::detail
