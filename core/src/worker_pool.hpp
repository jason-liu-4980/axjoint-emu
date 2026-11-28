// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 kojimako.

// Persistent, try-lock-safe worker pool used by the plan executor.
//
// A single pool dispatches one fan-out at a time; two independent pools let
// callers overlap two concurrent inference runs without serializing on one
// mutex. Every worker checks in on each epoch even when idle, so
// `TryParallelFor` never returns while a worker is still in the user callback.
#pragma once

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

namespace axjoint::detail {

inline void CpuRelax() {
#if defined(__aarch64__) || defined(__arm__)
    __asm__ __volatile__("yield" ::: "memory");
#elif defined(__x86_64__)
    __builtin_ia32_pause();
#else
    std::atomic_signal_fence(std::memory_order_seq_cst);
#endif
}

class WorkerPool final {
public:
    explicit WorkerPool(int num_threads = 6) { Resize(num_threads); }

    ~WorkerPool() { Shutdown(); }

    WorkerPool(const WorkerPool&) = delete;
    WorkerPool& operator=(const WorkerPool&) = delete;

    void Resize(int num_threads) {
        std::lock_guard<std::mutex> lock(dispatch_mutex_);
        ShutdownLocked();
        max_threads_ = std::max(1, std::min(num_threads, 64));
        const int worker_count = max_threads_ - 1;
        stop_.store(false, std::memory_order_relaxed);
        epoch_.store(0u, std::memory_order_relaxed);
        workers_.reserve(static_cast<std::size_t>(worker_count));
        for (int worker = 0; worker < worker_count; ++worker) {
            workers_.emplace_back(&WorkerPool::WorkerLoop, this, worker + 1);
        }
    }

    // Returns false only when another fan-out already owns the pool; the
    // caller is then expected to fall back to a serial execution.
    template <typename Fn>
    bool TryParallelFor(int item_count, int requested_threads, Fn&& body) {
        if (item_count <= 1 || requested_threads <= 1 || max_threads_ <= 1) {
            body(0, item_count, 0);
            return true;
        }
        std::unique_lock<std::mutex> dispatch_lock(dispatch_mutex_, std::try_to_lock);
        if (!dispatch_lock.owns_lock()) {
            return false;
        }

        const int active = std::min({requested_threads, max_threads_, item_count});
        if (active <= 1) {
            body(0, item_count, 0);
            return true;
        }

        const int worker_count = static_cast<int>(workers_.size());
        current_body_ = [&](int worker_index) {
            const int begin = static_cast<int>(
                static_cast<std::int64_t>(item_count) * worker_index / active);
            const int end = static_cast<int>(
                static_cast<std::int64_t>(item_count) * (worker_index + 1) / active);
            if (end > begin) {
                body(begin, end, worker_index);
            }
        };
        active_threads_.store(active, std::memory_order_relaxed);
        remaining_.store(worker_count, std::memory_order_release);
        {
            std::lock_guard<std::mutex> wake_lock(wake_mutex_);
            epoch_.fetch_add(1u, std::memory_order_release);
        }
        wake_cv_.notify_all();

        current_body_(0);

        while (remaining_.load(std::memory_order_acquire) > 0) {
            CpuRelax();
        }
        current_body_ = nullptr;
        return true;
    }

    template <typename Fn>
    void ParallelFor(int item_count, int requested_threads, Fn&& body) {
        if (!TryParallelFor(item_count, requested_threads, body)) {
            body(0, item_count, 0);
        }
    }

private:
    void ShutdownLocked() {
        if (workers_.empty()) {
            return;
        }
        {
            std::lock_guard<std::mutex> wake_lock(wake_mutex_);
            stop_.store(true, std::memory_order_release);
            epoch_.fetch_add(1u, std::memory_order_release);
        }
        wake_cv_.notify_all();
        for (std::thread& worker : workers_) {
            if (worker.joinable()) {
                worker.join();
            }
        }
        workers_.clear();
    }

    void Shutdown() {
        std::lock_guard<std::mutex> lock(dispatch_mutex_);
        ShutdownLocked();
    }

    void WorkerLoop(int worker_index) {
        std::uint64_t seen_epoch = 0u;
        for (;;) {
            std::uint64_t epoch = epoch_.load(std::memory_order_acquire);
            if (epoch == seen_epoch) {
                for (int spin = 0; spin < 4000; ++spin) {
                    epoch = epoch_.load(std::memory_order_acquire);
                    if (epoch != seen_epoch) {
                        break;
                    }
                    CpuRelax();
                }
            }
            if (epoch == seen_epoch) {
                std::unique_lock<std::mutex> wake_lock(wake_mutex_);
                wake_cv_.wait(wake_lock, [&]() {
                    return epoch_.load(std::memory_order_acquire) != seen_epoch ||
                           stop_.load(std::memory_order_acquire);
                });
                epoch = epoch_.load(std::memory_order_acquire);
            }
            if (stop_.load(std::memory_order_acquire)) {
                return;
            }
            seen_epoch = epoch;
            if (worker_index < active_threads_.load(std::memory_order_relaxed)) {
                current_body_(worker_index);
            }
            remaining_.fetch_sub(1, std::memory_order_release);
        }
    }

    std::mutex dispatch_mutex_;
    std::mutex wake_mutex_;
    std::condition_variable wake_cv_;
    std::vector<std::thread> workers_;
    std::atomic<bool> stop_{false};
    std::atomic<std::uint64_t> epoch_{0u};
    std::atomic<int> active_threads_{0};
    std::atomic<int> remaining_{0};
    std::function<void(int)> current_body_;
    int max_threads_ = 1;
};

// Two independent pools; `ParallelFor` tries the first and then the second
// before degrading to a serial loop.
class PoolManager final {
public:
    PoolManager() {
        pools_[0] = std::make_unique<WorkerPool>(6);
        pools_[1] = std::make_unique<WorkerPool>(6);
    }

    void Resize(int num_threads) {
#if defined(__aarch64__)
        const int clamped = std::max(1, std::min(num_threads, 8));
#else
        const int clamped = std::max(1, std::min(num_threads, 64));
#endif
        pools_[0]->Resize(clamped);
        pools_[1]->Resize(clamped);
    }

    template <typename Fn>
    void ParallelFor(int item_count, int requested_threads, Fn&& body) {
        if (item_count <= 1 || requested_threads <= 1) {
            body(0, item_count, 0);
            return;
        }
        if (pools_[0]->TryParallelFor(item_count, requested_threads, body)) {
            return;
        }
        if (pools_[1]->TryParallelFor(item_count, requested_threads, body)) {
            return;
        }
        body(0, item_count, 0);
    }

private:
    std::unique_ptr<WorkerPool> pools_[2];
};

inline PoolManager& GlobalPool() {
    static PoolManager manager;
    return manager;
}

}  // namespace axjoint::detail
