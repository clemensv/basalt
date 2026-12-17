// pipe_gate.hpp - the gate between the serving thread and the stage-1 thread of the batch pipeline.
// open() marks a stage 0 that is done and not yet closed by its stage 1. enter()/close() bracket the stage-1 work on
// its thread. land() lets the serving thread wait until no stage 1 is open before the caches or the slots move.
// The per-round operations (open/enter/close/entered_here) are interlocked atomics; the mutex and condition variable
// serve only land()'s timed wait, and close() takes the mutex before notifying so a waiter cannot miss the wake.
#pragma once

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <mutex>
#include <thread>
#include <vector>

namespace basalt::models::qwen4exp::serve {

class PipeGate {
public:
    /// A stage 0 is done: its stage 1 is still to run.
    void open() { open_.fetch_add(1, std::memory_order_release); }
    /// Stage 1 starts on this thread.
    void enter() {
        owner_.store(std::this_thread::get_id(), std::memory_order_relaxed);
        entered_.store(true, std::memory_order_release);
    }
    /// Stage 1 ended; wakes the waiters.
    void close() {
        open_.fetch_sub(1, std::memory_order_acq_rel);
        entered_.store(false, std::memory_order_release);
        {
            std::lock_guard<std::mutex> g(m_);
        }
        cv_.notify_all();
    }
    /// True while stage 1 runs on the calling thread.
    bool entered_here() const {
        return entered_.load(std::memory_order_acquire) &&
               owner_.load(std::memory_order_acquire) == std::this_thread::get_id();
    }
    /// True when no stage 1 is open (at once on the stage-1 thread itself). Waits up to `limit`; on a timeout the gate
    /// is broken and every later call is false at once.
    bool land(std::chrono::milliseconds limit) {
        if (broken_.load(std::memory_order_acquire)) return false;
        if (open_.load(std::memory_order_acquire) == 0 || entered_here()) return true;
        std::unique_lock<std::mutex> lk(m_);
        if (cv_.wait_for(lk, limit,
                         [this] { return open_.load(std::memory_order_acquire) == 0 || broken_.load(std::memory_order_acquire); }))
            return open_.load(std::memory_order_acquire) == 0;
        broken_.store(true, std::memory_order_release);
        return false;
    }

private:
    std::atomic<int64_t> open_{0};
    std::atomic<bool> entered_{false};
    std::atomic<std::thread::id> owner_{};
    std::atomic<bool> broken_{false};
    mutable std::mutex m_;
    std::condition_variable cv_;
};

/// True when no expert of [lo, hi) is out of VRAM: a negative entry of the residency table is an expert with no slot.
/// The range is clamped to the table.
inline bool experts_home(const std::vector<int32_t>& res, int64_t lo, int64_t hi) {
    const int64_t end = std::min<int64_t>(hi, (int64_t) res.size());
    for (int64_t i = std::max<int64_t>(lo, 0); i < end; ++i)
        if (res[(size_t) i] < 0) return false;
    return true;
}

}  // namespace basalt::models::qwen4exp::serve
