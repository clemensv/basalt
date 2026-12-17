// pipe_gate.hpp - the gate between the serving thread and the stage-1 thread of the batch pipeline.
// open() marks a stage 0 that is done and not yet closed by its stage 1. enter()/close() bracket the stage-1 work on
// its thread. land() lets the serving thread wait until no stage 1 is open before the caches or the slots move.
// The per-round operations are interlocked atomics; waiter registration and the final close coordinate through the
// mutex and a sequentially consistent waiter count so close can skip the lock and notification when nobody is waiting.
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
    void open() { open_.fetch_add(1, std::memory_order_seq_cst); }
    /// Stage 1 starts on this thread.
    void enter() {
        owner_.store(std::this_thread::get_id(), std::memory_order_relaxed);
        entered_.store(true, std::memory_order_release);
    }
    /// Stage 1 ended; wakes the waiters.
    void close() {
        // Clear ownership before the last close publishes zero: entered_here() must not survive a missing open().
        entered_.store(false, std::memory_order_release);
        // Publish zero before sampling waiters. Otherwise a lander can register, see one and
        // park between our waiter check and decrement, with no notification left to wake it.
        if (decrement_open() != 1 || waiters_.load(std::memory_order_seq_cst) == 0) return;
        std::lock_guard<std::mutex> g(m_);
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
        if (broken_.load(std::memory_order_seq_cst)) return false;
        if (open_.load(std::memory_order_seq_cst) == 0 || entered_here()) return true;
        // Register before the locked recheck. If close observed zero waiters before this increment, its
        // sequentially consistent open decrement precedes our recheck, so we cannot sleep past the close.
        waiters_.fetch_add(1, std::memory_order_seq_cst);
        std::unique_lock<std::mutex> lk(m_);
        const bool signaled = cv_.wait_for(lk, limit, [this] {
            return open_.load(std::memory_order_seq_cst) == 0 || broken_.load(std::memory_order_seq_cst);
        });
        const bool landed = signaled && !broken_.load(std::memory_order_seq_cst);
        if (!signaled) broken_.store(true, std::memory_order_seq_cst);
        waiters_.fetch_sub(1, std::memory_order_seq_cst);
        lk.unlock();
        if (!signaled) cv_.notify_all();   // the sticky break must release every other lander
        return landed;
    }

private:
    int64_t decrement_open() {
        int64_t count = open_.load(std::memory_order_seq_cst);
        while (count != 0) {
            if (open_.compare_exchange_weak(count, count - 1, std::memory_order_seq_cst,
                                            std::memory_order_seq_cst))
                return count;
        }
        return 0;
    }

    std::atomic<int64_t> open_{0};
    std::atomic<bool> entered_{false};
    std::atomic<std::thread::id> owner_{};
    std::atomic<bool> broken_{false};
    std::atomic<int64_t> waiters_{0};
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
