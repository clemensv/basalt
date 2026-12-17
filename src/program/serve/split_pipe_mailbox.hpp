// split_pipe_mailbox.hpp - single-producer/single-consumer state handoff for one split-pipeline job.
#pragma once

#include <atomic>
#include <cstdint>

namespace basalt::program::serve {

class SplitPipeMailbox {
public:
    enum class State : std::uint32_t { idle, job_ready, job_done, stopping };

    State load() const { return state_.load(std::memory_order_acquire); }
    bool idle() const { return load() == State::idle; }

    // Serving thread publishes a retained job; worker consumes it and publishes completion.
    void publish_job() {
        state_.store(State::job_ready, std::memory_order_release);
        state_.notify_one();
    }

    bool wait_for_job() {
        for (;;) {
            const State state = load();
            if (state == State::job_ready) return true;
            if (state == State::stopping) return false;
            state_.wait(state, std::memory_order_acquire);
        }
    }

    void publish_done() {
        state_.store(State::job_done, std::memory_order_release);
        state_.notify_one();
    }

    bool wait_for_done() {
        for (;;) {
            const State state = load();
            if (state == State::job_done) return true;
            if (state == State::idle || state == State::stopping) return false;
            state_.wait(state, std::memory_order_acquire);
        }
    }

    // Serving thread drains the completed job before another job or stop is published.
    void drain() {
        state_.store(State::idle, std::memory_order_release);
    }

    void stop() {
        state_.store(State::stopping, std::memory_order_release);
        state_.notify_one();
    }

private:
    std::atomic<State> state_{State::idle};
};

}  // namespace basalt::program::serve
