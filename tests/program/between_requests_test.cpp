// tests/program/between_requests_test.cpp - Runtime::dispatch between_requests() hooks (CPU only):
// fires once no batch slot is active after a solo request or final batch window, skips while decoding and on QUIT.
#include "state.hpp"
#include "slot_window.hpp"
#include "prompt_window.hpp"

#include <cstdio>
#include <deque>
#include <mutex>
#include <string>
#include <vector>

using namespace basalt::program::serve;

namespace {

int g_fail = 0;
#define CHECK(c)                                                                         \
    do {                                                                                 \
        if (!(c)) { std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); ++g_fail; } \
    } while (0)

struct FakeSession final : basalt::model::ModelSession {
    int between_calls = 0;
    basalt::model::Result decode_window(const basalt::model::DecodeRequest&) override { return {}; }
    basalt::model::Result prefill_chunk(const basalt::model::PrefillRequest&) override { return {}; }
    void between_requests() override { ++between_calls; }
};

struct TestRuntime final : Runtime {
    FakeSession sess{};
    bool activate_on_request = false;
    bool finish_on_window = false;

    TestRuntime(basalt::program::CommonOptions& opts, basalt::core::ModelFile& mf,
                std::string& err_s, const int64_t& nv,
                std::optional<basalt::program::grammar::PackVocab>& pv)
        : Runtime(opts, mf, err_s, nv, pv) {}
    int init_before_input() override { return 0; }
    int init_after_input() override { return 0; }
    void print_info() override {}
    bool next_batch_window() override {
        if (finish_on_window && !bs.empty()) bs[0].active = false;
        return true;
    }
    bool vram_command(const std::string&, std::string&, bool, std::string*) override { return true; }
    void sleep_command(bool, std::string&, std::string&) override {}
    Flow run_request() override {
        if (activate_on_request && !bs.empty()) bs[0].active = true;
        return Flow::next;
    }
    bool park_current(size_t, int64_t) override { return false; }
    bool copy_from_slot(int, const ConvCheckpoint*, std::string&) override { return false; }
    int64_t slot_context(int) const override { return 4096; }
    bool copy_to_slot(int, const std::vector<int32_t>&, std::string&) override { return false; }
    bool slot0_solo() const override { return false; }
    void enc_command(const std::string&) override {}
    size_t spill_to_disk(bool, size_t) override { return 0; }
    bool park_idle_engine(std::string&) override { return false; }
    int64_t disk_min_tokens() const override { return 0; }
    basalt::model::ModelSession& slot_session(int) override { return sess; }
};

void test_between_requests_dispatch() {
    basalt::program::CommonOptions opts{};
    basalt::core::ModelFile model_file{};
    std::string err_s{};
    int64_t nv = 0;
    std::optional<basalt::program::grammar::PackVocab> pv{};
    TestRuntime rt(opts, model_file, err_s, nv, pv);
    rt.bs.resize(1);
    const auto queue_line = [&](const char* line) {
        std::lock_guard<std::mutex> lock(rt.in_mu);
        rt.enqueue_line_locked(std::string(line));
    };
    CHECK(!rt.in_nonempty.load(std::memory_order_acquire));

    // 1. Solo request finishes with no active batch slot -> fires once.
    queue_line("GEN 1 1,2");
    CHECK(rt.dispatch() == Flow::next);
    CHECK(rt.sess.between_calls == 1);

    // 2. Request that keeps a batch slot decoding -> does not fire yet.
    rt.activate_on_request = true;
    queue_line("GEN 1 1,2");
    CHECK(rt.dispatch() == Flow::next);
    CHECK(rt.bs[0].active);
    CHECK(rt.sess.between_calls == 1);

    // 3. Control line while still decoding -> does not fire.
    queue_line("BYIELD");
    CHECK(rt.dispatch() == Flow::next);
    CHECK(rt.sess.between_calls == 1);

    // 4. Intermediate batch window keeps slot active -> does not fire.
    rt.finish_on_window = false;
    CHECK(rt.dispatch() == Flow::next);
    CHECK(rt.bs[0].active);
    CHECK(rt.sess.between_calls == 1);

    // 5. Final batch window drains slot -> fires once.
    rt.finish_on_window = true;
    CHECK(rt.dispatch() == Flow::next);
    CHECK(!rt.bs[0].active);
    CHECK(rt.sess.between_calls == 2);

    // 6. QUIT does not fire between_requests (at_exit saves on exit).
    queue_line("QUIT");
    CHECK(rt.dispatch() == Flow::quit);
    CHECK(rt.sess.between_calls == 2);
    CHECK(!rt.in_nonempty.load(std::memory_order_acquire));
}

void test_ingress_hint_selective_removal() {
    basalt::program::CommonOptions opts{};
    basalt::core::ModelFile model_file{};
    std::string err_s{};
    int64_t nv = 0;
    std::optional<basalt::program::grammar::PackVocab> pv{};
    TestRuntime rt(opts, model_file, err_s, nv, pv);
    CHECK(!rt.in_nonempty.load(std::memory_order_acquire));
    {
        std::lock_guard<std::mutex> lock(rt.in_mu);
        rt.enqueue_line_locked("BYIELD 0");
        rt.enqueue_line_locked("GEN 1 1,2");
    }
    CHECK(rt.in_nonempty.load(std::memory_order_acquire));
    {
        std::lock_guard<std::mutex> lock(rt.in_mu);
        CHECK(prompt_yield_queue(rt.in_lines, 0));
        rt.refresh_ingress_hint_locked();
        CHECK(rt.in_lines == std::deque<std::string>{"GEN 1 1,2"});
        CHECK(rt.in_nonempty.load(std::memory_order_acquire));
    }
    std::string line;
    CHECK(rt.try_next_line(line) && line == "GEN 1 1,2");
    CHECK(!rt.in_nonempty.load(std::memory_order_acquire));
    {
        std::lock_guard<std::mutex> lock(rt.in_mu);
        rt.enqueue_line_locked("QUIT");
    }
    CHECK(rt.in_nonempty.load(std::memory_order_acquire));
    CHECK(rt.try_next_line(line) && line == "QUIT");
    CHECK(!rt.in_nonempty.load(std::memory_order_acquire));
}

void test_slot_line_coalescing() {
    std::vector<SlotWin> wins(4);
    wins[0].line = "BT 0 11";
    wins[1].line = "BT 1 22";
    wins[2].line = "BT 2 33";
    wins[2].reading = true;
    wins[3].line = "BT 3 44";
    wins[3].emitted = true;
    const std::vector<size_t> group = {1, 0, 3, 2};
    CHECK(coalesce_slot_lines(wins, group) == "BT 1 22\nBT 0 11\n");

    basalt::program::CommonOptions opts{};
    basalt::core::ModelFile model_file{};
    std::string err_s{};
    int64_t nv = 0;
    std::optional<basalt::program::grammar::PackVocab> pv{};
    TestRuntime rt(opts, model_file, err_s, nv, pv);
    rt.bs.resize(4);
    std::vector<SlotWin> ready(4);
    ready[0].line = "BT 0 11";
    ready[1].line = "BT 1 22";
    ready[2].line = "BT 2 33";
    ready[2].reading = true;
    ready[3].line = "BT 3 44";
    ready[3].emitted = true;
    const std::vector<int> slots = {0, 1, 2, 3};
    rt.slot_window_emit_group(slots, ready, group);
    CHECK(ready[0].emitted && ready[1].emitted && !ready[2].emitted && ready[3].emitted);
    CHECK(coalesce_slot_lines(ready, group).empty());
    const double emitted_ms = rt.gap_emit_ms;
    rt.slot_window_emit_group(slots, ready, group);
    CHECK(rt.gap_emit_ms == emitted_ms);

    std::vector<SlotWin> single(1);
    single[0].line = "BT 0 55";
    rt.slot_window_emit_group({0}, single, {0});
    CHECK(single[0].emitted && single[0].line == "BT 0 55\n");
}

}  // namespace

int main() {
    test_between_requests_dispatch();
    test_ingress_hint_selective_removal();
    test_slot_line_coalescing();
    if (g_fail) return 1;
    std::printf("between_requests_test: ok\n");
    return 0;
}
