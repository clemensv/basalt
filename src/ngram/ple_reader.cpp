// src/ngram/ple_reader.cpp - see include/basalt/ngram/ple_reader.hpp.
#include "basalt/ngram/ple_reader.hpp"

#include "basalt/core/spin_wait.hpp"
#include "basalt/log.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/platform/memory.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstring>
#include <deque>
#include <exception>
#include <memory>
#include <mutex>
#include <new>
#include <optional>
#include <thread>
#include <unordered_map>
#include <utility>

namespace basalt::ngram {

using platform::Completion;
using platform::DirectFile;
using platform::now_us;

double ReaderStats::percentile(double q) const {
    if (read_us.empty()) return 0.0;
    std::vector<float> v(read_us);
    const size_t k = std::min(v.size() - 1, (size_t) (q * (double) (v.size() - 1) + 0.5));
    std::nth_element(v.begin(), v.begin() + (ptrdiff_t) k, v.end());
    return v[k];
}

namespace {

constexpr size_t LATENCY_RING = 65536;
constexpr uint32_t WAYS = 8;
constexpr uint32_t EMPTY = 0xFFFFFFFFu;
constexpr double COLLECT_SPIN_US = 2000;   // how long `collect` spins before it sleeps on the condition variable

/// Eight-way LRU. Each set keeps the most recent tag first. Slots never move.
struct RowCache {
    struct Entry { uint32_t row = EMPTY, slot = 0; };
    static constexpr size_t block_rows = 4096;
    std::vector<Entry> index;
    std::vector<std::unique_ptr<uint8_t[]>> blocks;
    size_t width = 0;

    uint64_t sets = 0;
    uint64_t used = 0;

    void init(uint64_t rows, uint32_t rb = ROW_BYTES) {
        sets = rows / WAYS;
        used = 0;
        const size_t capacity = sets * WAYS;
        width = rb;
        index = std::vector<Entry>(capacity);
        blocks = decltype(blocks)((capacity + block_rows - 1) / block_rows);
    }
    uint8_t* address(uint32_t slot) {
        return blocks[slot / block_rows].get() + (slot % block_rows) * width;
    }
    // Only the index is eager. Allocate packed blocks as new slots fill, not one block per hash bucket.
    // A miss already has the bytes in the caller's buffer, so a failed allocation can skip caching.
    // All lookups and insertions hold the reader mutex.
    uint8_t* touch(uint32_t row, const uint8_t* src) {
        if (!sets) return nullptr;
        const uint64_t x = row * 0x9E3779B97F4A7C15ull;
        const size_t set = (x ^ (x >> 29)) % sets;
        Entry* first = index.data() + set * WAYS;
        size_t i = 0;
        while (i < WAYS && first[i].row != row && first[i].row != EMPTY) ++i;
        const bool hit = i < WAYS && first[i].row == row;
        if (i == WAYS) --i;
        uint32_t slot = first[i].slot;
        if (!hit) {
            if (!src) return nullptr;
            if (first[i].row == EMPTY) {
                slot = uint32_t(used);
                const size_t b = slot / block_rows;
                if (!blocks[b]) {
                    const size_t count = std::min(block_rows, index.size() - b * block_rows);
                    blocks[b].reset(new(std::nothrow) uint8_t[count * width]);
                    if (!blocks[b]) return nullptr;
                }
                ++used;
            }
            std::memcpy(address(slot), src, width);
        }
        for (; i; --i) first[i] = first[i - 1];
        first[0] = {row, slot};
        return address(slot);
    }
    const uint8_t* find(uint32_t row) { return touch(row, nullptr); }
    void insert(uint32_t row, const uint8_t* bytes) { touch(row, bytes); }
};

struct Use {
    uint32_t row;
    uint32_t in_page;      // byte offset of the row's bytes inside the page
    uint8_t* dst;
    uint32_t bytes;        // the whole row, or its part on this page when the row straddles two pages
};

/// Keeps common page fanout inline; larger groups spill to a vector.
struct PageUses {
    static constexpr size_t inline_capacity = 4;
    std::array<Use, inline_capacity> inline_uses{};
    std::vector<Use> overflow;
    size_t count = 0;

    void push_back(const Use& use) {
        if (count < inline_capacity) inline_uses[count] = use;
        else overflow.push_back(use);
        ++count;
    }
    size_t size() const { return count; }
    bool empty() const { return count == 0; }
    void clear() { count = 0; overflow.clear(); }
    template <class F> void each(F&& f) const {
        const size_t in = std::min(count, inline_capacity);
        for (size_t i = 0; i < in; ++i) f(inline_uses[i]);
        for (size_t i = inline_capacity; i < count; ++i) f(overflow[i - inline_capacity]);
    }
};

struct Job {
    uint64_t offset = 0;   // aligned file offset of one page
    uint32_t ticket = 0;
    PageUses uses;
    double issued_us = 0;
    bool keepalive = false;// no rows and no ticket: it only keeps the SSD awake (`set_keepalive`)
};

struct TicketState {
    uint32_t pending = 0;  // jobs not yet completed
    uint32_t collectors = 0;
    bool collected = false;
    std::atomic<bool> completed{false};
    std::condition_variable done;
    std::vector<std::pair<uint32_t, uint8_t*>> split;  // rows read in two parts: cached from `dst` on collect
};

/// A contiguous scratch vector with stack storage for the small plans used by decode.
template <class T, size_t Inline>
struct SmallVector {
    std::array<T, Inline> local{};
    std::vector<T> heap;
    size_t count = 0;
    bool spilled = false;

    void spill(size_t capacity = 0) {
        if (spilled) return;
        heap.reserve(std::max<size_t>({Inline * 2, count + 1, capacity}));
        for (size_t i = 0; i < count; ++i) heap.push_back(std::move(local[i]));
        spilled = true;
    }
    void reserve(size_t capacity) {
        if (capacity > Inline && !spilled) spill(capacity);
        else if (spilled) heap.reserve(capacity);
    }
    void push_back(T value) {
        if (!spilled && count == Inline) spill();
        if (spilled) heap.push_back(std::move(value));
        else local[count] = std::move(value);
        ++count;
    }
    size_t size() const { return count; }
    bool empty() const { return count == 0; }
    T* data() { return spilled ? heap.data() : local.data(); }
    const T* data() const { return spilled ? heap.data() : local.data(); }
    T* begin() { return data(); }
    T* end() { return data() + count; }
    T& operator[](size_t i) { return data()[i]; }
    void clear() {
        if (spilled) heap.clear();
        count = 0;
    }
};

}  // namespace

// THREADING. One worker thread owns every DirectFile call: it submits queued jobs
// and reaps completions, so `issue` on the caller's thread only builds jobs and wakes it (the per-read call
// cost stays off the host loop). `mu` guards everything below except `file`, which only the worker touches
// (plus `wake`, which is thread-safe), and per-ticket completion flags. The worker holds `mu` only for
// bookkeeping: it moves queued jobs into slots under it and submits them without it, so an `issue` or `collect`
// never waits out the submissions.
// A slot taken from `free_slots` belongs to the worker until it returns it there.
struct PleReader::Impl {
    DirectFile file;
    const uint8_t* mapped_data = nullptr;   // RAM mode: the table, which the opener keeps in memory
    bool ram_mode = false;
    uint64_t table_offset = 0;
    uint64_t n_rows = 0;
    uint32_t row_bytes = ROW_BYTES;
    uint32_t max_inflight = 0;
    uint8_t* slab = nullptr;              // max_inflight slots of one page
    std::vector<uint32_t> free_slots;
    std::vector<Job> inflight;            // indexed by slot
    std::vector<Completion> delayed;      // completed but held back by fault injection
    std::deque<Job> queue;                // not yet submitted
    std::unordered_map<uint32_t, TicketState*> tickets;
    std::vector<std::unique_ptr<TicketState>> ticket_pool;
    std::vector<TicketState*> free_tickets;
    uint32_t next_ticket = 1;
    RowCache cache;
    ReaderStats stats;
    size_t ring_pos = 0;
    double delay_us = 0;
    std::string error;
    // the keep-alive (`set_keepalive`), steady-clock microseconds; `keep_us` 0 = off
    double keep_us = 0;
    double keep_window_us = 0;
    double last_issue_us = 0;             // the last `issue`
    double last_read_us = 0;              // the last read that went out, rows or keep-alive
    uint64_t rng = 0x9E3779B97F4A7C15ull;

    bool stop = false;
    std::mutex mu;
    std::condition_variable cv_work;      // worker: there is something to submit
    std::thread worker;
    struct Sent {
        uint32_t slot;
        bool ok;
        double submit_us;
    };
    std::vector<Sent> sending;            // the worker's batch of slots being submitted

    uint8_t* slot_buf(uint32_t s) { return slab + (size_t) s * PAGE; }
    /// Tells collectors for one ticket that its pending count may have changed (`mu` held).
    void signal_ticket(TicketState& ticket) {
        if (ticket.collectors == 0) return;
        ticket.completed.store(true, std::memory_order_release);
        ticket.done.notify_all();
    }
    void decrement_pending(uint32_t id) {
        const auto it = tickets.find(id);
        if (it == tickets.end()) return;
        TicketState& ticket = *it->second;
        if (ticket.pending > 0 && --ticket.pending == 0) signal_ticket(ticket);
    }
    void set_ticket_done(TicketState& ticket) {
        if (ticket.pending != 0) {
            ticket.pending = 0;
            signal_ticket(ticket);
        }
    }
    uint32_t next_ticket_id() {
        for (;;) {
            const uint32_t id = next_ticket++;
            if (next_ticket == 0) next_ticket = 1;
            if (id != 0 && tickets.find(id) == tickets.end()) return id;
        }
    }
    TicketState& acquire_ticket(uint32_t id) {
        TicketState* ticket;
        if (free_tickets.empty()) {
            auto owned = std::make_unique<TicketState>();
            ticket = owned.get();
            ticket_pool.push_back(std::move(owned));
            if (free_tickets.capacity() < ticket_pool.size())
                free_tickets.reserve(std::max(ticket_pool.size(), free_tickets.capacity() * 2));
        } else {
            ticket = free_tickets.back();
            free_tickets.pop_back();
        }
        ticket->pending = 0;
        ticket->collectors = 0;
        ticket->collected = false;
        ticket->completed.store(false, std::memory_order_relaxed);
        ticket->split.clear();
        tickets.emplace(id, ticket);
        return *ticket;
    }
    void release_collector(TicketState& ticket) {
        if (ticket.collectors > 0) --ticket.collectors;
        if (ticket.collected && ticket.collectors == 0) {
            ticket.split.clear();
            free_tickets.push_back(&ticket);
        }
    }
    bool busy() const { return free_slots.size() < max_inflight || !delayed.empty(); }

    void cancel_queued() {
        for (const Job& job : queue) {
            decrement_pending(job.ticket);
        }
        queue.clear();
    }

    void record_latency(double us) {
        stats.read_us_sum += us;
        if (stats.read_us.size() < LATENCY_RING) stats.read_us.push_back((float) us);
        else stats.read_us[ring_pos++ % LATENCY_RING] = (float) us;
    }

    /// Moves queued jobs into free slots and submits them, holding `lk` (on `mu`) only to take the slots and to
    /// account for the outcome. After a read that cannot go out the reader fails and takes no more work; a
    /// keep-alive read that cannot go out only turns the keep-alive off.
    void submit_queued(std::unique_lock<std::mutex>& lk) {
        sending.clear();
        while (!queue.empty() && !free_slots.empty()) {
            const uint32_t s = free_slots.back();
            free_slots.pop_back();
            inflight[s] = std::move(queue.front());
            queue.pop_front();
            sending.push_back(Sent{s, false, 0.0});
        }
        if (sending.empty()) return;
        lk.unlock();
        std::string serr;
        bool row_failed = false;
        for (Sent& x : sending) {
            if (row_failed) break;                 // the rest stay unsent
            Job& j = inflight[x.slot];
            j.issued_us = now_us();
            std::string kerr;
            x.ok = file.submit(j.offset, slot_buf(x.slot), PAGE, x.slot, j.keepalive ? kerr : serr);
            x.submit_us = now_us() - j.issued_us;
            if (!x.ok && !j.keepalive) row_failed = true;
        }
        lk.lock();
        for (const Sent& x : sending) {
            Job& j = inflight[x.slot];
            if (x.ok) {
                last_read_us = std::max(last_read_us, j.issued_us);
                if (!j.keepalive) {                // a keep-alive read counts when it completes (`finish`)
                    stats.submit_us += x.submit_us;
                    ++stats.reads;
                }
                continue;
            }
            if (j.keepalive) {                     // no more of them: the SSD may sleep as before
                keep_us = 0;
                j.keepalive = false;
            } else {
                j.uses.clear();
                decrement_pending(j.ticket);
            }
            free_slots.push_back(x.slot);
        }
        sending.clear();
        if (row_failed) {
            if (error.empty()) error = serr.empty() ? "PleReader: submit failed" : serr;
            cancel_queued();
        }
    }

    /// When the next keep-alive read is due, or < 0 when none is: it is off, the reader failed, or no rows
    /// were asked for within the window (then the SSD may sleep; the next `issue` re-arms it).
    double keepalive_due(double now) const {
        if (keep_us <= 0 || !error.empty() || last_issue_us <= 0 || now - last_issue_us > keep_window_us) return -1;
        return last_read_us + keep_us;
    }

    /// One page of the table, a different one each time, so the SSD really reads (not its controller's buffer).
    void queue_keepalive() {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        const uint64_t first = table_offset / PAGE, end = (table_offset + n_rows * (uint64_t) row_bytes) / PAGE;
        Job j;
        j.offset = (first + (end > first ? rng % (end - first) : 0)) * PAGE;
        j.keepalive = true;
        queue.push_back(std::move(j));
    }

    bool finish(const Completion& c) {
        const uint32_t s = (uint32_t) c.tag;
        if (s >= inflight.size()) {
            error = "PleReader: invalid table-read completion";
            cancel_queued();
            return false;
        }
        Job& j = inflight[s];
        if (j.keepalive) {                         // no rows: it counts once it is done, with how long it took;
            if (c.ok) {                            // a failed one turns the keep-alive off, not the reader
                ++stats.keepalive_reads;
                stats.keepalive_us_max = std::max(stats.keepalive_us_max, now_us() - j.issued_us);
            } else {
                keep_us = 0;
            }
            j.keepalive = false;
            free_slots.push_back(s);
            return true;
        }
        if (!c.ok) {
            error = "PleReader: a table read failed at offset " + std::to_string(j.offset) + " (" +
                    platform::os_error_text(c.os_error) + ")";
            cancel_queued();
            j.uses.clear();
            decrement_pending(j.ticket);
            free_slots.push_back(s);
            return false;
        }
        record_latency(now_us() - j.issued_us);
        stats.bytes += c.bytes;
        const uint8_t* buf = slot_buf(s);
        bool short_read = false;
        j.uses.each([&](const Use& u) {
            if (u.in_page + u.bytes > c.bytes) {
                short_read = true;
            }
        });
        if (short_read) {
            error = "PleReader: short read inside the table";
            cancel_queued();
            j.uses.clear();
            decrement_pending(j.ticket);
            free_slots.push_back(s);
            return false;
        }
        j.uses.each([&](const Use& u) {
            std::memcpy(u.dst, buf + u.in_page, u.bytes);
            if (u.bytes == row_bytes) cache.insert(u.row, buf + u.in_page);
        });
        decrement_pending(j.ticket);
        j.uses.clear();
        free_slots.push_back(s);
        return true;
    }

    /// Completions (or wake packets) just returned by `file.wait`, applying fault injection.
    bool process(const Completion* got, int n) {
        bool ok = true;
        for (int i = 0; i < n; ++i) {
            if (got[i].tag == DirectFile::WAKE_TAG) continue;
            if (got[i].tag >= inflight.size()) {
                error = "PleReader: invalid table-read completion";
                cancel_queued();
                ok = false;
                continue;
            }
            if (delay_us > 0 && now_us() - inflight[(uint32_t) got[i].tag].issued_us < delay_us) {
                delayed.push_back(got[i]);
                ++stats.late_injected;
                continue;
            }
            if (!finish(got[i])) ok = false;   // drain the rest of this batch so no completed slot is stranded
        }
        return ok;
    }

    bool release_delayed() {
        const double now = now_us();
        for (size_t i = 0; i < delayed.size();) {
            if (now - inflight[(uint32_t) delayed[i].tag].issued_us >= delay_us) {
                const Completion c = delayed[i];
                delayed.erase(delayed.begin() + (ptrdiff_t) i);
                if (!finish(c)) return false;
            } else {
                ++i;
            }
        }
        return true;
    }

    void worker_loop() {
        std::unique_lock<std::mutex> lk(mu);
        for (;;) {
            // Idle: wait for work. While rows are being asked for, the wait ends in time for a keep-alive read.
            while (!(stop || !queue.empty() || busy())) {
                const double now = now_us();
                const double due = keepalive_due(now);
                if (due < 0) cv_work.wait(lk);
                else if (now >= due) queue_keepalive();
                else cv_work.wait_for(lk, std::chrono::microseconds(std::max<int64_t>(1000, (int64_t) (due - now))));
            }
            if (stop && !busy()) break;
            if (error.empty()) submit_queued(lk);
            if (!delayed.empty()) {
                if (!release_delayed() && error.empty()) error = "PleReader: read failed";
            }
            if (!error.empty()) {
                if (!busy()) { cv_work.wait(lk, [&] { return stop; }); break; }
            }
            if (!busy()) continue;
            // Block in the port WITHOUT the lock, so `issue` can queue work; `issue` wakes us with a packet.
            int timeout = -1;
            double nap_us = 0.0;
            if (!delayed.empty()) {
                const double now = now_us();
                double earliest = delay_us;
                for (const Completion& c : delayed) {
                    const double rem = delay_us - (now - inflight[(uint32_t) c.tag].issued_us);
                    if (rem < earliest) earliest = rem;
                }
                if (earliest <= 0.0) timeout = 0;
                else if (earliest >= 1000.0) timeout = (int) std::min<double>(earliest / 1000.0, 1000.0);
                else { timeout = 0; nap_us = earliest; }
            }
            lk.unlock();
            Completion got[64];
            const int n = file.wait(got, 64, timeout);
            if (n == 0 && nap_us > 0.0)
                std::this_thread::sleep_for(std::chrono::microseconds(std::max<int64_t>(50, (int64_t) nap_us)));
            lk.lock();
            if (n < 0 || (timeout < 0 && n == 0)) {
                if (error.empty()) error = "PleReader: I/O wait ended with reads in flight";
                cancel_queued();
                for (uint32_t s = 0; s < max_inflight; ++s) {
                    Job& j = inflight[s];
                    if (!j.uses.empty()) {
                        j.uses.clear();
                    }
                    j.keepalive = false;
                }
                delayed.clear();
                free_slots.clear();
                for (uint32_t s = max_inflight; s-- > 0;) free_slots.push_back(s);
                for (auto& entry : tickets) set_ticket_done(*entry.second);
                continue;
            }
            if (!process(got, n) && error.empty()) error = "PleReader: read failed";
        }
    }

};

PleReader::PleReader() : impl_(new Impl) {}
PleReader::~PleReader() {
    close();
    delete impl_;
}

bool PleReader::open(const std::string& path, uint64_t table_offset, uint64_t n_rows, uint32_t max_inflight,
                     uint64_t cache_rows, std::string& err, uint32_t row_bytes) {
    close();
    if (max_inflight == 0 || max_inflight > 1024) { err = "PleReader: max_inflight must be 1..1024"; return false; }
    if (row_bytes == 0 || row_bytes > PAGE) { err = "PleReader: row_bytes must be 1..4096"; return false; }
    if (cache_rows > UINT32_MAX) { err = "PleReader: too many cache slots"; return false; }
    // the table is a section of the model file, which the expert source maps and the loaders read
    if (!impl_->file.open(path, err, 0, /*mapped_elsewhere=*/true)) return false;
    impl_->row_bytes = row_bytes;
    const uint64_t fsize = impl_->file.size();
    if (table_offset > fsize || n_rows > (fsize - table_offset) / (uint64_t) row_bytes) {
        err = "PleReader: the table extends past the end of " + path;
        close();
        return false;
    }
    impl_->table_offset = table_offset;
    impl_->n_rows = n_rows;
    impl_->max_inflight = max_inflight;
    impl_->slab = (uint8_t*) DirectFile::alloc_aligned((size_t) max_inflight * PAGE);
    if (impl_->slab == nullptr) { err = "PleReader: cannot allocate read buffers"; close(); return false; }
    impl_->inflight.assign(max_inflight, Job{});
    impl_->free_slots.clear();
    for (uint32_t s = max_inflight; s-- > 0;) impl_->free_slots.push_back(s);
    try {
        impl_->cache.init(cache_rows, row_bytes);
    } catch (const std::bad_alloc&) {
        err = "PleReader: cannot allocate row cache index";
        close();
        return false;
    }
    impl_->error.clear();
    impl_->keep_us = 0;
    impl_->last_issue_us = impl_->last_read_us = 0;
    impl_->rng = 0x9E3779B97F4A7C15ull ^ (uint64_t) now_us();
    if (impl_->rng == 0) impl_->rng = 1;
    reset_stats();
    impl_->stop = false;
    {
        try {
            impl_->worker = std::thread([this] { impl_->worker_loop(); });
        } catch (const std::exception& e) {
            err = std::string("PleReader: cannot create I/O worker: ") + e.what();
            close();
            return false;
        } catch (...) {
            err = "PleReader: cannot create I/O worker";
            close();
            return false;
        }
    }
    return true;
}

bool PleReader::open_ram(const uint8_t* rows, uint64_t n_rows, std::string& err, uint32_t row_bytes) {
    close();
    if (row_bytes == 0 || row_bytes > PAGE) { err = "PleReader: row_bytes must be 1..4096"; return false; }
    if (n_rows > UINT64_MAX / (uint64_t) row_bytes) { err = "PleReader: the table's size does not fit 64 bits"; return false; }
    if (rows == nullptr && n_rows > 0) { err = "PleReader: no table in memory"; return false; }
    Impl& m = *impl_;
    m.mapped_data = rows;
    m.n_rows = n_rows;
    m.row_bytes = row_bytes;
    m.ram_mode = true;
    m.error.clear();
    reset_stats();
    return true;
}

void PleReader::close() {
    Impl& m = *impl_;
    if (m.worker.joinable()) {
        {
            std::lock_guard<std::mutex> lk(m.mu);
            m.stop = true;
            if (!m.queue.empty() && m.error.empty()) m.error = "PleReader: closed before collection";
            m.cancel_queued();                     // unsubmitted work is dropped; in-flight reads still drain
        }
        m.cv_work.notify_all();
        m.file.wake();
        m.worker.join();
    }
    // Outstanding reads must finish before their buffers are released (caller-thread mode, or a worker that
    // stopped on an error).
    if (m.file.is_open()) {
        while (m.free_slots.size() < m.max_inflight) {
            Completion c[64];
            const int n = m.file.wait(c, 64, -1);
            if (n == 0) break;
            for (int i = 0; i < n; ++i)
                if (c[i].tag != DirectFile::WAKE_TAG) m.free_slots.push_back((uint32_t) c[i].tag);
        }
    }
    m.file.close();
    // Collectors may still be spinning or returning from their ticket's wait. Retire the
    // mapping under the same lock as collect(); the last collector recycles its own state.
    std::lock_guard<std::mutex> lk(m.mu);
    m.mapped_data = nullptr;
    m.ram_mode = false;
    m.n_rows = 0;
    DirectFile::free_aligned(m.slab);
    m.slab = nullptr;
    m.queue.clear();
    for (auto& entry : m.tickets) {
        TicketState& ticket = *entry.second;
        ticket.collected = true;
        m.set_ticket_done(ticket);
        ticket.split.clear();
        if (ticket.collectors == 0) m.free_tickets.push_back(&ticket);
    }
    m.tickets.clear();
    m.delayed.clear();
    m.inflight.clear();
    m.free_slots.clear();
    m.max_inflight = 0;   // a later open that fails before its reads are set up has none to drain
    m.cache.init(0);
    m.stop = false;
    m.keep_us = 0;
    m.last_issue_us = m.last_read_us = 0;
}

bool PleReader::is_open() const { return impl_->ram_mode || impl_->file.is_open(); }
uint32_t PleReader::row_bytes() const { return impl_->row_bytes; }
uint64_t PleReader::ram_bytes() const { return impl_->ram_mode ? impl_->n_rows * (uint64_t) impl_->row_bytes : 0; }

void prefetch_mapped_rows(const uint8_t* base, uint64_t n_rows, uint32_t row_bytes, const uint32_t* rows, size_t count) {
    if (base == nullptr || rows == nullptr || row_bytes == 0 || count == 0) return;
    constexpr size_t kBatch = 256;
    const void* addrs[kBatch];
    uint64_t sizes[kBatch];
    size_t m = 0;
    for (size_t i = 0; i < count; ++i) {
        if (rows[i] >= n_rows) continue;
        addrs[m] = base + (uint64_t) rows[i] * row_bytes;
        sizes[m] = row_bytes;
        if (++m == kBatch) {
            platform::advise_willneed(addrs, sizes, m);
            m = 0;
        }
    }
    if (m > 0) platform::advise_willneed(addrs, sizes, m);
}

PleReader::Ticket PleReader::issue(const uint32_t* rows, size_t n, uint8_t* out_raw) {
    Impl& m = *impl_;
    if (m.ram_mode) {
        const uint32_t rb = m.row_bytes;
        for (size_t i = 0; i < n; ++i) {
            uint8_t* dst = out_raw + i * rb;
            if (rows[i] >= m.n_rows) std::memset(dst, 0, rb);
            else std::memcpy(dst, m.mapped_data + (uint64_t) rows[i] * rb, rb);
        }
        std::lock_guard<std::mutex> lk(m.mu);
        const uint32_t id = m.next_ticket_id();
        m.stats.requests += n;
        m.acquire_ticket(id);
        return Ticket{id};
    }
    struct Part {
        uint64_t page;
        size_t sequence;
        Use use;
    };
    struct PagePlan {
        size_t first;
        size_t end;
    };
    SmallVector<Part, 64> parts;
    std::unique_lock<std::mutex> lk(m.mu);
    const uint32_t id = m.next_ticket_id();
    TicketState& ticket = m.acquire_ticket(id);
    const double now = now_us();
    const bool rearm = m.keep_us > 0 && (m.last_issue_us <= 0 || now - m.last_issue_us > m.keep_window_us);
    m.last_issue_us = now;
    const uint32_t rb = m.row_bytes;
    for (size_t i = 0; i < n; ++i) {
        uint8_t* dst = out_raw + i * rb;
        ++m.stats.requests;
        if (rows[i] >= m.n_rows) {
            std::memset(dst, 0, rb);
            continue;
        }
        if (const uint8_t* hit = m.cache.find(rows[i])) {
            std::memcpy(dst, hit, rb);
            ++m.stats.cache_hits;
            continue;
        }
        const uint64_t at = m.table_offset + (uint64_t) rows[i] * rb;
        const uint64_t first = at / PAGE * PAGE;
        const uint32_t in_page = (uint32_t) (at - first);
        const uint32_t head_bytes = std::min(rb, PAGE - in_page);
        parts.push_back(Part{first, parts.size(), Use{rows[i], in_page, dst, head_bytes}});
        if (head_bytes < rb) {
            parts.push_back(Part{first + PAGE, parts.size(), Use{rows[i], 0, dst + head_bytes, rb - head_bytes}});
            ticket.split.emplace_back(rows[i], dst);
        }
    }
    if (parts.size() == 0) {
        lk.unlock();
        if (rearm) m.cv_work.notify_one();   // the keep-alive had lapsed: start it again
        return Ticket{id};
    }
    lk.unlock();
    // Sort and group slices by page; the same plan array also carries the randomized read order.
    std::sort(parts.begin(), parts.end(), [](const Part& a, const Part& b) {
        return a.page != b.page ? a.page < b.page : a.sequence < b.sequence;
    });
    SmallVector<PagePlan, 64> pages;
    for (size_t i = 0; i < parts.size();) {
        size_t end = i + 1;
        while (end < parts.size() && parts[end].page == parts[i].page) ++end;
        pages.push_back(PagePlan{i, end});
        i = end;
    }
    const size_t page_count = pages.size();
    // The reads go out in a pseudo-random order over the whole request: a drive serves scattered pages faster
    // than one ascending sweep, and two adjacent pages read together stall each other. The order depends only
    // on the page count (fixed-seed Fisher-Yates); every row still lands at its own `dst`.
    uint64_t seed = 0x9E3779B97F4A7C15ull;
    for (size_t i = page_count; i > 1; --i) {
        seed += 0x9E3779B97F4A7C15ull;
        uint64_t z = seed;
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        z ^= z >> 31;
        std::swap(pages[i - 1], pages[(size_t) (z % i)]);
    }
    // Planned reads go to the worker in batches while the rest are planned, so the drive starts at once.
    constexpr size_t kBatch = 1024;
    SmallVector<Job, 16> jobs;
    jobs.reserve(std::min(page_count, kBatch));
    bool first_batch = true;
    const uint64_t dedup = parts.size() - page_count;
    auto flush = [&] {
        lk.lock();
        if (first_batch) {
            ticket.pending = (uint32_t) page_count;
            m.stats.dedup_rows += dedup;
        }
        first_batch = false;
        // after a read failed the reader takes no more work: these pages count as done (collect reports it)
        const bool failed = !m.error.empty();
        if (failed) {
            ticket.pending -= std::min<uint32_t>(ticket.pending, (uint32_t) jobs.size());
            if (ticket.pending == 0) m.signal_ticket(ticket);
        } else for (size_t i = 0; i < jobs.size(); ++i) m.queue.push_back(std::move(jobs[i]));
        const bool any = !failed && !jobs.empty();
        jobs.clear();
        lk.unlock();
        if (any) {
            m.cv_work.notify_one();
            m.file.wake();                         // in case the worker is blocked in the port
        }
    };
    for (size_t p = 0; p < page_count; ++p) {
        if (jobs.size() == kBatch) flush();
        const PagePlan plan = pages[p];
        Job j;
        j.ticket = id;
        j.offset = parts[plan.first].page;
        for (size_t i = plan.first; i < plan.end; ++i) j.uses.push_back(parts[i].use);
        jobs.push_back(std::move(j));
    }
    flush();
    return Ticket{id};
}

bool PleReader::ready(Ticket t) const {
    Impl& m = *impl_;
    std::lock_guard<std::mutex> lk(m.mu);
    const auto it = m.tickets.find(t.id);
    return it == m.tickets.end() || it->second->pending == 0 || !m.error.empty();
}

bool PleReader::collect(Ticket t, std::string& err) {
    Impl& m = *impl_;
    const double start = now_us();
    std::unique_lock<std::mutex> lk(m.mu);
    auto it = m.tickets.find(t.id);
    if (it == m.tickets.end()) { err = "PleReader: unknown ticket"; return false; }
    TicketState& ticket = *it->second;
    ++ticket.collectors;
    const auto done = [&] {
        return ticket.pending == 0 || ticket.collected;
    };
    // Spin before sleeping: a decode ticket completes within a few page reads, and a thread woken from the
    // condition variable resumes late and often on another core. The lock is only taken when the worker signals.
    if (!done()) {
        core::SpinWait spin;
        lk.unlock();
        while (!ticket.completed.load(std::memory_order_acquire) && now_us() - start < COLLECT_SPIN_US) spin();
        lk.lock();
        ticket.done.wait(lk, done);
    }
    if (ticket.collected) {
        err = "PleReader: unknown ticket";
        m.release_collector(ticket);
        return false;
    }
    ticket.collected = true;
    m.tickets.erase(t.id);
    if (!m.error.empty()) {   // the ticket's reads are done: it goes, as on success
        err = m.error;
        m.release_collector(ticket);
        return false;
    }
    for (const auto& [row, dst] : ticket.split) m.cache.insert(row, dst);
    m.stats.wait_us += now_us() - start;
    m.release_collector(ticket);
    return true;
}

void PleReader::set_keepalive(double period_ms, double window_s) {
    Impl& m = *impl_;
    if (m.ram_mode) return;
    {
        std::lock_guard<std::mutex> lk(m.mu);
        m.keep_us = period_ms > 0 ? period_ms * 1000.0 : 0.0;
        m.keep_window_us = window_s > 0 ? window_s * 1e6 : 0.0;
        // The window starts now, so the first request after load finds the SSD awake too.
        if (m.keep_us > 0 && m.last_issue_us <= 0) m.last_issue_us = now_us();
    }
    m.cv_work.notify_all();
}

void PleReader::rearm_keepalive() {
    Impl& m = *impl_;
    if (m.ram_mode) return;
    {
        std::lock_guard<std::mutex> lk(m.mu);
        if (m.keep_us > 0) m.last_issue_us = now_us();
    }
    m.cv_work.notify_all();
}

void PleReader::set_injected_delay_us(double delay_us) {
    std::lock_guard<std::mutex> lk(impl_->mu);
    impl_->delay_us = delay_us < 0 ? 0 : delay_us;
}
const ReaderStats& PleReader::stats() const { return impl_->stats; }
ReaderStats PleReader::snapshot() const {
    Impl& m = *impl_;
    std::lock_guard<std::mutex> lk(m.mu);
    return m.stats;
}
void PleReader::reset_stats() {
    Impl& m = *impl_;
    std::lock_guard<std::mutex> lk(m.mu);          // the worker may be counting a keep-alive read
    m.stats = ReaderStats{};
    m.ring_pos = 0;
}
uint64_t PleReader::cache_capacity() const { return impl_->cache.sets * WAYS; }
uint64_t PleReader::cache_size() const {
    std::lock_guard<std::mutex> lock(impl_->mu);
    return impl_->cache.used;
}

}  // namespace basalt::ngram
