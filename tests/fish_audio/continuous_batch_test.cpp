// Deterministic scheduling checks. No model, GPU or HTTP server required.
#include "../../src/models/fish_audio/continuous_batch.h"

#include <atomic>
#include <chrono>
#include <future>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace {
using namespace std::chrono_literals;
struct Request {
    int id;
    int count;
};
using Batch = engine::models::fish_audio::detail::ContinuousBatch<Request, int>;

void check(bool condition) {
    if (!condition) throw std::runtime_error("unexpected stream state");
}

// The counter is attached to a physical lane. Verify that reuse starts
// from zero and that a paused lane resumes at exactly the next frame.
struct Driver {
    int cursor[4]{};
    int owner[4]{};
    std::atomic<int> peak{0};

    void operator()(const std::vector<Batch::Lane *> & turn) {
        int active = 0;
        for (size_t i = 0; i < turn.size(); ++i) {
            auto * row = turn[i];
            if (!row) continue;
            ++active;
            if (row->input.id == -1) throw std::runtime_error("device failure");
            if (row->first) {
                owner[i] = row->input.id;
                cursor[i] = 0;
            }
            check(owner[i] == row->input.id);
            row->output = 1000 * owner[i] + cursor[i]++;
            row->last = cursor[i] == row->input.count;
        }
        peak = std::max(active, peak.load());
    }
};

void collect(Batch & batch, int id, int count) {
    int next = 0;
    batch.run({id, count}, [&](int frame) { check(frame == 1000 * id + next++); });
    check(next == count);
}

void admission_and_backpressure() {
    Driver driver;
    Batch batch(2, 0ms, std::ref(driver));
    std::promise<void> started, resume;
    auto gate = resume.get_future();
    auto slow = std::async(std::launch::async, [&] {
        int next = 0;
        batch.run({1, 50}, [&](int value) {
            check(value == 1000 + next++);
            if (next == 1) {
                started.set_value();
                check(gate.wait_for(5s) == std::future_status::ready);
            }
        });
        check(next == 50);
    });
    check(started.get_future().wait_for(5s) == std::future_status::ready);
    // The first consumer is blocked with a bounded queue. These new
    // requests must finish before it can make progress again.
    collect(batch, 2, 13);
    bool disconnected = false;
    try {
        batch.run({3, 50}, [](int) { throw std::runtime_error("socket closed"); });
    } catch (const std::runtime_error & ex) {
        disconnected = std::string(ex.what()) == "socket closed";
    }
    check(disconnected);
    collect(batch, 4, 11);
    resume.set_value();
    slow.get();
}

void overlapping_clients(int width) {
    Driver driver;
    Batch batch(width, 100ms, std::ref(driver));
    std::vector<std::future<void>> jobs;
    for (int i = 0; i < width * 3; ++i) {
        jobs.push_back(std::async(std::launch::async, [&, i] { collect(batch, i, 30 + i); }));
    }
    for (auto & job : jobs) job.get();
    check(driver.peak == width);
}

void failure_and_recovery() {
    Driver driver;
    Batch batch(2, 0ms, std::ref(driver));
    bool failed = false;
    try {
        collect(batch, -1, 3);
    } catch (const std::runtime_error & e) {
        failed = std::string(e.what()) == "device failure";
    }
    check(failed);
    collect(batch, 7, 15);
}
} // namespace

int main() {
    admission_and_backpressure();
    for (int width : {2, 3, 4}) overlapping_clients(width);
    failure_and_recovery();
    std::cout << "Fish streaming scheduler checks passed\n";
}
