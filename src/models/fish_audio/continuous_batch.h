#pragma once

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <deque>
#include <exception>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <thread>
#include <utility>
#include <vector>

namespace engine::models::fish_audio::detail {

// A single owner advances the shared AR graphs one step at a time. The
// calling threads decode PCM and write HTTP responses outside the lock.
// The pool holds a lease on each caller until run() returns or throws.
template<class Input, class Frame>
class ContinuousBatch {
public:
    struct Lane {
        Input input;
        bool first = true;
        bool last = false;
        std::optional<Frame> output;
        explicit Lane(Input value) : input(std::move(value)) {}
    };
    using Step = std::function<void(const std::vector<Lane *> &)>;

    ContinuousBatch(size_t width, std::chrono::milliseconds wait, Step step)
        : lanes_(width), wait_(wait), step_(std::move(step)) {
        if (!width || !step_ || wait.count() < 0) throw std::invalid_argument("invalid continuous batch");
        worker_ = std::thread([this] { work(); });
    }

    ~ContinuousBatch() {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            stopping_ = true;
        }
        wake_.notify_all();
        worker_.join();
    }

    void run(Input input, const std::function<void(const Frame &)> & consume) {
        auto job = std::make_shared<Job>(std::move(input));
        std::unique_lock<std::mutex> lock(mutex_);
        pending_.push_back(job);
        wake_.notify_one();
        for (;;) {
            job->ready.wait(lock, [&] { return job->done || !job->frames.empty(); });
            if (job->error) std::rethrow_exception(job->error);
            if (job->frames.empty()) return;
            auto frame = std::move(job->frames.front());
            job->frames.pop_front();
            wake_.notify_one();
            lock.unlock();
            try {
                consume(frame);
            } catch (...) {
                // Socket failure or codec exception. The owner never retains
                // a reference to this caller, its codec or its event sink.
                lock.lock();
                job->cancelled = true;
                wake_.notify_one();
                throw;
            }
            lock.lock();
        }
    }

private:
    struct Job {
        explicit Job(Input input) : lane(std::move(input)) {}
        Lane lane; // accessed exclusively by the worker
        std::deque<Frame> frames;
        std::condition_variable ready;
        std::exception_ptr error;
        bool done = false;
        bool cancelled = false;
    };

    void work() {
        std::vector<Lane *> turn(lanes_.size());
        std::unique_lock<std::mutex> lock(mutex_);
        while (!stopping_) {
            for (auto & job : lanes_) {
                if (job && job->cancelled) job.reset();
            }
            const bool idle = std::none_of(lanes_.begin(), lanes_.end(), [](const auto & job) { return !!job; });
            if (idle && !pending_.empty() && wait_.count() > 0) {
                // Never hold up an existing stream to coalesce new arrivals.
                wake_.wait_for(lock, wait_, [&] { return stopping_ || pending_.size() >= lanes_.size(); });
                if (stopping_) break;
            }
            bool runnable = false;
            for (size_t i = 0; i < lanes_.size(); ++i) {
                auto & job = lanes_[i];
                if (!job && !pending_.empty()) {
                    job = std::move(pending_.front());
                    pending_.pop_front();
                }
                // Pause only the lagging lane. Its KV cursor must not advance.
                turn[i] = job && job->frames.size() < kFrameLimit ? &job->lane : nullptr;
                runnable |= turn[i] != nullptr;
            }
            if (!runnable) {
                wake_.wait(lock);
                continue;
            }
            lock.unlock();
            std::exception_ptr error;
            try {
                step_(turn);
            } catch (...) {
                error = std::current_exception();
            }
            lock.lock();
            for (size_t i = 0; i < lanes_.size(); ++i) {
                auto & job = lanes_[i];
                if (!job || (!turn[i] && !error)) continue;
                // A shared graph failure invalidates even paused KV lanes.
                auto & lane = job->lane;
                if (!error && !job->cancelled && lane.output) {
                    job->frames.push_back(std::move(*lane.output));
                }
                lane.output.reset();
                lane.first = false;
                job->error = error;
                job->done = error || lane.last;
                job->ready.notify_one();
                if (job->done || job->cancelled) job.reset();
            }
        }
    }

    static constexpr size_t kFrameLimit = 8;
    std::vector<std::shared_ptr<Job>> lanes_;
    std::deque<std::shared_ptr<Job>> pending_;
    std::chrono::milliseconds wait_;
    Step step_;
    std::mutex mutex_;
    std::condition_variable wake_;
    bool stopping_ = false;
    std::thread worker_;
};

} // namespace engine::models::fish_audio::detail
