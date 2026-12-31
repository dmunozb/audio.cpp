// Check late admission, disconnected sinks and reuse with a real CUDA GGUF.
#include "engine/framework/runtime/registry.h"
#include "engine/framework/runtime/session_pool.h"

#include <chrono>
#include <cmath>
#include <future>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
namespace rt = engine::runtime;
using namespace std::chrono_literals;
struct Disconnect {};

void synthesize(rt::VoiceTaskSessionPool & pool, size_t slot, const std::string & text,
                const std::function<void()> & first = {}) {
    auto * stream = pool.get<rt::IStreamingVoiceTaskSession>(slot);
    if (!stream) throw std::runtime_error("missing streaming interface");
    rt::TaskRequest request;
    request.text_input = rt::Transcript{text, ""};
    request.options["seed"] = std::to_string(29 + slot);
    request.options["max_new_tokens"] = "256";
    stream->prepare(rt::build_preparation_request(request));
    std::vector<float> samples;
    stream->set_stream_event_sink([&](const rt::StreamEvent & event) {
        if (!event.audio_output || event.audio_output->samples.empty()) return;
        if (samples.empty() && first) first();
        const auto & delta = event.audio_output->samples;
        samples.insert(samples.end(), delta.begin(), delta.end());
    });
    try {
        stream->start_stream(request);
    } catch (...) {
        stream->set_stream_event_sink({});
        throw;
    }
    stream->set_stream_event_sink({});
    auto result = stream->finalize();
    if (!result.audio_output || samples.empty() || samples != result.audio_output->samples) {
        throw std::runtime_error("streamed samples differ from the final result");
    }
    double energy = 0;
    for (float x : samples) energy += static_cast<double>(x) * x;
    if (!std::isfinite(energy) || energy < 1e-9) throw std::runtime_error("invalid audio");
}
} // namespace

int main(int argc, char ** argv) {
    try {
        if (argc != 2) throw std::runtime_error("expected a Fish Audio GGUF path");
        rt::ModelLoadRequest load;
        load.family_hint = "fish_audio";
        load.model_path = argv[1];
        auto registry = rt::make_default_registry();
        auto model = registry.load(load);
        rt::SessionOptions options;
        options.backend.type = engine::core::BackendType::Cuda;
        options.backend.device = 0;
        options.options["fish_audio.batch_size"] = "2";
        auto primary = model->create_task_session({rt::VoiceTaskKind::Tts, rt::RunMode::Streaming}, options);
        rt::VoiceTaskSessionPool pool(std::move(primary), 2);
        if (pool.capacity() != 2) throw std::runtime_error("expected two streaming slots");

        std::promise<void> started, resume;
        auto gate = resume.get_future();
        auto long_job = std::async(std::launch::async, [&] {
            synthesize(pool, 0, "A gentle wind came through the trees as we walked home from the station.", [&] {
                started.set_value();
                if (gate.wait_for(60s) != std::future_status::ready) throw std::runtime_error("peer stalled");
            });
        });
        if (started.get_future().wait_for(60s) != std::future_status::ready) {
            long_job.get();
            throw std::runtime_error("missing first frame");
        }
        try {
            synthesize(pool, 1, "This request will be interrupted.", [] { throw Disconnect{}; });
            throw std::runtime_error("disconnect was swallowed");
        } catch (const Disconnect &) {}
        synthesize(pool, 1, "This is a new request.");
        resume.set_value();
        long_job.get();
        synthesize(pool, 0, "Ready again.");
        std::cout << "Fish streaming pool checks passed\n";
    } catch (const std::exception & error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
