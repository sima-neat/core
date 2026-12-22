#include "pipeline/EncodedSampleUtil.h"
#include "pipeline/ErrorCodes.h"
#include "pipeline/Graph.h"
#include "pipeline/NeatError.h"
#include "pipeline/TensorAdapters.h"
#include "pipeline/internal/CapsStringUtil.h"
#include "pipeline/internal/HolderLoanGate.h"
#include "pipeline/internal/InputStream.h"
#include "pipeline/internal/InputStreamUtil.h"
#include "pipeline/internal/SampleUtil.h"
#include "pipeline/runtime/RunCore.h"
#include "pipeline/runtime/RunInternal.h"
#include "gst/GstInit.h"
#include "nodes/common/Output.h"
#include "nodes/io/Input.h"
#include "test_utils.h"
#include "support/legacy_input_memory_policy.h"

#include <gst/app/gstappsink.h>
#include <gst/app/gstappsrc.h>
#include <gst/gst.h>
#include <gst/video/video.h>

#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <future>
#include <iostream>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

namespace {

struct GstSampleUnref {
  void operator()(GstSample* sample) const {
    if (sample) {
      gst_sample_unref(sample);
    }
  }
};

using GstSamplePtr = std::unique_ptr<GstSample, GstSampleUnref>;

GstSamplePtr make_gst_encoded_sample(const std::string& caps_string,
                                     const std::vector<uint8_t>& bytes,
                                     GstAllocator* allocator = nullptr,
                                     GstAllocationParams* params = nullptr) {
  GstBuffer* buffer = gst_buffer_new_allocate(allocator, bytes.size(), params);
  require(buffer != nullptr, "failed to allocate encoded GstBuffer");

  GstMapInfo map{};
  require(gst_buffer_map(buffer, &map, GST_MAP_WRITE), "failed to map encoded GstBuffer");
  std::memcpy(map.data, bytes.data(), bytes.size());
  gst_buffer_unmap(buffer, &map);

  GstCaps* caps = gst_caps_from_string(caps_string.c_str());
  require(caps != nullptr, "failed to parse encoded caps");

  GstSample* sample = gst_sample_new(buffer, caps, nullptr, nullptr);
  gst_caps_unref(caps);
  gst_buffer_unref(buffer);
  require(sample != nullptr, "failed to allocate encoded GstSample");
  return GstSamplePtr(sample);
}

simaai::neat::Sample sample_from_gst_encoded(GstSample* gst_sample, const std::string& caps_string,
                                             std::string media_type = "video/x-h264") {
  simaai::neat::Sample sample;
  sample.kind = simaai::neat::SampleKind::TensorSet;
  sample.payload_type = simaai::neat::PayloadType::Encoded;
  sample.media_type = std::move(media_type);
  sample.caps_string = caps_string;
  sample.tensors = simaai::neat::TensorList{simaai::neat::from_gst_sample(gst_sample)};
  return sample;
}

void require_encoded_holder_sample(const simaai::neat::Sample& sample,
                                   simaai::neat::EncodedSpec::Codec codec, const char* where) {
  require(sample.tensors.size() == 1U, std::string(where) + ": expected one tensor");
  const auto& tensor = sample.tensors.front();
  require(tensor.semantic.encoded.has_value(), std::string(where) + ": missing encoded semantic");
  require(tensor.semantic.encoded->codec == codec, std::string(where) + ": codec mismatch");
  require(tensor.storage != nullptr, std::string(where) + ": missing storage");
  require(tensor.storage->kind == simaai::neat::StorageKind::GstSample,
          std::string(where) + ": expected GstSample storage");
  require(tensor.storage->holder != nullptr, std::string(where) + ": missing holder");
}

struct EncodedHeader {
  GstClockTime pts;
  GstClockTime dts;
  GstClockTime duration;
};

using GstElementPtr = std::unique_ptr<GstElement, decltype(&gst_object_unref)>;

struct ScopedEnv {
  const char* key;
  std::optional<std::string> previous;
  ScopedEnv(const char* name, const char* value) : key(name) {
    if (const char* old = std::getenv(key))
      previous = old;
    require((value ? setenv(key, value, 1) : unsetenv(key)) == 0, "could not set test environment");
  }
  ~ScopedEnv() {
    if (previous)
      setenv(key, previous->c_str(), 1);
    else
      unsetenv(key);
  }
};

struct InputTimestampFixture {
  GstElementPtr pipeline{nullptr, gst_object_unref};
  GstElementPtr src{nullptr, gst_object_unref};
  GstElementPtr sink{nullptr, gst_object_unref};
  simaai::neat::InputStream stream;

  InputTimestampFixture(const simaai::neat::SampleSpec& spec,
                        const simaai::neat::InputOptions& source_options,
                        const simaai::neat::InputStreamOptions& stream_options,
                        bool source_timestamps, bool start_paused = false, bool live = true) {
    using namespace simaai::neat;
    // No codec element: the raw sink observes exactly the header the source sends. A non-live
    // source prerolls the sink with its first buffer before the pipeline has a clock.
    const std::string launch =
        std::string("appsrc name=source format=time is-live=") + (live ? "true" : "false") +
        " ! appsink name=sink sync=false enable-last-sample=false" + (live ? " async=false" : "");
    pipeline.reset(gst_parse_launch(launch.c_str(), nullptr));
    require(bool(pipeline), "could not create timestamp fixture");
    src.reset(gst_bin_get_by_name(GST_BIN(pipeline.get()), "source"));
    sink.reset(gst_bin_get_by_name(GST_BIN(pipeline.get()), "sink"));
    require(src && sink, "timestamp fixture endpoints missing");
    g_object_set(src.get(), "do-timestamp", gboolean(source_timestamps), "block",
                 gboolean(source_options.block), nullptr);
    GstCaps* gst_caps = source_options.caps_override.empty()
                            ? caps_from_spec(spec)
                            : gst_caps_from_string(source_options.caps_override.c_str());
    require(gst_caps != nullptr, "fixture caps missing");
    gst_app_src_set_caps(GST_APP_SRC(src.get()), gst_caps);
    gst_caps_unref(gst_caps);
    const auto stop_fixture = [](GstElement* element) {
      gst_element_set_state(element, GST_STATE_NULL);
    };
    std::unique_ptr<GstElement, decltype(stop_fixture)> running(pipeline.get(), stop_fixture);
    if (live) {
      set_state(start_paused ? GST_STATE_PAUSED : GST_STATE_PLAYING);
    } else {
      require(gst_element_set_state(pipeline.get(), GST_STATE_PLAYING) == GST_STATE_CHANGE_ASYNC,
              "non-live timestamp fixture did not wait for preroll");
    }
    stream = InputStream::create(
        GST_ELEMENT(gst_object_ref(pipeline.get())), GST_ELEMENT(gst_object_ref(src.get())),
        GST_ELEMENT(gst_object_ref(sink.get())), spec, source_options, stream_options, {}, nullptr);
    running.release(); // InputStream now owns shutdown.
  }

  void set_state(GstState target) {
    require(gst_element_set_state(pipeline.get(), target) != GST_STATE_CHANGE_FAILURE,
            "could not start timestamp fixture");
    GstState state = GST_STATE_NULL;
    const auto result = gst_element_get_state(pipeline.get(), &state, nullptr, GST_SECOND);
    require((result == GST_STATE_CHANGE_SUCCESS || result == GST_STATE_CHANGE_NO_PREROLL) &&
                state == target,
            "timestamp fixture did not reach target state");
  }

  GstSamplePtr pull() {
    GstSamplePtr pulled(gst_app_sink_try_pull_sample(GST_APP_SINK(sink.get()), GST_SECOND));
    require(bool(pulled), "timestamp fixture did not produce output");
    return pulled;
  }

  void finish() {
    require(gst_app_src_end_of_stream(GST_APP_SRC(src.get())) == GST_FLOW_OK,
            "could not end timestamp fixture");
    GstSamplePtr extra(gst_app_sink_try_pull_sample(GST_APP_SINK(sink.get()), GST_SECOND));
    require(!extra && gst_app_sink_is_eos(GST_APP_SINK(sink.get())),
            "timestamp fixture did not drain to EOS");
    stream.close();
  }
};

struct EncodedTimestampFixture : InputTimestampFixture {
  EncodedTimestampFixture(const std::string& caps, const std::vector<uint8_t>& bytes,
                          bool source_timestamps, bool request_timestamps, bool copy_input,
                          bool start_paused = false, bool live = true)
      : InputTimestampFixture(
            simaai::neat::derive_sample_spec_or_throw(
                simaai::neat::make_encoded_sample(bytes, caps)),
            [&] {
              using namespace simaai::neat;
              InputOptions options;
              options.payload_type = PayloadType::Encoded;
              options.format = FormatTag::H264;
              options.caps_override = caps;
              options.memory_policy = sima_test::legacy_input_policy::SystemMemory;
              options.do_timestamp = request_timestamps;
              options.block = !copy_input;
              return options;
            }(),
            simaai::neat::InputStreamOptions{.copy_input = copy_input}, source_timestamps,
            start_paused, live) {}
};

// Holds buffers on the input's source pad before the input's own probe sees them (blocking probes
// run before data probes). Buffer i (from 0) waits until open() has let more than i through.
class BufferGate {
public:
  explicit BufferGate(GstElement* appsrc)
      : appsrc_(appsrc), pad_(gst_element_get_static_pad(appsrc, "src")) {
    require(pad_ != nullptr, "input source pad missing");
    // The probe owns its state: removing it does not wait for a callback that is still running.
    using Shared = std::shared_ptr<State>;
    probe_ = gst_pad_add_probe(
        pad_, static_cast<GstPadProbeType>(GST_PAD_PROBE_TYPE_BUFFER | GST_PAD_PROBE_TYPE_BLOCK),
        +[](GstPad*, GstPadProbeInfo*, gpointer data) -> GstPadProbeReturn {
          auto& state = **static_cast<Shared*>(data);
          std::unique_lock lock(state.mu);
          const int index = state.arrived++;
          state.cv.notify_all();
          if (!state.cv.wait_for(lock, std::chrono::seconds(10),
                                 [&] { return state.opened > index; }))
            state.timed_out = true;
          return GST_PAD_PROBE_PASS;
        },
        new Shared(state_), [](gpointer data) { delete static_cast<Shared*>(data); });
    require(probe_ != 0, "could not hold input buffers");
  }
  BufferGate(const BufferGate&) = delete;
  BufferGate& operator=(const BufferGate&) = delete;
  ~BufferGate() {
    release(std::numeric_limits<int>::max());
    gst_pad_remove_probe(pad_, probe_);
    gst_object_unref(pad_);
  }

  void open(int count) {
    require(!release(count), "a buffer was let through the gate after waiting 10 s");
  }

  // Bounded wait until buffer `index` waits at the gate and `queued` more wait inside appsrc.
  void wait_until_queued(int index, guint64 queued) {
    using namespace std::chrono_literals;
    guint64 level = 0;
    int arrived = 0;
    const auto deadline = std::chrono::steady_clock::now() + 10s;
    while (true) {
      g_object_get(appsrc_, "current-level-buffers", &level, nullptr);
      {
        std::lock_guard lock(state_->mu);
        arrived = state_->arrived;
      }
      if ((arrived == index + 1 && level == queued) || std::chrono::steady_clock::now() > deadline)
        break;
      std::this_thread::sleep_for(1ms);
    }
    require(arrived == index + 1 && level == queued,
            "input frames did not reach the gate and the appsrc queue: arrived=" +
                std::to_string(arrived) + ", expected " + std::to_string(index + 1) +
                ", queued=" + std::to_string(level) + ", expected " + std::to_string(queued));
  }

private:
  struct State {
    std::mutex mu;
    std::condition_variable cv;
    int arrived = 0;
    int opened = 0;
    bool timed_out = false;
  };

  // Lets `count` buffers through; returns whether a waiting buffer timed out before.
  bool release(int count) {
    std::lock_guard lock(state_->mu);
    state_->opened = count;
    state_->cv.notify_all();
    return state_->timed_out;
  }

  GstElement* appsrc_;
  GstPad* pad_;
  gulong probe_ = 0;
  std::shared_ptr<State> state_ = std::make_shared<State>();
};

void require_no_running_time(GstElement* appsrc) {
  require(!GST_CLOCK_TIME_IS_VALID(gst_element_get_current_running_time(appsrc)),
          "non-live input has running time before its sink prerolled");
}

void require_playing(GstElement* pipeline) {
  GstState state = GST_STATE_NULL;
  require(gst_element_get_state(pipeline, &state, nullptr, 10 * GST_SECOND) ==
                  GST_STATE_CHANGE_SUCCESS &&
              state == GST_STATE_PLAYING,
          "non-live fixture did not start playing after preroll");
}

void check_raw_source_timestamp_headers() {
  using namespace simaai::neat;
  auto make_frame = [](int width = 16) {
    return sample_from_tensors(TensorList{
        make_color_tensor(width, 16, ImageSpec::PixelFormat::RGB, static_cast<uint8_t>(width))});
  };
  InputOptions input;
  input.payload_type = PayloadType::Image;
  input.format = FormatTag::RGB;
  input.memory_policy = sima_test::legacy_input_policy::SystemMemory;
  const auto raw_spec = derive_sample_spec_or_throw(make_frame());
  require(raw_spec.kind == SampleMediaKind::RawVideo, "fixture did not select raw video ingress");
  InputStreamOptions options;
  options.copy_input = true;
  options.stability_frames = 2;
  options.dynamic_capability = InputStreamOptions::DynamicCapability::FullyDynamic;
  InputTimestampFixture fixture(raw_spec, input, options, true);

  auto timed = make_frame();
  timed.pts_ns = 0;
  timed.duration_ns = 79;
  require(fixture.stream.try_push_message(timed), "raw PTS-only input was refused");
  auto pulled = fixture.pull();
  auto* buffer = gst_sample_get_buffer(pulled.get());
  require(buffer != nullptr, "raw PTS-only output missing buffer");
  require(GST_BUFFER_PTS(buffer) == 0 && !GST_CLOCK_TIME_IS_VALID(GST_BUFFER_DTS(buffer)) &&
              GST_BUFFER_DURATION(buffer) == 79,
          "raw PTS-only transport changed header: PTS=" + std::to_string(GST_BUFFER_PTS(buffer)) +
              " DTS=" + std::to_string(GST_BUFFER_DTS(buffer)));
  require(timed.pts_ns == 0 && timed.dts_ns == -1, "raw push mutated caller timing");

  auto push_untimed = [](InputTimestampFixture& stream, const Sample& frame) {
    const auto before = gst_element_get_current_running_time(stream.src.get());
    require(stream.stream.try_push_message(frame), "untimed raw input was refused");
    const auto after = gst_element_get_current_running_time(stream.src.get());
    auto output = stream.pull();
    auto* header = gst_sample_get_buffer(output.get());
    require(header && GST_CLOCK_TIME_IS_VALID(before) && GST_CLOCK_TIME_IS_VALID(after) &&
                GST_BUFFER_PTS(header) == GST_BUFFER_DTS(header) &&
                GST_BUFFER_PTS(header) >= before && GST_BUFFER_PTS(header) <= after,
            "untimed raw header was not stamped at submission");
    return GST_BUFFER_PTS(header);
  };
  (void)push_untimed(fixture, make_frame());

  const auto larger = make_frame(20);
  require(fixture.stream.try_push_message(larger), "pending raw input was refused");
  GstSamplePtr premature(gst_app_sink_try_pull_sample(GST_APP_SINK(fixture.sink.get()), 0));
  require(!premature && fixture.stream.stats().renegotiations == 0,
          "raw stability gate submitted before accepting the new geometry");
  (void)push_untimed(fixture, larger);
  require(fixture.stream.stats().renegotiations == 1, "raw fixture did not exercise pending flush");
  fixture.finish();

  options.reuse_input_buffer = true;
  InputTimestampFixture reuse(raw_spec, input, options, true);
  const auto first = push_untimed(reuse, make_frame());
  const auto second = push_untimed(reuse, make_frame());
  require(second > first, "reused raw buffer carried the previous push's timestamp");
  require(reuse.stream.try_push_message(timed), "reused raw PTS-only input was refused");
  {
    auto out = reuse.pull();
    auto* header = gst_sample_get_buffer(out.get());
    require(header && GST_BUFFER_PTS(header) == 0 &&
                !GST_CLOCK_TIME_IS_VALID(GST_BUFFER_DTS(header)),
            "reused raw PTS-only input carried earlier automatic DTS");
  }
  require(push_untimed(reuse, make_frame()) > second,
          "reused raw buffer carried an explicit timestamp into an untimed push");

  auto dts_only = make_frame();
  dts_only.dts_ns = 41;
  require(reuse.stream.try_push_message(dts_only), "reused raw DTS-only input was refused");
  {
    auto out = reuse.pull();
    auto* header = gst_sample_get_buffer(out.get());
    require(header && GST_BUFFER_DTS(header) == 41, "reused raw DTS-only input lost its DTS");
  }
  require(reuse.stream.try_push_message(timed), "second reused raw PTS-only input was refused");
  {
    auto out = reuse.pull();
    auto* header = gst_sample_get_buffer(out.get());
    require(header && GST_BUFFER_PTS(header) == 0 &&
                !GST_CLOCK_TIME_IS_VALID(GST_BUFFER_DTS(header)),
            "reused raw PTS-only input carried explicit DTS from the previous push");
  }
  reuse.finish();

  InputStreamOptions retained_options;
  InputTimestampFixture retained(raw_spec, input, retained_options, true);
  auto retained_tensor = from_gst_sample(pulled.get());
  require(retained_tensor.storage && retained_tensor.storage->holder,
          "raw hold fixture did not retain the input");
  require(retained.stream.try_push_holder(retained_tensor.storage->holder),
          "retained raw PTS-only input was refused");
  {
    auto out = retained.pull();
    auto* header = gst_sample_get_buffer(out.get());
    require(header && GST_BUFFER_PTS(header) == 0 &&
                !GST_CLOCK_TIME_IS_VALID(GST_BUFFER_DTS(header)) &&
                gst_buffer_peek_memory(header, 0) == gst_buffer_peek_memory(buffer, 0),
            "retained raw transport lost timing or replaced shareable memory");
    require(GST_BUFFER_PTS(buffer) == 0 && !GST_CLOCK_TIME_IS_VALID(GST_BUFFER_DTS(buffer)),
            "retained raw push mutated caller timing");
  }
  retained.finish();
}

void check_failed_raw_buffer_handoff() {
  using namespace simaai::neat;
  auto finalized = std::make_shared<std::promise<void>>();
  auto released = finalized->get_future();
  {
    const std::string caps = "video/x-raw,format=RGB,width=16,height=16";
    const auto holder = make_gst_encoded_sample(caps, std::vector<uint8_t>(16 * 16 * 3, 0x5a));
    auto* original = gst_sample_get_buffer(holder.get());
    require(original && gst_buffer_add_video_meta(original, GST_VIDEO_FRAME_FLAG_NONE,
                                                  GST_VIDEO_FORMAT_RGB, 16, 16),
            "could not prepare raw holder buffer");
    const auto frame = sample_from_tensors(TensorList{from_gst_sample(holder.get())});
    const auto spec = derive_sample_spec_or_throw(frame);
    require(spec.kind == SampleMediaKind::RawVideo, "failed-push fixture is not raw video");
    auto* memory = gst_buffer_peek_memory(original, 0);
    gst_mini_object_weak_ref(
        GST_MINI_OBJECT_CAST(memory),
        [](gpointer data, GstMiniObject*) {
          std::unique_ptr<std::shared_ptr<std::promise<void>>> done(
              static_cast<std::shared_ptr<std::promise<void>>*>(data));
          (*done)->set_value();
        },
        new std::shared_ptr<std::promise<void>>(finalized));

    InputOptions input;
    input.payload_type = PayloadType::Image;
    input.format = FormatTag::RGB;
    input.memory_policy = sima_test::legacy_input_policy::SystemMemory;
    InputTimestampFixture fixture(spec, input, InputStreamOptions{}, true);
    require(GST_CLOCK_TIME_IS_VALID(gst_element_get_current_running_time(fixture.src.get())),
            "raw failure fixture clock unavailable");
    require(gst_app_src_end_of_stream(GST_APP_SRC(fixture.src.get())) == GST_FLOW_OK,
            "could not trigger raw buffer handoff refusal");
    require(!fixture.stream.try_push_message(frame), "raw holder push after EOS reported success");
    require(released.wait_for(std::chrono::seconds(0)) == std::future_status::timeout &&
                gst_buffer_peek_memory(original, 0) == memory &&
                !GST_CLOCK_TIME_IS_VALID(GST_BUFFER_PTS(original)) &&
                !GST_CLOCK_TIME_IS_VALID(GST_BUFFER_DTS(original)),
            "failed raw buffer handoff released or mutated the retained original");
    fixture.stream.close();
  }
  // Raw metadata views release their parent through the deferred buffer releaser.
  require(released.wait_for(std::chrono::seconds(1)) == std::future_status::ready,
          "failed raw buffer handoff retained the shared payload");
}

void check_tensor_push_before_clock() {
  using namespace simaai::neat;
  Sample frame;
  frame.kind = SampleKind::Tensor;
  frame.tensor = Tensor::from_vector(std::vector<uint8_t>{2, 3, 5, 7}, {4}, TensorMemory::CPU);
  const auto spec =
      derive_sample_spec_or_throw(pipeline_internal::canonicalize_tensor_transport_sample(frame));
  require(spec.kind == SampleMediaKind::Tensor, "no-clock fixture is not numerical tensor ingress");
  InputOptions input;
  input.payload_type = PayloadType::Tensor;
  input.format = FormatTag::UINT8;
  input.memory_policy = sima_test::legacy_input_policy::SystemMemory;
  InputStreamOptions options;
  options.copy_input = true;
  InputTimestampFixture fixture(spec, input, options, true, /*start_paused=*/true);
  require(!GST_CLOCK_TIME_IS_VALID(gst_element_get_current_running_time(fixture.src.get())),
          "paused tensor fixture already has running time");
  for (int i = 0; i < 2; ++i)
    require(fixture.stream.try_push_message(frame), "tensor push before clock was refused");
  fixture.set_state(GST_STATE_PLAYING);
  for (int i = 0; i < 2; ++i) {
    const auto output = fixture.pull();
    auto* header = gst_sample_get_buffer(output.get());
    require(header &&
                (!GST_CLOCK_TIME_IS_VALID(GST_BUFFER_PTS(header)) ||
                 (i == 0 && GST_BUFFER_PTS(header) == 0)) &&
                (!GST_CLOCK_TIME_IS_VALID(GST_BUFFER_DTS(header)) ||
                 (i == 0 && GST_BUFFER_DTS(header) == 0)),
            "tensor ingress invented a running-time stamp for a buffer submitted before the clock");
  }
  fixture.finish();
}

struct CountingAllocator {
  GstAllocator parent;
};
struct CountingAllocatorClass {
  GstAllocatorClass parent;
};
struct CountedMemory {
  GstMemory base;
  std::uint8_t* bytes;
};

G_DEFINE_TYPE(CountingAllocator, counting_allocator, GST_TYPE_ALLOCATOR)

void counting_allocator_init(CountingAllocator* self) {
  auto* allocator = GST_ALLOCATOR(self);
  allocator->mem_type = "EncodedTimestampTestMemory";
  allocator->mem_map = [](GstMemory* memory, gsize, GstMapFlags) -> gpointer {
    return reinterpret_cast<CountedMemory*>(memory)->bytes;
  };
  allocator->mem_unmap = [](GstMemory*) {};
  allocator->mem_copy = [](GstMemory* memory, gssize offset, gssize size) -> GstMemory* {
    if (offset < 0 || static_cast<gsize>(offset) > memory->size)
      return nullptr;
    const auto available = memory->size - offset;
    const gsize length = size < 0 ? available : static_cast<gsize>(size);
    if (length > available)
      return nullptr;
    auto* result = gst_allocator_alloc(nullptr, length, nullptr);
    GstMapInfo map{};
    if (!result || !gst_memory_map(result, &map, GST_MAP_WRITE)) {
      if (result)
        gst_memory_unref(result);
      return nullptr;
    }
    std::memcpy(map.data, reinterpret_cast<CountedMemory*>(memory)->bytes + memory->offset + offset,
                length);
    gst_memory_unmap(result, &map);
    auto* copies = static_cast<std::atomic<int>*>(
        g_object_get_data(G_OBJECT(memory->allocator), "encoded-timestamp-test-copies"));
    copies->fetch_add(1, std::memory_order_relaxed);
    return result;
  };
}

void counting_allocator_class_init(CountingAllocatorClass* klass) {
  auto* allocator_class = GST_ALLOCATOR_CLASS(klass);
  allocator_class->alloc = [](GstAllocator* allocator, gsize size, GstAllocationParams* params) {
    auto* memory = new CountedMemory{};
    memory->bytes = new std::uint8_t[size];
    gst_memory_init(&memory->base, params->flags, allocator, nullptr, size, 0, 0, size);
    return &memory->base;
  };
  allocator_class->free = [](GstAllocator*, GstMemory* memory) {
    auto* counted = reinterpret_cast<CountedMemory*>(memory);
    delete[] counted->bytes;
    delete counted;
  };
}

void check_untimed_shared_encoded_holder_without_writable_views() {
  using namespace simaai::neat;
  const ScopedEnv view_disabled("SIMA_GST_ZERO_COPY_WRITABLE_VIEW", "0");

  const std::string caps = "video/x-h264,stream-format=(string)byte-stream,alignment=(string)au";
  const std::vector<uint8_t> bytes{0, 0, 0, 1, 0x65};
  using AllocatorPtr = std::unique_ptr<GstAllocator, decltype(&gst_object_unref)>;
  std::atomic<int> copies{0};
  const AllocatorPtr allocator(GST_ALLOCATOR(g_object_new(counting_allocator_get_type(), nullptr)),
                               gst_object_unref);
  g_object_set_data(G_OBJECT(allocator.get()), "encoded-timestamp-test-copies", &copies);

  EncodedTimestampFixture fixture(caps, bytes, true, true, false);
  for (gint64 seq = 0; seq < 4; ++seq) {
    const bool no_share = seq >= 2;
    GstAllocationParams params;
    gst_allocation_params_init(&params);
    if (no_share)
      params.flags = GST_MEMORY_FLAG_NO_SHARE;
    auto holder =
        make_gst_encoded_sample(caps, bytes, no_share ? allocator.get() : nullptr, &params);
    GstBuffer* source = gst_sample_get_buffer(holder.get());
    require(gst_buffer_is_writable(source), "fixture needs writable initial metadata");
    require(
        gst_buffer_add_custom_meta(source, "GstSimaMeta") &&
            update_simaai_meta_fields(source, std::nullopt, seq, seq, std::nullopt, std::nullopt) &&
            write_sample_timing_to_gst_buffer(source, SampleTimingOverrides{}),
        "could not prepare matching input metadata");
    require(gst_buffer_get_parent_buffer_meta(source) == nullptr,
            "fixture must not already require a parent envelope");
    const auto message = sample_from_gst_encoded(holder.get(), caps);
    GstMemory* original_memory = gst_buffer_peek_memory(source, 0);
    require(bool(GST_MEMORY_IS_NO_SHARE(original_memory)) == no_share,
            "fixture did not set the intended memory flags");
    if (no_share)
      require(original_memory->allocator == allocator.get(),
              "fixture did not retain its allocator");
    // Retain another reference so the existing metadata path must remain a no-op.
    std::unique_ptr<GstBuffer, decltype(&gst_buffer_unref)> shared(gst_buffer_ref(source),
                                                                   gst_buffer_unref);
    require(!gst_buffer_is_writable(source), "fixture did not share input header");
    const int copies_before = copies.load(std::memory_order_relaxed);
    const auto before = gst_element_get_current_running_time(fixture.src.get());
    if (seq % 2 == 0) {
      require(fixture.stream.try_push_holder(message.tensors.front().storage->holder),
              "matching shared direct holder was rejected with writable views off");
    } else {
      require(fixture.stream.try_push_message(message),
              "matching shared message holder was rejected with writable views off");
    }
    const auto pulled = fixture.pull();
    const auto after = gst_element_get_current_running_time(fixture.src.get());
    GstBuffer* output = gst_sample_get_buffer(pulled.get());
    require(output && GST_CLOCK_TIME_IS_VALID(before) && GST_CLOCK_TIME_IS_VALID(after) &&
                GST_BUFFER_PTS(output) == GST_BUFFER_DTS(output) &&
                GST_BUFFER_PTS(output) >= before && GST_BUFFER_PTS(output) <= after,
            "shared untimed encoded holder did not receive source running time");
    require(output != source &&
                (gst_buffer_peek_memory(output, 0) == original_memory) == !no_share &&
                copies.load(std::memory_order_relaxed) - copies_before == (no_share ? 1 : 0),
            "shared encoded holder fallback changed copy-on-write behavior");
    std::vector<uint8_t> actual(bytes.size());
    require(gst_buffer_get_size(output) == bytes.size() &&
                gst_buffer_extract(output, 0, actual.data(), actual.size()) == actual.size() &&
                actual == bytes,
            "shared encoded holder fallback changed payload");
    require(!GST_CLOCK_TIME_IS_VALID(GST_BUFFER_PTS(source)) &&
                !GST_CLOCK_TIME_IS_VALID(GST_BUFFER_DTS(source)),
            "shared encoded holder fallback modified the caller's header");
  }
  fixture.finish();
  std::cout << "[OK] shared untimed encoded holder transports with writable views off, "
               "shareable copies=0, NO_SHARE copies=1 per push\n";
}

void check_encoded_source_timestamp_headers() {
  using namespace simaai::neat;
  const std::string caps = "video/x-h264,stream-format=(string)byte-stream,alignment=(string)au";
  const std::vector<uint8_t> bytes{0, 0, 0, 1, 0x65};
  struct Timing {
    int64_t pts = -1;
    int64_t dts = -1;
    int64_t duration = -1;
  };
  constexpr std::array times{
      Timing{}, Timing{0}, Timing{17}, Timing{-1, 31}, Timing{71, 47}, Timing{-1, -1, 29}, Timing{},
  };
  std::array<EncodedHeader, times.size()> disabled{};
  std::array<EncodedHeader, times.size()> enabled{};
  std::array<std::pair<GstClockTime, GstClockTime>, times.size()> clock_windows{};
  for (const bool do_timestamp : {false, true}) {
    EncodedTimestampFixture fixture(caps, bytes, do_timestamp, do_timestamp, true);
    for (std::size_t i = 0; i < times.size(); ++i) {
      const auto& time = times[i];
      const auto sample = make_encoded_sample(bytes, caps, time.pts, time.dts, time.duration);
      const GstClockTime before = gst_element_get_current_running_time(fixture.src.get());
      require(GST_CLOCK_TIME_IS_VALID(before), "encoded timestamp fixture clock is unavailable");
      require(fixture.stream.try_push_message(sample),
              "encoded header fixture did not accept input");
      const auto pulled = fixture.pull();
      GstBuffer* buffer = gst_sample_get_buffer(pulled.get());
      require(buffer != nullptr, "encoded header fixture output has no buffer");
      std::vector<uint8_t> actual(bytes.size());
      require(gst_buffer_get_size(buffer) == bytes.size() &&
                  gst_buffer_extract(buffer, 0, actual.data(), actual.size()) == actual.size() &&
                  actual == bytes,
              "encoded header fixture changed the payload");
      (do_timestamp ? enabled : disabled)[i] = {GST_BUFFER_PTS(buffer), GST_BUFFER_DTS(buffer),
                                                GST_BUFFER_DURATION(buffer)};
      if (do_timestamp) {
        clock_windows[i] = {before, gst_element_get_current_running_time(fixture.src.get())};
      }
      require(sample.pts_ns == time.pts && sample.dts_ns == time.dts &&
                  sample.duration_ns == time.duration,
              "encoded input mutated caller timing");
    }
    fixture.finish();
  }

  for (std::size_t i : {1, 2}) {
    const auto expected_pts = static_cast<GstClockTime>(times[i].pts);
    require(disabled[i].pts == expected_pts && !GST_CLOCK_TIME_IS_VALID(disabled[i].dts),
            "timestamping opt-out must preserve a PTS-only encoded header");
    require(enabled[i].pts == expected_pts && !GST_CLOCK_TIME_IS_VALID(enabled[i].dts),
            "encoded InputStream PTS-only header acquired a competing DTS: PTS=" +
                std::to_string(enabled[i].pts) + ", DTS=" + std::to_string(enabled[i].dts) +
                ", caller PTS=" + std::to_string(expected_pts));
  }
  require(enabled[3].dts == 31 && enabled[3].pts == disabled[3].pts && disabled[3].dts == 31,
          "timestamping must not change the DTS-only encoded header");
  require(enabled[4].pts == 71 && enabled[4].dts == 47 && disabled[4].pts == 71 &&
              disabled[4].dts == 47,
          "explicit distinct PTS and DTS must survive encoded ingress");
  for (std::size_t i : {0, 5, 6}) {
    const auto [before, after] = clock_windows[i];
    require(GST_CLOCK_TIME_IS_VALID(after) && enabled[i].pts == enabled[i].dts &&
                enabled[i].pts >= before && enabled[i].pts <= after,
            "untimed encoded input must receive source running time");
    // BaseSrc may use segment zero for its first buffer even with auto timestamping off.
    require((!GST_CLOCK_TIME_IS_VALID(disabled[i].pts) || (i == 0 && disabled[i].pts == 0)) &&
                (!GST_CLOCK_TIME_IS_VALID(disabled[i].dts) || (i == 0 && disabled[i].dts == 0)),
            "disabled encoded timestamping must not introduce running time");
  }
  require(enabled[5].duration == 29 && disabled[5].duration == 29,
          "timestamp fallback must retain explicit duration");
}

void check_retained_encoded_timing() {
  using namespace simaai::neat;
  const ScopedEnv view_enabled("SIMA_GST_ZERO_COPY_WRITABLE_VIEW", "1");
  const std::string caps = "video/x-h264,stream-format=(string)byte-stream,alignment=(string)au";
  const std::vector<uint8_t> bytes{0, 0, 0, 1, 0x65};
  EncodedTimestampFixture fixture(caps, bytes, true, true, false);
  gboolean automatic = TRUE;
  g_object_get(fixture.src.get(), "do-timestamp", &automatic, nullptr);
  require(!automatic, "encoded InputStream did not take over source timestamp fallback");
  for (int i = 0; i < 3; ++i) {
    auto holder = make_gst_encoded_sample(caps, bytes);
    GstBuffer* source = gst_sample_get_buffer(holder.get());
    GST_BUFFER_PTS(source) = i == 0 ? 0 : 17;
    GST_BUFFER_DTS(source) = i == 2 ? 11 : GST_CLOCK_TIME_NONE;
    GST_BUFFER_DURATION(source) = 23;
    GST_BUFFER_FLAG_SET(source, GST_BUFFER_FLAG_MARKER);
    const EncodedHeader original{GST_BUFFER_PTS(source), GST_BUFFER_DTS(source),
                                 GST_BUFFER_DURATION(source)};
    auto message = sample_from_gst_encoded(holder.get(), caps);
    if (i == 0) {
      require(fixture.stream.try_push_holder(message.tensors.front().storage->holder),
              "retained direct encoded holder was not accepted");
    } else {
      if (i == 2)
        message.pts_ns = 71;
      require(fixture.stream.try_push_message(message),
              "retained encoded message was not accepted");
    }
    const auto pulled = fixture.pull();
    GstBuffer* output = gst_sample_get_buffer(pulled.get());
    require(output && GST_BUFFER_PTS(output) == (i == 2 ? 71 : original.pts) &&
                GST_BUFFER_DTS(output) == original.dts && GST_BUFFER_DURATION(output) == 23 &&
                GST_BUFFER_FLAG_IS_SET(output, GST_BUFFER_FLAG_MARKER),
            "encoded holder transport lost retained timing, override or marker");
    require(gst_buffer_peek_memory(output, 0) == gst_buffer_peek_memory(source, 0) &&
                GST_BUFFER_PTS(source) == original.pts && GST_BUFFER_DTS(source) == original.dts &&
                GST_BUFFER_DURATION(source) == original.duration,
            "encoded holder transport replaced memory or mutated caller timing");
  }
  fixture.finish();
}

void check_failed_encoded_holder_release() {
  using namespace simaai::neat;
  const ScopedEnv view_disabled("SIMA_GST_ZERO_COPY_WRITABLE_VIEW", "0");
  const std::string caps = "video/x-h264,stream-format=(string)byte-stream,alignment=(string)au";
  const std::vector<uint8_t> bytes{0, 0, 0, 1, 0x65};
  const auto finalized = std::make_shared<std::atomic<bool>>(false);
  {
    EncodedTimestampFixture fixture(caps, bytes, true, true, false);
    const auto unprepared = make_gst_encoded_sample(caps, bytes);
    auto first = sample_from_gst_encoded(unprepared.get(), caps);
    bool refused = false;
    try {
      (void)fixture.stream.try_push_holder(first.tensors.front().storage->holder);
    } catch (const std::runtime_error& error) {
      refused =
          std::string_view(error.what()).find("could not create a writable metadata envelope") !=
          std::string_view::npos;
    }
    require(refused, "writable views opt-out must still refuse a holder needing new metadata");

    const auto holder = make_gst_encoded_sample(caps, bytes);
    require(gst_sample_set_info(holder.get(), gst_structure_new_empty("encoded-transport-info")),
            "could not add fixture sample information");
    GstBuffer* buffer = gst_sample_get_buffer(holder.get());
    require(gst_buffer_add_custom_meta(buffer, "GstSimaMeta") &&
                update_simaai_meta_fields(buffer, std::nullopt, 1, 1, std::nullopt, std::nullopt),
            "could not prepare matching holder metadata for the failure test");
    auto message = sample_from_gst_encoded(holder.get(), caps);
    GstMemory* memory = gst_buffer_peek_memory(buffer, 0);
    gst_mini_object_weak_ref(
        GST_MINI_OBJECT_CAST(memory),
        [](gpointer data, GstMiniObject*) {
          std::unique_ptr<std::shared_ptr<std::atomic<bool>>> flag(
              static_cast<std::shared_ptr<std::atomic<bool>>*>(data));
          (*flag)->store(true);
        },
        new std::shared_ptr<std::atomic<bool>>(finalized));
    std::unique_ptr<GstBuffer, decltype(&gst_buffer_unref)> shared(gst_buffer_ref(buffer),
                                                                   gst_buffer_unref);
    require(!gst_buffer_is_writable(buffer) &&
                GST_CLOCK_TIME_IS_VALID(gst_element_get_current_running_time(fixture.src.get())),
            "failed-push fixture must reach the shared running-time fallback");
    require(gst_app_src_end_of_stream(GST_APP_SRC(fixture.src.get())) == GST_FLOW_OK,
            "could not end input before failed push");
    constexpr const char* failure_id = "test.encoded_holder_push_failure";
    GError* error = g_error_new_literal(GST_STREAM_ERROR, GST_STREAM_ERROR_FAILED,
                                        "synthetic encoded holder push failure");
    GstStructure* detail =
        gst_structure_new("simaai-neat-error", "neat-schema-version", G_TYPE_UINT, 1U,
                          "neat-diagnostic-id", G_TYPE_STRING, failure_id, nullptr);
    const bool posted = gst_element_post_message(
        fixture.pipeline.get(),
        gst_message_new_error_with_details(GST_OBJECT(fixture.src.get()), error, nullptr, detail));
    g_error_free(error);
    require(posted, "could not post a test bus error for the failed push");
    bool got_error = false;
    try {
      (void)fixture.stream.try_push_holder(message.tensors.front().storage->holder);
    } catch (const NeatError& e) {
      got_error = e.report().error_code == error_codes::kRuntimeElementFailed &&
                  e.report().repro_note.find(failure_id) != std::string::npos;
    }
    require(got_error, "failed encoded holder push did not report the test bus error");
    require(!GST_CLOCK_TIME_IS_VALID(GST_BUFFER_PTS(buffer)) &&
                !GST_CLOCK_TIME_IS_VALID(GST_BUFFER_DTS(buffer)) &&
                gst_structure_has_name(gst_sample_get_info(holder.get()), "encoded-transport-info"),
            "failed encoded holder push mutated the original sample");
    fixture.stream.close();
  }
  require(finalized->load(), "failed encoded holder push retained its replacement buffer");
}

void check_encoded_clock_and_source_options() {
  using namespace simaai::neat;
  const std::string caps = "video/x-h264,stream-format=(string)byte-stream,alignment=(string)au";
  const std::vector<uint8_t> bytes{0, 0, 0, 1, 0x65};
  const auto untimed = make_encoded_sample(bytes, caps);
  for (const bool before_clock : {false, true}) {
    // A requested timestamp must not override a disabled source or invent a clock.
    EncodedTimestampFixture fixture(caps, bytes, before_clock, true, true, before_clock);
    if (before_clock) {
      require(!GST_CLOCK_TIME_IS_VALID(gst_element_get_current_running_time(fixture.src.get())),
              "paused fixture already has running time");
    }
    for (int i = 0; i < 2; ++i)
      require(fixture.stream.try_push_message(untimed), "untimed encoded control was not accepted");
    if (before_clock)
      fixture.set_state(GST_STATE_PLAYING);
    for (int i = 0; i < 2; ++i) {
      const auto pulled = fixture.pull();
      GstBuffer* output = gst_sample_get_buffer(pulled.get());
      require(output &&
                  (!GST_CLOCK_TIME_IS_VALID(GST_BUFFER_PTS(output)) ||
                   (i == 0 && GST_BUFFER_PTS(output) == 0)) &&
                  (!GST_CLOCK_TIME_IS_VALID(GST_BUFFER_DTS(output)) ||
                   (i == 0 && GST_BUFFER_DTS(output) == 0)),
              "encoded fallback ran without an enabled source and a running clock");
    }
    fixture.finish();
  }
  for (const bool override_non_live : {false, true}) {
    const ScopedEnv not_live("SIMA_APPSRC_NOT_LIVE", override_non_live ? "1" : nullptr);
    Graph graph;
    InputOptions source;
    source.payload_type = PayloadType::Encoded;
    source.caps_override = caps;
    source.memory_policy = sima_test::legacy_input_policy::SystemMemory;
    source.is_live = override_non_live;
    source.do_timestamp = true;
    graph.add(nodes::Input(source));
    graph.add(nodes::Output(OutputOptions::EveryFrame(2)));
    RunOptions options;
    options.output_memory = OutputMemory::ZeroCopy;
    options.startup_preflight = true;
    auto run = graph.build(Sample{untimed}, options);
    for (int i = 0; i < 3; ++i) {
      require(run.push(Sample{untimed}), "non-live encoded control was not accepted");
      const auto output = run.pull(1000);
      require(output.has_value(), "non-live encoded control timed out");
      require_encoded_holder_sample(*output, EncodedSpec::Codec::H264, "non-live encoded control");
      GstBuffer* buffer = gst_sample_get_buffer(
          static_cast<GstSample*>(output->tensors.front().storage->holder.get()));
      require(buffer != nullptr, "missing non-live encoded transport header");
      if (i > 0) {
        require(override_non_live ? !GST_CLOCK_TIME_IS_VALID(GST_BUFFER_PTS(buffer)) &&
                                        !GST_CLOCK_TIME_IS_VALID(GST_BUFFER_DTS(buffer))
                                  : GST_CLOCK_TIME_IS_VALID(GST_BUFFER_PTS(buffer)) &&
                                        GST_BUFFER_PTS(buffer) == GST_BUFFER_DTS(buffer),
                "encoded timestamping did not preserve non-live source options");
      }
    }
    run.close_input();
    Sample extra;
    require(run.pull(1000, extra) == PullStatus::Closed, "non-live encoded control did not drain");
    run.stop();
  }
}

// A non-live pipeline gets its clock only after the first frame prerolled the sink. Frames queued
// before that must get a running time when they leave the queue, as appsrc did on its own.
void check_non_live_frames_queued_before_clock() {
  using namespace simaai::neat;
  const std::string caps = "video/x-h264,stream-format=(string)byte-stream,alignment=(string)au";
  const std::vector<uint8_t> bytes{0, 0, 0, 1, 0x65};
  const auto untimed = make_encoded_sample(bytes, caps);
  // Frame 0 is held before preroll and stays outside the assertions, as on appsrc's own path.
  // With default run options four more frames reach the appsrc queue behind it.
  auto run_burst = [&](bool do_timestamp, const std::vector<Sample>& burst) {
    Graph graph;
    InputOptions source;
    source.payload_type = PayloadType::Encoded;
    source.caps_override = caps;
    source.memory_policy = sima_test::legacy_input_policy::SystemMemory;
    source.is_live = false;
    source.do_timestamp = do_timestamp;
    graph.add(nodes::Input(source));
    graph.add(nodes::Output(OutputOptions::EveryFrame(16)));
    RunOptions options;
    options.output_memory = OutputMemory::ZeroCopy;
    options.startup_preflight = false;
    auto run = graph.build(Sample{untimed}, options);
    const auto core = run_internal::core(run);
    require(core != nullptr, "non-live fixture has no input worker");
    GstIterator* sources = gst_bin_iterate_all_by_element_factory_name(
        GST_BIN(core->pipeline.stream.pipeline_handle()), "appsrc");
    GValue item = G_VALUE_INIT;
    require(gst_iterator_next(sources, &item) == GST_ITERATOR_OK, "non-live fixture has no appsrc");
    GstElementPtr appsrc(GST_ELEMENT(g_value_dup_object(&item)), gst_object_unref);
    g_value_unset(&item);
    gst_iterator_free(sources);

    BufferGate gate(appsrc.get());
    for (const auto& frame : burst)
      require(run.push(Sample{frame}), "non-live burst frame was not accepted");
    gate.wait_until_queued(0, burst.size() - 1);
    require_no_running_time(appsrc.get());
    gate.open(std::numeric_limits<int>::max());
    std::vector<EncodedHeader> seen;
    for (std::size_t i = 0; i < burst.size(); ++i) {
      const auto output = run.pull(5000);
      require(output.has_value(), "non-live burst output timed out");
      require_encoded_holder_sample(*output, EncodedSpec::Codec::H264, "non-live burst");
      GstBuffer* buffer = gst_sample_get_buffer(
          static_cast<GstSample*>(output->tensors.front().storage->holder.get()));
      require(buffer != nullptr, "missing non-live burst header");
      seen.push_back({GST_BUFFER_PTS(buffer), GST_BUFFER_DTS(buffer), GST_BUFFER_DURATION(buffer)});
    }
    run.close_input();
    Sample extra;
    require(run.pull(1000, extra) == PullStatus::Closed, "non-live burst did not drain");
    run.stop();
    return seen;
  };
  auto require_stamped = [](const EncodedHeader& header, GstClockTime previous, std::size_t i) {
    require(GST_CLOCK_TIME_IS_VALID(header.pts) && header.pts == header.dts &&
                header.pts >= previous,
            "untimed frame queued before the clock left a non-live input without running time: "
            "frame " +
                std::to_string(i) + " PTS=" + std::to_string(header.pts) +
                " DTS=" + std::to_string(header.dts) + " previous=" + std::to_string(previous));
  };
  auto require_untimed = [](const EncodedHeader& header) {
    require(!GST_CLOCK_TIME_IS_VALID(header.pts) && !GST_CLOCK_TIME_IS_VALID(header.dts),
            "disabled timestamping stamped a queued non-live frame");
  };

  const std::vector<Sample> untimed_burst(5, untimed);
  const auto on = run_burst(true, untimed_burst);
  const auto off = run_burst(false, untimed_burst);
  GstClockTime previous = 0;
  for (std::size_t i = 1; i < untimed_burst.size(); ++i) {
    require_stamped(on[i], previous, i);
    previous = on[i].pts;
    require_untimed(off[i]);
  }

  const std::vector<Sample> timed_burst{untimed, make_encoded_sample(bytes, caps, 0),
                                        make_encoded_sample(bytes, caps, 17),
                                        make_encoded_sample(bytes, caps, -1, 31), untimed};
  const auto timed_on = run_burst(true, timed_burst);
  const auto timed_off = run_burst(false, timed_burst);
  for (std::size_t i = 1; i < 4; ++i) {
    require(timed_on[i].pts == timed_off[i].pts && timed_on[i].dts == timed_off[i].dts,
            "timestamping changed a queued non-live frame that carried a time: frame " +
                std::to_string(i));
  }
  require(timed_on[1].pts == 0 && !GST_CLOCK_TIME_IS_VALID(timed_on[1].dts) &&
              timed_on[2].pts == 17 && !GST_CLOCK_TIME_IS_VALID(timed_on[2].dts) &&
              timed_on[3].dts == 31,
          "queued non-live frames lost a caller time or gained a DTS");
  require_stamped(timed_on[4], 0, 4);
  require_untimed(timed_off[4]);

  // A queued header the caller still shares is copied before stamping; shareable payload is not.
  const ScopedEnv view_disabled("SIMA_GST_ZERO_COPY_WRITABLE_VIEW", "0");
  auto prepared = [&](gint64 seq) {
    auto holder = make_gst_encoded_sample(caps, bytes);
    GstBuffer* buffer = gst_sample_get_buffer(holder.get());
    require(
        gst_buffer_add_custom_meta(buffer, "GstSimaMeta") &&
            update_simaai_meta_fields(buffer, std::nullopt, seq, seq, std::nullopt, std::nullopt) &&
            write_sample_timing_to_gst_buffer(buffer, SampleTimingOverrides{}),
        "could not prepare matching input metadata");
    return holder;
  };
  EncodedTimestampFixture fixture(caps, bytes, true, true, false, false, /*live=*/false);
  BufferGate gate(fixture.src.get());
  const auto first = prepared(0);
  require(fixture.stream.try_push_message(sample_from_gst_encoded(first.get(), caps)),
          "non-live held frame was not accepted");
  const auto second = prepared(1);
  GstBuffer* source = gst_sample_get_buffer(second.get());
  GstMemory* memory = gst_buffer_peek_memory(source, 0);
  std::unique_ptr<GstBuffer, decltype(&gst_buffer_unref)> shared(gst_buffer_ref(source),
                                                                 gst_buffer_unref);
  require(fixture.stream.try_push_message(sample_from_gst_encoded(second.get(), caps)),
          "non-live shared frame was not accepted");
  gate.wait_until_queued(0, 1);
  require_no_running_time(fixture.src.get());
  gate.open(std::numeric_limits<int>::max());
  (void)fixture.pull();
  const auto pulled = fixture.pull();
  GstBuffer* output = gst_sample_get_buffer(pulled.get());
  require(output && output != source && GST_CLOCK_TIME_IS_VALID(GST_BUFFER_PTS(output)) &&
              GST_BUFFER_PTS(output) == GST_BUFFER_DTS(output) &&
              gst_buffer_peek_memory(output, 0) == memory,
          "shared non-live frame was not stamped on its own header over the same memory");
  require(!GST_CLOCK_TIME_IS_VALID(GST_BUFFER_PTS(source)) &&
              !GST_CLOCK_TIME_IS_VALID(GST_BUFFER_DTS(source)),
          "stamping a queued non-live frame modified the caller's header");
  fixture.finish();
}

// Startup frames still queued when the clock starts keep the order: a frame pushed after the clock
// started but behind them is not stamped earlier than they are.
void check_non_live_push_behind_startup_frames() {
  using namespace simaai::neat;
  const std::string caps = "video/x-h264,stream-format=(string)byte-stream,alignment=(string)au";
  const std::vector<uint8_t> bytes{0, 0, 0, 1, 0x65};
  const auto untimed = make_encoded_sample(bytes, caps);
  EncodedTimestampFixture fixture(caps, bytes, true, true, true, false, /*live=*/false);
  BufferGate gate(fixture.src.get());
  for (int i = 0; i < 3; ++i)
    require(fixture.stream.try_push_message(untimed), "non-live startup frame was not accepted");
  gate.wait_until_queued(0, 2);
  require_no_running_time(fixture.src.get());
  gate.open(1);
  require_playing(fixture.pipeline.get());
  gate.wait_until_queued(1, 1);
  require(fixture.stream.try_push_message(untimed), "non-live frame after start was not accepted");
  gate.open(std::numeric_limits<int>::max());
  (void)fixture.pull();
  GstClockTime previous = 0;
  for (int i = 1; i < 4; ++i) {
    const auto pulled = fixture.pull();
    GstBuffer* output = gst_sample_get_buffer(pulled.get());
    require(output && GST_CLOCK_TIME_IS_VALID(GST_BUFFER_PTS(output)) &&
                GST_BUFFER_PTS(output) == GST_BUFFER_DTS(output) &&
                GST_BUFFER_PTS(output) >= previous,
            "non-live frame pushed behind startup frames broke their order: frame " +
                std::to_string(i) + " PTS=" + std::to_string(GST_BUFFER_PTS(output)) +
                " previous=" + std::to_string(previous));
    previous = GST_BUFFER_PTS(output);
  }
  fixture.finish();
}

// Once a non-live pipeline plays, an untimed frame gets its running time at push, as appsrc did,
// so a backlog in the input queue keeps the spacing of its pushes.
void check_non_live_backlog_keeps_push_time() {
  using namespace simaai::neat;
  using namespace std::chrono_literals;
  const std::string caps = "video/x-h264,stream-format=(string)byte-stream,alignment=(string)au";
  const std::vector<uint8_t> bytes{0, 0, 0, 1, 0x65};
  const auto untimed = make_encoded_sample(bytes, caps);
  EncodedTimestampFixture fixture(caps, bytes, true, true, true, false, /*live=*/false);
  BufferGate gate(fixture.src.get());
  gate.open(1);
  require(fixture.stream.try_push_message(untimed), "non-live preroll frame was not accepted");
  (void)fixture.pull();
  require_playing(fixture.pipeline.get());

  constexpr int kBacklog = 4;
  std::array<std::pair<GstClockTime, GstClockTime>, kBacklog> windows{};
  for (auto& [before, after] : windows) {
    before = gst_element_get_current_running_time(fixture.src.get());
    require(fixture.stream.try_push_message(untimed), "non-live backlog frame was not accepted");
    after = gst_element_get_current_running_time(fixture.src.get());
    std::this_thread::sleep_for(20ms);
  }
  gate.wait_until_queued(1, kBacklog - 1);
  gate.open(std::numeric_limits<int>::max());
  for (int i = 0; i < kBacklog; ++i) {
    const auto pulled = fixture.pull();
    GstBuffer* output = gst_sample_get_buffer(pulled.get());
    const auto [before, after] = windows[i];
    require(output && GST_CLOCK_TIME_IS_VALID(before) && GST_CLOCK_TIME_IS_VALID(after) &&
                GST_BUFFER_PTS(output) == GST_BUFFER_DTS(output) &&
                GST_BUFFER_PTS(output) >= before && GST_BUFFER_PTS(output) <= after,
            "non-live backlog frame was not stamped at push: frame " + std::to_string(i) +
                " PTS=" + std::to_string(output ? GST_BUFFER_PTS(output) : 0) + " push window [" +
                std::to_string(before) + ", " + std::to_string(after) + "]");
  }
  fixture.finish();
}

// Under constant load the queue never empties: startup frames still leave it after the clock
// started while new frames arrive. Each new frame keeps its push time and times never decrease.
void check_non_live_replenished_queue_after_start() {
  using namespace simaai::neat;
  const std::string caps = "video/x-h264,stream-format=(string)byte-stream,alignment=(string)au";
  const std::vector<uint8_t> bytes{0, 0, 0, 1, 0x65};
  const auto untimed = make_encoded_sample(bytes, caps);
  EncodedTimestampFixture fixture(caps, bytes, true, true, true, false, /*live=*/false);
  BufferGate gate(fixture.src.get());
  constexpr int kStartup = 4;
  constexpr int kPushed = 20;
  for (int i = 0; i < kStartup; ++i)
    require(fixture.stream.try_push_message(untimed), "non-live startup frame was not accepted");
  gate.wait_until_queued(0, kStartup - 1);
  require_no_running_time(fixture.src.get());
  gate.open(1);
  require_playing(fixture.pipeline.get());
  gate.wait_until_queued(1, kStartup - 2);
  (void)fixture.pull();

  std::vector<GstClockTime> times;
  std::array<std::pair<GstClockTime, GstClockTime>, kPushed> windows{};
  for (int i = 0; i < kPushed; ++i) {
    auto& [before, after] = windows[i];
    before = gst_element_get_current_running_time(fixture.src.get());
    require(fixture.stream.try_push_message(untimed),
            "non-live replenishing frame was not accepted");
    after = gst_element_get_current_running_time(fixture.src.get());
    gate.open(2 + i);
    gate.wait_until_queued(2 + i, kStartup - 2);
    const auto pulled = fixture.pull();
    times.push_back(GST_BUFFER_PTS(gst_sample_get_buffer(pulled.get())));
  }
  gate.open(std::numeric_limits<int>::max());
  for (int i = 0; i < kStartup - 1; ++i) {
    const auto pulled = fixture.pull();
    times.push_back(GST_BUFFER_PTS(gst_sample_get_buffer(pulled.get())));
  }
  GstClockTime previous = 0;
  for (std::size_t i = 0; i < times.size(); ++i) {
    require(GST_CLOCK_TIME_IS_VALID(times[i]) && times[i] >= previous,
            "replenished non-live queue broke the time order: frame " + std::to_string(i + 1) +
                " PTS=" + std::to_string(times[i]) + " previous=" + std::to_string(previous));
    previous = times[i];
    if (i + 1 >= kStartup) {
      const auto [before, after] = windows[i + 1 - kStartup];
      require(times[i] >= before && times[i] <= after,
              "replenishing non-live frame was not stamped at push: frame " +
                  std::to_string(i + 1) + " PTS=" + std::to_string(times[i]) + " push window [" +
                  std::to_string(before) + ", " + std::to_string(after) + "]");
    }
  }
  fixture.finish();
}

// A frame that leaves the queue once appsrc has its clock and base time is stamped, also before
// appsrc reports PLAYING (the bin gives a child its base time just before its state change).
void check_non_live_dequeue_after_base_time_before_playing() {
  using namespace simaai::neat;
  const std::string caps = "video/x-h264,stream-format=(string)byte-stream,alignment=(string)au";
  const std::vector<uint8_t> bytes{0, 0, 0, 1, 0x65};
  EncodedTimestampFixture fixture(caps, bytes, true, true, true, false, /*live=*/false);
  BufferGate gate(fixture.src.get());
  require(fixture.stream.try_push_message(make_encoded_sample(bytes, caps)),
          "non-live frame was not accepted");
  gate.wait_until_queued(0, 0);
  require_no_running_time(fixture.src.get());
  GstClock* clock = gst_system_clock_obtain();
  gst_element_set_clock(fixture.src.get(), clock);
  gst_element_set_base_time(fixture.src.get(), gst_clock_get_time(clock));
  gst_object_unref(clock);
  GstState state = GST_STATE_NULL;
  gst_element_get_state(fixture.src.get(), &state, nullptr, 0);
  require(state != GST_STATE_PLAYING, "fixture input already plays before its base time test");
  gate.open(1);
  const auto pulled = fixture.pull();
  GstBuffer* output = gst_sample_get_buffer(pulled.get());
  require(output && GST_CLOCK_TIME_IS_VALID(GST_BUFFER_PTS(output)) &&
              GST_BUFFER_PTS(output) == GST_BUFFER_DTS(output),
          "frame leaving after the base time was set but before PLAYING stayed untimed");
  fixture.finish();
}

void check_stop_with_pending_encoded_push() {
  using namespace simaai::neat;
  using namespace std::chrono_literals;
  Graph graph;
  InputOptions source;
  source.payload_type = PayloadType::Encoded;
  source.caps_override = "video/x-h264,stream-format=(string)byte-stream,alignment=(string)au";
  source.memory_policy = sima_test::legacy_input_policy::SystemMemory;
  graph.add(nodes::Input(source));
  graph.add(nodes::Output(OutputOptions::EveryFrame(2)));
  RunOptions options;
  options.queue_depth = 1;
  options.overflow_policy = OverflowPolicy::Block;
  options.startup_preflight = false;
  const auto sample = make_encoded_sample({0, 0, 0, 1, 0x65}, source.caps_override);
  auto run = graph.build(Sample{sample}, options);
  require(run.push(Sample{sample}) && run.pull(1000).has_value(), "encoded stop warmup failed");
  auto core = std::const_pointer_cast<runtime::RunCore>(run_internal::core(run));
  require(core != nullptr, "encoded stop fixture has no input worker");

  // Park the worker after dequeue and before transport, as in the appsrc stop race test.
  std::unique_lock gate(core->latency_mu);
  require(run.try_push(Sample{sample}), "encoded stop fixture did not enqueue input");
  bool dequeued = false;
  auto deadline = std::chrono::steady_clock::now() + 3s;
  while (std::chrono::steady_clock::now() < deadline) {
    {
      std::lock_guard lock(core->pipeline.in_mu);
      dequeued = core->pipeline.in_queue.empty();
    }
    if (dequeued)
      break;
    std::this_thread::sleep_for(1ms);
  }
  require(dequeued && run.try_push(Sample{sample}), "encoded stop fixture has no pending input");
  auto stopped = std::async(std::launch::async, [&] { run.stop(); });
  deadline = std::chrono::steady_clock::now() + 1s;
  while (!core->stop_requested.load() && std::chrono::steady_clock::now() < deadline)
    std::this_thread::sleep_for(1ms);
  const bool stopping = core->stop_requested.load();
  gate.unlock();
  stopped.get();
  require(stopping && core->pipeline.input_thread_done.load(),
          "encoded stop did not finish the pending input worker");
  require(!run.try_push(Sample{sample}), "closed encoded input accepted another push");
  run.close();
}

} // namespace

int main() {
  try {
    using namespace simaai::neat;
    // InputStream caches debug flags at first use in this isolated test process.
    const ScopedEnv push_timing("SIMA_INPUTSTREAM_PUSH_TIMING", "1");
    simaai::neat::gst_init_once();

    check_failed_raw_buffer_handoff();
    check_tensor_push_before_clock();
    check_raw_source_timestamp_headers();
    check_untimed_shared_encoded_holder_without_writable_views();
    check_encoded_source_timestamp_headers();
    check_retained_encoded_timing();
    check_failed_encoded_holder_release();
    check_encoded_clock_and_source_options();
    check_non_live_frames_queued_before_clock();
    check_non_live_push_behind_startup_frames();
    check_non_live_backlog_keeps_push_time();
    check_non_live_replenished_queue_after_start();
    check_non_live_dequeue_after_base_time_before_playing();
    check_stop_with_pending_encoded_push();

    Sample sample =
        make_encoded_sample(std::vector<uint8_t>(10, 0xAB), "video/x-h264", 100, 200, 300);
    require(sample.tensors.size() == 1U,
            "encoded Sample should expose one tensor in the TensorList");
    const auto& enc_tensor = sample.tensors.front();
    require(enc_tensor.semantic.encoded.has_value(), "encoded Sample missing semantic");
    require(enc_tensor.semantic.encoded->codec == simaai::neat::EncodedSpec::Codec::H264,
            "encoded Sample codec mismatch");
    require(enc_tensor.dtype == TensorDType::UInt8, "encoded Sample dtype mismatch");
    require(enc_tensor.shape.size() == 1 && enc_tensor.shape[0] == 10,
            "encoded Sample shape mismatch");
    require(sample.pts_ns == 100 && sample.dts_ns == 200 && sample.duration_ns == 300,
            "encoded Sample timestamps mismatch");

    // #1940: gst_caps_to_string() writes the field type, `encoding-name=(string)H264`.
    // Another field or a longer value does not name the codec.
    for (const auto& [fields, codec] :
         {std::pair{"encoding-name=H264", EncodedSpec::Codec::RTP_H264},
          std::pair{"encoding-name=H265", EncodedSpec::Codec::RTP_H265},
          std::pair{"encoding-name=VP8,x-encoding-name=H264", EncodedSpec::Codec::UNKNOWN},
          std::pair{"encoding-name=H265,x-encoding-name=H264", EncodedSpec::Codec::RTP_H265},
          std::pair{"encoding-name=H264-SVC", EncodedSpec::Codec::UNKNOWN}}) {
      const std::string plain = std::string("application/x-rtp,media=video,") + fields;
      GstCaps* rtp_caps = gst_caps_from_string(plain.c_str());
      require(rtp_caps != nullptr, "failed to parse RTP caps");
      gchar* serialized = gst_caps_to_string(rtp_caps);
      const std::string typed = serialized;
      g_free(serialized);
      const EncodedSpec::Codec from_caps = pipeline_internal::codec_from_gst_caps(rtp_caps);
      gst_caps_unref(rtp_caps);
      require(from_caps == codec, "RTP GstCaps codec mismatch: " + plain);
      require(caps_to_codec(plain) == codec, "RTP caps codec mismatch: " + plain);
      require(caps_to_codec(typed) == codec, "serialized RTP caps codec mismatch: " + typed);
      if (codec != EncodedSpec::Codec::UNKNOWN) {
        // The pull conversion reads the codec from the GstSample's caps.
        GstSamplePtr rtp_gst = make_gst_encoded_sample(plain, {0x80, 0x60});
        const Tensor rtp_tensor = from_gst_sample(rtp_gst.get());
        require(rtp_tensor.semantic.encoded.has_value() &&
                    rtp_tensor.semantic.encoded->codec == codec,
                "RTP GstSample codec mismatch: " + plain);
      }
    }

    const std::string h264_caps = "video/x-h264,stream-format=(string)byte-stream,"
                                  "alignment=(string)au,parsed=(boolean)true";
    const std::string jpeg_caps = "image/jpeg,width=(int)16,height=(int)16";
    Sample h264_sample =
        make_encoded_sample(std::vector<uint8_t>{0x00, 0x00, 0x01, 0x67}, h264_caps);

    GstSamplePtr h264_gst = make_gst_encoded_sample(h264_caps, {0x00, 0x00, 0x01, 0x67});
    Tensor h264_tensor = from_gst_sample(h264_gst.get());
    require(h264_tensor.semantic.encoded.has_value(), "H264 GstSample missing encoded semantic");
    require(h264_tensor.semantic.encoded->codec == EncodedSpec::Codec::H264,
            "H264 GstSample codec mismatch");
    require(h264_tensor.storage != nullptr && h264_tensor.storage->kind == StorageKind::GstSample,
            "H264 GstSample should keep GstSample storage");
    Sample h264_holder = sample_from_gst_encoded(h264_gst.get(), h264_caps);
    require(!h264_holder.tensors.front().storage->sima_segments.empty(),
            "system-memory GstSample fixture should retain physical memory views");
    require(!pipeline_internal::sample_has_device_gstsample_holder(h264_holder),
            "system-memory encoded GstSample must not consume device-output loan credits");

    GstSamplePtr jpeg_gst = make_gst_encoded_sample(jpeg_caps, {0xFF, 0xD8, 0xFF, 0xD9});
    Tensor jpeg_tensor = from_gst_sample(jpeg_gst.get());
    require(jpeg_tensor.semantic.encoded.has_value(), "JPEG GstSample missing encoded semantic");
    require(jpeg_tensor.semantic.encoded->codec == EncodedSpec::Codec::JPEG,
            "JPEG GstSample codec mismatch");
    require(jpeg_tensor.storage != nullptr && jpeg_tensor.storage->kind == StorageKind::GstSample,
            "JPEG GstSample should keep GstSample storage");

    {
      Graph roundtrip;
      InputOptions src_opt;
      src_opt.payload_type = simaai::neat::PayloadType::Encoded;
      src_opt.format = simaai::neat::FormatTag::H264;
      src_opt.caps_override = h264_caps;
      src_opt.memory_policy = sima_test::legacy_input_policy::SystemMemory;
      roundtrip.add(nodes::Input(src_opt));
      roundtrip.add(nodes::Output(OutputOptions::Latest()));

      RunOptions zero_copy_opt;
      zero_copy_opt.output_memory = simaai::neat::OutputMemory::ZeroCopy;
      Run zero_copy_run = roundtrip.build(Sample{h264_sample}, zero_copy_opt);
      require(zero_copy_run.push(Sample{h264_sample}), "encoded zero-copy roundtrip push failed");
      std::optional<Sample> pulled = zero_copy_run.pull(1000);
      require(pulled.has_value(), "encoded zero-copy roundtrip pull timed out");
      require_encoded_holder_sample(*pulled, EncodedSpec::Codec::H264,
                                    "encoded zero-copy roundtrip");
    }

    {
      Graph roundtrip;
      InputOptions src_opt;
      src_opt.payload_type = simaai::neat::PayloadType::Encoded;
      src_opt.format = simaai::neat::FormatTag::H264;
      src_opt.caps_override = h264_caps;
      src_opt.memory_policy = sima_test::legacy_input_policy::SystemMemory;
      roundtrip.add(nodes::Input(src_opt));
      roundtrip.add(nodes::Output(OutputOptions::Latest()));

      RunOptions owned_opt;
      owned_opt.output_memory = simaai::neat::OutputMemory::Owned;
      Run owned_run = roundtrip.build(Sample{h264_sample}, owned_opt);
      require(owned_run.push(Sample{h264_sample}), "encoded owned roundtrip push failed");
      std::optional<Sample> pulled = owned_run.pull(1000);
      require(pulled.has_value(), "encoded owned roundtrip pull timed out");
      require(pulled->tensors.size() == 1U, "encoded owned output should expose one tensor");
      require(pulled->tensors.front().storage != nullptr, "encoded owned output missing storage");
      require(pulled->owned &&
                  pulled->tensors.front().device.type == simaai::neat::DeviceType::CPU &&
                  !pipeline_internal::sample_has_dmabuf_memory(*pulled),
              "encoded owned output should materialize independent system memory");
      const auto expected = h264_sample.tensors.front().view_read();
      const auto actual = pulled->tensors.front().view_read();
      require(actual.data && actual.size_bytes >= expected.size_bytes &&
                  std::memcmp(actual.data, expected.data, expected.size_bytes) == 0,
              "encoded owned output must preserve payload bytes");
    }

    // Exercise attributes through the public Graph -> Run -> Sample boundary. The owned encoded
    // output path reconstructs a Sample after copying the payload, so this specifically guards
    // against losing metadata in field-by-field reconstruction. Reusing the same Run with an
    // attribute-free frame also proves stale values are cleared rather than inherited.
    {
      Graph roundtrip;
      InputOptions src_opt;
      src_opt.payload_type = PayloadType::Encoded;
      src_opt.format = FormatTag::H264;
      src_opt.caps_override = h264_caps;
      src_opt.memory_policy = sima_test::legacy_input_policy::SystemMemory;
      roundtrip.add(nodes::Input(src_opt));
      roundtrip.add(nodes::Output(OutputOptions::EveryFrame(8)));

      Sample attributed = h264_sample;
      attributed.attributes = {{"image-channel", "color"}, {"image-index", "41"}};

      RunOptions owned_opt;
      owned_opt.output_memory = OutputMemory::Owned;
      Run run = roundtrip.build(Sample{attributed}, owned_opt);

      require(run.push(Sample{attributed}), "attributed encoded Sample push failed");
      const std::optional<Sample> with_attributes = run.pull(1000);
      require(with_attributes.has_value(), "attributed encoded Sample pull timed out");
      require(with_attributes->attributes == attributed.attributes,
              "Graph/Run owned encoded roundtrip must preserve Sample attributes");

      Sample without_attributes = h264_sample;
      without_attributes.attributes.clear();
      require(run.push(Sample{without_attributes}), "attribute-free encoded Sample push failed");
      const std::optional<Sample> without = run.pull(1000);
      require(without.has_value(), "attribute-free encoded Sample pull timed out");
      require(without->attributes.empty(),
              "attribute-free frame must not inherit attributes from the previous frame");
    }

    {
      GstCaps* caps = gst_caps_from_string(h264_caps.c_str());
      require(caps != nullptr, "failed to parse pooled encoded caps");

      GstBufferPool* pool = gst_buffer_pool_new();
      require(pool != nullptr, "failed to create encoded source buffer pool");
      GstStructure* config = gst_buffer_pool_get_config(pool);
      gst_buffer_pool_config_set_params(config, caps, 4U, 1U, 1U);
      require(gst_buffer_pool_set_config(pool, config),
              "failed to configure encoded source buffer pool");
      require(gst_buffer_pool_set_active(pool, TRUE),
              "failed to activate encoded source buffer pool");

      GstBuffer* source_buffer = nullptr;
      require(gst_buffer_pool_acquire_buffer(pool, &source_buffer, nullptr) == GST_FLOW_OK,
              "failed to acquire encoded source buffer");
      GstBuffer* expected_parent = source_buffer;
      GstMemory* expected_memory = gst_buffer_peek_memory(source_buffer, 0);
      require(expected_memory != nullptr, "pooled encoded buffer should carry memory");
      GstMapInfo map{};
      require(gst_buffer_map(source_buffer, &map, GST_MAP_WRITE),
              "failed to map encoded source buffer");
      const uint8_t payload[] = {0x00, 0x00, 0x01, 0x67};
      std::memcpy(map.data, payload, sizeof(payload));
      gst_buffer_unmap(source_buffer, &map);
      require(gst_buffer_add_custom_meta(source_buffer, "GstSimaMeta") != nullptr,
              "failed to attach source GstSimaMeta");
      require(
          update_simaai_meta_fields(source_buffer, std::nullopt, 0, 0, std::nullopt, std::nullopt),
          "failed to initialize source GstSimaMeta");
      require(write_sample_timing_to_gst_buffer(source_buffer, SampleTimingOverrides{}),
              "failed to initialize source timing metadata");

      GstSample* gst_sample = gst_sample_new(source_buffer, caps, nullptr, nullptr);
      gst_buffer_unref(source_buffer);
      require(gst_sample != nullptr, "failed to create pooled encoded GstSample");
      Sample holder_sample = sample_from_gst_encoded(gst_sample, h264_caps);
      gst_sample_unref(gst_sample);
      holder_sample.tensors.front().device.type = DeviceType::DSP;
      holder_sample.tensors.front().storage->device.type = DeviceType::DSP;
      // Differ from the pooled buffer metadata so the push path must create a writable clone.
      holder_sample.input_seq = 1;
      holder_sample.orig_input_seq = 1;

      auto gate = std::make_shared<pipeline_internal::HolderLoanGate>(1);
      std::string loan_error;
      require(pipeline_internal::attach_zero_copy_loan_to_sample(holder_sample, gate, &loan_error),
              loan_error.empty() ? "failed to attach zero-copy holder loan" : loan_error.c_str());
      require(gate->inflight() == 1, "device-backed fixture should acquire one holder loan");

      InputOptions src_opt;
      src_opt.payload_type = PayloadType::Encoded;
      src_opt.format = FormatTag::H264;
      src_opt.caps_override = h264_caps;
      src_opt.memory_policy = sima_test::legacy_input_policy::Cma;
      src_opt.block = true;

      GstElement* pipeline = gst_pipeline_new("zero-copy-parent-lifetime");
      GstElement* appsrc = gst_element_factory_make("appsrc", "mysrc");
      GstElement* appsink = gst_element_factory_make("appsink", "mysink");
      require(pipeline != nullptr && appsrc != nullptr && appsink != nullptr,
              "failed to create holder transfer test pipeline");
      g_object_set(appsrc, "is-live", TRUE, "format", GST_FORMAT_TIME, "block", TRUE, nullptr);
      g_object_set(appsink, "sync", FALSE, "max-buffers", 1U, "drop", FALSE, "enable-last-sample",
                   FALSE, nullptr);
      gst_app_src_set_caps(GST_APP_SRC(appsrc), caps);
      gst_bin_add_many(GST_BIN(pipeline), appsrc, appsink, nullptr);
      require(gst_element_link(appsrc, appsink), "failed to link holder transfer test pipeline");
      appsrc = gst_bin_get_by_name(GST_BIN(pipeline), "mysrc");
      appsink = gst_bin_get_by_name(GST_BIN(pipeline), "mysink");
      require(appsrc != nullptr && appsink != nullptr,
              "failed to retain holder transfer test elements");
      require(gst_element_set_state(pipeline, GST_STATE_PLAYING) != GST_STATE_CHANGE_FAILURE,
              "failed to start holder transfer test pipeline");

      InputStreamOptions stream_opt;
      stream_opt.copy_input = false;
      stream_opt.require_device_visible_input = true;
      InputStream stream =
          InputStream::create(pipeline, appsrc, appsink, derive_sample_spec_or_throw(holder_sample),
                              src_opt, stream_opt, {}, nullptr);
      require(stream.try_push_message(holder_sample), "pooled holder-backed encoded push failed");
      holder_sample = Sample{};

      GstSample* pulled = gst_app_sink_try_pull_sample(GST_APP_SINK(appsink), GST_SECOND);
      require(pulled != nullptr, "pooled holder-backed encoded pull timed out");
      require(gate->inflight() == 1,
              "downstream transfer buffer should retain the input holder loan");
      GstBuffer* transfer_buffer = gst_sample_get_buffer(pulled);
      GstCustomMeta* transfer_meta = gst_buffer_get_custom_meta(transfer_buffer, "GstSimaMeta");
      GstStructure* transfer_structure =
          transfer_meta ? gst_custom_meta_get_structure(transfer_meta) : nullptr;
      gint64 transfer_input_seq = -1;
      require(transfer_structure &&
                  gst_structure_get_int64(transfer_structure, "input-seq", &transfer_input_seq) &&
                  transfer_input_seq == 1,
              "zero-copy transfer should contain the updated metadata from the writable clone");
      require(gst_buffer_peek_memory(transfer_buffer, 0) == expected_memory,
              "zero-copy transfer should preserve the original pooled memory");

      GstBufferPoolAcquireParams acquire_params{};
      acquire_params.flags = GST_BUFFER_POOL_ACQUIRE_FLAG_DONTWAIT;
      GstBuffer* blocked_buffer = nullptr;
      const GstFlowReturn blocked_flow =
          gst_buffer_pool_acquire_buffer(pool, &blocked_buffer, &acquire_params);
      if (blocked_buffer) {
        gst_buffer_unref(blocked_buffer);
      }
      require(blocked_flow != GST_FLOW_OK,
              "source buffer pool must not reacquire a buffer retained by a zero-copy transfer");

      GstBuffer* downstream_copy = gst_buffer_new();
      require(downstream_copy != nullptr, "failed to allocate downstream zero-copy view");
      const GstBufferCopyFlags copy_flags =
          static_cast<GstBufferCopyFlags>(GST_BUFFER_COPY_FLAGS | GST_BUFFER_COPY_TIMESTAMPS |
                                          GST_BUFFER_COPY_META | GST_BUFFER_COPY_MEMORY);
      require(gst_buffer_copy_into(downstream_copy, transfer_buffer, copy_flags, 0, -1),
              "failed to copy downstream zero-copy view");
      gst_sample_unref(pulled);
      stream.close();

      blocked_buffer = nullptr;
      const GstFlowReturn copied_view_blocked_flow =
          gst_buffer_pool_acquire_buffer(pool, &blocked_buffer, &acquire_params);
      if (blocked_buffer) {
        gst_buffer_unref(blocked_buffer);
      }
      require(copied_view_blocked_flow != GST_FLOW_OK,
              "source pool must remain blocked while a downstream zero-copy view is alive");
      gst_buffer_unref(downstream_copy);

      GstBuffer* reacquired_buffer = nullptr;
      GstFlowReturn reacquire_flow = GST_FLOW_EOS;
      for (int attempt = 0; attempt < 100 && reacquire_flow != GST_FLOW_OK; ++attempt) {
        reacquire_flow = gst_buffer_pool_acquire_buffer(pool, &reacquired_buffer, &acquire_params);
        if (reacquire_flow != GST_FLOW_OK) {
          std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
      }
      require(reacquire_flow == GST_FLOW_OK,
              "source buffer should return to its pool after transfer release");
      require(reacquired_buffer == expected_parent,
              "source pool should recycle the original buffer after transfer release");
      require(gate->inflight() == 0,
              "input holder loan should release with the downstream transfer buffer");

      GstCustomMeta* legacy_meta = gst_buffer_add_custom_meta(reacquired_buffer, "GstSimaMeta");
      GstStructure* legacy_structure =
          legacy_meta ? gst_custom_meta_get_structure(legacy_meta) : nullptr;
      require(legacy_structure != nullptr, "failed to attach legacy GstSimaMeta");
      require(update_simaai_meta_fields(reacquired_buffer, std::nullopt, 2, 2, std::nullopt,
                                        std::nullopt),
              "failed to initialize legacy GstSimaMeta");
      GstBuffer* legacy_view = gst_buffer_new();
      require(legacy_view != nullptr, "failed to allocate legacy zero-copy view");
      require(gst_buffer_copy_into(legacy_view, reacquired_buffer, copy_flags, 0, -1),
              "failed to create legacy zero-copy view");
      require(gst_buffer_add_parent_buffer_meta(legacy_view, reacquired_buffer) != nullptr,
              "failed to retain legacy pooled parent");
      GstBuffer* nested_view = gst_buffer_new();
      require(nested_view != nullptr, "failed to allocate nested zero-copy view");
      require(gst_buffer_copy_into(nested_view, legacy_view, copy_flags, 0, -1),
              "failed to create nested zero-copy view");
      require(gst_buffer_add_parent_buffer_meta(nested_view, legacy_view) != nullptr,
              "failed to retain intermediate zero-copy view");
      GstSample* legacy_gst_sample = gst_sample_new(nested_view, caps, nullptr, nullptr);
      gst_buffer_unref(nested_view);
      gst_buffer_unref(legacy_view);
      gst_buffer_unref(reacquired_buffer);
      require(legacy_gst_sample != nullptr, "failed to create legacy metadata GstSample");
      Sample legacy_holder_sample = sample_from_gst_encoded(legacy_gst_sample, h264_caps);
      gst_sample_unref(legacy_gst_sample);
      legacy_holder_sample.tensors.front().device.type = DeviceType::DSP;
      legacy_holder_sample.tensors.front().storage->device.type = DeviceType::DSP;
      legacy_holder_sample.input_seq = 3;
      legacy_holder_sample.orig_input_seq = 3;
      require(sample_timing_overrides_from_sample(legacy_holder_sample).empty(),
              "legacy holder fixture must not carry a timing override");

      GstElement* legacy_pipeline = gst_pipeline_new("legacy-meta-zero-copy");
      GstElement* legacy_appsrc = gst_element_factory_make("appsrc", "legacy-src");
      GstElement* legacy_appsink = gst_element_factory_make("appsink", "legacy-sink");
      require(legacy_pipeline != nullptr && legacy_appsrc != nullptr && legacy_appsink != nullptr,
              "failed to create legacy metadata holder pipeline");
      g_object_set(legacy_appsrc, "is-live", TRUE, "format", GST_FORMAT_TIME, "block", TRUE,
                   nullptr);
      g_object_set(legacy_appsink, "sync", FALSE, "max-buffers", 1U, "drop", FALSE,
                   "enable-last-sample", FALSE, nullptr);
      gst_app_src_set_caps(GST_APP_SRC(legacy_appsrc), caps);
      gst_bin_add_many(GST_BIN(legacy_pipeline), legacy_appsrc, legacy_appsink, nullptr);
      require(gst_element_link(legacy_appsrc, legacy_appsink),
              "failed to link legacy metadata holder pipeline");
      legacy_appsrc = gst_bin_get_by_name(GST_BIN(legacy_pipeline), "legacy-src");
      legacy_appsink = gst_bin_get_by_name(GST_BIN(legacy_pipeline), "legacy-sink");
      require(legacy_appsrc != nullptr && legacy_appsink != nullptr,
              "failed to retain legacy metadata holder elements");
      require(gst_element_set_state(legacy_pipeline, GST_STATE_PLAYING) != GST_STATE_CHANGE_FAILURE,
              "failed to start legacy metadata holder pipeline");
      InputStream legacy_stream = InputStream::create(
          legacy_pipeline, legacy_appsrc, legacy_appsink,
          derive_sample_spec_or_throw(legacy_holder_sample), src_opt, stream_opt, {}, nullptr);
      require(legacy_stream.try_push_message(legacy_holder_sample),
              "legacy metadata holder push should create a writable metadata view");
      legacy_holder_sample = Sample{};

      GstSample* legacy_pulled =
          gst_app_sink_try_pull_sample(GST_APP_SINK(legacy_appsink), GST_SECOND);
      require(legacy_pulled != nullptr, "legacy metadata holder pull timed out");
      GstBuffer* legacy_transfer_buffer = gst_sample_get_buffer(legacy_pulled);
      require(legacy_transfer_buffer != expected_parent,
              "metadata update should use a zero-copy transfer envelope");
      GstCustomMeta* legacy_transfer_meta =
          gst_buffer_get_custom_meta(legacy_transfer_buffer, "GstSimaMeta");
      GstStructure* legacy_transfer_structure =
          legacy_transfer_meta ? gst_custom_meta_get_structure(legacy_transfer_meta) : nullptr;
      gint64 legacy_transfer_input_seq = -1;
      require(legacy_transfer_structure &&
                  gst_structure_get_int64(legacy_transfer_structure, "input-seq",
                                          &legacy_transfer_input_seq) &&
                  legacy_transfer_input_seq == 3,
              "writable metadata view should contain the updated input sequence");
      require(gst_buffer_peek_memory(legacy_transfer_buffer, 0) == expected_memory,
              "no-loan transfer should preserve the original pooled memory");

      Sample replay_sample = sample_from_gst_encoded(legacy_pulled, h264_caps);
      replay_sample.tensors.front().device.type = DeviceType::DSP;
      replay_sample.tensors.front().storage->device.type = DeviceType::DSP;
      replay_sample.input_seq = 4;
      replay_sample.orig_input_seq = 4;
      gst_sample_unref(legacy_pulled);
      require(legacy_stream.try_push_message(replay_sample),
              "replayed transfer should create another writable metadata view");
      replay_sample = Sample{};

      legacy_pulled = gst_app_sink_try_pull_sample(GST_APP_SINK(legacy_appsink), GST_SECOND);
      require(legacy_pulled != nullptr, "replayed metadata holder pull timed out");
      legacy_transfer_buffer = gst_sample_get_buffer(legacy_pulled);
      legacy_transfer_meta = gst_buffer_get_custom_meta(legacy_transfer_buffer, "GstSimaMeta");
      legacy_transfer_structure =
          legacy_transfer_meta ? gst_custom_meta_get_structure(legacy_transfer_meta) : nullptr;
      legacy_transfer_input_seq = -1;
      require(legacy_transfer_structure &&
                  gst_structure_get_int64(legacy_transfer_structure, "input-seq",
                                          &legacy_transfer_input_seq) &&
                  legacy_transfer_input_seq == 4,
              "replayed writable view should contain the updated input sequence");
      require(gst_buffer_peek_memory(legacy_transfer_buffer, 0) == expected_memory,
              "replayed transfer should preserve the original pooled memory");

      blocked_buffer = nullptr;
      const GstFlowReturn legacy_blocked_flow =
          gst_buffer_pool_acquire_buffer(pool, &blocked_buffer, &acquire_params);
      if (blocked_buffer) {
        gst_buffer_unref(blocked_buffer);
      }
      require(legacy_blocked_flow != GST_FLOW_OK,
              "source pool must not reacquire a no-loan holder retained downstream");
      gst_sample_unref(legacy_pulled);
      legacy_stream.close();

      reacquired_buffer = nullptr;
      reacquire_flow = GST_FLOW_EOS;
      for (int attempt = 0; attempt < 100 && reacquire_flow != GST_FLOW_OK; ++attempt) {
        reacquire_flow = gst_buffer_pool_acquire_buffer(pool, &reacquired_buffer, &acquire_params);
        if (reacquire_flow != GST_FLOW_OK) {
          std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
      }
      require(reacquire_flow == GST_FLOW_OK,
              "nested metadata source buffer should return to its pool after transfer release");
      require(reacquired_buffer == expected_parent,
              "nested metadata source pool should recycle the original buffer");

      // Reuse the same one-buffer pool root across two independent appsrc
      // consumers. This mirrors a graph fan-out where encoder and detector
      // branches both create a zero-copy transfer proxy for one camera frame.
      GstBuffer* fanout_parent = reacquired_buffer;
      GstMemory* fanout_memory = gst_buffer_peek_memory(reacquired_buffer, 0);
      require(fanout_memory == expected_memory,
              "fan-out fixture should reuse the original pooled memory");
      GstSample* fanout_gst_sample = gst_sample_new(reacquired_buffer, caps, nullptr, nullptr);
      gst_buffer_unref(reacquired_buffer);
      reacquired_buffer = nullptr;
      require(fanout_gst_sample != nullptr, "failed to create fan-out pooled GstSample");
      Sample fanout_holder_sample = sample_from_gst_encoded(fanout_gst_sample, h264_caps);
      gst_sample_unref(fanout_gst_sample);
      fanout_holder_sample.tensors.front().device.type = DeviceType::DSP;
      fanout_holder_sample.tensors.front().storage->device.type = DeviceType::DSP;
      fanout_holder_sample.input_seq = 5;
      fanout_holder_sample.orig_input_seq = 5;

      const auto make_fanout_stream = [&](const char* pipeline_name, const char* appsrc_name,
                                          const char* appsink_name,
                                          GstElement** appsink_out) -> InputStream {
        GstElement* fanout_pipeline = gst_pipeline_new(pipeline_name);
        GstElement* fanout_appsrc = gst_element_factory_make("appsrc", appsrc_name);
        GstElement* fanout_appsink = gst_element_factory_make("appsink", appsink_name);
        require(fanout_pipeline != nullptr && fanout_appsrc != nullptr && fanout_appsink != nullptr,
                "failed to create fan-out holder transfer pipeline");
        g_object_set(fanout_appsrc, "is-live", TRUE, "format", GST_FORMAT_TIME, "block", TRUE,
                     nullptr);
        g_object_set(fanout_appsink, "sync", FALSE, "max-buffers", 1U, "drop", FALSE,
                     "enable-last-sample", FALSE, nullptr);
        gst_app_src_set_caps(GST_APP_SRC(fanout_appsrc), caps);
        gst_bin_add_many(GST_BIN(fanout_pipeline), fanout_appsrc, fanout_appsink, nullptr);
        require(gst_element_link(fanout_appsrc, fanout_appsink),
                "failed to link fan-out holder transfer pipeline");
        fanout_appsrc = gst_bin_get_by_name(GST_BIN(fanout_pipeline), appsrc_name);
        fanout_appsink = gst_bin_get_by_name(GST_BIN(fanout_pipeline), appsink_name);
        require(fanout_appsrc != nullptr && fanout_appsink != nullptr,
                "failed to retain fan-out holder transfer elements");
        require(gst_element_set_state(fanout_pipeline, GST_STATE_PLAYING) !=
                    GST_STATE_CHANGE_FAILURE,
                "failed to start fan-out holder transfer pipeline");
        *appsink_out = fanout_appsink;
        return InputStream::create(fanout_pipeline, fanout_appsrc, fanout_appsink,
                                   derive_sample_spec_or_throw(fanout_holder_sample), src_opt,
                                   stream_opt, {}, nullptr);
      };

      GstElement* fanout_appsink_a = nullptr;
      GstElement* fanout_appsink_b = nullptr;
      InputStream fanout_stream_a = make_fanout_stream("zero-copy-fanout-a", "fanout-src-a",
                                                       "fanout-sink-a", &fanout_appsink_a);
      InputStream fanout_stream_b = make_fanout_stream("zero-copy-fanout-b", "fanout-src-b",
                                                       "fanout-sink-b", &fanout_appsink_b);
      require(fanout_stream_a.try_push_message(fanout_holder_sample),
              "first fan-out holder push failed");
      require(fanout_stream_b.try_push_message(fanout_holder_sample),
              "second fan-out holder push failed");

      GstSample* fanout_pulled_a =
          gst_app_sink_try_pull_sample(GST_APP_SINK(fanout_appsink_a), GST_SECOND);
      GstSample* fanout_pulled_b =
          gst_app_sink_try_pull_sample(GST_APP_SINK(fanout_appsink_b), GST_SECOND);
      require(fanout_pulled_a != nullptr && fanout_pulled_b != nullptr,
              "fan-out holder pull timed out");
      GstBuffer* fanout_transfer_a = gst_sample_get_buffer(fanout_pulled_a);
      GstBuffer* fanout_transfer_b = gst_sample_get_buffer(fanout_pulled_b);
      require(fanout_transfer_a != fanout_transfer_b,
              "fan-out branches should own distinct transfer buffers");
      require(gst_buffer_peek_memory(fanout_transfer_a, 0) == fanout_memory &&
                  gst_buffer_peek_memory(fanout_transfer_b, 0) == fanout_memory,
              "fan-out transfers should share the original pooled memory");
      GstParentBufferMeta* fanout_parent_meta_a =
          gst_buffer_get_parent_buffer_meta(fanout_transfer_a);
      GstParentBufferMeta* fanout_parent_meta_b =
          gst_buffer_get_parent_buffer_meta(fanout_transfer_b);
      require(fanout_parent_meta_a != nullptr && fanout_parent_meta_a->buffer != nullptr &&
                  fanout_parent_meta_b != nullptr && fanout_parent_meta_b->buffer != nullptr,
              "each fan-out transfer should retain a deferred parent proxy");
      require(fanout_parent_meta_a->buffer != fanout_parent_meta_b->buffer,
              "fan-out branches should own distinct deferred parent proxies");

      std::atomic<int> fanout_proxy_a_finalized{0};
      std::atomic<int> fanout_proxy_b_finalized{0};
      const auto count_proxy_finalization = [](gpointer data, GstMiniObject*) {
        static_cast<std::atomic<int>*>(data)->fetch_add(1, std::memory_order_relaxed);
      };
      gst_mini_object_weak_ref(GST_MINI_OBJECT_CAST(fanout_parent_meta_a->buffer),
                               count_proxy_finalization, &fanout_proxy_a_finalized);
      gst_mini_object_weak_ref(GST_MINI_OBJECT_CAST(fanout_parent_meta_b->buffer),
                               count_proxy_finalization, &fanout_proxy_b_finalized);
      const auto wait_for_proxy_finalization = [](const std::atomic<int>& count) {
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(1000);
        while (count.load(std::memory_order_relaxed) == 0 &&
               std::chrono::steady_clock::now() < deadline) {
          std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        return count.load(std::memory_order_relaxed) == 1;
      };

      fanout_holder_sample = Sample{};
      fanout_stream_a.close();
      fanout_stream_b.close();

      gst_sample_unref(fanout_pulled_a);
      require(wait_for_proxy_finalization(fanout_proxy_a_finalized),
              "first fan-out proxy should finalize with its branch");
      require(fanout_proxy_b_finalized.load(std::memory_order_relaxed) == 0,
              "second fan-out proxy must remain alive with its branch");
      std::this_thread::sleep_for(std::chrono::milliseconds(10));
      blocked_buffer = nullptr;
      const GstFlowReturn one_branch_blocked_flow =
          gst_buffer_pool_acquire_buffer(pool, &blocked_buffer, &acquire_params);
      if (blocked_buffer) {
        gst_buffer_unref(blocked_buffer);
      }
      require(one_branch_blocked_flow != GST_FLOW_OK,
              "source pool must remain blocked while one fan-out branch is alive");

      gst_sample_unref(fanout_pulled_b);
      require(wait_for_proxy_finalization(fanout_proxy_b_finalized),
              "second fan-out proxy should finalize with its branch");
      GstBuffer* fanout_reacquired_buffer = nullptr;
      GstFlowReturn fanout_reacquire_flow = GST_FLOW_EOS;
      for (int attempt = 0; attempt < 100 && fanout_reacquire_flow != GST_FLOW_OK; ++attempt) {
        fanout_reacquire_flow =
            gst_buffer_pool_acquire_buffer(pool, &fanout_reacquired_buffer, &acquire_params);
        if (fanout_reacquire_flow != GST_FLOW_OK) {
          std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
      }
      require(fanout_reacquire_flow == GST_FLOW_OK,
              "source buffer should return to its pool after every fan-out branch releases it");
      require(fanout_reacquired_buffer == fanout_parent,
              "fan-out source pool should recycle the original buffer");
      require(gst_buffer_peek_memory(fanout_reacquired_buffer, 0) == fanout_memory,
              "fan-out source pool should recycle the original memory");
      gst_buffer_unref(fanout_reacquired_buffer);
      require(gst_buffer_pool_set_active(pool, FALSE),
              "failed to deactivate encoded source buffer pool");
      gst_object_unref(pool);
      gst_caps_unref(caps);
    }

    {
      Sample holder_sample = sample_from_gst_encoded(h264_gst.get(), h264_caps);
      require_encoded_holder_sample(holder_sample, EncodedSpec::Codec::H264,
                                    "holder-backed encoded input");

      Graph p;
      InputOptions src_opt;
      src_opt.payload_type = PayloadType::Encoded;
      src_opt.format = FormatTag::H264;
      src_opt.caps_override = h264_caps;
      src_opt.memory_policy = sima_test::legacy_input_policy::SystemMemory;
      p.add(nodes::Input(src_opt));
      p.custom("fakesink name=encoded_holder_sink sync=false");

      RunOptions run_opt;
      Run run = p.build(Sample{holder_sample}, run_opt);
      require(run.push(Sample{holder_sample}), "holder-backed encoded Sample push failed");
      require(run.try_push_holder(holder_sample.tensors.front().storage->holder),
              "holder-only encoded push should reuse the saved full encoded spec");
      std::this_thread::sleep_for(std::chrono::milliseconds(100));
      require(run.last_error().empty(), "unexpected error after holder-backed encoded push");
    }

    {
      Graph p;
      InputOptions src_opt;
      src_opt.payload_type = simaai::neat::PayloadType::Auto;
      src_opt.memory_policy = sima_test::legacy_input_policy::SystemMemory;
      p.add(nodes::Input(src_opt));
      p.custom("fakesink name=encoded_seed_caps_sink sync=false");

      RunOptions run_opt;
      Run run = p.build(Sample{h264_sample}, run_opt);
      const std::string pipeline = p.last_pipeline();
      require_contains(pipeline, "video/x-h264",
                       "encoded seed build should preserve H264 caps media");
      require_contains(pipeline, "stream-format=(string)byte-stream",
                       "encoded seed build should preserve H264 stream-format caps");
      require(pipeline.find("video/x-raw,format=ENCODED") == std::string::npos,
              "encoded seed build must not infer raw ENCODED caps");
      require(run.push(Sample{h264_sample}), "encoded seed caps push failed");
      std::this_thread::sleep_for(std::chrono::milliseconds(100));
      require(run.last_error().empty(), "unexpected error after encoded seed caps push");
    }

    Graph p;
    InputOptions src_opt;
    src_opt.payload_type = simaai::neat::PayloadType::Auto;
    src_opt.memory_policy = sima_test::legacy_input_policy::SystemMemory;
    p.add(nodes::Input(src_opt));
    p.custom("fakesink name=encoded_sink sync=false");

    RunOptions run_opt;
    Run run = p.build(Sample{sample}, run_opt);

    require(run.push(Sample{sample}), "encoded Sample push failed");
    Sample sample2 = make_encoded_sample(std::vector<uint8_t>(7, 0xCD), "video/x-h264");
    require(run.push(Sample{sample2}), "encoded Sample push2 failed");

    std::this_thread::sleep_for(std::chrono::milliseconds(100));
    require(run.last_error().empty(), "unexpected error after encoded pushes");

    Sample bad = make_encoded_sample(std::vector<uint8_t>(5, 0xEF), "video/x-h265");
    require(run.push(Sample{bad}), "encoded Sample push3 failed");

    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(500);
    while (std::chrono::steady_clock::now() < deadline) {
      if (!run.last_error().empty())
        break;
      std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    require(!run.last_error().empty(), "expected caps change error");
    require_contains(run.last_error(), "caps change", "caps change error missing detail");
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "[FAIL] " << e.what() << "\n";
    return 1;
  }
}
