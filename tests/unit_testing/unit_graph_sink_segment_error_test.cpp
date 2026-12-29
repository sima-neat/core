// A graph branch that ends in its own sink (as VideoSender ends in udpsink) has no Output to
// pull. When an element in that branch fails, the graph must stop with that element's error
// instead of running on with the branch silently dead. The branch's bus watch also races graph
// stop, which releases the branch pipeline before the watch thread is joined. It also covers
// source -> sink runs (no Input/Output), whose bus the application may read as well.
#include "gst/GstInit.h"
#include "internal/InputStream.h"
#include "nodes/common/Caps.h"
#include "nodes/common/Output.h"
#include "nodes/io/Input.h"
#include "pipeline/EncodedSampleUtil.h"
#include "pipeline/Graph.h"
#include "pipeline/internal/InputStreamUtil.h"
#include "pipeline/runtime/RunCore.h"
#include "test_utils.h"
#include "support/legacy_input_memory_policy.h"

#include <gst/gst.h>

#include <atomic>
#include <chrono>
#include <iostream>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

using namespace simaai::neat;

const std::string kCaps = "image/jpeg,width=(int)16,height=(int)16,framerate=(fraction)30/1";

InputOptions encoded_input_options() {
  InputOptions src_opt;
  src_opt.payload_type = PayloadType::Encoded;
  src_opt.format = FormatTag::ENCODED;
  src_opt.caps_override = kCaps;
  src_opt.memory_policy = sima_test::legacy_input_policy::SystemMemory;
  return src_opt;
}

Sample encoded_frame(int frame) {
  return make_encoded_sample(std::vector<uint8_t>{0xff, 0xd8, 0xff, 0xd9}, kCaps,
                             frame * 33333333LL, -1, 33333333LL);
}

// The watch may only touch a pipeline reference it owns: stop() must not free a pipeline the
// watch acquired, and a stopped stream must not hand out its released pipeline.
void check_acquired_pipeline_ref_outlives_stop() {
  GError* error = nullptr;
  GstElement* pipeline = gst_parse_launch(
      "appsrc name=src format=time caps=application/octet-stream ! fakesink sync=false", &error);
  if (error) {
    const std::string message = error->message ? error->message : "pipeline parse failed";
    g_error_free(error);
    throw std::runtime_error(message);
  }
  require(pipeline != nullptr, "expected a valid pipeline");
  GstElement* appsrc = gst_bin_get_by_name(GST_BIN(pipeline), "src");
  require(appsrc != nullptr, "appsrc is missing");
  require(gst_element_set_state(pipeline, GST_STATE_PLAYING) != GST_STATE_CHANGE_FAILURE,
          "failed to start the pipeline");

  SampleSpec spec;
  spec.kind = SampleMediaKind::Encoded;
  spec.caps_string = "application/octet-stream";
  spec.caps_key = capkey_from_spec(spec);
  InputStreamOptions stream_opt;
  stream_opt.teardown_policy = pipeline_internal::InputStreamTeardownPolicy::MustReachNull;
  InputStream stream =
      InputStream::create(pipeline, appsrc, nullptr, spec, InputOptions{}, stream_opt, {}, nullptr);

  GstElement* owned = stream.acquire_pipeline_ref();
  require(owned == pipeline, "a running stream must hand out its pipeline");
  static std::atomic<bool> finalized{false};
  g_object_weak_ref(G_OBJECT(owned), [](gpointer, GObject*) { finalized.store(true); }, nullptr);
  stream.stop();
  require(!finalized.load(), "stop() must not free a pipeline the watch acquired");
  GstState state = GST_STATE_VOID_PENDING;
  (void)gst_element_get_state(owned, &state, nullptr, 0);
  require(state == GST_STATE_NULL, "stop() must still tear the pipeline down");
  gst_object_unref(owned);
  // A GStreamer thread may still drop its own transient reference just after stop(); wait for
  // it, bounded, so a leaked reference still fails.
  for (int waited_ms = 0; !finalized.load() && waited_ms < 2000; ++waited_ms) {
    g_usleep(1000);
  }
  require(finalized.load(), "dropping the acquired reference must free the stopped pipeline");
  require(stream.acquire_pipeline_ref() == nullptr,
          "a stopped stream must not hand out its released pipeline");
  stream.close();
  require(stream.acquire_pipeline_ref() == nullptr, "a closed stream has no pipeline");
}

// Stop while the sink-only branch's watch is starting: graph stop releases the branch pipeline
// before it joins the watch, so a watch holding a borrowed pointer reads freed memory.
void race_graph_stop_with_sink_segment_watch() {
  for (int iter = 0; iter < 200; ++iter) {
    Graph source("sink_race_source");
    source.add(nodes::Input(encoded_input_options()));
    Graph pulled("sink_race_output");
    pulled.add(nodes::Output());
    Graph sink_only("sink_race_branch");
    sink_only.add(nodes::Custom("identity ! fakesink sync=false async=false"));
    Graph split("sink_race_split");
    split.connect(source, pulled);
    split.connect(source, sink_only);
    Run run = split.build();
    if (iter % 2 == 0) {
      require(run.push(encoded_frame(0)), "the first push must be accepted");
    }
    run.stop();
  }
}

// A live source that fails after 15 buffers (about half a second), well after build() returns.
const std::string kFailingLiveSource =
    "videotestsrc is-live=true pattern=black ! "
    "video/x-raw,format=RGB,width=64,height=48,framerate=30/1 ! identity error-after=15";
const std::string kSinkOnly = "fakesink sync=false async=false";

// The bus of a source -> sink run's pipeline, taken from the run as the PCIe pipeline builder
// takes it to wait for ERROR and EOS. The caller owns the reference.
GstBus* application_bus(Run& run) {
  const auto core = run_internal::core(run);
  GstElement* pipeline = core->pipeline.stream.pipeline_handle();
  if (!pipeline) {
    // connect(source, sink) runs the pipeline in a graph segment.
    for (const auto& segment : core->graph_execution().pipelines) {
      if (segment && segment->run_core) {
        pipeline = segment->run_core->pipeline.stream.pipeline_handle();
      }
    }
  }
  require(pipeline != nullptr, "the source->sink run has no pipeline handle");
  return gst_element_get_bus(pipeline);
}

// What a second reader of the bus gets when it asks for ERROR or EOS, as the PCIe pipeline
// builder does. GST_MESSAGE_UNKNOWN when neither arrives within two seconds.
GstMessageType next_error_or_eos(GstBus* bus) {
  GstMessage* msg = gst_bus_timed_pop_filtered(
      bus, 2 * GST_SECOND, static_cast<GstMessageType>(GST_MESSAGE_ERROR | GST_MESSAGE_EOS));
  const GstMessageType type = msg ? GST_MESSAGE_TYPE(msg) : GST_MESSAGE_UNKNOWN;
  if (msg) {
    gst_message_unref(msg);
  }
  return type;
}

// A source -> sink graph has no Output to pull, so the run must still notice an element error
// posted after build(): stop running and name the failing element. The ERROR must also stay on
// the bus for the application.
void require_source_sink_run_reports_element_error(const char* label, Graph& g) {
  Run run = g.build();
  GstBus* bus = application_bus(run);
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
  while (run.running() && std::chrono::steady_clock::now() < deadline) {
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
  }
  const bool still_running = run.running();
  const std::string error = run.last_error();
  // Read only after Core has reported, so a reader that Core raced would find the bus empty.
  const GstMessageType second_reader = next_error_or_eos(bus);
  gst_object_unref(bus);
  std::cout << "[INFO] " << label << ": running=" << still_running << " last_error='" << error
            << "' second_reader=" << gst_message_type_get_name(second_reader) << "\n";
  require(!still_running, std::string(label) +
                              ": source->sink run kept running with empty last_error() after "
                              "an element ERROR (running() still true 5 s after build())");
  require(error.find("identity") != std::string::npos,
          std::string(label) + ": last_error() should name the failing element, got '" + error +
              "'");
  require(second_reader == GST_MESSAGE_ERROR,
          std::string(label) + ": Core took the element ERROR off the bus the application reads");
  run.stop();
  require(run.last_error().find("identity") != std::string::npos,
          std::string(label) + ": last_error() must still hold the element error after stop()");
}

// A source that does not fail, so the source -> sink watch must stay quiet.
const std::string kHealthyLiveSource = "videotestsrc is-live=true pattern=black ! "
                                       "video/x-raw,format=RGB,width=64,height=48,framerate=30/1";

Graph make_source_sink_graph(const char* name, const std::string& source, bool connected) {
  Graph g(name);
  if (connected) {
    g.connect(nodes::Custom(source, InputRole::Source), nodes::Custom(kSinkOnly));
  } else {
    g.add(nodes::Custom(source, InputRole::Source));
    g.add(nodes::Custom(kSinkOnly));
  }
  return g;
}

void source_sink_graph_reports_element_error(bool connected) {
  const char* label = connected ? "connected source->sink" : "linear source->sink";
  Graph g =
      make_source_sink_graph(connected ? "source_sink_connected_error" : "source_sink_linear_error",
                             kFailingLiveSource, connected);
  require_source_sink_run_reports_element_error(label, g);
}

// A healthy source -> sink run keeps running, and stopping it must not record a teardown error.
void source_sink_healthy_run_reports_no_error(bool connected) {
  Graph g = make_source_sink_graph("source_sink_healthy", kHealthyLiveSource, connected);
  Run run = g.build();
  std::this_thread::sleep_for(std::chrono::seconds(1));
  std::cout << "[INFO] healthy " << (connected ? "connected" : "linear")
            << ": running=" << run.running() << " last_error='" << run.last_error() << "'\n";
  require(run.running(), "a healthy source->sink run must keep running");
  require(run.last_error().empty(), "a healthy source->sink run must not report an error");
  run.stop();
  require(!run.running(), "stop() must end the source->sink run");
  require(run.last_error().empty(), "stopping a healthy source->sink run must not record an error");
}

// A source that ends normally (EOS) must not be reported as an element error, and the EOS must
// stay on the bus for the application.
void source_sink_finite_source_reports_no_error(bool connected) {
  // Live, so the source ends about half a second after build() returns: build() itself drains
  // the messages posted during startup.
  Graph g = make_source_sink_graph("source_sink_finite",
                                   "videotestsrc is-live=true num-buffers=15 pattern=black ! "
                                   "video/x-raw,format=RGB,width=64,height=48,framerate=30/1",
                                   connected);
  Run run = g.build();
  GstBus* bus = application_bus(run);
  // Long enough for the source to finish and for Core to have polled many times since.
  std::this_thread::sleep_for(std::chrono::milliseconds(1500));
  const GstMessageType second_reader = next_error_or_eos(bus);
  gst_object_unref(bus);
  std::cout << "[INFO] finite " << (connected ? "connected" : "linear")
            << ": running=" << run.running() << " last_error='" << run.last_error()
            << "' second_reader=" << gst_message_type_get_name(second_reader) << "\n";
  require(run.last_error().empty(), "a source that reached EOS must not report an error");
  require(second_reader == GST_MESSAGE_EOS,
          "Core discarded the EOS from the bus the application reads");
  run.stop();
}

// A failed build (export path cannot be written) of a source -> sink graph must not leave a
// started pipeline whose later element ERROR crashes the process.
void source_sink_failed_build_survives_late_element_error(bool connected) {
  Graph g = make_source_sink_graph("source_sink_export_fail", kFailingLiveSource, connected);
  RunOptions opt;
  opt.run_export.path = "/dev/null/run.json";
  bool threw = false;
  try {
    Run run = g.build(opt);
  } catch (const std::runtime_error& e) {
    threw = true;
    std::cout << "[INFO] export failure " << (connected ? "connected" : "linear")
              << ": build threw '" << e.what() << "'\n";
  }
  require(threw, "build() must throw when the run export path cannot be written");
  std::this_thread::sleep_for(std::chrono::milliseconds(1500));
}

// Stop right after build() while the source -> sink graph's watch is starting.
void race_graph_stop_with_source_sink_watch() {
  for (int iter = 0; iter < 50; ++iter) {
    for (const bool connected : {false, true}) {
      Graph g = make_source_sink_graph("source_sink_race", kHealthyLiveSource, connected);
      Run run = g.build();
      run.stop();
    }
  }
}

} // namespace

int main() {
  try {
    gst_init_once();
    check_acquired_pipeline_ref_outlives_stop();
    race_graph_stop_with_sink_segment_watch();
    const InputOptions src_opt = encoded_input_options();
    Graph source("sink_error_source");
    source.add(nodes::Input(src_opt));
    Graph pulled("sink_error_output");
    pulled.add(nodes::Output());
    Graph failing("sink_error_branch");
    failing.add(nodes::Custom("identity error-after=3 ! fakesink sync=false async=false"));
    Graph split("sink_error_split");
    split.connect(source, pulled);
    split.connect(source, failing);
    Run run = split.build();

    bool stopped = false;
    for (int frame = 0; frame < 200 && !stopped; ++frame) {
      try {
        if (!run.push(encoded_frame(frame)) || !run.pull(1000).has_value()) {
          stopped = true;
        }
      } catch (const std::exception&) {
        stopped = true;
      }
    }
    const std::string error = run.last_error();
    std::cout << "[INFO] last_error: " << error << "\n";
    require(stopped, "the graph kept running after its sink-only branch failed");
    require(error.find("identity") != std::string::npos,
            "the graph error should name the failing sink-only branch element");
    run.stop();
    source_sink_graph_reports_element_error(false);
    source_sink_graph_reports_element_error(true);
    source_sink_healthy_run_reports_no_error(false);
    source_sink_healthy_run_reports_no_error(true);
    source_sink_finite_source_reports_no_error(false);
    source_sink_finite_source_reports_no_error(true);
    race_graph_stop_with_source_sink_watch();
    source_sink_failed_build_survives_late_element_error(false);
    source_sink_failed_build_survives_late_element_error(true);
  } catch (const std::exception& e) {
    return fail_test(e.what());
  }
  std::cout << "[OK] unit_graph_sink_segment_error_test\n";
  return 0;
}
