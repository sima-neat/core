#include "neat.h"
#include "gst/GstInit.h"
#include "nodes/groups/RtspEncodedInput.h"
#include "test_utils.h"
#include "runtime_test_utils.h"
#include "pipeline/ErrorCodes.h"
#include "pipeline/runtime/RunCore.h"
#include "pipeline/runtime/ExecutionGraphPlan.h"

#include <gst/rtsp-server/rtsp-server.h>

#include <chrono>
#include <iostream>
#include <memory>
#include <mutex>
#include <thread>
#include <unistd.h>
#include <vector>

namespace {
using namespace simaai::neat;
using namespace std::chrono_literals;

struct RecordingMedia {
  GstRTSPMedia parent;
};
using RecordingMediaClass = GstRTSPMediaClass;
G_DEFINE_TYPE(RecordingMedia, recording_media, GST_TYPE_RTSP_MEDIA)

void recording_media_init(RecordingMedia*) {}

void recording_media_class_init(RecordingMediaClass* klass) {
  klass->setup_sdp = [](GstRTSPMedia* self, GstSDPMessage* sdp, GstSDPInfo* info) -> gboolean {
    if (!GST_RTSP_MEDIA_CLASS(recording_media_parent_class)->setup_sdp(self, sdp, info))
      return FALSE;
    auto* media = &g_array_index(sdp->medias, GstSDPMedia, 0);
    for (guint i = gst_sdp_media_attributes_len(media); i > 0; --i) {
      if (g_str_equal(gst_sdp_media_get_attribute(media, i - 1)->key, "framerate"))
        gst_sdp_media_remove_attribute(media, i - 1);
    }
    const int fps = GPOINTER_TO_INT(g_object_get_data(G_OBJECT(self), "advertised-fps"));
    if (fps > 0)
      gst_sdp_media_add_attribute(media, "framerate", std::to_string(fps).c_str());
    return TRUE;
  };
}

class Publisher {
public:
  Publisher()
      : port(sima_test::allocate_local_rtsp_port()), context(g_main_context_new()),
        loop(g_main_loop_new(context, FALSE)), worker([this] { g_main_loop_run(loop); }) {}
  ~Publisher() {
    stop();
    g_main_loop_quit(loop);
    worker.join();
    for (auto* gate : gates)
      gst_object_unref(gate);
    g_main_loop_unref(loop);
    g_main_context_unref(context);
  }

  void start(const char* pattern = "smpte", const std::string& recording_pipeline = {},
             int advertised_fps = 0, int live_frames = -1) {
    server = gst_rtsp_server_new();
    gst_rtsp_server_set_service(server, std::to_string(port).c_str());
    GstRTSPMediaFactory* factory = gst_rtsp_media_factory_new();
    std::string launch;
    if (!recording_pipeline.empty()) {
      gst_rtsp_media_factory_set_media_gtype(factory, recording_media_get_type());
      g_object_set_data(G_OBJECT(factory), "advertised-fps", GINT_TO_POINTER(advertised_fps));
      launch = recording_pipeline;
    } else {
      launch = std::string("( videotestsrc is-live=true pattern=") + pattern +
               " num-buffers=" + std::to_string(live_frames) +
               " ! video/x-raw,format=I420,width=160,height=120,framerate=20/1 "
               "! valve name=gate ! jpegenc ! rtpjpegpay name=pay0 pt=26 )";
    }
    gst_rtsp_media_factory_set_launch(factory, launch.c_str());
    g_signal_connect(
        factory, "media-configure",
        G_CALLBACK(+[](GstRTSPMediaFactory* factory, GstRTSPMedia* media, gpointer data) {
          auto& self = *static_cast<Publisher*>(data);
          g_object_set_data(G_OBJECT(media), "advertised-fps",
                            g_object_get_data(G_OBJECT(factory), "advertised-fps"));
          GstElement* pipeline = gst_rtsp_media_get_element(media);
          GstElement* gate = gst_bin_get_by_name(GST_BIN(pipeline), "gate");
          gst_object_unref(pipeline);
          std::lock_guard<std::mutex> lock(self.mutex);
          if (gate)
            self.gates.push_back(gate);
        }),
        this);
    GstRTSPMountPoints* mounts = gst_rtsp_server_get_mount_points(server);
    gst_rtsp_mount_points_add_factory(mounts, "/camera", factory);
    g_object_unref(mounts);
    source_id = gst_rtsp_server_attach(server, context);
    require(source_id != 0, "RTSP publisher failed to bind");
  }

  void stop() {
    if (!server)
      return;
    if (auto* source = g_main_context_find_source_by_id(context, source_id))
      g_source_destroy(source);
    gst_rtsp_server_client_filter(
        server,
        +[](GstRTSPServer*, GstRTSPClient* client, gpointer) -> GstRTSPFilterResult {
          gst_rtsp_client_close(client);
          return GST_RTSP_FILTER_REMOVE;
        },
        nullptr);
    g_object_unref(server);
    server = nullptr;
  }

  void silence() {
    std::lock_guard<std::mutex> lock(mutex);
    require(!gates.empty(), "publisher has no active media");
    g_object_set(gates.back(), "drop", TRUE, nullptr);
  }

  std::size_t connections() {
    std::lock_guard<std::mutex> lock(mutex);
    return gates.size();
  }

  std::string url() const {
    return "rtsp://127.0.0.1:" + std::to_string(port) + "/camera";
  }

private:
  int port;
  GMainContext* context;
  GMainLoop* loop;
  std::thread worker;
  GstRTSPServer* server = nullptr;
  guint source_id = 0;
  std::mutex mutex;
  std::vector<GstElement*> gates;
};

Graph source(const Publisher& publisher, int timeout = 1, int attempts = -1, int fps = 20) {
  nodes::groups::RtspEncodedInputOptions options;
  options.url = publisher.url();
  options.codec = nodes::groups::RtspCodec::MJPEG;
  options.source_fps = fps;
  options.reconnect_interval_sec = timeout;
  options.reconnect_attempts = attempts;
  return nodes::groups::RtspEncodedInput(options);
}

Sample frame(Run& run, const std::string& name, int timeout = 6000) {
  Sample sample;
  PullError error;
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout);
  while (std::chrono::steady_clock::now() < deadline) {
    const auto status = run.pull(name, 100, sample, &error);
    if (status == PullStatus::Ok) {
      require(!sample.tensors.empty(), "RTSP output is empty");
      return sample;
    }
    require(status == PullStatus::Timeout, "RTSP output failed: " + error.message);
  }
  throw std::runtime_error("RTSP source did not produce a frame: " + name);
}

void closed(Run& run, const std::string& name, const std::string& source_name) {
  Sample sample;
  PullError error;
  const auto deadline = std::chrono::steady_clock::now() + 5s;
  while (std::chrono::steady_clock::now() < deadline) {
    const auto status = run.pull(name, 100, sample, &error);
    if (status == PullStatus::Closed) {
      require(error.code == error_codes::kRtspConnectionFailed,
              "exhaustion lost connection-failure detail: " + error.code + " " + error.message);
      require(error.source == source_name, "lost source name: " + error.source);
      return;
    }
    require(status != PullStatus::Error,
            "retry exhaustion stopped the whole Run: " + error.message);
  }
  throw std::runtime_error("retry budget did not close the source");
}
void transition(Run& run, SourceStatus expected) {
  const auto deadline = std::chrono::steady_clock::now() + 2s;
  while (std::chrono::steady_clock::now() < deadline) {
    if (auto event = run.poll_source_event()) {
      require(event->source == "src7" && event->status == expected,
              "unexpected source transition for " + event->source);
      return;
    }
    std::this_thread::sleep_for(10ms);
  }
  throw std::runtime_error("missing source transition");
}

void check_open_ended_playback(int interval) {
  constexpr int frames_per_session = 12;
  Publisher publisher;
  publisher.start("smpte", {}, 0, frames_per_session);
  Graph graph;
  graph.add(source(publisher, interval, 1).set_name("src7"));
  graph.add(nodes::Output("video", OutputOptions::EveryFrame()));
  Run run = graph.build();
  frame(run, "video");
  if (interval == 0) {
    closed(run, "video", "src7");
    transition(run, SourceStatus::Disconnected);
    require(publisher.connections() == 1, "disabled retry opened another session");
  } else {
    // Receiving more than one session can send proves replacement media reached the app.
    for (int i = 0; i < frames_per_session; ++i)
      frame(run, "video");
    transition(run, SourceStatus::Reconnecting);
    transition(run, SourceStatus::Recovered);
    require(publisher.connections() >= 2, "sender BYE did not open a new session");
  }
}

void check_decoded_frame_ids_after_reconnect() {
  Publisher publisher;
  publisher.start("smpte",
                  "( videotestsrc is-live=true num-buffers=15 ! "
                  "video/x-raw,format=I420,width=640,height=384,framerate=15/1 ! "
                  "valve name=gate ! openh264enc ! h264parse ! "
                  "rtph264pay config-interval=-1 name=pay0 pt=96 )",
                  15);
  nodes::groups::RtspEncodedInputOptions options;
  options.url = publisher.url();
  options.source_fps = 15;
  options.fallback_h264_width = 640;
  options.fallback_h264_height = 384;
  options.reconnect_interval_sec = 1;
  options.reconnect_attempts = 2;
  Graph graph;
  graph.add(nodes::groups::RtspEncodedInput(options).set_name("src7"));
  graph.add(nodes::SimaDecode({.dec_width = 640, .dec_height = 384, .dec_fps = 15}));
  graph.add(nodes::Output("decoded", OutputOptions::EveryFrame()));
  Run run = graph.build();
  // A live publisher ends each session after 15 frames. Pull beyond the first
  // session, allowing a decoder reset to restart its own sequence at zero.
  auto previous = frame(run, "decoded").frame_id;
  require(previous == 0, "first RTSP decoder frame did not start at zero");
  for (int i = 1; i < 18; ++i) {
    const auto id = frame(run, "decoded").frame_id;
    require(id > previous || (id == 0 && previous > 0 && publisher.connections() >= 2),
            "invalid RTSP frame sequence around reconnect");
    previous = id;
  }
  transition(run, SourceStatus::Reconnecting);
  transition(run, SourceStatus::Recovered);
  require(publisher.connections() >= 2, "decoded frames did not span two RTSP sessions");
}

void check_queued_recording(const Publisher& publisher, int frame_count) {
  Graph graph;
  Graph consumer("consumer");
  consumer.add(nodes::Input("raw"));
  consumer.add(nodes::Custom("identity"));
  consumer.add(nodes::Output("decoded", OutputOptions::Latest()));

  // Two decoders feeding one realtime consumer exercise the fused encoded output taps.
  for (int i = 0; i < 2; ++i) {
    const std::string id = std::to_string(i);
    nodes::groups::RtspEncodedInputOptions opt;
    opt.url = publisher.url();
    opt.drop_on_latency = false;
    opt.insert_queue = false;
    opt.source_fps = 15;
    opt.fallback_h264_width = 640;
    opt.fallback_h264_height = 384;
    auto source = nodes::groups::RtspEncodedInput(opt);
    source.set_name("camera" + id);
    source.add(nodes::Queue(QueueOptions{.max_buffers = frame_count}));

    Graph decoder("decoder" + id);
    decoder.add(nodes::H264ParseAu());
    decoder.add(nodes::SimaDecode({.dec_width = 640, .dec_height = 384, .dec_fps = 15}));
    decoder.add(nodes::Output("raw"));
    graph.connect(source, decoder);
    graph.connect(decoder, consumer,
                  {.policy = GraphLinkPolicy::RealtimeLatestByStream, .stream_id = "camera" + id});
    graph.connect(
        source, nodes::Output("encoded" + id, OutputOptions::EveryFrame(i == 0 ? 1 : frame_count)));
  }
  const auto plan = runtime::compile_public_graph(graph, {});
  int taps = 0;
  for (const auto& segment : plan.pipeline_segments)
    if (segment.fused_realtime_ingress)
      for (const auto& branch : segment.fused_realtime_ingress->branches)
        taps += branch.encoded_output.has_value();
  require(taps == 2, "recording must use two fused encoded output taps");

  Run run = graph.build();
  frame(run, "encoded0");
  // Pause past the end of the two-second recording with only one output slot.
  std::this_thread::sleep_for(3200ms);
  for (int i = 0; i < 2; ++i) {
    const std::string name = "encoded" + std::to_string(i);
    Sample sample;
    PullError error;
    for (int n = i == 0 ? 1 : 0; n < frame_count; ++n) {
      const auto status = run.pull(name, 5000, sample, &error);
      require(status == PullStatus::Ok, name + " delivered " + std::to_string(n) + " of " +
                                            std::to_string(frame_count) +
                                            " frames: " + error.message);
    }
    require(run.pull(name, 5000, sample, &error) == PullStatus::Closed &&
                error.code == error_codes::kSourceEnded,
            name + " did not close with io.source_ended: " + error.message);
  }
}

enum class Playback { Complete, CutShort, PausedReader };

void check_finite_playback(int advertised_fps, Playback playback = Playback::Complete) {
  const bool queued = playback == Playback::PausedReader;
  const int frame_count = queued ? 30 : (playback == Playback::CutShort ? 45 : 9);
  gchar* path = nullptr;
  const int fd = g_file_open_tmp("neat-rtsp-recording-XXXXXX", &path, nullptr);
  require(fd >= 0, "could not create temporary RTSP recording");
  close(fd);
  const auto remove_recording = [](gchar* name) {
    unlink(name);
    g_free(name);
  };
  const std::unique_ptr<gchar, decltype(remove_recording)> recording(path, remove_recording);
  g_autofree gchar* quoted_path = g_strescape(recording.get(), nullptr);
  const std::string encoder =
      queued ? "width=640,height=384,framerate=15/1 ! openh264enc ! h264parse ! mp4mux"
             : "width=160,height=120,framerate=15/1 ! jpegenc ! avimux";
  const std::string launch = "videotestsrc num-buffers=" + std::to_string(frame_count) +
                             " ! video/x-raw,format=I420," + encoder + " ! filesink location=\"" +
                             quoted_path + "\"";
  g_autoptr(GError) parse_error = nullptr;
  g_autoptr(GstElement) writer = gst_parse_launch(launch.c_str(), &parse_error);
  require(writer && !parse_error, "could not create RTSP recording pipeline");
  g_autoptr(GstBus) bus = gst_element_get_bus(writer);
  gst_element_set_state(writer, GST_STATE_PLAYING);
  g_autoptr(GstMessage) done = gst_bus_timed_pop_filtered(
      bus, 5 * GST_SECOND, static_cast<GstMessageType>(GST_MESSAGE_EOS | GST_MESSAGE_ERROR));
  gst_element_set_state(writer, GST_STATE_NULL);
  require(done && GST_MESSAGE_TYPE(done) == GST_MESSAGE_EOS, "could not write RTSP recording");

  Publisher publisher;
  const char* pay = queued ? "qtdemux ! h264parse ! rtph264pay config-interval=-1 name=pay0 pt=96"
                           : "avidemux ! rtpjpegpay name=pay0 pt=26";
  publisher.start("smpte",
                  std::string("( filesrc location=\"") + quoted_path + "\" ! " + pay + " )",
                  advertised_fps);
  if (queued) {
    check_queued_recording(publisher, frame_count);
    return;
  }
  const auto standalone_input = [&](int interval) {
    Graph graph;
    graph.add(nodes::RTSPInput(publisher.url(), 200, true, true, "", interval, 1));
    graph.add(nodes::RTPJpegDepacketize(26));
    return graph;
  };
  if (playback == Playback::CutShort) {
    Graph graph = standalone_input(0);
    graph.add(nodes::Output("recording", OutputOptions::EveryFrame()));
    Run run = graph.build();
    for (int i = 0; i < 3; ++i)
      frame(run, "recording");
    publisher.stop();
    closed(run, "recording", "linear");
    return;
  }
  const auto check_playback = [&](Graph graph) {
    graph.add(nodes::Output("recording", OutputOptions::EveryFrame()));
    Run run = graph.build();
    Sample sample;
    PullError error;
    for (int i = 0; i < frame_count; ++i)
      require(run.pull(5000, sample, &error) == PullStatus::Ok,
              "recording ended before its last frame: " + error.message);
    require(run.pull(5000, sample, &error) == PullStatus::Closed &&
                error.code == error_codes::kSourceEnded,
            "finite RTSP playback did not close normally: " + error.message);
    require(!run.poll_source_event(), "finite RTSP playback emitted a recovery event");
  };
  for (const int interval : {0, 1}) {
    check_playback(source(publisher, interval, 1, -1));
    check_playback(standalone_input(interval));
  }
}
} // namespace

int main() {
  try {
    setenv("SIMA_GST_STAGE_TIMINGS", "1", 1);
    setenv("SIMA_GST_FLOW_DEBUG", "1", 1);
    simaai::neat::gst_init_once();
    std::cout << "phase=open-ended-playback\n" << std::flush;
    check_open_ended_playback(0);
    check_open_ended_playback(10);
    check_decoded_frame_ids_after_reconnect();
    std::cout << "phase=finite-playback\n" << std::flush;
    check_finite_playback(0);
    check_finite_playback(30);
    check_finite_playback(0, Playback::CutShort);
    check_finite_playback(0, Playback::PausedReader);
    Publisher healthy, failing;
    healthy.start();
    failing.start();
    Graph graph;
    graph.connect(source(healthy), nodes::Output("healthy", OutputOptions::Latest()));
    graph.connect(source(failing, 1, 12).set_name("src7"),
                  nodes::Output("failing", OutputOptions::Latest()));
    Run run = graph.build();
    std::cout << "phase=initial\n" << std::flush;
    frame(run, "healthy");
    frame(run, "failing");
    for (int cycle = 0; cycle < 2; ++cycle) {
      std::cout << "phase=restart cycle=" << cycle << "\n" << std::flush;
      failing.stop();
      const auto end = std::chrono::steady_clock::now() + 5s;
      while (std::chrono::steady_clock::now() < end)
        frame(run, "healthy", 1500);
      transition(run, SourceStatus::Reconnecting);
      failing.start();
      frame(run, "failing");
      transition(run, SourceStatus::Recovered);
    }
    std::cout << "phase=silence\n" << std::flush;
    const auto before_silence = failing.connections();
    failing.silence();
    const auto silent_deadline = std::chrono::steady_clock::now() + 8s;
    while (failing.connections() == before_silence &&
           std::chrono::steady_clock::now() < silent_deadline)
      frame(run, "healthy", 1500);
    require(failing.connections() > before_silence, "silent RTSP connection was not restarted");
    frame(run, "failing", 8000);
    run.close();

    std::cout << "phase=exhaustion\n" << std::flush;
    // Exhausting one offline producer must leave the healthy peer running.
    failing.stop();
    Graph offline;
    offline.connect(source(healthy), nodes::Output("healthy", OutputOptions::Latest()));
    offline.connect(source(failing, 1, 2).set_name("src7"),
                    nodes::Output("failing", OutputOptions::Latest()));
    Run exhausted = offline.build();
    frame(exhausted, "healthy");
    closed(exhausted, "failing", "src7");
    transition(exhausted, SourceStatus::Reconnecting);
    transition(exhausted, SourceStatus::Disconnected);
    frame(exhausted, "healthy");
    exhausted.close();

    std::cout << "phase=reconnect-disabled\n" << std::flush;
    failing.start();
    Graph disabled;
    // Seven camera outputs share a Run with the lost eighth source.
    for (int i = 0; i < 7; ++i) {
      disabled.connect(source(healthy, 0).set_name("src" + std::to_string(i)),
                       nodes::Output("frame" + std::to_string(i), OutputOptions::Latest()));
    }
    disabled.connect(source(failing, 0).set_name("src7"), nodes::Output("frame7"));
    Run unchanged = disabled.build();
    frame(unchanged, "frame7");
    failing.stop();
    closed(unchanged, "frame7", "src7");
    transition(unchanged, SourceStatus::Disconnected);
    for (int i = 0; i < 7; ++i)
      frame(unchanged, "frame" + std::to_string(i));
    Sample ignored;
    PullError close_error;
    unchanged.close();

    std::cout << "phase=status-only-timeout\n" << std::flush;
    failing.start();
    Graph monitor("warehouse");
    monitor.add(source(failing, 1, 0).set_name("src7"));
    monitor.add(nodes::Output("frame7", OutputOptions::EveryFrame(1)));
    Run watch = monitor.build();
    frame(watch, "frame7");
    const auto sessions = failing.connections();
    // Fill the lossless output, then leave it full across several inactivity deadlines.
    std::this_thread::sleep_for(5s);
    require(!watch.poll_source_event(), "a paused reader was reported as a lost camera");
    for (int i = 0; i < 10; ++i)
      frame(watch, "frame7");
    failing.silence();
    closed(watch, "frame7", "src7");
    transition(watch, SourceStatus::Disconnected);
    require(failing.connections() == sessions, "monitor-only source attempted reconnect");
    watch.close();
    failing.stop();

    std::cout << "phase=paused-reader-reconnect\n" << std::flush;
    failing.start("black");
    Graph paused;
    paused.connect(source(failing).set_name("src7"),
                   nodes::Output("frames", OutputOptions::EveryFrame(1)));
    Run reader = paused.build();
    const auto frame_size = [&] {
      return frame(reader, "frames").tensors.front().map_read().size_bytes;
    };
    const auto black_size = frame_size();
    std::this_thread::sleep_for(3s);
    require(!reader.poll_source_event(), "healthy full output triggered reconnect");
    const auto previous_sessions = failing.connections();
    failing.stop();
    transition(reader, SourceStatus::Reconnecting);
    failing.start("snow");
    const auto reconnect_deadline = std::chrono::steady_clock::now() + 6s;
    while (failing.connections() == previous_sessions &&
           std::chrono::steady_clock::now() < reconnect_deadline)
      std::this_thread::sleep_for(20ms);
    require(failing.connections() > previous_sessions, "reconnect waited for the reader");
    require(frame_size() == black_size, "reset discarded the queued pre-loss frame");
    const auto new_media_deadline = std::chrono::steady_clock::now() + 5s;
    while (frame_size() == black_size)
      require(std::chrono::steady_clock::now() < new_media_deadline,
              "missing new publisher frames");
    transition(reader, SourceStatus::Recovered);
    reader.close();

    std::cout << "phase=linear-diagnostics-and-closure\n" << std::flush;
    Graph linear;
    linear.add(source(failing, 0).set_name("src7"));
    linear.add(nodes::Output());
    Run direct = linear.build();
    require(direct.pull(5000, ignored, &close_error) == PullStatus::Ok,
            "linear source produced no frame");
    const auto owner = run_internal::core(direct);
    const auto diag = owner->diag_snapshot();
    for (std::string_view name : {"rtpjpegdepay", "jpegparse"}) {
      require(std::ranges::any_of(diag.stages,
                                  [&](const auto& stage) {
                                    return stage.stage_name.find(name) != std::string::npos;
                                  }),
              "missing RTSP stage timing: " + std::string(name));
      require(std::ranges::any_of(diag.element_flows,
                                  [&](const auto& flow) {
                                    return flow.element_name.find(name) != std::string::npos &&
                                           flow.out_buffers > 0;
                                  }),
              "missing RTSP element flow: " + std::string(name));
    }
    ignored = {};
    failing.stop();
    const auto close_deadline = std::chrono::steady_clock::now() + 5s;
    PullStatus terminal;
    do {
      terminal = direct.pull(100, ignored);
    } while ((terminal == PullStatus::Ok || terminal == PullStatus::Timeout) &&
             std::chrono::steady_clock::now() < close_deadline);
    require(terminal == PullStatus::Closed, "linear source failed to close");
    g_autoptr(GstElement) remaining = owner->pipeline.stream.acquire_pipeline_ref();
    require(!direct.running() && !remaining, "linear pipeline still held after Closed");
    require(direct.pull(0, ignored, &close_error) == PullStatus::Closed &&
                close_error.code == error_codes::kRtspConnectionFailed &&
                close_error.source == "src7",
            "linear source lost the camera error after teardown");

    std::cout << "phase=downstream-error\n" << std::flush;
    Graph broken;
    broken.add(source(healthy));
    broken.add(nodes::Custom("identity error-after=15"));
    broken.add(nodes::Output("broken"));
    Run faulty = broken.build();
    PullStatus status = PullStatus::Ok;
    const auto error_deadline = std::chrono::steady_clock::now() + 5s;
    while ((status == PullStatus::Ok || status == PullStatus::Timeout) &&
           std::chrono::steady_clock::now() < error_deadline)
      status = faulty.pull("broken", 100, ignored, &close_error);
    require(status == PullStatus::Error && close_error.code != error_codes::kRtspConnectionFailed,
            "a downstream failure was classified as a camera loss");
    require(!faulty.poll_source_event(), "downstream failure triggered an RTSP retry");
    faulty.close();

    std::cout << "phase=offline-startup\n" << std::flush;
    Graph waiting;
    waiting.add(source(failing));
    waiting.add(nodes::Output("waiting"));
    Run startup = waiting.build();
    const auto offline_deadline = std::chrono::steady_clock::now() + 1200ms;
    while (std::chrono::steady_clock::now() < offline_deadline) {
      require(startup.pull("waiting", 100, ignored, &close_error) == PullStatus::Timeout,
              "initially offline source must remain recoverable: " + close_error.message);
    }
    failing.start();
    std::cout << "phase=offline-publisher-started\n" << std::flush;
    frame(startup, "waiting");
    std::cout << "phase=offline-first-frame\n" << std::flush;
    failing.stop();
    std::this_thread::sleep_for(800ms);
    std::cout << "phase=shutdown\n" << std::flush;
    const auto before_close = std::chrono::steady_clock::now();
    startup.close();
    require(std::chrono::steady_clock::now() - before_close < 3s,
            "shutdown waited for the retry budget");
    std::cout << "[OK] RTSP reconnect, offline startup, exhaustion, isolation and shutdown\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "[FAIL] " << error.what() << '\n';
    return 1;
  }
}
