// A camera graph's Run on the Dataflow backend (DataflowCameraRun.h).

#include "pipeline/runtime/DataflowCameraRun.h"

#include <algorithm>

namespace simaai::neat::runtime {

std::string dataflow_merge_layouts(std::span<const DataflowDecodedFrame> frames,
                                   DataflowMergeLayouts& out) {
  out.layouts.clear();
  out.of.clear();
  for (const DataflowDecodedFrame& frame : frames) {
    const auto at = std::find(out.layouts.begin(), out.layouts.end(), frame);
    out.of.push_back(static_cast<std::uint32_t>(at - out.layouts.begin()));
    if (at == out.layouts.end()) {
      out.layouts.push_back(frame);
    }
  }
  if (out.layouts.size() > DataflowMergeLayouts::kMax) {
    return "its cameras give frames of " + std::to_string(out.layouts.size()) +
           " layouts (format, size, pitch and plane offsets), and one merge takes " +
           std::to_string(DataflowMergeLayouts::kMax) + " at most on this backend";
  }
  return {};
}

} // namespace simaai::neat::runtime

#if defined(SIMANEAT_WITH_DATAFLOW_MEDIA) && defined(SIMANEAT_WITH_DATAFLOW_SOC_DECODE)

#include "pipeline/ErrorCodes.h"
#include "pipeline/NeatError.h"
#include "pipeline/internal/ErrorUtil.h"
#include "pipeline/internal/DataflowErrorMap.h"
#include "pipeline/internal/DataflowNotCarried.h"
#include "pipeline/runtime/DataflowCameraGraph.h"
#include "pipeline/runtime/DataflowMediaSource.h"
#include "pipeline/runtime/DataflowModelRoute.h"
#include "nodes/common/FileInput.h"
#include "nodes/io/HttpSource.h"
#include "nodes/io/internal/CameraInputUsb.h"
#include "nodes/io/internal/InputMemoryTarget.h"
#include "nodes/io/internal/UvcCamera.h"
#include "nodes/io/internal/UvcCaptureFacts.h"

#include <chrono>
#include <exception>
#include <optional>
#include <string>
#include <system_error>
#include <thread>
#include <utility>
#include <variant>
#include <vector>

#include "dataflow/soc/decode_op.h"

namespace simaai::neat::runtime {

namespace df = pipeline_internal::df;
namespace media = ::simaai::dataflow::media;
using DecodeOp = ::simaai::dataflow::soc::DecodeOp;

namespace {

DecodeOp::Options::Tuning tuning_of(DataflowCameraConfig::Tuning tuning) {
  using In = DataflowCameraConfig::Tuning;
  using Out = DecodeOp::Options::Tuning;
  switch (tuning) {
  case In::Stream:
    return Out::Stream;
  case In::Default:
    return Out::Default;
  case In::LowMemory:
    return Out::LowMemory;
  case In::ThroughputLowLatency:
    return Out::ThroughputLowLatency;
  case In::Auto:
    return Out::Auto;
  }
  return Out::Stream;
}

[[noreturn]] void fail(const df::Error& error, const char* where, std::string_view detail = {}) {
  pipeline_internal::throw_dataflow_error(error, where, detail,
                                          pipeline_internal::DataflowErrorSite::Build);
}

void require(df::Status status, const char* where) {
  if (status) {
    fail(*status, where);
  }
}

// A chain that ends encoded (DataflowCameraConfig::encoded): camera -> a Fetch per Output, each
// pull one unit as the source gives it: an H.264 or H.265 access unit
// (RtspSource::Options::parameter_set_interval, set at the open), or one JPEG picture. Each
// Output's link is output_link: a slow puller holds the source back until its queue drops to a
// keyframe, as GStreamer's appsink behind h264parse; with OutputOptions::drop the Output keeps the
// newest units, which may begin between keyframes, and holds nothing back. The component's
// Fetches are put in its Outputs' order (`outputs`, DataflowCameraRun::fetches): a pull finds its
// own at its Output's place, and every Output has one (else an internal error). `chains` are the
// component's cameras (none for an encoded chain): a local camera's failure (its CameraFault) is
// mapped as dataflow_camera_fault_error maps it, naming its node.
void compile_and_start(DataflowCameraRun& run, const std::vector<std::size_t>& outputs,
                       df::Net&& net, const char* where, std::string_view queues,
                       std::span<const DataflowCameraConfig> chains = {});

// An Output's link that loses nothing: Block, as deep as the Output's.
df::LinkPolicy units_link(const DataflowOutputConfig& output) {
  return df::LinkPolicy{
      .depth = output.ahead(), .overflow = df::Overflow::Block, .stale_after = {}};
}

// `link`, which takes at most `fps` frames per second of a camera; 0: all.
df::LinkPolicy limited(df::LinkPolicy link, int fps) {
  link.min_period = std::chrono::nanoseconds{fps > 0 ? 1'000'000'000 / fps : 0};
  return link;
}

// An Output's link from pictures or units: with OutputOptions::drop the newest max_buffers of them,
// whatever the nodes in front of it hold, so that a slow puller never holds the camera back.
// Otherwise `lossless`.
df::LinkPolicy output_link(const DataflowOutputConfig& output, const df::LinkPolicy& lossless) {
  return output.terminal_drop ? df::LinkPolicy{.depth = output.terminal_depth,
                                               .overflow = df::Overflow::DropOldest,
                                               .stale_after = {}}
                              : lossless;
}

// `queues`, and the senders of `run`.
std::string sender_texts(std::string queues, const DataflowCameraRun& run) {
  for (const DataflowSenderOp& sender : run.senders) {
    queues += (queues.empty() ? "" : ", ") + sender.text;
  }
  return queues;
}

// The units of `camera` from `source` to its senders that forward them. Their links are Block, as
// an RTSP camera's are: a sender takes each unit at once, so none of them fills.
void add_unit_senders(DataflowCameraRun& run, df::Net& net, const DataflowCameraConfig& camera,
                      df::OutputRef source, const df::PortSpec& units, const char* where) {
  for (const DataflowSender& sender : camera.senders) {
    if (sender.forwards) {
      run.senders.push_back(add_dataflow_sender(net, sender, units));
      require(net.connect(
                  source, df::InputRef{.op = run.senders.back().op, .index = 0},
                  df::LinkPolicy{.depth = 4, .overflow = df::Overflow::Block, .stale_after = {}}),
              where);
    }
  }
}

std::unique_ptr<DataflowCameraRun>
start_encoded(const DataflowRunConfig& config, const DataflowCameraConfig& camera,
              const DataflowStreamDescription& d, media::RtspSession&& session,
              const std::vector<std::size_t>& outputs, const char* where) {
  auto run = std::make_unique<DataflowCameraRun>();
  run->encoded = true;
  run->frame.width = d.width;
  run->frame.height = d.height;
  run->framerate_milli = camera.stated_fps > 0
                             ? static_cast<std::uint32_t>(camera.stated_fps) * 1000U
                             : d.framerate_milli;
  DataflowCameraRun::Chain& chain = run->chains.emplace_back();
  chain.framerate_milli = run->framerate_milli;
  chain.units.codec = dataflow_encoded_codec(camera.codec);
  chain.units.duration_ns = dataflow_encoded_unit_duration(session.description(), chain.units.codec,
                                                           dataflow_camera_frame_duration(*run));
  chain.units.caps = dataflow_encoded_caps(session.description(), chain.units.codec,
                                           camera.caps_fixup_fps, camera.jpeg_parsed);
  const df::PortSpec units = dataflow_units_spec(session.description());
  df::Net net;
  const auto source = net.add<media::RtspSource>("camera", std::move(session));
  run->source = source.index;
  run->decoder = source.index;
  run->cameras.push_back({camera.codec, source.index, source.index});
  const bool one = camera.frame_outputs.size() == 1U;
  for (const std::size_t output : camera.frame_outputs) {
    const auto fetch =
        net.add<df::Fetch>(one ? std::string("output") : "output" + std::to_string(output), units,
                           df::Fetch::Options{.retained = 1});
    run->fetches.push_back({output, fetch.index, false, 0U, /*units=*/true});
    const DataflowOutputConfig& own = config.outputs[output];
    require(net.connect(source.out(), fetch.in(), output_link(own, units_link(own))), where);
  }
  add_unit_senders(*run, net, camera, source.out(), units, where);
  compile_and_start(*run, outputs, std::move(net), where, sender_texts(config.queues, *run));
  return run;
}

// A local camera's asked rate in frames per 1000 s, rounded (30000/1001: 29970).
std::uint32_t dataflow_local_framerate_milli(const DataflowCameraConfig& camera) noexcept {
  const std::uint64_t den = camera.local_fps_den;
  return den == 0U ? 0U
                   : static_cast<std::uint32_t>(
                         (std::uint64_t{camera.local_fps_num} * 1000U + den / 2U) / den);
}

// A USB camera's JPEG pictures as a Fetch takes them: one UInt8 tensor in the source's Ev74 slot,
// at most align4K(frame_bytes), the bound of the source's port (media::UvcSource, Mjpeg).
df::PortSpec usb_units_spec(const media::UvcSource::Options& usb) {
  const std::int64_t bound =
      std::max<std::int64_t>((std::int64_t{usb.frame_bytes} + 4095) & ~4095, 1);
  return df::PortSpec{.payload = df::TensorSpec{.dtype = df::DType::UInt8,
                                                .shape = df::Shape::of({df::Dim{1, bound}}),
                                                .layout = df::Dense{}},
                      .memory = df::MemoryKind::Ev74,
                      .media = true};
}

// The caps text of a USB camera's JPEG pictures (dataflow_usb_jpeg_caps): the mode as asked, and
// the mode's `colorimetry` (DataflowOpenedCamera::usb_info).
std::string usb_jpeg_caps(const media::UvcSource::Options& usb, std::string_view colorimetry) {
  return dataflow_usb_jpeg_caps(usb.width, usb.height, usb.fps_num, usb.fps_den, colorimetry);
}

// A USB camera of format "MJPEG" whose chain ends encoded: its source -> a Fetch per Output, each
// pull one JPEG picture as the camera gave it, in the source's Ev74 slot (no copy). The caps text
// is usb_jpeg_caps; each unit lasts the asked frame period, as v4l2src stamps it. Each Output's
// link is Block and as deep as the Output's: a slow puller makes the source drop at its port (it
// never holds the camera back). Its one chain names the units as plan_camera_component names a
// camera's (dataflow_camera_frames_name): a USB camera's JPEGs of its own carry no stream name.
std::unique_ptr<DataflowCameraRun>
start_encoded_usb(const DataflowRunConfig& config, const DataflowCameraConfig& camera,
                  std::uint32_t stream, const media::UvcSource::Options& usb,
                  std::string_view colorimetry, const std::vector<std::size_t>& outputs,
                  const char* where) {
  auto run = std::make_unique<DataflowCameraRun>();
  run->encoded = true;
  run->frame.width = usb.width;
  run->frame.height = usb.height;
  run->framerate_milli = dataflow_local_framerate_milli(camera);
  run->caps_fps_num = camera.local_fps_num;
  run->caps_fps_den = camera.local_fps_den;
  DataflowCameraRun::Chain& chain = run->chains.emplace_back();
  chain.stream = stream;
  chain.framerate_milli = run->framerate_milli;
  chain.caps_fps_num = run->caps_fps_num;
  chain.caps_fps_den = run->caps_fps_den;
  chain.name = dataflow_camera_frames_name(camera, false);
  chain.units = {.codec = EncodedSpec::Codec::JPEG,
                 .caps = usb_jpeg_caps(usb, colorimetry),
                 .duration_ns = dataflow_camera_frame_duration(*run)};
  const df::PortSpec units = usb_units_spec(usb);
  df::Net net;
  const auto source = net.add<media::UvcSource>("camera", usb);
  run->source = source.index;
  run->decoder = source.index;
  run->cameras.push_back({camera.codec, source.index, source.index, camera.bus});
  const bool one = camera.frame_outputs.size() == 1U;
  for (const std::size_t output : camera.frame_outputs) {
    const DataflowOutputConfig& own = config.outputs[output];
    const auto fetch =
        net.add<df::Fetch>(one ? std::string("output") : "output" + std::to_string(output), units,
                           df::Fetch::Options{.retained = 1});
    run->fetches.push_back({output, fetch.index, false, 0U, /*units=*/true});
    require(net.connect(source.out(), fetch.in(), output_link(own, units_link(own))), where);
  }
  compile_and_start(*run, outputs, std::move(net), where, config.queues, std::span(&camera, 1));
  return run;
}

void compile_and_start(DataflowCameraRun& run, const std::vector<std::size_t>& outputs,
                       df::Net&& net, const char* where, std::string_view queues,
                       std::span<const DataflowCameraConfig> chains) {
  // A local camera's error names its node: the camera whose source the error names, else the
  // first local camera. A MIPI camera's Pool fault states its numbers: the slots of its frames
  // port, from the Plan's report (by camera; 0: unknown).
  std::vector<std::uint64_t> mipi_slots(run.cameras.size(), 0U);
  const auto fail = [&](const df::Error& error, std::string_view detail = {}) {
    if (media::camera_fault_of(error) != media::CameraFault::None) {
      std::size_t k = chains.size();
      for (std::size_t i = 0; i < chains.size() && i < run.cameras.size(); ++i) {
        if (chains[i].local && (k == chains.size() || run.cameras[i].source == error.op)) {
          k = i;
        }
      }
      if (k < chains.size() && media::camera_fault_of(error) == media::CameraFault::Pool &&
          run.cameras[k].bus == DataflowCameraConfig::Bus::Mipi && k < mipi_slots.size() &&
          mipi_slots[k] > 0U) {
        const DataflowCameraFaultError mapped = dataflow_mipi_pool_error(
            mipi_slots[k],
            simaai::neat::internal::camera::camera_input_capture_buffer_count(*chains[k].local),
            where, "node " + chains[k].source_text, run.matched != nullptr);
        pipeline_internal::error_util::throw_session_error(mapped.code, mapped.text, {},
                                                           mapped.hint);
      }
      if (k < chains.size()) {
        throw_dataflow_camera_fault(error, where, "node " + chains[k].source_text);
      }
    }
    ::simaai::neat::runtime::fail(error, dataflow_sender_where(run.senders, error, where).c_str(),
                                  detail);
  };
  std::vector<DataflowCameraRun::Fetched> ordered;
  ordered.reserve(outputs.size());
  for (const std::size_t output : outputs) {
    const auto it = std::find_if(run.fetches.begin(), run.fetches.end(),
                                 [output](const auto& f) { return f.output == output; });
    if (it == run.fetches.end()) {
      pipeline_internal::error_util::throw_session_error(
          error_codes::kInternalPluginFailure,
          std::string(where) + ": camera Output " + std::to_string(output) + " has no Fetch.");
    }
    ordered.push_back(*it);
  }
  run.fetches = std::move(ordered);
  df::PlanReport failure;
  df::CompileOptions compile{
      .force_fine_clock = false, .retention_limit_bytes = 0, .failure_report = &failure};
  compile.blocks = &df::runner::block_source();
  df::Result<df::Plan> plan = std::move(net).compile(compile);
  if (const df::Error* error = df::failure(plan)) {
    fail(*error, failure.mismatch);
  }
  for (std::size_t i = 0; i < run.cameras.size(); ++i) {
    if (run.cameras[i].bus == DataflowCameraConfig::Bus::Mipi) {
      for (const df::PlanPort& port : std::get<df::Plan>(plan).report().ports) {
        if (port.op == run.cameras[i].source && port.port == 0U) {
          mipi_slots[i] = port.capacity;
        }
      }
    }
  }
  if (run.matched) {
    run.matched->plan = std::get<df::Plan>(plan).report();
  }
  df::Result<df::Session> instantiated =
      std::get<df::Plan>(std::move(plan)).instantiate(df::SessionOptions{});
  if (const df::Error* error = df::failure(instantiated)) {
    fail(*error, pipeline_internal::dataflow_queue_note(*error, queues));
  }
  // A failure from here on leaves the cameras with the Session's operators: the caller's `run`
  // goes as the error leaves, and with it the Session, whose stop and destruction release each
  // camera (a MIPI camera's CameraSource gives its camera back). Before the instantiation the Net
  // (or the Plan) holds the operators and releases them the same way.
  run.session.emplace(std::get<df::Session>(std::move(instantiated)));
  if (run.matched) {
    run.matched->bind(*run.session);
  }
  if (df::Status started = run.session->start()) {
    fail(*started);
  }
}

} // namespace

df::Overflow dataflow_camera_frames_overflow(const DataflowCameraConfig& camera) {
  switch (dataflow_camera_frames_policy(camera)) {
  case OverflowPolicy::KeepLatest:
    return df::Overflow::DropOldest;
  case OverflowPolicy::DropIncoming:
    return df::Overflow::DropIncoming;
  case OverflowPolicy::Block:
  case OverflowPolicy::Auto:
    break;
  }
  return df::Overflow::Block;
}

DataflowStreamDescription dataflow_stream_description(const media::StreamDescription& d) {
  return {.coded_width = d.coded_width,
          .coded_height = d.coded_height,
          .crop_left = d.crop_left,
          .crop_top = d.crop_top,
          .width = d.width,
          .height = d.height,
          .level_idc = d.level_idc,
          .reorder_free = d.reorder_free,
          .framerate_milli = d.framerate_milli,
          .chroma_format = d.chroma_format};
}

namespace {

// A local camera's stream as its options state it: the asked size, all visible, the asked rate,
// and the chroma its format asks (the USB probe has refused another).
DataflowStreamDescription local_description(const DataflowCameraConfig& camera) {
  const auto width = static_cast<std::uint32_t>(camera.stated_width);
  const auto height = static_cast<std::uint32_t>(camera.stated_height);
  return {.coded_width = width,
          .coded_height = height,
          .crop_left = 0,
          .crop_top = 0,
          .width = width,
          .height = height,
          .level_idc = 0,
          .reorder_free = true,
          .framerate_milli = dataflow_local_framerate_milli(camera),
          .chroma_format = static_cast<std::uint8_t>(camera.yuv422 ? 2U : 1U)};
}

// A failure of the USB probe as the build's NeatError (dataflow_usb_probe_error), the camera's
// connection read again.
[[noreturn]] void throw_usb_probe_error(const DataflowCameraConfig& camera, const std::string& id,
                                        const std::string& what, const std::string& where) {
  namespace uvc = simaai::neat::internal::uvc;
  const std::vector<std::string> ids = uvc::camera_ids(uvc::list_nodes());
  const bool connected = std::find(ids.begin(), ids.end(), id) != ids.end();
  const DataflowCameraFaultError mapped =
      dataflow_usb_probe_error(what, connected, where, "node " + camera.source_text);
  pipeline_internal::error_util::throw_session_error(mapped.code, mapped.text, {}, mapped.hint);
}

// A USB camera's source, as the build reads it: the shared probe resolves the camera's node (it
// reads a frame unless the node has a CameraInfo, and refuses a format its JPEGs do not decode to),
// then capture_facts reads its bus and the mode's frame size (a YUYV mode: its row pitch too).
// Nothing stays open. `info`: the camera as the probe resolved it; an MJPEG camera's colorimetry,
// which the probe does not record, the mode's as capture_facts reads it (its JPEGs' caps). Throws
// the probe's failures as throw_usb_probe_error gives them.
media::UvcSource::Options dataflow_usb_camera(const DataflowCameraConfig& camera,
                                              std::uint32_t stream, const std::string& where,
                                              CameraInfo& info) {
  namespace node = simaai::neat::internal::camera;
  const CameraInputOptions& opt = *node::camera_input_options(*camera.local);
  const std::string id = opt.camera_name.value_or("");
  simaai::neat::internal::uvc::CaptureFacts facts;
  try {
    info = node::resolve_usb_camera_input(opt, node::usb_camera_input_info(*camera.local));
    facts = simaai::neat::internal::uvc::capture_facts(id, info.device, opt.width, opt.height,
                                                       camera.yuyv);
  } catch (const NeatError&) {
    throw;
  } catch (const std::runtime_error& e) {
    throw_usb_probe_error(camera, id, e.what(), where);
  }
  if (!camera.yuyv) {
    info.colorimetry = std::move(facts.colorimetry);
  }
  media::UvcSource::Options out;
  out.device = info.device;
  out.bus_info = facts.bus_info;
  out.mode =
      camera.yuyv ? media::UvcSource::Options::Mode::Yuyv : media::UvcSource::Options::Mode::Mjpeg;
  out.width = opt.width;
  out.height = opt.height;
  out.fps_num = opt.framerate_num;
  out.fps_den = opt.framerate_den;
  out.frame_bytes = facts.frame_bytes;
  out.row_bytes = camera.yuyv ? facts.row_bytes : 0U;
  out.stream = ::simaai::dataflow::StreamId{stream};
  return out;
}

// A MIPI camera, as the build opens it (CameraSource::open, by `deadline`): found by its
// camera_name (none: the first camera listed), acquired, and checked to give NV12 at exactly the
// asked size, its frame's layout known from here on (Camera::frame_spec()); it captures nothing
// until its source's prepare. The camera is released when the Camera goes without an operator.
// Throws the open's failure as throw_dataflow_camera_fault maps it, naming the node; an error
// that is no camera's as the build's table maps it.
media::CameraSource::Camera
dataflow_mipi_camera(const DataflowCameraConfig& camera, std::uint32_t stream,
                     std::function<void(const media::CameraSource::Event&)> on_event,
                     ::simaai::dataflow::Deadline deadline, const std::string& where) {
  namespace node = simaai::neat::internal::camera;
  const CameraInputOptions& opt = *node::camera_input_options(*camera.local);
  media::CameraSource::Options options;
  options.camera = opt.camera_name.value_or("");
  options.width = opt.width;
  options.height = opt.height;
  options.fps_num = opt.framerate_num;
  options.fps_den = opt.framerate_den;
  options.buffers = node::camera_input_capture_buffer_count(*camera.local);
  options.stream = ::simaai::dataflow::StreamId{stream};
  options.on_event = std::move(on_event);
  df::Result<media::CameraSource::Camera> opened = media::CameraSource::open(options, deadline);
  if (const df::Error* error = df::failure(opened)) {
    throw_dataflow_camera_fault(*error, where, "node " + camera.source_text);
    fail(*error, where.c_str());
  }
  return std::get<media::CameraSource::Camera>(std::move(opened));
}

// Component `c` planned and started from its cameras' sessions (by camera; none: the camera is
// late, `late[k]` without its planned description, which this makes from the answered cameras':
// dataflow_late_description). At the build, and on a pending component's opener for the round in
// which a camera answered. Throws, for a late camera of a codec no answered camera has, its own
// error and why (throw_dataflow_camera_error's note), and as plan_camera_component throws.
std::unique_ptr<DataflowCameraRun>
plan_answered_component(const DataflowRunConfig& config, std::size_t c,
                        std::span<const std::unique_ptr<DataflowInputPort>> ports,
                        std::span<const std::uint32_t> streams,
                        std::vector<DataflowOpenedCamera> sessions,
                        std::vector<std::optional<DataflowLateCamera>> late) {
  const std::vector<DataflowCameraConfig>& chains = config.cameras[c]->chains;
  std::vector<media::StreamDescription> heard; // the cameras that answered, in order
  for (const DataflowOpenedCamera& session : sessions) {
    if (const media::StreamDescription* const stream = session.stream()) {
      heard.push_back(*stream);
    }
  }
  std::vector<DataflowStreamDescription> descriptions;
  for (std::size_t k = 0; k < chains.size(); ++k) {
    if (const media::StreamDescription* const stream = sessions[k].stream()) {
      descriptions.push_back(dataflow_stream_description(*stream));
      continue;
    }
    if (sessions[k].usb || sessions[k].mipi) {
      descriptions.push_back(local_description(chains[k]));
      continue;
    }
    const DataflowCameraConfig& camera = chains[k];
    std::optional<media::StreamDescription> planned = dataflow_late_description(camera, heard);
    if (!planned) {
      // No level to plan its decoder from (a guessed top level would hold the decoder's largest
      // pool): the camera's own error, as a lone camera's names it, and why it fails the build.
      const char* const codec = camera.codec == DataflowCameraConfig::Codec::H265   ? "H.265"
                                : camera.codec == DataflowCameraConfig::Codec::Jpeg ? "Motion JPEG"
                                                                                    : "H.264";
      throw_dataflow_camera_error(
          camera, late[k]->why,
          std::string("This camera feeds a merge, and on the Dataflow backend a merge needs a "
                      "camera of every codec in it to answer at the build: no camera of this "
                      "one's codec (") +
              codec +
              ") answered, which its decoder is planned from. Make this camera answer at the "
              "build, or use the GStreamer backend. " +
              pipeline_internal::dataflow_backend_action(
                  pipeline_internal::DataflowRemedy::Backend));
    }
    descriptions.push_back(dataflow_stream_description(*planned));
    late[k]->planned = std::move(*planned);
  }
  return plan_camera_component(config, c, ports, descriptions, streams, std::move(sessions),
                               std::move(late));
}

} // namespace

std::vector<DataflowCameraComponent> start_dataflow_cameras(
    const DataflowRunConfig& config, std::span<const std::unique_ptr<DataflowInputPort>> ports,
    std::span<const std::uint32_t> streams, std::vector<DataflowCameraOnEvent> on_events) {
  // Every camera of every component, in the components' order: the index of streams, on_events.
  struct Camera {
    const DataflowCameraConfig* config;
    std::size_t component;
  };
  std::vector<Camera> cameras;
  for (std::size_t c = 0; c < config.cameras.size(); ++c) {
    for (const DataflowCameraConfig& chain : config.cameras[c]->chains) {
      cameras.push_back({&chain, c});
    }
  }
  const std::size_t n = cameras.size();
  // A local camera is opened first, serially on this thread, so that an absent one fails the
  // build before any IP camera is connected; all of them within one budget from here. A USB
  // camera: the probe resolves its node (it reads a frame unless the node has a CameraInfo), then
  // its bus and frame size are read; nothing stays open until its source's prepare. A MIPI camera
  // is acquired and configured (dataflow_mipi_camera) and held here until its source takes it. A
  // file is opened here too, and its first access unit read.
  // A local camera's size no camera gives fails the build before any camera is opened.
  for (const Camera& camera : cameras) {
    if (camera.config->local) {
      const CameraInputOptions& opt =
          *simaai::neat::internal::camera::camera_input_options(*camera.config->local);
      const DataflowCameraFaultError size = dataflow_local_camera_size_error(
          opt.width, opt.height, config.where, "node " + camera.config->source_text);
      if (size.code) {
        pipeline_internal::error_util::throw_session_error(size.code, size.text, {}, size.hint);
      }
    }
  }
  // A failure leaves through `sessions`, whose destruction releases every camera opened before
  // it (CameraSource::Camera's destructor); after a source took its camera, the failed Session's
  // stop and destruction release it (compile_and_start).
  std::vector<DataflowOpenedCamera> sessions(n);
  const ::simaai::dataflow::Deadline local_by =
      std::chrono::steady_clock::now() + kDataflowCameraOpenBudget;
  for (std::size_t k = 0; k < n; ++k) {
    if (cameras[k].config->bus == DataflowCameraConfig::Bus::Usb) {
      sessions[k].usb =
          dataflow_usb_camera(*cameras[k].config, streams[k], config.where, sessions[k].usb_info);
      sessions[k].usb->on_event = std::move(on_events[k].usb);
    } else if (cameras[k].config->bus == DataflowCameraConfig::Bus::Mipi) {
      sessions[k].mipi = dataflow_mipi_camera(*cameras[k].config, streams[k],
                                              std::move(on_events[k].mipi), local_by, config.where);
    } else if (cameras[k].config->file) {
      const DataflowCameraConfig& chain = *cameras[k].config;
      sessions[k].file = std::make_unique<DataflowMediaReader>(
          chain.file->path(), chain.video_track, chain.source_text, config.where);
      sessions[k].file_failed = std::move(on_events[k].file);
    }
  }
  // Every IP camera at once, bounded, from one start; each thread keeps its session or its error.
  // An HTTP camera's bounds are its own options' (DataflowHttpReader).
  const auto start = std::chrono::steady_clock::now();
  std::vector<std::optional<df::Error>> errors(n);
  std::vector<std::exception_ptr> thrown(n);
  dataflow_open_cameras(n, [&](std::size_t k) {
    try {
      const DataflowCameraConfig& camera = *cameras[k].config;
      if (camera.http) {
        sessions[k].file = std::make_unique<DataflowHttpReader>(camera.http->options(),
                                                                camera.source_text, config.where);
        sessions[k].file_failed = std::move(on_events[k].file);
      }
      if (camera.bus != DataflowCameraConfig::Bus::Rtsp) {
        return;
      }
      const DataflowCameraAttemptBounds bounds = dataflow_camera_attempt_bounds(camera, start);
      df::Result<media::RtspSession> opened = try_open_dataflow_camera(
          camera, bounds.deadline, streams[k], on_events[k].rtsp, -1, bounds.answer_by);
      if (const df::Error* error = df::failure(opened)) {
        errors[k] = *error;
      } else {
        sessions[k].rtsp.emplace(std::get<media::RtspSession>(std::move(opened)));
      }
    } catch (...) {
      thrown[k] = std::current_exception();
    }
  });
  // A camera of a merge (with other cameras or a pushed Input) that did not answer is late when
  // another camera of the merge answered. When none of its component answered,
  // a lone camera (its component's only input) or a merge of cameras without a pushed
  // Input (whose frame no answer states then) is pending as a whole; else it fails the build, its
  // whole component with it, and so does a camera of a match, which gives nothing without it. Any
  // other failure fails the build as today, the first in the graph's order.
  std::vector<bool> answered(config.cameras.size(), false);
  for (std::size_t k = 0; k < n; ++k) {
    if (sessions[k].opened()) {
      answered[cameras[k].component] = true;
    }
  }
  std::vector<bool> pending(n, false);
  std::vector<bool> late(n, false);
  for (std::size_t k = 0; k < n; ++k) {
    if (thrown[k]) {
      sessions.clear();
      std::rethrow_exception(thrown[k]);
    }
    if (!errors[k]) {
      continue;
    }
    const std::size_t c = cameras[k].component;
    const DataflowCameraComponentConfig& component = *config.cameras[c];
    const bool cameras_only = !component.merge || component.merge->pushed_inputs.empty();
    if (!component.matched &&
        dataflow_camera_build_next(*cameras[k].config, *errors[k]) == media::Next::Retry) {
      if (answered[c]) {
        late[k] = true;
        continue;
      }
      if (cameras_only) {
        pending[k] = true;
        continue;
      }
    }
    sessions.clear(); // every opened session closes (TEARDOWN) before the error leaves
    throw_dataflow_camera_error(*cameras[k].config, *errors[k]);
  }
  std::vector<DataflowCameraComponent> components(config.cameras.size());
  for (std::size_t c = 0, at = 0; c < config.cameras.size(); ++c) {
    const std::size_t chains = config.cameras[c]->chains.size();
    if (!pending[at]) { // pending: every camera of it; its opener plans it when one answers
      std::vector<DataflowOpenedCamera> own;
      std::vector<std::optional<DataflowLateCamera>> lates;
      for (std::size_t k = at; k < at + chains; ++k) {
        own.push_back(std::move(sessions[k]));
        lates.emplace_back();
        if (late[k]) {
          // No interval: its source finishes a cut attempt whatever reconnect_attempts says
          // (without an interval it has no effect).
          lates.back() =
              DataflowLateCamera{.why = *errors[k],
                                 .stream = streams[k],
                                 .on_event = std::move(on_events[k].rtsp),
                                 .attempts = cameras[k].config->reconnect_interval_ms == 0U
                                                 ? std::optional<std::int32_t>(-1)
                                                 : std::nullopt};
        }
      }
      components[c].run = plan_answered_component(config, c, ports, streams.subspan(at, chains),
                                                  std::move(own), std::move(lates));
    }
    at += chains;
  }
  // The pending components' openers start once every answered component is planned: a build that
  // throws above leaves no opener behind.
  for (std::size_t c = 0, at = 0; c < config.cameras.size(); ++c) {
    const std::size_t chains = config.cameras[c]->chains.size();
    if (pending[at]) {
      std::vector<DataflowPendingCamera::Camera> waiting;
      for (std::size_t k = at; k < at + chains; ++k) {
        waiting.push_back({.config = cameras[k].config,
                           .stream = streams[k],
                           .on_event = std::move(on_events[k].rtsp),
                           .last = *errors[k]});
      }
      try {
        components[c].pending = std::make_unique<DataflowPendingCamera>(
            std::move(waiting),
            [&config, c,
             own_streams = std::vector<std::uint32_t>(
                 streams.begin() + static_cast<std::ptrdiff_t>(at),
                 streams.begin() + static_cast<std::ptrdiff_t>(at + chains))](
                std::vector<std::optional<media::RtspSession>> answered_sessions,
                std::vector<std::optional<DataflowLateCamera>> late_cameras)
                -> std::shared_ptr<DataflowCameraRun> {
              std::vector<DataflowOpenedCamera> answered(answered_sessions.size());
              for (std::size_t k = 0; k < answered.size(); ++k) {
                answered[k].rtsp = std::move(answered_sessions[k]);
              }
              // Never a component with matches: no port to bind.
              return plan_answered_component(config, c, {}, own_streams, std::move(answered),
                                             std::move(late_cameras));
            },
            start);
      } catch (const std::system_error& e) {
        // No eventfd or thread: the build fails as for any resource the system refuses (the error
        // map's ResourceExhausted). The pending cameras before it have sent their Reconnecting (or
        // Disconnected); `components` closes them as this leaves.
        pipeline_internal::error_util::throw_session_error(
            error_codes::kMemoryAllocationFailed,
            config.where + ": the system refused a pending camera its thread or eventfd (" +
                e.what() + ").");
      }
    }
    at += chains;
  }
  return components;
}

namespace {

// A camera's decoder, as its stream's SPS states it and its chain's options ask.
DecodeOp::Options decoder_options(const DataflowCameraConfig& camera,
                                  const DataflowStreamDescription& d) {
  using Codec = DataflowCameraConfig::Codec;
  DecodeOp::Options options;
  options.codec = camera.codec == Codec::H265   ? DecodeOp::Options::Codec::H265
                  : camera.codec == Codec::Jpeg ? DecodeOp::Options::Codec::Jpeg
                                                : DecodeOp::Options::Codec::H264;
  options.chroma =
      camera.yuv422 ? DecodeOp::Options::Chroma::Yuv422 : DecodeOp::Options::Chroma::Yuv420;
  options.coded_width = d.coded_width;
  options.coded_height = d.coded_height;
  options.crop_left = d.crop_left;
  options.crop_top = d.crop_top;
  options.crop_right = d.coded_width - d.width - d.crop_left;
  options.crop_bottom = d.coded_height - d.height - d.crop_top;
  options.level_idc = d.level_idc;
  options.reorder_free = d.reorder_free;
  options.tuning = tuning_of(camera.tuning);
  options.output_buffers = camera.output_buffers;
  options.input_buffers = camera.input_buffers;
  options.memory_opt = camera.memory_opt;
  return options;
}

// A camera's frame: its layout as `frames` states it, its format as its chain gives it, and a
// YUYV camera's colour as the probe read it (`info`, CameraInfo::color).
DataflowDecodedFrame decoded_frame(const DecodeOp::FrameSpec& frames,
                                   const DataflowCameraConfig& camera, const CameraInfo& info,
                                   bool own_nodes) {
  DataflowDecodedFrame out{frames.width,
                           frames.height,
                           frames.pitch,
                           frames.y_offset,
                           frames.uv_offset,
                           static_cast<std::uint64_t>(
                               std::get<df::TensorSpec>(frames.frames.payload).shape.dims[0].max)};
  if (camera.yuyv) {
    out.format = DataflowDecodedFrame::Format::YUYV;
    out.matrix = info.color.matrix;
    out.range = info.color.range;
    out.colorimetry = own_nodes ? info.colorimetry : std::string();
  } else if (camera.yuv422) {
    out.format = DataflowDecodedFrame::Format::NV16;
  }
  return out;
}

// A layout as a refusal names it: "WxH NV12, pitch P".
std::string layout_text(const DataflowDecodedFrame& frame) {
  return std::to_string(frame.width) + "x" + std::to_string(frame.height) + " " +
         dataflow_frame_format_name(frame.format) + ", pitch " + std::to_string(frame.pitch);
}

// A component's Net under construction, part by part: plan_camera_component calls the parts in
// order.
//
//   describe_camera   per camera: its stream checked, its decoder and its frames
//   describe_frames   the cameras' layouts, what a pull says of each camera, the merge's checks
//   plan_route        a Model's route for the frames in front of it: a camera's, or the merge's
//   add_camera        source -> [decoder] -> the camera's own Outputs (its units, its frames)
//   add_merge         every camera -> LatestMerge -> the merged frames' Outputs
//   add_route         the frames -> the Model's operators -> its Outputs
//   add_matches       the frames, the Models' results and the Inputs -> their matches
struct ComponentPlan {
  ComponentPlan(const DataflowRunConfig& config_in, std::size_t component,
                std::span<const std::unique_ptr<DataflowInputPort>> ports_in,
                std::span<const DataflowStreamDescription> descriptions_in,
                std::span<const std::uint32_t> streams_in,
                std::vector<DataflowOpenedCamera> sessions_in,
                std::vector<std::optional<DataflowLateCamera>> late_in)
      : config(config_in), planned(*config_in.cameras[component]), n(planned.chains.size()),
        where(config_in.where.c_str()), merged(planned.merge ? &*planned.merge : nullptr),
        ports(ports_in), descriptions(descriptions_in), streams(streams_in),
        sessions(std::move(sessions_in)), late(std::move(late_in)),
        run(std::make_unique<DataflowCameraRun>()) {
    // The first camera that answered gives the merge's frame (a late camera's is planned from it).
    while (lead + 1U < n && is_late(lead)) {
      ++lead;
    }
  }

  std::unique_ptr<DataflowCameraRun> start() {
    for (std::size_t k = 0; k < n; ++k) {
      check_camera(k);
      if (planned.chains[k].encoded) {
        // A chain that ends encoded is a component of its own: the qualifier never merges it.
        return start_encoded_camera(k);
      }
      describe_camera(k);
    }
    describe_frames();
    if (merged) {
      plan_route(run->merged_route, merged->model_route, merged->graph_options, lead);
    }
    for (std::size_t k = 0; k < n; ++k) {
      const DataflowCameraConfig& camera = planned.chains[k];
      plan_route(run->chains[k].route, camera.model_route, camera.graph_options, k);
      describe_units(k);
    }
    for (std::size_t k = 0; k < n; ++k) {
      add_camera(k);
    }
    if (merged) {
      const Head merge = add_merge();
      add_route(run->merged_route, merge, merged->route_outputs, DataflowCameraRun::kMerged);
    }
    results.resize(n);
    for (std::size_t k = 0; k < n; ++k) {
      if (run->chains[k].route.model) {
        results[k] = add_route(run->chains[k].route, camera_head(k),
                               planned.chains[k].route_outputs, static_cast<std::uint32_t>(k));
      }
    }
    if (planned.matched) {
      add_matches();
    }
    compile_and_start(*run, planned.outputs, std::move(net), where,
                      sender_texts(config.queues, *run), planned.chains);
    return std::move(run);
  }

  using Codec = DataflowCameraConfig::Codec;
  using Head = DataflowHead;

  bool is_late(std::size_t k) const {
    return k < late.size() && late[k].has_value();
  }
  // The operators' names: one camera, and one Output, keep the names they always had.
  std::string name(const char* what, std::size_t k) const {
    return n == 1U ? std::string(what) : what + std::to_string(k);
  }
  std::string fetch_name(std::size_t output) const {
    return planned.outputs.size() == 1U ? std::string("output") : "output" + std::to_string(output);
  }
  std::string merge_text() const {
    return "the merge of " + std::to_string(n) + " cameras";
  }

  void check_camera(std::size_t k) const {
    const DataflowCameraConfig& camera = planned.chains[k];
    if (!sessions[k].opened() && !is_late(k)) {
      // Pushed units (cam-units' chain without a source) plan here too, once that chain is
      // carried.
      pipeline_internal::throw_dataflow_not_carried(
          where, {error_codes::kOptionOutOfRange, "node " + camera.decoder_text,
                  "it is fed pushed units, which this backend does not carry yet"});
    }
    std::string fact =
        dataflow_camera_size_check(camera, descriptions[k].width, descriptions[k].height);
    // A late camera has not said its rate: its description is another camera's.
    if (fact.empty() && std::max(camera.caps.fps_num, camera.limit_fps) > 0 && !is_late(k)) {
      fact = dataflow_camera_rate_check(camera, units_caps(k));
    }
    if (!fact.empty()) {
      pipeline_internal::error_util::throw_session_error(error_codes::kMediaCaps,
                                                         std::string(where) + ": " + fact + ".", {},
                                                         kDataflowCameraSizeHint);
    }
  }

  std::unique_ptr<DataflowCameraRun> start_encoded_camera(std::size_t k) {
    const DataflowCameraConfig& camera = planned.chains[k];
    if (sessions[k].usb) {
      return start_encoded_usb(config, camera, streams[k], *sessions[k].usb,
                               sessions[k].usb_info.colorimetry, planned.outputs, where);
    }
    return start_encoded(config, camera, descriptions[k], std::move(*sessions[k].rtsp),
                         planned.outputs, where);
  }

  // Camera `k`'s decoder, as its stream's SPS (a JPEG stream: its header) states it and its
  // chain's options ask, and its frames; no decoder for a MIPI camera, whose frames are the ISP's
  // (Camera::frame_spec()), and for a USB camera's YUYV frames.
  void describe_camera(std::size_t k) {
    const DataflowCameraConfig& camera = planned.chains[k];
    const DataflowStreamDescription& d = descriptions[k];
    if (sessions[k].mipi) {
      // The ISP's NV12 frame: its pitch and plane offsets as the camera was configured (at 1080p
      // pitch 1920, the UV plane right after the Y plane); no decoder.
      decoders.emplace_back();
      specs.push_back(sessions[k].mipi->frame_spec());
      return;
    }
    if (camera.yuyv) {
      // A YUYV camera's frames as its UvcSource gives them: one packed 4:2:2 picture of `height`
      // rows at the camera's bytesperline, fixed, with a geometry row; no decoder.
      const media::UvcSource::Options& usb = *sessions[k].usb;
      DecodeOp::FrameSpec yuyv;
      yuyv.frames = df::PortSpec{
          .payload = df::TensorSpec{.dtype = df::DType::UInt8,
                                    .shape = df::Shape::of(
                                        {std::int64_t{usb.height} * std::int64_t{usb.row_bytes}}),
                                    .layout = df::Dense{}},
          .memory = df::MemoryKind::Ev74,
          .geometry = 1,
          .media = true};
      yuyv.width = usb.width;
      yuyv.height = usb.height;
      yuyv.pitch = usb.row_bytes;
      decoders.emplace_back();
      specs.push_back(std::move(yuyv));
      return;
    }
    if (camera.codec == Codec::Jpeg && (d.chroma_format == 2U) != camera.yuv422) {
      // GStreamer's decoder refuses a Motion JPEG of another chroma than its out_format at the
      // build, with these facts.
      const bool stream422 = d.chroma_format == 2U;
      throw_dataflow_camera_format(
          camera,
          camera.yuv422 ? "JPEG 4:2:2 for out_format=NV16" : "JPEG 4:2:0 for out_format=NV12",
          stream422 ? "JPEG 4:2:2" : "JPEG 4:2:0",
          {"Configure the connected stages to use a supported media format.",
           "Add an explicit media-format conversion stage when the formats differ.",
           stream422 ? "Use out_format = NV16 for this 4:2:2 camera (the group's option "
                       "out_format, or SimaDecodeOptions::out_format)."
                     : "Use out_format = NV12 for this 4:2:0 camera (the group's option "
                       "out_format, or SimaDecodeOptions::out_format)."});
    }
    decoders.push_back(decoder_options(camera, d));
    decoders.back()->live = !camera.file;
    if (sessions[k].usb) {
      // The USB camera's JPEGs are decoded in place from the source's slots: the two port specs
      // are equal when the decoder imports units of the source's bound, align4K(frame_bytes).
      decoders.back()->import_unit_bytes = (sessions[k].usb->frame_bytes + 4095U) & ~4095U;
    }
    // The level in its codec's unit: H.264 10 x the level, H.265 30 x; Motion JPEG has none.
    const unsigned per_level = camera.codec == Codec::H265 ? 30U : 10U;
    const std::string stream_text =
        (camera.file ? "the file's " : "the camera's ") + std::to_string(d.width) + "x" +
        std::to_string(d.height) +
        (camera.codec == Codec::Jpeg
             ? std::string(d.chroma_format == 2U ? " Motion JPEG 4:2:2 stream"
                                                 : " Motion JPEG 4:2:0 stream")
             : std::string(camera.codec == Codec::H265 ? " H.265" : " H.264") + " stream (level " +
                   std::to_string(d.level_idc / per_level) + "." +
                   std::to_string(d.level_idc % per_level * 10U / per_level) + ")");
    df::Result<DecodeOp::FrameSpec> spec = DecodeOp::frame_spec(*decoders.back());
    if (const df::Error* error = df::failure(spec)) {
      pipeline_internal::throw_dataflow_not_carried(
          where,
          {error_codes::kOptionOutOfRange, stream_text,
           std::string("the decoder refuses it (") + (error->message ? error->message : "") + ")"});
    }
    specs.push_back(std::get<DecodeOp::FrameSpec>(std::move(spec)));
  }

  void describe_frames() {
    std::vector<DataflowDecodedFrame> layouts;
    for (std::size_t k = 0; k < n; ++k) {
      const auto& route = merged ? merged->model_route : planned.chains[k].model_route;
      layouts.push_back(decoded_frame(specs[k], planned.chains[k], sessions[k].usb_info,
                                      route.size() > 1U && dataflow_image_node(*route[1])));
    }
    // In front of a merge's Model the layouts are as many as its operators keep kernels; an Output
    // keeps none.
    if (const std::string fact = dataflow_merge_layouts(layouts, run->layouts);
        !fact.empty() && merged && !merged->model_route.empty()) {
      pipeline_internal::throw_dataflow_not_carried(
          where, {error_codes::kOptionOutOfRange, merge_text(), fact});
    }
    run->frame = layouts[lead];
    if (merged) {
      check_merge();
    }
    for (std::size_t k = 0; k < n; ++k) {
      describe_chain(k);
    }
    run->framerate_milli = run->chains[lead].framerate_milli;
    run->caps_fps_num = run->chains[lead].caps_fps_num;
    run->caps_fps_den = run->chains[lead].caps_fps_den;
    run->colorimetry = run->chains[lead].colorimetry;
  }

  void check_merge() {
    // Cameras of unlike frames in one merge: each frame forwarded as it is, described by its
    // camera's layout and, in front of a Model, run by its layout's kernels. Otherwise the cameras
    // of a merge give one frame: the lead camera's, which the route is planned for.
    const DataflowMergeLayouts& all = run->layouts;
    by_layout = all.layouts.size() > 1U && merged->pushed_inputs.empty();
    for (std::size_t k = 0; k < n && !by_layout; ++k) {
      if (all.of[k] != all.of[lead]) {
        pipeline_internal::throw_dataflow_not_carried(
            where,
            {error_codes::kOptionOutOfRange, merge_text(),
             "node " + planned.chains[k].decoder_text + " gives " +
                 layout_text(all.layouts[all.of[k]]) + " frames and node " +
                 planned.chains[lead].decoder_text + " " + layout_text(all.layouts[all.of[lead]]) +
                 ", and the cameras of a merge with a pushed Input give frames of one "
                 "layout on this backend"});
      }
    }
    // A pushed Input of the merge declares the frames it pushes: the cameras' size.
    for (std::size_t j = 0; j < merged->pushed_inputs.size(); ++j) {
      const auto [w, h] = merged->pushed_sizes[j];
      if (w != run->frame.width || h != run->frame.height) {
        const std::string input =
            "Input " + dataflow_names_text(config.inputs[merged->pushed_inputs[j]].names);
        pipeline_internal::throw_dataflow_not_carried(
            where, {error_codes::kOptionOutOfRange,
                    "the merge of " + std::to_string(n) +
                        (n == 1U ? " camera and " : " cameras and ") + input,
                    input + " declares " + std::to_string(w) + "x" + std::to_string(h) +
                        " frames and node " + planned.chains[lead].decoder_text + " gives " +
                        std::to_string(descriptions[lead].width) + "x" +
                        std::to_string(descriptions[lead].height) +
                        ", and the inputs of one merge give frames of one size on this backend"});
      }
    }
  }

  void describe_chain(std::size_t k) {
    const DataflowCameraConfig& camera = planned.chains[k];
    DataflowCameraRun::Chain& chain = run->chains.emplace_back();
    chain.stream = streams[k];
    chain.framerate_milli = camera.stated_fps > 0
                                ? static_cast<std::uint32_t>(camera.stated_fps) * 1000U
                                : descriptions[k].framerate_milli;
    if (camera.local_fps_den > 0U) {
      // A local camera: frames per 1000 s rounded from the fraction asked, which the caps text
      // keeps.
      chain.framerate_milli = dataflow_local_framerate_milli(camera);
      chain.caps_fps_num = camera.local_fps_num;
      chain.caps_fps_den = camera.local_fps_den;
    }
    if (sessions[k].file && camera.stated_fps <= 0) {
      chain.caps_fps_num = sessions[k].file->video().fps_num;
      chain.caps_fps_den = sessions[k].file->video().fps_den;
    }
    if (camera.yuyv) {
      chain.colorimetry = sessions[k].usb_info.colorimetry;
    }
    chain.name = dataflow_camera_frames_name(camera, merged != nullptr);
  }

  // The Model `stages`, planned again for the one frame size and layout of camera `k` (behind the
  // merge: the lead camera's), into `route`; nothing when there is no Model.
  void plan_route(DataflowCameraRun::Route& route, const std::vector<std::shared_ptr<Node>>& stages,
                  const GraphOptions& options, std::size_t k) {
    if (stages.empty()) {
      return;
    }
    const DataflowCameraConfig& camera = planned.chains[k];
    route.binding.spec = specs[k].frames;
    route.binding.semantic.image = ImageSpec{camera.yuyv     ? ImageSpec::PixelFormat::YUYV
                                             : camera.yuv422 ? ImageSpec::PixelFormat::NV16
                                                             : ImageSpec::PixelFormat::NV12,
                                             ""};
    InputOptions nv12;
    nv12.payload_type = PayloadType::Image;
    nv12.format = FormatTag::NV12;
    nv12.memory_policy =
        pipeline_internal::legacy_input_memory_policy(pipeline_internal::InputMemoryTarget::Cma);
    const DataflowDecodedFrame& own = run->layouts.layouts[run->layouts.of[k]];
    pipeline_internal::DataflowNotCarried why;
    route.model = plan_dataflow_model_route(stages, options, nv12, {}, &why, &own);
    if (!route.model) {
      pipeline_internal::throw_dataflow_not_carried(where, why);
    }
    if (planned.matched) {
      config.matched[*planned.matched].place_results(route.model, DataflowMatchConfig::From::Model,
                                                     k);
    }
    if (by_layout) {
      // Each layout's route, for its preproc's and its BoxDecode's kernels and its facts.
      for (std::uint32_t key = 0; key < run->layouts.layouts.size(); ++key) {
        DataflowLayoutRoute& layout = route.layouts.emplace_back();
        for (std::size_t c = 0; c < n; ++c) {
          if (run->layouts.of[c] == key) {
            layout.streams.push_back(streams[c]);
          }
        }
        const DataflowDecodedFrame& frame = run->layouts.layouts[key];
        if (frame == own) {
          layout.route = route.model;
          continue;
        }
        layout.route = plan_dataflow_model_route(stages, options, nv12, {}, &why, &frame);
        std::string fact = layout.route ? dataflow_layout_route_fact(*route.model, *layout.route)
                                        : why.subject + ": " + why.fact;
        if (!fact.empty()) {
          const std::size_t c = static_cast<std::size_t>(
              std::find(run->layouts.of.begin(), run->layouts.of.end(), key) -
              run->layouts.of.begin());
          pipeline_internal::throw_dataflow_not_carried(
              where,
              {layout.route ? error_codes::kOptionOutOfRange : why.code,
               "node " + planned.chains[c].decoder_text,
               "it gives " + std::to_string(frame.width) + "x" + std::to_string(frame.height) +
                   " " + dataflow_frame_format_name(frame.format) +
                   " frames, which do not go behind this merge: " + std::move(fact)});
        }
      }
    }
    route.loaded = load_dataflow_model_route(*route.model, where);
    route.binding.pulled = &route.model->output;
    if (by_layout && route.model->output.preprocess) {
      // The pulled tensors publish the facts of their frame's camera's layout.
      route.pulled = std::make_shared<DataflowPulledTensor>(route.model->output);
      for (const DataflowLayoutRoute& layout : route.layouts) {
        for (const std::uint32_t stream : layout.streams) {
          if (layout.route->output.preprocess) {
            route.pulled->stream_preprocess.emplace_back(stream, &*layout.route->output.preprocess);
          }
        }
      }
      route.binding.pulled = route.pulled.get();
    }
  }

  // A tap's units (DataflowCameraConfig::unit_outputs) as an encoded chain's (the compiler refuses
  // a tap in a merge). A USB camera's JPEG pictures as start_encoded_usb describes them.
  void describe_units(std::size_t k) {
    const DataflowCameraConfig& camera = planned.chains[k];
    if (camera.unit_outputs.empty()) {
      return;
    }
    DataflowCameraRun::Units& units = run->chains[k].units;
    const std::int64_t frame_duration =
        dataflow_camera_frame_duration(*run, static_cast<std::uint32_t>(k));
    units.codec = dataflow_encoded_codec(camera.codec);
    units.caps = units_caps(k);
    if (sessions[k].usb) {
      units.duration_ns = frame_duration;
    } else {
      const media::StreamDescription& d = sessions[k].rtsp->description();
      units.duration_ns = dataflow_encoded_unit_duration(d, units.codec, frame_duration);
    }
  }

  // The caps of the access units that an IP or a USB camera's decoder gets, as on GStreamer.
  std::string units_caps(std::size_t k) const {
    const DataflowCameraConfig& camera = planned.chains[k];
    if (camera.local && !camera.local_units) {
      return "framerate=(fraction)" + std::to_string(camera.local_fps_num) + "/" +
             std::to_string(camera.local_fps_den);
    }
    if (sessions[k].file) {
      const DataflowUnitReader::Video& video = sessions[k].file->video();
      return "framerate=(fraction)" + std::to_string(video.fps_num) + "/" +
             std::to_string(video.fps_den);
    }
    return sessions[k].usb
               ? usb_jpeg_caps(*sessions[k].usb, sessions[k].usb_info.colorimetry)
               : dataflow_encoded_caps(sessions[k].rtsp->description(),
                                       dataflow_encoded_codec(camera.codec), camera.caps_fixup_fps);
  }

  void add_camera(std::size_t k) {
    const DataflowCameraConfig& camera = planned.chains[k];
    const media::StreamDescription* const stream = sessions[k].stream();
    const auto sets = stream ? stream->parameter_sets : media::ParameterSetFacts{};
    // The camera's access units as a tap's Fetch takes them. A MIPI camera, and a USB camera that
    // decodes its JPEGs itself or gives YUYV frames, have no tap.
    df::PortSpec units;
    if (sessions[k].usb && camera.local_units) {
      units = usb_units_spec(*sessions[k].usb);
    } else if (!sessions[k].usb && !sessions[k].mipi) {
      units = dataflow_units_spec(stream ? *stream : late[k]->planned);
    }
    // The camera's source: its RTSP session, a late camera's opener, a USB camera's capture
    // (each JPEG a units message the decoder takes in place; a full link drops at the source), or
    // a MIPI camera's capture, whose frames go on as the decoders' do.
    std::uint32_t source_index = 0;
    std::optional<df::OutputRef> source_out;
    df::LinkPolicy units_to_decoder{.depth = 4, .overflow = df::Overflow::Block, .stale_after = {}};
    if (sessions[k].mipi) {
      const auto source =
          net.add<media::CameraSource>(name("camera", k), std::move(*sessions[k].mipi));
      source_index = source.index;
      source_out = source.out();
    } else if (sessions[k].usb) {
      const auto source = net.add<media::UvcSource>(name("camera", k), *sessions[k].usb);
      source_index = source.index;
      source_out = source.out();
      units_to_decoder.depth = 1;
    } else if (sessions[k].file) {
      const auto source = net.add<DataflowMediaSource>(name(camera.http ? "camera" : "file", k),
                                                       std::move(sessions[k].file), streams[k],
                                                       std::move(sessions[k].file_failed));
      source_index = source.index;
      source_out = source.out();
      if (camera.http) { // the newest JPEG: each one is a picture of its own
        units_to_decoder = {.depth = 1, .overflow = df::Overflow::DropOldest, .stale_after = {}};
      }
    } else {
      const auto source =
          sessions[k].rtsp
              ? net.add<media::RtspSource>(name("camera", k), std::move(*sessions[k].rtsp))
              : add_dataflow_late_camera(net, name("camera", k), camera, *late[k]);
      source_index = source.index;
      source_out = source.out();
    }
    // A MIPI camera's source stands where a decoder is meant: what a failed pull names of it is its
    // source, never a decoder.
    std::uint32_t decoder_index = source_index;
    if (decoders[k]) {
      const auto decoder = net.add<DecodeOp>(name("decoder", k), *decoders[k]);
      decoder_index = decoder.index;
      run->timed.push_back({decoder.index, camera.decoder_vertex, "decoding"});
      frames_out.push_back(decoder.out());
    } else {
      frames_out.push_back(*source_out);
    }
    run->cameras.push_back({camera.codec, source_index, decoder_index, camera.bus,
                            camera.file ? camera.source_text : std::string(), sets.frames_only});
    if (k == 0U) {
      run->source = source_index;
      run->decoder = decoder_index;
    }
    // A tap: the source's port fans out to the decoder and to these Fetches, one message shared
    // by every link (no copy of the units). An IP camera's tap link is output_link: without
    // OutputOptions::drop a slow puller holds the source back, as GStreamer's tee. A USB
    // camera's always keeps the newest pictures, the Output's max_buffers of them (DropOldest): the
    // decoder never waits for the tap, and each pull copies its picture out of the camera's slot,
    // so a program that keeps pictures holds none of them (its Fetch retains none). The source's
    // slots count the tap's as the Plan counts every link: its depth and the one in a pull.
    const bool usb_tap = sessions[k].usb.has_value();
    for (const std::size_t output : camera.unit_outputs) {
      const DataflowOutputConfig& own = config.outputs[output];
      const auto fetch = net.add<df::Fetch>(fetch_name(output), units,
                                            df::Fetch::Options{.retained = usb_tap ? 0U : 1U});
      run->fetches.push_back({output, fetch.index, false, static_cast<std::uint32_t>(k),
                              /*units=*/true, /*copied=*/usb_tap});
      require(net.connect(*source_out, fetch.in(),
                          usb_tap ? df::LinkPolicy{.depth = own.terminal_depth,
                                                   .overflow = df::Overflow::DropOldest,
                                                   .stale_after = {}}
                                  : output_link(own, units_link(own))),
              where);
    }
    if (decoders[k]) {
      require(
          net.connect(*source_out, df::InputRef{.op = decoder_index, .index = 0}, units_to_decoder),
          where);
    }
    // The decoder's frames to its own Outputs through the frames link the chain's Queue decides.
    for (const std::size_t output : camera.frame_outputs) {
      const DataflowOutputConfig& own = config.outputs[output];
      const auto fetch = net.add<df::Fetch>(fetch_name(output), specs[k].frames,
                                            df::Fetch::Options{.retained = 1});
      run->fetches.push_back({output, fetch.index, false, static_cast<std::uint32_t>(k)});
      run->fetches.back().fps = own.fps;
      require(net.connect(frames_out[k], fetch.in(),
                          limited(output_link(own, frames_link(camera, own.ahead())), own.fps)),
              where);
    }
    for (const DataflowSender& sender : camera.senders) {
      if (!sender.forwards) {
        add_sender(k, sender, sets);
      }
    }
    add_unit_senders(*run, net, camera, *source_out, units, where);
  }

  // Camera `k`'s frames to a receiver, encoded in place. Its link drops, whatever the program's
  // link says: a sender that falls behind never holds the decoder, and so the Model, back. `sets`:
  // an IP camera's, whose colour the sent stream states as well.
  void add_sender(std::size_t k, const DataflowSender& sender,
                  const media::ParameterSetFacts& sets) {
    const DecodeOp::FrameSpec& frame = specs[k];
    std::optional<media::VideoSender::Options::Colour> colour;
    if (sets.colour_described) {
      colour = {.full_range = sets.full_range,
                .primaries = sets.colour_primaries,
                .transfer = sets.transfer_characteristics,
                .matrix = sets.matrix_coefficients};
    }
    const std::int64_t bytes = std::get<df::TensorSpec>(frame.frames.payload).shape.dims[0].max;
    const df::LinkPolicy link{
        .depth = std::clamp<std::uint32_t>(sender.queues.depth(static_cast<std::size_t>(bytes)), 1U,
                                           df::kMaxLinkDepth),
        .overflow = sender.drops_incoming ? df::Overflow::DropIncoming : df::Overflow::DropOldest,
        .stale_after = {}};
    run->senders.push_back(add_dataflow_sender(net, sender, frame, colour, where));
    run->timed.push_back({run->senders.back().op, sender.encoder_vertex, kDataflowSending});
    require(net.connect(frames_out[k], df::InputRef{.op = run->senders.back().op, .index = 0},
                        limited(link, sender.limit_fps)),
            where);
  }

  // The link of a camera's frames into an Output or a route, `depth` deep unless its Queue says
  // otherwise.
  static df::LinkPolicy frames_link(const DataflowCameraConfig& camera, std::uint32_t depth) {
    return df::LinkPolicy{.depth = dataflow_camera_frames_depth(camera, depth),
                          .overflow = dataflow_camera_frames_overflow(camera),
                          .stale_after = {}};
  }

  // In front of a camera's Model. When its results go into a match, one frame waits: the frame
  // the Model takes next is then the newest, and its result meets the other branches' newest items.
  Head camera_head(std::size_t k) const {
    const DataflowCameraConfig& camera = planned.chains[k];
    std::uint32_t depth = 1;
    if (!into_match(DataflowMatchConfig::From::Model, k)) {
      depth = config.outputs[camera.route_outputs.front()].ahead();
    }
    return {frames_out[k], specs[k].frames, limited(frames_link(camera, depth), camera.model_fps)};
  }

  // Whether camera `k`'s frames, or its Model's results, are a branch of a match.
  bool into_match(DataflowMatchConfig::From from, std::size_t k) const {
    if (!planned.matched) {
      return false;
    }
    for (const DataflowMatchConfig& match : config.matched[*planned.matched].matches) {
      for (const DataflowMatchConfig::Branch& branch : match.branches) {
        if (branch.from == from && branch.source == k) {
          return true;
        }
      }
    }
    return false;
  }

  void add_matches() {
    // The frames that wait at a match while it is busy; the match itself keeps them for the others.
    constexpr std::uint32_t kWaiting = 4;
    run->matched = std::make_unique<DataflowMatchRun>();
    add_dataflow_matches(
        run->matched.get(), net, config, config.matched[*planned.matched], ports,
        [this](const DataflowMatchConfig& match, const DataflowMatchConfig::Branch& branch) {
          const std::size_t k = branch.source;
          // The camera's rate, as its options or its stream state it (describe_chain).
          const bool fast = run->chains[k].framerate_milli > 30'000U;
          const std::uint32_t hold = fast ? kDataflowMatchHeldFast : kDataflowMatchHeld;
          if (branch.from == DataflowMatchConfig::From::Model) {
            return DataflowMatchSource{.from = results[k].from,
                                       .spec = &results[k].spec,
                                       .link = results[k].link,
                                       .hold = hold,
                                       .result = &run->chains[k].route.model->output};
          }
          // In front of a Model one frame waits, the newest: one that waits longer is only older.
          return DataflowMatchSource{
              frames_out[k], &specs[k].frames,
              limited(frames_link(planned.chains[k], match.model ? 1U : kWaiting), branch.fps),
              hold, &run->layouts.layouts[run->layouts.of[k]]};
        });
  }

  Head add_merge() {
    // The pushed Inputs are the merge's inputs after the cameras', none counted against
    // the caps: GStreamer's merge gates only the decoders' frames.
    const std::size_t pushed = merged->pushed_inputs.size();
    std::uint64_t uncounted = 0;
    for (std::size_t j = 0; j < pushed; ++j) {
      uncounted |= std::uint64_t{1} << (n + j);
    }
    const df::LatestMerge::Options merge_options{.inputs = static_cast<std::uint32_t>(n + pushed),
                                                 .max_inflight_per_stream =
                                                     merged->max_inflight_per_stream,
                                                 .max_inflight_total = merged->max_inflight_total,
                                                 .uncounted = uncounted};
    const df::PortSpec& frames = specs[lead].frames;
    df::PortSpec merged_frames = frames; // what the route behind the merge takes
    std::vector<df::PortSpec> inputs;
    if (by_layout) {
      // Unlike cameras: each input its camera's frames, the output their bytes up to the largest.
      std::int64_t largest = 0;
      for (const DecodeOp::FrameSpec& spec : specs) {
        inputs.push_back(spec.frames);
        largest =
            std::max(largest, std::get<df::TensorSpec>(spec.frames.payload).shape.dims[0].max);
      }
      merged_frames.payload = df::TensorSpec{.dtype = df::DType::UInt8,
                                             .shape = df::Shape::of({df::Dim(1, largest)}),
                                             .layout = df::Dense{}};
    }
    const auto merge = by_layout ? net.add<df::LatestMerge>("merge", std::move(inputs),
                                                            merged_frames, merge_options)
                                 : net.add<df::LatestMerge>("merge", frames, merge_options);
    run->merge = merge.index;
    // Each input's one waiting frame: a newer one replaces it.
    constexpr df::LinkPolicy kWaiting{
        .depth = 1, .overflow = df::Overflow::DropOldest, .stale_after = {}};
    for (std::size_t k = 0; k < n; ++k) {
      const int fps = run->chains[k].merged_fps = planned.chains[k].merge_fps;
      require(net.connect(frames_out[k], merge.in(static_cast<std::uint32_t>(k)),
                          limited(kWaiting, fps)),
              where);
    }
    for (std::size_t j = 0; j < pushed; ++j) {
      const auto feed = net.add<df::Feed>("input" + std::to_string(j), frames, df::Feed::Options{});
      run->pushed_feeds.push_back(feed.index);
      require(net.connect(feed.out(), merge.in(static_cast<std::uint32_t>(n + j)), kWaiting),
              where);
    }
    for (const std::size_t output : merged->frame_outputs) {
      const DataflowOutputConfig& own = config.outputs[output];
      const auto fetch =
          net.add<df::Fetch>(fetch_name(output), merged_frames, df::Fetch::Options{.retained = 1});
      run->fetches.push_back({output, fetch.index, false, DataflowCameraRun::kMerged});
      require(net.connect(merge.out(), fetch.in(), output_link(own, units_link(own))), where);
    }
    return {merge.out(), std::move(merged_frames), kDataflowRouteLink};
  }

  // The operators of `route` (nothing without a Model) behind `head`, and a Fetch per Output of
  // `outputs`; `camera`: whose results they are (DataflowCameraRun::Fetched::camera). Returns the
  // results, for a match.
  Head add_route(const DataflowCameraRun::Route& route, const Head& head,
                 const std::vector<std::size_t>& outputs, std::uint32_t camera) {
    if (!route.model) {
      return {};
    }
    std::vector<DataflowRouteOutput> fetched;
    for (const std::size_t output : outputs) {
      const DataflowOutputConfig& own = config.outputs[output];
      fetched.push_back({fetch_name(output), own.terminal_drop ? own.terminal_depth : own.ahead(),
                         own.terminal_drop});
    }
    DataflowRoutePart part = add_dataflow_route(
        net, *route.model,
        camera == DataflowCameraRun::kMerged ? merged->model_nodes
                                             : planned.chains[camera].model_nodes,
        route.loaded, head, fetched, where, pipeline_internal::DataflowErrorSite::Build,
        /*joined=*/false, /*media=*/true, route.layouts,
        camera == DataflowCameraRun::kMerged ? "" : name("", camera));
    for (std::size_t o = 0; o < outputs.size(); ++o) {
      run->fetches.push_back({outputs[o], part.fetches[o], true, camera});
      run->fetches.back().fps = camera < n ? planned.chains[camera].model_fps : 0;
    }
    run->timed.insert(run->timed.end(), part.timed.begin(), part.timed.end());
    return std::move(part.results);
  }

  const DataflowRunConfig& config;
  const DataflowCameraComponentConfig& planned;
  const std::size_t n; // its cameras
  const char* const where;
  const DataflowCameraMergeConfig* const merged;
  const std::span<const std::unique_ptr<DataflowInputPort>> ports; // the Run's
  const std::span<const DataflowStreamDescription> descriptions;
  const std::span<const std::uint32_t> streams;
  std::vector<DataflowOpenedCamera> sessions;
  std::vector<std::optional<DataflowLateCamera>> late;
  std::unique_ptr<DataflowCameraRun> run;
  std::size_t lead = 0;
  bool by_layout = false; // a merge of unlike frames
  // Per camera: its decoder (none: its source gives its frames), its frames, and their port.
  std::vector<std::optional<DecodeOp::Options>> decoders;
  std::vector<DecodeOp::FrameSpec> specs;
  std::vector<df::OutputRef> frames_out;
  std::vector<Head> results; // per camera: its Model's
  df::Net net;
};

} // namespace

std::unique_ptr<DataflowCameraRun>
plan_camera_component(const DataflowRunConfig& config, std::size_t component,
                      std::span<const std::unique_ptr<DataflowInputPort>> ports,
                      std::span<const DataflowStreamDescription> descriptions,
                      std::span<const std::uint32_t> streams,
                      std::vector<DataflowOpenedCamera> sessions,
                      std::vector<std::optional<DataflowLateCamera>> late) {
  static_assert(kDataflowMergeInputs == df::LatestMerge::kMaxInputs);
  return ComponentPlan(config, component, ports, descriptions, streams, std::move(sessions),
                       std::move(late))
      .start();
}

std::uint32_t dataflow_frame_camera(const DataflowCameraRun& run, std::uint32_t camera,
                                    std::uint32_t stream) noexcept {
  if (camera != DataflowCameraRun::kMerged) {
    return camera;
  }
  for (std::uint32_t k = 0; k < run.chains.size(); ++k) {
    if (run.chains[k].stream == stream) {
      return k;
    }
  }
  return DataflowCameraRun::kMerged;
}

const DataflowDecodedFrame& dataflow_camera_layout(const DataflowCameraRun& run,
                                                   std::uint32_t camera) noexcept {
  return camera < run.layouts.of.size() ? run.layouts.layouts[run.layouts.of[camera]] : run.frame;
}

std::string dataflow_camera_caps(const DataflowCameraRun& run, std::uint32_t camera, int fps) {
  if (run.encoded) {
    return run.chains.front().units.caps;
  }
  const bool own = camera < run.chains.size();
  const DataflowDecodedFrame& frame = dataflow_camera_layout(run, camera);
  std::uint64_t num = own ? run.chains[camera].caps_fps_num : run.caps_fps_num;
  std::uint64_t den = own ? run.chains[camera].caps_fps_den : run.caps_fps_den;
  if (fps > 0) {
    num = static_cast<std::uint64_t>(fps);
    den = 1U;
  } else if (den == 0U) {
    num = own ? run.chains[camera].framerate_milli : run.framerate_milli;
    den = 1000U;
    const std::uint64_t g = num == 0U ? den : std::gcd(num, den);
    num /= g;
    den /= g;
  }
  if (frame.format == DataflowDecodedFrame::Format::YUYV) {
    return dataflow_usb_yuyv_caps(frame.width, frame.height, num, den,
                                  own ? run.chains[camera].colorimetry : run.colorimetry);
  }
  return std::string("video/x-raw, format=(string)") + dataflow_frame_format_name(frame.format) +
         ", width=(int)" + std::to_string(frame.width) + ", height=(int)" +
         std::to_string(frame.height) + ", framerate=(fraction)" + std::to_string(num) + "/" +
         std::to_string(den);
}

const char* dataflow_encoded_media_type(EncodedSpec::Codec codec) noexcept {
  switch (codec) {
  case EncodedSpec::Codec::H264:
    return "video/x-h264";
  case EncodedSpec::Codec::H265:
    return "video/x-h265";
  case EncodedSpec::Codec::JPEG:
    return "image/jpeg";
  default:
    return "";
  }
}

std::int64_t dataflow_camera_frame_duration(const DataflowCameraRun& run, std::uint32_t camera,
                                            int fps) noexcept {
  if (fps <= 0 && !run.cameras.empty()) {
    const DataflowCameraCodec& of = run.cameras[camera < run.cameras.size() ? camera : 0U];
    if (!dataflow_picture_states_duration(of.codec, of.bus)) {
      return -1;
    }
  }
  const std::uint32_t milli = fps > 0                      ? static_cast<std::uint32_t>(fps) * 1000U
                              : camera < run.chains.size() ? run.chains[camera].framerate_milli
                                                           : run.framerate_milli;
  return milli == 0U ? -1 : static_cast<std::int64_t>(1'000'000'000'000ULL / milli);
}

} // namespace simaai::neat::runtime

#endif
