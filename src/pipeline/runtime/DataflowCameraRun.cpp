// A camera graph's Run on the Dataflow backend (DataflowCameraRun.h).

#include "pipeline/runtime/DataflowCameraRun.h"

#if defined(SIMANEAT_WITH_DATAFLOW_MEDIA) && defined(SIMANEAT_WITH_DATAFLOW_SOC_DECODE)

#include "pipeline/ErrorCodes.h"
#include "pipeline/internal/ErrorUtil.h"
#include "pipeline/internal/DataflowErrorMap.h"
#include "pipeline/internal/DataflowNotCarried.h"
#include "pipeline/runtime/DataflowMediaSource.h"
#include "pipeline/runtime/DataflowModelRoute.h"

#include <chrono>
#include <exception>
#include <numeric>
#include <optional>
#include <semaphore>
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

DataflowStreamDescription dataflow_stream_description(const media::RtspSession::Description& d) {
  return {.coded_width = d.coded_width,
          .coded_height = d.coded_height,
          .crop_left = d.crop_left,
          .crop_top = d.crop_top,
          .width = d.width,
          .height = d.height,
          .level_idc = d.level_idc,
          .reorder_free = d.reorder_free,
          .framerate_milli = d.framerate_milli};
}

std::unique_ptr<DataflowCameraRun>
start_dataflow_camera(const DataflowRunConfig& config, std::size_t component, std::uint32_t stream,
                      std::function<void(const media::RtspSource::Event&)> on_event) {
  const DataflowCameraConfig& camera = config.cameras[component]->chains.front();
  media::RtspSession session =
      open_dataflow_camera(camera, std::chrono::steady_clock::now() + kDataflowCameraOpenBudget,
                           stream, std::move(on_event));
  const DataflowStreamDescription d = dataflow_stream_description(session.description());
  return plan_camera_component(config, component, d, std::move(session), stream);
}

std::vector<std::unique_ptr<DataflowCameraRun>>
start_dataflow_cameras(const DataflowRunConfig& config, std::span<const std::uint32_t> streams,
                       std::vector<std::function<void(const media::RtspSource::Event&)>>
                           on_events) {
  const std::size_t n = config.cameras.size();
  std::vector<std::unique_ptr<DataflowCameraRun>> runs;
  if (n == 1U) {
    runs.push_back(start_dataflow_camera(config, 0, streams[0], std::move(on_events[0])));
    return runs;
  }
  // Every camera at once, bounded, under one deadline; each thread keeps its session or its error.
  const auto deadline = std::chrono::steady_clock::now() + kDataflowCameraOpenBudget;
  std::vector<std::optional<media::RtspSession>> sessions(n);
  std::vector<std::exception_ptr> errors(n);
  std::counting_semaphore<kDataflowCameraOpensAtOnce> slots(kDataflowCameraOpensAtOnce);
  {
    std::vector<std::jthread> opening; // joined when this block ends, on every path
    opening.reserve(n);
    for (std::size_t k = 0; k < n; ++k) {
      const auto open = [&, k] {
        slots.acquire();
        try {
          sessions[k].emplace(open_dataflow_camera(config.cameras[k]->chains.front(), deadline,
                                                   streams[k], std::move(on_events[k])));
        } catch (...) {
          errors[k] = std::current_exception();
        }
        slots.release();
      };
      try {
        opening.emplace_back(open);
      } catch (const std::system_error&) {
        open(); // no thread to be had: this camera on this thread
      }
    }
  }
  for (std::size_t k = 0; k < n; ++k) {
    if (errors[k]) {
      sessions.clear(); // every opened session closes (TEARDOWN) before the error leaves
      std::rethrow_exception(errors[k]);
    }
  }
  for (std::size_t k = 0; k < n; ++k) {
    const DataflowStreamDescription d = dataflow_stream_description(sessions[k]->description());
    runs.push_back(plan_camera_component(config, k, d, std::move(sessions[k]), streams[k]));
  }
  return runs;
}

std::unique_ptr<DataflowCameraRun> plan_camera_component(const DataflowRunConfig& config,
                                                         std::size_t component,
                                                         const DataflowStreamDescription& d,
                                                         std::optional<media::RtspSession> session,
                                                         std::uint32_t /*stream*/) {
  const DataflowCameraComponentConfig& planned = *config.cameras[component];
  const DataflowCameraConfig& camera = planned.chains.front();
  const char* const where = config.where.c_str();
  if (!session) {
    // Pushed units (cam-units' chain without a source) plan here too, once that chain is carried.
    pipeline_internal::throw_dataflow_not_carried(
        where, {error_codes::kOptionOutOfRange, "node " + camera.decoder_text,
                "it is fed pushed units, which this backend does not carry yet"});
  }
  if (const pipeline_internal::DataflowNotCarried size =
          dataflow_camera_size_check(camera, d.width, d.height)) {
    pipeline_internal::throw_dataflow_not_carried(where, size);
  }
  // The decoder, as the stream's SPS states it and the chain's options ask.
  DecodeOp::Options options;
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
  const std::string stream_text = "the camera's " + std::to_string(d.width) + "x" +
                                  std::to_string(d.height) + " H.264 stream (level " +
                                  std::to_string(d.level_idc / 10) + "." +
                                  std::to_string(d.level_idc % 10) + ")";
  df::Result<DecodeOp::FrameSpec> spec = DecodeOp::frame_spec(options);
  if (const df::Error* error = df::failure(spec)) {
    pipeline_internal::throw_dataflow_not_carried(
        where,
        {error_codes::kOptionOutOfRange, stream_text,
         std::string("the decoder refuses it (") + (error->message ? error->message : "") + ")"});
  }
  const DecodeOp::FrameSpec& frames = std::get<DecodeOp::FrameSpec>(spec);
  auto run = std::make_unique<DataflowCameraRun>();
  run->frame = {frames.width,
                frames.height,
                frames.pitch,
                frames.y_offset,
                frames.uv_offset,
                static_cast<std::uint64_t>(
                    std::get<df::TensorSpec>(frames.frames.payload).shape.dims[0].max)};
  run->framerate_milli = camera.stated_fps > 0
                             ? static_cast<std::uint32_t>(camera.stated_fps) * 1000U
                             : d.framerate_milli;
  run->binding.spec = frames.frames;
  run->binding.semantic.image = ImageSpec{ImageSpec::PixelFormat::NV12, ""};
  if (!camera.model_route.empty()) {
    // The Model's route, planned again for the one frame size and layout the camera has.
    InputOptions nv12;
    nv12.payload_type = PayloadType::Image;
    nv12.format = FormatTag::NV12;
    nv12.memory_policy = InputMemoryPolicy::Ev74;
    pipeline_internal::DataflowNotCarried why;
    run->model = plan_dataflow_model_route(camera.model_route, camera.graph_options, nv12, {}, &why,
                                           &run->frame);
    if (!run->model) {
      pipeline_internal::throw_dataflow_not_carried(where, why);
    }
    run->loaded = load_dataflow_model_route(*run->model, where);
    run->binding.pulled = &run->model->output;
  }
  // The Net: camera -> decoder -> [the route] -> output.
  df::Net net;
  const auto source = net.add<media::RtspSource>("camera", std::move(*session));
  const auto decoder = net.add<DecodeOp>("decoder", options);
  run->source = source.index;
  run->decoder = decoder.index;
  require(
      net.connect(source.out(), decoder.in(),
                  df::LinkPolicy{.depth = 4, .overflow = df::Overflow::Block, .stale_after = {}}),
      where);
  // Each Output its own Fetch: the decoder's frames through the frames link the chain's Queue
  // decides (DECISIONS.md 70), the route's results through a Block link; each as deep as its
  // Output's link. One Output keeps the name it always had, "output".
  const bool one = camera.frame_outputs.size() + camera.route_outputs.size() == 1U;
  const auto fetch_name = [one](std::size_t output) {
    return one ? std::string("output") : "output" + std::to_string(output);
  };
  const auto frames_link = [&](std::size_t output) {
    return df::LinkPolicy{
        .depth = dataflow_camera_frames_depth(camera, config.outputs[output].link_depth),
        .overflow = dataflow_camera_frames_overflow(camera),
        .stale_after = {}};
  };
  for (const std::size_t output : camera.frame_outputs) {
    const auto fetch =
        net.add<df::Fetch>(fetch_name(output), frames.frames, df::Fetch::Options{.retained = 1});
    run->fetches.push_back({output, fetch.index, false});
    require(net.connect(decoder.out(), fetch.in(), frames_link(output)), where);
  }
  if (run->model) {
    df::PortSpec produced;
    const std::vector<std::uint32_t> ops = add_dataflow_model_ops(
        net, *run->model, run->loaded, frames.frames, produced, false, /*media=*/true);
    const auto op = [&ops](std::size_t i) { return df::OperatorRef<df::Operator>{ops[i]}; };
    for (const std::size_t output : camera.route_outputs) {
      const auto fetch =
          net.add<df::Fetch>(fetch_name(output), produced, df::Fetch::Options{.retained = 1});
      run->fetches.push_back({output, fetch.index, true});
      require(net.connect(op(ops.size() - 1U).out(), fetch.in(),
                          df::LinkPolicy{.depth = config.outputs[output].link_depth,
                                         .overflow = df::Overflow::Block,
                                         .stale_after = {}}),
              where);
    }
    for (std::size_t i = ops.size() - 1U; i > 0U; --i) {
      require(net.connect(
                  op(i - 1U).out(), op(i).in(),
                  df::LinkPolicy{.depth = 1, .overflow = df::Overflow::Block, .stale_after = {}}),
              where);
    }
    require(net.connect(decoder.out(), op(0).in(), frames_link(camera.route_outputs.front())),
            where);
  }
  df::PlanReport failure;
  df::CompileOptions compile{
      .force_fine_clock = false, .retention_limit_bytes = 0, .failure_report = &failure};
  compile.blocks = &df::runner::block_source();
  df::Result<df::Plan> plan = std::move(net).compile(compile);
  if (const df::Error* error = df::failure(plan)) {
    fail(*error, where, failure.mismatch);
  }
  df::Result<df::Session> instantiated =
      std::get<df::Plan>(std::move(plan)).instantiate(df::SessionOptions{});
  if (const df::Error* error = df::failure(instantiated)) {
    fail(*error, where);
  }
  run->session.emplace(std::get<df::Session>(std::move(instantiated)));
  require(run->session->start(), where);
  return run;
}

std::string dataflow_camera_caps(const DataflowCameraRun& run) {
  std::uint64_t num = run.framerate_milli;
  std::uint64_t den = 1000U;
  const std::uint64_t g = num == 0U ? den : std::gcd(num, den);
  num /= g;
  den /= g;
  return "video/x-raw, format=(string)NV12, width=(int)" + std::to_string(run.frame.width) +
         ", height=(int)" + std::to_string(run.frame.height) + ", framerate=(fraction)" +
         std::to_string(num) + "/" + std::to_string(den);
}

std::int64_t dataflow_camera_frame_duration(const DataflowCameraRun& run) noexcept {
  return run.framerate_milli == 0U
             ? -1
             : static_cast<std::int64_t>(1'000'000'000'000ULL / run.framerate_milli);
}

} // namespace simaai::neat::runtime

#endif
