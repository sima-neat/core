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
#include <numeric>
#include <string>
#include <utility>
#include <variant>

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

df::Overflow dataflow_camera_frames_overflow(const DataflowRunConfig& config) {
  const DataflowOutputConfig& output = config.outputs.front();
  if (output.terminal_drop || config.link_policy == OverflowPolicy::KeepLatest) {
    return df::Overflow::DropOldest;
  }
  if (config.link_policy == OverflowPolicy::DropIncoming) {
    return df::Overflow::DropIncoming;
  }
  return df::Overflow::Block;
}

std::unique_ptr<DataflowCameraRun> start_dataflow_camera(const DataflowRunConfig& config,
                                                         std::uint32_t stream) {
  const DataflowCameraConfig& camera = *config.camera;
  const char* const where = config.where.c_str();
  media::RtspSession session = open_dataflow_camera(
      camera, std::chrono::steady_clock::now() + kDataflowCameraOpenBudget, stream);
  const media::RtspSession::Description& d = session.description();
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
        where, {error_codes::kOptionOutOfRange, stream_text,
                std::string("the decoder refuses it (") + (error->message ? error->message : "") +
                    ")"});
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
  run->framerate_milli = camera.stated_fps > 0 ? static_cast<std::uint32_t>(camera.stated_fps) * 1000U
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
  const auto source = net.add<media::RtspSource>("camera", std::move(session));
  const auto decoder = net.add<DecodeOp>("decoder", options);
  run->source = source.index;
  run->decoder = decoder.index;
  require(net.connect(source.out(), decoder.in(),
                      df::LinkPolicy{.depth = 4, .overflow = df::Overflow::Block, .stale_after = {}}),
          where);
  const DataflowOutputConfig& output = config.outputs.front();
  const df::LinkPolicy frames_link{.depth = output.link_depth,
                                   .overflow = dataflow_camera_frames_overflow(config),
                                   .stale_after = {}};
  if (run->model) {
    df::PortSpec produced;
    const std::vector<std::uint32_t> ops = add_dataflow_model_ops(
        net, *run->model, run->loaded, frames.frames, produced, false, /*media=*/true);
    const auto op = [&ops](std::size_t i) { return df::OperatorRef<df::Operator>{ops[i]}; };
    const auto fetch = net.add<df::Fetch>("output", produced, df::Fetch::Options{.retained = 1});
    run->fetch = fetch.index;
    require(net.connect(op(ops.size() - 1U).out(), fetch.in(),
                        df::LinkPolicy{.depth = output.link_depth,
                                       .overflow = df::Overflow::Block,
                                       .stale_after = {}}),
            where);
    for (std::size_t i = ops.size() - 1U; i > 0U; --i) {
      require(net.connect(op(i - 1U).out(), op(i).in(),
                          df::LinkPolicy{.depth = 1, .overflow = df::Overflow::Block,
                                         .stale_after = {}}),
              where);
    }
    require(net.connect(decoder.out(), op(0).in(), frames_link), where);
  } else {
    const auto fetch =
        net.add<df::Fetch>("output", frames.frames, df::Fetch::Options{.retained = 1});
    run->fetch = fetch.index;
    require(net.connect(decoder.out(), fetch.in(), frames_link), where);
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

void dataflow_camera_pull_error(const DataflowCameraRun& run, const df::Error& error,
                                const std::string& where, PullError& out) {
  namespace error_util = pipeline_internal::error_util;
  const std::string message = error.message && *error.message ? error.message : "runtime error";
  const auto set = [&](const char* code, const std::string& text, const std::string& hint) {
    GraphReport report = error_util::make_report(code, text, {}, hint);
    out.code = code;
    out.message = error_util::decorate_error(code, report.repro_note);
    out.report = std::move(report);
  };
  switch (media::failure_of(error)) {
  case media::Failure::Lost:
  case media::Failure::Connection:
  case media::Failure::Credentials:
    set(error_codes::kRtspConnectionFailed,
        where + ": Neat lost the connection to the RTSP source (" + message + ")", {});
    return;
  case media::Failure::InvalidStream:
    set(error_codes::kInvalidH264Stream, where + ": " + message, {});
    return;
  case media::Failure::Ended:
  case media::Failure::None:
    break;
  }
  if (error.origin == df::Origin::Codecs && error.code == df::ErrorCode::Unsupported) {
    const pipeline_internal::DataflowNotCarried what{
        error_codes::kPipelineShape, "the camera's stream",
        "its frame size changed mid-stream from the " + std::to_string(run.frame.width) + "x" +
            std::to_string(run.frame.height) + " frames this Run was built for"};
    set(error_codes::kPipelineShape,
        where + ": " + pipeline_internal::dataflow_not_carried_sentence(what) + ".",
        pipeline_internal::dataflow_backend_action(pipeline_internal::DataflowRemedy::Backend));
    return;
  }
  const pipeline_internal::DataflowErrorMapping mapping = pipeline_internal::map_dataflow_error(error);
  set(mapping.code, pipeline_internal::dataflow_error_text(error, where), mapping.hint);
}

} // namespace simaai::neat::runtime

#endif
