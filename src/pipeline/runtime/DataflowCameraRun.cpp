// A camera graph's Run on the Dataflow backend (DataflowCameraRun.h).

#include "pipeline/runtime/DataflowCameraRun.h"

#if defined(SIMANEAT_WITH_DATAFLOW_MEDIA) && defined(SIMANEAT_WITH_DATAFLOW_SOC_DECODE)

#include "pipeline/ErrorCodes.h"
#include "pipeline/internal/ErrorUtil.h"
#include "pipeline/internal/DataflowErrorMap.h"
#include "pipeline/internal/DataflowNotCarried.h"
#include "pipeline/runtime/DataflowCameraGraph.h"
#include "pipeline/runtime/DataflowMediaSource.h"
#include "pipeline/runtime/DataflowModelRoute.h"

#include <algorithm>
#include <cctype>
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

// A Model behind a 4:2:2 Motion JPEG camera's NV16 frames (DECISIONS.md 114): one that reads
// NV16 is not carried on this backend yet (its preprocessing reads one NV12 frame geometry), and
// GStreamer runs it; one that reads another format refuses the frames, as GStreamer's run of it
// yields no result, with the formats both sides state.
// `model_route` and `options` are the route's (the camera's own, or its merge's).
void refuse_nv16_model(const DataflowCameraConfig& camera,
                       const std::vector<std::shared_ptr<Node>>& model_route,
                       const GraphOptions& options, const char* where) {
  pipeline_internal::DataflowNotCarried why;
  const std::optional<pipeline_internal::sima::SimaPluginStaticManifest> manifest =
      dataflow_model_manifest(model_route, options, &why);
  if (!manifest) {
    pipeline_internal::throw_dataflow_not_carried(where, why);
  }
  std::string format;
  for (const pipeline_internal::sima::StageStaticSpec& stage : manifest->stages) {
    if (stage.processcvu.graph_name == "preproc") {
      format = stage.processcvu.input_img_type;
      break;
    }
  }
  std::transform(format.begin(), format.end(), format.begin(),
                 [](unsigned char c) { return static_cast<char>(std::toupper(c)); });
  if (format == "NV16") {
    pipeline_internal::throw_dataflow_not_carried(
        where, {error_codes::kPipelineShape, "the Model behind node " + camera.decoder_text,
                "it reads the camera's NV16 frames (a 4:2:2 Motion JPEG camera, out_format = "
                "NV16)"});
  }
  throw_dataflow_camera_format(
      camera, (format.empty() ? std::string("NV12") : format) + " (the Model's input format)",
      "NV16 (out_format = NV16)",
      {"Configure the connected stages to use a supported media format.",
       "Add an explicit media-format conversion stage when the formats differ.",
       "Set the Model's input format to NV16 (PreprocessColorFormat::NV16) for this camera's "
       "frames."});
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
          .framerate_milli = d.framerate_milli,
          .chroma_format = d.chroma_format};
}

std::vector<std::unique_ptr<DataflowCameraRun>> start_dataflow_cameras(
    const DataflowRunConfig& config, std::span<const std::uint32_t> streams,
    std::vector<std::function<void(const media::RtspSource::Event&)>> on_events) {
  // Every camera of every component, in the components' order: the index of streams, on_events.
  std::vector<const DataflowCameraConfig*> cameras;
  for (const auto& component : config.cameras) {
    for (const DataflowCameraConfig& chain : component->chains) {
      cameras.push_back(&chain);
    }
  }
  const std::size_t n = cameras.size();
  const auto deadline = std::chrono::steady_clock::now() + kDataflowCameraOpenBudget;
  std::vector<std::optional<media::RtspSession>> sessions(n);
  if (n == 1U) {
    sessions[0].emplace(
        open_dataflow_camera(*cameras[0], deadline, streams[0], std::move(on_events[0])));
  } else {
    // Every camera at once, bounded, under one deadline; each thread keeps its session or its
    // error.
    std::vector<std::exception_ptr> errors(n);
    std::counting_semaphore<kDataflowCameraOpensAtOnce> slots(kDataflowCameraOpensAtOnce);
    {
      std::vector<std::jthread> opening; // joined when this block ends, on every path
      opening.reserve(n);
      for (std::size_t k = 0; k < n; ++k) {
        const auto open = [&, k] {
          slots.acquire();
          try {
            sessions[k].emplace(
                open_dataflow_camera(*cameras[k], deadline, streams[k], std::move(on_events[k])));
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
  }
  std::vector<std::unique_ptr<DataflowCameraRun>> runs;
  std::size_t at = 0;
  for (std::size_t c = 0; c < config.cameras.size(); ++c) {
    const std::size_t chains = config.cameras[c]->chains.size();
    std::vector<DataflowStreamDescription> descriptions;
    std::vector<std::optional<media::RtspSession>> own;
    for (std::size_t k = at; k < at + chains; ++k) {
      descriptions.push_back(dataflow_stream_description(sessions[k]->description()));
      own.push_back(std::move(sessions[k]));
    }
    at += chains;
    runs.push_back(plan_camera_component(config, c, descriptions, std::move(own)));
  }
  return runs;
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

DataflowDecodedFrame decoded_frame(const DecodeOp::FrameSpec& frames) {
  return {frames.width,
          frames.height,
          frames.pitch,
          frames.y_offset,
          frames.uv_offset,
          static_cast<std::uint64_t>(
              std::get<df::TensorSpec>(frames.frames.payload).shape.dims[0].max)};
}

bool same_frame(const DataflowDecodedFrame& a, const DataflowDecodedFrame& b) noexcept {
  return a.width == b.width && a.height == b.height && a.pitch == b.pitch &&
         a.y_offset == b.y_offset && a.uv_offset == b.uv_offset && a.bytes == b.bytes;
}

} // namespace

std::unique_ptr<DataflowCameraRun>
plan_camera_component(const DataflowRunConfig& config, std::size_t component,
                      std::span<const DataflowStreamDescription> descriptions,
                      std::vector<std::optional<media::RtspSession>> sessions) {
  static_assert(kDataflowMergeInputs == df::LatestMerge::kMaxInputs);
  const DataflowCameraComponentConfig& planned = *config.cameras[component];
  const std::size_t n = planned.chains.size();
  const char* const where = config.where.c_str();
  using Codec = DataflowCameraConfig::Codec;
  const DataflowCameraMergeConfig* const merged = planned.merge ? &*planned.merge : nullptr;
  const DataflowCameraConfig& first = planned.chains.front();
  const std::vector<std::shared_ptr<Node>>& model_route =
      merged ? merged->model_route : first.model_route;
  const GraphOptions& route_options = merged ? merged->graph_options : first.graph_options;
  // Each camera's decoder, as its stream's SPS states it and its chain's options ask.
  std::vector<DecodeOp::Options> decoders;
  std::vector<DecodeOp::FrameSpec> specs;
  for (std::size_t k = 0; k < n; ++k) {
    const DataflowCameraConfig& camera = planned.chains[k];
    const DataflowStreamDescription& d = descriptions[k];
    if (!sessions[k]) {
      // Pushed units (cam-units' chain without a source) plan here too, once that chain is
      // carried.
      pipeline_internal::throw_dataflow_not_carried(
          where, {error_codes::kOptionOutOfRange, "node " + camera.decoder_text,
                  "it is fed pushed units, which this backend does not carry yet"});
    }
    if (const pipeline_internal::DataflowNotCarried size =
            dataflow_camera_size_check(camera, d.width, d.height)) {
      pipeline_internal::throw_dataflow_not_carried(where, size);
    }
    if (camera.codec == Codec::Jpeg && (d.chroma_format == 2U) != camera.yuv422) {
      // GStreamer's decoder refuses a Motion JPEG of another chroma than its out_format at the
      // build, with these facts (DECISIONS.md 94, 114).
      const bool stream422 = d.chroma_format == 2U;
      throw_dataflow_camera_format(
          camera,
          camera.yuv422 ? "JPEG 4:2:2 for out_format=NV16" : "JPEG 4:2:0 for out_format=NV12",
          stream422 ? "JPEG 4:2:2" : "JPEG 4:2:0",
          {"Configure the connected stages to use a supported media format.",
           "Add an explicit media-format conversion stage when the formats differ.",
           stream422 ? "Use out_format = NV16 for this 4:2:2 camera (RtspDecodedInputOptions::"
                       "out_format or SimaDecodeOptions::out_format)."
                     : "Use out_format = NV12 for this 4:2:0 camera (RtspDecodedInputOptions::"
                       "out_format or SimaDecodeOptions::out_format)."});
    }
    if (camera.yuv422 && !model_route.empty()) {
      refuse_nv16_model(camera, model_route, route_options, where);
    }
    // The decoder, as the stream's SPS (a JPEG stream: its header) states it and the chain's
    // options ask.
    decoders.push_back(decoder_options(camera, d));
    // The level in its codec's unit: H.264 10 x the level, H.265 30 x; Motion JPEG has none.
    const unsigned per_level = camera.codec == Codec::H265 ? 30U : 10U;
    const std::string stream_text =
        "the camera's " + std::to_string(d.width) + "x" + std::to_string(d.height) +
        (camera.codec == Codec::Jpeg
             ? std::string(d.chroma_format == 2U ? " Motion JPEG 4:2:2 stream"
                                                 : " Motion JPEG 4:2:0 stream")
             : std::string(camera.codec == Codec::H265 ? " H.265" : " H.264") + " stream (level " +
                   std::to_string(d.level_idc / per_level) + "." +
                   std::to_string(d.level_idc % per_level * 10U / per_level) + ")");
    df::Result<DecodeOp::FrameSpec> spec = DecodeOp::frame_spec(decoders.back());
    if (const df::Error* error = df::failure(spec)) {
      pipeline_internal::throw_dataflow_not_carried(
          where,
          {error_codes::kOptionOutOfRange, stream_text,
           std::string("the decoder refuses it (") + (error->message ? error->message : "") + ")"});
    }
    specs.push_back(std::get<DecodeOp::FrameSpec>(std::move(spec)));
  }
  const DecodeOp::FrameSpec& frames = specs.front();
  auto run = std::make_unique<DataflowCameraRun>();
  run->frame = decoded_frame(frames);
  // The cameras of a merge give one frame: the first camera's, which the route is planned for.
  for (std::size_t k = 1; k < n; ++k) {
    if (planned.chains[k].yuv422 != first.yuv422) {
      pipeline_internal::throw_dataflow_not_carried(
          where, {error_codes::kOptionOutOfRange, "the merge of " + std::to_string(n) + " cameras",
                  "node " + planned.chains[k].decoder_text + " gives " +
                      (planned.chains[k].yuv422 ? "NV16" : "NV12") + " frames and node " +
                      first.decoder_text + " " + (first.yuv422 ? "NV16" : "NV12") +
                      ", and the cameras of one merge give frames of one format on this backend"});
    }
    if (!same_frame(decoded_frame(specs[k]), run->frame)) {
      pipeline_internal::throw_dataflow_not_carried(
          where, {error_codes::kOptionOutOfRange, "the merge of " + std::to_string(n) + " cameras",
                  "node " + planned.chains[k].decoder_text + " gives " +
                      std::to_string(descriptions[k].width) + "x" +
                      std::to_string(descriptions[k].height) + " frames and node " +
                      first.decoder_text + " " + std::to_string(descriptions[0].width) + "x" +
                      std::to_string(descriptions[0].height) +
                      ", and the cameras of one merge give frames of one size on this backend"});
    }
  }
  run->frame.nv16 = first.yuv422;
  run->framerate_milli = first.stated_fps > 0 ? static_cast<std::uint32_t>(first.stated_fps) * 1000U
                                              : descriptions[0].framerate_milli;
  run->binding.spec = frames.frames;
  run->binding.semantic.image =
      ImageSpec{first.yuv422 ? ImageSpec::PixelFormat::NV16 : ImageSpec::PixelFormat::NV12, ""};
  if (!model_route.empty()) {
    // The Model's route, planned again for the one frame size and layout the camera has.
    InputOptions nv12;
    nv12.payload_type = PayloadType::Image;
    nv12.format = FormatTag::NV12;
    nv12.memory_policy = InputMemoryPolicy::Ev74;
    pipeline_internal::DataflowNotCarried why;
    run->model = plan_dataflow_model_route(model_route, route_options, nv12, {}, &why, &run->frame);
    if (!run->model) {
      pipeline_internal::throw_dataflow_not_carried(where, why);
    }
    run->loaded = load_dataflow_model_route(*run->model, where);
    run->binding.pulled = &run->model->output;
  }
  // The Net: each camera -> its decoder -> [its Outputs], and either the one camera's route or the
  // merge of every camera -> [the route] -> its Outputs. One camera keeps the names it always had.
  df::Net net;
  const auto name = [n](const char* what, std::size_t k) {
    return n == 1U ? std::string(what) : what + std::to_string(k);
  };
  // Each Output its own Fetch; one Output keeps the name it always had, "output".
  const bool one = planned.outputs.size() == 1U;
  const auto fetch_name = [one](std::size_t output) {
    return one ? std::string("output") : "output" + std::to_string(output);
  };
  // A Block link as deep as its Output's link: the route's results, and the merged frames.
  const auto output_link = [&](std::size_t output) {
    return df::LinkPolicy{.depth = config.outputs[output].link_depth,
                          .overflow = df::Overflow::Block,
                          .stale_after = {}};
  };
  constexpr df::LinkPolicy kRouteLink{
      .depth = 1, .overflow = df::Overflow::Block, .stale_after = {}};
  std::vector<df::OperatorRef<DecodeOp>> decoder_ops;
  for (std::size_t k = 0; k < n; ++k) {
    const DataflowCameraConfig& camera = planned.chains[k];
    const auto source = net.add<media::RtspSource>(name("camera", k), std::move(*sessions[k]));
    const auto decoder = net.add<DecodeOp>(name("decoder", k), decoders[k]);
    run->cameras.push_back({camera.codec, source.index, decoder.index});
    if (k == 0U) {
      run->source = source.index;
      run->decoder = decoder.index;
    }
    decoder_ops.push_back(decoder);
    require(
        net.connect(source.out(), decoder.in(),
                    df::LinkPolicy{.depth = 4, .overflow = df::Overflow::Block, .stale_after = {}}),
        where);
    // The decoder's frames to its own Outputs through the frames link the chain's Queue decides
    // (DECISIONS.md 70).
    for (const std::size_t output : camera.frame_outputs) {
      const auto fetch =
          net.add<df::Fetch>(fetch_name(output), frames.frames, df::Fetch::Options{.retained = 1});
      run->fetches.push_back({output, fetch.index, false, static_cast<std::uint32_t>(k)});
      require(net.connect(decoder.out(), fetch.in(),
                          df::LinkPolicy{.depth = dataflow_camera_frames_depth(
                                             camera, config.outputs[output].link_depth),
                                         .overflow = dataflow_camera_frames_overflow(camera),
                                         .stale_after = {}}),
              where);
    }
  }
  // What feeds the route and the merged Outputs: the merge, or the one camera's decoder.
  std::optional<df::OutputRef> head;
  df::LinkPolicy head_link = kRouteLink;
  std::vector<std::size_t> route_outputs = merged ? merged->route_outputs : first.route_outputs;
  if (merged) {
    const auto merge = net.add<df::LatestMerge>(
        "merge", frames.frames,
        df::LatestMerge::Options{.inputs = static_cast<std::uint32_t>(n),
                                 .max_inflight_per_stream = merged->max_inflight_per_stream,
                                 .max_inflight_total = merged->max_inflight_total,
                                 .uncounted = 0});
    run->merge = merge.index;
    // Each camera's one waiting frame (LATEST_MERGE.md 1): a newer one replaces it.
    for (std::size_t k = 0; k < n; ++k) {
      require(net.connect(decoder_ops[k].out(), merge.in(static_cast<std::uint32_t>(k)),
                          df::LinkPolicy{
                              .depth = 1, .overflow = df::Overflow::DropOldest, .stale_after = {}}),
              where);
    }
    for (const std::size_t output : merged->frame_outputs) {
      const auto fetch =
          net.add<df::Fetch>(fetch_name(output), frames.frames, df::Fetch::Options{.retained = 1});
      run->fetches.push_back({output, fetch.index, false, DataflowCameraRun::kMerged});
      require(net.connect(merge.out(), fetch.in(), output_link(output)), where);
    }
    head = merge.out();
  } else if (!route_outputs.empty()) {
    head = decoder_ops.front().out();
    head_link = df::LinkPolicy{.depth = dataflow_camera_frames_depth(
                                   first, config.outputs[route_outputs.front()].link_depth),
                               .overflow = dataflow_camera_frames_overflow(first),
                               .stale_after = {}};
  }
  if (run->model) {
    df::PortSpec produced;
    const std::vector<std::uint32_t> ops = add_dataflow_model_ops(
        net, *run->model, run->loaded, frames.frames, produced, false, /*media=*/true);
    const auto op = [&ops](std::size_t i) { return df::OperatorRef<df::Operator>{ops[i]}; };
    for (const std::size_t output : route_outputs) {
      const auto fetch =
          net.add<df::Fetch>(fetch_name(output), produced, df::Fetch::Options{.retained = 1});
      run->fetches.push_back({output, fetch.index, true, merged ? DataflowCameraRun::kMerged : 0U});
      require(net.connect(op(ops.size() - 1U).out(), fetch.in(), output_link(output)), where);
    }
    for (std::size_t i = ops.size() - 1U; i > 0U; --i) {
      require(net.connect(op(i - 1U).out(), op(i).in(), kRouteLink), where);
    }
    require(net.connect(*head, op(0).in(), head_link), where);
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
  return std::string("video/x-raw, format=(string)") + (run.frame.nv16 ? "NV16" : "NV12") +
         ", width=(int)" + std::to_string(run.frame.width) + ", height=(int)" +
         std::to_string(run.frame.height) + ", framerate=(fraction)" + std::to_string(num) + "/" +
         std::to_string(den);
}

std::int64_t dataflow_camera_frame_duration(const DataflowCameraRun& run) noexcept {
  return run.framerate_milli == 0U
             ? -1
             : static_cast<std::int64_t>(1'000'000'000'000ULL / run.framerate_milli);
}

} // namespace simaai::neat::runtime

#endif
