#ifndef SIMA_NEAT_INTERNAL
#define SIMA_NEAT_INTERNAL 1
#endif

#include "builder/Node.h"
#include "gst/GstInit.h"
#include "gst/internal/GstLaunchBindings.h"
#include "graphs/Fragments.h"
#include "nodes/common/Caps.h"
#include "nodes/common/JpegParse.h"
#include "nodes/common/Output.h"
#include "nodes/common/Queue.h"
#include "nodes/io/CameraInput.h"
#include "nodes/io/Input.h"
#include "nodes/io/RTSPInput.h"
#include "nodes/io/UdpOutput.h"
#include "nodes/io/UsbCameraInput.h"
#include "nodes/io/internal/JpegRtpUdpSink.h"
#include "nodes/io/internal/UvcCamera.h"
#include "nodes/groups/RtspEncodedInput.h"
#include "nodes/groups/VideoSender.h"
#include "nodes/rtp/H264Depacketize.h"
#include "nodes/sima/H264DecodeSima.h"
#include "nodes/sima/H264Packetize.h"
#include "nodes/sima/H264Parse.h"
#include "nodes/sima/PCIeSrc.h"
#include "nodes/sima/SimaDecode.h"
#include "pipeline/Graph.h"
#include "pipeline/GraphOptions.h"
#include "pipeline/ErrorCodes.h"
#include "pipeline/NeatError.h"
#include "pipeline/graph/internal/GraphBuildInternal.h"
#include "pipeline/graph/internal/GraphTestHooks.h"
#include "pipeline/runtime/ExecutionGraphPlan.h"
#include "pipeline/runtime/RunCore.h"
#include "pipeline/internal/sima/KernelStageRecipe.h"
#include <simaai/scheduler/client/kernel.h>
#include "jpeg_rtp_udp_sink_fixture.h"
#include "test_main.h"
#include "test_utils.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <set>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

#include <gst/app/gstappsink.h>
#include <gst/app/gstappsrc.h>
#include <unistd.h>

namespace {

template <typename GraphType>
concept AcceptsReleasedBraceConnect = requires(
    GraphType& graph, const GraphType& from, const GraphType& to) { graph.connect(from, to, {}); };

static_assert(std::is_standard_layout_v<simaai::neat::GraphLinkOptions>);
static_assert(std::is_aggregate_v<simaai::neat::GraphLinkOptions>);
static_assert(
    std::is_same_v<decltype(simaai::neat::GraphLinkOptions::max_inflight_per_stream), int>);
static_assert(std::is_same_v<decltype(simaai::neat::GraphLinkOptions::max_inflight_total), int>);
static_assert(AcceptsReleasedBraceConnect<simaai::neat::Graph>);

// RunAdvancedOptions is passed across the public shared-library boundary. Keep
// its released layout pinned: inserting a new bool into the padding after
// copy_input would preserve offsets while making a new library interpret
// uninitialized padding from an old caller as a feature flag.
struct ReleasedRunAdvancedOptionsLayout {
  bool copy_input = false;
  std::size_t max_input_bytes = 0;
  int sync_num_buffers_override = -1;
  bool prepare_output_cpu_visible = false;
};

template <typename T>
concept AcceptsPaddingBoolAsAggregateMember = requires {
  // This is the precise five-member shape that caused the ABI hazard: a new
  // bool inserted between copy_input and max_input_bytes.
  T{false, false, std::size_t{0}, -1, false};
};

static_assert(std::is_standard_layout_v<simaai::neat::RunAdvancedOptions>);
static_assert(std::is_aggregate_v<simaai::neat::RunAdvancedOptions>);
static_assert(!AcceptsPaddingBoolAsAggregateMember<simaai::neat::RunAdvancedOptions>);
static_assert(sizeof(simaai::neat::RunAdvancedOptions) == sizeof(ReleasedRunAdvancedOptionsLayout));
static_assert(alignof(simaai::neat::RunAdvancedOptions) ==
              alignof(ReleasedRunAdvancedOptionsLayout));
static_assert(offsetof(simaai::neat::RunAdvancedOptions, copy_input) ==
              offsetof(ReleasedRunAdvancedOptionsLayout, copy_input));
static_assert(offsetof(simaai::neat::RunAdvancedOptions, max_input_bytes) ==
              offsetof(ReleasedRunAdvancedOptionsLayout, max_input_bytes));
static_assert(offsetof(simaai::neat::RunAdvancedOptions, sync_num_buffers_override) ==
              offsetof(ReleasedRunAdvancedOptionsLayout, sync_num_buffers_override));
static_assert(offsetof(simaai::neat::RunAdvancedOptions, prepare_output_cpu_visible) ==
              offsetof(ReleasedRunAdvancedOptionsLayout, prepare_output_cpu_visible));

class ScopedUnsetEnv {
public:
  explicit ScopedUnsetEnv(const char* key) : key_(key ? key : "") {
    if (const char* value = std::getenv(key_.c_str())) {
      previous_ = value;
    }
    unsetenv(key_.c_str());
  }

  ~ScopedUnsetEnv() {
    if (previous_.has_value()) {
      setenv(key_.c_str(), previous_->c_str(), 1);
    } else {
      unsetenv(key_.c_str());
    }
  }

  ScopedUnsetEnv(const ScopedUnsetEnv&) = delete;
  ScopedUnsetEnv& operator=(const ScopedUnsetEnv&) = delete;

private:
  std::string key_;
  std::optional<std::string> previous_;
};

class FragmentNode final : public simaai::neat::Node {
public:
  FragmentNode(std::string kind, std::string factory, std::string role, std::string properties = {})
      : kind_(std::move(kind)), factory_(std::move(factory)), role_(std::move(role)),
        properties_(std::move(properties)) {}

  std::string kind() const override {
    return kind_;
  }

  std::string backend_fragment(int node_index) const override {
    return factory_ + " name=" + element_name(node_index) + properties_;
  }

  std::vector<std::string> element_names(int node_index) const override {
    return {element_name(node_index)};
  }

  simaai::neat::NodeCapsBehavior caps_behavior() const override {
    return simaai::neat::NodeCapsBehavior::Dynamic;
  }

private:
  std::string element_name(int node_index) const {
    return "n" + std::to_string(node_index) + "_" + role_;
  }

  std::string kind_;
  std::string factory_;
  std::string role_;
  std::string properties_;
};

std::vector<std::shared_ptr<simaai::neat::Node>> make_consumer_nodes() {
  std::vector<std::shared_ptr<simaai::neat::Node>> nodes;
  // Model-managed routes render multiple hardware stages inside one Node
  // fragment. Keep explicit false/default properties here to prove that the
  // fused renderer rewrites the matching stage segment rather than mistaking
  // Runner's `async` token for ProcessMLA's independent pool settings.
  nodes.push_back(std::make_shared<FragmentNode>(
      "ModelRoute", "neatkernelrunner", "preproc",
      " async=false ! neatprocessmla name=n0_mla async=false num-buffers=4 "
      "! neatkernelrunner name=n0_boxdecode async=false ! appsink "
      "name=n0_output"));
  return nodes;
}

simaai::neat::Graph make_composed_consumer_graph() {
  simaai::neat::Graph graph("detector");
  graph.add(simaai::neat::nodes::Input("detector_frame"));
  graph.add(std::make_shared<FragmentNode>(
      "ModelRoute", "neatkernelrunner", "preproc",
      " async=false ! neatprocessmla name=n1_mla async=false num-buffers=4 "
      "! neatkernelrunner name=n1_boxdecode async=false"));
  graph.add(simaai::neat::nodes::Output("detections"));
  return graph;
}

simaai::neat::Graph make_live_source_graph(int index, std::uint32_t width = 1920,
                                           std::uint32_t height = 1080, std::uint32_t fps = 30) {
  simaai::neat::CameraInputOptions options;
  options.buffer_name = "fused_queue_cam" + std::to_string(index);
  options.width = width;
  options.height = height;
  options.framerate_num = fps;
  simaai::neat::Graph graph("camera" + std::to_string(index));
  graph.add(simaai::neat::nodes::CameraInput(options));
  return graph;
}

// A resolved USB camera node, so no hardware is needed to compose the graph, decoded in the
// camera's own layout: NV16 for 4:2:2 JPEGs.
simaai::neat::Graph make_usb_live_source_graph(int index, simaai::neat::FormatTag sampling) {
  simaai::neat::UsbCameraInputOptions options;
  options.camera_name = "usb-camera-" + std::to_string(index);
  options.buffer_name = "fused_queue_usb" + std::to_string(index);
  simaai::neat::SimaDecodeOptions decode;
  decode.type = simaai::neat::SimaDecodeType::MJPEG;
  decode.raw_output = true;
  decode.out_format = sampling;
  decode.dec_width = static_cast<int>(options.width);
  decode.dec_height = static_cast<int>(options.height);
  decode.dec_fps = static_cast<int>(options.framerate_num);
  simaai::neat::Graph graph;
  graph.add(simaai::neat::internal::uvc::camera_node(
      options, {"/dev/video" + std::to_string(index), sampling}));
  graph.add(simaai::neat::nodes::SimaDecode(decode));
  return graph;
}

std::size_t count_occurrences(const std::string& value, const std::string& token) {
  std::size_t count = 0;
  std::size_t offset = 0;
  while ((offset = value.find(token, offset)) != std::string::npos) {
    ++count;
    offset += token.size();
  }
  return count;
}

void mark_mini_object_finalized(gpointer data, GstMiniObject*) {
  *static_cast<bool*>(data) = true;
}

// Memory-policy and allocation-provenance assertions belong to Scheduler and
// Runner. This fixture checks only the graph options Core actually authors.

void graph_worker_budget() {
  simaai::neat::GraphOptions options;
  simaai::neat::BuildResult build;
  require(options.kernel_runner_a65_workers == 2, "A65 graph worker default changed");
  for (int workers : {1, 2, 4, 64}) {
    options.kernel_runner_a65_workers = workers;
    simaai::neat::session_build_initialize_kernel_runner_budget(&build, &options);
    require(build.kernel_runner_a65_workers == static_cast<std::size_t>(workers),
            "graph worker setting was not retained for preparation");
  }
  for (int workers : {-1, 0, 65}) {
    options.kernel_runner_a65_workers = workers;
    bool rejected = false;
    try {
      simaai::neat::session_build_initialize_kernel_runner_budget(&build, &options);
    } catch (const std::exception&) {
      rejected = true;
    }
    require(rejected, "invalid graph worker setting was silently clamped");
  }
}

// A native decoder reads byte-stream access units only. Its Input's packetized access units of
// the same codec get exactly one parser; every other Input reaches the decoder unchanged.
void decoder_input_parser() {
  using namespace simaai::neat;
  const auto encoded = [](const std::string& media, const std::string& fields) {
    InputOptions options;
    options.payload_type = PayloadType::Encoded;
    options.caps_override = media + fields + ",width=(int)160,height=(int)96";
    return options;
  };
  const auto h264 = [&](const std::string& fields) { return encoded("video/x-h264", fields); };
  const auto h265 = [&](const std::string& fields) { return encoded("video/x-h265", fields); };
  const std::string avc = ",stream-format=(string)avc,alignment=(string)au,codec_data=(buffer)01";
  const auto decoder = [](SimaDecodeType type, std::string name = {}) {
    SimaDecodeOptions options;
    options.type = type;
    options.decoder_name = std::move(name);
    return nodes::SimaDecode(options);
  };
  const auto render = [](const InputOptions& input, std::vector<std::shared_ptr<Node>> consumers,
                         bool queues = false, const NameTransform& transform = {}) {
    std::vector<std::shared_ptr<Node>> chain{nodes::Input(input)};
    chain.insert(chain.end(), consumers.begin(), consumers.end());
    chain.push_back(nodes::Output());
    GraphOptions options;
    auto build = build_pipeline_full(chain, false, "mysink", queues, transform, &options);
    require_contains(build.pipeline_string, "caps=\"" + input.caps_override + "\"",
                     "the Input caps changed");
    require(build.diag->node_reports.size() == chain.size(), "the graph node count changed");
    return build;
  };
  const auto require_parser = [](const BuildResult& build, std::size_t node,
                                 const std::string& expected, const std::string& what) {
    const auto& elements = build.diag->node_reports.at(node).elements;
    require(elements.size() >= 2 && elements[0] == elements[1] + "_parse",
            what + ": no parser named after the decoder: " + build.pipeline_string);
    const auto& parser = elements[0];
    require_contains(build.pipeline_string,
                     expected + " name=" + parser + " ! neatdecoder name=" + elements[1] + " ",
                     what + ": parser not directly before the decoder");
    require(count_occurrences(build.pipeline_string, "parse name=") == 1,
            what + ": more than one parser: " + build.pipeline_string);
  };
  const auto require_unchanged = [](const BuildResult& build, const std::string& what) {
    require(build.pipeline_string.find("_decoder_parse") == std::string::npos,
            what + ": a parser was added: " + build.pipeline_string);
  };

  // A saved graph keeps only the decoder's kind and fragment, and the graph's name transform.
  for (const auto type : {SimaDecodeType::H264, SimaDecodeType::H265}) {
    const bool is_h264 = type == SimaDecodeType::H264;
    const std::string what = is_h264 ? "saved H.264 graph" : "saved H.265 graph";
    GraphOptions naming;
    naming.element_name_prefix = "cam_";
    naming.element_name_suffix = "_3";
    Graph graph("saved_decoder", naming);
    graph.add(nodes::Input(is_h264 ? h264(avc) : h265(",stream-format=hvc1,alignment=au")));
    graph.add(decoder(type));
    graph.add(nodes::Output());
    const auto require_one_parser = [&](const std::string& pipeline, const std::string& when) {
      require_contains(pipeline,
                       std::string(is_h264 ? "h264parse" : "h265parse") +
                           " name=cam_n1_decoder_3_parse ! neatdecoder name=cam_n1_decoder_3 ",
                       what + " " + when + ": transformed parser and decoder names");
      require(count_occurrences(pipeline, "parse name=") == 1,
              what + " " + when + ": not exactly one parser: " + pipeline);
    };
    const std::string original = graph.describe_backend(false);
    require_one_parser(original, "before saving");
    const auto path = std::filesystem::temp_directory_path() /
                      ("neat_decoder_parser_" + std::to_string(::getpid()) + ".json");
    graph.save(path.string());
    const std::string loaded = Graph::load(path.string()).describe_backend(false);
    std::filesystem::remove(path);
    require_one_parser(loaded, "after loading");
    require(loaded == original, what + ": the loaded graph renders differently: " + loaded);
  }

  auto plain = render(h264(avc), {decoder(SimaDecodeType::H264)});
  require_parser(plain, 1, "h264parse", "avc");
  require(plain.diag->node_reports[1].elements ==
              std::vector<std::string>{"n1_decoder_parse", "n1_decoder"},
          "the parser is not reported with the decoder node");
  const auto transformed =
      render(h264(",stream-format=avc3,alignment=au"), {decoder(SimaDecodeType::AVC)}, true,
             NameTransform{"cam_", "_3"});
  require_parser(transformed, 1, "h264parse", "avc3 with queues and a name transform");
  require(transformed.diag->node_reports[1].elements ==
              std::vector<std::string>{"cam_n1_decoder_3_parse", "cam_n1_decoder_3"},
          "avc3 with queues and a name transform: parser or decoder name not transformed");
  require_contains(
      render(h264(avc), {nodes::Queue(), decoder(SimaDecodeType::H264, "front")}).pipeline_string,
      "h264parse name=front_parse ! neatdecoder name=front ", "explicit Queue and decoder name");
  // The name transform keeps a suffix that is already there, and a decoder may be named like the
  // default parser name: the parser still gets a name of its own, and the graph builds.
  const auto require_distinct = [&](const BuildResult& build, const std::string& decoder_name,
                                    const std::string& what) {
    require_parser(build, 1, "h264parse", what);
    require(build.diag->node_reports[1].elements.at(1) == decoder_name,
            what + ": decoder renamed: " + build.pipeline_string);
    session_build_validate_explicit_launch_names_or_throw(build.pipeline_string, what.c_str());
  };
  require_distinct(
      render(h264(avc), {decoder(SimaDecodeType::H264)}, false, NameTransform{"", "_parse"}),
      "n1_decoder_parse", "name suffix _parse");
  require_distinct(render(h264(avc), {decoder(SimaDecodeType::H264, "n1_decoder_parse")}),
                   "n1_decoder_parse", "decoder named n1_decoder_parse");
  // A decoder name that needs launch escaping or quoting: GStreamer must parse both elements under
  // their exact names, the parser being the decoder's name plus "_parse".
  struct WrittenName {
    const char* written;   // as written in the launch text
    const char* canonical; // as GStreamer names the element
  };
  for (const auto& [written, canonical] : std::array<WrittenName, 5>{{
           {R"(front\ cam)", "front cam"},
           {R"("front cam")", "front cam"},
           {R"(front\\cam)", R"(front\cam)"},
           {R"(front\"cam)", R"(front"cam)"},
           {R"(\"front)", R"("front)"},
       }}) {
    const auto build = render(h264(avc), {decoder(SimaDecodeType::H264, written)});
    const std::string what = std::string("decoder named ") + written;
    const std::string decoder_name = canonical;
    const std::string parser_name = decoder_name + "_parse";
    require(build.diag->node_reports[1].elements.front() == parser_name,
            what + ": parser not reported under its name: " + build.pipeline_string);
    // explicit_name_bindings() points into the analysis: keep it alive while reading them.
    const auto analysis = gst::launch::analyze(build.pipeline_string);
    std::set<std::string> names;
    for (const auto* binding : gst::launch::explicit_name_bindings(analysis)) {
      names.insert(binding->canonical_value);
    }
    require(names.count(decoder_name) == 1 && names.count(parser_name) == 1,
            what + ": launch names split: " + build.pipeline_string);
    GError* error = nullptr;
    GstElement* pipeline = gst_parse_launch(build.pipeline_string.c_str(), &error);
    const std::string message = error ? error->message : "";
    g_clear_error(&error);
    if (!message.empty() && pipeline) {
      gst_object_unref(pipeline);
      pipeline = nullptr;
    }
    require(pipeline != nullptr && message.empty(),
            what + ": pipeline does not parse: " + message + ": " + build.pipeline_string);
    GstElement* parser = gst_bin_get_by_name(GST_BIN(pipeline), parser_name.c_str());
    GstElement* decoder_element = gst_bin_get_by_name(GST_BIN(pipeline), decoder_name.c_str());
    const auto factory = [](GstElement* element) {
      GstElementFactory* f = element ? gst_element_get_factory(element) : nullptr;
      return std::string(f ? gst_plugin_feature_get_name(GST_PLUGIN_FEATURE(f)) : "");
    };
    const bool parsed = factory(parser) == "h264parse" && factory(decoder_element) == "neatdecoder";
    if (parser)
      gst_object_unref(parser);
    if (decoder_element)
      gst_object_unref(decoder_element);
    gst_object_unref(pipeline);
    require(parsed, what + ": parsed element names differ: " + build.pipeline_string);
  }
  // Another element that already has the parser's name is refused like any duplicate name.
  bool refused = false;
  try {
    session_build_validate_explicit_launch_names_or_throw(
        render(h264(avc),
               {decoder(SimaDecodeType::H264, "front"), nodes::Custom("identity name=front_parse")})
            .pipeline_string,
        "parser name taken");
  } catch (const NeatError& error) {
    refused = error.report().error_code == error_codes::kPipelineShape &&
              std::string(error.what()).find("'front_parse'") != std::string::npos;
  }
  require(refused, "a second element named like the parser was not refused by name");
  require_parser(render(h265(",stream-format=hvc1,alignment=au"), {decoder(SimaDecodeType::H265)}),
                 1, "h265parse", "hvc1");
  require_parser(render(h265(",stream-format=hev1,alignment=au"), {decoder(SimaDecodeType::HEVC)}),
                 1, "h265parse", "hev1");
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
  require_parser(render(h264(avc), {nodes::H264Decode(2, "NV12", "", true)}), 1, "h264parse",
                 "deprecated H264Decode");
#pragma GCC diagnostic pop
  // Without dec-type, parser selection treats a decoder fragment as H.264.
  require_parser(
      render(h264(avc), {std::make_shared<FragmentNode>("H264Decode", "neatdecoder", "decoder")}),
      1, "h264parse", "decoder fragment without dec-type");
  require_unchanged(
      render(h265(",stream-format=hvc1,alignment=au"),
             {std::make_shared<FragmentNode>("H264Decode", "neatdecoder", "decoder")}),
      "H.265 into a decoder fragment without dec-type");

  require_unchanged(
      render(h264(",stream-format=byte-stream,alignment=au"), {decoder(SimaDecodeType::H264)}),
      "byte-stream");
  require_unchanged(
      render(h264(",stream-format=avc,alignment=nal"), {decoder(SimaDecodeType::H264)}),
      "NAL alignment");
  require_unchanged(render(h264(",stream-format=avc"), {decoder(SimaDecodeType::H264)}),
                    "missing alignment");
  require_unchanged(render(h264(",alignment=au"), {decoder(SimaDecodeType::H264)}),
                    "missing stream-format");
  require_unchanged(
      render(h264(",stream-format=avc,alignment=au,level={3,4}"), {decoder(SimaDecodeType::H264)}),
      "unfixed caps");
  require_unchanged(render(h264(avc), {decoder(SimaDecodeType::H265)}), "H.264 into H.265 decoder");
  require_unchanged(
      render(h265(",stream-format=hvc1,alignment=au"), {decoder(SimaDecodeType::H264)}),
      "H.265 into H.264 decoder");
  require_unchanged(render(encoded("image/jpeg", ""), {decoder(SimaDecodeType::MJPEG)}), "JPEG");
  require_unchanged(
      render(h264(avc), {std::make_shared<FragmentNode>("Custom", "neatdecoder", "decoder")}),
      "custom fragment");
  require_unchanged(render(h264(avc), {}), "non-decoder consumer");
  const auto parsed = render(h264(avc), {nodes::H264Parse(1), decoder(SimaDecodeType::H264)});
  require_unchanged(parsed, "existing parser");
  require(count_occurrences(parsed.pipeline_string, "h264parse name=") == 1,
          "an existing parser was duplicated");
}

} // namespace

RUN_TEST(
    "unit_fused_realtime_fast_path_options_test", ([] {
      graph_worker_budget();
      ScopedUnsetEnv cvu_kill_switch("SIMA_PROCESSCVU_ASYNC");
      ScopedUnsetEnv mla_kill_switch("SIMA_PROCESSMLA_SAFE_ASYNC");
      ScopedUnsetEnv legacy_queue_enable("SIMA_ENABLE_ASYNC_QUEUE2");
      ScopedUnsetEnv legacy_queue_depth("SIMA_ASYNC_QUEUE2_DEPTH");
      ScopedUnsetEnv global_inflight_override("SIMA_GRAPH_REALTIME_CREDIT_MAX_INFLIGHT_GLOBAL");
      ScopedUnsetEnv rtsp_backpressure_override("SIMA_RTSP_ALLOW_BACKPRESSURE");

      simaai::neat::gst_init_once();
      decoder_input_parser();

      for (const std::string& cvu_segment :
           {std::string("neatprocesscvu name=standalone async=true"),
            std::string("neatprocesscvu name=standalone async=true num-buffers=1"),
            std::string("neatprocesscvu name=standalone async=true num-buffers=4"),
            std::string("neatprocesscvu name=standalone async=true num-buffers=5"),
            std::string("neatprocesscvu name=standalone async=true num-buffers=7")}) {
        simaai::neat::session_build_enforce_mla_num_buffers(
            "appsrc ! " + cvu_segment + " ! appsink", "standalone CVU pool");
      }
      simaai::neat::session_build_enforce_mla_num_buffers(
          "appsrc ! neatprocesscvu num-buffers=4 ! neatprocessmla num-buffers=4 ! appsink",
          "valid MLA route pool");
      for (const std::string& invalid_route :
           {std::string("neatprocesscvu ! neatprocessmla num-buffers=4"),
            std::string("neatprocesscvu num-buffers=5 ! neatprocessmla num-buffers=4"),
            std::string("neatprocesscvu num-buffers=5 ! ( neatprocessmla num-buffers=4 )"),
            std::string("neatprocesscvu num-buffers=4 ! neatprocessmla"),
            std::string("neatprocesscvu num-buffers=4 ! neatprocessmla num-buffers=5")}) {
        bool rejected = false;
        try {
          simaai::neat::session_build_enforce_mla_num_buffers(invalid_route, "invalid MLA pool");
        } catch (const simaai::neat::NeatError& error) {
          require_contains(error.what(), "num-buffers must be 4",
                           "MLA route must retain its buffer-count diagnostic");
          rejected = true;
        }
        require(rejected, "MLA routes must reject absent or mismatched MLA/CVU buffer counts");
        simaai::neat::session_build_enforce_mla_num_buffers(
            invalid_route, "sync route retains existing bypass", true);
      }

      // Fused sources keep producers in per-stream branch node lists. Ensure
      // an RTSP producer there still applies the live-source appsink policy to
      // the shared terminal consumer.
      simaai::neat::InputStreamOptions fused_rtsp_stream_options;
      std::vector<std::vector<std::shared_ptr<simaai::neat::Node>>> fused_rtsp_branches = {
          {simaai::neat::nodes::RTSPInput("rtsp://example.test/live")}};
      simaai::neat::session_build_maybe_enable_rtsp_appsink_drop(
          fused_rtsp_stream_options, make_consumer_nodes(), fused_rtsp_branches);
      require(fused_rtsp_stream_options.appsink_drop,
              "an RTSP node in a fused source branch must make the terminal appsink drop");
      require(fused_rtsp_stream_options.appsink_max_buffers == 4,
              "fused RTSP appsink dropping must preserve a configured queue depth");

      simaai::neat::InputStreamOptions non_rtsp_stream_options;
      std::vector<std::vector<std::shared_ptr<simaai::neat::Node>>> non_rtsp_branches = {
          {simaai::neat::nodes::CameraInput(simaai::neat::CameraInputOptions{})}};
      simaai::neat::session_build_maybe_enable_rtsp_appsink_drop(
          non_rtsp_stream_options, make_consumer_nodes(), non_rtsp_branches);
      require(!non_rtsp_stream_options.appsink_drop,
              "fused non-RTSP branches must preserve the configured appsink policy");

      // Model a shared probe buffer with one external observer reference and
      // one streaming reference in the probe data slot. COW replacement must
      // consume only the slot reference: the observer keeps the original alive
      // and no displaced streaming reference leaks.
      GstBuffer* original_probe_buffer = gst_buffer_new_allocate(nullptr, 16, nullptr);
      require(original_probe_buffer != nullptr, "failed to allocate terminal probe buffer");
      bool original_finalized = false;
      gst_mini_object_weak_ref(GST_MINI_OBJECT_CAST(original_probe_buffer),
                               mark_mini_object_finalized, &original_finalized);
      GstPadProbeInfo terminal_probe_info{};
      terminal_probe_info.type = GST_PAD_PROBE_TYPE_BUFFER;
      terminal_probe_info.data = gst_buffer_ref(original_probe_buffer);
      require(!gst_buffer_is_writable(original_probe_buffer),
              "external and probe-slot references must force copy-on-write");

      GstBuffer* writable_probe_buffer =
          simaai::neat::session_test::make_fused_terminal_probe_buffer_writable_for_test(
              &terminal_probe_info);
      require(writable_probe_buffer != nullptr &&
                  writable_probe_buffer == GST_PAD_PROBE_INFO_BUFFER(&terminal_probe_info),
              "terminal probe helper must install its writable result in the probe data slot");
      require(writable_probe_buffer != original_probe_buffer &&
                  gst_buffer_is_writable(writable_probe_buffer),
              "a shared terminal buffer must be replaced by a distinct writable buffer");
      require(!original_finalized && GST_MINI_OBJECT_REFCOUNT_VALUE(original_probe_buffer) == 1,
              "terminal COW must retain the external original without leaking the displaced "
              "probe-slot reference");
      gst_buffer_unref(original_probe_buffer);
      require(original_finalized,
              "the original terminal buffer must finalize after its observer releases it");
      gst_buffer_unref(writable_probe_buffer);

      simaai::neat::GraphOptions options;
      options.processcvu.async = true;
      options.processmla.async = true;
      options.processmla.output_pool_buffers = 7;
      options.processmla.defer_output_invalidate = true;
      options.async_queue_depth = 4;

      const std::string pipeline =
          simaai::neat::session_test::render_fused_realtime_consumer_pipeline_for_test(
              make_consumer_nodes(), options);
      const auto raw_credit_boundary =
          simaai::neat::session_test::fused_raw_input_credit_boundary_for_test(
              make_consumer_nodes(), options);
      require(raw_credit_boundary.has_value() && *raw_credit_boundary == "n0_preproc",
              "fused raw admission must attach to the first ProcessCVU src boundary");
      GError* raw_credit_parse_error = nullptr;
      GstElement* raw_credit_probe_pipeline = gst_parse_launch(
          "identity name=n0_preproc ! fakesink name=raw_credit_sink", &raw_credit_parse_error);
      const std::string raw_credit_parse_message =
          raw_credit_parse_error && raw_credit_parse_error->message
              ? raw_credit_parse_error->message
              : "";
      if (raw_credit_parse_error) {
        g_error_free(raw_credit_parse_error);
      }
      require(raw_credit_probe_pipeline != nullptr,
              "failed to parse raw-input credit probe fixture: " + raw_credit_parse_message);
      require(simaai::neat::session_test::attach_fused_raw_input_credit_probe_for_test(
                  raw_credit_probe_pipeline, make_consumer_nodes(), options,
                  /*mux_namespace=*/17U) == 1U,
              "one fused ProcessCVU boundary must receive exactly one raw-credit probe");
      std::vector<std::shared_ptr<simaai::neat::Node>> identity_only_nodes{
          std::make_shared<FragmentNode>("IdentityRoute", "identity", "identity_only")};
      require(!simaai::neat::session_test::fused_raw_input_credit_boundary_for_test(
                   identity_only_nodes, options)
                      .has_value() &&
                  simaai::neat::session_test::attach_fused_raw_input_credit_probe_for_test(
                      raw_credit_probe_pipeline, identity_only_nodes, options,
                      /*mux_namespace=*/17U) == 0U,
              "identity-preserving fused chains must not gain a raw-credit boundary");
      simaai::neat::GraphOptions synchronous_raw_credit_options = options;
      synchronous_raw_credit_options.processcvu.async = false;
      require(simaai::neat::session_test::fused_raw_input_credit_boundary_for_test(
                  make_consumer_nodes(), synchronous_raw_credit_options)
                      .has_value() &&
                  simaai::neat::session_test::attach_fused_raw_input_credit_probe_for_test(
                      raw_credit_probe_pipeline, make_consumer_nodes(),
                      synchronous_raw_credit_options,
                      /*mux_namespace=*/17U) == 1U,
              "the synchronous runner also releases input loans before src publication");
      std::vector<std::shared_ptr<simaai::neat::Node>> synchronous_runner_nodes{
          std::make_shared<FragmentNode>("SynchronousKernelRoute", "neatkernelrunner",
                                         "single_buffer_preproc",
                                         " async=false ! appsink name=single_buffer_output")};
      require(simaai::neat::session_test::fused_raw_input_credit_boundary_for_test(
                  synchronous_runner_nodes, synchronous_raw_credit_options)
                  .has_value(),
              "runner credit release must not depend on a nonexistent num-buffers property");
      gst_object_unref(raw_credit_probe_pipeline);
      require_contains(pipeline, "neatlatestbystreammux",
                       "test must exercise the fused realtime renderer");
      require_contains(pipeline, "stream-inflight-limits=\"4\"",
                       "unset per-stream admission must resolve to the public default");
      require_contains(pipeline, "max-inflight-total=4",
                       "single-stream fused admission must preserve the default total guard");
      require_contains(pipeline, "neatkernelrunner name=n0_preproc async=true",
                       "fused ProcessCVU must receive the public async option");
      require(pipeline.find("neatkernelrunner name=n0_preproc async=true num-buffers") ==
                  std::string::npos,
              "runner capacity must be prepared, not serialized as a legacy plugin property");
      require_contains(pipeline, "neatprocessmla name=n0_mla async=true num-buffers=7",
                       "fused pipeline must retain ProcessMLA");
      require(count_occurrences(pipeline, "async=true") == 3U,
              "both kernel stages and ProcessMLA must receive the public async option");
      require_contains(pipeline, "num-buffers=7",
                       "fused ProcessMLA must receive the public output-pool option");
      // Legacy fragment-helper compatibility is tested as text only. Actual
      // pipeline fixtures use the current BoxDecode backend, neatkernelrunner.
      const std::string objectdecode_fragment =
          simaai::neat::session_build_propagate_terminal_consumer_lane_window(
              simaai::neat::session_build_apply_fast_path_options_to_fragment(
                  "neatprocessmla name=mla_1 "
                  "num-buffers=4 ! queue ! neatobjectdecode name=boxdecode_1 "
                  "num-buffers=2",
                  &options));
      require_contains(objectdecode_fragment, "neatobjectdecode name=boxdecode_1 num-buffers=7",
                       "a declared terminal lane window must use the resolved MLA route depth");
      require_contains(pipeline, "neatkernelrunner name=n0_boxdecode async=true",
                       "rendered BoxDecode must use the current async kernel backend");
      require(count_occurrences(pipeline, "num-buffers=") == 1U,
              "only MLA declares a pool property; Runner capacity is prepared separately");
      require(pipeline.find("defer-output-invalidate=") == std::string::npos &&
                  pipeline.find("output-read-handoff=") == std::string::npos,
              "Core must not emit retired memory tuning properties");
      require(pipeline.find("neatobjectdecode") == std::string::npos,
              "current model routes must not depend on the retired ObjectDecode plugin");

      const std::string scoped_visibility_fragment =
          simaai::neat::session_build_propagate_terminal_consumer_lane_window(
              simaai::neat::session_build_apply_fast_path_options_to_fragment(
                  "neatprocessmla name=device_mla ! queue ! neatkernelrunner "
                  "name=device_consumer ! neatprocessmla name=terminal_mla "
                  "! queue ! queue2 ! "
                  "neatobjectdecode name=cpu_consumer num-buffers=2",
                  &options));
      require_contains(scoped_visibility_fragment,
                       "neatprocessmla name=device_mla async=true num-buffers=7 "
                       "! queue ! neatkernelrunner",
                       "MLA-to-device routes must remain device-produced");
      require_contains(scoped_visibility_fragment,
                       "neatprocessmla name=terminal_mla async=true num-buffers=7",
                       "terminal MLA also leaves CPU access to Scheduler");
      require_contains(scoped_visibility_fragment,
                       "neatobjectdecode name=cpu_consumer num-buffers=7",
                       "the terminal consumer must share the producer lane window");

      const std::string generic_lane_window =
          simaai::neat::session_build_propagate_terminal_consumer_lane_window(
              "neatprocessmla name=p num-buffers=4 ! identity ! "
              "genericterminal name=c num-buffers=2");
      require_contains(generic_lane_window, "genericterminal name=c num-buffers=4",
                       "lane propagation must depend on rendered contracts, not plugin names");
      const std::string undeclared_lane_window =
          simaai::neat::session_build_propagate_terminal_consumer_lane_window(
              "neatprocessmla name=p num-buffers=4 ! queue ! "
              "unboundedterminal name=c");
      require(undeclared_lane_window.find("unboundedterminal name=c num-buffers=") ==
                  std::string::npos,
              "lane propagation must not invent a property for an undeclared consumer");

      const auto lane_window = simaai::neat::session_build_propagate_terminal_consumer_lane_window(
          "neatprocessmla name=p num-buffers = \"4\" ! application/x-test,field=opaque ! "
          "identity note=\"num-buffers=99 !queue\" ! genericterminal num-buffers = \"2\"");
      require(lane_window ==
                  "neatprocessmla name=p num-buffers = \"4\" ! application/x-test,field=opaque ! "
                  "identity note=\"num-buffers=99 !queue\" ! genericterminal num-buffers = \"4\"",
              "terminal lane policy uses the same opaque token/value-span authority");
      for (const std::string topology :
           {"neatprocessmla num-buffers=7 : genericterminal num-buffers=2",
            "( neatprocessmla num-buffers=7 ! genericterminal num-buffers=2 )",
            "neatprocessmla num-buffers=7 ; genericterminal num-buffers=2"}) {
        require(simaai::neat::session_build_propagate_terminal_consumer_lane_window(topology) ==
                    topology,
                "nontrivial topology cannot grant a lexical lane-adjacency proof");
      }
      const std::string undeclared =
          "neatprocessmla num-buffers=4 ! genericterminal note=\"num-buffers=2\"";
      require(simaai::neat::session_build_propagate_terminal_consumer_lane_window(undeclared) ==
                  undeclared,
              "a property-like substring is not a declared terminal lane-window contract");

      // Regression: ordinary Graph building renders each Node independently.
      // The Model's terminal MLA and the public SimaBoxDecode therefore become
      // adjacent only after build_pipeline_full inserts its inter-node queue.
      const std::vector<std::shared_ptr<simaai::neat::Node>> split_cpu_nodes{
          std::make_shared<FragmentNode>("Model", "identity", "model_fragment",
                                         " ! neatprocessmla name=split_terminal_mla "
                                         ""),
          std::make_shared<FragmentNode>("SimaBoxDecode", "neatobjectdecode", "split_boxdecode",
                                         " num-buffers=2")};
      const auto split_cpu_pipeline = simaai::neat::build_pipeline_full(
          split_cpu_nodes, false, "mysink", true, simaai::neat::NameTransform{}, &options);
      const auto check_mla_segment = [](const std::string& pipeline, const char* name) {
        const auto start = pipeline.find(std::string("neatprocessmla name=") + name);
        require(start != std::string::npos, "authored MLA producer missing");
        const auto end = pipeline.find('!', start);
        require(end != std::string::npos, "MLA successor missing");
        const auto segment = pipeline.substr(start, end - start);
        require_contains(segment, "async=true", "MLA async contract lost");
        require_contains(segment, "num-buffers=7", "MLA lane contract lost");
        require(segment.find("defer-output-invalidate") == std::string::npos &&
                    segment.find("output-read-handoff") == std::string::npos,
                "Core must not author a producer coherency selector");
        require_contains(pipeline.substr(end), "! queue ", "inter-node queue missing");
      };
      check_mla_segment(split_cpu_pipeline.pipeline_string, "split_terminal_mla");
      require_contains(split_cpu_pipeline.pipeline_string,
                       "neatobjectdecode name=n1_split_boxdecode num-buffers=7",
                       "separate BoxDecode Node must share the exact route depth");

      const std::vector<std::shared_ptr<simaai::neat::Node>> split_device_nodes{
          std::make_shared<FragmentNode>("Model", "identity", "device_model_fragment",
                                         " ! neatprocessmla name=split_device_mla "
                                         ""),
          std::make_shared<FragmentNode>("DevicePost", "neatkernelrunner", "split_device_post")};
      const auto split_device_pipeline = simaai::neat::build_pipeline_full(
          split_device_nodes, false, "mysink", true, simaai::neat::NameTransform{}, &options);
      check_mla_segment(split_device_pipeline.pipeline_string, "split_device_mla");

      simaai::neat::GraphOptions queue_independent_options = options;
      queue_independent_options.processmla.output_pool_buffers = 0;
      const std::string queue_independent_pipeline =
          simaai::neat::session_test::render_fused_realtime_consumer_pipeline_for_test(
              make_consumer_nodes(), queue_independent_options);
      require_contains(
          queue_independent_pipeline, "neatprocessmla name=n0_mla async=true num-buffers=4",
          "an unspecified ProcessMLA pool override must preserve the model-authored depth");
      require(queue_independent_pipeline.find("neatprocessmla name=n0_mla async=true "
                                              "num-buffers=1") == std::string::npos,
              "a low-latency runtime queue must not rewrite the ProcessMLA lane depth");
      const std::string queue_independent_linear_fragment =
          simaai::neat::session_build_apply_fast_path_options_to_fragment(
              "neatprocessmla name=linear_mla num-buffers=4", &queue_independent_options);
      require_contains(queue_independent_linear_fragment,
                       "neatprocessmla name=linear_mla num-buffers=4 async=true",
                       "linear ProcessMLA must retain its authored pool depth");
      const std::string queue_independent_objectdecode_fragment =
          simaai::neat::session_build_apply_fast_path_options_to_fragment(
              "neatobjectdecode name=linear_boxdecode", &queue_independent_options);
      require(queue_independent_objectdecode_fragment == "neatobjectdecode name=linear_boxdecode",
              "an unspecified pool override must not invent an ObjectDecode depth");
      const std::string queue_independent_boxdecode_fragment =
          simaai::neat::session_build_apply_fast_path_options_to_fragment(
              "neatobjectdecode name=linear_boxdecode", &queue_independent_options);
      require(queue_independent_boxdecode_fragment == "neatobjectdecode name=linear_boxdecode",
              "an unspecified pool override must not invent a BoxDecode depth");

      const std::string queue_properties = "max-size-buffers=4 max-size-bytes=0 max-size-time=0";
      require(count_occurrences(pipeline, queue_properties) == 3U,
              "fused async depth must insert exactly mux-to-CVU, CVU-to-MLA, and "
              "MLA-to-decode queues");
      require_contains(pipeline,
                       "stream-inflight-limits=\"4\" max-inflight-total=4 ! queue "
                       "name=queue_neat_fused_stage_0 " +
                           queue_properties + " ! neatkernelrunner",
                       "first fused queue must decouple the mux from ProcessCVU");
      require_contains(pipeline,
                       "async=true ! queue name=queue_neat_fused_stage_1 " + queue_properties +
                           " ! neatprocessmla",
                       "second fused queue must decouple ProcessCVU from ProcessMLA");
      require_contains(pipeline,
                       "! queue name=queue_neat_fused_stage_2 " + queue_properties +
                           " ! neatkernelrunner",
                       "third fused queue must preserve Runner-owned memory synchronization");
      require_contains(pipeline,
                       "neatkernelrunner name=n0_boxdecode async=true ! appsink name=n0_output",
                       "terminal Output must stay directly connected to decode");

      {
        auto colliding_consumer = make_consumer_nodes();
        colliding_consumer.insert(
            colliding_consumer.begin(),
            simaai::neat::nodes::Custom("identity name=queue_neat_fused_stage_0"));
        const std::string colliding_pipeline =
            simaai::neat::session_test::render_fused_realtime_consumer_pipeline_for_test(
                colliding_consumer, options);
        bool threw = false;
        try {
          simaai::neat::session_build_validate_explicit_launch_names_or_throw(
              colliding_pipeline, "fused-name-integration-test");
        } catch (const simaai::neat::NeatError& error) {
          threw = true;
          require(error.report().error_code == simaai::neat::error_codes::kPipelineShape,
                  "fused final-string collision should preserve the shape error code");
        }
        require(threw, "fused framework/Custom name collisions must fail at final materialization");
      }
      require(pipeline.find("leaky=") == std::string::npos,
              "fused consumer-stage queues must be non-leaky so terminal loan release "
              "cannot be skipped");
      setenv("SIMA_GRAPH_REALTIME_CREDIT_MAX_INFLIGHT_GLOBAL", "3", 1);
      const std::string env_limited_pipeline =
          simaai::neat::session_test::render_fused_realtime_consumer_pipeline_for_test(
              make_consumer_nodes(), options);
      require_contains(env_limited_pipeline, "max-inflight-total=3",
                       "fused default admission must honor the realtime global env override");

      simaai::neat::GraphLinkOptions explicit_total_link;
      explicit_total_link.max_inflight_total = 2;
      const std::string explicit_total_pipeline =
          simaai::neat::session_test::render_fused_realtime_consumer_pipeline_for_test(
              make_consumer_nodes(), options, {explicit_total_link});
      require_contains(explicit_total_pipeline, "max-inflight-total=2",
                       "an explicit fused total cap must take precedence over the env override");
      unsetenv("SIMA_GRAPH_REALTIME_CREDIT_MAX_INFLIGHT_GLOBAL");

      const auto require_replacing_drop_rejected = [&](const std::string& fragment,
                                                       const char* reason) {
        std::vector<std::shared_ptr<simaai::neat::Node>> dropping_nodes;
        dropping_nodes.push_back(std::make_shared<FragmentNode>(
            "DroppingModelRoute", "neatkernelrunner", "drop_preproc", fragment));
        bool rejected = false;
        try {
          (void)simaai::neat::session_test::render_fused_realtime_consumer_pipeline_for_test(
              dropping_nodes, options);
        } catch (const std::invalid_argument&) {
          rejected = true;
        }
        require(rejected, reason);
      };
      require_replacing_drop_rejected(
          " ! queue name=explicit_leaky max-size-buffers=1 leaky=2 ! appsink "
          "name=drop_output",
          "buffer-replacing fused consumers must reject numeric leaky queues before terminal");
      require_replacing_drop_rejected(
          " ! queue name=spaced_leaky max-size-buffers=1 leaky = downstream ! appsink "
          "name=spaced_drop_output",
          "buffer-replacing fused consumers must reject spaced enum leaky assignments");
      require_replacing_drop_rejected(
          " ! queue name=reassigned_leaky leaky=0 leaky=2 ! appsink "
          "name=reassigned_drop_output",
          "buffer-replacing fused consumers must honor the last repeated property assignment");
      require_replacing_drop_rejected(
          " ! valve name=spaced_valve drop = true ! appsink name=valve_output",
          "buffer-replacing fused consumers must reject spaced valve-drop assignments");
      require_replacing_drop_rejected(
          " ! videorate name=explicit_rate ! appsink name=rate_output",
          "buffer-replacing fused consumers must reject pre-terminal videorate drops");
      std::vector<std::shared_ptr<simaai::neat::Node>> zero_drop_nodes;
      zero_drop_nodes.push_back(std::make_shared<FragmentNode>(
          "NonDroppingModelRoute", "neatkernelrunner", "zero_drop_preproc",
          " ! identity drop-probability = 0.0 ! queue leaky = 0 ! appsink "
          "name=zero_drop_output"));
      const std::string zero_drop_pipeline =
          simaai::neat::session_test::render_fused_realtime_consumer_pipeline_for_test(
              zero_drop_nodes, options);
      require_contains(zero_drop_pipeline, "drop-probability = 0.0",
                       "explicit non-dropping values must remain valid in replacing chains");
      std::vector<std::shared_ptr<simaai::neat::Node>> identity_drop_nodes;
      identity_drop_nodes.push_back(std::make_shared<FragmentNode>(
          "IdentityDropRoute", "identity", "identity_drop",
          " drop-probability=1.0 ! appsink name=identity_drop_output"));
      const std::string identity_drop_pipeline =
          simaai::neat::session_test::render_fused_realtime_consumer_pipeline_for_test(
              identity_drop_nodes, options);
      require_contains(identity_drop_pipeline, "drop-probability=1.0",
                       "identity-preserving fused chains may retain guard-backed drop handling");

      simaai::neat::GraphOptions no_consumer_queues = options;
      no_consumer_queues.async_queue_depth = 0;
      const std::string no_queue_pipeline =
          simaai::neat::session_test::render_fused_realtime_consumer_pipeline_for_test(
              make_consumer_nodes(), no_consumer_queues);
      require(no_queue_pipeline.find("queue name=queue_neat_fused_stage_") == std::string::npos,
              "async_queue_depth=0 must preserve the fused single-chain behavior");

      const auto reordered_timing =
          simaai::neat::session_test::find_fused_decoder_timing_match_for_test({100U, 200U, 300U},
                                                                               300U);
      require(reordered_timing.has_value() && *reordered_timing == 2U,
              "decoder timing restoration must match a reordered output by PTS, not FIFO age");
      const auto dropped_au_timing =
          simaai::neat::session_test::find_fused_decoder_timing_match_for_test({100U, 200U, 300U},
                                                                               200U);
      require(dropped_au_timing.has_value() && *dropped_au_timing == 1U,
              "a dropped encoded AU must not shift timing onto the next decoder output");
      require(!simaai::neat::session_test::find_fused_decoder_timing_match_for_test(
                   {100U, 200U, 300U}, 400U)
                   .has_value(),
              "an uncorrelated decoder output must retain its own timestamps instead of guessing");

      GstElement* timing_probe_pipeline = gst_pipeline_new("fused_timing_probe_pipeline");
      GstElement* source_h264_caps = gst_element_factory_make("capsfilter", "n0_h264_caps_b0");
      GstElement* video_sender_h264_caps =
          gst_element_factory_make("capsfilter", "n1_h264_caps_b0");
      GstElement* timing_probe_decoder = gst_element_factory_make("neatdecoder", "decoder_b0");
      require(timing_probe_pipeline && source_h264_caps && video_sender_h264_caps &&
                  timing_probe_decoder,
              "failed to create fused decoder timing-probe fixture");
      gst_bin_add_many(GST_BIN(timing_probe_pipeline), source_h264_caps, video_sender_h264_caps,
                       timing_probe_decoder, nullptr);
      simaai::neat::runtime::FusedRealtimeIngress timing_probe_ingress;
      timing_probe_ingress.branches.emplace_back();
      require(simaai::neat::session_test::attach_fused_decoder_timing_probes_for_test(
                  timing_probe_pipeline, timing_probe_ingress) == 2U,
              "decoder timing must attach once at decoder input and once at decoder output; "
              "source and VideoSender H.264 capsfilters must not duplicate AU timing");
      gst_object_unref(timing_probe_pipeline);

      using simaai::neat::graph::NodeId;
      using simaai::neat::graph::PortId;
      require(simaai::neat::runtime::session_test::fused_realtime_source_segment_eligible_for_test(
                  false),
              "an unfused private live source must remain eligible for fused lowering");
      require(!simaai::neat::runtime::session_test::fused_realtime_source_segment_eligible_for_test(
                  true),
              "recursive fused fan-in must stay on the explicit transport path until nested "
              "source branches can be preserved");
      require(simaai::neat::runtime::session_test::fused_realtime_destinations_share_port_for_test(
                  {{NodeId{10U}, PortId{20U}}, {NodeId{10U}, PortId{20U}}}),
              "same-port realtime fan-in must remain eligible for fused lowering");
      require(!simaai::neat::runtime::session_test::fused_realtime_destinations_share_port_for_test(
                  {{NodeId{10U}, PortId{20U}}, {NodeId{10U}, PortId{21U}}}),
              "distinct consumer ports must remain on the non-fused runtime path");
      require(!simaai::neat::runtime::session_test::fused_realtime_destinations_share_port_for_test(
                  {{NodeId{10U}, PortId{20U}}, {NodeId{11U}, PortId{20U}}}),
              "distinct consumer nodes must not be collapsed merely because port ids match");
      const auto distinct_fallback_ids =
          simaai::neat::runtime::session_test::resolve_unique_fused_stream_ids_for_test({"", ""});
      require(distinct_fallback_ids.has_value() &&
                  *distinct_fallback_ids == std::vector<std::string>{"stream0", "stream1"},
              "empty fused stream ids must resolve to stable ordinal fallbacks");
      require(!simaai::neat::runtime::session_test::resolve_unique_fused_stream_ids_for_test(
                   {"stream1", ""})
                   .has_value(),
              "an explicit stream id must not collide with another branch's ordinal fallback");
      require(!simaai::neat::runtime::session_test::resolve_unique_fused_stream_ids_for_test(
                   {"same", "same"})
                   .has_value(),
              "duplicate explicit fused stream ids must be rejected before plan mutation");

      simaai::neat::GraphOptions outer_options;
      outer_options.async_queue_depth = 3;

      // Customers do not need a fusion build mode, a realtime-specific
      // connect method, or a feature switch for the common live fan-in case.
      // Two ordinary live-source connect() calls are promoted to the default
      // latest-by-stream policy and ordinary build() compilation fuses them.
      simaai::neat::Graph default_live_app("default_live_fan_in", outer_options);
      auto default_live_detector = make_composed_consumer_graph();
      default_live_app.connect(make_live_source_graph(400), default_live_detector);
      default_live_app.connect(make_live_source_graph(401), default_live_detector);
      const auto default_live_plan =
          simaai::neat::runtime::compile_public_graph(default_live_app, simaai::neat::RunOptions{});
      const auto default_live_fused = std::find_if(
          default_live_plan.pipeline_segments.begin(), default_live_plan.pipeline_segments.end(),
          [](const auto& segment) { return segment.fused_realtime_ingress.has_value(); });
      require(default_live_fused != default_live_plan.pipeline_segments.end() &&
                  default_live_fused->fused_realtime_ingress->branches.size() == 2U,
              "ordinary connect()/build() live fan-in must select fused lowering automatically");
      for (const auto sampling : {simaai::neat::FormatTag::NV12, simaai::neat::FormatTag::NV16}) {
        simaai::neat::Graph usb_live_app("usb_live_fan_in", outer_options);
        auto usb_live_detector = make_composed_consumer_graph();
        usb_live_app.connect(make_usb_live_source_graph(402, sampling), usb_live_detector);
        usb_live_app.connect(make_usb_live_source_graph(403, sampling), usb_live_detector);
        const auto usb_live_plan =
            simaai::neat::runtime::compile_public_graph(usb_live_app, simaai::neat::RunOptions{});
        require(std::any_of(usb_live_plan.pipeline_segments.begin(),
                            usb_live_plan.pipeline_segments.end(),
                            [&](const auto& segment) {
                              return segment.fused_realtime_ingress.has_value() &&
                                     segment.fused_realtime_ingress->branches.size() == 2U &&
                                     std::all_of(segment.fused_realtime_ingress->branches.begin(),
                                                 segment.fused_realtime_ingress->branches.end(),
                                                 [&](const auto& branch) {
                                                   return branch.nodes.size() == 2U;
                                                 });
                            }),
                std::string("two USB cameras into one consumer must fuse like two CameraInputs (") +
                    (sampling == simaai::neat::FormatTag::NV16 ? "4:2:2" : "4:2:0") + ")");
      }
      for (const auto& branch : default_live_fused->fused_realtime_ingress->branches) {
        require(branch.link_options.policy ==
                        simaai::neat::GraphLinkPolicy::RealtimeLatestByStream &&
                    branch.link_options.max_inflight_per_stream == -1 &&
                    branch.link_options.max_inflight_total == -1,
                "automatic live fan-in must use safe framework admission defaults without "
                "customer setup");
      }

      simaai::neat::Graph composed_app("composed_fused_queue_app", outer_options);
      auto composed_detector = make_composed_consumer_graph();
      for (int stream = 0; stream < 2; ++stream) {
        auto source = make_live_source_graph(stream);
        simaai::neat::GraphLinkOptions link;
        link.policy = simaai::neat::GraphLinkPolicy::RealtimeLatestByStream;
        link.queue_depth = 1;
        link.stream_id = "fused_queue_stream" + std::to_string(stream);
        link.max_inflight_per_stream = stream == 0 ? 1 : 8;
        link.max_inflight_total = stream == 0 ? 2 : 8;
        composed_app.connect(source, composed_detector, link);
      }
      simaai::neat::RunOptions composed_run_options;
      composed_run_options.queue_depth = 1;
      const auto composed_plan =
          simaai::neat::runtime::compile_public_graph(composed_app, composed_run_options);
      const simaai::neat::runtime::PipelineSegmentPlan* fused_segment = nullptr;
      for (const auto& segment : composed_plan.pipeline_segments) {
        if (segment.fused_realtime_ingress.has_value()) {
          fused_segment = &segment;
          break;
        }
      }
      require(fused_segment != nullptr,
              "actual composed live graph must lower to fused realtime ingress");
      require(fused_segment->route_options.async_queue_depth == 3,
              "fused segment must preserve outer GraphOptions::async_queue_depth");
      require(fused_segment->route_options.processmla.output_pool_buffers == 0,
              "RunOptions queue_depth=1 must not become a ProcessMLA pool override");
      require(fused_segment->fused_realtime_ingress->branches.size() == 2U,
              "fused segment must preserve both source links");
      const auto& first_fused_edge = composed_plan.edges.at(
          fused_segment->fused_realtime_ingress->branches.front().edge_index);
      std::vector<simaai::neat::GraphLinkOptions> fused_link_options;
      std::string rendered_per_stream_limits;
      bool found_stream0 = false;
      bool found_stream1 = false;
      for (const auto& branch : fused_segment->fused_realtime_ingress->branches) {
        const auto& fused_edge = composed_plan.edges.at(branch.edge_index);
        require(fused_edge.to == first_fused_edge.to &&
                    fused_edge.to_port == first_fused_edge.to_port,
                "positive fused topology must be a true same-destination-port fan-in");
        if (branch.stream_id == "fused_queue_stream0") {
          require(branch.link_options.max_inflight_per_stream == 1 &&
                      branch.link_options.max_inflight_total == 2,
                  "stream 0 must retain its stricter per-stream and total admission caps");
          found_stream0 = true;
        } else if (branch.stream_id == "fused_queue_stream1") {
          require(branch.link_options.max_inflight_per_stream == 8 &&
                      branch.link_options.max_inflight_total == 8,
                  "stream 1 must retain its independent per-stream and total admission caps");
          found_stream1 = true;
        } else {
          require(false, "fused ingress must retain each public stream id");
        }
        require(branch.link_options.policy == simaai::neat::GraphLinkPolicy::RealtimeLatestByStream,
                "fused ingress must preserve the latest-by-stream policy");
        if (!rendered_per_stream_limits.empty()) {
          rendered_per_stream_limits += ',';
        }
        rendered_per_stream_limits += std::to_string(branch.link_options.max_inflight_per_stream);
        fused_link_options.push_back(branch.link_options);
      }
      require(found_stream0 && found_stream1,
              "fan-in normalization must preserve both heterogeneous link contracts");
      const std::string composed_pipeline =
          simaai::neat::session_test::render_fused_realtime_consumer_pipeline_for_test(
              fused_segment->nodes, fused_segment->route_options, fused_link_options);
      require_contains(composed_pipeline,
                       "stream-inflight-limits=\"" + rendered_per_stream_limits + "\"",
                       "fused mux must receive public per-link admission limits");
      require_contains(composed_pipeline, "max-inflight-total=2",
                       "fused mux must apply the strictest public mux-wide admission limit");
      const auto composed_mla_begin = composed_pipeline.find("neatprocessmla");
      require(composed_mla_begin != std::string::npos,
              "actual composed fused graph must retain ProcessMLA");
      const auto composed_mla_end = composed_pipeline.find('!', composed_mla_begin);
      const std::string composed_mla_segment =
          composed_pipeline.substr(composed_mla_begin, composed_mla_end == std::string::npos
                                                           ? std::string::npos
                                                           : composed_mla_end - composed_mla_begin);
      require_contains(composed_mla_segment, "num-buffers=4",
                       "fused queue_depth=1 must preserve the model-authored MLA depth");
      require(composed_mla_segment.find("num-buffers=1") == std::string::npos,
              "fused queue_depth=1 must not become the ProcessMLA depth");
      const std::string composed_queue = "max-size-buffers=3 max-size-bytes=0 max-size-time=0";
      require(count_occurrences(composed_pipeline, composed_queue) == 3U,
              "actual composed fused graph must render the three selected stage queues");

      simaai::neat::Graph pcie_app("named_pcie_fan_in", outer_options);
      auto pcie_detector = make_composed_consumer_graph();
      auto pcie_source = simaai::neat::nodes::PCIeSrc({});
      for (int stream = 1; stream >= 0; --stream) {
        simaai::neat::Graph decoder("pcie_decoder" + std::to_string(stream));
        decoder.add(simaai::neat::nodes::SimaDecode());
        decoder.add(simaai::neat::nodes::Output("detector_frame"));
        pcie_app.connect(pcie_source, "src_" + std::to_string(stream), decoder);

        simaai::neat::GraphLinkOptions link;
        link.policy = simaai::neat::GraphLinkPolicy::RealtimeLatestByStream;
        link.stream_id = std::to_string(stream);
        pcie_app.connect(decoder, pcie_detector, link);
      }
      const auto pcie_plan =
          simaai::neat::runtime::compile_public_graph(pcie_app, composed_run_options);
      const auto pcie_fused = std::find_if(
          pcie_plan.pipeline_segments.begin(), pcie_plan.pipeline_segments.end(),
          [](const auto& segment) { return segment.fused_realtime_ingress.has_value(); });
      require(pcie_fused != pcie_plan.pipeline_segments.end(),
              "named PCIe source pads feeding decoders must lower to fused realtime ingress");
      const auto& pcie_ingress = *pcie_fused->fused_realtime_ingress;
      require(pcie_ingress.shared_source_nodes.size() == 1U &&
                  dynamic_cast<const simaai::neat::PCIeSrc*>(
                      pcie_ingress.shared_source_nodes.front().get()) != nullptr,
              "PCIe fan-in must render one shared physical source");
      require(pcie_ingress.branches.size() == 2U &&
                  pcie_ingress.branches[0].shared_source_pad == "src_0" &&
                  pcie_ingress.branches[1].shared_source_pad == "src_1",
              "PCIe branches must be ordered by their contiguous request-pad index");
      const std::string pcie_pipeline =
          simaai::neat::session_test::render_fused_realtime_pipeline_for_test(
              pcie_ingress, pcie_fused->nodes, pcie_fused->route_options);
      require(count_occurrences(pcie_pipeline, "neatpciesrc") == 1U,
              "PCIe fan-in must render the shared source exactly once");
      require_contains(pcie_pipeline, ".src_0 !", "PCIe branch zero must use src_0");
      require_contains(pcie_pipeline, ".src_1 !", "PCIe branch one must use src_1");
      require(composed_pipeline.find(composed_queue + " ! appsink") == std::string::npos,
              "actual composed fused graph must not queue before its terminal Output");

      simaai::neat::Graph duplicate_pcie_pad_app("duplicate_named_pcie_pad", outer_options);
      auto duplicate_pcie_source = simaai::neat::nodes::PCIeSrc({});
      simaai::neat::Graph first_decoder("first_duplicate_pcie_decoder");
      first_decoder.add(simaai::neat::nodes::SimaDecode());
      duplicate_pcie_pad_app.connect(duplicate_pcie_source, "src_0", first_decoder);
      simaai::neat::Graph second_decoder("second_duplicate_pcie_decoder");
      second_decoder.add(simaai::neat::nodes::SimaDecode());
      bool rejected_duplicate_pcie_pad = false;
      try {
        duplicate_pcie_pad_app.connect(duplicate_pcie_source, "src_0", second_decoder);
      } catch (const std::runtime_error& e) {
        rejected_duplicate_pcie_pad =
            std::string(e.what()).find("PCIeSrc output src_0 is already connected") !=
            std::string::npos;
      }
      require(rejected_duplicate_pcie_pad,
              "one PCIe source pad must not be connected to multiple decoder branches");

      simaai::neat::Graph unsupported_pcie_app("unsupported_named_pcie_fan_out", outer_options);
      auto unsupported_pcie_source = simaai::neat::nodes::PCIeSrc({});
      for (int stream = 0; stream < 2; ++stream) {
        simaai::neat::Graph decoder("independent_pcie_decoder" + std::to_string(stream));
        decoder.add(simaai::neat::nodes::SimaDecode());
        decoder.add(simaai::neat::nodes::Output("frame_" + std::to_string(stream)));
        unsupported_pcie_app.connect(unsupported_pcie_source, "src_" + std::to_string(stream),
                                     decoder);
      }
      bool rejected_unsupported_pcie_fan_out = false;
      try {
        (void)simaai::neat::runtime::compile_public_graph(unsupported_pcie_app,
                                                          composed_run_options);
      } catch (const std::runtime_error& e) {
        rejected_unsupported_pcie_fan_out =
            std::string(e.what()).find("PCIeSrc named or multi-pad outputs require") !=
            std::string::npos;
      }
      require(rejected_unsupported_pcie_fan_out,
              "non-fusible PCIe multi-pad output must be rejected during compilation");

      simaai::neat::Graph unsupported_single_pcie_app("unsupported_single_named_pcie_output",
                                                      outer_options);
      auto unsupported_single_pcie_source = simaai::neat::nodes::PCIeSrc({});
      simaai::neat::Graph single_decoder("single_independent_pcie_decoder");
      single_decoder.add(simaai::neat::nodes::SimaDecode());
      single_decoder.add(simaai::neat::nodes::Output("frame"));
      unsupported_single_pcie_app.connect(unsupported_single_pcie_source, "src_1", single_decoder);
      bool rejected_unsupported_single_pcie_output = false;
      try {
        (void)simaai::neat::runtime::compile_public_graph(unsupported_single_pcie_app,
                                                          composed_run_options);
      } catch (const std::runtime_error& e) {
        rejected_unsupported_single_pcie_output =
            std::string(e.what()).find("PCIeSrc named or multi-pad outputs require") !=
            std::string::npos;
      }
      require(rejected_unsupported_single_pcie_output,
              "non-fusible single named PCIe output must be rejected during compilation");

      const std::string no_output_pipeline =
          simaai::neat::session_test::render_fused_realtime_consumer_pipeline_for_test(
              fused_segment->nodes, fused_segment->route_options, fused_link_options,
              /*enable_terminal_loans=*/false);
      require_contains(no_output_pipeline, "stream-inflight-limits=\"0,0\"",
                       "a fused graph without terminal Output must not take unreleasable "
                       "per-stream loans");
      require_contains(no_output_pipeline, "max-inflight-total=0",
                       "a fused graph without terminal Output must disable its total loan gate");

      // Partial aggregate initialization remains source-compatible and leaves admission caps at
      // their framework-default sentinels.
      simaai::neat::Graph default_options_app("default_graph_link_options", outer_options);
      auto default_options_detector = make_composed_consumer_graph();
      for (int stream = 0; stream < 2; ++stream) {
        simaai::neat::GraphLinkOptions default_link{
            simaai::neat::GraphLinkPolicy::RealtimeLatestByStream,
            1,
            "default_stream" + std::to_string(stream),
        };
        default_options_app.connect(make_live_source_graph(300 + stream), default_options_detector,
                                    default_link);
      }
      const auto default_options_plan =
          simaai::neat::runtime::compile_public_graph(default_options_app, composed_run_options);
      const simaai::neat::runtime::PipelineSegmentPlan* default_options_segment = nullptr;
      for (const auto& segment : default_options_plan.pipeline_segments) {
        if (segment.fused_realtime_ingress.has_value()) {
          default_options_segment = &segment;
          break;
        }
      }
      require(default_options_segment != nullptr,
              "default GraphLinkOptions path must remain eligible for automatic fusion");
      std::vector<simaai::neat::GraphLinkOptions> default_options_links;
      for (const auto& branch : default_options_segment->fused_realtime_ingress->branches) {
        require(branch.link_options.max_inflight_per_stream == -1 &&
                    branch.link_options.max_inflight_total == -1,
                "partial GraphLinkOptions initialization must retain default admission values");
        default_options_links.push_back(branch.link_options);
      }
      const std::string default_options_pipeline =
          simaai::neat::session_test::render_fused_realtime_consumer_pipeline_for_test(
              default_options_segment->nodes, default_options_segment->route_options,
              default_options_links);
      require_contains(default_options_pipeline, "stream-inflight-limits=\"4,4\"",
                       "GraphLinkOptions must resolve the framework per-stream default");

      // Public encoded fan-out stays expressed as ordinary graph topology. The
      // compiler must absorb source+decoder into each fused ingress branch while
      // preserving the encoded named Outputs as graph-scoped, ref-counted taps.
      simaai::neat::Graph encoded_fanout_app("encoded_output_fused_app", outer_options);
      auto encoded_fanout_detector = make_composed_consumer_graph();
      for (int stream = 0; stream < 2; ++stream) {
        simaai::neat::nodes::groups::RtspEncodedInputOptions source_options;
        source_options.url = "rtsp://example.test/stream" + std::to_string(stream);
        // Exercise the public defaults: queues remain enabled and H.264 caps
        // are repaired from stream metadata (with a complete fallback).
        source_options.fallback_h264_fps = 20;
        source_options.fallback_h264_width = 1280;
        source_options.fallback_h264_height = 720;
        auto source = simaai::neat::nodes::groups::RtspEncodedInput(source_options);
        source.set_name("camera" + std::to_string(stream));

        simaai::neat::Graph decoder("decoder" + std::to_string(stream));
        simaai::neat::H264ParseOptions decoder_parser;
        decoder_parser.enforce_caps = true;
        decoder_parser.alignment = simaai::neat::H264ParseOptions::Alignment::AU;
        decoder_parser.stream_format = simaai::neat::H264ParseOptions::StreamFormat::ByteStream;
        decoder.add(simaai::neat::nodes::H264Parse(decoder_parser));
        decoder.add(simaai::neat::nodes::SimaDecode());
        // Match the application topology exactly: the named raw boundary is
        // required for ordinary connect() inference, but automatic fusion
        // must normalize it away rather than materializing a decoded-frame
        // appsink/appsrc pair.
        decoder.add(simaai::neat::nodes::Output("detector_frame"));
        encoded_fanout_app.connect(source, decoder);
        simaai::neat::GraphLinkOptions realtime;
        realtime.policy = simaai::neat::GraphLinkPolicy::RealtimeLatestByStream;
        realtime.queue_depth = 1;
        realtime.stream_id = "encoded_stream" + std::to_string(stream);
        realtime.max_inflight_per_stream = 1;
        realtime.max_inflight_total = 2;
        encoded_fanout_app.connect(decoder, encoded_fanout_detector, realtime);

        simaai::neat::Graph encoded_output("encoded_branch" + std::to_string(stream));
        encoded_output.add(simaai::neat::nodes::Output(
            "encoded_h264_" + std::to_string(stream),
            simaai::neat::OutputOptions::EveryFrame(/*max_buffers=*/120)));
        simaai::neat::GraphLinkOptions encoded_link;
        encoded_link.stream_id = "encoded_output_stream" + std::to_string(stream);
        encoded_fanout_app.connect(source, encoded_output, encoded_link);
      }
      const auto encoded_fanout_plan =
          simaai::neat::runtime::compile_public_graph(encoded_fanout_app, composed_run_options);
      const simaai::neat::runtime::PipelineSegmentPlan* encoded_fused_segment = nullptr;
      for (const auto& segment : encoded_fanout_plan.pipeline_segments) {
        if (segment.fused_realtime_ingress.has_value()) {
          require(encoded_fused_segment == nullptr,
                  "encoded fan-out topology must create one shared fused consumer");
          encoded_fused_segment = &segment;
        }
      }
      require(encoded_fused_segment != nullptr,
              "ordinary encoded fan-out topology must be eligible for automatic fusion");
      require(encoded_fused_segment->fused_realtime_ingress->branches.size() == 2U,
              "encoded fused topology must preserve both streams");
      require(encoded_fanout_plan.named_outputs.find("detector_frame") ==
                  encoded_fanout_plan.named_outputs.end(),
              "fused decoder boundary must not remain as a public raw-frame Output");
      std::size_t consumed_segments = 0;
      for (const auto& segment : encoded_fanout_plan.pipeline_segments) {
        consumed_segments += segment.consumed_by_fused_realtime_ingress ? 1U : 0U;
      }
      require(consumed_segments == 6U,
              "encoded streams must absorb each source, decoder, and named Output");
      std::size_t consumed_fanouts = 0;
      for (const auto& stage : encoded_fanout_plan.stage_nodes) {
        consumed_fanouts += stage.consumed_by_fused_realtime_ingress ? 1U : 0U;
      }
      require(consumed_fanouts == 2U,
              "generated encoded fan-out stages must not also materialize in graph runtime");

      for (std::size_t stream = 0;
           stream < encoded_fused_segment->fused_realtime_ingress->branches.size(); ++stream) {
        const auto& branch = encoded_fused_segment->fused_realtime_ingress->branches[stream];
        require(branch.encoded_output.has_value(),
                "fused encoded branch must retain its graph-owned Output plan");
        require(branch.encoded_output->options.max_buffers == 120 &&
                    !branch.encoded_output->options.drop,
                "fused encoded Output must preserve EveryFrame queue options");
        require(branch.stream_id.rfind("encoded_stream", 0) == 0,
                "fused encoded branch must preserve its configured stream id");
        const std::string stream_suffix =
            branch.stream_id.substr(std::string("encoded_stream").size());
        require(encoded_fanout_plan.node_labels.at(branch.source_node) == "camera" + stream_suffix,
                "source events must identify the camera that feeds the fused decoder");
        require(branch.encoded_output->stream_id == "encoded_output_stream" + stream_suffix,
                "fused encoded Output must preserve the source-to-Output edge stream id (got '" +
                    branch.encoded_output->stream_id + "')");
        const auto named = encoded_fanout_plan.named_outputs.find("encoded_h264_" + stream_suffix);
        require(named != encoded_fanout_plan.named_outputs.end() &&
                    named->second.node == branch.encoded_output->sink_node,
                "each fused encoded Output must remain pullable by its public name");
        require(std::any_of(branch.nodes.begin(), branch.nodes.end(),
                            [](const auto& node) {
                              return dynamic_cast<const simaai::neat::H264Depacketize*>(
                                         node.get()) != nullptr;
                            }),
                "fused encoded branch must retain H.264 depacketization");
        require(std::any_of(branch.nodes.begin(), branch.nodes.end(),
                            [](const auto& node) {
                              return dynamic_cast<const simaai::neat::SimaDecode*>(node.get()) !=
                                     nullptr;
                            }),
                "fused encoded branch must retain hardware decode");
        require(branch.encoded_split_node_index.has_value() &&
                    *branch.encoded_split_node_index < branch.nodes.size() &&
                    branch.nodes[*branch.encoded_split_node_index]->kind() == "H264Parse",
                "the encoded Output tap boundary must remain before decoder-side H.264 parsing");
      }

      const std::string encoded_fanout_pipeline =
          simaai::neat::session_test::render_fused_realtime_pipeline_for_test(
              *encoded_fused_segment->fused_realtime_ingress, encoded_fused_segment->nodes,
              encoded_fused_segment->route_options);
      require(count_occurrences(encoded_fanout_pipeline, "name=neat_encoded_output_tap_b") == 2U,
              "each named encoded Output must materialize exactly one private tap");
      for (std::size_t stream = 0; stream < 2U; ++stream) {
        const std::string branch_suffix = "_b" + std::to_string(stream);
        const std::string tap_name = "name=neat_encoded_output_tap" + branch_suffix;
        const std::size_t tap = encoded_fanout_pipeline.find(tap_name);
        const std::size_t source_caps = encoded_fanout_pipeline.find("_h264_caps" + branch_suffix);
        const std::size_t decoder_caps = encoded_fanout_pipeline.find(
            "_h264_caps" + branch_suffix, tap == std::string::npos ? 0U : tap + tap_name.size());
        require(source_caps != std::string::npos && tap != std::string::npos &&
                    decoder_caps != std::string::npos && source_caps < tap && tap < decoder_caps,
                "the named encoded Output tap must be inserted at the public boundary, not at a "
                "source or decoder capsfilter");
      }

      // Attach the production probe to a synthetic branch containing H.264
      // capsfilters on both sides of the public boundary. One AU must dispatch
      // once: scanning *_h264_caps would incorrectly dispatch it twice.
      simaai::neat::runtime::FusedRealtimeIngress probe_ingress;
      simaai::neat::runtime::FusedRealtimeIngressBranch probe_branch;
      probe_branch.stream_id = "detector-stream";
      probe_branch.encoded_output.emplace();
      probe_branch.encoded_output->stream_id = "public-encoded-stream";
      probe_ingress.branches.push_back(std::move(probe_branch));
      simaai::neat::GraphOptions probe_options;
      const std::string probe_tap =
          simaai::neat::session_test::fused_encoded_output_tap_name_for_test(probe_options, 0U);
      const std::string probe_caps =
          "video/x-h264,parsed=(boolean)true,stream-format=(string)byte-stream,"
          "alignment=(string)au";
      const std::string probe_pipeline_text =
          "appsrc name=encoded_probe_src is-live=false format=time caps=\"" + probe_caps +
          "\" ! capsfilter name=n0_h264_caps_b0 caps=\"" + probe_caps +
          "\" ! identity name=" + probe_tap +
          " silent=true ! capsfilter name=n1_h264_caps_b0 caps=\"" + probe_caps +
          "\" ! appsink name=encoded_probe_sink sync=false";
      GError* probe_parse_error = nullptr;
      GstElement* probe_pipeline =
          gst_parse_launch(probe_pipeline_text.c_str(), &probe_parse_error);
      const std::string probe_parse_message =
          probe_parse_error && probe_parse_error->message ? probe_parse_error->message : "";
      if (probe_parse_error) {
        g_error_free(probe_parse_error);
      }
      require(probe_pipeline != nullptr,
              "failed to parse encoded Output probe fixture: " + probe_parse_message);
      std::atomic<std::size_t> dispatch_count{0U};
      std::atomic<bool> correct_stream{false};
      const std::size_t attached =
          simaai::neat::session_test::attach_fused_encoded_output_probe_for_test(
              probe_pipeline, probe_ingress, probe_options,
              [&](const simaai::neat::Sample& sample) {
                correct_stream.store(sample.stream_id == "public-encoded-stream",
                                     std::memory_order_relaxed);
                dispatch_count.fetch_add(1U, std::memory_order_relaxed);
              });
      require(attached == 1U, "one named encoded Output must attach exactly one dispatch probe");
      GstElement* probe_src = gst_bin_get_by_name(GST_BIN(probe_pipeline), "encoded_probe_src");
      GstElement* probe_sink = gst_bin_get_by_name(GST_BIN(probe_pipeline), "encoded_probe_sink");
      require(probe_src != nullptr && probe_sink != nullptr,
              "encoded Output probe fixture is missing appsrc/appsink");
      require(gst_element_set_state(probe_pipeline, GST_STATE_PLAYING) != GST_STATE_CHANGE_FAILURE,
              "encoded Output probe fixture failed to enter PLAYING");
      const std::array<std::uint8_t, 8> au{0U, 0U, 0U, 1U, 0x65U, 0x88U, 0x84U, 0x21U};
      GstBuffer* probe_buffer = gst_buffer_new_allocate(nullptr, au.size(), nullptr);
      require(probe_buffer != nullptr &&
                  gst_buffer_fill(probe_buffer, 0U, au.data(), au.size()) == au.size(),
              "failed to allocate encoded Output probe AU");
      GST_BUFFER_PTS(probe_buffer) = 1234U;
      GST_BUFFER_DURATION(probe_buffer) = 50000000U;
      require(gst_app_src_push_buffer(GST_APP_SRC(probe_src), probe_buffer) == GST_FLOW_OK,
              "failed to push encoded Output probe AU");
      GstSample* probe_sample = gst_app_sink_try_pull_sample(GST_APP_SINK(probe_sink), GST_SECOND);
      require(probe_sample != nullptr, "encoded Output probe AU did not reach the public boundary");
      gst_sample_unref(probe_sample);
      require(dispatch_count.load(std::memory_order_relaxed) == 1U &&
                  correct_stream.load(std::memory_order_relaxed),
              "one AU must dispatch exactly once with the public encoded stream id");
      (void)gst_app_src_end_of_stream(GST_APP_SRC(probe_src));
      gst_element_set_state(probe_pipeline, GST_STATE_NULL);
      gst_object_unref(probe_src);
      gst_object_unref(probe_sink);
      gst_object_unref(probe_pipeline);

      // Clock synchronization, combine policies, and realtime scheduling on
      // the encoded Output edge require the ordinary segmented runtime. The
      // optimizer must decline those shapes rather than approximating them in
      // a source-pad probe.
      const auto check_unsupported_encoded_output = [&](simaai::neat::OutputOptions output_options,
                                                        simaai::neat::GraphLinkOptions encoded_link,
                                                        const char* reason) {
        simaai::neat::Graph app(std::string("encoded_output_fallback_") + reason, outer_options);
        auto detector = make_composed_consumer_graph();
        for (int stream = 0; stream < 2; ++stream) {
          simaai::neat::nodes::groups::RtspEncodedInputOptions source_options;
          source_options.url = "rtsp://example.test/fallback" + std::to_string(stream);
          source_options.insert_queue = false;
          source_options.auto_caps_from_stream = false;
          source_options.h264_fps = 20;
          source_options.h264_width = 1280;
          source_options.h264_height = 720;
          auto source = simaai::neat::nodes::groups::RtspEncodedInput(source_options);

          simaai::neat::Graph decoder("fallback_decoder" + std::to_string(stream));
          decoder.add(simaai::neat::nodes::SimaDecode());
          decoder.add(simaai::neat::nodes::Output("fallback_detector_frame"));
          simaai::neat::GraphLinkOptions detector_link;
          detector_link.policy = simaai::neat::GraphLinkPolicy::RealtimeLatestByStream;
          detector_link.stream_id = "fallback_stream" + std::to_string(stream);
          app.connect(source, decoder);
          app.connect(decoder, detector, detector_link);

          simaai::neat::Graph output("unsupported_encoded_output" + std::to_string(stream));
          output.add(simaai::neat::nodes::Output("unsupported_h264_" + std::to_string(stream),
                                                 output_options));
          app.connect(source, output, encoded_link);
        }

        if (output_options.placement == simaai::neat::OutputPlacement::DSP) {
          std::string message;
          try {
            (void)simaai::neat::runtime::compile_public_graph(app, composed_run_options);
          } catch (const std::runtime_error& error) {
            message = error.what();
          }
          require(message.find("unsupported_h264_") != std::string::npos &&
                      message.find("DSP placement") != std::string::npos,
                  "fused H.264 tap must reject DSP placement, got: " + message);
          return;
        }

        const auto plan = simaai::neat::runtime::compile_public_graph(app, composed_run_options);
        require(std::none_of(
                    plan.pipeline_segments.begin(), plan.pipeline_segments.end(),
                    [](const auto& segment) { return segment.fused_realtime_ingress.has_value(); }),
                std::string("encoded Output fusion must fall back for ") + reason);
      };
      check_unsupported_encoded_output(simaai::neat::OutputOptions::Clocked(4), {},
                                       "clocked output");
      simaai::neat::OutputOptions combined_output = simaai::neat::OutputOptions::EveryFrame(4);
      combined_output.combine_policy = simaai::neat::CombinePolicy::RoundRobin;
      check_unsupported_encoded_output(combined_output, {}, "combined output");
      auto dsp_output = simaai::neat::OutputOptions::EveryFrame(4);
      dsp_output.placement = simaai::neat::OutputPlacement::DSP;
      check_unsupported_encoded_output(dsp_output, {}, "DSP placement");
      simaai::neat::GraphLinkOptions realtime_encoded_output;
      realtime_encoded_output.policy = simaai::neat::GraphLinkPolicy::RealtimeLatestByStream;
      check_unsupported_encoded_output(simaai::neat::OutputOptions::EveryFrame(4),
                                       realtime_encoded_output, "realtime encoded-output link");

      // Encoded fusion concatenates the source and decoder fragments. Until
      // that fused boundary can reproduce arbitrary link semantics, any
      // non-default source-to-decoder contract must retain the segmented path.
      const auto require_nondefault_decoder_link_falls_back =
          [&](simaai::neat::GraphLinkOptions decoder_link, const char* reason) {
            simaai::neat::Graph app(std::string("decoder_link_fallback_") + reason, outer_options);
            auto detector = make_composed_consumer_graph();
            for (int stream = 0; stream < 2; ++stream) {
              simaai::neat::nodes::groups::RtspEncodedInputOptions source_options;
              source_options.url = "rtsp://example.test/decoder-link" + std::to_string(stream);
              source_options.insert_queue = false;
              source_options.auto_caps_from_stream = false;
              source_options.h264_fps = 20;
              source_options.h264_width = 1280;
              source_options.h264_height = 720;
              auto source = simaai::neat::nodes::groups::RtspEncodedInput(source_options);

              simaai::neat::Graph decoder("contract_decoder" + std::to_string(stream));
              decoder.add(simaai::neat::nodes::SimaDecode());
              decoder.add(simaai::neat::nodes::Output("contract_detector_frame"));
              auto stream_decoder_link = decoder_link;
              if (!stream_decoder_link.stream_id.empty()) {
                stream_decoder_link.stream_id += std::to_string(stream);
              }
              app.connect(source, decoder, stream_decoder_link);

              simaai::neat::GraphLinkOptions detector_link;
              detector_link.policy = simaai::neat::GraphLinkPolicy::RealtimeLatestByStream;
              detector_link.stream_id = "contract_stream" + std::to_string(stream);
              app.connect(decoder, detector, detector_link);

              simaai::neat::Graph output("contract_encoded_output" + std::to_string(stream));
              output.add(simaai::neat::nodes::Output("contract_h264_" + std::to_string(stream),
                                                     simaai::neat::OutputOptions::EveryFrame(4)));
              app.connect(source, output);
            }

            const auto plan =
                simaai::neat::runtime::compile_public_graph(app, composed_run_options);
            require(std::none_of(plan.pipeline_segments.begin(), plan.pipeline_segments.end(),
                                 [](const auto& segment) {
                                   return segment.fused_realtime_ingress.has_value();
                                 }),
                    std::string("encoded fusion must preserve the segmented path for ") + reason);
          };
      simaai::neat::GraphLinkOptions realtime_decoder_link;
      realtime_decoder_link.policy = simaai::neat::GraphLinkPolicy::RealtimeLatestByStream;
      realtime_decoder_link.queue_depth = 1;
      realtime_decoder_link.max_inflight_per_stream = 1;
      realtime_decoder_link.max_inflight_total = 2;
      require_nondefault_decoder_link_falls_back(realtime_decoder_link,
                                                 "realtime source-decoder link");
      simaai::neat::GraphLinkOptions identified_decoder_link;
      identified_decoder_link.stream_id = "decoder_input_";
      require_nondefault_decoder_link_falls_back(identified_decoder_link,
                                                 "identified source-decoder link");

      simaai::neat::Graph shared_encoded_output_app("shared_encoded_output_fallback",
                                                    outer_options);
      auto shared_output_detector = make_composed_consumer_graph();
      simaai::neat::Graph shared_encoded_output("shared_encoded_output");
      shared_encoded_output.add(
          simaai::neat::nodes::Output("shared_h264", simaai::neat::OutputOptions::EveryFrame(8)));
      for (int stream = 0; stream < 2; ++stream) {
        simaai::neat::nodes::groups::RtspEncodedInputOptions source_options;
        source_options.url = "rtsp://example.test/shared" + std::to_string(stream);
        source_options.insert_queue = false;
        source_options.auto_caps_from_stream = false;
        source_options.h264_fps = 20;
        source_options.h264_width = 1280;
        source_options.h264_height = 720;
        auto source = simaai::neat::nodes::groups::RtspEncodedInput(source_options);

        simaai::neat::Graph decoder("shared_output_decoder" + std::to_string(stream));
        decoder.add(simaai::neat::nodes::SimaDecode());
        decoder.add(simaai::neat::nodes::Output("shared_output_detector_frame"));
        simaai::neat::GraphLinkOptions detector_link;
        detector_link.policy = simaai::neat::GraphLinkPolicy::RealtimeLatestByStream;
        detector_link.stream_id = "shared_output_stream" + std::to_string(stream);
        shared_encoded_output_app.connect(source, decoder);
        shared_encoded_output_app.connect(decoder, shared_output_detector, detector_link);

        simaai::neat::GraphLinkOptions output_link;
        output_link.policy = simaai::neat::GraphLinkPolicy::RealtimeLatestByStream;
        output_link.stream_id = "shared_encoded_stream" + std::to_string(stream);
        shared_encoded_output_app.connect(source, shared_encoded_output, output_link);
      }
      const auto shared_encoded_output_plan = simaai::neat::runtime::compile_public_graph(
          shared_encoded_output_app, composed_run_options);
      require(std::none_of(
                  shared_encoded_output_plan.pipeline_segments.begin(),
                  shared_encoded_output_plan.pipeline_segments.end(),
                  [](const auto& segment) { return segment.fused_realtime_ingress.has_value(); }),
              "an encoded Output segment with multiple producers must remain segmented");

      // The durable App16 topology connects the encoded producer directly to
      // VideoSender. Automatic fusion must render that sink behind an encoded
      // tee rather than materializing an appsink/appsrc transport or CPU copy.
      simaai::neat::Graph direct_video_app("direct_encoded_video_fused_app", outer_options);
      auto direct_video_detector = make_composed_consumer_graph();
      for (int stream = 0; stream < 2; ++stream) {
        simaai::neat::nodes::groups::RtspEncodedInputOptions source_options;
        source_options.url = "rtsp://example.test/direct" + std::to_string(stream);
        source_options.insert_queue = false;
        source_options.auto_caps_from_stream = false;
        source_options.h264_fps = 20;
        source_options.h264_width = 1280;
        source_options.h264_height = 720;
        auto source = simaai::neat::nodes::groups::RtspEncodedInput(source_options);

        simaai::neat::Graph decoder("direct_decoder" + std::to_string(stream));
        decoder.add(simaai::neat::nodes::SimaDecode());
        decoder.add(simaai::neat::nodes::Output("direct_detector_frame"));

        simaai::neat::GraphLinkOptions realtime;
        realtime.policy = simaai::neat::GraphLinkPolicy::RealtimeLatestByStream;
        realtime.queue_depth = 1;
        realtime.stream_id = "direct_stream" + std::to_string(stream);
        realtime.max_inflight_per_stream = 1;
        realtime.max_inflight_total = 2;
        direct_video_app.connect(source, decoder);
        direct_video_app.connect(decoder, direct_video_detector, realtime);

        auto video_options = simaai::neat::nodes::groups::VideoSenderOptions::Passthrough(
            simaai::neat::nodes::groups::RtspCodec::H264);
        video_options.host = "127.0.0.1";
        video_options.channel = stream;
        video_options.async = false;
        auto video_sender = simaai::neat::nodes::groups::VideoSender(video_options);
        video_sender.set_name("direct_video_sender_" + std::to_string(stream));
        simaai::neat::GraphLinkOptions video_link;
        if (stream == 1) {
          video_link.policy = simaai::neat::GraphLinkPolicy::RealtimeLatestByStream;
        }
        direct_video_app.connect(source, video_sender, video_link);
      }
      const auto direct_video_plan =
          simaai::neat::runtime::compile_public_graph(direct_video_app, composed_run_options);
      const simaai::neat::runtime::PipelineSegmentPlan* direct_video_fused = nullptr;
      for (const auto& segment : direct_video_plan.pipeline_segments) {
        if (segment.fused_realtime_ingress.has_value()) {
          require(direct_video_fused == nullptr,
                  "direct encoded VideoSender topology must create one fused consumer");
          direct_video_fused = &segment;
        }
      }
      require(direct_video_fused != nullptr &&
                  direct_video_fused->fused_realtime_ingress->branches.size() == 2U,
              "direct encoded VideoSender topology must fuse both streams");
      const auto direct_detections = direct_video_plan.named_outputs.find("detections");
      require(direct_detections != direct_video_plan.named_outputs.end(),
              "direct VideoSender fusion must preserve the detector Output");
      require(direct_video_plan.output_endpoints.size() == 1U &&
                  direct_video_plan.default_output.has_value() &&
                  direct_video_plan.default_output->node == direct_detections->second.node,
              "consumed VideoSender UDP sinks must not become phantom pull endpoints");
      for (const auto& branch : direct_video_fused->fused_realtime_ingress->branches) {
        require(!branch.encoded_output.has_value(),
                "direct VideoSender fusion must not synthesize a public encoded Output");
        require(branch.encoded_sink_nodes.size() == 3U &&
                    branch.encoded_sink_nodes[0]->kind() == "H264Parse" &&
                    branch.encoded_sink_nodes[1]->kind() == "H264Packetize" &&
                    branch.encoded_sink_nodes[2]->kind() == "UdpOutput",
                "direct VideoSender fusion must retain the parser, packetizer, and sink");
        require(branch.encoded_split_node_index.has_value() &&
                    *branch.encoded_split_node_index < branch.nodes.size() &&
                    branch.nodes[*branch.encoded_split_node_index]->kind() == "SimaDecode",
                "standard direct VideoSender fusion must tee at the source/decoder boundary");
        const auto expected_video_policy =
            branch.stream_id == "direct_stream1"
                ? simaai::neat::GraphLinkPolicy::RealtimeLatestByStream
                : simaai::neat::GraphLinkPolicy::Default;
        require(branch.encoded_sink_link_options.policy == expected_video_policy,
                "direct VideoSender fusion must retain the encoded edge policy");
      }
      std::size_t direct_consumed_segments = 0;
      for (const auto& segment : direct_video_plan.pipeline_segments) {
        direct_consumed_segments += segment.consumed_by_fused_realtime_ingress ? 1U : 0U;
      }
      require(direct_consumed_segments == 6U,
              "each direct video stream must absorb its source, decoder, and sender segment");

      const std::string direct_video_pipeline =
          simaai::neat::session_test::render_fused_realtime_pipeline_for_test(
              *direct_video_fused->fused_realtime_ingress, direct_video_fused->nodes,
              direct_video_fused->route_options);
      const std::string lossless_decoder_queue =
          "max-size-buffers=1 max-size-bytes=0 max-size-time=0 ! neatdecoder";
      const std::string leaky_video_queue =
          "max-size-buffers=1 max-size-bytes=0 max-size-time=0 leaky=downstream ! "
          "h264parse";
      const std::string lossless_video_queue =
          "max-size-buffers=1 max-size-bytes=0 max-size-time=0 ! h264parse";
      require(count_occurrences(direct_video_pipeline, lossless_decoder_queue) == 2U,
              "a queue-less encoded prefix must retain one lossless decoder queue per stream");
      require(count_occurrences(direct_video_pipeline, lossless_video_queue) == 1U,
              "a default VideoSender edge must retain lossless one-AU backpressure");
      require(count_occurrences(direct_video_pipeline, leaky_video_queue) == 1U,
              "a realtime-latest VideoSender edge must retain one-AU replacement");
      require(count_occurrences(
                  direct_video_pipeline,
                  "max-size-buffers=1 max-size-bytes=0 max-size-time=0 leaky=downstream") == 1U,
              "latest mux input must not add a second decoded-EV buffer per stream");

      // RtspEncodedInput normally ends its encoded prefix in the framework's
      // typed Queue. That queue already provides the tee task boundary, so a
      // second lossless queue on every decoder branch only adds scheduler and
      // buffering overhead at 24/48 streams.
      auto typed_queue_ingress = *direct_video_fused->fused_realtime_ingress;
      for (auto& branch : typed_queue_ingress.branches) {
        const std::size_t split = *branch.encoded_split_node_index;
        branch.nodes.insert(branch.nodes.begin() + static_cast<std::ptrdiff_t>(split),
                            simaai::neat::nodes::Queue());
        branch.encoded_split_node_index = split + 1U;
        require(dynamic_cast<const simaai::neat::Queue*>(branch.nodes[split].get()) != nullptr,
                "the optimized prefix test must use the framework's typed Queue");
      }
      const std::string typed_queue_pipeline =
          simaai::neat::session_test::render_fused_realtime_pipeline_for_test(
              typed_queue_ingress, direct_video_fused->nodes, direct_video_fused->route_options);
      require(count_occurrences(typed_queue_pipeline, lossless_decoder_queue) == 0U,
              "a typed prefix Queue must suppress the redundant lossless decoder queue");
      require(count_occurrences(typed_queue_pipeline, ". ! neatdecoder") == 2U,
              "each typed-Queue prefix tee must feed its decoder directly");
      require(count_occurrences(typed_queue_pipeline, lossless_video_queue) == 1U &&
                  count_occurrences(typed_queue_pipeline, leaky_video_queue) == 1U,
              "suppressing the decoder queue must preserve each encoded edge policy");

      // A custom Node is allowed to use the label \"Queue\". Do not infer its
      // scheduling or loss behavior from kind() alone.
      auto custom_queue_ingress = *direct_video_fused->fused_realtime_ingress;
      for (auto& branch : custom_queue_ingress.branches) {
        const std::size_t split = *branch.encoded_split_node_index;
        branch.nodes.insert(branch.nodes.begin() + static_cast<std::ptrdiff_t>(split),
                            std::make_shared<FragmentNode>("Queue", "queue", "customer_queue"));
        branch.encoded_split_node_index = split + 1U;
      }
      const std::string custom_queue_pipeline =
          simaai::neat::session_test::render_fused_realtime_pipeline_for_test(
              custom_queue_ingress, direct_video_fused->nodes, direct_video_fused->route_options);
      require(count_occurrences(custom_queue_pipeline, lossless_decoder_queue) == 2U,
              "a kind-only custom Queue must retain the lossless decoder queue fallback");
      require(count_occurrences(direct_video_pipeline, "rtph264pay name=neat_fused_pay_") == 2U,
              "each fused direct VideoSender branch must render its own RTP packetizer name");
      require(direct_video_pipeline.find("rtph264pay name=pay0") == std::string::npos,
              "fused direct VideoSender branches must not retain the fixed pay0 name");
      const std::size_t first_pay = direct_video_pipeline.find("name=neat_fused_pay_");
      const std::size_t second_pay = direct_video_pipeline.find(
          "name=neat_fused_pay_", first_pay + std::string("name=neat_fused_pay_").size());
      const std::size_t first_pay_end = direct_video_pipeline.find(' ', first_pay);
      const std::size_t second_pay_end = direct_video_pipeline.find(' ', second_pay);
      require(first_pay != std::string::npos && second_pay != std::string::npos &&
                  direct_video_pipeline.substr(first_pay, first_pay_end - first_pay) !=
                      direct_video_pipeline.substr(second_pay, second_pay_end - second_pay),
              "fused direct VideoSender RTP packetizer names must be unique");
      require(direct_video_pipeline.find("neatobjectdecode") == std::string::npos,
              "the full fused route must use current BoxDecode lowering, not a legacy factory");
      GError* direct_video_parse_error = nullptr;
      GstElement* direct_video_parsed =
          gst_parse_launch(direct_video_pipeline.c_str(), &direct_video_parse_error);
      const std::string direct_video_parse_message =
          direct_video_parse_error && direct_video_parse_error->message
              ? direct_video_parse_error->message
              : std::string{};
      if (direct_video_parse_error) {
        g_error_free(direct_video_parse_error);
      }
      if (direct_video_parsed) {
        gst_object_unref(direct_video_parsed);
      }
      require(direct_video_parsed != nullptr && direct_video_parse_message.empty(),
              "the full fused direct VideoSender pipeline must parse without element-name "
              "collisions: " +
                  direct_video_parse_message);

      // The two cases below build the same two-stream H.265 RTSP topology and
      // differ only in the VideoSender codec tapping the source. Sharing the
      // builder keeps that codec the single variable under test: a matching
      // H.265 sender must fuse, a mismatched H.264 sender must not.
      const auto build_two_stream_h265_app =
          [&](const std::string& app_name, const std::string& prefix,
              const simaai::neat::nodes::groups::VideoSenderOptions& sender_template) {
            simaai::neat::Graph app(app_name, outer_options);
            auto detector = make_composed_consumer_graph();
            for (int stream = 0; stream < 2; ++stream) {
              simaai::neat::nodes::groups::RtspEncodedInputOptions source_options;
              source_options.url =
                  "rtsp://example.test/" + prefix + "-source" + std::to_string(stream);
              source_options.codec = simaai::neat::nodes::groups::RtspCodec::H265;
              source_options.insert_queue = false;
              source_options.source_fps = 30;
              auto source = simaai::neat::nodes::groups::RtspEncodedInput(source_options);

              simaai::neat::Graph decoder(prefix + "_decoder" + std::to_string(stream));
              simaai::neat::SimaDecodeOptions decode_options;
              decode_options.type = simaai::neat::SimaDecodeType::H265;
              decoder.add(simaai::neat::nodes::SimaDecode(decode_options));
              decoder.add(simaai::neat::nodes::Output(prefix + "_detector_frame"));

              simaai::neat::GraphLinkOptions realtime;
              realtime.policy = simaai::neat::GraphLinkPolicy::RealtimeLatestByStream;
              realtime.queue_depth = 1;
              realtime.stream_id = prefix + "_stream" + std::to_string(stream);
              realtime.max_inflight_per_stream = 1;
              realtime.max_inflight_total = 2;
              app.connect(source, decoder);
              app.connect(decoder, detector, realtime);

              auto video_options = sender_template;
              video_options.channel = stream;
              auto video_sender = simaai::neat::nodes::groups::VideoSender(video_options);
              video_sender.set_name(prefix + "_video_sender_" + std::to_string(stream));
              app.connect(source, video_sender);
            }
            return app;
          };

      simaai::neat::Graph h265_video_app =
          build_two_stream_h265_app("direct_h265_video_fused_app", "h265_direct",
                                    simaai::neat::nodes::groups::VideoSenderOptions::Passthrough(
                                        simaai::neat::nodes::groups::RtspCodec::H265));
      const auto h265_video_plan =
          simaai::neat::runtime::compile_public_graph(h265_video_app, composed_run_options);
      const auto h265_video_fused = std::find_if(
          h265_video_plan.pipeline_segments.begin(), h265_video_plan.pipeline_segments.end(),
          [](const auto& segment) { return segment.fused_realtime_ingress.has_value(); });
      require(h265_video_fused != h265_video_plan.pipeline_segments.end() &&
                  h265_video_fused->fused_realtime_ingress->branches.size() == 2U,
              "direct H265 VideoSender topology must fuse both streams");
      for (const auto& branch : h265_video_fused->fused_realtime_ingress->branches) {
        require(branch.encoded_sink_nodes.size() == 3U &&
                    branch.encoded_sink_nodes[0]->kind() == "H265Parse" &&
                    branch.encoded_sink_nodes[1]->kind() == "H265Packetize" &&
                    branch.encoded_sink_nodes[2]->kind() == "UdpOutput",
                "direct H265 VideoSender fusion must retain the parser, packetizer, and sink");
      }
      const std::string h265_video_pipeline =
          simaai::neat::session_test::render_fused_realtime_pipeline_for_test(
              *h265_video_fused->fused_realtime_ingress, h265_video_fused->nodes,
              h265_video_fused->route_options);
      require(count_occurrences(h265_video_pipeline, "rtph265depay") == 2U,
              "each H265 branch must retain its RTP depacketizer");
      require(count_occurrences(h265_video_pipeline, "dec-type=h265") == 2U,
              "each H265 branch must retain its H265 decoder configuration");
      require(count_occurrences(h265_video_pipeline, "rtph265pay name=neat_fused_pay_") == 2U,
              "each H265 branch must render a uniquely named RTP packetizer");
      require(count_occurrences(h265_video_pipeline, "pt=98") >= 2U,
              "each H265 VideoSender branch must use payload type 98");
      require(h265_video_pipeline.find("sleep-time") == std::string::npos,
              "fused H265 VideoSender branches must not throttle packets with a fixed sleep");
      require(h265_video_pipeline.find("rtph265pay name=pay0") == std::string::npos,
              "fused H265 VideoSender branches must not retain the fixed pay0 name");

      simaai::neat::Graph mixed_codec_app =
          build_two_stream_h265_app("mixed_codec_video_sender_fallback", "mixed_codec",
                                    simaai::neat::nodes::groups::VideoSenderOptions::Passthrough(
                                        simaai::neat::nodes::groups::RtspCodec::H264));
      const auto mixed_codec_plan =
          simaai::neat::runtime::compile_public_graph(mixed_codec_app, composed_run_options);
      require(std::none_of(
                  mixed_codec_plan.pipeline_segments.begin(),
                  mixed_codec_plan.pipeline_segments.end(),
                  [](const auto& segment) { return segment.fused_realtime_ingress.has_value(); }),
              "an H264 VideoSender must not fuse into an H265 source and decoder path");
      const auto separate_h264_senders =
          std::count_if(mixed_codec_plan.pipeline_segments.begin(),
                        mixed_codec_plan.pipeline_segments.end(), [](const auto& segment) {
                          return segment.nodes.size() == 3U && segment.nodes[0] &&
                                 segment.nodes[0]->kind() == "H264Parse" && segment.nodes[1] &&
                                 segment.nodes[1]->kind() == "H264Packetize" && segment.nodes[2] &&
                                 segment.nodes[2]->kind() == "UdpOutput";
                        });
      require(separate_h264_senders == 2,
              "codec-mismatched VideoSender branches must remain separate pipeline segments");

      // An asynchronous UDP sink is safe as a separate VideoSender pipeline,
      // but absorbing it into the detector pipeline would make video preroll
      // part of decoder startup. Preserve that public state-change contract by
      // leaving the entire realtime fan-in segmented.
      simaai::neat::Graph async_video_app("direct_encoded_async_video_fallback", outer_options);
      auto async_video_detector = make_composed_consumer_graph();
      for (int stream = 0; stream < 2; ++stream) {
        simaai::neat::nodes::groups::RtspEncodedInputOptions source_options;
        source_options.url = "rtsp://example.test/async-direct" + std::to_string(stream);
        source_options.insert_queue = false;
        source_options.auto_caps_from_stream = false;
        source_options.h264_fps = 20;
        source_options.h264_width = 1280;
        source_options.h264_height = 720;
        auto source = simaai::neat::nodes::groups::RtspEncodedInput(source_options);

        simaai::neat::Graph decoder("async_direct_decoder" + std::to_string(stream));
        decoder.add(simaai::neat::nodes::SimaDecode());
        decoder.add(simaai::neat::nodes::Output("async_direct_detector_frame"));

        simaai::neat::GraphLinkOptions realtime;
        realtime.policy = simaai::neat::GraphLinkPolicy::RealtimeLatestByStream;
        realtime.queue_depth = 1;
        realtime.stream_id = "async_direct_stream" + std::to_string(stream);
        realtime.max_inflight_per_stream = 1;
        realtime.max_inflight_total = 2;
        async_video_app.connect(source, decoder);
        async_video_app.connect(decoder, async_video_detector, realtime);

        auto video_options = simaai::neat::nodes::groups::VideoSenderOptions::Passthrough(
            simaai::neat::nodes::groups::RtspCodec::H264);
        video_options.host = "127.0.0.1";
        video_options.channel = stream;
        video_options.async = true;
        auto video_sender = simaai::neat::nodes::groups::VideoSender(video_options);
        video_sender.set_name("async_direct_video_sender_" + std::to_string(stream));
        simaai::neat::GraphLinkOptions video_link;
        if (stream == 1) {
          video_link.policy = simaai::neat::GraphLinkPolicy::RealtimeLatestByStream;
        }
        async_video_app.connect(source, video_sender, video_link);
      }
      const auto async_video_plan =
          simaai::neat::runtime::compile_public_graph(async_video_app, composed_run_options);
      require(std::none_of(
                  async_video_plan.pipeline_segments.begin(),
                  async_video_plan.pipeline_segments.end(),
                  [](const auto& segment) { return segment.fused_realtime_ingress.has_value(); }),
              "an async VideoSender UDP sink must keep realtime fan-in segmented");

      // A Default decoder link needs no realtime mux: a synchronous encoded VideoSender
      // branch is rendered behind a tee in the source/decoder pipeline (#985).
      const auto compile_default_video_app = [&](bool video_async, bool decoder_stream_id,
                                                 bool decoded_sender = false) {
        simaai::neat::Graph app("default_link_encoded_video_app", outer_options);
        simaai::neat::nodes::groups::RtspEncodedInputOptions source_options;
        source_options.url = "rtsp://example.test/default-link";
        source_options.insert_queue = false;
        source_options.auto_caps_from_stream = false;
        source_options.h264_fps = 20;
        source_options.h264_width = 1280;
        source_options.h264_height = 720;
        auto source = simaai::neat::nodes::groups::RtspEncodedInput(source_options);
        simaai::neat::Graph decoder("default_link_decoder");
        decoder.add(simaai::neat::nodes::SimaDecode());
        simaai::neat::Graph consumer("default_link_consumer");
        if (decoded_sender) {
          auto raw_options =
              simaai::neat::nodes::groups::VideoSenderOptions::H264RtpUdpFromRaw(1280, 720, 20);
          raw_options.host = "127.0.0.1";
          raw_options.channel = 1;
          consumer.add(simaai::neat::nodes::groups::VideoSender(raw_options));
        } else {
          consumer.add(simaai::neat::nodes::Output("default_link_frames"));
        }
        simaai::neat::GraphLinkOptions decoder_link;
        if (decoder_stream_id) {
          decoder_link.stream_id = "default_link_stream";
        }
        app.connect(source, decoder, decoder_link);
        app.connect(decoder, consumer);
        auto video_options = simaai::neat::nodes::groups::VideoSenderOptions::Passthrough(
            simaai::neat::nodes::groups::RtspCodec::H264);
        video_options.host = "127.0.0.1";
        video_options.async = video_async;
        app.connect(source, simaai::neat::nodes::groups::VideoSender(video_options));
        return simaai::neat::runtime::compile_public_graph(app, composed_run_options);
      };
      const auto find_encoded_tee = [](const auto& plan) -> const simaai::neat::Node* {
        for (const auto& segment : plan.pipeline_segments) {
          if (segment.consumed_by_fused_realtime_ingress) {
            continue;
          }
          for (const auto& node : segment.nodes) {
            if (node && node->kind() == "EncodedVideoSenderTee") {
              return node.get();
            }
          }
        }
        return nullptr;
      };
      const auto has_open_fanout = [](const auto& plan) {
        return std::any_of(plan.stage_nodes.begin(), plan.stage_nodes.end(), [](const auto& st) {
          return st.node && st.node->kind() == "FanOut" && !st.consumed_by_fused_realtime_ingress;
        });
      };

      const auto default_video_plan = compile_default_video_app(false, false);
      std::size_t default_open_segments = 0;
      const simaai::neat::runtime::PipelineSegmentPlan* default_merged = nullptr;
      for (const auto& segment : default_video_plan.pipeline_segments) {
        if (!segment.consumed_by_fused_realtime_ingress) {
          ++default_open_segments;
          default_merged = &segment;
        }
      }
      require(default_open_segments == 1U && default_merged != nullptr &&
                  default_merged->boundary.source_like && default_merged->input_edges.empty() &&
                  !default_merged->fused_realtime_ingress.has_value() &&
                  !has_open_fanout(default_video_plan),
              "a Default-link encoded VideoSender fan-out must become one source pipeline");
      const auto tee_it =
          std::find_if(default_merged->nodes.begin(), default_merged->nodes.end(),
                       [](const auto& node) { return node->kind() == "EncodedVideoSenderTee"; });
      require(tee_it != default_merged->nodes.end() && tee_it + 1 != default_merged->nodes.end() &&
                  (*(tee_it + 1))->kind() == "SimaDecode" &&
                  default_merged->provenance.size() == default_merged->nodes.size(),
              "the encoded tee must sit between the RTSP source and SimaDecode");
      // Sender metrics and failures must stay attributed to the sender, not the generated FanOut.
      const auto sender_segment =
          std::find_if(default_video_plan.pipeline_segments.begin(),
                       default_video_plan.pipeline_segments.end(), [](const auto& segment) {
                         return segment.consumed_by_fused_realtime_ingress &&
                                !segment.nodes.empty() &&
                                segment.nodes.back()->kind() == "UdpOutput";
                       });
      require(sender_segment != default_video_plan.pipeline_segments.end() &&
                  default_merged->provenance[tee_it - default_merged->nodes.begin()].runtime_node ==
                      simaai::neat::runtime::attributed_runtime_node_for_segment_node(
                          *sender_segment, sender_segment->nodes.size() - 1U),
              "the encoded tee must be attributed to the VideoSender's UDP sink");
      // Export pairs node_ids with nodes; the prepended source must not take the decoder's id.
      const auto rendered_for = [&](std::size_t local) {
        return simaai::neat::runtime::rendered_node_index_for_segment_id(*default_merged, local);
      };
      bool ids_follow_provenance = !default_merged->node_ids.empty();
      for (std::size_t local = 0; local < default_merged->node_ids.size(); ++local) {
        const std::size_t rendered = rendered_for(local);
        ids_follow_provenance =
            ids_follow_provenance && rendered < default_merged->nodes.size() &&
            default_merged->provenance[rendered].runtime_node == default_merged->node_ids[local];
      }
      require(ids_follow_provenance &&
                  default_merged->nodes[rendered_for(0)]->kind() == "SimaDecode",
              "fused node ids must resolve to their own rendered nodes, not the prepended source");
      const auto topology = nlohmann::json::parse(
          simaai::neat::session_test::export_graph_topology_for_test(default_video_plan));
      const auto decoder_index =
          static_cast<std::size_t>(tee_it + 1 - default_merged->nodes.begin());
      const auto decoder_id = default_merged->provenance[decoder_index].runtime_node;
      for (const auto* view : {&topology, &topology.at("lowered_view")}) {
        std::set<std::string> exported_ids;
        bool found_decoder = false;
        for (const auto& node : view->at("nodes")) {
          require(exported_ids.insert(node.at("id").get<std::string>()).second,
                  "encoded tee export duplicated a runtime node identity");
          if (node.at("id") == "n" + std::to_string(decoder_id)) {
            require(
                node.at("kind") == "SimaDecode" && node.at("segment_local_index") == decoder_index,
                "encoded tee export assigned the source identity to the decoder: " + node.dump());
            found_decoder = true;
          }
        }
        require(found_decoder, "encoded tee export omitted the decoder identity");
      }
      const std::string tee_fragment = (*tee_it)->backend_fragment(3);
      const std::string main_queue_tail = " n3_encoded_tee. ! queue name=n3_encoded_tee_main_queue "
                                          "max-size-buffers=1 max-size-bytes=0 max-size-time=0";
      require(tee_fragment.rfind("tee name=n3_encoded_tee n3_encoded_tee. ! queue", 0) == 0 &&
                  tee_fragment.find("h264parse") != std::string::npos &&
                  tee_fragment.find("udpsink") != std::string::npos &&
                  tee_fragment.find("leaky") == std::string::npos &&
                  tee_fragment.size() > main_queue_tail.size() &&
                  tee_fragment.compare(tee_fragment.size() - main_queue_tail.size(),
                                       main_queue_tail.size(), main_queue_tail) == 0,
              "the encoded tee must render a terminal sender branch and a lossless main queue");
      const auto default_frames = default_video_plan.named_outputs.find("default_link_frames");
      require(default_frames != default_video_plan.named_outputs.end() &&
                  default_video_plan.output_endpoints.size() == 1U,
              "the merged pipeline must keep only the consumer Output endpoint");

      require(find_encoded_tee(compile_default_video_app(true, false)) == nullptr &&
                  has_open_fanout(compile_default_video_app(true, false)),
              "an async VideoSender must keep the Default-link FanOut");
      require(find_encoded_tee(compile_default_video_app(false, true)) == nullptr,
              "a stream id on the decoder link must keep the FanOut");

      // A sender on the decoded branch joins the same pipeline, so payloader names must differ.
      const auto decoded_sender_plan = compile_default_video_app(false, false, true);
      std::vector<std::string> merged_names;
      for (const auto& segment : decoded_sender_plan.pipeline_segments) {
        if (segment.consumed_by_fused_realtime_ingress) {
          continue;
        }
        for (std::size_t i = 0; i < segment.nodes.size(); ++i) {
          const auto names = segment.nodes[i]->element_names(static_cast<int>(i));
          merged_names.insert(merged_names.end(), names.begin(), names.end());
        }
      }
      std::sort(merged_names.begin(), merged_names.end());
      require(find_encoded_tee(decoded_sender_plan) != nullptr &&
                  std::count(merged_names.begin(), merged_names.end(), "pay0") == 1 &&
                  std::adjacent_find(merged_names.begin(), merged_names.end()) ==
                      merged_names.end(),
              "the encoded tee must not duplicate the decoded sender's payloader name");

      // A USB camera's JPEG split to SimaDecode and an MJPEG passthrough VideoSender joins
      // the same tee lowering: one pipeline, the capture buffer read in place by both branches.
      enum class UsbSender { Passthrough, RtpUdpSink, RtpUdpSinkAlone, Async };
      const jpeg_rtp_udp_sink_fixture::RestoreRegistry restore_registry;
      const auto compile_usb_video_app = [&](UsbSender sender_kind, bool decode_realtime,
                                             bool rtsp_mjpeg_source = false) {
        simaai::neat::UsbCameraInputOptions camera;
        camera.camera_name = "usb-camera-tee";
        camera.buffer_name = "usb_tee";
        simaai::neat::Graph source("usb_tee_source");
        if (rtsp_mjpeg_source) {
          simaai::neat::nodes::groups::RtspEncodedInputOptions rtsp;
          rtsp.url = "rtsp://example.test/mjpeg";
          rtsp.codec = simaai::neat::nodes::groups::RtspCodec::MJPEG;
          rtsp.insert_queue = false;
          rtsp.auto_caps_from_stream = false;
          source = simaai::neat::nodes::groups::RtspEncodedInput(rtsp);
        } else {
          source.add(simaai::neat::internal::uvc::camera_node(
              camera, {"/dev/video0", simaai::neat::FormatTag::NV12}));
        }
        simaai::neat::SimaDecodeOptions decode;
        decode.type = simaai::neat::SimaDecodeType::MJPEG;
        decode.out_format = simaai::neat::FormatTag::NV12;
        decode.dec_width = static_cast<int>(camera.width);
        decode.dec_height = static_cast<int>(camera.height);
        decode.dec_fps = static_cast<int>(camera.framerate_num);
        simaai::neat::Graph decoder("usb_tee_decode");
        decoder.add(simaai::neat::nodes::SimaDecode(decode));
        decoder.add(simaai::neat::nodes::Output("usb_tee_frames"));
        simaai::neat::Graph sender("usb_tee_sender");
        if (sender_kind == UsbSender::RtpUdpSink) {
          // [JpegParse, JpegRtpUdpSink]: the compiler also accepts a parser ahead of the sink.
          sender.add(simaai::neat::nodes::JpegParse());
          simaai::neat::internal::JpegRtpUdpSinkOptions sink;
          sink.host = "127.0.0.1";
          sink.port = 5600;
          sender.add(std::make_shared<simaai::neat::internal::JpegRtpUdpSink>(sink));
        } else {
          // VideoSender's MJPEG shape: [JpegRtpUdpSink] alone on a Scheduler with
          // neatjpegudpsink, jpegparse ! rtpjpegpay ! udpsink otherwise.
          jpeg_rtp_udp_sink_fixture::set_factory_present(sender_kind == UsbSender::RtpUdpSinkAlone);
          auto options = simaai::neat::nodes::groups::VideoSenderOptions::Passthrough(
              simaai::neat::nodes::groups::RtspCodec::MJPEG);
          options.host = "127.0.0.1";
          options.async = sender_kind == UsbSender::Async;
          sender = simaai::neat::nodes::groups::VideoSender(options);
        }
        simaai::neat::GraphLinkOptions decode_link;
        if (decode_realtime) {
          decode_link.policy = simaai::neat::GraphLinkPolicy::RealtimeLatestByStream;
        }
        // The usb_camera_input_e2e_test shape: a realtime (latest-frame) video link.
        simaai::neat::GraphLinkOptions video_link;
        video_link.policy = simaai::neat::GraphLinkPolicy::RealtimeLatestByStream;
        simaai::neat::Graph app("usb_encoded_video_app", outer_options);
        app.connect(source, decoder, decode_link);
        app.connect(source, sender, video_link);
        return simaai::neat::runtime::compile_public_graph(app, composed_run_options);
      };
      const auto single_open_segment = [](const auto& plan) {
        const simaai::neat::runtime::PipelineSegmentPlan* open = nullptr;
        std::size_t count = 0;
        for (const auto& segment : plan.pipeline_segments) {
          if (!segment.consumed_by_fused_realtime_ingress) {
            ++count;
            open = &segment;
          }
        }
        return count == 1U ? open : nullptr;
      };
      for (const auto sender_kind : {UsbSender::RtpUdpSink, UsbSender::RtpUdpSinkAlone}) {
        const bool parsed = sender_kind == UsbSender::RtpUdpSink;
        const std::string label =
            parsed ? "a [JpegParse, JpegRtpUdpSink] sender" : "a [JpegRtpUdpSink] sender";
        const auto usb_plan = compile_usb_video_app(sender_kind, false);
        const auto* usb_merged = single_open_segment(usb_plan);
        require(usb_merged != nullptr && usb_merged->boundary.source_like &&
                    usb_merged->input_edges.empty() &&
                    !usb_merged->fused_realtime_ingress.has_value() && !has_open_fanout(usb_plan),
                "a USB camera split to SimaDecode and " + label + " must become one pipeline");
        const auto usb_tee =
            std::find_if(usb_merged->nodes.begin(), usb_merged->nodes.end(),
                         [](const auto& node) { return node->kind() == "EncodedVideoSenderTee"; });
        require(usb_merged->nodes.size() == 4U &&
                    usb_merged->nodes[0]->kind() == "UsbCameraInput" &&
                    usb_tee == usb_merged->nodes.begin() + 1 &&
                    usb_merged->nodes[2]->kind() == "SimaDecode" &&
                    usb_merged->provenance.size() == usb_merged->nodes.size(),
                "the encoded tee must sit between the USB camera and SimaDecode (" + label + ")");
        require(!simaai::neat::runtime::segment_copies_encoded_input(*usb_merged) &&
                    usb_plan.named_outputs.count("usb_tee_frames") == 1U &&
                    usb_plan.output_endpoints.size() == 1U,
                "the fused USB pipeline must keep only the decoder Output and copy nothing");
        const std::string usb_tee_fragment = (*usb_tee)->backend_fragment(1);
        require(usb_tee_fragment.rfind("tee name=n1_encoded_tee n1_encoded_tee. ! queue "
                                       "name=n1_encoded_tee_sink_queue max-size-buffers=1 "
                                       "max-size-bytes=0 max-size-time=0 leaky=downstream",
                                       0) == 0 &&
                    (usb_tee_fragment.find("jpegparse name=n2000_jpegparse") !=
                     std::string::npos) == parsed &&
                    usb_tee_fragment.find(parsed ? "neatjpegudpsink name=n2001_jpegudp"
                                                 : "neatjpegudpsink name=n2000_jpegudp") !=
                        std::string::npos &&
                    usb_tee_fragment.find(" udpsink") == std::string::npos &&
                    usb_tee_fragment.find("enable-last-sample=false") != std::string::npos &&
                    usb_tee_fragment.find("pay0") == std::string::npos,
                "the realtime video link must render a leaky sink queue to the JPEG sender (" +
                    label + "): " + usb_tee_fragment);
        // The camera's caps carry width and height, so the sink is specialized before the
        // fusion and the fused branch parses nothing beyond an explicit JpegParse node.
        std::size_t jpegparse_count = 0;
        for (auto at = usb_tee_fragment.find("jpegparse name="); at != std::string::npos;
             at = usb_tee_fragment.find("jpegparse name=", at + 1)) {
          ++jpegparse_count;
        }
        require(jpegparse_count == (parsed ? 1U : 0U),
                "a sized camera input must fuse the bare neatjpegudpsink (" + label +
                    "): " + usb_tee_fragment);
        const auto usb_names = [&] {
          std::vector<std::string> names;
          for (std::size_t i = 0; i < usb_merged->nodes.size(); ++i) {
            const auto node_names = usb_merged->nodes[i]->element_names(static_cast<int>(i));
            names.insert(names.end(), node_names.begin(), node_names.end());
          }
          std::sort(names.begin(), names.end());
          return names;
        }();
        require(std::adjacent_find(usb_names.begin(), usb_names.end()) == usb_names.end(),
                "the fused USB pipeline must keep element names unique (" + label + ")");
        const std::string usb_pipeline =
            simaai::neat::build_pipeline_full(usb_merged->nodes, false, "mysink", false,
                                              simaai::neat::NameTransform{})
                .pipeline_string;
        std::size_t at = 0;
        for (const char* element :
             {"v4l2src", "neatcapturepool", "identity", "tee name=", parsed ? "jpegparse" : "tee",
              "neatjpegudpsink", "_main_queue", "neatdecoder", "appsink"}) {
          const auto found = usb_pipeline.find(element, at);
          require(found != std::string::npos, std::string("fused USB pipeline lacks ") + element +
                                                  " in order: " + usb_pipeline);
          at = found;
        }
        if (parsed) {
          std::cout << "[INFO] fused USB camera pipeline: " << usb_pipeline << "\n";
        }
      }
      // A latest-frame decode edge, an asynchronous UDP sink, and MJPEG from any source other
      // than a USB camera keep the segmented route (and the sender's egress copy).
      const auto stays_segmented = [&](const auto& plan) {
        return find_encoded_tee(plan) == nullptr && has_open_fanout(plan) &&
               std::any_of(plan.pipeline_segments.begin(), plan.pipeline_segments.end(),
                           [](const auto& segment) {
                             return !segment.consumed_by_fused_realtime_ingress &&
                                    simaai::neat::runtime::segment_copies_encoded_input(segment);
                           });
      };
      // The stock MJPEG VideoSender (jpegparse ! rtpjpegpay ! udpsink) reads the CMA slot
      // slower than its segmented copy, so it keeps the FanOut and the copy path.
      require(stays_segmented(compile_usb_video_app(UsbSender::Passthrough, false)),
              "the stock MJPEG VideoSender must keep the USB camera FanOut and its copy");
      require(stays_segmented(compile_usb_video_app(UsbSender::Passthrough, true)),
              "a RealtimeLatestByStream decode edge must keep the USB camera FanOut");
      // The sink's own copy decision is not modelled by this tree's copy predicate.
      const auto realtime_sink_plan = compile_usb_video_app(UsbSender::RtpUdpSink, true);
      require(find_encoded_tee(realtime_sink_plan) == nullptr &&
                  has_open_fanout(realtime_sink_plan),
              "a RealtimeLatestByStream decode edge must keep the FanOut before JpegRtpUdpSink");
      // Export describes the sink's UDP destination exactly as it describes UdpOutput's.
      const auto sink_topology = nlohmann::json::parse(
          simaai::neat::session_test::export_graph_topology_for_test(realtime_sink_plan));
      const nlohmann::json udp_sink = {
          {"kind", "udp"},
          {"uri", "udp://127.0.0.1:5600"},
          {"details", {{"host", "127.0.0.1"}, {"port", 5600}, {"sync", false}, {"async", false}}}};
      const auto& public_nodes = sink_topology.at("public_view").at("nodes");
      require(std::any_of(public_nodes.begin(), public_nodes.end(),
                          [&](const auto& node) {
                            return node.value("kind", "") == "JpegRtpUdpSink" &&
                                   node.value("sink", nlohmann::json()) == udp_sink;
                          }),
              "export must describe JpegRtpUdpSink as a udp sink: " + public_nodes.dump());
      require(stays_segmented(compile_usb_video_app(UsbSender::Async, false)),
              "an async MJPEG VideoSender must keep the USB camera FanOut");
      {
        simaai::neat::Graph app("usb_async_jpeg_rtp_udp_sink", outer_options);
        simaai::neat::UsbCameraInputOptions camera;
        camera.camera_name = "usb-camera-async-sink";
        camera.buffer_name = "usb_async_sink";
        simaai::neat::Graph source("usb_async_sink_source");
        source.add(simaai::neat::internal::uvc::camera_node(
            camera, {"/dev/video0", simaai::neat::FormatTag::NV12}));
        simaai::neat::SimaDecodeOptions decode;
        decode.type = simaai::neat::SimaDecodeType::MJPEG;
        decode.out_format = simaai::neat::FormatTag::NV12;
        decode.dec_width = static_cast<int>(camera.width);
        decode.dec_height = static_cast<int>(camera.height);
        decode.dec_fps = static_cast<int>(camera.framerate_num);
        simaai::neat::Graph decoder("usb_async_sink_decode");
        decoder.add(simaai::neat::nodes::SimaDecode(decode));
        decoder.add(simaai::neat::nodes::Output("usb_async_sink_frames"));
        simaai::neat::Graph sender("usb_async_sink_sender");
        sender.add(simaai::neat::nodes::JpegParse());
        simaai::neat::internal::JpegRtpUdpSinkOptions sink;
        sink.host = "127.0.0.1";
        sink.port = 5600;
        sink.async = true;
        sender.add(std::make_shared<simaai::neat::internal::JpegRtpUdpSink>(sink));
        app.connect(source, decoder);
        app.connect(source, sender);
        const auto plan = simaai::neat::runtime::compile_public_graph(app, composed_run_options);
        require(find_encoded_tee(plan) == nullptr && has_open_fanout(plan),
                "an async JpegRtpUdpSink must keep the USB camera FanOut");
      }
      require(stays_segmented(compile_usb_video_app(UsbSender::Passthrough, false, true)),
              "an MJPEG source other than UsbCameraInput must keep its FanOut");
      // Negative control: an H.264 RTSP source with an MJPEG sender is a codec mismatch.
      {
        simaai::neat::Graph app("h264_source_mjpeg_sender", outer_options);
        simaai::neat::nodes::groups::RtspEncodedInputOptions source_options;
        source_options.url = "rtsp://example.test/mismatch";
        source_options.insert_queue = false;
        source_options.auto_caps_from_stream = false;
        source_options.h264_fps = 20;
        source_options.h264_width = 1280;
        source_options.h264_height = 720;
        auto source = simaai::neat::nodes::groups::RtspEncodedInput(source_options);
        simaai::neat::Graph decoder("mismatch_decoder");
        decoder.add(simaai::neat::nodes::SimaDecode());
        decoder.add(simaai::neat::nodes::Output("mismatch_frames"));
        auto options = simaai::neat::nodes::groups::VideoSenderOptions::Passthrough(
            simaai::neat::nodes::groups::RtspCodec::MJPEG);
        options.host = "127.0.0.1";
        app.connect(source, decoder);
        app.connect(source, simaai::neat::nodes::groups::VideoSender(options));
        require(find_encoded_tee(simaai::neat::runtime::compile_public_graph(
                    app, composed_run_options)) == nullptr,
                "an MJPEG sender must not fuse onto an H.264 source");
      }

      // Kind-based recognition must preserve a customer-configured parser's
      // caps/header behavior exactly.
      simaai::neat::Graph custom_video_app("custom_encoded_video_fused_app", outer_options);
      auto custom_video_detector = make_composed_consumer_graph();
      for (int stream = 0; stream < 2; ++stream) {
        simaai::neat::nodes::groups::RtspEncodedInputOptions source_options;
        source_options.url = "rtsp://example.test/custom" + std::to_string(stream);
        source_options.insert_queue = false;
        source_options.auto_caps_from_stream = false;
        source_options.h264_fps = 20;
        source_options.h264_width = 1280;
        source_options.h264_height = 720;
        auto source = simaai::neat::nodes::groups::RtspEncodedInput(source_options);

        simaai::neat::Graph decoder("custom_decoder" + std::to_string(stream));
        simaai::neat::H264ParseOptions decoder_parser_options;
        decoder_parser_options.config_interval = -1;
        decoder.add(simaai::neat::nodes::H264Parse(decoder_parser_options));
        decoder.add(simaai::neat::nodes::SimaDecode());
        decoder.add(simaai::neat::nodes::Output("custom_detector_frame"));
        simaai::neat::GraphLinkOptions realtime;
        realtime.policy = simaai::neat::GraphLinkPolicy::RealtimeLatestByStream;
        realtime.stream_id = "custom_stream" + std::to_string(stream);
        custom_video_app.connect(source, decoder);
        custom_video_app.connect(decoder, custom_video_detector, realtime);

        simaai::neat::H264ParseOptions parser_options;
        parser_options.config_interval = 1;
        parser_options.enforce_caps = true;
        parser_options.alignment = simaai::neat::H264ParseOptions::Alignment::AU;
        parser_options.stream_format = simaai::neat::H264ParseOptions::StreamFormat::ByteStream;
        simaai::neat::Graph custom_sender("custom_sender" + std::to_string(stream));
        custom_sender.add(simaai::neat::nodes::H264Parse(parser_options));
        custom_sender.add(
            simaai::neat::nodes::H264Packetize(simaai::neat::H264Packetize::PayloadType(96),
                                               simaai::neat::H264Packetize::ConfigInterval(5)));
        simaai::neat::UdpOutputOptions udp_options;
        udp_options.port = 9200 + stream;
        custom_sender.add(simaai::neat::nodes::UdpOutput(udp_options));
        custom_video_app.connect(source, custom_sender);
      }
      const auto custom_video_plan =
          simaai::neat::runtime::compile_public_graph(custom_video_app, composed_run_options);
      const auto custom_video_fused = std::find_if(
          custom_video_plan.pipeline_segments.begin(), custom_video_plan.pipeline_segments.end(),
          [](const auto& segment) { return segment.fused_realtime_ingress.has_value(); });
      require(custom_video_fused != custom_video_plan.pipeline_segments.end(),
              "custom encoded VideoSender-shaped topology must remain eligible for fusion");
      for (const auto& branch : custom_video_fused->fused_realtime_ingress->branches) {
        require(branch.encoded_sink_nodes.size() == 3U &&
                    branch.encoded_sink_nodes.front()->kind() == "H264Parse",
                "fusion must preserve a custom encoded parser with distinct semantics");
        require(branch.encoded_split_node_index.has_value() &&
                    *branch.encoded_split_node_index + 1U < branch.nodes.size() &&
                    branch.nodes[*branch.encoded_split_node_index]->kind() == "H264Parse" &&
                    branch.nodes[*branch.encoded_split_node_index + 1U]->kind() == "SimaDecode",
                "fusion must tee before decoder-fragment preprocessing rather than moving the "
                "public fan-out boundary to SimaDecode");
      }

      int unsafe_stream_case = 0;
      for (const std::string& unsafe_stream_id :
           std::vector<std::string>{"camera,0", " camera0", "camera0 "}) {
        simaai::neat::Graph unsafe_stream_app(
            "unsafe_fused_stream_id_" + std::to_string(unsafe_stream_case), outer_options);
        auto unsafe_stream_detector = make_composed_consumer_graph();
        for (int stream = 0; stream < 2; ++stream) {
          simaai::neat::GraphLinkOptions link;
          link.policy = simaai::neat::GraphLinkPolicy::RealtimeLatestByStream;
          link.stream_id = stream == 0 ? unsafe_stream_id : "safe-camera1";
          unsafe_stream_app.connect(make_live_source_graph(500 + unsafe_stream_case * 2 + stream),
                                    unsafe_stream_detector, link);
        }
        const auto unsafe_stream_plan =
            simaai::neat::runtime::compile_public_graph(unsafe_stream_app, composed_run_options);
        require(std::none_of(
                    unsafe_stream_plan.pipeline_segments.begin(),
                    unsafe_stream_plan.pipeline_segments.end(),
                    [](const auto& segment) { return segment.fused_realtime_ingress.has_value(); }),
                "fusion must fall back instead of changing a CSV-unsafe stream id");
        require(std::any_of(unsafe_stream_plan.edges.begin(), unsafe_stream_plan.edges.end(),
                            [&](const auto& edge) { return edge.stream_id == unsafe_stream_id; }),
                "segmented fallback must preserve the exact public stream id");
        ++unsafe_stream_case;
      }

      const auto require_duplicate_stream_plan_falls_back = [&](const char* name,
                                                                const std::array<std::string, 2>&
                                                                    ids) {
        simaai::neat::Graph duplicate_stream_app(std::string("duplicate_fused_stream_id_") + name,
                                                 outer_options);
        auto duplicate_stream_detector = make_composed_consumer_graph();
        for (std::size_t stream = 0; stream < ids.size(); ++stream) {
          simaai::neat::GraphLinkOptions link;
          link.policy = simaai::neat::GraphLinkPolicy::RealtimeLatestByStream;
          link.stream_id = ids[stream];
          duplicate_stream_app.connect(make_live_source_graph(550 + static_cast<int>(stream)),
                                       duplicate_stream_detector, link);
        }
        const auto duplicate_stream_plan =
            simaai::neat::runtime::compile_public_graph(duplicate_stream_app, composed_run_options);
        require(std::none_of(
                    duplicate_stream_plan.pipeline_segments.begin(),
                    duplicate_stream_plan.pipeline_segments.end(),
                    [](const auto& segment) { return segment.fused_realtime_ingress.has_value(); }),
                std::string("fusion must decline duplicate effective stream ids: ") + name);
        require(
            std::none_of(duplicate_stream_plan.edges.begin(), duplicate_stream_plan.edges.end(),
                         [](const auto& edge) { return edge.consumed_by_fused_realtime_ingress; }),
            std::string("duplicate-id fallback must leave the segmented plan intact: ") + name);
        for (const std::string& configured_id : ids) {
          if (configured_id.empty()) {
            continue;
          }
          require(
              std::any_of(duplicate_stream_plan.edges.begin(), duplicate_stream_plan.edges.end(),
                          [&](const auto& edge) {
                            return edge.link_options.policy ==
                                       simaai::neat::GraphLinkPolicy::RealtimeLatestByStream &&
                                   edge.stream_id == configured_id;
                          }),
              std::string("segmented fallback must preserve the configured stream id: ") + name);
        }
      };
      require_duplicate_stream_plan_falls_back(
          "explicit_duplicate", std::array<std::string, 2>{"shared-camera", "shared-camera"});

      // Public composition assigns deterministic ids to otherwise unnamed
      // live fan-in edges. Rebuild the same topology with one edge explicitly
      // claiming the other edge's generated id and verify the compiled plan
      // stays segmented rather than collapsing the two branches.
      simaai::neat::Graph generated_id_baseline("generated_id_baseline", outer_options);
      auto generated_id_detector = make_composed_consumer_graph();
      for (int stream = 0; stream < 2; ++stream) {
        simaai::neat::GraphLinkOptions link;
        link.policy = simaai::neat::GraphLinkPolicy::RealtimeLatestByStream;
        generated_id_baseline.connect(make_live_source_graph(570 + stream), generated_id_detector,
                                      link);
      }
      const auto generated_id_plan =
          simaai::neat::runtime::compile_public_graph(generated_id_baseline, composed_run_options);
      const auto generated_id_fused = std::find_if(
          generated_id_plan.pipeline_segments.begin(), generated_id_plan.pipeline_segments.end(),
          [](const auto& segment) { return segment.fused_realtime_ingress.has_value(); });
      require(generated_id_fused != generated_id_plan.pipeline_segments.end() &&
                  generated_id_fused->fused_realtime_ingress->branches.size() == 2U,
              "unnamed live fan-in baseline must resolve two generated stream ids");
      const std::string generated_collision_id =
          generated_id_fused->fused_realtime_ingress->branches.front().stream_id;
      require_duplicate_stream_plan_falls_back(
          "explicit_generated_collision", std::array<std::string, 2>{generated_collision_id, ""});

      simaai::neat::Graph heterogeneous_caps_app("heterogeneous_caps_fallback", outer_options);
      auto heterogeneous_detector = make_composed_consumer_graph();
      for (int stream = 0; stream < 2; ++stream) {
        simaai::neat::GraphLinkOptions link;
        link.policy = simaai::neat::GraphLinkPolicy::RealtimeLatestByStream;
        link.stream_id = "heterogeneous_stream" + std::to_string(stream);
        heterogeneous_caps_app.connect(
            make_live_source_graph(600 + stream, 1280U, 720U, stream == 0 ? 20U : 10U),
            heterogeneous_detector, link);
      }
      const auto heterogeneous_caps_plan =
          simaai::neat::runtime::compile_public_graph(heterogeneous_caps_app, composed_run_options);
      require(std::none_of(
                  heterogeneous_caps_plan.pipeline_segments.begin(),
                  heterogeneous_caps_plan.pipeline_segments.end(),
                  [](const auto& segment) { return segment.fused_realtime_ingress.has_value(); }),
              "known heterogeneous branch framerates must fall back to segmented fan-in");
      require(
          std::none_of(heterogeneous_caps_plan.edges.begin(), heterogeneous_caps_plan.edges.end(),
                       [](const auto& edge) { return edge.consumed_by_fused_realtime_ingress; }),
          "caps fallback must not partially consume realtime edges");

      simaai::neat::Graph single_source_app("single_source_not_fused", outer_options);
      auto single_source = make_live_source_graph(99);
      auto single_detector = make_composed_consumer_graph();
      simaai::neat::GraphLinkOptions single_link;
      single_link.policy = simaai::neat::GraphLinkPolicy::RealtimeLatestByStream;
      single_link.max_inflight_per_stream = 1;
      single_source_app.connect(single_source, single_detector, single_link);
      const auto single_source_plan =
          simaai::neat::runtime::compile_public_graph(single_source_app, composed_run_options);
      for (const auto& segment : single_source_plan.pipeline_segments) {
        require(!segment.fused_realtime_ingress.has_value(),
                "automatic fusion must leave ineligible one-source topology unchanged");
      }

      simaai::neat::GraphOptions retired_runner_options;
      retired_runner_options.prepared_runner.mode = "dequant";
      bool retired_runner_rejected = false;
      try {
        (void)simaai::neat::session_build_apply_fast_path_options_to_fragment(
            "neatkernelrunner name=dequant", &retired_runner_options);
      } catch (const std::exception& error) {
        retired_runner_rejected = std::string(error.what()).find("retired") != std::string::npos;
      }
      require(retired_runner_rejected,
              "retired prepared-runner tuning must fail instead of silently changing execution");

      simaai::neat::GraphOptions synchronous;
      synchronous.processcvu.async = false;
      synchronous.processmla.async = false;
      const std::string synchronous_pipeline =
          simaai::neat::session_test::render_fused_realtime_consumer_pipeline_for_test(
              make_consumer_nodes(), synchronous);
      require(synchronous_pipeline.find("async=true") == std::string::npos,
              "explicit public synchronous options must not enable fused async stages");
      require(synchronous_pipeline.find("defer-output-invalidate=") == std::string::npos,
              "synchronous execution also uses consumer-owned access");
      synchronous.processmla.defer_output_invalidate = false;
      bool eager_rejected = false;
      try {
        (void)simaai::neat::session_test::render_fused_realtime_consumer_pipeline_for_test(
            make_consumer_nodes(), synchronous);
      } catch (const std::invalid_argument& error) {
        eager_rejected = std::string(error.what()).find("retired") != std::string::npos;
      }
      require(eager_rejected, "retired eager invalidation request must fail explicitly");
      simaai::neat::GraphOptions advanced_eager;
      advanced_eager.advanced_execution.defer_output_cache_sync = false;
      advanced_eager.resolve_advanced_execution();
      bool advanced_rejected = false;
      try {
        (void)simaai::neat::session_build_apply_fast_path_options_to_fragment("identity",
                                                                              &advanced_eager);
      } catch (const std::invalid_argument& error) {
        const std::string message = error.what();
        advanced_rejected =
            message.find("advanced_execution.defer_output_cache_sync=false") != std::string::npos &&
            message.find("Tensor/GstMemory mapping") != std::string::npos;
      }
      require(advanced_rejected, "advanced facade must name the safe CPU mapping replacement");

      const std::string clamped_sync_pipeline = simaai::neat::session_build_clamp_sync_pipeline(
          "neatprocessmla name=sync_mla num-buffers=8 ! "
          "neatobjectdecode name=sync_boxdecode num-buffers=8 ! fakesink",
          3);
      require_contains(clamped_sync_pipeline, "neatobjectdecode name=sync_boxdecode num-buffers=3",
                       "synchronous pool override must reach the canonical decoder");
    }));
