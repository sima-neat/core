#include "nodes/groups/internal/VideoSenderRawIngress.h"

#include "builder/internal/ElementNames.h"
#include "builder/internal/InputSpecSpecialization.h"

#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace simaai::neat::nodes::groups::internal {
namespace {

enum class IngressVariant {
  ConvertToNv12,
  DirectNv12,
};

bool certainty_is_stable(SpecCertainty certainty) {
  return certainty == SpecCertainty::Derived || certainty == SpecCertainty::Authoritative;
}

class VideoSenderRawIngressNode final : public Node,
                                        public SerializedElementNames,
                                        public OutputSpecProvider,
                                        public simaai::neat::internal::InputSpecSpecializer {
public:
  explicit VideoSenderRawIngressNode(VideoSenderRawIngressConfig config,
                                     IngressVariant variant = IngressVariant::ConvertToNv12)
      : config_(std::move(config)), variant_(variant) {
    const bool automatic = config_.width == 0 && config_.height == 0;
    const bool fixed = config_.width > 0 && config_.width % 2 == 0 && config_.height > 0 &&
                       config_.height % 2 == 0;
    if ((!automatic && !fixed) || config_.fps <= 0 || config_.fps_den <= 0) {
      throw std::invalid_argument("Encoder input requires automatic dimensions or even dimensions "
                                  "and positive fps and fps_den");
    }
    if (!config_.fallback_element_names.empty() && config_.fallback_element_names.size() != 3U) {
      throw std::invalid_argument(
          "VideoSenderRawIngress requires exactly three persisted fallback element names");
    }
  }

  std::string kind() const override {
    // Connected describe_backend() reports Node kinds, so include the selected
    // materialization while retaining one semantic Node in either variant.
    return std::string(variant_ == IngressVariant::DirectNv12
                           ? kVideoSenderRawIngressDirectKind
                           : kVideoSenderRawIngressMaterializeKind);
  }

  NodeCapsBehavior caps_behavior() const override {
    return NodeCapsBehavior::Dynamic;
  }

  MemoryContract memory_contract() const override {
    return variant_ == IngressVariant::DirectNv12 ? MemoryContract::PreferDeviceZeroCopy
                                                  : MemoryContract::AllowEitherButReport;
  }

  std::string backend_fragment(int node_index) const override {
    const auto names = fallback_element_names(node_index);
    std::ostringstream geometry;
    if (caps_width_ > 0 && caps_height_ > 0) {
      geometry << ",width=" << caps_width_ << ",height=" << caps_height_;
    }
    geometry << ",framerate=" << config_.fps << "/" << config_.fps_den;
    const std::string caps = "video/x-raw,format=NV12" + geometry.str();
    const std::string direct_property = config_.require_direct ? " require-direct=true" : "";

    if (variant_ == IngressVariant::DirectNv12) {
      return "neatencoderinput name=" + names[1] + direct_property +
             " ! capsfilter name=" + names[2] + " caps=\"" + caps + "\"";
    }

    const std::string input_caps = "video/x-raw" + geometry.str();
    return "capsfilter name=" + names[0] + " caps=\"" + input_caps +
           "\" ! neatencoderinput name=" + names[1] + direct_property +
           " ! capsfilter name=" + names[2] + " caps=\"" + caps + "\"";
  }

  std::vector<std::string> element_names(int node_index) const override {
    const auto names = fallback_element_names(node_index);
    if (variant_ == IngressVariant::DirectNv12) {
      // Both variants retain the serialized converter/caps names. Compatible
      // producer DMA passes through the ingress element without a copy.
      return {names[1], names[2]};
    }
    return names;
  }

  OutputSpec output_spec(const OutputSpec& input) const override {
    OutputSpec out = input;
    out.payload_type = PayloadType::Image;
    out.media_type = "video/x-raw";
    out.format = "NV12";
    if (config_.width > 0 && config_.height > 0) {
      out.width = config_.width;
      out.height = config_.height;
      out.certainty = SpecCertainty::Derived;
    }
    out.fps_num = config_.fps;
    out.fps_den = config_.fps_den;
    out.layout = "Planar";
    out.dtype = "UInt8";
    out.memory = "SimaAI";
    out.depth = -1;
    out.byte_size = 0;
    out.note = variant_ == IngressVariant::DirectNv12
                   ? "VideoSender raw ingress (direct NV12)"
                   : "VideoSender raw ingress (converted to NV12)";
    out.byte_size = expected_byte_size(out);
    return out;
  }

  std::shared_ptr<Node> specialize_for_input(
      const OutputSpec& input,
      const simaai::neat::internal::InputSpecSpecializationContext& context) const override {
    const bool layout_aware = context.capability(kNeatEncoderInputLayoutAwareCapability);
    const bool direct = can_encode_nv12_direct(input, layout_aware);
    if (config_.require_direct && input.media_type == "video/x-raw" && input.format != "NV12")
      throw std::invalid_argument(
          "Strict encoder ingress requires EncoderNv12 output from ColorConvert");
    if (config_.require_direct && input.fps_num > 0 &&
        (input.fps_den <= 0 || std::int64_t(input.fps_num) * config_.fps_den !=
                                   std::int64_t(config_.fps) * input.fps_den))
      throw std::invalid_argument(
          "Strict encoder ingress requires an input frame rate equal to "
          "the encoder's fps/fps_den (input " +
          std::to_string(input.fps_num) + "/" + std::to_string(input.fps_den) + ", encoder " +
          std::to_string(config_.fps) + "/" + std::to_string(config_.fps_den) + ")");
    auto node = std::make_shared<VideoSenderRawIngressNode>(
        config_, direct ? IngressVariant::DirectNv12 : IngressVariant::ConvertToNv12);
    // Fixed peer caps let the encoder prepare size and fractional rate together.
    // Keep inferred geometry out of the saved configuration and future builds.
    if (config_.width == 0 && certainty_is_stable(input.certainty) &&
        input.media_type == "video/x-raw" && input.has_shape() && input.width % 2 == 0 &&
        input.height % 2 == 0) {
      node->caps_width_ = input.width;
      node->caps_height_ = input.height;
    }
    return node;
  }

  const VideoSenderRawIngressConfig& config() const {
    return config_;
  }

private:
  std::vector<std::string> fallback_element_names(int node_index) const {
    if (!config_.fallback_element_names.empty()) {
      return config_.fallback_element_names;
    }
    const std::string prefix = "n" + std::to_string(node_index);
    return {prefix + "_raw_input_caps", prefix + "_videoconvert", prefix + "_nv12_caps"};
  }

  VideoSenderRawIngressConfig config_;
  IngressVariant variant_;
  int caps_width_ = config_.width;
  int caps_height_ = config_.height;
};

} // namespace

bool can_encode_nv12_direct(const OutputSpec& input, bool simaai_layout_aware) {
  if (!certainty_is_stable(input.certainty) || input.media_type != "video/x-raw" ||
      input.format != "NV12") {
    return false;
  }

  // Memory-domain evidence selects the semantic route. The explicit ingress
  // element checks the actual DMA allocation/layout before preserving it.
  return input.memory == "SimaAI" && simaai_layout_aware;
}

std::shared_ptr<Node> VideoSenderRawIngress(int width, int height, int fps) {
  return VideoSenderRawIngress(VideoSenderRawIngressConfig{
      .width = width,
      .height = height,
      .fps = fps,
      .fallback_element_names = {},
  });
}

std::shared_ptr<Node> VideoSenderRawIngress(VideoSenderRawIngressConfig config) {
  return std::make_shared<VideoSenderRawIngressNode>(std::move(config));
}

std::optional<VideoSenderRawIngressConfig> video_sender_raw_ingress_config(const Node& node) {
  const auto* ingress = dynamic_cast<const VideoSenderRawIngressNode*>(&node);
  if (!ingress) {
    return std::nullopt;
  }
  return ingress->config();
}

} // namespace simaai::neat::nodes::groups::internal
