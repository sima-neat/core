#include "genai/internal/VisionLanguageActionNodeFactory.h"

#include "genai/VisionLanguageActionModel.h"
#include "graph/StageExecutor.h"
#include "graph/nodes/StageNode.h"
#include "pipeline/GraphOptions.h"
#include "pipeline/TensorCore.h"

#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace simaai::neat::genai::nodes {
namespace {

constexpr const char* kImagesPort = "images";
constexpr const char* kStatePort = "state";
constexpr const char* kInstructionPort = "instruction";
constexpr const char* kActionsPort = "actions";
constexpr const char* kErrorPort = "error";

OutputSpec tensor_spec(const char* format, const char* dtype, const char* layout,
                       const char* note) {
  OutputSpec spec;
  spec.media_type = "application/vnd.simaai.tensor";
  spec.format = format;
  spec.dtype = dtype;
  spec.layout = layout;
  spec.memory = "SystemMemory";
  spec.certainty = SpecCertainty::Derived;
  spec.note = note;
  return spec;
}

OutputSpec images_spec() {
  OutputSpec spec = tensor_spec("RGB", "UInt8", "HWC", "uint8 HWC RGB image tensors");
  spec.media_type = "video/x-raw";
  return spec;
}

OutputSpec text_spec() {
  return tensor_spec("TEXT", "UInt8", "Unknown", "UTF-8 text tensor");
}

Sample with_source_timing(Sample out, const char* port_name, const Sample& source) {
  out.frame_id = source.frame_id;
  out.stream_id = source.stream_id;
  out.pts_ns = source.pts_ns;
  out.duration_ns = source.duration_ns;
  out.port_name = port_name;
  out.stream_label = port_name;
  return out;
}

TensorList sample_tensors(const Sample& sample, const char* context) {
  if (sample.kind == SampleKind::Tensor && sample.tensor.has_value())
    return {*sample.tensor};
  if (sample.kind == SampleKind::TensorSet && !sample.tensors.empty())
    return sample.tensors;
  throw std::runtime_error(std::string(context) + " must be a Tensor or a non-empty TensorSet");
}

// A state sample runs the policy with the latest images and instruction. The images are kept as
// they arrived, without a copy and without an age check.
class VisionLanguageActionExecutor final : public graph::StageExecutor {
public:
  explicit VisionLanguageActionExecutor(std::shared_ptr<VisionLanguageActionModel> model)
      : model_(std::move(model)) {}

  void set_ports(const graph::StagePorts& ports) override {
    images_port_ = ports.in_port(kImagesPort);
    state_port_ = ports.in_port(kStatePort);
    instruction_port_ = ports.in_port(kInstructionPort);
    actions_port_ = ports.out_port(kActionsPort);
    error_port_ = ports.out_port(kErrorPort);
  }

  void set_emitter(graph::StageEmitter* emitter) override {
    emitter_ = emitter;
  }

  void on_input(graph::StageMsg&& msg, std::vector<graph::StageOutMsg>& out) override {
    try {
      if (msg.in_port == images_port_) {
        request_.images =
            ImageList(sample_tensors(msg.sample, "GenAI VisionLanguageAction images"));
      } else if (msg.in_port == instruction_port_) {
        const TensorList text =
            sample_tensors(msg.sample, "GenAI VisionLanguageAction instruction");
        if (text.size() != 1U)
          throw std::runtime_error("GenAI VisionLanguageAction instruction must be one tensor");
        request_.instruction = text.front().to_text();
      } else if (msg.in_port == state_port_) {
        if (request_.images.empty())
          throw std::runtime_error("GenAI VisionLanguageAction received state before any images");
        request_.state = sample_tensors(msg.sample, "GenAI VisionLanguageAction state");
        ActionResult result = model_->run(request_);
        emit(actions_port_,
             with_source_timing(make_tensor_sample(kActionsPort, std::move(result.actions.front())),
                                kActionsPort, msg.sample),
             out);
      } else {
        throw std::runtime_error("GenAI VisionLanguageAction input arrived on an unknown port");
      }
    } catch (const std::exception& e) {
      emit(error_port_,
           with_source_timing(make_tensor_sample(kErrorPort, Tensor::from_text(e.what())),
                              kErrorPort, msg.sample),
           out);
    }
  }

private:
  void emit(graph::PortId port, Sample sample, std::vector<graph::StageOutMsg>& out) {
    graph::StageOutMsg msg{.out_port = port, .sample = std::move(sample)};
    if (emitter_ != nullptr) {
      (void)emitter_->emit(std::move(msg));
      return;
    }
    out.push_back(std::move(msg));
  }

  std::shared_ptr<VisionLanguageActionModel> model_;
  ActionRequest request_;
  graph::StageEmitter* emitter_ = nullptr;
  graph::PortId images_port_ = graph::kInvalidPort;
  graph::PortId state_port_ = graph::kInvalidPort;
  graph::PortId instruction_port_ = graph::kInvalidPort;
  graph::PortId actions_port_ = graph::kInvalidPort;
  graph::PortId error_port_ = graph::kInvalidPort;
};

} // namespace

std::shared_ptr<graph::Node> VisionLanguageAction(std::shared_ptr<VisionLanguageActionModel> model,
                                                  std::string label) {
  if (!model) {
    throw std::invalid_argument("genai::nodes::VisionLanguageAction requires a non-null model");
  }

  std::vector<graph::PortDesc> inputs = {
      graph::PortDesc{.name = kImagesPort, .spec = images_spec()},
      graph::PortDesc{.name = kStatePort,
                      .spec = tensor_spec("STATE", "Float32", "Unknown", "float32 robot state")},
      graph::PortDesc{.name = kInstructionPort, .spec = text_spec()},
  };
  std::vector<graph::PortDesc> outputs = {
      graph::PortDesc{.name = kActionsPort,
                      .spec = tensor_spec("ACTIONS", "Float32", "Unknown",
                                          "float32 action chunk [horizon, action_dim]")},
      graph::PortDesc{.name = kErrorPort, .spec = text_spec()},
  };
  graph::nodes::StageNode::StageExecutorFactory factory = [model = std::move(model)] {
    return std::make_unique<VisionLanguageActionExecutor>(model);
  };
  return std::make_shared<graph::nodes::StageNode>("GenAIVisionLanguageAction", std::move(factory),
                                                   std::move(inputs), std::move(outputs),
                                                   std::move(label));
}

} // namespace simaai::neat::genai::nodes
