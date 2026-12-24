// The Dataflow plan of every kernel Node that a program can put into a Graph itself, from the
// description the Node's contract records: no device, no model package. A Node is one row of the
// table in main(): its kernels, and how many tensors it reads and publishes. What the planner owes
// each of them is checked for all alike (check_ports): it knows no Node and no kernel by name.

#include "nodes/common/Output.h"
#include "nodes/io/Input.h"
#include "neat/nodes.h"
#include "pipeline/internal/DataflowNotCarried.h"
#include "pipeline/internal/sima/KernelStageRecipe.h"
#include "pipeline/internal/sima/SimaPluginStaticManifest.h"
#include "pipeline/runtime/DataflowModelRoute.h"
#include "pipeline/runtime/DataflowRoutePlan.h"
#include "support/bevfusion_kernel_reference.h"
#include "test_main.h"
#include "test_utils.h"

#include <algorithm>
#include <functional>
#include <iostream>
#include <memory>
#include <numeric>
#include <string>
#include <vector>

namespace {

using namespace simaai::neat;
namespace ref = bevfusion_test::reference;
namespace si = pipeline_internal::sima;
using Shape = std::vector<std::int64_t>;
using View = runtime::DataflowModelStage::View;

// A zero tensor named `name`; `layout` where the Node asks for one.
template <class T>
Tensor zeros(const char* name, const Shape& shape, TensorLayout layout = TensorLayout::Unknown) {
  const auto count =
      std::accumulate(shape.begin(), shape.end(), std::int64_t{1}, std::multiplies<>());
  Tensor t = Tensor::from_vector(std::vector<T>(static_cast<std::size_t>(count)), shape,
                                 TensorMemory::CPU);
  t.route.name = name;
  t.layout = layout;
  return t;
}

Tensor image(const char* name) {
  Tensor t = zeros<std::uint8_t>(name, {1, 48, 64}, TensorLayout::HW);
  t.axis_semantics = {TensorAxisSemantic::N, TensorAxisSemantic::H, TensorAxisSemantic::W};
  return t;
}

si::SimaPluginStaticManifest manifest_of(const std::shared_ptr<Node>& node,
                                         const TensorList& seed) {
  InputOptions in;
  in.payload_type = PayloadType::Tensor;
  pipeline_internal::DataflowNotCarried why;
  auto manifest = runtime::dataflow_model_manifest({nodes::Input(in), node, nodes::Output()}, {},
                                                   &why, nullptr, sample_from_tensors(seed));
  require(manifest.has_value(), pipeline_internal::dataflow_not_carried_sentence(why));
  return *manifest;
}

std::shared_ptr<const runtime::DataflowModelRoute>
plan(const si::SimaPluginStaticManifest& manifest, const TensorList& seed, std::string& refusal) {
  pipeline_internal::DataflowNotCarried why;
  auto route = runtime::plan_dataflow_route_stages(manifest, {}, seed, {}, &why);
  refusal = route ? "" : pipeline_internal::dataflow_not_carried_sentence(why);
  return route;
}

// Every tensor of a packed side at a multiple of 64 bytes and inside the port; written ones apart.
void check_side(const std::vector<View>& side, std::uint64_t port, bool written,
                const std::string& what) {
  for (std::size_t i = 0; i < side.size(); ++i) {
    require(side[i].offset % 64U == 0U && side[i].bytes > 0U &&
                side[i].offset + side[i].bytes <= port,
            what + ": a kernel's tensor outside its place");
    for (std::size_t j = 0; written && j < i; ++j) {
      require(side[i].offset >= side[j].offset + side[j].bytes ||
                  side[j].offset >= side[i].offset + side[i].bytes,
              what + ": two kernels' tensors share bytes");
    }
  }
}

struct Expected {
  std::string kernels; ///< the kernels' operations, in order
  std::size_t published = 0;
  std::string label; ///< the pulled Sample's stream_label
};

void carried(const std::string& name, const std::shared_ptr<Node>& node, const TensorList& seed,
             const Expected& expected) {
  std::string refusal;
  const si::SimaPluginStaticManifest manifest = manifest_of(node, seed);
  const auto route = plan(manifest, seed, refusal);
  require(route != nullptr, name + ": " + refusal);
  require(route->stages.size() == 1U, name + ": one operator");
  const runtime::DataflowModelStage& stage = route->stages.front();
  const auto& kernel = std::get<runtime::DataflowModelStage::Kernel>(stage.kind);
  const si::KernelStageRecipe& recipe = *manifest.stages.front().native_kernel;
  std::string kernels;
  for (const auto& request : recipe.requests) {
    kernels += (kernels.empty() ? "" : ", ") + request.operation;
  }
  require(kernels == expected.kernels && kernel.made.size() == recipe.members.size(),
          name + ": its kernels are " + kernels);
  // The pushed tensors, in the order the program pushes them, each whole and apart.
  if (route->inputs.empty()) {
    require(seed.size() == 1U && route->input_bytes == seed.front().dense_bytes_tight(),
            name + ": one tensor is the port");
  } else {
    require(route->inputs.size() == seed.size(), name + ": every input tensor has a place");
    std::size_t end = 0;
    for (std::size_t i = 0; i < seed.size(); ++i) {
      const auto& input = route->inputs[i];
      require(input.name == seed[i].route.name && input.dtype == seed[i].dtype &&
                  input.shape == seed[i].shape && input.bytes == seed[i].dense_bytes_tight() &&
                  input.offset >= end && input.offset % 64U == 0U,
              name + ": input " + std::to_string(i));
      end = input.offset + input.bytes;
    }
    require(route->constants.bytes == recipe.constant_data &&
                (recipe.constant_data.empty() || route->constants.offset >= end) &&
                route->constants.offset + route->constants.bytes.size() <= route->input_bytes,
            name + ": the constants lie behind the tensors");
  }
  check_side(kernel.packed_inputs, stage.input_bytes, false, name);
  check_side(kernel.packed_outputs, stage.output_bytes, true, name);
  // The published tensors: the stage's, in its order, each inside the one message.
  std::vector<const runtime::DataflowPulledTensor*> published{&route->output};
  for (const auto& more : route->output.more) {
    published.push_back(&more);
  }
  require(published.size() == expected.published && route->output.sample_label == expected.label,
          name + ": published tensors, named " + route->output.sample_label);
  for (std::size_t i = 0; i < published.size(); ++i) {
    const auto& out = manifest.stages.front().logical_outputs.at(i);
    require(published[i]->route.name == out.logical_name && published[i]->shape == out.shape &&
                published[i]->size_bytes == out.size_bytes && published[i]->byte_offset % 64 == 0 &&
                static_cast<std::uint64_t>(published[i]->byte_offset) + out.size_bytes <=
                    stage.output_bytes,
            name + ": published tensor " + std::to_string(i));
  }
  std::cout << "[carried] " << name << ": " << route->text << "\n";
}

void every_node() {
  for (const SimaKernelTarget target : {SimaKernelTarget::CPU, SimaKernelTarget::DSP}) {
    const std::string on = target == SimaKernelTarget::CPU ? " on the A65" : " on the EV74";
    const auto c = ref::voxelize_case(target);
    const auto points = static_cast<std::int64_t>(c.points.size() / 4U);
    carried("SimaVoxelize" + on, nodes::SimaVoxelize(c.options),
            {zeros<float>("points", {points, 4}), zeros<std::int32_t>("point_count", {1})},
            {"voxelize", 3U, "decorated"});
  }
  for (const bool detect : {false, true}) {
    TrackKLTOptions klt;
    klt.width = 64;
    klt.height = 48;
    klt.num_points = 20;
    klt.detect_new_features = detect;
    carried(detect ? "TrackKLT, new features" : "TrackKLT", nodes::TrackKLT(klt),
            {image("prev_image"), image("cur_image"),
             zeros<std::int32_t>("input_points", {1, 20, 2}, TensorLayout::HW)},
            {detect ? "tracker, fast" : "tracker", detect ? 3U : 2U, "output_points"});
  }
}

} // namespace

int main() {
  return sima_test::run_test("unit_dataflow_node_plan_test", [] { every_node(); });
}
