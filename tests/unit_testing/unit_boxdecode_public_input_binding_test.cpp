#include "gst/GstInit.h"
#include "nodes/common/Output.h"
#include "nodes/io/Input.h"
#include "nodes/sima/SimaBoxDecode.h"
#include "pipeline/internal/TensorBufferEnvelope.h"
#include "pipeline/internal/contract/ContractCompiler.h"
#include "pipeline/internal/sima/ContractRender.h"
#include "pipeline/internal/sima/StageMemoryPolicy.h"
#include "pipeline/internal/sima/StageRecipePreparation.h"
#include "../support/public_tensor_view_fixture.h"

#include <gst/gst.h>
#include <gstsimaaitensorbuffer_meta.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <variant>
#include <vector>

namespace {
using namespace simaai::neat;
namespace pi = simaai::neat::pipeline_internal;
namespace ps = simaai::neat::pipeline_internal::sima;
namespace client = simaai::scheduler::client;
namespace transport = simaai::gst;
using sima_test::Fixture;
using sima_test::fixture;
using sima_test::Packing;

void require(bool condition, const std::string& message) {
  if (!condition)
    throw std::runtime_error(message);
}

std::string errors(const ps::ManifestBuildDiagnostics& diagnostics) {
  std::string result;
  for (const auto& error : diagnostics.errors)
    result += error + "\n";
  return result;
}

ps::SimaPluginStaticManifest compile(const Sample& sample) {
  ContractCompileInput input;
  input.ingress.ingress_sample = sample;
  const std::vector<std::shared_ptr<Node>> nodes{
      nodes::Input(),
      nodes::SimaBoxDecode(BoxDecodeType::YoloV8, .5, .5, 4, "decode", 64, 64, 64, 64,
                           BoxDecodeTypeOption::InterleavedByHead),
      nodes::Output()};
  ps::ManifestBuildDiagnostics diagnostics;
  const auto compiled = compile_node_contracts(nodes, input, &diagnostics);
  require(compiled.fully_renderable && diagnostics.errors.empty(),
          "BoxDecode compile: " + errors(diagnostics));
  auto manifest = render_manifest_from_compiled_contracts(compiled, input, &diagnostics);
  require(manifest.has_value() && diagnostics.errors.empty(),
          "BoxDecode render: " + errors(diagnostics));
  if (const auto error = ps::prepare_kernel_stage_recipes(&*manifest, std::nullopt, {}, {}, {}))
    throw std::runtime_error("BoxDecode recipe: " + error->message);
  ps::finalize_pipeline_storage(*manifest);
  require(manifest->stages.size() == 1 && manifest->stages.front().frame_layout,
          "standalone BoxDecode lost its finalized frame layout");
  return std::move(*manifest);
}

void check(const Fixture& fixture) {
  std::string error;
  const auto envelope = pi::sample_to_gst_envelope_holder(fixture.sample, &error);
  require(bool(envelope), "public envelope: " + error);
  auto* buffer = gst_sample_get_buffer(static_cast<GstSample*>(envelope.get()));
  require(gst_buffer_n_memory(buffer) == fixture.capacity.size(),
          "public envelope changed the expected allocation count");
  for (std::size_t i = 0; i < fixture.capacity.size(); ++i)
    require(gst_memory_get_sizes(gst_buffer_peek_memory(buffer, i), nullptr, nullptr) ==
                fixture.capacity[i],
            "public envelope changed the expected carrier capacity");

  const auto manifest = compile(fixture.sample);
  const auto& inputs = manifest.stages.front().frame_layout->inputs;
  require(inputs.size() == fixture.memory.size(), "BoxDecode lost a head input");
  for (std::size_t i = 0; i < inputs.size(); ++i) {
    // The public envelope uses tensor-position bindings. The compiled BoxDecode
    // contract has already resolved those into memory-coordinate carriers.
    transport::TensorBufferPhysicalBinding binding;
    require(transport::tensor_buffer_physical_binding_at(buffer, i, &binding, &error),
            "public binding: " + error);
    require(binding.memory_index == static_cast<int>(fixture.memory[i]) &&
                binding.byte_offset == fixture.offset[i] &&
                binding.size_bytes == fixture.capacity[fixture.memory[i]] - fixture.offset[i],
            "public tensor binding does not describe its actual view");
    const auto* source = std::get_if<client::DirectMemory>(&inputs[i].source);
    require(source && source->pad == 0 && source->memory_index == fixture.memory[i] &&
                source->byte_offset == 0 &&
                source->size_bytes == fixture.capacity[fixture.memory[i]] &&
                inputs[i].view_offset == fixture.offset[i],
            "BoxDecode relabeled a resolved memory span as a tensor binding or changed its view");
  }
}

void owned_materialization() {
  auto copied = fixture(Packing::Shared, 64);
  copied.capacity = copied.bytes;
  for (std::size_t i = 0; i < copied.sample.tensors.size(); ++i) {
    auto& tensor = copied.sample.tensors[i];
    tensor = tensor.clone();
    require(tensor.storage->kind == StorageKind::CpuOwned && tensor.byte_offset == 0 &&
                tensor.route.physical_byte_offset == 0,
            "owned fixture must retain producer lineage but not producer storage offsets");
    // The route keeps the producer offset on purpose; the binding must come from current storage.
    tensor.route.physical_byte_offset = static_cast<std::int64_t>(copied.offset[i]);
    copied.memory[i] = i;
    copied.offset[i] = 0;
  }
  copied.sample.owned = true;
  check(copied);
}
} // namespace

int main() {
  try {
    simaai::neat::gst_init_once();
    require(transport::tensor_buffer_register_meta(), "TensorBuffer metadata registration failed");
    // Cold contract preparation only: no Graph/Model, DMA allocation, provider
    // frame binding or numerical submission. No Scheduler predicate is copied.
    for (const auto packing : {Packing::Separate, Packing::Shared, Packing::TwoGroups})
      for (const std::size_t prefix : {0U, 64U})
        check(fixture(packing, prefix));
    owned_materialization();
    std::cout << "BoxDecode public-input carrier coordinates PASS (cold contracts only)\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
