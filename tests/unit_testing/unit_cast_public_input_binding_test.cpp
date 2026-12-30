#include "gst/GstInit.h"
#include "nodes/common/Output.h"
#include "nodes/io/Input.h"
#include "nodes/sima/Cast.h"
#include "pipeline/internal/TensorBufferEnvelope.h"
#include "pipeline/internal/TensorMath.h"
#include "pipeline/internal/contract/ContractCompiler.h"
#include "pipeline/internal/sima/ContractRender.h"
#include "pipeline/internal/sima/KernelStageRecipe.h"
#include "pipeline/internal/sima/StageMemoryPolicy.h"
#include "pipeline/internal/sima/StageRecipePreparation.h"
#include "pipeline/runtime/RunInternal.h"
#include "../support/public_tensor_view_fixture.h"

#include <gst/gst.h>
#include <gstsimaaitensorbuffer_meta.h>
#include <simaai/scheduler/client/frame_layout.h>
#include <simaai/scheduler/client/stage.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <memory>
#include <numeric>
#include <set>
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
using sima_test::fixture;
using sima_test::Packing;

using Bytes = std::vector<std::uint8_t>;
using Strides = std::vector<std::int64_t>;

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

std::vector<std::shared_ptr<Node>> cast_nodes() {
  return {nodes::Input(), nodes::Cast(CastOptions{.direction = CastDirection::Fp32ToBf16}),
          nodes::Output()};
}

ContractCompileInput compile_input(const Sample& sample, bool copy_input) {
  ContractCompileInput input;
  input.ingress.ingress_sample = sample;
  input.ingress.copy_input = copy_input;
  input.processcvu_requested_run_target = "A65";
  return input;
}

struct Compiled {
  CompiledRuntimeContract runtime;
  ps::SimaPluginStaticManifest manifest;
};

Compiled compile(const Sample& sample, bool copy_input) {
  const auto input = compile_input(sample, copy_input);
  ps::ManifestBuildDiagnostics diagnostics;
  const auto compiled = compile_node_contracts(cast_nodes(), input, &diagnostics);
  require(diagnostics.errors.empty() && compiled.stages.size() == 1 &&
              compiled.stages.front().transport.has_value(),
          "Cast compile: " + errors(diagnostics));
  auto manifest = render_manifest_from_compiled_contracts(compiled, input, &diagnostics);
  require(manifest.has_value() && diagnostics.errors.empty(),
          "Cast render: " + errors(diagnostics));
  if (const auto error = ps::prepare_kernel_stage_recipes(&*manifest, std::nullopt, {}, {}, {}))
    throw std::runtime_error("Cast recipe: " + error->field + ": " + error->message);
  ps::finalize_pipeline_storage(*manifest);
  if (const auto error = ps::finalize_stage_publications(&*manifest))
    throw std::runtime_error("Cast publication: " + error->field + ": " + error->message);
  require(manifest->stages.size() == 1 && manifest->stages.front().frame_layout &&
              manifest->stages.front().native_kernel && manifest->stages.front().tensor_publication,
          "standalone Cast lost its finalized stage");
  return {compiled.stages.front().transport->runtime_contract, std::move(*manifest)};
}

// The frame the push builds. A copying push never adopts GstSample-backed tensors; it clones them
// first unless the input requires device-visible memory.
std::shared_ptr<void> frame(const Sample& sample, bool copy_input, bool clones = true) {
  std::string error;
  std::shared_ptr<void> holder;
  if (copy_input) {
    Sample copy = sample;
    if (clones)
      run_internal::force_copy_sample_if_zero_copy(copy);
    holder = pi::sample_to_gst_envelope_holder(copy, &error, false);
  } else {
    holder = pi::sample_to_gst_envelope_holder(sample, &error);
  }
  require(bool(holder), "envelope: " + error);
  return holder;
}

GstBuffer* buffer_of(const std::shared_ptr<void>& holder) {
  return gst_sample_get_buffer(static_cast<GstSample*>(holder.get()));
}

// Consecutive values across every distinct storage, so no two tensors hold equal bytes.
void fill(Sample& sample) {
  std::set<const TensorBuffer*> seen;
  float value = 0.0F;
  for (auto& tensor : sample.tensors) {
    if (!seen.insert(tensor.storage.get()).second)
      continue;
    auto mapping = tensor.storage->map(MapMode::Write);
    auto* data = static_cast<float*>(mapping.data);
    for (std::size_t i = 0; i < mapping.size_bytes / sizeof(float); ++i)
      data[i] = value++;
  }
}

std::uint64_t span_bytes(const Strides& shape, const Strides& strides, std::size_t element) {
  std::uint64_t span = element;
  for (std::size_t axis = 0; axis < shape.size(); ++axis)
    span += static_cast<std::uint64_t>(shape[axis] - 1) * static_cast<std::uint64_t>(strides[axis]);
  return span;
}

Bytes walk(const std::uint8_t* base, const Strides& shape, const Strides& strides,
           std::size_t element) {
  Bytes out;
  Strides index(shape.size(), 0);
  while (true) {
    std::int64_t offset = 0;
    for (std::size_t axis = 0; axis < shape.size(); ++axis)
      offset += index[axis] * strides[axis];
    out.insert(out.end(), base + offset, base + offset + element);
    std::size_t axis = shape.size();
    while (axis > 0 && ++index[axis - 1] == shape[axis - 1])
      index[--axis] = 0;
    if (axis == 0)
      return out;
  }
}

Strides halved(Strides strides) {
  for (auto& stride : strides)
    stride /= 2;
  return strides;
}

struct Case {
  std::string name;
  Sample sample;
  std::vector<Bytes> expected;           // tight bytes, by pushed position
  std::vector<std::size_t> position;     // by output rank
  std::vector<std::string> names;        // by output rank
  std::vector<std::string> segments;     // by output rank
  GstBuffer* source = nullptr;           // set when the sample's storage is one GstSample
  std::vector<Strides> input_strides[2]; // by rank and copy policy; empty: derived
  bool clones = true;                    // false: device-visible input
};

std::vector<Bytes> dense_bytes(const Sample& sample) {
  std::vector<Bytes> result;
  for (const auto& tensor : sample.tensors)
    result.push_back(tensor.copy_dense_bytes_tight());
  return result;
}

void check(const Case& test, bool copy_input) {
  const std::size_t n = test.sample.tensors.size();
  const auto compiled = compile(test.sample, copy_input);
  const auto holder = frame(test.sample, copy_input, test.clones);
  auto* buffer = buffer_of(holder);
  const auto& runtime = compiled.runtime;
  const auto& stage = compiled.manifest.stages.front();
  const auto& layout = *stage.frame_layout;

  pi::TensorBufferView descriptor;
  std::string error;
  require(pi::tensor_buffer_descriptor_from_sample(static_cast<GstSample*>(holder.get()),
                                                   &descriptor, &error),
          "frame descriptor: " + error);
  require(descriptor.tensors.size() == n, "frame tensor count");

  std::vector<Strides> strides(n);
  for (std::size_t k = 0; k < n; ++k) {
    const std::size_t p = test.position[k];
    const auto& shape = test.sample.tensors[p].shape;
    if (!test.input_strides[copy_input].empty())
      strides[k] = test.input_strides[copy_input][k];
    else if (copy_input || descriptor.tensors[p].stride_bytes.empty())
      strides[k] = pi::contiguous_strides_bytes(shape, sizeof(float));
    else
      strides[k] = descriptor.tensors[p].stride_bytes;
  }

  require(layout.inputs.size() == n, "assertion 1: frame input count");
  for (std::size_t k = 0; k < n; ++k) {
    const std::size_t p = test.position[k];
    const auto& shape = test.sample.tensors[p].shape;
    const auto span = span_bytes(shape, strides[k], sizeof(float));
    const auto* source = std::get_if<client::PhysicalBinding>(&layout.inputs[k].source);
    require(source && source->pad == 0 && source->binding_index == p && source->byte_offset == 0 &&
                source->size_bytes == span && layout.inputs[k].view_offset == 0,
            "assertion 1: input " + std::to_string(k) +
                " is not the whole binding of its position" +
                (source ? " (binding " + std::to_string(source->binding_index) + ", offset " +
                              std::to_string(source->byte_offset) + ", size " +
                              std::to_string(source->size_bytes) + ", view offset " +
                              std::to_string(layout.inputs[k].view_offset) + ")"
                        : " (not a physical binding)"));
    transport::TensorBufferPhysicalBinding binding;
    require(transport::tensor_buffer_physical_binding_at(buffer, p, &binding, &error),
            "assertion 1: frame binding: " + error);
    require(binding.size_bytes >= span, "assertion 1: frame binding smaller than the input span");
    require(runtime.logical_inputs.size() == n, "assertion 1: logical input count");
    const auto& walked = runtime.logical_inputs[k].stride_bytes;
    require(walked.size() == shape.size() &&
                span_bytes(shape, walked, sizeof(float)) <= binding.size_bytes,
            "assertion 1: contract strides leave the binding");
    auto* memory = gst_buffer_peek_memory(buffer, binding.memory_index);
    GstMapInfo mapped{};
    require(gst_memory_map(memory, &mapped, GST_MAP_READ), "frame memory mapping failed");
    const auto bytes = walk(mapped.data + binding.byte_offset, shape, walked, sizeof(float));
    gst_memory_unmap(memory, &mapped);
    require(bytes == test.expected[p],
            "assertion 1: input " + std::to_string(k) + " reads other bytes");
  }

  require(stage.processcvu.input_tensors.size() == n && stage.processcvu.output_tensors.size() == n,
          "assertion 2: descriptor count");
  for (std::size_t k = 0; k < n; ++k) {
    const auto& in = stage.processcvu.input_tensors[k].descriptor();
    const auto& out = stage.processcvu.output_tensors[k].descriptor();
    const auto half = halved(strides[k]);
    require(in.storage.addr == 0 && out.storage.addr == 0, "assertion 2: nonzero address");
    for (std::size_t axis = 0; axis < strides[k].size(); ++axis)
      require(in.layout.strided.strides_bytes[axis] == strides[k][axis] &&
                  out.layout.strided.strides_bytes[axis] == half[axis],
              "assertion 2: strides of tensor " + std::to_string(k));
  }

  require(runtime.physical_outputs.size() == n,
          "assertion 3: physical output count " + std::to_string(runtime.physical_outputs.size()));
  require(layout.outputs.size() == n, "assertion 3: frame output count");
  require(stage.native_kernel->members.size() == n, "assertion 3: member count");
  const auto& published = stage.tensor_publication->contract->logical_outputs;
  require(published.size() == n, "assertion 3: published output count");
  std::vector<client::FrameSpan> spans(n);
  for (const auto& output : layout.outputs) {
    require(output.tensor < n, "assertion 3: output tensor index");
    spans[output.tensor] = output.span;
  }
  for (std::size_t k = 0; k < n; ++k) {
    for (std::size_t other = k + 1; other < n; ++other)
      require(spans[k].allocation_index != spans[other].allocation_index ||
                  spans[k].byte_offset + spans[k].size_bytes <= spans[other].byte_offset ||
                  spans[other].byte_offset + spans[other].size_bytes <= spans[k].byte_offset,
              "assertion 3: output spans overlap");
    const auto& member = stage.native_kernel->members[k];
    require(member.inputs.front().tensor == k && member.outputs.front().tensor == k,
            "assertion 3: member " + std::to_string(k) + " addresses another tensor");
    require(published[k].physical_index == static_cast<int>(spans[k].allocation_index) &&
                published[k].byte_offset == static_cast<std::int64_t>(spans[k].byte_offset) &&
                published[k].size_bytes == test.expected[test.position[k]].size() / 2,
            "assertion 3: output " + std::to_string(k) + " is not published where it is written");
  }

  require(runtime.logical_inputs.size() == n && runtime.logical_outputs.size() == n &&
              runtime.output_order.size() == n && runtime.physical_inputs.size() == n,
          "assertion 4: contract counts");
  for (std::size_t k = 0; k < n; ++k) {
    const std::size_t p = test.position[k];
    const int rank = static_cast<int>(k);
    const auto& in = runtime.logical_inputs[k];
    const auto& out = runtime.logical_outputs[k];
    require(in.logical_index == rank && in.backend_input_index == rank &&
                in.physical_index == static_cast<int>(p),
            "assertion 4: input identity " + std::to_string(k));
    require(out.logical_index == rank && out.backend_output_index == rank &&
                out.output_slot == rank && out.tensor_index == rank && out.physical_index == rank &&
                out.byte_offset == 0 && out.shape == test.sample.tensors[p].shape &&
                out.logical_name == test.names[k] &&
                runtime.output_order[k].cm_output_name == test.names[k],
            "assertion 4: output identity " + std::to_string(k) + " (" + out.logical_name + ")");
    require(out.segment_name == test.segments[k] &&
                runtime.physical_outputs[k].segment_name == test.segments[k] &&
                runtime.physical_inputs[p].segment_name == test.segments[k],
            "assertion 4: segment name " + std::to_string(k) + " (" + out.segment_name + ", " +
                runtime.physical_inputs[p].segment_name + ")");
  }

  if (test.source && !copy_input) {
    require(gst_buffer_n_memory(buffer) == gst_buffer_n_memory(test.source),
            "assertion 5: frame memory count");
    for (guint m = 0; m < gst_buffer_n_memory(buffer); ++m) {
      GstMapInfo pushed{}, owned{};
      require(gst_memory_map(gst_buffer_peek_memory(buffer, m), &pushed, GST_MAP_READ) &&
                  gst_memory_map(gst_buffer_peek_memory(test.source, m), &owned, GST_MAP_READ),
              "assertion 5: mapping failed");
      const bool same = pushed.data == owned.data;
      gst_memory_unmap(gst_buffer_peek_memory(buffer, m), &pushed);
      gst_memory_unmap(gst_buffer_peek_memory(test.source, m), &owned);
      require(same, "assertion 5: memory " + std::to_string(m) + " was copied");
    }
  }
}

std::vector<std::string> numbered(const std::string& prefix, std::size_t count) {
  std::vector<std::string> result;
  for (std::size_t i = 0; i < count; ++i)
    result.push_back(prefix + std::to_string(i));
  return result;
}

std::vector<std::size_t> in_order(std::size_t count) {
  std::vector<std::size_t> result(count);
  std::iota(result.begin(), result.end(), std::size_t{0});
  return result;
}

// A filled case whose storage is the fixture's GstSample, in pushed order.
Case gst_case(std::string name, Sample sample) {
  Case test;
  test.name = std::move(name);
  test.sample = std::move(sample);
  test.source = gst_sample_get_buffer(
      static_cast<GstSample*>(test.sample.tensors.front().storage->holder.get()));
  test.expected = dense_bytes(test.sample);
  test.position = in_order(test.sample.tensors.size());
  return test;
}

Sample filled_fixture(Packing packing, std::size_t prefix) {
  auto sample = fixture(packing, prefix).sample;
  fill(sample);
  return sample;
}

Sample keep(const Sample& sample, const std::vector<std::size_t>& heads) {
  Sample result = sample;
  result.tensors.clear();
  for (const auto head : heads)
    result.tensors.push_back(sample.tensors[head]);
  return result;
}

Sample shared_packed_route(std::size_t prefix) {
  auto sample = filled_fixture(Packing::Shared, prefix);
  for (auto& tensor : sample.tensors)
    tensor.route.physical_index = 0;
  return sample;
}

Tensor cpu_tensor(Strides shape, const std::string& name) {
  std::size_t elements = 1;
  for (const auto dim : shape)
    elements *= static_cast<std::size_t>(dim);
  auto tensor =
      Tensor::from_vector(std::vector<float>(elements), std::move(shape), TensorMemory::CPU);
  tensor.layout = TensorLayout::HWC;
  tensor.route.name = name;
  return tensor;
}

Case cpu_case(std::string name, const TensorList& tensors, std::vector<std::string> names) {
  Case test;
  test.name = std::move(name);
  test.sample = sample_from_tensors(tensors);
  fill(test.sample);
  test.expected = dense_bytes(test.sample);
  test.position = in_order(tensors.size());
  test.names = names;
  test.segments = std::move(names);
  return test;
}

Sample strided_head(Strides strides) {
  auto sample = keep(filled_fixture(Packing::Separate, 0), {0});
  auto& tensor = sample.tensors.front();
  tensor.shape = {1, 2, 2};
  tensor.strides_bytes = std::move(strides);
  tensor.byte_offset = 8;
  tensor.route.physical_byte_offset = 8;
  return sample;
}

std::vector<Case> cases() {
  std::vector<Case> result;
  for (const auto packing : {Packing::Separate, Packing::Shared, Packing::TwoGroups}) {
    for (const std::size_t prefix : {0U, 64U}) {
      const char* kind = packing == Packing::Separate ? "Separate"
                         : packing == Packing::Shared ? "Shared"
                                                      : "TwoGroups";
      auto test = gst_case("1 " + std::string(kind) + " prefix " + std::to_string(prefix),
                           filled_fixture(packing, prefix));
      test.names = numbered("head", 6);
      test.segments = numbered(packing == Packing::Separate ? "memory" : "head", 6);
      result.push_back(std::move(test));
    }
  }
  {
    auto test = gst_case("2 one route physical index", shared_packed_route(64));
    test.names = test.segments = numbered("head", 6);
    result.push_back(std::move(test));
  }
  {
    auto sample = filled_fixture(Packing::TwoGroups, 0);
    std::reverse(sample.tensors.begin(), sample.tensors.end());
    auto test = gst_case("3 reversed positions", std::move(sample));
    std::reverse(test.position.begin(), test.position.end());
    test.names = test.segments = numbered("head", 6);
    result.push_back(std::move(test));
  }
  {
    auto test = gst_case("4 sparse route indices", keep(shared_packed_route(64), {2, 5}));
    test.names = test.segments = {"head2", "head5"};
    result.push_back(std::move(test));
  }
  {
    Case test;
    test.name = "5 independent clones";
    test.sample = keep(shared_packed_route(64), {0, 2});
    test.expected = dense_bytes(test.sample);
    test.position = in_order(2);
    test.names = test.segments = {"left", "right"};
    for (std::size_t i = 0; i < 2; ++i) {
      auto& tensor = test.sample.tensors[i];
      tensor.route.name = tensor.route.backend_name = test.names[i];
      tensor = tensor.clone();
      require(tensor.storage->kind == StorageKind::CpuOwned && tensor.byte_offset == 0,
              "clone fixture must be an owned copy at offset zero");
    }
    test.sample.owned = true;
    result.push_back(std::move(test));
  }
  result.push_back(cpu_case("6 fresh CPU tensors",
                            {cpu_tensor({8, 8, 3}, "left"), cpu_tensor({4, 4, 3}, "right")},
                            {"left", "right"}));
  {
    Tensor strided = cpu_tensor({1, 2, 2}, "strided");
    strided.strides_bytes = {32, 16, 4};
    strided.storage = make_cpu_owned_storage(32);
    auto test = cpu_case("7 strided CPU tensor", {strided, cpu_tensor({1, 2, 2}, "dense")},
                         {"strided", "dense"});
    test.input_strides[0] = test.input_strides[1] = {{16, 8, 4}, {16, 8, 4}};
    result.push_back(std::move(test));
  }
  for (const bool clones : {true, false}) {
    auto test =
        gst_case(clones ? "8a borrowed strides" : "8b borrowed strides, device-visible input",
                 strided_head({32, 16, 4}));
    test.clones = clones;
    test.names = {"head0"};
    test.segments = {"memory0"};
    test.input_strides[0] = {{32, 16, 4}};
    test.input_strides[1] = {{16, 8, 4}};
    result.push_back(std::move(test));
  }
  result.push_back(cpu_case("9a one CPU tensor", {cpu_tensor({8, 8, 3}, "solo")}, {"solo"}));
  {
    auto test = gst_case("9b one fixture head", keep(filled_fixture(Packing::Separate, 0), {0}));
    test.names = {"head0"};
    test.segments = {"memory0"};
    result.push_back(std::move(test));
  }
  return result;
}

void seventeen_tensors() {
  TensorList tensors;
  for (const auto& name : numbered("t", 17))
    tensors.push_back(cpu_tensor({1, 1, 2}, name));
  const auto test = cpu_case("10 seventeen tensors", tensors, numbered("t", 17));
  require(gst_buffer_n_memory(buffer_of(frame(test.sample, false))) == 1,
          "17 tensors must take the packed-parent fallback");
  check(test, false);
}
} // namespace

int main() {
  try {
    simaai::neat::gst_init_once();
    require(transport::tensor_buffer_register_meta(), "TensorBuffer metadata registration failed");
    // Cold contract preparation only: no Graph, DMA allocation or numerical submission.
    int failures = 0;
    const auto run = [&](const std::string& name, const auto& body) {
      try {
        body();
        std::cout << name << ": PASS\n";
      } catch (const std::exception& error) {
        std::cout << name << ": FAIL: " << error.what() << '\n';
        ++failures;
      }
    };
    for (const auto& test : cases())
      for (const bool copy_input : {false, true})
        run(test.name + ", copy_input " + (copy_input ? "on" : "off"),
            [&] { check(test, copy_input); });
    run("8n negative stride", [] {
      auto input = compile_input(strided_head({32, -16, 4}), false);
      ps::ManifestBuildDiagnostics diagnostics;
      (void)compile_node_contracts(cast_nodes(), input, &diagnostics);
      require(!diagnostics.errors.empty(), "negative stride accepted");
    });
    run("10 seventeen tensors, copy_input off", seventeen_tensors);
    require(failures == 0, std::to_string(failures) + " Cast input binding cases failed");
    std::cout << "Cast public-input binding PASS (cold contracts only)\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
