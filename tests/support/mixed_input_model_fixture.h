#pragma once

#include "model/Model.h"
#include "model_archive_fixture_utils.h"
#include "pipeline/internal/InputRouteProcessor.h"
#include "pipeline/runtime/ExecutionGraphPlan.h"
#include "test_utils.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace sima_test {

// One FP32 model input that the EV74 quantizes to INT8.
struct QuantizedInput {
  std::string name;
  std::vector<std::int64_t> shape;
  double scale; // INT8 steps per unit: q = x * scale + zero_point
  int zero_point;

  std::int64_t elements() const {
    std::int64_t count = 1;
    for (const auto dim : shape)
      count *= dim;
    return count;
  }

  // FP32 values that fit this input and are exact in INT8. `first` tells frames apart.
  simaai::neat::Tensor values(std::size_t first = 0U) const {
    std::vector<float> out(static_cast<std::size_t>(elements()));
    for (std::size_t i = 0; i < out.size(); ++i)
      out[i] = static_cast<float>(static_cast<double>((first + i) % 16U) / scale);
    return simaai::neat::Tensor::from_vector(out, shape);
  }

  // What the MLA must receive for values(first).
  std::vector<std::int8_t> quantized_values(std::size_t first = 0U) const {
    std::vector<std::int8_t> out(static_cast<std::size_t>(elements()));
    for (std::size_t i = 0; i < out.size(); ++i)
      out[i] = static_cast<std::int8_t>(static_cast<int>((first + i) % 16U) + zero_point);
    return out;
  }
};

inline std::int64_t mla_input_bytes(const std::vector<QuantizedInput>& inputs) {
  std::int64_t bytes = 0;
  for (const auto& input : inputs)
    bytes += input.elements();
  return bytes;
}

// Synthetic model: each input is quantized, and several inputs are packed into one MLA input.
inline std::string quantized_inputs_manifest(const std::vector<QuantizedInput>& inputs) {
  using json = nlohmann::json;
  const auto node = [](const std::string& name, std::int64_t size, const json& shape,
                       const char* dtype) {
    return json{{"name", name}, {"size", size}, {"logical_shape", shape}, {"logical_dtype", dtype}};
  };
  json manifest{
      {"name", "synthetic_inputs"}, {"input_nodes", json::array()}, {"plugins", json::array()}};
  auto& plugins = manifest["plugins"];
  json quantized = json::array(), shapes = json::array();
  int sequence = 0;
  for (const auto& input : inputs) {
    const auto size = input.elements();
    manifest["input_nodes"].push_back({{"name", input.name}, {"size", size * 4}});
    shapes.push_back(input.shape);
    quantized.push_back(node("quantize_" + input.name, size, input.shape, "INT8"));
    const json params{
        {"channel_params", json::array({json::array({input.scale, input.zero_point})})},
        {"num_bits", 8},
        {"rounding", "TONEAREST"},
        {"input_shapes", json::array({input.shape})},
        {"output_shapes", json::array({input.shape})},
        {"output_data_type", "int8"}};
    plugins.push_back(
        {{"name", "quantize_" + input.name},
         {"sequence", ++sequence},
         {"processor", "EV74"},
         {"type", "sgpProcess"},
         {"config_params",
          {{"kernel", "quantization_transform"},
           {"desired_batch_size", 1},
           {"actual_batch_size", 1},
           {"params", params}}},
         {"input_nodes", json::array({node(input.name, size * 4, input.shape, "FP32")})},
         {"output_nodes", json::array({quantized.back()})}});
  }
  json mla_input = quantized.front();
  if (inputs.size() > 1U) {
    const json packed_shape = json::array({1, mla_input_bytes(inputs)});
    mla_input = node("MLA_0_ifm_pack_transform", mla_input_bytes(inputs), packed_shape, "INT8");
    plugins.push_back(
        {{"name", "MLA_0_ifm_pack_transform"},
         {"sequence", ++sequence},
         {"processor", "EV74"},
         {"type", "sgpProcess"},
         {"config_params",
          {{"kernel", "pack_transform"},
           {"desired_batch_size", 1},
           {"actual_batch_size", 1},
           {"params", {{"input_shapes", shapes}, {"output_shapes", json::array({packed_shape})}}}}},
         {"input_nodes", quantized},
         {"output_nodes", json::array({mla_input})}});
  }
  const json scores_shape = json::array({1, 16});
  plugins.push_back(
      {{"name", "MLA_0"},
       {"sequence", ++sequence},
       {"processor", "MLA"},
       {"type", "sgpProcess"},
       {"config_params",
        {{"desired_batch_size", 1},
         {"actual_batch_size", 1},
         {"number_of_quads_to_user", 1},
         {"input_types",
          json::array({{{"scalar", "int8"}, {"shape", mla_input.at("logical_shape")}}})},
         {"output_types", json::array({{{"scalar", "int8"}, {"shape", scores_shape}}})}}},
       {"resources", {{"executable", "synthetic.elf"}}},
       {"input_nodes", json::array({mla_input})},
       {"output_nodes", json::array({node("scores", 16, scores_shape, "INT8")})}});
  return manifest.dump();
}

// The part of a Model that turns pushed inputs into the MLA input.
inline simaai::neat::pipeline_internal::InputRouteProcessorPtr
input_route(const simaai::neat::Model& model,
            const simaai::neat::Model::RouteOptions& options = {}) {
  const auto plan =
      simaai::neat::runtime::compile_public_graph(model.graph(options), {}, std::nullopt);
  for (const auto& segment : plan.pipeline_segments) {
    if (segment.boundary_hints && segment.boundary_hints->input_route_processor)
      return segment.boundary_hints->input_route_processor;
  }
  throw std::runtime_error("the model has no input route");
}

inline std::vector<std::int8_t> int8_values(const simaai::neat::Tensor& tensor) {
  const auto bytes = tensor.copy_dense_bytes_tight();
  std::vector<std::int8_t> out(bytes.size());
  std::memcpy(out.data(), bytes.data(), bytes.size());
  return out;
}

inline void archive_fixture(const ModelArchiveFixture& fixture) {
  const std::string command = "tar -czf " + model_archive_shell_quote(fixture.tar_path) + " -C " +
                              model_archive_shell_quote(fixture.root_dir) + " .";
  require(std::system(command.c_str()) == 0, "failed to archive the synthetic model");
}

// That model as an archive. Its MLA program is topology evidence only and cannot run.
inline ModelArchiveFixture quantized_inputs_archive(const std::string& tag,
                                                    const std::vector<QuantizedInput>& inputs) {
  auto fixture = make_model_archive_fixture(
      tag, {{"etc/synthetic_inputs_mpk.json", quantized_inputs_manifest(inputs)}}, false);
  const auto share = std::filesystem::path(fixture.root_dir) / "share";
  std::filesystem::create_directories(share);
  write_topology_elf(share / "synthetic.elf", "data.ifm.b0",
                     static_cast<std::uint64_t>(mla_input_bytes(inputs)), "data.ofm.b0", 16U);
  archive_fixture(fixture);
  return fixture;
}

enum class MlaInputLayout {
  PackedReversed,   // one packed MLA input; the public inputs are in the reverse order
  Separate,         // one MLA input per model input
  SeparateReversed, // Separate, and the public inputs are in the reverse order
  PortsReversed,    // Separate, and the MLA program lists its inputs in the reverse order
  FirstDirect,      // Separate, and the first model input is INT8 and goes to the MLA as it is
  LastDirect,       // the same for the last model input
  LastSeparate,     // a packed MLA input, and one of its own for the last model input
  Bf16,             // Separate, and the EV74 casts the inputs to BF16
  LastBf16,         // Separate, and the EV74 casts only the last input to BF16
};

// The same model with another MLA input layout.
inline ModelArchiveFixture
quantized_inputs_layout_archive(const std::string& tag, const std::vector<QuantizedInput>& inputs,
                                MlaInputLayout layout) {
  auto manifest = nlohmann::json::parse(quantized_inputs_manifest(inputs));
  auto& plugins = manifest["plugins"];
  if (layout == MlaInputLayout::PackedReversed || layout == MlaInputLayout::SeparateReversed)
    std::reverse(manifest["input_nodes"].begin(), manifest["input_nodes"].end());
  if (layout == MlaInputLayout::PackedReversed) {
    // The MLA input stays packed.
  } else if (layout == MlaInputLayout::LastSeparate) {
    auto& pack = plugins[inputs.size()];
    auto& mla = plugins.back();
    const auto last = pack["input_nodes"].back();
    const auto shape =
        nlohmann::json::array({1, mla_input_bytes(inputs) - inputs.back().elements()});
    pack["input_nodes"].erase(inputs.size() - 1U);
    pack["config_params"]["params"]["input_shapes"].erase(inputs.size() - 1U);
    pack["config_params"]["params"]["output_shapes"] = nlohmann::json::array({shape});
    pack["output_nodes"][0]["size"] = shape[1];
    pack["output_nodes"][0]["logical_shape"] = shape;
    mla["input_nodes"] = {pack["output_nodes"][0], last};
    mla["config_params"]["input_types"] = {{{"scalar", "int8"}, {"shape", shape}},
                                           {{"scalar", "int8"}, {"shape", inputs.back().shape}}};
  } else {
    auto& mla = plugins.back();
    mla["input_nodes"] = plugins[inputs.size()]["input_nodes"];
    auto& types = mla["config_params"]["input_types"] = nlohmann::json::array();
    for (const auto& input : inputs)
      types.push_back({{"scalar", "int8"}, {"shape", input.shape}});
    plugins.erase(inputs.size());
    if (layout == MlaInputLayout::FirstDirect || layout == MlaInputLayout::LastDirect) {
      const auto direct = layout == MlaInputLayout::FirstDirect ? 0U : inputs.size() - 1U;
      plugins.erase(direct);
      plugins.back()["input_nodes"][direct]["name"] = inputs[direct].name;
      manifest["input_nodes"][direct]["size"] = inputs[direct].elements();
    }
    if (layout == MlaInputLayout::Bf16 || layout == MlaInputLayout::LastBf16) {
      auto& mla = plugins.back();
      for (std::size_t i = layout == MlaInputLayout::Bf16 ? 0U : inputs.size() - 1U;
           i < inputs.size(); ++i) {
        const auto shapes = nlohmann::json::array({inputs[i].shape});
        plugins[i]["config_params"]["kernel"] = "cast_transform";
        plugins[i]["config_params"]["params"] = {{"in_dtype", "float32"},
                                                 {"out_dtype", "bfloat16"},
                                                 {"input_shapes", shapes},
                                                 {"output_shapes", shapes}};
        plugins[i]["output_nodes"][0]["size"] = inputs[i].elements() * 2;
        plugins[i]["output_nodes"][0]["logical_dtype"] = "BF16";
        mla["input_nodes"][i] = plugins[i]["output_nodes"][0];
        mla["config_params"]["input_types"][i]["scalar"] = "bfloat16";
      }
    }
  }
  int sequence = 0;
  for (auto& plugin : plugins)
    plugin["sequence"] = ++sequence;
  const std::string text = manifest.dump();
  auto fixture = make_model_archive_fixture(tag, {{"etc/synthetic_inputs_mpk.json", text}}, false);
  std::filesystem::create_directories(std::filesystem::path(fixture.root_dir) / "share");
  // The MLA program reads its inputs in blocks of 16 bytes.
  for (auto& input : plugins.back()["input_nodes"])
    input["size"] = (input["size"].get<std::int64_t>() + 15) / 16 * 16;
  if (layout == MlaInputLayout::PortsReversed) {
    std::vector<std::pair<std::string, std::uint64_t>> ports{{"data.ofm.b0", 16U}};
    for (const auto& input : plugins.back()["input_nodes"])
      ports.emplace(ports.begin(),
                    "data.ifm.persistent.MLA_0/" + input["name"].get<std::string>() + ".b0",
                    input["size"].get<std::uint64_t>());
    write_topology_elf_sections(std::filesystem::path(fixture.root_dir) / "share/synthetic.elf",
                                ports);
  } else {
    write_mpk_topology_elfs(fixture.root_dir, manifest.dump());
  }
  archive_fixture(fixture);
  return fixture;
}

// Two inputs, packed for the MLA, and dense class scores that the EV74 dequantizes.
inline ModelArchiveFixture segmenter_with_tensor_input(const std::string& tag,
                                                       const std::vector<QuantizedInput>& inputs) {
  auto manifest = nlohmann::json::parse(quantized_inputs_manifest(inputs));
  auto& plugins = manifest["plugins"];
  auto& mla = plugins.back();
  const auto shape = nlohmann::json::array({1, 64, 64, 4});
  mla["config_params"]["output_types"][0]["shape"] = shape;
  mla["output_nodes"][0]["logical_shape"] = shape;
  mla["output_nodes"][0]["size"] = 64 * 64 * 4;
  auto dequantize = plugins.front();
  dequantize["name"] = "dequantize_scores";
  dequantize["sequence"] = plugins.size() + 1U;
  dequantize["config_params"]["kernel"] = "dequantization_transform";
  dequantize["config_params"]["params"] = {{"channel_params", {{4.0, 0}}},
                                           {"input_data_type", "int8"},
                                           {"input_shapes", {shape}},
                                           {"output_shapes", {shape}}};
  dequantize["input_nodes"] = mla["output_nodes"];
  dequantize["output_nodes"] = {{{"name", "dequantize_scores"},
                                 {"size", 64 * 64 * 4 * 4},
                                 {"logical_shape", shape},
                                 {"logical_dtype", "FP32"}}};
  plugins.push_back(dequantize);
  const std::string text = manifest.dump();
  auto fixture = make_model_archive_fixture(tag, {{"etc/synthetic_inputs_mpk.json", text}}, false);
  write_mpk_topology_elfs(fixture.root_dir, text);
  archive_fixture(fixture);
  return fixture;
}

// The YOLO seed with a tensor input, "aux_a", ahead of its image input, "images".
inline ModelArchiveFixture detector_with_tensor_input(const std::string& tag) {
  const auto entry = strict_contract_json_entry_from_modelzoo();
  auto manifest = nlohmann::json::parse(entry.second);
  auto& plugins = manifest["plugins"];
  const auto extra = nlohmann::json::parse(quantized_inputs_manifest(
      {{"aux_a", {1, 4, 4, 1}, 4.0, -7}, {"unused", {1, 4, 4, 1}, 8.0, 1}}));
  auto quantize = extra["plugins"][0];
  auto pack = extra["plugins"][2];
  auto mla = std::find_if(plugins.begin(), plugins.end(),
                          [](const auto& plugin) { return plugin["processor"] == "MLA"; });
  auto image_input = (*mla)["input_nodes"][0];
  const auto image_bytes = image_input["size"].get<std::int64_t>();
  const auto packed = nlohmann::json::array({1, image_bytes + 16});
  pack["input_nodes"][1] = image_input;
  pack["config_params"]["params"]["input_shapes"] = {{1, 4, 4, 1}, {1, image_bytes}};
  pack["config_params"]["params"]["output_shapes"] = nlohmann::json::array({packed});
  pack["output_nodes"][0]["size"] = image_bytes + 16;
  pack["output_nodes"][0]["logical_shape"] = packed;
  (*mla)["input_nodes"] = pack["output_nodes"];
  const auto at = mla - plugins.begin();
  plugins.insert(plugins.begin() + at, pack);
  plugins.insert(plugins.begin(), quantize);
  int sequence = 0;
  for (auto& plugin : plugins)
    plugin["sequence"] = ++sequence;
  manifest["input_nodes"].insert(manifest["input_nodes"].begin(), extra["input_nodes"][0]);
  const std::string text = manifest.dump();
  auto fixture = make_model_archive_fixture(tag, {{entry.first, text}}, false);
  write_mpk_topology_elfs(fixture.root_dir, text);
  archive_fixture(fixture);
  return fixture;
}

} // namespace sima_test
