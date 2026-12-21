#define SIMA_NEAT_INTERNAL 1
#include "model/Model.h"
#include "model_archive_fixture_utils.h"
#include "model/internal/ModelPack.h"
#include "model/internal/ModelParser.h"
#include "model/internal/InputPlanner.h"
#include "model/internal/RoutePlanner.h"
#include "nodes/common/Queue.h"
#include "nodes/sima/Cast.h"
#include "pipeline/internal/sima/BoxDecodeStaticContractExtractor.h"
#include "pipeline/internal/sima/ContractRender.h"
#include "pipeline/internal/sima/StageRecipePreparation.h"
#include "pipeline/internal/sima/StageMemoryPolicy.h"
#include <simaai/scheduler/client/stage.h>
#include "pipeline/internal/contract/ContractCompiler.h"
#include "pipeline/internal/RenderedMlaContractQuery.h"
#include "pipeline/internal/SelectedStageBoundary.h"
#include "pipeline/internal/sima/MpkContract.h"
#include "pipeline/internal/sima/static_contract/PhysicalExecutionPlan.h"
#include "test_main.h"

#include <glib.h>

#include <algorithm>
#include <array>
#include <cstdlib>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <initializer_list>
#include <nlohmann/json.hpp>
#include <string_view>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using sima_test::write_topology_elf;

void write_monolithic_topology_elf(const std::filesystem::path& path) {
  write_topology_elf(path, "data.ifm.b0", 64U, "data.ofm.b0", 64U);
}

void write_host_module(const std::filesystem::path& path, const std::uint64_t rows,
                       const std::vector<std::string>& input_names,
                       const std::string& input_dtype = "float32",
                       const std::string& output_dtype = "float32") {
  require(!input_names.empty(), "synthetic A65 module needs one or more inputs");
  nlohmann::json nodes = nlohmann::json::array();
  nlohmann::json arguments = nlohmann::json::array();
  nlohmann::json call_inputs = nlohmann::json::array();
  nlohmann::json shapes = nlohmann::json::array();
  nlohmann::json dtypes = nlohmann::json::array();
  nlohmann::json storage = nlohmann::json::array();
  nlohmann::json row_ptr = nlohmann::json::array({0});
  for (std::size_t index = 0U; index < input_names.size(); ++index) {
    nodes.push_back(
        {{"op", "null"}, {"name", input_names[index]}, {"inputs", nlohmann::json::array()}});
    arguments.push_back(index);
    call_inputs.push_back(nlohmann::json::array({index, 0, 0}));
    shapes.push_back(nlohmann::json::array({rows, 1225U}));
    dtypes.push_back(input_dtype);
    storage.push_back(index);
    row_ptr.push_back(index + 1U);
  }
  const auto call_index = input_names.size();
  nodes.push_back({{"op", "tvm_op"},
                   {"name", "identity"},
                   {"attrs",
                    {{"func_name", "fused_identity"},
                     {"num_inputs", std::to_string(input_names.size())},
                     {"num_outputs", "1"}}},
                   {"inputs", call_inputs}});
  shapes.push_back(nlohmann::json::array({rows, 1225U}));
  dtypes.push_back(output_dtype);
  storage.push_back(call_index);
  row_ptr.push_back(call_index + 1U);
  const nlohmann::ordered_json graph_json{
      {"nodes", std::move(nodes)},
      {"arg_nodes", std::move(arguments)},
      {"heads", nlohmann::json::array({nlohmann::json::array({call_index, 0, 0})})},
      {"attrs",
       {{"shape", nlohmann::json::array({"list_shape", shapes})},
        {"dltype", nlohmann::json::array({"list_str", dtypes})},
        {"storage_id", nlohmann::json::array({"list_int", storage})}}},
      {"node_row_ptr", std::move(row_ptr)}};
  const std::string graph = graph_json.dump(2);
  require(graph.starts_with("{\n  \"nodes\": ["),
          "synthetic A65 graph lost the frozen TVM GraphExecutor marker");
  std::string prefix(64U, '\0');
  prefix[0] = static_cast<char>(0x7fU);
  prefix[1] = 'E';
  prefix[2] = 'L';
  prefix[3] = 'F';
  prefix[4] = 2;
  prefix[5] = 1;
  prefix[16] = 3;                       // ET_DYN
  prefix[18] = static_cast<char>(183U); // EM_AARCH64
  std::ofstream output(path, std::ios::binary | std::ios::trunc);
  require(output.is_open(), "failed to create synthetic A65 module");
  output.write(prefix.data(), static_cast<std::streamsize>(prefix.size()));
  output.write(graph.data(), static_cast<std::streamsize>(graph.size()));
  output.put('\0');
  require(output.good(), "failed to write synthetic A65 module");
}

void write_host_module(const std::filesystem::path& path, const std::uint64_t rows) {
  write_host_module(path, rows, {"host_input"});
}

// An EV74 cast plugin node from `in` to `out`; both are manifest tensor nodes with dtype/shape.
nlohmann::ordered_json make_cast_plugin(const std::string& name, const int sequence,
                                        const nlohmann::ordered_json& in,
                                        const nlohmann::ordered_json& out) {
  using json = nlohmann::ordered_json;
  return json{{"name", name},
              {"sequence", sequence},
              {"processor", "EV74"},
              {"type", "sgpProcess"},
              {"config_params",
               {{"desired_batch_size", 1},
                {"actual_batch_size", 1},
                {"kernel", "cast_transform"},
                {"params",
                 {{"out_dtype", out["dtype"]},
                  {"input_shapes", json::array({in["shape"]})},
                  {"output_shapes", json::array({out["shape"]})}}}}},
              {"input_nodes", json::array({in})},
              {"output_nodes", json::array({out})}};
}

// Where a CVU cast sits relative to the terminal A65 of the synthetic pack.
// `TwoAfterA65` fans the A65 output out into two casts, both declared as model outputs.
enum class MlaTailCast { None, BeforeA65, AfterA65, TwoAfterA65 };

std::string mla_elf_name(const std::size_t index) {
  return index == 0U ? "model.elf" : "model_" + std::to_string(index) + ".elf";
}

// `mla_count` blocks of MLA -> A65 (-> cast -> next MLA), ending in a terminal A65. `cast` adds a
// bfloat16 cast between the last MLA and that A65, or after it. Zero MLA stages leaves only the
// A65. `ingress_cast` puts a float32 -> bfloat16 cast in front of the first MLA.
// `public_cast_output` (with a cast before the A65) adds a terminal PassThrough that declares both
// the cast output and the A65 output as model outputs, in that order.
void write_mla_a65_manifest(const std::filesystem::path& path, const std::uint64_t rows,
                            const std::size_t mla_count = 1U,
                            const MlaTailCast cast = MlaTailCast::None,
                            const bool ingress_cast = false,
                            const bool public_cast_output = false) {
  using json = nlohmann::ordered_json;
  const std::uint64_t logical_bytes = rows * 1225U * 4U;
  const auto tensor = [&](const std::string& name, const std::uint64_t bytes,
                          const std::string& dtype) {
    return json{{"name", name}, {"size", bytes}, {"dtype", dtype}, {"shape", {rows, 1225U}}};
  };
  const auto config_type = [](const json& node) {
    return json::array({{{"scalar", node["dtype"]}, {"shape", node["shape"]}}});
  };
  const auto cast_plugin = [](const std::string& name, const int sequence, const json& in,
                              const json& out) {
    return make_cast_plugin(name, sequence, in, out);
  };
  json model_input = tensor("input", logical_bytes, "float32");
  if (mla_count > 0U)
    model_input = {{"name", "input"}, {"size", 16}, {"dtype", "float32"}, {"shape", {1, 4}}};
  json previous = model_input;
  json plugins = json::array();
  int sequence = 1;
  if (ingress_cast && mla_count > 0U) {
    previous = {{"name", "ingress_out"}, {"size", 8}, {"dtype", "bfloat16"}, {"shape", {1, 4}}};
    plugins.push_back(cast_plugin("cast_ingress", sequence++, model_input, previous));
  }
  for (std::size_t index = 0U; index < std::max<std::size_t>(mla_count, 1U); ++index) {
    const bool last = index + 1U >= mla_count;
    json a65_input = previous;
    if (mla_count > 0U) {
      const bool bf16_out = last && cast == MlaTailCast::BeforeA65;
      const json mla_out =
          tensor("pitched_" + std::to_string(index), bf16_out ? logical_bytes / 2U : logical_bytes,
                 bf16_out ? "bfloat16" : "float32");
      plugins.push_back({{"name", "MLA_" + std::to_string(sequence - 1)},
                         {"sequence", sequence++},
                         {"processor", "MLA"},
                         {"type", "sgpProcess"},
                         {"config_params",
                          {{"desired_batch_size", 1},
                           {"actual_batch_size", 1},
                           {"number_of_quads_to_user", 4},
                           {"input_types", config_type(previous)},
                           {"output_types", config_type(mla_out)}}},
                         {"input_nodes", json::array({previous})},
                         {"output_nodes", json::array({mla_out})},
                         {"resources", {{"executable", mla_elf_name(index)}}}});
      a65_input = mla_out;
      if (bf16_out) {
        a65_input = tensor("cast_in_" + std::to_string(index), logical_bytes, "float32");
        plugins.push_back(
            cast_plugin("cast_" + std::to_string(sequence - 1), sequence++, mla_out, a65_input));
      }
    }
    const bool publishes =
        last && cast != MlaTailCast::AfterA65 && cast != MlaTailCast::TwoAfterA65;
    const json a65_out = tensor(publishes ? "output" : "host_out_" + std::to_string(index),
                                logical_bytes, "float32");
    plugins.push_back({{"name", "APU_" + std::to_string(sequence - 1)},
                       {"sequence", sequence++},
                       {"processor", "A65"},
                       {"type", "sgpProcess"},
                       {"config_params",
                        {{"input_names", json::array({"host_input"})},
                         {"input_types", config_type(a65_input)},
                         {"output_types", config_type(a65_out)}}},
                       {"input_nodes", json::array({a65_input})},
                       {"output_nodes", json::array({a65_out})},
                       {"resources", {{"executable", "host.so"}}}});
    if (public_cast_output && last && mla_count > 0U && cast == MlaTailCast::BeforeA65) {
      const auto pass_node = [](const json& src) {
        return json{{"name", "pass_" + src["name"].get<std::string>()},
                    {"size", src["size"]},
                    {"dtype", src["dtype"]},
                    {"shape", src["shape"]}};
      };
      plugins.push_back({{"name", "PassThrough"},
                         {"sequence", sequence++},
                         {"processor", "EV74"},
                         {"type", "sgpProcess"},
                         {"config_params",
                          {{"desired_batch_size", 1},
                           {"actual_batch_size", 1},
                           {"kernel", "pass_through"},
                           {"params", json::object()}}},
                         {"input_nodes", json::array({a65_input, a65_out})},
                         {"output_nodes", json::array({pass_node(a65_input), pass_node(a65_out)})},
                         {"resources", nullptr}});
    }
    if (last && cast == MlaTailCast::TwoAfterA65) {
      json pass_inputs = json::array();
      json pass_outputs = json::array();
      for (const std::string lane : {"a", "b"}) {
        const json out = tensor("output_" + lane, logical_bytes / 2U, "bfloat16");
        plugins.push_back(cast_plugin("cast_" + lane, sequence++, a65_out, out));
        pass_inputs.push_back(out);
        pass_outputs.push_back(tensor("pass_output_" + lane, logical_bytes / 2U, "bfloat16"));
      }
      plugins.push_back({{"name", "PassThrough"},
                         {"sequence", sequence++},
                         {"processor", "EV74"},
                         {"type", "sgpProcess"},
                         {"config_params",
                          {{"desired_batch_size", 1},
                           {"actual_batch_size", 1},
                           {"kernel", "pass_through"},
                           {"params", json::object()}}},
                         {"input_nodes", std::move(pass_inputs)},
                         {"output_nodes", std::move(pass_outputs)},
                         {"resources", nullptr}});
    } else if (!last || cast == MlaTailCast::AfterA65) {
      previous = tensor(last ? "output" : "cast_out_" + std::to_string(index), logical_bytes / 2U,
                        "bfloat16");
      plugins.push_back(
          cast_plugin("cast_" + std::to_string(sequence - 1), sequence++, a65_out, previous));
    }
  }
  const json manifest{{"name", "modelpack-mla-a65-pitch"},
                      {"model_sdk_version", "2.1.0"},
                      {"input_nodes", json::array({model_input})},
                      {"plugins", plugins}};
  std::ofstream output(path);
  require(output.is_open(), "failed to create synthetic MLA-to-A65 MPK");
  output << manifest.dump(2);
  require(output.good(), "failed to write synthetic MLA-to-A65 MPK");
}

// Tails whose last MLA has two bfloat16 output lanes (split by an unpack view) feeding different
// consumers.
enum class BranchedTail {
  // lane A -> terminal A65; lane B -> public cast, ranked before the A65.
  PublicCastBesideA65,
  // lane B -> cast -> terminal A65; lane A -> public cast, ranked after the A65.
  PublicCastAfterA65,
  // The same lanes, with the public cast ranked before the A65.
  PublicCastBeforeA65,
};

// `mla_count` MLA stages chained directly, then the lane split and the branches of `tail`.
// `slice_views` splits the lanes with two slice views, as compiled models do, instead of an unpack.
// `a65_dtype` is the dtype of the A65 output, such as int32 for a token.
void write_branched_tail_manifest(const std::filesystem::path& path, const std::size_t mla_count,
                                  const BranchedTail tail, const bool slice_views = false,
                                  const std::string& a65_dtype = "float32") {
  using json = nlohmann::ordered_json;
  const auto node = [](const std::string& name, const std::uint64_t bytes, const std::string& dtype,
                       const json& shape) {
    return json{{"name", name}, {"size", bytes}, {"dtype", dtype}, {"shape", shape}};
  };
  const auto config_type = [](const json& tensor) {
    return json::array({{{"scalar", tensor["dtype"]}, {"shape", tensor["shape"]}}});
  };
  const json model_input = node("input", 16U, "float32", {1, 4});
  const json lane_shape = {1, 1225};
  const json root = slice_views ? node("mla_root", 4900U, "bfloat16", {1, 2450})
                                : node("mla_root", 4900U, "int8", {1, 4900});
  const json lane_a = node("lane_a", 2450U, "bfloat16", lane_shape);
  const json lane_b = node("lane_b", 2450U, "bfloat16", lane_shape);
  json plugins = json::array();
  int sequence = 1;
  json previous = model_input;
  for (std::size_t index = 0U; index < mla_count; ++index) {
    const bool last = index + 1U == mla_count;
    const json out = last ? root : node("mla_mid_" + std::to_string(index), 16U, "float32", {1, 4});
    plugins.push_back({{"name", "MLA_" + std::to_string(index)},
                       {"sequence", sequence++},
                       {"processor", "MLA"},
                       {"type", "sgpProcess"},
                       {"config_params",
                        {{"desired_batch_size", 1},
                         {"actual_batch_size", 1},
                         {"number_of_quads_to_user", 4},
                         {"input_types", config_type(previous)},
                         {"output_types", config_type(out)}}},
                       {"input_nodes", json::array({previous})},
                       {"output_nodes", json::array({out})},
                       {"resources", {{"executable", mla_elf_name(index)}}}});
    previous = out;
  }
  if (slice_views) {
    for (const json& lane : {lane_a, lane_b}) {
      const int begin = &lane == &lane_a ? 0 : 1225;
      plugins.push_back({{"name", "slice_" + lane["name"].get<std::string>()},
                         {"sequence", sequence++},
                         {"processor", "EV74"},
                         {"type", "sgpProcess"},
                         {"config_params",
                          {{"desired_batch_size", 1},
                           {"actual_batch_size", 1},
                           {"kernel", "slice_transform"},
                           {"params",
                            {{"begin", {0, begin}},
                             {"end", {1, begin + 1225}},
                             {"input_shape", root["shape"]},
                             {"output_shape", lane_shape},
                             {"input_shapes", json::array({root["shape"]})},
                             {"output_shapes", json::array({lane_shape})}}}}},
                         {"input_nodes", json::array({root})},
                         {"output_nodes", json::array({lane})},
                         {"resources", {{"executable", "kernel_name_tbd"}}}});
    }
  } else {
    plugins.push_back({{"name", "unpack"},
                       {"sequence", sequence++},
                       {"processor", "EV74"},
                       {"type", "sgpProcess"},
                       {"config_params",
                        {{"desired_batch_size", 1},
                         {"actual_batch_size", 1},
                         {"kernel", "unpack_transform"},
                         {"params",
                          {{"tensor_types", {"bfloat16", "bfloat16"}},
                           {"tensor_shapes", json::array({lane_shape, lane_shape})},
                           {"input_shapes", json::array({root["shape"]})},
                           {"output_shapes", json::array({lane_shape, lane_shape})}}}}},
                       {"input_nodes", json::array({root})},
                       {"output_nodes", json::array({lane_a, lane_b})},
                       {"resources", {{"executable", "kernel_name_tbd"}}}});
  }
  const json a65_out = node("output", 4900U, a65_dtype, lane_shape);
  const auto a65 = [&](const json& input) {
    return json{{"name", "APU_a65"},
                {"sequence", sequence++},
                {"processor", "A65"},
                {"type", "sgpProcess"},
                {"config_params",
                 {{"input_names", json::array({"host_input"})},
                  {"input_types", config_type(input)},
                  {"output_types", config_type(a65_out)}}},
                {"input_nodes", json::array({input})},
                {"output_nodes", json::array({a65_out})},
                {"resources", {{"executable", "host.so"}}}};
  };
  if (tail == BranchedTail::PublicCastBesideA65) {
    plugins.push_back(make_cast_plugin("cast_public", sequence++, lane_b,
                                       node("cast_public_out", 4900U, "float32", lane_shape)));
    plugins.push_back(a65(lane_a));
  } else {
    const json fed = node("cast_feed_out", 4900U, "float32", lane_shape);
    const json post = node("cast_public_out", 4900U, "float32", lane_shape);
    plugins.push_back(make_cast_plugin("cast_feed", sequence++, lane_b, fed));
    if (tail == BranchedTail::PublicCastBeforeA65)
      plugins.push_back(make_cast_plugin("cast_public", sequence++, lane_a, post));
    plugins.push_back(a65(fed));
    if (tail == BranchedTail::PublicCastAfterA65)
      plugins.push_back(make_cast_plugin("cast_public", sequence++, lane_a, post));
  }
  // The two terminal values need an exact ordered publication, as in the other multi-terminal
  // packs.
  const json public_out = node("cast_public_out", 4900U, "float32", lane_shape);
  plugins.push_back(
      {{"name", "PassThrough"},
       {"sequence", sequence},
       {"processor", "EV74"},
       {"type", "sgpProcess"},
       {"config_params",
        {{"desired_batch_size", 1},
         {"actual_batch_size", 1},
         {"kernel", "pass_through"},
         {"params", json::object()}}},
       {"input_nodes", json::array({public_out, a65_out})},
       {"output_nodes", json::array({node("pass_public", 4900U, "float32", lane_shape),
                                     node("pass_a65", 4900U, a65_dtype, lane_shape)})},
       {"resources", nullptr}});
  const json manifest{{"name", "modelpack-branched-tail"},
                      {"model_sdk_version", "2.1.0"},
                      {"input_nodes", json::array({model_input})},
                      {"plugins", plugins}};
  std::ofstream output(path);
  require(output.is_open(), "failed to create synthetic branched-tail MPK");
  output << manifest.dump(2);
  require(output.good(), "failed to write synthetic branched-tail MPK");
}

// A single-input A65 module from `in_shape` to `out_shape`, both float32. `view` writes the TVM
// `__nop` form that shares the input storage (an address-only reshape); otherwise the module is a
// materializing call.
void write_unary_host_module(const std::filesystem::path& path, const nlohmann::json& in_shape,
                             const nlohmann::json& out_shape, const bool view) {
  using json = nlohmann::json;
  const nlohmann::ordered_json graph_json{
      {"nodes", json::array({{{"op", "null"}, {"name", "host_input"}, {"inputs", json::array()}},
                             {{"op", "tvm_op"},
                              {"name", view ? "reshape_nop" : "identity"},
                              {"attrs",
                               {{"func_name", view ? "__nop" : "fused_identity"},
                                {"num_inputs", "1"},
                                {"num_outputs", "1"}}},
                              {"inputs", json::array({json::array({0, 0, 0})})}}})},
      {"arg_nodes", json::array({0})},
      {"heads", json::array({json::array({1, 0, 0})})},
      {"attrs",
       {{"shape", json::array({"list_shape", json::array({in_shape, out_shape})})},
        {"dltype", json::array({"list_str", json::array({"float32", "float32"})})},
        {"storage_id", json::array({"list_int", json::array({0, view ? 0 : 1})})}}},
      {"node_row_ptr", json::array({0, 1, 2})}};
  const std::string graph = graph_json.dump(2);
  require(graph.starts_with("{\n  \"nodes\": ["),
          "synthetic A65 graph lost the frozen TVM GraphExecutor marker");
  std::string prefix(64U, '\0');
  prefix[0] = static_cast<char>(0x7fU);
  prefix[1] = 'E';
  prefix[2] = 'L';
  prefix[3] = 'F';
  prefix[4] = 2;
  prefix[5] = 1;
  prefix[16] = 3;                       // ET_DYN
  prefix[18] = static_cast<char>(183U); // EM_AARCH64
  std::ofstream output(path, std::ios::binary | std::ios::trunc);
  require(output.is_open(), "failed to create synthetic A65 module");
  output.write(prefix.data(), static_cast<std::streamsize>(prefix.size()));
  output.write(graph.data(), static_cast<std::streamsize>(graph.size()));
  output.put('\0');
  require(output.good(), "failed to write synthetic A65 module");
}

// Tails where CVU work other than a cast sits between the last MLA and a terminal A65.
enum class CvuTailA65 {
  // MLA -> dequantize -> A65.
  Dequantize,
  // MLA -> detessellate -> dequantize -> A65.
  DetessDequantize,
  // MLA -> dequantize -> A65 that is only a reshape view of its input.
  DequantizeView,
  // lane A -> dequantize -> A65 reshape view; lane B -> dequantize. Both are model outputs.
  DequantizeViewBesideDequantize,
};

struct CvuTailA65Shapes {
  nlohmann::json a65_input;
  nlohmann::json a65_output;
  std::uint64_t mla_output_bytes = 0U;
};

CvuTailA65Shapes cvu_tail_a65_shapes(const CvuTailA65 tail) {
  using json = nlohmann::json;
  switch (tail) {
  case CvuTailA65::Dequantize:
    return {json{1, 1225}, json{1, 1225}, 1225U};
  case CvuTailA65::DetessDequantize:
    return {json{1, 2, 2, 4}, json{1, 2, 2, 4}, 16U};
  case CvuTailA65::DequantizeView:
    return {json{1, 1225}, json{1, 35, 35}, 1225U};
  case CvuTailA65::DequantizeViewBesideDequantize:
    return {json{1, 1225}, json{1, 35, 35}, 2450U};
  }
  return {};
}

void write_cvu_tail_a65_manifest(const std::filesystem::path& path, const CvuTailA65 tail) {
  using json = nlohmann::ordered_json;
  const auto shapes = cvu_tail_a65_shapes(tail);
  const auto node = [](const std::string& name, const std::uint64_t bytes, const std::string& dtype,
                       const json& shape) {
    return json{{"name", name}, {"size", bytes}, {"dtype", dtype}, {"shape", shape}};
  };
  const auto config_type = [](const json& tensor) {
    return json::array({{{"scalar", tensor["dtype"]}, {"shape", tensor["shape"]}}});
  };
  const auto dequantize = [&](const std::string& name, const int sequence, const json& in,
                              const json& out) {
    return json{{"name", name},
                {"sequence", sequence},
                {"processor", "EV74"},
                {"type", "sgpProcess"},
                {"config_params",
                 {{"desired_batch_size", 1},
                  {"actual_batch_size", 1},
                  {"kernel", "dequantization_transform"},
                  {"params",
                   {{"channel_params", json::array({json::array({32.0, -128})})},
                    {"input_data_type", "int8"},
                    {"input_shapes", json::array({in["shape"]})},
                    {"output_shapes", json::array({out["shape"]})}}}}},
                {"input_nodes", json::array({in})},
                {"output_nodes", json::array({out})},
                {"resources", {{"executable", "kernel_name_tbd"}}}};
  };
  const bool two_lanes = tail == CvuTailA65::DequantizeViewBesideDequantize;
  const json model_input = node("input", 16U, "float32", {1, 4});
  // The detessellation stage reads its input as a byte carrier; the MLA output itself is typed
  // with the frame shape.
  const json mla_bytes_shape = json::array({1, shapes.mla_output_bytes});
  const json mla_out =
      node("mla_out", shapes.mla_output_bytes, "int8",
           tail == CvuTailA65::DetessDequantize ? json(shapes.a65_input) : mla_bytes_shape);
  json plugins = json::array();
  int sequence = 1;
  plugins.push_back({{"name", "MLA_0"},
                     {"sequence", sequence++},
                     {"processor", "MLA"},
                     {"type", "sgpProcess"},
                     {"config_params",
                      {{"desired_batch_size", 1},
                       {"actual_batch_size", 1},
                       {"number_of_quads_to_user", 4},
                       {"input_types", config_type(model_input)},
                       {"output_types", config_type(mla_out)}}},
                     {"input_nodes", json::array({model_input})},
                     {"output_nodes", json::array({mla_out})},
                     {"resources", {{"executable", "model.elf"}}}});
  json quantized = mla_out;
  json quantized_b;
  if (tail == CvuTailA65::DetessDequantize) {
    quantized = node("detess_out", 16U, "int8", shapes.a65_input);
    plugins.push_back({{"name", "detess"},
                       {"sequence", sequence++},
                       {"processor", "EV74"},
                       {"type", "sgpProcess"},
                       {"config_params",
                        {{"desired_batch_size", 1},
                         {"actual_batch_size", 1},
                         {"kernel", "detessellation_transform"},
                         {"params",
                          {{"slice_shape", {1, 1, 4}},
                           {"frame_shape", shapes.a65_input},
                           {"align_c16", false},
                           {"cblock", false},
                           {"frame_type", "int8"},
                           {"input_shapes", json::array({mla_bytes_shape})},
                           {"output_shapes", json::array({shapes.a65_input})}}}}},
                       {"input_nodes", json::array({mla_out})},
                       {"output_nodes", json::array({quantized})},
                       {"resources", {{"executable", "kernel_name_tbd"}}}});
  } else if (two_lanes) {
    const json lane_shape = {1, 1225};
    quantized = node("lane_a", 1225U, "int8", lane_shape);
    quantized_b = node("lane_b", 1225U, "int8", lane_shape);
    plugins.push_back({{"name", "unpack"},
                       {"sequence", sequence++},
                       {"processor", "EV74"},
                       {"type", "sgpProcess"},
                       {"config_params",
                        {{"desired_batch_size", 1},
                         {"actual_batch_size", 1},
                         {"kernel", "unpack_transform"},
                         {"params",
                          {{"tensor_types", {"int8", "int8"}},
                           {"tensor_shapes", json::array({lane_shape, lane_shape})},
                           {"input_shapes", json::array({mla_bytes_shape})},
                           {"output_shapes", json::array({lane_shape, lane_shape})}}}}},
                       {"input_nodes", json::array({mla_out})},
                       {"output_nodes", json::array({quantized, quantized_b})},
                       {"resources", {{"executable", "kernel_name_tbd"}}}});
  }
  const std::uint64_t float_bytes = quantized["size"].get<std::uint64_t>() * 4U;
  const json a65_in = node("dequant_0_out", float_bytes, "float32", shapes.a65_input);
  const json a65_out = node("a65_out", float_bytes, "float32", shapes.a65_output);
  plugins.push_back(dequantize("dequant_0", sequence++, quantized, a65_in));
  plugins.push_back({{"name", "APU_a65"},
                     {"sequence", sequence++},
                     {"processor", "A65"},
                     {"type", "sgpProcess"},
                     {"config_params",
                      {{"input_names", json::array({"host_input"})},
                       {"input_types", config_type(a65_in)},
                       {"output_types", config_type(a65_out)}}},
                     {"input_nodes", json::array({a65_in})},
                     {"output_nodes", json::array({a65_out})},
                     {"resources", {{"executable", "host.so"}}}});
  if (two_lanes) {
    const json lane_b_out = node("dequant_1_out", float_bytes, "float32", shapes.a65_input);
    plugins.push_back(dequantize("dequant_1", sequence++, quantized_b, lane_b_out));
    plugins.push_back(
        {{"name", "PassThrough"},
         {"sequence", sequence},
         {"processor", "EV74"},
         {"type", "sgpProcess"},
         {"config_params",
          {{"desired_batch_size", 1},
           {"actual_batch_size", 1},
           {"kernel", "pass_through"},
           {"params", json::object()}}},
         {"input_nodes", json::array({a65_out, lane_b_out})},
         {"output_nodes",
          json::array({node("pass_a65", float_bytes, "float32", shapes.a65_output),
                       node("pass_dequant_1", float_bytes, "float32", shapes.a65_input)})},
         {"resources", nullptr}});
  }
  const json manifest{{"name", "modelpack-cvu-tail-a65"},
                      {"model_sdk_version", "2.1.0"},
                      {"input_nodes", json::array({model_input})},
                      {"plugins", plugins}};
  std::ofstream output(path);
  require(output.is_open(), "failed to create synthetic CVU-tail MPK");
  output << manifest.dump(2);
  require(output.good(), "failed to write synthetic CVU-tail MPK");
}

void write_a65_join_device_boundary_manifest(const std::filesystem::path& path) {
  std::ofstream output(path);
  require(output.is_open(), "failed to create synthetic A65 join MPK");
  output << R"json({
    "name":"modelpack-a65-join-device-boundary","model_sdk_version":"2.1.0",
    "input_nodes":[{"name":"input","size":16,"dtype":"float32","shape":[1,4]}],
    "plugins":[
      {"name":"MLA_0","sequence":1,"processor":"MLA","type":"sgpProcess",
       "config_params":{"desired_batch_size":1,"actual_batch_size":1,
                        "number_of_quads_to_user":4,
                        "input_types":[{"scalar":"float32","shape":[1,4]}],
                        "output_types":[{"scalar":"float32","shape":[1,1225]}]},
       "input_nodes":[{"name":"input","size":16,"dtype":"float32","shape":[1,4]}],
       "output_nodes":[{"name":"mla_root","size":4900,"dtype":"float32","shape":[1,1225]}],
       "resources":{"executable":"first.elf"}},
      {"name":"APU_1","sequence":2,"processor":"A65","type":"sgpProcess",
       "config_params":{"input_names":["root_input"],
                        "input_types":[{"scalar":"float32","shape":[1,1225]}],
                        "output_types":[{"scalar":"float32","shape":[1,1225]}]},
       "input_nodes":[{"name":"mla_root","size":4900,"dtype":"float32","shape":[1,1225]}],
       "output_nodes":[{"name":"host_mid","size":4900,"dtype":"float32","shape":[1,1225]}],
       "resources":{"executable":"host_one.so"}},
      {"name":"APU_2","sequence":3,"processor":"A65","type":"sgpProcess",
       "config_params":{"input_names":["root_input","chain_input"],
                        "input_types":[{"scalar":"float32","shape":[1,1225]},
                                       {"scalar":"float32","shape":[1,1225]}],
                        "output_types":[{"scalar":"float32","shape":[1,1225]}]},
       "input_nodes":[{"name":"mla_root","size":4900,"dtype":"float32","shape":[1,1225]},
                      {"name":"host_mid","size":4900,"dtype":"float32","shape":[1,1225]}],
       "output_nodes":[{"name":"host_join","size":4900,"dtype":"float32","shape":[1,1225]}],
       "resources":{"executable":"host_join.so"}},
      {"name":"cast_after_cpu","sequence":4,"processor":"EV74","type":"sgpProcess",
       "config_params":{"desired_batch_size":1,"actual_batch_size":1,
                        "kernel":"cast_transform",
                        "params":{"out_dtype":"bfloat16",
                                  "input_shapes":[[1,1225]],
                                  "output_shapes":[[1,1225]]}},
       "input_nodes":[{"name":"host_join","size":4900,"dtype":"float32","shape":[1,1225]}],
       "output_nodes":[{"name":"cast_out","size":2450,"dtype":"bfloat16","shape":[1,1225]}]},
      {"name":"MLA_4","sequence":5,"processor":"MLA","type":"sgpProcess",
       "config_params":{"desired_batch_size":1,"actual_batch_size":1,
                        "number_of_quads_to_user":4,
                        "input_types":[{"scalar":"bfloat16","shape":[1,1225]}],
                        "output_types":[{"scalar":"bfloat16","shape":[1,1225]}]},
       "input_nodes":[{"name":"cast_out","size":2450,"dtype":"bfloat16","shape":[1,1225]}],
       "output_nodes":[{"name":"output","size":2450,"dtype":"bfloat16","shape":[1,1225]}],
       "resources":{"executable":"last.elf"}}
    ]
  })json";
  require(output.good(), "failed to write synthetic A65 join MPK");
}

void write_manifest(const std::filesystem::path& path) {
  std::ofstream output(path);
  require(output.is_open(), "failed to create synthetic multi-MLA MPK");
  output << R"json({
    "name":"modelpack-two-mla","model_sdk_version":"2.0.0",
    "input_nodes":[{"name":"input","size":64,"dtype":"int8","shape":[1,64]}],
    "plugins":[
      {"name":"MLA_encoder","sequence":1,"processor":"MLA","type":"sgpProcess",
       "config_params":{"desired_batch_size":1,"actual_batch_size":1,
                        "number_of_quads_to_user":4,
                        "input_types":[{"scalar":"int8","shape":[1,64]}],
                        "output_types":[{"scalar":"int8","shape":[1,64]}]},
       "input_nodes":[{"name":"input","size":64,"dtype":"int8","shape":[1,64]}],
       "output_nodes":[{"name":"encoded","size":64,"dtype":"int8","shape":[1,64]}],
       "resources":{"executable":"encoder.so"}},
      {"name":"MLA_decoder","sequence":2,"processor":"MLA","type":"sgpProcess",
       "config_params":{"desired_batch_size":1,"actual_batch_size":1,
                        "number_of_quads_to_user":4,
                        "input_types":[{"scalar":"int8","shape":[1,64]}],
                        "output_types":[{"scalar":"int8","shape":[1,64]}]},
       "input_nodes":[{"name":"encoded","size":64,"dtype":"int8","shape":[1,64]}],
       "output_nodes":[{"name":"decoded","size":64,"dtype":"int8","shape":[1,64]}],
       "resources":{"executable":"decoder.elf"}},
      {"name":"publish","sequence":3,"processor":"EV74","type":"sgpProcess",
       "config_params":{"desired_batch_size":1,"actual_batch_size":1,
                        "kernel":"pass_through","params":{}},
       "input_nodes":[{"name":"decoded","size":64,"dtype":"int8","shape":[1,64]}],
       "output_nodes":[{"name":"output","size":64,"dtype":"int8","shape":[1,64]}]}
    ]
  })json";
  require(output.good(), "failed to write synthetic multi-MLA MPK");
}

void write_boxdecode_cast_tail_manifest(const std::filesystem::path& path,
                                        const std::string& mla_scalar,
                                        const std::string& cast_output_scalar,
                                        const std::uint64_t input_elements,
                                        const std::uint64_t output_elements) {
  const auto scalar_bytes = [](const std::string& scalar) -> std::uint64_t {
    if (scalar == "bfloat16" || scalar == "float16")
      return 2U;
    if (scalar == "float32")
      return 4U;
    return 1U;
  };
  const std::string model_input_scalar = mla_scalar == "bfloat16" ? "float32" : "bfloat16";
  const auto model_input_bytes = input_elements * scalar_bytes(model_input_scalar);
  const auto input_bytes = input_elements * scalar_bytes(mla_scalar);
  const auto output_bytes = output_elements * scalar_bytes(cast_output_scalar);
  std::ofstream output(path);
  require(output.is_open(), "failed to create synthetic MLA-to-Cast MPK");
  output << R"json({
    "name":"modelpack-boxdecode-cast-tail","model_sdk_version":"2.1.0",
    "input_nodes":[{"name":"input","size":)json"
         << model_input_bytes << R"json(,"dtype":")json" << model_input_scalar
         << R"json(","shape":[1,)json" << input_elements << R"json(]}],
    "plugins":[
      {"name":"pre_cast","sequence":1,"processor":"EV74","type":"sgpProcess",
       "config_params":{"desired_batch_size":1,"actual_batch_size":1,
                        "kernel":"cast_transform",
                        "params":{"out_dtype":")json"
         << mla_scalar << R"json(","input_shapes":[[1,)json" << input_elements
         << R"json(]],"output_shapes":[[1,)json" << input_elements << R"json(]]}},
       "input_nodes":[{"name":"input","size":)json"
         << model_input_bytes << R"json(,"dtype":")json" << model_input_scalar
         << R"json(","shape":[1,)json" << input_elements << R"json(]}],
       "output_nodes":[{"name":"mla_input","size":)json"
         << input_bytes << R"json(,"dtype":")json" << mla_scalar << R"json(","shape":[1,)json"
         << input_elements << R"json(]}]},
      {"name":"MLA_0","sequence":2,"processor":"MLA","type":"sgpProcess",
       "config_params":{"desired_batch_size":1,"actual_batch_size":1,
                        "number_of_quads_to_user":4,
                        "input_types":[{"scalar":")json"
         << mla_scalar << R"json(","shape":[1,)json" << input_elements << R"json(]}],
                        "output_types":[{"scalar":")json"
         << mla_scalar << R"json(","shape":[1,)json" << input_elements << R"json(]}]},
       "input_nodes":[{"name":"mla_input","size":)json"
         << input_bytes << R"json(,"dtype":")json" << mla_scalar << R"json(","shape":[1,)json"
         << input_elements << R"json(]}],
       "output_nodes":[{"name":"mla_head","size":)json"
         << input_bytes << R"json(,"dtype":")json" << mla_scalar << R"json(","shape":[1,)json"
         << input_elements << R"json(]}],
       "resources":{"executable":"model.elf"}},
      {"name":"cast_head","sequence":3,"processor":"EV74","type":"sgpProcess",
       "config_params":{"desired_batch_size":1,"actual_batch_size":1,
                        "kernel":"cast_transform",
                        "params":{"out_dtype":")json"
         << cast_output_scalar << R"json(","input_shapes":[[1,)json" << input_elements
         << R"json(]],"output_shapes":[[1,)json" << output_elements << R"json(]]}},
       "input_nodes":[{"name":"mla_head","size":)json"
         << input_bytes << R"json(,"dtype":")json" << mla_scalar << R"json(","shape":[1,)json"
         << input_elements << R"json(]}],
       "output_nodes":[{"name":"class_prob_0","size":)json"
         << output_bytes << R"json(,"dtype":")json" << cast_output_scalar
         << R"json(","shape":[1,)json" << output_elements << R"json(]}]}
    ]
  })json";
  require(output.good(), "failed to write synthetic MLA-to-Cast MPK");
}

void write_boxdecode_relation_tail_manifest(const std::filesystem::path& path,
                                            const bool interleave_materializers,
                                            const bool add_unused_relation = false) {
  using json = nlohmann::ordered_json;
  const auto node = [](const std::string& name, const std::uint64_t size) {
    return json{{"name", name}, {"type", "buffer"}, {"size", size}};
  };
  json plugins = json::array();
  plugins.push_back(
      {{"name", "MLA_0"},
       {"sequence", 1},
       {"processor", "MLA"},
       {"type", "sgpProcess"},
       {"config_params",
        {{"desired_batch_size", 1},
         {"actual_batch_size", 1},
         {"number_of_quads_to_user", 4},
         {"input_types", json::array({{{"scalar", "float32"}, {"shape", {1, 4}}}})},
         {"output_types", json::array({{{"scalar", "int8"}, {"shape", {1, 2016}}}})}}},
       {"input_nodes", json::array({node("input", 16U)})},
       {"output_nodes", json::array({node("mla_root", 2016U)})},
       {"resources", {{"executable", "model.elf"}}}});
  plugins.push_back(
      {{"name", "unpack"},
       {"sequence", 2},
       {"processor", "EV74"},
       {"type", "sgpProcess"},
       {"config_params",
        {{"desired_batch_size", 1},
         {"actual_batch_size", 1},
         {"kernel", "unpack_transform"},
         {"params",
          {{"tensor_types", {"int8", "int8", "int8", "int8", "int8", "int8"}},
           {"tensor_shapes", json::array({{1, 4, 4, 16},
                                          {1, 2, 2, 16},
                                          {1, 1, 1, 16},
                                          {1, 4, 4, 80},
                                          {1, 2, 2, 80},
                                          {1, 1, 1, 80}})},
           {"input_shapes", json::array({{1, 2016}})},
           {"output_shapes", json::array({{1, 4, 4, 16},
                                          {1, 2, 2, 16},
                                          {1, 1, 1, 16},
                                          {1, 4, 4, 80},
                                          {1, 2, 2, 80},
                                          {1, 1, 1, 80}})}}}}},
       {"input_nodes", json::array({node("mla_root", 2016U)})},
       {"output_nodes", json::array({node("bbox_parent_0", 256U), node("bbox_parent_1", 64U),
                                     node("bbox_parent_2", 16U), node("class_raw_0", 1280U),
                                     node("class_raw_1", 320U), node("class_raw_2", 80U)})},
       {"resources", {{"executable", "kernel_name_tbd"}}}});

  const std::array<std::array<std::int64_t, 4U>, 3U> bbox_shapes{
      std::array<std::int64_t, 4U>{1, 4, 4, 16}, std::array<std::int64_t, 4U>{1, 2, 2, 16},
      std::array<std::int64_t, 4U>{1, 1, 1, 16}};
  const std::array<std::uint64_t, 3U> bbox_parent_bytes{256U, 64U, 16U};
  const std::array<std::uint64_t, 3U> bbox_raw_bytes{64U, 16U, 4U};
  const std::array<std::uint64_t, 3U> bbox_fp32_bytes{256U, 64U, 16U};
  std::array<json, 3U> slices;
  std::array<json, 3U> bbox_dequants;
  for (std::size_t head = 0U; head < 3U; ++head) {
    auto output_shape = bbox_shapes[head];
    output_shape[3] = 4;
    slices[head] = {{"name", "slice_" + std::to_string(head)},
                    {"processor", "EV74"},
                    {"type", "sgpProcess"},
                    {"config_params",
                     {{"desired_batch_size", 1},
                      {"actual_batch_size", 1},
                      {"kernel", "slice_transform"},
                      {"params",
                       {{"begin", {0, 0, 0, 0}},
                        {"end", {output_shape[0], output_shape[1], output_shape[2], 4}},
                        {"input_shape", bbox_shapes[head]},
                        {"output_shape", output_shape},
                        {"input_shapes", json::array({bbox_shapes[head]})},
                        {"output_shapes", json::array({output_shape})}}}}},
                    {"input_nodes", json::array({node("bbox_parent_" + std::to_string(head),
                                                      bbox_parent_bytes[head])})},
                    {"output_nodes",
                     json::array({node("bbox_raw_" + std::to_string(head), bbox_raw_bytes[head])})},
                    {"resources", {{"executable", "kernel_name_tbd"}}}};
    bbox_dequants[head] = {
        {"name", "dequant_bbox_" + std::to_string(head)},
        {"processor", "EV74"},
        {"type", "sgpProcess"},
        {"config_params",
         {{"desired_batch_size", 1},
          {"actual_batch_size", 1},
          {"kernel", "dequantization_transform"},
          {"params",
           {{"channel_params", json::array({json::array({32.0, -128})})},
            {"input_data_type", "int8"},
            {"input_shapes", json::array({output_shape})},
            {"output_shapes", json::array({output_shape})}}}}},
        {"input_nodes",
         json::array({node("bbox_raw_" + std::to_string(head), bbox_raw_bytes[head])})},
        {"output_nodes",
         json::array({node("bbox_" + std::to_string(head), bbox_fp32_bytes[head])})},
        {"resources", {{"executable", "kernel_name_tbd"}}}};
  }
  int sequence = 3;
  if (interleave_materializers) {
    for (std::size_t head = 0U; head < 3U; ++head) {
      slices[head]["sequence"] = sequence++;
      plugins.push_back(slices[head]);
      bbox_dequants[head]["sequence"] = sequence++;
      plugins.push_back(bbox_dequants[head]);
    }
  } else {
    for (auto& slice : slices) {
      slice["sequence"] = sequence++;
      plugins.push_back(slice);
    }
    for (auto& dequant : bbox_dequants) {
      dequant["sequence"] = sequence++;
      plugins.push_back(dequant);
    }
  }

  const std::array<std::array<std::int64_t, 4U>, 3U> class_shapes{
      std::array<std::int64_t, 4U>{1, 4, 4, 80}, std::array<std::int64_t, 4U>{1, 2, 2, 80},
      std::array<std::int64_t, 4U>{1, 1, 1, 80}};
  const std::array<std::uint64_t, 3U> class_raw_bytes{1280U, 320U, 80U};
  const std::array<std::uint64_t, 3U> class_fp32_bytes{5120U, 1280U, 320U};
  for (std::size_t head = 0U; head < 3U; ++head) {
    plugins.push_back(
        {{"name", "dequant_class_" + std::to_string(head)},
         {"sequence", sequence++},
         {"processor", "EV74"},
         {"type", "sgpProcess"},
         {"config_params",
          {{"desired_batch_size", 1},
           {"actual_batch_size", 1},
           {"kernel", "dequantization_transform"},
           {"params",
            {{"channel_params", json::array({json::array({8.0, -128})})},
             {"input_data_type", "int8"},
             {"input_shapes", json::array({class_shapes[head]})},
             {"output_shapes", json::array({class_shapes[head]})}}}}},
         {"input_nodes",
          json::array({node("class_raw_" + std::to_string(head), class_raw_bytes[head])})},
         {"output_nodes",
          json::array({node("class_prob_" + std::to_string(head), class_fp32_bytes[head])})},
         {"resources", {{"executable", "kernel_name_tbd"}}}});
  }
  if (add_unused_relation) {
    plugins.push_back({{"name", "unused_slice"},
                       {"sequence", sequence++},
                       {"processor", "EV74"},
                       {"type", "sgpProcess"},
                       {"config_params",
                        {{"desired_batch_size", 1},
                         {"actual_batch_size", 1},
                         {"kernel", "slice_transform"},
                         {"params",
                          {{"begin", {0, 0, 0, 0}},
                           {"end", {1, 4, 4, 4}},
                           {"input_shape", {1, 4, 4, 16}},
                           {"output_shape", {1, 4, 4, 4}},
                           {"input_shapes", json::array({{1, 4, 4, 16}})},
                           {"output_shapes", json::array({{1, 4, 4, 4}})}}}}},
                       {"input_nodes", json::array({node("bbox_parent_0", 256U)})},
                       {"output_nodes", json::array({node("unused_raw", 64U)})},
                       {"resources", {{"executable", "kernel_name_tbd"}}}});
  }

  json pass_inputs = json::array();
  json pass_outputs = json::array();
  for (std::size_t head = 0U; head < 3U; ++head) {
    pass_inputs.push_back(node("bbox_" + std::to_string(head), bbox_fp32_bytes[head]));
    pass_outputs.push_back(node("pass_bbox_" + std::to_string(head), bbox_fp32_bytes[head]));
  }
  for (std::size_t head = 0U; head < 3U; ++head) {
    pass_inputs.push_back(node("class_prob_" + std::to_string(head), class_fp32_bytes[head]));
    pass_outputs.push_back(node("pass_class_" + std::to_string(head), class_fp32_bytes[head]));
  }
  plugins.push_back({{"name", "PassThrough"},
                     {"sequence", sequence},
                     {"processor", "EV74"},
                     {"type", "sgpProcess"},
                     {"config_params",
                      {{"desired_batch_size", 1},
                       {"actual_batch_size", 1},
                       {"kernel", "pass_through"},
                       {"params", json::object()}}},
                     {"input_nodes", std::move(pass_inputs)},
                     {"output_nodes", std::move(pass_outputs)},
                     {"resources", nullptr}});

  json manifest{{"name", interleave_materializers ? "modelpack-interleaved-terminal-relations"
                                                  : "modelpack-prefix-terminal-relations"},
                {"model_sdk_version", "2.1.0"},
                {"input_nodes", json::array({node("input", 16U)})},
                {"plugins", std::move(plugins)}};
  std::ofstream output(path);
  require(output.is_open(), "failed to create synthetic relation-tail MPK");
  output << manifest.dump(2);
  require(output.good(), "failed to write synthetic relation-tail MPK");
}

void write_archive_manifest(const std::filesystem::path& path) {
  std::ofstream output(path);
  require(output.is_open(), "failed to create synthetic archive MPK");
  output << R"json({
    "name":"modelpack-json-preservation","model_sdk_version":"2.0.0",
    "input_nodes":[{"name":"input","size":64,"dtype":"int8","shape":[1,64]}],
    "plugins":[
      {"name":"MLA_0","sequence":1,"processor":"MLA","type":"sgpProcess",
       "config_params":{"desired_batch_size":1,"actual_batch_size":1,
                        "number_of_quads_to_user":4,
                        "input_types":[{"scalar":"int8","shape":[1,64]}],
                        "output_types":[{"scalar":"int8","shape":[1,64]}]},
       "input_nodes":[{"name":"input","size":64,"dtype":"int8","shape":[1,64]}],
       "output_nodes":[{"name":"output","size":64,"dtype":"int8","shape":[1,64]}],
       "resources":{"executable":"model.elf"}}
    ]
  })json";
  require(output.good(), "failed to write synthetic archive MPK");
}

void write_text(const std::filesystem::path& path, const std::string_view text) {
  std::ofstream output(path, std::ios::binary | std::ios::trunc);
  require(output.is_open(), "failed to create synthetic archive JSON");
  output.write(text.data(), static_cast<std::streamsize>(text.size()));
  require(output.good(), "failed to write synthetic archive JSON");
}

std::string read_text(const std::filesystem::path& path) {
  std::ifstream input(path, std::ios::binary);
  require(input.is_open(), "failed to read extracted archive JSON");
  return std::string(std::istreambuf_iterator<char>(input), std::istreambuf_iterator<char>());
}

std::string sha256(const std::string_view bytes) {
  gchar* digest = g_compute_checksum_for_data(
      G_CHECKSUM_SHA256, reinterpret_cast<const guchar*>(bytes.data()), bytes.size());
  require(digest != nullptr, "failed to compute archive JSON SHA-256");
  std::string result(digest);
  g_free(digest);
  return result;
}

std::string shell_quote(const std::string& text) {
  std::string result("'");
  for (const char ch : text) {
    result += ch == '\'' ? "'\\''" : std::string(1U, ch);
  }
  result += '\'';
  return result;
}

simaai::neat::pipeline_internal::sima::SimaPluginStaticManifest
plan_stages(const std::vector<std::shared_ptr<simaai::neat::Node>>& nodes,
            const simaai::neat::ContractCompileInput& input = {}) {
  namespace si = simaai::neat::pipeline_internal::sima;
  si::ManifestBuildDiagnostics diagnostics;
  const auto compiled = simaai::neat::compile_node_contracts(nodes, input, &diagnostics);
  auto manifest =
      simaai::neat::render_manifest_from_compiled_contracts(compiled, input, &diagnostics);
  require(manifest && diagnostics.errors.empty(), "model stage compilation failed");
  if (auto error = si::prepare_kernel_stage_recipes(&*manifest, manifest, {}, {}, {}))
    require(false, "model numerical preparation failed: " + error->message);
  si::finalize_pipeline_storage(*manifest);
  if (auto error = si::finalize_stage_publications(&*manifest))
    require(false, "model publication finalization failed: " + error->message);
  return std::move(*manifest);
}

std::vector<const simaai::neat::pipeline_internal::sima::StageStaticSpec*>
tvm_stages(const simaai::neat::pipeline_internal::sima::SimaPluginStaticManifest& manifest) {
  std::vector<const simaai::neat::pipeline_internal::sima::StageStaticSpec*> result;
  for (const auto& stage : manifest.stages)
    if (stage.tvm_program)
      result.push_back(&stage);
  return result;
}

bool has_policy(const simaai::neat::pipeline_internal::sima::StageStaticSpec& stage,
                simaai::scheduler::client::AllocationPolicy policy) {
  return stage.frame_layout &&
         std::any_of(stage.frame_layout->allocations.begin(), stage.frame_layout->allocations.end(),
                     [&](const auto& allocation) { return allocation.policy == policy; });
}

} // namespace

RUN_TEST(
    "unit_modelpack_multi_mla_plan_test", ([] {
      namespace fs = std::filesystem;
      using simaai::neat::internal::ExecutionStageKind;
      using simaai::neat::internal::ModelPack;
      using simaai::neat::internal::ModelStage;
      using simaai::neat::internal::PipelineType;
      namespace sc = simaai::neat::pipeline_internal::sima::static_contract;
      const auto root = fs::temp_directory_path() / "neat-modelpack-two-mla-unit";
      std::error_code ec;
      fs::remove_all(root, ec);
      fs::create_directories(root / "etc", ec);
      fs::create_directories(root / "lib", ec);
      fs::create_directories(root / "share", ec);
      require(!ec, "failed to create synthetic package layout");
      write_manifest(root / "etc" / "modelpack_two_mla_mpk.json");
      write_monolithic_topology_elf(root / "share" / "encoder.so");
      write_monolithic_topology_elf(root / "share" / "decoder.elf");

      ModelPack model(root.string());
      require(model.execution_admission().eligible(),
              "synthetic package did not pass strict multi-stage admission");
      require(model.mpk_contract().has_value(), "synthetic package lost its MPK contract");
      const auto& mpk = *model.mpk_contract();
      const auto* first_mla =
          simaai::neat::pipeline_internal::sima::get_first_mla_stage_io_contract(mpk);
      const auto* last_mla =
          simaai::neat::pipeline_internal::sima::get_last_mla_stage_io_contract(mpk);
      require(first_mla && first_mla->name == "MLA_encoder" && last_mla &&
                  last_mla->name == "MLA_decoder" &&
                  simaai::neat::pipeline_internal::sima::get_mla_stage_io_contract(mpk) == nullptr,
              "MLA boundary queries must be explicit and the singular query fail ambiguous");
      const auto& route_graph = model.route_graph();
      require(route_graph.mla_plugin_index >= 0 && route_graph.last_mla_plugin_index >= 0 &&
                  route_graph.mla_plugin_index != route_graph.last_mla_plugin_index,
              "route graph must retain distinct first and terminal MLA boundaries");
      const auto plan = model.execution_plan();
      require(plan.pre.empty() && plan.post.empty() && plan.infer.size() == 2U,
              "multi-MLA execution plan must contain exactly two inference stages");
      require(plan.infer[0].kind == ExecutionStageKind::Mla &&
                  plan.infer[0].stage_name == "MLA_encoder" &&
                  plan.infer[1].kind == ExecutionStageKind::Mla &&
                  plan.infer[1].stage_name == "MLA_decoder",
              "ModelPack lost compiler-authored MLA stage order or identity");

      const auto facts = model.stage_facts_for_model_stage(ModelStage::MlaOnly);
      require(facts.size() == 2U && facts[0].mla_compiled.has_value() &&
                  facts[1].mla_compiled.has_value(),
              "ModelPack did not render one typed ProcessMLA contract per MLA stage");
      const auto& first = facts[0].mla_compiled->runtime_contract;
      const auto& second = facts[1].mla_compiled->runtime_contract;
      require(!first.frame_layout && !second.frame_layout,
              "model metadata must not cache speculative storage");
      const auto planned = plan_stages(model.to_nodes(ModelStage::MlaOnly));
      using Ownership = simaai::scheduler::client::FrameOwnership;
      using Policy = simaai::scheduler::client::AllocationPolicy;
      require(planned.stages.size() == 2 && planned.stages[0].frame_layout &&
                  planned.stages[1].frame_layout &&
                  planned.stages[0].frame_layout->ownership == Ownership::Allocate &&
                  planned.stages[1].frame_layout->ownership == Ownership::Allocate &&
                  has_policy(planned.stages[1], Policy::RequireDms),
              "terminal MLA outputs must own a separate DMS buffer group");
      require(first.physical_outputs.size() == 1U && second.physical_inputs.size() == 1U &&
                  second.physical_inputs[0].source_physical_index == -1 &&
                  second.physical_inputs[0].source_byte_offset == 0 &&
                  second.physical_outputs[0].source_byte_offset == 0,
              "the later MLA must import its exact preceding TensorBuffer carrier without "
              "copying it into the terminal output pool");
      require(facts[0].mla_compiled->payload.model_path.ends_with("/share/encoder.so") &&
                  facts[1].mla_compiled->payload.model_path.ends_with("/share/decoder.elf"),
              "an MLA .so/ELF must stay bound to its exact MPK stage identity");

      // Metadata belongs to the selected invocation, not the whole pack. In
      // particular infer_block truncates at the authored terminal before the
      // storage is planned; the unused second MLA must not reappear.
      simaai::neat::internal::InferenceTerminalPolicy selected_terminal;
      selected_terminal.last_stage_name = "MLA_encoder";
      ModelPack truncated_model(root.string(), "application/vnd.simaai.tensor", "INT8", 1, 64, 1, 1,
                                false, {}, {}, PipelineType::Preproc, "decoder", 4, 4, 0, -1, {},
                                {}, selected_terminal,
                                /*cleanup_extracted_model_data=*/false);
      auto selected_nodes = truncated_model.infer_block();
      std::string selected_error;
      const auto selected_facts = simaai::neat::internal::selected_model_fragment_stage_facts(
          selected_nodes, &selected_error);
      require(selected_facts.has_value() && selected_error.empty() &&
                  selected_facts->stage_facts.size() == selected_nodes.size() &&
                  selected_facts->stage_facts.front().size() == 1U &&
                  selected_facts->stage_facts.front().front().stage_name == "MLA_encoder" &&
                  selected_facts->stage_facts.front().front().mla_compiled.has_value(),
              "readonly selected facts must retain terminal truncation and exact MLA identity");
      const auto selected_input = simaai::neat::pipeline_internal::rendered_stage_query::
          mla_input_tensor_info_from_compiled_contract(
              *selected_facts->stage_facts.front().front().mla_compiled);
      require(selected_input.span_size_bytes == 64 && selected_input.logical_dtype == "INT8",
              "selected ingress metadata must use the exact contextual MLA boundary");
      const auto direct_input =
          simaai::neat::pipeline_internal::direct_model_mla_input_info(selected_nodes);
      const auto* direct_contract = simaai::neat::pipeline_internal::direct_model_mla_contract(
          selected_nodes, *selected_facts);
      require(direct_contract == &*selected_facts->stage_facts.front().front().mla_compiled,
              "tail handling must select the exact first MLA contract from the owning facts");
      require(direct_input.has_value() && direct_input->span_size_bytes == 64 &&
                  direct_input->logical_dtype == "INT8",
              "the true selected first MLA must constrain the application ingress");
      auto repeated_nodes = selected_nodes;
      repeated_nodes.push_back(repeated_nodes.front());
      const auto repeated_facts = simaai::neat::internal::selected_model_fragment_stage_facts(
          repeated_nodes, &selected_error);
      require(repeated_facts && repeated_facts->stage_facts.size() == 2U &&
                  repeated_facts->stage_facts[0].size() == 1U &&
                  repeated_facts->stage_facts[1].size() == 1U &&
                  repeated_facts->stage_facts[0].data() != repeated_facts->stage_facts[1].data(),
              "reusing a cached fragment must retain separate occurrence-owned metadata");
      simaai::neat::pipeline_internal::sima::ManifestBuildDiagnostics repeated_diagnostics;
      const auto repeated_contracts =
          simaai::neat::compile_node_contracts(repeated_nodes, {}, &repeated_diagnostics);
      require(repeated_diagnostics.errors.empty() && repeated_contracts.stages.size() == 2U &&
                  repeated_contracts.stages[0].child_stages.size() == 1U &&
                  repeated_contracts.stages[1].child_stages.size() == 1U &&
                  repeated_contracts.stages[0].child_stages[0].processmla &&
                  repeated_contracts.stages[1].child_stages[0].processmla,
              "reused cached fragments must compile by occurrence without changing their source");
      // The owning view is safe even after its caller releases the source list.
      selected_nodes.clear();
      require(
          selected_facts->stage_facts.front().front().mla_compiled->payload.model_path.ends_with(
              "/share/encoder.so"),
          "selected metadata view lost its backing model-node/context ownership");

      // A native Cast before MLA consumes 128 FP32 bytes, whereas the internal
      // MLA consumes 64 BF16 bytes. Read-only ingress inspection must preserve
      // the true first consumer instead of imposing that later MLA's IFM.
      const fs::path transform_package = root.parent_path() / "neat-modelpack-cast-before-mla-unit";
      fs::remove_all(transform_package, ec);
      fs::create_directories(transform_package / "etc", ec);
      fs::create_directories(transform_package / "lib", ec);
      fs::create_directories(transform_package / "share", ec);
      require(!ec, "failed to create transform-before-MLA package layout");
      write_boxdecode_cast_tail_manifest(transform_package / "etc" / "model_mpk.json", "bfloat16",
                                         "float32", 32U, 32U);
      // An address-only relation shares the MLA carrier, leaving the later
      // Cast root's CarrierId above the number of distinct backing carriers.
      {
        const auto path = transform_package / "etc" / "model_mpk.json";
        auto authored = nlohmann::ordered_json::parse(read_text(path));
        auto& plugins = authored["plugins"];
        const auto mla_output = plugins[1]["output_nodes"][0];
        auto alias_output = mla_output;
        alias_output["name"] = "mla_view";
        plugins[2]["sequence"] = 4;
        plugins[2]["input_nodes"][0]["name"] = "mla_view";
        plugins.insert(plugins.begin() + 2,
                       nlohmann::ordered_json{
                           {"name", "mla_view"},
                           {"sequence", 3},
                           {"processor", "EV74"},
                           {"type", "sgpProcess"},
                           {"config_params",
                            {{"desired_batch_size", 1},
                             {"actual_batch_size", 1},
                             {"kernel", "slice_transform"},
                             {"params",
                              {{"begin", {0, 0}},
                               {"end", {1, 32}},
                               {"input_shape", {1, 32}},
                               {"output_shape", {1, 32}},
                               {"input_shapes", {{1, 32}}},
                               {"output_shapes", {{1, 32}}}}}}},
                           {"input_nodes", nlohmann::ordered_json::array({mla_output})},
                           {"output_nodes", nlohmann::ordered_json::array({alias_output})}});
        write_text(path, authored.dump());
      }
      write_monolithic_topology_elf(transform_package / "share" / "model.elf");
      // Exercise the standard MPK archive loader with a complete package layout,
      // rather than relying on the already-extracted directory shortcut.
      const fs::path transform_archive =
          root.parent_path() / "neat-modelpack-cast-before-mla-unit.tar.gz";
      const std::string transform_archive_command =
          "tar -czf " + shell_quote(transform_archive.string()) + " -C " +
          shell_quote(transform_package.string()) + " .";
      require(std::system(transform_archive_command.c_str()) == 0,
              "failed to create transform-before-MLA ModelPack archive");
      {
        ModelPack transform_model(transform_archive.string());
        require(transform_model.execution_admission().eligible(),
                "transform-before-MLA package must pass strict admission");
        const auto transform_nodes = transform_model.to_nodes(ModelStage::Full);
        const auto transform_facts = simaai::neat::internal::selected_model_fragment_stage_facts(
            transform_nodes, &selected_error);
        require(
            transform_facts.has_value() && selected_error.empty() &&
                !transform_facts->stage_facts.empty() &&
                !transform_facts->stage_facts.front().empty() &&
                transform_facts->stage_facts.front().front().processcvu_contract.has_value() &&
                !transform_facts->stage_facts.front().front().mla_compiled.has_value() &&
                std::any_of(transform_facts->stage_facts.front().begin(),
                            transform_facts->stage_facts.front().end(),
                            [](const auto& fact) { return fact.mla_compiled.has_value(); }) &&
                !simaai::neat::pipeline_internal::direct_model_mla_contract(transform_nodes,
                                                                            *transform_facts) &&
                !simaai::neat::pipeline_internal::direct_model_mla_input_info(transform_nodes),
            "a native transform before MLA must not expose its internal IFM as source authority");
        const auto transform_stages = transform_facts->stage_facts.front();
        const auto& ingress_cast = *transform_stages.front().processcvu_contract;
        require(ingress_cast.payload.input_dtype == "FP32" &&
                    ingress_cast.payload.output_dtype == "BF16" &&
                    ingress_cast.payload.input_tensors.size() == 1U &&
                    ingress_cast.payload.input_tensors.front().descriptor().storage.nbytes ==
                        128U &&
                    ingress_cast.payload.output_tensors.size() == 1U &&
                    ingress_cast.payload.output_tensors.front().descriptor().storage.nbytes == 64U,
                "the true first Cast must retain its exact FP32 ingress and BF16 output spans");
        const auto internal_mla =
            std::find_if(transform_stages.begin(), transform_stages.end(),
                         [](const auto& fact) { return fact.mla_compiled.has_value(); });
        const auto internal_input = simaai::neat::pipeline_internal::rendered_stage_query::
            mla_input_tensor_info_from_compiled_contract(*internal_mla->mla_compiled);
        require(internal_input.logical_dtype == "BF16" && internal_input.span_size_bytes == 64,
                "the internal MLA must retain its distinct BF16 ingress without claiming source "
                "authority");

        const auto cached_source_digest = transform_model.model_source_digest();
        simaai::neat::ContractCompileInput route_input;
        route_input.processcvu_requested_run_target = "EV74";
        route_input.processcvu.post_run_target = "A65";
        auto selected_route_nodes = transform_model.to_nodes(ModelStage::Preprocess);
        const auto inference_nodes = transform_model.to_nodes(ModelStage::MlaOnly);
        selected_route_nodes.insert(selected_route_nodes.end(), inference_nodes.begin(),
                                    inference_nodes.end());
        const auto selected_route = plan_stages(selected_route_nodes, route_input);
        require(selected_route.stages.size() == 2U &&
                    has_policy(selected_route.stages.front(), Policy::RequireCma) &&
                    selected_route.stages.back().frame_layout &&
                    selected_route.stages.back().frame_layout->ownership == Ownership::Allocate &&
                    has_policy(selected_route.stages.back(), Policy::RequireDms) &&
                    !has_policy(selected_route.stages.back(), Policy::RequireCma),
                "selected terminal MLA must detach its DMS output from EV74 ingress despite an "
                "unselected postprocessor in the cached model");
        const auto full_after_selection =
            plan_stages(transform_model.to_nodes(ModelStage::Full), route_input);
        require(
            full_after_selection.stages.size() == 3U &&
                full_after_selection.stages[1].frame_layout &&
                full_after_selection.stages[1].frame_layout->ownership == Ownership::ReuseInput &&
                has_policy(full_after_selection.stages[1], Policy::RequireCma) &&
                transform_model.model_source_digest() == cached_source_digest &&
                !selected_route.model_storage_scopes && !full_after_selection.model_storage_scopes,
            "selected-route detachment must preserve the cached full-model source and its "
            "live MLA-to-postprocessor group");

        for (const bool queued : {false, true}) {
          auto nodes = transform_model.to_nodes(ModelStage::Full);
          if (queued)
            nodes.push_back(simaai::neat::nodes::Queue());
          simaai::neat::CastOptions cast;
          cast.direction = simaai::neat::CastDirection::Fp32ToBf16;
          nodes.push_back(simaai::neat::nodes::Cast(cast));
          simaai::neat::ContractCompileInput input;
          input.processcvu_requested_run_target = "EV74";
          input.processcvu.post_run_target = "A65";
          const auto manifest = plan_stages(nodes, input);
          require(manifest.stages.size() == 4U,
                  "model-to-EV Cast must compile with or without a transport Queue");
          const auto& producer = manifest.stages[2];
          require(producer.frame_layout && !producer.frame_layout->outputs.empty(),
                  "external consumer producer lost its final layout");
          const auto& span = producer.frame_layout->outputs.front().span;
          const auto& allocation = producer.frame_layout->allocations.at(span.allocation_index);
          require(allocation.policy == simaai::scheduler::client::AllocationPolicy::RequireCma &&
                      (allocation.required_device_access & simaai::scheduler::client::kAccessEv74),
                  queued ? "Queue must preserve the external EV74 consumer's CMA requirement"
                         : "external EV74 consumer must require CMA on its producer's output");
          const auto source_digest = transform_model.model_source_digest();
          auto cpu_input = input;
          cpu_input.processcvu_requested_run_target = "A65";
          const auto cpu_manifest = plan_stages(nodes, cpu_input);
          const auto& cpu_producer = cpu_manifest.stages[2];
          const auto& cpu_span = cpu_producer.frame_layout->outputs.front().span;
          require(cpu_producer.frame_layout->allocations.at(cpu_span.allocation_index).policy ==
                          simaai::scheduler::client::AllocationPolicy::RequireDms &&
                      allocation.policy ==
                          simaai::scheduler::client::AllocationPolicy::RequireCma &&
                      transform_model.model_source_digest() == source_digest &&
                      !cpu_manifest.model_storage_scopes && !manifest.model_storage_scopes,
                  "independent builds must use their own executor placement and retain immutable "
                  "model semantics");
        }
      }
      fs::remove(transform_archive, ec);
      fs::remove_all(transform_package, ec);

      const auto make_mla_a65_package =
          [&](const std::string& label, const std::uint64_t rows, const std::size_t mla_count = 1U,
              const MlaTailCast cast = MlaTailCast::None, const bool ingress_cast = false,
              const bool public_cast_output = false) {
            const fs::path package = root.parent_path() / label;
            fs::remove_all(package, ec);
            fs::create_directories(package / "etc", ec);
            fs::create_directories(package / "lib", ec);
            fs::create_directories(package / "share", ec);
            require(!ec, "failed to create synthetic MLA-to-A65 package layout");
            write_mla_a65_manifest(package / "etc" / "model_mpk.json", rows, mla_count, cast,
                                   ingress_cast, public_cast_output);
            for (std::size_t index = 0U; index < mla_count; ++index) {
              const bool bf16_out = index + 1U == mla_count && cast == MlaTailCast::BeforeA65;
              write_topology_elf(package / "share" / mla_elf_name(index),
                                 "data.ifm.persistent.afe_direct_input_0.b0",
                                 index == 0U ? (ingress_cast ? 8U : 16U) : 2450U,
                                 "data.ofm.persistent.afe_mla_output_0.b0",
                                 bf16_out ? 2464U : rows * 4912U);
            }
            write_host_module(package / "lib" / "host.so", rows);
            return package;
          };

      const fs::path singleton_package =
          make_mla_a65_package("neat-modelpack-mla-a65-singleton-pitch-unit", 1U);
      ModelPack singleton_model(singleton_package.string());
      require(singleton_model.infer_output_name() == "APU_1",
              "default inference naming must retain the terminal A65 stage before admission");
      const auto singleton_capability =
          simaai::neat::internal::extract_route_capability(singleton_model);
      require(singleton_capability.ordered_post_ops.empty() &&
                  !singleton_capability.has_external_post &&
                  singleton_capability.egress_contracts.size() == 1U &&
                  singleton_capability.egress_contracts.front().source_stage == "APU_1",
              "terminal A65 must retain its output contract without becoming a CVU adapter");
      simaai::neat::Model::Options singleton_options;
      singleton_options.preprocess.kind = simaai::neat::InputKind::Tensor;
      singleton_options.preprocess.enable = simaai::neat::AutoFlag::Off;
      const simaai::neat::Model singleton_public_model(singleton_package.string(),
                                                       singleton_options);
      const auto singleton_output_specs = singleton_public_model.output_specs();
      require(singleton_public_model.infer_output_name() == "APU_1" &&
                  singleton_output_specs.size() == 1U &&
                  singleton_output_specs.front().shape == std::vector<int64_t>({1, 1225}) &&
                  singleton_output_specs.front().dtypes ==
                      std::vector<simaai::neat::TensorDType>{simaai::neat::TensorDType::Float32},
              "default inference metadata must describe its terminal A65 tensor");
      singleton_model.prepare_for_execution();
      require(singleton_model.infer_output_name() ==
                  singleton_model.execution_plan().infer.back().stage_name,
              "descriptive inference naming must match the executable terminal stage");
      const auto singleton_facts = singleton_model.stage_facts_for_model_stage(ModelStage::MlaOnly);
      require(
          singleton_facts.size() == 2U && singleton_facts[0].mla_compiled.has_value() &&
              singleton_facts[1].transport_compiled.has_value() &&
              !singleton_facts[0].mla_compiled->runtime_contract.physical_outputs.empty() &&
              !singleton_facts[1].transport_compiled->runtime_contract.logical_inputs.empty() &&
              singleton_facts[0].mla_compiled->runtime_contract.physical_outputs[0].size_bytes ==
                  4912U &&
              singleton_facts[1].transport_compiled->runtime_contract.logical_inputs[0].shape ==
                  std::vector<std::int64_t>({1, 1225}),
          "[1,1225] QMLA pitch is dense-address-equivalent and must remain valid for A65");

      // The model/application boundary follows the last compute command (MLA or A65). A cast
      // between the last MLA and a terminal A65 is inference work, and a cast after a terminal
      // A65 is post-processing.
      using simaai::neat::internal::PostRouteStageKind;
      const auto find_fact = [](const auto& all_facts, const std::string& stage_name) {
        return std::find_if(all_facts.begin(), all_facts.end(),
                            [&](const auto& fact) { return fact.stage_name == stage_name; });
      };
      const auto plan_route = [&](const ModelPack& pack) {
        const auto capability = simaai::neat::internal::extract_route_capability(pack);
        return simaai::neat::internal::build_route_plan(
            singleton_options, simaai::neat::internal::build_model_semantics(pack), &capability,
            &pack);
      };
      for (const std::size_t mla_count : {std::size_t{1U}, std::size_t{2U}}) {
        const std::string label =
            std::to_string(mla_count) + "-MLA pack, cast before terminal A65: ";
        const fs::path cast_package = make_mla_a65_package("neat-modelpack-cast-before-a65-" +
                                                               std::to_string(mla_count) + "-unit",
                                                           1U, mla_count, MlaTailCast::BeforeA65);
        ModelPack cast_model(cast_package.string());
        cast_model.prepare_for_execution();
        const auto cast_plan = cast_model.execution_plan();
        const auto& infer = cast_plan.infer;
        require(cast_plan.post.empty(),
                label + "the cast feeding the A65 must not be post-processing");
        require(infer.size() >= 3U &&
                    infer[infer.size() - 1U].kind == ExecutionStageKind::HostTvm &&
                    infer[infer.size() - 2U].kind == ExecutionStageKind::Cast &&
                    infer[infer.size() - 3U].kind == ExecutionStageKind::Mla,
                label + "inference must end with the MLA, the cast and the A65");
        const auto cast_full = cast_model.stage_facts_for_model_stage(ModelStage::Full);
        require(cast_model.stage_facts_for_model_stage(ModelStage::MlaOnly).size() ==
                    cast_full.size(),
                label + "the MLA-only view must keep the cast");
        // The cast feeding the terminal A65 is the last cast of the plan, wherever it landed.
        std::string cast_name;
        for (const auto* region : {&cast_plan.infer, &cast_plan.post})
          for (const auto& stage : *region)
            if (stage.kind == ExecutionStageKind::Cast)
              cast_name = stage.stage_name;
        const auto cast_fact = find_fact(cast_full, cast_name);
        const auto a65_fact = find_fact(cast_full, infer.back().stage_name);
        require(cast_fact != cast_full.end() && cast_fact->processcvu_contract &&
                    cast_fact->processcvu_contract->physical_command_role ==
                        sc::PhysicalCommandRole::Interstitial,
                label + "the cast feeding the A65 must be an interstitial command");
        require(a65_fact != cast_full.end() && cast_fact < a65_fact,
                label + "the cast must run before the A65 that consumes it");
        const auto cast_route = plan_route(cast_model);
        require(!cast_route.include_post_stage && cast_route.post_chain.empty() &&
                    cast_route.selected_post_kind == PostRouteStageKind::None,
                label + "the route must not add a post stage");
        require(!cast_route.egress_contracts.empty() &&
                    cast_route.egress_contracts.front().source_stage == infer.back().stage_name,
                label + "the route must publish the terminal A65 output");
      }

      const fs::path post_cast_package =
          make_mla_a65_package("neat-modelpack-cast-after-a65-unit", 1U, 1U, MlaTailCast::AfterA65);
      ModelPack post_cast_model(post_cast_package.string());
      post_cast_model.prepare_for_execution();
      const auto post_cast_plan = post_cast_model.execution_plan();
      require(post_cast_plan.post.size() == 1U &&
                  post_cast_plan.post.front().kind == ExecutionStageKind::Cast &&
                  !post_cast_plan.infer.empty() &&
                  post_cast_plan.infer.back().kind == ExecutionStageKind::HostTvm,
              "a cast after the terminal A65 must be the only post stage");
      const auto post_cast_full = post_cast_model.stage_facts_for_model_stage(ModelStage::Full);
      require(post_cast_model.stage_facts_for_model_stage(ModelStage::MlaOnly).size() + 1U ==
                  post_cast_full.size(),
              "the MLA-only view must end at the terminal A65");
      const auto post_cast_fact = find_fact(post_cast_full, post_cast_plan.post.front().stage_name);
      require(post_cast_fact != post_cast_full.end() && post_cast_fact->processcvu_contract &&
                  post_cast_fact->processcvu_contract->physical_command_role ==
                      sc::PhysicalCommandRole::Egress,
              "a cast after the terminal A65 must be an egress command");
      require(post_cast_model.infer_output_name() == post_cast_plan.infer.back().stage_name,
              "the inference output name must be the last inference stage");
      const auto post_cast_route = plan_route(post_cast_model);
      require(post_cast_route.include_post_stage && post_cast_route.post_chain.size() == 1U &&
                  !post_cast_route.egress_contracts.empty() &&
                  post_cast_route.egress_contracts.front().source_stage ==
                      post_cast_plan.post.front().stage_name,
              "the route must keep the trailing cast as its post stage and publish its output");

      // A pack without any MLA stage is refused, naming only the criterion that is applied.
      const fs::path no_mla_package = make_mla_a65_package("neat-modelpack-no-mla-unit", 1U, 0U);
      std::string no_mla_refusal;
      try {
        const ModelPack no_mla_model(no_mla_package.string());
        (void)simaai::neat::internal::inspect_preprocess_capabilities(no_mla_model);
      } catch (const std::runtime_error& failure) {
        no_mla_refusal = failure.what();
      }
      require(!no_mla_refusal.empty(), "a pack without an MLA stage must be refused");
      require_contains(no_mla_refusal, "processor='MLA'",
                       "the refusal must name the MLA processor criterion");
      require(no_mla_refusal.find("kernel='") == std::string::npos,
              "the refusal must not advertise a kernel criterion that is not applied: " +
                  no_mla_refusal);

      // A terminal consumer changes only the rendered execution boundary.
      // The compiler-authored semantic/physical source and its audit
      // proof remain immutable, including interleaved materializing tail
      // operations. Unpack/Slice are read views over the MLA carrier.
      const auto make_relation_tail_package = [&](const std::string& label, const bool interleaved,
                                                  const bool add_unused_relation = false) {
        const fs::path package = root.parent_path() / label;
        fs::remove_all(package, ec);
        fs::create_directories(package / "etc", ec);
        fs::create_directories(package / "lib", ec);
        fs::create_directories(package / "share", ec);
        require(!ec, "failed to create synthetic relation-tail package layout");
        write_boxdecode_relation_tail_manifest(package / "etc" / "model_mpk.json", interleaved,
                                               add_unused_relation);
        write_topology_elf(package / "share" / "model.elf",
                           "data.ifm.persistent.afe_direct_input_0.b0", 16U,
                           "data.ofm.persistent.afe_mla_output_0.b0", 2016U);
        return package;
      };
      const auto select_relation_tail_route = [&](const fs::path& package) {
        simaai::neat::internal::InferenceTerminalPolicy policy;
        policy.mla_only = true;
        ModelPack candidate(package.string(), "application/vnd.simaai.tensor", "FP32", 1, 4, 1, 1,
                            false, {}, {}, PipelineType::Preproc, "decoder", 4, 4, 0, -1, {}, {},
                            policy,
                            /*cleanup_extracted_model_data=*/false);
        const auto full_proof = candidate.execution_admission().proof;
        const auto full_digest = candidate.model_source_digest();
        simaai::neat::pipeline_internal::sima::ModelManagedRouteFlags route_flags;
        route_flags.boxdecode_selected = true;
        route_flags.terminal_consumer_owns_tensor_tail = true;
        candidate.set_model_managed_stage_facts(route_flags, {ExecutionStageKind::BoxDecode});
        const auto selected_plan = candidate.semantic_execution_plan();
        require(selected_plan.post.size() == 1U &&
                    selected_plan.post.front().kind == ExecutionStageKind::BoxDecode &&
                    selected_plan.post.front().factory_name == "neatkernelrunner",
                "selected BoxDecode stage must use the canonical decoder factory");
        return std::tuple{std::move(candidate), full_proof, full_digest};
      };
      const auto require_proof_unchanged = [](const auto& before, const auto& after) {
        require(before.size() == after.size(),
                "terminal selection changed immutable admission proof cardinality");
        for (std::size_t index = 0U; index < before.size(); ++index) {
          require(before[index].subject == after[index].subject &&
                      before[index].evidence == after[index].evidence,
                  "terminal selection rewrote immutable admission proof");
        }
      };

      const auto interleaved_package =
          make_relation_tail_package("neat-modelpack-boxdecode-interleaved-tail-unit", true);
      auto [interleaved_model, interleaved_full_proof, interleaved_full_digest] =
          select_relation_tail_route(interleaved_package);
      const auto& interleaved_admission = interleaved_model.execution_admission();
      require(interleaved_model.model_source_digest() == interleaved_full_digest,
              "terminal selection changed the immutable full-plan digest");
      require_proof_unchanged(interleaved_full_proof, interleaved_admission.proof);
      const auto interleaved_plan = interleaved_model.execution_plan();
      require(
          std::any_of(interleaved_plan.post.begin(), interleaved_plan.post.end(),
                      [](const auto& stage) { return stage.kind == ExecutionStageKind::Dequant; }),
          "physical projection lost compiler-authored post-MLA operations");
      require(interleaved_model.infer_block().size() == 1U,
              "terminal rendering did not stop execution at the MLA");

      const auto interleaved_facts =
          interleaved_model.stage_facts_for_model_stage(ModelStage::Full);
      const simaai::neat::CompiledRuntimeContract* interleaved_mla = nullptr;
      for (const auto& fact : interleaved_facts) {
        if (fact.mla_compiled.has_value()) {
          interleaved_mla = &fact.mla_compiled->runtime_contract;
        }
      }
      const std::array<std::string, 6U> expected_interleaved_names{
          "bbox_raw_0", "bbox_raw_1", "bbox_raw_2", "class_raw_0", "class_raw_1", "class_raw_2"};
      require(interleaved_mla != nullptr &&
                  interleaved_mla->logical_outputs.size() == expected_interleaved_names.size(),
              "full-plan projection lost six raw terminal read views");
      for (std::size_t index = 0U; index < expected_interleaved_names.size(); ++index) {
        require(interleaved_mla->logical_outputs[index].logical_name ==
                    expected_interleaved_names[index],
                "full-plan projection changed raw terminal-view order");
      }

      const auto prefix_package =
          make_relation_tail_package("neat-modelpack-boxdecode-prefix-tail-unit", false);
      auto [prefix_model, prefix_full_proof, prefix_full_digest] =
          select_relation_tail_route(prefix_package);
      require(prefix_model.model_source_digest() == prefix_full_digest,
              "dense-prefix terminal selection changed the full-plan digest");
      require_proof_unchanged(prefix_full_proof, prefix_model.execution_admission().proof);

      // Optional exact-artifact gate for the App48 YOLO26 package whose
      // compiler order interleaves Slice and Dequant operations.
      if (const char* yolo26_package = std::getenv("SIMANEAT_EXACT_YOLO26_INTERLEAVED_PACKAGE");
          yolo26_package != nullptr && *yolo26_package != '\0') {
        simaai::neat::internal::InferenceTerminalPolicy policy;
        policy.mla_only = true;
        ModelPack yolo26_model(yolo26_package, "application/vnd.simaai.tensor", "FP32", 3, 640, 640,
                               3, false, {}, {}, PipelineType::QuantTess, "decoder", 4, 4, 0, -1,
                               {}, {}, policy,
                               /*cleanup_extracted_model_data=*/false);
        const auto full_proof = yolo26_model.execution_admission().proof;
        const auto full_digest = yolo26_model.model_source_digest();
        simaai::neat::pipeline_internal::sima::ModelManagedRouteFlags route_flags;
        route_flags.boxdecode_selected = true;
        route_flags.terminal_consumer_owns_tensor_tail = true;
        yolo26_model.set_model_managed_stage_facts(route_flags, {ExecutionStageKind::BoxDecode});
        require(yolo26_model.model_source_digest() == full_digest,
                "exact YOLO26 terminal selection changed the full-plan digest");
        require_proof_unchanged(full_proof, yolo26_model.execution_admission().proof);
        require(yolo26_model.infer_block().size() == 1U,
                "exact YOLO26 terminal rendering did not stop at MLA");
        const auto selected_facts = yolo26_model.stage_facts_for_model_stage(ModelStage::Full);
        const simaai::neat::CompiledRuntimeContract* terminal_mla = nullptr;
        for (const auto& fact : selected_facts) {
          if (fact.mla_compiled.has_value()) {
            terminal_mla = &fact.mla_compiled->runtime_contract;
          }
        }
        const std::array<std::string, 6U> expected_names{
            "slice_MLA_0/tuple_get_item_0_slice_transform",
            "slice_MLA_0/tuple_get_item_1_slice_transform",
            "slice_MLA_0/tuple_get_item_2_slice_transform",
            "MLA_0_ofm_unpack_transform_3",
            "MLA_0_ofm_unpack_transform_4",
            "MLA_0_ofm_unpack_transform_5"};
        require(terminal_mla != nullptr &&
                    terminal_mla->logical_outputs.size() == expected_names.size(),
                "exact YOLO26 full-plan projection lost six raw views");
        for (std::size_t index = 0U; index < expected_names.size(); ++index) {
          require(terminal_mla->logical_outputs[index].logical_name == expected_names[index],
                  "exact YOLO26 full-plan projection changed view order");
        }
      }

      const fs::path multirow_package =
          make_mla_a65_package("neat-modelpack-mla-a65-multirow-pitch-unit", 2U);
      bool multirow_rejected = false;
      try {
        ModelPack multirow_model(multirow_package.string());
        multirow_model.prepare_for_execution();
        (void)multirow_model.stage_facts_for_model_stage(ModelStage::MlaOnly);
      } catch (const std::runtime_error& failure) {
        multirow_rejected =
            std::string(failure.what()).find("A65 port has no exact dense carrier binding") !=
            std::string::npos;
      }
      require(multirow_rejected,
              "[2,1225] QMLA row pitch must fail closed before A65 drops its strides");

      // APU_2 joins the MLA root with APU_1. Its EV74 successor requires a
      // separate allocation, so the mixed allocation group cannot retain one CPU epoch.
      const fs::path join_package =
          root.parent_path() / "neat-modelpack-a65-join-device-boundary-unit";
      fs::remove_all(join_package, ec);
      fs::create_directories(join_package / "etc", ec);
      fs::create_directories(join_package / "lib", ec);
      fs::create_directories(join_package / "share", ec);
      require(!ec, "failed to create synthetic A65 join package layout");
      write_a65_join_device_boundary_manifest(join_package / "etc" / "model_mpk.json");
      write_topology_elf(join_package / "share" / "first.elf",
                         "data.ifm.persistent.afe_direct_input_0.b0", 16U,
                         "data.ofm.persistent.afe_mla_output_0.b0", 4912U);
      write_topology_elf(join_package / "share" / "last.elf",
                         "data.ifm.persistent.afe_direct_input_0.b0", 2450U,
                         "data.ofm.persistent.afe_mla_output_0.b0", 2464U);
      write_host_module(join_package / "lib" / "host_one.so", 1U, {"root_input"});
      write_host_module(join_package / "lib" / "host_join.so", 1U, {"root_input", "chain_input"});
      ModelPack join_model(join_package.string());
      join_model.prepare_for_execution();
      const auto join_plan = join_model.execution_plan();
      require(join_plan.infer.size() == 5U && join_plan.infer[0].kind == ExecutionStageKind::Mla &&
                  join_plan.infer[1].kind == ExecutionStageKind::HostTvm &&
                  join_plan.infer[2].kind == ExecutionStageKind::HostTvm &&
                  join_plan.infer[3].kind == ExecutionStageKind::Cast &&
                  join_plan.infer[4].kind == ExecutionStageKind::Mla,
              "synthetic A65 join lost its rendered CPU/device order");
      const auto join_capability = simaai::neat::internal::extract_route_capability(join_model);
      const auto join_semantics = simaai::neat::internal::build_model_semantics(join_model);
      const auto join_route = simaai::neat::internal::build_route_plan(
          simaai::neat::Model::Options{}, join_semantics, &join_capability, &join_model);
      require(join_capability.ordered_post_ops.empty() &&
                  std::none_of(join_route.diagnostics.begin(), join_route.diagnostics.end(),
                               [](const auto& diagnostic) {
                                 return diagnostic.starts_with(
                                     "session-route: graph_post_chain_raw=");
                               }),
              "interstitial CVU work must not reappear as terminal graph postprocessing");
      const auto join_manifest = plan_stages(join_model.to_nodes(ModelStage::MlaOnly));
      const auto join_contracts = tvm_stages(join_manifest);
      const auto& terminal_stage = join_manifest.stages.back();
      const auto& ifm_producer = join_manifest.stages[join_manifest.stages.size() - 2U];
      require(terminal_stage.mla_program && terminal_stage.frame_layout &&
                  terminal_stage.frame_layout->ownership ==
                      simaai::scheduler::client::FrameOwnership::Allocate &&
                  terminal_stage.physical_inputs.size() == 1U &&
                  terminal_stage.physical_inputs[0].model_carrier_id.has_value(),
              "synthetic terminal MLA must detach outputs while importing a nonzero IFM span");
      const auto& ifm = terminal_stage.physical_inputs[0];
      const auto* source = std::get_if<simaai::scheduler::client::KnownFrameSpan>(
          &terminal_stage.frame_layout->inputs[0].source);
      require(source && ifm_producer.frame_layout, "terminal MLA IFM lost its producer layout");
      const auto extent =
          ifm_producer.frame_layout->allocations.at(source->span.allocation_index).size_bytes;
      const auto producer_binding =
          std::find_if(ifm_producer.frame_layout->outputs.begin(),
                       ifm_producer.frame_layout->outputs.end(), [&](const auto& output) {
                         return output.span.allocation_index == source->span.allocation_index &&
                                output.span.byte_offset == source->span.byte_offset;
                       });
      require(producer_binding != ifm_producer.frame_layout->outputs.end() &&
                  source->span.byte_offset <= extent &&
                  source->span.size_bytes <= extent - source->span.byte_offset &&
                  source->span.size_bytes == ifm.size_bytes,
              "MLA input must preserve its producer span in that buffer group's allocation");
      require(join_contracts.size() == 2U && has_policy(*join_contracts[0], Policy::RequireCma) &&
                  has_policy(*join_contracts[0], Policy::RequireDms) &&
                  has_policy(*join_contracts[1], Policy::RequireCma) &&
                  has_policy(*join_contracts[1], Policy::RequireDms) &&
                  join_contracts[0]->tvm_program->cpu_epoch_start &&
                  join_contracts[0]->tvm_program->cpu_epoch_end &&
                  join_contracts[1]->tvm_program->cpu_epoch_start &&
                  join_contracts[1]->tvm_program->cpu_epoch_end &&
                  join_contracts[0]->tvm_program->command_id ==
                      join_plan.infer[1].physical_command_ids.front() &&
                  join_contracts[1]->tvm_program->command_id ==
                      join_plan.infer[2].physical_command_ids.front() &&
                  join_contracts[1]->tvm_program->inputs.size() == 2U &&
                  join_contracts[1]->frame_layout->inputs.size() == 2U,
              "A65 DAG join lost partitioned placement, exact ports or independent CPU epochs");
      const auto cpu_package = root.parent_path() / "neat-modelpack-a65-join-dms-unit";
      fs::remove_all(cpu_package, ec);
      fs::copy(join_package, cpu_package, fs::copy_options::recursive);
      auto cpu_manifest = nlohmann::json::parse(read_text(cpu_package / "etc" / "model_mpk.json"));
      auto& cpu_plugins = cpu_manifest["plugins"];
      cpu_plugins.erase(cpu_plugins.begin() + 3, cpu_plugins.end());
      write_text(cpu_package / "etc" / "model_mpk.json", cpu_manifest.dump());
      ModelPack cpu_model(cpu_package.string());
      const auto cpu_stages = plan_stages(cpu_model.to_nodes(ModelStage::Full));
      const auto cpu_contracts = tvm_stages(cpu_stages);
      require(cpu_contracts.size() == 2U && has_policy(*cpu_contracts[0], Policy::RequireDms) &&
                  !has_policy(*cpu_contracts[0], Policy::RequireCma) &&
                  has_policy(*cpu_contracts[1], Policy::RequireDms) &&
                  !has_policy(*cpu_contracts[1], Policy::RequireCma) &&
                  cpu_contracts[0]->tvm_program->cpu_epoch_start &&
                  !cpu_contracts[0]->tvm_program->cpu_epoch_end &&
                  !cpu_contracts[1]->tvm_program->cpu_epoch_start &&
                  cpu_contracts[1]->tvm_program->cpu_epoch_end,
              "adjacent A65 commands in one DMS allocation must share their CPU epoch");
      fs::remove_all(cpu_package, ec);
      fs::remove_all(join_package, ec);
      fs::remove_all(singleton_package, ec);
      fs::remove_all(multirow_package, ec);

      // ModelPack extraction must not canonicalize opaque compiler JSON. The strict
      // publication ledger binds the compiler-authored MPK byte stream, so a no-op path
      // scan must retain both its bytes and therefore its SHA-256. A JSON which actually
      // carries a model-relative path still follows the established absolute-path rewrite.
      constexpr std::string_view no_op_json = "{\n"
                                              "    \"zeta\": [ 3, 2, 1 ],\n"
                                              "    \"alpha\": { \"opaque\": true }\n"
                                              "}\n";
      constexpr std::string_view relative_path_json =
          "{ \"model_info\" : { \"path\" : \"host_module.so\" }, "
          "\"keep\" : [ 2, 1 ] }\n";
      const fs::path archive_source = root.parent_path() / "neat-modelpack-json-preservation-unit";
      fs::remove_all(archive_source, ec);
      fs::create_directories(archive_source / "etc", ec);
      fs::create_directories(archive_source / "lib", ec);
      fs::create_directories(archive_source / "share", ec);
      require(!ec, "failed to create synthetic archive package layout");
      write_archive_manifest(archive_source / "etc" / "modelpack_json_preservation_mpk.json");
      write_monolithic_topology_elf(archive_source / "share" / "model.elf");
      write_text(archive_source / "etc" / "opaque_publication.json", no_op_json);
      write_text(archive_source / "etc" / "relative_model_path.json", relative_path_json);
      const std::string source_mpk =
          read_text(archive_source / "etc" / "modelpack_json_preservation_mpk.json");
      const std::string source_mpk_sha256 = sha256(source_mpk);
      require(sha256(no_op_json) ==
                  "f295c1cf18c3bfbb1f16dd581badec2393f6a85a5598b178cd4535c9f7e1e60e",
              "no-op JSON fixture SHA-256 changed unexpectedly");

      const fs::path archive = root.parent_path() / "neat-modelpack-json-preservation.tar.gz";
      const std::string archive_command = "tar -czf " + shell_quote(archive.string()) + " -C " +
                                          shell_quote(archive_source.string()) + " .";
      require(std::system(archive_command.c_str()) == 0,
              "failed to create synthetic ModelPack archive");
      {
        ModelPack archived_model(archive.string());
        const fs::path extracted_etc(archived_model.etc_dir());
        const std::string extracted_mpk =
            read_text(extracted_etc / "modelpack_json_preservation_mpk.json");
        require(extracted_mpk == source_mpk && sha256(extracted_mpk) == source_mpk_sha256,
                "a no-op ModelPack MPK scan changed its exact bytes or publication digest");
        const std::string preserved = read_text(extracted_etc / "opaque_publication.json");
        require(preserved == no_op_json,
                "a no-op ModelPack JSON scan changed compiler-authored bytes");
        require(sha256(preserved) ==
                    "f295c1cf18c3bfbb1f16dd581badec2393f6a85a5598b178cd4535c9f7e1e60e",
                "a no-op ModelPack JSON scan changed the publication digest");

        const fs::path rewritten_path = extracted_etc / "relative_model_path.json";
        const std::string rewritten = read_text(rewritten_path);
        require(rewritten != relative_path_json,
                "a model-relative path was not materialized during archive extraction");
        const auto rewritten_json = nlohmann::json::parse(rewritten);
        require(rewritten_json.at("model_info").at("path").get<std::string>() ==
                    (extracted_etc.parent_path() / "lib" / "host_module.so").string(),
                "archive path rewrite did not anchor the model under extracted lib/");
        require(rewritten_json.at("keep") == nlohmann::json::array({2, 1}),
                "archive path rewrite changed unrelated JSON content");
      }
      fs::remove(archive, ec);
      fs::remove_all(archive_source, ec);
      fs::remove_all(root, ec);

      // Optional exact AFE 2.1 package gate for qualification jobs. The
      // fixture remains external because it is a compiler artifact, not
      // test source. It covers RF-DETR's real branch/join route:
      // MLA -> A65 -> A65 -> A65 -> EV74 Cast -> 161-IFM MLA.
      if (const char* real_package = std::getenv("SIMANEAT_AFE21_MULTI_MLA_PACKAGE");
          real_package != nullptr && *real_package != '\0') {
        simaai::neat::Model::Options public_options;
        public_options.preprocess.kind = simaai::neat::InputKind::Tensor;
        public_options.preprocess.enable = simaai::neat::AutoFlag::Off;
        public_options.cleanup_extracted_model_data = false;
        simaai::neat::Model public_model(real_package, public_options);
        require(public_model.resolved_preprocess_plan().warnings.empty(),
                "RF-DETR route diagnostics were misclassified as user-facing planner "
                "warnings");

        ModelPack real_model(real_package, "application/vnd.simaai.tensor", "FP32", /*depth=*/1,
                             /*max_width=*/640, /*max_height=*/480, /*max_depth=*/1,
                             /*normalize=*/false, {}, {}, PipelineType::QuantTess);
        require(real_model.execution_admission().eligible(),
                "exact AFE 2.1 multi-MLA/A65 package failed ModelPack admission");
        const auto real_plan = real_model.execution_plan();
        require(real_plan.pre.empty() && real_plan.post.empty() && !real_plan.infer.empty(),
                "exact AFE 2.1 package was not rendered as one model-owned schedule");
        std::vector<std::size_t> mla_indices;
        std::vector<std::size_t> host_indices;
        std::vector<std::size_t> cast_indices;
        for (std::size_t index = 0; index < real_plan.infer.size(); ++index) {
          const auto& stage = real_plan.infer[index];
          require(!stage.physical_command_ids.empty(),
                  "exact AFE 2.1 package lost physical command identity");
          switch (stage.kind) {
          case ExecutionStageKind::Mla:
            mla_indices.push_back(index);
            break;
          case ExecutionStageKind::HostTvm:
            host_indices.push_back(index);
            break;
          case ExecutionStageKind::Cast:
            cast_indices.push_back(index);
            break;
          default:
            require(false, "exact RF-DETR schedule contains work outside MLA, direct A65, or "
                           "registered CVU Cast commands");
          }
        }
        require(mla_indices.size() == 2U && host_indices.size() == 3U && !cast_indices.empty() &&
                    real_plan.infer[mla_indices[0]].stage_name == "MLA_0" &&
                    real_plan.infer[mla_indices[1]].stage_name == "MLA_171" &&
                    real_plan.infer[host_indices[0]].stage_name == "APU_3" &&
                    real_plan.infer[host_indices[1]].stage_name == "APU_5" &&
                    real_plan.infer[host_indices[2]].stage_name == "APU_10" &&
                    mla_indices[0] < host_indices[0] && host_indices[0] < host_indices[1] &&
                    host_indices[1] < host_indices[2] && host_indices[2] < mla_indices[1],
                "exact RF-DETR schedule lost its two MLA boundaries or three ordered "
                "direct A65 commands");

        real_model.set_model_managed_stage_facts(std::nullopt, {});
        const auto real_facts = real_model.stage_facts_for_model_stage(ModelStage::MlaOnly);
        require(real_facts.size() == real_plan.infer.size(),
                "exact RF-DETR route lost a typed stage fact");
        for (std::size_t index = 0; index < real_facts.size(); ++index) {
          const auto& facts = real_facts[index];
          switch (real_plan.infer[index].kind) {
          case ExecutionStageKind::Mla:
            require(facts.mla_compiled.has_value(),
                    "exact RF-DETR MLA command lost its typed contract");
            break;
          case ExecutionStageKind::HostTvm:
            require(facts.transport_compiled.has_value(),
                    "exact RF-DETR A65 command lost its direct TVM contract");
            break;
          case ExecutionStageKind::Cast:
            require(facts.processcvu_contract.has_value(),
                    "exact RF-DETR CVU Cast command lost its typed contract");
            break;
          default:
            require(false, "unreachable RF-DETR execution-stage kind");
          }
        }
        require(real_facts[mla_indices[0]].mla_compiled.has_value() &&
                    real_facts[mla_indices[1]].mla_compiled.has_value(),
                "exact AFE 2.1 route did not retain MLA/A65/CVU typed stage contracts");

        const auto& initial_mla = real_facts[mla_indices[0]].mla_compiled->runtime_contract;
        const auto align16 = [](const std::uint64_t value) {
          return (value + 15U) & ~std::uint64_t{15U};
        };
        require(initial_mla.physical_outputs.size() > 1U && initial_mla.logical_outputs.size() > 1U,
                "RF-DETR initial MLA lost its second physical/logical OFM");
        const auto& initial_feature = initial_mla.logical_outputs[1];
        require(initial_feature.size_bytes % 1225U == 0U,
                "RF-DETR initial feature has a non-integral scalar byte extent");
        const auto initial_scalar_bytes = initial_feature.size_bytes / 1225U;
        require(initial_feature.shape == std::vector<std::int64_t>({1, 1225}) &&
                    (initial_scalar_bytes == 2U || initial_scalar_bytes == 4U) &&
                    initial_mla.physical_outputs[1].size_bytes ==
                        align16(initial_feature.size_bytes),
                "RF-DETR initial MLA lost exact OFM1 physical/logical extents");

        const auto& terminal_mla = real_facts[mla_indices[1]].mla_compiled->runtime_contract;
        require(terminal_mla.physical_inputs.size() == 161U,
                "RF-DETR terminal MLA must retain its exact 161 IFMs");
        const auto real_manifest = plan_stages(real_model.to_nodes(ModelStage::MlaOnly));
        const auto terminal_layout =
            std::find_if(real_manifest.stages.rbegin(), real_manifest.stages.rend(),
                         [](const auto& stage) { return stage.mla_program != nullptr; });
        require(terminal_layout != real_manifest.stages.rend() && terminal_layout->frame_layout &&
                    terminal_layout->frame_layout->ownership == Ownership::Allocate &&
                    has_policy(*terminal_layout, Policy::RequireDms),
                "RF-DETR terminal MLA must allocate its own DMS output group");
        require(terminal_mla.physical_outputs.size() > 1U &&
                    terminal_mla.logical_outputs.size() > 1U,
                "RF-DETR terminal MLA lost one of its two physical/logical OFMs");
        // Exact package 9d2032... is the all-BF16 artifact. Its QMLA
        // SHT_DATA extents are 4,800 and 57,600 bytes; the second port is
        // the BF16 [300,91] tensor with a 192-byte physical row pitch.
        // 118,784 bytes / 110,400-byte OFM1 belongs to the stale FP32
        // synthetic expectation and must not override package authority.
        require(terminal_layout->frame_layout->allocations.size() == 1 &&
                    terminal_layout->frame_layout->allocations[0].size_bytes == 69632U &&
                    terminal_mla.physical_outputs[0].size_bytes == 4800U &&
                    terminal_mla.physical_outputs[0].source_byte_offset == 0 &&
                    terminal_mla.physical_outputs[1].size_bytes == 57600U &&
                    terminal_mla.physical_outputs[1].source_byte_offset == 0 &&
                    terminal_layout->frame_layout->outputs.at(1).span.byte_offset == 8192,
                "RF-DETR all-BF16 terminal DMS group changed its exact QMLA layout");
        const auto& terminal_boxes = terminal_mla.logical_outputs[0];
        const auto& terminal_logits = terminal_mla.logical_outputs[1];
        require(terminal_logits.size_bytes % (300U * 91U) == 0U,
                "RF-DETR terminal logits have a non-integral scalar byte extent");
        const auto terminal_scalar_bytes = terminal_logits.size_bytes / (300U * 91U);
        const auto terminal_row_pitch = align16(91U * terminal_scalar_bytes);
        require(
            (terminal_scalar_bytes == 2U || terminal_scalar_bytes == 4U) &&
                terminal_boxes.shape == std::vector<std::int64_t>({1, 300, 4}) &&
                terminal_boxes.size_bytes == 300U * 4U * terminal_scalar_bytes &&
                terminal_logits.shape == std::vector<std::int64_t>({1, 300, 91}) &&
                terminal_mla.physical_outputs[1].size_bytes == 300U * terminal_row_pitch &&
                terminal_logits.stride_bytes ==
                    std::vector<std::int64_t>({static_cast<std::int64_t>(300U * terminal_row_pitch),
                                               static_cast<std::int64_t>(terminal_row_pitch),
                                               static_cast<std::int64_t>(terminal_scalar_bytes)}),
            "RF-DETR terminal logits lost exact physical carrier/logical row pitch");
        // MLA_171 is a DAG join, not a linear handoff. Its first IFM is
        // produced by cast_3 while the other 160 are still-live MLA_0
        // outputs retained in the same buffer group. The immediately
        // preceding rendered stage therefore cannot own the complete
        // input catalogue. Reconcile every terminal port against the
        // unique typed publication with the same decoded value identity,
        // root-relative carrier range and physical extent across all
        // prior stages instead.
        struct PriorPhysicalPublication {
          std::size_t stage_index = 0U;
          std::size_t logical_index = 0U;
          const simaai::neat::pipeline_internal::sima::LogicalTensorStaticSpec* logical = nullptr;
          const simaai::neat::pipeline_internal::sima::PhysicalBufferStaticSpec* physical = nullptr;
        };
        std::vector<PriorPhysicalPublication> prior_publications;
        for (std::size_t prior_index = 0U; prior_index < mla_indices[1]; ++prior_index) {
          const auto& prior = real_facts[prior_index];
          const simaai::neat::CompiledRuntimeContract* runtime = nullptr;
          if (prior.processcvu_contract.has_value()) {
            runtime = &prior.processcvu_contract->runtime_contract;
          } else if (prior.transport_compiled.has_value()) {
            runtime = &prior.transport_compiled->runtime_contract;
          } else if (prior.mla_compiled.has_value()) {
            runtime = &prior.mla_compiled->runtime_contract;
          }
          if (runtime == nullptr) {
            continue;
          }
          for (std::size_t logical_index = 0U; logical_index < runtime->logical_outputs.size();
               ++logical_index) {
            const auto& logical = runtime->logical_outputs[logical_index];
            const auto physical =
                std::find_if(runtime->physical_outputs.begin(), runtime->physical_outputs.end(),
                             [&](const auto& candidate) {
                               return candidate.physical_index == logical.physical_index;
                             });
            if (physical != runtime->physical_outputs.end() && !logical.backend_name.empty()) {
              prior_publications.push_back(
                  PriorPhysicalPublication{prior_index, logical_index, &logical, &*physical});
            }
          }
        }
        require(terminal_mla.input_bindings.size() == terminal_mla.physical_inputs.size(),
                "RF-DETR terminal MLA lost one of its exact 161 input bindings");
        std::vector<bool> publication_used(prior_publications.size(), false);
        std::vector<bool> producer_stage_used(mla_indices[1], false);
        std::set<std::uint32_t> input_roots;
        for (std::size_t index = 0; index < terminal_mla.physical_inputs.size(); ++index) {
          const auto& input = terminal_mla.physical_inputs[index];
          const auto& binding = terminal_mla.input_bindings[index];
          const auto publication = std::find_if(
              prior_publications.begin(), prior_publications.end(), [&](const auto& candidate) {
                const auto publication_index =
                    static_cast<std::size_t>(&candidate - prior_publications.data());
                return !publication_used[publication_index] && candidate.logical != nullptr &&
                       candidate.physical != nullptr &&
                       candidate.logical->backend_name == input.segment_name &&
                       candidate.physical->size_bytes == input.size_bytes &&
                       candidate.physical->model_carrier_id == input.model_carrier_id &&
                       candidate.physical->source_byte_offset == input.source_byte_offset &&
                       candidate.physical->required_alignment_bytes ==
                           input.required_alignment_bytes;
              });
          require(publication != prior_publications.end(),
                  "RF-DETR terminal MLA IFM has no unique typed producer publication");
          const auto publication_index =
              static_cast<std::size_t>(&*publication - prior_publications.data());
          publication_used[publication_index] = true;
          producer_stage_used[publication->stage_index] = true;
          require(input.physical_index == static_cast<int>(index) &&
                      input.source_physical_index == -1 && input.source_byte_offset >= 0 &&
                      binding.local_logical_input_index == static_cast<int>(index) &&
                      binding.src_physical_output_index == -1 &&
                      binding.src_physical_size_bytes == input.size_bytes &&
                      binding.src_physical_byte_offset == 0 &&
                      binding.cm_input_name == input.segment_name &&
                      binding.source_segment_name == input.segment_name,
                  "RF-DETR terminal MLA IFM lost its exact upstream shared-parent "
                  "region");
          require(input.model_carrier_id.has_value(), "MLA input lost its root identity");
          input_roots.insert(*input.model_carrier_id);
        }
        require(std::count(producer_stage_used.begin(), producer_stage_used.end(), true) > 1,
                "RF-DETR terminal MLA DAG join collapsed to one producer stage");
        require(input_roots.size() > 1,
                "RF-DETR terminal join must retain independent producer roots");

        const std::string fragment = real_model.backend_fragment(ModelStage::MlaOnly);
        const auto occurrences = [&](const std::string& token) {
          std::size_t count = 0U;
          for (std::size_t pos = 0U; (pos = fragment.find(token, pos)) != std::string::npos;
               pos += token.size()) {
            ++count;
          }
          return count;
        };
        require(occurrences("neatprocessmla ") == mla_indices.size() &&
                    occurrences("neatkernelrunner ") == cast_indices.size() &&
                    occurrences("neatprocesstvm ") == host_indices.size() &&
                    occurrences("stage-id=") == mla_indices.size(),
                "RF-DETR fragment did not render its exact MLA/CVU stages and three "
                "typed A65 commands");
        require(occurrences("model-path=") == 0U && occurrences("batch-size=") == 0U &&
                    occurrences("batch-sz-model=") == 0U,
                "strict DMA-BUF MLA fragment leaked deprecated property-owned runtime "
                "configuration instead of using its typed manifest");
        const auto contextual = plan_stages(real_model.to_nodes(ModelStage::MlaOnly));
        const auto a65_contracts = tvm_stages(contextual);
        require(a65_contracts.size() == host_indices.size(),
                "every selected A65 stage must own one typed program and layout");
        for (const auto* stage : a65_contracts) {
          const auto& program = *stage->tvm_program;
          require(stage->frame_layout && stage->tensor_publication &&
                      has_policy(*stage, Policy::RequireCma) &&
                      has_policy(*stage, Policy::RequireDms) && program.executable.bytes != 0U &&
                      !program.executable.sha256.empty() && !program.inputs.empty() &&
                      !program.outputs.empty() &&
                      stage->frame_layout->inputs.size() == program.inputs.size() &&
                      stage->frame_layout->outputs.size() == program.outputs.size() &&
                      program.cpu_epoch_start && program.cpu_epoch_end,
                  "RF-DETR A65 commands lost typed artifact/ports, allocation layout or "
                  "partitioned CPU epoch boundaries");
        }
      }

      // Optional exact YOLOv8 regression: selecting the terminal consumer
      // must preserve the admitted full plan while its region view exposes
      // graph226 as preprocess, MLA as infer, and graph227 as postprocess.
      // The MLA contract still publishes six raw views.
      if (const char* yolo_package = std::getenv("SIMANEAT_EXACT_YOLOV8_029DDB60_PACKAGE");
          yolo_package != nullptr && *yolo_package != '\0') {
        simaai::neat::internal::InferenceTerminalPolicy terminal_policy;
        terminal_policy.mla_only = true;
        ModelPack yolo_model(yolo_package, "application/vnd.simaai.tensor", "FP32", 3, 640, 640, 3,
                             false, {}, {}, PipelineType::QuantTess, "decoder", 4, 4, 0, -1, {}, {},
                             terminal_policy,
                             /*cleanup_extracted_model_data=*/false);
        const auto full_digest = yolo_model.model_source_digest();
        const auto full_proof = yolo_model.execution_admission().proof;

        simaai::neat::pipeline_internal::sima::ModelManagedRouteFlags flags;
        flags.boxdecode_selected = true;
        flags.terminal_consumer_owns_tensor_tail = true;
        yolo_model.set_model_managed_stage_facts(flags, {ExecutionStageKind::BoxDecode});

        const auto selected_plan = yolo_model.execution_plan();
        require(std::any_of(selected_plan.post.begin(), selected_plan.post.end(),
                            [](const auto& stage) {
                              return stage.kind == ExecutionStageKind::DetessDequant;
                            }),
                "physical projection lost graph227 from the post-MLA region");
        require(yolo_model.model_source_digest() == full_digest,
                "terminal selection changed the exact YOLO full-plan digest");
        require_proof_unchanged(full_proof, yolo_model.execution_admission().proof);
        require(yolo_model.infer_block().size() == 1U,
                "exact YOLO infer region must contain only the terminal MLA");

        const auto selected_facts = yolo_model.stage_facts_for_model_stage(ModelStage::Full);
        const simaai::neat::CompiledRuntimeContract* terminal_mla = nullptr;
        for (const auto& fact : selected_facts) {
          if (fact.mla_compiled.has_value()) {
            terminal_mla = &fact.mla_compiled->runtime_contract;
          }
        }
        const std::array<std::int64_t, 6U> expected_offsets{0,      409600,  512000,
                                                            537600, 1049600, 1177600};
        const std::array<std::uint64_t, 6U> expected_spans{409600U, 102400U, 25600U,
                                                           512000U, 128000U, 32000U};
        require(terminal_mla != nullptr &&
                    terminal_mla->logical_outputs.size() == expected_offsets.size(),
                "exact YOLO full-plan projection lost six BoxDecode views");
        for (std::size_t index = 0U; index < expected_offsets.size(); ++index) {
          const auto& logical = terminal_mla->logical_outputs[index];
          require(logical.byte_offset == expected_offsets[index] &&
                      logical.size_bytes == expected_spans[index] && logical.physical_index == 0,
                  "exact YOLO full-plan projection changed an affine view");
        }
      }

      // Optional six-real-OFM production-path gate.  Unlike the packed
      // YOLOv8s ELF above, this MLATess ELF exposes six independent MLArt
      // output ports.  A strict terminal BoxDecode route still owns one
      // DMS group, but its manifest must retain all six physical port
      // bindings and their exact allocation-local offsets.  Collapsing them into a
      // legacy packed-parent physical output makes ProcessMLA reject the
      // Core/backend OFM arity before the graph can start.
      if (const char* six_ofm_package = std::getenv("SIMANEAT_EXACT_YOLOV8N_SIX_REAL_OFM_PACKAGE");
          six_ofm_package != nullptr && *six_ofm_package != '\0') {
        simaai::neat::internal::InferenceTerminalPolicy terminal_policy;
        terminal_policy.mla_only = true;
        ModelPack six_ofm_model(six_ofm_package, "application/vnd.simaai.tensor", "FP32", 3, 640,
                                640, 3, false, {}, {}, PipelineType::Quant, "decoder", 4, 4, 0, -1,
                                {}, {}, terminal_policy,
                                /*cleanup_extracted_model_data=*/false);

        simaai::neat::pipeline_internal::sima::ModelManagedRouteFlags flags;
        flags.boxdecode_selected = true;
        flags.terminal_consumer_owns_tensor_tail = true;
        six_ofm_model.set_model_managed_stage_facts(flags, {ExecutionStageKind::BoxDecode});

        const auto selected_facts = six_ofm_model.stage_facts_for_model_stage(ModelStage::Full);
        const simaai::neat::CompiledMlaContract* terminal_mla = nullptr;
        for (const auto& fact : selected_facts) {
          if (fact.mla_compiled.has_value()) {
            terminal_mla = &*fact.mla_compiled;
          }
        }
        require(terminal_mla != nullptr, "six-real-OFM selected route must retain terminal MLA");

        const auto& runtime = terminal_mla->runtime_contract;
        const std::array<std::int64_t, 6U> expected_offsets{0,      409600,  512000,
                                                            540672, 1052672, 1183744};
        const std::array<std::uint64_t, 6U> expected_extents{409600U, 102400U, 25600U,
                                                             512000U, 128000U, 32000U};
        const auto six_manifest = plan_stages(six_ofm_model.infer_block());
        const auto planned_mla =
            std::find_if(six_manifest.stages.rbegin(), six_manifest.stages.rend(),
                         [](const auto& stage) { return stage.mla_program != nullptr; });
        require(planned_mla != six_manifest.stages.rend() && planned_mla->frame_layout &&
                    planned_mla->frame_layout->ownership == Ownership::Allocate &&
                    planned_mla->frame_layout->allocations.size() == 1 &&
                    planned_mla->frame_layout->allocations[0].policy == Policy::RequireDms &&
                    planned_mla->frame_layout->allocations[0].size_bytes == 1216512U,
                "six-real-OFM terminal MLA must retain one exact DMS output group");
        require(runtime.physical_outputs.size() == expected_offsets.size() &&
                    terminal_mla->dispatcher_physical_outputs.size() == expected_offsets.size() &&
                    terminal_mla->payload.dispatcher_output_sizes.size() ==
                        expected_offsets.size() &&
                    runtime.elf_ofm_symbol_names.size() == expected_offsets.size() &&
                    runtime.logical_outputs.size() == expected_offsets.size(),
                "six-real-OFM Core manifest must remain arity-compatible with ProcessMLA");
        for (std::size_t index = 0U; index < expected_offsets.size(); ++index) {
          const auto& physical = runtime.physical_outputs[index];
          const auto& dispatcher = terminal_mla->dispatcher_physical_outputs[index];
          const auto& logical = runtime.logical_outputs[index];
          require(physical.physical_index == static_cast<int>(index) &&
                      physical.source_physical_index == static_cast<int>(index) &&
                      physical.source_byte_offset == 0 &&
                      planned_mla->frame_layout->outputs.at(index).span.byte_offset ==
                          static_cast<std::size_t>(expected_offsets[index]) &&
                      physical.size_bytes == expected_extents[index] &&
                      dispatcher.size_bytes == expected_extents[index] &&
                      terminal_mla->payload.dispatcher_output_sizes[index] ==
                          expected_extents[index] &&
                      logical.backend_output_index == static_cast<int>(index) &&
                      logical.physical_index == static_cast<int>(index) &&
                      logical.byte_offset == 0 && logical.size_bytes == expected_extents[index],
                  "six-real-OFM port/view geometry changed at index " + std::to_string(index));
        }
      }

      // Branched tails: the last MLA has two output lanes. A public cast on one lane stays
      // post-processing even when it ranks before the A65 of the other lane, and only the lane
      // that feeds the A65 is inference.
      const auto make_branched_package = [&](const std::size_t mla_count, const BranchedTail tail,
                                             const bool slice_views = false,
                                             const std::string& a65_dtype = "float32") {
        const fs::path package =
            root.parent_path() / ("neat-modelpack-branched-tail-" + std::to_string(mla_count) +
                                  "-" + std::to_string(static_cast<int>(tail)) +
                                  (slice_views ? "-slice-" : "-") + a65_dtype + "-unit");
        fs::remove_all(package, ec);
        fs::create_directories(package / "etc", ec);
        fs::create_directories(package / "lib", ec);
        fs::create_directories(package / "share", ec);
        require(!ec, "failed to create synthetic branched-tail package layout");
        write_branched_tail_manifest(package / "etc" / "model_mpk.json", mla_count, tail,
                                     slice_views, a65_dtype);
        for (std::size_t index = 0U; index < mla_count; ++index) {
          const bool last = index + 1U == mla_count;
          write_topology_elf(package / "share" / mla_elf_name(index),
                             "data.ifm.persistent.afe_direct_input_0.b0", 16U,
                             "data.ofm.persistent.afe_mla_output_0.b0", last ? 4900U : 16U);
        }
        write_host_module(package / "lib" / "host.so", 1U, {"host_input"},
                          tail == BranchedTail::PublicCastBesideA65 ? "bfloat16" : "float32",
                          a65_dtype);
        return package;
      };
      const auto lists_post_op = [](const auto& capability, const std::string& plugin_name) {
        return std::any_of(capability.ordered_post_ops.begin(), capability.ordered_post_ops.end(),
                           [&](const auto& op) { return op.plugin_name == plugin_name; });
      };
      const auto stage_names =
          [](const std::vector<simaai::neat::internal::ExecutionStage>& stages) {
            std::string joined;
            for (const auto& stage : stages)
              joined += stage.stage_name + " ";
            return joined;
          };
      // The complete public projection of a route: every declared output, in order, in the
      // route egress and in what the public Model reports.
      struct PublishedOutput {
        std::string stage;
        std::string tensor;
        std::vector<std::int64_t> shape;
        simaai::neat::TensorDType dtype = simaai::neat::TensorDType::Float32;
      };
      const auto require_published = [&](const std::string& label, const fs::path& package,
                                         const auto& route,
                                         const std::vector<PublishedOutput>& expected) {
        std::string actual;
        for (const auto& egress : route.egress_contracts)
          actual += egress.source_stage + "/" + egress.source_tensor_name + " ";
        bool same = route.egress_contracts.size() == expected.size();
        for (std::size_t index = 0U; same && index < expected.size(); ++index) {
          const auto& egress = route.egress_contracts[index];
          same = egress.source_stage == expected[index].stage &&
                 egress.source_tensor_name == expected[index].tensor &&
                 egress.logical_shape == expected[index].shape;
        }
        require(same,
                label + "the route must publish every declared output in order, got: " + actual);
        const simaai::neat::Model public_model(package.string(), singleton_options);
        const auto specs = public_model.output_specs();
        bool same_specs = specs.size() == expected.size();
        for (std::size_t index = 0U; same_specs && index < expected.size(); ++index)
          same_specs =
              specs[index].shape == expected[index].shape &&
              specs[index].dtypes == std::vector<simaai::neat::TensorDType>{expected[index].dtype};
        require(same_specs,
                label + "Model::output_specs() must list every declared output in order, got " +
                    std::to_string(specs.size()) + " outputs");
      };
      // A slice split publishes the terminal PassThrough contracts; an unpack split publishes
      // the producing stages. Both list the public cast and the A65 output, in declared order.
      const auto branched_outputs = [](const bool slice_views,
                                       const simaai::neat::TensorDType a65_dtype =
                                           simaai::neat::TensorDType::Float32) {
        return slice_views
                   ? std::vector<PublishedOutput>{{"PassThrough", "pass_public", {1, 1225}},
                                                  {"PassThrough", "pass_a65", {1, 1225}, a65_dtype}}
                   : std::vector<PublishedOutput>{{"cast_public", "cast_public_out", {1, 1225}},
                                                  {"APU_a65", "output", {1, 1225}, a65_dtype}};
      };
      for (const bool slice_views : {false, true})
        for (const std::size_t mla_count : {std::size_t{1U}, std::size_t{2U}}) {
          // The public cast ranks before the A65 but feeds nothing.
          const std::string label = std::to_string(mla_count) + "-MLA pack, " +
                                    (slice_views ? "slice" : "unpack") +
                                    " split, public branch beside the A65: ";
          const fs::path package =
              make_branched_package(mla_count, BranchedTail::PublicCastBesideA65, slice_views);
          ModelPack branched_model(package.string());
          branched_model.prepare_for_execution();
          const auto branched_plan = branched_model.execution_plan();
          const auto& branched_infer = branched_plan.infer;
          require(branched_plan.post.size() == 1U &&
                      branched_plan.post.front().kind == ExecutionStageKind::Cast &&
                      branched_plan.post.front().stage_name == "cast_public",
                  label + "the public cast must be the only post stage, got post: " +
                      stage_names(branched_plan.post));
          require(branched_infer.size() >= 2U &&
                      branched_infer.back().kind == ExecutionStageKind::HostTvm &&
                      branched_infer[branched_infer.size() - 2U].kind == ExecutionStageKind::Mla,
                  label + "inference must end with the MLA and the A65, got infer: " +
                      stage_names(branched_infer));
          require(branched_model.infer_output_name() == branched_infer.back().stage_name &&
                      branched_infer.back().stage_name == "APU_a65",
                  label + "the inference output must be the A65");
          const auto branched_full = branched_model.stage_facts_for_model_stage(ModelStage::Full);
          require(branched_model.stage_facts_for_model_stage(ModelStage::MlaOnly).size() + 1U ==
                      branched_full.size(),
                  label + "the MLA-only view must drop only the public cast");
          const auto public_fact = find_fact(branched_full, "cast_public");
          require(public_fact != branched_full.end() && public_fact->processcvu_contract &&
                      public_fact->processcvu_contract->physical_command_role ==
                          sc::PhysicalCommandRole::Egress,
                  label + "the public cast must be an egress command");
          const auto capability = simaai::neat::internal::extract_route_capability(branched_model);
          require(capability.has_external_post &&
                      capability.post_kind == PostRouteStageKind::Cast &&
                      lists_post_op(capability, "cast_public"),
                  label + "the capability must keep the public cast as its post op");
          const auto branched_route = plan_route(branched_model);
          require(branched_route.include_post_stage && branched_route.post_chain.size() == 1U &&
                      branched_route.selected_post_kind == PostRouteStageKind::Cast,
                  label + "the route must keep the public cast as its post stage");
          require_published(label, package, branched_route, branched_outputs(slice_views));
        }

      // Each output lane gets its own role: the lane feeding the A65 is inference and the public
      // lane is post-processing, wherever the public cast ranks relative to the A65.
      for (const bool slice_views : {false, true})
        for (const BranchedTail tail :
             {BranchedTail::PublicCastAfterA65, BranchedTail::PublicCastBeforeA65}) {
          for (const std::size_t mla_count : {std::size_t{1U}, std::size_t{2U}}) {
            const std::string label =
                std::to_string(mla_count) + "-MLA pack, " + (slice_views ? "slice" : "unpack") +
                " split, public cast ranked " +
                (tail == BranchedTail::PublicCastAfterA65 ? "after" : "before") + " the A65: ";
            const fs::path package = make_branched_package(mla_count, tail, slice_views);
            ModelPack lane_model(package.string());
            lane_model.prepare_for_execution();
            const auto lane_plan = lane_model.execution_plan();
            const auto& lane_infer = lane_plan.infer;
            require(lane_plan.post.size() == 1U &&
                        lane_plan.post.front().stage_name == "cast_public",
                    label + "the public cast must be the only post stage, got post: " +
                        stage_names(lane_plan.post));
            require(
                lane_infer.size() >= 3U && lane_infer.back().kind == ExecutionStageKind::HostTvm &&
                    lane_infer[lane_infer.size() - 2U].stage_name == "cast_feed" &&
                    lane_infer[lane_infer.size() - 3U].kind == ExecutionStageKind::Mla,
                label +
                    "inference must end with the MLA, the feeding cast and the A65, got infer: " +
                    stage_names(lane_infer));
            const auto& feed_stage = lane_infer[lane_infer.size() - 2U];
            const auto& public_stage = lane_plan.post.front();
            const bool shared_command =
                std::any_of(feed_stage.physical_command_ids.begin(),
                            feed_stage.physical_command_ids.end(), [&](const auto id) {
                              return std::find(public_stage.physical_command_ids.begin(),
                                               public_stage.physical_command_ids.end(),
                                               id) != public_stage.physical_command_ids.end();
                            });
            require(!shared_command && feed_stage.execution_op_ids.size() == 1U &&
                        public_stage.execution_op_ids.size() == 1U &&
                        feed_stage.physical_cohort_id != public_stage.physical_cohort_id,
                    label + "the two lanes must not share a command or a cohort");
            require(lane_model.infer_output_name() == lane_infer.back().stage_name &&
                        lane_infer.back().stage_name == "APU_a65",
                    label + "the inference output must be the A65");
            const auto lane_full = lane_model.stage_facts_for_model_stage(ModelStage::Full);
            require(lane_model.stage_facts_for_model_stage(ModelStage::MlaOnly).size() + 1U ==
                        lane_full.size(),
                    label + "the MLA-only view must keep the feeding cast and drop the public one");
            const auto feed_fact = find_fact(lane_full, "cast_feed");
            const auto public_fact = find_fact(lane_full, "cast_public");
            const auto lane_a65_fact = find_fact(lane_full, "APU_a65");
            require(feed_fact != lane_full.end() && feed_fact->processcvu_contract &&
                        feed_fact->processcvu_contract->physical_command_role ==
                            sc::PhysicalCommandRole::Interstitial &&
                        public_fact != lane_full.end() && public_fact->processcvu_contract &&
                        public_fact->processcvu_contract->physical_command_role ==
                            sc::PhysicalCommandRole::Egress,
                    label + "the feeding cast must be interstitial and the public cast egress");
            require(lane_a65_fact != lane_full.end() && feed_fact < lane_a65_fact,
                    label + "the feeding cast must run before the A65");
            const auto lane_capability =
                simaai::neat::internal::extract_route_capability(lane_model);
            require(lane_capability.has_external_post &&
                        lane_capability.post_kind == PostRouteStageKind::Cast &&
                        lists_post_op(lane_capability, "cast_public") &&
                        !lists_post_op(lane_capability, "cast_feed"),
                    label + "the capability must list only the public cast as post");
            const auto lane_route = plan_route(lane_model);
            require(lane_route.include_post_stage && lane_route.post_chain.size() == 1U &&
                        lane_route.selected_post_kind == PostRouteStageKind::Cast,
                    label + "the route must keep the public cast as its post stage");
            require_published(label, package, lane_route, branched_outputs(slice_views));
          }
        }

      // The public cast publishes FP32, but the A65 output beside it keeps its own dtype, such as
      // the int32 token of a decoder.
      for (const bool slice_views : {false, true})
        for (const BranchedTail tail :
             {BranchedTail::PublicCastAfterA65, BranchedTail::PublicCastBeforeA65}) {
          const std::string label =
              std::string("int32 A65 output, ") + (slice_views ? "slice" : "unpack") +
              " split, public cast " +
              (tail == BranchedTail::PublicCastAfterA65 ? "after" : "before") + " the A65: ";
          const fs::path package = make_branched_package(1U, tail, slice_views, "int32");
          ModelPack int32_model(package.string());
          int32_model.prepare_for_execution();
          require_published(label, package, plan_route(int32_model),
                            branched_outputs(slice_views, simaai::neat::TensorDType::Int32));
        }

      // A cast in front of the first MLA is balanced by a cast between the last MLA and the A65
      // that consumes it: that cast is inference work, but it still satisfies cast symmetry, adds
      // no post stage, and leaves the route unambiguous.
      for (const std::size_t mla_count : {std::size_t{1U}, std::size_t{2U}}) {
        const std::string label =
            std::to_string(mla_count) + "-MLA pack, ingress cast and cast before terminal A65: ";
        const fs::path symmetry_package = make_mla_a65_package(
            "neat-modelpack-cast-symmetry-" + std::to_string(mla_count) + "-unit", 1U, mla_count,
            MlaTailCast::BeforeA65, /*ingress_cast=*/true);
        ModelPack symmetry_model(symmetry_package.string());
        const auto parsed = simaai::neat::internal::parse_model_from_pack(symmetry_model);
        require(parsed.needs.pre_cast, label + "the pack must have an ingress cast");
        for (const auto& warning : parsed.warnings)
          require(warning.find("cast symmetry unresolved") == std::string::npos,
                  label + "the parser must not warn about cast symmetry, got: " + warning);
        simaai::neat::internal::ModelSemantics symmetry_semantics;
        require(simaai::neat::internal::parse_model_semantics_from_pack(symmetry_model,
                                                                        &symmetry_semantics),
                label + "the semantics must parse");
        require(symmetry_semantics.pre_cast_needed && symmetry_semantics.cast_symmetry_ok,
                label + "the semantics must report cast symmetry as satisfied");
        const auto symmetry_capability =
            simaai::neat::internal::extract_route_capability(symmetry_model);
        require(symmetry_capability.needs.pre_cast,
                label + "the capability must see the ingress cast");
        for (const auto& evidence : symmetry_capability.evidence)
          require(evidence.find("cast_symmetry_unresolved") == std::string::npos,
                  label + "the capability must not record unresolved symmetry, got: " + evidence);
        const auto selection = simaai::neat::internal::plan_route_selection(
            singleton_options, simaai::neat::internal::PreprocessPlannerResult{},
            symmetry_capability);
        require(!selection.ambiguous && selection.effective.cast_symmetry_ok,
                label + "the route must not be ambiguous, got: " + selection.ambiguity_reason);
        require(!parsed.needs.post_cast && !symmetry_capability.needs.post_cast,
                label + "the cast feeding the A65 must not count as a post cast");
        const auto symmetry_route = plan_route(symmetry_model);
        require(!symmetry_route.include_post_stage && symmetry_route.post_chain.empty() &&
                    symmetry_route.selected_post_kind == PostRouteStageKind::None,
                label + "the route must not add a post stage");
      }
      // A model output that is also the input of the terminal A65: the cast stays inference work
      // ahead of the A65, no post stage appears, and both declared outputs are published in
      // declared order.
      {
        const std::string label = "1-MLA pack, cast output declared public beside the A65 output: ";
        const fs::path public_package = make_mla_a65_package(
            "neat-modelpack-public-feeding-cast-unit", 1U, 1U, MlaTailCast::BeforeA65,
            /*ingress_cast=*/false, /*public_cast_output=*/true);
        ModelPack public_model(public_package.string());
        public_model.prepare_for_execution();
        const auto public_plan = public_model.execution_plan();
        const auto public_cast_stage =
            std::find_if(public_plan.infer.begin(), public_plan.infer.end(),
                         [](const auto& stage) { return stage.kind == ExecutionStageKind::Cast; });
        require(public_cast_stage != public_plan.infer.end() && public_plan.post.empty(),
                label + "the cast must be inference and post must be empty, got infer: " +
                    stage_names(public_plan.infer) + "post: " + stage_names(public_plan.post));
        const auto public_facts = public_model.stage_facts_for_model_stage(ModelStage::Full);
        const auto public_cast_fact = find_fact(public_facts, public_cast_stage->stage_name);
        require(public_cast_fact != public_facts.end() && public_cast_fact->processcvu_contract &&
                    public_cast_fact->processcvu_contract->physical_command_role ==
                        sc::PhysicalCommandRole::Interstitial,
                label + "the cast must be interstitial");
        require(public_plan.infer.back().kind == ExecutionStageKind::HostTvm &&
                    public_cast_stage + 1 != public_plan.infer.end(),
                label + "the cast must run before the A65, got infer: " +
                    stage_names(public_plan.infer));
        const auto declared_in_order = [&](const auto& contracts) {
          return contracts.size() == 2U && contracts[0].source_tensor_name == "pass_cast_in_0" &&
                 contracts[1].source_tensor_name == "pass_output";
        };
        const auto public_capability =
            simaai::neat::internal::extract_route_capability(public_model);
        require(declared_in_order(public_capability.egress_contracts),
                label + "the capability must list both declared outputs in order");
        const auto public_route = plan_route(public_model);
        require(!public_route.include_post_stage && public_route.post_chain.empty(),
                label + "the route must not add a post stage");
        require(declared_in_order(public_route.egress_contracts),
                label + "the route must publish both declared outputs in order");
      }
      // Two casts fanned out of the terminal A65 are both post work and both published.
      {
        const std::string label = "1-MLA pack, two public casts after the terminal A65: ";
        const fs::path package = make_mla_a65_package("neat-modelpack-two-casts-after-a65-unit", 1U,
                                                      1U, MlaTailCast::TwoAfterA65);
        ModelPack model(package.string());
        model.prepare_for_execution();
        const auto plan = model.execution_plan();
        require(plan.infer.back().kind == ExecutionStageKind::HostTvm && !plan.post.empty(),
                label + "the casts must be post-processing after the A65, got infer: " +
                    stage_names(plan.infer) + "post: " + stage_names(plan.post));
        require_published(label, package, plan_route(model),
                          {{"cast_a", "output_a", {1, 1225}}, {"cast_b", "output_b", {1, 1225}}});
      }

      // The inference boundary holds for every materialized CVU kind, not only casts.
      const auto make_cvu_tail_package = [&](const CvuTailA65 tail) {
        const fs::path package =
            root.parent_path() /
            ("neat-modelpack-cvu-tail-a65-" + std::to_string(static_cast<int>(tail)) + "-unit");
        fs::remove_all(package, ec);
        fs::create_directories(package / "etc", ec);
        fs::create_directories(package / "lib", ec);
        fs::create_directories(package / "share", ec);
        require(!ec, "failed to create synthetic CVU-tail package layout");
        write_cvu_tail_a65_manifest(package / "etc" / "model_mpk.json", tail);
        const auto shapes = cvu_tail_a65_shapes(tail);
        write_topology_elf(package / "share" / "model.elf",
                           "data.ifm.persistent.afe_direct_input_0.b0", 16U,
                           "data.ofm.persistent.afe_mla_output_0.b0", shapes.mla_output_bytes);
        write_unary_host_module(package / "lib" / "host.so", shapes.a65_input, shapes.a65_output,
                                tail == CvuTailA65::DequantizeView ||
                                    tail == CvuTailA65::DequantizeViewBesideDequantize);
        return package;
      };
      // Dequantize, and detessellate + dequantize, feeding a terminal A65 that runs a command:
      // the CVU work is inference, post is empty and only the A65 output is published.
      for (const CvuTailA65 tail : {CvuTailA65::Dequantize, CvuTailA65::DetessDequantize}) {
        const bool detess = tail == CvuTailA65::DetessDequantize;
        const std::string label = std::string("1-MLA pack, ") +
                                  (detess ? "detessellate and dequantize" : "dequantize") +
                                  " before terminal A65: ";
        const fs::path package = make_cvu_tail_package(tail);
        ModelPack model(package.string());
        model.prepare_for_execution();
        const auto plan = model.execution_plan();
        const auto& infer = plan.infer;
        require(plan.post.empty() && infer.size() == 3U &&
                    infer[0].kind == ExecutionStageKind::Mla &&
                    infer[2].kind == ExecutionStageKind::HostTvm &&
                    infer[1].execution_op_ids.size() == (detess ? 2U : 1U),
                label + "inference must be the MLA, the CVU work and the A65, got infer: " +
                    stage_names(infer) + "post: " + stage_names(plan.post));
        const auto full = model.stage_facts_for_model_stage(ModelStage::Full);
        require(model.stage_facts_for_model_stage(ModelStage::MlaOnly).size() == full.size(),
                label + "the MLA-only view must keep the CVU work");
        const auto cvu_fact = find_fact(full, infer[1].stage_name);
        const auto a65_fact = find_fact(full, infer[2].stage_name);
        require(cvu_fact != full.end() && cvu_fact->processcvu_contract &&
                    cvu_fact->processcvu_contract->physical_command_role ==
                        sc::PhysicalCommandRole::Interstitial &&
                    a65_fact != full.end() && cvu_fact < a65_fact,
                label + "the CVU work must be an interstitial command ahead of the A65");
        const auto parsed = simaai::neat::internal::parse_model_from_pack(model);
        require(!parsed.needs.post_dequantization && !parsed.needs.post_detessellation,
                label + "the parser must not report post work");
        const auto capability = simaai::neat::internal::extract_route_capability(model);
        require(!capability.has_external_post && capability.ordered_post_ops.empty() &&
                    capability.post_kind == PostRouteStageKind::None,
                label + "the capability must not list post work");
        const auto route = plan_route(model);
        require(!route.include_post_stage && route.post_chain.empty() &&
                    route.selected_post_kind == PostRouteStageKind::None,
                label + "the route must not add a post stage");
        const auto shape = cvu_tail_a65_shapes(tail).a65_output.get<std::vector<std::int64_t>>();
        require_published(label, package, route, {{"APU_a65", "a65_out", shape}});
      }
      // An A65 that is only a reshape view runs no command and is not a compute sink: the
      // dequantize in front of it stays post-processing and its output stays published, alone
      // and beside a second public dequantize lane.
      for (const CvuTailA65 tail :
           {CvuTailA65::DequantizeView, CvuTailA65::DequantizeViewBesideDequantize}) {
        const bool two_lanes = tail == CvuTailA65::DequantizeViewBesideDequantize;
        const std::string label = std::string("1-MLA pack, dequantize before a view-only A65") +
                                  (two_lanes ? " beside a public dequantize: " : ": ");
        const fs::path package = make_cvu_tail_package(tail);
        ModelPack model(package.string());
        require(model.view_only_host_plugins() ==
                    (two_lanes ? std::vector<bool>{false, false, false, true, false, false}
                               : std::vector<bool>{false, false, true}),
                label + "only the A65 must be classified as a view");
        model.prepare_for_execution();
        const auto plan = model.execution_plan();
        std::size_t post_ops = 0U;
        for (const auto& stage : plan.post)
          post_ops += stage.execution_op_ids.size();
        require(plan.infer.size() == 1U && plan.infer.front().kind == ExecutionStageKind::Mla &&
                    post_ops == (two_lanes ? 2U : 1U),
                label +
                    "inference must end at the MLA and post must hold every dequantize, got "
                    "infer: " +
                    stage_names(plan.infer) + "post: " + stage_names(plan.post));
        const auto full = model.stage_facts_for_model_stage(ModelStage::Full);
        for (const auto& stage : plan.post) {
          const auto fact = find_fact(full, stage.stage_name);
          require(fact != full.end() && fact->processcvu_contract &&
                      fact->processcvu_contract->physical_command_role ==
                          sc::PhysicalCommandRole::Egress,
                  label + "the dequantize work must be an egress command");
        }
        const auto capability = simaai::neat::internal::extract_route_capability(model);
        require(capability.has_external_post &&
                    capability.post_kind == PostRouteStageKind::Dequantize &&
                    lists_post_op(capability, "dequant_0") &&
                    lists_post_op(capability, "dequant_1") == two_lanes,
                label + "the capability must list every dequantize as post");
        const auto route = plan_route(model);
        require(route.include_post_stage &&
                    route.selected_post_kind == PostRouteStageKind::Dequantize,
                label + "the route must keep the dequantize post stage");
        std::vector<PublishedOutput> expected{{"dequant_0", "dequant_0_out", {1, 1225}}};
        if (two_lanes)
          expected.push_back({"dequant_1", "dequant_1_out", {1, 1225}});
        require_published(label, package, route, expected);
      }
    }));
