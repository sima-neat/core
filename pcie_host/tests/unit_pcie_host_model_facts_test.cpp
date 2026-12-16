#include "PcieModelFactsReaderInternal.h"
#include "pipeline/internal/sima/static_contract/MpkDecoder.h"

#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace pcie_internal = simaai::neat::pcie::internal;
namespace mpk = simaai::neat::pipeline_internal::sima;
namespace sc = simaai::neat::pipeline_internal::sima::static_contract;

namespace {

void require(const bool condition, const std::string& message) {
  if (!condition) {
    throw std::runtime_error(message);
  }
}

mpk::MpkTensorContract tensor(std::string name, std::string dtype, std::vector<std::int64_t> shape,
                              const std::size_t size_bytes) {
  mpk::MpkTensorContract out;
  out.name = std::move(name);
  out.dtype = std::move(dtype);
  out.mpk_shape = std::move(shape);
  out.size_bytes = size_bytes;
  return out;
}

void test_ingress_uses_root_consumer() {
  mpk::MpkContract contract;
  contract.ingress_tensors.push_back(tensor("shared", "", {}, 0));

  mpk::MpkPluginIoContract downstream;
  downstream.name = "downstream";
  downstream.sequence = 1;
  downstream.input_tensors.push_back(tensor("shared", "FP32", {8, 8}, 256));

  mpk::MpkPluginIoContract root;
  root.name = "root";
  root.sequence = 0;
  root.input_tensors.push_back(tensor("shared", "INT8", {2, 3}, 6));
  root.output_tensors.push_back(tensor("shared", "INT8", {2, 3}, 6));

  contract.plugins = {downstream, root};
  contract.edges.push_back(mpk::MpkContractEdge{
      .src_plugin_index = 1,
      .src_output_index = 0,
      .dst_plugin_index = 0,
      .dst_input_index = 0,
      .src_plugin = "root",
      .dst_plugin = "downstream",
      .tensor_name = "shared",
  });

  const auto inputs = pcie_internal::detail::application_input_contracts(contract);
  require(inputs.size() == 1U, "expected one application input");
  require(inputs.front().logical_dtype == "INT8", "must select root-consumer dtype");
  require(inputs.front().logical_shape == std::vector<std::int64_t>({2, 3}),
          "must select root-consumer shape");
  require(inputs.front().size_bytes == 6U, "must select root-consumer size");
}

void test_unsupported_input_dtypes_fail_early() {
  for (const std::string dtype : {std::string("UINT16"), std::string("FP64")}) {
    bool rejected = false;
    try {
      pcie_internal::detail::validate_supported_input_dtype(
          tensor("input", dtype, {1}, dtype == "UINT16" ? 2U : 8U));
    } catch (const std::runtime_error& error) {
      rejected = std::string(error.what()).find("unsupported dtype") != std::string::npos;
    }
    require(rejected, dtype + " input must be rejected during model inspection");
  }

  pcie_internal::detail::validate_supported_input_dtype(tensor("input", "INT8", {1}, 1));
  pcie_internal::detail::validate_supported_input_dtype(tensor("input", "FP32", {1}, 4));
}

mpk::MpkPluginIoContract stage(std::string name, std::string kernel,
                               std::vector<mpk::MpkTensorContract> inputs,
                               std::vector<mpk::MpkTensorContract> outputs) {
  mpk::MpkPluginIoContract out;
  out.name = std::move(name);
  out.kernel = std::move(kernel);
  out.input_tensors = std::move(inputs);
  out.output_tensors = std::move(outputs);
  return out;
}

mpk::MpkTensorContract head(std::string name, std::vector<std::int64_t> mpk_shape,
                            std::vector<std::int64_t> logical_shape, const std::size_t size_bytes,
                            const std::string& dtype = "INT8") {
  auto out = tensor(std::move(name), dtype, std::move(mpk_shape), size_bytes);
  out.logical_shape = std::move(logical_shape);
  out.logical_dtype = dtype;
  return out;
}

void link(mpk::MpkContract& contract, const std::size_t src, const int src_output,
          const std::size_t dst, const int dst_input) {
  contract.edges.push_back(mpk::MpkContractEdge{
      .src_plugin_index = src,
      .src_output_index = src_output,
      .dst_plugin_index = dst,
      .dst_input_index = dst_input,
      .src_plugin = contract.plugins[src].name,
      .dst_plugin = contract.plugins[dst].name,
      .tensor_name =
          contract.plugins[src].output_tensors[static_cast<std::size_t>(src_output)].name,
  });
}

// An MLA-only capable contract: one quantize stage per input, optionally joined by an ifm pack
// (the MLA always ingests one buffer), the MLA, an unpack into two heads, a slice on the first
// head, and one dequantize per head. The pack consumes the inputs in reverse order so that
// publishing in pack order - the layout of the staged payload - is load-bearing. A BF16 contract
// casts instead of quantizing and carries no quantization parameters.
mpk::MpkContract mla_only_contract(const std::size_t input_count = 1, const bool pack = false,
                                   const std::string& dtype = "INT8") {
  mpk::MpkContract contract;
  const std::size_t e = dtype == "INT8" ? 1U : 2U;
  const char* pre = e == 1U ? "quantization_transform" : "cast_transform";
  const char* post = e == 1U ? "dequantization_transform" : "cast_transform";
  const mpk::MpkTensorContract ingress[] = {tensor("input_0", "FP32", {2, 3, 4}, 96),
                                            tensor("input_1", "FP32", {1, 4, 4}, 64)};
  const mpk::MpkTensorContract quantized[] = {
      head("quantize_0", {1, 2, 3, 4}, {2, 3, 4}, 24 * e, dtype),
      head("quantize_1", {1, 1, 4, 4}, {1, 4, 4}, 16 * e, dtype)};
  const mpk::MpkQuantContract input_quant[] = {{.scales = {4.0}, .zero_points = {-128}},
                                               {.scales = {8.0}, .zero_points = {5}}};
  std::vector<mpk::MpkTensorContract> packed_parts;
  std::size_t packed_bytes = 0;
  for (std::size_t i = 0; i < input_count; ++i) {
    contract.ingress_tensors.push_back(ingress[i]);
    contract.plugins.push_back(stage(quantized[i].name, pre, {ingress[i]}, {quantized[i]}));
    if (e == 1U) {
      contract.plugins.back().quant = input_quant[i];
    }
    packed_parts.insert(packed_parts.begin(), quantized[i]);
    packed_bytes += quantized[i].size_bytes;
  }
  const auto packed = tensor("MLA_0_ifm_pack_transform", "",
                             {1, static_cast<std::int64_t>(packed_bytes)}, packed_bytes);
  const auto carrier = tensor("MLA_0", "", {1, 160 * static_cast<std::int64_t>(e)}, 160 * e);
  const auto unpack_0 =
      head("MLA_0_ofm_unpack_transform_0", {1, 2, 3, 16}, {2, 3, 16}, 96 * e, dtype);
  const auto unpack_1 =
      head("MLA_0_ofm_unpack_transform_1", {1, 1, 4, 16}, {1, 4, 16}, 64 * e, dtype);
  const auto slice_0 =
      head("slice_MLA_0/tuple_get_item_0_slice_transform", {1, 2, 3, 2}, {2, 3, 2}, 12 * e, dtype);
  const auto out_0 = tensor("dequantize_2/head_0", "FP32", {2, 3, 2}, 48);
  const auto out_1 = tensor("dequantize_3/head_1", "FP32", {1, 4, 16}, 256);

  if (pack) {
    contract.plugins.push_back(stage(packed.name, "pack_transform", packed_parts, {packed}));
  }
  const std::size_t mla = contract.plugins.size();
  contract.plugins.push_back(stage("MLA_0", "mla", {pack ? packed : quantized[0]}, {carrier}));
  contract.plugins[mla].processor = "MLA";
  contract.plugins.push_back(
      stage("MLA_0_ofm_unpack_transform", "unpack_transform", {carrier}, {unpack_0, unpack_1}));
  contract.plugins.push_back(stage(slice_0.name, "slice_transform", {unpack_0}, {slice_0}));
  contract.plugins.back().slice_begin = {0, 0, 0, 0};
  contract.plugins.push_back(stage("dequantize_2", post, {slice_0}, {out_0}));
  contract.plugins.push_back(stage("dequantize_3", post, {unpack_1}, {out_1}));
  if (e == 1U) {
    contract.plugins[mla + 3].quant = mpk::MpkQuantContract{.scales = {0.5}, .zero_points = {3}};
    contract.plugins[mla + 4].quant = mpk::MpkQuantContract{.scales = {2.0}, .zero_points = {-7}};
  }
  contract.plugins.push_back(stage("PassThrough", "pass_through", {out_0, out_1}, {out_0, out_1}));
  for (std::size_t i = 0; i < contract.plugins.size(); ++i) {
    contract.plugins[i].sequence = static_cast<int>(i);
  }

  for (std::size_t i = 0; i < input_count; ++i) {
    if (pack) {
      link(contract, i, 0, mla - 1, static_cast<int>(input_count - 1 - i));
    } else {
      link(contract, i, 0, mla, 0);
    }
  }
  if (pack) {
    link(contract, mla - 1, 0, mla, 0);
  }
  link(contract, mla, 0, mla + 1, 0);
  link(contract, mla + 1, 0, mla + 2, 0);
  link(contract, mla + 2, 0, mla + 3, 0);
  link(contract, mla + 1, 1, mla + 4, 0);
  link(contract, mla + 3, 0, mla + 5, 0);
  link(contract, mla + 4, 0, mla + 5, 1);
  return contract;
}

template <typename Fn>
void require_rejected(Fn&& fn, const std::string& needle, const std::string& message) {
  bool rejected = false;
  try {
    fn();
  } catch (const std::runtime_error& error) {
    rejected = std::string(error.what()).find(needle) != std::string::npos;
  }
  require(rejected, message);
}

void test_mla_only_rejects_unsupported_stages() {
  require_rejected([] { (void)pcie_internal::detail::read_mla_only_facts(mpk::MpkContract{}); },
                   "MLA stage", "a contract without an MLA stage must be rejected");

  auto tessellated = mla_only_contract();
  tessellated.plugins.push_back(stage("tessellate_0", "tessellation_transform", {}, {}));
  require_rejected([&] { (void)pcie_internal::detail::read_mla_only_facts(tessellated); },
                   "tessellate_0", "a tessellation stage must be rejected");

  auto fused = mla_only_contract();
  fused.plugins.front().kernel = "quantize_tessellate_transform";
  require_rejected([&] { (void)pcie_internal::detail::read_mla_only_facts(fused); }, "quantize_0",
                   "a fused quantize+tessellate stage must be rejected");
}

void test_mla_only_rejects_non_dense_inputs() {
  auto fp16 = mla_only_contract();
  fp16.plugins[0].output_tensors.front().logical_dtype = "FP16";
  require_rejected([&] { (void)pcie_internal::detail::read_mla_only_facts(fp16); }, "must be INT8",
                   "an FP16 MLA input must be rejected");

  auto padded = mla_only_contract();
  padded.plugins[0].output_tensors.front().size_bytes = 32;
  require_rejected([&] { (void)pcie_internal::detail::read_mla_only_facts(padded); },
                   "not a dense INT8 tensor", "a padded MLA input must be rejected");
}

void test_mla_only_facts_describe_ingress_and_heads() {
  const auto facts = pcie_internal::detail::read_mla_only_facts(mla_only_contract());

  require(facts.inputs.size() == 1U, "expected one mla_only input");
  require(facts.inputs.front().name == "input_0", "input must carry the public name");
  require(facts.inputs.front().dtype == "INT8", "input must be INT8");
  require(facts.inputs.front().shape == std::vector<std::int64_t>({2, 3, 4}),
          "input must use the MLA logical shape");
  require(facts.inputs.front().size_bytes == 24U && facts.packed_input_bytes == 24U,
          "input must use the MLA byte size");
  require(facts.inputs.front().quant.has_value() && facts.inputs.front().quant->scale == 0.25f &&
              facts.inputs.front().quant->zero_point == -128,
          "input quant must publish the inverted quantize scale");
  require(!facts.packed_input.has_value(), "a direct MLA input needs no packed carrier");

  require(facts.outputs.size() == 2U, "expected two mla_only heads");
  const auto& sliced = facts.outputs[0];
  require(sliced.name == "head_0", "sliced head must carry the dequantized output name");
  require(sliced.quant.has_value() && sliced.quant->scale == 2.0f && sliced.quant->zero_point == 3,
          "sliced head must publish the inverted dequantize scale");
  require(sliced.dtype == "INT8" && sliced.shape == std::vector<std::int64_t>({2, 3, 2}) &&
              sliced.size_bytes == 12U,
          "sliced head must publish its logical INT8 geometry");
  require(sliced.transport_strides_bytes == std::vector<std::int64_t>({48, 16, 1}),
          "sliced head must carry the padded unpack strides");
  require(sliced.payload_offset == 0U && sliced.dense_offset == 0U,
          "sliced head must start the carrier and the dense block");

  const auto& direct = facts.outputs[1];
  require(direct.name == "head_1" && direct.quant.has_value() && direct.quant->scale == 0.5f &&
              direct.quant->zero_point == -7,
          "direct head must carry its dequantized name and parameters");
  require(direct.shape == std::vector<std::int64_t>({1, 4, 16}) && direct.size_bytes == 64U,
          "direct head must publish its logical INT8 geometry");
  require(direct.transport_strides_bytes == std::vector<std::int64_t>({64, 16, 1}),
          "direct head must carry contiguous strides");
  require(direct.payload_offset == 96U && direct.dense_offset == 12U,
          "direct head must follow the sliced head in the carrier and the dense block");

  require(facts.packed_output_bytes == 160U, "packed output must be the raw carrier");
  require(facts.dense_output_bytes == 76U, "dense output must be the logical sum");
  require(!facts.has_preprocess && !facts.has_boxdecode, "mla_only publishes no CVU stages");
}

void test_mla_only_supports_multiple_output_carriers() {
  for (const std::string dtype : {std::string("INT8"), std::string("BF16")}) {
    const std::size_t elem = dtype == "INT8" ? 1U : 2U;
    auto contract = mla_only_contract(1, false, dtype);
    auto heads = contract.plugins[2].output_tensors;
    for (std::size_t i = 0; i < heads.size(); ++i) {
      heads[i].name = "MLA_0_" + std::to_string(i);
      heads[i].physical_index = static_cast<int>(i);
    }
    contract.plugins[1].output_tensors = heads;
    contract.plugins.erase(contract.plugins.begin() + 2); // Direct MLA outputs need no unpack.
    contract.plugins[2].input_tensors = {heads[0]};
    contract.plugins[4].input_tensors = {heads[1]};
    contract.edges.clear();
    link(contract, 0, 0, 1, 0);
    link(contract, 1, 0, 2, 0);
    link(contract, 2, 0, 3, 0);
    link(contract, 1, 1, 4, 0);
    link(contract, 3, 0, 5, 0);
    link(contract, 4, 0, 5, 1);

    const auto facts = pcie_internal::detail::read_mla_only_facts(contract);
    require(facts.outputs.size() == 2U && facts.outputs[0].name == "head_0" &&
                facts.outputs[1].name == "head_1",
            "separate carriers must preserve the public heads");
    require(facts.outputs[0].size_bytes == 12U * elem &&
                facts.outputs[1].size_bytes == 64U * elem && facts.outputs[0].dtype == dtype &&
                facts.outputs[1].dtype == dtype,
            "separate carriers must publish logical shapes and activation dtype");
    require(facts.outputs[0].payload_offset == 0 && facts.outputs[1].payload_offset == 96U * elem &&
                facts.packed_output_bytes == 160U * elem,
            "carrier bases must include padding, not just logical bytes");
    require(facts.outputs[0].carrier_span_bytes == 96U * elem &&
                facts.outputs[1].carrier_span_bytes == 64U * elem,
            "carrier spans must retain padding in the returned bindings");
    require(facts.dense_output_bytes == 76U * elem,
            "separate padded carriers must retain dense compaction");

    contract.plugins[2].slice_begin = {0, 0, 0, 2};
    std::swap(contract.plugins.back().input_tensors[0], contract.plugins.back().input_tensors[1]);
    const auto reordered = pcie_internal::detail::read_mla_only_facts(contract);
    require(reordered.outputs[0].name == "head_1" &&
                reordered.outputs[0].payload_offset == 96U * elem &&
                reordered.outputs[1].name == "head_0" &&
                reordered.outputs[1].payload_offset == 2U * elem &&
                reordered.outputs[1].carrier_span_bytes == 94U * elem,
            "public output reordering must retain carrier-relative slice offsets");
  }
}

void test_mla_only_supports_multiple_inputs() {
  const auto facts = pcie_internal::detail::read_mla_only_facts(mla_only_contract(2, true));

  require(facts.inputs.size() == 2U, "expected two mla_only inputs");
  require(facts.inputs[0].name == "input_1" && facts.inputs[1].name == "input_0",
          "inputs must be published in pack order, which is the staged payload layout");
  require(facts.inputs[0].shape == std::vector<std::int64_t>({1, 4, 4}) &&
              facts.inputs[1].shape == std::vector<std::int64_t>({2, 3, 4}),
          "each input must carry the geometry of its own quantize stage");
  require(facts.inputs[0].size_bytes == 16U && facts.inputs[1].size_bytes == 24U,
          "each input must carry the byte size of its own quantize stage");
  require(facts.packed_input_bytes == 40U, "packed input bytes must sum every input");
  require(facts.inputs[0].quant.has_value() && facts.inputs[0].quant->scale == 0.125f &&
              facts.inputs[0].quant->zero_point == 5,
          "input_1 must publish its own quantize parameters");
  require(facts.inputs[1].quant.has_value() && facts.inputs[1].quant->scale == 0.25f &&
              facts.inputs[1].quant->zero_point == -128,
          "input_0 must publish its own quantize parameters");

  // The manifest sizes a BF16 pack carrier at twice its payload while the MLA ingests the inputs
  // back to back, so the carrier is described by the bytes the host sends.
  auto oversized = mla_only_contract(2, true, "BF16");
  auto& carrier = oversized.plugins[oversized.plugins.size() - 6U].input_tensors.front();
  require(carrier.name == "MLA_0_ifm_pack_transform", "fixture layout changed");
  carrier.size_bytes *= 2U;
  const auto bf16 = pcie_internal::detail::read_mla_only_facts(oversized);
  require(bf16.packed_input->size_bytes == 80U &&
              bf16.packed_input->shape == std::vector<std::int64_t>({1, 40}),
          "an oversized carrier must be described by the packed payload");
  carrier.size_bytes = 8U;
  require_rejected([&] { (void)pcie_internal::detail::read_mla_only_facts(oversized); },
                   "do not fit", "a carrier smaller than the inputs must be rejected");
}

// One input can reach the MLA through a pack stage too. The MLA then ingests the packed segment,
// not the quantized tensor the host submits, so the facts have to carry the carrier descriptor.
void test_mla_only_packs_a_single_input() {
  const auto facts = pcie_internal::detail::read_mla_only_facts(mla_only_contract(1, true));
  require(facts.inputs.size() == 1U, "the packed single-input model exposes one input");
  require(facts.packed_input.has_value() && facts.packed_input->name == "MLA_0_ifm_pack_transform",
          "one input reaching the MLA through a pack still needs the packed carrier");
  require(facts.packed_input->size_bytes == facts.packed_input_bytes, "packed input size mismatch");
}

void test_mla_only_rejects_hybrid_quantization() {
  auto not_quantized = mla_only_contract(2, true);
  not_quantized.plugins[1].kernel = "pass_through";
  require_rejected([&] { (void)pcie_internal::detail::read_mla_only_facts(not_quantized); },
                   "not a quantize or cast stage",
                   "a packed input not produced by a quantize stage must be rejected");

  auto stranded = mla_only_contract(2, true);
  stranded.ingress_tensors.push_back(tensor("input_2", "FP32", {1, 2}, 8));
  require_rejected([&] { (void)pcie_internal::detail::read_mla_only_facts(stranded); },
                   "hybrid host/card quantization",
                   "a model input without its own quantize stage must be rejected");
}

void test_mla_only_publishes_heads_in_model_output_order() {
  auto contract = mla_only_contract();
  auto& terminal = contract.plugins.back();
  std::swap(terminal.input_tensors[0], terminal.input_tensors[1]);
  const auto facts = pcie_internal::detail::read_mla_only_facts(contract);
  require(facts.outputs[0].name == "head_1" && facts.outputs[1].name == "head_0",
          "heads must be published in the model output order");
  require(facts.outputs[0].payload_offset == 96U && facts.outputs[0].dense_offset == 12U,
          "reordering must keep each head's carrier and dense offsets");
}

void test_mla_only_skips_compaction_for_dense_heads() {
  auto contract = mla_only_contract();
  auto& unpack_0 = contract.plugins[2].output_tensors[0];
  unpack_0.mpk_shape = {1, 2, 3, 2};
  unpack_0.logical_shape = {2, 3, 2};
  unpack_0.size_bytes = 12;
  contract.plugins[3].input_tensors[0] = unpack_0;
  contract.plugins[1].output_tensors[0].size_bytes = 76;
  contract.plugins[2].input_tensors[0].size_bytes = 76;
  const auto facts = pcie_internal::detail::read_mla_only_facts(contract);
  require(facts.dense_output_bytes == 0U, "dense heads must not request a compaction block");
  require(facts.outputs[1].payload_offset == 12U && facts.packed_output_bytes == 76U,
          "dense heads must keep their carrier offsets");
}

// A BF16 archive casts at both boundaries and publishes no quantization parameters; an INT8
// archive must publish them.
void test_mla_only_supports_bf16_cast_boundaries() {
  const auto facts =
      pcie_internal::detail::read_mla_only_facts(mla_only_contract(1, false, "BF16"));
  require(facts.inputs.front().dtype == "BF16" && facts.inputs.front().size_bytes == 48U &&
              !facts.inputs.front().quant.has_value(),
          "BF16 input must be published without quantization parameters");
  require(facts.outputs[0].dtype == "BF16" && facts.outputs[0].size_bytes == 24U &&
              !facts.outputs[0].quant.has_value() &&
              facts.outputs[0].transport_strides_bytes == std::vector<std::int64_t>({96, 32, 2}),
          "BF16 head must publish two-byte geometry without quantization parameters");
  require(facts.dense_output_bytes == 152U, "BF16 dense block must count two bytes per element");

  auto per_channel = mla_only_contract();
  per_channel.plugins[0].quant->scales = {4.0, 2.0};
  require_rejected([&] { (void)pcie_internal::detail::read_mla_only_facts(per_channel); },
                   "one scale and zero point",
                   "per-channel activation quantization must be rejected");

  auto unquantized = mla_only_contract();
  unquantized.plugins[0].quant.reset();
  require_rejected([&] { (void)pcie_internal::detail::read_mla_only_facts(unquantized); },
                   "quantization parameters",
                   "an INT8 input without quantization parameters must be rejected");
}

void test_mla_only_rejects_unusable_output_geometry() {
  auto lane_split = mla_only_contract();
  lane_split.plugins[1].has_align_c16 = true;
  lane_split.plugins[1].align_c16 = true;
  require_rejected([&] { (void)pcie_internal::detail::read_mla_only_facts(lane_split); },
                   "lane-split", "a lane-split MLA boundary must be rejected");

  auto orphan = mla_only_contract();
  std::erase_if(orphan.edges, [](const mpk::MpkContractEdge& edge) {
    return edge.tensor_name == "MLA_0_ofm_unpack_transform_1";
  });
  require_rejected([&] { (void)pcie_internal::detail::read_mla_only_facts(orphan); },
                   "no dequantize or cast consumer",
                   "a head without a dequantize stage must be rejected");
}

// One cast feeds an MLA whose two outputs are published directly. The MPK
// lists them as 16 then 32 bytes; ofm_extents gives the executable port order.
sc::MpkDecodeResult decode_terminal_mla(const std::string& manifest,
                                        const std::vector<std::uint64_t>& ofm_extents) {
  mpk::MlaElfIoTopology topology;
  topology.valid = true;
  topology.ifm_symbol_names = {"data.ifm.persistent.MLA_0/input0.b0"};
  topology.ifm_extent_bytes = {8U};
  for (std::size_t i = 0; i < ofm_extents.size(); ++i) {
    topology.ofm_symbol_names.push_back("data.ofm.persistent.MLA_0/output" + std::to_string(i) +
                                        ".b0");
  }
  topology.ofm_extent_bytes = ofm_extents;
  return sc::MpkDecoder{}.decode_json(manifest, topology, "synthetic_mpk.json");
}

void test_terminal_mla_outputs_follow_executable_port_order() {
  const std::string manifest = R"json({
    "name":"terminal-mla","model_sdk_version":"3.0.0",
    "input_nodes":[{"name":"input","size":16}],
    "plugins":[
      {"name":"cast0","sequence":1,"processor":"EV74","type":"sgpProcess",
       "config_params":{"desired_batch_size":1,"actual_batch_size":1,
         "kernel":"cast_transform","params":{"out_dtype":"bfloat16",
           "input_shapes":[[1,4]],"output_shapes":[[1,4]]}},
       "input_nodes":[{"name":"input","size":16}],
       "output_nodes":[{"name":"cast0","size":8}]},
      {"name":"MLA_0","sequence":2,"processor":"MLA","type":"sgpProcess",
       "config_params":{"desired_batch_size":1,"actual_batch_size":1,
         "number_of_quads_to_user":4},
       "input_nodes":[{"name":"cast0","size":8}],
       "output_nodes":[{"name":"head_a","size":16},{"name":"head_b","size":32}],
       "resources":{"executable":"synthetic_mla.elf"}},
      {"name":"publish","sequence":3,"processor":"EV74","type":"sgpProcess",
       "config_params":{"desired_batch_size":1,"actual_batch_size":1,
         "kernel":"pass_through","params":{}},
       "input_nodes":[{"name":"head_a","size":16},{"name":"head_b","size":32}],
       "output_nodes":[{"name":"pass_through_out_0","size":16},
                       {"name":"pass_through_out_1","size":32}]}
    ]
  })json";
  std::string error;
  const auto contract =
      mpk::load_mpk_contract_from_json(manifest, "synthetic/etc/synthetic_mpk.json", &error);
  require(contract.has_value(), "terminal MLA contract must load: " + error);

  const auto natural = decode_terminal_mla(manifest, {16U, 32U});
  require(static_cast<bool>(natural), "terminal MLA in MPK port order must decode");
  auto facts = pcie_internal::detail::read_model_facts(*contract);
  pcie_internal::detail::apply_execution_plan(*natural.plan, &facts);
  require(facts.outputs.size() == 2U && facts.outputs[0].physical_index == 0 &&
              facts.outputs[0].payload_offset == 0U && facts.outputs[1].payload_offset == 16U,
          "outputs already in executable port order keep their packed layout");

  const auto reordered = decode_terminal_mla(manifest, {32U, 16U});
  require(static_cast<bool>(reordered), "terminal MLA with reordered ports must decode");
  facts = pcie_internal::detail::read_model_facts(*contract);
  require(facts.outputs[0].physical_index == 0 && facts.outputs[1].physical_index == 1,
          "the MPK contract alone numbers outputs in list order");
  pcie_internal::detail::apply_execution_plan(*reordered.plan, &facts);
  require(facts.outputs[0].name == "head_a" && facts.outputs[0].physical_index == 1 &&
              facts.outputs[0].payload_offset == 32U,
          "head_a must take its executable port and follow head_b");
  require(facts.outputs[1].name == "head_b" && facts.outputs[1].physical_index == 0 &&
              facts.outputs[1].payload_offset == 0U,
          "head_b must take executable port 0");
  require(facts.packed_output_bytes == 48U, "port order must not change the packed extent");

  facts = pcie_internal::detail::read_model_facts(*contract);
  facts.outputs[1].size_bytes = 24U;
  require_rejected([&] { pcie_internal::detail::apply_execution_plan(*reordered.plan, &facts); },
                   "differs in size from the strict execution plan",
                   "a contract output that disagrees with the plan must be rejected");

  facts = pcie_internal::detail::read_model_facts(*contract);
  std::swap(facts.outputs[0], facts.outputs[1]);
  require_rejected([&] { pcie_internal::detail::apply_execution_plan(*reordered.plan, &facts); },
                   "but the strict execution plan has 'head_a'",
                   "public outputs out of plan order must be rejected");

  facts = pcie_internal::detail::read_model_facts(*contract);
  facts.inputs[0].name = "renamed";
  require_rejected([&] { pcie_internal::detail::apply_execution_plan(*reordered.plan, &facts); },
                   "PCIe input 0 is 'renamed'", "a public input the plan lacks must be rejected");

  facts = pcie_internal::detail::read_model_facts(*contract);
  facts.outputs[0].byte_offset = 4;
  pcie_internal::detail::apply_execution_plan(*reordered.plan, &facts);
  require(facts.outputs[0].physical_index == 0 && facts.outputs[1].physical_index == 1,
          "outputs inside a shared carrier keep the contract layout");
}

} // namespace

int main() {
  try {
    test_ingress_uses_root_consumer();
    test_unsupported_input_dtypes_fail_early();
    test_mla_only_rejects_unsupported_stages();
    test_mla_only_rejects_non_dense_inputs();
    test_mla_only_facts_describe_ingress_and_heads();
    test_mla_only_supports_multiple_output_carriers();
    test_mla_only_supports_multiple_inputs();
    test_mla_only_packs_a_single_input();
    test_mla_only_rejects_hybrid_quantization();
    test_mla_only_publishes_heads_in_model_output_order();
    test_mla_only_skips_compaction_for_dense_heads();
    test_mla_only_supports_bf16_cast_boundaries();
    test_mla_only_rejects_unusable_output_geometry();
    test_terminal_mla_outputs_follow_executable_port_order();
    std::cout << "[PASS] model facts\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "[FAIL] " << error.what() << '\n';
    return 1;
  }
}
