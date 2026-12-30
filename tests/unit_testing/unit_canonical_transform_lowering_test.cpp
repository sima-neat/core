#include "pipeline/internal/sima/CanonicalKernelLowering.h"
#include <array>
#include <cmath>
#include <iostream>

#include <stdexcept>
#include <simaai/scheduler/testing/reference.h>
#include <simaai/scheduler/testing/probe.h>
namespace test = simaai::scheduler::testing;
namespace rt = simaai::scheduler::client;
namespace k = simaai::scheduler::client;
namespace core = simaai::neat::pipeline_internal::sima;
namespace lower = core::kernel_lowering;
namespace {
void check(bool condition, const char* message) {
  if (!condition)
    throw std::runtime_error(message);
}
template <class T> T take(rt::Result<T> r) {
  if (auto* e = std::get_if<rt::Error>(&r))
    throw std::runtime_error(e->field + ": " + e->message);
  return std::get<T>(std::move(r));
}
sima_ev_tensor_desc descriptor(std::uint32_t dtype, bool tiled) {
  sima_ev_tensor_desc d{};
  d.dtype = dtype;
  d.shape.rank = 3;
  d.shape.sizes[0] = 2;
  d.shape.sizes[1] = 3;
  d.shape.sizes[2] = 4;
  d.shape.axis_semantics[0] = SIMA_EV_AXIS_H;
  d.shape.axis_semantics[1] = SIMA_EV_AXIS_W;
  d.shape.axis_semantics[2] = SIMA_EV_AXIS_C;
  d.layout_kind = tiled ? SIMA_EV_LAYOUT_TILED : SIMA_EV_LAYOUT_STRIDED;
  if (tiled) {
    d.layout.tiled.flags = SIMA_EV_TILED_FLAG_COMPACT_CHANNELS;
    d.layout.tiled.tile_align_bytes = 16;
    d.layout.tiled.tile_sizes[0] = 2;
    d.layout.tiled.tile_sizes[1] = 3;
    d.layout.tiled.tile_sizes[2] = 4;
  } else {
    const int bytes = dtype == SIMA_EV_DTYPE_INT8 ? 1 : dtype == SIMA_EV_DTYPE_FP32 ? 4 : 2;
    d.layout.strided.strides_bytes[0] = 12 * bytes;
    d.layout.strided.strides_bytes[1] = 4 * bytes;
    d.layout.strided.strides_bytes[2] = bytes;
  }
  return d;
}
template <class Edit> void change_geometry(core::AuthoredTensorDescriptor& tensor, Edit edit) {
  auto descriptor = tensor.descriptor();
  edit(descriptor);
  tensor = tensor.with_geometry(descriptor);
}
struct Recipe {
  const char* legacy;
  const char* canonical;
  int id;
  std::uint32_t in, out;
  bool tiled_in, tiled_out;
  const char* input_meaning;
  const char* output_meaning;
};
constexpr std::array recipes{Recipe{"cast", "cast", 221, SIMA_EV_DTYPE_FP32, SIMA_EV_DTYPE_BF16,
                                    false, false, "FP32", "BF16"},
                             Recipe{"quantize", "quant", 222, SIMA_EV_DTYPE_FP32,
                                    SIMA_EV_DTYPE_INT8, false, false, "FP32", "INT8"},
                             Recipe{"dequantize", "dequant", 223, SIMA_EV_DTYPE_INT8,
                                    SIMA_EV_DTYPE_FP32, false, false, "INT8", "FP32"},
                             Recipe{"casttess", "casttess", 224, SIMA_EV_DTYPE_FP32,
                                    SIMA_EV_DTYPE_BF16, false, true, "FP32", "BF16"},
                             Recipe{"detesscast", "detesscast", 225, SIMA_EV_DTYPE_BF16,
                                    SIMA_EV_DTYPE_FP32, true, false, "BF16", "FP32"},
                             Recipe{"quantizetessellate", "quanttess", 226, SIMA_EV_DTYPE_FP32,
                                    SIMA_EV_DTYPE_INT8, false, true, "FP32", "INT8"},
                             Recipe{"detessdequant", "detessdequant", 227, SIMA_EV_DTYPE_INT8,
                                    SIMA_EV_DTYPE_FP32, true, false, "INT8", "FP32"},
                             Recipe{"tessellate", "tess", 2, SIMA_EV_DTYPE_BF16, SIMA_EV_DTYPE_BF16,
                                    false, true, "BF16", "BF16"},
                             Recipe{"detessellate", "detess", 3, SIMA_EV_DTYPE_BF16,
                                    SIMA_EV_DTYPE_BF16, true, false, "BF16", "BF16"}};
core::StageStaticSpec config(const Recipe& r) {
  core::StageStaticSpec c;
  c.processcvu.graph_name = r.legacy;
  c.processcvu.graph_id = r.id;
  c.processcvu.resolved_exec_backend = "EV74";
  c.processcvu.batch_size = 1;
  c.processcvu.num_in_tensor = 1;
  c.processcvu.round_off = 3;
  c.processcvu.has_q_scale = c.processcvu.has_q_zp = true;
  c.processcvu.q_scale = .25F;
  c.processcvu.q_zp = -3;
  c.processcvu.input_tensors = {{descriptor(r.in, r.tiled_in), r.input_meaning}};
  c.processcvu.output_tensors = {{descriptor(r.out, r.tiled_out), r.output_meaning}};
  c.processcvu.input_dtype = r.input_meaning;
  c.processcvu.output_dtype = r.output_meaning;
  if (r.id == 225)
    c.logical_inputs = {{.dtype = r.input_meaning,
                         .materialization_kind = core::TensorMaterializationKind::Direct}};
  return c;
}
k::TensorSpec spec(std::uint32_t type, bool tiled) {
  const auto dtype = type == SIMA_EV_DTYPE_FP32   ? k::DType::Float32
                     : type == SIMA_EV_DTYPE_BF16 ? k::DType::BFloat16
                                                  : k::DType::Int8;
  k::TensorSpec s{{2, 3, 4}, dtype};
  if (tiled)
    s.layout = k::MlaTiled{{-1, 0, 1, 2}, {1, 2, 3, 4}, k::MlaTiled::Channels::Compact};
  return s;
}
k::Result<k::KernelExecutable> reference(const Recipe& recipe, std::span<const k::TensorSpec> in,
                                         std::span<const k::TensorSpec> out,
                                         test::Rounding rounding = test::Rounding::TowardNegative) {
  return test::reference_transform(recipe.canonical, in, out, rounding);
}
struct Sessions {
  std::vector<std::unique_ptr<test::OperationProbe>> values;
  std::size_t size() const {
    return values.size();
  }
  const rt::PreparedSelection* operation(std::size_t i) const {
    return &values.at(i)->operation();
  }
};
struct Prepared {
  Sessions kernels;
  std::vector<rt::TensorStageMember> members;
};
rt::Result<Prepared> prepare(const core::StageStaticSpec& stage, test::Options options) {
  auto checked = lower::check_transform_stage(stage);
  if (const auto* error = std::get_if<rt::Error>(&checked))
    return *error;
  auto recipe = std::get<std::shared_ptr<core::KernelStageRecipe>>(std::move(checked));
  Prepared result;
  for (const auto& member : recipe->members) {
    if (std::any_of(result.kernels.values.begin(), result.kernels.values.end(), [&](const auto& p) {
          return p->operation().executable() == member.executable;
        }))
      continue;
    auto probe = std::make_unique<test::OperationProbe>();
    if (auto error = probe->prepare(member.executable, options))
      return *error;
    result.kernels.values.push_back(std::move(probe));
  }
  result.members = std::move(recipe->members);
  return result;
}
// A short CBlock16 frame carries only its trailing W,C or C axes. Unspecified
// output strides are dense FP32.
core::StageStaticSpec short_cblock(const Recipe& recipe, const std::vector<std::int64_t>& shape,
                                   const std::vector<std::int64_t>& tile, std::uint64_t input_bytes,
                                   std::uint64_t output_bytes,
                                   std::vector<std::int64_t> output_strides = {}) {
  if (output_strides.empty()) {
    output_strides = {4};
    if (shape.size() == 2U)
      output_strides.insert(output_strides.begin(), shape[1] * 4);
  }
  constexpr std::array axes{SIMA_EV_AXIS_W, SIMA_EV_AXIS_C};
  const auto set_frame = [&](auto& desc, std::uint64_t bytes) {
    desc.shape.rank = static_cast<std::uint32_t>(shape.size());
    desc.storage.nbytes = bytes;
    for (std::size_t axis = 0; axis < shape.size(); ++axis) {
      desc.shape.sizes[axis] = shape[axis];
      desc.shape.axis_semantics[axis] = axes[axes.size() - shape.size() + axis];
    }
  };
  auto c = config(recipe);
  change_geometry(c.processcvu.input_tensors[0], [&](auto& desc) {
    set_frame(desc, input_bytes);
    desc.layout.tiled.flags = SIMA_EV_TILED_FLAG_CBLOCK16;
    for (std::size_t axis = 0; axis < tile.size(); ++axis)
      desc.layout.tiled.tile_sizes[axis] = tile[axis];
  });
  change_geometry(c.processcvu.output_tensors[0], [&](auto& desc) {
    set_frame(desc, output_bytes);
    for (std::size_t axis = 0; axis < output_strides.size(); ++axis)
      desc.layout.strided.strides_bytes[axis] = output_strides[axis];
  });
  return c;
}

void short_cblock_contract() {
  const auto& cast = recipes[4];
  const auto& dequant = recipes[6];
  const auto padded = [](std::array<std::int8_t, 4> axes, std::array<std::int64_t, 4> tile) {
    return k::MlaTiled{axes, tile, k::MlaTiled::Channels::PadTo16};
  };
  const auto expect = [](core::StageStaticSpec c, const std::vector<std::int64_t>& shape,
                         const k::Layout& input_layout, const k::Layout& output_layout) {
    for (const char* backend : {"EV74", "A65"}) {
      c.processcvu.resolved_exec_backend = backend;
      const auto checked = take(lower::check_transform_stage(c));
      check(checked->members.size() == 1U, "short frame must create one member");
      const auto contract = take(k::inspect_kernel(checked->members.front().executable));
      const auto& input = contract.inputs().front();
      const auto& output = contract.outputs().front();
      check(input.shape == shape && output.shape == shape,
            "both ports must use the same execution shape");
      check(input.layout == input_layout, "short frame selected the wrong input reader");
      check(output.layout == output_layout, "short frame changed the output addressing");
      check(contract.input_requirements().front().storage_bytes ==
                    c.processcvu.input_tensors[0].descriptor().storage.nbytes &&
                contract.output_requirements().front().storage_bytes ==
                    c.processcvu.output_tensors[0].descriptor().storage.nbytes,
            "short frame changed its packed or dense byte span");
    }
  };
  const k::Contiguous dense;
  expect(short_cblock(dequant, {5, 33}, {3, 17}, 240, 660), {1, 5, 33}, k::MlaCBlocked{{1, 3, 17}},
         dense);
  expect(short_cblock(dequant, {5, 33}, {3, 17}, 240, 708, {144, 4}), {1, 5, 33},
         k::MlaCBlocked{{1, 3, 17}}, k::Strided{{0, 144, 4}});
  expect(short_cblock(cast, {213}, {64}, 448, 852), {1, 1, 213}, k::MlaCBlocked{{1, 1, 64}}, dense);
  // One channel block or one pixel per tile stores INT8 in pixel-major order.
  expect(short_cblock(dequant, {213}, {64}, 224, 852), {1, 1, 213},
         padded({-1, 0, 1, 2}, {1, 1, 1, 64}), dense);
  expect(short_cblock(dequant, {5, 33}, {3, 16}, 240, 660), {1, 5, 33},
         padded({-1, 0, 1, 2}, {1, 1, 3, 16}), dense);
  expect(short_cblock(dequant, {5, 33}, {1, 33}, 240, 660), {1, 5, 33},
         padded({-1, 0, 1, 2}, {1, 1, 1, 33}), dense);
  auto blocked_bf16 = short_cblock(cast, {6, 33}, {6, 33}, 576, 792);
  expect(blocked_bf16, {1, 6, 33}, k::MlaCBlocked{{1, 6, 33}}, dense);
  blocked_bf16.processcvu.opt_flags |= 1U << 6;
  expect(blocked_bf16, {1, 6, 33}, k::MlaCBlocked{{1, 6, 33}}, dense);

  const auto with_flags = [](core::StageStaticSpec c, std::uint32_t flags) {
    change_geometry(c.processcvu.input_tensors[0],
                    [&](auto& desc) { desc.layout.tiled.flags = flags; });
    return c;
  };
  // Pixel-major frames already carry an axis map and keep their authored rank.
  expect(with_flags(short_cblock(dequant, {5, 33}, {3, 17}, 240, 660),
                    SIMA_EV_TILED_FLAG_PADDED_HWC_C16),
         {5, 33}, padded({-1, -1, 0, 1}, {1, 1, 3, 17}), dense);
  expect(with_flags(short_cblock(dequant, {5, 33}, {3, 17}, 192, 660),
                    SIMA_EV_TILED_FLAG_COMPACT_CHANNELS),
         {5, 33}, k::MlaTiled{{-1, -1, 0, 1}, {1, 1, 3, 17}, k::MlaTiled::Channels::Compact},
         dense);

  const auto reject_at = [](const core::StageStaticSpec& c, const std::string& field) {
    const auto checked = lower::check_transform_stage(c);
    const auto* error = std::get_if<rt::Error>(&checked);
    if (!error || error->field != field)
      throw std::runtime_error("expected rejection at " + field + ", got " +
                               (error ? error->field + ": " + error->message : "admission"));
  };
  const auto valid = short_cblock(dequant, {5, 33}, {3, 17}, 240, 660);
  struct AxisCase {
    std::uint8_t first, second;
    const char* field;
  };
  for (const auto& axes : {AxisCase{SIMA_EV_AXIS_H, SIMA_EV_AXIS_C, "inputs[0].layout.axes"},
                           AxisCase{SIMA_EV_AXIS_C, SIMA_EV_AXIS_W, "inputs[0].layout.axes"},
                           AxisCase{SIMA_EV_AXIS_N, SIMA_EV_AXIS_C, "inputs[0].layout.tile"},
                           AxisCase{SIMA_EV_AXIS_UNKNOWN, SIMA_EV_AXIS_C, "inputs[0].layout.tile"},
                           AxisCase{SIMA_EV_AXIS_W, SIMA_EV_AXIS_UNKNOWN, "inputs[0].layout.tile"},
                           AxisCase{SIMA_EV_AXIS_C, SIMA_EV_AXIS_C, "inputs[0].shape.axis"}}) {
    auto c = valid;
    for (auto* port : {&c.processcvu.input_tensors[0], &c.processcvu.output_tensors[0]})
      change_geometry(*port, [&](auto& desc) {
        desc.shape.axis_semantics[0] = axes.first;
        desc.shape.axis_semantics[1] = axes.second;
      });
    reject_at(c, axes.field);
  }

  const auto edited = [&](bool input, auto edit) {
    auto c = valid;
    change_geometry(input ? c.processcvu.input_tensors[0] : c.processcvu.output_tensors[0], edit);
    return c;
  };
  reject_at(edited(false, [](auto& desc) { desc.shape.rank = 1; }), "shape");
  reject_at(edited(false, [](auto& desc) { desc.shape.sizes[0] = 6; }), "shape");
  reject_at(edited(false, [](auto& desc) { desc.shape.axis_semantics[0] = SIMA_EV_AXIS_H; }),
            "shape");
  reject_at(edited(true, [](auto& desc) { desc.layout.tiled.tile_align_bytes = 0; }),
            "inputs[0].tile_align_bytes");
  // Kernels rejects a zero tile extent, so its error carries no port prefix.
  reject_at(edited(true, [](auto& desc) { desc.layout.tiled.tile_sizes[0] = 0; }),
            "layout.tile_shape");
  reject_at(with_flags(valid, SIMA_EV_TILED_FLAG_NONE), "inputs[0].layout.flags");
  reject_at(with_flags(valid, SIMA_EV_TILED_FLAG_CBLOCK16 | SIMA_EV_TILED_FLAG_PADDED_HWC_C16),
            "inputs[0].layout.flags");
  // The older bit 6 marker names the block encoding, not the missing axes.
  for (const auto flags : {SIMA_EV_TILED_FLAG_NONE, SIMA_EV_TILED_FLAG_PADDED_HWC_C16})
    reject_at(with_flags(blocked_bf16, flags), "inputs[0].layout.axes");
  reject_at(edited(true, [](auto& desc) { ++desc.storage.nbytes; }), "storage");
  reject_at(edited(false, [](auto& desc) { ++desc.storage.nbytes; }), "storage");
  auto unspecified = edited(true, [](auto& desc) { desc.storage.nbytes = 0; });
  take(lower::check_transform_stage(unspecified));

  auto batched = valid;
  batched.processcvu.batch_size = 2;
  const auto members = take(lower::check_transform_stage(batched))->members;
  check(members.size() == 2U && members[0].executable == members[1].executable &&
            members[1].inputs[0].byte_offset == 240U && members[1].outputs[0].byte_offset == 660U,
        "short frame batch must reuse one executable at exact span offsets");

  // Standalone descriptors have no paired port to share the added axes with.
  for (const auto& c : {valid, short_cblock(cast, {213}, {64}, 448, 852)}) {
    const auto& authored = c.processcvu.input_tensors[0];
    const auto& meaning = c.processcvu.input_dtype;
    for (const auto& standalone :
         {lower::tensor_spec_from_model_descriptor(authored),
          lower::tensor_spec_from_model_descriptor(authored.descriptor(), meaning)}) {
      const auto* error = std::get_if<rt::Error>(&standalone);
      check(error && error->field == "layout.axes",
            "standalone short blocked descriptor must stay rejected");
    }
  }

  auto detess = short_cblock(recipes[8], {6, 33}, {6, 33}, 576, 396, {66, 2});
  reject_at(detess, "inputs[0].layout.axes");
  for (const auto index : {3U, 5U, 7U}) {
    auto c = config(recipes[index]);
    const auto tiled = valid.processcvu.input_tensors[0].descriptor();
    for (auto* port : {&c.processcvu.input_tensors[0], &c.processcvu.output_tensors[0]})
      change_geometry(*port, [&](auto& desc) {
        desc.shape = tiled.shape;
        if (desc.layout_kind == SIMA_EV_LAYOUT_TILED)
          desc.layout.tiled = tiled.layout.tiled;
      });
    reject_at(c, "outputs[0].layout.axes");
  }
  auto tiled_output = valid;
  change_geometry(tiled_output.processcvu.output_tensors[0], [&](auto& desc) {
    desc.layout_kind = SIMA_EV_LAYOUT_TILED;
    desc.layout.tiled = valid.processcvu.input_tensors[0].descriptor().layout.tiled;
  });
  reject_at(tiled_output, "inputs[0].layout.axes");
}
void contract() {
  auto transport = std::make_shared<test::Capture>();
  test::Options options{transport, std::make_shared<test::Domain>(transport)};
  for (const auto& r : recipes) {
    auto c = config(r);
    auto translated = take(prepare(c, options));
    check(translated.kernels.size() == 1 && translated.members.size() == 1,
          "transform arity changed");
    const std::array in{spec(r.in, r.tiled_in)}, out{spec(r.out, r.tiled_out)};
    auto reference = ::reference(r, in, out);
    check(std::holds_alternative<k::KernelExecutable>(reference), "reference contract failed");
    const auto expected = test::packet_snapshot(std::get<k::KernelExecutable>(reference));
    const auto actual = test::packet_snapshot(translated.kernels.operation(0)->executable());
    check(actual.entry == expected.entry && actual.payload == expected.payload,
          "legacy lowering changed scale/rounding/dtype/layout packet");
  }
  // Core's scalar rounding must match the typed API for Quant and QuantTess.
  using Round = test::Rounding;
  constexpr std::array modes{Round::TowardZero, Round::NearestEven, Round::TowardPositive,
                             Round::TowardNegative};
  for (const auto index : {1U, 5U})
    for (std::size_t mode = 0; mode < modes.size(); ++mode) {
      const auto& recipe = recipes[index];
      auto c = config(recipe);
      c.processcvu.round_off = static_cast<int>(mode);
      const auto actual = take(lower::check_transform_stage(c));
      const std::array in{spec(recipe.in, recipe.tiled_in)},
          out{spec(recipe.out, recipe.tiled_out)};
      const auto expected =
          test::packet_snapshot(take(::reference(recipe, in, out, modes[mode]))).payload;
      check(test::packet_snapshot(actual->members.front().executable).payload == expected,
            "Core scalar rounding changed the lowered packet");

      // Keep these distinct provider assertions until Scheduler owns their coverage.
      constexpr std::array<const char*, 4> names{"toward_zero", "nearest_even", "toward_positive",
                                                 "toward_negative"};
      const std::array<rt::Parameter, 3> parameters{
          {{"multiplier", .25F}, {"zero_point", -3}, {"rounding", names[mode]}}};
      const auto named =
          take(rt::check_kernel({recipe.canonical, rt::Target::EV74, in, out, parameters}));
      check(test::packet_snapshot(named).payload == expected,
            "Scheduler named rounding differs from the typed reference");
    }
  auto reject = [&](const core::StageStaticSpec& c) {
    const auto before = transport->admissions;
    auto result = prepare(c, options);
    check(std::holds_alternative<rt::Error>(result) && before == transport->admissions,
          "invalid legacy metadata reached transport or was accepted");
  };
  auto canonical_quanttess = config(recipes[5]);
  const auto historical_quanttess = take(prepare(canonical_quanttess, options));
  canonical_quanttess.processcvu.graph_name = "quanttess";
  const auto current_quanttess = take(prepare(canonical_quanttess, options));
  check(test::packet_snapshot(current_quanttess.kernels.operation(0)->executable()).payload ==
            test::packet_snapshot(historical_quanttess.kernels.operation(0)->executable()).payload,
        "Core canonical QuantTess name changed the native packet");
  auto c = config(recipes[0]);
  c.processcvu.batch_size = 2;
  change_geometry(c.processcvu.input_tensors[0], [](auto& desc) { desc.storage.nbytes = 96; });
  change_geometry(c.processcvu.output_tensors[0], [](auto& desc) { desc.storage.nbytes = 48; });
  auto batched = take(prepare(c, options));
  check(batched.members.size() == 2 && batched.members[1].inputs[0].byte_offset == 96 &&
            batched.members[1].outputs[0].byte_offset == 48,
        "batch offsets changed");
  change_geometry(c.processcvu.input_tensors[0], [](auto& desc) { desc.storage.nbytes = 192; });
  reject(c); // Pre-batched span was never per-member metadata.
  c = config(recipes[0]);
  change_geometry(c.processcvu.output_tensors[0],
                  [](auto& desc) { desc.shape.axis_semantics[0] = SIMA_EV_AXIS_W; });
  reject(c);
  c = config(recipes[6]);
  change_geometry(c.processcvu.input_tensors[0],
                  [](auto& desc) { desc.layout.tiled.flags = SIMA_EV_TILED_FLAG_NONE; });
  reject(c);
  // CBlock16 is not generally pixel-major. Only the proven INT8 degenerate
  // cases may reuse the existing native packet without a conversion or copy.
  for (const auto dimensions : {std::array{1, 1, 1000}, std::array{2, 3, 4}}) {
    c = config(recipes[6]);
    auto input = c.processcvu.input_tensors[0].descriptor();
    auto output = c.processcvu.output_tensors[0].descriptor();
    input.layout.tiled.flags = SIMA_EV_TILED_FLAG_CBLOCK16;
    for (unsigned axis = 0; axis < 3; ++axis) {
      input.shape.sizes[axis] = output.shape.sizes[axis] = dimensions[axis];
      input.layout.tiled.tile_sizes[axis] = dimensions[axis];
    }
    output.layout.strided.strides_bytes[2] = 4;
    output.layout.strided.strides_bytes[1] = 4 * dimensions[2];
    output.layout.strided.strides_bytes[0] = 4 * dimensions[1] * dimensions[2];
    c.processcvu.input_tensors[0] = c.processcvu.input_tensors[0].with_geometry(input);
    c.processcvu.output_tensors[0] = c.processcvu.output_tensors[0].with_geometry(output);
    auto equivalent = take(prepare(c, options));
    input.layout.tiled.flags = SIMA_EV_TILED_FLAG_PADDED_HWC_C16;
    c.processcvu.input_tensors[0] = c.processcvu.input_tensors[0].with_geometry(input);
    c.processcvu.output_tensors[0] = c.processcvu.output_tensors[0].with_geometry(output);
    auto canonical = take(prepare(c, options));
    check(test::packet_snapshot(equivalent.kernels.operation(0)->executable()).payload ==
              test::packet_snapshot(canonical.kernels.operation(0)->executable()).payload,
          "equivalent INT8 CBlock16 translation changed native packet");
    const auto pixels = dimensions[0] * dimensions[1];
    const auto stored_channels = (dimensions[2] + 15) / 16 * 16;
    for (int pixel = 0; pixel < pixels; ++pixel)
      for (int channel = 0; channel < dimensions[2]; ++channel)
        check((channel / 16 * pixels + pixel) * 16 + channel % 16 ==
                  pixel * stored_channels + channel,
              "admitted CBlock16 storage differs from pixel-major storage");
  }
  // Exact compiler contract: 2x3x33 logical INT8, 48 stored lanes per pixel.
  // Unlike the proven degeneracies above, this requires the native block reader.
  for (const auto recipe : {recipes[6], recipes[4]}) {
    c = config(recipe);
    auto input = c.processcvu.input_tensors[0].descriptor();
    auto output = c.processcvu.output_tensors[0].descriptor();
    input.layout.tiled.flags = SIMA_EV_TILED_FLAG_CBLOCK16;
    input.shape.sizes[2] = output.shape.sizes[2] = 33;
    input.layout.tiled.tile_sizes[2] = 33;
    input.storage.nbytes = 2 * 3 * 48 * (recipe.in == SIMA_EV_DTYPE_INT8 ? 1 : 2);
    output.layout.strided.strides_bytes[1] = 33 * 4;
    output.layout.strided.strides_bytes[0] = 3 * 33 * 4;
    output.storage.nbytes = 2 * 3 * 33 * 4;
    // Preserve the compiler's explicit unit N axis, not an inferred reshape.
    for (unsigned axis = 3; axis > 0; --axis) {
      input.shape.sizes[axis] = input.shape.sizes[axis - 1];
      output.shape.sizes[axis] = output.shape.sizes[axis - 1];
      input.shape.axis_semantics[axis] = input.shape.axis_semantics[axis - 1];
      output.shape.axis_semantics[axis] = output.shape.axis_semantics[axis - 1];
      input.layout.tiled.tile_sizes[axis] = input.layout.tiled.tile_sizes[axis - 1];
      output.layout.strided.strides_bytes[axis] = output.layout.strided.strides_bytes[axis - 1];
    }
    input.shape.rank = output.shape.rank = 4;
    input.shape.sizes[0] = output.shape.sizes[0] = 1;
    input.shape.axis_semantics[0] = output.shape.axis_semantics[0] = SIMA_EV_AXIS_N;
    input.layout.tiled.tile_sizes[0] = 1;
    output.layout.strided.strides_bytes[0] = output.storage.nbytes;
    c.processcvu.input_tensors[0] = c.processcvu.input_tensors[0].with_geometry(input);
    c.processcvu.output_tensors[0] = c.processcvu.output_tensors[0].with_geometry(output);
    const auto checked = take(lower::check_transform_stage(c));
    const auto packet = test::packet_snapshot(checked->members.at(0).executable).payload;
    check((std::to_integer<unsigned>(packet[16]) & 1U) != 0,
          "compiler blocked contract did not select the fused native reader");
    // Unpack can place another head between consecutive batch samples.
    // Every member must read that head's actual sample, with no repack.
    auto strided = c;
    auto batched_input = input;
    auto batched_output = output;
    constexpr std::size_t samples = 6;
    const auto input_bytes = input.storage.nbytes;
    const auto output_bytes = output.storage.nbytes;
    const auto input_stride = input_bytes * 2U;
    batched_input.shape.sizes[0] = batched_output.shape.sizes[0] = samples;
    batched_input.storage.nbytes = (samples - 1U) * input_stride + input_bytes;
    batched_output.storage.nbytes = samples * output_bytes;
    strided.processcvu.input_tensors[0] =
        strided.processcvu.input_tensors[0].with_geometry(batched_input);
    strided.processcvu.output_tensors[0] =
        strided.processcvu.output_tensors[0].with_geometry(batched_output);
    strided.logical_inputs.resize(1);
    strided.logical_inputs[0].materialization_kind = core::TensorMaterializationKind::OffsetView;
    strided.logical_inputs[0].stride_bytes = {static_cast<std::int64_t>(input_stride), 1};
    const auto sliced = take(lower::check_transform_stage(strided));
    check(sliced->members.size() == samples, "strided batch must bind every sample");
    for (std::size_t sample = 0; sample < samples; ++sample) {
      const auto& member = sliced->members[sample];
      check(member.executable == sliced->members[0].executable && member.inputs[0].tensor == 0U &&
                member.outputs[0].tensor == 0U &&
                member.inputs[0].byte_offset == sample * input_stride &&
                member.outputs[0].byte_offset == sample * output_bytes,
            "strided batch lost executable reuse or exact sample offsets");
    }
    change_geometry(strided.processcvu.input_tensors[0], [](auto& desc) { ++desc.storage.nbytes; });
    reject(strided);

    if (recipe.in == SIMA_EV_DTYPE_BF16) {
      // Older compiled DetessCast records author the same storage through bit6,
      // not the explicit CBlock marker. No lane-repack permission is implied.
      c.processcvu.opt_flags |= 1U << 6;
      input.layout.tiled.flags = SIMA_EV_TILED_FLAG_NONE;
      c.processcvu.input_tensors[0] = c.processcvu.input_tensors[0].with_geometry(input);
      c.processcvu.output_tensors[0] = c.processcvu.output_tensors[0].with_geometry(output);
      const auto authored = take(lower::check_transform_stage(c));
      check(test::packet_snapshot(authored->members.at(0).executable).payload == packet,
            "Core bit6 blocked BF16 contract changed the native layout");
    }
  }
  c = config(recipes[4]);
  c.logical_inputs = {
      {.materialization_kind = core::TensorMaterializationKind::Bf16LaneSplitRepack}};
  reject(c);
  c = config(recipes[4]);
  c.logical_inputs.clear();
  reject(c);
  c = config(recipes[0]);
  // Publication and carrier metadata are not numerical authority.
  c.processcvu.output_dtype = "FP16";
  c.processcvu.runtime_output_dtype_list = {"INT8", "INT8"};
  c.logical_inputs = {{.dtype = "INT8"}};
  take(lower::check_transform_stage(c));
  c.processcvu.output_dtype.clear();
  take(lower::check_transform_stage(c));
  for (const auto annotation : {"FP16", ""}) {
    bool rejected = false;
    try {
      core::AuthoredTensorDescriptor invalid(descriptor(SIMA_EV_DTYPE_BF16, false), annotation);
    } catch (const std::invalid_argument&) {
      rejected = true;
    }
    check(rejected, "ambiguous/contradictory authored scalar was accepted");
  }
  // Equal legacy wire codes retain distinct numerical meanings through copies
  // and reordering. Public slot dtypes are deliberately unrelated.
  std::vector<core::AuthoredTensorDescriptor> authored{
      {descriptor(SIMA_EV_DTYPE_BF16, false), "BF16"},
      {descriptor(SIMA_EV_DTYPE_INT16, false), "INT16"},
      {descriptor(SIMA_EV_DTYPE_FP32, false), "FP32"}};
  auto reordered = authored;
  std::swap(reordered[0], reordered[1]);
  check(take(lower::tensor_spec_from_model_descriptor(reordered[0])).dtype == rt::DType::Int16 &&
            take(lower::tensor_spec_from_model_descriptor(reordered[1])).dtype ==
                rt::DType::BFloat16 &&
            take(lower::tensor_spec_from_model_descriptor(reordered[2])).dtype ==
                rt::DType::Float32 &&
            authored[0].scalar() == rt::DType::BFloat16,
        "copy/reorder lost the scalar attached to an aliased descriptor wire");
  auto moved_geometry = reordered[1].descriptor();
  moved_geometry.storage.addr = 960;
  moved_geometry.storage.nbytes = 48;
  const auto relocated = reordered[1].with_geometry(moved_geometry);
  check(relocated.scalar() == rt::DType::BFloat16 && relocated.descriptor().storage.addr == 960,
        "storage relocation must preserve numerical meaning");
  moved_geometry.dtype = SIMA_EV_DTYPE_FP32;
  bool refused_type_rewrite = false;
  try {
    (void)relocated.with_geometry(moved_geometry);
  } catch (const std::invalid_argument&) {
    refused_type_rewrite = true;
  }
  check(refused_type_rewrite, "geometry-only rewrite changed numerical scalar");
  c = config(recipes[1]);
  c.processcvu.q_scale_list = {1.F, 2.F};
  reject(c);
  c = config(recipes[2]);
  c.processcvu.q_scale_list = {1.F};
  c.processcvu.dq_scale_list = {2.F};
  reject(c);
  c = config(recipes[2]);
  c.processcvu.q_scale_list = {.25};
  c.processcvu.dq_scale_list = {std::nextafter(.25, 1.0)};
  take(lower::check_transform_stage(c)); // Both authored scales round to the same legacy float.

  c = config(recipes[5]);
  c.processcvu.graph_id = 202;
  take(lower::check_transform_stage(c)); // Legacy numeric storage is not dispatch authority.
  c.processcvu.graph_name = "unknown_transform";
  reject(c);
  c = config(recipes[1]);
  c.processcvu.round_off = 9;
  reject(c);
  c = config(recipes[1]);
  c.processcvu.has_q_scale = false;
  reject(c);
  c = config(recipes[1]);
  c.processcvu.batch_size = 3;
  c.processcvu.num_in_tensor = 2;
  c.processcvu.input_tensors.push_back(c.processcvu.input_tensors[0]);
  c.processcvu.output_tensors.push_back(c.processcvu.output_tensors[0]);
  c.processcvu.q_scale_list = {.25F, .5F};
  c.processcvu.q_zp_list = {0, -3};
  c.processcvu.round_off = 0;
  auto group = take(prepare(c, options));
  check(group.kernels.size() == 2 && group.members.size() == 6 &&
            group.members[3].executable == group.kernels.operation(1)->executable(),
        "multi-member transform grouping changed");
}
} // namespace
int main() {
  try {
    contract();
    short_cblock_contract();
    std::cout << "Core canonical transform lowering: PASS\n";
    return 0;
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
