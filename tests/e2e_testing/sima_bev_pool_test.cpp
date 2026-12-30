// SimaBEVPool hardware suite: the public Graph/Node/Run API on the target this
// executable was built for (sima_bev_pool_ev_test or sima_bev_pool_a65_test),
// compared byte for byte with the oracle. Plans come from the reference plan
// builder or from SimaBEVPoolPlan's own output, v1 and v2.
#include "../support/bevfusion_kernel_test_utils.h"

#include <algorithm>
#include <utility>

namespace bt = bevfusion_test;
namespace neat = bt::neat;
namespace ref = bt::ref;

namespace {
using Storage = neat::SimaBEVPoolStorage;

bool wide(const ref::BEVPoolCase& c) {
  return c.bf16;
}

neat::TensorList inputs(const ref::BEVPoolCase& c, const neat::Tensor* retained_plan = nullptr) {
  const bool cl = c.options.input_storage == Storage::ChannelsLast;
  const auto depth_shape =
      cl ? std::vector<std::int64_t>{c.cameras, c.rows, c.columns, c.depth_bins}
         : std::vector<std::int64_t>{c.cameras, c.depth_bins, c.rows, c.columns};
  const auto context_shape =
      cl ? std::vector<std::int64_t>{c.cameras, c.rows, c.columns, c.channels}
         : std::vector<std::int64_t>{c.cameras, c.channels, c.rows, c.columns};
  const auto plan = retained_plan
                        ? *retained_plan
                        : bt::tensor(c.plan, {static_cast<std::int64_t>(c.plan.size())}, "plan");
  if (wide(c)) {
    const auto depth =
        cl ? ref::to_channels_last(c.depth_bf16, c.cameras, c.depth_bins, c.rows, c.columns)
           : c.depth_bf16;
    const auto context =
        cl ? ref::to_channels_last(c.context_bf16, c.cameras, c.channels, c.rows, c.columns)
           : c.context_bf16;
    return {bt::bf16(depth, depth_shape, "depth"), bt::bf16(context, context_shape, "context"),
            plan};
  }
  const auto depth =
      cl ? ref::to_channels_last(c.depth, c.cameras, c.depth_bins, c.rows, c.columns) : c.depth;
  const auto context =
      cl ? ref::to_channels_last(c.context, c.cameras, c.channels, c.rows, c.columns) : c.context;
  return {bt::tensor(depth, depth_shape, "depth"), bt::tensor(context, context_shape, "context"),
          plan};
}

void check(const neat::TensorList& output, const ref::BEVPoolCase& c, const std::string& what) {
  bt::require(output.size() == 1, what + ": one bev");
  const auto& o = c.options;
  // The bev is NHWC [1,nX,nY,nZ*C]; the references are in [1,nZ*C,nX,nY] order.
  const std::int64_t k = o.cells[2] * std::int64_t(c.channels), nx = o.cells[0], ny = o.cells[1];
  const std::vector<std::int64_t> shape{1, nx, ny, k};
  const auto in_published_order = [&](const auto& logical) {
    return ref::to_channels_last(logical, 1, k, nx, ny);
  };
  // The runtime tensor describes the bytes as the node contract does: a dense
  // HWC tensor, so NumPy, DLPack and dense copies read them in published order.
  bt::require(output[0].layout == neat::TensorLayout::HWC && output[0].is_dense(),
              what + ": the bev is a dense HWC tensor");
  if (o.output_dtype == neat::TensorDType::BFloat16)
    bt::expect_bytes(bt::values<std::uint16_t>(output[0], neat::TensorDType::BFloat16, shape, what),
                     in_published_order(ref::bev_pool_bf16(c)), what + " BF16 bev");
  else
    bt::expect_bytes(bt::values<std::int8_t>(output[0], neat::TensorDType::Int8, shape, what),
                     in_published_order(wide(c) ? ref::bev_pool_bf16_to_int8(c) : ref::bev_pool(c)),
                     what + " INT8 bev");
}

void run_cases(const std::vector<ref::BEVPoolCase>& cases, const std::string& what) {
  std::vector<neat::TensorList> frames;
  for (const auto& c : cases)
    frames.push_back(inputs(c));
  const auto outputs = bt::execute(neat::nodes::SimaBEVPool(cases.front().options), frames);
  bt::require(outputs.size() == cases.size(), what + ": one bev per push");
  for (std::size_t i = 0; i < cases.size(); ++i)
    check(outputs[i], cases[i], what + " frame " + std::to_string(i));
}

ref::BEVPoolCase int8_case(Storage in = Storage::ChannelsLast) {
  auto c = ref::bev_pool_case(bt::suite_target());
  c.options.input_storage = in;
  return c;
}
ref::BEVPoolCase bf16_case(neat::TensorDType output, Storage in = Storage::ChannelsLast) {
  auto c = ref::bev_pool_case_bf16(bt::suite_target(), output);
  c.options.input_storage = in;
  return c;
}

// The same depth/context with SimaBEVPoolPlan's own plan, format 1 or 2.
ref::BEVPoolCase with_node_plan(ref::BEVPoolCase c, neat::SimaBEVPoolPlanFormat format) {
  auto p = ref::bev_pool_plan_case();
  p.options.format = format;
  p.options.context_channels = static_cast<int>(c.channels);
  p.options.input_dtype = wide(c) ? neat::TensorDType::BFloat16 : neat::TensorDType::Int8;
  c.plan = bt::plan_from_node(p.options, p.calibration);
  c.options.plan_format = format;
  return c;
}

std::vector<ref::BEVPoolCase> sequence(const ref::BEVPoolCase& base) {
  std::vector<ref::BEVPoolCase> result;
  for (int generation = 0; generation < 3; ++generation)
    result.push_back(ref::bev_pool_generation(base, generation));
  return result;
}

void reuse() {
  run_cases(sequence(int8_case()), "INT8 reuse");
  run_cases(sequence(bf16_case(neat::TensorDType::BFloat16)), "BF16 reuse");
  run_cases(sequence(bf16_case(neat::TensorDType::Int8)), "BF16->INT8 reuse");
}

void retained_outputs(bool with_consumer) {
  for (const bool bf16 : {false, true}) {
    auto c = bf16 ? bf16_case(neat::TensorDType::BFloat16) : int8_case();
    // Standalone pooling retains its NaN fixture; this chain isolates strides
    // and ownership rather than prescribing the independent ArgMax NaN policy.
    if (with_consumer && bf16)
      c.context_bf16[0] = ref::to_bf16(-1.0f);
    std::vector<ref::BEVPoolCase> cases;
    std::vector<neat::TensorList> frames;
    for (int generation = 0; generation < 8; ++generation) {
      cases.push_back(ref::bev_pool_generation(c, generation % 3));
      frames.push_back(inputs(cases.back()));
    }
    neat::Graph pipeline;
    pipeline.add(neat::nodes::Input(bt::input_options()));
    pipeline.add(neat::nodes::SimaBEVPool(c.options));
    if (with_consumer) {
      neat::SimaArgMaxOptions argmax;
      argmax.axis = 3; // the channels of the published NHWC bev
      pipeline.add(neat::nodes::SimaArgMax(argmax));
    }
    pipeline.add(neat::nodes::Output());
    bt::execute_retained(pipeline, frames, [&](const neat::TensorList& output, std::size_t frame) {
      const auto& expected = cases[frame];
      const auto what = "retained BEVPool " + std::to_string(frame);
      if (!with_consumer) {
        check(output, expected, what);
        return;
      }
      // The producer publishes its NHWC bytes as NHWC; ArgMax reduces their
      // channel axis, giving each cell's index as over the NCHW reference.
      const auto channels = std::size_t(c.options.cells[2]) * c.channels;
      const auto cells = std::size_t(c.options.cells[0]) * c.options.cells[1];
      std::vector<std::int32_t> indices;
      if (bf16) {
        const auto bits = ref::bev_pool_bf16(expected);
        std::vector<float> dense;
        for (const auto value : bits)
          dense.push_back(ref::from_bf16(value));
        indices = bt::argmax(dense, 1, channels, cells);
      } else {
        indices = bt::argmax(ref::bev_pool(expected), 1, channels, cells);
      }
      bt::require(output.size() == 1, what + ": ArgMax output arity");
      bt::expect_bytes(bt::values<std::int32_t>(output[0], neat::TensorDType::Int32,
                                                {1, c.options.cells[0], c.options.cells[1]}, what),
                       indices, what + " downstream ArgMax");
    });
  }
}

// Keep the original Plan loan through producer reuse and close. A65 consumes
// that same loan; EV explicitly copies it to device storage once, before pushes.
// All consumer frames reuse this fixed calibration's plan. Reading bytes below
// checks the independent oracle and retained storage, not a zero-copy EV handoff.
void retained_plan_handoff() {
  for (const auto format : {neat::SimaBEVPoolPlanFormat::V1, neat::SimaBEVPoolPlanFormat::V2}) {
    for (const bool bf16 : {false, true}) {
      auto c = bf16 ? bf16_case(neat::TensorDType::BFloat16) : int8_case();
      auto p = ref::bev_pool_plan_case();
      p.options.format = format;
      p.options.context_channels = static_cast<int>(c.channels);
      p.options.input_dtype = bf16 ? neat::TensorDType::BFloat16 : neat::TensorDType::Int8;
      auto producer = bt::graph(neat::nodes::SimaBEVPoolPlan(p.options));
      auto producer_run =
          producer.build(bt::calibration_tensors(p.calibration), bt::retained_run_options());
      neat::Tensor held_plan;
      try {
        auto first = producer_run.run(bt::calibration_tensors(p.calibration), bt::kTimeoutMs);
        bt::require(first.size() == 1, "retained Plan output arity");
        held_plan = first.front();
        bt::require(held_plan.storage && held_plan.storage->kind == neat::StorageKind::GstSample &&
                        held_plan.storage->holder,
                    "Plan handoff lost producer storage owner");
        c.plan = held_plan.copy_payload_bytes();
        // Both formats must describe the independent geometric point/cell map.
        auto actual = ref::plan_cell_points(c.plan);
        const auto expected = ref::plan_cell_points(ref::bev_pool_plan(p.options, p.calibration));
        for (auto& cell : actual)
          std::sort(cell.begin(), cell.end());
        bt::require(actual == expected, "retained Plan geometry differs from independent oracle");
        for (int generation = 1; generation < 5; ++generation) {
          const auto changed = ref::calibration_moved(p.calibration, float(generation));
          const auto other = producer_run.run(bt::calibration_tensors(changed), bt::kTimeoutMs);
          bt::require(other.size() == 1, "changed Plan output arity");
          auto changed_points = ref::plan_cell_points(other[0].copy_payload_bytes());
          for (auto& cell : changed_points)
            std::sort(cell.begin(), cell.end());
          bt::require(changed_points ==
                          ref::plan_cell_points(ref::bev_pool_plan(p.options, changed)),
                      "changed Plan geometry differs from independent oracle");
          bt::expect_bytes(held_plan.copy_payload_bytes(), c.plan,
                           "held Plan during producer reuse");
        }
      } catch (...) {
        producer_run.close();
        throw;
      }
      producer_run.close();
      bt::require(!producer_run.running(), "retained Plan producer did not close");
      auto consumer_plan = bt::on_ev74() ? held_plan.dsp() : held_plan;
      consumer_plan.read_only = true;
      bt::require(consumer_plan.dtype == held_plan.dtype && consumer_plan.shape == held_plan.shape,
                  "Plan handoff changed tensor metadata");
      if (bt::on_ev74()) {
        bt::require(consumer_plan.device.type == neat::DeviceType::DSP,
                    "Plan handoff did not prepare EV storage");
      } else {
        bt::require(consumer_plan.storage == held_plan.storage &&
                        consumer_plan.byte_offset == held_plan.byte_offset,
                    "A65 Plan handoff replaced the original producer loan");
      }
      bt::expect_bytes(consumer_plan.copy_payload_bytes(), c.plan, "consumer Plan payload");
      c.options.plan_format = format;
      std::vector<ref::BEVPoolCase> cases;
      std::vector<neat::TensorList> frames;
      for (int generation = 0; generation < 8; ++generation) {
        cases.push_back(ref::bev_pool_generation(c, generation % 3));
        frames.push_back(inputs(cases.back(), &consumer_plan));
        bt::require(frames.back()[2].storage == consumer_plan.storage &&
                        frames.back()[2].byte_offset == consumer_plan.byte_offset,
                    "Plan handoff did not reuse the prepared consumer storage");
      }
      auto consumer_input = bt::input_options();
      if (!bt::on_ev74())
        consumer_input.memory_policy = neat::InputMemoryPolicy::Auto;
      neat::Graph consumer;
      consumer.add(neat::nodes::Input(consumer_input));
      consumer.add(neat::nodes::SimaBEVPool(c.options));
      consumer.add(neat::nodes::Output());
      bt::execute_retained(consumer, frames,
                           [&](const neat::TensorList& output, std::size_t frame) {
                             check(output, cases[frame], "retained Plan consumer");
                             bt::expect_bytes(held_plan.copy_payload_bytes(), c.plan,
                                              "held Plan after producer close");
                           });
    }
  }
}

void shared_offset_view() {
  for (const bool bf16 : {false, true}) {
    const auto c = bf16 ? bf16_case(neat::TensorDType::BFloat16) : int8_case();
    const auto cases = sequence(c);
    std::vector<bt::SharedCarrier> carriers(cases.size());
    std::vector<neat::TensorList> frames;
    for (std::size_t g = 0; g < cases.size(); ++g) {
      const auto& k = cases[g];
      const auto dtype = bf16 ? neat::TensorDType::BFloat16 : neat::TensorDType::Int8;
      auto& carrier = carriers[g];
      carrier.add(std::vector<std::uint8_t>(64, 0x5a));
      const auto depth = bf16 ? carrier.add(ref::to_channels_last(k.depth_bf16, k.cameras,
                                                                  k.depth_bins, k.rows, k.columns))
                              : carrier.add(ref::to_channels_last(k.depth, k.cameras, k.depth_bins,
                                                                  k.rows, k.columns));
      const auto context = bf16 ? carrier.add(ref::to_channels_last(k.context_bf16, k.cameras,
                                                                    k.channels, k.rows, k.columns))
                                : carrier.add(ref::to_channels_last(k.context, k.cameras,
                                                                    k.channels, k.rows, k.columns));
      const auto plan = carrier.add(k.plan);
      carrier.seal();
      frames.push_back(
          {carrier.view(depth, dtype, {k.cameras, k.rows, k.columns, k.depth_bins}, "depth"),
           carrier.view(context, dtype, {k.cameras, k.rows, k.columns, k.channels}, "context"),
           carrier.view(plan, neat::TensorDType::UInt8, {static_cast<std::int64_t>(k.plan.size())},
                        "plan")});
    }
    const auto outputs = bt::execute(neat::nodes::SimaBEVPool(c.options), frames);
    for (std::size_t g = 0; g < outputs.size(); ++g) {
      check(outputs[g], cases[g],
            std::string(bf16 ? "BF16" : "INT8") + " shared view " + std::to_string(g));
      carriers[g].check();
    }
  }
}

void rejections() {
  const auto c = int8_case();
  const auto node = [](neat::SimaBEVPoolOptions o) { return neat::nodes::SimaBEVPool(o); };
  auto to_bf16 = c;
  to_bf16.options.output_dtype = neat::TensorDType::BFloat16;
  to_bf16.options.quantization = {};
  bt::expect_rejected(node(to_bf16.options), inputs(c),
                      "bev_pool admission failed: outputs[0]: BEVPool bev is BFloat16 only for "
                      "BFloat16 depth and context",
                      "INT8 inputs with a BF16 bev");
  auto zp = bf16_case(neat::TensorDType::BFloat16);
  zp.options.context_zero_point = -5;
  bt::expect_rejected(node(zp.options), inputs(bf16_case(neat::TensorDType::BFloat16)),
                      "bev_pool admission failed: params.context_zero_point: BEVPool BFloat16 "
                      "inputs take zero points of 0",
                      "BF16 with a nonzero zero point");
  auto short_plan = c;
  short_plan.plan.resize(c.plan.size() - 4);
  bt::expect_rejected(node(c.options), inputs(short_plan),
                      "bev_pool admission failed: inputs[2].shape: BEVPool plan is smaller than a "
                      "worst-case plan",
                      "plan below the v1 worst case");
  auto plan_dtype = inputs(c);
  plan_dtype[2] = bt::tensor(std::vector<std::int8_t>(c.plan.size()),
                             {static_cast<std::int64_t>(c.plan.size())}, "plan");
  bt::expect_rejected(node(c.options), plan_dtype, "plan must be UINT8", "INT8 plan tensor");
  auto missing = inputs(c);
  missing.pop_back();
  bt::expect_rejected(node(c.options), missing, "expects 3 input tensors", "missing plan");
  // An explicit plan_format that the build's plan header contradicts is a
  // kernel-request error at Graph::build, not a kernel fault at run (core#1528).
  auto conflict = c.options;
  conflict.plan_format = neat::SimaBEVPoolPlanFormat::V2;
  bt::expect_rejected(node(conflict), inputs(c),
                      "the plan in inputs[2] has the wrong format: expected V2",
                      "V1 plan with plan_format V2");
  bt::expect_rejected(node(conflict), inputs(c), neat::error_codes::kKernelRequest,
                      "V1 plan with plan_format V2 is a kernel-request error");
  if (bt::on_ev74()) {
    // EV74 admits only channels-last context; there is no A65 fallback.
    const auto contiguous = int8_case(Storage::Contiguous);
    bt::expect_rejected(node(contiguous.options), inputs(contiguous), "channels-last context",
                        "EV74 contiguous context");
  }
  auto empty = c.options;
  empty.cells[1] = 0;
  bt::expect_invalid_options([&] { neat::nodes::SimaBEVPool(empty); }, "every cell count",
                             "empty grid");
}

// An Auto INT8 case with SimaBEVPoolPlan's V1 plan, and the same case with its V2 plan. Both
// plans are complete at one capacity, so binding admits either and only the header differs.
std::pair<ref::BEVPoolCase, ref::BEVPoolCase> v1_and_same_capacity_v2() {
  auto c = int8_case();
  const auto node_plan = [&](neat::SimaBEVPoolPlanFormat format, std::int64_t capacity) {
    auto p = ref::bev_pool_plan_case();
    p.options.format = format;
    p.options.context_channels = static_cast<int>(c.channels);
    p.options.input_dtype = neat::TensorDType::Int8;
    p.options.plan_capacity_bytes = capacity;
    return bt::plan_from_node(p.options, p.calibration);
  };
  const auto capacity =
      static_cast<std::int64_t>(std::max(node_plan(neat::SimaBEVPoolPlanFormat::V1, 0).size(),
                                         node_plan(neat::SimaBEVPoolPlanFormat::V2, 0).size()));
  c.plan = node_plan(neat::SimaBEVPoolPlanFormat::V1, capacity);
  c.options.plan_format = neat::SimaBEVPoolPlanFormat::Auto;
  auto swapped = c;
  swapped.plan = node_plan(neat::SimaBEVPoolPlanFormat::V2, capacity);
  return {c, swapped};
}

// A65: a V2 plan supplied after a V1 build reaches the kernel, which refuses it before writing.
// The application sees inputs[2] and both formats (kernels#167, runner#64).
void rejects_a_swapped_plan_of_the_other_format() {
  const auto [c, swapped] = v1_and_same_capacity_v2();
  auto pipeline = bt::graph(neat::nodes::SimaBEVPool(c.options));
  auto run = pipeline.build(inputs(c), bt::run_options());
  std::string failure;
  try {
    check(run.run(inputs(c), bt::kTimeoutMs), c, "V1 frame before the swap");
    (void)run.run(inputs(swapped), bt::kTimeoutMs);
  } catch (const bt::Failure&) {
    run.close();
    throw;
  } catch (const std::exception& e) {
    failure = std::string(e.what()) + " " + run.last_error();
  }
  run.close();
  bt::require(!failure.empty(), "a format 2 plan swapped into a V1 pool was pooled");
  for (const std::string& needle :
       {std::string(neat::error_codes::kKernelRequest), std::string("inputs[2]"),
        std::string("BEVPool plan header records format 2; this call expects format 1")})
    bt::require(failure.find(needle) != std::string::npos,
                "swapped plan refusal without '" + needle + "': " + failure);
}

// A65: Graph::build without a plan or a connected SimaBEVPoolPlan prepares an Auto pool for V2.
// The Run prepares the pool from its first push, and a saved V1 plan in that frame must be
// refused rather than choose V1 for the rest of the Run (core#1528).
void refuses_a_v1_plan_after_a_seedless_build() {
  const auto c = int8_case(); // the reference V1 plan, plan_format Auto
  bt::require(c.options.plan_format == neat::SimaBEVPoolPlanFormat::Auto && c.plan.size() > 8 &&
                  c.plan[4] == 1,
              "the fixture is an Auto pool with a format 1 plan");
  neat::Graph pipeline;
  pipeline.add(neat::nodes::Input("in", bt::input_options()));
  pipeline.add(neat::nodes::SimaBEVPool(c.options));
  pipeline.add(neat::nodes::Output("bev"));
  auto run = pipeline.build(bt::run_options());
  neat::PullError error;
  auto status = neat::PullStatus::Ok;
  std::string failure;
  try {
    (void)run.push("in", inputs(c)); // false once the refusal has stopped the Run
    neat::Sample output;
    status = run.pull("bev", bt::kTimeoutMs, output, &error);
    failure = "[" + error.code + "] " + error.message + " " + run.last_error();
  } catch (const std::exception& e) {
    run.close();
    throw bt::Failure(std::string("seedless V1 push threw instead of failing the Run: ") +
                      e.what());
  }
  run.close();
  bt::require(status == neat::PullStatus::Error,
              "a V1 plan was pooled by a pool built for V2: " + failure);
  bt::require(error.code == neat::error_codes::kKernelRequest,
              "the refusal is not misconfig.kernel_request: " + failure);
  for (const std::string& needle :
       {std::string("inputs[2]"), std::string("expected V2"), std::string("received V1")})
    bt::require(failure.find(needle) != std::string::npos,
                "seedless V1 refusal without '" + needle + "': " + failure);
}

// A65: Graph::run(inputs) passes its plan at the build, so an Auto pool still reads the V1 header
// on a connected graph, which builds without a seed and then pushes these inputs (core#1528).
void graph_run_reads_a_v1_plan_on_a_connected_graph() {
  const auto c = int8_case(); // the reference V1 plan, plan_format Auto
  neat::Graph pipeline;
  const auto in = neat::nodes::Input("in", bt::input_options());
  const auto pool = neat::nodes::SimaBEVPool(c.options);
  pipeline.connect(in, pool);
  pipeline.connect(pool, neat::nodes::Output("bev"));
  check(pipeline.run(inputs(c), bt::run_options()), c, "connected Graph::run with a V1 plan");
}

// Input("in") feeds the pool and Output("tap"). The fan-out gives the pool its own segment,
// which the Run prepares at its first push, so Graph::build checks the plan format itself.
neat::Graph tapped(const neat::SimaBEVPoolOptions& options, bool queued = false) {
  neat::Graph pipeline;
  const auto in = neat::nodes::Input("in", bt::input_options());
  const auto pool = neat::nodes::SimaBEVPool(options);
  if (queued) {
    const auto queue = neat::nodes::Queue();
    pipeline.connect(in, queue);
    pipeline.connect(queue, pool);
  } else {
    pipeline.connect(in, pool);
  }
  pipeline.connect(pool, neat::nodes::Output("bev"));
  pipeline.connect(in, neat::nodes::Output("tap"));
  return pipeline;
}

// An explicit plan_format that the build's plan contradicts fails Graph::build, also when the
// pool is behind a fan-out of the Input, directly or through a Queue (core#1528).
void refuses_a_conflicting_plan_behind_a_fan_out_at_build() {
  auto c = int8_case(); // the reference V1 plan
  c.options.plan_format = neat::SimaBEVPoolPlanFormat::V2;
  for (const bool queued : {false, true}) {
    const std::string where = queued ? "behind a fan-out and a Queue" : "behind a fan-out";
    auto pipeline = tapped(c.options, queued);
    std::string failure, code;
    try {
      auto unexpected = pipeline.build(inputs(c), bt::run_options());
      unexpected.close();
    } catch (const neat::NeatError& e) {
      failure = e.what();
      code = e.report().error_code;
    } catch (const std::exception& e) {
      failure = e.what();
    }
    bt::require(!failure.empty(),
                "Graph::build accepted a V1 plan for a plan_format V2 pool " + where);
    bt::require(code == neat::error_codes::kKernelRequest,
                "the refusal " + where + " is not misconfig.kernel_request: [" + code + "] " +
                    failure);
    for (const std::string& needle :
         {std::string("inputs[2]"), std::string("expected V2"), std::string("received V1")})
      bt::require(failure.find(needle) != std::string::npos,
                  "format refusal " + where + " without '" + needle + "': " + failure);
  }
}

// A65: an Auto pool behind a fan-out takes the format of the build's plan, so its first push
// cannot choose another one; a V1 push is pooled and a V2 first push is refused (core#1528).
void auto_pool_behind_a_fan_out_keeps_the_build_plan_format() {
  const auto [c, swapped] = v1_and_same_capacity_v2();
  {
    auto pipeline = tapped(c.options);
    auto run = pipeline.build(inputs(c), bt::run_options());
    try {
      bt::require(run.push("in", inputs(c)), "V1 push failed: " + run.last_error());
      neat::Sample bev, tap;
      bt::require(run.pull("bev", bt::kTimeoutMs, bev) == neat::PullStatus::Ok,
                  "V1 frame behind a fan-out was not pooled: " + run.last_error());
      check(neat::tensors_from_sample(bev), c, "V1 frame behind a fan-out");
      bt::require(run.pull("tap", bt::kTimeoutMs, tap) == neat::PullStatus::Ok,
                  "the tap lost the V1 frame: " + run.last_error());
    } catch (...) {
      run.close();
      throw;
    }
    run.close();
  }
  auto pipeline = tapped(c.options);
  auto run = pipeline.build(inputs(c), bt::run_options());
  neat::PullError error;
  auto status = neat::PullStatus::Ok;
  std::string failure;
  try {
    (void)run.push("in", inputs(swapped)); // false once the refusal has stopped the Run
    neat::Sample output;
    status = run.pull("bev", bt::kTimeoutMs, output, &error);
    failure = "[" + error.code + "] " + error.message + " " + run.last_error();
  } catch (const std::exception& e) {
    run.close();
    throw bt::Failure(std::string("V2 first push threw instead of failing the Run: ") + e.what());
  }
  run.close();
  bt::require(status == neat::PullStatus::Error,
              "a V2 first push was pooled by a pool built for the V1 plan: " + failure);
  bt::require(error.code == neat::error_codes::kKernelRequest,
              "the refusal is not misconfig.kernel_request: " + failure);
  for (const std::string& needle :
       {std::string("inputs[2]"), std::string("expected V1"), std::string("received V2")})
    bt::require(failure.find(needle) != std::string::npos,
                "fan-out V2 first-push refusal without '" + needle + "': " + failure);
}

std::vector<std::string> scenarios() {
  std::vector<std::string> names{"int8_v1_channels_last"};
  if (!bt::on_ev74()) // EV74 admits channels-last context only
    names.push_back("int8_v1_contiguous_inputs");
  names.insert(names.end(), {"int8_two_height_cells", "int8_plan_node_v1", "int8_plan_node_v2",
                             "bf16_to_bf16_v1", "bf16_to_int8_v1", "bf16_accumulation_order",
                             "bf16_plan_node_v2", "bf16_to_int8_plan_node_v2"});
  if (!bt::on_ev74())
    names.push_back("bf16_contiguous_inputs");
  names.insert(names.end(),
               {"reuse_across_pushes", "retained_outputs_in_flight", "argmax_graph_handoff",
                "retained_plan_handoff", "shared_offset_view", "rejects_invalid_requests",
                "refuses_a_conflicting_plan_behind_a_fan_out_at_build"});
  if (!bt::on_ev74()) // A65 format refusals; EV74's native entry reports only a status
    names.insert(names.end(), {"rejects_a_swapped_plan_of_the_other_format",
                               "refuses_a_v1_plan_after_a_seedless_build",
                               "graph_run_reads_a_v1_plan_on_a_connected_graph",
                               "auto_pool_behind_a_fan_out_keeps_the_build_plan_format"});
  return names;
}
} // namespace

int main(int argc, char**) {
  return bt::main_test(argc, [] {
    bt::Suite suite("SimaBEVPool", scenarios());
    suite.run("int8_v1_channels_last", [] { run_cases({int8_case()}, "INT8 channels-last"); });
    if (!bt::on_ev74())
      suite.run("int8_v1_contiguous_inputs",
                [] { run_cases({int8_case(Storage::Contiguous)}, "INT8 NCHW inputs"); });
    suite.run("int8_two_height_cells", [] {
      auto c = ref::bev_pool_case_two_heights(bt::suite_target());
      run_cases({c}, "nZ = 2");
    });
    suite.run("int8_plan_node_v1", [] {
      run_cases({with_node_plan(int8_case(), neat::SimaBEVPoolPlanFormat::V1)},
                "INT8 node plan v1");
    });
    suite.run("int8_plan_node_v2", [] {
      run_cases({with_node_plan(int8_case(), neat::SimaBEVPoolPlanFormat::V2)},
                "INT8 node plan v2");
    });
    suite.run("bf16_to_bf16_v1",
              [] { run_cases({bf16_case(neat::TensorDType::BFloat16)}, "BF16->BF16"); });
    suite.run("bf16_to_int8_v1",
              [] { run_cases({bf16_case(neat::TensorDType::Int8)}, "BF16->INT8"); });
    suite.run("bf16_accumulation_order", [] {
      run_cases({ref::bev_pool_case_bf16_accumulation(bt::suite_target())}, "12-term BF16 cell");
    });
    suite.run("bf16_plan_node_v2", [] {
      run_cases(
          {with_node_plan(bf16_case(neat::TensorDType::BFloat16), neat::SimaBEVPoolPlanFormat::V2)},
          "BF16 node plan v2");
    });
    suite.run("bf16_to_int8_plan_node_v2", [] {
      run_cases(
          {with_node_plan(bf16_case(neat::TensorDType::Int8), neat::SimaBEVPoolPlanFormat::V2)},
          "BF16->INT8 node plan v2");
    });
    if (!bt::on_ev74())
      suite.run("bf16_contiguous_inputs", [] {
        run_cases({bf16_case(neat::TensorDType::BFloat16, Storage::Contiguous)},
                  "BF16 NCHW inputs");
      });
    suite.run("reuse_across_pushes", reuse);
    suite.run("retained_outputs_in_flight", [] { retained_outputs(false); });
    suite.run("argmax_graph_handoff", [] { retained_outputs(true); });
    suite.run("retained_plan_handoff", retained_plan_handoff);
    suite.run("shared_offset_view", shared_offset_view);
    suite.run("rejects_invalid_requests", rejections);
    suite.run("refuses_a_conflicting_plan_behind_a_fan_out_at_build",
              refuses_a_conflicting_plan_behind_a_fan_out_at_build);
    if (!bt::on_ev74()) {
      suite.run("rejects_a_swapped_plan_of_the_other_format",
                rejects_a_swapped_plan_of_the_other_format);
      suite.run("refuses_a_v1_plan_after_a_seedless_build",
                refuses_a_v1_plan_after_a_seedless_build);
      suite.run("graph_run_reads_a_v1_plan_on_a_connected_graph",
                graph_run_reads_a_v1_plan_on_a_connected_graph);
      suite.run("auto_pool_behind_a_fan_out_keeps_the_build_plan_format",
                auto_pool_behind_a_fan_out_keeps_the_build_plan_format);
    }
    suite.finish();
  });
}
