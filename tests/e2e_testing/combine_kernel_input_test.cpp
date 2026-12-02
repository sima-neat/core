// The smallest graph whose kernel Node reads a graphs::Combine output: points
// and their count, joined by frame into A65 SimaVoxelize through the public
// Graph/Node/Run API. A joined Bundle must reach the kernel segment as one
// tensor set in field order (the connect order), so each frame matches the same
// tensors pushed as one set and the independent oracle byte for byte.
#include "../support/bevfusion_kernel_test_utils.h"
#include "graphs/Fragments.h"

namespace bt = bevfusion_test;
namespace neat = bt::neat;
namespace ref = bt::ref;

namespace {
struct Frame {
  std::vector<float> points;
  std::int32_t count = 0;
};

neat::Tensor points_tensor(const Frame& frame) {
  const auto n = static_cast<std::int64_t>(frame.points.size() / 4);
  return bt::tensor(frame.points, {n, 4}, "points");
}

neat::Sample frame_sample(neat::Tensor tensor, std::int64_t frame, const std::string& stream) {
  neat::Sample sample;
  sample.kind = neat::SampleKind::TensorSet;
  sample.tensors = {std::move(tensor)};
  sample.frame_id = frame;
  sample.stream_id = stream;
  return sample;
}

// points ─┐
//         ├─ Combine(ByFrame) ─ voxelize_in ─ SimaVoxelize ─ voxels
// count  ─┘
neat::Graph joined_graph(const neat::SimaVoxelizeOptions& options) {
  neat::Graph points("points");
  points.add(neat::nodes::Input("points", bt::input_options()));
  neat::Graph count("count");
  count.add(neat::nodes::Input("count", bt::input_options()));
  auto join =
      neat::graphs::Combine({"points", "count"}, "voxelize_in", neat::CombinePolicy::ByFrame);
  neat::Graph voxelize("voxelize");
  voxelize.add(neat::nodes::Input("voxelize_in", bt::input_options()));
  voxelize.add(neat::nodes::SimaVoxelize(options));
  voxelize.add(neat::nodes::Output("voxels"));
  neat::Graph app;
  app.connect(points, join);
  app.connect(count, join);
  app.connect(join, voxelize);
  return app;
}

void check(const neat::TensorList& output, const neat::SimaVoxelizeOptions& options,
           const Frame& frame, const std::string& what) {
  bt::require(output.size() == 3, what + ": decorated, coordinates and count");
  const auto expected = ref::voxelize(options, frame.points, frame.count);
  const std::int64_t m = options.max_pillars, t = options.max_points_per_pillar;
  bt::expect_bytes(bt::values<std::int8_t>(output[0], neat::TensorDType::Int8, {1, m, t, 10}, what),
                   expected.decorated, what + " decorated");
  bt::expect_bytes(bt::values<std::int32_t>(output[1], neat::TensorDType::Int32, {m, 2}, what),
                   expected.coordinates, what + " coordinates");
  bt::expect_bytes(bt::values<std::int32_t>(output[2], neat::TensorDType::Int32, {1}, what),
                   std::vector<std::int32_t>{expected.count}, what + " count");
}

void joined_inputs_match_one_tensor_set() {
  const auto c = ref::voxelize_case(neat::SimaKernelTarget::A65);
  const std::vector<Frame> frames{{c.points, c.point_count},
                                  {ref::voxelize_shifted(c, 0.5f, -0.5f), c.point_count / 2}};

  // The same tensors as one tensor set: the input a single-Input graph already accepts.
  std::vector<neat::TensorList> direct_inputs;
  for (const auto& frame : frames)
    direct_inputs.push_back({points_tensor(frame), bt::count(frame.count, "point_count")});
  const auto direct = bt::execute(neat::nodes::SimaVoxelize(c.options), direct_inputs);

  auto app = joined_graph(c.options);
  auto run = app.build(bt::run_options());
  std::vector<neat::TensorList> joined;
  try {
    for (std::size_t i = 0; i < frames.size(); ++i) {
      const auto frame = static_cast<std::int64_t>(i);
      bt::require(run.push("points", frame_sample(points_tensor(frames[i]), frame, "points")),
                  "points push failed: " + run.last_error());
      bt::require(run.push("count",
                           frame_sample(bt::count(frames[i].count, "point_count"), frame, "count")),
                  "count push failed: " + run.last_error());
      neat::Sample output;
      neat::PullError error;
      const auto status = run.pull("voxels", bt::kTimeoutMs, output, &error);
      bt::require(status == neat::PullStatus::Ok, "joined frame " + std::to_string(i) +
                                                      " pull failed: [" + error.code + "] " +
                                                      error.message + " " + run.last_error());
      bt::require(output.frame_id == frame, "joined voxels lost their frame_id");
      joined.push_back(neat::tensors_from_sample(output));
    }
  } catch (...) {
    run.close();
    throw;
  }
  run.close();

  bt::require(direct.size() == frames.size(), "one direct output per frame");
  for (std::size_t i = 0; i < frames.size(); ++i) {
    const auto what = "frame " + std::to_string(i);
    check(joined[i], c.options, frames[i], "joined " + what);
    check(direct[i], c.options, frames[i], "one tensor set " + what);
  }
}
} // namespace

int main(int argc, char**) {
  return bt::main_test(argc, [] {
    bt::Suite suite("graphs::Combine into a kernel", {"joined_inputs_match_one_tensor_set"});
    suite.run("joined_inputs_match_one_tensor_set", joined_inputs_match_one_tensor_set);
    suite.finish();
  });
}
