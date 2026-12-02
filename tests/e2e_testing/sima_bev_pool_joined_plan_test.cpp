// SimaBEVPool fed by a connected SimaBEVPoolPlan (core#1528): a camera fragment and an A65
// plan fragment joined with graphs::Combine into the pool, through the public Graph/Node API.
// An explicit pool format that conflicts with the producer's fails Graph::build with
// misconfig.kernel_request, naming both formats.
#include "../support/bevfusion_kernel_test_utils.h"
#include "graphs/Fragments.h"

namespace bt = bevfusion_test;
namespace neat = bt::neat;
namespace ref = bt::ref;

namespace {
struct Joined {
  ref::BEVPoolCase pool;
  ref::BEVPoolPlanCase plan;
};

// INT8 channels-last depth/context, and a format V1 plan from SimaBEVPoolPlan.
Joined joined_case() {
  Joined j{ref::bev_pool_case(bt::suite_target()), ref::bev_pool_plan_case()};
  j.plan.options.format = neat::SimaBEVPoolPlanFormat::V1;
  j.plan.options.context_channels = static_cast<int>(j.pool.channels);
  j.plan.options.input_dtype = neat::TensorDType::Int8;
  // The oracle pools through the same plan bytes the joined graph produces.
  j.pool.plan = bt::plan_from_node(j.plan.options, j.plan.calibration);
  j.pool.options.plan_format = neat::SimaBEVPoolPlanFormat::Auto;
  return j;
}

// camera ─┐
//         ├─ Combine(ByFrame) ─ pool_in ─ SimaBEVPool ─ bev
// calibration ─ SimaBEVPoolPlan ─ plan ─┘
neat::Graph joined_graph(const Joined& j, const neat::SimaBEVPoolOptions& pool_options) {
  neat::Graph camera("camera");
  camera.add(neat::nodes::Input("camera", bt::input_options()));
  neat::Graph plan("plan");
  plan.add(neat::nodes::Input("calibration", bt::input_options()));
  plan.add(neat::nodes::SimaBEVPoolPlan(j.plan.options));
  plan.add(neat::nodes::Output("plan"));
  auto join = neat::graphs::Combine({"camera", "plan"}, "pool_in", neat::CombinePolicy::ByFrame);
  neat::Graph pool("pool");
  pool.add(neat::nodes::Input("pool_in", bt::input_options()));
  pool.add(neat::nodes::SimaBEVPool(pool_options));
  pool.add(neat::nodes::Output("bev"));
  neat::Graph app;
  app.connect(camera, join);
  app.connect(plan, join);
  app.connect(join, pool);
  return app;
}

// Both formats are known before the first frame, so Graph::build itself refuses the graph.
void refuses_an_explicit_conflicting_format() {
  const auto j = joined_case();
  auto options = j.pool.options;
  options.plan_format = neat::SimaBEVPoolPlanFormat::V2;
  std::string failure;
  try {
    auto run = joined_graph(j, options).build(bt::run_options());
    run.close();
  } catch (const std::exception& e) {
    failure = e.what();
  }
  bt::require(!failure.empty(), "Graph::build accepted a V1 producer joined into plan_format V2");
  for (const std::string& needle :
       {std::string(neat::error_codes::kKernelRequest), std::string("plan_format is V2"),
        std::string("the connected SimaBEVPoolPlan has format V1")})
    bt::require(failure.find(needle) != std::string::npos,
                "joined conflict without '" + needle + "': " + failure);
}
} // namespace

int main(int argc, char**) {
  return bt::main_test(argc, [] {
    bt::Suite suite("SimaBEVPool joined plan", {"refuses_an_explicit_conflicting_format"});
    suite.run("refuses_an_explicit_conflicting_format", refuses_an_explicit_conflicting_format);
    suite.finish();
  });
}
