#include "graph/StageExecutor.h"
#include "graph/nodes/StageNode.h"
#include "nodes/common/Output.h"
#include "nodes/io/Input.h"
#include "pipeline/ErrorCodes.h"
#include "pipeline/Graph.h"
#include "pipeline/TensorCore.h"
#include "test_main.h"
#include "test_utils.h"

#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

// A stage that fails while tearing down must end the run with an error, on a normal drain and on
// a requested stop, for standard and non-standard exceptions.
namespace {

enum class StopFailure { Standard, Unknown };

class FailingStopStage final : public simaai::neat::graph::StageExecutor {
public:
  explicit FailingStopStage(StopFailure failure) : failure_(failure) {}

  void set_ports(const simaai::neat::graph::StagePorts& ports) override {
    out_ = ports.out_port("out");
  }

  void stop() override {
    if (failure_ == StopFailure::Standard) {
      throw std::runtime_error("stage teardown failed");
    }
    throw 42;
  }

  void on_input(simaai::neat::graph::StageMsg&& msg,
                std::vector<simaai::neat::graph::StageOutMsg>& out) override {
    out.push_back(
        simaai::neat::graph::StageOutMsg{.out_port = out_, .sample = std::move(msg.sample)});
  }

private:
  StopFailure failure_;
  simaai::neat::graph::PortId out_ = simaai::neat::graph::kInvalidPort;
};

simaai::neat::Run build_run(StopFailure failure) {
  using simaai::neat::OutputSpec;
  using simaai::neat::graph::PortDesc;
  using simaai::neat::graph::nodes::StageNode;

  StageNode::StageExecutorFactory factory = [failure] {
    return std::make_unique<FailingStopStage>(failure);
  };
  std::vector<PortDesc> inputs = {PortDesc{.name = "in", .spec = OutputSpec{}}};
  std::vector<PortDesc> outputs = {PortDesc{.name = "out", .spec = OutputSpec{}}};

  simaai::neat::InputOptions input_options;
  input_options.payload_type = simaai::neat::PayloadType::Tensor;

  simaai::neat::Graph graph;
  const auto input = graph.append_pipeline_vertex_for_internal_graph_(
      std::make_shared<simaai::neat::Input>("in", std::move(input_options)));
  const auto stage = graph.append_runtime_vertex_for_internal_graph_(std::make_shared<StageNode>(
      "FailingStop", std::move(factory), std::move(inputs), std::move(outputs), "failing_stop"));
  const auto output = graph.append_pipeline_vertex_for_internal_graph_(
      std::make_shared<simaai::neat::Output>("out"));
  graph.connect_runtime_port_for_internal_graph_(input, "out", stage, "in");
  graph.connect_runtime_port_for_internal_graph_(stage, "out", output, "in");
  return graph.build();
}

// Pushes one sample and pulls its output, so the only thing left for the stage is its teardown.
void push_and_pull_one(simaai::neat::Run& run, const std::string& where) {
  simaai::neat::Sample sample =
      simaai::neat::make_tensor_sample("in", simaai::neat::Tensor::from_text("frame"));
  sample.stream_id = "stream";
  require(run.push("in", sample), where + ": push failed: " + run.last_error());
  simaai::neat::Sample out;
  require(run.pull("out", 2000, out) == simaai::neat::PullStatus::Ok,
          where + ": pull failed: " + run.last_error());
  require(run.last_error().empty(), where + ": unexpected error before teardown");
}

void check_drain_reports_stop_failure(StopFailure failure, const std::string& expected,
                                      const std::string& where) {
  simaai::neat::Run run = build_run(failure);
  push_and_pull_one(run, where);

  run.close_input();
  simaai::neat::Sample out;
  simaai::neat::PullError error;
  const simaai::neat::PullStatus status = run.pull("out", 2000, out, &error);
  require(status == simaai::neat::PullStatus::Error,
          where + ": a failed stage teardown must not end the output as a clean close");
  require(error.code == simaai::neat::error_codes::kRuntimeElementFailed,
          where + ": unexpected error code: " + error.code);
  require_contains(error.message, expected, where + ": pull error lost the teardown failure");
  require_contains(run.last_error(), expected, where + ": last_error lost the teardown failure");
}

void check_requested_stop_reports_stop_failure(StopFailure failure, const std::string& expected,
                                               const std::string& where) {
  simaai::neat::Run run = build_run(failure);
  push_and_pull_one(run, where);

  run.stop();
  require_contains(run.last_error(), expected, where + ": last_error lost the teardown failure");
}

} // namespace

RUN_TEST("unit_graph_stage_stop_error_test", [] {
  check_drain_reports_stop_failure(StopFailure::Standard, "stage teardown failed", "drain std");
  check_drain_reports_stop_failure(StopFailure::Unknown, "unknown exception", "drain unknown");
  check_requested_stop_reports_stop_failure(StopFailure::Standard, "stage teardown failed",
                                            "stop std");
  check_requested_stop_reports_stop_failure(StopFailure::Unknown, "unknown exception",
                                            "stop unknown");
});
