#include "model/Model.h"
#include "nodes/common/Output.h"
#include "nodes/io/Input.h"
#include "pipeline/Graph.h"
#include "test_main.h"
#include "test_utils.h"

#include <chrono>
#include <stdexcept>
#include <string>
#include <thread>

namespace {
using namespace simaai::neat;
using namespace std::chrono_literals;

constexpr int kShortTimeoutMs = 100;
constexpr int kLongTimeoutMs = 3000;

Tensor input(uint8_t value) {
  return make_color_tensor(64, 48, ImageSpec::PixelFormat::RGB, value);
}

// Each output arrives 500 ms after its input, so a 100 ms run() times out.
Run build_delayed() {
  InputOptions input_opt;
  input_opt.payload_type = PayloadType::Image;
  input_opt.format = FormatTag::RGB;
  input_opt.memory_policy = InputMemoryPolicy::SystemMemory;
  input_opt.max_width = 96;
  input_opt.max_height = 96;
  input_opt.max_depth = 3;
  Graph graph;
  graph.add(nodes::Input(input_opt));
  graph.custom("identity sleep-time=500000");
  graph.add(nodes::Output(OutputOptions::EveryFrame()));
  RunOptions opt;
  opt.output_memory = OutputMemory::Owned;
  opt.startup_preflight = false;
  return graph.build(TensorList{input(0x11)}, opt);
}

template <typename Runner, typename Inputs>
void expect_run_failure(Runner& runner, const Inputs& inputs,
                        const std::string& expected = "status=Timeout") {
  try {
    (void)runner.run(inputs, kShortTimeoutMs);
  } catch (const std::exception& error) {
    require_contains(error.what(), expected, "run() failed with an unexpected error");
    return;
  }
  throw std::runtime_error("run() did not fail");
}

template <typename Runner> void expect_run_timeout(Runner& runner, uint8_t value) {
  expect_run_failure(runner, TensorList{input(value)});
}

void expect_payload(const TensorList& outputs, uint8_t value, const std::string& what) {
  require(outputs.size() == 1 &&
              outputs.front().copy_payload_bytes() == input(value).copy_payload_bytes(),
          what + " returned another input's output");
}

template <typename Runner> void expect_run_output(Runner& runner, uint8_t value) {
  expect_payload(runner.run(TensorList{input(value)}, kLongTimeoutMs), value, "run()");
}

void expect_no_output(Run& run) {
  require(!run.pull(0).has_value(), "A late output was left queued");
}

} // namespace

RUN_TEST("unit_run_timeout_recovery_test", [] {
  {
    std::cerr << "case: run() after a timed-out run()\n";
    Run run = build_delayed();
    expect_run_timeout(run, 0x40);
    expect_run_output(run, 0x80);
    expect_run_output(run, 0xc0);
    expect_no_output(run);
  }
  {
    std::cerr << "case: consecutive timeouts\n";
    Run run = build_delayed();
    expect_run_timeout(run, 0x40);
    // Times out while the first late output is still pending, so it submits nothing.
    expect_run_failure(run, TensorList{input(0x50)}, "discarding the late output");
    std::this_thread::sleep_for(600ms);
    // Discards the first late output, then submits and times out on its own input.
    expect_run_timeout(run, 0x60);
    expect_run_output(run, 0x80);
    expect_no_output(run);
  }
  {
    std::cerr << "case: pull() takes the late output\n";
    Run run = build_delayed();
    expect_run_timeout(run, 0x40);
    const auto late = run.pull(kLongTimeoutMs);
    require(late.has_value(), "pull() did not return the late output");
    expect_payload(tensors_from_sample(*late), 0x40, "pull()");
    expect_run_output(run, 0x80);
    expect_no_output(run);
  }
  {
    std::cerr << "case: run() after a timed-out multi-sample run()\n";
    Run run = build_delayed();
    expect_run_failure(run, make_bundle_sample({sample_from_tensors(TensorList{input(0x40)}),
                                                sample_from_tensors(TensorList{input(0x50)})}));
    expect_run_output(run, 0x80);
    expect_no_output(run);
  }
  {
    std::cerr << "case: run() after a multi-sample run() refused a later sample\n";
    Run run = build_delayed();
    const Tensor too_wide = make_color_tensor(128, 48, ImageSpec::PixelFormat::RGB, 0x50);
    expect_run_failure(run,
                       make_bundle_sample({sample_from_tensors(TensorList{input(0x40)}),
                                           sample_from_tensors(TensorList{too_wide})}),
                       "misconfig.");
    expect_run_output(run, 0x80);
    expect_no_output(run);
  }
  {
    std::cerr << "case: Model::Runner::run() after a timeout\n";
    Model::Runner runner(build_delayed());
    expect_run_timeout(runner, 0x40);
    expect_run_output(runner, 0x80);
    expect_run_output(runner, 0xc0);
  }
});
