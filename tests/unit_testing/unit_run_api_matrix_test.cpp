#ifndef SIMA_NEAT_INTERNAL
#define SIMA_NEAT_INTERNAL 1
#endif
#include "model/Model.h"
#include "nodes/common/Caps.h"
#include "pipeline/ErrorCodes.h"
#include "pipeline/Graph.h"
#include "pipeline/internal/ErrorUtil.h"
#include "pipeline/runtime/RunCore.h"
#include "nodes/common/Output.h"
#include "nodes/io/Input.h"
#include "runtime_test_utils.h"
#include "test_main.h"
#include "test_utils.h"
#include "support/legacy_input_memory_policy.h"

#include <opencv2/core.hpp>

#include <gst/gst.h>

#include <chrono>
#include <functional>
#include <future>
#include <memory>
#include <string>
#include <thread>

namespace {

std::string run_api_case(const char* id, const std::string& msg) {
  return std::string("RUN_API_CASE=") + id + " " + msg;
}

simaai::neat::Run make_async_rgb_run_with_copy_input(const simaai::neat::Tensor& seed,
                                                     int queue_depth = 1,
                                                     bool disabled_preprocess_meta = false) {
  using namespace simaai::neat;

  Graph graph;
  InputOptions src_opt;
  src_opt.payload_type = simaai::neat::PayloadType::Image;
  src_opt.format = simaai::neat::FormatTag::RGB;
  src_opt.memory_policy = sima_test::legacy_input_policy::SystemMemory;
  src_opt.max_width = 96;
  src_opt.max_height = 96;
  src_opt.max_depth = 3;
  if (disabled_preprocess_meta) {
    src_opt.preprocess_meta = PreprocessMetaTemplate{};
  }
  graph.add(nodes::Input(src_opt));
  graph.add(nodes::Output(OutputOptions::EveryFrame(128)));

  RunOptions run_opt;
  run_opt.queue_depth = queue_depth;
  run_opt.overflow_policy = OverflowPolicy::Block;
  run_opt.advanced.copy_input = true;
  return graph.build(TensorList{seed}, run_opt);
}

simaai::neat::Run make_async_drop_run(const simaai::neat::Tensor& seed) {
  using namespace simaai::neat;

  Graph graph;
  InputOptions src_opt;
  src_opt.payload_type = PayloadType::Image;
  src_opt.format = FormatTag::RGB;
  src_opt.memory_policy = sima_test::legacy_input_policy::SystemMemory;
  src_opt.max_width = 96;
  src_opt.max_height = 96;
  src_opt.max_depth = 3;
  graph.add(nodes::Input(src_opt));
  // Graph::build() sends one preflight sample. Let that sample through, then force EOS when the
  // first runtime input reaches the stage.
  graph.add(nodes::Custom("identity eos-after=2"));
  graph.add(nodes::Output(OutputOptions::EveryFrame(8)));

  RunOptions run_opt;
  run_opt.advanced.copy_input = true;
  return graph.build(TensorList{seed}, run_opt);
}

simaai::neat::PullStatus pull_until_terminal(simaai::neat::Run& run, simaai::neat::Sample& sample,
                                             simaai::neat::PullError& error) {
  simaai::neat::PullStatus status = simaai::neat::PullStatus::Timeout;
  for (int attempt = 0; attempt < 5; ++attempt) {
    status = run.pull(1000, sample, &error);
    if (status == simaai::neat::PullStatus::Closed || status == simaai::neat::PullStatus::Error) {
      break;
    }
  }
  return status;
}

template <typename Call>
void require_submission_error(Call&& call, const char* code, const std::string& reason,
                              const std::string& hint = {}) {
  try {
    call();
  } catch (const simaai::neat::NeatError& e) {
    const std::string note = hint.empty() ? reason : reason + "\nHint: " + hint;
    require(e.report().error_code == code, std::string("wrong submission code: ") + e.what());
    require(e.report().repro_note == note, std::string("wrong submission note: ") + e.what());
    require(e.what() == "[" + std::string(code) + "] " + note,
            std::string("wrong submission message: ") + e.what());
    return;
  }
  throw std::runtime_error("expected NeatError: " + reason);
}

void push_error_contract(const simaai::neat::Tensor& seed) {
  using namespace simaai::neat;
  Run linear = make_async_rgb_run_with_copy_input(seed);
  const TensorList tensors{seed};
  const cv::Mat image(48, 64, CV_8UC3, cv::Scalar(20, 40, 60));
  for (bool block : {true, false}) {
    auto push = [&](auto&&... args) {
      return block ? linear.push(args...) : linear.try_push(args...);
    };
    const std::string where = block ? "Run::push" : "Run::try_push";
    require_neat_error([&] { push(TensorList{}); }, error_codes::kInputShape,
                       "[misconfig.input_shape] " + where + ": empty tensor list",
                       where + ": empty tensor list");
    require_neat_error([&] { push(Sample{}); }, error_codes::kInputShape,
                       where + ": empty sample list");
    require_neat_error([&] { push("in", Sample{}); }, error_codes::kInputShape,
                       where + "(name): empty sample list");
    require_neat_error([&] { push(std::vector<cv::Mat>{}); }, error_codes::kInputShape,
                       where + ": empty image list");
    require_neat_error([&] { push("in", std::vector<cv::Mat>{cv::Mat{}}); },
                       error_codes::kInputShape, where + "(name): empty image input at index 0");
    require_neat_error([&] { push(std::vector<cv::Mat>{image, image}); }, error_codes::kInputShape,
                       where + ": raw-image ingress requires exactly one image per inference item");
    require_neat_error([&] { push("in", tensors); }, error_codes::kPipelineShape,
                       "Run::push(name): named inputs require a graph-backed Run");
  }
  require_neat_error([&] { linear.push_holder({}); }, error_codes::kInputShape,
                     "Run::push_holder: missing holder");
  require_neat_error([&] { linear.try_push_holder({}); }, error_codes::kInputShape,
                     "Run::push_holder: missing holder");

  require(linear.push(tensors), "valid push must still succeed");
  linear.close_input();
  require(!linear.try_push(tensors), "input closure must still return false");
  require(linear.last_error() == "[runtime.push] Run::push: input is closed",
          "synthetic refusal must be push-specific");
  require(linear.pull(1000).has_value(), "accepted input must survive input closure");
  linear.close();
  require_neat_error([&] { linear.push(tensors); }, "runtime.push",
                     "[runtime.push] Run::push: stream is closed", "Run::push: stream is closed");
  require_neat_error([&] { linear.try_push(std::vector<cv::Mat>{image}); }, "runtime.push",
                     "Run::try_push: stream is closed");
  require(!linear.pull(100).has_value(), "pull on the closed Run must still return no output");

  PullError mapped;
  pipeline_internal::error_util::set_pull_error(&mapped, error_codes::kRuntimePull,
                                                "[runtime.push] Run::push: stream is closed");
  require(mapped.code == "runtime.push" &&
              mapped.message == "[runtime.push] Run::push: stream is closed",
          "a leading runtime.push code must be recognized without another prefix");

  Graph graph;
  InputOptions options;
  options.payload_type = PayloadType::Image;
  options.format = FormatTag::RGB;
  options.memory_policy = sima_test::legacy_input_policy::SystemMemory;
  options.width = 64;
  options.height = 48;
  options.depth = 3;
  graph.connect(nodes::Input("zeta", options), nodes::Output("out_zeta"));
  graph.connect(nodes::Input("alpha", options), nodes::Output("out_alpha"));
  Run named = graph.build();
  for (bool block : {true, false}) {
    auto push = [&](auto&&... args) {
      return block ? named.push(args...) : named.try_push(args...);
    };
    const std::string where = block ? "Run::push" : "Run::try_push";
    require_neat_error([&] { push("alpha", TensorList{}); }, error_codes::kInputShape,
                       where + "(name): empty tensor list");
    require_neat_error([&] { push("alpha", TensorList{seed, seed}); }, error_codes::kInputShape,
                       where + "(name): raw-image graph ingress supports exactly one tensor");
    require_neat_error([&] { push("", tensors); }, error_codes::kPipelineShape,
                       "Run::push(name): input name is empty");
    require_neat_error([&] { push("missing", tensors); }, error_codes::kPipelineShape,
                       R"(Run::push("missing"): unknown input. Available inputs: [alpha, zeta])");
    require_neat_error([&] { push(tensors); }, error_codes::kPipelineShape,
                       "no unambiguous default input; use push(name, ...). Available inputs: "
                       "[alpha, zeta]");
  }
  require_submission_error(
      [&] { named.run(tensors, 1000); }, error_codes::kPipelineShape,
      "Run::push: graph has no unambiguous default input; use push(name, ...). Available inputs: "
      "[alpha, zeta]");
  require(named.try_push("alpha", tensors), "a valid named push must still succeed");
  require(named.pull("out_alpha", 1000).has_value(), "named output must still be readable");
}

void run_submission_error_contract(const simaai::neat::Tensor& seed) {
  using namespace simaai::neat;
  Run run = make_async_rgb_run_with_copy_input(seed);
  const cv::Mat image(48, 64, CV_8UC3, cv::Scalar(20, 40, 60));
  const std::vector<cv::Mat> images{image};
  const TensorList tensors{seed};
  const Sample samples{sample_from_tensors(tensors)};
  require_submission_error([&] { run.run(std::vector<cv::Mat>{}, 1000); }, error_codes::kInputShape,
                           "Run::run: empty image list");
  require_submission_error([&] { run.run(std::vector<cv::Mat>{image, cv::Mat{}}, 1000); },
                           error_codes::kInputShape, "Run::run: empty image input at index 1");
  require_submission_error(
      [&] { run.run(std::vector<cv::Mat>{image, image}, 1000); }, error_codes::kInputShape,
      "Run::run: raw-image ingress supports exactly one cv::Mat per inference item");
  require_submission_error([&] { run.run(TensorList{}, 1000); }, error_codes::kInputShape,
                           "Run::run: empty tensor list");
  require_submission_error([&] { run.run(Sample{}, 1000); }, error_codes::kInputShape,
                           "Run::run: empty sample list");
  require(!run.run(tensors, 1000).empty(), "valid run must still deliver output");

  run.close_input();
  for (const auto& call : {std::function<void()>([&] { run.run(images, 1000); }),
                           std::function<void()>([&] { run.run(tensors, 1000); }),
                           std::function<void()>([&] { run.run(samples, 1000); })}) {
    require_submission_error(call, error_codes::kRuntimePush,
                             "Run::run: push returned false: Run::push: input is closed",
                             "queue may be full, input is closed, or stream is stopping.");
  }
  require(!run.pull(1000).has_value(), "closed input must still drain normally");
  run.close();
  require_submission_error([&] { run.run(images, 1000); }, error_codes::kRuntimePush,
                           "Run::run: stream is closed");
  require_submission_error([&] { run.run(tensors, 1000); }, error_codes::kRuntimePush,
                           "Run::push: stream is closed");
  require_submission_error([&] { run.run(samples, 1000); }, error_codes::kRuntimePush,
                           "Run::push: stream is closed");
}

void run_refusal_preserves_terminal_error(const simaai::neat::Tensor& seed) {
  using namespace simaai::neat;
  Run run = make_async_rgb_run_with_copy_input(seed);
  run.close_input();
  const auto core = run_internal::core(run);
  auto report = pipeline_internal::error_util::make_report(
      error_codes::kMediaCaps, "incompatible terminal caps", "fakesrc ! fakesink",
      "align the adjacent caps");
  const auto original = report.repro_note;
  core->set_terminal_error(NeatError("[misconfig.media_caps] " + original, std::move(report)));
  try {
    run.run(TensorList{seed}, 1000);
  } catch (const NeatError& e) {
    require(e.report().error_code == error_codes::kMediaCaps && e.report().repro_note == original &&
                e.report().pipeline_string == "fakesrc ! fakesink",
            "terminal report must not be replaced by the submission fallback");
    require(e.what() == "[misconfig.media_caps] Run::run: push returned false: " + original +
                            "\nHint: queue may be full, input is closed, or stream is stopping.",
            std::string("wrong terminal error message: ") + e.what());
    return;
  }
  throw std::runtime_error("expected the stored terminal NeatError");
}

void run_output_wait_preserves_pull_error(const simaai::neat::Tensor& seed) {
  using namespace simaai::neat;
  InputOptions input;
  input.payload_type = PayloadType::Image;
  input.format = FormatTag::RGB;
  input.memory_policy = sima_test::legacy_input_policy::SystemMemory;
  Graph graph;
  graph.add(nodes::Input(input));
  graph.add(nodes::Custom("identity drop-probability=1.0"));
  graph.add(nodes::Output());
  RunOptions options;
  options.startup_preflight = false;
  const TensorList tensors{seed};
  Run run = graph.build_seeded_internal(tensors, RunMode::Sync, options);
  try {
    run.run(tensors, 100);
  } catch (const NeatError&) {
    throw std::runtime_error("a genuine output wait must keep its original exception type");
  } catch (const std::runtime_error& error) {
    require(
        std::string_view(error.what())
            .starts_with("[runtime.pull] Run::run: timeout waiting for output (status=Timeout)"),
        std::string("wrong output-wait failure: ") + error.what());
    return;
  }
  throw std::runtime_error("a dropped frame cannot produce output");
}

void model_runner_image_submission_errors() {
  using namespace simaai::neat;
  InputOptions options;
  options.payload_type = PayloadType::Tensor;
  Model::Runner runner(Run{}, options);
  const cv::Mat image(48, 64, CV_8UC3, cv::Scalar(20, 40, 60));
  const std::vector<cv::Mat> one_image{image};
  std::string failures;
  auto expect_push_error = [&](const std::vector<cv::Mat>& inputs, const char* code,
                               const char* reason) {
    try {
      require_neat_error([&] { runner.push(inputs); }, code,
                         "[" + std::string(code) + "] " + reason, reason);
    } catch (const std::exception& e) {
      failures += "\n" + std::string(e.what());
    }
  };
  expect_push_error({}, error_codes::kInputShape, "Model::Runner::push: empty image list");
  expect_push_error(one_image, error_codes::kRuntimePush, "Model::Runner::push: stream is closed");
  expect_push_error({image, image}, error_codes::kInputShape,
                    "Model::Runner::push: expected exactly 1 ingress image inputs (ifm0), got 2");
  require(failures.empty(), run_api_case("model_runner_image_submission_errors", failures));

  require_submission_error([&] { runner.run(std::vector<cv::Mat>{}, 100); },
                           error_codes::kInputShape, "Model::Runner::run: empty image list");
  require_submission_error(
      [&] { runner.run(std::vector<cv::Mat>{image, image}, 100); }, error_codes::kInputShape,
      "Model::Runner::run: expected exactly 1 ingress image inputs (ifm0), got 2",
      "Pass exactly the expected number of inputs matching the model's ingress tensors, in order.");
  require_submission_error([&] { runner.run(one_image, 100); }, error_codes::kRuntimePush,
                           "Model::Runner::run: stream is closed");
  require(runner.pull(100).empty(), "pull on the closed Runner must still return no output");
}

} // namespace

RUN_TEST(
    "unit_run_api_matrix_test", ([] {
      using namespace simaai::neat;

      const Tensor seed = make_color_tensor(64, 48, ImageSpec::PixelFormat::RGB, 0x58);

      model_runner_image_submission_errors();
      run_submission_error_contract(seed);
      run_refusal_preserves_terminal_error(seed);
      run_output_wait_preserves_pull_error(seed);
      push_error_contract(seed);

      // Closed/default behavior.
      {
        Run closed;
        require(sima_test::throws_with([&]() { (void)closed.try_push(TensorList{seed}); },
                                       "stream is closed"),
                run_api_case("closed_try_push_tensor",
                             "Run::try_push should reject default/closed run"));
        require(
            sima_test::throws_with([&]() { (void)closed.try_push_holder({}); }, "stream is closed"),
            run_api_case("closed_try_push_holder",
                         "Run::try_push_holder should reject default/closed run"));

        Sample tmp;
        PullError err;
        const PullStatus status = closed.pull(10, tmp, &err);
        require(status == PullStatus::Closed,
                run_api_case("closed_pull_status", "Run::pull closed status mismatch"));
        require(err.code == error_codes::kRuntimePull,
                run_api_case("closed_pull_error_code",
                             "Run::pull closed status should set runtime.pull code"));
        require_contains(err.message, "closed",
                         run_api_case("closed_pull_error_msg",
                                      "Run::pull closed message should include context"));
        TensorList closed_tensors = closed.pull_tensors(10);
        require(closed_tensors.empty(),
                run_api_case("closed_pull_tensors",
                             "Run::pull_tensors should return empty on closed run"));
      }

      // A finite source that has produced all queued output ends normally. Keep the Closed
      // status while exposing the stable source-ended reason to callers.
      {
        Graph source_graph;
        source_graph.custom("videotestsrc is-live=true num-buffers=3 pattern=black",
                            InputRole::Source);
        source_graph.add(nodes::CapsRaw("RGB", 64, 48, 30, CapsMemory::SystemMemory));
        source_graph.add(nodes::Output(OutputOptions::EveryFrame(4)));
        Run source_run = source_graph.build();
        require_neat_error([&] { source_run.push(TensorList{seed}); }, error_codes::kPipelineShape,
                           "Run::push: pipeline has no Input (push not supported)");
        require_submission_error(
            [&] { source_run.run(std::vector<cv::Mat>{cv::Mat(48, 64, CV_8UC3)}, 1000); },
            error_codes::kPipelineShape, "Run::run: pipeline has no Input (push not supported)");

        Sample output;
        PullError eos_err;
        std::size_t output_count = 0;
        PullStatus source_status = PullStatus::Timeout;
        for (int attempt = 0; attempt < 4; ++attempt) {
          source_status = source_run.pull(1000, output, &eos_err);
          if (source_status != PullStatus::Ok) {
            break;
          }
          ++output_count;
        }
        require(output_count > 0,
                run_api_case("source_eos_output",
                             "finite source should produce output; status=" +
                                 std::to_string(static_cast<int>(source_status)) +
                                 " code=" + eos_err.code + " message=" + eos_err.message));
        require(source_status == PullStatus::Closed,
                run_api_case("source_eos_status", "finite source should close after its output"));
        require(eos_err.code == error_codes::kSourceEnded,
                run_api_case("source_eos_code", "normal source EOS code mismatch"));
        require_contains(eos_err.message, "end of stream",
                         run_api_case("source_eos_message", "normal EOS needs clear context"));
      }

      // Connected graphs execute a finite source in a child pipeline. Drain every source producer
      // and preserve the same source-ended closure after all queued graph outputs are consumed.
      {
        Graph source_graph;
        const auto source =
            nodes::Custom("videotestsrc is-live=true num-buffers=3 pattern=black ! "
                          "video/x-raw,format=RGB,width=64,height=48,framerate=30/1",
                          InputRole::Source);
        const auto output_a = nodes::Output("source_a", OutputOptions::EveryFrame(4));
        const auto output_b = nodes::Output("source_b", OutputOptions::EveryFrame(4));
        source_graph.connect(source, output_a);
        source_graph.connect(source, output_b);
        Run graph_run = source_graph.build();

        const auto drain_named_source = [&](std::string_view name) {
          Sample output;
          PullError err;
          std::size_t output_count = 0;
          PullStatus status = PullStatus::Timeout;
          for (int attempt = 0; attempt < 5; ++attempt) {
            status = graph_run.pull(name, 1000, output, &err);
            if (status != PullStatus::Ok) {
              break;
            }
            ++output_count;
          }
          require(output_count > 0,
                  run_api_case("graph_source_eos_output",
                               std::string(name) + " should receive finite-source output"));
          require(status == PullStatus::Closed,
                  run_api_case("graph_source_eos_status",
                               std::string(name) + " should close after queued output; status=" +
                                   std::to_string(static_cast<int>(status)) + " code=" + err.code));
          require(err.code == error_codes::kSourceEnded,
                  run_api_case("graph_source_eos_code",
                               std::string(name) + " should preserve source-ended"));
        };
        drain_named_source("source_a");
        drain_named_source("source_b");
      }

      // A push-backed pipeline that reaches EOS while its public input is still open must expose
      // the stable unexpected-EOS code. Do not infer this from input/output counts: valid
      // rate-changing pipelines may intentionally drop or duplicate buffers.
      {
        Run eos_run = make_async_drop_run(seed);
        require(eos_run.push(TensorList{seed}),
                run_api_case("unexpected_eos_push_1", "first test input should be accepted"));
        require(eos_run.push(TensorList{seed}),
                run_api_case("unexpected_eos_push_2", "second test input should be accepted"));
        const auto core = run_internal::core(eos_run);
        GstElement* pipeline = core ? core->pipeline.stream.pipeline_handle() : nullptr;
        require(pipeline && gst_element_send_event(pipeline, gst_event_new_eos()),
                run_api_case("unexpected_eos_inject", "failed to inject premature EOS"));

        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
        while (eos_run.can_push() && std::chrono::steady_clock::now() < deadline)
          std::this_thread::sleep_for(std::chrono::milliseconds(5));
        require(!eos_run.can_push() && !eos_run.try_push(TensorList{seed}),
                "EOS must close input admission before pull");
        require_contains(eos_run.last_error(), "end of stream",
                         "EOS must publish its reason before pull");
        Sample tmp;
        PullError err;
        const PullStatus status = pull_until_terminal(eos_run, tmp, err);
        require(status == PullStatus::Error,
                run_api_case("unexpected_eos_status", "premature EOS should be an error; status=" +
                                                          std::to_string(static_cast<int>(status)) +
                                                          " code=" + err.code));
        require(err.code == error_codes::kUnexpectedEos,
                run_api_case("unexpected_eos_code", "premature EOS code mismatch"));
        require(err.report.has_value() && err.report->error_code == error_codes::kUnexpectedEos,
                run_api_case("unexpected_eos_report", "premature EOS report code mismatch"));
        require_contains(err.message, "How to fix:",
                         run_api_case("unexpected_eos_action", "premature EOS needs an action"));
      }

      // A queued output survives downstream EOS. A producer blocked on the full input queue
      // wakes even when the input worker cannot drain it.
      for (bool close_input : {false, true}) {
        auto run = make_async_rgb_run_with_copy_input(seed, 1);
        auto core = run_internal::core(run);
        require(run.push(TensorList{seed}), "first input must be accepted");
        const auto output_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
        while (!core->outputs_ready && std::chrono::steady_clock::now() < output_deadline)
          std::this_thread::sleep_for(std::chrono::milliseconds(1));
        require(core->outputs_ready != 0, "first output must already be queued");
        std::future<bool> producer;
        // Pause the public input worker after dequeue, before it can submit another frame.
        std::unique_lock pause(core->latency_mu);
        require(run.push(TensorList{seed}) && run.push(TensorList{seed}),
                "one input must be in flight and one queued");
        producer = std::async(std::launch::async, [&] { return run.push(TensorList{seed}); });
        require(producer.wait_for(std::chrono::milliseconds(50)) == std::future_status::timeout,
                "producer must wait on the full queue");
        if (close_input)
          run.close_input();
        require(
            gst_element_send_event(core->pipeline.stream.pipeline_handle(), gst_event_new_eos()),
            "failed to inject downstream EOS");
        require(producer.wait_for(std::chrono::seconds(5)) == std::future_status::ready &&
                    !producer.get(),
                "closed admission must wake and reject the blocked push");
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
        while (!core->pipeline.stream.reached_eos() && std::chrono::steady_clock::now() < deadline)
          std::this_thread::sleep_for(std::chrono::milliseconds(1));
        require(core->pipeline.stream.reached_eos(), "downstream EOS must be observed");
        pause.unlock();

        require(!run.can_push() && run.can_pull(), "queued output must remain readable after EOS");
        require_contains(run.last_error(),
                         close_input ? "input is closed" : error_codes::kUnexpectedEos,
                         "input rejection must distinguish explicit closure from premature EOS");
        Sample output;
        PullError err;
        require(run.pull(1000, output, &err) == PullStatus::Ok &&
                    !tensors_from_sample(output, true).empty(),
                "pull must deliver the queued frame");
        const auto status = run.pull(1000, output, &err);
        require(close_input
                    ? status == PullStatus::Closed
                    : status == PullStatus::Error && err.code == error_codes::kUnexpectedEos,
                "only the pull after the queued frame should report terminal status");
        if (!close_input)
          require(core->stop_started && core->pipeline.in_queue.empty(),
                  "the unexpected-EOS pull must release the live Run's queued inputs");
      }

      // Once the application has closed its input, a lower output count is not evidence of a
      // failure. This simulates a cardinality-changing element that accepts an input but reaches
      // normal EOS without forwarding one output per accepted input.
      {
        Run cardinality_run = make_async_drop_run(seed);
        require(cardinality_run.push(TensorList{seed}),
                run_api_case("cardinality_eos_push", "test input should be accepted"));
        cardinality_run.close_input();

        Sample tmp;
        PullError err;
        const PullStatus status = pull_until_terminal(cardinality_run, tmp, err);
        require(status == PullStatus::Closed,
                run_api_case("cardinality_eos_status",
                             "a closed cardinality-changing pipeline should close normally; "
                             "status=" +
                                 std::to_string(static_cast<int>(status)) + " code=" + err.code));
        require(err.code != error_codes::kUnexpectedEos,
                run_api_case("cardinality_eos_code",
                             "input/output count differences must not imply unexpected EOS"));
      }

      // Application-driven EOS on a drained one-to-one push pipeline is normal closure, not a
      // finite source ending on its own.
      {
        Run push_run = sima_test::make_async_rgb_run(seed, 4, 4);
        require(push_run.push(TensorList{seed}),
                run_api_case("push_close_input", "test input should be accepted"));
        Sample output;
        PullError err;
        require(push_run.pull(1000, output, &err) == PullStatus::Ok,
                run_api_case("push_close_output", "accepted input should produce output"));
        push_run.close_input();

        const PullStatus status = push_run.pull(1000, output, &err);
        require(status == PullStatus::Closed,
                run_api_case("push_close_status", "closed push input should drain normally"));
        require(err.code == error_codes::kRuntimePull,
                run_api_case("push_close_code",
                             "application-driven EOS must not use the source-ended code"));
      }

      // An asynchronous stage error must reach the caller even if no later input is pushed.
      {
        Run run = make_async_rgb_run_with_copy_input(seed);
        require(run.push(TensorList{seed}),
                run_api_case("async_error_seed_push", "initial input should be accepted"));
        Sample output;
        PullError err;
        require(run.pull(1000, output, &err) == PullStatus::Ok,
                run_api_case("async_error_seed_pull", "initial output should be delivered"));

        const auto core = run_internal::core(run);
        GstElement* pipeline = core ? core->pipeline.stream.pipeline_handle() : nullptr;
        require(pipeline != nullptr,
                run_api_case("async_error_pipeline", "missing running pipeline"));
        GError* failure = g_error_new_literal(GST_RESOURCE_ERROR, GST_RESOURCE_ERROR_FAILED,
                                              "Asynchronous stage failed");
        GstMessage* message =
            gst_message_new_error(GST_OBJECT(pipeline), failure, "final completion failed");
        g_error_free(failure);
        require(gst_element_post_message(pipeline, message),
                run_api_case("async_error_post", "failed to post asynchronous error"));

        require(run.pull(1000, output, &err) == PullStatus::Error,
                run_api_case("async_error_without_next_input",
                             "stage failure must return Error, not keep timing out"));
        require(!err.code.empty() && !err.message.empty() && !run.last_error().empty(),
                run_api_case("async_error_details", "stage failure needs caller-visible details"));
      }

      // Active async matrix.
      {
        Run run = sima_test::make_async_rgb_run(seed, 32, 32);

        auto no_output = run.pull_tensors(120);
        require(no_output.empty(),
                run_api_case("active_pull_tensors_timeout",
                             "pull_tensors should timeout on empty output queue"));

        Sample tmp;
        PullError err;
        const PullStatus timeout_status = run.pull(120, tmp, &err);
        require(timeout_status == PullStatus::Timeout,
                run_api_case("active_pull_timeout_status", "Run::pull timeout status mismatch"));
        require(err.code == error_codes::kRuntimePull,
                run_api_case("active_pull_timeout_error_code",
                             "Run::pull timeout should set runtime.pull code"));
        require_contains(err.message, "runtime.pull",
                         run_api_case("active_pull_timeout_error_msg",
                                      "Run::pull timeout should include runtime.pull code"));
        require(run.pull_tensors(120).empty(),
                run_api_case("active_pull_tensors_timeout_repeat",
                             "Run::pull_tensors should stay empty on timeout"));

        require(run.push(TensorList{seed}),
                run_api_case("active_push_tensor", "Run::push(Tensor) should succeed"));
        auto matched = run.pull_tensors(1000);
        require(matched.size() == 1, run_api_case("active_pull_tensors_hit",
                                                  "pull_tensors should return one RGB payload"));

        require(run.push(TensorList{seed}),
                run_api_case("active_push_tensor_for_miss",
                             "Run::push(Tensor) should succeed before tag miss"));
        auto miss = run.pull_tensors(1000);
        require(miss.size() == 1, run_api_case("active_pull_tensors_second_hit",
                                               "pull_tensors should return one tensor again"));

        {
          const TensorList single_input = {seed};
          require(run.push(single_input),
                  run_api_case("active_push_tensor_list", "Run::push(TensorList) should succeed"));
          TensorList list_out = run.pull_tensors(1000);
          require(list_out.size() == 1,
                  run_api_case("active_pull_tensors",
                               "Run::pull_tensors should return one tensor for single-output run"));
          require(list_out.front().shape == seed.shape,
                  run_api_case("active_pull_tensors_shape",
                               "Run::pull_tensors should preserve tensor shape"));

          TensorList roundtrip = run.run(single_input, 1000);
          require(roundtrip.size() == 1,
                  run_api_case("active_run_tensor_list",
                               "Run::run(TensorList) should return one tensor"));
          require(roundtrip.front().dtype == seed.dtype,
                  run_api_case("active_run_tensor_list_dtype",
                               "Run::run(TensorList) should preserve tensor dtype"));
        }

        Sample copy_msg;
        copy_msg.kind = SampleKind::Tensor;
        copy_msg.tensor = seed;
        copy_msg.payload_type = PayloadType::Image;
        copy_msg.format = "RGB";
        copy_msg.attributes = {{"caméra", "entrée"}, {"image-index", "41"}, {"empty", ""}};
        struct InvalidAttribute {
          std::string key;
          std::string value;
          const char* diagnostic;
        };
        const InvalidAttribute invalid_attributes[] = {
            {std::string("bad\0key", 7), "v",
             R"(sample attribute key "bad\u0000key" contains a NUL byte)"},
            {"label", std::string("a\0b", 3),
             R"(sample attribute value for key "label" contains a NUL byte)"},
            {"bad\xffkey", "v", "sample attribute key \"bad\uFFFDkey\" is not valid UTF-8"},
            {"label", "\xff", R"(sample attribute value for key "label" is not valid UTF-8)"},
        };
        for (const auto& [key, value, diagnostic] : invalid_attributes) {
          Sample invalid = copy_msg;
          invalid.attributes[key] = value;
          require_neat_error([&] { run.push(Sample{invalid}); }, error_codes::kSampleAttributes,
                             diagnostic);
          require_neat_error([&] { run.try_push(Sample{invalid}); }, error_codes::kSampleAttributes,
                             diagnostic);
        }
        try {
          require(run.try_push(Sample{copy_msg}),
                  run_api_case("active_try_push_sample_copy",
                               "Run::try_push(Sample copy) should succeed"));
        } catch (const std::exception& e) {
          throw std::runtime_error(run_api_case("active_try_push_sample_copy_throw",
                                                std::string("unexpected throw: ") + e.what()));
        }
        auto copy_out = run.pull(1000);
        require(copy_out.has_value() && !tensors_from_sample(*copy_out, true).empty(),
                run_api_case("active_try_push_sample_copy_output",
                             "Run::try_push(Sample copy) should produce tensor output"));
        require(copy_out->attributes == copy_msg.attributes,
                run_api_case("active_try_push_sample_copy_attributes",
                             "CPU-copy input must preserve Sample attributes"));

        Sample image_msg = copy_msg;
        image_msg.kind = SampleKind::TensorSet;
        image_msg.tensor.reset();
        image_msg.tensors = {make_color_tensor(64, 48, ImageSpec::PixelFormat::RGB, 0x37)};
        image_msg.pts_ns = 123456789;
        image_msg.dts_ns = 123450000;
        image_msg.duration_ns = 33333333;
        require(run.push(image_msg), "CPU image Sample push failed");
        {
          auto input = image_msg.tensors.front().storage->map(MapMode::Write);
          std::memset(input.data, 0x91, input.size_bytes);
        }
        auto image_out = run.pull(1000);
        require(image_out.has_value(), "CPU image Sample output missing");
        require(image_out->pts_ns == image_msg.pts_ns && image_out->dts_ns == image_msg.dts_ns &&
                    image_out->duration_ns == image_msg.duration_ns,
                "CPU image snapshot must preserve Sample timing");
        require(image_out->attributes == image_msg.attributes,
                "CPU image snapshot must preserve Sample attributes");
        const auto image_tensors = tensors_from_sample(*image_out, true);
        require(image_tensors.size() == 1, "CPU image snapshot output missing tensor");
        const auto pixels = image_tensors.front().to_cv_mat_copy(ImageSpec::PixelFormat::RGB);
        require(cv::norm(pixels, cv::Mat(pixels.size(), pixels.type(), cv::Scalar::all(0x37)),
                         cv::NORM_INF) == 0,
                "CPU image snapshot must remain independent of subsequent input writes");

        const auto fill = sima_test::fill_try_push_queue_non_blocking(run, seed, 4096);
        require(fill.saw_backpressure,
                run_api_case("active_backpressure_signal",
                             "Run::try_push should eventually report backpressure"));
        require(fill.max_call_ms < 50,
                run_api_case("active_backpressure_non_blocking",
                             "Run::try_push should remain non-blocking under pressure"));

        // A full internal queue is a normal try_push() result, not a fatal
        // graph error. Drain accepted work and prove the same Run admits new
        // input afterward. This protects long-lived nonblocking egress paths
        // (for example encoded H.264 VideoSender pipelines) from being killed
        // by one transient busy result.
        require(run.last_error().empty(),
                run_api_case("active_backpressure_nonfatal_error",
                             "Run::try_push backpressure must not latch a graph error"));
        require(run.running(),
                run_api_case("active_backpressure_nonfatal_running",
                             "Run::try_push backpressure must leave the Run active"));
        bool recovered_after_backpressure = false;
        const auto recovery_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
        while (std::chrono::steady_clock::now() < recovery_deadline) {
          Sample drained;
          PullError drain_err;
          (void)run.pull(10, drained, &drain_err);
          if (run.try_push(TensorList{seed})) {
            recovered_after_backpressure = true;
            break;
          }
          std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        require(recovered_after_backpressure,
                run_api_case("active_backpressure_recovery",
                             "Run should accept input after transient try_push backpressure"));
        require(run.last_error().empty(), run_api_case("active_backpressure_recovery_error",
                                                       "recovered Run should remain error-free"));

        run.close_input();
        require(!run.try_push(TensorList{seed}),
                run_api_case("after_close_input_try_push",
                             "Run::try_push should fail after close_input"));

        run.stop();
        require(!run.try_push(TensorList{seed}),
                run_api_case("after_stop_try_push", "Run::try_push should fail after stop"));
      }

      {
        Run run = make_async_rgb_run_with_copy_input(seed);
        require(run.can_push() && run.push(TensorList{seed}), "open input should accept a frame");
        run.close_input();
        require(!run.can_push() && run.can_pull(), "queued output must survive input close");
        require(!run.push(TensorList{seed}), "closed input must refuse new frames");
        require_contains(run.last_error(), "input is closed", "late push should explain refusal");
        require(run.pull(1000).has_value(), "late push diagnostic must allow output drain");
        require(!run.pull(1000).has_value() && !run.can_pull(),
                "drained output must stop advertising more samples");
      }

      {
        // Holder-specific matrix on a fresh run.
        Run holder_run = make_async_rgb_run_with_copy_input(seed, 1);

        require(holder_run.push(TensorList{seed}),
                run_api_case("active_holder_seed_push",
                             "Run::push(TensorList) should seed holder path"));
        auto first_samples = holder_run.pull_samples(1000);
        require(
            first_samples.size() == 1,
            run_api_case("active_holder_seed_pull", "Run::pull_samples should return one sample"));
        require(holder_run.last_error().empty(),
                run_api_case("active_holder_seed_pull_last_error",
                             "Run::pull_samples drain poll should not leave a timeout error"));
        Sample drain_probe;
        PullError drain_err;
        const PullStatus drain_status = holder_run.pull(0, drain_probe, &drain_err);
        require(drain_status == PullStatus::Timeout,
                run_api_case("active_holder_zero_timeout_poll_status",
                             "Run::pull(0) should report timeout when no extra sample is queued"));
        require(drain_err.code.empty() && drain_err.message.empty(),
                run_api_case("active_holder_zero_timeout_poll_error",
                             "Run::pull(0) should behave like a benign non-blocking poll"));
        const Sample first = first_samples.front();
        const TensorList first_tensors = tensors_from_sample(first, true);
        require(!first_tensors.empty() && first_tensors.front().storage != nullptr &&
                    first_tensors.front().storage->holder != nullptr,
                run_api_case("active_holder_seed",
                             "TensorList seed path should produce a holder-backed tensor"));

        const std::shared_ptr<void> holder = first_tensors.front().storage->holder;
        try {
          require(holder_run.try_push_holder(holder),
                  run_api_case("active_try_push_holder",
                               "Run::try_push_holder should accept valid holder"));
        } catch (const std::exception& e) {
          throw std::runtime_error(run_api_case("active_try_push_holder_throw",
                                                std::string("unexpected throw: ") + e.what()));
        }
        auto pushed_holder_out = holder_run.pull(1000);
        require(pushed_holder_out.has_value() &&
                    !tensors_from_sample(*pushed_holder_out, true).empty(),
                run_api_case("active_try_push_holder_output",
                             "Run::try_push_holder should produce output"));

        require(holder_run.push_holder(holder),
                run_api_case("active_push_holder", "Run::push_holder should accept valid holder"));
        auto holder_roundtrip = holder_run.pull_samples(1000);
        require(
            holder_roundtrip.size() == 1 &&
                !tensors_from_sample(holder_roundtrip.front(), true).empty(),
            run_api_case("active_push_holder_output", "Run::push_holder should produce output"));

        holder_run.stop();
        require(
            !holder_run.try_push_holder(holder),
            run_api_case("holder_stale_after_stop", "Run::try_push_holder should fail after stop"));
      }

      // A present-but-disabled preprocess metadata template is an explicit no-op. Holder-only
      // forwarding must not treat it as a failed metadata attach.
      {
        Run disabled_meta_run = make_async_rgb_run_with_copy_input(seed, 1, true);
        require(disabled_meta_run.push(TensorList{seed}),
                run_api_case("disabled_preprocess_meta_seed_push",
                             "Run::push(TensorList) should seed disabled-meta holder path"));
        auto first_samples = disabled_meta_run.pull_samples(1000);
        require(first_samples.size() == 1,
                run_api_case("disabled_preprocess_meta_seed_pull",
                             "Run::pull_samples should return one sample"));
        const TensorList first_tensors = tensors_from_sample(first_samples.front(), true);
        require(!first_tensors.empty() && first_tensors.front().storage != nullptr &&
                    first_tensors.front().storage->holder != nullptr,
                run_api_case("disabled_preprocess_meta_holder",
                             "disabled-meta seed path should produce a holder-backed tensor"));

        try {
          require(disabled_meta_run.try_push_holder(first_tensors.front().storage->holder),
                  run_api_case("disabled_preprocess_meta_try_push_holder",
                               "disabled preprocess metadata template should be a holder no-op"));
        } catch (const std::exception& e) {
          throw std::runtime_error(
              run_api_case("disabled_preprocess_meta_try_push_holder_throw",
                           std::string("unexpected throw for disabled template: ") + e.what()));
        }
        auto holder_out = disabled_meta_run.pull(1000);
        require(holder_out.has_value() && !tensors_from_sample(*holder_out, true).empty(),
                run_api_case("disabled_preprocess_meta_try_push_holder_output",
                             "disabled-meta holder push should produce output"));
        disabled_meta_run.stop();
      }

      // Sample(holder) path on its own run to avoid holder-state coupling.
      {
        Run holder_sample_run = make_async_rgb_run_with_copy_input(seed, 1);
        require(holder_sample_run.push(TensorList{seed}),
                run_api_case("active_holder_sample_seed_push",
                             "Run::push(TensorList) should seed holder sample path"));
        auto first_samples = holder_sample_run.pull_samples(1000);
        require(first_samples.size() == 1,
                run_api_case("active_holder_sample_seed_pull",
                             "Run::pull_samples should return one sample"));
        const Sample first = first_samples.front();
        const TensorList first_tensors = tensors_from_sample(first, true);
        require(!first_tensors.empty() && first_tensors.front().storage != nullptr &&
                    first_tensors.front().storage->holder != nullptr,
                run_api_case("active_holder_sample_seed",
                             "holder sample path should produce holder-backed tensor"));

        try {
          require(holder_sample_run.try_push(Sample{first}),
                  run_api_case("active_try_push_sample_holder",
                               "Run::try_push(Sample holder) should succeed"));
        } catch (const std::exception& e) {
          throw std::runtime_error(run_api_case("active_try_push_sample_holder_throw",
                                                std::string("unexpected throw: ") + e.what()));
        }
        auto holder_sample_out = holder_sample_run.pull(1000);
        require(holder_sample_out.has_value() &&
                    !tensors_from_sample(*holder_sample_out, true).empty(),
                run_api_case("active_try_push_sample_holder_output",
                             "Run::try_push(Sample holder) should produce output"));

        require(
            sima_test::throws_with([&]() { (void)holder_sample_run.try_push_holder({}); },
                                   "missing holder"),
            run_api_case("active_null_holder", "Run::try_push_holder should reject null holder"));
        holder_sample_run.stop();
      }

      // Sync contract: run() only, no push/pull.
      {
        Graph graph;
        InputOptions src_opt;
        src_opt.payload_type = simaai::neat::PayloadType::Tensor;
        src_opt.format = simaai::neat::FormatTag::RGB;
        graph.add(nodes::Input(src_opt));
        graph.add(nodes::Output(OutputOptions::EveryFrame(16)));

        Run sync_run = graph.build_seeded_internal(TensorList{seed}, RunMode::Sync);
        require_neat_error([&] { sync_run.push(TensorList{seed}); }, "runtime.push",
                           "Run::push: push/try_push are not allowed in sync mode; use run(...)");
        require_neat_error([&] { sync_run.try_push("in", Sample{}); }, "runtime.push",
                           "Run::try_push(name): push/try_push are not allowed in sync mode");
        require(sima_test::throws_with([&]() { (void)sync_run.pull_tensors(10); },
                                       "not allowed in sync mode"),
                run_api_case("sync_pull_tensors_throws",
                             "Run::pull_tensors should throw in sync mode"));
        require(sima_test::throws_with([&]() { (void)sync_run.pull_samples(10); },
                                       "not allowed in sync mode"),
                run_api_case("sync_pull_samples_throws",
                             "Run::pull_samples should throw in sync mode"));

        TensorList sync_out = sync_run.run(TensorList{seed}, 1000);
        require(sync_out.size() == 1,
                run_api_case("sync_run_tensor_list",
                             "Run::run(TensorList) should remain the sync path"));
      }

      // Format/depth mismatch path.
      {
        Graph graph;
        InputOptions src_opt;
        src_opt.payload_type = simaai::neat::PayloadType::Image;
        src_opt.format = simaai::neat::FormatTag::RGB;
        src_opt.memory_policy = sima_test::legacy_input_policy::SystemMemory;
        src_opt.max_width = 96;
        src_opt.max_height = 96;
        src_opt.max_depth = 3;
        graph.add(nodes::Input(src_opt));
        graph.add(nodes::Output(OutputOptions::EveryFrame(32)));

        RunOptions run_opt;
        run_opt.queue_depth = 8;

        cv::Mat rgb_seed(48, 64, CV_8UC3, cv::Scalar(20, 40, 60));
        Run run = graph.build(std::vector<cv::Mat>{rgb_seed}, run_opt);

        bool threw = false;
        std::string msg;
        try {
          cv::Mat gray(48, 64, CV_8UC1, cv::Scalar(70));
          (void)run.run(std::vector<cv::Mat>{gray}, 300);
        } catch (const std::exception& e) {
          threw = true;
          msg = e.what();
        }
        run.stop();

        require(threw, run_api_case("format_depth_mismatch_throw",
                                    "Run should throw for incompatible frame depth"));
        require(!msg.empty(), run_api_case("format_depth_mismatch_error_msg",
                                           "Run should report non-empty mismatch diagnostics"));
      }

      // Empty input build path.
      {
        Graph graph;
        InputOptions src_opt;
        src_opt.payload_type = simaai::neat::PayloadType::Image;
        src_opt.format = simaai::neat::FormatTag::RGB;
        src_opt.memory_policy = sima_test::legacy_input_policy::SystemMemory;
        src_opt.max_width = 96;
        src_opt.max_height = 96;
        src_opt.max_depth = 3;
        graph.add(nodes::Input(src_opt));
        graph.add(nodes::Output(OutputOptions::EveryFrame(32)));

        RunOptions run_opt;
        run_opt.queue_depth = 8;

        require(
            sima_test::throws_with(
                [&]() {
                  cv::Mat empty;
                  (void)graph.build(std::vector<cv::Mat>{empty}, run_opt);
                },
                "empty image input at index 0"),
            run_api_case("empty_input_build", "Graph::build should reject empty cv::Mat input"));
      }
    }));
