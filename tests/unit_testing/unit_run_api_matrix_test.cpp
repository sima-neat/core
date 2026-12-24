#ifndef SIMA_NEAT_INTERNAL
#define SIMA_NEAT_INTERNAL 1
#endif
#include "nodes/common/Caps.h"
#include "pipeline/ErrorCodes.h"
#include "pipeline/Graph.h"
#include "pipeline/runtime/RunCore.h"
#include "nodes/common/Output.h"
#include "nodes/io/Input.h"
#include "runtime_test_utils.h"
#include "test_utils.h"
#include "support/backend_selection.h"
#include "support/legacy_input_memory_policy.h"
#include "support/pull_sample.h"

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

} // namespace

RUN_TEST(
    "unit_run_api_matrix_test", ([] {
      using namespace simaai::neat;

      // On Dataflow this runs the calls of a Run whose graph is an Input and an Output. A source or
      // an element that ends or fails on its own is a GStreamer fragment here, a holder is a
      // GstBuffer, and build_seeded_internal() is internal.
      sima_test::select_backend();
      const bool gstreamer = !sima_test::on_dataflow();

      const Tensor seed = make_color_tensor(64, 48, ImageSpec::PixelFormat::RGB, 0x58);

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
        require(closed.pull(std::chrono::milliseconds(10)).status() == PullStatus::Closed,
                run_api_case("closed_pull_tensors",
                             "Run::pull(milliseconds) should report a closed run"));
      }

      // A finite source that has produced all queued output ends normally. Keep the Closed
      // status while exposing the stable source-ended reason to callers.
      if (gstreamer) {
        Graph source_graph;
        source_graph.custom("videotestsrc is-live=true num-buffers=3 pattern=black",
                            InputRole::Source);
        source_graph.add(nodes::CapsRaw("RGB", 64, 48, 30, CapsMemory::SystemMemory));
        source_graph.add(nodes::Output(OutputOptions::EveryFrame(4)));
        Run source_run = source_graph.build();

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
      if (gstreamer) {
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
      if (gstreamer) {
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
        if (!gstreamer) {
          break;
        }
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
      if (gstreamer) {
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
      if (gstreamer) {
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

        require(run.pull(std::chrono::milliseconds(120)).status() == PullStatus::Timeout,
                run_api_case("active_pull_tensors_timeout",
                             "Run::pull(milliseconds) should timeout on empty output queue"));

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
        require(run.pull(std::chrono::milliseconds(120)).status() == PullStatus::Timeout,
                run_api_case("active_pull_tensors_timeout_repeat",
                             "Run::pull(milliseconds) should stay a timeout"));

        require(run.push(TensorList{seed}),
                run_api_case("active_push_tensor", "Run::push(Tensor) should succeed"));
        auto matched = run.pull(std::chrono::milliseconds(1000)).value();
        require(matched.size() == 1,
                run_api_case("active_pull_tensors_hit", "Run::pull should return one RGB payload"));

        require(run.push(TensorList{seed}),
                run_api_case("active_push_tensor_for_miss",
                             "Run::push(Tensor) should succeed before tag miss"));
        auto miss = run.pull(std::chrono::milliseconds(1000)).value();
        require(miss.size() == 1, run_api_case("active_pull_tensors_second_hit",
                                               "Run::pull should return one tensor again"));

        {
          const TensorList single_input = {seed};
          require(run.push(single_input),
                  run_api_case("active_push_tensor_list", "Run::push(TensorList) should succeed"));
          TensorList list_out = run.pull(std::chrono::milliseconds(1000)).value();
          require(list_out.size() == 1,
                  run_api_case("active_pull_tensors",
                               "Run::pull should return one tensor for single-output run"));
          require(
              list_out.front().shape == seed.shape,
              run_api_case("active_pull_tensors_shape", "Run::pull should preserve tensor shape"));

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
        auto copy_out = sima_test::pull_sample(run, 1000);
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
        auto image_out = sima_test::pull_sample(run, 1000);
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
        require(sima_test::pull_sample(run, 1000).has_value(),
                "late push diagnostic must allow output drain");
        require(!sima_test::pull_sample(run, 1000).has_value() && !run.can_pull(),
                "drained output must stop advertising more samples");
      }

      {
        // Holder-specific matrix on a fresh run.
        Run holder_run = make_async_rgb_run_with_copy_input(seed, 1);

        require(holder_run.push(TensorList{seed}),
                run_api_case("active_holder_seed_push",
                             "Run::push(TensorList) should seed holder path"));
        auto first_sample = sima_test::pull_sample(holder_run, 1000);
        require(first_sample.has_value(),
                run_api_case("active_holder_seed_pull", "Run::pull should return one sample"));
        require(holder_run.last_error().empty(),
                run_api_case("active_holder_seed_pull_last_error",
                             "Run::pull drain poll should not leave a timeout error"));
        Sample drain_probe;
        PullError drain_err;
        const PullStatus drain_status = holder_run.pull(0, drain_probe, &drain_err);
        require(drain_status == PullStatus::Timeout,
                run_api_case("active_holder_zero_timeout_poll_status",
                             "Run::pull(0) should report timeout when no extra sample is queued"));
        require(drain_err.code.empty() && drain_err.message.empty(),
                run_api_case("active_holder_zero_timeout_poll_error",
                             "Run::pull(0) should behave like a benign non-blocking poll"));
        if (gstreamer) {
          const Sample first = *first_sample;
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
          auto pushed_holder_out = sima_test::pull_sample(holder_run, 1000);
          require(pushed_holder_out.has_value() &&
                      !tensors_from_sample(*pushed_holder_out, true).empty(),
                  run_api_case("active_try_push_holder_output",
                               "Run::try_push_holder should produce output"));

          require(
              holder_run.push_holder(holder),
              run_api_case("active_push_holder", "Run::push_holder should accept valid holder"));
          auto holder_roundtrip = sima_test::pull_sample(holder_run, 1000);
          require(
              holder_roundtrip.has_value() && !tensors_from_sample(*holder_roundtrip, true).empty(),
              run_api_case("active_push_holder_output", "Run::push_holder should produce output"));

          holder_run.stop();
          require(!holder_run.try_push_holder(holder),
                  run_api_case("holder_stale_after_stop",
                               "Run::try_push_holder should fail after stop"));
        }
      }

      // A present-but-disabled preprocess metadata template is an explicit no-op. Holder-only
      // forwarding must not treat it as a failed metadata attach.
      if (gstreamer) {
        Run disabled_meta_run = make_async_rgb_run_with_copy_input(seed, 1, true);
        require(disabled_meta_run.push(TensorList{seed}),
                run_api_case("disabled_preprocess_meta_seed_push",
                             "Run::push(TensorList) should seed disabled-meta holder path"));
        auto first_sample = sima_test::pull_sample(disabled_meta_run, 1000);
        require(first_sample.has_value(), run_api_case("disabled_preprocess_meta_seed_pull",
                                                       "Run::pull should return one sample"));
        const TensorList first_tensors = tensors_from_sample(*first_sample, true);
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
        auto holder_out = sima_test::pull_sample(disabled_meta_run, 1000);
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
        auto first_sample = sima_test::pull_sample(holder_sample_run, 1000);
        require(first_sample.has_value(), run_api_case("active_holder_sample_seed_pull",
                                                       "Run::pull should return one sample"));
        const Sample first = *first_sample;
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
        auto holder_sample_out = sima_test::pull_sample(holder_sample_run, 1000);
        require(holder_sample_out.has_value() &&
                    !tensors_from_sample(*holder_sample_out, true).empty(),
                run_api_case("active_try_push_sample_holder_output",
                             "Run::try_push(Sample holder) should produce output"));

        require(
            !gstreamer ||
                sima_test::throws_with([&]() { (void)holder_sample_run.try_push_holder({}); },
                                       "missing holder"),
            run_api_case("active_null_holder", "Run::try_push_holder should reject null holder"));
        holder_sample_run.stop();
      }

      // Sync contract: run() only, no push/pull.
      if (gstreamer) {
        Graph graph;
        InputOptions src_opt;
        src_opt.payload_type = simaai::neat::PayloadType::Tensor;
        src_opt.format = simaai::neat::FormatTag::RGB;
        graph.add(nodes::Input(src_opt));
        graph.add(nodes::Output(OutputOptions::EveryFrame(16)));

        Run sync_run = graph.build_seeded_internal(TensorList{seed}, RunMode::Sync);
        require(sima_test::throws_with([&]() { (void)sync_run.push(TensorList{seed}); },
                                       "not allowed in sync mode"),
                run_api_case("sync_push_tensor_throws", "Run::push should throw in sync mode"));
        require(
            sima_test::throws_with([&]() { (void)sync_run.try_push(TensorList{seed}); },
                                   "not allowed in sync mode"),
            run_api_case("sync_try_push_tensor_throws", "Run::try_push should throw in sync mode"));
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

      // A named Input: a push of several Samples of which one is refused leaves none of them
      // queued, and after close_input() every push answers false, whatever its size.
      {
        InputOptions src_opt;
        src_opt.payload_type = PayloadType::Tensor;
        src_opt.dtype = TensorDType::Float32;
        src_opt.shape = {4};
        Graph graph;
        graph.connect(nodes::Input("in", src_opt),
                      nodes::Output("out", OutputOptions::EveryFrame(8)));
        Run run = graph.build();
        const auto tensor = [](float value, std::int64_t size) {
          return Tensor::from_vector(std::vector<float>(static_cast<std::size_t>(size), value),
                                     {size}, TensorMemory::CPU);
        };
        const auto sample = [](const Tensor& t, std::int64_t frame_id) {
          Sample s = sample_from_tensors(TensorList{t});
          s.frame_id = frame_id;
          return s;
        };
        const Sample refused =
            make_bundle_sample({sample(tensor(1, 4), 1), sample(tensor(2, 5), 2)});
        for (const bool wait : {true, false}) {
          require(sima_test::throws_with(
                      [&] { (void)(wait ? run.push("in", refused) : run.try_push("in", refused)); },
                      "shape"),
                  run_api_case("bundle_refused", "a Sample of another shape should be refused"));
        }
        require(
            run.push("in", make_bundle_sample({sample(tensor(3, 4), 3), sample(tensor(4, 4), 4)})),
            run_api_case("bundle_pushed", "a Bundle of good Samples should be accepted"));
        for (const std::int64_t frame_id : {3, 4}) {
          Sample out;
          require(run.pull("out", 2000, out) == PullStatus::Ok && out.frame_id == frame_id,
                  run_api_case("bundle_refused_whole",
                               "no Sample of a refused Bundle should be queued; frame_id=" +
                                   std::to_string(out.frame_id)));
        }
        run.close_input();
        for (const std::int64_t size : {4, 5}) {
          const TensorList list{tensor(5, size)};
          require(!run.push("in", list) && !run.try_push("in", list) &&
                      !run.push("in", sample(list.front(), 5)) &&
                      !run.try_push("in", make_bundle_sample({sample(list.front(), 5)})),
                  run_api_case("push_after_close", "a closed input should answer false for size " +
                                                       std::to_string(size)));
        }
        require_contains(run.last_error(), "input is closed",
                         run_api_case("push_after_close", "last_error should say why"));
      }

      // Nor does it say what an Input takes that its first item says: a smaller first one may
      // follow.
      {
        InputOptions src_opt;
        src_opt.payload_type = PayloadType::Image;
        src_opt.format = FormatTag::RGB;
        src_opt.max_width = 64;
        Graph graph;
        graph.connect(nodes::Input("in", src_opt),
                      nodes::Output("out", OutputOptions::EveryFrame(8)));
        Run run = graph.build();
        const auto image = [](int width, int height) {
          return sample_from_tensors(
              TensorList{Tensor::from_cv_mat(cv::Mat(height, width, CV_8UC3, cv::Scalar::all(7)),
                                             ImageSpec::PixelFormat::RGB, TensorMemory::CPU)});
        };
        require(
            sima_test::throws_with(
                [&] { (void)run.push("in", make_bundle_sample({image(64, 48), image(97, 48)})); },
                "capacity"),
            run_api_case("bundle_refused", "an image above max_width should be refused"));
        Sample out;
        require(run.push("in", image(32, 24)) && run.pull("out", 2000, out) == PullStatus::Ok &&
                    tensors_from_sample(out, true).at(0).copy_dense_bytes_tight().size() ==
                        32U * 24U * 3U,
                run_api_case("bundle_refused_unbound", "a refused Bundle should bind no Input"));
      }
    }));
