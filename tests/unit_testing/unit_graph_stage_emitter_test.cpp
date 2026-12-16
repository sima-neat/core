#include "graph/StageExecutor.h"
#include "graph/nodes/Map.h"
#include "graph/nodes/StageNode.h"
#include "nodes/common/Caps.h"
#include "nodes/common/Output.h"
#include "nodes/io/Input.h"
#include "pipeline/ErrorCodes.h"
#include "pipeline/Graph.h"
#include "pipeline/TensorCore.h"
#include "test_main.h"
#include "test_utils.h"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <utility>
#include <vector>

// Verifies that StageExecutor can emit graph outputs while on_input() is still
// running through the public Graph -> Run path, including terminal routing,
// downstream routing, per-output queueing, and stop cancellation.
namespace {

struct StreamState {
  std::mutex mu;
  std::condition_variable cv;
  std::atomic<bool> entered{false};
  std::atomic<bool> completed{false};
  std::atomic<bool> request_stop_called{false};
  bool release = false;
};

simaai::neat::Sample make_text_sample(const std::string& port, const std::string& text) {
  simaai::neat::Sample sample =
      simaai::neat::make_tensor_sample(port, simaai::neat::Tensor::from_text(text));
  require(sample.port_name == port && sample.stream_label == port,
          "make_tensor_sample must retain the requested port");
  sample.stream_id = "stream";
  return sample;
}

std::string sample_text(const simaai::neat::Sample& sample) {
  if (sample.kind == simaai::neat::SampleKind::Tensor) {
    require(sample.tensor.has_value(), "expected tensor payload");
    return sample.tensor->to_text();
  }
  if (sample.kind == simaai::neat::SampleKind::TensorSet) {
    require(sample.tensors.size() == 1U, "expected one tensor payload");
    return sample.tensors.front().to_text();
  }
  throw std::runtime_error("expected tensor sample");
}

bool wait_until(const std::function<bool()>& pred, int timeout_ms) {
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
  while (std::chrono::steady_clock::now() < deadline) {
    if (pred()) {
      return true;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
  }
  return pred();
}

class BlockingEmitterStage final : public simaai::neat::graph::StageExecutor {
public:
  explicit BlockingEmitterStage(std::shared_ptr<StreamState> state) : state_(std::move(state)) {}

  void set_ports(const simaai::neat::graph::StagePorts& ports) override {
    out_ = ports.out_port("out");
  }

  void set_emitter(simaai::neat::graph::StageEmitter* emitter) override {
    emitter_ = emitter;
  }

  void request_stop() override {
    state_->request_stop_called.store(true, std::memory_order_release);
    {
      std::lock_guard<std::mutex> lock(state_->mu);
      state_->release = true;
    }
    state_->cv.notify_all();
  }

  void on_input(simaai::neat::graph::StageMsg&&,
                std::vector<simaai::neat::graph::StageOutMsg>& out) override {
    require(emitter_ != nullptr, "stage emitter should be installed");
    require(emitter_->emit(simaai::neat::graph::StageOutMsg{
                .out_port = out_, .sample = make_text_sample("tokens", "token-1")}),
            "stage emitter failed to route token");

    state_->entered.store(true, std::memory_order_release);
    state_->cv.notify_all();

    std::unique_lock<std::mutex> lock(state_->mu);
    state_->cv.wait(lock, [&] { return state_->release; });
    state_->completed.store(true, std::memory_order_release);

    out.push_back(simaai::neat::graph::StageOutMsg{.out_port = out_,
                                                   .sample = make_text_sample("done", "done")});
  }

private:
  std::shared_ptr<StreamState> state_;
  simaai::neat::graph::StageEmitter* emitter_ = nullptr;
  simaai::neat::graph::PortId out_ = simaai::neat::graph::kInvalidPort;
};

class PassThroughStage final : public simaai::neat::graph::StageExecutor {
public:
  explicit PassThroughStage(int delay_ms = 0) : delay_ms_(delay_ms) {}

  void set_ports(const simaai::neat::graph::StagePorts& ports) override {
    out_ = ports.out_port("out");
  }

  void on_input(simaai::neat::graph::StageMsg&& msg,
                std::vector<simaai::neat::graph::StageOutMsg>& out) override {
    if (delay_ms_ > 0) {
      std::this_thread::sleep_for(std::chrono::milliseconds(delay_ms_));
    }
    out.push_back(
        simaai::neat::graph::StageOutMsg{.out_port = out_, .sample = std::move(msg.sample)});
  }

private:
  int delay_ms_ = 0;
  simaai::neat::graph::PortId out_ = simaai::neat::graph::kInvalidPort;
};

// Emits the number of token samples its input text names, then one done sample, through two
// output ports, the way the GenAI stages answer a request.
class TokenDoneStage final : public simaai::neat::graph::StageExecutor {
public:
  void set_ports(const simaai::neat::graph::StagePorts& ports) override {
    tokens_ = ports.out_port("tokens");
    done_ = ports.out_port("done");
  }

  void set_emitter(simaai::neat::graph::StageEmitter* emitter) override {
    emitter_ = emitter;
  }

  void on_input(simaai::neat::graph::StageMsg&& msg,
                std::vector<simaai::neat::graph::StageOutMsg>&) override {
    const int count = std::stoi(sample_text(msg.sample));
    for (int i = 0; i < count; ++i) {
      if (!emitter_->emit(simaai::neat::graph::StageOutMsg{
              .out_port = tokens_,
              .sample = make_text_sample("tokens", "token-" + std::to_string(i))})) {
        return;
      }
    }
    (void)emitter_->emit(simaai::neat::graph::StageOutMsg{
        .out_port = done_, .sample = make_text_sample("done", "done")});
  }

private:
  simaai::neat::graph::StageEmitter* emitter_ = nullptr;
  simaai::neat::graph::PortId tokens_ = simaai::neat::graph::kInvalidPort;
  simaai::neat::graph::PortId done_ = simaai::neat::graph::kInvalidPort;
};

std::shared_ptr<simaai::neat::graph::Node> make_token_done_node() {
  using simaai::neat::OutputSpec;
  using simaai::neat::graph::PortDesc;
  using simaai::neat::graph::nodes::StageNode;

  StageNode::StageExecutorFactory factory = [] { return std::make_unique<TokenDoneStage>(); };
  std::vector<PortDesc> inputs = {PortDesc{.name = "in", .spec = OutputSpec{}}};
  std::vector<PortDesc> outputs = {PortDesc{.name = "tokens", .spec = OutputSpec{}},
                                   PortDesc{.name = "done", .spec = OutputSpec{}}};
  return std::make_shared<StageNode>("TokenDone", std::move(factory), std::move(inputs),
                                     std::move(outputs), "answer");
}

std::shared_ptr<simaai::neat::graph::Node>
make_blocking_emitter_node(const std::shared_ptr<StreamState>& state) {
  using simaai::neat::OutputSpec;
  using simaai::neat::graph::PortDesc;
  using simaai::neat::graph::nodes::StageNode;

  StageNode::StageExecutorFactory factory = [state] {
    return std::make_unique<BlockingEmitterStage>(state);
  };
  std::vector<PortDesc> inputs = {PortDesc{.name = "in", .spec = OutputSpec{}}};
  std::vector<PortDesc> outputs = {PortDesc{.name = "out", .spec = OutputSpec{}}};
  return std::make_shared<StageNode>("BlockingEmitter", std::move(factory), std::move(inputs),
                                     std::move(outputs), "streamer");
}

std::shared_ptr<simaai::neat::graph::Node> make_pass_node(int delay_ms = 0) {
  using simaai::neat::OutputSpec;
  using simaai::neat::graph::PortDesc;
  using simaai::neat::graph::nodes::StageNode;

  StageNode::StageExecutorFactory factory = [delay_ms] {
    return std::make_unique<PassThroughStage>(delay_ms);
  };
  std::vector<PortDesc> inputs = {PortDesc{.name = "in", .spec = OutputSpec{}}};
  std::vector<PortDesc> outputs = {PortDesc{.name = "out", .spec = OutputSpec{}}};
  return std::make_shared<StageNode>("PassThrough", std::move(factory), std::move(inputs),
                                     std::move(outputs), "sink");
}

std::size_t add_input_endpoint(simaai::neat::Graph& graph, const char* name) {
  simaai::neat::InputOptions opt;
  opt.payload_type = simaai::neat::PayloadType::Tensor;
  return graph.append_pipeline_vertex_for_internal_graph_(
      std::make_shared<simaai::neat::Input>(std::string(name), std::move(opt)));
}

std::size_t add_output_endpoint(simaai::neat::Graph& graph, const char* name) {
  return graph.append_pipeline_vertex_for_internal_graph_(
      std::make_shared<simaai::neat::Output>(std::string(name)));
}

void connect_runtime(simaai::neat::Graph& graph, std::size_t from, const char* from_port,
                     std::size_t to, const char* to_port) {
  graph.connect_runtime_port_for_internal_graph_(from, from_port, to, to_port);
}

void release_stage(const std::shared_ptr<StreamState>& state) {
  {
    std::lock_guard<std::mutex> lock(state->mu);
    state->release = true;
  }
  state->cv.notify_all();
}

} // namespace

RUN_TEST("unit_graph_stage_emitter_test", [] {
  // A finite source can finish while an asynchronous stage still owns accepted work. The graph
  // output must remain open until that stage drains and forwards every sample.
  {
    simaai::neat::Graph graph;
    const auto source = graph.append_pipeline_vertex_for_internal_graph_(
        simaai::neat::nodes::Custom("videotestsrc num-buffers=4 pattern=black ! "
                                    "video/x-raw,format=RGB,width=64,height=48,framerate=30/1",
                                    simaai::neat::InputRole::Source));
    const auto stage = graph.append_runtime_vertex_for_internal_graph_(make_pass_node(30));
    const auto output = add_output_endpoint(graph, "drained");
    connect_runtime(graph, source, "out", stage, "in");
    connect_runtime(graph, stage, "out", output, "in");

    simaai::neat::Run run = graph.build();
    simaai::neat::Sample sample;
    simaai::neat::PullError error;
    simaai::neat::PullStatus status = simaai::neat::PullStatus::Timeout;
    std::size_t outputs = 0;
    for (int attempt = 0; attempt < 5; ++attempt) {
      status = run.pull("drained", 1000, sample, &error);
      if (status != simaai::neat::PullStatus::Ok) {
        break;
      }
      ++outputs;
    }
    require(outputs == 4U, "finite source tail was dropped before async stage drain");
    require(status == simaai::neat::PullStatus::Closed,
            "finite source graph did not close after async stage drain");
    require(error.code == simaai::neat::error_codes::kSourceEnded,
            "finite source graph lost source-ended closure after async stage drain");
  }

  // The public graph ingress is also a producer. close_input() must reject later pushes, then
  // release that producer only after pushes already in flight have entered the graph so accepted
  // stage work drains before the output closes.
  {
    simaai::neat::Graph graph;
    const auto input = add_input_endpoint(graph, "in");
    const auto stage = graph.append_runtime_vertex_for_internal_graph_(make_pass_node(20));
    const auto output = add_output_endpoint(graph, "closed_input");
    connect_runtime(graph, input, "out", stage, "in");
    connect_runtime(graph, stage, "out", output, "in");

    simaai::neat::Run run = graph.build();
    for (int i = 0; i < 4; ++i) {
      require(run.push("in", make_text_sample("prompt", "queued-" + std::to_string(i))),
              "push-backed graph rejected input before close_input");
    }
    run.close_input();
    require(!run.can_push() && run.can_pull(), "closed input must still allow queued output");
    require(!run.push("in", make_text_sample("prompt", "late")),
            "push-backed graph accepted input after close_input");
    require_contains(run.last_error(), "input is closed", "late push should explain refusal");

    simaai::neat::Sample sample;
    simaai::neat::PullError error;
    for (int i = 0; i < 4; ++i) {
      require(run.pull("closed_input", 1000, sample, &error) == simaai::neat::PullStatus::Ok,
              "push-backed graph dropped accepted stage work during close_input");
      require(sample_text(sample) == "queued-" + std::to_string(i),
              "push-backed graph changed accepted stage output ordering");
    }
    require(run.pull("closed_input", 1000, sample, &error) == simaai::neat::PullStatus::Closed,
            "push-backed graph output did not close after ingress drain");
    require(error.code == simaai::neat::error_codes::kRuntimePull,
            "application-driven graph close should use runtime.pull closure");
    require(!run.can_pull(), "closed and drained output must stop advertising more samples");
  }

  // A downstream pipeline may still be lazy when application ingress closes. Completion must
  // wake a pull that is waiting for that pipeline to build so the closed sink is observed.
  {
    simaai::neat::Graph graph;
    const auto input = add_input_endpoint(graph, "lazy_input");
    const auto stage = graph.append_runtime_vertex_for_internal_graph_(make_pass_node());
    const auto lazy_pipeline =
        graph.append_pipeline_vertex_for_internal_graph_(simaai::neat::nodes::Custom("identity"));
    const auto output = add_output_endpoint(graph, "lazy_output");
    connect_runtime(graph, input, "out", stage, "in");
    connect_runtime(graph, stage, "out", lazy_pipeline, "in");
    connect_runtime(graph, lazy_pipeline, "out", output, "in");

    simaai::neat::Run run = graph.build();
    run.close_input();
    simaai::neat::Sample sample;
    simaai::neat::PullError error;
    const auto pull_started = std::chrono::steady_clock::now();
    require(run.pull("lazy_output", 100, sample, &error) == simaai::neat::PullStatus::Closed,
            "pull did not observe closure of an unbuilt downstream pipeline");
    const auto pull_elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::steady_clock::now() - pull_started);
    require(pull_elapsed < std::chrono::milliseconds(1000),
            "pull waited for the lazy pipeline build timeout after completion");
    require(error.code == simaai::neat::error_codes::kRuntimePull,
            "lazy application-driven close should use runtime.pull closure");
  }

  {
    using namespace simaai::neat;
    Graph app;
    const auto input = add_input_endpoint(app, "in");
    const auto stage =
        app.append_runtime_vertex_for_internal_graph_(graph::nodes::Map([](Sample& sample) {
          if (sample.frame_id == 2) {
            sample.attributes["label"] = std::string("a\0b", 3);
          }
        }));
    const auto pipeline = app.append_pipeline_vertex_for_internal_graph_(nodes::Custom("identity"));
    const auto output = add_output_endpoint(app, "out");
    connect_runtime(app, input, "out", stage, "in");
    connect_runtime(app, stage, "out", pipeline, "in");
    connect_runtime(app, pipeline, "out", output, "in");

    Run run = app.build();
    auto input_sample = make_text_sample("prompt", "frame");
    input_sample.frame_id = 1;
    require(run.push("in", input_sample), "warm-up push failed");
    Sample out;
    PullError error;
    require(run.pull("out", 2000, out, &error) == PullStatus::Ok, "warm-up pull failed");

    input_sample.frame_id = 2;
    require(run.push("in", input_sample), "valid input before stage mutation was rejected");
    require(run.pull("out", 2000, out, &error) == PullStatus::Error,
            "an invalid stage attribute must stop the graph");
    require(error.code == error_codes::kSampleAttributes && error.report.has_value(),
            "the graph must report the original attribute validation error");
  }

  // Closure details are per output branch. A finite source ending must not relabel a separate
  // application-pushed branch when close_input() drains that branch normally.
  {
    simaai::neat::Graph graph;
    const auto finite_source = graph.append_pipeline_vertex_for_internal_graph_(
        simaai::neat::nodes::Custom("videotestsrc num-buffers=1 pattern=black ! "
                                    "video/x-raw,format=RGB,width=64,height=48,framerate=30/1",
                                    simaai::neat::InputRole::Source));
    const auto finite_output = add_output_endpoint(graph, "finite_branch");
    connect_runtime(graph, finite_source, "out", finite_output, "in");

    const auto pushed_input = add_input_endpoint(graph, "pushed_input");
    const auto pushed_stage = graph.append_runtime_vertex_for_internal_graph_(make_pass_node(20));
    const auto pushed_output = add_output_endpoint(graph, "pushed_branch");
    connect_runtime(graph, pushed_input, "out", pushed_stage, "in");
    connect_runtime(graph, pushed_stage, "out", pushed_output, "in");

    simaai::neat::Run run = graph.build();
    require(run.push("pushed_input", make_text_sample("prompt", "application")),
            "mixed graph rejected application input");
    run.close_input();

    simaai::neat::Sample sample;
    simaai::neat::PullError finite_error;
    require(run.pull("finite_branch", 1000, sample, &finite_error) == simaai::neat::PullStatus::Ok,
            "mixed graph finite branch did not produce output");
    require(run.pull("finite_branch", 1000, sample, &finite_error) ==
                simaai::neat::PullStatus::Closed,
            "mixed graph finite branch did not close");
    require(finite_error.code == simaai::neat::error_codes::kSourceEnded,
            "mixed graph finite branch lost source-ended provenance");

    simaai::neat::PullError pushed_error;
    require(run.pull("pushed_branch", 1000, sample, &pushed_error) == simaai::neat::PullStatus::Ok,
            "mixed graph pushed branch dropped accepted output");
    require(sample_text(sample) == "application", "mixed graph pushed branch changed payload");
    require(run.pull("pushed_branch", 1000, sample, &pushed_error) ==
                simaai::neat::PullStatus::Closed,
            "mixed graph pushed branch did not close");
    require(pushed_error.code == simaai::neat::error_codes::kRuntimePull,
            "finite source incorrectly relabeled application branch closure");
  }

  {
    simaai::neat::Graph graph;
    const auto input = add_input_endpoint(graph, "in");
    const auto stage = graph.append_runtime_vertex_for_internal_graph_(make_pass_node());
    const auto output = add_output_endpoint(graph, "out");
    connect_runtime(graph, input, "out", stage, "in");
    connect_runtime(graph, stage, "out", output, "in");

    simaai::neat::Run run = graph.build();

    simaai::neat::Sample input_sample = make_text_sample("prompt", "metadata");
    input_sample.frame_id = 42;
    input_sample.pts_ns = 123456789;
    input_sample.dts_ns = 123456000;
    input_sample.duration_ns = 33333;
    input_sample.input_seq = 7;
    input_sample.orig_input_seq = 6;
    input_sample.stream_id = "camera-0";
    input_sample.stream_label = "primary";

    require(run.push("in", input_sample), "push to metadata pass-through stage failed");
    auto out = run.pull("out", 1000);
    require(out.has_value(), "metadata pass-through stage output timed out");
    require(sample_text(*out) == "metadata", "metadata pass-through payload changed");
    require(out->frame_id == input_sample.frame_id, "runtime stage lost frame_id");
    require(out->pts_ns == input_sample.pts_ns, "runtime stage lost pts_ns");
    require(out->dts_ns == input_sample.dts_ns, "runtime stage lost dts_ns");
    require(out->duration_ns == input_sample.duration_ns, "runtime stage lost duration_ns");
    require(out->input_seq == input_sample.input_seq, "runtime stage lost input_seq");
    require(out->orig_input_seq == input_sample.orig_input_seq,
            "runtime stage lost orig_input_seq");
    require(out->stream_id == input_sample.stream_id, "runtime stage lost stream_id");
    require(out->stream_label == input_sample.stream_label, "runtime stage lost stream_label");
    run.stop();
  }

  {
    simaai::neat::Graph graph;
    const auto input = add_input_endpoint(graph, "in");
    const auto output_a = add_output_endpoint(graph, "left");
    const auto output_b = add_output_endpoint(graph, "right");
    connect_runtime(graph, input, "out", output_a, "in");
    connect_runtime(graph, input, "out", output_b, "in");

    simaai::neat::Run run = graph.build();

    require(run.push("in", make_text_sample("prompt", "fanout-token")),
            "push to direct input fanout failed");
    auto left = run.pull("left", 1000);
    auto right = run.pull("right", 1000);
    require(left.has_value(), "left direct fanout output timed out");
    require(right.has_value(), "right direct fanout output timed out");
    require(sample_text(*left) == "fanout-token", "left direct fanout text changed");
    require(sample_text(*right) == "fanout-token", "right direct fanout text changed");
    run.stop();
  }

  {
    simaai::neat::Graph graph;
    const auto input = add_input_endpoint(graph, "in");
    const auto stage_a = graph.append_runtime_vertex_for_internal_graph_(make_pass_node());
    const auto stage_b = graph.append_runtime_vertex_for_internal_graph_(make_pass_node());
    const auto output_a = add_output_endpoint(graph, "stage_left");
    const auto output_b = add_output_endpoint(graph, "stage_right");
    connect_runtime(graph, input, "out", stage_a, "in");
    connect_runtime(graph, input, "out", stage_b, "in");
    connect_runtime(graph, stage_a, "out", output_a, "in");
    connect_runtime(graph, stage_b, "out", output_b, "in");

    simaai::neat::Run run = graph.build();

    require(run.push("in", make_text_sample("prompt", "stage-fanout-token")),
            "push to direct input stage fanout failed");
    auto left = run.pull("stage_left", 1000);
    auto right = run.pull("stage_right", 1000);
    require(left.has_value(), "left stage fanout output timed out");
    require(right.has_value(), "right stage fanout output timed out");
    require(sample_text(*left) == "stage-fanout-token", "left stage fanout text changed");
    require(sample_text(*right) == "stage-fanout-token", "right stage fanout text changed");
    run.stop();
  }

  {
    simaai::neat::Graph graph;
    const auto input = add_input_endpoint(graph, "in");
    const auto output_a = add_output_endpoint(graph, "seeded_left");
    const auto output_b = add_output_endpoint(graph, "seeded_right");
    connect_runtime(graph, input, "out", output_a, "in");
    connect_runtime(graph, input, "out", output_b, "in");

    simaai::neat::Run run = graph.build(make_text_sample("prompt", "seed-token"));

    require(run.push("in", make_text_sample("prompt", "live-text")),
            "push after seeded direct input build failed");
    auto left = run.pull("seeded_left", 1000);
    auto right = run.pull("seeded_right", 1000);
    require(left.has_value(), "left seeded direct fanout output timed out");
    require(right.has_value(), "right seeded direct fanout output timed out");
    require(sample_text(*left) == "live-text", "left seeded direct fanout text changed");
    require(sample_text(*right) == "live-text", "right seeded direct fanout text changed");
    run.stop();
  }

  {
    simaai::neat::Graph graph;
    auto state = std::make_shared<StreamState>();
    const auto input = add_input_endpoint(graph, "in");
    const auto streamer =
        graph.append_runtime_vertex_for_internal_graph_(make_blocking_emitter_node(state));
    const auto output = add_output_endpoint(graph, "out");
    connect_runtime(graph, input, "out", streamer, "in");
    connect_runtime(graph, streamer, "out", output, "in");

    simaai::neat::Run run = graph.build();

    require(run.push("in", make_text_sample("prompt", "go")),
            "push to terminal streaming stage failed");
    auto first = run.pull("out", 1000);
    require(first.has_value(), "live emitter output did not reach terminal sink");
    require(sample_text(*first) == "token-1", "unexpected first streamed token");
    require(wait_until([&] { return state->entered.load(std::memory_order_acquire); }, 3000),
            "stage did not enter blocking region");
    require(!state->completed.load(std::memory_order_acquire),
            "stage completed before the live token was pulled");

    release_stage(state);
    auto final = run.pull("out", 1000);
    require(final.has_value(), "final returned output did not reach terminal sink");
    require(sample_text(*final) == "done", "unexpected final output");
    run.stop();
  }

  {
    simaai::neat::Graph graph;
    auto state = std::make_shared<StreamState>();
    const auto input = add_input_endpoint(graph, "in");
    const auto streamer =
        graph.append_runtime_vertex_for_internal_graph_(make_blocking_emitter_node(state));
    const auto sink = graph.append_runtime_vertex_for_internal_graph_(make_pass_node());
    const auto output = add_output_endpoint(graph, "out");
    connect_runtime(graph, input, "out", streamer, "in");
    connect_runtime(graph, streamer, "out", sink, "in");
    connect_runtime(graph, sink, "out", output, "in");

    simaai::neat::Run run = graph.build();

    require(run.push("in", make_text_sample("prompt", "go")),
            "push to downstream streaming stage failed");
    auto first = run.pull("out", 1000);
    require(first.has_value(), "live emitter output did not reach downstream stage");
    require(sample_text(*first) == "token-1", "unexpected downstream streamed token");
    require(!state->completed.load(std::memory_order_acquire),
            "source stage completed before downstream live token was pulled");

    release_stage(state);
    auto final = run.pull("out", 1000);
    require(final.has_value(), "final returned output did not reach downstream stage");
    require(sample_text(*final) == "done", "unexpected downstream final output");
    run.stop();
  }

  {
    simaai::neat::Graph graph;
    auto state = std::make_shared<StreamState>();
    const auto input = add_input_endpoint(graph, "in");
    const auto streamer =
        graph.append_runtime_vertex_for_internal_graph_(make_blocking_emitter_node(state));
    const auto output = add_output_endpoint(graph, "out");
    connect_runtime(graph, input, "out", streamer, "in");
    connect_runtime(graph, streamer, "out", output, "in");

    simaai::neat::Run run = graph.build();

    require(run.push("in", make_text_sample("prompt", "go")),
            "push to stop streaming stage failed");
    require(wait_until([&] { return state->entered.load(std::memory_order_acquire); }, 1000),
            "stage did not enter blocking region before stop");
    run.stop();
    require(state->request_stop_called.load(std::memory_order_acquire),
            "Run::stop did not call StageExecutor::request_stop");
  }

  // Each output has its own queue. Every token emitted before done is queued by the time done
  // can be pulled, so a non-blocking drain of tokens after done returns all of them. An output
  // holds four samples by default: a token that fills the tokens output does not hold back done,
  // and the stage waits only when it emits to a full output, so nothing drops.
  {
    simaai::neat::Graph graph;
    const auto input = add_input_endpoint(graph, "prompt");
    const auto stage = graph.append_runtime_vertex_for_internal_graph_(make_token_done_node());
    const auto tokens = add_output_endpoint(graph, "tokens");
    const auto done = add_output_endpoint(graph, "done");
    connect_runtime(graph, input, "out", stage, "in");
    connect_runtime(graph, stage, "tokens", tokens, "in");
    connect_runtime(graph, stage, "done", done, "in");

    const auto options = simaai::neat::Output(std::string("tokens")).options();
    require(options.max_buffers == 4 && !options.drop,
            "a named Output no longer holds four samples without dropping");

    simaai::neat::Run run = graph.build();
    simaai::neat::Sample sample;
    simaai::neat::PullError error;

    require(run.push("prompt", make_text_sample("prompt", "4")), "push of a 4-token answer failed");
    require(run.pull("done", 1000, sample, &error) == simaai::neat::PullStatus::Ok,
            "done waited although its last token only filled the tokens output");
    for (int i = 0; i < 4; ++i) {
      require(run.pull("tokens", 0, sample, &error) == simaai::neat::PullStatus::Ok,
              "token emitted before done was not queued when done was pulled");
      require(sample_text(sample) == "token-" + std::to_string(i), "queued tokens changed order");
    }
    require(run.pull("tokens", 0, sample, &error) == simaai::neat::PullStatus::Timeout,
            "drain after done returned a token that was never emitted");

    require(run.push("prompt", make_text_sample("prompt", "5")), "push of a 5-token answer failed");
    require(run.pull("done", 200, sample, &error) == simaai::neat::PullStatus::Timeout,
            "done was pulled while a token was waiting for room in the tokens output");
    for (int i = 0; i < 5; ++i) {
      require(run.pull("tokens", 1000, sample, &error) == simaai::neat::PullStatus::Ok,
              "full tokens output dropped a token");
      require(sample_text(sample) == "token-" + std::to_string(i), "blocked tokens changed order");
    }
    require(run.pull("done", 1000, sample, &error) == simaai::neat::PullStatus::Ok,
            "5-token answer did not emit done after its tokens were read");
    require(run.pull("tokens", 0, sample, &error) == simaai::neat::PullStatus::Timeout,
            "drain after done returned a token that was never emitted");
    run.stop();
  }
});
