#ifndef SIMA_NEAT_INTERNAL
#define SIMA_NEAT_INTERNAL 1
#endif
#include "nodes/common/Output.h"
#include "nodes/common/Queue.h"
#include "nodes/common/Caps.h"
#include "nodes/io/Input.h"
#include "pipeline/Graph.h"
#include "pipeline/ErrorCodes.h"
#include "pipeline/NeatError.h"
#include "pipeline/graph/internal/GraphTestHooks.h"
#include "pipeline/graph/internal/GraphBuildInternal.h"
#include "pipeline/internal/InputPolicy.h"
#include "pipeline/runtime/ExecutionGraphPlan.h"
#include "test_main.h"
#include "test_utils.h"
#include "support/legacy_input_memory_policy.h"

#include <opencv2/core.hpp>

#include <cstdlib>
#include <memory>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace {

class FakeDownstreamKindNode final : public simaai::neat::Node {
public:
  explicit FakeDownstreamKindNode(
      std::string kind,
      simaai::neat::MemoryContract memory = simaai::neat::MemoryContract::AllowEitherButReport)
      : kind_(std::move(kind)), memory_(memory) {}

  std::string kind() const override {
    return kind_;
  }
  simaai::neat::NodeCapsBehavior caps_behavior() const override {
    return simaai::neat::NodeCapsBehavior::Dynamic;
  }
  simaai::neat::MemoryContract memory_contract() const override {
    return memory_;
  }
  std::string backend_fragment(int node_index) const override {
    return "identity name=n" + std::to_string(node_index) + "_fake_downstream";
  }
  std::vector<std::string> element_names(int node_index) const override {
    return {"n" + std::to_string(node_index) + "_fake_downstream"};
  }

private:
  std::string kind_;
  simaai::neat::MemoryContract memory_;
};

class ScopedEnvVar {
public:
  ScopedEnvVar(const char* key, const std::string& value) : key_(key), had_old_(false) {
    if (const char* old = std::getenv(key_.c_str())) {
      had_old_ = true;
      old_ = old;
    }
    setenv(key_.c_str(), value.c_str(), 1);
  }

  ~ScopedEnvVar() {
    if (had_old_) {
      setenv(key_.c_str(), old_.c_str(), 1);
    } else {
      unsetenv(key_.c_str());
    }
  }

private:
  std::string key_;
  std::string old_;
  bool had_old_;
};

simaai::neat::Graph make_rgb_graph() {
  using namespace simaai::neat;

  Graph graph;
  InputOptions src_opt;
  src_opt.payload_type = simaai::neat::PayloadType::Image;
  src_opt.format = simaai::neat::FormatTag::RGB;
  src_opt.memory_policy = sima_test::legacy_input_policy::SystemMemory;
  src_opt.max_width = 96;
  src_opt.max_height = 96;
  src_opt.max_depth = 3;
  graph.add(nodes::Input(src_opt));
  graph.add(nodes::Output(OutputOptions::EveryFrame(64)));
  return graph;
}

simaai::neat::Sample tensor_to_sample(const simaai::neat::Tensor& tensor) {
  using namespace simaai::neat;
  Sample sample = sample_from_tensors(TensorList{tensor});
  sample.payload_tag = "RGB";
  sample.owned = true;
  return sample;
}

void require_tensor_outputs(const simaai::neat::TensorList& outputs, const std::string& where) {
  require(outputs.size() == 1U, where + ": expected one tensor output");
}

void require_tensor_sample_outputs(const simaai::neat::Sample& outputs, const std::string& where) {
  require(outputs.size() == 1U, where + ": expected one sample output");
  const auto& output = outputs.front();
  const bool has_single_tensor =
      (simaai::neat::sample_has_tensor_list(output) && output.tensors.size() == 1U) ||
      (output.kind == simaai::neat::SampleKind::Tensor && output.tensor.has_value());
  require(has_single_tensor, where + ": expected single-tensor sample output");
}

void check_generic_rank_four_input() {
  using namespace simaai::neat;
  const std::vector<int64_t> shape{1, 2, 3, 4};
  auto tensor = Tensor::from_vector(std::vector<float>(24, 2.0F), shape, TensorMemory::CPU);
  for (const bool envelope : {false, true}) {
    InputOptions input;
    input.payload_type = PayloadType::Tensor;
    input.memory_policy = sima_test::legacy_input_policy::SystemMemory;
    Graph graph;
    graph.add(nodes::Input(input));
    graph.custom("capsfilter caps=\"application/vnd.simaai.tensor,rank=(int)4,dim0=(int)1,"
                 "dim1=(int)2,dim2=(int)3,dim3=(int)4\"");
    graph.add(nodes::Output());
    auto sample = [&] { return sample_from_tensors(TensorList{tensor}); };
    auto run = envelope ? graph.build(sample()) : graph.build(TensorList{tensor});
    for (const bool annotated : {false, true, false}) {
      tensor.axis_semantics = annotated
                                  ? std::vector<TensorAxisSemantic>(4, TensorAxisSemantic::Unknown)
                                  : std::vector<TensorAxisSemantic>{};
      std::string error;
      require(tensor.validate(&error), "generic tensor must be valid: " + error);
      const bool received =
          envelope ? !run.run(sample(), 2000).empty() : !run.run(TensorList{tensor}, 2000).empty();
      require(received, "generic rank-four input must accept equivalent annotations");
    }
    require(envelope ? run.try_push(sample()) : run.try_push(TensorList{tensor}),
            "generic try_push must use the same rank contract");
    require(run.pull(2000).has_value(), "generic try_push output missing");
    run.close();
  }
}

} // namespace

RUN_TEST(
    "unit_graph_build_input_strategy_test", ([] {
      using namespace simaai::neat;
      using pipeline_internal::InputMemoryTarget;

      const ScopedEnvVar preflight("SIMA_INPUTSTREAM_PREFLIGHT_RUN", "1");
      check_generic_rank_four_input();

      cv::Mat mat_seed(48, 64, CV_8UC3, cv::Scalar(20, 80, 140));
      Tensor tensor_seed = make_color_tensor(64, 48, ImageSpec::PixelFormat::RGB, 0x63);
      const Sample sample_seed = tensor_to_sample(tensor_seed);

      RunOptions run_opt;
      run_opt.queue_depth = 4;
      run_opt.overflow_policy = OverflowPolicy::Block;

      for (const auto mode : {RunMode::Sync, RunMode::Async}) {
        const ScopedEnvVar owned_default("SIMA_OUTPUT_MEMORY_DEFAULT", "owned");
        auto placement_options = run_opt;
        const auto stream =
            session_build_make_stream_options(placement_options, mode, OutputPlacement::DSP);
        require(!stream.copy_output && stream.preserve_framework_output &&
                    stream.output_placement == OutputPlacement::DSP,
                "explicit CMA must retain its output despite the Auto ownership fallback");
        placement_options.output_memory = OutputMemory::Owned;
        bool rejected = false;
        try {
          (void)session_build_make_stream_options(placement_options, mode, OutputPlacement::DSP,
                                                  "features");
        } catch (const NeatError& error) {
          rejected = error.report().error_code == error_codes::kPipelineShape &&
                     std::string(error.what()).find("Output 'features'") != std::string::npos &&
                     std::string(error.what()).find("incompatible") != std::string::npos;
        }
        require(rejected, "CMA and Owned are contradictory output requirements");
      }

      for (const bool queued : {false, true}) {
        Graph graph;
        InputOptions input;
        input.payload_type = PayloadType::Tensor;
        input.memory_policy = sima_test::legacy_input_policy::SystemMemory;
        const auto source = nodes::Input("input", input);
        OutputOptions output;
        output.placement = OutputPlacement::DSP;
        auto terminal = source;
        if (queued) {
          terminal = nodes::Queue();
          graph.connect(source, terminal);
        }
        graph.connect(terminal, nodes::Output("imported", output));
        graph.connect(source, nodes::Output("other"));
        const auto tensor =
            Tensor::from_vector(std::vector<float>(16, 1.0F), {16}, TensorMemory::CPU);
        require_neat_error([&]() { (void)graph.build(TensorList{tensor}); },
                           error_codes::kPipelineShape, "Output 'imported'", "Output 'imported'");
      }

      // Sync build path parity for Mat/Tensor/Sample.
      {
        Graph graph = make_rgb_graph();

        Run run_mat =
            graph.build_seeded_internal(std::vector<cv::Mat>{mat_seed}, RunMode::Sync, run_opt);
        require_tensor_outputs(run_mat.run(std::vector<cv::Mat>{mat_seed}, 1000), "sync build mat");
        run_mat.stop();

        Run run_tensor =
            graph.build_seeded_internal(TensorList{tensor_seed}, RunMode::Sync, run_opt);
        require_tensor_outputs(run_tensor.run(TensorList{tensor_seed}, 1000), "sync build tensor");
        run_tensor.stop();

        Run run_sample = graph.build_seeded_internal(Sample{sample_seed}, RunMode::Sync, run_opt);
        require_tensor_sample_outputs(run_sample.run(Sample{sample_seed}, 1000),
                                      "sync build sample");
        run_sample.stop();
      }

      // Sync run cache parity for Mat/Tensor overloads.
      {
        Graph graph = make_rgb_graph();
        require_tensor_outputs(graph.run(std::vector<cv::Mat>{mat_seed}, run_opt),
                               "sync run mat first");
        require_tensor_outputs(graph.run(std::vector<cv::Mat>{mat_seed}, run_opt),
                               "sync run mat second");
        require_tensor_outputs(graph.run(TensorList{tensor_seed}, run_opt),
                               "sync run tensor first");
        require_tensor_outputs(graph.run(TensorList{tensor_seed}, run_opt),
                               "sync run tensor second");
      }

      // Named endpoints take the same sync run path.
      {
        Graph graph;
        graph.add(nodes::Input("in"));
        graph.add(nodes::Output("out"));
        require_tensor_outputs(graph.run(std::vector<cv::Mat>{mat_seed}, run_opt),
                               "sync run mat on named endpoints");
      }

      // Async build parity for Mat/Tensor/Sample.
      {
        Graph graph = make_rgb_graph();

        Run run_mat = graph.build(std::vector<cv::Mat>{mat_seed}, run_opt);
        require_tensor_outputs(run_mat.run(std::vector<cv::Mat>{mat_seed}, 1000),
                               "async build mat");
        run_mat.stop();

        Run run_tensor = graph.build(TensorList{tensor_seed}, run_opt);
        require_tensor_outputs(run_tensor.run(TensorList{tensor_seed}, 1000), "async build tensor");
        run_tensor.stop();

        Run run_sample = graph.build(Sample{sample_seed}, run_opt);
        require_tensor_sample_outputs(run_sample.run(Sample{sample_seed}, 1000),
                                      "async build sample");
        run_sample.stop();
      }

      {
        const InputOptions input;
        for (const auto& [consumer, target] : {
                 std::pair{"Preproc", InputMemoryTarget::Cma},
                 std::pair{"ModelFragment", InputMemoryTarget::Dms0},
             }) {
          const auto downstream = std::make_shared<FakeDownstreamKindNode>(consumer);
          const auto queued = session_test::resolve_input_memory_for_test(
              input,
              {nodes::Input(input), nodes::Queue(), nodes::Queue(QueueOptions{}), downstream});
          require(queued.allocation == target && queued.require_device_visible_input,
                  std::string("Queue must preserve the input requirement for ") + consumer);
          const auto opaque = session_test::resolve_input_memory_for_test(
              input, {nodes::Input(input), nodes::Custom("queue"), downstream});
          require(opaque.allocation == InputMemoryTarget::SystemMemory &&
                      !opaque.require_device_visible_input,
                  "An opaque fragment must stop input memory inference");
        }
      }

      // Refusals advise the memory the next stage reads, also under an explicit DMS0 policy.
      {
        InputOptions explicit_dms0;
        explicit_dms0.memory_policy = sima_test::legacy_input_policy::Dms0;
        explicit_dms0.use_simaai_pool = false;
        const InputOptions automatic;
        for (const auto& [label, options, consumer, allocation, reads] : {
                 std::tuple{"explicit DMS0 before EV74", explicit_dms0, "Preproc",
                            InputMemoryTarget::Dms0, InputMemoryTarget::Cma},
                 std::tuple{"automatic preprocessing", automatic, "Preproc", InputMemoryTarget::Cma,
                            InputMemoryTarget::Cma},
                 std::tuple{"direct model route", automatic, "ModelFragment",
                            InputMemoryTarget::Dms0, InputMemoryTarget::Dms0},
                 std::tuple{"explicit DMS0, unknown stage", explicit_dms0, "Identity",
                            InputMemoryTarget::Dms0, InputMemoryTarget::Unspecified},
             }) {
          const auto memory = session_test::resolve_input_memory_for_test(
              options, {nodes::Input(options), std::make_shared<FakeDownstreamKindNode>(consumer)});
          require(memory.allocation == allocation && memory.require_device_visible_input &&
                      memory.consumer == reads,
                  std::string(label) + ": wrong allocation or consumer memory");
        }
        // A stage that only prefers device memory, or one behind an opaque fragment, is unknown.
        const auto preference = std::make_shared<FakeDownstreamKindNode>(
            "GenericDeviceConsumer", MemoryContract::PreferDeviceZeroCopy);
        const auto preproc = std::make_shared<FakeDownstreamKindNode>("Preproc");
        for (const auto& [label, options, chain, allocation, require_device] : {
                 std::tuple{"Auto preference", automatic,
                            std::vector<std::shared_ptr<Node>>{nodes::Input(automatic), preference},
                            InputMemoryTarget::Cma, false},
                 std::tuple{"explicit DMS0, preference", explicit_dms0,
                            std::vector<std::shared_ptr<Node>>{nodes::Input(explicit_dms0),
                                                               preference},
                            InputMemoryTarget::Dms0, true},
                 std::tuple{"explicit DMS0, opaque fragment before Preproc", explicit_dms0,
                            std::vector<std::shared_ptr<Node>>{nodes::Input(explicit_dms0),
                                                               nodes::Custom("queue"), preproc},
                            InputMemoryTarget::Dms0, true},
             }) {
          const auto memory = session_test::resolve_input_memory_for_test(options, chain);
          require(memory.allocation == allocation &&
                      memory.require_device_visible_input == require_device &&
                      memory.consumer == InputMemoryTarget::Unspecified,
                  std::string(label) + ": the consumer memory must stay unknown");
        }
      }

      // Allocation preferences must not become admission requirements. Keep explicit
      // policies and the legacy pool opt-out authoritative without starting device plugins.
      {
        struct MemoryCase {
          const char* label;
          InputMemoryPolicy declared;
          bool use_pool;
          const char* downstream;
          MemoryContract contract;
          InputMemoryTarget allocation;
          bool require_device;
        };
        const MemoryCase cases[] = {
            {"Auto CPU", InputMemoryPolicy::Auto, true, "Identity",
             MemoryContract::AllowEitherButReport, InputMemoryTarget::SystemMemory, false},
            {"Auto preference", InputMemoryPolicy::Auto, true, "GenericDeviceConsumer",
             MemoryContract::PreferDeviceZeroCopy, InputMemoryTarget::Cma, false},
            {"Auto Preproc", InputMemoryPolicy::Auto, true, "Preproc",
             MemoryContract::AllowEitherButReport, InputMemoryTarget::Cma, true},
            {"Auto Quant", InputMemoryPolicy::Auto, true, "Quant",
             MemoryContract::AllowEitherButReport, InputMemoryTarget::Cma, true},
            {"Auto Tess", InputMemoryPolicy::Auto, true, "Tess",
             MemoryContract::AllowEitherButReport, InputMemoryTarget::Cma, true},
            {"Auto QuantTess", InputMemoryPolicy::Auto, true, "QuantTess",
             MemoryContract::AllowEitherButReport, InputMemoryTarget::Cma, true},
            {"Auto CastTess", InputMemoryPolicy::Auto, true, "CastTess",
             MemoryContract::AllowEitherButReport, InputMemoryTarget::Cma, true},
            {"Auto MLA", InputMemoryPolicy::Auto, true, "ModelFragment",
             MemoryContract::AllowEitherButReport, InputMemoryTarget::Dms0, true},
            {"Pool opt-out", InputMemoryPolicy::Auto, false, "Preproc",
             MemoryContract::PreferDeviceZeroCopy, InputMemoryTarget::SystemMemory, false},
            {"Explicit CPU", sima_test::legacy_input_policy::SystemMemory, true, "Preproc",
             MemoryContract::PreferDeviceZeroCopy, InputMemoryTarget::SystemMemory, false},
            {"Explicit EV74", sima_test::legacy_input_policy::Cma, false, "Identity",
             MemoryContract::AllowEitherButReport, InputMemoryTarget::Cma, true},
            {"Explicit MLA", sima_test::legacy_input_policy::Dms0, false, "Identity",
             MemoryContract::AllowEitherButReport, InputMemoryTarget::Dms0, true},
        };
        for (const auto& test : cases) {
          InputOptions options;
          options.memory_policy = test.declared;
          options.use_simaai_pool = test.use_pool;
          const InputOptions declared = options;
          const std::vector<std::shared_ptr<Node>> graph_nodes = {
              nodes::Input(declared), nullptr, std::make_shared<FakeDownstreamKindNode>("Cast"),
              std::make_shared<FakeDownstreamKindNode>(test.downstream, test.contract)};
          const auto memory = session_test::resolve_input_memory_for_test(declared, graph_nodes);
          require(memory.allocation == test.allocation,
                  std::string(test.label) + ": allocation policy mismatch");
          require(memory.require_device_visible_input == test.require_device,
                  std::string(test.label) + ": admission requirement mismatch");

          runtime::PipelineSegmentPlan segment;
          segment.nodes = graph_nodes;
          segment.input_allocation = memory.allocation;
          const auto unseeded = runtime::pipeline_segment_ingress_input(segment);
          require(unseeded && unseeded->allocation == test.allocation &&
                      unseeded->options.memory_policy == test.declared &&
                      unseeded->options.payload_type == PayloadType::Auto &&
                      unseeded->options.format.empty() && unseeded->options.width == declared.width,
                  std::string(test.label) + ": unseeded source lost policy or invented media");

          segment.input_spec.media_type = "video/x-raw";
          segment.input_spec.format = "BGR";
          segment.input_spec.width = 1280;
          segment.input_spec.height = 720;
          segment.input_complete = true;
          const auto seeded = runtime::pipeline_segment_ingress_input(segment);
          require(seeded && seeded->allocation == test.allocation &&
                      seeded->options.payload_type == PayloadType::Image &&
                      seeded->options.format.str() == "BGR" && seeded->options.width == 1280 &&
                      seeded->options.height == 720,
                  std::string(test.label) + ": seeded ingress lost allocation or source geometry");

          segment.boundary_hints.emplace();
          InputOptions hint;
          hint.payload_type = PayloadType::Tensor;
          hint.format = "FP32";
          hint.width = 300;
          hint.memory_policy = sima_test::legacy_input_policy::Dms0;
          segment.boundary_hints->ingress_inputs.push_back(hint);
          const auto hinted = runtime::pipeline_segment_ingress_input(segment);
          const auto hint_allocation =
              declared.memory_policy != InputMemoryPolicy::Auto || !declared.use_simaai_pool
                  ? test.allocation
                  : InputMemoryTarget::Dms0;
          require(hinted && hinted->allocation == hint_allocation &&
                      hinted->options.memory_policy == hint.memory_policy &&
                      hinted->options.payload_type == hint.payload_type &&
                      hinted->options.format == hint.format && hinted->options.width == hint.width,
                  std::string(test.label) + ": source policy and port metadata were conflated");

          const auto* input = dynamic_cast<const Input*>(graph_nodes.front().get());
          require(input && input->options().memory_policy == test.declared &&
                      input->options().use_simaai_pool == test.use_pool,
                  std::string(test.label) + ": source declaration changed");
        }
        const InputOptions standalone;
        const auto memory =
            session_test::resolve_input_memory_for_test(standalone, {nodes::Input(standalone)});
        require(memory.allocation == InputMemoryTarget::SystemMemory &&
                    !memory.require_device_visible_input,
                "standalone Input should not infer a device requirement");
      }

      // Per-port descriptors do not inherit a scalar segment allocation. Unknown
      // indices retain their metadata fallback, not another port's memory policy.
      {
        runtime::PipelineSegmentPlan segment;
        segment.nodes = {nodes::Input()};
        segment.input_allocation = InputMemoryTarget::Cma;
        segment.boundary_hints.emplace();
        InputOptions first;
        first.payload_type = PayloadType::Image;
        first.format = "RGB";
        first.width = 640;
        first.memory_policy = sima_test::legacy_input_policy::Dms0;
        InputOptions second = first;
        second.format = "BGR";
        second.width = 320;
        second.memory_policy = InputMemoryPolicy::Auto;
        second.use_simaai_pool = false;
        segment.boundary_hints->ingress_inputs = {first, second};
        for (std::size_t i = 0; i < 2; ++i) {
          const auto actual = runtime::pipeline_segment_ingress_input(segment, i);
          const auto& expected = segment.boundary_hints->ingress_inputs[i];
          const auto allocation =
              i == 0 ? InputMemoryTarget::Dms0 : InputMemoryTarget::SystemMemory;
          require(actual && actual->allocation == allocation &&
                      actual->options.memory_policy == expected.memory_policy &&
                      actual->options.use_simaai_pool == expected.use_simaai_pool &&
                      actual->options.format == expected.format &&
                      actual->options.width == expected.width,
                  "indexed ingress must preserve its own policy and geometry");
        }
        require(!runtime::pipeline_segment_ingress_input(segment, 2),
                "missing indexed ingress must not acquire the public source descriptor");
        segment.input_complete = true;
        segment.input_spec.media_type = "video/x-raw";
        const auto unknown = runtime::pipeline_segment_ingress_input(segment, 2);
        require(unknown && unknown->allocation == InputMemoryTarget::Unspecified,
                "unknown indexed fallback must not inherit the segment allocation");

        InputOptions explicit_source;
        explicit_source.memory_policy = sima_test::legacy_input_policy::SystemMemory;
        segment.nodes = {nodes::Input(explicit_source)};
        const auto overridden = runtime::pipeline_segment_ingress_input(segment, 1);
        require(overridden && overridden->allocation == InputMemoryTarget::SystemMemory &&
                    overridden->options.format == second.format,
                "aggregate source allocation must apply without replacing port interpretation");
        const auto unknown_explicit = runtime::pipeline_segment_ingress_input(segment, 2);
        require(unknown_explicit && unknown_explicit->allocation == InputMemoryTarget::Unspecified,
                "unknown indexed fallback must not acquire an explicit source policy");
        segment.input_edges = {0};
        const auto boundary = runtime::pipeline_segment_ingress_input(segment);
        require(boundary && boundary->allocation == InputMemoryTarget::Dms0,
                "internal Input must not override port allocation as a public source");

        segment.boundary_hints.reset();
        segment.input_complete = false;
        require(!runtime::pipeline_segment_ingress_input(segment),
                "unknown internal boundary must remain unspecified");
      }
    }));
