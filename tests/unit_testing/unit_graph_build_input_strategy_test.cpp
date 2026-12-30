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
#include <cstring>
#include <memory>
#include <string>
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

      // A reserved Bundle is not empty() but has no payload: Graph::build and Graph::run refuse
      // it before reading its first field, on a linear graph and on a fan-out of the Input.
      for (const bool fan_out : {false, true}) {
        Graph graph;
        InputOptions input;
        input.payload_type = PayloadType::Tensor;
        input.memory_policy = sima_test::legacy_input_policy::SystemMemory;
        const auto source = nodes::Input("input", input);
        graph.connect(source, nodes::Output("first"));
        if (fan_out)
          graph.connect(source, nodes::Output("second"));
        Sample reserved;
        reserved.reserve(1);
        require(!reserved.empty() && reserved.size() == 0U,
                "a reserved Bundle is not empty() but holds no payload");
        require_neat_error([&]() { (void)graph.build(reserved); }, error_codes::kInputShape,
                           "Graph::build(inputs): empty sample list");
        require_neat_error([&]() { (void)graph.run(reserved); }, error_codes::kInputShape,
                           "Graph::run(inputs): empty sample list");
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

      // Sync run cache parity for Mat/Tensor/Sample overloads.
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
        require_tensor_sample_outputs(graph.run(Sample{sample_seed}, run_opt),
                                      "sync run sample first");
        require_tensor_sample_outputs(graph.run(Sample{sample_seed}, run_opt),
                                      "sync run sample second");
      }

      // Sync run keeps a Bundle item whole: a batch of one Bundle returns that Bundle, with
      // every field and port name, as Run::run does, for one field as for several (#1907).
      using Fields = std::vector<std::pair<std::string, float>>;
      for (const Fields& expected :
           {Fields{{"left", 1.0F}, {"right", 2.0F}}, Fields{{"left", 1.0F}}}) {
        InputOptions input;
        input.payload_type = PayloadType::Tensor;
        input.format = FormatTag::FP32;
        input.memory_policy = sima_test::legacy_input_policy::SystemMemory;
        input.width = 64;
        input.height = 48;
        input.depth = 3;
        Graph graph;
        graph.add(nodes::Input(input));
        graph.add(nodes::Output());
        Sample bundle = make_bundle_sample({});
        for (const auto& [port, value] : expected) {
          auto tensor = Tensor::from_vector(std::vector<float>(48 * 64 * 3, value), {48, 64, 3},
                                            TensorMemory::CPU);
          tensor.layout = TensorLayout::HWC;
          bundle.fields.push_back(make_tensor_sample(port, std::move(tensor)));
        }
        Sample batch;
        batch.push_back(std::move(bundle));
        for (const char* call : {"first", "second"}) {
          const std::string where =
              "sync run " + std::to_string(expected.size()) + "-field bundle " + call;
          const Sample out = graph.run(batch, run_opt);
          require(out.kind == SampleKind::Bundle && out.fields.size() == expected.size(),
                  where + ": expected the whole Bundle");
          for (std::size_t i = 0; i < expected.size(); ++i) {
            const auto tensors = tensors_from_sample(out.fields[i]);
            require(tensors.size() == 1U, where + ": expected one tensor per field");
            const auto bytes = tensors.front().copy_dense_bytes_tight();
            float value = 0.0F;
            require(bytes.size() >= sizeof(value), where + ": empty field tensor");
            std::memcpy(&value, bytes.data(), sizeof(value));
            require(out.fields[i].port_name == expected[i].first && value == expected[i].second,
                    where + ": field " + std::to_string(i) + " lost its port name or value");
          }
        }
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
            // Ahead of EV74 preprocessing too: its refusals then advise DSP memory first.
            {"Explicit MLA before Preproc", sima_test::legacy_input_policy::Dms0, true, "Preproc",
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
