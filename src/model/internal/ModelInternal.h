/**
 * @file
 * @brief Internal helpers for Model (not part of the public API).
 */
#pragma once
#ifndef SIMA_NEAT_INTERNAL
#error "Internal header. Not part of the public API."
#endif

#include "model/Model.h"
#include "model/internal/RoutePlanner.h"
#include "nodes/io/Input.h"
#include "nodes/sima/internal/ResizeArgMax.h"

#include <memory>
#include <optional>
#include <string_view>
#include <utility>
#include <vector>

namespace simaai::neat {
class Node;
class Graph;
struct CompiledBoxDecodeContract;
struct PreprocOptions;
struct QuantOptions;
struct TessOptions;
struct QuantTessOptions;
struct CastTessOptions;
struct DetessOptions;
struct DetessCastOptions;
struct DetessDequantOptions;
struct DequantOptions;
} // namespace simaai::neat

namespace simaai::neat::runtime {
struct FragmentBoundaryHints;
} // namespace simaai::neat::runtime

namespace simaai::neat::pipeline_internal::sima {
struct ModelManagedRouteFlags;
} // namespace simaai::neat::pipeline_internal::sima

namespace simaai::neat::internal {

class ModelPack;
struct PreprocessPlannerResult;

struct PreprocessContractFlags {
  bool quant_needed = false;
  bool tess_needed = false;
};

struct IngressConsumerTensorIdentity {
  int logical_index = -1;
  int physical_index = -1;
  int route_slot = -1;
  int memory_index = -1;
};

enum class StageNodeKind {
  Preproc = 0,
  Quant = 1,
  Tess = 2,
  QuantTess = 3,
  CastTess = 4,
  Detess = 5,
  DetessCast = 6,
  DetessDequant = 7,
  Dequant = 8,
  BoxDecode = 9,
};

struct ModelAccess {
  static const std::optional<ClassMapWindow>& class_map_window(const Model& model);
  // The image plan of an input that Model::Options::preprocess_by_input lists; nullptr when
  // that input takes a tensor.
  static const PreprocessPlannerResult* image_ingress_plan(const Model& model,
                                                           std::size_t ingress_index);
  // The Preproc of that listed input.
  static const PreprocOptions& image_ingress_preproc(const Model& model, std::size_t ingress_index);
  // The input index when preprocess_by_input lists exactly one input of a multi-input model.
  static std::optional<std::size_t> only_image_ingress(const Model& model);
  // The preprocessing of the frame that outputs refer to: that one input's, or the model's.
  static ResolvedPreprocessPlan frame_preprocess_plan(const Model& model);
  // True when preprocess_by_input lists at least one input of a multi-input model.
  static bool has_image_ingress(const Model& model);
  // Exercise the same synthetic input construction used by seedless builds.
  static Tensor make_dummy_input(const InputOptions& options,
                                 const IngressTensorContract* contract = nullptr);
  static const class ModelPack& pack(const Model& model);
  static const class ModelPack& pack_for_sync(const Model& model);
  static void prepare_for_execution(const Model& model, bool sync);
  static std::string model_id(const Model& model);
  // Complete value identity for stage reuse; computed once when the Model is constructed.
  static const std::string& stage_cache_identity(const Model& model);
  static bool stage_cache_has_dynamic_boxdecode_geometry(const Model& model);
  // The original image size a runner of this Model is fixed to: the inputs' published
  // preprocess size when the route ends in a Segment Anything BoxDecode, whose masks have
  // that size. nullopt for any other route, or when no input publishes the size.
  static std::optional<std::pair<int, int>> fixed_boxdecode_original_size(const Model& model,
                                                                          const TensorList& inputs);
  static std::string source_path(const Model& model);
  static Run& run(Model::Runner& runner);
  static const Run& run(const Model::Runner& runner);
  // Refuse a TensorList whose size differs from the Runner's ingress count.
  static void check_tensor_count(Model::Runner& runner);
  static Model::Runner build_benchmark_runner(Model& model, const TensorList& inputs,
                                              const RunOptions& run_options,
                                              const Model::Options& model_options);
  // Reject caller inputs that do not match the model ingress contract, before any build.
  static void check_inputs(const Model& model, const TensorList& inputs, const char* where);
  static Model::Options options(const Model& model);
  static Model clone_with_options(const Model& model, const Model::Options& opt);
  static PostRouteStageKind resolved_post_kind(const Model& model);
  static bool uses_direct_mla_public_output_boundary(const Model& model);
  static PreprocessContractFlags preprocess_contract_flags(const Model& model);
  static pipeline_internal::sima::ModelManagedRouteFlags
  model_managed_route_flags(const Model& model);
  static bool has_model_managed_stage(const Model& model, StageNodeKind kind);
  static void require_model_managed_stage(const Model& model, StageNodeKind kind,
                                          const char* caller);
  static PreprocOptions build_preprocess_stage_options(const Model& model, bool sync);
  static QuantOptions build_quant_stage_options(const Model& model, bool sync);
  static TessOptions build_tess_stage_options(const Model& model, bool sync);
  static QuantTessOptions build_quanttess_stage_options(const Model& model, bool sync);
  static CastTessOptions build_casttess_stage_options(const Model& model, bool sync);
  static DetessOptions build_detess_stage_options(const Model& model, bool sync);
  static DetessCastOptions build_detesscast_stage_options(const Model& model, bool sync);
  static DetessDequantOptions build_detessdequant_stage_options(const Model& model, bool sync);
  static DequantOptions build_dequant_stage_options(const Model& model, bool sync);
  static void validate_requested_boxdecode_contract_type(BoxDecodeType contract_type,
                                                         BoxDecodeType requested_type,
                                                         std::string_view context);
  static CompiledBoxDecodeContract build_boxdecode_stage_contract(const Model& model, bool sync);
  static std::vector<std::shared_ptr<Node>> build_public_preprocess_nodes(const Model& model);
  static std::vector<std::shared_ptr<Node>> build_public_inference_nodes(const Model& model);
  static std::vector<std::shared_ptr<Node>> build_public_postprocess_nodes(const Model& model);
  static std::vector<std::shared_ptr<Node>>
  build_public_route_nodes(const Model& model, Model::RouteOptions opt,
                           bool externalize_preprocess = false);
  static std::vector<std::shared_ptr<Node>> build_public_stage_fragment_nodes(const Model& model,
                                                                              Model::Stage stage);
  static simaai::neat::Graph build_stage_graph_fragment(const Model& model, Model::Stage stage);
  static std::vector<std::shared_ptr<Node>> rebuild_preprocess_route_nodes(const Model& model,
                                                                           bool sync);
  static std::vector<std::shared_ptr<Node>> build_preprocess_nodes(const Model& model, bool sync);
  static std::vector<std::shared_ptr<Node>>
  build_preprocess_nodes_for_input(const Model& model, const InputOptions& input, bool sync);
  static std::vector<std::shared_ptr<Node>> build_infer_nodes(const Model& model, bool sync);
  static std::vector<std::shared_ptr<Node>> build_postprocess_nodes(const Model& model, bool sync);
  static simaai::neat::Graph
  build_graph_fragment(const Model& model, Model::RouteOptions opt,
                       simaai::neat::runtime::FragmentBoundaryHints* hints = nullptr);
  static void configure_session_input_route(simaai::neat::Graph& session, const Model& model,
                                            const Model::RouteOptions& opt);
};

BenchmarkReport run_benchmark(Model& model, const BenchmarkOptions& options);

// Pure ingress admission checks behind ModelAccess::check_inputs, shared with contract tests.
// An image route takes one tensor carrying explicit image format metadata; a tensor route
// takes one tensor per ingress contract with matching media, format, and HxWxC. Each tensor
// must also pass the storage and layout checks run() applies on push.
void check_model_image_inputs(const TensorList& inputs,
                              const std::vector<IngressTensorContract>& ingress_contracts,
                              const char* where);
void check_model_tensor_inputs(const TensorList& inputs,
                               const std::vector<IngressTensorContract>& ingress_contracts,
                               const char* where);

// Pure admission check shared by synthetic input construction and contract tests.
void validate_synthetic_benchmark_image_format(const TensorSpec& spec);

// Pure check behind Model::Options::semantic_segmentation, shared with contract tests. Throws
// std::invalid_argument unless the class-map decode can replace the route's postprocess: the
// route must have one that only dequantizes or casts, the terminal policy must not stop before
// it, decode_type must be unset, and the output size must be set in full or left at 0.
void validate_semantic_segmentation(const Model::Options& options, const SessionRoutePlan& route,
                                    bool stops_before_postprocess);

std::optional<ClassMapWindow>
semantic_segmentation_window(const Model::SemanticSegmentationOptions& seg,
                             const PreprocessPlannerResult& plan);

/// Project the latency window (`latency_batches` pulled outputs), the throughput window
/// (`throughput_batches` pulled outputs), and Sentinel telemetry into the public benchmark report.
/// `num_samples` is the requested inference count that `energy_joules` is normalized to.
BenchmarkReport build_benchmark_report_from_measurements(const MeasureReport& latency_report,
                                                         const MeasureReport& throughput_report,
                                                         int num_samples, int latency_batches,
                                                         int throughput_batches,
                                                         Telemetry telemetry);

TensorSpec resolve_benchmark_input_spec(TensorSpec spec, const ResolvedPreprocessPlan& plan,
                                        const BenchmarkOptions& options);

// input_specs() with every image size filled in, one per synthetic benchmark input.
std::vector<TensorSpec> synthetic_benchmark_input_specs(const Model& model,
                                                        const BenchmarkOptions& options);

// A provided source image supplies its own geometry; reject an original size that disagrees.
void require_provided_source_geometry(const Tensor& tensor, const ResolvedPreprocessPlan& plan,
                                      const BenchmarkOptions& options);

PreprocessRuntimeMeta resolve_benchmark_preprocess_meta(const Tensor& tensor,
                                                        const ResolvedPreprocessPlan& plan,
                                                        const PreprocessContractFlags& flags,
                                                        const BenchmarkOptions& options);

// Segment Anything decoder inputs carry the model's encoder geometry: MobileSAM's top-left
// letterbox on 1024, a stretch to 1024 (EdgeTAM, EfficientSAM) or 1008 (EfficientSAM3).
PreprocessRuntimeMeta sam_benchmark_preprocess_meta(BoxDecodeType decode_type, int source_width,
                                                    int source_height);

// Internal serializer shared with cache-compatibility regression tests. Advanced execution
// overlays are resolved before serialization; diagnostic verbosity is intentionally excluded.
std::string model_stage_options_cache_identity(const Model::Options& options);
std::string model_options_json_for_graph_io(const Model::Options& options);

Model::Options benchmark_build_model_options(const Model::Options& model_options);

Tensor remap_tensor_to_consumer_identity(Tensor tensor,
                                         const IngressConsumerTensorIdentity& identity);
Sample remap_sample_to_consumer_identity(Sample sample,
                                         const IngressConsumerTensorIdentity& identity);
TensorList materialize_joined_ingress_tensors(
    const TensorList& tensors,
    const std::vector<IngressConsumerTensorIdentity>& consumer_identities,
    const std::string& segment_name, const char* where);
Tensor materialize_dense_ingress_tail(Tensor tensor, std::size_t required_storage_bytes,
                                      int batch_size = 1);

} // namespace simaai::neat::internal
