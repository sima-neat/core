/**
 * @file
 * @ingroup model
 * @brief ModelPack: load model packs and expose pipeline fragments/stages (internal).
 */
#pragma once

#include "nodes/io/Input.h"
#include "pipeline/internal/sima/MpkContract.h"
#include "pipeline/internal/sima/RouteGraph.h"
#include "pipeline/internal/sima/static_contract/ModelExecutionPlan.h"
#include "pipeline/internal/sima/static_contract/PhysicalExecutionPlan.h"
#include "pipeline/internal/DmabufEligibility.h"
#include "pipeline/internal/sima/static_contract/MpkDecoder.h"
#include "pipeline/internal/sima/MlaStaticContractExtractor.h"
#include "pipeline/internal/sima/BoxDecodeStaticContractExtractor.h"
#include "pipeline/internal/sima/stagesemantics/ProcessCvuStageSemantics.h"
#ifdef SIMA_NEAT_INTERNAL
#include "model/internal/ModelRouteRetarget.h"
#endif

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <iosfwd>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace cv {
class Mat;
}

namespace simaai::neat {
struct ContractCompileInput;
}

namespace simaai::neat::internal {

// A unique extraction directory whose held lock identifies its owner across PID namespaces.
class ModelPackProcessRoot {
public:
  static bool prepare_base(const std::filesystem::path& base, bool collect_stale,
                           std::string* reason = nullptr);
  explicit ModelPackProcessRoot(const std::filesystem::path& base);
  ~ModelPackProcessRoot();
  ModelPackProcessRoot(const ModelPackProcessRoot&) = delete;
  ModelPackProcessRoot& operator=(const ModelPackProcessRoot&) = delete;

  const std::filesystem::path& path() const {
    return path_;
  }
  void preserve();

private:
  std::filesystem::path path_;
  int lock_fd_ = -1;
  bool preserved_ = false;
};

/// NVMe model-store candidates parsed from `/proc/mounts` content, in file order. Separated from
/// the file read so the mount-option filtering is testable without a real NVMe device.
std::vector<std::string> nvme_model_bases_from_mounts(std::istream& mounts);

/// Device class backing `path`, for load diagnostics: "NVMe", "eMMC", or the `/proc/mounts` device
/// name when it is neither. Names the runtime package path, not where inference runs.
std::string modelpack_storage_label(const std::string& path);

struct ModelFragmentCompileContext;
struct ModelFragmentPlanSource {
  pipeline_internal::sima::static_contract::ModelExecutionPlan execution;
  pipeline_internal::sima::static_contract::PhysicalExecutionPlan physical;
  std::optional<pipeline_internal::sima::MpkContract> mpk;
  std::string digest;
};

// Build-local provenance for selected invocations. Storage is finalized once
// into the stage-local FrameLayouts; this table holds no cached placement.
struct ModelStorageScopes {
  struct StageOrigin {
    std::size_t compile_stage_index = 0;
    std::vector<pipeline_internal::sima::static_contract::PhysicalCommandId> commands;
  };
  struct Scope {
    std::shared_ptr<const ModelFragmentPlanSource> source;
    std::vector<StageOrigin> stages;
    std::vector<pipeline_internal::sima::static_contract::ValueId> imported_inputs;
    std::vector<pipeline_internal::sima::static_contract::ValueId> published_outputs;
    std::vector<pipeline_internal::sima::static_contract::ValueId> detached_roots;
  };
  std::vector<Scope> scopes;
};
std::shared_ptr<const ModelFragmentCompileContext>
make_model_fragment_semantic_context(const std::vector<std::shared_ptr<Node>>& nodes);

std::shared_ptr<const ModelStorageScopes>
make_model_storage_scopes(const std::vector<std::shared_ptr<Node>>& nodes,
                          const std::vector<CompiledNodeContract>& contracts,
                          std::span<const std::size_t> node_contract_indices);
std::shared_ptr<const ModelStorageScopes>
append_model_storage_scopes(const std::shared_ptr<const ModelStorageScopes>& destination,
                            const std::shared_ptr<const ModelStorageScopes>& source,
                            std::size_t compile_stage_offset);

enum class PipelineType : std::uint8_t { Preproc, Quant, Tess, QuantTess, CastTess, Cast };

enum class ModelStage { Preprocess, MlaOnly, Postprocess, Full };

enum class ExecutionStageKind : std::uint8_t {
  Unknown = 0,
  Preproc,
  Quant,
  Tess,
  QuantTess,
  CastTess,
  Mla,
  HostTvm,
  Detess,
  DetessCast,
  DetessDequant,
  Dequant,
  BoxDecode,
  Cast,
};

struct InferenceTerminalPolicy {
  bool mla_only = false;
  std::optional<std::size_t> last_stage_index;
  std::optional<std::string> last_stage_name;
  std::optional<std::string> last_plugin_id;
  std::optional<std::string> last_processor;
};

struct ExecutionStage {
  std::size_t order_index = 0U;
  std::optional<pipeline_internal::sima::static_contract::OpId> execution_op_id;
  // A compatibility stage can render several bounded physical submissions as
  // one ProcessCVU element.  The ordered semantic origins author its complete
  // typed member list; command ids retain the exact 32+remainder submission
  // proof for diagnostics and later native executor adoption.
  std::vector<pipeline_internal::sima::static_contract::OpId> execution_op_ids;
  std::vector<pipeline_internal::sima::static_contract::PhysicalCommandId> physical_command_ids;
  std::optional<pipeline_internal::sima::static_contract::PhysicalCohortId> physical_cohort_id;
  std::optional<std::size_t> mpk_plugin_index;
  std::string stage_name;
  std::string factory_name;
  std::string plugin_id;
  std::string processor;
  std::string kernel;
  ExecutionStageKind kind = ExecutionStageKind::Unknown;
};

struct ExecutionPlan {
  std::vector<ExecutionStage> pre;
  std::vector<ExecutionStage> infer;
  std::vector<ExecutionStage> post;
};

// Select the same terminal route as inference, retaining exact MPK identities.
std::vector<std::size_t> select_mla_profile_plugins(const std::vector<ExecutionStage>& stages,
                                                    const InferenceTerminalPolicy& policy);

struct ModelFragment {
  std::string gst;
  std::vector<std::string> elements;
  struct StageFacts {
    std::string stage_name;
    std::size_t stage_order = 0U;
    std::optional<CompiledProcessCvuContract> processcvu_contract;
    std::optional<bool> processcvu_preproc_single_output_handoff;
    std::optional<CompiledMlaContract> mla_compiled;
    std::optional<CompiledBoxDecodeContract> boxdecode_compiled;
    std::optional<CompiledDequantContract> dequant_compiled;
    std::optional<CompiledTransportContract> transport_compiled;
    std::vector<std::pair<std::string, std::string>> fragment_properties;
  };
  std::vector<StageFacts> stage_facts;
};

// Owning read-only view of the exact selected fragments. Entries remain aligned
// with the queried nodes; a non-fragment node has an empty entry. This preserves
// the distinction between an ingress MLA and a transform before an internal MLA.
struct SelectedModelFragmentStageFacts {
  std::vector<std::span<const ModelFragment::StageFacts>> stage_facts;

private:
  std::shared_ptr<const ModelFragmentCompileContext> context_;
  std::vector<std::shared_ptr<Node>> nodes_;
  friend std::optional<SelectedModelFragmentStageFacts>
  selected_model_fragment_stage_facts(const std::vector<std::shared_ptr<Node>>& nodes,
                                      std::string* error);
};

// Reuses immutable selected-route metadata. It never invokes
// NodeContractProvider, applies contracts, or prepares a native executable.
// A successful result can contain no fragments; nullopt denotes a projection error.
std::optional<SelectedModelFragmentStageFacts>
selected_model_fragment_stage_facts(const std::vector<std::shared_ptr<Node>>& nodes,
                                    std::string* error = nullptr);

/**
 * @brief Load model packs and expose stage fragments as reusable node lists.
 */
class ModelPack {
public:
  explicit ModelPack(const std::string& tar_gz);
  ModelPack(const std::string& tar_gz, const std::string& media_type, const std::string& format,
            int depth, int max_width = 0, int max_height = 0, int max_depth = 0,
            bool normalize = false, std::vector<float> mean = {}, std::vector<float> stddev = {},
            PipelineType requested_pipeline_type = PipelineType::Preproc,
            const std::string& upstream_name = "decoder", int num_buffers_cvu = 4,
            int num_buffers_mla = 4, int queue_max_buffers = 0, int64_t queue_max_time_ns = -1,
            const std::string& queue_leaky = {}, const std::string& name_suffix = {},
            const InferenceTerminalPolicy& terminal_policy = {},
            bool cleanup_extracted_model_data = true);
#if defined(SIMA_WITH_OPENCV)
  ModelPack(const std::string& tar_gz, const cv::Mat& mat, int max_width = 0, int max_height = 0,
            int max_depth = 0, bool normalize = false, std::vector<float> mean = {},
            std::vector<float> stddev = {},
            PipelineType requested_pipeline_type = PipelineType::Preproc,
            const std::string& upstream_name = "decoder", int num_buffers_cvu = 4,
            int num_buffers_mla = 4, int queue_max_buffers = 0, int64_t queue_max_time_ns = -1,
            const std::string& queue_leaky = {}, const std::string& name_suffix = {},
            const InferenceTerminalPolicy& terminal_policy = {},
            bool cleanup_extracted_model_data = true);
#endif

  const std::string& etc_dir() const {
    return etc_dir_;
  }
  const std::string& logical_package_name() const {
    return logical_package_name_;
  }
  const std::optional<simaai::neat::pipeline_internal::sima::MpkContract>& mpk_contract() const {
    return mpk_contract_;
  }
  const simaai::neat::pipeline_internal::sima::RouteGraph& route_graph() const;
  PipelineType pipeline_type() const {
    return pipeline_type_;
  }
  std::string find_config_path_by_plugin(const std::string& plugin_id) const;
  std::string find_config_path_by_processor(const std::string& processor) const;

  // Descriptive MPK projection; independent of physical execution admission.
  ExecutionPlan semantic_execution_plan() const;
  const pipeline_internal::sima::MpkPluginIoContract* semantic_boxdecode_terminal() const;
  // Executable projection; backed by immutable admitted physical execution facts.
  ExecutionPlan execution_plan() const;
  // Exact MPK identities in the resolved inference prefix, for offline diagnostics.
  std::vector<std::size_t> mla_profile_plugin_indices() const;
  // Default naming is descriptive; explicit terminal selectors admit the executable plan.
  std::string infer_output_name() const;
  std::vector<ModelFragment::StageFacts> stage_facts_for_model_stage(ModelStage stage) const;
  ModelFragment fragment(ModelStage stage) const;
  std::string backend_fragment(ModelStage stage) const;
  std::vector<std::shared_ptr<simaai::neat::Node>> to_nodes(ModelStage stage) const;

  // Infer block derived from the typed MPK execution plan.
  std::vector<std::shared_ptr<simaai::neat::Node>>
  infer_block(const std::string& upstream_name = {},
              std::shared_ptr<const ModelLineageBinding> model_lineage = nullptr,
              bool absorb_model_managed_preproc = false) const;
  // With input_name, projects the Preproc of that input of a multi-input model; the input
  // must be listed in set_isolated_ingress_inputs().
  CompiledProcessCvuContract
  project_model_managed_preproc_contract(const PreprocOptions& options,
                                         const std::string& input_name = {}) const;
  // Lowers the ingress transforms of these public inputs into their own commands, apart from
  // the fused transforms of the other inputs. Set before the execution plan is prepared.
  void set_isolated_ingress_inputs(std::vector<std::string> input_names);
  const std::vector<std::string>& isolated_ingress_inputs() const {
    return isolated_ingress_inputs_;
  }
  // Resolve and validate the physical DMA-BUF execution contract. Descriptive
  // model APIs intentionally stay semantic-only until this boundary is crossed.
  void prepare_for_execution() const;
  std::string apply_name_suffix(const std::string& base) const;
  bool has_terminal_policy() const;

  int num_buffers_cvu() const {
    return options_.num_buffers_cvu;
  }
  int num_buffers_mla() const {
    return options_.num_buffers_mla;
  }

  simaai::neat::InputOptions input_appsrc_options(bool tensor_mode) const;

  const pipeline_internal::DmabufEligibilityReport& execution_admission() const {
    prepare_for_execution();
    return execution_admission_;
  }

  const std::string& model_source_digest() const {
    prepare_for_execution();
    return dmabuf_fragment_source_->digest;
  }

  std::shared_ptr<const ModelFragmentPlanSource> fragment_plan_source() const {
    prepare_for_execution();
    return dmabuf_fragment_source_;
  }

  ModelPack clone_with_buffers(int num_buffers_cvu, int num_buffers_mla) const;
  ModelPack clone_with_overrides(const std::string& upstream_name,
                                 const std::string& name_suffix) const;
  void set_model_managed_stage_facts(
      std::optional<pipeline_internal::sima::ModelManagedRouteFlags> model_managed_route_flags,
      std::vector<ExecutionStageKind> model_managed_post_kinds = {});

private:
  struct Config {
    bool normalize = false;
    std::vector<float> mean;
    std::vector<float> stddev;

    std::string input_format; // "RGB"/"BGR"/"GRAY"/"NV12"/"IYUV"
    int input_depth = 0;
    int max_input_width = 0;
    int max_input_height = 0;
    int max_input_depth = 0;

    PipelineType requested_pipeline_type = PipelineType::Preproc;
    std::string upstream_name = "decoder";

    int num_buffers_cvu = 4;
    int num_buffers_mla = 4;

    int queue_max_buffers = 0;
    int64_t queue_max_time_ns = -1;
    std::string queue_leaky;
    std::string name_suffix;
    InferenceTerminalPolicy terminal_policy;
    bool cleanup_extracted_model_data = true;
  };

  void init(const std::string& tar_gz);
  void init_from_config(const std::string& tar_gz, Config cfg);
  void ensure_dmabuf_execution_plan() const;
  std::vector<ModelFragment::StageFacts>
  build_stage_facts(const std::vector<ExecutionStage>& stages,
                    ModelStage stage_context = ModelStage::Full) const;

  std::string etc_dir_;
  std::string logical_package_name_;
  Config options_;
  PipelineType pipeline_type_ = PipelineType::Preproc;
  std::optional<simaai::neat::pipeline_internal::sima::MpkContract> mpk_contract_;
  std::optional<simaai::neat::pipeline_internal::sima::static_contract::MpkPackage> mpk_package_;
  mutable std::shared_ptr<const ModelFragmentPlanSource> dmabuf_fragment_source_;
  mutable pipeline_internal::DmabufEligibilityReport execution_admission_;
  mutable std::optional<simaai::neat::pipeline_internal::sima::RouteGraph> route_graph_;
  std::optional<pipeline_internal::sima::ModelManagedRouteFlags> model_managed_route_flags_;
  std::vector<ExecutionStageKind> model_managed_post_kinds_;
  std::vector<std::string> isolated_ingress_inputs_;
};

} // namespace simaai::neat::internal
