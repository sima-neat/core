#pragma once

#ifndef SIMA_NEAT_INTERNAL
#error "Internal header. Not part of the public API."
#endif

#include "nodes/common/Output.h"
#include "nodes/io/internal/InputMemoryTarget.h"
#include "nodes/sima/internal/ResizeArgMax.h"
#include "pipeline/internal/InputStreamStats.h"
#include "pipeline/internal/InputStreamTeardownPolicy.h"
#include "pipeline/Tensor.h"
#include "pipeline/TensorCore.h"
#include "pipeline/Run.h"
#include "pipeline/internal/OutputTensorOverride.h"

#include <gst/gst.h>

#include <algorithm>
#include <climits>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace cv {
class Mat;
} // namespace cv

namespace simaai::neat {

struct InputOptions;
struct Sample;
struct SampleSpec;
struct SampleTimingOverrides;

namespace pipeline_internal {
struct DiagCtx;
class InputPublicationMeasurement;
} // namespace pipeline_internal

struct InputStreamOptions {
  enum class DynamicCapability {
    StaticOnly = 0,
    IngressDynamicCvuOnly = 1,
    FullyDynamic = 2,
  };

  enum class ShapePolicy {
    BoundedDynamic = 0,
    ElasticDynamic = 1,
    LockedByCapsOverride = 2,
  };

  enum class LimitOrigin {
    Unset = 0,
    SeedInput = 1,
    UserSeed = 2,
    UserMax = 3,
  };

  enum class ByteGuardOrigin {
    Unset = 0,
    User = 1,
    DerivedElasticDefault = 2,
    DerivedBoundedEstimate = 3,
  };

  struct ResolvedShapeLimits {
    int seed_width = -1;
    int seed_height = -1;
    int seed_depth = -1;
    LimitOrigin seed_width_origin = LimitOrigin::Unset;
    LimitOrigin seed_height_origin = LimitOrigin::Unset;
    LimitOrigin seed_depth_origin = LimitOrigin::Unset;
    int max_width = -1;
    int max_height = -1;
    int max_depth = -1;
    LimitOrigin max_width_origin = LimitOrigin::Unset;
    LimitOrigin max_height_origin = LimitOrigin::Unset;
    LimitOrigin max_depth_origin = LimitOrigin::Unset;
    bool max_width_explicit = false;
    bool max_height_explicit = false;
    bool max_depth_explicit = false;
  };

  int timeout_ms = 10000;
  int worker_poll_ms = 0;
  bool appsink_sync = true;
  bool appsink_drop = false;
  int appsink_max_buffers = 4;
  bool enable_timings = false;
  bool startup_preflight = false;
  int stability_frames = 2;
  std::size_t max_input_bytes = 0;
  bool copy_output = true;
  // Auto retains actual DMA-BUFs and certified framework terminal host pools.
  // copy_output remains the fallback for other storage; Owned disables retention.
  bool preserve_framework_output = false;
  bool copy_input = false;
  // Copy compressed payloads instead of forwarding their GstSample holder. Set for
  // network egress segments, which keep what they are handed; raw input is unaffected.
  bool copy_encoded_input = false;
  int holder_loan_credits = 0;
  bool holder_loan_credits_auto = false;
  int holder_loan_sample_window = 1;
  int holder_loan_per_sample_arity = 1;
  // One credit per device holder for every sample of the window.
  int holder_loan_credits_for(int arity) const {
    arity = std::max(1, arity);
    return std::clamp(holder_loan_sample_window, 1, INT_MAX / arity) * arity;
  }
  void update_holder_loan_credits() {
    holder_loan_credits = holder_loan_credits_for(holder_loan_per_sample_arity);
  }

  // Device-first routes reject CPU-backed inputs before any copy fallback.
  // Explicit software conversion boundaries accept their real source domain.
  bool require_device_visible_input = false;
  pipeline_internal::InputMemoryTarget input_memory_target =
      pipeline_internal::InputMemoryTarget::Unspecified;
  bool reuse_input_buffer = false;
  // True for user-visible Output/appsink endpoints.  False for graph-internal
  // transport appsinks, where downstream edge/view contracts must be preserved
  // instead of being rewritten as public terminal outputs.
  bool public_output_contract = true;
  OutputPlacement output_placement = OutputPlacement::Auto;
  std::vector<std::string> compatible_output_names;
  // True only when a terminal public Output Node supplied max_buffers/drop/sync.
  // Its queue policy owns every handoff after appsink; RunOptions remains the
  // input/general scheduling policy and must not replace this contract.
  bool explicit_public_output_options = false;
  // Same-graph pipeline-to-pipeline pushes are still owned by the live graph
  // runtime, so they do not need a public cross-Run loan attached by Run::pull.
  // Public/cross-Run ingress keeps this false and must carry a transferable loan.
  bool allow_graph_internal_zero_copy_input = false;
  // Source/live pipelines prefer a bounded NULL transition. Driver-backed
  // appsrc pipelines require NULL because their stop callback owns exact-once
  // async-job reclamation. Ordinary push/appsrc pipelines remain deferred.
  pipeline_internal::InputStreamTeardownPolicy teardown_policy =
      pipeline_internal::InputStreamTeardownPolicy::Deferred;
  DynamicCapability dynamic_capability = DynamicCapability::StaticOnly;
  ShapePolicy shape_policy = ShapePolicy::BoundedDynamic;
  ResolvedShapeLimits shape_limits{};
  ByteGuardOrigin byte_guard_origin = ByteGuardOrigin::Unset;
  bool allow_ingress_cvu_format_renegotiation = false;
  // Canonical wire shape selected by a directly bound Model tensor ingress.
  std::vector<std::int64_t> model_input_shape;
  // Frame size a directly bound Model image ingress accepts when its resize is Off (0: any),
  // so a push of another size is refused on the caller's thread and the Run stays usable.
  int exact_frame_width = 0;
  int exact_frame_height = 0;
  std::optional<OutputTensorOverride> output_override;
  std::optional<internal::ClassMapWindow> class_map_window;
  std::function<void(const InputDropInfo&)> on_input_drop;
};

class InputStream {
public:
  struct State;
  InputStream() = default;
  InputStream(const InputStream&) = delete;
  InputStream& operator=(const InputStream&) = delete;

  InputStream(InputStream&&) noexcept;
  InputStream& operator=(InputStream&&) noexcept;
  ~InputStream();

  explicit operator bool() const noexcept;
  bool can_push() const noexcept;
  bool can_pull() const noexcept;
  std::shared_ptr<pipeline_internal::InputPublicationMeasurement>
  input_publication_measurement() noexcept;

  static InputStream create(GstElement* pipeline, GstElement* appsrc, GstElement* appsink,
                            const SampleSpec& spec, const InputOptions& src_opt,
                            const InputStreamOptions& opt,
                            std::shared_ptr<pipeline_internal::DiagCtx> diag,
                            std::shared_ptr<void> guard);

  Sample push_and_pull_holder(const std::shared_ptr<void>& holder, int timeout_ms = -1);
  void push(const cv::Mat& input);
  bool try_push(const cv::Mat& input);
  void push(const simaai::neat::Tensor& input);
  bool try_push(const simaai::neat::Tensor& input);
  void push_message(const Sample& msg);
  bool try_push_message(const Sample& msg);
  void push_holder(const std::shared_ptr<void>& holder);
  bool try_push_holder(const std::shared_ptr<void>& holder);
  Sample pull(int timeout_ms = -1);
  void pull_and_discard(int timeout_ms = -1);
  void signal_eos();
  void drain_before_teardown(int timeout_ms);

  void start(std::function<void(Sample)> on_output, std::function<void()> on_downstream_eos = {});
  void stop();
  void stop_async();
  bool running() const;
  bool reached_eos() const;
  std::optional<PullError> source_close_detail() const;
  std::string last_error() const;
  std::optional<PullError> last_error_detail() const;
  InputStreamStats stats() const;
  std::string diagnostics_summary() const;
  std::shared_ptr<pipeline_internal::DiagCtx> diag_ctx() const;
  // Finalized policy retained by the actual stream, not the caller's build
  // options. Absence means no State; neither result certifies retirement.
  std::optional<pipeline_internal::InputStreamTeardownPolicy>
  effective_teardown_policy() const noexcept;
  GstElement* pipeline_handle() const;
  // Owned reference (caller unrefs) taken under the teardown lock, or nullptr once stop() or
  // close() has released the pipeline. Use this from threads that can race stop().
  GstElement* acquire_pipeline_ref() const;
  void set_on_caps_change(std::function<void(const SampleSpec&, const SampleSpec&)> cb);

  void close();

private:
  std::shared_ptr<State> state_;

  explicit InputStream(std::shared_ptr<State> state);
  bool push_with_fill(const char* where, const std::function<size_t(uint8_t*, size_t)>& fill,
                      size_t required_bytes, const std::optional<int64_t>& frame_id_override,
                      const std::optional<int64_t>& input_seq_override,
                      const std::optional<int64_t>& orig_input_seq_override,
                      const std::optional<std::string>& stream_id_override,
                      const std::optional<std::string>& buffer_name_override,
                      const SampleTimingOverrides& timing_override,
                      const std::function<void(GstBuffer**)>& prepare = {}, int input_width = -1,
                      int input_height = -1);
  friend class Graph;
  friend class Run;
};

} // namespace simaai::neat
