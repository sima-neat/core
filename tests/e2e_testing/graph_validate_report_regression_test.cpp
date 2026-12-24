#include "nodes/common/Output.h"
#include "nodes/io/Input.h"
#include "pipeline/ErrorCodes.h"
#include "pipeline/Graph.h"
#include "nodes/io/internal/InputMemoryTarget.h"
#include "test_main.h"
#include "test_utils.h"
#include "support/backend_selection.h"
#include "support/legacy_input_memory_policy.h"

#include <opencv2/core.hpp>

#include <cstdlib>
#include <optional>
#include <string>

namespace {

struct ScopedEnv {
  explicit ScopedEnv(const char* key, const char* value) : key_(key) {
    const char* prev = std::getenv(key_);
    if (prev) {
      prev_ = std::string(prev);
    }
    if (value) {
      ::setenv(key_, value, 1);
    } else {
      ::unsetenv(key_);
    }
  }

  ~ScopedEnv() {
    if (prev_.has_value()) {
      ::setenv(key_, prev_->c_str(), 1);
    } else {
      ::unsetenv(key_);
    }
  }

private:
  const char* key_;
  std::optional<std::string> prev_;
};

} // namespace

RUN_TEST(
    "graph_validate_report_regression_test", ([] {
      using namespace simaai::neat;

      {
        Graph empty;
        ValidateOptions opt;
        opt.parse_launch = false;

        const GraphReport rep = empty.validate(opt);
        require(rep.error_code == error_codes::kPipelineShape,
                "validate(parse_launch=false): expected misconfig.pipeline_shape error code");
        require_contains(
            rep.repro_note, "contract checks failed",
            "validate(parse_launch=false) should still report contract failures on empty pipeline");
      }

      {
        Graph source_only;
        source_only.custom("videotestsrc num-buffers=1 pattern=black", InputRole::Source);
        source_only.add(nodes::Output(OutputOptions::Latest()));

        ValidateOptions opt;
        opt.parse_launch = false;
        const GraphReport rep = source_only.validate(opt);

        require(rep.error_code.empty(),
                "validate(parse_launch=false): skipped parse path should not set error_code");
        require(rep.pipeline_string == "<parse_launch disabled>",
                "validate(parse_launch=false) should set parse-launch-disabled pipeline sentinel");
        require_contains(rep.repro_note, "skipped",
                         "validate(parse_launch=false) should report skipped parse-launch path");
      }

      {
        Graph with_input;
        InputOptions src_opt;
        src_opt.payload_type = simaai::neat::PayloadType::Image;
        src_opt.format = simaai::neat::FormatTag::RGB;
        src_opt.memory_policy = sima_test::legacy_input_policy::SystemMemory;
        with_input.add(nodes::Input(src_opt));
        with_input.add(nodes::Output(OutputOptions::Latest()));

        ValidateOptions opt;
        opt.parse_launch = false;
        const GraphReport rep = with_input.validate(opt);
        if (sima_test::on_dataflow()) {
          // Nothing prerolls there: the graph is sound, and the note says what a build needs.
          require(rep.error_code.empty(),
                  "validate() without input on Dataflow: " + rep.repro_note);
          const GraphReport planned = with_input.validate();
          require(planned.error_code.empty(),
                  "validate() without input on Dataflow: " + planned.repro_note);
          require_contains(planned.repro_note, "Graph::build(inputs)",
                           "validate() without input should name the build with a first frame");
        } else {
          require(rep.error_code == error_codes::kPipelineShape,
                  "validate() without input should set misconfig.pipeline_shape");
          require(rep.pipeline_string == "<input required>",
                  "validate() without input frame should reject Input appsrc pipelines");
          require_contains(rep.repro_note, "Input() is present",
                           "validate() missing-input diagnostic mismatch");
        }
      }

      // Parse/launch failure path should include deterministic repro diagnostics.
      {
        Graph broken_parse;
        broken_parse.custom(
            "thiselementdoesnotexist location=rtsp://user:secret@example.test/stream",
            InputRole::Source);
        broken_parse.custom(
            "appsink name=mysink emit-signals=false sync=false max-buffers=1 drop=true");

        ValidateOptions opt;
        opt.parse_launch = true;
        opt.enforce_names = false;
        const GraphReport rep = broken_parse.validate(opt);

        require(!rep.repro_note.empty(),
                "validate(parse failure): missing parse-launch failure diagnostic");
        if (sima_test::on_dataflow()) {
          // A launch fragment is not carried there, whatever element it names.
          require(rep.error_code == error_codes::kPipelineShape,
                  "validate(custom fragment): expected misconfig.pipeline_shape, got " +
                      rep.error_code);
        } else {
          require(rep.error_code == error_codes::kPluginMissing,
                  "validate(parse failure): expected build.plugin_missing error code");
          require(!rep.pipeline_string.empty(),
                  "validate(parse failure): expected non-empty pipeline string");
          require_contains(rep.repro_note, "required GStreamer element is not installed",
                           "validate(parse failure): missing actionable plugin diagnostic");
          require_contains(rep.repro_gst_launch, "gst-launch-1.0 -v",
                           "validate(parse failure): missing gst-launch reproduction command");
        }
        require(!rep.nodes.empty(),
                "validate(parse failure): expected node attribution in the report");
        require(rep.to_json().find("user:secret") == std::string::npos,
                "validate(parse failure): report must redact node credentials");
      }

      // The input-taking validation overload must apply the same node-report redaction.
      {
        Graph broken_parse;
        broken_parse.add(nodes::Input());
        broken_parse.custom(
            "thiselementdoesnotexist location=rtsp://user:secret@example.test/stream");
        broken_parse.add(nodes::Output(OutputOptions::Latest()));

        ValidateOptions opt;
        opt.parse_launch = true;
        opt.enforce_names = false;
        const cv::Mat input(2, 2, CV_8UC3, cv::Scalar(0, 0, 0));
        const GraphReport rep = broken_parse.validate(opt, input);

        require(rep.error_code == (sima_test::on_dataflow() ? error_codes::kPipelineShape
                                                            : error_codes::kPluginMissing),
                "validate(input parse failure): unexpected error code " + rep.error_code);
        require(!rep.nodes.empty(),
                "validate(input parse failure): expected node attribution in the report");
        require(rep.to_json().find("user:secret") == std::string::npos,
                "validate(input parse failure): report must redact node credentials");
      }

      {
        ScopedEnv target_env("SIMA_INPUTSTREAM_TENSOR_TARGET", "DMS0");
        InputOptions src_opt;
        src_opt.payload_type = PayloadType::Image;
        src_opt.format = FormatTag::RGB;
        src_opt.is_live = false;
        src_opt.pool_min_buffers = 0;

        Graph planned;
        planned.add_node_for_internal_graph_(nodes::Input(src_opt),
                                             pipeline_internal::InputMemoryTarget::SystemMemory);
        planned.add(nodes::Output(OutputOptions::Latest()));

        // A zero minimum is valid for host allocation and rejected by a DMA pool.
        const cv::Mat input(2, 2, CV_8UC3, cv::Scalar(0, 0, 0));
        const auto report = planned.validate(ValidateOptions{}, input);
        require(report.error_code.empty(),
                "validate(input) must use planned system memory: " + report.repro_note);
      }

      if (sima_test::on_dataflow()) {
        return; // what follows prerolls launch fragments
      }

      // Live source validate() should time out in PAUSED and report deterministically.
      {
        Graph live_source;
        live_source.custom("videotestsrc is-live=true pattern=black", InputRole::Source);
        live_source.custom(
            "appsink name=mysink emit-signals=false sync=false max-buffers=1 drop=true");

        ScopedEnv timeout_env("SIMA_GST_VALIDATE_TIMEOUT_MS", "120");

        ValidateOptions opt;
        opt.parse_launch = true;
        const GraphReport rep = live_source.validate(opt);

        require(rep.error_code == error_codes::kRuntimePull,
                "validate(live timeout): expected runtime.pull error code");
        require(!rep.pipeline_string.empty(),
                "validate(live timeout): expected non-empty pipeline string");
        require_contains(rep.repro_note, "preroll timed out",
                         "validate(live timeout): expected timeout diagnostic");
      }

      // Finite source validate() should populate report fields on parse path.
      {
        Graph finite_source;
        finite_source.custom("videotestsrc num-buffers=1 pattern=black", InputRole::Source);
        finite_source.custom(
            "appsink name=mysink emit-signals=false sync=false max-buffers=1 drop=true");

        ValidateOptions opt;
        opt.parse_launch = true;
        const GraphReport rep = finite_source.validate(opt);

        require(rep.error_code.empty(),
                "validate(finite): successful preroll should not set error_code");
        require(!rep.pipeline_string.empty(),
                "validate(finite): pipeline string should be populated");
        require(!rep.repro_note.empty(), "validate(finite): repro_note should be populated");
        require_contains(rep.repro_note, "validate:",
                         "validate(finite): repro_note should include validate status");
      }
    }));
