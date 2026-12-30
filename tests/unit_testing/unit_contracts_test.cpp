#include "contracts/ContractRegistry.h"
#include "contracts/Validators.h"

#include "test_utils.h"

#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

class FakeNode final : public simaai::neat::Node {
public:
  FakeNode(std::string kind, std::string label)
      : kind_(std::move(kind)), label_(std::move(label)) {}

  std::string kind() const override {
    return kind_;
  }
  std::string user_label() const override {
    return label_;
  }
  simaai::neat::NodeCapsBehavior caps_behavior() const override {
    return simaai::neat::NodeCapsBehavior::Static;
  }
  std::string backend_fragment(int) const override {
    return "identity";
  }
  std::vector<std::string> element_names(int) const override {
    return {};
  }

private:
  std::string kind_;
  std::string label_;
};

} // namespace

int main() {
  try {
    using simaai::neat::ContractRegistry;
    using simaai::neat::ValidationContext;

    ContractRegistry reg;
    reg.add(simaai::neat::validators::NonEmptyPipeline());
    reg.add(simaai::neat::validators::NoNullNodes());
    reg.add(simaai::neat::validators::SinkLastForRun());

    ValidationContext ctx;
    ctx.mode = ValidationContext::Mode::Validate;
    ctx.strict = true;

    std::vector<std::shared_ptr<simaai::neat::Node>> empty;
    auto rep = reg.validate(empty, ctx);
    require(rep.has_errors(), "Empty pipeline should fail");

    class ThrowingContract final : public simaai::neat::Contract {
    public:
      std::string id() const override {
        return "Throwing";
      }
      void validate(std::span<const std::shared_ptr<simaai::neat::Node>>, const ValidationContext&,
                    simaai::neat::ValidationReport&) const override {
        throw std::runtime_error("boom");
      }
    };
    ContractRegistry throwing_first;
    throwing_first.emplace<ThrowingContract>();
    throwing_first.add(simaai::neat::validators::NonEmptyPipeline());
    const auto threw = throwing_first.validate(empty, ctx);
    require(threw.issues().size() == 2 && threw.issues()[1].code == "EMPTY_PIPELINE",
            "Contracts after a throwing one should still run");
    const auto& issue = threw.issues()[0];
    require(issue.severity == simaai::neat::ValidationSeverity::Error &&
                issue.contract_id == "Throwing" && issue.code == "CONTRACT_THREW" &&
                issue.node_index == -1,
            "A contract that throws should become an error issue");
    require(issue.message == "Contract threw exception: boom",
            "The issue should carry the exception message");

    auto sink = std::make_shared<FakeNode>("Output", "");
    auto other = std::make_shared<FakeNode>("Other", "");

    std::vector<std::shared_ptr<simaai::neat::Node>> run_ok{other, sink};
    ctx.mode = ValidationContext::Mode::Run;
    std::vector<std::shared_ptr<simaai::neat::Node>> no_sink{other, other};
    rep = reg.validate(no_sink, ctx);
    require(rep.issues().size() == 1 && rep.issues()[0].code == "SINK_NOT_LAST" &&
                rep.issues()[0].node_index == 1,
            "Run mode should report SINK_NOT_LAST at the last node");
    std::vector<std::shared_ptr<simaai::neat::Node>> two_sinks{sink, sink};
    rep = reg.validate(two_sinks, ctx);
    require(rep.issues().size() == 1 && rep.issues()[0].code == "MULTIPLE_SINKS" &&
                rep.issues()[0].node_index == 0,
            "Run mode should report MULTIPLE_SINKS at the earlier sink");
    rep = reg.validate(run_ok, ctx);
    require(!rep.has_errors(), "Run mode should accept sink last");

    simaai::neat::ValidationReport report;
    report.add_info("test", "NOTE", "info");
    require(report.info_count() == 1 && report.warning_count() == 0,
            "Info should increment only the info count");
    report.add_warning("test", "SOFT", "warning");
    require(report.ok() && !report.has_errors(), "Info and warnings should not fail the report");
    require(report.info_count() == 1 && report.warning_count() == 1 && report.error_count() == 0,
            "Report should count issues by severity");
    report.add_error("test", "HARD", "error");
    require(!report.ok() && report.has_errors() && report.error_count() == 1,
            "An error should fail the report");
    const auto& issues = report.issues();
    require(issues.size() == 3 && issues[0].code == "NOTE" && issues[1].code == "SOFT" &&
                issues[2].code == "HARD",
            "Report should keep issues in insertion order");
    require(issues[0].severity == simaai::neat::ValidationSeverity::Info &&
                issues[1].severity == simaai::neat::ValidationSeverity::Warning &&
                issues[2].severity == simaai::neat::ValidationSeverity::Error,
            "Each add_* call should record its own severity");

    std::cout << "[OK] unit_contracts_test passed\n";
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "[FAIL] " << e.what() << "\n";
    return 1;
  }
}
