#pragma once

// Graph::validate on the Dataflow backend answers what Graph::build decides before it opens
// anything: nothing (sound), or the error code that the build throws. A test that has a build
// refused, or planned, asks validate() first, on the same Graph: the build after it must be the
// build without it.

#include "pipeline/ErrorCodes.h"
#include "pipeline/Graph.h"
#include "pipeline/GraphReport.h"
#include "test_utils.h"

#include <string>

namespace sima_test {

inline simaai::neat::GraphReport validated(const simaai::neat::Graph& graph,
                                           const std::string& code, const std::string& row) {
  simaai::neat::GraphReport report = graph.validate();
  require(report.error_code == code, row + ": validate says '" + report.error_code + "' where '" +
                                         code + "' is expected: " + report.repro_note);
  require(!report.repro_note.empty(), row + ": validate says nothing");
  require(report.pipeline_string.empty() == !code.empty(),
          row + ": the plan is reported of a sound graph only: " + report.pipeline_string);
  return report;
}

} // namespace sima_test
