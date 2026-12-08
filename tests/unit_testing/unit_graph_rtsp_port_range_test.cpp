// Graph::run_rtsp must refuse an RTP port range it cannot honour instead of silently allocating
// RTP/RTCP ports outside it.
#include "pipeline/ErrorCodes.h"
#include "pipeline/Graph.h"
#include "pipeline/GraphOptions.h"
#include "pipeline/NeatError.h"
#include "test_main.h"

#include <string>
#include <utility>
#include <vector>

namespace {

// Returns the Neat error code run_rtsp threw, or "" when it threw something else. The graph is
// empty, so a range that passes validation fails later for the missing still-image source.
std::string run_rtsp_error_code(int base, int count, std::string& message) {
  simaai::neat::RtspServerOptions opt;
  opt.port = 0;
  opt.rtp_port_base = base;
  opt.rtp_port_count = count;
  simaai::neat::Graph graph;
  try {
    (void)graph.run_rtsp(opt);
  } catch (const simaai::neat::NeatError& e) {
    message = e.what();
    return e.report().error_code;
  } catch (const std::exception& e) {
    message = e.what();
    return "";
  }
  require(false, "run_rtsp on an empty graph should throw");
  return "";
}

} // namespace

RUN_TEST("unit_graph_rtsp_port_range_test", ([] {
           const std::vector<std::pair<int, int>> refused = {
               {65530, 100}, // ends past 65535
               {0, 10},      // base 0
               {-5, 10},     // negative base
               {47020, 1},   // too small for an RTP/RTCP pair
               {47001, 2},   // odd base leaves no even/odd pair
               {47000, 0},   // base without a count
               {47000, -2},  // negative count
               {70000, 2},   // base past 65535
           };
           for (const auto& [base, count] : refused) {
             std::string message;
             const std::string code = run_rtsp_error_code(base, count, message);
             const std::string label = "rtp_port_base=" + std::to_string(base) +
                                       " rtp_port_count=" + std::to_string(count);
             require(code == simaai::neat::error_codes::kOptionOutOfRange,
                     label +
                         " should be refused with misconfig.option_out_of_range, got: " + message);
             require_contains(message, "rtp_port_base", label + " refusal should name the option");
           }

           const std::vector<std::pair<int, int>> accepted = {
               {-1, 0}, {0, 0}, {47000, 10}, {47000, 2}, {47001, 3}, {65534, 2},
           };
           for (const auto& [base, count] : accepted) {
             std::string message;
             (void)run_rtsp_error_code(base, count, message);
             require(message.find("rtp_port") == std::string::npos,
                     "rtp_port_base=" + std::to_string(base) + " rtp_port_count=" +
                         std::to_string(count) + " should pass range validation, got: " + message);
           }
         }))
