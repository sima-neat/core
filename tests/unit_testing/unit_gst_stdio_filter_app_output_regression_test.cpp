#include "gst/GstStdioFilter.h"
#include "test_main.h"
#include "test_utils.h"

#include <string>
#include <unistd.h>
#include <vector>

namespace {

struct Case {
  int fd;
  const char* stream;
  std::string line;
  bool should_hide;
};

// Device log lines are hidden on stdout, but application output that merely resembles them
// must be kept. Device-only rules do not apply to stderr at all.
void check_stdio_line_decisions() {
  const std::vector<Case> cases = {
      {STDOUT_FILENO, "stdout", "Nodes:", true},
      {STDOUT_FILENO, "stdout", "Nodes: 3 detections", false},
      {STDOUT_FILENO, "stdout", "opened /dev/rpmsg1", true},
      {STDOUT_FILENO, "stdout", "app error: cannot open /dev/rpmsg3: Permission denied", false},
      {STDOUT_FILENO, "stdout", "Loading model /data/yolo_mla.elf", true},
      {STDOUT_FILENO, "stdout", "frame 17: Loading model yolo_mla.elf", false},
      {STDERR_FILENO, "stderr", "Loading model /data/yolo_mla.elf", false},
      {STDERR_FILENO, "stderr", "Nodes:", false},
      {STDERR_FILENO, "stderr", "opened /dev/rpmsg1", false},
  };

  for (const auto& c : cases) {
    const bool hidden = simaai::neat::pipeline_internal::should_suppress_stdio_line(c.fd, c.line);
    require(hidden == c.should_hide, std::string(c.stream) + " line \"" + c.line + "\" should be " +
                                         (c.should_hide ? "hidden" : "kept") + " but was " +
                                         (hidden ? "hidden" : "kept"));
  }
}

} // namespace

RUN_TEST("gst stdio filter keeps application output", [] { check_stdio_line_decisions(); });
