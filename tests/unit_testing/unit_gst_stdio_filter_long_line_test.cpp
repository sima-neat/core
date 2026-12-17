// Application lines longer than the stdio filter's buffer must leave the filter byte for byte,
// and a dropped device line must stay dropped however long it is.
#include "gst/GstInit.h"
#include "test_main.h"

#include <chrono>
#include <csignal>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>
#include <sys/stat.h>
#include <sys/wait.h>
#include <thread>
#include <unistd.h>
#include <vector>

namespace {

constexpr const char* kEndMarker = "long-line-test-end";
constexpr int kWaitSeconds = 30;

// Distinct child exit codes so a setup problem cannot be mistaken for the bug.
constexpr int kExitSetupFailed = 10;
constexpr int kExitInitFailed = 11;
constexpr int kExitFilterNotInstalled = 12;

std::vector<std::string> app_lines() {
  std::vector<std::string> lines;
  for (std::size_t n : {8000u, 8191u, 8192u, 8193u, 20000u, 1u << 20})
    lines.push_back("<" + std::string(n, 'L') + ">");
  // A later piece of a long application line that starts like a Neat debug prefix.
  lines.push_back("app-" + std::string(8192 - 4, 'x') + "[GRAPH] tail of an application line");
  return lines;
}

void write_all(int fd, const std::string& text) {
  std::size_t off = 0;
  while (off < text.size()) {
    const ssize_t n = write(fd, text.data() + off, text.size() - off);
    if (n <= 0)
      _exit(kExitSetupFailed);
    off += static_cast<std::size_t>(n);
  }
}

[[noreturn]] void run_child(int out_fd) {
  if (dup2(out_fd, STDOUT_FILENO) < 0)
    _exit(kExitSetupFailed);
  close(out_fd);
  setenv("SIMA_GST_SUPPRESS_DEVICE_LOGS", "1", 1);
  // Pin quiet verbosity so the debug line below is dropped whatever the caller's environment is.
  unsetenv("SIMA_NEAT_VERBOSE_LEVEL");
  unsetenv("SIMA_NEAT_VERBOSE_TOPICS");
  try {
    simaai::neat::gst_init_once();
  } catch (...) {
    _exit(kExitInitFailed);
  }
  struct stat st {};
  if (fstat(STDOUT_FILENO, &st) != 0 || !S_ISFIFO(st.st_mode))
    _exit(kExitFilterNotInstalled);

  for (const std::string& line : app_lines())
    write_all(STDOUT_FILENO, line + "\n");
  write_all(STDOUT_FILENO, "[DBG] " + std::string(20000, 'D') + "\n");
  write_all(STDOUT_FILENO, std::string(kEndMarker) + "\n");
  // The parent stops this process once the forwarder has passed everything on.
  for (;;)
    pause();
}

std::string read_file(const std::string& path) {
  std::ifstream in(path, std::ios::binary);
  std::ostringstream ss;
  ss << in.rdbuf();
  return ss.str();
}

} // namespace

RUN_TEST("unit_gst_stdio_filter_long_line_test", ([] {
           const char* tmp = std::getenv("TMPDIR");
           std::string out_path =
               std::string((tmp && *tmp) ? tmp : "/tmp") + "/stdio_long_line_XXXXXX";
           const int out_fd = mkstemp(out_path.data());
           require(out_fd >= 0, "could not create a temp file for the child's stdout");

           std::cout.flush();
           std::fflush(nullptr);
           const pid_t pid = fork();
           if (pid < 0) {
             close(out_fd);
             unlink(out_path.c_str());
             require(false, "fork failed");
           }
           if (pid == 0)
             run_child(out_fd);
           close(out_fd);

           const std::string marker = std::string(kEndMarker) + "\n";
           const auto deadline =
               std::chrono::steady_clock::now() + std::chrono::seconds(kWaitSeconds);
           std::string out;
           int status = 0;
           bool exited = false;
           while (std::chrono::steady_clock::now() < deadline) {
             out = read_file(out_path);
             if (out.find(marker) != std::string::npos)
               break;
             if (waitpid(pid, &status, WNOHANG) == pid) {
               exited = true;
               break;
             }
             std::this_thread::sleep_for(std::chrono::milliseconds(50));
           }
           if (!exited) {
             kill(pid, SIGKILL);
             waitpid(pid, &status, 0);
           }
           out = read_file(out_path);
           unlink(out_path.c_str());

           if (exited) {
             const int code = WIFEXITED(status) ? WEXITSTATUS(status) : -1;
             require(false,
                     "child exited early with code " + std::to_string(code) +
                         " (10=setup, 11=gst_init_once threw, 12=stdio filter not installed)");
           }
           require(out.find(marker) != std::string::npos,
                   "end marker did not arrive within " + std::to_string(kWaitSeconds) + " s");

           for (const std::string& line : app_lines()) {
             require(out.find("\n" + line + "\n") != std::string::npos ||
                         out.compare(0, line.size() + 1, line + "\n") == 0,
                     "an application line of " + std::to_string(line.size()) +
                         " bytes did not arrive intact as one line");
           }
           require(out.find("DDDD") == std::string::npos,
                   "part of a long filtered [DBG] line leaked through the filter");
         }))
