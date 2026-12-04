// Output written through C stdio just before a normal process exit must reach the original
// stdout/stderr even though gst_init_once() has put the stdio filter in front of them.
#include "gst/GstInit.h"
#include "test_main.h"

#include <chrono>
#include <csignal>
#include <fcntl.h>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <stdexcept>
#include <sstream>
#include <string>
#include <sys/prctl.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <thread>
#include <unistd.h>
#include <vector>

namespace {

constexpr int kLines = 1000;
constexpr std::size_t kStreamBufSize = 64 * 1024;
constexpr int kChildTimeoutSeconds = 60;
constexpr const char* kTail = "unterminated-tail";

// Distinct child exit codes so a setup problem cannot be mistaken for the bug.
constexpr int kExitSetupFailed = 10;
constexpr int kExitInitFailed = 11;
constexpr int kExitFilterNotInstalled = 12;

std::string line_text(const char* prefix, int i) {
  char buf[32];
  std::snprintf(buf, sizeof(buf), "%s-%04d", prefix, i);
  return buf;
}

// Runs in the forked child, which is the only process that initialises GStreamer.
[[noreturn]] void run_child(int out_fd, int err_fd) {
  if (dup2(out_fd, STDOUT_FILENO) < 0 || dup2(err_fd, STDERR_FILENO) < 0)
    _exit(kExitSetupFailed);
  close(out_fd);
  close(err_fd);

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
  for (int fd : {STDOUT_FILENO, STDERR_FILENO}) {
    if (fstat(fd, &st) != 0 || !S_ISFIFO(st.st_mode))
      _exit(kExitFilterNotInstalled);
  }

  // Large full buffers: everything reaches the filter only in the stdio flush done by exit().
  static char out_buf[kStreamBufSize];
  static char err_buf[kStreamBufSize];
  if (setvbuf(stdout, out_buf, _IOFBF, sizeof(out_buf)) != 0 ||
      setvbuf(stderr, err_buf, _IOFBF, sizeof(err_buf)) != 0)
    _exit(kExitSetupFailed);

  for (int i = 1; i <= kLines; ++i) {
    std::fprintf(stdout, "%s\n", line_text("out", i).c_str());
    std::fprintf(stderr, "%s\n", line_text("err", i).c_str());
  }
  std::fputs("[DBG] filtered debug line\n", stdout);
  std::fputs(kTail, stdout);
  std::fputs(kTail, stderr);
  std::exit(0);
}

std::string read_file(const std::string& path) {
  std::ifstream in(path, std::ios::binary);
  std::ostringstream ss;
  ss << in.rdbuf();
  return ss.str();
}

std::vector<std::string> split_lines(const std::string& text) {
  std::vector<std::string> lines;
  std::size_t pos = 0;
  while (pos < text.size()) {
    const std::size_t nl = text.find('\n', pos);
    if (nl == std::string::npos) {
      lines.push_back(text.substr(pos));
      break;
    }
    lines.push_back(text.substr(pos, nl - pos));
    pos = nl + 1;
  }
  return lines;
}

void check_stream(const std::string& name, const char* prefix, const std::string& text,
                  std::vector<std::string>& problems) {
  // Only this test's own lines count; stray lines from other libraries are ignored.
  const std::string own_prefix = std::string(prefix) + "-";
  std::vector<std::string> own;
  for (const std::string& line : split_lines(text)) {
    if (line.compare(0, own_prefix.size(), own_prefix) == 0)
      own.push_back(line);
  }
  std::size_t cursor = 0;
  int missing = 0;
  int first_missing = 0;
  for (int i = 1; i <= kLines; ++i) {
    if (cursor < own.size() && own[cursor] == line_text(prefix, i)) {
      ++cursor;
    } else {
      if (missing == 0)
        first_missing = i;
      ++missing;
    }
  }
  if (missing > 0) {
    problems.push_back(name + ": " + std::to_string(missing) + " of " + std::to_string(kLines) +
                       " lines missing or out of order; first missing line " +
                       std::to_string(first_missing) + " (" + std::to_string(text.size()) +
                       " bytes arrived)");
  } else if (own.size() != static_cast<std::size_t>(kLines)) {
    problems.push_back(name + ": unexpected extra or duplicated lines (" +
                       std::to_string(own.size()) + " lines)");
  }
  const std::string tail = kTail;
  if (text.size() < tail.size() || text.compare(text.size() - tail.size(), tail.size(), tail) != 0)
    problems.push_back(name + ": unterminated last token missing at the end");
  if (text.find("[DBG]") != std::string::npos)
    problems.push_back(name + ": debug line was not filtered");
}

constexpr int kHeldPipeExitBoundSeconds = 20;
constexpr const char* kLateLine = "late-direct-write";

enum class Extra { RedirectAfterInit, PipeHeldByOtherProcess };

// Registered before gst_init_once(), so it runs after the stdio filter's own exit handler.
void write_late_line() {
  const std::string line = std::string(kLateLine) + "\n";
  (void)!write(STDOUT_FILENO, line.data(), line.size());
}

// Child for the follow-up scenarios; stdout and stderr start out as the files given.
[[noreturn]] void run_extra_child(Extra kind, int out_fd, int err_fd, const std::string& redir) {
  if (dup2(out_fd, STDOUT_FILENO) < 0 || dup2(err_fd, STDERR_FILENO) < 0)
    _exit(kExitSetupFailed);
  close(out_fd);
  close(err_fd);
  setenv("SIMA_GST_SUPPRESS_DEVICE_LOGS", "1", 1);
  unsetenv("SIMA_NEAT_VERBOSE_LEVEL");
  unsetenv("SIMA_NEAT_VERBOSE_TOPICS");
  if (kind == Extra::RedirectAfterInit)
    std::atexit(write_late_line);

  try {
    simaai::neat::gst_init_once();
  } catch (...) {
    _exit(kExitInitFailed);
  }
  struct stat st {};
  if (fstat(STDOUT_FILENO, &st) != 0 || !S_ISFIFO(st.st_mode))
    _exit(kExitFilterNotInstalled);

  if (kind == Extra::RedirectAfterInit) {
    // Never closed: keeps a writer on the filter pipe so only the drain's pipe check decides.
    if (dup(STDOUT_FILENO) < 0)
      _exit(kExitSetupFailed);
    const int fd = open(redir.c_str(), O_WRONLY | O_TRUNC);
    if (fd < 0 || dup2(fd, STDOUT_FILENO) < 0)
      _exit(kExitSetupFailed);
    close(fd);
    for (int i = 1; i <= 50; ++i)
      std::fprintf(stdout, "%s\n", line_text("redir", i).c_str());
    std::exit(0);
  }

  // A second process keeps a write end of the filter pipe open past the exit of this one.
  const pid_t parent = getpid();
  const pid_t holder = fork();
  if (holder < 0)
    _exit(kExitSetupFailed);
  if (holder == 0) {
    prctl(PR_SET_PDEATHSIG, SIGKILL);
    if (getppid() != parent)
      _exit(0);
    // Must outlive the exit bound, so an unbounded drain wait fails the test.
    for (;;)
      pause();
  }
  std::fputs("held-pipe-line\n", stdout);
  std::exit(0);
}

// Forks the scenario, waits for it (bounded) and returns its exit code; stdout goes to `out`.
int run_extra(Extra kind, const std::string& dir, const std::string& redir, std::string& out,
              double& elapsed) {
  std::string out_path = dir + "/stdio_filter_x_out_XXXXXX";
  std::string err_path = dir + "/stdio_filter_x_err_XXXXXX";
  const int out_fd = mkstemp(out_path.data());
  const int err_fd = mkstemp(err_path.data());
  if (out_fd < 0 || err_fd < 0) {
    if (out_fd >= 0) {
      close(out_fd);
      unlink(out_path.c_str());
    }
    if (err_fd >= 0) {
      close(err_fd);
      unlink(err_path.c_str());
    }
    require(false, "could not create temp files in " + dir);
  }
  std::cout.flush();
  std::fflush(nullptr);
  const auto start = std::chrono::steady_clock::now();
  const pid_t pid = fork();
  if (pid < 0) {
    close(out_fd);
    close(err_fd);
    unlink(out_path.c_str());
    unlink(err_path.c_str());
    require(false, "fork failed");
  }
  if (pid == 0)
    run_extra_child(kind, out_fd, err_fd, redir);
  close(out_fd);
  close(err_fd);

  int status = 0;
  const auto deadline = start + std::chrono::seconds(kChildTimeoutSeconds);
  pid_t waited = 0;
  while ((waited = waitpid(pid, &status, WNOHANG)) == 0 &&
         std::chrono::steady_clock::now() < deadline)
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
  elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
  const bool timed_out = (waited == 0);
  if (timed_out) {
    kill(pid, SIGKILL);
    waitpid(pid, &status, 0);
  }
  out = read_file(out_path);
  unlink(out_path.c_str());
  unlink(err_path.c_str());
  require(!timed_out, "child did not exit within " + std::to_string(kChildTimeoutSeconds) + " s");
  require(WIFEXITED(status), "child did not exit normally");
  const int code = WEXITSTATUS(status);
  require(code != kExitSetupFailed && code != kExitInitFailed && code != kExitFilterNotInstalled,
          "child setup failed (exit code " + std::to_string(code) + ")");
  return code;
}

// The application's own redirection of fd 1 after init must survive the exit-time handling.
void check_redirect_after_init(const std::string& dir) {
  std::string redir_path = dir + "/stdio_filter_redir_XXXXXX";
  const int redir_fd = mkstemp(redir_path.data());
  require(redir_fd >= 0, "could not create temp file in " + dir);
  close(redir_fd);

  std::string orig_out;
  double elapsed = 0;
  int code = 0;
  try {
    code = run_extra(Extra::RedirectAfterInit, dir, redir_path, orig_out, elapsed);
  } catch (...) {
    unlink(redir_path.c_str());
    throw;
  }
  const std::string redirected = read_file(redir_path);
  unlink(redir_path.c_str());

  std::vector<std::string> problems;
  if (code != 0)
    problems.push_back("child exit status " + std::to_string(code) + ", expected 0");
  std::string expected;
  for (int i = 1; i <= 50; ++i)
    expected += line_text("redir", i) + "\n";
  expected += std::string(kLateLine) + "\n";
  if (redirected != expected)
    problems.push_back("redirect target does not hold exactly the lines written after the "
                       "redirect (" +
                       std::to_string(redirected.size()) + " bytes)");
  if (!orig_out.empty())
    problems.push_back("original stdout received " + std::to_string(orig_out.size()) +
                       " bytes that belong to the redirected descriptor");
  if (!problems.empty()) {
    std::string msg = "application redirect of stdout was disturbed at exit:";
    for (const auto& p : problems)
      msg += "\n  " + p;
    throw std::runtime_error(msg);
  }
}

// Another process holding the filter pipe open must not make exit wait without bound.
void check_pipe_held_by_other_process(const std::string& dir) {
  std::string out;
  double elapsed = 0;
  const int code = run_extra(Extra::PipeHeldByOtherProcess, dir, "", out, elapsed);
  require(code == 0, "child exit status " + std::to_string(code) + ", expected 0");
  require(elapsed < kHeldPipeExitBoundSeconds,
          "exit took " + std::to_string(elapsed) + " s while another process held the pipe");
}

} // namespace

RUN_TEST("unit_gst_stdio_filter_exit_output_regression_test", [] {
  const char* tmp = std::getenv("TMPDIR");
  const std::string dir = (tmp && *tmp) ? tmp : "/tmp";
  std::string out_path = dir + "/stdio_filter_out_XXXXXX";
  std::string err_path = dir + "/stdio_filter_err_XXXXXX";
  const int out_fd = mkstemp(out_path.data());
  const int err_fd = mkstemp(err_path.data());
  if (out_fd < 0 || err_fd < 0) {
    if (out_fd >= 0) {
      close(out_fd);
      unlink(out_path.c_str());
    }
    if (err_fd >= 0) {
      close(err_fd);
      unlink(err_path.c_str());
    }
    require(false, "could not create temp files in " + dir);
  }

  std::cout.flush();
  std::fflush(nullptr);
  const pid_t pid = fork();
  if (pid < 0) {
    close(out_fd);
    close(err_fd);
    unlink(out_path.c_str());
    unlink(err_path.c_str());
    require(false, "fork failed");
  }
  if (pid == 0)
    run_child(out_fd, err_fd);
  close(out_fd);
  close(err_fd);

  int status = 0;
  const auto deadline =
      std::chrono::steady_clock::now() + std::chrono::seconds(kChildTimeoutSeconds);
  pid_t waited = 0;
  while ((waited = waitpid(pid, &status, WNOHANG)) == 0 &&
         std::chrono::steady_clock::now() < deadline)
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
  const bool timed_out = (waited == 0);
  if (timed_out) {
    kill(pid, SIGKILL);
    waitpid(pid, &status, 0);
  }

  const std::string out = read_file(out_path);
  const std::string err = read_file(err_path);
  unlink(out_path.c_str());
  unlink(err_path.c_str());

  require(!timed_out, "child did not exit within " + std::to_string(kChildTimeoutSeconds) + " s");
  require(WIFEXITED(status), "child did not exit normally (signal " +
                                 std::to_string(WIFSIGNALED(status) ? WTERMSIG(status) : -1) + ")");
  const int code = WEXITSTATUS(status);
  require(code != kExitSetupFailed && code != kExitInitFailed && code != kExitFilterNotInstalled,
          "child setup failed (exit code " + std::to_string(code) +
              "; 10=setup, 11=gst_init_once threw, 12=stdio filter not installed)");

  std::vector<std::string> problems;
  if (code != 0)
    problems.push_back("child exit status " + std::to_string(code) + ", expected 0");
  check_stream("stdout", "out", out, problems);
  check_stream("stderr", "err", err, problems);
  if (!problems.empty()) {
    std::string msg = "output lost at normal exit:";
    for (const auto& p : problems)
      msg += "\n  " + p;
    throw std::runtime_error(msg);
  }

  check_redirect_after_init(dir);
  check_pipe_held_by_other_process(dir);
})
