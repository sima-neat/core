// Output written through C stdio just before a normal process exit must reach the original
// stdout/stderr even though gst_init_once() has put the stdio filter in front of them.
#include "gst/GstInit.h"
#include "test_main.h"

#include <cerrno>
#include <chrono>
#include <clocale>
#include <csignal>
#include <fcntl.h>
#include <cstdio>
#include <cstdlib>
#include <cwchar>
#include <fstream>
#include <functional>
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
// One page: less than the ~9 KiB each stream buffers in write_lines_and_exit().
constexpr int kSmallPipeSize = 4096;
constexpr int kChildTimeoutSeconds = 60;
// Well above the filter's 1 s exit bound, so only an unbounded wait fails.
constexpr int kExitBoundSeconds = 20;
constexpr const char* kTail = "unterminated-tail";
constexpr const char* kLateLine = "late-direct-write";

// Distinct child exit codes so a setup problem cannot be mistaken for the bug.
constexpr int kExitSetupFailed = 10;
constexpr int kExitInitFailed = 11;
constexpr int kExitFilterNotInstalled = 12;
constexpr int kExitFromCleanup = 20;

std::string line_text(const char* prefix, int i) {
  char buf[32];
  std::snprintf(buf, sizeof(buf), "%s-%04d", prefix, i);
  return buf;
}

std::string read_file(const std::string& path) {
  std::ifstream in(path, std::ios::binary);
  std::ostringstream ss;
  ss << in.rdbuf();
  return ss.str();
}

struct TempFile {
  std::string path;
  int fd = -1;

  TempFile(const std::string& dir, const char* stem) : path(dir + "/" + stem + "_XXXXXX") {
    fd = mkstemp(path.data());
    require(fd >= 0, "could not create a temp file in " + dir);
  }
  ~TempFile() {
    if (fd >= 0)
      close(fd);
    unlink(path.c_str());
  }
  TempFile(const TempFile&) = delete;
  TempFile& operator=(const TempFile&) = delete;
};

struct ChildResult {
  int code = 0;
  std::string out;
  std::string err;
};

// Forks `body` with stdout and stderr on new temp files (stdout on `stdout_fd` when given), kills
// it after `timeout_seconds` and returns its exit code and output. `body` must end the process.
ChildResult run_in_child(const std::string& scenario, const std::string& dir,
                         const std::function<void()>& body, int timeout_seconds,
                         int stdout_fd = -1) {
  TempFile out(dir, "stdio_filter_out");
  TempFile err(dir, "stdio_filter_err");
  std::cout.flush();
  std::fflush(nullptr);
  const pid_t pid = fork();
  require(pid >= 0, "fork failed");
  if (pid == 0) {
    if (dup2(stdout_fd >= 0 ? stdout_fd : out.fd, STDOUT_FILENO) < 0 ||
        dup2(err.fd, STDERR_FILENO) < 0)
      _exit(kExitSetupFailed);
    setenv("SIMA_GST_SUPPRESS_DEVICE_LOGS", "1", 1);
    // Pin quiet verbosity so debug lines are dropped whatever the caller's environment is.
    unsetenv("SIMA_NEAT_VERBOSE_LEVEL");
    unsetenv("SIMA_NEAT_VERBOSE_TOPICS");
    body();
    _exit(kExitSetupFailed);
  }

  int status = 0;
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(timeout_seconds);
  pid_t waited = 0;
  while ((waited = waitpid(pid, &status, WNOHANG)) == 0 &&
         std::chrono::steady_clock::now() < deadline)
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
  if (waited == 0) {
    kill(pid, SIGKILL);
    waitpid(pid, &status, 0);
  }

  ChildResult result;
  result.out = read_file(out.path);
  result.err = read_file(err.path);
  require(waited != 0,
          scenario + ": child did not exit within " + std::to_string(timeout_seconds) + " s");
  require(WIFEXITED(status), scenario + ": child did not exit normally (signal " +
                                 std::to_string(WIFSIGNALED(status) ? WTERMSIG(status) : -1) + ")");
  result.code = WEXITSTATUS(status);
  require(result.code != kExitSetupFailed && result.code != kExitInitFailed &&
              result.code != kExitFilterNotInstalled,
          scenario + ": child setup failed (exit code " + std::to_string(result.code) +
              "; 10=setup, 11=gst_init_once threw, 12=stdio filter not installed)");
  return result;
}

// Runs in the child: installs the filter, or exits with a setup code if it is not in place.
void install_filter() {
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
}

// Runs in the child: leaves both filter pipes less room than the output the scenario buffers.
void shrink_filter_pipes() {
  for (int fd : {STDOUT_FILENO, STDERR_FILENO}) {
    // EBUSY until the forwarder has read what init wrote.
    for (int tries = 0; fcntl(fd, F_SETPIPE_SZ, kSmallPipeSize) < 0; ++tries) {
      if (errno != EBUSY || tries == 500)
        _exit(kExitSetupFailed);
      std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
  }
}

[[noreturn]] void write_lines_and_exit(bool small_pipes) {
  install_filter();
  if (small_pipes)
    shrink_filter_pipes();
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

void throw_if_problems(const char* what, const std::vector<std::string>& problems) {
  if (problems.empty())
    return;
  std::string msg = what;
  for (const auto& p : problems)
    msg += "\n  " + p;
  throw std::runtime_error(msg);
}

void check_output_kept_at_exit(const std::string& dir, const std::string& scenario,
                               bool small_pipes) {
  const ChildResult r =
      run_in_child(scenario, dir, [=] { write_lines_and_exit(small_pipes); }, kChildTimeoutSeconds);
  std::vector<std::string> problems;
  if (r.code != 0)
    problems.push_back("child exit status " + std::to_string(r.code) + ", expected 0");
  check_stream("stdout", "out", r.out, problems);
  check_stream("stderr", "err", r.err, problems);
  throw_if_problems((scenario + ": output lost or unfiltered at normal exit:").c_str(), problems);
}

// Registered before gst_init_once(), so it runs after the stdio filter's own exit handler.
void write_late_line() {
  const std::string line = std::string(kLateLine) + "\n";
  (void)!write(STDOUT_FILENO, line.data(), line.size());
}

// The application's own redirection of fd 1 after init must survive the exit-time handling.
void check_redirect_after_init(const std::string& dir) {
  TempFile redir(dir, "stdio_filter_redir");
  const ChildResult r = run_in_child(
      "redirect after init", dir,
      [&] {
        std::atexit(write_late_line);
        install_filter();
        // Never closed: keeps a writer on the filter pipe so only the drain's pipe check decides.
        if (dup(STDOUT_FILENO) < 0 || dup2(redir.fd, STDOUT_FILENO) < 0)
          _exit(kExitSetupFailed);
        for (int i = 1; i <= 50; ++i)
          std::fprintf(stdout, "%s\n", line_text("redir", i).c_str());
        std::exit(0);
      },
      kChildTimeoutSeconds);

  std::vector<std::string> problems;
  if (r.code != 0)
    problems.push_back("child exit status " + std::to_string(r.code) + ", expected 0");
  std::string lines;
  for (int i = 1; i <= 50; ++i)
    lines += line_text("redir", i) + "\n";
  const std::string late = std::string(kLateLine) + "\n";
  // The late line bypasses stdio, so it may land before or after the buffered lines.
  const std::string redirected = read_file(redir.path);
  if (redirected != lines + late && redirected != late + lines)
    problems.push_back("redirect target does not hold exactly the lines written after the "
                       "redirect (" +
                       std::to_string(redirected.size()) + " bytes)");
  if (!r.out.empty())
    problems.push_back("original stdout received " + std::to_string(r.out.size()) +
                       " bytes that belong to the redirected descriptor");
  throw_if_problems("application redirect of stdout was disturbed at exit:", problems);
}

// Another process holding the filter pipe open must not make exit wait without bound.
void check_pipe_held_by_other_process(const std::string& dir) {
  const ChildResult r = run_in_child(
      "pipe held by another process", dir,
      [] {
        install_filter();
        const pid_t parent = getpid();
        const pid_t holder = fork();
        if (holder < 0)
          _exit(kExitSetupFailed);
        if (holder == 0) {
          prctl(PR_SET_PDEATHSIG, SIGKILL);
          if (getppid() != parent)
            _exit(0);
          for (;;)
            pause();
        }
        std::fputs("held-pipe-line\n", stdout);
        std::exit(0);
      },
      kExitBoundSeconds);
  require(r.code == 0, "pipe held by another process: child exit status " + std::to_string(r.code) +
                           ", expected 0");
}

// Proves the filter's exit handler returned: registered before init, so it runs after it.
void exit_from_cleanup() {
  _exit(kExitFromCleanup);
}

[[noreturn]] void fill_filter_pipe_and_exit() {
  std::atexit(exit_from_cleanup);
  install_filter();
  // The forwarder blocks on the unread pipe; keep writing until the filter pipe is full.
  const int flags = fcntl(STDOUT_FILENO, F_GETFL);
  if (flags < 0 || fcntl(STDOUT_FILENO, F_SETFL, flags | O_NONBLOCK) != 0)
    _exit(kExitSetupFailed);
  for (int i = 0, idle_ms = 0; idle_ms < 200; ++i) {
    const std::string line = line_text("fill", i) + "\n";
    if (write(STDOUT_FILENO, line.data(), line.size()) > 0) {
      idle_ms = 0;
      continue;
    }
    if (errno != EAGAIN)
      _exit(kExitSetupFailed);
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
    idle_ms += 10;
  }
  static char out_buf[kStreamBufSize];
  if (fcntl(STDOUT_FILENO, F_SETFL, flags) != 0 ||
      setvbuf(stdout, out_buf, _IOFBF, sizeof(out_buf)) != 0)
    _exit(kExitSetupFailed);
  for (int i = 1; i <= 100; ++i)
    std::fprintf(stdout, "%s\n", line_text("stalled", i).c_str());
  std::exit(0);
}

// Buffers about 50 KiB behind one-page filter and reader pipes, so the reader stalls mid-drain.
[[noreturn]] void stall_mid_drain_and_exit() {
  std::atexit(exit_from_cleanup);
  install_filter();
  shrink_filter_pipes();
  static char out_buf[kStreamBufSize];
  if (setvbuf(stdout, out_buf, _IOFBF, sizeof(out_buf)) != 0)
    _exit(kExitSetupFailed);
  for (int i = 1; i <= 4000; ++i)
    std::fprintf(stdout, "%s\n", line_text("stalled", i).c_str());
  std::exit(0);
}

// 4000 wide characters fit a one-page pipe as a count, but their 16000 UTF-8 bytes do not fit
// the filter pipe and the forwarder's 8 KiB line buffer together.
[[noreturn]] void stall_wide_stream_and_exit() {
  std::atexit(exit_from_cleanup);
  install_filter();
  shrink_filter_pipes();
  if (std::setlocale(LC_CTYPE, "C.UTF-8") == nullptr || std::fwide(stdout, 1) <= 0)
    _exit(kExitSetupFailed);
  for (int i = 0; i < 4000; ++i)
    std::fputwc(L'\U0001F600', stdout);
  std::exit(0);
}

// A reader of stdout that stays open without reading must not keep exit in the filter's handler.
void check_stalled_reader(const std::string& dir, const std::string& scenario,
                          const std::function<void()>& body, int reader_pipe_size) {
  int fds[2];
  require(pipe(fds) == 0, "pipe failed");
  ChildResult r;
  try {
    require(reader_pipe_size == 0 || fcntl(fds[1], F_SETPIPE_SZ, reader_pipe_size) >= 0,
            scenario + ": could not resize the reader pipe");
    r = run_in_child(scenario, dir, body, kExitBoundSeconds, fds[1]);
  } catch (...) {
    close(fds[0]);
    close(fds[1]);
    throw;
  }
  close(fds[0]);
  close(fds[1]);
  require(r.code == kExitFromCleanup, scenario + ": child exit status " + std::to_string(r.code) +
                                          ", expected the cleanup handler's " +
                                          std::to_string(kExitFromCleanup));
}

} // namespace

RUN_TEST("unit_gst_stdio_filter_exit_output_regression_test", [] {
  const char* tmp = std::getenv("TMPDIR");
  const std::string dir = (tmp && *tmp) ? tmp : "/tmp";
  check_output_kept_at_exit(dir, "output kept", false);
  check_output_kept_at_exit(dir, "buffer larger than the pipe", true);
  check_redirect_after_init(dir);
  check_pipe_held_by_other_process(dir);
  check_stalled_reader(dir, "stalled reader", fill_filter_pipe_and_exit, 0);
  check_stalled_reader(dir, "reader stalls mid-drain", stall_mid_drain_and_exit, kSmallPipeSize);
  check_stalled_reader(dir, "wide stream, stalled reader", stall_wide_stream_and_exit,
                       kSmallPipeSize);
})
