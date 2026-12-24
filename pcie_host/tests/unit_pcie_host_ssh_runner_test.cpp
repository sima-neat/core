#include "SshRunner.h"
#include "RemoteRuntime.h"

#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include <sys/resource.h>
#include <sys/wait.h>
#include <unistd.h>

namespace pcie_internal = simaai::neat::pcie::internal;

namespace {

using Clock = std::chrono::steady_clock;
using std::chrono::milliseconds;
using std::chrono::seconds;

void require(const bool condition, const std::string& message) {
  if (!condition) {
    throw std::runtime_error(message);
  }
}

std::string elapsed_ms(const Clock::time_point start) {
  return std::to_string(std::chrono::duration_cast<milliseconds>(Clock::now() - start).count()) +
         " ms";
}

std::string read_file(const std::filesystem::path& path) {
  std::ifstream in(path);
  return {std::istreambuf_iterator<char>(in), {}};
}

struct Directory {
  std::filesystem::path path;
  Directory() {
    char name[] = "/tmp/neat-pcie-ssh-runner-XXXXXX";
    const char* created = mkdtemp(name);
    require(created != nullptr, "mkdtemp failed");
    path = created;
  }
  ~Directory() {
    std::error_code ec;
    std::filesystem::remove_all(path, ec);
  }
};

struct SearchPath {
  std::optional<std::string> previous;
  explicit SearchPath(const std::filesystem::path& directory) {
    if (const char* value = std::getenv("PATH")) {
      previous = value;
    }
    const std::string path = directory.string() + ":" + previous.value_or("/usr/bin:/bin");
    require(setenv("PATH", path.c_str(), 1) == 0, "cannot set test executable search path");
  }
  ~SearchPath() {
    if (previous) {
      setenv("PATH", previous->c_str(), 1);
    } else {
      unsetenv("PATH");
    }
  }
};

// Keeps the runner's output pipe open from the background until the file $1 is removed, which
// happens after the measured call returns, and for at most 5 s. It creates $1.started once it
// holds the pipe and finds the file. The job ends by itself, so the test never signals a process
// ID that may have been reused.
constexpr const char* kHoldOutput = "timeout 5 sh -c '[ -e \"$0\" ] && : >\"$0.started\"; "
                                    "while [ -e \"$0\" ]; do sleep 0.05; done' \"$1\" &";

// Runs `script` with a fresh file path as $1 and checks that it returns within `bound`. The file
// exists while the command runs and is removed when this returns. The script must create
// $1.started once its background job holds the output pipe; otherwise the timing proves nothing.
pcie_internal::CommandResult run_bounded(const std::string& script, const milliseconds timeout,
                                         const milliseconds bound, const std::string& name) {
  Directory directory;
  const auto hold = directory.path / "hold";
  std::ofstream(hold).close();
  require(std::filesystem::exists(hold), "fixture error: cannot create " + hold.string());
  const auto start = Clock::now();
  auto result =
      pcie_internal::SshRunner::run_for({"/bin/sh", "-c", script, "sh", hold.string()}, timeout);
  const bool in_time = Clock::now() - start < bound;
  const std::string took = elapsed_ms(start);

  const std::filesystem::path started = hold.string() + ".started";
  const auto wait_until = Clock::now() + seconds(2);
  while (!std::filesystem::exists(started) && Clock::now() < wait_until) {
    std::this_thread::sleep_for(milliseconds(10));
  }
  require(std::filesystem::exists(started),
          "fixture error: " + name + ": the background job never held the output pipe");
  require(in_time, name + " returned after " + took +
                       "; a process that inherited the output pipe must not delay the runner");
  return result;
}

// The background writer records its PID, and the command exits only after the writer has
// written more than 128 KiB (wchar in /proc/<pid>/io, which also counts the few bytes of its PID
// record). The writer keeps writing until the runner closes its pipe, or for 4 s at the latest.
constexpr const char* kFloodOutput =
    "timeout 4 sh -c 'echo $$ >\"$0.pid\"; exec yes' \"$1\" & "
    "until [ -s \"$1.pid\" ] && [ \"$(sed -n 's/^wchar: //p' \"/proc/$(cat \"$1.pid\")/io\" "
    "2>/dev/null)\" -gt 131072 ] 2>/dev/null; do sleep 0.01; done; : >\"$1.started\"";

void test_background_writers_do_not_delay_return() {
  const auto timed = run_bounded(std::string(kHoldOutput) + " exec sleep 5", milliseconds(100),
                                 seconds(1), "timed-out command with a background job");
  require(timed.timed_out && timed.exit_code == 124,
          "timed-out command must report timed_out and exit 124");

  const auto finished = run_bounded(std::string(kHoldOutput) + " echo hello", seconds(2),
                                    seconds(1), "finished command with a background job");
  require(!finished.timed_out && finished.exit_code == 0 &&
              finished.output.find("hello") != std::string::npos,
          "finished command with a background job must keep its exit status and output");

  const auto flooded = run_bounded(kFloodOutput, seconds(2), seconds(1),
                                   "finished command with a continuously writing background job");
  // Everything the writer wrote before the command exited is captured, so more than 64 KiB of
  // its output shows that it was running and the runner was reading it.
  require(!flooded.timed_out && flooded.exit_code == 0 && flooded.output.rfind("y\ny\n", 0) == 0 &&
              flooded.output.size() > 65536,
          "continuously writing background job must not change the exit status, got exit " +
              std::to_string(flooded.exit_code) + " and " + std::to_string(flooded.output.size()) +
              " bytes starting \"" + flooded.output.substr(0, 64) + "\"");
}

void test_large_output_is_complete() {
  std::string expected;
  for (int i = 1; i <= 200000; ++i) {
    expected += std::to_string(i) + "\n";
  }
  const auto start = Clock::now();
  const auto result =
      pcie_internal::SshRunner::run_for({"/bin/sh", "-c", "seq 1 200000"}, seconds(3));
  require(Clock::now() - start < seconds(3), "large output took " + elapsed_ms(start));
  require(!result.timed_out && result.exit_code == 0 && result.output == expected,
          "large command output must be captured completely (got " +
              std::to_string(result.output.size()) + " of " + std::to_string(expected.size()) +
              " bytes)");
}

// Runs a command that writes to stdout and stderr from a forked copy of this process with the
// descriptors in `closed` closed, so the runner's pipe lands on descriptors 0-2 while the test's
// own descriptors stay open. A nonzero `descriptor_limit` also lowers RLIMIT_NOFILE. Returns the
// runner's result as "<exit code>:<output>".
std::string run_with_closed_descriptors(const std::vector<int>& closed,
                                        const rlim_t descriptor_limit) {
  Directory directory;
  const auto report = directory.path / "result";
  std::cout.flush();
  std::cerr.flush();
  const pid_t pid = ::fork();
  require(pid >= 0, "fork failed");
  if (pid == 0) {
    for (const int fd : closed) {
      ::close(fd);
    }
    const rlimit limit{descriptor_limit, descriptor_limit};
    int code = 1;
    try {
      if (descriptor_limit == 0 || ::setrlimit(RLIMIT_NOFILE, &limit) == 0) {
        const auto result = pcie_internal::SshRunner::run_for(
            {"/bin/sh", "-c", "echo out; echo err >&2"}, seconds(2));
        std::ofstream(report) << result.exit_code << ":" << result.output;
        code = result.timed_out ? 2 : 0;
      }
    } catch (...) {
    }
    _exit(code);
  }
  int status = 0;
  while (::waitpid(pid, &status, 0) < 0 && errno == EINTR) {
  }
  require(WIFEXITED(status) && WEXITSTATUS(status) == 0,
          "runner caller with closed standard descriptors failed");
  return read_file(report);
}

void test_closed_standard_descriptors_keep_output() {
  // The read end lands on 1, 2, 1 and 0; the write end on 2 and 1 in the last two cases.
  const std::vector<std::vector<int>> cases{{1}, {2}, {1, 2}, {0, 1, 2}};
  for (const auto& closed : cases) {
    std::string name = "closed standard descriptors";
    for (const int fd : closed) {
      name += " " + std::to_string(fd);
    }
    const std::string result = run_with_closed_descriptors(closed, 0);
    require(result == "0:out\nerr\n",
            name + ": command output must be captured from stdout and stderr, got \"" + result +
                "\"");
  }

  // The pipe takes descriptors 0 and 1, and descriptor 2 is beyond the limit, so stderr cannot
  // be redirected and the command must not start.
  const std::string result = run_with_closed_descriptors({0, 1}, 2);
  require(result == "127:",
          "a command whose stderr cannot be redirected must not start, got \"" + result + "\"");
}

std::set<std::string> open_pipes() {
  std::set<std::string> pipes;
  for (const auto& entry : std::filesystem::directory_iterator("/proc/self/fd")) {
    std::error_code ec;
    const std::string target = std::filesystem::read_symlink(entry.path(), ec).string();
    if (!ec && target.rfind("pipe:[", 0) == 0) {
      pipes.insert(target);
    }
  }
  return pipes;
}

// Command A keeps its output pipe open while command B starts. B's process must not
// inherit A's pipe, or B and anything it leaves running would hold A's output open.
void test_concurrent_commands_do_not_share_output_pipes() {
  const auto start = Clock::now();
  const auto before = open_pipes();
  std::atomic<bool> a_done{false};
  pcie_internal::CommandResult a_result;
  std::exception_ptr a_error;
  std::thread a([&] {
    try {
      a_result = pcie_internal::SshRunner::run_for({"/bin/sh", "-c", "sleep 2"}, seconds(5));
    } catch (...) {
      a_error = std::current_exception();
    }
    a_done = true;
  });

  std::string failure;
  std::string a_pipe;
  pcie_internal::CommandResult b_result;
  try {
    const auto wait_until = Clock::now() + seconds(1);
    while (a_pipe.empty() && failure.empty() && !a_done && Clock::now() < wait_until) {
      std::vector<std::string> added;
      for (const auto& pipe : open_pipes()) {
        if (before.count(pipe) == 0) {
          added.push_back(pipe);
        }
      }
      if (added.size() == 1) {
        a_pipe = added.front();
      } else if (added.size() > 1) {
        failure = "fixture error: more than one new pipe while waiting for command A";
      } else {
        std::this_thread::sleep_for(milliseconds(5));
      }
    }
    if (failure.empty() && a_pipe.empty()) {
      failure = "fixture error: command A's output pipe did not appear in /proc/self/fd";
    } else if (failure.empty() && a_done) {
      failure = "fixture error: command A finished before command B started";
    } else if (failure.empty()) {
      b_result =
          pcie_internal::SshRunner::run_for({"/bin/sh", "-c", "ls -l /proc/$$/fd"}, seconds(2));
      if (a_done) {
        failure = "fixture error: command A finished while command B was running";
      }
    }
  } catch (const std::exception& e) {
    failure = std::string("fixture error: ") + e.what();
  }
  a.join();

  require(failure.empty(), failure);
  require(!a_error && !a_result.timed_out && a_result.exit_code == 0,
          "command A must finish normally");
  require(!b_result.timed_out && b_result.exit_code == 0 &&
              b_result.output.find("pipe:[") != std::string::npos,
          "fixture error: command B could not list its descriptors: " + b_result.output);
  require(b_result.output.find(a_pipe) == std::string::npos,
          "command B inherited command A's output pipe " + a_pipe);
  require(Clock::now() - start < seconds(3), "concurrent command check took " + elapsed_ms(start));
}

// Fake ssh/scp prelude for ForkAfterAuthentication yes: unless the call passes =no, the tool exits
// 0 at once and runs 0.3 s later in the background.
constexpr const char* kForkAfterAuthentication =
    "#!/bin/sh\ncase \"$FORKED $* \" in 1*|*\" ForkAfterAuthentication=no \"*) ;; "
    "*) FORKED=1 \"$0\" \"$@\" & exit 0;; esac\nsleep 0.3\n";

void require_foreground_unshared(const std::filesystem::path& arguments,
                                 const std::string& destination, const std::string& name) {
  const std::string args = read_file(arguments);
  const auto target = args.find("\n" + destination);
  for (const std::string option : {"ControlPath=none", "ForkAfterAuthentication=no"}) {
    const auto found = args.find("\n-o\n" + option + "\n");
    require(found != std::string::npos && target != std::string::npos && found < target,
            name + " must pass -o " + option + " before the destination:\n" + args);
  }
}

void test_upload_uses_foreground_unshared_ssh() {
  Directory directory;
  for (const std::string tool : {"ssh", "scp"}) {
    const auto fake = directory.path / tool;
    std::ofstream(fake) << kForkAfterAuthentication << "printf '%s\\n' \"$@\" > "
                        << pcie_internal::SshRunner::shell_escape(
                               (directory.path / (tool + "-arguments")).string())
                        << "\n";
    std::filesystem::permissions(fake, std::filesystem::perms::owner_all);
  }
  const auto model = directory.path / "model.tar.gz";
  std::ofstream(model) << "model";

  SearchPath search(directory.path);
  simaai::neat::pcie::ConnectionOptions connection;
  connection.card_host = "card.example";
  const pcie_internal::RemoteRuntime runtime(connection);
  (void)runtime.upload_file(model.string());
  require_foreground_unshared(directory.path / "ssh-arguments", "sima@card.example\n", "ssh");
  require_foreground_unshared(directory.path / "scp-arguments", "sima@card.example:", "scp");
}

// Starts queue 0 through a fake ssh that runs `prelude`, then the start script locally with the
// card's paths moved into a private directory, and checks that start returns the builder's PID.
void require_start_returns_builder_pid(const std::string& prelude) {
  Directory directory;
  const auto& dir = directory.path;
  std::filesystem::create_directories(dir / "run");
  std::filesystem::create_directories(dir / "log");
  const auto pidfile = dir / "run" / "q0.pid";
  const auto builder = dir / "pcie-pipeline-builder";
  std::ofstream(builder) << "#!/bin/sh\necho $$ >"
                         << pcie_internal::SshRunner::shell_escape(pidfile.string())
                         << "\nexec sleep 1\n";
  const auto ssh = dir / "ssh";
  std::ofstream(ssh) << prelude << "for script; do :; done\n"
                     << "exec /bin/bash -c \"$(printf '%s' \"$script\" | sed"
                     << " -e 's#/run/sima-neat/pcie#" << (dir / "run").string() << "#g'"
                     << " -e 's#/var/log/sima-neat/pcie#" << (dir / "log").string() << "#g'"
                     << " -e 's#/usr/bin/pcie-pipeline-builder#" << builder.string() << "#g')\"\n";
  for (const auto& tool : {builder, ssh}) {
    std::filesystem::permissions(tool, std::filesystem::perms::owner_all);
  }

  SearchPath search(dir);
  simaai::neat::pcie::ConnectionOptions connection;
  connection.card_host = "card.example";
  const int launched_pid = pcie_internal::RemoteRuntime(connection).start(0, "/tmp/model", {});
  require(launched_pid == std::stoi(read_file(pidfile)),
          "start returned " + std::to_string(launched_pid) + ", not the builder's PID " +
              read_file(pidfile));
}

// Output that the user's SSH or shell configuration writes without ending its line must not hide
// the owner record of a builder that started.
void test_start_record_follows_unterminated_output() {
  require_start_returns_builder_pid("#!/bin/sh\nprintf 'notice:'\n");
}

// SSH must not return before the card sends the launch record, whatever the SSH configuration.
void test_start_waits_for_delayed_launch_record() {
  require_start_returns_builder_pid(kForkAfterAuthentication);
}

// A stop that fails on the card after a delay must throw, so the caller keeps its retry state.
void test_stop_reports_delayed_failure() {
  Directory directory;
  const auto ssh = directory.path / "ssh";
  std::ofstream(ssh) << kForkAfterAuthentication << "echo still_running_after_sigterm\nexit 13\n";
  std::filesystem::permissions(ssh, std::filesystem::perms::owner_all);

  SearchPath search(directory.path);
  simaai::neat::pcie::ConnectionOptions connection;
  connection.card_host = "card.example";
  const pcie_internal::RemoteRuntime runtime(connection);
  for (const bool unclaimed : {false, true}) {
    std::string error;
    try {
      if (unclaimed) {
        runtime.stop_process(1234, "/tmp/sima-neat-pcie-1-model.tar.gz");
      } else {
        runtime.stop(0, 1234);
      }
    } catch (const std::runtime_error& e) {
      error = e.what();
    }
    require(error.find("exit=13") != std::string::npos,
            "a stop that fails after a delay must report exit 13, got \"" + error + "\"");
  }
}

void test_child_cleanup_shell() {
  const std::string cleanup = pcie_internal::RemoteRuntime::child_cleanup_shell_function();
  const auto normal = pcie_internal::SshRunner::run(
      {"/bin/bash", "-c",
       cleanup + "sleep 30 & launched_pid=$!; owner_pid=$$; "
                 "terminate_launched; rc=$?; "
                 "kill -0 \"$owner_pid\" >/dev/null 2>&1 || exit 21; exit $rc"},
      5);
  require(normal.exit_code == 0 && !normal.timed_out,
          "normal launched child was not terminated and reaped");

  const auto ignores_term = pcie_internal::SshRunner::run(
      {"/bin/bash", "-c",
       cleanup + "( trap \"\" TERM; exec sleep 30 ) & launched_pid=$!; "
                 "sleep 0.1; terminate_launched"},
      5);
  require(ignores_term.exit_code == 0 && !ignores_term.timed_out,
          "SIGTERM-ignoring child was not killed and reaped");

  const auto preserves_owner = pcie_internal::SshRunner::run(
      {"/bin/bash", "-c",
       cleanup + "sleep 30 & owner_pid=$!; sleep 30 & launched_pid=$!; "
                 "terminate_launched; rc=$?; "
                 "kill -0 \"$owner_pid\" >/dev/null 2>&1 || exit 22; "
                 "kill -TERM \"$owner_pid\"; wait \"$owner_pid\" 2>/dev/null; "
                 "exit $rc"},
      5);
  require(preserves_owner.exit_code == 0 && !preserves_owner.timed_out,
          "launched-child cleanup affected the existing owner");
}

// Only a complete launched_pid line is an owner record. Output cut inside the line, for example
// after a timeout, or the marker inside other text, must not yield a PID that may belong to
// another process.
void test_launched_pid_record_must_be_a_complete_line() {
  for (const std::string output :
       {"launched_pid=12345\nqueue_busy\n", "launched_pid=12345\r\nqueue_busy\r\n",
        "launched_pid=12345\nprevious_launched_pid=123\n"}) {
    require(pcie_internal::RemoteRuntime::parse_launched_pid(output) == 12345,
            "the launched_pid line must be accepted from \"" + output + "\"");
  }
  for (const std::string output :
       {"launched_pid=123", "launched_pid=123\r", "launched_pid=", "launched_pid=12x45\n",
        "previous_launched_pid=123\n", "note: launched_pid=123\n"}) {
    bool rejected = false;
    try {
      (void)pcie_internal::RemoteRuntime::parse_launched_pid(output);
    } catch (const std::runtime_error&) {
      rejected = true;
    }
    require(rejected,
            "incomplete, malformed or embedded launched PID was accepted: \"" + output + "\"");
  }
}

void test_start_failure_cleanup_classification() {
  for (const int exit_code : {9, 10, 11, 12, 14, 15, 16}) {
    require(pcie_internal::RemoteRuntime::start_failure_cleanup_safe(exit_code, false),
            "known cleanup-safe start failure was not classified as safe");
  }
  for (const int exit_code : {1, 17, 18, 255}) {
    require(!pcie_internal::RemoteRuntime::start_failure_cleanup_safe(exit_code, false),
            "ambiguous start failure was classified as cleanup-safe");
  }
  require(!pcie_internal::RemoteRuntime::start_failure_cleanup_safe(9, true),
          "timed-out start was classified as cleanup-safe");

  const pcie_internal::RemoteStartError error("cleanup failed", false, 1234);
  require(!error.cleanup_safe() && error.launched_pid() == 1234,
          "remote start failure did not preserve its launched PID");
}

} // namespace

int main() {
  try {
    const std::string escaped = pcie_internal::SshRunner::shell_escape("ab'cd");
    if (escaped != "'ab'\\''cd'") {
      throw std::runtime_error("shell escape mismatch");
    }
    const auto ok = pcie_internal::SshRunner::run({"/bin/sh", "-c", "echo hello"}, 2);
    if (ok.exit_code != 0 || ok.output.find("hello") == std::string::npos) {
      throw std::runtime_error("expected echo command to succeed");
    }
    const auto bad = pcie_internal::SshRunner::run({"/bin/sh", "-c", "exit 7"}, 2);
    if (bad.exit_code != 7) {
      throw std::runtime_error("expected exit code 7");
    }
    const auto timed =
        pcie_internal::SshRunner::run_for({"/bin/sleep", "2"}, std::chrono::milliseconds(50));
    if (!timed.timed_out) {
      throw std::runtime_error("expected millisecond command timeout");
    }
    const std::string first =
        pcie_internal::RemoteRuntime::unique_remote_upload_path("/first/model.tar.gz");
    const std::string second =
        pcie_internal::RemoteRuntime::unique_remote_upload_path("/second/model.tar.gz");
    if (first == second) {
      throw std::runtime_error("remote upload paths must be unique");
    }
    if (first.find("/tmp/sima-neat-pcie-") != 0 ||
        first.rfind("-model.tar.gz") != first.size() - std::string("-model.tar.gz").size()) {
      throw std::runtime_error("unexpected remote upload path: " + first);
    }
    if (!pcie_internal::RemoteRuntime::is_managed_upload_path(first)) {
      throw std::runtime_error("generated remote upload path must be managed");
    }
    const int launched_pid = pcie_internal::RemoteRuntime::parse_launched_pid(
        "Warning: known host added\nlaunched_pid=12345\n");
    if (launched_pid != 12345) {
      throw std::runtime_error("launched PID parsing mismatch");
    }
    bool rejected_missing_pid = false;
    try {
      (void)pcie_internal::RemoteRuntime::parse_launched_pid("queue ready\n");
    } catch (const std::runtime_error&) {
      rejected_missing_pid = true;
    }
    if (!rejected_missing_pid) {
      throw std::runtime_error("remote start output without a launched PID must be rejected");
    }
    test_launched_pid_record_must_be_a_complete_line();
    test_start_record_follows_unterminated_output();
    const pcie_internal::RemoteStatus matching_status{.state = "ready", .pid = launched_pid};
    const pcie_internal::RemoteStatus replacement_status{.state = "ready", .pid = launched_pid + 1};
    if (!pcie_internal::RemoteRuntime::status_owner_matches(matching_status, launched_pid) ||
        pcie_internal::RemoteRuntime::status_owner_matches(replacement_status, launched_pid)) {
      throw std::runtime_error("remote readiness must remain bound to the launched PID");
    }
    for (const std::string path : {"/tmp/model.tar.gz", "/tmp/sima-neat-pcie-../model.tar.gz",
                                   "/var/tmp/sima-neat-pcie-model.tar.gz"}) {
      if (pcie_internal::RemoteRuntime::is_managed_upload_path(path)) {
        throw std::runtime_error("unsafe remote upload path accepted: " + path);
      }
    }
    test_child_cleanup_shell();
    test_start_failure_cleanup_classification();
    test_background_writers_do_not_delay_return();
    test_large_output_is_complete();
    test_closed_standard_descriptors_keep_output();
    test_concurrent_commands_do_not_share_output_pipes();
    test_upload_uses_foreground_unshared_ssh();
    test_start_waits_for_delayed_launch_record();
    test_stop_reports_delayed_failure();
    std::cout << "[PASS] ssh runner\n";
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "[FAIL] " << e.what() << "\n";
    return 1;
  }
}
