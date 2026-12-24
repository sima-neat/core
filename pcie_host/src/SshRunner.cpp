#include "SshRunner.h"

#include <algorithm>
#include <array>
#include <cerrno>
#include <chrono>
#include <csignal>
#include <cstring>
#include <fcntl.h>
#include <poll.h>
#include <stdexcept>
#include <string>
#include <sys/ioctl.h>
#include <sys/wait.h>
#include <unistd.h>

namespace simaai::neat::pcie::internal {
namespace {

// Output growth is the only post-fork step that can throw. On failure, keep the
// captured prefix and stop capturing, so the child is still supervised and reaped.
void append_output(std::string& output, bool& capturing, const char* data,
                   const std::size_t size) noexcept {
  if (!capturing) {
    return;
  }
  try {
    output.append(data, size);
  } catch (...) {
    capturing = false;
  }
}

} // namespace

std::string SshRunner::shell_escape(const std::string& value) {
  std::string out = "'";
  for (const char ch : value) {
    if (ch == '\'') {
      out += "'\\''";
    } else {
      out.push_back(ch);
    }
  }
  out += "'";
  return out;
}

CommandResult SshRunner::run(const std::vector<std::string>& args, const int timeout_sec) {
  const int effective_timeout = timeout_sec > 0 ? timeout_sec : 1;
  return run_for(args, std::chrono::seconds(effective_timeout));
}

CommandResult SshRunner::run_for(const std::vector<std::string>& args,
                                 const std::chrono::milliseconds timeout) {
  if (args.empty()) {
    throw std::invalid_argument("SshRunner::run requires a command");
  }

  std::vector<char*> argv;
  argv.reserve(args.size() + 1);
  for (const auto& arg : args) {
    argv.push_back(const_cast<char*>(arg.c_str()));
  }
  argv.push_back(nullptr);

  // Both ends are close-on-exec, so a command started concurrently by another
  // runner call cannot inherit them and hold this command's output open.
  int pipefd[2] = {-1, -1};
  if (::pipe2(pipefd, O_CLOEXEC) != 0) {
    throw std::runtime_error(std::string("pipe failed: ") + std::strerror(errno));
  }
  const int read_flags = ::fcntl(pipefd[0], F_GETFL);
  if (read_flags < 0 || ::fcntl(pipefd[0], F_SETFL, read_flags | O_NONBLOCK) != 0) {
    const int error = errno;
    ::close(pipefd[0]);
    ::close(pipefd[1]);
    throw std::runtime_error(std::string("pipe setup failed: ") + std::strerror(error));
  }

  const pid_t pid = ::fork();
  if (pid < 0) {
    ::close(pipefd[0]);
    ::close(pipefd[1]);
    throw std::runtime_error(std::string("fork failed: ") + std::strerror(errno));
  }

  if (pid == 0) {
    // exec closes both pipe ends. dup2 clears close-on-exec on the stdout and stderr copies,
    // except when the write end already is one of them (the caller had closed it), so clear
    // the flag explicitly. A command that cannot be redirected is not started, so it cannot
    // succeed with its output lost.
    if (::dup2(pipefd[1], STDOUT_FILENO) < 0 || ::dup2(pipefd[1], STDERR_FILENO) < 0 ||
        ::fcntl(STDOUT_FILENO, F_SETFD, 0) != 0 || ::fcntl(STDERR_FILENO, F_SETFD, 0) != 0) {
      _exit(127);
    }

    ::execvp(argv[0], argv.data());
    _exit(127);
  }

  // From here on nothing may throw: RemoteRuntime::start treats an exception from the
  // runner as "not launched" and may then remove the uploaded model. Failures are
  // reported through CommandResult instead.
  ::close(pipefd[1]);

  CommandResult result;
  const auto effective_timeout = std::max(timeout, std::chrono::milliseconds(1));
  const auto deadline = std::chrono::steady_clock::now() + effective_timeout;
  std::array<char, 4096> buffer{};
  bool capturing = true;
  bool child_done = false;

  while (!child_done) {
    const auto now = std::chrono::steady_clock::now();
    if (now >= deadline) {
      result.timed_out = true;
      ::kill(pid, SIGTERM);
      usleep(200000);
      ::kill(pid, SIGKILL);
      break;
    }

    const auto ms_left =
        std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now).count();
    pollfd pfd{pipefd[0], POLLIN, 0};
    const int pr = ::poll(&pfd, 1, static_cast<int>(std::min<long long>(ms_left, 200)));
    if (pr > 0 && (pfd.revents & POLLIN)) {
      const ssize_t n = ::read(pipefd[0], buffer.data(), buffer.size());
      if (n > 0) {
        append_output(result.output, capturing, buffer.data(), static_cast<std::size_t>(n));
      }
    }

    int status = 0;
    const pid_t wr = ::waitpid(pid, &status, WNOHANG);
    if (wr == pid) {
      child_done = true;
      if (WIFEXITED(status)) {
        result.exit_code = WEXITSTATUS(status);
      } else if (WIFSIGNALED(status)) {
        result.exit_code = 128 + WTERMSIG(status);
      }
    } else if (wr < 0 && errno != EINTR) {
      // The child is no longer ours to wait for or signal; report a failure.
      child_done = true;
    }
  }

  if (!child_done) {
    int status = 0;
    while (::waitpid(pid, &status, 0) < 0 && errno == EINTR) {
    }
  }

  // Collect only what is queued now that the child has exited. Waiting for EOF would also
  // wait for any process that inherited the write end, such as a background job of the
  // command or a shared SSH connection, which can outlive the command indefinitely.
  int queued = 0;
  if (capturing && ::ioctl(pipefd[0], FIONREAD, &queued) == 0) {
    auto remaining = static_cast<std::size_t>(std::max(queued, 0));
    while (remaining > 0) {
      const ssize_t n = ::read(pipefd[0], buffer.data(), std::min(remaining, buffer.size()));
      if (n > 0) {
        append_output(result.output, capturing, buffer.data(), static_cast<std::size_t>(n));
        remaining -= static_cast<std::size_t>(n);
      } else if (n == 0 || errno != EINTR) {
        break;
      }
    }
  }
  ::close(pipefd[0]);

  if (result.timed_out) {
    result.exit_code = 124;
  } else if (result.exit_code < 0) {
    result.exit_code = 1;
  }
  return result;
}

} // namespace simaai::neat::pcie::internal
