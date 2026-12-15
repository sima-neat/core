#include "SshRunner.h"
#include "RemoteRuntime.h"

#include <chrono>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>
#include <utility>

#include <unistd.h>

namespace pcie_internal = simaai::neat::pcie::internal;

namespace {

void require(const bool condition, const std::string& message) {
  if (!condition) {
    throw std::runtime_error(message);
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

struct UploadName {
  std::uint64_t sequence = 0;
  std::size_t basename_size = 0;
  std::string filename;
};

// Checks a generated upload path and splits its "sima-neat-pcie-<pid>-<time>-<seq>-" prefix
// from the filename part.
UploadName upload_name(const std::string& local_path) {
  const std::string remote = pcie_internal::RemoteRuntime::unique_remote_upload_path(local_path);
  const std::string dir = "/tmp/";
  const std::string marker = "sima-neat-pcie-";
  require(remote.rfind(dir + marker, 0) == 0, "upload path outside /tmp: " + remote);
  require(pcie_internal::RemoteRuntime::is_managed_upload_path(remote),
          "generated upload path is not managed: " + remote);
  const std::string basename = remote.substr(dir.size());
  require(basename.size() <= 255, "upload basename longer than 255 bytes: " + remote);
  require(basename.find_first_not_of("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"
                                     "0123456789._-") == std::string::npos,
          "upload basename has a byte outside [A-Za-z0-9._-]: " + remote);
  std::size_t pos = marker.size();
  std::string fields[3];
  for (std::string& field : fields) {
    const std::size_t dash = basename.find('-', pos);
    require(dash != std::string::npos && dash > pos, "upload prefix truncated: " + remote);
    field = basename.substr(pos, dash - pos);
    require(field.find_first_not_of("0123456789") == std::string::npos,
            "upload prefix field is not numeric: " + remote);
    pos = dash + 1;
  }
  require(fields[0] == std::to_string(getpid()), "upload prefix lost its PID: " + remote);
  return {std::stoull(fields[2]), basename.size(), basename.substr(pos)};
}

void test_upload_path_names() {
  const std::pair<std::string, std::string> mapped[] = {
      {"/models/my model.tar.gz", "my_model.tar.gz"},
      {"/models/a$(touch PWNED).tar.gz", "a__touch_PWNED_.tar.gz"},
      {"/models/a;b`c`*'d\"e\nf.tar.gz", "a_b_c___d_e_f.tar.gz"},
      {"/models/mod\xC3\xA8le.tar.gz", "mod__le.tar.gz"},
      {"/models/\xFFm.json", "_m.json"},
      {"/models/ $;&", "____"},
      {"/models/()().tar.gz", "____.tar.gz"},
      {"/models/&&.json", "__.json"},
      {"/tmp/sima-neat-pcie-options-aB3xZ9.json", "sima-neat-pcie-options-aB3xZ9.json"},
      {"/models/.hidden.tar.gz", ".hidden.tar.gz"},
      {"/models/...", "..."},
      {"/models/..", ".."},
  };
  for (const auto& [local, expected] : mapped) {
    const std::string name = upload_name(local).filename;
    require(name == expected, "upload name for " + local + " is " + name + ", want " + expected);
  }

  const UploadName first = upload_name("/a/a b.tar.gz");
  const UploadName second = upload_name("/b/a;b.tar.gz");
  require(first.filename == "a_b.tar.gz" && second.filename == first.filename &&
              second.sequence == first.sequence + 1,
          "names that map alike must keep distinct upload paths");

  for (const std::string& local : {std::string("/models/"), std::string()}) {
    bool rejected = false;
    try {
      (void)pcie_internal::RemoteRuntime::unique_remote_upload_path(local);
    } catch (const std::invalid_argument&) {
      rejected = true;
    }
    require(rejected, "upload path without a filename must be rejected: '" + local + "'");
  }

  std::string spaced;
  std::string spaced_mapped;
  while (spaced.size() < 4096) {
    spaced += "x y";
    spaced_mapped += "x_y";
  }
  const std::pair<std::string, std::string> long_names[] = {
      {std::string(248, 'm') + ".tar.gz", std::string(248, 'm') + ".tar.gz"},
      {"options " + std::string(250, 'j') + ".json", "options_" + std::string(250, 'j') + ".json"},
      {spaced + ".tar.gz", spaced_mapped + ".tar.gz"},
  };
  for (const auto& [filename, expected] : long_names) {
    const UploadName upload = upload_name("/models/" + filename);
    require(upload.basename_size == 255,
            "long upload basename is not 255 bytes: " + std::to_string(upload.basename_size));
    require(upload.filename.size() < expected.size() &&
                upload.filename == expected.substr(expected.size() - upload.filename.size()),
            "long upload name must keep its rightmost bytes: " + upload.filename);
  }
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
    test_upload_path_names();
    test_child_cleanup_shell();
    test_start_failure_cleanup_classification();
    std::cout << "[PASS] ssh runner\n";
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "[FAIL] " << e.what() << "\n";
    return 1;
  }
}
