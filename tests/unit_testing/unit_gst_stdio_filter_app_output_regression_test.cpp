#include "gst/GstInit.h"
#include "test_main.h"
#include "test_utils.h"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fcntl.h>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <unistd.h>
#include <vector>

namespace {

// Points one standard descriptor at a temp file until restore(), so the filter that
// GStreamer initialisation installs forwards into that file.
class CapturedFd {
public:
  CapturedFd(int fd, const std::string& path) : fd_(fd), path_(path) {
    file_ = ::open(path.c_str(), O_CREAT | O_TRUNC | O_WRONLY, 0600);
    saved_ = ::dup(fd);
    if (file_ < 0 || saved_ < 0)
      throw std::runtime_error("cannot set up output capture");
    ::dup2(file_, fd);
  }
  ~CapturedFd() {
    restore();
  }
  CapturedFd(const CapturedFd&) = delete;
  CapturedFd& operator=(const CapturedFd&) = delete;

  void restore() {
    if (saved_ < 0)
      return;
    ::dup2(saved_, fd_);
    ::close(saved_);
    ::close(file_);
    saved_ = -1;
    file_ = -1;
  }

  void write_line(const std::string& line) const {
    const std::string text = line + "\n";
    if (::write(fd_, text.data(), text.size()) != static_cast<ssize_t>(text.size()))
      throw std::runtime_error("write to captured fd failed");
  }

  // The filter forwards in order, so once the sentinel shows up every earlier line has too.
  std::string wait_for(const std::string& sentinel) const {
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
    for (;;) {
      std::ifstream in(path_);
      std::stringstream ss;
      ss << in.rdbuf();
      std::string text = ss.str();
      if (text.find(sentinel + "\n") != std::string::npos)
        return text;
      if (std::chrono::steady_clock::now() > deadline)
        throw std::runtime_error("forwarded output never arrived");
      std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
  }

private:
  int fd_;
  std::string path_;
  int file_ = -1;
  int saved_ = -1;
};

bool has_line(const std::string& text, const std::string& line) {
  return ("\n" + text).find("\n" + line + "\n") != std::string::npos;
}

// Application output must reach the original stdout/stderr even when a line merely mentions
// text that device logs also use, while the device's own log lines stay hidden by default.
void check_app_output_is_forwarded() {
  char dir_template[] = "/tmp/neat-stdio-filter-XXXXXX";
  const char* dir = ::mkdtemp(dir_template);
  require(dir != nullptr, "cannot create temp dir");
  const std::string base(dir);

  const std::vector<std::string> app_stdout = {
      "2 Nodes: 3 detections in frame 17",
      "frame 17: Loading model yolo_mla.elf",
      "app error: cannot open /dev/rpmsg3: Permission denied",
      "opened /dev/rpmsg3 by my app",
      "Nodes: ",
      " Nodes:",
  };
  const std::string app_stderr = "E2 stderr Nodes: 2";
  const std::vector<std::string> device_lines = {
      "Nodes:",
      "\t/dev/rpmsg0",
      "opened /dev/rpmsg1",
      "Loading model /data/m/yolo_mla.elf",
      "Done loading /data/m/yolo_mla.elf",
      "opening /dev/rpmsg_ctrl0",
  };
  const std::string sentinel = "end-of-test-output";

  std::string out_text;
  std::string err_text;
  std::string failure;
  {
    CapturedFd out(STDOUT_FILENO, base + "/out.txt");
    CapturedFd err(STDERR_FILENO, base + "/err.txt");
    try {
      simaai::neat::gst_init_once();
      for (const auto& line : app_stdout)
        out.write_line(line);
      for (const auto& line : device_lines)
        out.write_line(line);
      err.write_line(app_stderr);
      out.write_line(sentinel);
      err.write_line(sentinel);
      out_text = out.wait_for(sentinel);
      err_text = err.wait_for(sentinel);
    } catch (const std::exception& e) {
      failure = e.what();
    }
    out.restore();
    err.restore();
  }

  std::remove((base + "/out.txt").c_str());
  std::remove((base + "/err.txt").c_str());
  ::rmdir(base.c_str());

  require(failure.empty(), failure);
  for (const auto& line : app_stdout)
    require(has_line(out_text, line), "application line missing from stdout: " + line);
  require(has_line(err_text, app_stderr), "application line missing from stderr: " + app_stderr);
  for (const auto& line : device_lines)
    require(!has_line(out_text, line), "device line was forwarded: " + line);
}

} // namespace

RUN_TEST("gst stdio filter keeps application output", [] { check_app_output_is_forwarded(); });
