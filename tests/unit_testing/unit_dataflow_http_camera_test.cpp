// The Motion JPEG of an HTTP camera (nodes::groups::HttpMjpegDecodedInput) through the hardware
// decoder, on both backends: GStreamer records what it gives, Dataflow compares. The camera is a
// server inside this program.
//
//   streams      a 4:2:0 and a 4:2:2 camera, the group's options, its nodes added by hand: rising
//                pictures up to the last, each Sample's fields the same on both backends, then the
//                end of the stream
//   ends         a connection that breaks, silence, a login that is asked for: what each backend
//                says, side by side
// and on Dataflow:
//   newest       a slow program gets the newest picture, and the camera never waits
//   cameras      four cameras, two of which end: the others go on; also merged into one Output
//   closing      a Run closed, stopped or dropped while its camera is silent, its Graph built again
//   says         what a build is refused with, and what a pull says of a camera that changes its
//                picture size or is lost
//
// The pictures are tests/assets/video/numbers*.mjpeg (make_films.py): each shows its own number.

#include "neat/nodes.h"
#include "nodes/common/EncodedCapsFixup.h"
#include "nodes/common/JpegParse.h"
#include "nodes/common/MultipartJpegDemux.h"
#include "nodes/common/Output.h"
#include "nodes/common/Queue.h"
#include "nodes/groups/HttpMjpegDecodedInput.h"
#include "nodes/io/HttpSource.h"
#include "nodes/sima/SimaDecode.h"
#include "pipeline/ErrorCodes.h"
#include "pipeline/Graph.h"
#include "pipeline/NeatError.h"
#include "pipeline/RunExport.h"
#include "asset_utils.h"
#include "support/backend_selection.h"
#include "support/http_mjpeg_server.h"
#include "test_main.h"
#include "test_utils.h"

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <iterator>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace {

using namespace simaai::neat;
using namespace std::chrono_literals;
using nodes::groups::HttpMjpegDecodedInputOptions;
using sima_test::HttpServer;
using sima_test::jpeg_part;
using sima_test::multipart_head;
using Client = HttpServer::Client;

constexpr int kSoon = 30000; // ms, for a picture that is on its way

const std::vector<std::string>& pictures(bool yuv422 = false) {
  const auto read = [](const char* name) {
    std::ifstream in(
        sima_test::test_shared_asset_path(std::filesystem::path("tests/assets/video") / name),
        std::ios::binary);
    return sima_test::jpegs_of({std::istreambuf_iterator<char>(in), {}});
  };
  static const std::vector<std::string> all[] = {read("numbers.mjpeg"), read("numbers_422.mjpeg")};
  require(all[0].size() == 48U && all[1].size() == 8U, "the test's pictures");
  return all[yuv422 ? 1 : 0];
}

// A camera that sends `jpegs`, one every `period`, and ends its stream.
std::function<void(const Client&)> sends(const std::vector<std::string>& jpegs,
                                         std::chrono::milliseconds period = 30ms) {
  return [&jpegs, period](const Client& client) {
    bool on = client.send(multipart_head());
    for (std::size_t n = 0; on && n < jpegs.size(); ++n) {
      on = client.send(jpeg_part(jpegs[n]));
      std::this_thread::sleep_for(period);
    }
    (void)client.send("--frame--\r\n");
  };
}

// A camera that sends its pictures over and over.
void live(const Client& client) {
  bool on = client.send(multipart_head());
  for (std::size_t n = 0; on; n = (n + 1) % pictures().size()) {
    on = client.send(jpeg_part(pictures()[n]));
    std::this_thread::sleep_for(20ms);
  }
}

HttpMjpegDecodedInputOptions options(const std::string& url) {
  HttpMjpegDecodedInputOptions o;
  o.url = url;
  o.source_fps = 30;
  o.decoder_name = "decoder";
  return o;
}

Graph shown(const HttpMjpegDecodedInputOptions& o) {
  Graph graph;
  graph.add(nodes::groups::HttpMjpegDecodedInput(o));
  graph.add(nodes::Output());
  return graph;
}

const Tensor& frame_of(const Sample& sample) {
  return sample.tensor ? *sample.tensor : sample.tensors.at(0);
}

// The number that a picture shows: eight blocks across its top.
int number_of(const Sample& sample) {
  const Tensor& frame = frame_of(sample);
  const Mapping mapped = frame.map_read();
  const Plane& luma = frame.planes.at(0);
  const auto* const bytes = static_cast<const std::uint8_t*>(mapped.data) + luma.byte_offset;
  int number = 0;
  for (int block = 0; block < 8; ++block) {
    const int x = frame.width() / 16 * (2 * block + 1);
    number = number * 2 + (bytes[frame.height() / 8 * luma.strides_bytes.at(0) + x] > 128 ? 1 : 0);
  }
  return number;
}

// What a Sample says of its picture beside its times, which are each run's own. Its stream is the
// decoder's name, whose last number counts the process's builds.
std::string facts(const Sample& sample) {
  const Tensor& frame = frame_of(sample);
  const auto name = [](const std::string& text) {
    return "'" + text.substr(0, text.find_last_not_of("0123456789") + 1U) + "'";
  };
  return "for " + std::to_string(sample.duration_ns) + " of " + name(sample.stream_id) + " " +
         name(sample.stream_label) + ", " + std::to_string(frame.width()) + "x" +
         std::to_string(frame.height()) + " " + sample.media_type + " " + sample.payload_tag + " " +
         sample.caps_string;
}

// multipartdemux and jpegparse give a picture no duration, so its frame has none, whatever the rate
// in its caps says.
void lasts_unknown(const Sample& sample, const std::string& row) {
  require(sample.duration_ns == -1, row + ": lasts " + std::to_string(sample.duration_ns));
  if (sima_test::on_dataflow()) {
    const auto media = frame_of(sample).metadata().media;
    require(media && media->duration_ns == -1, row + ": the Tensor's duration");
  }
}

PullStatus pull(Run& run, const std::string& output, Sample& sample, PullError& error) {
  return output.empty() ? run.pull(kSoon, sample, &error) : run.pull(output, kSoon, sample, &error);
}

// Pulls to the end of the stream: rising pictures (GStreamer: every one), the last one `last`.
int to_the_end(Run& run, int last, const std::string& row, std::chrono::milliseconds pause = 0ms) {
  int before = -1;
  std::int64_t time = -1;
  int pulled = 0;
  for (;; ++pulled) {
    Sample sample;
    PullError error;
    const PullStatus status = pull(run, "", sample, error);
    if (status != PullStatus::Ok) {
      require(status == PullStatus::Closed && error.code == error_codes::kSourceEnded,
              row + ": ends with " + error.code + ": " + error.message);
      break;
    }
    const int number = number_of(sample);
    require(sima_test::on_dataflow() ? number > before : number == before + 1,
            row + ": picture " + std::to_string(number) + " behind " + std::to_string(before));
    lasts_unknown(sample, row);
    if (sima_test::on_dataflow()) {
      const Stamp& stamp = frame_of(sample).stamp();
      require(sample.pts_ns > time && stamp.source_time.ns == sample.pts_ns &&
                  stamp.source_time.clock == ClockId::Monotonic,
              row + ": the time of its arrival");
      time = sample.pts_ns;
    }
    before = number;
    std::this_thread::sleep_for(pause);
  }
  require(before == last, row + ": the last picture is " + std::to_string(before));
  return pulled;
}

void streams(sima_test::Reference& reference) {
  struct Row {
    const char* name;
    void (*set)(HttpMjpegDecodedInputOptions&);
    bool yuv422 = false;
  };
  const Row rows[] = {
      {"the defaults", [](HttpMjpegDecodedInputOptions&) {}},
      {"a 4:2:2 camera", [](HttpMjpegDecodedInputOptions& o) { o.out_format = FormatTag::NV16; },
       true},
      {"no queues, a boundary, a user agent",
       [](HttpMjpegDecodedInputOptions& o) {
         o.insert_queue = false;
         o.multipart_boundary = "frame";
         o.multipart_single_stream = true;
         o.user_agent = "a test";
       }},
      {"output_caps",
       [](HttpMjpegDecodedInputOptions& o) {
         o.dec_width = 320;
         o.dec_height = 240;
         o.output_caps.enable = true;
         o.output_caps.width = 320;
         o.output_caps.height = 240;
         o.output_caps.fps = 30;
       }},
  };
  for (const auto& [name, set, yuv422] : rows) {
    const HttpServer server(sends(pictures(yuv422)));
    HttpMjpegDecodedInputOptions o = options(server.url());
    set(o);
    Run run = shown(o).build();
    Sample sample;
    PullError error;
    require(pull(run, "", sample, error) == PullStatus::Ok, std::string(name) + error.message);
    require(sima_test::keeps_device_memory(frame_of(sample)),
            std::string(name) + ": the decoder's memory");
    lasts_unknown(sample, name);
    reference.equal(name, facts(sample));
    int before = number_of(sample);
    sample = {};
    PullStatus status = PullStatus::Ok;
    while ((status = pull(run, "", sample, error)) == PullStatus::Ok) {
      const int number = number_of(sample);
      require(number > before, std::string(name) + ": rising pictures");
      before = number;
    }
    require(status == PullStatus::Closed && error.code == error_codes::kSourceEnded,
            std::string(name) + ": ends with " + error.code + ": " + error.message);
    require(before == static_cast<int>(pictures(yuv422).size()) - 1,
            std::string(name) + ": the last picture is " + std::to_string(before));
    require(server.requests().size() == 1U, std::string(name) + ": one connection");
    std::cout << "[OK] " << name << "\n";
  }
  // The same nodes added by hand, with other options of theirs.
  const HttpServer server(sends(pictures()));
  Graph graph;
  graph.add(nodes::HttpSource({.location = server.url(), .is_live = true, .do_timestamp = true}));
  graph.add(nodes::MultipartJpegDemux());
  graph.add(nodes::JpegParse());
  graph.add(nodes::EncodedCapsFixup({"image/jpeg", 30}));
  SimaDecodeOptions decode;
  decode.type = SimaDecodeType::MJPEG;
  graph.add(nodes::SimaDecode(decode));
  graph.add(nodes::Output());
  Run run = graph.build();
  (void)to_the_end(run, 47, "nodes by hand");
  std::cout << "[OK] nodes by hand\n";
}

// How a stream that stops ends: the pictures in front of it, then the last pull's answer.
// The camera is asked at most `most` times: closing never opens a connection.
std::string ending(const std::string& answer, bool stays, std::size_t most) {
  const HttpServer server([&](const Client& client) {
    if (client.send(answer) && stays) {
      client.wait();
    }
  });
  HttpMjpegDecodedInputOptions o = options(server.url());
  o.timeout_seconds = 2;
  o.retries = 0;
  std::string how;
  try {
    Run run = shown(o).build();
    Sample sample;
    PullError error;
    PullStatus status = pull(run, "", sample, error);
    while (status == PullStatus::Ok) {
      status = pull(run, "", sample, error);
    }
    how = std::string(status == PullStatus::Closed  ? "Closed "
                      : status == PullStatus::Error ? "Error "
                                                    : "Timeout ") +
          error.code + " " + error.message;
  } catch (const NeatError& e) {
    how = "build: " + e.report().error_code + " " + e.what();
  }
  const std::size_t asked = server.requests().size();
  require(asked <= most, "the camera is asked " + std::to_string(asked) + " times: " + how);
  return how;
}

void ends(sima_test::Reference& reference) {
  std::string whole = multipart_head();
  for (int n = 0; n < 8; ++n) {
    whole += jpeg_part(pictures()[static_cast<std::size_t>(n)]);
  }
  std::string sized = whole;
  sized.insert(sized.find("\r\n") + 2, "Content-Length: 1000000\r\n");
  // GStreamer's source asks once more after an error, whatever `retries` says; FFmpeg after a 401.
  const std::size_t kAgain = sima_test::on_dataflow() ? 1 : 2;
  reference.note("a connection that breaks", ending(sized, false, kAgain));
  reference.note("silence", ending(whole, true, kAgain));
  reference.note("a last picture cut off", ending(whole + pictures()[8].substr(0, 900), false, 1));
  reference.note("a login that is asked for",
                 ending("HTTP/1.1 401 Unauthorized\r\nWWW-Authenticate: Basic realm=\"cam\"\r\n"
                        "Content-Length: 0\r\nConnection: close\r\n\r\n",
                        false, 2));
  std::cout << "[OK] ends\n";
}

void newest() {
  std::atomic<bool> sent{false};
  const auto camera = sends(pictures(), 10ms);
  const HttpServer server([&](const Client& client) {
    camera(client);
    sent = true;
  });
  Run run = shown(options(server.url())).build();
  // The program takes nothing before the camera has sent everything: nothing held the camera back.
  for (int waited = 0; !sent; ++waited) {
    require(waited < kSoon, "the camera waits for the program");
    std::this_thread::sleep_for(1ms);
  }
  const int pulled = to_the_end(run, 47, "a slow program", 50ms);
  require(pulled < 30, "no queue was built: " + std::to_string(pulled));
  std::cout << "[OK] the newest picture (" << pulled << " of 48)\n";
}

void cameras() {
  // One is lost, one ends, two go on.
  std::string lost = multipart_head() + jpeg_part(pictures()[0]);
  lost.insert(lost.find("\r\n") + 2, "Content-Length: 1000000\r\n");
  const HttpServer broken([&](const Client& client) { (void)client.send(lost); });
  const HttpServer ended(sends(pictures(), 1ms));
  const HttpServer first(live);
  const HttpServer second(live);
  const auto goes_on = [](Run& run, const std::string& output) {
    for (int n = 0; n < 20; ++n) {
      Sample sample;
      PullError error;
      require(pull(run, output, sample, error) == PullStatus::Ok,
              output + " goes on: " + error.message);
    }
  };
  {
    Graph graph;
    const HttpServer* const all[] = {&broken, &ended, &first, &second};
    for (int k = 0; k < 4; ++k) {
      graph.connect(nodes::groups::HttpMjpegDecodedInput(options(all[k]->url())),
                    nodes::Output("camera" + std::to_string(k)));
    }
    Run run = graph.build();
    const auto end_of = [&run](const std::string& output) {
      Sample sample;
      PullError error;
      PullStatus status = PullStatus::Ok;
      while (status == PullStatus::Ok) {
        status = pull(run, output, sample, error);
      }
      require(status == (output == "camera0" ? PullStatus::Error : PullStatus::Closed),
              output + ": " + error.code + " " + error.message);
      return error;
    };
    const PullError gone = end_of("camera0");
    require(gone.code == error_codes::kIoOpen, gone.code);
    require_contains(gone.message,
                     "node HttpSource 'http://127.0.0.1:", "the camera that was lost, its server");
    require_contains(gone.message, "its connection was lost (", "and why");
    require(end_of("camera1").code == error_codes::kSourceEnded, "a camera that ended");
    goes_on(run, "camera2");
    goes_on(run, "camera3");
  }
  Graph graph;
  Graph merged;
  merged.add(nodes::Output("merged"));
  for (const HttpServer* const server : {&broken, &first, &second}) {
    HttpMjpegDecodedInputOptions o = options(server->url());
    o.decoder_name.clear();
    graph.connect(nodes::groups::HttpMjpegDecodedInput(o), merged,
                  GraphLinkOptions{.policy = GraphLinkPolicy::RealtimeLatestByStream});
  }
  Run run = graph.build();
  goes_on(run, "merged");
  goes_on(run, "merged");
  std::cout << "[OK] cameras beside each other\n";
}

void closing() {
  // Two pictures, then silence, and no timeout: every wait ends by the Run's end alone.
  const HttpServer server([](const Client& client) {
    (void)client.send(multipart_head() + jpeg_part(pictures()[0]) + jpeg_part(pictures()[1]));
    client.wait();
  });
  HttpMjpegDecodedInputOptions o = options(server.url());
  o.timeout_seconds = 0;
  Graph graph = shown(o);
  { graph.build().close(); }
  {
    Run run = graph.build();
    std::this_thread::sleep_for(100ms);
    run.stop();
  }
  { const Run dropped = graph.build(); }
  Run run = graph.build();
  std::thread closes([&run] {
    std::this_thread::sleep_for(200ms);
    run.close();
  });
  PullStatus status = PullStatus::Ok;
  while (status == PullStatus::Ok) {
    Sample sample;
    status = run.pull(kSoon, sample);
  }
  closes.join();
  require(status == PullStatus::Closed, "close() ends the pull that waits");
  Run again = graph.build();
  Sample sample;
  PullError error;
  require(pull(again, "", sample, error) == PullStatus::Ok, "built again: " + error.message);
  std::cout << "[OK] closing\n";
}

void says() {
  std::string smaller = pictures()[1];
  smaller.at(smaller.find("\xFF\xC0") + 6) = '\x78'; // 120 rows
  const HttpServer changes([&](const Client& client) {
    (void)client.send(multipart_head() + jpeg_part(pictures()[0]) + jpeg_part(smaller));
    client.wait();
  });
  HttpMjpegDecodedInputOptions o = options(changes.url("/cam?user=eve", "eve:apple"));
  Run run = shown(o).build();
  Sample sample;
  PullError error;
  PullStatus status = pull(run, "", sample, error);
  while (status == PullStatus::Ok) {
    status = pull(run, "", sample, error);
  }
  require(status == PullStatus::Error, error.message);
  require_contains(error.message, "its pictures changed from 320x240 4:2:0 to 320x120 4:2:0",
                   "why");
  require(error.message.find("eve") == std::string::npos &&
              error.message.find("apple") == std::string::npos,
          "no login: " + error.message);
  require(run_to_json(run).find("apple") == std::string::npos, "no password in the Run's export");
  const HttpServer camera422(sends(pictures(true)));
  require_neat_error([&] { (void)shown(options(camera422.url())).build(); },
                     error_codes::kMediaFormat, "Use out_format = NV16 for this 4:2:2 camera");
  const HttpServer camera(live);
  o = options(camera.url());
  o.dec_width = 640;
  o.dec_height = 480;
  require_neat_error([&] { (void)shown(o).build(); }, error_codes::kMediaCaps,
                     "SimaDecodeOptions::dec_width, dec_height = 640x480 is not the camera's frame "
                     "size: its frames are 320x240");
  std::cout << "[OK] what Dataflow says\n";
}

} // namespace

int main(int argc, char** argv) {
  sima_test::select_backend(argc, argv);
  // A proxy of the machine's is not asked for a server inside this program.
  ::unsetenv("http_proxy");
  return sima_test::run_test("unit_dataflow_http_camera_test", [&] {
    sima_test::Reference reference = sima_test::Reference::from_args(argc, argv);
    streams(reference);
    ends(reference);
    if (sima_test::on_dataflow()) {
      newest();
      cameras();
      closing();
      says();
    }
    reference.finish();
  });
}
