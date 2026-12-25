// A camera's own H.264 or H.265 stream sent to a viewer as it is (VideoSenderOptions::Passthrough),
// on the public API and on both backends (--backend): an RTSP camera on 127.0.0.1 (the runtime's
// scripted server) whose pictures the test writes itself, groups::VideoSender, and a socket of the
// test as the viewer. The camera states its parameter sets in its SDP only; for GStreamer it also
// sends them with each key picture, because a sender there that misses the first one never starts
// otherwise. Each row runs with an H.264 camera and then with an H.265 one; beside a decoder with
// the H.264 one only.
//
//   alone          a graph with a sender and no Output: every picture arrives as the camera sent
//                  it, in order; each key picture with the parameter sets in front; nothing to pull
//   beside units   an Output of the units and a second sender: the Output's units are the same
//                  pictures, and the RTP times are their times
//   two cameras    each to its own viewer
//   nobody pulls   an Output of the units that drops (OutputOptions::Latest) holds nothing back:
//                  the viewer goes on, and a pull then gives a recent unit
//   nobody there   a closed port at the viewer's address is no error, and holds nothing back
//   a camera away  a camera that comes back is sent on, from a key picture
//   a late camera  one that does not answer at the build is sent once it does
//   again          started and stopped several times
//   decoder        (--decoder, where the hardware decoder is) beside a decoder, whose frames come
//                  in the same time, through graphs::Branch and live links as in the examples;
//                  a live link into the decoder and a slow reader behind it: on Dataflow it gets
//                  pictures of the camera only, and a decoder that is late goes on at a key
//                  picture; and two cameras into one Output, each to its own viewer, the second one
//                  late; and "nobody pulls" beside a decoder

#include "graphs/Fragments.h"
#include "neat/runtime.h"
#include "nodes/common/Output.h"
#include "nodes/common/Queue.h"
#include "nodes/groups/RtspEncodedInput.h"
#include "nodes/groups/VideoSender.h"
#include "nodes/io/Input.h"
#include "nodes/sima/SimaDecode.h"
#include "pipeline/Graph.h"
#include "pipeline/Result.h"
#include "support/backend_selection.h"
#include "test_main.h"
#include "test_utils.h"

#include "support/rtsp_script_server.h"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <map>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

namespace {

using namespace simaai::neat;
using namespace std::chrono_literals;
using nodes::groups::RtspCodec;
using nodes::groups::VideoSenderOptions;
namespace t = simaai::dataflow::test;

constexpr int kSoonMs = 10000; // for a picture that is on its way
constexpr int kWidth = 320;
constexpr int kHeight = 240;
constexpr std::uint32_t kKeyEvery = 10;
constexpr std::uint32_t kPictures = 200; // different from each other; the camera then repeats them

RtspCodec codec = RtspCodec::H264; // the camera's, for the rows that run

bool h265() {
  return codec == RtspCodec::H265;
}

// ---- the camera's pictures ---------------------------------------------------------------------

// The bits of a NAL unit.
class Bits {
public:
  Bits& u(std::uint32_t value, int count) {
    while (count-- > 0) {
      if (used_ % 8U == 0U) {
        bytes_ += '\0';
      }
      bytes_.back() =
          static_cast<char>(bytes_.back() | ((value >> count & 1U) << (7U - used_ % 8U)));
      ++used_;
    }
    return *this;
  }
  Bits& ue(std::uint32_t value) {
    int bits = 0;
    while ((value + 1U) >> (bits + 1) != 0U) {
      ++bits;
    }
    return u(0, bits).u(value + 1U, bits + 1);
  }
  Bits& align() {
    return u(0, static_cast<int>((8U - used_ % 8U) % 8U));
  }
  // The unit: its header, and its bits with a stop bit and emulation prevention.
  std::string nal(std::string header) {
    u(1, 1).align();
    std::string out = std::move(header);
    int zeros = 0;
    for (const char byte : bytes_) {
      if (zeros == 2 && static_cast<unsigned char>(byte) <= 3U) {
        out += '\3';
        zeros = 0;
      }
      out += byte;
      zeros = byte == 0 ? zeros + 1 : 0;
    }
    return out;
  }

private:
  std::string bytes_;
  std::size_t used_ = 0;
};

constexpr std::uint32_t kColumns = kWidth / 16;
constexpr std::uint32_t kRows = kHeight / 16;

std::string sps() { // Constrained Baseline, level 3, one reference, no reordering
  return Bits()
      .u(66, 8)
      .u(0xC0, 8)
      .u(30, 8)
      .ue(0)
      .ue(0)
      .ue(2)
      .ue(1)
      .u(0, 1)
      .ue(kColumns - 1)
      .ue(kRows - 1)
      .u(1, 1)
      .u(1, 1)
      .u(0, 2)
      .nal("\x67");
}

std::string pps() { // CAVLC, and the slices may switch the deblocking filter off
  return Bits().ue(0).ue(0).u(0, 2).ue(0).ue(0).ue(0).u(0, 3).ue(0).ue(0).ue(0).u(1, 1).u(0, 2).nal(
      "\x68");
}

// The parameter sets of the camera's codec, in their order. H.265: Main, level 3, blocks of 16, one
// reference, no reordering.
const std::vector<std::string>& parameter_sets() {
  static const std::vector<std::string> h264_sets{sps(), pps()};
  static const std::vector<std::string> h265_sets = [] {
    const auto profile = [](Bits& b) -> Bits& {
      return b.u(1, 8).u(0x60000000, 32).u(0b1001, 4).u(0, 32).u(0, 12).u(90, 8);
    };
    Bits vps;
    profile(vps.u(0, 4).u(3, 2).u(0, 9).u(1, 1).u(0xFFFF, 16));
    vps.u(1, 1).ue(1).ue(0).ue(0).u(0, 6).ue(0).u(0, 2);
    Bits sps;
    profile(sps.u(0, 7).u(1, 1)).ue(0).ue(1).ue(kWidth).ue(kHeight).u(0, 1).ue(0).ue(0).ue(4);
    sps.u(1, 1).ue(1).ue(0).ue(0).ue(0).ue(1).ue(0).ue(2).ue(0).ue(0).u(0, 4);
    sps.ue(1).ue(1).ue(0).ue(0).u(1, 1).u(0, 5);
    Bits pps;
    pps.ue(0).ue(0).u(0, 7).ue(0).ue(0).ue(0).u(0, 3).ue(0).ue(0).u(0, 10).ue(0).u(0, 2);
    return std::vector<std::string>{vps.nal("\x40\x01"), sps.nal("\x42\x01"), pps.nal("\x44\x01")};
  }();
  return h265() ? h265_sets : h264_sets;
}

// The luma of one half of a block that picture `k` marks as its own, or of a block with no mark.
constexpr std::uint32_t kNoMark = 250;
constexpr std::uint32_t mark(std::uint32_t k, bool upper) {
  return upper ? 16U + k : 235U - k;
}

// Picture `k` in one slice. A key picture is grey with four rows of raw samples of its own below:
// 31 KB, more than 20 packets. The others repeat the one before, some 400 bytes. In the last row
// the key picture marks the first block and each picture behind it the next one: a decoder that
// missed one shows a hole, or marks of two keys (shown).
std::string picture(std::uint32_t k) {
  const std::uint32_t frame = k % kKeyEvery;
  const auto marked = [k](std::uint32_t sample) {
    return sample < 256U ? mark(k, sample < 128U) : 128U;
  };
  Bits b;
  if (frame != 0U) {
    b.ue(0).ue(5).ue(0).u(frame, 4).u(0, 3).ue(k / kKeyEvery).ue(1);
    b.ue(kColumns * (kRows - 1U) + frame).ue(30).align();
    for (std::uint32_t sample = 0; sample < 384U; ++sample) {
      b.u(marked(sample), 8);
    }
    return b.ue(kColumns - frame - 1U).nal("\x41");
  }
  b.ue(0).ue(7).ue(0).u(0, 4).ue(k / kKeyEvery % 2U).u(0, 2).ue(0).ue(1);
  for (std::uint32_t block = 0; block < kColumns * (kRows - 4U); ++block) {
    b.ue(3).ue(0).ue(0).u(1, 1); // predicted (DC), with no residual
  }
  for (std::uint32_t block = 0; block < kColumns * 4U; ++block) {
    b.ue(25).align();
    for (std::uint32_t sample = 0; sample < 384U; ++sample) {
      b.u(block < kColumns * 3U    ? 16U + (block + sample + k) % 200U
          : block == kColumns * 3U ? marked(sample)
                                   : kNoMark,
          8);
    }
  }
  return b.nal("\x65");
}

// Picture `k` of the H.265 camera: a slice header, and bytes of its own that are no picture, for a
// viewer that compares them; as large as the H.264 ones.
std::string h265_picture(std::uint32_t k) {
  const bool key = k % kKeyEvery == 0U;
  Bits b;
  b.u(1, 1);
  if (key) {
    b.u(0, 1).ue(0).ue(2);
  } else {
    b.ue(0).ue(1).u(k % kKeyEvery, 8).u(1, 1).u(0, 1).ue(0);
  }
  b.ue(0).u(1, 1).align();
  for (std::uint32_t byte = 0; byte < (key ? 31'000U : 400U); ++byte) {
    b.u((byte + k) % kPictures, 8);
  }
  return b.nal(key ? "\x26\x01" : "\x02\x01");
}

const std::vector<std::string>& pictures() {
  const auto all = [](std::string (*make)(std::uint32_t)) {
    std::vector<std::string> out;
    for (std::uint32_t k = 0; k < kPictures; ++k) {
      out.push_back(make(k));
    }
    return out;
  };
  static const std::vector<std::string> h264_pictures = all(picture);
  static const std::vector<std::string> h265_pictures = all(h265_picture);
  return h265() ? h265_pictures : h264_pictures;
}

// Which of the camera's pictures a decoded `frame` shows; none: one that the camera never had.
std::optional<std::uint32_t> shown(const Tensor& frame) {
  const std::vector<std::uint8_t> nv12 = frame.copy_nv12_contiguous();
  require(nv12.size() == kWidth * kHeight * 3U / 2U, "a decoded NV12 picture of the camera's size");
  const auto luma = [&nv12](std::uint32_t block, bool upper) -> std::uint32_t {
    return nv12[((kRows - 1U) * 16U + (upper ? 4U : 12U)) * kWidth + block * 16U + 8U];
  };
  const std::uint32_t key = luma(0, true) - 16U;
  std::uint32_t marks = 0;
  while (marks < kKeyEvery && luma(marks, true) == mark(key + marks, true) &&
         luma(marks, false) == mark(key + marks, false)) {
    ++marks;
  }
  for (std::uint32_t block = marks; block < kKeyEvery; ++block) {
    if (luma(block, true) != kNoMark || luma(block, false) != kNoMark) {
      return std::nullopt;
    }
  }
  return marks > 0U && key % kKeyEvery == 0U ? std::optional(key + marks - 1U) : std::nullopt;
}

// Which picture `slice` is, or a failure: it is none of the camera's.
std::uint32_t which(std::string_view slice, const std::string& where) {
  const auto at = std::ranges::find(pictures(), slice);
  require(at != pictures().end(), where + ": a slice of " + std::to_string(slice.size()) +
                                      " bytes is none of the camera's");
  return static_cast<std::uint32_t>(at - pictures().begin());
}

// ---- the camera --------------------------------------------------------------------------------

std::string big_endian(std::uint32_t value, int bytes) {
  std::string out;
  while (bytes-- > 0) {
    out += static_cast<char>((value >> (8 * bytes)) & 0xffU);
  }
  return out;
}

std::string base64(std::string_view bytes) {
  static constexpr std::string_view kDigits =
      "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
  std::string out;
  for (std::size_t at = 0; at < bytes.size(); at += 3) {
    const std::string_view some = bytes.substr(at, 3);
    std::uint32_t value = 0;
    for (std::size_t k = 0; k < 3; ++k) {
      value = value << 8U | (k < some.size() ? static_cast<unsigned char>(some[k]) : 0U);
    }
    for (std::size_t k = 0; k < 4; ++k) {
      out += k <= some.size() ? kDigits[value >> (18U - 6U * k) & 63U] : '=';
    }
  }
  return out;
}

// Told once a graph is built: GStreamer loses what comes before, the parameter sets with it.
std::atomic<bool> built{false};

Run start(Graph& g) {
  built = false;
  Run run = g.build();
  built = true;
  return run;
}

// How many pictures the camera has sent.
std::atomic<std::uint32_t> sent{0};

// `count` pictures at 30 fps over RTP, interleaved on channel 0: a large one in fragments.
void film(t::ScriptStream& stream, std::uint32_t count) {
  std::uint32_t sequence = 0;
  const auto packet = [&](std::uint32_t k, bool last, std::string_view payload) {
    const std::string rtp = std::string(1, '\x80') + static_cast<char>(last ? 0xE0 : 0x60) +
                            big_endian(sequence++ & 0xffffU, 2) + big_endian(k * 3000U, 4) +
                            "\x11\x22\x33\x44" + std::string(payload);
    return std::string("$\0", 2) + big_endian(static_cast<std::uint32_t>(rtp.size()), 2) + rtp;
  };
  for (std::uint32_t k = 0; k < count; ++k) {
    const std::string& slice = pictures()[k % kPictures];
    std::string bytes;
    if (k % kKeyEvery == 0U && backend() == RunBackend::GStreamer) {
      for (const std::string& set : parameter_sets()) {
        bytes += packet(k, false, set);
      }
    }
    if (slice.size() <= 1400U) {
      bytes = packet(k, true, slice);
    }
    const std::size_t header = h265() ? 2U : 1U;
    for (std::size_t at = header; slice.size() > 1400U && at < slice.size(); at += 1397U) {
      const bool last = at + 1397U >= slice.size();
      const int mark = (at == header ? 0x80 : 0) | (last ? 0x40 : 0);
      const std::string front =
          h265() ? std::string{static_cast<char>((slice[0] & 0x81) | 49 << 1), slice[1],
                               static_cast<char>((slice[0] >> 1 & 0x3f) | mark)}
                 : std::string{static_cast<char>((slice[0] & 0x60) | 28),
                               static_cast<char>((slice[0] & 0x1f) | mark)};
      bytes += packet(k, last, front + slice.substr(at, 1397U));
    }
    if (!stream.send(bytes) || !stream.sleep(33ms)) {
      return;
    }
    sent = k + 1U;
  }
}

std::vector<t::ScriptStep> camera_steps(std::uint32_t count = UINT32_MAX) {
  const auto reply = [](const std::string& headers, const std::string& body = {}) {
    return "RTSP/1.0 200 OK\r\nCSeq: {cseq}\r\n" + headers +
           (body.empty() ? "" : "Content-Length: " + std::to_string(body.size()) + "\r\n") +
           "\r\n" + body;
  };
  const std::vector<std::string>& sets = parameter_sets();
  const std::string format =
      h265()
          ? "a=rtpmap:96 H265/90000\r\na=framerate:30\r\na=fmtp:96 sprop-vps=" + base64(sets[0]) +
                ";sprop-sps=" + base64(sets[1]) + ";sprop-pps=" + base64(sets[2])
          : "a=rtpmap:96 H264/90000\r\na=framerate:30\r\na=fmtp:96 packetization-mode=1;"
            "profile-level-id=42C01E;sprop-parameter-sets=" +
                base64(sets[0]) + "," + base64(sets[1]);
  std::vector<t::ScriptStep> steps = {
      {"OPTIONS", reply("Public: OPTIONS, DESCRIBE, SETUP, PLAY, TEARDOWN\r\n"), "", false, ""},
      {"DESCRIBE",
       reply("Content-Type: application/sdp\r\n",
             "v=0\r\ns=x\r\nt=0 0\r\na=control:*\r\nm=video 0 RTP/AVP 96\r\n" + format +
                 "\r\na=control:stream=0\r\n"),
       "", false, ""},
      {"SETUP",
       reply("Transport: RTP/AVP/TCP;unicast;interleaved=0-1\r\nSession: s1;timeout=60\r\n"), "",
       false, ""},
      {"PLAY", reply("Session: s1\r\n"), "", false, ""}};
  steps.back().stream = [count](t::ScriptStream& stream) {
    if (stream.wait_until([] { return built.load(); })) {
      film(stream, count);
    }
    stream.close();
  };
  return steps;
}

Graph camera(const t::ScriptServer& server, int reconnect_every_s = 0) {
  nodes::groups::RtspEncodedInputOptions options;
  options.url = server.url("/camera");
  options.codec = codec;
  options.tcp = true;
  options.source_fps = 30;
  options.reconnect_interval_sec = reconnect_every_s;
  return nodes::groups::RtspEncodedInput(options);
}

// ---- the viewer --------------------------------------------------------------------------------

class Viewer {
public:
  Viewer() : fd_(::socket(AF_INET, SOCK_DGRAM | SOCK_CLOEXEC, 0)) {
    sockaddr_in a{};
    a.sin_family = AF_INET;
    a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    const timeval wait{.tv_sec = kSoonMs / 1000, .tv_usec = 0};
    socklen_t len = sizeof(a);
    require(fd_ >= 0 && ::bind(fd_, reinterpret_cast<sockaddr*>(&a), len) == 0 &&
                ::setsockopt(fd_, SOL_SOCKET, SO_RCVTIMEO, &wait, sizeof(wait)) == 0 &&
                ::getsockname(fd_, reinterpret_cast<sockaddr*>(&a), &len) == 0,
            "a viewer on 127.0.0.1");
    port_ = ntohs(a.sin_port);
  }
  Viewer(const Viewer&) = delete;
  Viewer& operator=(const Viewer&) = delete;
  ~Viewer() {
    ::close(fd_);
  }

  Graph sender() const {
    VideoSenderOptions options = VideoSenderOptions::Passthrough(codec);
    options.host = "127.0.0.1";
    options.video_port_base = port_;
    return nodes::groups::VideoSender(options);
  }

  struct Picture {
    std::uint32_t k = 0; // which of the camera's
    std::uint32_t time = 0;
  };
  // The next picture, whole and byte for byte the camera's, behind the one before it.
  Picture next(bool follows = true) {
    std::vector<std::string> units;
    std::uint32_t time = 0;
    for (bool marked = false; !marked;) {
      std::array<char, 65536> p{};
      const ssize_t size = ::recv(fd_, p.data(), p.size(), 0);
      require(size > 13, "a packet of the sender");
      const std::string_view packet(p.data(), static_cast<std::size_t>(size));
      const auto number = [&packet](std::size_t at, std::size_t bytes) {
        std::uint32_t value = 0;
        for (const char byte : packet.substr(at, bytes)) {
          value = value << 8U | static_cast<unsigned char>(byte);
        }
        return value;
      };
      require((number(0, 2) & 0xC07FU) == (h265() ? 0x8062U : 0x8060U),
              "RTP of payload type 96, and 98 for H.265");
      require(!started_ || number(2, 2) == ((sequence_ + 1U) & 0xffffU), "no packet is missing");
      require(!started_ || number(8, 4) == source_, "one stream");
      require(units.empty() || number(4, 4) == time, "one time for a picture");
      started_ = true;
      sequence_ = number(2, 2);
      time = number(4, 4);
      source_ = number(8, 4);
      marked = (number(1, 1) & 0x80U) != 0U;
      add(units, packet.substr(12));
    }
    const std::uint32_t k = which(units.back(), "the viewer");
    const std::set<std::string> front(units.begin(), units.end() - 1);
    const std::vector<std::string>& wanted = parameter_sets();
    const auto sets = static_cast<std::size_t>(std::ranges::count_if(
        wanted, [&front](const std::string& set) { return front.contains(set); }));
    // GStreamer repeats them each second, also where that is no key picture.
    const bool repeated = backend() == RunBackend::GStreamer && sets == wanted.size();
    require((repeated || sets == (k % kKeyEvery == 0U ? wanted.size() : 0U)) &&
                std::ranges::count_if(front,
                                      [](const auto& unit) { // an access unit delimiter
                                        return h265() ? unit[0] == 35 << 1 : (unit[0] & 0x1f) == 9;
                                      }) +
                        sets ==
                    front.size(),
            "each key picture has the parameter sets in front, no other has: picture " +
                std::to_string(k) + " in " + std::to_string(units.size()) + " units");
    // GStreamer leaves out pictures of its source when the machine is slow, also the first one.
    const std::uint32_t ahead = (k + kPictures - last_) % kPictures;
    require(!seen_     ? k % kKeyEvery == 0U || backend() == RunBackend::GStreamer
            : !follows ? true
                       : ahead == 1U || (backend() == RunBackend::GStreamer && ahead - 1U < 60U),
            "picture " + std::to_string(k) + " behind " + std::to_string(last_));
    seen_ = true;
    last_ = k;
    return {.k = k, .time = time};
  }

private:
  // The units, or the part of one, in an RTP payload (RFC 6184: single, STAP-A, FU-A; RFC 7798:
  // single, aggregation packet, fragmentation unit).
  static void add(std::vector<std::string>& units, std::string_view payload) {
    const std::size_t header = h265() ? 2U : 1U;
    const int type = h265() ? payload[0] >> 1 & 0x3f : payload[0] & 0x1f;
    if (type == (h265() ? 49 : 28)) {
      const char part = payload[header];
      if ((part & 0x80) != 0) {
        units.push_back(
            h265() ? std::string{static_cast<char>((payload[0] & 0x81) | (part & 0x3f) << 1),
                                 payload[1]}
                   : std::string(1, static_cast<char>((payload[0] & 0x60) | (part & 0x1f))));
      }
      require(!units.empty(), "a unit starts with its first part");
      units.back() += payload.substr(header + 1U);
    } else if (type == (h265() ? 48 : 24)) {
      for (payload.remove_prefix(header); payload.size() > 2U;) {
        const std::size_t size = static_cast<std::size_t>(static_cast<unsigned char>(payload[0]))
                                     << 8U |
                                 static_cast<unsigned char>(payload[1]);
        units.emplace_back(payload.substr(2, size));
        payload.remove_prefix(std::min(payload.size(), 2U + size));
      }
    } else {
      units.emplace_back(payload);
    }
  }

  int fd_ = -1;
  std::uint16_t port_ = 0;
  bool started_ = false;
  std::uint32_t sequence_ = 0;
  std::uint32_t source_ = 0;
  bool seen_ = false;
  std::uint32_t last_ = 0;
};

// ---- the rows ----------------------------------------------------------------------------------

void stopped(Run& run, const std::string& row) {
  require(run.last_error().empty(), row + ": it runs: " + run.last_error());
  if (backend() == RunBackend::Dataflow) {
    require(run_internal::stats(run).outputs_dropped == 0U, row + ": nothing dropped");
  }
  run.stop();
  require(!run.running() && run.last_error().empty(),
          row + ": a stop is no error: " + run.last_error());
}

void alone() {
  t::ScriptServer server(camera_steps());
  Viewer viewer;
  Graph g;
  g.connect(camera(server), viewer.sender());
  Run run = start(g);
  std::uint32_t before = viewer.next().time;
  for (int k = 0; k < 35; ++k) {
    const std::uint32_t time = viewer.next().time;
    require(time - before - 1U < 90'000U, "each picture later than the one before");
    before = time;
  }
  if (backend() == RunBackend::Dataflow) {
    const Result<TensorList> nothing = run.pull(0ms);
    require(nothing.status() == PullStatus::Error, "nothing to pull");
    require_contains(nothing.error().message, "this graph has no Output, only video senders",
                     "nothing to pull");
  }
  stopped(run, "alone");
}

// The camera's picture in an Output's unit, and its time.
std::pair<std::uint32_t, std::int64_t> pulled(Run& run) {
  Sample unit;
  PullError error;
  require(run.pull("units", kSoonMs, unit, &error) == PullStatus::Ok,
          "the Output of the units: " + error.message);
  const std::vector<std::uint8_t> data = unit.tensors.at(0).copy_payload_bytes();
  const std::string_view bytes(reinterpret_cast<const char*>(data.data()), data.size());
  const std::size_t slice = bytes.rfind(std::string_view("\0\0\1", 3)) + 3U;
  const std::uint32_t k = which(bytes.substr(slice), "the Output");
  if (backend() == RunBackend::Dataflow && k % kKeyEvery == 0U) {
    std::size_t behind = 0;
    for (const std::string& set : parameter_sets()) {
      const std::size_t at = bytes.find(set, behind);
      require(at < slice, "a key picture beside a sender has the parameter sets");
      behind = at + set.size();
    }
  }
  return {k, unit.pts_ns};
}

void beside_units() {
  t::ScriptServer server(camera_steps());
  Viewer viewer;
  Viewer second;
  const Graph source = camera(server);
  Graph queued;
  queued.add(nodes::Queue(QueueOptions{30, OverflowPolicy::Block}));
  queued.add(second.sender());
  Graph g;
  g.connect(source, nodes::Output("units", OutputOptions::EveryFrame(30)));
  g.connect(source, viewer.sender());
  g.connect(source, queued);
  Run run = start(g);
  std::map<std::uint32_t, std::int64_t> times;
  std::map<std::uint32_t, std::uint32_t> sent;
  for (int k = 0; k < 35; ++k) {
    times.insert(pulled(run));
    const Viewer::Picture picture = viewer.next();
    sent.emplace(picture.k, picture.time);
    (void)second.next();
  }
  std::erase_if(sent, [&times](const auto& picture) { return !times.contains(picture.first); });
  require(sent.size() > 10U, "the times of " + std::to_string(sent.size()) + " pictures");
  for (const auto& [k, time] : sent) {
    const std::int64_t since = times.at(k) - times.at(sent.begin()->first);
    const std::int64_t ticks = static_cast<std::int32_t>(time - sent.begin()->second);
    require(std::abs(ticks - since * 9 / 100'000) <= 1, "picture " + std::to_string(k) + ": " +
                                                            std::to_string(ticks) + " ticks for " +
                                                            std::to_string(since) + " ns");
  }
  stopped(run, "beside units");
}

void two_cameras() {
  t::ScriptServer one(camera_steps());
  t::ScriptServer other(camera_steps());
  Viewer first;
  Viewer second;
  Graph g;
  g.connect(camera(one), first.sender());
  g.connect(camera(other), second.sender());
  Run run = start(g);
  for (int k = 0; k < 15; ++k) {
    (void)first.next();
    (void)second.next();
  }
  stopped(run, "two cameras");
}

// `decode`: also a decoder, whose frames are pulled.
void nobody_pulls(bool decode) {
  t::ScriptServer server(camera_steps());
  Viewer viewer;
  const Graph source = camera(server);
  Graph g;
  g.connect(source, viewer.sender());
  g.connect(source, nodes::Output("units", OutputOptions::Latest()));
  if (decode) {
    Graph decoder;
    decoder.add(nodes::SimaDecode());
    g.connect(source, decoder);
    g.connect(decoder, nodes::Output("frames", OutputOptions::EveryFrame(4)));
  }
  Run run = start(g);
  std::uint32_t shown = 0;
  for (int k = 0; k < 75; ++k) {
    shown = viewer.next().k;
    if (decode) {
      Sample frame;
      PullError error;
      require(run.pull("frames", kSoonMs, frame, &error) == PullStatus::Ok,
              "a decoded frame beside units that nobody pulls: " + error.message);
    }
  }
  const std::uint32_t k = pulled(run).first;
  require((k + 15U + kPictures - shown) % kPictures < 100U,
          "a recent unit: picture " + std::to_string(k) + ", and the viewer has " +
              std::to_string(shown));
  require(run.last_error().empty(), "nobody pulls: it runs: " + run.last_error());
  if (backend() == RunBackend::Dataflow) { // GStreamer does not count them
    require(run_internal::stats(run).outputs_dropped >= 60U, "the units dropped are counted");
  }
}

void nobody_there() {
  t::ScriptServer server(camera_steps());
  const Graph source = camera(server);
  Graph g;
  g.connect(source, Viewer().sender()); // its port is closed from here on
  g.connect(source, nodes::Output("units", OutputOptions::EveryFrame(4)));
  Run run = start(g);
  for (int k = 0; k < 35; ++k) {
    (void)pulled(run);
  }
  stopped(run, "nobody there");
}

void a_camera_away() {
  std::vector<t::ScriptStep> steps = camera_steps(15);
  for (const t::ScriptStep& step : camera_steps()) { // the camera again, on its next connection
    steps.push_back(step);
  }
  t::ScriptServer server(std::move(steps));
  Viewer viewer;
  Graph g;
  g.connect(camera(server, 1), viewer.sender());
  Run run = start(g);
  std::uint32_t before = viewer.next().k;
  std::uint32_t after = viewer.next(false).k;
  while (after > before) { // at most the 15 of the first connection
    before = std::exchange(after, viewer.next(false).k);
  }
  require(after % kKeyEvery == 0U, "the camera again, from a key picture");
  for (int k = 0; k < 15; ++k) {
    (void)viewer.next();
  }
  stopped(run, "a camera away");
}

void a_late_camera() {
  t::ScriptServer server(camera_steps(), /*close_after_script=*/false, /*listening=*/false);
  Viewer viewer;
  Graph g;
  g.connect(camera(server, 1), viewer.sender());
  Run run = start(g);
  server.listen_now();
  for (int k = 0; k < 15; ++k) {
    (void)viewer.next();
  }
  stopped(run, "a late camera");
}

void again() {
  for (int k = 0; k < 5; ++k) {
    t::ScriptServer server(camera_steps());
    Viewer viewer;
    Graph g;
    g.connect(camera(server), viewer.sender());
    Run run = start(g);
    (void)viewer.next();
    stopped(run, "again");
  }
}

void beside_a_decoder() {
  GraphLinkOptions live;
  live.policy = GraphLinkPolicy::RealtimeLatestByStream;
  live.queue_depth = 3;
  live.stream_id = "stream0";
  t::ScriptServer server(camera_steps());
  Viewer viewer;
  const Graph branch = graphs::Branch("encoded", {"decode", "video"});
  Graph decoder("decode");
  decoder.connect(nodes::Input("decode"), nodes::SimaDecode());
  Graph video("video");
  video.connect(nodes::Input("video"), viewer.sender());
  Graph g;
  g.connect(camera(server), branch);
  g.connect(branch, decoder, live);
  g.connect(branch, video, live);
  g.connect(decoder, nodes::Output("frames", OutputOptions::EveryFrame(4)));
  Run run = start(g);
  std::int64_t before = -1;
  for (int k = 0; k < 35; ++k) {
    Sample frame;
    PullError error;
    require(run.pull("frames", kSoonMs, frame, &error) == PullStatus::Ok,
            "a decoded frame: " + error.message);
    require(frame.tensors.at(0).width() == kWidth && frame.tensors.at(0).height() == kHeight &&
                frame.pts_ns > before && frame.stream_id == "stream0",
            "the camera's frames, in order, of the stream that the link names: " + frame.stream_id);
    require(backend() == RunBackend::GStreamer || shown(frame.tensors.at(0)),
            "a picture of the camera");
    before = frame.pts_ns;
    (void)viewer.next();
  }
  stopped(run, "beside a decoder");
}

// A live link into the decoder, and a reader of its frames three times slower than the camera: at
// an Output, behind a second live link as a detector is, or behind a Queue that keeps every frame,
// which holds the decoder back: only there is the link itself late.
enum class Reader { Output, Live, Holds };

void a_slow_reader(const std::string& row, Reader reader) {
  GraphLinkOptions live;
  live.policy = GraphLinkPolicy::RealtimeLatestByStream;
  live.stream_id = "stream0";
  sent = 0;
  t::ScriptServer server(camera_steps());
  Graph decoder("decode");
  decoder.add(nodes::Input("decode"));
  decoder.add(nodes::SimaDecode());
  if (reader == Reader::Holds) {
    decoder.add(nodes::Queue(QueueOptions{4, OverflowPolicy::Block}));
  }
  Graph g;
  const Viewer viewer;
  const Graph branch = graphs::Branch("encoded", {"decode", "video"});
  Graph video("video");
  video.connect(nodes::Input("video"), viewer.sender());
  g.connect(camera(server), branch);
  g.connect(branch, decoder, live);
  g.connect(branch, video, live);
  if (reader == Reader::Live) {
    Graph into("into");
    into.connect(nodes::Input("frame"), nodes::Output("frames", OutputOptions::Latest()));
    g.connect(decoder, into, live);
  } else {
    g.connect(decoder, nodes::Output("frames", OutputOptions::EveryFrame(4)));
  }
  Run run = start(g);
  std::optional<std::uint32_t> last;
  std::int64_t before = -1;
  std::uint32_t gaps = 0;
  std::uint32_t inside = 0; // gaps that do not end at a key picture
  std::uint32_t foreign = 0;
  std::uint32_t behind = 0;
  constexpr int kPulls = 60;
  for (int n = 0; n < kPulls; ++n) {
    std::this_thread::sleep_for(100ms);
    Sample frame;
    PullError error;
    require(run.pull("frames", kSoonMs, frame, &error) == PullStatus::Ok,
            row + ": a decoded frame: " + error.message);
    require(frame.pts_ns > before && frame.stream_id == "stream0", row + ": the frames in order");
    const std::optional<std::uint32_t> k = shown(frame.tensors.at(0));
    if (!k) {
      ++foreign;
    } else if (last) {
      const std::uint32_t ahead = (*k + kPictures - *last) % kPictures;
      gaps += ahead == 1U ? 0U : 1U;
      inside += ahead == 1U || *k % kKeyEvery == 0U ? 0U : 1U;
    }
    if (k) {
      behind = (sent.load() + kPictures - *k) % kPictures;
    }
    last = k;
    before = frame.pts_ns;
  }
  std::cout << "[" << row << "] " << kPulls << " frames of " << sent.load() << " pictures, " << gaps
            << " gaps (" << inside << " inside a group of pictures), " << foreign
            << " not the camera's, the last " << behind << " pictures behind\n";
  if (backend() == RunBackend::Dataflow) { // GStreamer's link leaves out single units
    require(foreign == 0U, row + ": every frame is a picture of the camera");
    require(reader != Reader::Holds || (gaps > 0U && inside == 0U),
            row + ": it leaves pictures out, and goes on at a key picture");
    // How far a decoder that is held back falls behind before it goes on depends on its buffers.
    require(reader == Reader::Holds || behind < 90U, row + ": the frames are recent");
  }
  require(run.last_error().empty(), row + ": it runs: " + run.last_error());
}

void two_into_one() {
  t::ScriptServer one(camera_steps());
  // The cameras are silent until the graph is built, and answer once. GStreamer's build of a merge
  // outlasts the reconnect interval, and opens them again: there both are up at the build, and none
  // reconnects.
  const bool is_late = backend() == RunBackend::Dataflow;
  t::ScriptServer late(camera_steps(), /*close_after_script=*/false, /*listening=*/!is_late);
  std::array<Viewer, 2> viewers;
  Graph into("into");
  into.connect(nodes::Input("frame"), nodes::Output("frames", OutputOptions::Latest()));
  Graph g;
  for (std::size_t k = 0; k < viewers.size(); ++k) {
    GraphLinkOptions live;
    live.policy = GraphLinkPolicy::RealtimeLatestByStream;
    live.stream_id = "stream" + std::to_string(k);
    const Graph source = camera(k == 0U ? one : late, is_late ? 1 : 0);
    Graph decoder("decode");
    decoder.connect(nodes::Input("decode"), nodes::SimaDecode());
    g.connect(source, decoder);
    g.connect(source, viewers.at(k).sender(), live);
    g.connect(decoder, into, live);
  }
  Run run = start(g);
  for (int k = 0; k < 5; ++k) {
    (void)viewers[0].next();
  }
  if (is_late) {
    late.listen_now();
  }
  for (int k = 0; k < 15; ++k) {
    (void)viewers[1].next();
  }
  std::set<std::string> streams;
  for (int k = 0; k < 200 && streams.size() < 2U; ++k) {
    Sample frame;
    PullError error;
    require(run.pull("frames", kSoonMs, frame, &error) == PullStatus::Ok,
            "a frame of the cameras: " + error.message);
    streams.insert(frame.stream_id);
  }
  require(streams == std::set<std::string>{"stream0", "stream1"}, "the frames of both cameras");
  require(run.last_error().empty(), "no error of the Run: " + run.last_error());
}

} // namespace

int main(int argc, char** argv) {
  try {
    sima_test::select_backend(argc, argv);
  } catch (const std::exception& e) {
    std::cerr << "[FAIL] " << e.what() << "\n";
    return 1;
  }
  const bool decoder =
      std::ranges::find(argv, argv + argc, std::string_view("--decoder"),
                        [](const char* arg) { return std::string_view(arg); }) != argv + argc;
  using Row = std::pair<const char*, void (*)()>;
  const std::vector<Row> rows =
      decoder ? std::vector<Row>{{"beside a decoder", beside_a_decoder},
                                 {"a slow reader",
                                  [] { a_slow_reader("a slow reader", Reader::Output); }},
                                 {"a slow detector",
                                  [] { a_slow_reader("a slow detector", Reader::Live); }},
                                 {"a late decoder",
                                  [] { a_slow_reader("a late decoder", Reader::Holds); }},
                                 {"two into one", two_into_one},
                                 {"nobody pulls, beside a decoder", [] { nobody_pulls(true); }}}
              : std::vector<Row>{{"alone", alone},
                                 {"beside units", beside_units},
                                 {"two cameras", two_cameras},
                                 {"nobody pulls", [] { nobody_pulls(false); }},
                                 {"nobody there", nobody_there},
                                 {"a camera away", a_camera_away},
                                 {"a late camera", a_late_camera},
                                 {"again", again}};
  return sima_test::run_test("unit_dataflow_camera_forward_test", [&] {
    for (const RtspCodec each : {RtspCodec::H264, RtspCodec::H265}) {
      if (decoder && each == RtspCodec::H265) {
        break; // the H.265 camera's pictures are none for a decoder
      }
      codec = each;
      for (const auto& [name, row] : rows) {
        row();
        std::cout << "[OK] " << (h265() ? "H.265: " : "H.264: ") << name << "\n";
      }
    }
  });
}
