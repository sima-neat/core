#include "asset_utils.h"
#include "gst/GstInit.h"
#include "model_archive_test_utils.h"
#include "nodes/common/FileInput.h"
#include "nodes/sima/H264Parse.h"
#include "nodes/common/Output.h"
#include "nodes/common/VideoTrackSelect.h"
#include "nodes/groups/VideoSender.h"
#include "nodes/io/Input.h"
#include "nodes/sima/SimaDecode.h"
#include "pipeline/EncodedSampleUtil.h"
#include "pipeline/ErrorCodes.h"
#include "pipeline/Graph.h"
#include "pipeline/runtime/RunCore.h"
#include "test_utils.h"
#include "support/legacy_input_memory_policy.h"
#include "udp_test_utils.h"

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <future>
#include <iostream>
#include <mutex>
#include <numeric>
#include <set>

namespace {
using namespace simaai::neat;
namespace fs = std::filesystem;

std::vector<std::uint8_t> read_bytes(const fs::path& path) {
  std::ifstream file(path, std::ios::binary);
  require(file.good(), "missing decoder fixture: " + path.string());
  return {std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>()};
}

Sample pull_frame(Run& run) {
  Sample sample;
  PullError error;
  const auto status = run.pull(5000, sample, &error);
  require(status == PullStatus::Ok, "decode/pull failed: " + error.message);
  return sample;
}

void add_parser(Graph& graph, SimaDecodeType codec) {
  if (codec == SimaDecodeType::H264) {
    H264ParseOptions options;
    options.config_interval = -1;
    options.enforce_caps = true;
    options.alignment = H264ParseOptions::Alignment::AU;
    options.stream_format = H264ParseOptions::StreamFormat::ByteStream;
    graph.add(nodes::H264Parse(options));
  } else if (codec == SimaDecodeType::H265) {
    graph.custom("h265parse name=byte_stream_parse disable-passthrough=true config-interval=-1 ! "
                 "video/x-h265,parsed=true,stream-format=byte-stream,alignment=au");
  }
}

void add_mp4_source(Graph& source, const fs::path& path, SimaDecodeType codec, bool packetized) {
  source.add(nodes::FileInput(path.string()));
  source.add(nodes::VideoTrackSelect(0));
  if (!packetized) {
    add_parser(source, codec);
  } else if (codec == SimaDecodeType::H264) {
    source.add(nodes::H264Parse(1));
  } else {
    source.custom("h265parse name=hvc1_parse config-interval=1 ! capsfilter name=hvc1_caps "
                  "caps=\"video/x-h265,stream-format=hvc1,alignment=au\"");
  }
}

enum class Fixture { Elementary, Mp4ByteStream, Mp4Packetized };

std::vector<Sample> load_access_units(const fs::path& path, SimaDecodeType codec, Fixture fixture) {
  Graph graph("accuracy-access-units");
  const bool reordered = fixture != Fixture::Elementary;
  if (reordered) {
    add_mp4_source(graph, path, codec, fixture == Fixture::Mp4Packetized);
  } else {
    graph.add(nodes::FileInput(path.string()));
    add_parser(graph, codec);
  }
  graph.add(nodes::Output(OutputOptions::EveryFrame(16)));
  RunOptions options;
  options.output_memory = OutputMemory::Owned;
  auto run = graph.build(options);
  std::vector<Sample> frames;
  for (int i = 0; i < 12; ++i) {
    auto sample = pull_frame(run);
    require(sample_payload_type(sample) == PayloadType::Encoded, "expected encoded access unit");
    if (reordered) {
      require(sample.pts_ns >= 0 && sample.dts_ns >= 0 && sample.duration_ns > 0,
              "B-frame fixture must preserve packet PTS/DTS/duration");
    } else {
      sample.pts_ns = sample.dts_ns = i * (1000000000LL / 30);
      sample.duration_ns = 1000000000LL / 30;
    }
    frames.push_back(std::move(sample));
  }
  run.stop();
  if (reordered) {
    std::set<int64_t> timestamps;
    bool saw_reordering = false;
    for (std::size_t i = 0; i < frames.size(); ++i) {
      require(timestamps.insert(frames[i].pts_ns).second, "duplicate fixture PTS");
      if (i != 0 && frames[i].pts_ns < frames[i - 1].pts_ns) {
        saw_reordering = true;
      }
    }
    require(saw_reordering, "fixture did not expose B-frame decode order");
  }
  return frames;
}

std::vector<std::uint8_t> visible_pixels(const Sample& sample, bool i420, int width, int height) {
  const auto tensors = tensors_from_sample(sample, true);
  require(tensors.size() == 1, "expected one decoded tensor");
  const auto& tensor = tensors.front();
  require(tensor.width() == width && tensor.height() == height, "decoded dimensions changed");
  require(i420 ? tensor.is_i420() : tensor.is_nv12(), "unexpected decoded layout");
  auto bytes = i420 ? tensor.copy_i420_contiguous() : tensor.copy_nv12_contiguous();
  require(bytes.size() == static_cast<std::size_t>(width * height * 3 / 2),
          "incomplete visible decoded planes");
  return bytes;
}

void set_identity(std::vector<Sample>& frames, const std::string& name) {
  for (std::size_t i = 0; i < frames.size(); ++i) {
    // Source identity is not decode/presentation order; zero is an explicit valid ID.
    frames[i].frame_id = i == 0 ? 0 : 1009 + static_cast<int64_t>(i) * 37;
    frames[i].stream_id = name;
    frames[i].attributes["fixture-frame"] = std::to_string(i);
  }
}

std::vector<std::size_t> presentation_order(const std::vector<Sample>& frames) {
  std::vector<std::size_t> presentation(frames.size());
  std::iota(presentation.begin(), presentation.end(), 0);
  std::sort(presentation.begin(), presentation.end(),
            [&](auto a, auto b) { return frames[a].pts_ns < frames[b].pts_ns; });
  return presentation;
}

void add_encoded_input(Graph& graph, const Sample& first) {
  InputOptions input;
  input.payload_type = PayloadType::Encoded;
  input.caps_override = first.caps_string;
  input.memory_policy = sima_test::legacy_input_policy::SystemMemory;
  input.block = true;
  input.pool_max_buffers = 4;
  graph.add(nodes::Input(input));
}

void check_picture_metadata(const Sample& out, const Sample& expected, bool check_identity,
                            const std::string& context) {
  require(out.pts_ns == expected.pts_ns, context + ": presentation timestamp/order changed");
  require(out.dts_ns == expected.dts_ns, context + ": decode timestamp changed");
  require(out.duration_ns == expected.duration_ns, context + ": duration changed");
  if (check_identity) {
    require(out.stream_id == expected.stream_id, context + ": stream identity changed");
    require(out.frame_id == expected.frame_id, context + ": decoder source frame identity changed");
    require(out.attributes == expected.attributes, context + ": frame attributes shifted");
  }
}

void run_case(const std::string& name, std::vector<Sample> frames,
              const std::vector<std::uint8_t>& reference, SimaDecodeOptions decode,
              OutputMemory memory, int width, int height, int fps,
              const char* custom_decoder = nullptr) {
  const bool i420 = decode.out_format == FormatTag::I420;
  const std::size_t frame_bytes = static_cast<std::size_t>(width * height * 3 / 2);
  require(reference.size() >= frames.size() * frame_bytes, "short software reference");
  set_identity(frames, name);
  const auto presentation = presentation_order(frames);

  Graph graph(name);
  add_encoded_input(graph, frames.front());
  decode.dec_width = width;
  decode.dec_height = height;
  decode.dec_fps = fps;
  if (custom_decoder)
    graph.custom(custom_decoder);
  else
    graph.add(nodes::SimaDecode(decode));
  graph.add(nodes::Output(OutputOptions::EveryFrame(2)));
  RunOptions options;
  options.output_memory = memory;
  options.overflow_policy = OverflowPolicy::Block;
  options.queue_depth = 4;
  // A single AU cannot emit reordered video. Build with preflight enabled and push the full stream.
  options.startup_preflight = true;
  auto run = graph.build(Sample{frames.front()}, options);
  auto producer = std::async(std::launch::async, [&] {
    for (const auto& frame : frames) {
      require(run.push(Sample{frame}), "encoded input was rejected");
    }
    run.close_input();
  });
  Sample retained;
  std::vector<std::uint8_t> retained_bytes;
  try {
    for (std::size_t i = 0; i < frames.size(); ++i) {
      auto out = pull_frame(run);
      const auto& expected = frames[presentation[i]];
      require(out.owned == (memory == OutputMemory::Owned), "output ownership mode changed");
      check_picture_metadata(out, expected, true, name + ": picture " + std::to_string(i));
      auto pixels = visible_pixels(out, i420, width, height);
      int max_error = 0;
      for (std::size_t byte = 0; byte < pixels.size(); ++byte) {
        max_error = std::max(max_error,
                             std::abs(int(pixels[byte]) - int(reference[i * frame_bytes + byte])));
      }
      require(max_error <= (i420 ? 3 : 0),
              "software-reference pixel mismatch: " + std::to_string(max_error));
      if (i == 0) {
        retained = out;
        retained_bytes = std::move(pixels);
      }
    }
    Sample extra;
    PullError error;
    require(run.pull(5000, extra, &error) == PullStatus::Closed, "missing EOS or extra output");
    producer.get();
    run.stop();
  } catch (...) {
    run.stop();
    producer.wait();
    throw;
  }
  require(visible_pixels(retained, i420, width, height) == retained_bytes,
          "retained output changed during later decoding or stop");
  std::cout << "[OK] " << name << " frames=" << frames.size() << "\n";
}

std::size_t count_occurrences(const std::string& text, const std::string& token) {
  std::size_t count = 0;
  for (auto at = text.find(token); at != std::string::npos; at = text.find(token, at + 1)) {
    ++count;
  }
  return count;
}

// Launch strings of the Run's pipeline segments, built or failed, that are not being built now.
std::vector<std::string> rendered_segments(const Run& run) {
  std::vector<std::string> segments;
  for (const auto& segment : run_internal::core(run)->graph_execution().pipelines) {
    if (!segment) {
      continue;
    }
    std::lock_guard<std::mutex> lock(segment->transport.mu);
    if (!segment->transport.building && !segment->last_pipeline.empty()) {
      segments.push_back(segment->last_pipeline);
    }
  }
  return segments;
}

enum class DecoderPath { Direct, Auto, Explicit };
enum class Source { MP4, Application };

void run_encoded_fanout(SimaDecodeType stream, SimaDecodeType decode, const fs::path& root,
                        Source input, DecoderPath route, std::vector<Sample> frames) {
  const bool h264 = stream == SimaDecodeType::H264;
  const bool application = input == Source::Application;
  const bool packetized = route != DecoderPath::Direct;
  const std::string stem = h264 ? "h264" : "h265";
  const std::string variant = route == DecoderPath::Direct ? "direct"
                              : route == DecoderPath::Auto ? "auto"
                                                           : "explicit";
  const std::string name = stem + (application ? "-app" : "-mp4") + "-fanout-" +
                           (stream == decode ? variant : "codec-mismatch");
  const auto path = root / (stem + "_ipb.mp4");
  const auto presentation = presentation_order(frames);
  constexpr int kWidth = 160;
  constexpr int kHeight = 96;
  const auto pictures = frames.size();
  constexpr std::size_t kFrameBytes = kWidth * kHeight * 3 / 2;
  const auto reference = read_bytes(root / (stem + "_ipb.nv12"));
  require(reference.size() >= pictures * kFrameBytes, name + ": short software reference");
  sima_test::UdpReceiver udp;

  Graph source(name + "-source");
  if (application) {
    set_identity(frames, name);
    add_encoded_input(source, frames.front());
  } else {
    add_mp4_source(source, path, stream, packetized);
  }
  SimaDecodeOptions options;
  options.type = decode;
  options.dec_width = kWidth;
  options.dec_height = kHeight;
  options.dec_fps = 10;
  Graph decoder(name + "-decoder");
  if (route == DecoderPath::Explicit) {
    add_parser(decoder, stream);
  }
  decoder.add(nodes::SimaDecode(options));
  decoder.add(nodes::Output(OutputOptions::EveryFrame(16)));
  auto sender = nodes::groups::VideoSenderOptions::Passthrough(
      h264 ? nodes::groups::RtspCodec::H264 : nodes::groups::RtspCodec::H265);
  sender.host = "127.0.0.1";
  sender.video_port_base = udp.port();
  sender.channel = 0;

  Graph graph(name);
  graph.connect(source, decoder);
  graph.connect(source, nodes::groups::VideoSender(sender));
  RunOptions run_options;
  run_options.queue_depth = 16;
  run_options.overflow_policy = OverflowPolicy::Block;
  run_options.startup_preflight = false;
  auto run = application ? graph.build(Sample{frames.front()}, run_options) : graph.build();
  const std::string parser = h264 ? "h264parse name=" : "h265parse name=";
  std::size_t marked = 0;
  try {
    if (stream != decode) {
      // A decoder of the other codec keeps its Input unparsed and fails instead of decoding.
      Sample sample;
      PullError error;
      const auto status = run.pull(10000, sample, &error);
      require(status == PullStatus::Error, name + ": the decoder was not refused, pull status " +
                                               std::to_string(static_cast<int>(status)));
      require(error.code == error_codes::kMediaCaps,
              name + ": expected " + error_codes::kMediaCaps + ", got " + error.code);
      std::size_t decoders = 0;
      for (const auto& segment : rendered_segments(run)) {
        if (segment.find("neatdecoder") == std::string::npos)
          continue;
        ++decoders;
        require(segment.find("_decoder_parse") == std::string::npos,
                name + ": a parser was added: " + segment);
      }
      require(decoders == 1,
              name + ": expected one decoder segment, got " + std::to_string(decoders));
      run.stop();
      std::cout << "[OK] " << name << " refused: " << error.message << "\n";
      return;
    }
    if (application) {
      // Both queues hold the entire fixture. EOS releases the last reordered pictures.
      for (const auto& frame : frames) {
        require(run.push(Sample{frame}), name + ": encoded input was rejected");
      }
      run.close_input();
    }
    for (std::size_t i = 0; i < pictures; ++i) {
      const auto out = pull_frame(run);
      check_picture_metadata(out, frames[presentation[i]], application,
                             name + ": picture " + std::to_string(i));
      const auto pixels = visible_pixels(out, false, kWidth, kHeight);
      require(std::equal(pixels.begin(), pixels.end(), reference.begin() + i * kFrameBytes),
              name + ": picture " + std::to_string(i) + " differs from the software reference");
    }
    Sample extra;
    PullError error;
    require(run.pull(5000, extra, &error) == PullStatus::Closed,
            name + ": missing EOS or extra output");
    // Every picture ends in one RTP packet with the marker bit set.
    const auto payload_type = static_cast<unsigned>(sender.rtp.payload_type);
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(30);
    std::string packet;
    while (marked < pictures) {
      const auto left = std::chrono::duration_cast<std::chrono::milliseconds>(
          deadline - std::chrono::steady_clock::now());
      if (left.count() <= 0 || !udp.recv_one(&packet, static_cast<int>(left.count()))) {
        break;
      }
      const auto byte = [&](std::size_t at) { return static_cast<unsigned>(packet[at]) & 0xffU; };
      require(packet.size() > 12 && (byte(0) >> 6) == 2 && (byte(1) & 0x7fU) == payload_type,
              name + ": expected RTP version 2 with payload type " + std::to_string(payload_type) +
                  ", got " + std::to_string(packet.size()) + " bytes starting " +
                  std::to_string(byte(0)) + "," + std::to_string(byte(1)));
      marked += (byte(1) & 0x80U) != 0 ? 1 : 0;
    }
    // The sender must still receive the original access-unit format.
    const std::string format = !packetized ? "stream-format=(string)byte-stream"
                               : h264      ? "stream-format=(string)avc,"
                                           : "stream-format=(string)hvc1,";
    std::size_t decoders = 0;
    std::size_t senders = 0;
    for (const auto& segment : rendered_segments(run)) {
      const auto caps_at = segment.find("caps=\"");
      const std::string input_caps =
          segment.rfind("appsrc ", 0) == 0 && caps_at != std::string::npos
              ? segment.substr(caps_at, segment.find('"', caps_at + 6) - caps_at)
              : std::string();
      if (segment.find("neatdecoder") != std::string::npos) {
        ++decoders;
        require(count_occurrences(segment, "parse name=") == (packetized ? 1U : 0U) &&
                    (!packetized || segment.find(parser) != std::string::npos),
                name + ": unexpected decoder parser path: " + segment);
      } else if (segment.find("udpsink") != std::string::npos) {
        ++senders;
        require(input_caps.find(format) != std::string::npos &&
                    (!packetized || input_caps.find("codec_data=(buffer)") != std::string::npos) &&
                    segment.find("_decoder_parse") == std::string::npos,
                name + ": the sender leg lost its input caps: " + segment);
      }
    }
    require(decoders == 1 && senders == 1,
            name + ": expected one decoder and one sender segment, got " +
                std::to_string(decoders) + " and " + std::to_string(senders));
  } catch (...) {
    run.stop();
    throw;
  }
  run.stop();
  require(marked == pictures, name + ": the sender completed " + std::to_string(marked) + " of " +
                                  std::to_string(pictures) + " pictures");
  std::cout << "[OK] " << name << " pictures=" << pictures << "\n";
}
} // namespace

int main() {
  try {
    gst_init_once();
    const auto root = sima_test::test_codec_perf_h264_fixture_path().parent_path();
    for (auto codec : {SimaDecodeType::H264, SimaDecodeType::H265}) {
      const std::string name = codec == SimaDecodeType::H264 ? "h264" : "h265";
      const auto path = root / (name + "_ipb.mp4");
      const auto direct = load_access_units(path, codec, Fixture::Mp4ByteStream);
      const auto packetized = load_access_units(path, codec, Fixture::Mp4Packetized);
      if (codec == SimaDecodeType::H264) {
        run_encoded_fanout(codec, SimaDecodeType::H265, root, Source::MP4, DecoderPath::Auto,
                           packetized);
      }
      for (auto route : {DecoderPath::Direct, DecoderPath::Auto, DecoderPath::Explicit}) {
        const auto& frames = route == DecoderPath::Direct ? direct : packetized;
        run_encoded_fanout(codec, codec, root, Source::MP4, route, frames);
        run_encoded_fanout(codec, codec, root, Source::Application, route, frames);
      }
      {
        // Reordering outlives a single pending record even without a parser.
        sima_test::ScopedEnvVar capacity("SIMA_GRAPH_IDENTITY_MAP_CAPACITY", "1");
        std::cout << "[RUN] " << name << " application fanout with identity capacity 1\n";
        run_encoded_fanout(codec, codec, root, Source::Application, DecoderPath::Direct, direct);
        run_encoded_fanout(codec, codec, root, Source::Application, DecoderPath::Auto, packetized);
      }
      SimaDecodeOptions options;
      options.type = codec;
      options.decoder_tuning = "default";
      run_case(name + "-ipb-auto", direct, read_bytes(root / (name + "_ipb.nv12")), options,
               codec == SimaDecodeType::H264 ? OutputMemory::ZeroCopy : OutputMemory::Owned, 160,
               96, 10);
      if (codec == SimaDecodeType::H264) {
        for (const auto* decoder : {"neatdecoder", "neatdecoder dec-type=\"H264\""}) {
          run_case(decoder, direct, read_bytes(root / "h264_ipb.nv12"), options,
                   OutputMemory::Owned, 160, 96, 10, decoder);
        }
      }
      const auto no_b = codec == SimaDecodeType::H264
                            ? sima_test::test_codec_perf_h264_fixture_path()
                            : sima_test::test_codec_perf_h265_fixture_path();
      options.decoder_tuning = "throughput-low-latency";
      options.input_buffers = 2;
      options.num_buffers = 4;
      run_case(name + "-no-b-overrides", load_access_units(no_b, codec, Fixture::Elementary),
               read_bytes(root / (name + "_no_b.nv12")), options,
               codec == SimaDecodeType::H264 ? OutputMemory::Owned : OutputMemory::ZeroCopy, 1280,
               720, 30);
    }
    std::vector<Sample> jpeg;
    std::vector<std::uint8_t> reference;
    for (int i = 0; i < 4; ++i) {
      const auto stem = "jpeg422_" + std::to_string(i);
      jpeg.push_back(make_encoded_sample(read_bytes(root / (stem + ".jpg")),
                                         "image/jpeg,width=160,height=96,framerate=10/1",
                                         i * 100000000LL, i * 100000000LL, 100000000LL));
      const auto bytes = read_bytes(root / (stem + ".i420"));
      reference.insert(reference.end(), bytes.begin(), bytes.end());
    }
    SimaDecodeOptions options;
    options.type = SimaDecodeType::MJPEG;
    options.out_format = FormatTag::I420;
    run_case("mjpeg-negotiated-i420", jpeg, reference, options, OutputMemory::Owned, 160, 96, 10,
             "neatdecoder dec-fmt=YUV420P zero-copy-output=false");
    run_case("mjpeg-422-i420", std::move(jpeg), reference, options, OutputMemory::Owned, 160, 96,
             10);
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "[FAIL] " << error.what() << "\n";
    return 1;
  }
}
