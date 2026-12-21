#include "asset_utils.h"
#include "gst/GstInit.h"
#include "nodes/common/FileInput.h"
#include "nodes/sima/H264Parse.h"
#include "nodes/common/Output.h"
#include "nodes/common/VideoTrackSelect.h"
#include "nodes/io/Input.h"
#include "nodes/sima/SimaDecode.h"
#include "pipeline/EncodedSampleUtil.h"
#include "pipeline/Graph.h"
#include "test_utils.h"
#include "support/legacy_input_memory_policy.h"

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <future>
#include <iostream>
#include <numeric>
#include <set>
#include <thread>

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
    graph.custom("h265parse disable-passthrough=true config-interval=-1 ! "
                 "video/x-h265,parsed=true,stream-format=byte-stream,alignment=au");
  }
}

std::vector<Sample> load_access_units(const fs::path& path, SimaDecodeType codec, bool reordered) {
  Graph graph("accuracy-access-units");
  graph.add(nodes::FileInput(path.string()));
  if (reordered) {
    graph.add(nodes::VideoTrackSelect());
  }
  add_parser(graph, codec);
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

std::vector<Sample> presentation_only(const std::vector<Sample>& access_units) {
  std::vector<Sample> frames;
  frames.reserve(access_units.size());
  for (const auto& au : access_units) {
    // Construct from bytes so no retained GstBuffer can carry the original DTS.
    frames.push_back(make_encoded_sample(au.tensors.front().copy_payload_bytes(), au.caps_string,
                                         au.pts_ns, -1, au.duration_ns));
  }
  return frames;
}

void push_access_units(Run& run, const std::vector<Sample>& frames, bool pace) {
  const auto start = std::chrono::steady_clock::now() + std::chrono::milliseconds(100);
  for (const auto& frame : frames) {
    if (pace)
      std::this_thread::sleep_until(start + std::chrono::nanoseconds(frame.pts_ns));
    require(run.push(Sample{frame}), "encoded input was rejected");
  }
  run.close_input();
}

void run_parser_case(const std::string& name, const std::vector<Sample>& frames,
                     SimaDecodeType codec, bool do_timestamp) {
  Graph graph(name);
  InputOptions input;
  input.payload_type = PayloadType::Encoded;
  input.caps_override = frames.front().caps_string;
  input.memory_policy = sima_test::legacy_input_policy::SystemMemory;
  input.do_timestamp = do_timestamp;
  graph.add(nodes::Input(input));
  add_parser(graph, codec);
  graph.add(nodes::Output(OutputOptions::EveryFrame(2)));
  RunOptions options;
  options.output_memory = OutputMemory::Owned;
  options.overflow_policy = OverflowPolicy::Block;
  options.queue_depth = 4;
  options.startup_preflight = false;
  auto run = graph.build(Sample{frames.front()}, options);
  auto producer = std::async(std::launch::async, [&] { push_access_units(run, frames, true); });
  try {
    for (std::size_t i = 0; i < frames.size(); ++i) {
      const auto output = pull_frame(run);
      require(sample_payload_type(output) == PayloadType::Encoded, name + ": expected encoded AU");
      require(output.pts_ns == frames[i].pts_ns, name + ": PTS changed at AU " + std::to_string(i) +
                                                     " (expected " +
                                                     std::to_string(frames[i].pts_ns) + ", got " +
                                                     std::to_string(output.pts_ns) + ")");
    }
    Sample extra;
    PullError error;
    require(run.pull(5000, extra, &error) == PullStatus::Closed,
            name + ": missing EOS or extra AU");
    producer.get();
    run.stop();
  } catch (...) {
    run.stop();
    producer.wait();
    throw;
  }
  std::cout << "[OK] " << name << " access units=" << frames.size() << "\n";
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

void require_distinct_reference_pictures(const std::vector<std::uint8_t>& reference,
                                         std::size_t frame_count, std::size_t frame_bytes) {
  require(frame_count > 0 && reference.size() == frame_count * frame_bytes,
          "expected one complete reference picture per input AU");
  for (std::size_t i = 0; i < frame_count; ++i) {
    const auto first = reference.cbegin() + i * frame_bytes;
    for (std::size_t j = i + 1; j < frame_count; ++j) {
      require(!std::equal(first, first + frame_bytes, reference.cbegin() + j * frame_bytes),
              "reference pictures must identify distinct frames: " + std::to_string(i) + " and " +
                  std::to_string(j));
    }
  }
}

void run_case(const std::string& name, std::vector<Sample> frames,
              const std::vector<std::uint8_t>& reference, SimaDecodeOptions decode,
              OutputMemory memory, int width, int height, int fps,
              const char* custom_decoder = nullptr, bool parse_ingress = false) {
  const bool i420 = decode.out_format == FormatTag::I420;
  const std::size_t frame_bytes = static_cast<std::size_t>(width * height * 3 / 2);
  require(reference.size() >= frames.size() * frame_bytes, "short software reference");
  for (std::size_t i = 0; i < frames.size(); ++i) {
    // Source identity is not decode/presentation order; zero is an explicit valid ID.
    frames[i].frame_id = i == 0 ? 0 : 1009 + static_cast<int64_t>(i) * 37;
    frames[i].stream_id = name;
    frames[i].attributes["fixture-frame"] = std::to_string(i);
  }
  std::vector<std::size_t> presentation(frames.size());
  std::iota(presentation.begin(), presentation.end(), 0);
  std::sort(presentation.begin(), presentation.end(),
            [&](auto a, auto b) { return frames[a].pts_ns < frames[b].pts_ns; });

  if (parse_ingress) {
    require(!i420, "parser picture identity requires exact NV12 reference bytes");
    require_distinct_reference_pictures(reference, frames.size(), frame_bytes);
    require(frames[presentation.front()].pts_ns >= 0 &&
                std::adjacent_find(presentation.begin(), presentation.end(),
                                   [&](auto a, auto b) {
                                     return frames[a].pts_ns == frames[b].pts_ns;
                                   }) == presentation.end(),
            "parser picture identity requires distinct valid presentation timestamps");
  }

  Graph graph(name);
  InputOptions input;
  input.payload_type = PayloadType::Encoded;
  input.caps_override = frames.front().caps_string;
  input.memory_policy = sima_test::legacy_input_policy::SystemMemory;
  input.block = true;
  input.pool_max_buffers = 4;
  graph.add(nodes::Input(input));
  if (parse_ingress)
    add_parser(graph, decode.type);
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
  const bool pace = parse_ingress && frames.front().dts_ns < 0;
  auto producer = std::async(std::launch::async, [&] { push_access_units(run, frames, pace); });
  Sample retained;
  std::vector<std::uint8_t> retained_bytes;
  try {
    for (std::size_t i = 0; i < frames.size(); ++i) {
      auto out = pull_frame(run);
      const auto& expected = frames[presentation[i]];
      require(out.owned == (memory == OutputMemory::Owned), "output ownership mode changed");
      require(out.pts_ns == expected.pts_ns, "presentation timestamp/order changed");
      if (!parse_ingress) {
        require(out.dts_ns == expected.dts_ns && out.duration_ns == expected.duration_ns,
                "frame timing changed");
        require(out.stream_id == expected.stream_id, "stream identity changed");
        require(out.frame_id == expected.frame_id, "decoder source frame identity changed");
        require(out.attributes == expected.attributes, "frame attributes shifted");
      }
      auto pixels = visible_pixels(out, i420, width, height);
      if (parse_ingress) {
        // The explicit parser can drop caller metadata. Identify pictures by their exact
        // reference bytes at this presentation position, not by decoder-generated IDs.
        require(std::equal(pixels.cbegin(), pixels.cend(), reference.cbegin() + i * frame_bytes),
                "decoded picture differs from the reference at presentation index " +
                    std::to_string(i));
      } else {
        int max_error = 0;
        for (std::size_t byte = 0; byte < pixels.size(); ++byte) {
          max_error = std::max(
              max_error, std::abs(int(pixels[byte]) - int(reference[i * frame_bytes + byte])));
        }
        require(max_error <= (i420 ? 3 : 0),
                "software-reference pixel mismatch: " + std::to_string(max_error));
      }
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

// Only the decoder's 4:2:2 refusal passes: misconfig.media_format from the decoder stage, with
// neatdecoder's own message (the JPEG chroma refusal) on the bus.
void require_422_refusal(const std::string& name, const std::string& code,
                         const std::string& message, const GraphReport* report) {
  const std::string stage = "refused_422_decoder";
  require(code == "misconfig.media_format",
          name + ": 4:2:2 JPEG refusal has error code '" + code + "': " + message);
  require(message.find("Stage: " + stage) != std::string::npos,
          name + ": 4:2:2 JPEG refusal did not name the decoder stage: " + message);
  require(report != nullptr, name + ": 4:2:2 JPEG refusal carried no report");
  const bool decoder_said_422 =
      std::any_of(report->bus.begin(), report->bus.end(), [&](const BusMessage& m) {
        return m.type == "error" && m.src.rfind(stage, 0) == 0 &&
               m.detail.find("JPEG chroma does not match the requested decoder output") !=
                   std::string::npos;
      });
  std::string bus = "\nbus messages: " + std::to_string(report->bus.size());
  for (const auto& m : report->bus)
    bus += "\n  " + m.type + " " + m.src + ": " + m.detail.substr(0, 300);
  require(decoder_said_422, name + ": no decoder bus ERROR refused the 4:2:2 sampling" + bus);
}

// A 4:2:2 stream with NV12 requested must fail with an error, never produce frames or stall
// silently.
void run_refused_case(const std::string& name, const std::vector<Sample>& frames,
                      SimaDecodeOptions decode, int width, int height, int fps,
                      const char* custom_decoder = nullptr) {
  Graph graph(name);
  InputOptions input;
  input.payload_type = PayloadType::Encoded;
  input.caps_override = frames.front().caps_string;
  input.memory_policy = sima_test::legacy_input_policy::SystemMemory;
  input.block = true;
  input.pool_max_buffers = 4;
  graph.add(nodes::Input(input));
  decode.dec_width = width;
  decode.dec_height = height;
  decode.dec_fps = fps;
  decode.decoder_name = "refused_422_decoder";
  if (custom_decoder)
    graph.custom(custom_decoder);
  else
    graph.add(nodes::SimaDecode(decode));
  graph.add(nodes::Output(OutputOptions::EveryFrame(2)));
  RunOptions options;
  options.output_memory = OutputMemory::Owned;
  options.overflow_policy = OverflowPolicy::Block;
  options.queue_depth = 4;
  options.startup_preflight = true;
  std::string failure;
  try {
    auto run = graph.build(Sample{frames.front()}, options);
    for (const auto& frame : frames) {
      if (!run.push(Sample{frame}))
        break;
    }
    run.close_input();
    Sample out;
    PullError error;
    const PullStatus status = run.pull(10000, out, &error);
    run.stop();
    require(status != PullStatus::Ok, name + ": 4:2:2 JPEG produced a decoded frame");
    require(status == PullStatus::Error, name + ": 4:2:2 JPEG refusal did not surface as an error");
    failure = error.message;
    require_422_refusal(name, error.code, error.message, error.report ? &*error.report : nullptr);
  } catch (const NeatError& e) {
    failure = e.what();
    require_422_refusal(name, e.report().error_code, failure, &e.report());
  }
  std::cout << "[OK] " << name << " refused: " << failure.substr(0, failure.find('\n')) << "\n";
}
} // namespace

int main() {
  try {
    gst_init_once();
    const auto root = sima_test::test_codec_perf_h264_fixture_path().parent_path();
    std::vector<Sample> jpeg;
    std::vector<std::uint8_t> reference;
    for (int i = 0; i < 4; ++i) {
      const auto stem = "jpeg422_" + std::to_string(i);
      // The sampling a JPEG parser reports.
      jpeg.push_back(make_encoded_sample(read_bytes(root / (stem + ".jpg")),
                                         "image/jpeg,width=160,height=96,framerate=10/1,"
                                         "sampling=YCbCr-4:2:2",
                                         i * 100000000LL, i * 100000000LL, 100000000LL));
      const auto bytes = read_bytes(root / (stem + ".i420"));
      reference.insert(reference.end(), bytes.begin(), bytes.end());
    }
    SimaDecodeOptions jpeg_options;
    jpeg_options.type = SimaDecodeType::MJPEG;
    jpeg_options.out_format = FormatTag::NV12;
    require(reference.size() == jpeg.size() * 160U * 96U * 3U / 2U, "short JPEG reference");
    run_refused_case("mjpeg-negotiated-nv12", jpeg, jpeg_options, 160, 96, 10,
                     "neatdecoder name=refused_422_decoder");
    run_refused_case("mjpeg-422-nv12", jpeg, jpeg_options, 160, 96, 10);
    jpeg_options.out_format = FormatTag::I420;
    run_case("mjpeg-negotiated-i420", jpeg, reference, jpeg_options, OutputMemory::Owned, 160, 96,
             10, "neatdecoder dec-fmt=YUV420P zero-copy-output=false");
    run_case("mjpeg-422-i420", std::move(jpeg), reference, jpeg_options, OutputMemory::Owned, 160,
             96, 10);
    for (auto codec : {SimaDecodeType::H264, SimaDecodeType::H265}) {
      const std::string name = codec == SimaDecodeType::H264 ? "h264" : "h265";
      const auto no_b = codec == SimaDecodeType::H264
                            ? sima_test::test_codec_perf_h264_fixture_path()
                            : sima_test::test_codec_perf_h265_fixture_path();
      const auto both = load_access_units(no_b, codec, false);
      const auto pts_only = presentation_only(both);
      run_parser_case(name + "-parser-pts-only", pts_only, codec, true);
      run_parser_case(name + "-parser-explicit-dts", both, codec, true);
      run_parser_case(name + "-parser-timestamp-opt-out", pts_only, codec, false);

      SimaDecodeOptions options;
      options.type = codec;
      options.decoder_tuning = "default";
      const auto reordered = load_access_units(root / (name + "_ipb.mp4"), codec, true);
      const auto reordered_pixels = read_bytes(root / (name + "_ipb.nv12"));
      // The HEVC decode minimum is 128x128, so the H.265 fixture is 160x128.
      const int ipb_height = codec == SimaDecodeType::H264 ? 96 : 128;
      run_case(name + "-ipb-auto", reordered, reordered_pixels, options,
               codec == SimaDecodeType::H264 ? OutputMemory::ZeroCopy : OutputMemory::Owned, 160,
               ipb_height, 10);
      run_case(name + "-ipb-parser", reordered, reordered_pixels, options, OutputMemory::Owned, 160,
               ipb_height, 10, nullptr, true);
      if (codec == SimaDecodeType::H264) {
        for (const auto* decoder : {"neatdecoder", "neatdecoder dec-type=\"H264\""}) {
          run_case(decoder, load_access_units(root / "h264_ipb.mp4", codec, true),
                   read_bytes(root / "h264_ipb.nv12"), options, OutputMemory::Owned, 160, 96, 10,
                   decoder);
        }
      }
      options.decoder_tuning = "throughput-low-latency";
      options.input_buffers = 2;
      options.num_buffers = 4;
      const auto no_b_pixels = read_bytes(root / (name + "_no_b.nv12"));
      run_case(name + "-no-b-pts-only-parser", pts_only, no_b_pixels, options, OutputMemory::Owned,
               1280, 720, 30, nullptr, true);
      run_case(name + "-no-b-overrides", both, no_b_pixels, options,
               codec == SimaDecodeType::H264 ? OutputMemory::Owned : OutputMemory::ZeroCopy, 1280,
               720, 30);
    }
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "[FAIL] " << error.what() << "\n";
    return 1;
  }
}
