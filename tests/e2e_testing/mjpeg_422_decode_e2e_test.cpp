// 4:2:2 MJPEG on hardware: one solid-colour frame as 4:2:2 and 4:2:0 MJPEG decodes zero-copy in
// its own sampling (NV16, NV12) with matching pixels; 4:2:2 with NV12 requested fails.
#include <neat.h>
#include <gst/gst.h>
#include <gst/video/video.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>

namespace {
using namespace simaai::neat;
constexpr int kWidth = 640;
constexpr int kHeight = 480;
constexpr int kFrames = 3;

void require(bool ok, const std::string& message) {
  if (!ok) {
    throw std::runtime_error(message);
  }
}

std::string bus_summary(const std::vector<BusMessage>& bus) {
  std::string out = "\nbus messages: " + std::to_string(bus.size());
  for (const auto& m : bus)
    out += "\n  " + m.type + " " + m.src + ": " + m.detail.substr(0, 300);
  return out;
}

struct Means {
  double y = 0, u = 0, v = 0;
  int frames = 0;
};

Means decode(const std::string& raw_format, FormatTag source_format) {
  Graph graph;
  // ARGB 0xff3070c0: a blue-ish colour, so both chroma planes are far from neutral.
  graph.custom("videotestsrc num-buffers=" + std::to_string(kFrames) +
                   " pattern=solid-color foreground-color=0xff3070c0 ! video/x-raw,format=" +
                   raw_format + ",width=" + std::to_string(kWidth) +
                   ",height=" + std::to_string(kHeight) + ",framerate=30/1 ! jpegenc quality=95",
               InputRole::Source);
  graph.add(nodes::JpegParse());
  SimaDecodeOptions decode;
  decode.type = SimaDecodeType::MJPEG;
  decode.raw_output = true;
  decode.dec_width = kWidth;
  decode.dec_height = kHeight;
  decode.dec_fps = 30;
  decode.out_format = source_format;
  decode.decoder_name = "mjpeg_decoder";
  graph.add(nodes::SimaDecode(decode));
  graph.add(nodes::Output(OutputOptions::EveryFrame(kFrames)));

  Means means;
  graph.set_tensor_callback([&](const Tensor& tensor) {
    require(tensor.storage && tensor.storage->kind == StorageKind::GstSample &&
                tensor.storage->holder,
            raw_format + ": output lost its zero-copy GstSample");
    auto* buffer = gst_sample_get_buffer(static_cast<GstSample*>(tensor.storage->holder.get()));
    const auto* meta = gst_buffer_get_video_meta(buffer);
    const bool nv16 = source_format == FormatTag::NV16;
    require(meta && meta->format == (nv16 ? GST_VIDEO_FORMAT_NV16 : GST_VIDEO_FORMAT_NV12) &&
                meta->width == unsigned(kWidth) && meta->height == unsigned(kHeight),
            raw_format + ": decoded output must be " + (nv16 ? "NV16" : "NV12") + " 640x480");
    const auto map = tensor.storage->map(MapMode::Read);
    require(map.data != nullptr, raw_format + ": decoded output map failed");
    const auto* bytes = static_cast<const std::uint8_t*>(map.data);
    double y = 0, u = 0, v = 0;
    for (int row = 0; row < kHeight; ++row) {
      for (int col = 0; col < kWidth; ++col) {
        y += bytes[meta->offset[0] + std::size_t(row) * meta->stride[0] + col];
      }
    }
    const int chroma_rows = nv16 ? kHeight : kHeight / 2;
    for (int row = 0; row < chroma_rows; ++row) {
      for (int col = 0; col < kWidth; col += 2) {
        const auto* uv = bytes + meta->offset[1] + std::size_t(row) * meta->stride[1] + col;
        u += uv[0];
        v += uv[1];
      }
    }
    const double chroma = double(kWidth / 2) * chroma_rows;
    means.y += y / (double(kWidth) * kHeight);
    means.u += u / chroma;
    means.v += v / chroma;
    ++means.frames;
    return true;
  });
  graph.run();
  require(means.frames == kFrames, raw_format + ": expected " + std::to_string(kFrames) +
                                       " decoded frames, got " + std::to_string(means.frames));
  means.y /= kFrames;
  means.u /= kFrames;
  means.v /= kFrames;
  return means;
}

} // namespace

void require_422_stream_fails() {
  try {
    (void)decode("Y42B", FormatTag::NV12);
  } catch (const NeatError& error) {
    // Only neatdecoder's 4:2:2 refusal (scheduler gstneatdecoder.cpp, JPEG chroma refusal) passes.
    const std::string what = error.what();
    require(error.report().error_code == "misconfig.media_format",
            "4:2:2 stream failure has the wrong error code: " + what);
    require(what.find("Stage: mjpeg_decoder") != std::string::npos,
            "4:2:2 stream failure did not name the decoder stage: " + what);
    const auto& bus = error.report().bus;
    require(std::any_of(bus.begin(), bus.end(),
                        [](const BusMessage& m) {
                          return m.type == "error" && m.src.rfind("mjpeg_decoder", 0) == 0 &&
                                 m.detail.find("JPEG chroma does not match the requested "
                                               "decoder output") != std::string::npos;
                        }),
            "4:2:2 stream failure has no decoder bus ERROR refusing the sampling: " + what +
                bus_summary(bus));
    std::cout << "[OK] 4:2:2 stream refused: "
              << std::string(error.what()).substr(0, std::string(error.what()).find('\n')) << "\n";
    return;
  }
  throw std::runtime_error("4:2:2 MJPEG stream decoded although NV12 output was requested");
}

int main() {
  try {
    require_422_stream_fails();
    const Means yuv422 = decode("Y42B", FormatTag::NV16);
    const Means yuv420 = decode("I420", FormatTag::NV12);
    std::cout << "4:2:2 Y/U/V=" << yuv422.y << "/" << yuv422.u << "/" << yuv422.v
              << "  4:2:0 Y/U/V=" << yuv420.y << "/" << yuv420.u << "/" << yuv420.v << "\n";
    require(std::abs(yuv420.u - 128) > 10 && std::abs(yuv420.v - 128) > 10,
            "test colour must have non-neutral chroma");
    // A solid colour has constant chroma, so both samplings carry the same values; allow
    // JPEG rounding only.
    require(std::abs(yuv422.y - yuv420.y) <= 2 && std::abs(yuv422.u - yuv420.u) <= 2 &&
                std::abs(yuv422.v - yuv420.v) <= 2,
            "4:2:2 NV16 output differs from the 4:2:0 reference");
    std::cout << "[OK] mjpeg_422_decode_e2e_test passed\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "[FAIL] " << error.what() << "\n";
    return 1;
  }
}
