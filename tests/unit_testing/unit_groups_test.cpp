#include "nodes/groups/ImageInputGroup.h"
#include "nodes/groups/VideoInputGroup.h"
#include "nodes/groups/RtspDecodedInput.h"

#include "nodes/common/Caps.h"
#include "nodes/common/EncodedCapsFixup.h"
#include "nodes/common/FileInput.h"
#include "nodes/common/ImageDecode.h"
#include "nodes/common/ImageFreeze.h"
#include "nodes/common/VideoTrackSelect.h"
#include "nodes/common/Queue.h"
#include "nodes/common/VideoConvert.h"
#include "nodes/common/VideoRate.h"
#include "nodes/common/VideoScale.h"
#include "nodes/io/RTSPInput.h"
#include "nodes/rtp/H264Depacketize.h"
#include "nodes/sima/H264DecodeSima.h"
#include "nodes/common/internal/IsoBmffVideoTracks.h"
#include "nodes/sima/H264Parse.h"
#include "nodes/sima/SimaDecode.h"
#include "pipeline/ErrorCodes.h"
#include "pipeline/Graph.h"
#include "pipeline/NeatError.h"

#include "test_utils.h"

#include <chrono>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace {

using simaai::neat::Graph;

static_assert(
    std::is_same_v<decltype(simaai::neat::nodes::groups::ImageInputGroup(
                       std::declval<const simaai::neat::nodes::groups::ImageInputGroupOptions&>())),
                   Graph>);
static_assert(
    std::is_same_v<decltype(simaai::neat::nodes::groups::VideoInputGroup(
                       std::declval<const simaai::neat::nodes::groups::VideoInputGroupOptions&>())),
                   Graph>);
static_assert(std::is_same_v<
              decltype(simaai::neat::nodes::groups::RtspDecodedInput(
                  std::declval<const simaai::neat::nodes::groups::RtspDecodedInputOptions&>())),
              Graph>);

Graph graph_from_nodes(std::vector<std::shared_ptr<simaai::neat::Node>> nodes) {
  Graph graph;
  for (auto& node : nodes) {
    graph.add(std::move(node));
  }
  return graph;
}

void compare_graph_fragments(const Graph& actual, const Graph& expected) {
  const std::string actual_text = actual.describe();
  const std::string expected_text = expected.describe();
  require(actual_text == expected_text,
          "Graph fragment mismatch\nactual:\n" + actual_text + "\nexpected:\n" + expected_text);
}

// Minimal ISO BMFF writer: enough of ftyp / mdat / moov / trak / mdia / hdlr for the video track
// count VideoInputGroup reads, with mdat ahead of moov as recorders write it.
std::string be32(std::uint32_t v) {
  return {static_cast<char>(v >> 24), static_cast<char>(v >> 16), static_cast<char>(v >> 8),
          static_cast<char>(v)};
}

std::string iso_box(const std::string& type, const std::string& payload) {
  return be32(static_cast<std::uint32_t>(8 + payload.size())) + type + payload;
}

std::string iso_track(const std::string& handler_type) {
  const std::string hdlr = iso_box("hdlr", std::string(4, '\0') /* version, flags */ +
                                               std::string(4, '\0') /* pre_defined */ +
                                               handler_type + std::string(13, '\0'));
  return iso_box("trak", iso_box("tkhd", std::string(84, '\0')) +
                             iso_box("mdia", iso_box("mdhd", std::string(24, '\0')) + hdlr +
                                                 iso_box("minf", "")));
}

std::string iso_file(const std::vector<std::string>& handler_types) {
  std::string moov = iso_box("mvhd", std::string(100, '\0'));
  for (const auto& handler_type : handler_types) {
    moov += iso_track(handler_type);
  }
  return iso_box("ftyp", "isom" + std::string(4, '\0') + "isom") +
         iso_box("mdat", std::string(32, '\x7f')) + iso_box("moov", moov);
}

std::filesystem::path write_file(const std::filesystem::path& path, const std::string& bytes) {
  std::ofstream out(path, std::ios::binary);
  out.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
  require(static_cast<bool>(out), "cannot write " + path.string());
  return path;
}

simaai::neat::nodes::groups::VideoInputGroupOptions video_options(const std::filesystem::path& path,
                                                                  int demux_video_pad_index) {
  simaai::neat::nodes::groups::VideoInputGroupOptions vo;
  vo.path = path.string();
  vo.demux_video_pad_index = demux_video_pad_index;
  return vo;
}

} // namespace

int main(int argc, char** argv) {
  try {
    std::error_code ec;
    const auto cwd = std::filesystem::current_path(ec);
    const std::string argv0 = (argc > 0 && argv && argv[0]) ? argv[0] : "<unknown>";
    std::error_code abs_ec;
    const auto abs_path = std::filesystem::absolute(argv0, abs_ec);
    std::cout << "[INFO] unit_groups_test argv0=" << argv0 << "\n";
    std::cout << "[INFO] unit_groups_test exe_abs="
              << (abs_ec ? std::string("<error>") : abs_path.string()) << "\n";
    std::cout << "[INFO] unit_groups_test cwd=" << (ec ? std::string("<error>") : cwd.string())
              << "\n";
    // ----------------------------
    // Image group (auto decode)
    // ----------------------------
    simaai::neat::nodes::groups::ImageInputGroupOptions io;
    io.path = "test.jpg";
    io.imagefreeze_num_buffers = 5;
    io.fps = 30;
    io.use_videorate = true;
    io.use_videoscale = true;
    io.output_caps.width = 64;
    io.output_caps.height = 64;

    auto group_img = simaai::neat::nodes::groups::ImageInputGroup(io);

    std::vector<std::shared_ptr<simaai::neat::Node>> manual_img;
    manual_img.push_back(simaai::neat::nodes::FileInput(io.path));
    manual_img.push_back(simaai::neat::nodes::ImageDecode());
    // Convert and scale the decoded still once, before it is repeated.
    if (io.use_videoconvert)
      manual_img.push_back(simaai::neat::nodes::VideoConvert());
    if (io.use_videoscale)
      manual_img.push_back(simaai::neat::nodes::VideoScale());
    manual_img.push_back(simaai::neat::nodes::ImageFreeze(io.imagefreeze_num_buffers));
    if (io.use_videorate)
      manual_img.push_back(simaai::neat::nodes::VideoRate());
    int img_fps = io.output_caps.fps > 0 ? io.output_caps.fps : io.fps;
    manual_img.push_back(simaai::neat::nodes::CapsRaw(io.output_caps.format, io.output_caps.width,
                                                      io.output_caps.height, img_fps,
                                                      io.output_caps.memory));

    compare_graph_fragments(group_img, graph_from_nodes(std::move(manual_img)));

    // ----------------------------
    // Video group
    // ----------------------------
    simaai::neat::nodes::groups::VideoInputGroupOptions vo;
    vo.path = "video.mp4";
    vo.demux_video_pad_index = 0;
    vo.insert_queue = true;
    vo.parse_config_interval = 1;
    vo.parse_enforce_au = true;
    vo.output_caps.enable = false;

    auto group_vid = simaai::neat::nodes::groups::VideoInputGroup(vo);

    std::vector<std::shared_ptr<simaai::neat::Node>> manual_vid;
    manual_vid.push_back(simaai::neat::nodes::FileInput(vo.path));
    manual_vid.push_back(simaai::neat::nodes::VideoTrackSelect(vo.demux_video_pad_index));
    manual_vid.push_back(simaai::neat::nodes::Queue());
    manual_vid.push_back(simaai::neat::nodes::H264ParseAu(vo.parse_config_interval));
    manual_vid.push_back(simaai::neat::nodes::Queue());
    simaai::neat::SimaDecodeOptions vid_dec;
    vid_dec.type = simaai::neat::SimaDecodeType::H264;
    vid_dec.sima_allocator_type = vo.sima_allocator_type;
    vid_dec.out_format = vo.out_format;
    vid_dec.raw_output = true;
    manual_vid.push_back(simaai::neat::nodes::SimaDecode(vid_dec));

    compare_graph_fragments(group_vid, graph_from_nodes(manual_vid));
    require(vo.output_caps.memory == simaai::neat::CapsMemory::Any,
            "native video tail caps must preserve producer memory by default");

    auto converted_vo = vo;
    converted_vo.use_videoconvert = true;
    converted_vo.use_videoscale = true;
    auto converted_nodes = manual_vid;
    converted_nodes.push_back(simaai::neat::nodes::VideoConvert());
    converted_nodes.push_back(simaai::neat::nodes::VideoScale());
    compare_graph_fragments(simaai::neat::nodes::groups::VideoInputGroup(converted_vo),
                            graph_from_nodes(std::move(converted_nodes)));

    auto rgb_vo = vo;
    rgb_vo.out_format = simaai::neat::FormatTag::RGB;
    auto rgb_nodes = manual_vid;
    vid_dec.out_format = rgb_vo.out_format;
    vid_dec.raw_output = false;
    rgb_nodes.back() = simaai::neat::nodes::SimaDecode(vid_dec);
    compare_graph_fragments(simaai::neat::nodes::groups::VideoInputGroup(rgb_vo),
                            graph_from_nodes(std::move(rgb_nodes)));

    auto system_memory_vo = vo;
    system_memory_vo.output_caps.enable = true;
    system_memory_vo.output_caps.memory = simaai::neat::CapsMemory::SystemMemory;
    auto system_memory_nodes = manual_vid;
    simaai::neat::SimaDecodeOptions system_memory_dec;
    system_memory_dec.type = simaai::neat::SimaDecodeType::H264;
    system_memory_dec.sima_allocator_type = system_memory_vo.sima_allocator_type;
    system_memory_dec.out_format = system_memory_vo.out_format;
    system_memory_dec.raw_output = false;
    system_memory_nodes.back() = simaai::neat::nodes::SimaDecode(system_memory_dec);
    const auto& system_caps = system_memory_vo.output_caps;
    system_memory_nodes.push_back(
        simaai::neat::nodes::CapsRaw(system_caps.format, system_caps.width, system_caps.height,
                                     system_caps.fps, system_caps.memory));
    compare_graph_fragments(simaai::neat::nodes::groups::VideoInputGroup(system_memory_vo),
                            graph_from_nodes(std::move(system_memory_nodes)));

    // source_fps repairs the parsed caps in front of the decoder, with and without queues.
    vid_dec.out_format = vo.out_format;
    vid_dec.raw_output = true;
    for (const bool queue : {true, false}) {
      for (const bool au : {true, false}) {
        auto fps_vo = vo;
        fps_vo.source_fps = 30;
        fps_vo.insert_queue = queue;
        fps_vo.parse_enforce_au = au;
        std::vector<std::shared_ptr<simaai::neat::Node>> fps_nodes;
        fps_nodes.push_back(simaai::neat::nodes::FileInput(vo.path));
        fps_nodes.push_back(simaai::neat::nodes::VideoTrackSelect(vo.demux_video_pad_index));
        if (queue)
          fps_nodes.push_back(simaai::neat::nodes::Queue());
        fps_nodes.push_back(au ? simaai::neat::nodes::H264ParseAu(vo.parse_config_interval)
                               : simaai::neat::nodes::H264Parse(vo.parse_config_interval));
        fps_nodes.push_back(simaai::neat::nodes::EncodedCapsFixup({"video/x-h264", 30}));
        if (queue)
          fps_nodes.push_back(simaai::neat::nodes::Queue());
        fps_nodes.push_back(simaai::neat::nodes::SimaDecode(vid_dec));
        compare_graph_fragments(simaai::neat::nodes::groups::VideoInputGroup(fps_vo),
                                graph_from_nodes(std::move(fps_nodes)));
      }
    }
    for (const int bad : {0, -2}) {
      auto bad_vo = vo;
      bad_vo.source_fps = bad;
      require_neat_error([&] { (void)simaai::neat::nodes::groups::VideoInputGroup(bad_vo); },
                         "misconfig.option_out_of_range",
                         "VideoInputGroup: source_fps=" + std::to_string(bad));
    }

    // ----------------------------
    // RTSP group
    // ----------------------------
    simaai::neat::nodes::groups::RtspDecodedInputOptions ro;
    ro.url = "rtsp://example";
    ro.latency_ms = 123;
    ro.tcp = true;
    ro.payload_type = 97;
    ro.h264_fps = 30;
    ro.h264_width = 640;
    ro.h264_height = 480;
    ro.insert_queue = true;

    auto group_rtsp = simaai::neat::nodes::groups::RtspDecodedInput(ro);

    std::vector<std::shared_ptr<simaai::neat::Node>> manual_rtsp;
    manual_rtsp.push_back(simaai::neat::nodes::RTSPInput(ro.url, ro.latency_ms, ro.tcp));
    manual_rtsp.push_back(simaai::neat::nodes::Queue());
    manual_rtsp.push_back(
        simaai::neat::nodes::H264Depacketize(ro.payload_type, ro.h264_parse_config_interval,
                                             ro.h264_fps, ro.h264_width, ro.h264_height));
    manual_rtsp.push_back(simaai::neat::nodes::Queue());
    simaai::neat::SimaDecodeOptions rtsp_dec;
    rtsp_dec.type = simaai::neat::SimaDecodeType::H264;
    rtsp_dec.sima_allocator_type = ro.sima_allocator_type;
    rtsp_dec.out_format = ro.out_format;
    rtsp_dec.decoder_name = ro.decoder_name;
    rtsp_dec.raw_output = ro.decoder_raw_output;
    rtsp_dec.next_element = ro.decoder_next_element;
    rtsp_dec.dec_width = ro.h264_width;
    rtsp_dec.dec_height = ro.h264_height;
    rtsp_dec.dec_fps = ro.h264_fps;
    manual_rtsp.push_back(simaai::neat::nodes::SimaDecode(rtsp_dec));

    compare_graph_fragments(group_rtsp, graph_from_nodes(std::move(manual_rtsp)));

    // ----------------------------
    // Video group: demux_video_pad_index the file cannot satisfy (#1561)
    // ----------------------------
    {
      namespace fs = std::filesystem;
      using simaai::neat::error_codes::kOptionOutOfRange;
      using simaai::neat::nodes::groups::VideoInputGroup;

      const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
      const fs::path dir =
          fs::temp_directory_path() / ("unit_groups_test_" + std::to_string(stamp));
      fs::create_directories(dir);
      struct Cleanup {
        fs::path dir;
        ~Cleanup() {
          std::error_code ec;
          fs::remove_all(dir, ec);
        }
      } cleanup{dir};

      const fs::path one_video = write_file(dir / "one_video.mp4", iso_file({"vide"}));
      const fs::path two_videos =
          write_file(dir / "two_videos.mp4", iso_file({"vide", "soun", "vide"}));
      const fs::path audio_only = write_file(dir / "audio_only.mp4", iso_file({"soun"}));
      const fs::path not_a_container =
          write_file(dir / "frames.h264", std::string("\0\0\0\x01\x67 not an mp4", 16));
      const fs::path missing = dir / "missing.mp4";

      // Negative: refused on the option alone, whatever the path.
      for (const fs::path& path : {one_video, missing}) {
        require_neat_error([&] { (void)VideoInputGroup(video_options(path, -1)); },
                           kOptionOutOfRange, "demux_video_pad_index=-1");
      }

      // Past the file's video tracks: refused with the count the file has.
      require_neat_error([&] { (void)VideoInputGroup(video_options(one_video, 1)); },
                         kOptionOutOfRange, "1 video track (index 0)");
      require_neat_error([&] { (void)VideoInputGroup(video_options(one_video, 1048576)); },
                         kOptionOutOfRange, "demux_video_pad_index=1048576");
      require_neat_error([&] { (void)VideoInputGroup(video_options(two_videos, 2)); },
                         kOptionOutOfRange, "2 video tracks (indices 0..1)");
      require_neat_error([&] { (void)VideoInputGroup(video_options(audio_only, 0)); },
                         kOptionOutOfRange, "no video track");

      // Tracks the file has: the group builds and asks the demuxer for that pad.
      require_contains(VideoInputGroup(video_options(one_video, 0)).describe_backend(), ".video_0",
                       "pad 0 of a one-track file must be accepted");
      require_contains(VideoInputGroup(video_options(two_videos, 1)).describe_backend(), ".video_1",
                       "pad 1 of a two-track file must be accepted");

      // A track with another handler may still be exposed as video by qtdemux, so the count
      // is unknown and pad 1 is the demuxer's to accept.
      const fs::path auxiliary =
          write_file(dir / "auxiliary_video.mp4", iso_file({"vide", "auxv"}));
      require_contains(VideoInputGroup(video_options(auxiliary, 1)).describe_backend(), ".video_1",
                       "a non-vide visual track must not make the count refuse a pad");

      // A QuickTime compressed movie header hides the traks from this scan, and qtdemux still
      // expands and plays it, so the count stays unknown and the index is left to the demuxer.
      const fs::path compressed = write_file(
          dir / "compressed_header.mov",
          iso_box("ftyp", "qt  " + std::string(4, '\0') + "qt  ") +
              iso_box("moov", iso_box("mvhd", std::string(100, '\0')) +
                                  iso_box("cmov", iso_box("dcom", "zlib") +
                                                      iso_box("cmvd", std::string(16, '\x78')))));
      require_contains(VideoInputGroup(video_options(compressed, 3)).describe_backend(), ".video_3",
                       "a compressed MOV header must not be judged by the container check");

      // A walk that stops early may have missed tracks, so its partial count must not refuse a
      // pad: an invalid length on the second track, then a short read at that track's header.
      const std::string two_tracks = iso_file({"vide", "vide"});
      const std::size_t second_trak = two_tracks.find("trak", two_tracks.find("trak") + 4);
      for (const std::uint32_t length : {1U, 4U, 7U, 0xFFFFFFFFU}) {
        std::string damaged = two_tracks;
        damaged.replace(second_trak - 4, 4, be32(length));
        const fs::path bad_length = write_file(dir / "bad_length.mp4", damaged);
        require_contains(VideoInputGroup(video_options(bad_length, 1)).describe_backend(),
                         ".video_1", "an invalid track length must leave the count unknown");
      }
      std::istringstream short_read(two_tracks.substr(0, second_trak));
      require(!simaai::neat::nodes::internal::count_iso_bmff_video_tracks(short_read,
                                                                          two_tracks.size()),
              "a short read at a track header must leave the count unknown");

      // A 64-bit `mdat` length, which recordings above 4 GB use, is skipped like a 32-bit one.
      std::string large_mdat = two_tracks;
      large_mdat.replace(large_mdat.find("mdat") - 4, 8,
                         be32(1) + "mdat" + std::string(4, '\0') + be32(16 + 32));
      const fs::path large_mdat_file = write_file(dir / "large_mdat.mp4", large_mdat);
      require_neat_error([&] { (void)VideoInputGroup(video_options(large_mdat_file, 2)); },
                         kOptionOutOfRange, "2 video tracks (indices 0..1)");

      // Not a container this check reads, or no file yet: left to the pipeline as before
      // (the demuxer, or io.file_not_found at build()).
      require_contains(VideoInputGroup(video_options(not_a_container, 3)).describe_backend(),
                       ".video_3", "a non-MP4 file must not be judged by the container check");
      require_contains(VideoInputGroup(video_options(missing, 3)).describe_backend(), ".video_3",
                       "a missing file must stay with the pipeline's io.file_not_found");
    }

    std::cout << "[OK] unit_groups_test passed\n";
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "[FAIL] " << e.what() << "\n";
    return 1;
  }
}
