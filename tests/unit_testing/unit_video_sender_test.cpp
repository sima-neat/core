#include "nodes/groups/VideoSender.h"
#include "jpeg_rtp_udp_sink_fixture.h"
#include "pipeline/ErrorCodes.h"
#include "test_main.h"
#include "test_utils.h"

#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

void require_in_order(const std::string& text, const std::vector<std::string>& needles,
                      const std::string& msg) {
  std::size_t pos = 0;
  for (const auto& needle : needles) {
    const std::size_t found = text.find(needle, pos);
    if (found == std::string::npos) {
      throw std::runtime_error(msg + " (missing or out of order: " + needle + ")");
    }
    pos = found + needle.size();
  }
}

// The only intentional use of the deprecated factory. Isolated here because a
// diagnostic pragma cannot live inside the RUN_TEST macro argument.
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
simaai::neat::nodes::groups::VideoSenderOptions deprecated_h264_encoded_options() {
  return simaai::neat::nodes::groups::VideoSenderOptions::H264RtpUdpFromEncoded();
}
#pragma GCC diagnostic pop

} // namespace

RUN_TEST(
    "unit_video_sender_test", ([] {
      using simaai::neat::nodes::groups::RtspCodec;
      using simaai::neat::nodes::groups::VideoSender;
      using simaai::neat::nodes::groups::VideoSenderOptions;

      {
        auto opt = VideoSenderOptions::H264RtpUdpFromRaw(1280, 720, 30);
        opt.host = "10.0.0.5";
        opt.channel = 3;
        opt.video_port_base = 8997;
        opt.rtp.payload_type = 97;
        opt.rtp.config_interval = 2;
        opt.encoder.bitrate_kbps = 2500;
        opt.encoder.profile = "main";
        opt.encoder.level = "4.1";

        const auto graph = VideoSender(opt);
        require_in_order(graph.describe(),
                         {"VideoSenderRawIngress[convert_to_nv12]", "H264EncodeSima", "H264Parse",
                          "H264Packetize", "UdpOutput"},
                         "standalone VideoSender should retain its safe raw-ingress fallback");

        const std::string backend = graph.describe_backend();
        require(backend.find("neatencoderinput") != std::string::npos,
                "standalone VideoSender should retain one safe format converter");
        require_contains(backend, "caps=\"video/x-raw,width=1280,height=720,framerate=30/1\"",
                         "VideoSender input raw caps mismatch");
        require_contains(backend,
                         "caps=\"video/x-raw,format=NV12,width=1280,height=720,framerate=30/1\"",
                         "VideoSender encoder raw caps mismatch");
        require_contains(backend, "enc-frame-rate=30", "VideoSender encoder fps mismatch");
        require_contains(backend, "enc-bitrate=2500", "VideoSender encoder bitrate mismatch");
        require_contains(backend, "enc-profile=main", "VideoSender encoder profile mismatch");
        require_contains(backend, "enc-level=4.1", "VideoSender encoder level mismatch");

        require_contains(backend, "pt=97", "VideoSender RTP payload type mismatch");
        require_contains(backend, "config-interval=2", "VideoSender RTP config interval mismatch");

        require_contains(backend, "host=10.0.0.5", "VideoSender UDP host mismatch");
        require_contains(backend, "port=9000", "VideoSender UDP port mismatch");
        require(opt.video_port() == 9000, "VideoSender computed video port mismatch");
      }

      {
        auto legacy = VideoSenderOptions::H264RtpUdpFromRaw(640, 360, 30);
        legacy.encoder.profile = "MAIN";
        legacy.encoder.level = "3.1";
        const auto backend = VideoSender(legacy).describe_backend();
        require_contains(backend, "enc-profile=MAIN", "legacy profile must pass through");
        require_contains(backend, "enc-level=3.1", "legacy level must pass through");

        simaai::neat::SimaEncodeOptions encode;
        encode.level = "3.1";
        require_neat_error([&] { (void)VideoSenderOptions::FromRaw(encode); },
                           simaai::neat::error_codes::kOptionOutOfRange,
                           "SimaEncode: H.264 level must be");
        encode.level = "4.0";
        auto sender = VideoSenderOptions::FromRaw(encode);
        sender.encoder.level = "3.1";
        require_neat_error([&] { (void)VideoSender(sender); },
                           simaai::neat::error_codes::kOptionOutOfRange,
                           "SimaEncode: H.264 level must be");
        // Level 4.2 exists for H.264 only: refused for H.265 on the node and on the sender.
        encode.level = "4.2";
        require_contains(simaai::neat::nodes::SimaEncode(encode)->backend_fragment(0),
                         "enc-level=4.2", "H.264 must accept level 4.2");
        encode.type = simaai::neat::SimaEncodeType::H265;
        require_neat_error([&] { (void)simaai::neat::SimaEncode(encode); },
                           simaai::neat::error_codes::kOptionOutOfRange,
                           "SimaEncode: H.265 level must be 4.0, 4.1, 5.0, 5.1 or 5.2");
        require_neat_error([&] { (void)VideoSenderOptions::FromRaw(encode); },
                           simaai::neat::error_codes::kOptionOutOfRange,
                           "SimaEncode: H.265 level must be 4.0, 4.1, 5.0, 5.1 or 5.2");
      }

      {
        auto opt = VideoSenderOptions::Passthrough(RtspCodec::H264);
        require(opt.rtp.payload_type == 96, "VideoSender H264 payload type default mismatch");
        opt.channel = 1;
        opt.video_port_base = 9000;
        opt.rtp.payload_type = 98;

        const auto graph = VideoSender(opt);
        require_in_order(graph.describe(), {"H264Parse", "H264Packetize", "UdpOutput"},
                         "VideoSender encoded path should include parse, pay, udp only");

        const std::string backend = graph.describe_backend();
        require_contains(backend, "pt=98", "VideoSender encoded RTP payload type mismatch");
        require_contains(backend, "port=9001", "VideoSender encoded UDP port mismatch");
      }

      {
        // The deprecated factory must stay a pure alias, so a caller that has
        // not migrated yet keeps byte-identical pipelines.
        const auto legacy = deprecated_h264_encoded_options();
        const auto migrated = VideoSenderOptions::Passthrough(RtspCodec::H264);
        require(legacy.rtp.payload_type == migrated.rtp.payload_type,
                "deprecated H264 encoded factory payload type drifted from Passthrough");
        // Element names embed a process-wide instance counter, so two separately
        // built graphs never stringify identically. Compare the node sequence and
        // the wire-visible properties instead, which is what "pure alias" means.
        require(VideoSender(legacy).describe() == VideoSender(migrated).describe(),
                "deprecated H264 encoded factory node sequence drifted from Passthrough");
        const std::string legacy_backend = VideoSender(legacy).describe_backend();
        require_contains(legacy_backend, "pt=96",
                         "deprecated H264 encoded factory payload type drifted from Passthrough");
        require_contains(legacy_backend, "port=9000",
                         "deprecated H264 encoded factory UDP port drifted from Passthrough");
      }

      {
        auto opt = VideoSenderOptions::Passthrough(RtspCodec::H265);
        opt.channel = 2;

        require(opt.rtp.payload_type == 98, "VideoSender H265 payload type default mismatch");
        require(!opt.is_raw_input() && opt.is_encoded_input(),
                "VideoSender H265 input kind mismatch");

        const auto graph = VideoSender(opt);
        require_in_order(graph.describe(), {"H265Parse", "H265Packetize", "UdpOutput"},
                         "VideoSender H265 path should include parse, pay, udp only");

        const std::string backend = graph.describe_backend();
        require_contains(backend, "h265parse", "VideoSender H265 parser missing");
        require_contains(backend, "rtph265pay", "VideoSender H265 packetizer missing");
        require_contains(backend, "pt=98", "VideoSender H265 RTP payload type mismatch");
        require(backend.find("sleep-time") == std::string::npos,
                "VideoSender H265 must not throttle packets with a fixed sleep");
        require_contains(backend, "port=9002", "VideoSender H265 UDP port mismatch");
        require(backend.find("neatencoder") == std::string::npos,
                "VideoSender H265 must not encode raw video");
        require(backend.find("h264parse") == std::string::npos,
                "VideoSender H265 must not use H264 parser");
      }

      {
        // MJPEG sends through neatjpegudpsink when the Scheduler has it, else through
        // rtpjpegpay ! udpsink. H.264 and H.265 do not depend on it.
        auto mjpeg = VideoSenderOptions::Passthrough(RtspCodec::MJPEG);
        mjpeg.host = "10.0.0.7";
        mjpeg.channel = 4;
        mjpeg.sync = true;
        simaai::neat::SimaEncodeOptions jpeg_encode;
        jpeg_encode.type = simaai::neat::SimaEncodeType::MJPEG;
        const auto raw_mjpeg = VideoSenderOptions::FromRaw(jpeg_encode);
        const auto h264 = VideoSenderOptions::Passthrough(RtspCodec::H264);
        const auto h265 = VideoSenderOptions::Passthrough(RtspCodec::H265);
        const std::string h264_nodes = VideoSender(h264).describe();
        const std::string h265_nodes = VideoSender(h265).describe();
        const jpeg_rtp_udp_sink_fixture::RestoreRegistry restore_registry;
        for (const bool present : {false, true, false}) {
          jpeg_rtp_udp_sink_fixture::set_factory_present(present);
          const auto graph = VideoSender(mjpeg);
          const std::string described = graph.describe();
          const std::string backend = graph.describe_backend();
          require(described == VideoSender(mjpeg).describe(),
                  "MJPEG sender composition must be deterministic");
          if (present) {
            // The sink reads the JPEG headers itself. The node list carries no parser; the
            // unspecialized fragment keeps jpegparse until the compiler sees sized input
            // caps (unit_encoded_egress_copy_test covers that for a USB camera).
            require_in_order(described, {"JpegRtpUdpSink"},
                             "MJPEG sender must send through neatjpegudpsink");
            require(described.find("JpegParse") == std::string::npos &&
                        described.find("JpegPacketize") == std::string::npos &&
                        described.find("UdpOutput") == std::string::npos,
                    "neatjpegudpsink replaces JpegParse, JpegPacketize and UdpOutput");
            require_in_order(backend,
                             {"jpegparse name=n0_jpegparse_", "neatjpegudpsink name=n0_jpegudp_",
                              " host=10.0.0.7 port=9004 pt=26 mtu=1400 timestamp-offset=0 "
                              "sync=true async=false enable-last-sample=false"},
                             "MJPEG sender must pass its destination and timing to the sink");
            require(backend.find("rtpjpegpay") == std::string::npos &&
                        backend.find("udpsink host=") == std::string::npos,
                    "MJPEG sender must not also packetize with rtpjpegpay");
            require_in_order(VideoSender(raw_mjpeg).describe(), {"SimaEncode", "JpegRtpUdpSink"},
                             "raw MJPEG sender must send through neatjpegudpsink");
            require(VideoSender(raw_mjpeg).describe().find("JpegParse") == std::string::npos,
                    "raw MJPEG sender must not add a parser node");
          } else {
            require_in_order(described, {"JpegParse", "JpegPacketize", "UdpOutput"},
                             "MJPEG sender without neatjpegudpsink must keep rtpjpegpay");
            require(described.find("JpegRtpUdpSink") == std::string::npos,
                    "MJPEG sender must not render a missing factory");
            require_contains(backend, "rtpjpegpay", "MJPEG fallback payloader missing");
            require_contains(backend, "udpsink host=10.0.0.7 port=9004 sync=true async=false",
                             "MJPEG fallback UDP sink mismatch");
            require(backend.find("neatjpegudpsink") == std::string::npos,
                    "MJPEG fallback must not reference neatjpegudpsink");
            require_in_order(VideoSender(raw_mjpeg).describe(),
                             {"SimaEncode", "JpegParse", "JpegPacketize", "UdpOutput"},
                             "raw MJPEG sender without neatjpegudpsink must keep rtpjpegpay");
          }
          require(VideoSender(h264).describe() == h264_nodes &&
                      VideoSender(h265).describe() == h265_nodes,
                  "H.264/H.265 sender compositions must not depend on neatjpegudpsink");
          for (const auto& codec : {h264, h265}) {
            require(VideoSender(codec).describe_backend().find("neatjpegudpsink") ==
                        std::string::npos,
                    "H.264/H.265 senders must not use neatjpegudpsink");
          }
        }
      }

      const simaai::neat::SimaEncode defaults;
      require(defaults.options().type == simaai::neat::SimaEncodeType::H264 &&
                  !defaults.output_spec({}).has_shape() &&
                  defaults.caps_behavior() == simaai::neat::NodeCapsBehavior::Static,
              "default encoder must accept input geometry at runtime");
      require(simaai::neat::nodes::SimaEncode()->kind() == "SimaEncode",
              "default encoder factory must be usable");

      // Standalone and sender options resolve the same codec-specific settings.
      static_assert(simaai::neat::SimaEncodeType::AVC == simaai::neat::SimaEncodeType::H264);
      static_assert(simaai::neat::SimaEncodeType::HEVC == simaai::neat::SimaEncodeType::H265);
      for (auto type : {simaai::neat::SimaEncodeType::H264, simaai::neat::SimaEncodeType::H265,
                        simaai::neat::SimaEncodeType::MJPEG}) {
        simaai::neat::SimaEncodeOptions encode;
        encode.type = type;
        encode.fps = 30;
        encode.num_buffers = 4;
        const bool jpeg = type == simaai::neat::SimaEncodeType::MJPEG;
        if (jpeg) {
          encode.quality = 73;
        } else {
          encode.rate_control = "cbr";
          encode.bitrate_kbps = 2500;
          encode.gop_length = 10;
          encode.idr_interval = 30;
        }
        simaai::neat::SimaEncode node(encode);
        simaai::neat::OutputSpec input;
        input.certainty = simaai::neat::SpecCertainty::Derived;
        for (const auto& size : {std::pair{258, 130}, std::pair{640, 360}}) {
          input.width = size.first;
          input.height = size.second;
          input.layout = "Planar";
          input.dtype = "UInt8";
          input.byte_size = size.first * size.second * 3 / 2;
          const auto output = node.output_spec(input);
          require(output.payload_type == simaai::neat::PayloadType::Encoded &&
                      output.width == input.width && output.height == input.height &&
                      output.fps_num == 30 && output.fps_den == 1 && output.byte_size == 0 &&
                      output.layout.empty() && output.dtype.empty(),
                  "reusable encoder must follow input resolution without copying raw layout");
        }
        input.certainty = simaai::neat::SpecCertainty::Hint;
        const auto output = node.output_spec(input);
        require(output.certainty == simaai::neat::SpecCertainty::Hint,
                "encoder must not make tentative input dimensions authoritative");
        require(node.options().type == type, "encoder options accessor lost codec");
        const auto fragment = node.backend_fragment(7);
        require_contains(fragment, "num-output-buffers=4", "output count override missing");
        require(fragment.find("enc-width=") == std::string::npos &&
                    fragment.find("enc-height=") == std::string::npos,
                "encoder must negotiate resolution from the input");
        const auto first_adapter = fragment.find("neatencoderinput");
        require(first_adapter != std::string::npos &&
                    fragment.find("neatencoderinput", first_adapter + 1) == std::string::npos,
                "standalone encoder must prepare input exactly once");
        if (jpeg) {
          require(output.media_type == "image/jpeg", "JPEG output media mismatch");
          require(fragment.find("enc-bitrate=") == std::string::npos,
                  "JPEG must not inherit video defaults");
          require_contains(fragment, "enc-quality=73", "JPEG quality missing");
        } else {
          require_contains(fragment, "enc-bitrate-mode=cbr", "rate control missing");
          require_contains(fragment, "enc-gop-length=10", "GOP missing");
          require_contains(fragment, "enc-idr-interval=30", "IDR must be independent of GOP");
        }
        auto sender = VideoSenderOptions::FromRaw(encode);
        encode.fps = 60;
        require(sender.width() == 0 && sender.height() == 0 && sender.fps() == 30 &&
                    sender.is_raw_input(),
                "sender must own encoding options and infer input dimensions");
        const auto sender_fragment = VideoSender(sender).describe_backend();
        const auto raw_ingress =
            sender_fragment.substr(0, sender_fragment.find("neatencoder name="));
        require(raw_ingress.find("width=") == std::string::npos &&
                    raw_ingress.find("height=") == std::string::npos,
                "automatic sender must negotiate dimensions without a Core resolution ceiling");
        const auto sender_adapter = sender_fragment.find("neatencoderinput");
        require(sender_adapter != std::string::npos &&
                    sender_fragment.find("neatencoderinput", sender_adapter + 1) ==
                        std::string::npos,
                "sender must prepare input exactly once");
        if (!jpeg) {
          sender.encoder = {.bitrate_kbps = 3000, .profile = "main", .level = "4.1"};
          const auto changed = VideoSender(sender).describe_backend();
          require_contains(changed, "enc-bitrate=3000", "legacy bitrate override lost");
          require_contains(changed, "enc-profile=main", "legacy profile override lost");
          require_contains(changed, "enc-level=4.1", "legacy level override lost");
        } else {
          sender.encoder.bitrate_kbps = 3000;
          require_neat_error([&] { (void)VideoSender(sender); },
                             simaai::neat::error_codes::kOptionOutOfRange,
                             "VideoSender: MJPEG does not accept legacy video encoder overrides");
        }
      }
      {
        simaai::neat::SimaEncodeOptions base;
        for (int buffers : {0, -2, 21}) {
          auto invalid = base;
          invalid.num_buffers = buffers;
          require_neat_error([&] { (void)simaai::neat::SimaEncode(invalid); },
                             simaai::neat::error_codes::kOptionOutOfRange,
                             "SimaEncode: num_buffers must be -1 or within 1..20");
        }
        auto too_many = base;
        too_many.num_buffers = 21;
        require_neat_error([&] { (void)VideoSenderOptions::FromRaw(too_many); },
                           simaai::neat::error_codes::kOptionOutOfRange,
                           "SimaEncode: num_buffers must be -1 or within 1..20");
        auto invalid = base;
        invalid.fps = 0;
        require_neat_error([&] { (void)simaai::neat::SimaEncode(invalid); },
                           simaai::neat::error_codes::kOptionOutOfRange,
                           "SimaEncode: fps must be positive");
        invalid = base;
        invalid.quality = 80;
        require_neat_error([&] { (void)simaai::neat::SimaEncode(invalid); },
                           simaai::neat::error_codes::kOptionOutOfRange,
                           "SimaEncode: quality applies only to MJPEG");
        invalid = base;
        invalid.type = simaai::neat::SimaEncodeType::MJPEG;
        invalid.gop_length = 0;
        require_neat_error([&] { (void)VideoSenderOptions::FromRaw(invalid); },
                           simaai::neat::error_codes::kOptionOutOfRange,
                           "SimaEncode: MJPEG does not accept bitrate");
        invalid = base;
        invalid.type = simaai::neat::SimaEncodeType::H265;
        invalid.profile = "baseline";
        require_neat_error([&] { (void)simaai::neat::SimaEncode(invalid); },
                           simaai::neat::error_codes::kOptionOutOfRange,
                           "SimaEncode: profile is unsupported for the selected codec");
        invalid = base;
        invalid.bitrate_kbps = 0;
        require_neat_error([&] { (void)simaai::neat::SimaEncode(invalid); },
                           simaai::neat::error_codes::kOptionOutOfRange,
                           "SimaEncode: bitrate_kbps must be positive");
        invalid = base;
        invalid.rate_control = "abr";
        require_neat_error([&] { (void)simaai::neat::SimaEncode(invalid); },
                           simaai::neat::error_codes::kOptionOutOfRange,
                           "SimaEncode: rate_control must be vbr or cbr");
        for (int gop : {-1, 1001}) {
          invalid = base;
          invalid.gop_length = gop;
          require_neat_error([&] { (void)simaai::neat::SimaEncode(invalid); },
                             simaai::neat::error_codes::kOptionOutOfRange,
                             "SimaEncode: gop_length must be within 0..1000");
        }
        invalid = base;
        invalid.idr_interval = -1;
        require_neat_error([&] { (void)simaai::neat::SimaEncode(invalid); },
                           simaai::neat::error_codes::kOptionOutOfRange,
                           "SimaEncode: idr_interval must be nonnegative");
        for (int quality : {0, 101}) {
          invalid = base;
          invalid.type = simaai::neat::SimaEncodeType::MJPEG;
          invalid.quality = quality;
          require_neat_error([&] { (void)simaai::neat::SimaEncode(invalid); },
                             simaai::neat::error_codes::kOptionOutOfRange,
                             "SimaEncode: quality must be within 1..100");
        }
        // Strict ingress is H.264 only: refused on the node and on the sender.
        invalid = base;
        invalid.type = simaai::neat::SimaEncodeType::H265;
        invalid.input_policy = simaai::neat::EncoderInputPolicy::RequireDirect;
        require_neat_error([&] { (void)simaai::neat::SimaEncode(invalid); },
                           simaai::neat::error_codes::kPipelineShape,
                           "Strict encoder color signaling currently supports H.264 only");
        require_neat_error([&] { (void)VideoSender(VideoSenderOptions::FromRaw(invalid)); },
                           simaai::neat::error_codes::kPipelineShape,
                           "Strict VideoSender currently supports H.264 only");
        using simaai::neat::SimaEncode;
        using simaai::neat::SimaEncodeType;
        const auto rejects_rate = [&](int n, int d, const std::string& text = {}) {
          invalid.fps = n;
          invalid.fps_den = d;
          require_neat_error([&] { (void)SimaEncode(invalid); },
                             simaai::neat::error_codes::kOptionOutOfRange, text);
          require_neat_error([&] { (void)VideoSenderOptions::FromRaw(invalid); },
                             simaai::neat::error_codes::kOptionOutOfRange, text);
        };
        invalid = base;
        rejects_rate(30, 0);
        rejects_rate(30, -1);
        for (const auto type : {SimaEncodeType::H264, SimaEncodeType::H265}) {
          invalid = base;
          invalid.type = type;
          rejects_rate(1, 100);
          rejects_rate(1000, 65536);
          rejects_rate(1001, 1);
          rejects_rate(2001, 2);
          invalid.fps = 1000;
          invalid.fps_den = 1;
          (void)SimaEncode(invalid);
          invalid.fps_den = 65535;
          (void)VideoSenderOptions::FromRaw(invalid);
          invalid.rate_control = "cbr";
          rejects_rate(1, 4, "at least 1/3 fps for CBR");
          invalid.fps_den = 3;
          (void)SimaEncode(invalid);
        }
        invalid = base;
        invalid.type = SimaEncodeType::MJPEG;
        rejects_rate(65536, 1, "at most 65535 fps for MJPEG");
        invalid.fps = 65535;
        (void)SimaEncode(invalid);
        invalid.fps = 1;
        invalid.fps_den = 100;
        (void)SimaEncode(invalid);
      }
      {
        // fps / fps_den pins the ingress caps and output rate; the encoder gets the ceiling.
        simaai::neat::SimaEncodeOptions integer;
        const auto integer_fragment = simaai::neat::SimaEncode(integer).backend_fragment(3);
        require_contains(integer_fragment, "caps=\"video/x-raw,framerate=30/1\"",
                         "default encoder raw caps changed");
        require_contains(integer_fragment, "caps=\"video/x-raw,format=NV12,framerate=30/1\"",
                         "default encoder NV12 caps changed");
        require_contains(integer_fragment, "enc-frame-rate=30 ", "default encoder rate changed");
        require_contains(VideoSender(VideoSenderOptions::FromRaw(integer)).describe_backend(),
                         "caps=\"video/x-raw,format=NV12,framerate=30/1\"",
                         "default sender NV12 caps changed");

        const simaai::neat::SimaEncodeOptions positional{simaai::neat::SimaEncodeType::H264, 30,
                                                         4000};
        require(positional.bitrate_kbps == 4000 && positional.fps_den == 1,
                "adding fps_den changed positional bitrate initialization");

        simaai::neat::SimaEncodeOptions slow;
        slow.fps = 15;
        slow.fps_den = 2;
        require_contains(simaai::neat::SimaEncode(slow).backend_fragment(3), "enc-frame-rate=8 ",
                         "fractional encoder rate must round up");

        simaai::neat::SimaEncodeOptions ntsc;
        ntsc.fps = 30000;
        ntsc.fps_den = 1001;
        const simaai::neat::SimaEncode encoder(ntsc);
        const auto output = encoder.output_spec({});
        require(output.fps_num == 30000 && output.fps_den == 1001,
                "fractional encoder output rate mismatch");
        const auto sender = VideoSenderOptions::FromRaw(ntsc);
        require(sender.fps() == 30000 && sender.fps_den() == 1001,
                "sender must keep the fractional encoder rate");
        for (const auto& backend :
             {encoder.backend_fragment(3), VideoSender(sender).describe_backend()}) {
          require_contains(backend, "caps=\"video/x-raw,framerate=30000/1001\"",
                           "fractional raw caps mismatch");
          require_contains(backend, "caps=\"video/x-raw,format=NV12,framerate=30000/1001\"",
                           "fractional NV12 caps mismatch");
          require_contains(backend, "enc-frame-rate=30 ", "fractional encoder rate mismatch");
        }
      }
      for (int payload_type : {-1, 128}) {
        auto sender = VideoSenderOptions::Passthrough(RtspCodec::H264);
        sender.rtp.payload_type = payload_type;
        require_neat_error([&] { (void)VideoSender(sender); },
                           simaai::neat::error_codes::kOptionOutOfRange,
                           "VideoSender: RTP payload_type must be within 0..127");
      }
      for (const auto& size : {std::pair{4032, 3040}, std::pair{3842, 720}, std::pair{640, 2162}}) {
        const auto backend =
            VideoSender(VideoSenderOptions::H264RtpUdpFromRaw(size.first, size.second, 30))
                .describe_backend();
        require_contains(backend,
                         "format=NV12,width=" + std::to_string(size.first) +
                             ",height=" + std::to_string(size.second) + ",framerate=30/1",
                         "sender must preserve camera dimensions above 3840x2160");
      }
      const std::string invalid = simaai::neat::error_codes::kOptionOutOfRange;
      for (const auto& size : {std::pair{641, 360}, std::pair{640, 361}}) {
        require_neat_error(
            [&] {
              (void)VideoSender(VideoSenderOptions::H264RtpUdpFromRaw(size.first, size.second, 30));
            },
            invalid, "Encoder input requires automatic dimensions or even dimensions");
      }
      require_neat_error([] { (void)VideoSenderOptions::H264RtpUdpFromRaw(0, 720, 30); }, invalid,
                         "VideoSenderOptions: width must be > 0");
      require_neat_error([] { (void)VideoSenderOptions::H264RtpUdpFromRaw(1280, 0, 30); }, invalid,
                         "VideoSenderOptions: height must be > 0");
      require_neat_error([] { (void)VideoSenderOptions::H264RtpUdpFromRaw(1280, 720, 0); }, invalid,
                         "VideoSenderOptions: fps must be > 0");
      require_neat_error([] { (void)VideoSenderOptions::H264RtpUdpFromRaw(1280, 720, 1001); },
                         invalid, "between 1000/65535 and 1000 fps for H.264/H.265");
      require_neat_error([] { (void)VideoSenderOptions::Passthrough(static_cast<RtspCodec>(-1)); },
                         invalid, "VideoSenderOptions: codec not supported by Passthrough");
    }));
