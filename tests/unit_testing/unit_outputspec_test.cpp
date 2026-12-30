#include "builder/Node.h"
#include "builder/OutputSpec.h"
#include "nodes/common/Caps.h"
#include "nodes/io/Input.h"
#include "nodes/io/CameraInput.h"
#include "nodes/sima/H264DecodeSima.h"
#include "nodes/sima/SimaDecode.h"
#include "nodes/groups/GroupOutputSpec.h"
#include "pipeline/ErrorCodes.h"
#include "support/legacy_input_memory_policy.h"

#include "test_utils.h"

#include <iostream>
#include <stdexcept>
#include <memory>
#include <vector>

namespace simaai::neat::graph {
simaai::neat::InputOptions input_opts_from_spec(const simaai::neat::OutputSpec& spec,
                                                bool complete);
}

namespace {

void check_raw_image_layouts() {
  using namespace simaai::neat;
  for (const auto* format : {"RGB", "BGR", "GRAY8", "NV12", "I420", "NV16"}) {
    const std::string token(format);
    const bool planar = token == "NV12" || token == "I420" || token == "NV16";
    const std::string layout = planar ? "Planar" : token == "GRAY8" ? "HW" : "HWC";
    const std::size_t bytes = token == "NV16" ? 96U : planar ? 72U : token == "GRAY8" ? 48U : 144U;
    const auto check = [&](const OutputSpec& spec, const std::string& owner,
                           const std::string& expected_layout) {
      require(spec.format == token && spec.layout == expected_layout && spec.dtype == "UInt8" &&
                  spec.width == 8 && spec.height == 6 && spec.byte_size == bytes,
              owner + " raw-image boundary differs for " + token);
    };
    InputOptions input;
    input.payload_type = PayloadType::Image;
    input.format = format;
    input.width = 8;
    input.height = 6;
    input.memory_policy = sima_test::legacy_input_policy::SystemMemory;
    check(Input(input).output_spec({}), "Input", layout);

    // CapsRaw must replace an inherited packed/gray layout, not preserve it.
    for (const auto* old_layout : {"HWC", "HW"}) {
      OutputSpec prior;
      prior.format = "RGB";
      prior.layout = old_layout;
      prior.byte_size = 144;
      const auto caps = nodes::CapsRaw(format, 8, 6, 30, CapsMemory::SystemMemory);
      const std::vector<std::shared_ptr<Node>> nodes{caps};
      check(derive_output_spec(nodes, prior), "CapsRaw walk", layout);
    }
    CameraInputOptions camera;
    camera.format = token;
    camera.width = 8;
    camera.height = 6;
    check(CameraInput(camera).output_spec({}), "CameraInput", layout);

    OutputSpec encoded;
    encoded.width = 8;
    encoded.height = 6;
    SimaDecodeOptions decode;
    decode.out_format = format;
    decode.raw_output = false;
    // Preserve the legacy decoder's packed-format projection while fixing
    // planar NV16; this does not enable native NV16 decode.
    const std::string decoded_layout = planar ? "Planar" : "HWC";
    check(SimaDecode(decode).output_spec(encoded), "SimaDecode converted", decoded_layout);
    check(H264Decode(2, token, {}, false).output_spec(encoded), "H264Decode converted",
          decoded_layout);

    nodes::groups::ImageInputGroupOptions image;
    image.output_caps.enable = true;
    image.output_caps.format = format;
    image.output_caps.width = 8;
    image.output_caps.height = 6;
    check(nodes::groups::ImageInputGroupOutputSpec(image), "ImageInputGroup", layout);
  }

  for (const int height : {5, 6}) {
    InputOptions options;
    options.payload_type = PayloadType::Image;
    options.format = FormatTag::NV16;
    options.width = 8;
    options.height = height;
    const auto input = Input(options).output_spec({});
    require(input.layout == "Planar" && input.byte_size == 16U * height,
            "NV16 output metadata must permit full-height odd chroma rows");

    const auto nv16_caps = [height](auto& caps) {
      caps.enable = true;
      caps.format = FormatTag::NV16;
      caps.width = 8;
      caps.height = height;
    };
    nodes::groups::VideoInputGroupOptions video;
    nv16_caps(video.output_caps);
    nodes::groups::HttpMjpegDecodedInputOptions http;
    nv16_caps(http.output_caps);
    nodes::groups::RtspDecodedInputOptions rtsp;
    nv16_caps(rtsp.output_caps);
    for (const auto& spec : {nodes::groups::VideoInputGroupOutputSpec(video),
                             nodes::groups::HttpMjpegDecodedInputOutputSpec(http),
                             nodes::groups::RtspDecodedInputOutputSpec(rtsp)}) {
      require(spec.format == "NV16" && spec.layout == "Planar" && spec.dtype == "UInt8" &&
                  spec.width == 8 && spec.height == height && spec.byte_size == 16U * height,
              "group output_caps must replace the upstream NV16 layout and byte estimate");
    }
  }
}

void check_group_byte_estimates() {
  using namespace simaai::neat;
  const auto check = [](auto options, auto project) {
    options.dec_width = 8;
    options.dec_height = 6;
    options.source_fps = 30;
    const auto baseline = project(options);
    require(baseline.byte_size == 72 && baseline.certainty == SpecCertainty::Hint,
            "decoder hint must retain its native byte estimate");

    struct Override {
      FormatTag format;
      int width;
      int height;
      std::size_t bytes;
    };
    for (const auto& c :
         {Override{FormatTag::NV16, -1, -1, 96}, Override{FormatTag::Auto, 16, -1, 144},
          Override{FormatTag::Auto, -1, 12, 144}, Override{FormatTag::RGB, 8, 6, 144},
          Override{FormatTag::BGR, 8, 6, 144}, Override{FormatTag::GRAY8, 8, 6, 48},
          Override{FormatTag::I420, 8, 6, 72}, Override{FormatTag::NV16, -1, 5, 80},
          Override{FormatTag::Auto, -1, 5, 0}, Override{FormatTag::YUYV, 8, 6, 96}}) {
      auto changed = options;
      changed.output_caps.enable = true;
      changed.output_caps.format = c.format;
      changed.output_caps.width = c.width;
      changed.output_caps.height = c.height;
      require(project(changed).byte_size == c.bytes,
              "changed group format/geometry retained the decoder byte estimate");
    }
    for (const bool explicit_spatial_caps : {false, true}) {
      auto unchanged = options;
      unchanged.output_caps.enable = true;
      unchanged.output_caps.format = explicit_spatial_caps ? FormatTag::NV12 : FormatTag::Auto;
      unchanged.output_caps.width = explicit_spatial_caps ? 8 : -1;
      unchanged.output_caps.height = explicit_spatial_caps ? 6 : -1;
      unchanged.output_caps.fps = 24;
      unchanged.output_caps.memory = CapsMemory::SystemMemory;
      const auto spec = project(unchanged);
      require(spec.byte_size == baseline.byte_size && spec.format == baseline.format &&
                  spec.width == baseline.width && spec.height == baseline.height &&
                  spec.fps_num == 24 && spec.memory == "SystemMemory",
              "no-op spatial caps or cadence/memory overrides changed the byte estimate");
    }
    options.out_format = FormatTag::YUYV;
    options.decoder_raw_output = false;
    options.output_caps.enable = true;
    options.output_caps.format = FormatTag::Auto;
    require(project(options).byte_size == 96,
            "packed YUYV decoder projection needs two bytes per pixel");
    options.out_format = FormatTag::ByteStream;
    require(project(options).byte_size == 0,
            "unestimated opaque format must not acquire a fabricated byte count");
  };
  check(nodes::groups::HttpMjpegDecodedInputOptions{},
        nodes::groups::HttpMjpegDecodedInputOutputSpec);
  check(nodes::groups::RtspDecodedInputOptions{}, nodes::groups::RtspDecodedInputOutputSpec);
}

// The live groups refuse a format the decoder cannot write, by the name of their own option, both
// when they are built and when their output is projected. No decoder element is needed.
template <class Options, class Build, class Project>
void check_raw_format_refusals(Options options, const std::string& group, bool mjpeg, Build build,
                               Project project) {
  using namespace simaai::neat;
  const auto refuses = [&](FormatTag format, const std::string& remedy) {
    options.out_format = format;
    const std::string reason = "out_format=" + options.out_format.str() +
                               " is incompatible with decoder_raw_output=true. ";
    require_neat_error([&] { (void)build(options); }, error_codes::kOptionOutOfRange,
                       group + ": " + reason + remedy, group + ": " + reason + remedy);
    require_neat_error([&] { (void)project(options); }, error_codes::kOptionOutOfRange,
                       group + "OutputSpec: " + reason + remedy,
                       group + "OutputSpec: " + reason + remedy);
  };
  const auto accepts = [&](FormatTag format, bool raw_output) {
    options.out_format = format;
    options.decoder_raw_output = raw_output;
    (void)build(options);
    const OutputSpec spec = project(options);
    const std::string expected = options.out_format.empty() ? "NV12" : options.out_format.str();
    require(spec.format == expected && spec.memory == (raw_output ? "SimaAI" : "SystemMemory"),
            group + " projects " + spec.format + " in " + spec.memory +
                " for out_format=" + expected);
  };

  const std::string convert =
      "Set decoder_raw_output=false to request CPU conversion to system memory.";
  const std::string sampling = " This conversion requires a 4:2:0 MJPEG source.";
  for (const FormatTag format :
       {FormatTag::RGB, FormatTag::BGR, FormatTag::GRAY8, FormatTag::YUYV}) {
    refuses(format, mjpeg ? convert + sampling : convert);
  }
  if (!mjpeg)
    refuses(FormatTag::NV16, convert);
  for (const FormatTag format : {FormatTag::ByteStream, FormatTag::H264, FormatTag::UINT8})
    refuses(format, "Set out_format=NV12 (the default) or I420 to request decoded video.");

  for (const FormatTag format : {FormatTag::Auto, FormatTag::NV12, FormatTag::I420})
    accepts(format, true);
  if (mjpeg)
    accepts(FormatTag::NV16, true);
  for (const FormatTag format : {FormatTag::NV12, FormatTag::RGB, FormatTag::BGR, FormatTag::GRAY8})
    accepts(format, false);
}

void check_live_group_raw_format_refusals() {
  using namespace simaai::neat;
  nodes::groups::HttpMjpegDecodedInputOptions http;
  http.url = "http://example.local/mjpeg";
  http.source_fps = 30;
  check_raw_format_refusals(http, "HttpMjpegDecodedInput", true,
                            nodes::groups::HttpMjpegDecodedInput,
                            nodes::groups::HttpMjpegDecodedInputOutputSpec);
  for (const auto codec : {nodes::groups::RtspCodec::H264, nodes::groups::RtspCodec::H265,
                           nodes::groups::RtspCodec::MJPEG}) {
    nodes::groups::RtspDecodedInputOptions rtsp;
    rtsp.url = "rtsp://example.local/video";
    rtsp.codec = codec;
    check_raw_format_refusals(rtsp, "RtspDecodedInput", codec == nodes::groups::RtspCodec::MJPEG,
                              nodes::groups::RtspDecodedInput,
                              nodes::groups::RtspDecodedInputOutputSpec);
  }
}

} // namespace

int main() {
  try {
    check_raw_image_layouts();
    check_group_byte_estimates();
    check_live_group_raw_format_refusals();
    simaai::neat::OutputSpec nv12;
    nv12.media_type = "video/x-raw";
    nv12.format = "NV12";
    nv12.width = 4;
    nv12.height = 2;
    const std::size_t nv12_bytes = simaai::neat::expected_byte_size(nv12);
    require(nv12_bytes == 12, "NV12 byte size mismatch");

    simaai::neat::InputOptions appsrc_opt;
    appsrc_opt.payload_type = simaai::neat::PayloadType::Image;
    appsrc_opt.format = simaai::neat::FormatTag::RGB;
    appsrc_opt.width = 10;
    appsrc_opt.height = 8;
    appsrc_opt.fps_n = 24;
    appsrc_opt.fps_d = 1;
    appsrc_opt.memory_policy = sima_test::legacy_input_policy::SystemMemory;

    auto appsrc = simaai::neat::nodes::Input(appsrc_opt);
    const auto* appsrc_provider =
        dynamic_cast<const simaai::neat::OutputSpecProvider*>(appsrc.get());
    require(appsrc_provider != nullptr, "Input should provide output spec");
    const simaai::neat::OutputSpec input_spec = appsrc_provider->output_spec({});
    require(input_spec.fps_num == 24 && input_spec.fps_den == 1,
            "Input output_spec should preserve fps options");
    require(input_spec.memory == "SystemMemory", "SystemMemory policy should report SystemMemory");

    simaai::neat::InputOptions ev74_opt = appsrc_opt;
    ev74_opt.memory_policy = sima_test::legacy_input_policy::Cma;
    auto ev74_input = simaai::neat::nodes::Input(ev74_opt);
    const auto* ev74_provider =
        dynamic_cast<const simaai::neat::OutputSpecProvider*>(ev74_input.get());
    require(ev74_provider != nullptr, "EV74 Input should provide output spec");
    require(ev74_provider->output_spec({}).memory == "SimaAI",
            "Ev74 memory policy should report SimaAI memory");

    simaai::neat::InputOptions system_opt = appsrc_opt;
    system_opt.memory_policy = sima_test::legacy_input_policy::SystemMemory;
    auto system_input = simaai::neat::nodes::Input(system_opt);
    const auto* system_provider =
        dynamic_cast<const simaai::neat::OutputSpecProvider*>(system_input.get());
    require(system_provider != nullptr, "SystemMemory Input should provide output spec");
    require(system_provider->output_spec({}).memory == "SystemMemory",
            "SystemMemory policy should report SystemMemory");

    simaai::neat::InputOptions legacy_pool_opt = appsrc_opt;
    legacy_pool_opt.memory_policy = simaai::neat::InputMemoryPolicy::Auto;
    legacy_pool_opt.use_simaai_pool = false;
    auto legacy_pool_input = simaai::neat::nodes::Input(legacy_pool_opt);
    const auto* legacy_pool_provider =
        dynamic_cast<const simaai::neat::OutputSpecProvider*>(legacy_pool_input.get());
    require(legacy_pool_provider != nullptr, "legacy pool Input should provide output spec");
    require(legacy_pool_provider->output_spec({}).memory == "SystemMemory",
            "deprecated use_simaai_pool=false should map Auto to SystemMemory");

    require(simaai::neat::payload_type_from_media_type("video/x-h265") ==
                simaai::neat::PayloadType::Encoded,
            "H265 media type should map to Encoded payload_type");
    require(simaai::neat::payload_type_from_media_type("image/jpeg") ==
                simaai::neat::PayloadType::Encoded,
            "JPEG media type should map to Encoded payload_type");
    require(simaai::neat::payload_type_from_media_type("video/x-h264") ==
                simaai::neat::PayloadType::Encoded,
            "H264 media type should map to Encoded payload_type");
    require(simaai::neat::payload_type_from_media_type("video/x-raw") ==
                simaai::neat::PayloadType::Image,
            "raw video media type should map to Image payload_type");
    require(simaai::neat::payload_type_from_media_type("application/vnd.simaai.tensor") ==
                simaai::neat::PayloadType::Tensor,
            "tensor media type should map to Tensor payload_type");
    require(simaai::neat::media_type_from_payload_type(simaai::neat::PayloadType::Image) ==
                "video/x-raw",
            "Image payload_type should map to the raw video media type");
    require(simaai::neat::media_type_from_payload_type(simaai::neat::PayloadType::Tensor) ==
                "application/vnd.simaai.tensor",
            "Tensor payload_type should map to the tensor media type");

    simaai::neat::InputOptions h264_caps_opt;
    h264_caps_opt.payload_type = simaai::neat::PayloadType::Auto;
    h264_caps_opt.caps_override =
        "video/x-h264,stream-format=(string)byte-stream,alignment=(string)au,"
        "parsed=(boolean)true";
    auto h264_caps_input = simaai::neat::nodes::Input(h264_caps_opt);
    const auto* h264_caps_provider =
        dynamic_cast<const simaai::neat::OutputSpecProvider*>(h264_caps_input.get());
    require(h264_caps_provider != nullptr, "H264 caps Input should provide output spec");
    const simaai::neat::OutputSpec h264_spec = h264_caps_provider->output_spec({});
    require(h264_spec.payload_type == simaai::neat::PayloadType::Encoded,
            "encoded caps_override should infer Encoded payload_type");
    require(h264_spec.media_type == "video/x-h264",
            "encoded caps_override should infer H264 media_type");

    simaai::neat::InputOptions jpeg_caps_opt;
    jpeg_caps_opt.payload_type = simaai::neat::PayloadType::Auto;
    jpeg_caps_opt.caps_override = "image/jpeg,width=(int)16,height=(int)16";
    auto jpeg_caps_input = simaai::neat::nodes::Input(jpeg_caps_opt);
    const auto* jpeg_caps_provider =
        dynamic_cast<const simaai::neat::OutputSpecProvider*>(jpeg_caps_input.get());
    require(jpeg_caps_provider != nullptr, "JPEG caps Input should provide output spec");
    const simaai::neat::OutputSpec jpeg_spec = jpeg_caps_provider->output_spec({});
    require(jpeg_spec.payload_type == simaai::neat::PayloadType::Encoded,
            "JPEG caps_override should infer Encoded payload_type");
    require(jpeg_spec.media_type == "image/jpeg",
            "JPEG caps_override should infer image/jpeg media_type");

    simaai::neat::InputOptions raw_feature_caps_opt;
    raw_feature_caps_opt.payload_type = simaai::neat::PayloadType::Auto;
    raw_feature_caps_opt.caps_override =
        "video/x-raw(memory:SystemMemory),format=(string)NV12,width=(int)16,height=(int)8";
    auto raw_feature_caps_input = simaai::neat::nodes::Input(raw_feature_caps_opt);
    const auto* raw_feature_caps_provider =
        dynamic_cast<const simaai::neat::OutputSpecProvider*>(raw_feature_caps_input.get());
    require(raw_feature_caps_provider != nullptr,
            "raw feature caps Input should provide output spec");
    const simaai::neat::OutputSpec raw_feature_spec = raw_feature_caps_provider->output_spec({});
    require(raw_feature_spec.payload_type == simaai::neat::PayloadType::Image,
            "raw caps features should infer Image payload_type");
    require(raw_feature_spec.media_type == "video/x-raw",
            "raw caps features should infer canonical video/x-raw media_type");

    simaai::neat::InputOptions tensor_feature_caps_opt;
    tensor_feature_caps_opt.payload_type = simaai::neat::PayloadType::Auto;
    tensor_feature_caps_opt.caps_override =
        "application/vnd.simaai.tensor(memory:SystemMemory),rank=(int)3,dim0=(int)8,"
        "dim1=(int)16,dim2=(int)3";
    auto tensor_feature_caps_input = simaai::neat::nodes::Input(tensor_feature_caps_opt);
    const auto* tensor_feature_caps_provider =
        dynamic_cast<const simaai::neat::OutputSpecProvider*>(tensor_feature_caps_input.get());
    require(tensor_feature_caps_provider != nullptr,
            "tensor feature caps Input should provide output spec");
    const simaai::neat::OutputSpec tensor_feature_spec =
        tensor_feature_caps_provider->output_spec({});
    require(tensor_feature_spec.payload_type == simaai::neat::PayloadType::Tensor,
            "tensor caps features should infer Tensor payload_type");
    require(tensor_feature_spec.media_type == "application/vnd.simaai.tensor",
            "tensor caps features should infer canonical tensor media_type");

    auto caps =
        simaai::neat::nodes::CapsRaw("GRAY8", 10, 8, 30, simaai::neat::CapsMemory::SystemMemory);
    std::vector<std::shared_ptr<simaai::neat::Node>> nodes{appsrc, caps};

    simaai::neat::OutputSpec derived = simaai::neat::derive_output_spec(nodes);
    std::cerr << "[DBG] derived media=" << derived.media_type << " format=" << derived.format
              << " w=" << derived.width << " h=" << derived.height << " d=" << derived.depth
              << " layout=" << derived.layout << " dtype=" << derived.dtype
              << " mem=" << derived.memory << " bytes=" << derived.byte_size << "\n";
    require(derived.media_type == "video/x-raw", "derived media_type mismatch");
    require(derived.format == "GRAY8", "derived format mismatch");
    require(derived.width == 10 && derived.height == 8, "derived shape mismatch");
    require(derived.layout == "HW", "derived layout mismatch");
    require(derived.byte_size == 80, "derived byte_size mismatch");
    require(derived.fps_num == 30 && derived.fps_den == 1, "derived fps mismatch");

    simaai::neat::InputOptions boundary_opt =
        simaai::neat::graph::input_opts_from_spec(derived, true);
    require(boundary_opt.fps_n == 30 && boundary_opt.fps_d == 1,
            "boundary input options should preserve derived fps");

    simaai::neat::nodes::groups::ImageInputGroupOptions img_opt;
    img_opt.output_caps.enable = true;
    img_opt.output_caps.format = simaai::neat::FormatTag::NV12;
    img_opt.output_caps.width = 32;
    img_opt.output_caps.height = 16;
    img_opt.output_caps.fps = 15;
    simaai::neat::OutputSpec img_spec =
        simaai::neat::nodes::groups::ImageInputGroupOutputSpec(img_opt);
    require(img_spec.format == "NV12", "image group spec format mismatch");
    require(img_spec.width == 32 && img_spec.height == 16, "image group spec shape mismatch");
    require(img_spec.byte_size == 32 * 16 * 3 / 2, "image group spec byte size mismatch");
    // Without a fixed format the decoder chooses one, so the spec must not promise NV12.
    img_opt.output_caps.format = simaai::neat::FormatTag::Auto;
    const auto auto_spec = simaai::neat::nodes::groups::ImageInputGroupOutputSpec(img_opt);
    require(auto_spec.format.empty() && auto_spec.layout.empty() && auto_spec.byte_size == 0 &&
                auto_spec.width == 32 && auto_spec.height == 16,
            "image group spec with Auto format must leave the format unknown");
    simaai::neat::nodes::groups::ImageInputGroupOptions inactive_opt;
    inactive_opt.output_caps.enable = false;
    const auto inactive_spec = simaai::neat::nodes::groups::ImageInputGroupOutputSpec(inactive_opt);
    require(inactive_spec.format.empty() && inactive_spec.byte_size == 0,
            "image group spec without output caps must leave the format unknown");
    inactive_opt.use_videorate = true;
    inactive_opt.fps = 0;
    require(simaai::neat::nodes::groups::ImageInputGroupOutputSpec(inactive_opt).format.empty(),
            "image group spec with videorate but no frame rate applies no caps");
    inactive_opt.fps = 30;
    require(simaai::neat::nodes::groups::ImageInputGroupOutputSpec(inactive_opt).format == "NV12",
            "image group spec with a resolved frame rate applies the NV12 caps");
    // With Auto the SiMa decoder gives NV12 only as raw output; otherwise it converts to RGB.
    auto sima_opt = img_opt;
    sima_opt.sima_decoder.enable = true;
    for (const bool raw : {false, true}) {
      sima_opt.sima_decoder.raw_output = raw;
      const auto sima_spec = simaai::neat::nodes::groups::ImageInputGroupOutputSpec(sima_opt);
      require(sima_spec.format == (raw ? "NV12" : "RGB") && sima_spec.width == 32 &&
                  sima_spec.height == 16,
              "image group spec with the SiMa decoder and Auto must report the decoded format");
    }

    simaai::neat::nodes::groups::RtspEncodedInputOptions rtsp_encoded;
    rtsp_encoded.codec = simaai::neat::nodes::groups::RtspCodec::MJPEG;
    rtsp_encoded.source_fps = 120;
    simaai::neat::OutputSpec rtsp_encoded_spec =
        simaai::neat::nodes::groups::RtspEncodedInputOutputSpec(rtsp_encoded);
    require(rtsp_encoded_spec.fps_num == 120,
            "RTSP encoded source_fps should advertise encoded FPS");

    simaai::neat::nodes::groups::VideoInputGroupOptions video;
    auto video_spec = simaai::neat::nodes::groups::VideoInputGroupOutputSpec(video);
    require(video_spec.memory == "SimaAI" && video_spec.format == "NV12",
            "native file input must preserve the decoder output contract");
    video.output_caps.width = 640;
    video.output_caps.height = 360;
    video.output_caps.fps = 30;
    video_spec = simaai::neat::nodes::groups::VideoInputGroupOutputSpec(video);
    require(video_spec.memory == "SimaAI" && video_spec.width == 640 && video_spec.height == 360,
            "file input tail caps must preserve native memory unless explicitly constrained");
    video.output_caps.memory = simaai::neat::CapsMemory::SystemMemory;
    video_spec = simaai::neat::nodes::groups::VideoInputGroupOutputSpec(video);
    require(video_spec.memory == "SystemMemory",
            "explicit SystemMemory tail caps must remain an intentional compatibility boundary");
    video = {};
    video.use_videoconvert = true;
    video_spec = simaai::neat::nodes::groups::VideoInputGroupOutputSpec(video);
    require(video_spec.memory == "Any", "explicit conversion must not promise native storage");
    video = {};
    video.out_format = simaai::neat::FormatTag::RGB;
    video_spec = simaai::neat::nodes::groups::VideoInputGroupOutputSpec(video);
    require(video_spec.memory == "SystemMemory" && video_spec.format == "RGB",
            "explicit non-native file output format must retain its adapter contract");
    // A rate in the file wins over source_fps, so the spec must not claim it.
    video = {};
    video.output_caps.width = 640;
    video.output_caps.height = 360;
    const auto unknown_rate = simaai::neat::nodes::groups::VideoInputGroupOutputSpec(video);
    video.source_fps = 10;
    video_spec = simaai::neat::nodes::groups::VideoInputGroupOutputSpec(video);
    require(video_spec.fps_num == unknown_rate.fps_num && video_spec.fps_num <= 0,
            "source_fps must leave the file input's output rate unknown");
    video.output_caps.fps = 30;
    video_spec = simaai::neat::nodes::groups::VideoInputGroupOutputSpec(video);
    require(video_spec.fps_num == 30 && video_spec.fps_den == 1,
            "explicit tail fps must still constrain the file input's output rate");
    for (const int bad : {0, -2}) {
      video.source_fps = bad;
      require_neat_error(
          [&] { (void)simaai::neat::nodes::groups::VideoInputGroupOutputSpec(video); },
          "misconfig.option_out_of_range", "VideoInputGroup: source_fps=" + std::to_string(bad));
    }

    simaai::neat::nodes::groups::RtspDecodedInputOptions rtsp_decoded;
    rtsp_decoded.codec = simaai::neat::nodes::groups::RtspCodec::MJPEG;
    rtsp_decoded.dec_width = 1280;
    rtsp_decoded.dec_height = 720;
    rtsp_decoded.source_fps = 120;
    simaai::neat::OutputSpec rtsp_decoded_spec =
        simaai::neat::nodes::groups::RtspDecodedInputOutputSpec(rtsp_decoded);
    require(rtsp_decoded_spec.fps_num == 120,
            "RTSP decoded source_fps should advertise decoder FPS");

    rtsp_decoded.use_videorate = true;
    rtsp_decoded.video_rate_fps = 30;
    simaai::neat::OutputSpec rtsp_rate_spec =
        simaai::neat::nodes::groups::RtspDecodedInputOutputSpec(rtsp_decoded);
    require(rtsp_rate_spec.fps_num == 30,
            "RTSP decoded video_rate_fps should advertise rate-limited FPS");
    require(rtsp_rate_spec.width == 1280 && rtsp_rate_spec.height == 720,
            "RTSP decoded videorate-only spec should preserve decoder shape");
    require(rtsp_rate_spec.format == "NV12" && rtsp_rate_spec.memory == "SimaAI",
            "RTSP decoded videorate-only spec should preserve decoder format and memory");
    require(rtsp_rate_spec.layout == "Planar" && rtsp_rate_spec.byte_size == 1280 * 720 * 3 / 2,
            "RTSP decoded videorate-only spec should preserve decoder layout and byte size");

    auto rtsp_tail_caps = rtsp_decoded;
    rtsp_tail_caps.output_caps.enable = true;
    rtsp_tail_caps.output_caps.width = 640;
    rtsp_tail_caps.output_caps.height = 360;
    rtsp_tail_caps.output_caps.fps = 30;
    simaai::neat::OutputSpec rtsp_tail_spec =
        simaai::neat::nodes::groups::RtspDecodedInputOutputSpec(rtsp_tail_caps);
    require(rtsp_tail_spec.width == 640 && rtsp_tail_spec.height == 360,
            "RTSP decoded output_caps should apply explicit shape");
    require(rtsp_tail_spec.byte_size == 640U * 360U * 3U / 2U,
            "RTSP decoded output_caps should recompute the resized byte estimate");
    require(rtsp_tail_spec.memory == "SimaAI",
            "RTSP decoded output_caps should preserve decoder memory by default");
    rtsp_tail_caps.output_caps.memory = simaai::neat::CapsMemory::SystemMemory;
    rtsp_tail_spec = simaai::neat::nodes::groups::RtspDecodedInputOutputSpec(rtsp_tail_caps);
    require(rtsp_tail_spec.memory == "SystemMemory",
            "RTSP decoded output_caps should force system memory when requested");

    simaai::neat::nodes::groups::HttpMjpegDecodedInputOptions http_mjpeg;
    http_mjpeg.dec_width = 1280;
    http_mjpeg.dec_height = 720;
    http_mjpeg.source_fps = 25;
    simaai::neat::OutputSpec http_mjpeg_spec =
        simaai::neat::nodes::groups::HttpMjpegDecodedInputOutputSpec(http_mjpeg);
    require(http_mjpeg_spec.fps_num == 25, "HTTP MJPEG source_fps should advertise decoder FPS");

    http_mjpeg.use_videorate = true;
    http_mjpeg.video_rate_fps = 10;
    simaai::neat::OutputSpec http_rate_spec =
        simaai::neat::nodes::groups::HttpMjpegDecodedInputOutputSpec(http_mjpeg);
    require(http_rate_spec.fps_num == 10,
            "HTTP MJPEG video_rate_fps should advertise rate-limited FPS");
    require(http_rate_spec.width == 1280 && http_rate_spec.height == 720,
            "HTTP MJPEG videorate-only spec should preserve decoder shape");
    require(http_rate_spec.format == "NV12" && http_rate_spec.memory == "SimaAI",
            "HTTP MJPEG videorate-only spec should preserve decoder format and memory");
    require(http_rate_spec.layout == "Planar" && http_rate_spec.byte_size == 1280 * 720 * 3 / 2,
            "HTTP MJPEG videorate-only spec should preserve decoder layout and byte size");

    auto http_tail_caps = http_mjpeg;
    http_tail_caps.output_caps.enable = true;
    http_tail_caps.output_caps.width = 640;
    http_tail_caps.output_caps.height = 360;
    http_tail_caps.output_caps.fps = 10;
    simaai::neat::OutputSpec http_tail_spec =
        simaai::neat::nodes::groups::HttpMjpegDecodedInputOutputSpec(http_tail_caps);
    require(http_tail_spec.width == 640 && http_tail_spec.height == 360,
            "HTTP MJPEG output_caps should apply explicit shape");
    require(http_tail_spec.byte_size == 640U * 360U * 3U / 2U,
            "HTTP MJPEG output_caps should recompute the resized byte estimate");
    require(http_tail_spec.memory == "SimaAI",
            "HTTP MJPEG output_caps should preserve decoder memory by default");
    http_tail_caps.output_caps.memory = simaai::neat::CapsMemory::SystemMemory;
    http_tail_spec = simaai::neat::nodes::groups::HttpMjpegDecodedInputOutputSpec(http_tail_caps);
    require(http_tail_spec.memory == "SystemMemory",
            "HTTP MJPEG output_caps should force system memory when requested");

    std::cout << "[OK] unit_outputspec_test passed\n";
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "[FAIL] " << e.what() << "\n";
    return 1;
  }
}
