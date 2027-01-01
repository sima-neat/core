#include "builder/NextCpuPolicy.h"
#include "nodes/sima/H264DecodeSima.h"
#include "nodes/sima/SimaDecode.h"
#include "nodes/sima/internal/JpegOutputFormat.h"

#include "test_utils.h"

#include <cstdint>
#include <functional>
#include <iostream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

void require_not_contains(const std::string& haystack, const std::string& needle,
                          const std::string& msg) {
  if (haystack.find(needle) != std::string::npos) {
    throw std::runtime_error(msg + " (unexpected: " + needle + ")");
  }
}

void require_throws_with(const std::function<void()>& fn, const std::string& needle,
                         const std::string& label) {
  try {
    fn();
  } catch (const std::exception& e) {
    require_contains(e.what(), needle, label);
    return;
  }
  throw std::runtime_error(label + " did not throw");
}

simaai::neat::OutputSpec encoded_h264_spec() {
  simaai::neat::OutputSpec spec;
  spec.media_type = "video/x-h264";
  spec.format = "H264";
  spec.width = 1280;
  spec.height = 720;
  spec.fps_num = 30;
  spec.fps_den = 1;
  return spec;
}

simaai::neat::OutputSpec encoded_h265_spec() {
  simaai::neat::OutputSpec spec;
  spec.media_type = "video/x-h265";
  spec.format = "H265";
  spec.width = 1920;
  spec.height = 1080;
  spec.fps_num = 60;
  spec.fps_den = 1;
  return spec;
}

void require_element_names(const std::vector<std::string>& actual,
                           const std::vector<std::string>& expected, const std::string& label) {
  require(actual.size() == expected.size(), label + " element count mismatch");
  for (std::size_t i = 0; i < expected.size(); ++i) {
    require(actual[i] == expected[i],
            label + " element name mismatch at index " + std::to_string(i));
  }
}

// Must run first: each deprecation warning is printed once per process.
void check_deprecated_options_warn_once() {
  const std::string quiet = capture_stderr_text([] {
    (void)simaai::neat::SimaDecode().backend_fragment(0);
    (void)simaai::neat::H264Decode(2, "NV12", "", true).backend_fragment(0);
  });
  require(quiet.find("deprecated") == std::string::npos, "default options must not warn");

  simaai::neat::SimaDecodeOptions opt;
  opt.decoder_tuning = "low-memory";
  opt.memory_opt = true;
  std::string fragment;
  const std::string warned = capture_stderr_text([&] {
    for (int i = 0; i < 2; ++i) {
      fragment = simaai::neat::SimaDecode(opt).backend_fragment(0);
      (void)simaai::neat::H264Decode(2, "NV12", "", true, "", -1, -1, 30);
    }
  });
  for (const auto* field : {"decoder_tuning", "memory_opt"}) {
    require(count_text_occurrences(warned, std::string("[WARN] ") + field) == 1,
            std::string(field) + " must warn exactly once per process: " + warned);
  }
  require_contains(warned, "throughput-low-latency maps to dpb_mode=no-reordering, other values",
                   "decoder_tuning warning must say what is mapped");
  require(warned.find("dec_fps") == std::string::npos, "dec_fps reaches the decoder: no warning");
  require_not_contains(fragment, "memory-opt", "memory_opt has no effect and is not sent");
  require_not_contains(fragment, "decoder-tuning", "decoder_tuning has no effect and is not sent");
}

void check_pool_counts_refused_at_construction() {
  for (const int count : {1, 101, 1000}) {
    for (const bool input : {false, true}) {
      simaai::neat::SimaDecodeOptions opt;
      (input ? opt.input_buffers : opt.num_buffers) = count;
      require_neat_error([&] { simaai::neat::SimaDecode decode(opt); },
                         "misconfig.option_out_of_range",
                         input ? "SimaDecode: input_buffers must be in 2..100"
                               : "SimaDecode: num_buffers must be in 2..100");
    }
    require_neat_error(
        [&] { simaai::neat::H264Decode decode(2, "NV12", "", true, "", -1, -1, -1, count); },
        "misconfig.option_out_of_range", "H264Decode: num_buffers must be in 2..100");
  }
  for (const int count : {2, 64, 100}) {
    simaai::neat::SimaDecodeOptions opt;
    opt.num_buffers = count;
    opt.input_buffers = count;
    const std::string fragment = simaai::neat::SimaDecode(opt).backend_fragment(0);
    require_contains(fragment, "num-buffers=" + std::to_string(count), "pool bound refused");
    require_contains(fragment, "dec-ip-cnt=" + std::to_string(count), "pool bound refused");
  }
}

void check_default_h264_raw_output() {
  simaai::neat::SimaDecode decode;
  const std::string fragment = decode.backend_fragment(3);
  require_contains(fragment, "neatdecoder name=n3_decoder", "SimaDecode should emit neatdecoder");
  require_contains(fragment, "sima-allocator-type=2", "SimaDecode should pass allocator option");
  require_contains(fragment, "dec-type=h264", "SimaDecode should default to H.264");
  require_contains(fragment, "dec-fmt=NV12", "SimaDecode should default to NV12");
  require_not_contains(fragment, "videoconvert", "raw_output=true should not insert videoconvert");
  require_not_contains(fragment, "capsfilter", "raw_output=true should not insert capsfilter");
  require_element_names(decode.element_names(3), {"n3_decoder"}, "default H.264 raw output");

  const simaai::neat::OutputSpec out = decode.output_spec(encoded_h264_spec());
  require(out.media_type == "video/x-raw", "SimaDecode output media type mismatch");
  require(out.format == "NV12", "SimaDecode output format mismatch");
  require(out.width == 1280 && out.height == 720, "SimaDecode should preserve input shape");
  require(out.fps_num == 30 && out.fps_den == 1, "SimaDecode should preserve input fps");
  require(out.memory == "SimaAI", "raw_output=true should advertise SimaAI memory");
  require(out.layout == "Planar", "NV12 output should advertise planar layout");
  require(out.dtype == "UInt8", "SimaDecode dtype mismatch");
  require(out.byte_size == 1280 * 720 * 3 / 2, "NV12 byte size mismatch");
}

void check_avc_alias_uses_canonical_backend_name() {
  static_assert(static_cast<int>(simaai::neat::SimaDecodeType::H264) == 0);
  static_assert(simaai::neat::SimaDecodeType::AVC == simaai::neat::SimaDecodeType::H264);

  simaai::neat::SimaDecodeOptions opt;
  opt.type = simaai::neat::SimaDecodeType::AVC;

  const simaai::neat::SimaDecode decode(opt);
  require_contains(decode.backend_fragment(4), "dec-type=h264",
                   "SimaDecode AVC alias should use the canonical backend name");
}

void check_h265_aliases_use_canonical_backend_name() {
  static_assert(static_cast<int>(simaai::neat::SimaDecodeType::H264) == 0);
  static_assert(static_cast<int>(simaai::neat::SimaDecodeType::JPEG) == 1);
  static_assert(static_cast<int>(simaai::neat::SimaDecodeType::MJPEG) == 2);
  static_assert(static_cast<int>(simaai::neat::SimaDecodeType::H265) == 3);
  static_assert(simaai::neat::SimaDecodeType::HEVC == simaai::neat::SimaDecodeType::H265);

  for (const auto type : {simaai::neat::SimaDecodeType::H265, simaai::neat::SimaDecodeType::HEVC}) {
    simaai::neat::SimaDecodeOptions opt;
    opt.type = type;

    const simaai::neat::SimaDecode decode(opt);
    const std::string fragment = decode.backend_fragment(4);
    require_contains(fragment, "dec-type=h265",
                     "SimaDecode H.265 aliases should use the canonical backend name");

    const simaai::neat::OutputSpec out = decode.output_spec(encoded_h265_spec());
    require(out.media_type == "video/x-raw", "SimaDecode H.265 output media type mismatch");
    require(out.format == "NV12", "SimaDecode H.265 output format mismatch");
    require(out.width == 1920 && out.height == 1080,
            "SimaDecode H.265 should preserve input shape");
    require(out.fps_num == 60 && out.fps_den == 1, "SimaDecode H.265 should preserve input fps");
    require(out.memory == "SimaAI", "SimaDecode H.265 raw output should use SimaAI memory");
  }
}

void check_jpeg_raw_output_options() {
  simaai::neat::SimaDecodeOptions opt;
  opt.type = simaai::neat::SimaDecodeType::JPEG;
  opt.sima_allocator_type = 3;
  opt.out_format = simaai::neat::FormatTag::I420;
  opt.decoder_name = "jpeg_decoder";
  opt.next_element = "DSP";
  opt.dec_width = 640;
  opt.dec_height = 480;
  opt.dec_fps = 30;
  opt.num_buffers = 8;

  simaai::neat::SimaDecode decode(opt);
  const std::string fragment = decode.backend_fragment(4);
  require_contains(fragment, "neatdecoder name=jpeg_decoder",
                   "SimaDecode should use custom decoder name");
  require_contains(fragment, "sima-allocator-type=3",
                   "SimaDecode should pass custom allocator option");
  require_contains(fragment, "dec-type=jpeg", "SimaDecode JPEG type mismatch");
  require_contains(fragment, "op-buff-name=jpeg_decoder",
                   "SimaDecode should use decoder name as output buffer name");
  require_contains(fragment, "dec-fmt=YUV420P",
                   "SimaDecode should map public I420 to decoder YUV420P");
  require_contains(fragment, "next-element=CVU", "SimaDecode next-element missing");
  opt.next_element = "CPU";
  require_contains(simaai::neat::SimaDecode(opt).backend_fragment(4), "next-element=APU",
                   "SimaDecode CPU selector did not map to the decoder property");
  require_contains(fragment, "dec-width=640", "SimaDecode width override missing");
  require_contains(fragment, "dec-height=480", "SimaDecode height override missing");
  require_contains(fragment, "dec-fps=30", "SimaDecode fps override missing");
  require_contains(fragment, "num-buffers=8", "SimaDecode pool override missing");
  require_element_names(decode.element_names(4), {"jpeg_decoder"}, "JPEG raw output");

  const simaai::neat::OutputSpec out = decode.output_spec({});
  require(out.format == "I420", "SimaDecode should expose public I420 caps");
  require(out.width == 640 && out.height == 480, "SimaDecode explicit shape mismatch");
  require(out.fps_num == 30 && out.fps_den == 1, "SimaDecode explicit fps mismatch");
  require(out.memory == "SimaAI", "JPEG raw output should advertise SimaAI memory");
  require(out.byte_size == 640 * 480 * 3 / 2, "I420 byte size mismatch");
}

void check_mjpeg_system_memory_output() {
  simaai::neat::SimaDecodeOptions opt;
  opt.type = simaai::neat::SimaDecodeType::MJPEG;
  opt.raw_output = false;
  opt.dec_width = 800;
  opt.dec_height = 600;
  opt.dec_fps = 25;

  simaai::neat::SimaDecode decode(opt);
  const std::string fragment = decode.backend_fragment(5);
  require_contains(fragment, "dec-type=mjpeg", "SimaDecode MJPEG type mismatch");
  require_contains(fragment, "videoconvert name=n5_videoconvert",
                   "raw_output=false should insert videoconvert");
  require_contains(fragment, "capsfilter name=n5_raw_caps",
                   "raw_output=false should insert raw capsfilter");
  require_contains(fragment, "video/x-raw(memory:SystemMemory),format=NV12",
                   "raw_output=false should request SystemMemory raw caps");
  require_element_names(decode.element_names(5), {"n5_decoder", "n5_videoconvert", "n5_raw_caps"},
                        "MJPEG SystemMemory output");

  const simaai::neat::OutputSpec out = decode.output_spec({});
  require(out.width == 800 && out.height == 600, "MJPEG explicit shape mismatch");
  require(out.fps_num == 25 && out.fps_den == 1, "MJPEG explicit fps mismatch");
  require(out.memory == "SystemMemory", "raw_output=false should advertise SystemMemory output");
}

void check_decoder_controls() {
  simaai::neat::SimaDecodeOptions options;
  const auto defaults = simaai::neat::SimaDecode(options).backend_fragment(0);
  for (const auto* property : {"dec-ip-cnt=", "num-buffers=", "decoder-tuning=", "memory-opt="}) {
    require_not_contains(defaults, property, "unset control should use the plugin default");
  }
  options.input_buffers = 2;
  options.num_buffers = 4;
  // Canonical presets, decoder aliases, mixed case and surrounding whitespace are all accepted;
  // decoder-tuning is not sent; throughput-low-latency only adds dpb-mode (checked below).
  for (const auto* tuning :
       {"default", "auto", "low-memory", "throughput-low-latency", "Auto", "LOW-MEMORY",
        "low_memory", "memory", "throughput_low_latency", "throughput", "low-latency-throughput",
        " low-memory", "low-memory ", "low-memory\n"}) {
    options.decoder_tuning = tuning;
    const auto fragment = simaai::neat::SimaDecode(options).backend_fragment(0);
    require_contains(fragment, "dec-ip-cnt=2", "compressed input override missing");
    require_contains(fragment, "num-buffers=4", "output override missing");
    require_not_contains(fragment, "decoder-tuning", "tuning must not be sent");
  }
  options.out_format = simaai::neat::FormatTag::I420;
  require_contains(simaai::neat::SimaDecode(options).backend_fragment(0), "zero-copy-output=false",
                   "I420 must select decoder conversion");
}

void check_h264_decode_raw_formats() {
  // One canonical format, any case, for the check, the fragment and output_spec.
  for (const auto* format : {"I420", "i420", "YUV420", "yuv420p", "YUV420P", "NV12", "nv12"}) {
    const simaai::neat::H264Decode decode(2, format, "", true);
    const bool i420 = std::string(format) != "NV12" && std::string(format) != "nv12";
    const std::string fragment = decode.backend_fragment(1);
    const auto spec = decode.output_spec(simaai::neat::OutputSpec{});
    require(decode.out_format() == (i420 ? "I420" : "NV12") && spec.format == decode.out_format() &&
                spec.layout == "Planar",
            std::string("H264Decode canonical format and output_spec for ") + format);
    if (i420) {
      require_contains(fragment, "dec-fmt=YUV420P", "H264Decode should map I420 to YUV420P");
      require_contains(fragment, "zero-copy-output=false", "I420 must select decoder conversion");
    } else {
      require_contains(fragment, "dec-fmt=NV12", "H264Decode NV12 must be sent");
      require_not_contains(fragment, "zero-copy-output", "NV12 keeps the plugin default");
    }
  }
  require_contains(simaai::neat::H264Decode(2, "i420", "", false).backend_fragment(1),
                   "format=I420", "H264Decode raw_output=false converts to the canonical I420");
  const std::vector<std::pair<std::string, std::string>> converted = {
      {"NV16", "NV16"}, {"nv16", "NV16"},   {"RGB", "RGB"},    {"rgb", "RGB"},
      {"BGR", "BGR"},   {"GRAY8", "GRAY8"}, {"gray", "GRAY8"}, {"YUYV", "YUY2"}};
  for (const auto& [format, caps_format] : converted) {
    require_neat_error([&] { simaai::neat::H264Decode decode(2, format, "", true); },
                       "misconfig.option_out_of_range",
                       "H264Decode: raw_output supports only NV12 or I420 (or YUV420, YUV420P)");
    const std::string converted_legacy =
        simaai::neat::H264Decode(2, format, "", false).backend_fragment(1);
    require_contains(converted_legacy, "format=" + caps_format + "\"",
                     "H264Decode raw_output=false converts to the canonical " + caps_format);
  }
}

void check_sima_decode_yuv420p_token() {
  for (const std::string token : {"YUV420P", "yuv420p"}) {
    simaai::neat::SimaDecodeOptions options;
    options.out_format = token;
    const simaai::neat::SimaDecode decode(options);
    const std::string fragment = decode.backend_fragment(1);
    require(options.out_format.tag == simaai::neat::FormatTag::I420 &&
                decode.output_spec(simaai::neat::OutputSpec{}).format == "I420",
            "SimaDecode out_format " + token + " must name I420");
    require_contains(fragment, "dec-fmt=YUV420P", "SimaDecode " + token + " must decode to I420");
    require_contains(fragment, "zero-copy-output=false", "SimaDecode " + token + " converts");
  }
}

void check_unknown_decoder_tuning_is_refused() {
  simaai::neat::SimaDecodeOptions options;
  options.decoder_tuning = "bogus_value";
  try {
    simaai::neat::SimaDecode decode(options);
  } catch (const simaai::neat::NeatError& e) {
    require(e.report().error_code == "misconfig.option_out_of_range",
            "unknown decoder_tuning must report misconfig.option_out_of_range");
    const std::string what = e.what();
    for (const auto* needle :
         {"decoder_tuning", "auto", "default", "low-memory", "throughput-low-latency"}) {
      require_contains(what, needle, "decoder_tuning refusal must name the field and presets");
    }
    require_not_contains(what, "bogus_value", "decoder_tuning refusal must not echo the value");
    return;
  }
  throw std::runtime_error("unknown decoder_tuning must be refused at construction");
}

// A refused option reaches the user through the shared contracts path, without the caller's value.
void check_refusals_do_not_echo_values() {
  const std::string secret = "rtsp://user:s3cr3t@host/stream";
  const std::string marker = "zz-marker-q7";
  const auto check = [&](const std::function<void()>& refuse, const std::string& label,
                         const std::string& value = "s3cr3t") {
    try {
      refuse();
    } catch (const simaai::neat::NeatError& e) {
      const std::string what = e.what();
      const std::string& note = e.report().repro_note;
      require(e.report().error_code == "misconfig.option_out_of_range",
              label + ": error_code must be misconfig.option_out_of_range");
      require(what == "[misconfig.option_out_of_range] " + note,
              label + ": what() must be the code followed by repro_note");
      for (const std::string* text : {&what, &note}) {
        require_not_contains(*text, value, label + ": must not echo the value");
        require_not_contains(*text, "s3cr3t", label + ": must not carry the credential");
      }
      return;
    }
    throw std::runtime_error(label + ": must be refused at construction");
  };
  check([&] { simaai::neat::H264Decode decode(2, secret, "", true); }, "H264Decode out_format",
        "rtsp://");
  check([&] { simaai::neat::H264Decode decode(2, marker, "", true); }, "H264Decode marker", marker);
  for (const int count : {101, 777, 1000, 4242}) {
    simaai::neat::SimaDecodeOptions num;
    num.num_buffers = count;
    check([&] { simaai::neat::SimaDecode decode(num); }, "SimaDecode num_buffers",
          std::to_string(count));
    simaai::neat::SimaDecodeOptions input;
    input.input_buffers = count;
    check([&] { simaai::neat::SimaDecode decode(input); }, "SimaDecode input_buffers",
          std::to_string(count));
    check([&] { simaai::neat::H264Decode decode(2, "NV12", "", true, "", -1, -1, -1, count); },
          "H264Decode num_buffers", std::to_string(count));
  }
  const std::string range = " must be in 2..100 or <= 0 (element default)";
  const auto refused_text = [&](const std::function<void()>& refuse, const std::string& expected) {
    try {
      refuse();
    } catch (const simaai::neat::NeatError& e) {
      require(std::string(e.what()) == "[misconfig.option_out_of_range] " + expected,
              "count 1 refusal text: " + std::string(e.what()));
      require(e.report().repro_note == expected, "count 1 refusal repro_note must be the text");
      return;
    }
    throw std::runtime_error("count 1 must be refused at construction");
  };
  simaai::neat::SimaDecodeOptions one_num;
  one_num.num_buffers = 1;
  refused_text([&] { simaai::neat::SimaDecode decode(one_num); },
               "SimaDecode: num_buffers" + range);
  simaai::neat::SimaDecodeOptions one_input;
  one_input.input_buffers = 1;
  refused_text([&] { simaai::neat::SimaDecode decode(one_input); },
               "SimaDecode: input_buffers" + range);
  refused_text([&] { simaai::neat::H264Decode decode(2, "NV12", "", true, "", -1, -1, -1, 1); },
               "H264Decode: num_buffers" + range);
  simaai::neat::SimaDecodeOptions tuning;
  tuning.decoder_tuning = marker;
  check([&] { simaai::neat::SimaDecode decode(tuning); }, "SimaDecode decoder_tuning", marker);
  simaai::neat::SimaDecodeOptions dpb;
  dpb.dpb_mode = marker;
  check([&] { simaai::neat::SimaDecode decode(dpb); }, "SimaDecode dpb_mode", marker);
  simaai::neat::SimaDecodeOptions sched;
  sched.sched = marker;
  check([&] { simaai::neat::SimaDecode decode(sched); }, "SimaDecode sched", marker);
}

void check_dpb_mode_option() {
  simaai::neat::SimaDecodeOptions options;
  require_not_contains(simaai::neat::SimaDecode(options).backend_fragment(0), "dpb-mode",
                       "unset dpb_mode must not be sent");
  const std::vector<std::pair<std::string, std::string>> cases = {
      {"normal", "dpb-mode=normal"},
      {"no-reordering", "dpb-mode=no-reordering"},
      {"No-Reordering", "dpb-mode=no-reordering"},
      {"NORMAL", "dpb-mode=normal"},
      {" no-reordering\n", "dpb-mode=no-reordering"},
      {"no_reordering", "dpb-mode=no-reordering"},
      {" No_Reordering\n", "dpb-mode=no-reordering"}};
  for (const auto& [value, expected] : cases) {
    options.dpb_mode = value;
    require_contains(simaai::neat::SimaDecode(options).backend_fragment(0), expected,
                     "dpb_mode '" + value + "' must emit the canonical property");
  }
  for (const char* bad : {"force", " ", "low-latency"}) {
    options.dpb_mode = bad;
    try {
      simaai::neat::SimaDecode decode(options);
    } catch (const simaai::neat::NeatError& e) {
      require(e.report().error_code == "misconfig.option_out_of_range",
              "unknown dpb_mode must report misconfig.option_out_of_range");
      const std::string what = e.what();
      require_contains(what, "dpb_mode", "dpb_mode refusal must name the field");
      require_not_contains(what, std::string("'") + bad + "'",
                           "dpb_mode refusal must not echo the value");
      continue;
    }
    throw std::runtime_error(std::string("unknown dpb_mode must be refused: '") + bad + "'");
  }
}

void check_decoder_tuning_maps_to_dpb_mode() {
  simaai::neat::SimaDecodeOptions options;
  const auto fragment = [&] { return simaai::neat::SimaDecode(options).backend_fragment(0); };
  for (const auto* tuning : {"throughput-low-latency", "Throughput_Low_Latency", "throughput",
                             "low-latency-throughput", " throughput-low-latency\n"}) {
    options.decoder_tuning = tuning;
    require_contains(fragment(), "dpb-mode=no-reordering",
                     std::string("decoder_tuning '") + tuning + "' must select no-reordering");
    require_not_contains(fragment(), "decoder-tuning", "tuning itself must not be sent");
  }
  for (const auto* tuning : {"auto", "default", "low-memory", "low_memory", "memory"}) {
    options.decoder_tuning = tuning;
    require_not_contains(fragment(), "dpb-mode",
                         std::string("decoder_tuning '") + tuning + "' must not select a dpb mode");
  }
  options.decoder_tuning = "throughput-low-latency";
  options.dpb_mode = "normal";
  require_contains(fragment(), "dpb-mode=normal", "an explicit dpb_mode must win over the preset");
  require_not_contains(fragment(), "no-reordering",
                       "an explicit dpb_mode must win over the preset");
  options.dpb_mode = "No-Reordering";
  require_contains(fragment(), "dpb-mode=no-reordering", "explicit no-reordering stays");
  options.dpb_mode = "force";
  try {
    simaai::neat::SimaDecode decode(options);
    throw std::runtime_error("invalid dpb_mode must still be refused with a valid preset");
  } catch (const simaai::neat::NeatError& e) {
    require(e.report().error_code == "misconfig.option_out_of_range",
            "invalid dpb_mode beside a preset must report misconfig.option_out_of_range");
  }
  options.dpb_mode.clear();
  options.decoder_tuning = "throughput-low-latency-x";
  try {
    simaai::neat::SimaDecode decode(options);
    throw std::runtime_error("invalid decoder_tuning must still be refused");
  } catch (const simaai::neat::NeatError& e) {
    require(e.report().error_code == "misconfig.option_out_of_range",
            "invalid decoder_tuning must report misconfig.option_out_of_range");
  }
}

void check_sched_option() {
  simaai::neat::SimaDecodeOptions options;
  require_not_contains(simaai::neat::SimaDecode(options).backend_fragment(0), "dec-sched",
                       "unset sched must not be sent");
  const std::vector<std::pair<std::string, std::string>> cases = {
      {"realtime", "dec-sched=realtime"},         {"non-realtime", "dec-sched=non-realtime"},
      {"non_realtime", "dec-sched=non-realtime"}, {"Non-Realtime", "dec-sched=non-realtime"},
      {"REALTIME", "dec-sched=realtime"},         {" realtime\n", "dec-sched=realtime"}};
  for (const auto& [value, expected] : cases) {
    options.sched = value;
    require_contains(simaai::neat::SimaDecode(options).backend_fragment(0), expected,
                     "sched '" + value + "' must emit the canonical property");
  }
  for (const char* bad : {"auto", "real-time", "nonrealtime", " ", "realtime2"}) {
    options.sched = bad;
    try {
      simaai::neat::SimaDecode decode(options);
    } catch (const simaai::neat::NeatError& e) {
      require(e.report().error_code == "misconfig.option_out_of_range",
              "unknown sched must report misconfig.option_out_of_range");
      const std::string what = e.what();
      require_contains(what, "sched", "sched refusal must name the field");
      require_not_contains(what, std::string("'") + bad + "'",
                           "sched refusal must not echo the value");
      continue;
    }
    throw std::runtime_error(std::string("unknown sched must be refused: '") + bad + "'");
  }
}

void check_invalid_options() {
  simaai::neat::SimaDecodeOptions invalid_codec;
  invalid_codec.type = static_cast<simaai::neat::SimaDecodeType>(999);
  require_throws_with(
      [&] {
        simaai::neat::SimaDecode decode(invalid_codec);
        (void)decode.backend_fragment(1);
      },
      "unsupported decode type", "invalid SimaDecode type");

  simaai::neat::SimaDecodeOptions unsupported_raw_format;
  for (const auto format :
       {simaai::neat::FormatTag::RGB, simaai::neat::FormatTag::BGR, simaai::neat::FormatTag::GRAY8,
        simaai::neat::FormatTag::YUYV, simaai::neat::FormatTag::NV16}) {
    unsupported_raw_format.out_format = format;
    require_neat_error(
        [&] { simaai::neat::SimaDecode decode(unsupported_raw_format); },
        "misconfig.option_out_of_range",
        "SimaDecode: raw_output supports only NV12 or I420 (or NV16 for JPEG/MJPEG); use "
        "raw_output=false to convert on the CPU (for a 4:2:2 JPEG or MJPEG stream that path "
        "accepts only I420)");
  }

  unsupported_raw_format.out_format = simaai::neat::FormatTag::RGB;
  unsupported_raw_format.raw_output = false;
  simaai::neat::SimaDecode converted(unsupported_raw_format);
  const std::string fragment = converted.backend_fragment(2);
  require_contains(fragment, "video/x-raw(memory:SystemMemory),format=RGB",
                   "raw_output=false should allow RGB through videoconvert");
  require(converted.output_spec({}).memory == "SystemMemory",
          "converted RGB output should advertise SystemMemory");

  unsupported_raw_format.out_format = simaai::neat::FormatTag::NV16;
  const simaai::neat::SimaDecode converted_nv16(unsupported_raw_format);
  const auto nv16_fragment = converted_nv16.backend_fragment(3);
  require_contains(nv16_fragment, "videoconvert", "NV16 requires explicit conversion");
  require_contains(nv16_fragment, "video/x-raw(memory:SystemMemory),format=NV16",
                   "converted NV16 output caps missing");
  require_not_contains(nv16_fragment, "dec-fmt=NV16", "native decoder must not claim NV16");
  const auto nv16_spec = converted_nv16.output_spec(encoded_h264_spec());
  require(nv16_spec.layout == "Planar" && nv16_spec.memory == "SystemMemory" &&
              nv16_spec.byte_size == 1280U * 720U * 2U,
          "converted NV16 output must advertise its planar 4:2:2 boundary");
}

// SOI, APP0 and a 3-component SOF0 with the given luma sampling (chroma 1x1), then SOS.
std::vector<std::uint8_t> jpeg_header(std::uint8_t luma_sampling) {
  return {0xff, 0xd8, 0xff, 0xe0, 0x00, 0x04, 0x00, 0x00, 0xff,          0xc0, 0x00,
          0x11, 0x08, 0x00, 0x10, 0x00, 0x10, 0x03, 0x01, luma_sampling, 0x00, 0x02,
          0x11, 0x01, 0x03, 0x11, 0x01, 0xff, 0xda, 0x00, 0x08};
}

void check_mjpeg_native_nv16() {
  simaai::neat::SimaDecodeOptions options;
  options.type = simaai::neat::SimaDecodeType::MJPEG;
  options.out_format = simaai::neat::FormatTag::NV16;
  options.dec_width = 1280;
  options.dec_height = 720;
  const simaai::neat::SimaDecode decode(options);
  const std::string fragment = decode.backend_fragment(4);
  require_contains(fragment, "dec-fmt=NV16", "MJPEG NV16 must use native decoder output");
  require_contains(fragment, "zero-copy-output=true", "MJPEG NV16 must stay zero-copy");
  require_not_contains(fragment, "videoconvert", "MJPEG NV16 must not convert");
  const auto spec = decode.output_spec({});
  require(spec.format == "NV16" && spec.memory == "SimaAI" && spec.byte_size == 1280U * 720U * 2U,
          "MJPEG NV16 output must advertise SimaAI 4:2:2 frames");
  // The copy path keeps develop's behaviour: decode to NV12, then convert, so 4:2:0 still works.
  options.raw_output = false;
  const std::string copied = simaai::neat::SimaDecode(options).backend_fragment(4);
  require_not_contains(copied, "dec-fmt=NV16",
                       "copy-path NV16 must not request NV16 from the codec");
  require_contains(copied, "format=NV16", "copy-path NV16 must convert after decoding");

  using simaai::neat::internal::jpeg_output_format;
  require(jpeg_output_format(jpeg_header(0x22)) == simaai::neat::FormatTag::NV12, "4:2:0 -> NV12");
  require(jpeg_output_format(jpeg_header(0x21)) == simaai::neat::FormatTag::NV16, "4:2:2 -> NV16");
  auto padded = jpeg_header(0x21); // 0xff fill bytes before APP0 and SOF0 are valid JPEG
  padded.insert(padded.begin() + 8, 0xff);
  padded.insert(padded.begin() + 2, {0xff, 0xff});
  require(jpeg_output_format(padded) == simaai::neat::FormatTag::NV16, "fill bytes before markers");
  auto standalone = jpeg_header(0x21); // TEM carries no length field
  standalone.insert(standalone.begin() + 2, {0xff, 0x01});
  require(jpeg_output_format(standalone) == simaai::neat::FormatTag::NV16,
          "standalone marker before SOF");
  require_throws_with([] { (void)jpeg_output_format(jpeg_header(0x11)); }, "only 4:2:0 and 4:2:2",
                      "4:4:4 JPEG");
  require_throws_with([] { (void)jpeg_output_format(std::vector<std::uint8_t>{0x00, 0x01}); },
                      "not a JPEG", "non-JPEG data");
  const std::vector<std::uint8_t> no_sof{0xff, 0xd8, 0xff, 0xda, 0x00, 0x08};
  require_throws_with([&] { (void)jpeg_output_format(no_sof); }, "no 3-component frame header",
                      "JPEG without frame header");
}

void check_h264_decode_wrapper_compatibility() {
  simaai::neat::H264Decode decode(2, "NV12", "legacy_decoder", true, "CVU", 1280, 720, 30, 6);
  const std::string fragment = decode.backend_fragment(6);
  require_contains(fragment, "neatdecoder name=legacy_decoder",
                   "H264Decode should still emit neatdecoder");
  require_contains(fragment, "sima-allocator-type=2", "H264Decode allocator option mismatch");
  require_contains(fragment, "op-buff-name=legacy_decoder",
                   "H264Decode buffer name option mismatch");
  require_contains(fragment, "dec-fmt=NV12", "H264Decode format option mismatch");
  require_contains(fragment, "next-element=CVU", "H264Decode next-element option mismatch");
  require_contains(fragment, "dec-width=1280", "H264Decode width option mismatch");
  require_contains(fragment, "dec-height=720", "H264Decode height option mismatch");
  require_contains(fragment, "dec-fps=30", "H264Decode fps option mismatch");
  require_contains(fragment, "num-buffers=6", "H264Decode pool option mismatch");
  require_element_names(decode.element_names(6), {"legacy_decoder"}, "H264Decode raw output");

  const simaai::neat::OutputSpec out = decode.output_spec(encoded_h264_spec());
  require(out.media_type == "video/x-raw", "H264Decode output media type mismatch");
  require(out.format == "NV12", "H264Decode output format mismatch");
  require(out.width == 1280 && out.height == 720,
          "H264Decode should preserve input shape in output spec");
  require(out.memory == "SimaAI", "H264Decode raw output should advertise SimaAI memory");

  for (const std::string wire_name : {"APU", "CVU"}) {
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
    const auto target =
        simaai::neat::next_cpu_domain_name(simaai::neat::next_cpu_domain_from_string(wire_name));
#pragma GCC diagnostic pop
    for (const bool raw_output : {true, false}) {
      const auto node = simaai::neat::nodes::H264Decode(2, "NV12", "", raw_output, target);
      require_contains(node->backend_fragment(6), "next-element=" + wire_name,
                       std::string("H264Decode ") + (raw_output ? "raw" : "converted") +
                           " output should translate " + target);
    }
  }
}

void check_h264_decode_yuy2_caps() {
  const simaai::neat::H264Decode decode(2, "YUY2", "", false);
  const std::string fragment = decode.backend_fragment(6);
  require_contains(fragment, "video/x-raw(memory:SystemMemory),format=YUY2",
                   "H264Decode YUY2 caps should use the GStreamer spelling");
  require_not_contains(fragment, "format=YUYV", "H264Decode caps should not name YUYV");
  require(decode.output_spec(encoded_h264_spec()).format == "YUYV",
          "H264Decode output spec should keep the canonical YUYV");
}

void check_sima_decode_yuy2_caps() {
  for (const std::string token : {"YUY2", "YUYV"}) {
    simaai::neat::SimaDecodeOptions options;
    options.out_format = token;
    options.raw_output = false;
    const simaai::neat::SimaDecode decode(options);
    const std::string fragment = decode.backend_fragment(6);
    require_contains(fragment, "format=YUY2", "SimaDecode caps should use the GStreamer spelling");
    require_not_contains(fragment, "format=YUYV", "SimaDecode caps should not name YUYV");
    require(decode.output_spec(encoded_h264_spec()).format == "YUYV",
            "SimaDecode output spec should keep the canonical YUYV");
    options.raw_output = true;
    require_neat_error([&] { simaai::neat::SimaDecode raw(options); },
                       "misconfig.option_out_of_range",
                       "SimaDecode: raw_output supports only NV12 or I420");
  }
}

} // namespace

int main() {
  try {
    check_deprecated_options_warn_once();
    check_pool_counts_refused_at_construction();
    check_default_h264_raw_output();
    check_avc_alias_uses_canonical_backend_name();
    check_h265_aliases_use_canonical_backend_name();
    check_jpeg_raw_output_options();
    check_mjpeg_system_memory_output();
    check_decoder_controls();
    check_h264_decode_raw_formats();
    check_sima_decode_yuv420p_token();
    check_unknown_decoder_tuning_is_refused();
    check_dpb_mode_option();
    check_decoder_tuning_maps_to_dpb_mode();
    check_sched_option();
    check_refusals_do_not_echo_values();
    check_invalid_options();
    check_mjpeg_native_nv16();
    check_h264_decode_wrapper_compatibility();
    check_h264_decode_yuy2_caps();
    check_sima_decode_yuy2_caps();

    std::cout << "[OK] unit_sima_decode_test passed\n";
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "[FAIL] " << e.what() << "\n";
    return 1;
  }
}
