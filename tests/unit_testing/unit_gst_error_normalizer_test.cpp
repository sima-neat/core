#ifndef SIMA_NEAT_INTERNAL
#define SIMA_NEAT_INTERNAL 1
#endif

#include "gst/GstBusWatch.h"
#include "gst/GstInit.h"
#include "nodes/common/EncodedCapsFixup.h"
#include "nodes/common/Queue.h"
#include "nodes/rtp/H264CapsFixup.h"
#include "pipeline/ErrorCodes.h"
#include "pipeline/NeatError.h"
#include "pipeline/gst/InputStreamInternal.h"
#include "pipeline/internal/Diagnostics.h"
#include "pipeline/internal/ErrorUtil.h"
#include "pipeline/internal/GstErrorNormalizer.h"
#include "pipeline/internal/GstDiagnosticsUtil.h"
#include "pipeline/graph/internal/GraphBuildInternal.h"
#include "pipeline/runtime/RunCore.h"
#include "test_main.h"
#include "test_utils.h"

#include <gst/app/gstappsrc.h>
#include <gst/base/gstbasetransform.h>
#include <gst/gst.h>

#include <atomic>
#include <chrono>
#include <cstdlib>
#include <functional>
#include <initializer_list>
#include <memory>
#include <optional>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace {

using simaai::neat::pipeline_internal::NormalizedDiagnostic;
using simaai::neat::pipeline_internal::RawGstError;

RawGstError raw_error(std::string factory, std::string domain, int code, std::string message) {
  RawGstError raw;
  raw.source_name = factory + "0";
  raw.factory_name = std::move(factory);
  raw.domain_name = std::move(domain);
  raw.code = code;
  raw.message = std::move(message);
  return raw;
}

void require_code(const NormalizedDiagnostic& diagnostic, const std::string& expected) {
  require(diagnostic.error_code == expected, "unexpected normalized error code: expected=" +
                                                 expected + " actual=" + diagnostic.error_code);
}

// drain_bus must keep ERROR messages: a drained error still has to surface through
// throw_if_bus_error.
void require_drain_keeps_bus_error() {
  using namespace simaai::neat;
  auto* pipeline = gst_pipeline_new("drain_error");
  auto diag = std::make_shared<DiagCtx>();
  GError* err = g_error_new_literal(GST_STREAM_ERROR, GST_STREAM_ERROR_FAILED, "drained failure");
  require(
      gst_element_post_message(pipeline, gst_message_new_error(GST_OBJECT(pipeline), err, "debug")),
      "posting bus error failed");
  g_error_free(err);
  pipeline_internal::drain_bus(pipeline, diag);
  bool threw = false;
  try {
    pipeline_internal::throw_if_bus_error(pipeline, diag, "drain_error_case");
  } catch (const NeatError&) {
    threw = true;
  }
  gst_object_unref(pipeline);
  require(threw, "drain_bus discarded a bus ERROR before throw_if_bus_error");
}

struct PipelineDeleter {
  void operator()(GstElement* pipeline) const {
    gst_element_set_state(pipeline, GST_STATE_NULL);
    gst_object_unref(pipeline);
  }
};
using PipelinePtr = std::unique_ptr<GstElement, PipelineDeleter>;

constexpr const char* kH264Caps =
    "video/x-h264,stream-format=byte-stream,alignment=au,width=64,height=64";

// Starts `launch`, pushes one buffer from each named appsrc and waits until the sinks have
// prerolled, so every caps event has passed the element that will report the error.
PipelinePtr run_until_prerolled(const std::string& launch,
                                std::initializer_list<const char*> sources = {"src"},
                                const std::function<void(GstElement*)>& before_start = {}) {
  GError* error = nullptr;
  PipelinePtr pipeline(gst_parse_launch(launch.c_str(), &error));
  const std::string parse_error = error ? error->message : "";
  if (error)
    g_error_free(error);
  require(pipeline != nullptr && parse_error.empty(),
          "could not create caps test pipeline: " + parse_error);
  if (before_start)
    before_start(pipeline.get());
  require(gst_element_set_state(pipeline.get(), GST_STATE_PLAYING) != GST_STATE_CHANGE_FAILURE,
          "could not start caps test pipeline: " + launch);
  for (const char* name : sources) {
    GstElement* source = gst_bin_get_by_name(GST_BIN(pipeline.get()), name);
    require(source != nullptr, std::string("missing appsrc ") + name);
    GstBuffer* buffer = gst_buffer_new_allocate(nullptr, 16, nullptr);
    GST_BUFFER_PTS(buffer) = 0;
    GstFlowReturn ret = GST_FLOW_ERROR;
    g_signal_emit_by_name(source, "push-buffer", buffer, &ret);
    gst_buffer_unref(buffer);
    gst_object_unref(source);
    require(ret == GST_FLOW_OK, std::string("could not push a buffer from ") + name);
  }
  GstState state = GST_STATE_NULL;
  require(gst_element_get_state(pipeline.get(), &state, nullptr, 30 * GST_SECOND) ==
                  GST_STATE_CHANGE_SUCCESS &&
              state == GST_STATE_PLAYING,
          "caps test pipeline did not preroll: " + launch);
  return pipeline;
}

// The error a decoder posts after it refused the caps offered on its sink pad.
GstMessage* caps_refusal_from(GstElement* pipeline, const char* element,
                              GstStructure* details = nullptr, const char* debug = "test") {
  GstElement* failing = gst_bin_get_by_name(GST_BIN(pipeline), element);
  require(failing != nullptr, std::string("missing element ") + element);
  GError* error =
      g_error_new_literal(GST_STREAM_ERROR, GST_STREAM_ERROR_FORMAT, "Caps negotiation failed");
  GstMessage* message =
      details ? gst_message_new_error_with_details(GST_OBJECT(failing), error, debug, details)
              : gst_message_new_error(GST_OBJECT(failing), error, debug);
  g_error_free(error);
  gst_object_unref(failing);
  return message;
}

simaai::neat::pipeline_internal::RawGstError parse_caps_refusal(GstElement* pipeline,
                                                                const char* element,
                                                                GstStructure* details = nullptr,
                                                                const char* debug = "test") {
  GstMessage* message = caps_refusal_from(pipeline, element, details, debug);
  auto raw = simaai::neat::pipeline_internal::parse_gst_error_message(message);
  gst_message_unref(message);
  return raw;
}

// A video decoder stand-in: it passes everything through, and the tests post its refusal.
typedef struct _NeatTestVideoDecoder {
  GstBaseTransform parent;
} NeatTestVideoDecoder;

typedef struct _NeatTestVideoDecoderClass {
  GstBaseTransformClass parent_class;
} NeatTestVideoDecoderClass;

G_DEFINE_TYPE(NeatTestVideoDecoder, neat_test_video_decoder, GST_TYPE_BASE_TRANSFORM)

GstStaticPadTemplate neat_test_decoder_sink =
    GST_STATIC_PAD_TEMPLATE("sink", GST_PAD_SINK, GST_PAD_ALWAYS, GST_STATIC_CAPS_ANY);
GstStaticPadTemplate neat_test_decoder_src =
    GST_STATIC_PAD_TEMPLATE("src", GST_PAD_SRC, GST_PAD_ALWAYS, GST_STATIC_CAPS_ANY);

void neat_test_video_decoder_class_init(NeatTestVideoDecoderClass* klass) {
  GstElementClass* element = GST_ELEMENT_CLASS(klass);
  gst_element_class_add_static_pad_template(element, &neat_test_decoder_sink);
  gst_element_class_add_static_pad_template(element, &neat_test_decoder_src);
  gst_element_class_set_static_metadata(element, "Test video decoder", "Codec/Decoder/Video",
                                        "Stand-in for a video decoder", "Neat tests");
}

void neat_test_video_decoder_init(NeatTestVideoDecoder* self) {
  gst_base_transform_set_passthrough(GST_BASE_TRANSFORM(self), TRUE);
}

constexpr const char* kTestDecoder = "neattestvideodecoder";

// `element` is the factory that refuses the caps: the decoder stand-in unless a test says so.
std::string caps_refusal_text(const std::string& upstream_caps,
                              const std::string& element = kTestDecoder) {
  PipelinePtr pipeline = run_until_prerolled("appsrc name=src format=time caps=\"" + upstream_caps +
                                             "\" ! " + element + " name=dec ! fakesink");
  auto diagnostic = simaai::neat::pipeline_internal::classify_gst_error(
      parse_caps_refusal(pipeline.get(), "dec"));
  require(diagnostic.error_code == simaai::neat::error_codes::kMediaCaps,
          "a refused caps event must keep the media-caps code: " + diagnostic.error_code);
  return simaai::neat::pipeline_internal::render_diagnostic_body(diagnostic, false);
}

// A caps error names the caps on the peer of the failing element's sink pad, and only an
// encoded stream that declares no frame rate gets the source_fps advice.
void require_upstream_caps_diagnostics() {
  using namespace simaai::neat;
  using namespace simaai::neat::pipeline_internal;
  constexpr const char* kAdvice = "The stream declares no frame rate";
  require(gst_element_register(nullptr, kTestDecoder, GST_RANK_NONE,
                               neat_test_video_decoder_get_type()),
          "could not register the test decoder");

  const std::string missing_rate = caps_refusal_text(std::string(kH264Caps) + ",framerate=0/1");
  require_contains(missing_rate, "Upstream caps: video/x-h264",
                   "a caps error should show the refused caps");
  require_contains(missing_rate, "framerate=(fraction)0/1",
                   "a caps error should show the refused frame rate");
  require_contains(missing_rate, kAdvice, "a missing frame rate should be named");
  require_contains(missing_rate, "source_fps", "a missing frame rate should name source_fps");
  require(missing_rate.find("Upstream caps") < missing_rate.find(kAdvice) &&
              missing_rate.find(kAdvice) <
                  missing_rate.find("Configure both stages to use compatible formats"),
          "the frame-rate advice should be the first action:\n" + missing_rate);

  // Only Neat's decoder is known to refuse 0/1, so only its refusal gets the definite advice.
  // Another decoder, or a missing field, may be refused for another reason: qualified advice.
  constexpr const char* kQualified = "If your decoder requires a frame rate";
  require_contains(missing_rate, kQualified,
                   "another decoder refusing 0/1 should get the qualified advice");
  {
    PipelinePtr pipeline =
        run_until_prerolled("appsrc name=src format=time caps=\"" + std::string(kH264Caps) +
                            ",framerate=0/1\" ! " + kTestDecoder + " name=dec ! fakesink");
    RawGstError raw = parse_caps_refusal(pipeline.get(), "dec");
    raw.factory_name = "neatdecoder";
    const std::string neat = render_diagnostic_body(classify_gst_error(raw), false);
    require_contains(neat, kAdvice, "the Neat decoder refusing 0/1 should be told the rate");
    require(neat.find(kQualified) == std::string::npos,
            "the Neat decoder refusing 0/1 should get the definite advice:\n" + neat);
  }
  for (const std::string& absent :
       {std::string(kH264Caps), std::string("video/x-h265,stream-format=byte-stream,"
                                            "alignment=au,width=64,height=64")}) {
    const std::string absent_rate = caps_refusal_text(absent);
    require_contains(absent_rate, kQualified, "an absent rate should get the qualified advice");
    require_contains(absent_rate, "source_fps", "an absent rate should still name source_fps");
  }

  // A JPEG stream from a demuxer says 0/1; a JPEG without the field may be a single image,
  // which a decoder takes without a rate.
  const std::string jpeg_stream = caps_refusal_text("image/jpeg,width=64,height=64,framerate=0/1");
  require_contains(jpeg_stream, kAdvice, "a JPEG stream without a rate should be named");
  const std::string jpeg_image = caps_refusal_text("image/jpeg,width=64,height=64");
  require_contains(jpeg_image, "Upstream caps: image/jpeg", "a single JPEG should show its caps");
  require(jpeg_image.find(kAdvice) == std::string::npos,
          "a single JPEG must not get the source_fps advice:\n" + jpeg_image);

  // Allowed names show only plain values: a buffer or an over-long string under an allowed
  // name stays out, and the whole fact keeps to 512 bytes.
  const std::string private_caps =
      caps_refusal_text("application/x-private,format=(buffer)5ec2e7,width=64", "identity");
  require_contains(private_caps, "Upstream caps: application/x-private, width=(int)64",
                   "plain fields of unknown media should still be shown");
  require(private_caps.find("5ec2e7") == std::string::npos,
          "a buffer under an allowed name must not be shown:\n" + private_caps);
  const std::string long_value(100, 'p');
  const std::string long_string = caps_refusal_text(
      std::string(kH264Caps) + ",profile=" + long_value + ",framerate=30/1", "identity");
  require(long_string.find(long_value.substr(0, 65)) == std::string::npos,
          "an over-long string must not be shown:\n" + long_string);
  std::string many_fields = "video/x-h264";
  for (const char* field : {"format", "stream-format", "alignment", "profile", "level",
                            "chroma-format", "colorimetry", "interlace-mode"})
    many_fields += std::string(",") + field + "=" + std::string(60, 'v');
  const std::string limited = caps_refusal_text(many_fields, "identity");
  const std::size_t fact = limited.find("Upstream caps: ");
  require(fact != std::string::npos, "the long caps fact is missing:\n" + limited);
  const std::size_t value_start = fact + std::string("Upstream caps: ").size();
  const std::size_t value_end = limited.find('\n', value_start);
  require(value_end - value_start <= 512 && limited.find("...<truncated>") != std::string::npos,
          "the caps fact must keep to 512 bytes with its truncation mark, got " +
              std::to_string(value_end - value_start));

  // Only negotiation fields are shown: no opaque codec_data and no unknown field such as a
  // key, and the rate stays visible however long the codec_data is.
  std::string codec_data;
  for (int i = 0; i < 2200; ++i)
    codec_data += "c0";
  const std::string long_caps = "video/x-h264,stream-format=avc,alignment=au,width=64,height=64,"
                                "srtp-key=(buffer)5ec2e75ec2e7,codec_data=(buffer)" +
                                codec_data;
  const std::string long_missing = caps_refusal_text(long_caps + ",framerate=0/1");
  require_contains(long_missing,
                   "Upstream caps: video/x-h264, stream-format=(string)avc, alignment=(string)au, "
                   "width=(int)64, height=(int)64, framerate=(fraction)0/1",
                   "the shown caps should keep the negotiation fields in a fixed order");
  require(long_missing.find("srtp-key") == std::string::npos &&
              long_missing.find("5ec2e7") == std::string::npos &&
              long_missing.find("codec_data") == std::string::npos &&
              long_missing.find("c0c0") == std::string::npos,
          "opaque or unknown caps fields must not be shown:\n" + long_missing);
  require_contains(long_missing, kAdvice, "a rate after a long codec_data should be found");
  const std::string long_present = caps_refusal_text(long_caps + ",framerate=30/1");
  require(long_present.find(kAdvice) == std::string::npos,
          "a rate after a long codec_data must not be taken for a missing one");

  // Only a video decoder needs the rate: another element refusing the same caps gets the
  // caps but not the advice.
  const std::string not_a_decoder =
      caps_refusal_text(std::string(kH264Caps) + ",framerate=0/1", "identity");
  require_contains(not_a_decoder, "Upstream caps: video/x-h264",
                   "a non-decoder refusal should still show the caps");
  require(not_a_decoder.find(kAdvice) == std::string::npos,
          "a non-decoder refusal must not get the source_fps advice:\n" + not_a_decoder);

  const std::string other_reason = caps_refusal_text(std::string(kH264Caps) + ",framerate=30/1");
  require_contains(other_reason, "Upstream caps: video/x-h264",
                   "a refusal for another reason should still show the caps");
  require(other_reason.find(kAdvice) == std::string::npos,
          "caps with a frame rate must not get the frame-rate advice:\n" + other_reason);

  const std::string raw_video =
      caps_refusal_text("video/x-raw,format=NV12,width=64,height=64,framerate=0/1");
  require_contains(raw_video, "Upstream caps: video/x-raw", "raw caps should still be shown");
  require(raw_video.find(kAdvice) == std::string::npos,
          "raw video must not get the encoded-stream advice:\n" + raw_video);

  {
    // The plugin's own caps detail wins over the caps read from the pad.
    PipelinePtr pipeline =
        run_until_prerolled("appsrc name=src format=time caps=\"" + std::string(kH264Caps) +
                            ",framerate=0/1\" ! identity name=dec ! fakesink");
    GstStructure* details = gst_structure_new("details", "upstream-caps", G_TYPE_STRING,
                                              "video/x-h264, width=(int)8", nullptr);
    const RawGstError raw = parse_caps_refusal(pipeline.get(), "dec", details);
    require(raw.details.at("upstream-caps") == "video/x-h264, width=(int)8",
            "the plugin's upstream-caps detail must be kept");
  }

  {
    // A decoder that reports the caps it refused is classified on those caps, given as caps
    // or as caps text, not on the pad's.
    PipelinePtr pipeline =
        run_until_prerolled("appsrc name=src format=time caps=\"" + std::string(kH264Caps) +
                            ",framerate=30/1\" ! " + kTestDecoder + " name=dec ! fakesink");
    const std::string no_rate = std::string(kH264Caps) + ",framerate=0/1";
    GstCaps* reported = gst_caps_from_string(no_rate.c_str());
    for (GstStructure* details :
         {gst_structure_new("details", "input-caps", G_TYPE_STRING, no_rate.c_str(), nullptr),
          gst_structure_new("details", "upstream-caps", GST_TYPE_CAPS, reported, nullptr)}) {
      const std::string text = render_diagnostic_body(
          classify_gst_error(parse_caps_refusal(pipeline.get(), "dec", details)), false);
      require_contains(text, kAdvice, "reported caps without a rate should get the advice");
    }
    gst_caps_unref(reported);
  }
  {
    PipelinePtr pipeline =
        run_until_prerolled("appsrc name=src format=time caps=\"" + std::string(kH264Caps) +
                            ",framerate=0/1\" ! " + kTestDecoder + " name=dec ! fakesink");
    const std::string with_rate = std::string(kH264Caps) + ",framerate=30/1";
    const std::string text = render_diagnostic_body(
        classify_gst_error(parse_caps_refusal(
            pipeline.get(), "dec",
            gst_structure_new("details", "input-caps", G_TYPE_STRING, with_rate.c_str(), nullptr))),
        false);
    require(text.find(kAdvice) == std::string::npos,
            "reported caps with a rate must not get the advice:\n" + text);

    // Caps named only in the debug text come after the pad: a stale 30/1 there must not hide
    // the 0/1 the pad offers.
    const std::string debug = "input_caps='" + with_rate + "'";
    const std::string from_debug = render_diagnostic_body(
        classify_gst_error(parse_caps_refusal(pipeline.get(), "dec", nullptr, debug.c_str())),
        false);
    require_contains(from_debug, "framerate=(fraction)0/1",
                     "the pad's caps should be shown over caps in the debug text");
    require_contains(from_debug, kAdvice, "the pad's 0/1 should decide over the debug text");
  }

  {
    // An element with two sink pads has no single upstream: no caps and no advice.
    PipelinePtr pipeline = run_until_prerolled(
        "funnel name=dec ! fakesink appsrc name=a format=time caps=\"" + std::string(kH264Caps) +
            ",framerate=0/1\" ! dec. appsrc name=b format=time caps=\"" + std::string(kH264Caps) +
            ",framerate=0/1\" ! dec.",
        {"a", "b"});
    const NormalizedDiagnostic diagnostic =
        classify_gst_error(parse_caps_refusal(pipeline.get(), "dec"));
    const std::string text = render_diagnostic_body(diagnostic, false);
    require(text.find("Upstream caps") == std::string::npos &&
                text.find(kAdvice) == std::string::npos,
            "an element with two sink pads must give neither caps nor advice:\n" + text);
  }

  {
    // Graph::build and a later pull drain the bus with the same functions; both carry the fact.
    PipelinePtr pipeline = run_until_prerolled(
        "appsrc name=src format=time caps=\"" + std::string(kH264Caps) + ",framerate=0/1\" ! " +
        kTestDecoder + " name=dec ! appsink name=sink sync=false");
    auto diag = std::make_shared<DiagCtx>();
    GstElement* sink = gst_bin_get_by_name(GST_BIN(pipeline.get()), "sink");
    require(sink != nullptr, "missing appsink");
    auto first = try_pull_sample_sliced(pipeline.get(), sink, 0, diag, "caps_pull");
    require(first.has_value() && *first != nullptr, "the prerolled sample should be pulled");
    gst_sample_unref(*first);
    for (const char* where : {"caps_build", "caps_pull"}) {
      require(gst_element_post_message(pipeline.get(), caps_refusal_from(pipeline.get(), "dec")),
              "posting the caps refusal failed");
      std::string what;
      try {
        if (std::string(where) == "caps_build")
          throw_if_bus_error(pipeline.get(), diag, where);
        else
          (void)try_pull_sample_sliced(pipeline.get(), sink, 0, diag, where);
      } catch (const NeatError& e) {
        what = e.what();
      }
      require_contains(what, "Upstream caps: video/x-h264", std::string(where) + " lost the caps");
      require_contains(what, kAdvice, std::string(where) + " lost the frame-rate advice");
    }
    gst_object_unref(sink);
  }
}

// Without queues the fixup's own src pad feeds the decoder. Once a fixup applied its rate,
// the decoder receives the repaired caps once, and a refusal for another reason shows them
// without telling the customer to set source_fps.
std::atomic<int> g_decoder_caps_events{0};

void count_decoder_caps_events(GstElement* pipeline) {
  GstElement* dec = gst_bin_get_by_name(GST_BIN(pipeline), "dec");
  GstPad* pad = gst_element_get_static_pad(dec, "sink");
  gst_pad_add_probe(
      pad, GST_PAD_PROBE_TYPE_EVENT_DOWNSTREAM,
      +[](GstPad*, GstPadProbeInfo* info, gpointer) {
        if (GST_EVENT_TYPE(GST_PAD_PROBE_INFO_EVENT(info)) == GST_EVENT_CAPS)
          g_decoder_caps_events.fetch_add(1);
        return GST_PAD_PROBE_OK;
      },
      nullptr, nullptr);
  gst_object_unref(pad);
  gst_object_unref(dec);
}

void require_repaired_rate_gets_no_advice(const char* fixup_element,
                                          void (*attach_fixup)(GstElement*)) {
  using namespace simaai::neat::pipeline_internal;
  g_decoder_caps_events.store(0);
  PipelinePtr pipeline =
      run_until_prerolled("appsrc name=src format=time caps=\"" + std::string(kH264Caps) +
                              ",framerate=0/1\" ! identity name=" + fixup_element + " ! " +
                              kTestDecoder + " name=dec ! fakesink",
                          {"src"}, [attach_fixup](GstElement* p) {
                            attach_fixup(p);
                            count_decoder_caps_events(p);
                          });
  require(g_decoder_caps_events.load() == 1,
          std::string(fixup_element) + ": the repaired caps should reach the decoder once, got " +
              std::to_string(g_decoder_caps_events.load()));
  const std::string text =
      render_diagnostic_body(classify_gst_error(parse_caps_refusal(pipeline.get(), "dec")), false);
  require_contains(text, "framerate=(fraction)30/1",
                   std::string(fixup_element) +
                       ": the caps error should show the rate the decoder was offered:\n" + text);
  require(text.find("The stream declares no frame rate") == std::string::npos,
          std::string(fixup_element) + ": a repaired rate must not get the advice:\n" + text);
}

void attach_encoded_fixup(GstElement* pipeline) {
  using namespace simaai::neat;
  session_build_attach_encoded_caps_fixups(
      pipeline, {nodes::Queue(), nodes::EncodedCapsFixup({"video/x-h264", 30})}, {});
}

void attach_h264_fixup(GstElement* pipeline) {
  using namespace simaai::neat;
  session_build_attach_h264_caps_fixups(pipeline,
                                        {nodes::Queue(), nodes::H264CapsFixup(30, 64, 64)}, {});
}

} // namespace

constexpr const char* kPoolShortfallWarning =
    "num-buffers=8 is below the decoder's recommended 22 for this 1280x720 stream; a smaller "
    "zero-copy pool can stop output without an error. Unset num-buffers to use the recommendation.";
// The plugin's second wording, for a count below the decoder's minimum.
constexpr const char* kPoolBelowMinimumWarning =
    "num-buffers=4 is below the decoder minimum 9 for this 1280x720 stream; decoding continues "
    "with 4 output buffers but may stall with no error. Use at least 9, or unset num-buffers to "
    "use the recommended 22.";

// The counters decoder_accepted_input() reads from neatdecoder, on a pad-less stand-in element.
struct StandInDecoder {
  GstElement parent;
  guint64 counts[2]; // copy-count, passthrough-count
  gint num_buffers;
};
struct StandInDecoderClass {
  GstElementClass parent_class;
};
G_DEFINE_TYPE(StandInDecoder, stand_in_decoder, GST_TYPE_ELEMENT)

enum { kCopyCount = 1, kPassthroughCount, kNumBuffers };

static void stand_in_decoder_set_property(GObject* object, guint id, const GValue* value,
                                          GParamSpec*) {
  auto* self = reinterpret_cast<StandInDecoder*>(object);
  if (id == kNumBuffers)
    self->num_buffers = g_value_get_int(value);
  else
    self->counts[id - kCopyCount] = g_value_get_uint64(value);
}

static void stand_in_decoder_get_property(GObject* object, guint id, GValue* value, GParamSpec*) {
  auto* self = reinterpret_cast<StandInDecoder*>(object);
  if (id == kNumBuffers)
    g_value_set_int(value, self->num_buffers);
  else
    g_value_set_uint64(value, self->counts[id - kCopyCount]);
}

static void stand_in_decoder_class_init(StandInDecoderClass* klass) {
  GObjectClass* object = G_OBJECT_CLASS(klass);
  object->set_property = stand_in_decoder_set_property;
  object->get_property = stand_in_decoder_get_property;
  g_object_class_install_property(
      object, kCopyCount,
      g_param_spec_uint64("copy-count", "", "", 0, G_MAXUINT64, 0, G_PARAM_READWRITE));
  g_object_class_install_property(
      object, kPassthroughCount,
      g_param_spec_uint64("passthrough-count", "", "", 0, G_MAXUINT64, 0, G_PARAM_READWRITE));
  g_object_class_install_property(
      object, kNumBuffers, g_param_spec_int("num-buffers", "", "", -1, 64, -1, G_PARAM_READWRITE));
}

static void stand_in_decoder_init(StandInDecoder*) {}

// A healthy appsrc -> appsink stream with the stand-in decoder beside it (no parse_launch). The
// stand-in posts the decoder's warning and reports accepted frames against a pool of eight.
struct ShortfallFixture {
  static constexpr gsize kFrameBytes = 64 * 48 * 3;
  GstElement* pipeline = nullptr;
  GstElement* appsrc = nullptr;
  GstElement* appsink = nullptr;
  GstElement* decoder = nullptr;
  std::atomic<int> pushed{0};
  std::atomic<int> freed{0};

  ShortfallFixture(const char* where, guint64 copied, guint64 passed_through) {
    pipeline = gst_pipeline_new(where);
    appsrc = gst_element_factory_make("appsrc", "src");
    appsink = gst_element_factory_make("appsink", "sink");
    decoder = GST_ELEMENT(g_object_new(stand_in_decoder_get_type(), "name", "n9_decoder",
                                       "copy-count", copied, "passthrough-count", passed_through,
                                       "num-buffers", 8, nullptr));
    require(pipeline && appsrc && appsink && decoder,
            std::string(where) + ": failed to create the fixture elements");
    GstCaps* caps =
        gst_caps_from_string("video/x-raw,format=RGB,width=64,height=48,framerate=30/1");
    g_object_set(appsrc, "is-live", TRUE, "format", GST_FORMAT_TIME, "do-timestamp", TRUE, "caps",
                 caps, nullptr);
    gst_caps_unref(caps);
    g_object_set(appsink, "sync", FALSE, "enable-last-sample", FALSE, nullptr);
    gst_bin_add_many(GST_BIN(pipeline), appsrc, appsink, decoder, nullptr);
    require(gst_element_link(appsrc, appsink), std::string(where) + ": failed to link fixture");
    gst_object_ref(appsrc);
    gst_object_ref(appsink);
    gst_object_ref(decoder);
    require(gst_element_set_state(pipeline, GST_STATE_PLAYING) != GST_STATE_CHANGE_FAILURE,
            std::string(where) + ": fixture did not start");
  }

  // The warning neatdecoder posts for an explicit count below the recommendation.
  void post_warning(const char* text = kPoolShortfallWarning) const {
    GError* warn = g_error_new_literal(GST_RESOURCE_ERROR, GST_RESOURCE_ERROR_SETTINGS, text);
    require(gst_element_post_message(
                decoder, gst_message_new_warning(GST_OBJECT(decoder), warn,
                                                 "policy=explicit count=8 recommended=22")),
            "posting the decoder warning failed");
    g_error_free(warn);
  }

  // One frame of the healthy stream. `freed` counts the frames that were released again.
  void push_frame() {
    GstBuffer* buffer = gst_buffer_new_allocate(nullptr, kFrameBytes, nullptr);
    gst_buffer_memset(buffer, 0, 0, kFrameBytes);
    gst_mini_object_weak_ref(
        GST_MINI_OBJECT(buffer),
        +[](gpointer counter, GstMiniObject*) {
          static_cast<std::atomic<int>*>(counter)->fetch_add(1);
        },
        &freed);
    pushed.fetch_add(1);
    require(gst_app_src_push_buffer(GST_APP_SRC(appsrc), buffer) == GST_FLOW_OK,
            "pushing a frame failed");
  }

  // Stops the stream, since appsink keeps the last frame it handed out until then. True once no
  // pushed frame is still held, by a leaked sample for one.
  bool frames_released() const {
    gst_element_set_state(pipeline, GST_STATE_NULL);
    for (int i = 0; i < 100 && freed.load() != pushed.load(); ++i)
      std::this_thread::sleep_for(std::chrono::milliseconds(20));
    return freed.load() == pushed.load();
  }

  ~ShortfallFixture() {
    if (pipeline)
      gst_element_set_state(pipeline, GST_STATE_NULL);
    if (appsrc)
      gst_object_unref(appsrc);
    if (appsink)
      gst_object_unref(appsink);
    if (decoder)
      gst_object_unref(decoder);
    if (pipeline)
      gst_object_unref(pipeline);
  }
};

// #1562: each guard of the stall check on its own, with a stand-in that reports neatdecoder's
// counters. The escalation against the real decoder runs in the DevKit pytest.
void require_decoder_pool_shortfall_escalation() {
  using namespace simaai::neat;
  auto diag = std::make_shared<DiagCtx>();
  const auto pull = [&](const ShortfallFixture& fixture, int timeout_ms, const char* where) {
    return pipeline_internal::try_pull_sample_sliced(fixture.pipeline, fixture.appsink, timeout_ms,
                                                     diag, where);
  };
  {
    // No accepted input, like a live source still waiting for an IDR: the warning stays a warning.
    ShortfallFixture fixture("shortfall_no_input", 0, 0);
    fixture.post_warning();
    require(!pull(fixture, 1500, "shortfall_no_input").has_value(),
            "a shortfall warning with no accepted input must stay a warning");
  }
  for (const char* warning : {kPoolShortfallWarning, kPoolBelowMinimumWarning}) {
    // A pool's worth accepted and nothing output for the window: the pull fails, once. Either
    // wording of the warning starts the window.
    ShortfallFixture fixture("shortfall_stalled", 5, 3);
    fixture.post_warning(warning);
    require_neat_error([&] { (void)pull(fixture, 1500, "shortfall_stalled"); },
                       error_codes::kOptionOutOfRange, "num_buffers");
    require(!pull(fixture, 600, "shortfall_reported").has_value(),
            "the stall must be reported once per pipeline");
  }
  {
    // A run without an Output never pulls: it only polls the bus, like the sink segment watch.
    ShortfallFixture fixture("shortfall_no_output", 5, 3);
    fixture.post_warning();
    pipeline_internal::throw_if_bus_error(fixture.pipeline, diag, "shortfall_no_output");
    std::this_thread::sleep_for(std::chrono::milliseconds(400));
    require_neat_error(
        [&] {
          pipeline_internal::throw_if_bus_error(fixture.pipeline, diag, "shortfall_no_output");
        },
        error_codes::kOptionOutOfRange, "num_buffers");
  }
  {
    // A source-built run without an Output only observes its bus, as the sink watches do.
    ShortfallFixture fixture("shortfall_observed", 5, 3);
    const auto observer = pipeline_internal::BusErrorObserver::attach(fixture.pipeline);
    require(observer != nullptr, "the observer must attach to the fixture's bus");
    fixture.post_warning();
    observer->throw_if_error(diag, "shortfall_observed");
    std::this_thread::sleep_for(std::chrono::milliseconds(400));
    require_neat_error([&] { observer->throw_if_error(diag, "shortfall_observed"); },
                       error_codes::kOptionOutOfRange, "num_buffers");
  }
  for (const bool output_follows : {true, false}) {
    // A slow producer: the window has passed since the warning with 7 of the pool's 8 frames in.
    // The eighth starts the window, so only a full window without output after it is a stall.
    ShortfallFixture fixture("shortfall_slow_input", 4, 3);
    fixture.post_warning();
    require(!pull(fixture, 0, "shortfall_slow_input").has_value() && // reads the warning
                !pull(fixture, 420, "shortfall_slow_input").has_value(),
            "fewer accepted frames than num_buffers must stay a warning");
    g_object_set(fixture.decoder, "copy-count", guint64{5}, nullptr);
    require(!pull(fixture, 0, "shortfall_slow_input").has_value(),
            "the frame that fills the pool must start the stall window, not end it");
    if (output_follows) {
      pipeline_internal::note_decoder_output(fixture.decoder);
      require(!pull(fixture, 600, "shortfall_slow_input").has_value(),
              "output after the delayed frame must not be failed");
    } else {
      require_neat_error([&] { (void)pull(fixture, 1500, "shortfall_slow_input"); },
                         error_codes::kOptionOutOfRange, "num_buffers");
    }
  }
  // The same counts with a decoded frame, before or after the warning, stay quiet. Only the
  // output guard separates these from the failure above.
  for (const bool output_first : {true, false}) {
    ShortfallFixture fixture("shortfall_output", 5, 3);
    if (output_first)
      pipeline_internal::note_decoder_output(fixture.decoder);
    fixture.post_warning();
    require(!pull(fixture, 100, "shortfall_warned").has_value(),
            "the warning alone must not fail the pull");
    pipeline_internal::note_decoder_output(fixture.decoder);
    require(!pull(fixture, 1000, "shortfall_output").has_value(),
            "a decoder that output a frame must not be failed");
  }
  {
    // A healthy stream keeps every pull successful, so the stall of a second decoder has to be
    // found on the delivery path. The failing pull releases the sample it took.
    ShortfallFixture fixture("shortfall_delivering", 5, 3);
    fixture.post_warning();
    bool failed = false;
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(3);
    while (!failed && std::chrono::steady_clock::now() < deadline) {
      fixture.push_frame();
      try {
        auto sample = pull(fixture, 1000, "shortfall_delivering");
        require(sample.has_value() && *sample, "the healthy stream must keep delivering");
        gst_sample_unref(*sample);
      } catch (const NeatError& error) {
        require(error.report().error_code == error_codes::kOptionOutOfRange,
                std::string("unexpected error behind a delivering stream: ") + error.what());
        failed = true;
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }
    require(failed, "a stall behind a delivering stream must fail a successful pull");
    require(fixture.frames_released(), "the failing pull must release the sample it took");
  }
  {
    // The same through the appsink callbacks, where the worker takes samples from its own queue
    // and never polls the appsink.
    require(inputstream_use_appsink_callbacks_enabled(),
            "the callback case needs SIMA_INPUTSTREAM_USE_APPSINK_CALLBACKS");
    ShortfallFixture fixture("shortfall_callbacks", 5, 3);
    fixture.post_warning();
    SampleSpec spec;
    spec.kind = SampleMediaKind::Encoded;
    spec.caps_string = "application/octet-stream";
    spec.caps_key = capkey_from_spec(spec);
    InputStreamOptions options;
    options.timeout_ms = 500;
    options.worker_poll_ms = 500; // frames arrive first, so delivery raises the stall
    options.appsink_drop = true;
    options.appsink_max_buffers = 1;
    options.copy_output = false;
    std::atomic<int> delivered{0};
    std::optional<PullError> error;
    {
      InputStream stream = InputStream::create(
          GST_ELEMENT(gst_object_ref(fixture.pipeline)), nullptr,
          GST_ELEMENT(gst_object_ref(fixture.appsink)), spec, InputOptions{}, options, {}, nullptr);
      stream.start([&](Sample) { delivered.fetch_add(1); });
      const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(3);
      while (stream.last_error().empty() && std::chrono::steady_clock::now() < deadline) {
        fixture.push_frame();
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
      }
      error = stream.last_error_detail();
      stream.close();
    }
    require(error.has_value() && error->code == error_codes::kOptionOutOfRange,
            "a stall behind a delivering stream must fail the callback worker: " +
                (error ? error->message : std::string("no error")));
    require(delivered.load() > 0, "the healthy stream must deliver before the stall is raised");
    require(fixture.frames_released(), "the failing worker must release the sample it took");
  }
}

// Two bus errors of equal priority are reported in posting order, the failing stage first, even
// when a delivering stream reads the bus several times before the empty poll.
void require_delivery_keeps_bus_error_order() {
  using namespace simaai::neat;
  auto diag = std::make_shared<DiagCtx>();
  ShortfallFixture fixture("bus_error_order", 0, 0);
  const auto deliver = [&] {
    fixture.push_frame();
    const auto sample = pipeline_internal::try_pull_sample_sliced(fixture.pipeline, fixture.appsink,
                                                                  1000, diag, "bus_error_order");
    require(sample.has_value() && *sample, "pending errors must not hold back a delivered frame");
    gst_sample_unref(*sample);
  };
  deliver(); // The stream is running before anything fails.
  for (GstElement* failing : {fixture.decoder, fixture.appsrc}) {
    GError* err = g_error_new_literal(GST_STREAM_ERROR, GST_STREAM_ERROR_FAILED, "stage failure");
    require(
        gst_element_post_message(failing, gst_message_new_error(GST_OBJECT(failing), err, "debug")),
        "posting a bus error failed");
    g_error_free(err);
  }
  // Far enough apart for the delivery check to read the bus on each of the three frames.
  for (int i = 0; i < 3; ++i) {
    std::this_thread::sleep_for(std::chrono::milliseconds(250));
    deliver();
  }
  std::string reported;
  try {
    (void)pipeline_internal::try_pull_sample_sliced(fixture.pipeline, fixture.appsink, 1000, diag,
                                                    "bus_error_order");
  } catch (const NeatError& error) {
    reported = error.what();
  }
  require(reported.find("Stage: n9_decoder") != std::string::npos,
          "the first of two pending errors must stay the one reported: " + reported);
}

RUN_TEST(
    "unit_gst_error_normalizer_test", ([] {
      using namespace simaai::neat;
      using namespace simaai::neat::pipeline_internal;

      // Both are read once per process: a short stall window, and the appsink callbacks the
      // delivery case below runs through.
      setenv("SIMA_DECODER_POOL_STALL_MS", "300", 1);
      setenv("SIMA_INPUTSTREAM_USE_APPSINK_CALLBACKS", "1", 1);
      // The caps checks below run real pipelines and need the plugin paths Neat sets up.
      gst_init_once();

      require_drain_keeps_bus_error();
      require_upstream_caps_diagnostics();
      require_repaired_rate_gets_no_advice("n1_encoded_capsfix", attach_encoded_fixup);
      require_repaired_rate_gets_no_advice("n1_h264_capsfix", attach_h264_fixup);
      require_decoder_pool_shortfall_escalation();
      require_delivery_keeps_bus_error_order();

      for (const char* warning : {kPoolShortfallWarning, kPoolBelowMinimumWarning}) {
        // #1562: the decoder's num-buffers shortfall, in both of the plugin's wordings.
        const NormalizedDiagnostic diagnostic = classify_gst_error(raw_error(
            "neatdecoder", "gst-resource-error-quark", GST_RESOURCE_ERROR_SETTINGS, warning));
        require_code(diagnostic, error_codes::kOptionOutOfRange);
        require(diagnostic.diagnostic_id == kDecoderOutputPoolBelowRecommendationId,
                "decoder pool shortfall must use its own diagnostic id");
        const auto text = render_diagnostic_body(diagnostic, false);
        require_contains(text, "num_buffers", "shortfall diagnostic must name the Neat option");
        require_contains(text, "22", "shortfall diagnostic must carry the needed count");
        require_contains(text, "1280x720", "shortfall diagnostic must carry the stream size");
      }

      // The plugin wire record and cold graph preparation use the same canonical
      // fields. Human prose must not affect classification or erase the cause.
      for (const auto& [category, expected] :
           {std::pair{"invalid_request", error_codes::kKernelRequest},
            std::pair{"unsupported_implementation", error_codes::kKernelUnsupported},
            std::pair{"unsupported_target", error_codes::kKernelUnsupported},
            std::pair{"invalid_binding", error_codes::kKernelBinding},
            std::pair{"resource_busy", error_codes::kRuntimeElementFailed},
            std::pair{"dependency_failed", error_codes::kKernelDependency},
            std::pair{"execution_failed", error_codes::kAcceleratorExecutionFailed},
            std::pair{"retirement_unknown", error_codes::kAcceleratorExecutionFailed},
            std::pair{"timeout", error_codes::kOutputTimeout}}) {
        auto* source = gst_pipeline_new("kernel_stage");
        auto* error = g_error_new_literal(GST_STREAM_ERROR, GST_STREAM_ERROR_FAILED,
                                          "Human wording may change");
        auto* details = gst_structure_new(
            "simaai-neat-error", "neat-schema-version", G_TYPE_UINT, 1U, "neat-diagnostic-id",
            G_TYPE_STRING, "neatkernelrunner.failure", "runtime-category", G_TYPE_STRING, category,
            "runtime-phase", G_TYPE_STRING, "semantic_validation", "runtime-field", G_TYPE_STRING,
            "outputs[0].shape", "kernel-rule", G_TYPE_STRING, "cast.output_shape", "kernel-code",
            G_TYPE_INT, 3, nullptr);
        auto* message =
            gst_message_new_error_with_details(GST_OBJECT(source), error, nullptr, details);
        auto diagnostic = classify_gst_error(parse_gst_error_message(message));
        require_code(diagnostic, expected);
        require(diagnostic.raw.details.at("kernel-rule") == "cast.output_shape" &&
                    diagnostic.raw.details.at("kernel-code") == "3" &&
                    diagnostic.raw.details.at("runtime-category") == category,
                "canonical Runtime cause was lost at the Core boundary");
        if (std::string_view(category) == "retirement_unknown") {
          const auto text = render_diagnostic_body(diagnostic, false);
          require_contains(text, "Retain affected buffers",
                           "uncertain DMA requires retention guidance");
          require_contains(text, "hardware quiescence",
                           "uncertain DMA must not suggest ordinary retry");
        }
        gst_message_unref(message);
        g_error_free(error);
        gst_object_unref(source);
      }

      for (const auto* category : {"invalid_request", "invalid_binding"}) {
        auto raw = raw_error("neatkernelrunner", "gst-stream-error-quark", GST_STREAM_ERROR_FAILED,
                             "inputs[0]: physical carrier does not cover the requested span; "
                             "source=rtsp://user:binding-secret@example.test/camera");
        raw.details["neat-diagnostic-id"] = "neatkernelrunner.failure";
        raw.details["runtime-category"] = category;
        raw.details["runtime-phase"] = "binding";
        raw.details["runtime-field"] = "inputs[0]";
        raw.debug = "private-debug-only-marker";
        const auto diagnostic = classify_gst_error(std::move(raw));
        require_code(diagnostic, std::string_view(category) == "invalid_binding"
                                     ? error_codes::kKernelBinding
                                     : error_codes::kKernelRequest);
        const auto text = render_diagnostic_body(diagnostic, false);
        require_contains(text,
                         "Reason: inputs[0]: physical carrier does not cover the requested span",
                         "default reports must preserve the actionable kernel binding cause");
        require(text.find("binding-secret") == std::string::npos &&
                    text.find("private-debug-only-marker") == std::string::npos,
                "default kernel reasons must redact credentials without exposing debug details");
        require_contains(render_diagnostic_body(diagnostic, true), "private-debug-only-marker",
                         "verbose reports must retain the separate technical diagnostic");
      }

      {
        auto raw = raw_error("neatkernelrunner", "gst-stream-error-quark", GST_STREAM_ERROR_FAILED,
                             "storage.hardware: EV74 requires admitted CMA memory");
        raw.details["neat-diagnostic-id"] = "neatkernelrunner.failure";
        raw.details["runtime-category"] = "invalid_binding";
        raw.details["runtime-field"] = "storage.hardware";
        const auto diagnostic = classify_gst_error(std::move(raw));
        require_code(diagnostic, error_codes::kKernelBinding);
        const auto text = render_diagnostic_body(diagnostic, false);
        require_contains(text, "tensor.dsp()", "missing explicit transfer guidance");
        require_contains(text, "OutputOptions.placement to DSP",
                         "missing producer allocation guidance");
        require_contains(text, "Copy the input", "transfer guidance must disclose the copy");
      }

      {
        auto raw = raw_error("neatkernelrunner", "gst-stream-error-quark", GST_STREAM_ERROR_FAILED,
                             "span mismatch: " + std::string(17000, 'x') + " password=late-secret");
        raw.details["neat-diagnostic-id"] = "neatkernelrunner.failure";
        raw.details["runtime-category"] = "invalid_binding";
        const auto diagnostic = classify_gst_error(std::move(raw));
        bool found_reason = false;
        for (const auto& fact : diagnostic.facts) {
          if (fact.label != "Reason")
            continue;
          found_reason = true;
          require(fact.value.size() <= 16384U + std::string("...<truncated>").size() &&
                      fact.value.ends_with("...<truncated>") &&
                      fact.value.find("late-secret") == std::string::npos,
                  "kernel binding reasons must use bounded credential-safe diagnostic text");
        }
        require(found_reason, "a long binding reason must remain available, not be discarded");
      }

      // Memory admission is not a bad binding, running-device failure or pool
      // starvation. Match the provider's structured rule, never human wording.
      for (const auto* field : {"output.pool", "workspace.pool", "constant"}) {
        auto raw = raw_error("neatkernelrunner", "gst-stream-error-quark", GST_STREAM_ERROR_FAILED,
                             "DMA_HEAP_IOCTL_ALLOC: Cannot allocate memory; errno=12 "
                             "bytes=10973184 count=258; source=rtsp://user:alloc-secret@host/path");
        raw.details["neat-diagnostic-id"] = "neatkernelrunner.failure";
        raw.details["runtime-category"] = "execution_failed";
        raw.details["runtime-phase"] = "implementation_admission";
        raw.details["runtime-field"] = field;
        raw.details["kernel-rule"] = "memory.allocation_failed";
        const auto diagnostic = classify_gst_error(raw);
        require_code(diagnostic, error_codes::kMemoryAllocationFailed);
        require(diagnostic.diagnostic_id == "neatkernelrunner.memory_allocation_failed" &&
                    diagnostic.raw.details.at("runtime-category") == "execution_failed" &&
                    diagnostic.raw.details.at("runtime-field") == field,
                "memory admission classification lost the provider contract");
        const auto text = render_diagnostic_body(diagnostic, false);
        for (const auto* fact :
             {"Cannot allocate memory", "errno=12", "bytes=10973184", "count=258"})
          require_contains(text, fact, "allocation cause omitted from default diagnostic");
        require(text.find("alloc-secret") == std::string::npos &&
                    text.find("retirement or recovery procedure") == std::string::npos,
                "allocation failure leaked credentials or suggested device recovery");
        for (const auto* changed : {"runtime-phase", "kernel-rule"}) {
          auto other = raw;
          other.details[changed] = "another_cause";
          require_code(classify_gst_error(std::move(other)),
                       error_codes::kAcceleratorExecutionFailed);
        }
        raw.details["runtime-category"] = "invalid_binding";
        require_code(classify_gst_error(std::move(raw)), error_codes::kKernelBinding);
      }

      // A firmware mismatch is recognized by Runner's field or Kernels' rule. The
      // same field with another category, and a kernel that failed, keep their text.
      struct FirmwareCase {
        const char* category;
        const char* field;
        const char* rule;
        bool mismatch;
      };
      for (const auto& c : {
               FirmwareCase{"execution_failed", "capability", "", true},
               FirmwareCase{"execution_failed", "schema", "", true},
               FirmwareCase{"execution_failed", "transport_epoch", "", true},
               FirmwareCase{"execution_failed", "layout", "", true},
               FirmwareCase{"unsupported_implementation", "schema", "", true},
               FirmwareCase{"unsupported_target", "preproc.version",
                            "ev74.packet_schema.operation_unavailable", true},
               FirmwareCase{"execution_failed", "firmware", "", false},
               FirmwareCase{"execution_failed", "device", "", false},
               FirmwareCase{"execution_failed", "allocation", "", false},
               FirmwareCase{"execution_failed", "query_config", "", false},
               FirmwareCase{"retirement_unknown", "recovery", "", false},
               FirmwareCase{"retirement_unknown", "layout", "", false},
               FirmwareCase{"invalid_request", "layout", "", false},
               FirmwareCase{"unsupported_implementation", "layout", "", false},
               FirmwareCase{"unsupported_target", "prepared.ev74", "", false},
           }) {
        auto raw = raw_error("neatkernelrunner", "gst-stream-error-quark", GST_STREAM_ERROR_FAILED,
                             "the provider names the operation; password=firmware-secret");
        raw.details["neat-diagnostic-id"] = "neatkernelrunner.failure";
        raw.details["runtime-category"] = c.category;
        raw.details["runtime-field"] = c.field;
        if (*c.rule)
          raw.details["kernel-rule"] = c.rule;
        const auto diagnostic = classify_gst_error(std::move(raw));
        const auto text = render_diagnostic_body(diagnostic, false);
        const std::string name = std::string(c.category) + "/" + c.field;
        require((diagnostic.diagnostic_id == "neatkernelrunner.firmware_mismatch") == c.mismatch,
                name + ": wrong firmware mismatch classification");
        require((text.find("The EV74 firmware does not match the Neat Library that this "
                           "application uses.") != std::string::npos) == c.mismatch,
                name + ": wrong title");
        // Every failure names its cause, without the credential.
        require_contains(text, "Reason: the provider names the operation",
                         name + ": the provider's reason was hidden");
        require(text.find("firmware-secret") == std::string::npos, name + ": leaked a credential");
        if (!c.mismatch) {
          if (std::string(c.category) == "execution_failed") {
            require_code(diagnostic, error_codes::kAcceleratorExecutionFailed);
            const std::string field = c.field;
            const bool no_access = field == "device" || field == "allocation";
            require_contains(text,
                             no_access ? "The application cannot use the EV74."
                                       : "The kernel execution failed.",
                             name + ": wrong title for a device failure");
            require((text.find("can access /dev/cvu and /dev/dma_heap/linux,cma") !=
                     std::string::npos) == no_access,
                    name + ": wrong advice for a device failure");
          }
          continue;
        }
        require_code(diagnostic, error_codes::kKernelUnsupported);
        require_contains(text, "install the complete Core bundle", name + ": missing fix");
        require(text.find("retirement or recovery") == std::string::npos,
                name + ": suggested device recovery");
      }

      {
        const auto diagnostic = classify_gst_error(
            raw_error("neatdecoder", "gst-resource-error-quark", GST_RESOURCE_ERROR_NO_SPACE_LEFT,
                      "Could not allocate decoder DMA-BUF output pool: Cannot allocate memory; "
                      "errno=12 bytes=1382400 count=8 heap=linux,cma; password=alloc-secret"));
        require_code(diagnostic, error_codes::kMemoryAllocationFailed);
        const auto text = render_diagnostic_body(diagnostic, false);
        require_contains(text, "errno=12 bytes=1382400 count=8 heap=linux,cma",
                         "decoder allocator cause was hidden in default diagnostics");
        require(text.find("alloc-secret") == std::string::npos,
                "decoder memory error leaked a credential");
      }

      // Preserve distinct ownership failures instead of claiming the kernel
      // queue is full. These are real provider causes, not classification keys.
      for (const auto* cause :
           {"conflicting allocation transition", "enroll CPU coherency: current owner active",
            "begin planned CPU access: incompatible owner",
            "begin device ticket: incompatible owner", "submission capacity exhausted"}) {
        auto raw = raw_error("neatkernelrunner", "gst-stream-error-quark", GST_STREAM_ERROR_FAILED,
                             std::string("storage.access: ") + cause +
                                 "; source=rtsp://user:busy-secret@example.test/camera");
        raw.details["neat-diagnostic-id"] = "neatkernelrunner.failure";
        raw.details["runtime-category"] = "resource_busy";
        raw.details["runtime-phase"] = "unavailable";
        raw.details["runtime-field"] = "storage.access";
        const auto diagnostic = classify_gst_error(std::move(raw));
        require_code(diagnostic, error_codes::kRuntimeElementFailed);
        require(diagnostic.diagnostic_id == "neatkernelrunner.resource_busy",
                "busy cause must not change the canonical diagnostic identity");
        const auto text = render_diagnostic_body(diagnostic, false);
        require_contains(text, std::string("Reason: storage.access: ") + cause,
                         "normal reports must retain the precise resource cause");
        require(text.find("busy-secret") == std::string::npos &&
                    text.find("The kernel execution capacity is exhausted") == std::string::npos,
                "busy reports must redact credentials and not invent a capacity diagnosis");
      }

      {
        auto raw =
            raw_error("neatkernelrunner", "gst-stream-error-quark", GST_STREAM_ERROR_FAILED,
                      "storage.access: " + std::string(17000, 'x') + " password=late-busy-secret");
        raw.details["neat-diagnostic-id"] = "neatkernelrunner.failure";
        raw.details["runtime-category"] = "resource_busy";
        const auto diagnostic = classify_gst_error(std::move(raw));
        bool found_reason = false;
        for (const auto& fact : diagnostic.facts) {
          if (fact.label != "Reason")
            continue;
          found_reason = true;
          require(fact.value.size() <= 16384U + std::string("...<truncated>").size() &&
                      fact.value.ends_with("...<truncated>") &&
                      fact.value.find("late-busy-secret") == std::string::npos,
                  "busy reasons must remain bounded and credential-safe");
        }
        require(found_reason, "a long resource cause must not be discarded");
      }

      {
        RawGstError raw = raw_error("filesrc", "gst-resource-error-quark",
                                    GST_RESOURCE_ERROR_NOT_FOUND, "Resource not found.");
        raw.details["source-identity"] = "/data/missing.mp4";
        raw.debug = "gstfilesrc.c: /data/missing.mp4: No such file or directory";
        const NormalizedDiagnostic diagnostic = classify_gst_error(std::move(raw));
        require_code(diagnostic, error_codes::kFileNotFound);
        require(diagnostic.diagnostic_id == "gstreamer.file_not_found",
                "file error should have a stable diagnostic id");
        const std::string text = render_diagnostic_body(diagnostic, false);
        require_contains(text, "The input file does not exist.",
                         "file error should explain the failure");
        require_contains(text, "/data/missing.mp4",
                         "file error should identify the requested path");
        require_contains(text, "How to fix:", "file error should provide user actions");
        require(text.find("gst-resource-error-quark") == std::string::npos,
                "production error should hide raw GStreamer internals");
      }

      {
        RawGstError raw =
            raw_error("rtspsrc", "gst-resource-error-quark", GST_RESOURCE_ERROR_OPEN_READ,
                      "Could not open resource for reading and writing. Failed to connect.");
        raw.details["location"] = "rtsp://user:secret@example.test:8554/camera";
        const NormalizedDiagnostic diagnostic = classify_gst_error(std::move(raw));
        require_code(diagnostic, error_codes::kRtspConnectionFailed);
        require_contains(render_diagnostic_body(diagnostic, false),
                         "Check network reachability from the DevKit.",
                         "RTSP error should include a network action");
      }

      {
        auto url = raw_error("souphttpsrc", "gst-resource-error-quark",
                             GST_RESOURCE_ERROR_OPEN_READ, "Error parsing URL.");
        url.details["source-identity"] = "bad-url";
        const auto invalid = classify_gst_error(url);
        require_code(invalid, error_codes::kIoOpen);
        require(render_diagnostic_body(invalid, false).find("bad-url") == std::string::npos,
                "malformed locations must not be echoed");
        auto soup = raw_error("souphttpsrc", "gst-stream-error-quark", GST_STREAM_ERROR_FAILED,
                              "Internal data stream error.");
        soup.debug = "streaming stopped, reason error (-5)";
        const auto fallback = classify_gst_error(soup);
        require_code(fallback, error_codes::kIoOpen);
        require(diagnostic_priority(invalid) > diagnostic_priority(fallback),
                "the malformed URL must outrank the generic source failure");
        auto response = raw_error("souphttpsrc", "gst-resource-error-quark",
                                  GST_RESOURCE_ERROR_OPEN_READ, "Gone");
        response.details["http-status-code"] = "410";
        response.details["source-identity"] =
            "https://user:secret@camera.test:8443/private?x-vendor=opaque";
        response.message = "Gone: provider-private-reason";
        response.debug = "redirected to https://example.test/private-redirect";
        response.details["x-internal-route"] = "private-header";
        const auto gone = classify_gst_error(response);
        const auto body = render_diagnostic_body(gone, false);
        require_contains(body, "https://camera.test:8443", "HTTP endpoint");
        for (const auto& rendered : {body, render_diagnostic_body(gone, true)})
          for (const char* hidden : {"secret", "private", "x-vendor", "opaque", "x-internal-route"})
            require(rendered.find(hidden) == std::string::npos,
                    "HTTP diagnostic leaked private data");

        // souphttpsrc posts headers separately from its error. Exercise the real bus history
        // and report serialization, including the launch fragment copied into reproduction hints.
        auto* pipeline = gst_pipeline_new("http");
        auto diag = std::make_shared<DiagCtx>();
        const auto& uri = response.details.at("source-identity");
        diag->pipeline_string = "souphttpsrc name=http location=\"" + uri + "\" ! fakesink";
        auto* headers = gst_structure_new("response-headers", "X-Camera", G_TYPE_STRING,
                                          "private-header", nullptr);
        auto* fields = gst_structure_new("http-headers", "uri", G_TYPE_STRING, uri.c_str(),
                                         "http-status-code", G_TYPE_UINT, 410U, "redirection-uri",
                                         G_TYPE_STRING, "https://example.test/private-redirect",
                                         "response-headers", GST_TYPE_STRUCTURE, headers, nullptr);
        gst_structure_free(headers);
        auto* message = gst_message_new_element(GST_OBJECT(pipeline), fields);
        const auto public_line = simaai::neat::gst_message_to_string(message);
        require(gst_element_post_message(pipeline, message), "posting HTTP headers failed");
        pipeline_internal::drain_bus(pipeline, diag);
        gst_object_unref(pipeline);
        const auto report = diag->snapshot_basic();
        require(report.bus.size() == 1, "expected one HTTP headers message");
        require_contains(report.bus.front().detail, "status=410",
                         "missing HTTP status in bus history");
        for (const auto& rendered : {public_line, report.bus.front().detail, report.to_json()}) {
          require_contains(rendered, "https://camera.test:8443", "missing HTTP origin");
          for (const char* hidden : {"user:", "secret", "private", "x-vendor", "opaque"})
            require(rendered.find(hidden) == std::string::npos, "HTTP report leaked private data");
        }
        require_contains(render_diagnostic_body(gone, false), "HTTP status: 410",
                         "HTTP error response");
        require(diagnostic_priority(gone) > diagnostic_priority(fallback),
                "server replies must outrank generic HTTP stream failures");
        auto demux = raw_error("multipartdemux", "gst-stream-error-quark", GST_STREAM_ERROR_DEMUX,
                               "Could not demultiplex stream.");
        demux.debug = "Boundary not found in the multipart header";
        const auto boundary = classify_gst_error(demux);
        require_code(boundary, error_codes::kMediaFormat);
        require_contains(render_diagnostic_body(boundary, false), "multipart_boundary",
                         "boundary setting");
        require(diagnostic_priority(boundary) > diagnostic_priority(fallback),
                "demux failures must outrank propagated source failures");
      }

      {
        RawGstError raw =
            raw_error("neatprocesscvu", "gst-stream-error-quark", GST_STREAM_ERROR_FAILED,
                      "input envelope violation actual_w=1920 actual_h=1080 "
                      "actual_stride=1920 max_w=640 max_h=960 input_format=NV12");
        raw.details["resize-width"] = "640";
        raw.details["resize-height"] = "640";
        raw.details["required-bytes"] = "3110400";
        raw.details["allocated-bytes"] = "921600";
        const NormalizedDiagnostic diagnostic = classify_gst_error(std::move(raw));
        require_code(diagnostic, error_codes::kInputCapacity);
        const std::string text = render_diagnostic_body(diagnostic, false);
        require_contains(text, "Input stream: 1920x1080 NV12 (stride 1920)",
                         "input capacity error should report actual input");
        require_contains(text, "Configured maximum: 640x640",
                         "legacy packed-NV12 max height should be rendered as image height");
        require_contains(text, "Model resize target: 640x640",
                         "input capacity error should distinguish resize target");
        require_contains(text, "Required input bytes: 3110400",
                         "input capacity error should report the required allocation");
        require_contains(text, "Allocated input bytes: 921600",
                         "input capacity error should report the available allocation");
        require_contains(text, "input_max_width",
                         "input capacity error should name the user-facing option");
      }

      {
        RawGstError raw =
            raw_error("neatprocesscvu", "gst-stream-error-quark", GST_STREAM_ERROR_FAILED,
                      "The input frame exceeds the configured preprocessing capacity.");
        raw.details["neat-diagnostic-id"] = "neatprocesscvu.input_envelope_exceeded";
        raw.details["maximum-width"] = "640";
        raw.details["maximum-height"] = "960";
        raw.details["input-format"] = "RGB";
        const NormalizedDiagnostic diagnostic = classify_gst_error(std::move(raw));
        require_contains(render_diagnostic_body(diagnostic, false), "Configured maximum: 640x960",
                         "structured portrait capacity must preserve its logical height");
      }

      {
        const NormalizedDiagnostic diagnostic = classify_gst_error(raw_error(
            "souphttpsrc", "gst-resource-error-quark", GST_RESOURCE_ERROR_NOT_FOUND, "Not Found"));
        require_code(diagnostic, error_codes::kIoOpen);
        require(diagnostic.diagnostic_id == "gstreamer.resource_not_found",
                "non-file missing resources must use a generic source diagnostic");
        require(render_diagnostic_body(diagnostic, false).find("input file") == std::string::npos,
                "remote missing resources must not be described as local files");
      }

      {
        const NormalizedDiagnostic configuration = classify_gst_error(
            raw_error("customstage", "gst-resource-error-quark", GST_RESOURCE_ERROR_SETTINGS,
                      "Configuration could not be parsed"));
        require_code(configuration, error_codes::kIoParse);
        require(configuration.diagnostic_id == "gstreamer.configuration_invalid",
                "documented settings errors should use the configuration diagnostic");
        require_contains(render_diagnostic_body(configuration, false),
                         "Correct the configuration for the reported stage",
                         "configuration errors should provide a corrective action");
      }

      {
        // libcamerasrc fails negotiation for an unsupported size or format (core #883): the
        // diagnostic must name the camera and requested caps and cover both causes.
        RawGstError raw = raw_error("libcamerasrc", "gst-stream-error-quark",
                                    GST_STREAM_ERROR_FAILED, "Internal data stream error.");
        raw.debug = "../src/gstreamer/gstlibcamerasrc.cpp(911): gst_libcamera_src_task_enter (): "
                    "/GstPipeline:pipeline0/GstLibcameraSrc:src:\n"
                    "streaming stopped, reason not-negotiated (-4)";
        raw.details["source-identity"] = "imx477 5-001a";
        raw.details["requested-caps"] =
            "video/x-raw, format=(string)NV12, width=(int)1280, height=(int)720";
        const NormalizedDiagnostic camera = classify_gst_error(std::move(raw));
        require_code(camera, error_codes::kMediaCaps);
        require(camera.diagnostic_id == "gstreamer.camera_configuration_unsupported",
                "libcamerasrc negotiation failures should use the camera configuration diagnostic");
        const std::string text = render_diagnostic_body(camera, false);
        require_contains(text, "Camera: imx477 5-001a", "camera diagnostic should name the camera");
        require_contains(text, "Requested caps: video/x-raw, format=(string)NV12, width=(int)1280",
                         "camera diagnostic should show the requested caps");
        require_contains(text, "resolution and pixel format",
                         "camera diagnostic should cover both an unsupported size and format");
        require_contains(text, "model-managed CVU preprocessing",
                         "model camera diagnostic should keep resize in preproc");
        require_contains(text, "VideoScale", "camera diagnostic should suggest resizing");

        // Negotiation failures elsewhere keep the generic caps diagnostic.
        const NormalizedDiagnostic other = classify_gst_error(
            raw_error("videoconvert", "gst-stream-error-quark", GST_STREAM_ERROR_FAILED,
                      "Internal data stream error. streaming stopped, reason not-negotiated (-4)"));
        require(other.diagnostic_id == "gstreamer.caps_incompatible",
                "non-camera negotiation failures should stay generic");
      }

      {
        // pngparse ends a file with no PNG signature with WRONG_TYPE (ImageInputGroup ForcePng).
        const NormalizedDiagnostic not_png = classify_gst_error(
            raw_error("pngparse", "gst-stream-error-quark", GST_STREAM_ERROR_WRONG_TYPE,
                      "No valid frames found before end of stream"));
        require_code(not_png, error_codes::kDecodeFailed);
        const NormalizedDiagnostic other_wrong_type = classify_gst_error(raw_error(
            "typefind", "gst-stream-error-quark", GST_STREAM_ERROR_WRONG_TYPE, "wrong type"));
        require(other_wrong_type.error_code != error_codes::kDecodeFailed,
                "WRONG_TYPE from other elements should keep its existing classification");
      }

      {
        const NormalizedDiagnostic busy =
            classify_gst_error(raw_error("neatprocesscvu", "gst-resource-error-quark",
                                         GST_RESOURCE_ERROR_BUSY, "Accelerator resource is busy"));
        require_code(busy, error_codes::kDispatcherUnavailable);

        const NormalizedDiagnostic missing =
            classify_gst_error(raw_error("simaaiboxdecode", "gst-resource-error-quark",
                                         GST_RESOURCE_ERROR_NOT_FOUND, "dispatcher_code=17"));
        require_code(missing, error_codes::kDispatcherUnavailable);

        RawGstError missing_model =
            raw_error("neatmodel", "gst-resource-error-quark", GST_RESOURCE_ERROR_NOT_FOUND,
                      "Required model resource not found");
        missing_model.details["model_path"] = "/models/missing.mpk";
        const NormalizedDiagnostic model = classify_gst_error(std::move(missing_model));
        require_code(model, error_codes::kModelNotFound);
        require(model.diagnostic_id == "gstreamer.model_not_found",
                "structured model paths should select the model-specific mapping");
        require_contains(render_diagnostic_body(model, false), "Model: /models/missing.mpk",
                         "model-not-found errors should identify the requested archive");

        const NormalizedDiagnostic camera_busy =
            classify_gst_error(raw_error("v4l2src", "gst-resource-error-quark",
                                         GST_RESOURCE_ERROR_BUSY, "Camera device is busy"));
        require_code(camera_busy, error_codes::kRuntimeElementFailed);
      }

      {
        const NormalizedDiagnostic allocation = classify_gst_error(
            raw_error("neatmodel", "gst-resource-error-quark", GST_RESOURCE_ERROR_NO_SPACE_LEFT,
                      "Output allocation failed"));
        require_code(allocation, error_codes::kMemoryAllocationFailed);
        require(allocation.diagnostic_id == "gstreamer.memory_allocation_failed",
                "plugin allocation failures must not be classified as full storage");
        require(render_diagnostic_body(allocation, false).find("device memory") ==
                    std::string::npos,
                "generic allocation failures must not assume a device allocator");

        const NormalizedDiagnostic storage = classify_gst_error(
            raw_error("filesink", "gst-resource-error-quark", GST_RESOURCE_ERROR_NO_SPACE_LEFT,
                      "No space left on device"));
        require_code(storage, error_codes::kDiskFull);
        require(storage.diagnostic_id == "gstreamer.storage_full",
                "filesystem output failures should retain the disk-full diagnostic");

        const NormalizedDiagnostic host_pool = classify_gst_error(
            raw_error("videoconvert", "gst-resource-error-quark", GST_RESOURCE_ERROR_FAILED,
                      "Failed to allocate output buffer pool"));
        require_code(host_pool, error_codes::kMemoryAllocationFailed);
        require(host_pool.diagnostic_id == "gstreamer.memory_allocation_failed",
                "host buffer-pool failures must not imply device-memory exhaustion");

        const NormalizedDiagnostic device_pool = classify_gst_error(
            raw_error("neatprocesscvu", "gst-resource-error-quark", GST_RESOURCE_ERROR_FAILED,
                      "Failed to allocate output buffer pool"));
        require_code(device_pool, error_codes::kDeviceMemoryExhausted);

        RawGstError device_allocator =
            raw_error("customfilter", "gst-resource-error-quark", GST_RESOURCE_ERROR_FAILED,
                      "Failed to allocate overflow output buffer");
        device_allocator.details["allocator"] = "simaaimem";
        require_code(classify_gst_error(std::move(device_allocator)),
                     error_codes::kDeviceMemoryExhausted);
      }

      {
        RawGstError raw = raw_error("souphttpsrc", "gst-resource-error-quark",
                                    GST_RESOURCE_ERROR_NOT_AUTHORIZED, "Unauthorized");
        raw.details["location"] = "https://example.test/private-stream";
        raw.details["http-status-code"] = "401";
        const NormalizedDiagnostic diagnostic = classify_gst_error(std::move(raw));
        require_code(diagnostic, error_codes::kIoOpen);
        require(diagnostic.diagnostic_id == "gstreamer.authentication_failed",
                "remote authorization failures should use an authentication diagnostic");
        const std::string text = render_diagnostic_body(diagnostic, false);
        require_contains(text, "Verify the username, password, token",
                         "remote authorization failures should provide credential guidance");
        require_contains(text, "HTTP status: 401", "HTTP authentication status");
        require(text.find("application user") == std::string::npos,
                "remote authorization failures must not recommend local file permissions");
      }

      {
        const NormalizedDiagnostic write = classify_gst_error(
            raw_error("filesink", "gst-resource-error-quark", GST_RESOURCE_ERROR_OPEN_WRITE,
                      "Could not open output: Permission denied"));
        require_code(write, error_codes::kPermissionDenied);
        require_contains(render_diagnostic_body(write, false), "Required access: write",
                         "write-side permission errors should identify required write access");

        const NormalizedDiagnostic read_write = classify_gst_error(
            raw_error("v4l2sink", "gst-resource-error-quark", GST_RESOURCE_ERROR_OPEN_READ_WRITE,
                      "Could not open device: Operation not permitted"));
        require_code(read_write, error_codes::kPermissionDenied);
        const std::string text = render_diagnostic_body(read_write, false);
        require_contains(text, "Required access: read and write",
                         "read/write permission errors should identify both access modes");
        require(text.find("input resource") == std::string::npos,
                "permission diagnostics should not describe write resources as inputs");
      }

      {
        RawGstError raw =
            raw_error("neatargmax", "gst-stream-error-quark", GST_STREAM_ERROR_FAILED,
                      "invalid option field=axis reason=out_of_range option_value=5 rank=4");
        const NormalizedDiagnostic diagnostic = classify_gst_error(std::move(raw));
        require_code(diagnostic, error_codes::kOptionOutOfRange);
        const std::string text = render_diagnostic_body(diagnostic, false);
        require_contains(text, "Configured axis: 5",
                         "argmax error should report the configured axis");
        require_contains(text, "Valid axis range: -4 through 3",
                         "argmax error should report the valid range");
      }

      {
        const NormalizedDiagnostic diagnostic =
            classify_gst_error(raw_error("customstage", "gst-stream-error-quark",
                                         GST_STREAM_ERROR_FORMAT, "Input format is not supported"));
        require_code(diagnostic, error_codes::kMediaFormat);
        require(diagnostic.diagnostic_id == "gstreamer.media_format_incompatible",
                "stream-format failures should use the media-format diagnostic");
      }

      {
        const NormalizedDiagnostic diagnostic = classify_gst_error(
            raw_error("neatdecoder", "gst-stream-error-quark", GST_STREAM_ERROR_FORMAT,
                      "Caps negotiation failed: width mismatch"));
        require_code(diagnostic, error_codes::kMediaCaps);
        require(diagnostic.diagnostic_id == "gstreamer.caps_incompatible",
                "explicit caps-negotiation failures should outrank the generic stream-format "
                "domain");
      }

      {
        const NormalizedDiagnostic diagnostic =
            classify_gst_error(raw_error("capsfilter", "gst-core-error-quark",
                                         GST_CORE_ERROR_NEGOTIATION, "Caps negotiation failed"));
        require_code(diagnostic, error_codes::kMediaCaps);
        require(diagnostic.diagnostic_id == "gstreamer.caps_incompatible",
                "caps negotiation failures should retain the media-caps diagnostic");
      }

      {
        const NormalizedDiagnostic core_missing = classify_gst_error(
            raw_error("decodebin", "gst-core-error-quark", GST_CORE_ERROR_MISSING_PLUGIN,
                      "A required decoder plugin is missing"));
        require_code(core_missing, error_codes::kPluginMissing);
        require(core_missing.diagnostic_id == "gstreamer.plugin_missing",
                "native core missing-plugin errors should use the plugin diagnostic");

        const NormalizedDiagnostic codec_missing = classify_gst_error(
            raw_error("decodebin", "gst-stream-error-quark", GST_STREAM_ERROR_CODEC_NOT_FOUND,
                      "No decoder is available for this codec"));
        require_code(codec_missing, error_codes::kPluginMissing);
        require_contains(render_diagnostic_body(codec_missing, false), "gst-inspect-1.0",
                         "native missing-codec errors should include installation guidance");
      }

      {
        RawGstError raw = raw_error("neatmodel", "gst-stream-error-quark", GST_STREAM_ERROR_FAILED,
                                    "failed to acquire output buffer from pool");
        raw.details["plugin"] = "neatmodel";
        raw.details["pool-size"] = "4";
        const NormalizedDiagnostic diagnostic = classify_gst_error(std::move(raw));
        require_code(diagnostic, error_codes::kOutputPoolExhausted);
        require(diagnostic.diagnostic_id == "neatmodel.output_pool_exhausted",
                "pool error should retain plugin identity");
        require_contains(render_diagnostic_body(diagnostic, false),
                         "Release zero-copy output tensors",
                         "pool error should explain the ownership remedy");
      }

      {
        RawGstError raw =
            raw_error("neatprocesscvu", "gst-stream-error-quark", GST_STREAM_ERROR_FAILED,
                      "Direct graph input 'input_tensor' segment 'input_tensor' is too small: "
                      "required=602112 actual=150528");
        const NormalizedDiagnostic diagnostic = classify_gst_error(std::move(raw));
        require_code(diagnostic, error_codes::kInputShape);
        const std::string text = render_diagnostic_body(diagnostic, false);
        require_contains(text, "does not match the expected input contract",
                         "input error should explain the model contract");
        require_contains(text, "Input tensor: input_tensor",
                         "input error should identify the input");
        require_contains(text, "Expected input: 602112 bytes",
                         "legacy input error should report the expected size");
        require_contains(text, "Received input: 150528 bytes",
                         "legacy input error should report the received size");
        require_contains(text, "Model::Options",
                         "input error should point to generic model preprocessing");
        require(text.find("ImageNet") == std::string::npos,
                "input error must not assume a normalization preset");
        require(text.find("Tensor::from_cv_mat") == std::string::npos,
                "input error must not assume a C++ tensor construction API");
      }

      {
        RawGstError raw =
            raw_error("neatprocesscvu", "gst-stream-error-quark", GST_STREAM_ERROR_FAILED,
                      "The model input does not match the expected tensor contract.");
        raw.details["neat-diagnostic-id"] = "neatprocesscvu.input_contract_mismatch";
        raw.details["input-name"] = "input_tensor";
        raw.details["expected-shape"] = "[3, 224, 224]";
        raw.details["expected-layout"] = "CHW";
        raw.details["expected-dtype"] = "Float32";
        raw.details["received-shape"] = "[224, 224, 3]";
        raw.details["received-layout"] = "HWC";
        raw.details["received-dtype"] = "UInt8";
        raw.details["required-bytes"] = "602112";
        raw.details["actual-bytes"] = "150528";
        const NormalizedDiagnostic diagnostic = classify_gst_error(std::move(raw));
        require_code(diagnostic, error_codes::kInputShape);
        const std::string text = render_diagnostic_body(diagnostic, false);
        require_contains(text, "Expected input: shape [3, 224, 224], layout CHW, type Float32",
                         "structured input error should report the expected contract");
        require_contains(text, "Received input: shape [224, 224, 3], layout HWC, type UInt8",
                         "structured input error should report the received contract");
        require_contains(text, "Provide an input tensor with the expected shape and data type",
                         "input error should give a generic correction");
        require(diagnostic_priority(diagnostic) == 200,
                "a structured Neat diagnostic should have root-cause priority");
      }

      {
        RawGstError raw =
            raw_error("neatprocesscvu", "gst-stream-error-quark", GST_STREAM_ERROR_FAILED,
                      "The input tensor does not match the expected input contract.");
        raw.details["diagnostic_id"] = "neatprocesscvu.input_contract_mismatch";
        const NormalizedDiagnostic diagnostic = classify_gst_error(std::move(raw));
        require(diagnostic_priority(diagnostic) == 200,
                "accepted structured diagnostic-id aliases should receive root-cause priority");
      }

      {
        RawGstError raw =
            raw_error("otherplugin", "gst-stream-error-quark", GST_STREAM_ERROR_FAILED,
                      "Direct graph input 'input_tensor' segment 'input_tensor' is too small: "
                      "required=602112 actual=150528");
        const NormalizedDiagnostic diagnostic = classify_gst_error(std::move(raw));
        require_code(diagnostic, error_codes::kBufferTooSmall);
        require(diagnostic.diagnostic_id != "neatprocesscvu.input_contract_mismatch",
                "the legacy input-contract mapping must require the processcvu factory");
      }

      {
        const std::string long_utf8 = std::string(16383, 'a') + "\xF0\x9F\x98\x80" + "tail";
        const std::string sanitized = sanitize_gst_diagnostic_text(long_utf8);
        require(g_utf8_validate(sanitized.c_str(), static_cast<gssize>(sanitized.size()), nullptr),
                "diagnostic truncation must preserve valid UTF-8");
        require_contains(sanitized, "...<truncated>",
                         "oversized diagnostics should retain the truncation marker");
        require(sanitized.find("\xF0\x9F\x98\x80") == std::string::npos,
                "a code point crossing the limit must be removed as a whole");
      }

      {
        const std::string quoted =
            redact_gst_credentials(R"(password="abc\"def" token=following-token)");
        require(quoted.find("abc") == std::string::npos &&
                    quoted.find("def") == std::string::npos &&
                    quoted.find("following-token") == std::string::npos,
                "quoted redaction must skip escaped delimiters and remove the complete value");
        require_contains(quoted, R"(password="<redacted>")",
                         "ordinary quoted fields should preserve their delimiters");

        const std::string escaped =
            redact_gst_credentials(R"(password=\"abc\\\"def\" token=following-token)");
        require(escaped.find("abc") == std::string::npos &&
                    escaped.find("def") == std::string::npos &&
                    escaped.find("following-token") == std::string::npos,
                "escaped quoted redaction must remove embedded escaped delimiters");
        require_contains(escaped, R"(password=\"<redacted>\")",
                         "escaped quoted fields should preserve their structural delimiters");

        const std::string standalone =
            redact_gst_credentials("Bearer standalone-value trailing=visible");
        require(standalone.find("standalone-value") == std::string::npos,
                "standalone bearer credentials must be redacted: " + standalone);
        require_contains(standalone, "Bearer <redacted> trailing=visible",
                         "standalone bearer redaction should preserve surrounding text");

        const std::string basic = redact_gst_credentials("Basic dXNlcjpwYXNz trailing=visible");
        require(basic.find("dXNlcjpwYXNz") == std::string::npos,
                "standalone Basic credentials must be redacted: " + basic);
        require_contains(basic, "Basic <redacted> trailing=visible",
                         "standalone Basic redaction should preserve surrounding text");

        const std::string ordinary = redact_gst_credentials("A basic configuration is required");
        require(ordinary == "A basic configuration is required",
                "ordinary uses of basic must not be treated as credentials");

        const std::string keys =
            redact_gst_credentials("current_key=video/x-raw new_key=tensor key=direct-key-secret "
                                   "api_key=api-key-secret");
        require_contains(keys, "current_key=video/x-raw new_key=tensor",
                         "non-secret fields ending in key must retain their values");
        require(keys.find("direct-key-secret") == std::string::npos &&
                    keys.find("api-key-secret") == std::string::npos,
                "standalone and explicit API key values must remain redacted: " + keys);

        const std::string tokens = redact_gst_credentials(
            "dtype_token=FP32 observed_token=UInt8 model_signature=v2 tensor_sig=layout "
            "access_token=access-secret token=direct-token signature=direct-signature");
        require_contains(tokens,
                         "dtype_token=FP32 observed_token=UInt8 model_signature=v2 "
                         "tensor_sig=layout",
                         "non-secret fields ending in token or signature must retain values");
        require(tokens.find("access-secret") == std::string::npos &&
                    tokens.find("direct-token") == std::string::npos &&
                    tokens.find("direct-signature") == std::string::npos,
                "explicit and standalone authentication values must remain redacted: " + tokens);

        const std::string session =
            redact_gst_credentials("session='session-secret' session_count=2");
        require(session.find("session-secret") == std::string::npos,
                "bare session fields must be redacted: " + session);
        require_contains(session, "session='<redacted>' session_count=2",
                         "session redaction must preserve non-secret session metadata");

        const std::string pass = redact_gst_credentials(
            "https://example.test/stream?user=alice&pass=hunter2 bypass=enabled compass=north");
        require(pass.find("hunter2") == std::string::npos,
                "bare pass fields must be redacted: " + pass);
        require_contains(pass, "pass=<redacted> bypass=enabled compass=north",
                         "pass redaction must preserve fields that only contain the word");

        const std::string aws = redact_gst_credentials(
            "https://example.test/input?X-Amz-Signature=aws-signature-value&"
            "X-Amz-Security-Token=aws-session-value&X-Amz-Algorithm=AWS4-HMAC-SHA256");
        require(aws.find("aws-signature-value") == std::string::npos &&
                    aws.find("aws-session-value") == std::string::npos,
                "AWS signed-URL credentials must be redacted: " + aws);
        require_contains(aws, "X-Amz-Signature=<redacted>",
                         "AWS signature redaction should retain the parameter name");
        require_contains(aws, "X-Amz-Security-Token=<redacted>",
                         "AWS session-token redaction should retain the parameter name");
        require_contains(aws, "X-Amz-Algorithm=AWS4-HMAC-SHA256",
                         "AWS redaction should preserve non-secret signing metadata");

        const std::string google = redact_gst_credentials(
            "https://storage.googleapis.test/input?X-Goog-Signature=google-signature-value&"
            "X-Goog-Algorithm=GOOG4-RSA-SHA256");
        require(google.find("google-signature-value") == std::string::npos,
                "Google signed-URL signatures must be redacted: " + google);
        require_contains(google, "X-Goog-Signature=<redacted>",
                         "Google signature redaction should retain the parameter name");
        require_contains(google, "X-Goog-Algorithm=GOOG4-RSA-SHA256",
                         "Google redaction should preserve non-secret signing metadata");

        const std::string streaming =
            redact_gst_credentials("https://stream.example.test/live?auth=auth-secret&"
                                   "playback-token=playback-secret&hdnts=exp=1~hmac=hdnts-secret "
                                   "stream-key=stream-secret mode=live");
        require(streaming.find("auth-secret") == std::string::npos &&
                    streaming.find("playback-secret") == std::string::npos &&
                    streaming.find("hdnts-secret") == std::string::npos &&
                    streaming.find("stream-secret") == std::string::npos,
                "streaming authentication parameters must be redacted: " + streaming);
        require_contains(streaming, "auth=<redacted>",
                         "auth query parameters should retain only their names");
        require_contains(streaming, "playback-token=<redacted>",
                         "playback tokens should retain only their names");
        require_contains(streaming, "hdnts=<redacted>",
                         "HDNTS signed tokens should retain only their names");
        require_contains(streaming, "stream-key=<redacted>",
                         "stream keys should retain only their names");
        require_contains(streaming, "mode=live",
                         "stream redaction should preserve non-secret parameters");

        const std::string browser_vscode = redact_gst_credentials(
            "https://127.0.0.1:10000/?tkn=browser-vscode-secret&folder=/workspace");
        require(browser_vscode.find("browser-vscode-secret") == std::string::npos,
                "browser VS Code access tokens must be redacted: " + browser_vscode);
        require_contains(browser_vscode, "tkn=<redacted>",
                         "browser VS Code token parameters should retain only their names");
        require_contains(browser_vscode, "folder=/workspace",
                         "browser VS Code redaction should preserve non-secret parameters");

        const std::string contact_url = "https://api.example.test?email=user@example.test#support";
        require(redact_gst_credentials(contact_url) == contact_url,
                "query and fragment at-signs must not be mistaken for URI userinfo");

        const std::string userinfo =
            redact_gst_credentials("https://user:password@example.test?email=user@example.test");
        require_contains(userinfo, "https://<redacted>@example.test?email=user@example.test",
                         "URI userinfo should be redacted without changing the query");

        const std::string escaped_userinfo =
            redact_gst_credentials(R"({"url":"https:\/\/user:password@example.test\/path"})");
        require(escaped_userinfo.find("user:password") == std::string::npos,
                "slash-escaped URI userinfo must be redacted: " + escaped_userinfo);
        require_contains(escaped_userinfo, R"(https:\/\/<redacted>@example.test\/path)",
                         "slash-escaped URI structure should be preserved");

        const std::string repeatedly_escaped =
            redact_gst_credentials(R"(https:\\/\\/user:password@example.test\\/path)");
        require(repeatedly_escaped.find("user:password") == std::string::npos,
                "repeatedly escaped URI userinfo must be redacted: " + repeatedly_escaped);
      }

      {
        constexpr const char* kSourceNameSecret = "source-name-secret";
        GstElement* source = gst_pipeline_new("auth=source-name-secret");
        require(source != nullptr, "pipeline object must be available for parser test");
        GError* error = g_error_new_literal(GST_RESOURCE_ERROR, GST_RESOURCE_ERROR_NOT_FOUND,
                                            "Resource not found.");
        GstStructure* details = gst_structure_new(
            "neat-error-details", "neat-diagnostic-id", G_TYPE_STRING, "gstreamer.file_not_found",
            "password", G_TYPE_STRING, "hunter2", "auth-token", G_TYPE_STRING, "do-not-store",
            "sig", G_TYPE_STRING, "signed-secret", "api_key", G_TYPE_STRING, "api-secret",
            "access_key", G_TYPE_STRING, "access-secret", "private_key", G_TYPE_STRING,
            "private-secret", "user-pw", G_TYPE_STRING, "rtsp-secret", "user_pw", G_TYPE_STRING,
            "rtsp-secret-underscore", "set-cookie", G_TYPE_STRING, "sessionid=structured-secret",
            "passphrase", G_TYPE_STRING, "structured-srt-secret", "pass", G_TYPE_STRING,
            "structured-pass-secret", "accessToken", G_TYPE_STRING, "camel-access-secret",
            "refreshToken", G_TYPE_STRING, "camel-refresh-secret", "authToken", G_TYPE_STRING,
            "camel-auth-secret", "clientSecret", G_TYPE_STRING, "camel-client-secret",
            "sessionToken", G_TYPE_STRING, "structured-session-secret", "neat_auth_token",
            G_TYPE_STRING, "prefixed-auth-secret", "auth", G_TYPE_STRING, "structured-auth-secret",
            "playback-token", G_TYPE_STRING, "structured-playback-secret", "hdnts", G_TYPE_STRING,
            "structured-hdnts-secret", "stream-key", G_TYPE_STRING, "structured-stream-key-secret",
            "dtype_token", G_TYPE_STRING, "UInt8", "model_signature", G_TYPE_STRING,
            "sha256:model-metadata", "aws_access_key_id", G_TYPE_STRING, "structured-aws-key",
            "awsSecretAccessKey", G_TYPE_STRING, "structured-aws-secret", "OPENVSCODE_SERVER_TOKEN",
            G_TYPE_STRING, "structured-openvscode-secret", "AWSAccessKeyId", G_TYPE_STRING,
            "structured-acronym-aws-key", "AWSSecretAccessKey", G_TYPE_STRING,
            "structured-acronym-aws-secret", "compass", G_TYPE_STRING, "north", nullptr);
        const std::string debug =
            "debug path token=do-not-leak Authorization: Bearer abc123\npassword: hunter2 "
            "api_key='quoted-api-secret' password=\"quoted-password\" user-pw='rtsp-password' "
            "user_pw=rtsp-password-underscore pw=short-password pwd='short-password-d' "
            "json={\"password\":\"json-password\",\"access_token\":\"json-token\"} "
            "escaped={\\\"password\\\":\\\"escaped-json-password\\\","
            "\\\"access_token\\\":\\\"escaped-json-token\\\"} "
            "camel={\"accessToken\":\"camel-json-access\","
            "\"refreshToken\":\"camel-json-refresh\","
            "\"authToken\":\"camel-json-auth\",\"clientSecret\":\"camel-json-client\"} "
            "sessions={\"sessionToken\":\"camel-session-secret\","
            "\"session_token\":\"underscore-session-secret\","
            "\"session-token\":\"hyphen-session-secret\"} "
            "aws={\"SecretAccessKey\":\"camel-aws-secret\","
            "\"awsSecretAccessKey\":\"camel-prefixed-aws-secret\","
            "\"AWSAccessKeyId\":\"acronym-aws-key\","
            "\"AWSSecretAccessKey\":\"acronym-aws-secret\"} "
            "OPENVSCODE_SERVER_TOKEN=raw-openvscode-secret "
            "GITHUB_TOKEN=raw-github-secret "
            "metadata={\"dtype_token\":\"UInt8\",\"model_signature\":\"sha256:metadata\"} "
            "Cookie: sessionid=raw-cookie-secret\n{\"session_cookie\":\"json-cookie-secret\"} "
            "password=(string)\"typed password secret\" "
            "credential='raw credential secret' "
            "credentials=(string)\"typed credential secret\" "
            "X-API-Key: extension-api-secret\n"
            "X_Auth_Token: extension-auth-secret "
            "srt://example.test:9000?passphrase=srt-passphrase-secret "
            R"(multiply={\\\"password\\\":\\\"multiply-password\\\",\\\"accessToken\\\":\\\"multiply-token\\\"})";
        GstMessage* message =
            gst_message_new_error_with_details(GST_OBJECT(source), error, debug.c_str(), details);
        g_error_free(error);

        const RawGstError raw = parse_gst_error_message(message);
        require(raw.source_name.find(kSourceNameSecret) == std::string::npos,
                "raw parser must redact credentials embedded in the source name: " +
                    raw.source_name);
        require_contains(raw.source_name, "auth=<redacted>",
                         "raw parser should preserve a useful redacted source name");
        require(raw.details.at("password") == "<redacted>" &&
                    raw.details.at("auth-token") == "<redacted>" &&
                    raw.details.at("sig") == "<redacted>" &&
                    raw.details.at("api_key") == "<redacted>" &&
                    raw.details.at("access_key") == "<redacted>" &&
                    raw.details.at("private_key") == "<redacted>" &&
                    raw.details.at("user-pw") == "<redacted>" &&
                    raw.details.at("user_pw") == "<redacted>" &&
                    raw.details.at("set-cookie") == "<redacted>" &&
                    raw.details.at("passphrase") == "<redacted>" &&
                    raw.details.at("pass") == "<redacted>" &&
                    raw.details.at("accessToken") == "<redacted>" &&
                    raw.details.at("refreshToken") == "<redacted>" &&
                    raw.details.at("authToken") == "<redacted>" &&
                    raw.details.at("clientSecret") == "<redacted>" &&
                    raw.details.at("sessionToken") == "<redacted>" &&
                    raw.details.at("neat_auth_token") == "<redacted>" &&
                    raw.details.at("auth") == "<redacted>" &&
                    raw.details.at("playback-token") == "<redacted>" &&
                    raw.details.at("hdnts") == "<redacted>" &&
                    raw.details.at("stream-key") == "<redacted>" &&
                    raw.details.at("aws_access_key_id") == "<redacted>" &&
                    raw.details.at("awsSecretAccessKey") == "<redacted>" &&
                    raw.details.at("OPENVSCODE_SERVER_TOKEN") == "<redacted>" &&
                    raw.details.at("AWSAccessKeyId") == "<redacted>" &&
                    raw.details.at("AWSSecretAccessKey") == "<redacted>" &&
                    raw.details.at("dtype_token") == "UInt8" &&
                    raw.details.at("model_signature") == "sha256:model-metadata" &&
                    raw.details.at("compass") == "north",
                "raw parser should redact values whose structured field names are sensitive");
        require_contains(raw.debug, "token=<redacted>", "raw parser should redact credentials");
        require(raw.debug.find("abc123") == std::string::npos &&
                    raw.debug.find("hunter2") == std::string::npos &&
                    raw.debug.find("quoted-api-secret") == std::string::npos &&
                    raw.debug.find("quoted-password") == std::string::npos &&
                    raw.debug.find("rtsp-password") == std::string::npos &&
                    raw.debug.find("short-password") == std::string::npos &&
                    raw.debug.find("json-password") == std::string::npos &&
                    raw.debug.find("json-token") == std::string::npos &&
                    raw.debug.find("escaped-json-password") == std::string::npos &&
                    raw.debug.find("escaped-json-token") == std::string::npos &&
                    raw.debug.find("camel-json-access") == std::string::npos &&
                    raw.debug.find("camel-json-refresh") == std::string::npos &&
                    raw.debug.find("camel-json-auth") == std::string::npos &&
                    raw.debug.find("camel-json-client") == std::string::npos &&
                    raw.debug.find("camel-session-secret") == std::string::npos &&
                    raw.debug.find("underscore-session-secret") == std::string::npos &&
                    raw.debug.find("hyphen-session-secret") == std::string::npos &&
                    raw.debug.find("camel-aws-secret") == std::string::npos &&
                    raw.debug.find("camel-prefixed-aws-secret") == std::string::npos &&
                    raw.debug.find("acronym-aws-key") == std::string::npos &&
                    raw.debug.find("acronym-aws-secret") == std::string::npos &&
                    raw.debug.find("raw-openvscode-secret") == std::string::npos &&
                    raw.debug.find("raw-github-secret") == std::string::npos &&
                    raw.debug.find("multiply-password") == std::string::npos &&
                    raw.debug.find("multiply-token") == std::string::npos &&
                    raw.debug.find("raw-cookie-secret") == std::string::npos &&
                    raw.debug.find("json-cookie-secret") == std::string::npos &&
                    raw.debug.find("typed password secret") == std::string::npos &&
                    raw.debug.find("raw credential secret") == std::string::npos &&
                    raw.debug.find("typed credential secret") == std::string::npos &&
                    raw.debug.find("extension-api-secret") == std::string::npos &&
                    raw.debug.find("extension-auth-secret") == std::string::npos &&
                    raw.debug.find("srt-passphrase-secret") == std::string::npos,
                "raw parser should redact header-style, colon-separated, and quoted credentials");
        require_contains(raw.debug, "\"dtype_token\":\"UInt8\"",
                         "non-secret token-suffixed metadata should remain available");
        require_contains(raw.debug, "\"model_signature\":\"sha256:metadata\"",
                         "non-secret signature metadata should remain available");
        require_contains(raw.debug, R"(\\\"password\\\":\\\"<redacted>\\\")",
                         "multiply escaped credential fields should retain redacted structure");
        require_contains(raw.debug, "api_key='<redacted>'",
                         "quoted credential redaction should preserve only the quote delimiters");
        require_contains(raw.debug, "\"access_token\":\"<redacted>\"",
                         "JSON credential fields should retain structure without their values");
        require_contains(raw.debug, "\\\"access_token\\\":\\\"<redacted>\\\"",
                         "escaped JSON credential fields should retain escaped structure");
        require_contains(raw.debug, "password=(string)\"<redacted>\"",
                         "GStreamer type annotations should remain while values are redacted");
        require_contains(raw.debug, "credential='<redacted>'",
                         "credential aliases should redact quoted raw values");
        require_contains(raw.debug, "credentials=(string)\"<redacted>\"",
                         "plural credential aliases should redact typed raw values");
        require_contains(raw.debug, "X-API-Key: <redacted>",
                         "prefixed API key headers should retain only their field names");
        require_contains(raw.debug, "X_Auth_Token: <redacted>",
                         "prefixed auth token headers should retain only their field names");
        require_contains(raw.debug, "passphrase=<redacted>",
                         "SRT passphrases should retain only their parameter names");
        const NormalizedDiagnostic diagnostic = classify_gst_error(raw);
        require_code(diagnostic, error_codes::kIoOpen);
        require(diagnostic.diagnostic_id == "gstreamer.resource_not_found",
                "resource errors without a source factory should use the generic mapping");

        gst_message_unref(message);
        gst_object_unref(source);
      }

      {
        GstElement* source = gst_pipeline_new("versioned-wire-format");
        require(source != nullptr, "pipeline object must be available for wire-format test");
        GError* error =
            g_error_new_literal(GST_STREAM_ERROR, GST_STREAM_ERROR_FORMAT,
                                "The input tensor does not match the expected input contract.");
        GstStructure* details = gst_structure_new(
            "simaai-neat-error", "neat-schema-version", G_TYPE_UINT, 1U, "neat-diagnostic-id",
            G_TYPE_STRING, "neatprocesscvu.input_contract_mismatch", "neat-reason", G_TYPE_STRING,
            "input_contract_mismatch", "plugin", G_TYPE_STRING, "neatprocesscvu", "node",
            G_TYPE_STRING, "model_0", "stage", G_TYPE_STRING, "model_0", "graph-id", G_TYPE_INT, 17,
            "frame-id", G_TYPE_INT64, static_cast<gint64>(42), "input-name", G_TYPE_STRING,
            "input_tensor", "segment-name", G_TYPE_STRING, "parent", "required-bytes",
            G_TYPE_UINT64, static_cast<guint64>(602112), "actual-bytes", G_TYPE_UINT64,
            static_cast<guint64>(150528), "expected-shape", G_TYPE_STRING, "[3, 224, 224]",
            "expected-layout", G_TYPE_STRING, "CHW", "expected-dtype", G_TYPE_STRING, "Float32",
            "received-shape", G_TYPE_STRING, "[224, 224, 3]", "received-layout", G_TYPE_STRING,
            "HWC", "received-dtype", G_TYPE_STRING, "UInt8", nullptr);
        GstMessage* message =
            gst_message_new_error_with_details(GST_OBJECT(source), error, "wire debug", details);
        g_error_free(error);

        const RawGstError raw = parse_gst_error_message(message);
        require(raw.details.at("neat-schema-version") == "1" &&
                    raw.details.at("expected-layout") == "CHW" &&
                    raw.details.at("received-layout") == "HWC",
                "Core must consume the version-1 plugin wire format");
        const std::string rendered = render_diagnostic_body(classify_gst_error(raw), false);
        require_contains(rendered, "Expected input: shape [3, 224, 224], layout CHW, type Float32",
                         "the production wire format must reach the user-facing diagnostic");

        gst_message_unref(message);
        gst_object_unref(source);
      }

      {
        GstElement* source = gst_pipeline_new("unknown-wire-format");
        require(source != nullptr, "pipeline object must be available for schema-version test");
        GError* error =
            g_error_new_literal(GST_STREAM_ERROR, GST_STREAM_ERROR_FAILED, "Opaque failure.");
        GstStructure* details = gst_structure_new(
            "simaai-neat-error", "neat-schema-version", G_TYPE_UINT, 2U, "neat-diagnostic-id",
            G_TYPE_STRING, "neatprocesscvu.input_contract_mismatch", "expected-shape",
            G_TYPE_STRING, "[3, 224, 224]", nullptr);
        GstMessage* message =
            gst_message_new_error_with_details(GST_OBJECT(source), error, "wire debug", details);
        g_error_free(error);

        const RawGstError raw = parse_gst_error_message(message);
        require(raw.details.empty(),
                "Core must ignore structured fields from unsupported Neat schema versions");
        require(classify_gst_error(raw).diagnostic_id != "neatprocesscvu.input_contract_mismatch",
                "unsupported schema versions must fall back instead of being misinterpreted");

        gst_message_unref(message);
        gst_object_unref(source);
      }

      {
        GError* error = g_error_new_literal(GST_PARSE_ERROR, GST_PARSE_ERROR_NO_SUCH_ELEMENT,
                                            "no element \"doesnotexist\"");
        const NormalizedDiagnostic diagnostic =
            classify_gst_parse_error(error, "doesnotexist ! fakesink");
        g_error_free(error);
        require_code(diagnostic, error_codes::kPluginMissing);
        require_contains(render_diagnostic_body(diagnostic, false), "gst-inspect-1.0 <element>",
                         "missing plugin error should provide a verification command");
      }

      {
        GError* error = g_error_new_literal(GST_PARSE_ERROR, GST_PARSE_ERROR_COULD_NOT_SET_PROPERTY,
                                            "could not set property \"latency\" to \"fast\"");
        const NormalizedDiagnostic diagnostic =
            classify_gst_parse_error(error, "rtspsrc latency=fast ! fakesink");
        g_error_free(error);
        require_code(diagnostic, error_codes::kPropertyInvalid);
        const std::string production = render_diagnostic_body(diagnostic, false);
        require_contains(production, "property is unknown or invalid",
                         "invalid property values should receive property-specific guidance");
        require(production.find("latency") == std::string::npos,
                "production property errors must not echo raw parser messages");
        require_contains(render_diagnostic_body(diagnostic, true), "latency",
                         "debug property errors should retain raw parser messages");
      }

      {
        GError* error = g_error_new_literal(GST_LIBRARY_ERROR, GST_LIBRARY_ERROR_FAILED,
                                            "opaque parser failure custom-value=private");
        const NormalizedDiagnostic diagnostic = classify_gst_parse_error(error, "custom fragment");
        g_error_free(error);
        require_code(diagnostic, error_codes::kParseLaunch);
        const std::string production = render_diagnostic_body(diagnostic, false);
        require(production.find("opaque parser failure") == std::string::npos &&
                    production.find("custom-value") == std::string::npos,
                "production parse errors must not echo raw parser messages");
        const std::string debug = render_diagnostic_body(diagnostic, true);
        require_contains(debug, "opaque parser failure",
                         "debug parse errors should retain raw parser messages");
      }

      {
        const NormalizedDiagnostic diagnostic = classify_gst_error(raw_error(
            "mystage", "gst-library-error-quark", GST_LIBRARY_ERROR_FAILED, "opaque failure"));
        require_code(diagnostic, error_codes::kRuntimeElementFailed);
        require(diagnostic.diagnostic_id == "gstreamer.unclassified_element_failure",
                "unknown errors should use the explicit fallback diagnostic");
        const std::string production = render_diagnostic_body(diagnostic, false);
        require(production.find("opaque failure") == std::string::npos,
                "generic production errors must not echo raw plugin messages");
        const std::string debug = render_diagnostic_body(diagnostic, true);
        require_contains(
            debug, "Technical details:", "debug rendering should include raw technical context");
        require_contains(debug, "opaque failure",
                         "debug rendering should retain the raw plugin message");
      }

      {
        RawGstError raw = raw_error("mystage", "gst-library-error-quark", GST_LIBRARY_ERROR_FAILED,
                                    "opaque failure");
        raw.details["reason"] = "Validated plugin reason";
        const std::string production = render_diagnostic_body(classify_gst_error(raw), false);
        require_contains(production, "Reason: Validated plugin reason",
                         "generic production errors should retain vetted structured reasons");
      }

      {
        const NormalizedDiagnostic diagnostic =
            classify_gst_error(raw_error("mystage", "gst-library-error-quark",
                                         GST_LIBRARY_ERROR_FAILED, "reason=UntrustedRawReason"));
        const std::string production = render_diagnostic_body(diagnostic, false);
        require(production.find("UntrustedRawReason") == std::string::npos,
                "raw reason fields must remain out of production diagnostics");
        require_contains(render_diagnostic_body(diagnostic, true), "UntrustedRawReason",
                         "debug rendering should retain raw reason fields");
      }

      {
        const NormalizedDiagnostic diagnostic = classify_gst_error(
            raw_error("mystage", "gst-library-error-quark", GST_LIBRARY_ERROR_FAILED,
                      "plugin=node config_path=/build/private.cpp dispatcher_code=0x12"));
        const std::string production = render_diagnostic_body(diagnostic, false);
        require(production.find("config_path=") == std::string::npos,
                "generic production errors must not echo raw key/value context");
        require_contains(render_diagnostic_body(diagnostic, true), "Technical details:",
                         "rejected production detail should remain available in debug output");
      }

      {
        const std::string once = error_util::decorate_error(error_codes::kRuntimeElementFailed,
                                                            "A pipeline stage failed.");
        const std::string twice =
            error_util::decorate_error(error_codes::kRuntimeElementFailed, once);
        require(twice == once, "error decoration should be idempotent");

        PullError pull_error;
        error_util::set_pull_error(&pull_error, error_codes::kRuntimePull, once);
        require(pull_error.code == error_codes::kRuntimeElementFailed,
                "typed pull propagation should preserve the original error code");
        require(pull_error.message == once,
                "typed pull propagation should not duplicate the bracketed prefix");

        for (const auto* code : {error_codes::kKernelRequest, error_codes::kKernelUnsupported,
                                 error_codes::kKernelBinding, error_codes::kKernelDependency}) {
          PullError kernel_error;
          const auto message = error_util::decorate_error(code, "A kernel was refused.");
          error_util::set_pull_error(&kernel_error, error_codes::kRuntimeElementFailed, message);
          require(kernel_error.code == code && kernel_error.message == message,
                  std::string(code) + ": pull propagation lost the kernel error code");
        }

        PullError third_party_error;
        error_util::set_pull_error(&third_party_error, error_codes::kRuntimeElementFailed,
                                   "[json.exception.parse_error.101] invalid JSON");
        require(third_party_error.code == error_codes::kRuntimeElementFailed,
                "third-party bracketed text must not replace a stable framework code");
        require_contains(third_party_error.message, "[runtime.element_failed]",
                         "third-party bracketed text should be decorated with the supplied code");

        PullError undeclared_error;
        error_util::set_pull_error(&undeclared_error, error_codes::kRuntimeElementFailed,
                                   "[infra.dispatcher_unavailble] arbitrary exception");
        require(undeclared_error.code == error_codes::kRuntimeElementFailed,
                "undeclared framework-looking prefixes must not replace a canonical code");
        require_contains(undeclared_error.message, "[runtime.element_failed]",
                         "undeclared prefixes should be decorated with the supplied code");
      }

      {
        GraphReport report;
        report.error_code = error_codes::kInputShape;
        report.repro_note = "Expected shape [1, 224, 224, 3], received [1, 224, 224, 1].";
        NeatError source(error_util::decorate_error(report.error_code, report.repro_note), report);
        auto core = std::make_shared<runtime::RunCore>();
        core->graph_request_stop("GraphRun: pipeline push failed");
        core->graph_request_stop(source);

        const std::optional<PullError> propagated = core->graph_last_error_detail();
        require(propagated.has_value(), "graph-backed runs should retain a typed terminal error");
        require(propagated->code == error_codes::kInputShape,
                "graph-backed runs should retain the original error code");
        require(propagated->report.has_value() &&
                    propagated->report->error_code == error_codes::kInputShape,
                "a typed graph failure should replace an earlier untyped push placeholder");

        auto linear_core = std::make_shared<runtime::RunCore>();
        linear_core->set_terminal_error(source);
        const std::optional<PullError> worker_error = linear_core->last_error_detail();
        require(worker_error.has_value(),
                "linear input workers should retain a typed terminal error");
        require(worker_error->code == error_codes::kInputShape,
                "linear input workers should retain the original error code");
        require(worker_error->report.has_value() &&
                    worker_error->report->error_code == error_codes::kInputShape,
                "linear input workers should retain the original error report");
      }

      {
        auto state = std::make_shared<InputStream::State>();
        set_stream_error(*state, "InputStream::push: appsrc push failed");

        bool placeholder_had_report = false;
        try {
          throw_push_failed_with_last_error("InputStream::push", state);
        } catch (const NeatError&) {
          placeholder_had_report = true;
        } catch (const std::runtime_error&) {
        }
        require(!placeholder_had_report,
                "a reportless push placeholder must remain upgradeable by a later bus report");

        GraphReport report;
        report.error_code = error_codes::kMediaCaps;
        report.repro_note = "The input caps do not match the downstream stage.";
        set_stream_error(*state, report.error_code, report.repro_note, report);

        require(state->terminal_error.has_value() && state->terminal_error->report.has_value(),
                "a typed stream error should replace an earlier reportless push failure");
        require(state->terminal_error->code == error_codes::kMediaCaps,
                "a typed stream upgrade should retain the specific error code");
        require(state->terminal_error->report->error_code == error_codes::kMediaCaps,
                "a typed stream upgrade should retain the GraphReport");
      }

      {
        auto parent = std::make_shared<runtime::RunCore>();
        auto child = std::make_shared<runtime::RunCore>();
        PullError placeholder;
        error_util::set_pull_error(&placeholder, error_codes::kRuntimeElementFailed,
                                   "InputStream::push: appsrc push failed");
        child->set_terminal_error(std::move(placeholder));

        std::thread bus_error([child]() {
          std::this_thread::sleep_for(std::chrono::milliseconds(20));
          GraphReport report;
          report.error_code = error_codes::kMediaCaps;
          report.repro_note = "The input caps do not match the downstream stage.";
          PullError typed;
          error_util::set_pull_error(&typed, report.error_code, report.repro_note,
                                     std::move(report));
          child->set_terminal_error(std::move(typed));
        });
        parent->graph_request_stop_from_pipeline(child, "GraphRun: pipeline push failed");
        bus_error.join();

        const std::optional<PullError> propagated = parent->graph_last_error_detail();
        require(propagated.has_value() && propagated->report.has_value(),
                "a graph push failure should wait for the child bus report");
        require(propagated->code == error_codes::kMediaCaps,
                "a graph push failure should propagate the normalized child error");
      }

      {
        auto direct = std::make_shared<runtime::RunCore>();
        PullError placeholder;
        error_util::set_pull_error(&placeholder, error_codes::kRuntimeElementFailed,
                                   "InputStream::push: appsrc push failed");
        direct->set_terminal_error(std::move(placeholder));

        std::thread bus_error([direct]() {
          std::this_thread::sleep_for(std::chrono::milliseconds(20));
          GraphReport report;
          report.error_code = error_codes::kMediaCaps;
          report.repro_note = "The input caps do not match the downstream stage.";
          PullError typed;
          error_util::set_pull_error(&typed, report.error_code, report.repro_note,
                                     std::move(report));
          direct->set_terminal_error(std::move(typed));
        });
        const std::optional<PullError> settled =
            direct->wait_for_report_bearing_error(std::chrono::milliseconds(250));
        bus_error.join();

        require(settled.has_value() && settled->report.has_value(),
                "a direct pull should wait for the report-bearing bus error");
        require(settled->code == error_codes::kMediaCaps,
                "a direct pull should retain the normalized bus error code");
      }

      {
        constexpr const char* kPipelineSecret = "pipeline-password";
        constexpr const char* kQuerySecret = "query-token";
        constexpr const char* kBusSecret = "bus-password";
        constexpr const char* kAuthSecret = "auth-secret";
        constexpr const char* kPlaybackSecret = "playback-secret";
        constexpr const char* kHdntsSecret = "hdnts-secret";
        constexpr const char* kStreamKeySecret = "stream-secret";
        constexpr const char* kUserLabelSecret = "user-label-secret";
        constexpr const char* kElementNameSecret = "element-name-secret";
        constexpr const char* kBusSourceSecret = "bus-source-secret";
        DiagCtx diag;
        diag.pipeline_string =
            "rtspsrc location=\"rtsp://camera:pipeline-password@example.test/live?"
            "access_token=query-token&auth=auth-secret&playback-token=playback-secret&"
            "hdnts=exp=1~hmac=hdnts-secret\" stream-key=stream-secret ! fakesink";
        NodeReport node;
        node.user_label = std::string("camera auth=") + kUserLabelSecret;
        node.backend_fragment = diag.pipeline_string;
        node.elements.push_back(std::string("auth=") + kElementNameSecret);
        diag.node_reports.push_back(std::move(node));
        diag.push_bus("ELEMENT", std::string("rtspsrc0 auth=") + kBusSourceSecret,
                      "password=(string)\"bus-password\"");

        const GraphReport report = diag.snapshot_basic();
        require(diag.pipeline_string.find(kPipelineSecret) != std::string::npos,
                "report redaction must not change the executable pipeline");
        require(
            report.pipeline_string.find(kPipelineSecret) == std::string::npos &&
                report.pipeline_string.find(kQuerySecret) == std::string::npos &&
                report.pipeline_string.find(kAuthSecret) == std::string::npos &&
                report.pipeline_string.find(kPlaybackSecret) == std::string::npos &&
                report.pipeline_string.find(kHdntsSecret) == std::string::npos &&
                report.pipeline_string.find(kStreamKeySecret) == std::string::npos &&
                report.repro_gst_launch.find(kPipelineSecret) == std::string::npos &&
                report.repro_gst_launch.find(kQuerySecret) == std::string::npos &&
                report.repro_gst_launch.find(kAuthSecret) == std::string::npos &&
                report.repro_gst_launch.find(kPlaybackSecret) == std::string::npos &&
                report.repro_gst_launch.find(kHdntsSecret) == std::string::npos &&
                report.repro_gst_launch.find(kStreamKeySecret) == std::string::npos &&
                report.nodes.front().backend_fragment.find(kPipelineSecret) == std::string::npos &&
                report.nodes.front().backend_fragment.find(kAuthSecret) == std::string::npos &&
                report.nodes.front().backend_fragment.find(kPlaybackSecret) == std::string::npos &&
                report.nodes.front().backend_fragment.find(kHdntsSecret) == std::string::npos &&
                report.nodes.front().backend_fragment.find(kStreamKeySecret) == std::string::npos &&
                report.nodes.front().user_label.find(kUserLabelSecret) == std::string::npos &&
                report.nodes.front().elements.front().find(kElementNameSecret) ==
                    std::string::npos &&
                report.bus.front().src.find(kBusSourceSecret) == std::string::npos &&
                report.bus.front().detail.find(kBusSecret) == std::string::npos,
            "report-facing pipeline, node, bus, and repro fields must redact credentials");

        RawGstError source_name_raw = raw_error("identity", "gst-stream-error-quark",
                                                GST_STREAM_ERROR_FAILED, "An element failed.");
        source_name_raw.source_name = std::string("camera auth=") + kBusSourceSecret;
        const std::string rendered_source =
            render_diagnostic_body(classify_gst_error(std::move(source_name_raw)), false);
        require(rendered_source.find(kBusSourceSecret) == std::string::npos,
                "default diagnostic text must redact credentials in stage names");
        require_contains(rendered_source, "Stage: camera auth=<redacted>",
                         "default diagnostic text should keep a useful redacted stage name");

        GraphReport manually_populated;
        manually_populated.pipeline_string = diag.pipeline_string;
        manually_populated.repro_note = "password=serialized-password";
        constexpr const char* kArbitraryFieldSecret = "arbitrary-field-secret";
        const std::string arbitrary_secret = std::string("auth=") + kArbitraryFieldSecret;
        manually_populated.error_code = arbitrary_secret;
        manually_populated.nodes.push_back(NodeReport{
            0, arbitrary_secret, arbitrary_secret, arbitrary_secret, {arbitrary_secret}});
        manually_populated.bus.push_back(
            BusMessage{arbitrary_secret, arbitrary_secret, arbitrary_secret, 0});
        BoundaryFlowStats boundary;
        boundary.boundary_name = arbitrary_secret;
        manually_populated.boundaries.push_back(std::move(boundary));
        manually_populated.caps_dump = arbitrary_secret;
        manually_populated.dot_paths.push_back(arbitrary_secret);
        manually_populated.repro_env = arbitrary_secret;
        manually_populated.has_build_adaptation = true;
        manually_populated.build_adaptation.shape_policy = arbitrary_secret;
        manually_populated.build_adaptation.dynamic_capability = arbitrary_secret;
        manually_populated.build_adaptation.seed_width_origin = arbitrary_secret;
        manually_populated.build_adaptation.seed_height_origin = arbitrary_secret;
        manually_populated.build_adaptation.seed_depth_origin = arbitrary_secret;
        manually_populated.build_adaptation.max_width_origin = arbitrary_secret;
        manually_populated.build_adaptation.max_height_origin = arbitrary_secret;
        manually_populated.build_adaptation.max_depth_origin = arbitrary_secret;
        manually_populated.build_adaptation.byte_guard_origin = arbitrary_secret;
        manually_populated.build_adaptation.actions.push_back(
            BuildAdaptationAction{arbitrary_secret, false, arbitrary_secret, arbitrary_secret});
        const std::string json = manually_populated.to_json();
        require(json.find(kPipelineSecret) == std::string::npos &&
                    json.find(kQuerySecret) == std::string::npos &&
                    json.find(kAuthSecret) == std::string::npos &&
                    json.find(kPlaybackSecret) == std::string::npos &&
                    json.find(kHdntsSecret) == std::string::npos &&
                    json.find(kStreamKeySecret) == std::string::npos &&
                    json.find("serialized-password") == std::string::npos &&
                    json.find(kArbitraryFieldSecret) == std::string::npos,
                "GraphReport JSON serialization must redact every string value at the final "
                "boundary");

        const GraphReport utility_report =
            error_util::make_report(error_codes::kRuntimeElementFailed, "password=summary-password",
                                    diag.pipeline_string, "token=hint-token");
        require(utility_report.pipeline_string.find(kPipelineSecret) == std::string::npos &&
                    utility_report.repro_note.find("summary-password") == std::string::npos &&
                    utility_report.repro_note.find("hint-token") == std::string::npos,
                "generic report construction must redact report-facing credentials");
      }
    }));
