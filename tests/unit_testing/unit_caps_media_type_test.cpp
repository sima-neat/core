// The media type a process on the Dataflow backend reads of a caps string without GStreamer
// (CapsTextRead::media_type: Input::output_spec of an InputOptions::caps_override, which a Dataflow
// build still refuses) is the name of the first structure gst_caps_from_string gives, "" where
// GStreamer parses nothing (or ANY, EMPTY, NONE): for the caps strings Core's sources, tests and
// docs use, every prefix of each (so every way a string can be cut short), and the malformed and
// edge cases of GStreamer's grammar below. The reference is GStreamer's, so this process starts
// GStreamer itself; it runs on no backend. Whether the caps are fixed (CapsTextRead::fixed, which
// InputOptions::caps_override must be) is compared with gst_caps_is_fixed for the same strings.

#include "gst/GstInit.h"
#include "pipeline/internal/CapsTextRead.h"
#include "test_main.h"
#include "test_utils.h"

#include <gst/gst.h>

#include <iostream>
#include <string>
#include <vector>

namespace {

std::string gstreamer_media_type(const std::string& caps) {
  GstCaps* parsed = gst_caps_from_string(caps.c_str());
  if (!parsed) {
    return {};
  }
  std::string out;
  if (!gst_caps_is_empty(parsed) && gst_caps_get_size(parsed) > 0) {
    const GstStructure* first = gst_caps_get_structure(parsed, 0);
    const char* name = first ? gst_structure_get_name(first) : nullptr;
    out = name ? name : "";
  }
  gst_caps_unref(parsed);
  return out;
}

bool gstreamer_fixed(const std::string& caps) {
  GstCaps* parsed = gst_caps_from_string(caps.c_str());
  const bool fixed = parsed && gst_caps_is_fixed(parsed);
  if (parsed) {
    gst_caps_unref(parsed);
  }
  return fixed;
}

// Core's own caps strings (sources, tests, docs), the malformed ones included.
const std::vector<std::string> kCore = {
    "application/vnd.simaai.tensor",
    "application/vnd.simaai.tensor(memory:SystemMemory),rank=(int)3,dim0=(int)8,dim1=(int)16,"
    "dim2=(int)3",
    "application/vnd.simaai.tensor, representation=(string)tensor-set, "
    "storage=(string)tensorbuffer",
    "application/vnd.simaai.tensor,dtype=(string)INT8,rank=(int)5,dim0=(int)2,dim1=(int)3,"
    "dim2=(int)4,dim3=(int)5,dim4=(int)6",
    "application/vnd.simaai.tensor,fixture=(int)2",
    "application/vnd.simaai.tensor,format=",
    "application/vnd.simaai.tensor,format=(string)FP32,width=(int)4,height=(int)3,depth=(int)2",
    "application/vnd.simaai.tensor,format=BF16",
    "application/vnd.simaai.tensor,format=EVXX_BFLOAT16,dtype=EVXX_BFLOAT16,rank=3,dim0=1,dim1=16,"
    "dim2=256,shape=(string)\"1,16,256\"",
    "application/vnd.simaai.tensor,representation=tensor-set,storage=tensorbuffer",
    "application/x-rtp",
    "application/x-rtp,media=(string)video,clock-rate=(int)90000,encoding-name=(string)H264",
    "image/jpeg",
    "image/jpeg, width=(int)1920, height=(int)1080, framerate=(fraction)30/1, "
    "parsed=(boolean)true, "
    "pixel-aspect-ratio=(fraction)1/1, interlace-mode=(string)progressive, "
    "colorimetry=(string)2:4:5:1",
    "image/jpeg,parsed=(boolean)true",
    "image/jpeg,width=(int)16,height=(int)16,framerate=(fraction)30/1",
    "image/jpeg,width=160,height=96,framerate=10/1",
    "video/x-h264, width=(int)1280, height=(int)720, framerate=(fraction)30/1, "
    "alignment=(string)au",
    "video/x-h264,parsed=true,stream-format=(string)byte-stream,alignment=(string)au,width=640,"
    "height=360,framerate=30/1",
    "video/x-h264,profile=\"high\"",
    "video/x-h264,stream-format=(string)avc,alignment=(string)au",
    "video/x-h264,stream-format=(string)byte-stream,alignment=(string)au,parsed=(boolean)true",
    "video/x-h265,parsed=(boolean)true,stream-format=(string)byte-stream,alignment=(string)au",
    "video/x-raw(memory:DMABuf),format=(string)BGR ! ",
    "video/x-raw(memory:SystemMemory),format=(string)NV12,width=(int)16,height=(int)8",
    "video/x-raw(memory:SystemMemory),format=NV16",
    "video/x-raw, format=(string)NV12, width=(int)1280, height=(int)720",
    "video/x-raw,format=(string",
    "video/x-raw,format=(string)NV12,width=(int)12,height=(int)10,framerate=(fraction)24/1",
    "video/x-raw,format=BGR,width=16,height=16",
    "video/x-raw,format=ENCODED",
    "video/x-raw,format=GRAY8,width=8,height=8",
    "video/x-raw,format=RGB,width=",
    "video/x-raw,format=RGB,width=16,height=12,framerate=30/1",
};

// GStreamer's grammar at its edges (each checked against gst_caps_from_string when written).
const std::vector<std::string> kEdges = {
    "ANY",
    "EMPTY",
    "NONE",
    "ANY ",
    "Video/x-raw",
    "9video/x-raw",
    "\"video/x-raw\",format=RGB",
    "video/x-raw(",
    "video/x-raw(memory:X",
    "video/x-raw( memory:X)",
    "video/x-raw(memory:X )",
    "video/x-raw(a, b)",
    "video/x-raw(a ,b)",
    "video/x-raw(a\\,b)",
    "video/x-raw(a\\)b",
    "video/x-raw(a\\ b)",
    "video/x-raw(memory:X,)",
    "video/x-raw (memory:X)",
    "video/x-raw(memory:X)w=1",
    "video/x-raw(memory:X) ,w=1",
    "video/x-raw;",
    "video/x-raw; ",
    "video/x-raw;\\ ",
    "video/x-raw;;",
    "video/x-raw;video/x-h264",
    "video/x-raw,",
    "video/x-raw, ,",
    "video/x-raw\\ ,w=1",
    "video/x-raw,w\\ =1",
    "video/x-raw,w=\\ 1",
    "video/x-raw w=1",
    "video/x-raw,w = 1",
    "video/x-raw,w=(int)1.5",
    "video/x-raw,w=(int)0x10",
    "video/x-raw,w=(int)+5",
    "video/x-raw,w=(uint)-5",
    "video/x-raw,w=(int)\"5\"",
    "video/x-raw,w=(string)\"5\"",
    "video/x-raw,w=(string)",
    "video/x-raw,w=( int )5",
    "video/x-raw,w=(\\ int)1",
    "video/x-raw,w=(int64)1",
    "video/x-raw,w=(gint64)1",
    "video/x-raw,w=(foo)1",
    "video/x-raw,w=(fraction)1/0",
    "video/x-raw,w=(boolean)Yes",
    "video/x-raw,w=(boolean)maybe",
    "video/x-raw,w=(bitmask)0x3",
    "video/x-raw,w=(bitmask)x",
    "video/x-raw,w=(flagset)1",
    "video/x-raw,w=(double)nan",
    "video/x-raw,w={1,2}",
    "video/x-raw,w={}",
    "video/x-raw,w={,1}",
    "video/x-raw,w={9,}",
    "video/x-raw,w={,,}",
    "video/x-raw,w={1,,2}",
    "video/x-raw,w={1 2}",
    "video/x-raw,w=(int){1,a}",
    "video/x-raw,w={(int)1,(string)a}",
    "video/x-raw,w={1,{2,3}}",
    "video/x-raw,w=<1,{2,3}>",
    "video/x-raw,w=<1,2>",
    "video/x-raw,w=<[1,2],3>",
    "video/x-raw,w={1}",
    "video/x-raw,format=(string){RGB,BGR}",
    "video/x-raw(ANY),w=1",
    "video/x-raw(ANY)",
    "video/x-raw;bogus_value",
    "bogus_value",
    "video/x-raw,w=< >",
    "video/x-raw,w=<1\\ >",
    "video/x-raw,w=[1,2]",
    "video/x-raw,w=[1,2,3]",
    "video/x-raw,w=[1]",
    "video/x-raw,w=[a,b]",
    "video/x-raw,w=[1,2.5]",
    "video/x-raw,w=[1/2,3/4]",
    "video/x-raw,w=(string)[1,2]",
    "video/x-raw,w=[1,2,]",
    "video/x-raw,w=\"a\\\"b\"",
    "video/x-raw,w=a\"b\"",
    "video/x-raw,w=\"a",
};

} // namespace

RUN_TEST("unit_caps_media_type_test", ([] {
           simaai::neat::gst_init_once();
           std::vector<std::string> cases = kEdges;
           for (const std::string& caps : kCore) {
             for (std::size_t length = 1; length <= caps.size(); ++length) {
               cases.push_back(caps.substr(0, length));
             }
           }
           std::size_t named = 0;
           for (const std::string& caps : cases) {
             const std::string gst = gstreamer_media_type(caps);
             const std::string read =
                 simaai::neat::pipeline_internal::CapsTextRead::media_type(caps);
             require(gst == read,
                     "[" + caps + "]: GStreamer '" + gst + "', without it '" + read + "'");
             const bool fixed = gstreamer_fixed(caps);
             require(fixed == simaai::neat::pipeline_internal::CapsTextRead::fixed(caps),
                     "[" + caps + "]: GStreamer finds it " + (fixed ? "" : "not ") + "fixed");
             named += gst.empty() ? 0U : 1U;
           }
           std::cout << "[same] " << cases.size() << " caps strings, " << named
                     << " with a media type\n";
         }));
