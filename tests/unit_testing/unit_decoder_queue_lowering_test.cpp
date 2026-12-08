#ifndef SIMA_NEAT_INTERNAL
#define SIMA_NEAT_INTERNAL 1
#endif

// A dropping Queue behind a decoder on the GStreamer backend (DECISIONS.md 70): the launch
// strings Core renders (build_pipeline_full, no parse, no device) and the RTSP appsink rule.
// Changed shapes are compared with the string the same nodes render without the plan (today's
// string, the same code with an empty plan); every other graph must get an empty plan, which
// leaves its string byte for byte as it was.

#include "gst/GstInit.h"
#include "nodes/common/Caps.h"
#include "nodes/common/Output.h"
#include "nodes/common/Queue.h"
#include "nodes/io/RTSPInput.h"
#include "nodes/sima/SimaDecode.h"
#include "pipeline/GraphOptions.h"
#include "pipeline/graph/GraphDetail.h"
#include "pipeline/graph/internal/GraphBuildDecoderQueue.h"
#include "pipeline/graph/internal/GraphBuildInternal.h"
#include "test_main.h"
#include "test_utils.h"

#include <cstdlib>
#include <memory>
#include <string>
#include <vector>

namespace {

namespace sn = simaai::neat;
using NodeList = std::vector<std::shared_ptr<sn::Node>>;

constexpr int kRunQueueDepth = 4; // RunOptions::queue_depth default

// A node that calls itself "Queue" but is not the framework's Queue.
class LabelledQueue final : public sn::Node {
public:
  std::string kind() const override {
    return "Queue";
  }
  sn::NodeCapsBehavior caps_behavior() const override {
    return sn::NodeCapsBehavior::Dynamic;
  }
  std::string backend_fragment(int i) const override {
    return "queue name=n" + std::to_string(i) + "_custom max-size-buffers=1 leaky=downstream";
  }
  std::vector<std::string> element_names(int i) const override {
    return {"n" + std::to_string(i) + "_custom"};
  }
};

std::shared_ptr<sn::Node> decoder(sn::SimaDecodeType type = sn::SimaDecodeType::H264,
                                  int num_buffers = -1, bool raw = true) {
  sn::SimaDecodeOptions o;
  o.type = type;
  o.num_buffers = num_buffers;
  o.raw_output = raw;
  o.dec_fps = 30;
  return sn::nodes::SimaDecode(o);
}

std::shared_ptr<sn::Node> queue(std::optional<int> depth, sn::OverflowPolicy policy) {
  return sn::nodes::Queue(sn::QueueOptions{depth, policy});
}

std::shared_ptr<sn::Node> camera() {
  return sn::nodes::RTSPInput("rtsp://127.0.0.1:18564/cam");
}

// What prepare_source_pipeline_from_nodes does for a camera graph, up to the launch string.
struct Rendered {
  sn::InputStreamOptions stream;
  std::vector<sn::DecoderQueueLowering> plan;
  std::string with_plan;
  std::string without_plan;
};

Rendered render(const NodeList& nodes) {
  Rendered r;
  r.stream.public_output_contract = true;
  r.stream.copy_output = false; // the camera's frames leave as zero-copy loans
  sn::graph_build_internal::apply_explicit_public_output_options(r.stream, nodes);
  sn::session_build_maybe_enable_rtsp_appsink_drop(r.stream, nodes);
  const sn::GraphOptions gopt;
  r.plan = sn::session_build_camera_decoder_queue_plan(nodes, r.stream, kRunQueueDepth, &gopt);
  r.with_plan =
      sn::build_pipeline_full(nodes, false, "mysink", true, sn::NameTransform{}, &gopt, r.plan)
          .pipeline_string;
  r.without_plan = sn::build_pipeline_full(nodes, false, "mysink", true, sn::NameTransform{}, &gopt)
                       .pipeline_string;
  return r;
}

std::string replace_once(std::string s, const std::string& from, const std::string& to,
                         const std::string& label) {
  const auto pos = s.find(from);
  require(pos != std::string::npos, label + ": '" + from + "' not in " + s);
  return s.replace(pos, from.size(), to);
}

std::string async_queue(int index) {
  return " ! queue name=queue_neat_async_" + std::to_string(index) +
         " max-size-buffers=5 max-size-bytes=0 max-size-time=0";
}

void require_unchanged(const NodeList& nodes, const std::string& label) {
  const Rendered r = render(nodes);
  require(r.plan.empty(), label + ": the plan must be empty");
  require(r.with_plan == r.without_plan,
          label + ": launch string changed:\n" + r.with_plan + "\nvs\n" + r.without_plan);
}

} // namespace

RUN_TEST(
    "unit_decoder_queue_lowering_test", ([] {
      unsetenv("SIMA_RTSP_ALLOW_BACKPRESSURE");
      unsetenv("SIMA_INPUTSTREAM_USE_APPSINK_CALLBACKS");
      unsetenv("SIMA_ASYNC_QUEUE2_DEPTH");
      sn::gst_init_once();

      // (a) camera -> Queue{1, KeepLatest} -> Output(): no async queue between the decoder and
      // the Queue, appsink 1 / drop. H = queue 1 + appsink 1 + reader 1 + output queue 1 +
      // application 2 = 6: the codec's recommended pool covers it, num-buffers stays unset.
      {
        const Rendered r = render(
            {camera(), decoder(), queue(1, sn::OverflowPolicy::KeepLatest), sn::nodes::Output()});
        require(r.plan.size() == 1 && r.plan[0].held == 6 && r.plan[0].num_buffers == 0,
                "(a) H 6, pool unset: " +
                    (r.plan.empty() ? std::string("no plan") : r.plan[0].k_terms));
        std::string want = replace_once(r.without_plan, async_queue(1), "", "(a)");
        want = replace_once(want, "max-buffers=4 drop=false", "max-buffers=1 drop=true", "(a)");
        require(r.with_plan == want, "(a) launch:\n" + r.with_plan + "\nwant\n" + want);
        require(r.stream.appsink_max_buffers == 1 && r.stream.appsink_drop,
                "(a) InputStream's appsink must be 1 / drop");
      }

      // (b) Queue{3, DropIncoming}: the appsink holds one frame and waits (drop=false), so the
      // Queue alone drops the newcomers. H = 3 + 1 + 1 + 1 + 2 = 8: K = max(22, 20 + 8) = 28.
      {
        const Rendered r = render(
            {camera(), decoder(), queue(3, sn::OverflowPolicy::DropIncoming), sn::nodes::Output()});
        require(r.plan.size() == 1 && r.plan[0].num_buffers == 28, "(b) K must be 28");
        std::string want =
            replace_once(r.without_plan, "dec-fps=30", "dec-fps=30 num-buffers=28", "(b)");
        want = replace_once(want, async_queue(1), "", "(b)");
        want = replace_once(want, "max-buffers=4 drop=false", "max-buffers=1 drop=false", "(b)");
        require(r.with_plan == want, "(b) launch:\n" + r.with_plan + "\nwant\n" + want);
        require(r.stream.appsink_max_buffers == 1 && !r.stream.appsink_drop,
                "(b) InputStream's appsink must be 1 / no drop");
      }

      // (c) camera -> Queue{3, KeepLatest} -> model stages -> Output(): no async queue on
      // either side of the Queue; the stage behind holds 4 inputs in flight (kernel runner
      // slots): H = 3 + 4 = 7, K = max(22, 20 + 7) = 27. The Output is the user's (not behind the
      // Queue). The string still passes the post-processing that parses it after the loop.
      {
        const NodeList nodes = {
            camera(),
            decoder(),
            queue(3, sn::OverflowPolicy::KeepLatest),
            sn::nodes::Custom("neatkernelrunner name=prestage_preproc_0 async=true"),
            sn::nodes::Custom("neatprocessmla name=MLA_0 stage-id=MLA_0 num-buffers=4 "
                              "async=true"),
            sn::nodes::Custom("neatkernelrunner name=boxdecode async=true"),
            sn::nodes::Output()};
        const Rendered r = render(nodes);
        require(r.plan.size() == 1 && r.plan[0].num_buffers == 27,
                "(c) K must be 27: " +
                    (r.plan.empty() ? std::string("no plan") : r.plan[0].k_terms));
        std::string want =
            replace_once(r.without_plan, "dec-fps=30", "dec-fps=30 num-buffers=27", "(c)");
        want = replace_once(want, async_queue(1), "", "(c)");
        want = replace_once(want, async_queue(2), "", "(c)");
        require(r.with_plan == want, "(c) launch:\n" + r.with_plan + "\nwant\n" + want);
        require_contains(r.with_plan, "async=true ! queue name=queue_neat_async_3",
                         "(c) the queues between later stages stay");
        require(r.stream.appsink_max_buffers == 4 && !r.stream.appsink_drop,
                "(c) the Output's own options stay");
        // Sync mode's queue normalisation and the MLA num-buffers check parse it.
        const std::string sync = sn::session_build_clamp_sync_pipeline(r.with_plan, -1);
        require_contains(sync, "leaky=downstream", "(c) sync clamp keeps the leaky Queue");
        require_contains(sync, "num-buffers=27", "(c) sync clamp keeps the pool");
        sn::session_build_enforce_mla_num_buffers(r.with_plan, "(c)");
      }

      // (d) max_buffers unset: Dataflow's depth max(queue_depth 4, Output 4) = 4, written.
      {
        const Rendered r =
            render({camera(), decoder(), queue(std::nullopt, sn::OverflowPolicy::KeepLatest),
                    sn::nodes::Output()});
        require(r.plan.size() == 1 && r.plan[0].queue_depth == 4 && r.plan[0].num_buffers == 29,
                "(d) depth 4, H = 4 + 1 + 1 + 1 + 2 = 9, K = 29");
        require_contains(r.with_plan,
                         "queue name=n2_queue leaky=downstream max-size-buffers=4 "
                         "max-size-bytes=0 max-size-time=0 ! appsink",
                         "(d) explicit depth");
      }

      // (e)-(j) unchanged byte for byte.
      require_unchanged(
          {camera(), decoder(), queue(1, sn::OverflowPolicy::Block), sn::nodes::Output()},
          "(e) Block Queue");
      require_unchanged(
          {camera(), decoder(), queue(std::nullopt, sn::OverflowPolicy::Auto), sn::nodes::Output()},
          "(e2) Auto Queue");
      require_unchanged({camera(), decoder(), sn::nodes::Output()}, "(f) no Queue");
      require_unchanged({sn::nodes::Custom("videotestsrc is-live=true"),
                         queue(1, sn::OverflowPolicy::KeepLatest), sn::nodes::Output()},
                        "(g) non-camera graph with a KeepLatest Queue");
      require_unchanged({camera(), decoder(),
                         sn::nodes::Custom("neatkernelrunner name=prestage_preproc_0 async=true"),
                         sn::nodes::Output()},
                        "(h) camera -> stage, no Queue");
      require_unchanged(
          {camera(), decoder(), std::make_shared<LabelledQueue>(), sn::nodes::Output()},
          "(j) a custom node labelled Queue");
      require_unchanged({camera(), decoder(sn::SimaDecodeType::JPEG),
                         queue(1, sn::OverflowPolicy::KeepLatest), sn::nodes::Output()},
                        "(n2) JPEG decoder (no DPB rule): unchanged");

      // (i) the user's Output options stay; items 1-2 still apply.
      {
        const Rendered r = render({camera(), decoder(), queue(1, sn::OverflowPolicy::KeepLatest),
                                   sn::nodes::Output(sn::OutputOptions::Latest())});
        require(r.plan.size() == 1 && !r.plan[0].output.has_value() && r.plan[0].num_buffers == 0,
                "(i) Latest(): H 6, pool unset, Output untouched");
        require_contains(r.with_plan, "max-buffers=1 drop=true", "(i) Latest() appsink");
        const Rendered e = render({camera(), decoder(), queue(1, sn::OverflowPolicy::KeepLatest),
                                   sn::nodes::Output(sn::OutputOptions::EveryFrame())});
        require(e.stream.appsink_max_buffers == 30 && !e.stream.appsink_drop &&
                    e.plan.size() == 1 && !e.plan[0].output.has_value() &&
                    e.plan[0].num_buffers == 32,
                "(i2) EveryFrame(): H = 1 + 30 + 1 + 30 + 2 = 64, K 84 capped at 32");
        require_contains(e.plan[0].warning, "would need 84", "(i2) the warning names K");
        require_contains(e.plan[0].warning, "set num_buffers = 84", "(i2) one way out");
        require_contains(e.plan[0].warning, "lower the Output's or the Queue's max_buffers",
                         "(i2) the other way out");
        // Queue{1} -> Output(max_buffers 8): H = 1 + 8 + 1 + 8 + 2 = 20, K 40 capped at 32 (board
        // sX2 M2: the recommendation 11 paces the decoder, 40 drops).
        sn::OutputOptions eight;
        eight.max_buffers = 8;
        const Rendered m = render({camera(), decoder(), queue(1, sn::OverflowPolicy::KeepLatest),
                                   sn::nodes::Output(eight)});
        require(m.plan.size() == 1 && m.plan[0].held == 20 && m.plan[0].num_buffers == 32 &&
                    !m.plan[0].warning.empty(),
                "(i3) H 20: K 40 capped at 32, with a warning");
        require_contains(m.with_plan, "num-buffers=32", "(i3) the capped pool is written");
      }

      // (k) explicit num_buffers below K (Queue{3}: H 8, K 28): kept, with a warning naming both.
      {
        const Rendered r = render({camera(), decoder(sn::SimaDecodeType::H264, 20),
                                   queue(3, sn::OverflowPolicy::KeepLatest), sn::nodes::Output()});
        require(r.plan.size() == 1 && r.plan[0].num_buffers == 0, "(k) no rewrite");
        require_contains(r.plan[0].warning, "num_buffers = 20", "(k) warning names 20");
        require_contains(r.plan[0].warning, "the 28 pictures", "(k) warning names 28");
        require_contains(r.with_plan, "num-buffers=20", "(k) the user's value stays");
      }
      // (l) explicit num_buffers above K: kept, no warning.
      {
        const Rendered r = render({camera(), decoder(sn::SimaDecodeType::H264, 40),
                                   queue(3, sn::OverflowPolicy::KeepLatest), sn::nodes::Output()});
        require(r.plan.size() == 1 && r.plan[0].num_buffers == 0 && r.plan[0].warning.empty(),
                "(l) 40 >= 28: kept silently");
        require_contains(r.with_plan, "num-buffers=40", "(l) the user's value stays");
      }

      // (m) the RTSP appsink rule: without a public Output, as before (drop, 1).
      {
        sn::InputStreamOptions s;
        s.public_output_contract = false;
        s.appsink_max_buffers = 0;
        const NodeList nodes = {camera(), decoder(), queue(1, sn::OverflowPolicy::KeepLatest)};
        sn::session_build_maybe_enable_rtsp_appsink_drop(s, nodes);
        require(s.appsink_drop && s.appsink_max_buffers == 1, "(m) no-Output rule unchanged");
      }

      // (n) H.265: same rule as H.264.
      {
        const Rendered r = render({camera(), decoder(sn::SimaDecodeType::H265),
                                   queue(3, sn::OverflowPolicy::KeepLatest), sn::nodes::Output()});
        require(r.plan.size() == 1 && r.plan[0].num_buffers == 28, "(n) H.265 K 28");
        require_contains(r.with_plan, "dec-type=h265", "(n) H.265 decoder");
      }

      // (o) a copying decoder (raw_output=false): its pictures do not travel; no pool,
      // the Queue and the appsink rule still apply.
      {
        const Rendered r = render({camera(), decoder(sn::SimaDecodeType::H264, -1, false),
                                   queue(1, sn::OverflowPolicy::KeepLatest), sn::nodes::Output()});
        require(r.plan.size() == 1 && r.plan[0].num_buffers == 0,
                "(o) no pool for a copying decoder");
        require(r.with_plan.find("num-buffers=") == std::string::npos,
                "(o) no num-buffers written");
      }

      // (p) the Queue as the last node: the framework's appsink is behind it (RTSP rule: 1 frame,
      // replaced under KeepLatest, waiting under DropIncoming); Run's output queue then follows
      // RunOptions::queue_depth (4): H = 1 + appsink 1 + reader 1 + output queue 4 + 2 = 9, K 29.
      {
        const Rendered r = render({camera(), decoder(), queue(1, sn::OverflowPolicy::KeepLatest)});
        require(r.plan.size() == 1 && r.plan[0].num_buffers == 29 && !r.plan[0].output,
                "(p) Queue last, KeepLatest: K 29: " +
                    (r.plan.empty() ? std::string("no plan") : r.plan[0].k_terms));
        require(r.stream.appsink_max_buffers == 1 && r.stream.appsink_drop,
                "(p) framework appsink 1 / drop");
        require(r.with_plan.find("queue_neat_async_1") == std::string::npos,
                "(p) no async queue between the decoder and the Queue");
        const Rendered d =
            render({camera(), decoder(), queue(2, sn::OverflowPolicy::DropIncoming)});
        require(d.plan.size() == 1 && d.plan[0].num_buffers == 30 &&
                    d.stream.appsink_max_buffers == 1 && !d.stream.appsink_drop,
                "(p2) Queue last, DropIncoming: H 10, K 30, framework appsink 1 / waiting");
      }

      // (q) what stands behind the Queue when it is not an Output or a kernel stage: a second
      // typed Queue counts its depth, anything else one picture; both say H is a lower bound.
      {
        const Rendered r = render({camera(), decoder(), queue(1, sn::OverflowPolicy::KeepLatest),
                                   queue(8, sn::OverflowPolicy::Block), sn::nodes::Output()});
        require(r.plan.size() == 1 && r.plan[0].num_buffers == 29 && !r.plan[0].note.empty(),
                "(q) second Queue{8}: H = 1 + 8 = 9, K 29, lower-bound note");
        const Rendered c = render({camera(), decoder(), queue(6, sn::OverflowPolicy::KeepLatest),
                                   sn::nodes::Custom("videoconvert"), sn::nodes::Output()});
        require(c.plan.size() == 1 && c.plan[0].num_buffers == 27 && !c.plan[0].note.empty(),
                "(q2) another node: H = 6 + 1 = 7, K 27, lower-bound note");
      }

      // (r) a file source is not a camera: decoder -> Queue{1, KeepLatest} -> Output unchanged
      // (the application keeps pacing the decoder and receives every frame).
      require_unchanged({sn::nodes::Custom("filesrc location=/tmp/clip.h264 ! h264parse"),
                         decoder(), queue(1, sn::OverflowPolicy::KeepLatest), sn::nodes::Output()},
                        "(r) file -> decoder -> KeepLatest Queue -> Output");

      // (s) SIMA_RTSP_ALLOW_BACKPRESSURE=1 switches the appsink case off (items 1-2 stay):
      // appsink 4 / blocking, H = 1 + 4 + 1 + 4 + 2 = 12, K 32.
      {
        setenv("SIMA_RTSP_ALLOW_BACKPRESSURE", "1", 1);
        const Rendered r = render(
            {camera(), decoder(), queue(1, sn::OverflowPolicy::KeepLatest), sn::nodes::Output()});
        unsetenv("SIMA_RTSP_ALLOW_BACKPRESSURE");
        require(r.stream.appsink_max_buffers == 4 && !r.stream.appsink_drop && r.plan.size() == 1 &&
                    !r.plan[0].output && r.plan[0].num_buffers == 32,
                "(s) backpressure env: appsink untouched, K 32");
      }
    }));
