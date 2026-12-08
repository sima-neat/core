#include "internal/GraphBuildDecoderQueue.h"

#include "internal/GraphBuildInternal.h"
#include "nodes/common/Output.h"
#include "nodes/common/Queue.h"
#include "nodes/common/internal/QueueOptionsAccess.h"
#include "nodes/sima/H264DecodeSima.h"
#include "nodes/sima/SimaDecode.h"
#include "pipeline/GraphOptions.h"

#include <algorithm>
#include <string>

namespace simaai::neat {

namespace {

std::optional<DecoderQueuePair> decoder_of(const Node* node) {
  if (const auto* sima = dynamic_cast<const SimaDecode*>(node)) {
    const SimaDecodeOptions& o = sima->options();
    if (o.type != SimaDecodeType::H264 && o.type != SimaDecodeType::H265) {
      return std::nullopt; // JPEG/MJPEG: no DPB rule for their pool; unchanged.
    }
    DecoderQueuePair p;
    p.explicit_num_buffers = o.num_buffers;
    p.zero_copy = o.raw_output;
    return p;
  }
  if (const auto* legacy = dynamic_cast<const H264Decode*>(node)) {
    DecoderQueuePair p;
    p.explicit_num_buffers = legacy->num_buffers();
    p.zero_copy = legacy->raw_output();
    return p;
  }
  return std::nullopt;
}

} // namespace

std::vector<DecoderQueuePair>
find_decoder_dropping_queues(const std::vector<std::shared_ptr<Node>>& nodes) {
  std::vector<DecoderQueuePair> pairs;
  for (std::size_t i = 0; i + 1 < nodes.size(); ++i) {
    auto pair = decoder_of(nodes[i].get());
    // dynamic_cast, not kind(): a custom node labelled "Queue" never matches.
    const auto* queue = dynamic_cast<const Queue*>(nodes[i + 1].get());
    if (!pair || !queue) {
      continue;
    }
    const QueueOptions q = nodes_internal::queue_options(*queue);
    if (q.overflow_policy != OverflowPolicy::KeepLatest &&
        q.overflow_policy != OverflowPolicy::DropIncoming) {
      continue;
    }
    pair->decoder = i;
    pair->queue = i + 1;
    pair->policy = q.overflow_policy;
    pair->max_buffers = q.max_buffers;
    pairs.push_back(*pair);
  }
  return pairs;
}

// The decoder's pool when a dropping Queue stands behind it. H = the pictures held behind the
// decoder (terms below, each from the code that holds them).
//   H <= kDefaultPoolCoversHolds (6, the "latest" graph: queue 1 + appsink 1 + reader 1 + output
//        queue 1 + application 2): num-buffers stays unset. The pool is the codec's recommendation
//        (codec + held), and the decoder lends `held` plus the DPB slots the stream does not use:
//        board .36 session sX1, 720p L3.1 (recommendation 11 = codec 9 + held 2): unset, 11, 12,
//        16, 22 and 28 all give 3 frames per pull at 30/s in, 10/s out.
//   H above it: K = min(max(R, keep + H), kDecoderAutoPoolMax), where
//   R    kDecoderRecommendationBound = 22: the codec's largest recommendation for H.264/H.265,
//        DPB 16 + 6 (decode_layout.cpp least_buffers; media-s1 NOTES: 1080p L5.1 recommends 22).
//        K >= R, so neatdecoder's "num-buffers below the recommendation can stop output" warning
//        (gstneatdecoder.cpp, explicit count < output_count) cannot happen by construction.
//   keep kDecoderKeepBound = 20: what the decoder keeps for itself at the worst stream,
//        libsimaaidecoder AVC_GetMinOutputBuffersNeeded = DPB + iStack + 2 with DPB <= 16 and
//        iStack 2 (sX1's decoder log: "Output recommendation: codec=9 held=2 total=11" at 720p L3.1
//        = DPB 5 + iStack 2 + 2; the recommendation's `held` is lendable, not kept).
//   kDecoderAutoPoolMax = 32: the most Core takes unasked (above it, a build warning names H, the
//        K it would need and the ways out); sX2 M2 (H 20): the recommendation (11) paces the
//        decoder (1.00 frames per pull), 40 drops (2.83).
// Limit: a stream that really uses its whole DPB can still be paced at the default pool; the fix
// is an explicit num_buffers (the build diagnostics name the value).
std::vector<DecoderQueueLowering>
plan_decoder_queue_lowering(const std::vector<std::shared_ptr<Node>>& nodes,
                            const InputStreamOptions& stream_opt, int run_queue_depth,
                            const GraphOptions* sess_opt) {
  std::vector<DecoderQueueLowering> plan;
  for (const DecoderQueuePair& pair : find_decoder_dropping_queues(nodes)) {
    DecoderQueueLowering l;
    l.decoder = pair.decoder;
    l.queue = pair.queue;
    const std::size_t next = pair.queue + 1;
    const auto* output =
        next < nodes.size() ? dynamic_cast<const Output*>(nodes[next].get()) : nullptr;

    // The Queue's depth. Unset: Dataflow's depth for the same graph
    // (dataflow_camera_frames_depth = the Output's link depth = max(RunOptions::queue_depth,
    // OutputOptions::max_buffers)), written explicitly so both backends hold the same.
    const auto* terminal =
        nodes.empty() ? nullptr : dynamic_cast<const Output*>(nodes.back().get());
    if (pair.max_buffers.has_value()) {
      l.queue_depth = *pair.max_buffers;
    } else {
      const int out_depth = terminal ? terminal->options().max_buffers : 0;
      l.queue_depth = std::max({run_queue_depth, out_depth, 1});
      l.write_depth = true;
    }

    int held = l.queue_depth;
    std::string terms = "queue " + std::to_string(l.queue_depth);
    if (output || next == nodes.size()) {
      // The terminal appsink behind the Queue: the Output's, or the framework's when the Queue is
      // the last node. Behind it: the appsink (stream_opt, after the RTSP appsink rule),
      // InputStream's worker with one sample in hand, InputStream's callback queue (debug path
      // only, InputStreamLifecycle.cpp cb_queue_max), Run's output queue of zero-copy samples
      // (Run.cpp: max = appsink_max_buffers for an explicit Output, RunOptions::queue_depth
      // otherwise; none when the output is copied), and 2 the application may hold.
      const int m = std::max(stream_opt.appsink_max_buffers, 1);
      const int callbacks = inputstream_use_appsink_callbacks_enabled() ? m : 0;
      const int run_queue = output ? m : std::max(run_queue_depth, 1);
      const int out_queue = stream_opt.copy_output ? 0 : run_queue;
      held += m + 1 + callbacks + out_queue + 2;
      terms += " + appsink " + std::to_string(m) + " + reader 1";
      if (callbacks)
        terms += " + callback queue " + std::to_string(callbacks);
      terms += " + output queue " + std::to_string(out_queue) + " + application 2";
      if (output && (stream_opt.appsink_max_buffers != output->options().max_buffers ||
                     stream_opt.appsink_drop != output->options().drop)) {
        l.output = next;
        l.output_max_buffers = stream_opt.appsink_max_buffers;
        l.output_drop = stream_opt.appsink_drop;
      }
    } else {
      // Another node right behind the Queue (no framework queue between them,
      // decoder_queue_skips_async_before). What it holds of the decoder's pictures:
      //  - a stage run by neatkernelrunner: one input per slot until its job finishes, slots =
      //    kernel_runner_capacity (scheduler plugins/gstreamer/element.cpp, Slot::inputs);
      //  - a second typed Queue: its max_buffers (unset: GStreamer's default limits, not
      //    countable here);
      //  - anything else: at least the picture in its hands; what it keeps beyond is not known.
      // Only the first node is counted: H is a lower bound unless that node is a kernel stage.
      const Node* stage = nodes[next].get();
      const std::string fragment = stage->backend_fragment(static_cast<int>(next));
      // No node type names a kernel stage (ModelPack renders its factory as text), so the
      // fragment's first element decides. A stage whose fragment starts with another element is
      // counted as holding 1, with the lower-bound note: K can only come out larger, never
      // smaller, than with the stage recognised.
      if (fragment.rfind("neatkernelrunner", 0) == 0) {
        const int in_flight = static_cast<int>(
            session_build_kernel_runner_capacity(sess_opt ? sess_opt->async_queue_depth : 0));
        held += in_flight;
        terms += " + stage in flight " + std::to_string(in_flight);
      } else if (const auto* second = dynamic_cast<const Queue*>(stage)) {
        const QueueOptions q = nodes_internal::queue_options(*second);
        const int depth = q.max_buffers.value_or(1);
        held += depth;
        terms += " + queue " + std::to_string(depth);
        l.note = "the pictures held behind the decoder are a lower bound: the Queue behind the "
                 "dropping Queue holds " +
                 (q.max_buffers ? std::to_string(*q.max_buffers)
                                : std::string("up to GStreamer's default")) +
                 " and the nodes after it are not counted";
      } else {
        held += 1;
        terms += " + " + stage->kind() + " 1";
        l.note = "the pictures held behind the decoder are a lower bound: " + stage->kind() +
                 " behind the dropping Queue is counted as holding one";
      }
    }

    l.held = held;
    if (pair.zero_copy) {
      const int k = std::max(kDecoderRecommendationBound, kDecoderKeepBound + held);
      l.k_terms = "max(recommendation " + std::to_string(kDecoderRecommendationBound) + ", keep " +
                  std::to_string(kDecoderKeepBound) + " + " + terms + ")";
      if (held <= kDefaultPoolCoversHolds) {
        // The codec's recommended pool covers these holds; num-buffers stays as the user left it.
        if (pair.explicit_num_buffers <= 0 && l.note.empty()) {
          l.note = "decoder pool: the codec's recommendation (" + terms + " = " +
                   std::to_string(held) +
                   " pictures held behind it); if the camera's frames arrive late, set "
                   "num_buffers to the recommendation + " +
                   std::to_string(held - 2) + " (neatdecoder logs the recommendation)";
        }
      } else if (pair.explicit_num_buffers <= 0 && k > kDecoderAutoPoolMax) {
        // Core does not take more of the EV74 space (2 GB, shared with the MLA and every camera)
        // than kDecoderAutoPoolMax pictures unasked: the decoder gets that, and the user is told.
        l.num_buffers = kDecoderAutoPoolMax;
        const std::string way = k <= kDecoderPoolMax
                                    ? "set num_buffers = " + std::to_string(k) + ", or "
                                    : std::string();
        l.warning = std::to_string(held) + " pictures can be held behind the decoder (" + terms +
                    "); it would need " + std::to_string(k) + " (" + l.k_terms + ") and gets " +
                    std::to_string(kDecoderAutoPoolMax) +
                    ", so it can be paced by the application and the Queue may drop late. To fix "
                    "it, " +
                    way + "lower the Output's or the Queue's max_buffers.";
      } else if (pair.explicit_num_buffers <= 0) {
        l.num_buffers = k;
      } else if (pair.explicit_num_buffers < k) {
        // The user's value is kept (a GStreamer graph that builds today keeps building).
        l.warning = "num_buffers = " + std::to_string(pair.explicit_num_buffers) +
                    " is below the " + std::to_string(k) +
                    " pictures the decoder needs with a dropping Queue behind it (" + l.k_terms +
                    " = " + std::to_string(k) +
                    "); the decoder can be paced by the application and the Queue may drop "
                    "nothing. Leave num_buffers unset or set it to " +
                    std::to_string(std::min(k, kDecoderPoolMax)) + " or more.";
      }
    }
    plan.push_back(std::move(l));
  }
  return plan;
}

bool decoder_queue_skips_async_before(std::span<const DecoderQueueLowering> plan, std::size_t i) {
  return std::any_of(plan.begin(), plan.end(), [i](const DecoderQueueLowering& l) {
    return i == l.queue || i == l.queue + 1;
  });
}

} // namespace simaai::neat
