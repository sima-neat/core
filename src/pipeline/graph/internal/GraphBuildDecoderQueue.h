#pragma once

// A dropping Queue right behind a hardware video decoder on the GStreamer backend
// (DECISIONS.md 70: nodes::Queue(QueueOptions{max_buffers, overflow_policy}) after the decoder
// decides what a camera's surplus frames do). Build plumbing only: no public header, no ABI.
//
// The decoder lends its output pictures (zero-copy) to everything behind it, and decodes only
// while it has a free picture. Unless the pool covers what the decoder keeps for itself plus every
// picture held behind it, the decoder is paced by the application and a leaky queue never sees a
// surplus. For each decoder -> dropping-Queue pair this plan states:
//   - the depth the Queue holds (written explicitly; an unset max_buffers takes Dataflow's depth),
//   - the pool K the decoder needs (num-buffers), from the holds behind it,
//   - which framework async queues around the Queue are left out (the Queue is the thread
//   boundary).
// It matches the decoder and the Queue only; what is specific to a camera (the appsink of an RTSP
// graph) stays in maybe_enable_rtsp_appsink_drop.

#include "pipeline/internal/InputStream.h"
#include "policy/OverflowPolicy.h"

#include <cstddef>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace simaai::neat {

class Node;
struct GraphOptions;

// A typed Queue with a dropping policy (KeepLatest or DropIncoming) directly behind an H.264 or
// H.265 decoder (SimaDecode, H264Decode). Pure node inspection.
struct DecoderQueuePair {
  std::size_t decoder = 0;
  std::size_t queue = 0; // decoder + 1
  OverflowPolicy policy = OverflowPolicy::KeepLatest;
  std::optional<int> max_buffers; // QueueOptions::max_buffers
  int explicit_num_buffers = -1;  // the decoder's num_buffers option; <= 0: unset
  bool zero_copy = false;         // raw_output: the decoder's pictures travel downstream
};

std::vector<DecoderQueuePair>
find_decoder_dropping_queues(const std::vector<std::shared_ptr<Node>>& nodes);

struct DecoderQueueLowering {
  std::size_t decoder = 0;
  std::size_t queue = 0;
  int queue_depth = 0; // what the Queue holds; written into its fragment when unset
  bool write_depth = false;
  int num_buffers = 0; // K: written on the decoder when its num_buffers is unset; 0: not needed
  int held = 0;        // H: the pictures held behind the decoder
  std::string k_terms; // "keep 20 + queue 1 + appsink 1 + ..." for diagnostics
  std::string warning; // non-empty: num_buffers below K (kept), or K above the decoder limit
  std::string note;    // non-empty: K counts a lower bound of what is held behind the Queue
  // Item 3, filled by the RTSP appsink rule: the Output behind the Queue and its appsink values.
  std::optional<std::size_t> output;
  int output_max_buffers = 0;
  bool output_drop = false;
};

// The decoder's own share of its pool at the worst H.264/H.265 stream, the codec's largest
// recommendation, and the holds behind the decoder its recommended pool already covers (see
// GraphBuildDecoderQueue.cpp for where each number comes from).
inline constexpr int kDecoderKeepBound = 20;
inline constexpr int kDecoderRecommendationBound = 22;
inline constexpr int kDefaultPoolCoversHolds = 6;
// The largest pool Core sets on its own (a larger need gets this and a build warning).
inline constexpr int kDecoderAutoPoolMax = 32;
// neatdecoder's num-buffers range ends at 100 (gstneatdecoder.cpp MAX_PLUGIN_OUTPUT_BUFFER): the
// bound for the value a warning advises.
inline constexpr int kDecoderPoolMax = 100;

// The plan for every pair. `run_queue_depth` is RunOptions::queue_depth (Dataflow's depth for an
// unset Queue, with the Output's max_buffers); `stream_opt` is final (after the appsink rules).
std::vector<DecoderQueueLowering>
plan_decoder_queue_lowering(const std::vector<std::shared_ptr<Node>>& nodes,
                            const InputStreamOptions& stream_opt, int run_queue_depth,
                            const GraphOptions* sess_opt);

// True when build_pipeline_full leaves out the framework async queue in front of node `i`: the
// one between the decoder and the Queue, and the one right after the Queue.
bool decoder_queue_skips_async_before(std::span<const DecoderQueueLowering> plan, std::size_t i);

} // namespace simaai::neat
