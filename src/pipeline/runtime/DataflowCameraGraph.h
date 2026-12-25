#pragma once
#ifndef SIMA_NEAT_INTERNAL
#error "Internal header. Not part of the public API."
#endif

// The camera part of a graph as the Dataflow compiler qualifies it (DataflowGraphCompiler.cpp):
// chains of camera nodes, the merges that join several of them (GraphLinkPolicy::
// RealtimeLatestByStream into one consumer), and components, each run on a Session of its own.
//
//   chain       one camera's nodes in graph order, from its source (RTSPInput) through its
//               depacketiser, parser, caps fixups and queues to its decoder, and what it feeds
//               directly: Outputs of its units (an encoded tap) and video senders that forward
//               them, Outputs of its end, or a Model's stages. A chain may start at a public Input
//               (pushed units) or end before a decoder (encoded units to an Output).
//   merge       N decoded chains (and pushed Inputs) into one consumer: one frame size, the caps
//               of the edges' GraphLinkOptions, the Model's stages and Outputs behind it.
//   component   what one Session runs: a camera with its own Outputs, or every chain of a merge.
//               A component that is pending (its camera offline at build) holds no other back.
//
// Vertices are the Graph's (DataflowGraphView::vertices); kNoVertex: none. Nothing here touches a
// network or a device.

#include <cstddef>
#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace simaai::neat::runtime {

#pragma GCC visibility push(hidden)

inline constexpr std::size_t kNoCameraVertex = static_cast<std::size_t>(-1);
inline constexpr std::uint32_t kNoCameraMerge = static_cast<std::uint32_t>(-1);
/// The most cameras one merge takes (the runtime's LatestMerge::kMaxInputs).
inline constexpr std::size_t kDataflowMergeInputs = 64;

struct CameraChain {
  std::size_t source = kNoCameraVertex; ///< RTSPInput; kNoCameraVertex: the chain starts at `input`
  std::size_t input = kNoCameraVertex;  ///< the public Input of pushed units, when source is none
  /// Every vertex of the chain in order, the source first: depacketiser, parsers, caps fixups,
  /// queues, the decoder. Not the stages behind it.
  std::vector<std::size_t> nodes;
  std::size_t parser = kNoCameraVertex;  ///< H264Parse / H264ParseAu: its options are read
  std::size_t decoder = kNoCameraVertex; ///< SimaDecode / H264Decode; none: the chain ends encoded
  /// Every CapsRaw behind the decoder: a check of its frames, and no part of the Session; true when
  /// it stands behind a VideoRate, and its rate limits them.
  std::map<std::size_t, bool> caps;
  /// Per vertex that the decoded frames enter: the most frames per second that a VideoRate leaves
  /// of them; 0: all.
  std::map<std::size_t, int> fps;
  [[nodiscard]] int fps_to(std::size_t vertex) const {
    return fps.contains(vertex) ? fps.at(vertex) : 0;
  }
  /// The one Queue behind the decoder, which decides what happens to its frames;
  /// decoded chains only.
  std::size_t frames_queue = kNoCameraVertex;
  std::vector<std::size_t> unit_outputs;  ///< Outputs fed from the units, before parser and decoder
  std::vector<std::size_t> outputs;       ///< Outputs fed from the chain's end
  std::vector<std::size_t> stages;        ///< a lone chain's Model stages behind it, in order
  std::vector<std::size_t> stage_outputs; ///< the Outputs behind those stages
  /// The video senders of its frames, and those that forward its units; in a merge as well.
  std::vector<std::size_t> senders;
  std::string units_stream_id;          ///< that of the link into its decoder; "": none
  std::uint32_t merge = kNoCameraMerge; ///< its merge (CameraGraph::merges), decoded chains only
  std::uint32_t merge_input = 0;        ///< its input's place in that merge
  /// Its edge's stream id into the merge (GStreamer's "stream<i>" when the edge has none); "" if
  /// not merged.
  std::string stream_id;
};

struct CameraMerge {
  std::vector<std::uint32_t> chains; ///< its inputs in order (CameraGraph::chains)
  std::vector<std::size_t> stages;   ///< the Model's stages behind it; empty: to its Outputs
  std::vector<std::size_t> outputs;  ///< the Outputs behind the stages (or behind the merge)
  int max_inflight_per_stream = -1;  ///< the edges' GraphLinkOptions, resolved as GStreamer does
  int max_inflight_total = -1;
  std::vector<bool> counts; ///< per input: counts against the caps (false: a pushed Input)
  /// Public Inputs joined into it: indexes into the qualification's inputs, the merge's
  /// inputs after its cameras', in the order of their edges, and each one's stream id (its edge's,
  /// else GStreamer's "stream<i>" by its place among every edge into the merge).
  std::vector<std::size_t> pushed;
  std::vector<std::string> pushed_streams;
};

struct CameraComponent {
  std::vector<std::uint32_t> chains;    ///< every chain of it (CameraGraph::chains)
  std::uint32_t merge = kNoCameraMerge; ///< at most one merge
};

struct CameraGraph {
  std::vector<CameraChain> chains;
  std::vector<CameraMerge> merges;
  std::vector<CameraComponent> components;
  [[nodiscard]] bool empty() const noexcept {
    return chains.empty();
  }
};

#pragma GCC visibility pop

} // namespace simaai::neat::runtime
