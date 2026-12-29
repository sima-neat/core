#pragma once
#ifndef SIMA_NEAT_INTERNAL
#error "Internal header. Not part of the public API."
#endif

#include "graph/GraphTypes.h"
#include "pipeline/Run.h"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>

namespace simaai::neat::runtime {

struct ExecutionGraphRuntime;

constexpr std::size_t invalid_edge_index() {
  return static_cast<std::size_t>(-1);
}

enum class TraceGraphMessageEventType : std::uint8_t {
  EdgeSrcPush = 0,
  EdgeSinkRecv = 1,
  QueueIn = 2,
  QueueOut = 3,
  Drop = 4,
  GraphEntry = 5,
  GraphOutputPull = 6,
};

struct TraceGraphMessageArgs {
  const ExecutionGraphRuntime* execution = nullptr;
  std::uint64_t epoch = 0;
  std::uint64_t run_id_hash = 0;
  std::uint64_t graph_id_hash = 0;
  std::size_t edge_index = invalid_edge_index();
  std::int32_t src_runtime_node_id = -1;
  std::int32_t dst_runtime_node_id = -1;
  std::string stream_id;
  std::int64_t frame_id = -1;
  std::int64_t input_seq = -1;
  std::int64_t orig_input_seq = -1;
  std::int64_t pts_ns = -1;
  std::uint64_t message_id = 0;
};

std::optional<TraceGraphMessageArgs>
make_trace_graph_endpoint_args(const ExecutionGraphRuntime* execution, const Sample& sample);
std::optional<TraceGraphMessageArgs>
trace_graph_message_push(const ExecutionGraphRuntime* execution, std::size_t edge_index,
                         const Sample& sample);
void trace_graph_message_receive(const ExecutionGraphRuntime& execution, std::size_t edge_index,
                                 const Sample& sample);
void trace_graph_message_event(TraceGraphMessageEventType type, const TraceGraphMessageArgs& args,
                               std::string_view endpoint = {});

} // namespace simaai::neat::runtime
