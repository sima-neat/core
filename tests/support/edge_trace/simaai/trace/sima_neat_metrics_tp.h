#pragma once

#include <cstdint>

// Record only the calling thread's handoff, without a live tracing session.
struct sima_neat_edge_message_args {
  std::uint32_t event_type, pipeline_segment_id;
  std::uint64_t run_id_hash, graph_id_hash, message_id, pts_ns, bytes, buffer_addr;
  std::int32_t edge_id, src_runtime_node_id, dst_runtime_node_id;
  std::int64_t frame_id, input_seq, orig_input_seq;
  const char *src_plugin_instance_id, *dst_plugin_instance_id, *src_element, *dst_element;
  const char *src_pad, *dst_pad, *stream_id;
};

inline thread_local std::uint32_t last_edge_event = UINT32_MAX;

inline void tracepoint_sima_neat_edge_message(const sima_neat_edge_message_args* args) {
  last_edge_event = args->event_type;
}
