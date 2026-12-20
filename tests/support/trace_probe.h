#pragma once

#include <gst/gst.h>

#include <cstdint>
#include <future>
#include <string>
#include <utility>
#include <vector>

namespace {
namespace trace_fixture {
struct Snapshot {
  std::uint64_t run = 0;
  std::uint64_t graph = 0;
  unsigned segment = 0;
  int runtime_node = -1;
  int public_node = -1;
  std::string instance;
};
struct ProbeState {
  bool enabled = false;
  std::packaged_task<void()> on_enable;
  std::packaged_task<void()> on_disable; // Runs when an enabled session is switched off.
  Snapshot current;
  std::vector<Snapshot> committed;
  std::vector<std::string> writes;
};
struct TraceProbe {
  GstElement parent;
  ProbeState* state;
};
struct TraceProbeClass {
  GstElementClass parent;
};
G_DEFINE_TYPE(TraceProbe, trace_probe, GST_TYPE_ELEMENT)

enum Property { None, Enabled, Run, Graph, Segment, RuntimeNode, PublicNode, Instance };

void set_property(GObject* object, guint id, const GValue* value, GParamSpec* spec) {
  auto& s = *reinterpret_cast<TraceProbe*>(object)->state;
  s.writes.emplace_back(spec->name);
  switch (id) {
  case Enabled: {
    const bool was_enabled = std::exchange(s.enabled, g_value_get_boolean(value) != FALSE);
    if (s.enabled) {
      s.committed.push_back(s.current);
      if (s.on_enable.valid()) {
        auto task = std::move(s.on_enable);
        task();
      }
    } else if (was_enabled && s.on_disable.valid()) {
      auto task = std::move(s.on_disable);
      task();
    }
    break;
  }
  case Run:
    s.current.run = g_value_get_uint64(value);
    break;
  case Graph:
    s.current.graph = g_value_get_uint64(value);
    break;
  case Segment:
    s.current.segment = g_value_get_uint(value);
    break;
  case RuntimeNode:
    s.current.runtime_node = g_value_get_int(value);
    break;
  case PublicNode:
    s.current.public_node = g_value_get_int(value);
    break;
  case Instance:
    s.current.instance = g_value_get_string(value);
    break;
  default:
    G_OBJECT_WARN_INVALID_PROPERTY_ID(object, id, spec);
  }
}
void get_property(GObject* object, guint id, GValue* value, GParamSpec* spec) {
  const auto& s = *reinterpret_cast<TraceProbe*>(object)->state;
  if (id == Enabled)
    g_value_set_boolean(value, s.enabled);
  else if (id == Instance)
    g_value_set_string(value, s.current.instance.c_str());
  else
    G_OBJECT_WARN_INVALID_PROPERTY_ID(object, id, spec);
}
void finalize(GObject* object) {
  delete reinterpret_cast<TraceProbe*>(object)->state;
  G_OBJECT_CLASS(trace_probe_parent_class)->finalize(object);
}
void trace_probe_class_init(TraceProbeClass* klass) {
  auto* object = G_OBJECT_CLASS(klass);
  object->set_property = set_property;
  object->get_property = get_property;
  object->finalize = finalize;
  constexpr auto flags = static_cast<GParamFlags>(G_PARAM_READWRITE | G_PARAM_STATIC_STRINGS);
  g_object_class_install_property(
      object, Enabled, g_param_spec_boolean("trace-enabled", "enabled", "enabled", FALSE, flags));
  g_object_class_install_property(
      object, Run,
      g_param_spec_uint64("trace-run-id-hash", "run", "run", 0, G_MAXUINT64, 0, flags));
  g_object_class_install_property(
      object, Graph,
      g_param_spec_uint64("trace-graph-id-hash", "graph", "graph", 0, G_MAXUINT64, 0, flags));
  g_object_class_install_property(
      object, Segment,
      g_param_spec_uint("trace-segment-id", "segment", "segment", 0, G_MAXUINT, 0, flags));
  g_object_class_install_property(
      object, RuntimeNode,
      g_param_spec_int("trace-runtime-node-id", "runtime", "runtime", -1, G_MAXINT, -1, flags));
  g_object_class_install_property(
      object, PublicNode,
      g_param_spec_int("trace-public-node-id", "public", "public", -1, G_MAXINT, -1, flags));
  g_object_class_install_property(
      object, Instance,
      g_param_spec_string("trace-plugin-instance-id", "instance", "instance", "", flags));
}
void trace_probe_init(TraceProbe* probe) {
  probe->state = new ProbeState;
}
} // namespace trace_fixture
} // namespace
