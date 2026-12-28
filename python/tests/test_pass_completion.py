"""Completion pass: Phase 4 leftovers + Phase 2 metrics + Phase 1 class patches."""

from __future__ import annotations

import json
import time

import model_fixture_helpers as model_fixtures
import numpy as np
import pyneat
import pytest


# ── Phase 4 leftovers ────────────────────────────────────────────────────────────────────────


def test_phase4_leftover_nodes():
  for name in ("h264_caps_fixup", "h264_encode_sw", "pcie_src", "pcie_sink"):
    assert hasattr(pyneat.nodes, name), name
  assert isinstance(pyneat.nodes.h264_caps_fixup(), pyneat.Node)
  assert isinstance(pyneat.nodes.h264_encode_sw(bitrate_kbps=2000), pyneat.Node)
  src_opt = pyneat.PCIeSrcOptions()
  src_opt.queue = 2
  src_opt.buffer_size = 1_000_000
  src_opt.pool_size = 4
  assert src_opt.queue == 2
  assert src_opt.buffer_size == 1_000_000
  assert src_opt.pool_size == 4
  assert isinstance(pyneat.nodes.pcie_src(src_opt), pyneat.Node)
  sink_opt = pyneat.PCIeSinkOptions()
  sink_opt.queue = 2
  sink_opt.transmit_kpi = True
  assert sink_opt.queue == 2
  assert sink_opt.transmit_kpi is True
  for removed_field in (
      "data_buf_name",
      "data_buffer_size",
      "num_buffers",
      "param_buf_name",
      "param_buffer_size",
      "use_multi_buffers",
      "sync",
      "async_state",
      "max_lateness_ns",
      "processing_deadline_ns",
      "qos",
  ):
    assert not hasattr(sink_opt, removed_field)
  assert isinstance(pyneat.nodes.pcie_sink(sink_opt), pyneat.Node)


# ── Phase 2 metrics ──────────────────────────────────────────────────────────────────────────


def test_measure_options_trace_fields():
  opt = pyneat.MeasureOptions()
  opt.plugin_latency_source = pyneat.advanced.MetricsTraceSource.Lttng
  opt.include_edge_latency = True
  opt.include_message_latency = True
  opt.message_latency_source = pyneat.advanced.MetricsTraceSource.Auto
  opt.retain_metrics_trace = True
  opt.metrics_trace_dir = "/tmp/traces"
  assert opt.plugin_latency_source == pyneat.advanced.MetricsTraceSource.Lttng
  assert opt.include_message_latency is True
  assert opt.metrics_trace_dir == "/tmp/traces"


def test_measure_options_logical_batch_size_defaults_to_automatic():
  opt = pyneat.MeasureOptions()
  assert opt.logical_batch_size == 0
  opt.logical_batch_size = 1
  assert opt.logical_batch_size == 1
  assert pyneat.MeasureReport().options.logical_batch_size == 1


@pytest.mark.parametrize("requested, used", [(0, 1), (3, 3), (-2, 1)])
def test_measure_graph_run_reports_logical_batch_size_used(requested, used):
  frame = pyneat.Tensor.from_numpy(np.zeros((16, 16, 3), np.uint8), copy=True,
                                   image_format=pyneat.PixelFormat.RGB)
  graph = pyneat.Graph("measured")
  graph.add(pyneat.nodes.input("in"))
  graph.add(pyneat.nodes.output("out", pyneat.OutputOptions.every_frame(32)))
  run = graph.build([frame])
  options = pyneat.MeasureOptions()
  options.logical_batch_size = requested
  try:
    scope = run.start_measurement(options)
    for _ in range(2):
      assert run.push("in", [frame])
      assert run.pull("out", 5000) is not None
    report = scope.stop()
  finally:
    run.close()
  assert report.options.logical_batch_size == used
  assert report.throughput_batches_per_s > 0
  assert report.throughput_inferences_per_s == report.throughput_batches_per_s * used


def test_measure_plugin_latency_attribution_fields():
  row = pyneat.MeasurePluginLatency()
  for field in ("stream_id", "plugin_instance_id", "source", "attribution_source",
                "mapping_error", "reliable"):
    assert hasattr(row, field), field
  row.reliable = False
  assert row.reliable is False


def test_measure_report_diagnostic_fields():
  report = pyneat.MeasureReport()
  for field in ("plugin_latency_unattributed", "edge_latency", "edge_latency_unattributed",
                "plugin_latency_status", "message_latency_status", "metrics_trace_dir", "warnings",
                "trace_loss_detected", "graph_sample_timing_unkeyed", "graph_sample_timing_misses",
                "path_timing"):
    assert hasattr(report, field), field
  assert list(report.edge_latency) == []
  assert report.path_timing.available is False
  assert report.path_timing.aggregation == "measured_window"


def test_metrics_advanced_types():
  assert hasattr(pyneat.advanced, "MetricsTraceSource")
  for name in ("MeasureEdgeLatency", "MeasurePathStat", "MeasurePathIdentity",
               "MeasurePathNodeArrival", "MeasurePathInterPluginGap", "MeasurePathOutputTail",
               "MeasurePathTiming"):
    assert hasattr(pyneat.advanced, name), name
  for member in ("Auto", "Off", "Lttng"):
    assert hasattr(pyneat.advanced.MetricsTraceSource, member), member
  path = pyneat.advanced.MeasurePathTiming()
  assert path.available is False
  assert path.identity.primary_key == ""


@pytest.mark.parametrize("include_edges", [False, True])
def test_measure_named_graph_window_statistics(include_edges):
  frame = pyneat.Tensor.from_numpy(np.zeros((16, 16, 3), np.uint8), copy=True,
                                   image_format=pyneat.PixelFormat.RGB)
  graph = pyneat.Graph("measured")
  graph.add(pyneat.nodes.input("in"))
  graph.add(pyneat.nodes.output("out", pyneat.OutputOptions.every_frame(32)))
  run = graph.build([frame])
  options = pyneat.MeasureOptions()
  options.include_edge_latency = include_edges
  try:
    scope = run.start_measurement(options)
    for i in range(20):
      assert run.push("in", [frame])
      if include_edges:
        time.sleep(0.002)
      result = run.pull("out", 5000) if i % 2 else run.pull(5000)
      assert result is not None
    report = scope.stop()
    assert report.outputs == report.end_to_end.count == report.counters.inputs_pushed == 20
    assert report.counters.outputs_pulled == 20
    exported = json.loads(report.to_json())["measurement"]
    if include_edges:
      rows = [row for row in report.edge_latency if row.timing_semantics == "queue_residence"]
      assert {row.attribution_source for row in rows} == {"pipeline_input_queue", "graph_sink_queue"}
      for row in rows:
        assert row.reliable and row.samples == 20
        assert row.min_ms <= row.p50_ms <= row.p95_ms <= row.max_ms
      sink = next(row for row in rows if row.attribution_source == "graph_sink_queue")
      assert sink.p50_ms > 0
    else:
      assert not report.edge_latency
    assert report.counters.outputs_ready == exported["counters"]["outputs_ready"] == 20
    assert report.input.push_count == exported["input"]["push_count"] == 20
    assert report.input.avg_push_us > 0
    assert report.frame_gap.count == exported["frame_gap"]["count"] == 19
    assert report.frame_gap.avg_ms > 0
  finally:
    run.close()


# ── Phase 1 class patches ────────────────────────────────────────────────────────────────────


def test_run_advanced_options_new_fields():
  opt = pyneat.RunAdvancedOptions()
  opt.sync_num_buffers_override = 8
  opt.prepare_output_cpu_visible = True
  assert opt.sync_num_buffers_override == 8
  assert opt.prepare_output_cpu_visible is True


def test_input_options_preprocess_meta():
  template = pyneat.PreprocessMetaTemplate()
  template.enabled = True
  template.target_width = 640
  template.target_height = 640
  template.resize_mode = "fit"
  assert template.target_width == 640

  opts = pyneat.InputOptions()
  assert opts.preprocess_meta is None  # std::optional default
  opts.preprocess_meta = template
  assert opts.preprocess_meta is not None
  assert opts.preprocess_meta.resize_mode == "fit"


def test_model_summary_text():
  # S11: text-only summary() alongside structured info().
  path = model_fixtures.strict_model_tar_path("SIMA_RESNET50_TAR")
  model = pyneat.Model(str(path))
  text = model.summary()
  assert isinstance(text, str)
  assert "Model:" in text
  assert "outputs:" in text
