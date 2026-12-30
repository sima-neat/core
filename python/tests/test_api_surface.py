
import importlib
import json
import socket
import warnings

import numpy as np
import pytest

import model_fixture_helpers as model_fixtures
import pyneat

PREPROC_OPTION_FIELDS = (
    "input_shape",
    "output_shape",
    "slice_shape",
    "set_input_shape",
    "set_output_shape",
    "set_slice_shape",
    "has_input_shape",
    "has_output_shape",
    "has_slice_shape",
    "scaled_width",
    "scaled_height",
    "batch_size",
    "normalize",
    "aspect_ratio",
    "tessellate",
    "dynamic_input_dims",
    "input_offset",
    "input_stride",
    "output_stride",
    "q_zp",
    "q_scale",
    "channel_mean",
    "channel_stddev",
    "input_img_type",
    "output_img_type",
    "output_dtype",
    "scaling_type",
    "padding_type",
    "graph_name",
    "node_name",
    "element_name",
    "cpu",
    "next_cpu",
    "debug",
    "upstream_name",
    "graph_input_name",
    "num_buffers",
    "num_buffers_model",
    "num_buffers_locked",
)

QUANT_TESS_OPTION_FIELDS = (
    "config_path",
    "config_json",
    "element_name",
    "num_buffers",
    "num_buffers_model",
    "num_buffers_locked",
)

DEQUANT_OPTION_FIELDS = (
    "element_name",
    "stage_id",
    "model_managed",
    "q_scale",
    "q_zp",
    "num_buffers",
    "num_buffers_model",
    "num_buffers_locked",
)

DETESS_DEQUANT_OPTION_FIELDS = (
    "config_path",
    "config_json",
    "upstream_name",
    "element_name",
    "num_buffers",
    "num_buffers_model",
    "num_buffers_locked",
)

UDP_OUTPUT_OPTION_FIELDS = (
    "host",
    "port",
    "sync",
    "async_",
)

H264_PARSE_OPTION_FIELDS = (
    "config_interval",
    "alignment",
    "stream_format",
    "enforce_caps",
)

UDP_H264_OUTPUT_GROUP_OPTION_FIELDS = (
    "h264_caps",
    "payload_type",
    "config_interval",
    "udp_host",
    "udp_port",
    "udp_sync",
    "udp_async",
)

VIDEO_SENDER_RTP_OPTION_FIELDS = (
    "payload_type",
    "config_interval",
)

VIDEO_SENDER_ENCODER_OPTION_FIELDS = (
    "bitrate_kbps",
    "profile",
    "level",
)

VIDEO_SENDER_OPTION_FIELDS = (
    "host",
    "channel",
    "video_port_base",
    "sync",
    "async_",
    "async",
    "rtp",
    "encoder",
    "is_raw_input",
    "is_encoded_input",
    "width",
    "height",
    "fps",
    "video_port",
)

METADATA_SENDER_OPTION_FIELDS = (
    "host",
    "channel",
    "metadata_port_base",
)

CAMERA_INPUT_OPTION_FIELDS = (
    "camera_name",
    "width",
    "height",
    "framerate_num",
    "framerate_den",
    "format",
    "buffer_name",
    "insert_queue",
    "leaky_queue",
    "queue_depth",
    "allow_cpu_fallback",
    "auto_exposure",
    "auto_white_balance",
    "exposure_time_us",
    "analogue_gain",
    "digital_gain",
    "color_gains",
)


def _strict_resnet50_model_path():
  return model_fixtures.strict_model_tar_path("SIMA_RESNET50_TAR")


def _strict_yolo_model_path():
  return model_fixtures.strict_model_tar_path("SIMA_YOLO_TAR")


def _assert_not_type_error(call):
  try:
    call()
  except Exception as exc:
    assert not isinstance(exc, TypeError), str(exc)


def test_superpoint_named_options_surface():
  options = pyneat.BoxDecodeOptions(pyneat.BoxDecodeType.SuperPoint)
  assert options.decode_type == pyneat.BoxDecodeType.SuperPoint
  assert options.superpoint.profile == pyneat.SuperPointProfile.Auto
  assert options.superpoint.nms_radius == -1
  assert options.superpoint.border_margin == -1
  assert options.superpoint.output_format == pyneat.SuperPointOutputFormat.FeaturePointsV1
  assert hasattr(pyneat.SuperPointProfile, "A65V1")
  assert not hasattr(pyneat.SuperPointProfile, "LegacyA65V1")

  options.detection_threshold = 0.1
  options.top_k = 600
  options.superpoint.profile = pyneat.SuperPointProfile.LightGlueV1
  options.superpoint.nms_radius = 0
  options.superpoint.descriptor_output_dtype = pyneat.TensorDType.Float32
  assert options.superpoint.profile == pyneat.SuperPointProfile.LightGlueV1
  assert options.superpoint.nms_radius == 0
  assert callable(pyneat.decode_superpoint)


def test_graph_only_public_surface():
  assert hasattr(pyneat, "Graph")
  assert not hasattr(pyneat.Graph, "build_fused_realtime_source")
  assert not hasattr(pyneat.Graph, "connect_realtime")
  assert hasattr(pyneat, "GraphOptions")
  assert hasattr(pyneat, "GraphLinkOptions")
  assert not hasattr(pyneat, "RealtimeMuxByStream")
  assert hasattr(pyneat, "GraphLinkPolicy")
  assert not hasattr(pyneat.GraphLinkPolicy, "RealtimeEveryFrameByStream")
  assert hasattr(pyneat, "GraphReport")
  assert hasattr(pyneat, "NeatError")
  assert hasattr(pyneat, "ModelRouteOptions")
  assert hasattr(pyneat, "graphs")
  assert hasattr(pyneat.graphs, "branch")
  assert hasattr(pyneat.graphs, "combine")
  assert hasattr(pyneat.CombinePolicy, "RoundRobin")

  for removed_name in (
      "graph",
      "_graph",
      "Session",
      "SessionError",
      "SessionReport",
      "SessionOptions",
      "ModelSessionOptions",
  ):
    assert not hasattr(pyneat, removed_name)
    with pytest.raises(AttributeError, match="removed|renamed"):
      getattr(pyneat, removed_name)
  with pytest.raises(ModuleNotFoundError):
    importlib.import_module("pyneat._graph")

  assert not hasattr(pyneat.Graph, "add_group")


def test_graph_pythonic_add_and_describe():
  graph = pyneat.Graph()
  graph.add(pyneat.nodes.input())
  graph.add(pyneat.nodes.output())

  text = graph.describe_backend()
  assert isinstance(text, str)
  assert text


def test_graph_rejects_duplicate_node_identity_atomically():
  node = pyneat.nodes.video_scale()
  graph = pyneat.Graph()
  graph.add(node)
  before = graph.describe_backend()

  with pytest.raises(RuntimeError, match="already exists"):
    graph.add(node)

  assert graph.describe_backend() == before


def test_graph_combine_round_robin_surface():
  graph = pyneat.graphs.combine(["left", "right"], "combined", pyneat.CombinePolicy.RoundRobin)
  assert isinstance(graph, pyneat.Graph)
  assert "combine=RoundRobin" in graph.describe()


def test_graph_pythonic_add_graph_and_connect_alias():
  source = pyneat.Graph()
  source.custom_with_role(
      "videotestsrc num-buffers=1 is-live=false ! "
      "video/x-raw,format=RGB,width=16,height=16,framerate=1/1",
      pyneat.InputRole.Source,
  )
  sink = pyneat.Graph()
  sink.add(pyneat.nodes.output())

  spliced = pyneat.Graph()
  assert spliced.add(source) is spliced
  assert spliced.add(sink) is spliced
  assert "videotestsrc" in spliced.describe_backend()

  connected = pyneat.Graph()
  assert connected.connect(source, sink) is connected


def test_graph_link_options_surface():
  opt = pyneat.GraphLinkOptions()
  assert opt.policy == pyneat.GraphLinkPolicy.Default
  opt.policy = pyneat.GraphLinkPolicy.RealtimeLatestByStream
  opt.queue_depth = 7
  opt.stream_id = "camera0"
  assert opt.policy == pyneat.GraphLinkPolicy.RealtimeLatestByStream
  assert opt.queue_depth == 7
  assert opt.stream_id == "camera0"
  opt.max_inflight_per_stream = 4
  opt.max_inflight_total = 16
  assert opt.max_inflight_per_stream == 4
  assert opt.max_inflight_total == 16

  source = pyneat.Graph()
  source.custom_with_role(
      "videotestsrc num-buffers=1 is-live=false ! "
      "video/x-raw,format=RGB,width=16,height=16,framerate=1/1",
      pyneat.InputRole.Source,
  )
  sink = pyneat.Graph()
  sink.add(pyneat.nodes.output())

  connected = pyneat.Graph()
  assert connected.connect(source, sink, opt) is connected


def test_named_graph_endpoint_api_surface():
  source = pyneat.Graph("image")
  assert source.name == "image"
  assert source.set_name("camera") is source
  assert source.name == "camera"
  source.add(pyneat.nodes.input("image"))

  sink = pyneat.Graph("ignored")
  sink.add(pyneat.nodes.output("classes"))

  connected = pyneat.Graph()
  assert connected.connect(source, sink) is connected

  run = pyneat.Run()
  assert run.input_names() == []
  assert run.output_names() == []


def test_prepare_output_cpu_visible_warns_on_true():
  with warnings.catch_warnings():
    warnings.simplefilter("error", DeprecationWarning)
    options = pyneat.RunOptions()
    assert options.advanced.prepare_output_cpu_visible is False
    options.advanced.prepare_output_cpu_visible = False

  with pytest.warns(DeprecationWarning, match=r"prepare_output_cpu_visible is deprecated in 0\.7"):
    options.advanced.prepare_output_cpu_visible = True
  assert options.advanced.prepare_output_cpu_visible is True


def test_run_export_api_surface():
  export_opt = pyneat.RunExportOptions()
  export_opt.label = "surface"
  export_opt.include_metrics = False
  export_opt.include_power = False
  export_opt.include_node_metrics = True
  export_opt.include_plugin_metrics = True
  export_opt.include_empty_node_metrics = False
  export_opt.indent = 0
  export_opt.metadata = [("suite", "api")]
  assert export_opt.label == "surface"
  assert export_opt.metadata == [("suite", "api")]
  assert export_opt.include_empty_node_metrics is False

  auto_opt = pyneat.RunAutoExportOptions()
  auto_opt.path = "/tmp/pyneat_graph_run_surface.json"
  auto_opt.label = "auto"
  auto_opt.include_metrics = True
  auto_opt.include_power = False
  auto_opt.include_node_metrics = True
  auto_opt.include_plugin_metrics = False
  auto_opt.include_empty_node_metrics = True
  auto_opt.indent = 2

  run_opt = pyneat.RunOptions()
  assert run_opt.queue_depth == -1
  run_opt.run_export = auto_opt
  with pytest.warns(DeprecationWarning, match="enable_board_power.* use pyneat.TelemetryMonitor"):
    run_opt.enable_board_power()
  assert not hasattr(run_opt, "enable_metrics")
  assert run_opt.power_monitor.enabled is True
  run_opt.disable_power_monitor()
  assert run_opt.power_monitor.enabled is False
  run_opt.power_monitor = pyneat.modalix_som_power_monitor_options(250)
  assert run_opt.power_monitor.enabled is True
  assert run_opt.run_export.path.endswith("pyneat_graph_run_surface.json")
  assert run_opt.run_export.label == "auto"
  assert run_opt.run_export.include_plugin_metrics is False

  assert not hasattr(pyneat, "RuntimeMetricsOptions")
  assert not hasattr(pyneat, "RuntimeMetrics")
  assert not hasattr(pyneat, "GraphMetricsReport")
  assert not hasattr(pyneat, "build_graph_metrics_report_run_lifetime")

  measure_report = pyneat.MeasureReport()
  measure_report.elapsed_s = 1.0
  counters = pyneat.MeasureCounters()
  counters.outputs_pulled = 2
  measure_report.counters = counters
  measure_report.throughput_batches_per_s = 2.0
  plugin = pyneat.MeasurePluginLatency()
  plugin.backend = "A65"
  plugin.phase = "Run"
  plugin.kernel_name = "identity"
  plugin.runtime_node_id = 0
  plugin.calls = 1
  measure_report.plugin_latency = [plugin]
  assert measure_report.plugin_latency[0].runtime_node_id == 0
  assert hasattr(measure_report, "to_json")
  assert "sima.neat.measure_report" in measure_report.to_json(0)
  assert json.loads(measure_report.to_json(1024))["schema"] == "sima.neat.measure_report"
  with pytest.raises(pyneat.NeatError) as exc:
    measure_report.to_json(1025)
  assert exc.value.error_code == pyneat.ERROR_OPTION_OUT_OF_RANGE

  run = pyneat.Run()
  with pytest.raises(Exception, match="Run has no runtime core"):
    pyneat.run_to_json(run, export_opt)
  with pytest.raises(Exception, match="Run has no runtime core"):
    pyneat.run_to_json(run, measure_report, export_opt)


def test_run_export_invalid_indent_raises_structured_error(tmp_path):
  run = pyneat.Run()
  report = pyneat.MeasureReport()
  options = pyneat.RunExportOptions()
  options.indent = 1025
  path = tmp_path / "invalid-indent.json"

  exports = (
      lambda: pyneat.run_to_json(run, options),
      lambda: pyneat.run_to_json(run, report, options),
      lambda: pyneat.save_run_json(run, str(path), options),
      lambda: pyneat.save_run_json(run, report, str(path), options),
      lambda: run.json(options),
      lambda: run.json(report, options),
      lambda: run.save_json(str(path), options),
      lambda: run.save_json(report, str(path), options),
      lambda: pyneat.graph_run_to_json(run, options),
      lambda: pyneat.graph_run_to_json(run, report, options),
      lambda: pyneat.save_graph_run_json(run, str(path), options),
      lambda: pyneat.save_graph_run_json(run, report, str(path), options),
      lambda: run.graph_run_json(options),
      lambda: run.graph_run_json(report, options),
      lambda: run.save_graph_run_json(str(path), options),
      lambda: run.save_graph_run_json(report, str(path), options),
  )

  for export in exports:
    with pytest.raises(pyneat.NeatError) as exc:
      export()
    assert exc.value.error_code == pyneat.ERROR_OPTION_OUT_OF_RANGE

  assert not path.exists()

  valid_options = pyneat.RunExportOptions()
  with pytest.raises(RuntimeError, match="Run has no runtime core"):
    pyneat.run_to_json(run, valid_options)
  with pytest.raises(RuntimeError, match="Run has no runtime core"):
    run.json(valid_options)
  with pytest.raises(RuntimeError):
    pyneat.save_run_json(run, str(path), valid_options)
  with pytest.raises(RuntimeError):
    run.save_json(str(path), valid_options)
  with pytest.raises(RuntimeError, match="Run has no runtime core"):
    pyneat.graph_run_to_json(run, pyneat.GraphRunExportOptions())
  with pytest.raises(RuntimeError, match="Run has no runtime core"):
    run.graph_run_json(pyneat.GraphRunExportOptions())
  with pytest.raises(RuntimeError):
    pyneat.save_graph_run_json(run, str(path), pyneat.GraphRunExportOptions())
  with pytest.raises(RuntimeError):
    run.save_graph_run_json(str(path), pyneat.GraphRunExportOptions())


def test_execution_plan_api_surface():
  assert hasattr(pyneat.Model, "execution_plan")
  for owner in (pyneat.ModelRunner, pyneat.Graph, pyneat.Run):
    assert not hasattr(owner, "execution_plan"), owner.__name__

  plan = pyneat.ExecutionPlan()
  assert plan.schema_version == 1
  assert plan.to_json(-1) == "{}"
  assert json.loads(plan.to_json(1024)) == {}
  with pytest.raises(pyneat.NeatError) as exc:
    plan.to_json(1025)
  assert exc.value.error_code == pyneat.ERROR_OPTION_OUT_OF_RANGE


def test_public_graph_connect_no_runtime_port_overload():
  source = pyneat.Graph("image")
  source.add(pyneat.nodes.input("image"))

  sink = pyneat.Graph("classes")
  sink.add(pyneat.nodes.output("classes"))

  app = pyneat.Graph()
  app.connect(source, sink)
  assert "endpoint image -> classes" in app.describe()

  with pytest.raises(TypeError):
    app.connect(source, sink, "out", "in")
  assert not hasattr(pyneat.Graph, "connect_port")


def test_missing_model_archive_reports_model_not_found(tmp_path):
  missing = tmp_path / "does_not_exist_mpk.tar.gz"
  with pytest.raises(pyneat.NeatError) as error:
    pyneat.Model(missing)
  assert error.value.error_code == pyneat.ERROR_MODEL_NOT_FOUND
  message = str(error.value)
  assert str(missing) in message and "Correct the model path" in message
  assert "invalid_archive" not in message


def test_model_accepts_os_pathlike():
  # Both constructors take any os.PathLike, so callers need no str() conversion.
  # Equal mpk_json_path proves the path reaches ModelPack identically either way.
  model_path = _strict_yolo_model_path()
  assert hasattr(model_path, "__fspath__")

  from_path = pyneat.Model(model_path)
  from_str = pyneat.Model(str(model_path))
  assert from_path.info().mpk_json_path == from_str.info().mpk_json_path

  # Overload resolution only; a missing archive keeps this off the load path.
  _assert_not_type_error(
      lambda: pyneat.Model(model_path.with_name("nonexistent.tar.gz"), pyneat.ModelOptions())
  )


def test_model_graph_fragment_and_direct_graph_add():
  model = pyneat.Model(str(_strict_yolo_model_path()))

  fragment = model.graph()
  backend = fragment.describe_backend().lower()
  assert "processmla" in backend
  assert "appsrc" not in backend
  assert "appsink" not in backend

  graph = pyneat.Graph()
  assert graph.add(model) is graph
  direct_backend = graph.describe_backend().lower()
  assert "processmla" in direct_backend
  assert "appsrc" not in direct_backend
  assert "appsink" not in direct_backend


def test_model_option_structs_are_mutable():
  opt = pyneat.ModelOptions()
  opt.preprocess.input_max_width = 1920
  opt.preprocess.input_max_height = 1080
  opt.boxdecode_original_width = 1280
  opt.boxdecode_original_height = 720
  opt.boxdecode_resize_mode = pyneat.ResizeMode.Letterbox

  assert opt.preprocess.input_max_width == 1920
  assert opt.preprocess.input_max_height == 1080
  assert opt.boxdecode_original_width == 1280
  assert opt.boxdecode_original_height == 720
  assert opt.boxdecode_resize_mode == pyneat.ResizeMode.Letterbox


def test_model_options_decode_defaults():
  opt = pyneat.ModelOptions()

  assert opt.decode_type == pyneat.BoxDecodeType.Unspecified
  assert opt.decode_type_option == pyneat.BoxDecodeTypeOption.Auto
  assert opt.score_threshold == 0.0
  assert opt.nms_iou_threshold == 0.0
  assert opt.top_k == 0
  assert opt.num_classes == 0


def test_benchmark_options_are_mutable():
  opt = pyneat.BenchmarkOptions()

  assert opt.num_samples == 100
  assert opt.original_width is None
  assert opt.original_height is None
  assert opt.resize_mode is None
  assert opt.include_plugin_latency is False
  assert opt.min_duration_ms == 10000
  assert opt.include_mla_layer_stats is False
  assert opt.include_mla_stage_stats is False
  assert opt.inputs == []

  opt.num_samples = 7
  opt.original_width = 1920
  opt.original_height = 1080
  opt.resize_mode = pyneat.ResizeMode.Letterbox
  opt.include_plugin_latency = True
  opt.min_duration_ms = 0
  opt.include_mla_layer_stats = True
  opt.include_mla_stage_stats = True

  assert opt.num_samples == 7
  assert opt.original_width == 1920
  assert opt.original_height == 1080
  assert opt.resize_mode == pyneat.ResizeMode.Letterbox
  assert opt.include_plugin_latency is True
  assert opt.min_duration_ms == 0
  assert opt.include_mla_layer_stats is True
  assert opt.include_mla_stage_stats is True


def test_benchmark_options_hold_provided_inputs():
  opt = pyneat.BenchmarkOptions()
  image = pyneat.Tensor.from_numpy(np.zeros((720, 1280, 3), dtype=np.uint8), copy=True,
                                   image_format=pyneat.PixelFormat.BGR,
                                   memory=pyneat.TensorMemory.CPU)
  features = pyneat.Tensor.from_numpy(np.ones((1, 256), dtype=np.float32), copy=True,
                                      memory=pyneat.TensorMemory.CPU)

  opt.inputs = [image, features]

  assert [list(t.shape) for t in opt.inputs] == [[720, 1280, 3], [1, 256]]
  # The getter returns a copy; assign a new list to change the inputs.
  opt.inputs.append(image)
  assert len(opt.inputs) == 2
  opt.inputs = []
  assert opt.inputs == []
  with pytest.raises(TypeError):
    opt.inputs = [np.zeros((4, 4, 3), dtype=np.uint8)]


def test_benchmark_report_exposes_telemetry():
  report = pyneat.BenchmarkReport()

  for field in ("latency_ms", "latency_p50_ms", "latency_p95_ms", "latency_p99_ms", "fps",
                "avg_power_watts", "energy_joules", "peak_power_watts", "throughput_duration_ms"):
    assert getattr(report, field) == 0.0, field
  assert report.throughput_samples == 0
  assert report.input == ""

  telemetry = report.telemetry
  assert isinstance(telemetry, pyneat.Telemetry)
  assert telemetry.status == ""
  assert telemetry.samples == 0
  assert telemetry.duration_ms == 0.0
  for field in ("power_som_watts", "power_mla_watts", "die_temperature_max_c", "cpu_usage_pct",
                "mla_memory_mib", "ev74_memory_mib", "linux_memory_used_mib"):
    metric = getattr(telemetry, field)
    assert isinstance(metric, pyneat.TelemetryStats), field
    assert (metric.samples, metric.mean, metric.minimum, metric.maximum, metric.last) == (
        0, 0.0, 0.0, 0.0, 0.0)
  for field in ("power_rails_watts", "die_temperatures_c", "board_temperatures_c",
                "cpu_cores_usage_pct"):
    assert getattr(telemetry, field) == [], field


def test_input_stage_option_structs_expose_expected_fields():
  pre = pyneat.PreprocOptions()
  quant_tess = pyneat.QuantTessOptions()

  for field in PREPROC_OPTION_FIELDS:
    assert hasattr(pre, field), field
  for field in QUANT_TESS_OPTION_FIELDS:
    assert hasattr(quant_tess, field), field


def test_postprocess_stage_option_structs_expose_expected_fields():
  dequant = pyneat.DequantOptions()
  detess = pyneat.DetessDequantOptions()

  for field in DEQUANT_OPTION_FIELDS:
    assert hasattr(dequant, field), field
  for field in DETESS_DEQUANT_OPTION_FIELDS:
    assert hasattr(detess, field), field


def test_output_stage_option_structs_expose_expected_fields():
  udp = pyneat.UdpOutputOptions()
  parse = pyneat.H264ParseOptions()
  group = pyneat.UdpH264OutputGroupOptions()
  video_rtp = pyneat.VideoSenderRtpOptions()
  video_encoder = pyneat.VideoSenderEncoderOptions()
  video_sender = pyneat.VideoSenderOptions.h264_rtp_udp_from_raw(640, 480, 30)
  metadata_sender = pyneat.MetadataSenderOptions()
  metadata_send = pyneat.MetadataSenderSendOptions()

  for field in UDP_OUTPUT_OPTION_FIELDS:
    assert hasattr(udp, field), field
  assert hasattr(udp, "async"), "async"

  for field in H264_PARSE_OPTION_FIELDS:
    assert hasattr(parse, field), field

  for field in UDP_H264_OUTPUT_GROUP_OPTION_FIELDS:
    assert hasattr(group, field), field

  for field in VIDEO_SENDER_RTP_OPTION_FIELDS:
    assert hasattr(video_rtp, field), field

  for field in VIDEO_SENDER_ENCODER_OPTION_FIELDS:
    assert hasattr(video_encoder, field), field

  for field in VIDEO_SENDER_OPTION_FIELDS:
    assert hasattr(video_sender, field), field

  for field in METADATA_SENDER_OPTION_FIELDS:
    assert hasattr(metadata_sender, field), field
  assert hasattr(metadata_send, "nonblocking")
  assert metadata_send.nonblocking is True

  assert hasattr(pyneat, "H264ParseAlignment")
  assert hasattr(pyneat, "H264ParseStreamFormat")
  assert hasattr(pyneat, "VideoSenderRtpOptions")
  assert hasattr(pyneat, "VideoSenderEncoderOptions")
  assert hasattr(pyneat, "VideoSenderOptions")
  assert hasattr(pyneat, "MetadataSenderOptions")
  assert hasattr(pyneat, "MetadataSenderSendOptions")
  assert hasattr(pyneat, "MetadataSenderStats")
  assert hasattr(pyneat, "MetadataSender")
  assert hasattr(pyneat.groups, "video_sender")

  for removed_name in (
      "OptiViewObject",
      "OptiViewChannelOptions",
      "UdpOutputGraphOptions",
      "OptiViewOutputGraphOptions",
      "OptiViewJsonInput",
      "OptiViewJsonResult",
      "OptiViewJsonOutput",
      "OptiViewOutputGraph",
      "OptiViewMakeJson",
  ):
    assert not hasattr(pyneat, removed_name)


def test_camera_input_surface_is_exposed():
  assert hasattr(pyneat, "CameraInputOptions")
  assert hasattr(pyneat.nodes, "camera_input")

  opt = pyneat.CameraInputOptions()
  for field in CAMERA_INPUT_OPTION_FIELDS:
    assert hasattr(opt, field), field
  assert not hasattr(opt, "capture_buffer_count")

  opt.camera_name = "imx477 5-001a"
  opt.width = 1280
  opt.height = 720
  opt.framerate_num = 60
  opt.framerate_den = 1
  opt.format = "NV12"
  opt.buffer_name = "camera0"
  opt.queue_depth = 4
  opt.allow_cpu_fallback = True

  assert opt.camera_name == "imx477 5-001a"
  assert opt.width == 1280
  assert opt.height == 720
  assert opt.framerate_num == 60
  assert opt.format == "NV12"
  assert opt.buffer_name == "camera0"
  assert opt.queue_depth == 4
  assert opt.allow_cpu_fallback is True
  opt.camera_name = None
  assert opt.camera_name is None

  node = pyneat.nodes.camera_input(opt, capture_buffer_count=32)
  assert isinstance(node, pyneat.Node)
  assert node.kind() == "CameraInput"
  assert node.input_role() == pyneat.InputRole.Source
  with pytest.raises(ValueError, match="128-buffer provider limit"):
    pyneat.nodes.camera_input(opt, capture_buffer_count=129)


def test_usb_camera_input_surface_is_exposed():
  assert isinstance(pyneat.usb_camera_ids(), list)

  opt = pyneat.UsbCameraInputOptions()
  assert opt.camera_name == ""
  assert (opt.width, opt.height, opt.framerate_num, opt.framerate_den) == (1920, 1080, 30, 1)
  assert opt.buffer_name == "camera" and not hasattr(opt, "allow_cpu_fallback")
  assert not hasattr(opt, "output") and not hasattr(pyneat, "UsbCameraOutput")
  assert not hasattr(pyneat.groups, "usb_camera_input")
  assert {"device", "decoded_format"} <= set(dir(pyneat.UsbCameraInfo))
  # A 4:2:2 camera's NV16 decode feeds Model preprocessing directly.
  assert pyneat.PreprocessColorFormat.NV16 != pyneat.PreprocessColorFormat.NV12
  # Options are validated before any camera is touched.
  with pytest.raises(ValueError, match="requires camera_name"):
    pyneat.nodes.usb_camera_input(opt)
  with pytest.raises(ValueError, match="requires camera_name"):
    pyneat.usb_camera_info(opt)
  opt.camera_name = "/base/pci@7000000000-3.1:1.0-046d:08e5"
  opt.width = 0
  with pytest.raises(ValueError, match="nonzero width"):
    pyneat.nodes.usb_camera_input(opt)
  # The probe-once overload reuses usb_camera_info()'s result.
  doc = pyneat.nodes.usb_camera_input.__doc__
  assert "info:" in doc and "UsbCameraInfo" in doc


def test_input_stage_option_struct_constructors_accept_expected_args():
  model_path = _strict_resnet50_model_path()
  assert model_path.exists(), f"missing fixture: {model_path}"

  model = pyneat.Model(str(model_path))

  _assert_not_type_error(lambda: pyneat.PreprocOptions())
  _assert_not_type_error(lambda: pyneat.PreprocOptions(model))
  _assert_not_type_error(lambda: pyneat.QuantTessOptions())
  _assert_not_type_error(lambda: pyneat.QuantTessOptions(model))
  _assert_not_type_error(lambda: pyneat.DequantOptions())
  _assert_not_type_error(lambda: pyneat.DequantOptions(model))


def test_postprocess_stage_option_struct_constructors_accept_expected_args(tmp_path):
  model_path = _strict_yolo_model_path()
  model = pyneat.Model(str(model_path))

  _assert_not_type_error(lambda: pyneat.DetessDequantOptions())
  _assert_not_type_error(lambda: pyneat.DetessDequantOptions(model))


def test_output_stage_option_struct_constructors_accept_expected_args():
  _assert_not_type_error(lambda: pyneat.UdpOutputOptions())
  _assert_not_type_error(lambda: pyneat.H264ParseOptions())
  _assert_not_type_error(lambda: pyneat.UdpH264OutputGroupOptions())
  _assert_not_type_error(lambda: pyneat.VideoSenderRtpOptions())
  _assert_not_type_error(lambda: pyneat.VideoSenderEncoderOptions())
  _assert_not_type_error(lambda: pyneat.VideoSenderOptions.h264_rtp_udp_from_raw(640, 480, 30))
  _assert_not_type_error(lambda: pyneat.VideoSenderOptions.h264_rtp_udp_from_encoded())
  _assert_not_type_error(lambda: pyneat.VideoSenderOptions.passthrough(pyneat.RtspCodec.H264))
  _assert_not_type_error(lambda: pyneat.VideoSenderOptions.passthrough(pyneat.RtspCodec.H265))
  _assert_not_type_error(lambda: pyneat.MetadataSenderOptions())
  _assert_not_type_error(lambda: pyneat.MetadataSenderSendOptions())
  _assert_not_type_error(lambda: pyneat.MetadataSender(pyneat.MetadataSenderOptions()))


def test_input_stage_option_structs_are_mutable():
  pre = pyneat.PreprocOptions()
  pre.input_shape = [240, 320, 3]
  pre.output_shape = [640, 640, 3]
  pre.slice_shape = [32, 128, 3]

  quant_tess = pyneat.QuantTessOptions()
  quant_tess.element_name = "qt"
  quant_tess.config_json = {"node_name": "quanttess"}

  assert pre.input_shape == [240, 320, 3]
  assert pre.output_shape == [640, 640, 3]
  assert pre.slice_shape == [32, 128, 3]
  assert pre.has_input_shape() is True
  assert pre.has_output_shape() is True
  assert pre.has_slice_shape() is True

  assert quant_tess.element_name == "qt"
  assert quant_tess.config_json["node_name"] == "quanttess"
  quant_tess.config_json = None
  assert quant_tess.config_json is None


def test_postprocess_stage_option_structs_are_mutable():
  detess = pyneat.DetessDequantOptions()
  detess.config_path = "/tmp/detess.json"
  detess.config_json = {"node_name": "detessdequant_0"}
  detess.upstream_name = "mla_0"
  detess.element_name = "detessdequant_0"
  detess.num_buffers = 4
  detess.num_buffers_model = 4
  detess.num_buffers_locked = True

  assert detess.config_path == "/tmp/detess.json"
  assert detess.config_json["node_name"] == "detessdequant_0"
  detess.config_json = None
  assert detess.config_json is None
  assert detess.upstream_name == "mla_0"
  assert detess.element_name == "detessdequant_0"
  assert detess.num_buffers == 4
  assert detess.num_buffers_model == 4
  assert detess.num_buffers_locked is True


def test_output_stage_option_structs_are_mutable():
  udp = pyneat.UdpOutputOptions()
  udp.host = "10.0.0.5"
  udp.port = 5500
  udp.sync = True
  udp.async_ = False

  parse = pyneat.H264ParseOptions()
  parse.config_interval = 2
  parse.alignment = pyneat.H264ParseAlignment.AU
  parse.stream_format = pyneat.H264ParseStreamFormat.ByteStream
  parse.enforce_caps = True

  group = pyneat.UdpH264OutputGroupOptions()
  group.h264_caps = 'video/x-h264,profile="high"'
  group.payload_type = 97
  group.config_interval = 2
  group.udp_host = "127.0.0.1"
  group.udp_port = 5600
  group.udp_sync = False
  group.udp_async = False

  video_rtp = pyneat.VideoSenderRtpOptions()
  video_rtp.payload_type = 98
  video_rtp.config_interval = 3

  video_encoder = pyneat.VideoSenderEncoderOptions()
  video_encoder.bitrate_kbps = 2500
  video_encoder.profile = "main"
  video_encoder.level = "4.1"

  video_sender = pyneat.VideoSenderOptions.h264_rtp_udp_from_raw(640, 480, 30)
  video_sender.host = "127.0.0.1"
  video_sender.channel = 2
  video_sender.video_port_base = 9200
  video_sender.sync = False
  video_sender.async_ = False
  video_sender.rtp = video_rtp
  video_sender.encoder = video_encoder

  encoded_sender = pyneat.VideoSenderOptions.passthrough(pyneat.RtspCodec.H264)
  h265_encoded_sender = pyneat.VideoSenderOptions.passthrough(pyneat.RtspCodec.H265)

  metadata_sender = pyneat.MetadataSenderOptions()
  metadata_sender.host = "127.0.0.1"
  metadata_sender.channel = 2
  metadata_sender.metadata_port_base = 9300

  assert udp.host == "10.0.0.5"
  assert udp.port == 5500
  assert udp.sync is True
  assert udp.async_ is False
  assert getattr(udp, "async") is False

  assert parse.config_interval == 2
  assert parse.alignment == pyneat.H264ParseAlignment.AU
  assert parse.stream_format == pyneat.H264ParseStreamFormat.ByteStream
  assert parse.enforce_caps is True
  assert encoded_sender.rtp.payload_type == 96
  assert h265_encoded_sender.rtp.payload_type == 98
  assert h265_encoded_sender.is_encoded_input() is True
  assert h265_encoded_sender.is_raw_input() is False

  assert group.h264_caps == 'video/x-h264,profile="high"'
  assert group.payload_type == 97
  assert group.config_interval == 2
  assert group.udp_host == "127.0.0.1"
  assert group.udp_port == 5600
  assert group.udp_sync is False
  assert group.udp_async is False

  assert video_rtp.payload_type == 98
  assert video_rtp.config_interval == 3

  assert video_encoder.bitrate_kbps == 2500
  assert video_encoder.profile == "main"
  assert video_encoder.level == "4.1"

  assert video_sender.is_raw_input() is True
  assert video_sender.is_encoded_input() is False
  assert video_sender.width == 640
  assert video_sender.height == 480
  assert video_sender.fps == 30
  assert video_sender.host == "127.0.0.1"
  assert video_sender.channel == 2
  assert video_sender.video_port_base == 9200
  assert video_sender.video_port == 9202
  assert video_sender.sync is False
  assert video_sender.async_ is False
  assert getattr(video_sender, "async") is False
  assert video_sender.rtp.payload_type == 98
  assert video_sender.encoder.profile == "main"

  assert encoded_sender.is_raw_input() is False
  assert encoded_sender.is_encoded_input() is True
  assert isinstance(pyneat.groups.video_sender(video_sender), pyneat.Graph)
  assert isinstance(pyneat.groups.video_sender(encoded_sender), pyneat.Graph)

  assert metadata_sender.host == "127.0.0.1"
  assert metadata_sender.channel == 2
  assert metadata_sender.metadata_port_base == 9300


def test_input_stage_node_factories_present_and_accept_expected_args():
  assert hasattr(pyneat.nodes, "preproc")
  assert hasattr(pyneat.nodes, "quant_tess")

  _assert_not_type_error(lambda: pyneat.nodes.preproc())
  _assert_not_type_error(lambda: pyneat.nodes.preproc(pyneat.PreprocOptions()))
  _assert_not_type_error(lambda: pyneat.nodes.quant_tess())
  _assert_not_type_error(lambda: pyneat.nodes.quant_tess(pyneat.QuantTessOptions()))


def test_postprocess_stage_node_factories_present_and_accept_expected_args(tmp_path):
  model_path = _strict_yolo_model_path()
  model = pyneat.Model(str(model_path))

  assert hasattr(pyneat.nodes, "detess_dequant")
  assert hasattr(pyneat.nodes, "sima_box_decode")

  _assert_not_type_error(lambda: pyneat.nodes.detess_dequant())
  _assert_not_type_error(lambda: pyneat.nodes.detess_dequant(pyneat.DetessDequantOptions()))
  _assert_not_type_error(lambda: pyneat.nodes.sima_box_decode(model))
  _assert_not_type_error(
      lambda: pyneat.nodes.sima_box_decode(
          model,
          decode_type=pyneat.BoxDecodeType.YoloV8,
          original_width=640,
          original_height=640,
          detection_threshold=0.25,
          nms_iou_threshold=0.55,
          top_k=120,
      )
  )


def test_output_stage_node_and_group_factories_present_and_accept_expected_args():
  assert hasattr(pyneat.nodes, "udp_output")
  assert hasattr(pyneat.nodes, "h264_encode_sima")
  assert hasattr(pyneat.nodes, "h264_parse")
  assert hasattr(pyneat.nodes, "h264_packetize")
  assert hasattr(pyneat.groups, "udp_h264_output_group")

  _assert_not_type_error(lambda: pyneat.nodes.udp_output())
  _assert_not_type_error(lambda: pyneat.nodes.udp_output(pyneat.UdpOutputOptions()))
  with pytest.warns(DeprecationWarning, match="h264_encode_sima is deprecated"):
    _assert_not_type_error(lambda: pyneat.nodes.h264_encode_sima(1280, 720, 30))
  with pytest.warns(DeprecationWarning, match="h264_encode_sima is deprecated"):
    _assert_not_type_error(
        lambda: pyneat.nodes.h264_encode_sima(
            1280, 720, 30, bitrate_kbps=2500, profile="main", level="4.1"
        )
    )
  _assert_not_type_error(lambda: pyneat.nodes.h264_parse())
  _assert_not_type_error(lambda: pyneat.nodes.h264_parse(2))
  _assert_not_type_error(lambda: pyneat.nodes.h264_parse(pyneat.H264ParseOptions()))
  _assert_not_type_error(lambda: pyneat.nodes.h264_packetize())
  _assert_not_type_error(lambda: pyneat.nodes.h264_packetize(payload_type=98, config_interval=3))
  _assert_not_type_error(
      lambda: pyneat.groups.udp_h264_output_group(pyneat.UdpH264OutputGroupOptions())
  )
  assert isinstance(
      pyneat.groups.udp_h264_output_group(pyneat.UdpH264OutputGroupOptions()), pyneat.Graph
  )


def test_explicit_rtsp_decode_node_factories_present_and_accept_expected_args():
  assert hasattr(pyneat.nodes, "queue")
  assert hasattr(pyneat.nodes, "rtsp_input")
  assert hasattr(pyneat.nodes, "h264_depacketize")
  assert hasattr(pyneat.nodes, "h265_depacketize")
  assert hasattr(pyneat.nodes, "h264_decode")
  assert hasattr(pyneat.nodes, "sima_decode")

  _assert_not_type_error(lambda: pyneat.nodes.queue())
  queue_options = pyneat.QueueOptions()
  assert queue_options.max_buffers is None
  assert queue_options.overflow_policy == pyneat.OverflowPolicy.Block
  queue_options.max_buffers = 1
  queue_options.overflow_policy = pyneat.OverflowPolicy.KeepLatest
  _assert_not_type_error(lambda: pyneat.nodes.queue(queue_options))

  invalid_queue_options = pyneat.QueueOptions()
  invalid_queue_options.max_buffers = 0
  with pytest.raises(ValueError, match="max_buffers must be positive"):
    pyneat.nodes.queue(invalid_queue_options)
  _assert_not_type_error(lambda: pyneat.nodes.rtsp_input("rtsp://127.0.0.1:8554/src"))
  _assert_not_type_error(
      lambda: pyneat.nodes.rtsp_input(
          "rtsp://127.0.0.1:8554/src",
          latency_ms=120,
          tcp=False,
          drop_on_latency=True,
          buffer_mode="none",
      )
  )
  _assert_not_type_error(lambda: pyneat.nodes.h264_depacketize())
  _assert_not_type_error(
      lambda: pyneat.nodes.h264_depacketize(
          payload_type=96,
          h264_parse_config_interval=1,
          h264_fps=15,
          h264_width=1280,
          h264_height=720,
          enforce_h264_caps=True,
      )
  )
  _assert_not_type_error(lambda: pyneat.nodes.h265_depacketize())
  _assert_not_type_error(lambda: pyneat.nodes.h265_depacketize(payload_type=98))
  with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    _assert_not_type_error(lambda: pyneat.nodes.h264_decode())
    _assert_not_type_error(
        lambda: pyneat.nodes.h264_decode(
            sima_allocator_type=2,
            out_format="NV12",
            decoder_name="",
            raw_output=True,
            next_element="",
            dec_width=-1,
            dec_height=-1,
            dec_fps=-1,
            num_buffers=7,
        )
    )
  assert any(
      issubclass(warning.category, DeprecationWarning)
      and "pyneat.nodes.h264_decode is deprecated" in str(warning.message)
      for warning in caught
  )
  native_decode = pyneat.SimaDecodeOptions()
  assert native_decode.type == pyneat.SimaDecodeType.H264
  assert pyneat.SimaDecodeType.AVC == pyneat.SimaDecodeType.H264
  assert pyneat.SimaDecodeType.HEVC == pyneat.SimaDecodeType.H265
  assert native_decode.out_format == pyneat.Format.NV12
  assert native_decode.raw_output is True
  assert native_decode.input_buffers == -1
  assert native_decode.decoder_tuning == ""
  assert native_decode.memory_opt is False
  _assert_not_type_error(lambda: pyneat.nodes.sima_decode())
  _assert_not_type_error(lambda: pyneat.nodes.sima_decode(native_decode))
  native_decode.type = pyneat.SimaDecodeType.AVC
  _assert_not_type_error(lambda: pyneat.nodes.sima_decode(native_decode))
  native_decode.type = pyneat.SimaDecodeType.JPEG
  native_decode.raw_output = False
  native_decode.dec_width = 640
  native_decode.dec_height = 480
  native_decode.dec_fps = 30
  native_decode.num_buffers = 4
  native_decode.input_buffers = 4
  native_decode.decoder_tuning = "throughput-low-latency"
  native_decode.memory_opt = True
  assert native_decode.input_buffers == 4
  assert native_decode.decoder_tuning == "throughput-low-latency"
  assert native_decode.memory_opt is True
  _assert_not_type_error(lambda: pyneat.nodes.sima_decode(native_decode))
  native_decode.type = pyneat.SimaDecodeType.MJPEG
  _assert_not_type_error(lambda: pyneat.nodes.sima_decode(native_decode))
  native_decode.type = pyneat.SimaDecodeType.H265
  _assert_not_type_error(lambda: pyneat.nodes.sima_decode(native_decode))
  native_decode.type = pyneat.SimaDecodeType.HEVC
  _assert_not_type_error(lambda: pyneat.nodes.sima_decode(native_decode))


def test_jpeg_framing_nodes_are_exposed():
  http = pyneat.HttpSourceOptions()
  assert http.location == ""
  assert http.timeout_seconds == 15
  assert http.retries == 3
  assert http.is_live is False
  assert http.do_timestamp is False
  assert http.ssl_strict is True
  http.location = "http://example.local/mjpeg"
  http.is_live = True
  http.do_timestamp = True
  http.user_agent = "NeatTest"
  http.ssl_strict = False
  _assert_not_type_error(lambda: pyneat.nodes.http_source(http))

  demux = pyneat.MultipartJpegDemuxOptions()
  assert demux.boundary == ""
  assert demux.single_stream is False
  assert demux.header_capture.headers == []
  demux.boundary = "frame"
  demux.single_stream = True
  capture = pyneat.MultipartHeaderCaptureOptions()
  capture.headers = ["Image-Index"]
  demux.header_capture = capture
  assert demux.header_capture.headers == ["Image-Index"]
  _assert_not_type_error(lambda: pyneat.nodes.multipart_jpeg_demux())
  _assert_not_type_error(lambda: pyneat.nodes.multipart_jpeg_demux(demux))

  fixup = pyneat.EncodedCapsFixupOptions()
  assert fixup.media_type == ""
  assert fixup.fallback_fps == -1
  assert fixup.use_rtsp_sdp_fps is False
  fixup.media_type = "image/jpeg"
  fixup.fallback_fps = 30
  _assert_not_type_error(lambda: pyneat.nodes.encoded_caps_fixup(fixup))

  parser = pyneat.JpegParseOptions()
  assert parser.disable_passthrough is True
  parser.disable_passthrough = False
  _assert_not_type_error(lambda: pyneat.nodes.jpeg_parse())
  _assert_not_type_error(lambda: pyneat.nodes.jpeg_parse(parser))


def test_rtsp_encoded_and_decoded_groups_are_exposed():
  assert pyneat.RtspCodec.H264.name == "H264"
  assert pyneat.RtspCodec.AVC == pyneat.RtspCodec.H264
  assert pyneat.RtspCodec.MJPEG.name == "MJPEG"
  assert pyneat.RtspCodec.H265 == pyneat.RtspCodec.HEVC
  _assert_not_type_error(lambda: pyneat.nodes.rtp_jpeg_depacketize())
  _assert_not_type_error(lambda: pyneat.nodes.rtp_jpeg_depacketize(26))
  h265_depacketize = pyneat.nodes.h265_depacketize(98, 30)
  h265_depacketize_graph = pyneat.Graph()
  h265_depacketize_graph.add(h265_depacketize)
  assert "framerate=(fraction)30/1" in h265_depacketize_graph.describe_backend().lower()

  encoded = pyneat.RtspEncodedInputOptions()
  assert encoded.url == ""
  assert encoded.codec == pyneat.RtspCodec.H264
  assert encoded.latency_ms == 200
  assert encoded.tcp is True
  assert encoded.drop_on_latency is True
  assert encoded.buffer_mode == ""
  assert encoded.insert_queue is True
  assert encoded.sync_mode is False
  assert encoded.h264_payload_type == 96
  assert encoded.mjpeg_payload_type == 26
  assert encoded.payload_type == -1
  assert encoded.auto_caps_from_stream is True
  assert encoded.source_fps == -1
  assert encoded.reconnect_interval_sec == 0
  assert encoded.reconnect_attempts == -1

  encoded.url = "rtsp://example.local/avc"
  encoded.codec = pyneat.RtspCodec.AVC
  avc_group = pyneat.groups.rtsp_encoded_input(encoded)
  assert "rtph264depay" in avc_group.describe_backend().lower()

  encoded.url = "rtsp://example.local/mjpeg"
  encoded.codec = pyneat.RtspCodec.MJPEG
  encoded.source_fps = 120
  group = pyneat.groups.rtsp_encoded_input(encoded)
  assert isinstance(group, pyneat.Graph)
  backend = group.describe_backend().lower()
  assert "rtspsrc" in backend
  assert "rtpjpegdepay" in backend
  assert "jpegparse" in backend
  assert "encoded_capsfix" in backend
  assert "rtph264depay" not in backend

  encoded_spec = pyneat.groups.rtsp_encoded_output_spec(encoded)
  assert encoded_spec.payload_type == pyneat.PayloadType.Encoded
  assert encoded_spec.media_type == "image/jpeg"
  assert encoded_spec.format == "JPEG"

  encoded.url = "rtsp://example.local/h265"
  encoded.codec = pyneat.RtspCodec.HEVC
  encoded.payload_type = 98
  h265_group = pyneat.groups.rtsp_encoded_input(encoded)
  h265_backend = h265_group.describe_backend().lower()
  assert "rtph265depay" in h265_backend
  assert "h265parse" in h265_backend
  assert "encoding-name=h265" in h265_backend
  assert "framerate=(fraction)120/1" in h265_backend
  h265_spec = pyneat.groups.rtsp_encoded_output_spec(encoded)
  assert h265_spec.payload_type == pyneat.PayloadType.Encoded
  assert h265_spec.media_type == "video/x-h265"
  assert h265_spec.format == "H265"

  decoded = pyneat.RtspDecodedInputOptions()
  assert decoded.reconnect_interval_sec == 0
  assert decoded.reconnect_attempts == -1
  assert decoded.codec == pyneat.RtspCodec.H264
  assert decoded.drop_on_latency is True
  assert decoded.buffer_mode == ""
  assert decoded.payload_type == -1
  assert decoded.mjpeg_payload_type == 26
  assert decoded.dec_width == -1
  assert decoded.dec_height == -1
  assert decoded.dec_fps == -1
  assert decoded.num_buffers == -1
  assert decoded.decoder_input_buffers == -1
  assert decoded.decoder_tuning == ""
  assert decoded.decoder_memory_opt is False
  assert decoded.source_fps == -1
  assert decoded.use_videorate is False
  assert decoded.video_rate_fps == -1
  assert decoded.output_caps.memory == pyneat.CapsMemory.Any

  decoded.url = "rtsp://example.local/h265"
  decoded.codec = pyneat.RtspCodec.H265
  decoded.dec_width = 1280
  decoded.dec_height = 720
  decoded.source_fps = 30
  h265_decoded_group = pyneat.groups.rtsp_decoded_input(decoded)
  assert isinstance(h265_decoded_group, pyneat.Graph)
  h265_decoded_backend = h265_decoded_group.describe_backend().lower()
  assert "framerate=(fraction)30/1" in h265_decoded_backend
  assert "dec-fps=30" in h265_decoded_backend
  assert "dec-ip-cnt=" not in h265_decoded_backend
  assert "decoder-tuning=" not in h265_decoded_backend
  decoded.decoder_input_buffers = 2
  decoded.num_buffers = 4
  decoded.decoder_memory_opt = True
  for tuning in ("default", "auto", "low-memory", "throughput-low-latency"):
    decoded.decoder_tuning = tuning
    backend = pyneat.groups.rtsp_decoded_input(decoded).describe_backend().lower()
    assert "dec-ip-cnt=2" in backend
    assert "num-buffers=4" in backend
    assert f"decoder-tuning={tuning}" in backend
    assert "memory-opt=true" in backend
  decoded.decoder_input_buffers = -1
  decoded.num_buffers = -1
  decoded.decoder_memory_opt = False
  decoded.decoder_tuning = ""
  h265_decoded_spec = pyneat.groups.rtsp_decoded_output_spec(decoded)
  assert h265_decoded_spec.media_type == "video/x-raw"
  assert h265_decoded_spec.format == "NV12"
  assert h265_decoded_spec.width == 1280
  assert h265_decoded_spec.height == 720

  decoded.url = "rtsp://example.local/mjpeg"
  decoded.codec = pyneat.RtspCodec.MJPEG
  decoded.dec_width = 640
  decoded.dec_height = 480
  decoded.source_fps = 30
  decoded.use_videorate = True
  decoded.video_rate_fps = 15
  decoded.output_caps.width = 640
  decoded.output_caps.height = 480
  decoded.output_caps.fps = 15
  decoded_group = pyneat.groups.rtsp_decoded_input(decoded)
  assert isinstance(decoded_group, pyneat.Graph)
  try:
    decoded_backend = decoded_group.describe_backend().lower()
  except RuntimeError as exc:
    message = str(exc).lower()
    if (
        "required gstreamer element not found: neatdecoder" not in message
        and "required neat factory is missing" not in message
    ):
      raise
    pytest.skip("native decoder backend is not available in this environment")
  assert "rtpjpegdepay" in decoded_backend
  assert "jpegparse" in decoded_backend
  assert "neatdecoder" in decoded_backend
  assert "dec-type=mjpeg" in decoded_backend
  assert "dec-fps=30" in decoded_backend
  assert "videorate" in decoded_backend
  assert "framerate=15/1" in decoded_backend

  decoded_spec = pyneat.groups.rtsp_decoded_output_spec(decoded)
  assert decoded_spec.media_type == "video/x-raw"
  assert decoded_spec.format == "NV12"
  assert decoded_spec.width == 640
  assert decoded_spec.height == 480
  assert decoded_spec.memory == "SimaAI"


def test_video_input_group_source_fps_is_exposed():
  opt = pyneat.VideoInputGroupOptions()
  assert opt.source_fps == -1
  opt.path = "video.mp4"
  opt.source_fps = 30
  assert "EncodedCapsFixup" in pyneat.groups.video_input(opt).describe()
  for bad in (0, -2):
    opt.source_fps = bad
    for build in (pyneat.groups.video_input, pyneat.groups.video_input_output_spec):
      with pytest.raises(pyneat.NeatError, match=f"source_fps={bad}") as error:
        build(opt)
      assert error.value.error_code == "misconfig.option_out_of_range"


def test_http_mjpeg_decoded_input_group_is_exposed():
  opt = pyneat.HttpMjpegDecodedInputOptions()
  assert opt.url == ""
  assert opt.timeout_seconds == 15
  assert opt.retries == 3
  assert opt.is_live is True
  assert opt.do_timestamp is True
  assert opt.ssl_strict is True
  assert opt.multipart_boundary == ""
  assert opt.multipart_single_stream is False
  assert opt.insert_queue is True
  assert opt.sync_mode is False
  assert opt.sima_allocator_type == 2
  assert opt.out_format == pyneat.Format.NV12
  assert opt.decoder_raw_output is True
  assert opt.dec_width == -1
  assert opt.dec_height == -1
  assert opt.dec_fps == -1
  assert opt.num_buffers == -1
  assert opt.source_fps == -1
  assert opt.use_videorate is False
  assert opt.video_rate_fps == -1
  assert opt.output_caps.memory == pyneat.CapsMemory.Any

  opt.url = "http://example.local/mjpeg"
  opt.timeout_seconds = 9
  opt.retries = -1
  opt.user_agent = "NeatTest"
  opt.ssl_strict = False
  opt.multipart_boundary = "frame"
  opt.multipart_single_stream = True
  opt.decoder_name = "mjpeg_decoder"
  opt.dec_width = 640
  opt.dec_height = 480
  opt.source_fps = 30
  opt.use_videorate = True
  opt.video_rate_fps = 15
  opt.output_caps.enable = True
  opt.output_caps.fps = 15
  opt.num_buffers = 8
  group = pyneat.groups.http_mjpeg_decoded_input(opt)
  assert isinstance(group, pyneat.Graph)
  try:
    backend = group.describe_backend().lower()
  except RuntimeError as exc:
    if "required gstreamer element not found: neatdecoder" not in str(exc).lower():
      raise
    pytest.skip("neatdecoder is not available in this environment")
  assert "souphttpsrc" in backend
  assert "ssl-strict=false" in backend
  assert "multipartdemux" in backend
  assert "jpegparse" in backend
  assert "neatdecoder" in backend
  assert "dec-type=mjpeg" in backend
  assert "dec-fps=30" in backend
  assert "videorate" in backend
  assert "framerate=15/1" in backend

  spec = pyneat.groups.http_mjpeg_decoded_output_spec(opt)
  assert spec.format == "NV12"
  assert spec.fps_num == 15

  opt.output_caps.enable = False
  opt.output_caps.width = 320
  opt.output_caps.height = 240
  opt.output_caps.fps = 15
  opt.use_videorate = False
  opt.video_rate_fps = -1
  disabled_caps_spec = pyneat.groups.http_mjpeg_decoded_output_spec(opt)
  assert disabled_caps_spec.width == 640
  assert disabled_caps_spec.height == 480
  assert disabled_caps_spec.fps_num == 30
  assert disabled_caps_spec.memory == "SimaAI"

  opt.output_caps.enable = True
  caps_spec = pyneat.groups.http_mjpeg_decoded_output_spec(opt)
  assert caps_spec.width == 320
  assert caps_spec.height == 240
  assert caps_spec.fps_num == 15
  assert caps_spec.memory == "SimaAI"

  opt.output_caps.memory = pyneat.CapsMemory.SystemMemory
  system_caps_spec = pyneat.groups.http_mjpeg_decoded_output_spec(opt)
  assert system_caps_spec.memory == "SystemMemory"


def _live_group(kind):
  """Options, factory, projection and group name of a decoded live group."""
  if kind == "http":
    opt = pyneat.HttpMjpegDecodedInputOptions()
    opt.url = "http://example.local/mjpeg"
    opt.source_fps = 30
    return (opt, pyneat.groups.http_mjpeg_decoded_input,
            pyneat.groups.http_mjpeg_decoded_output_spec, "HttpMjpegDecodedInput")
  opt = pyneat.RtspDecodedInputOptions()
  opt.url = "rtsp://example.local/video"
  opt.codec = getattr(pyneat.RtspCodec, kind)
  return (opt, pyneat.groups.rtsp_decoded_input, pyneat.groups.rtsp_decoded_output_spec,
          "RtspDecodedInput")


def _set_options(opt, settings):
  for path, value in settings.items():
    *owners, field = path.split(".")
    target = opt
    for owner in owners:
      target = getattr(target, owner)
    setattr(target, field, value)


def _unused_caps_warnings(text):
  return [line for line in text.splitlines() if "output_caps.enable=false" in line]


SIZE = {"output_caps.width": 320, "output_caps.height": 240}


@pytest.mark.parametrize("kind,settings,unused", [
    *[(kind, settings, unused) for kind in ("H264", "H265", "http") for settings, unused in [
        ({"output_caps.width": 320}, ["width"]),
        ({"output_caps.height": 240}, ["height"]),
        ({"output_caps.fps": 15}, ["fps"]),
        ({**SIZE, "output_caps.fps": 15}, ["width", "height", "fps"]),
        ({**SIZE, "use_videoscale": True}, ["width", "height"]),
        # The rate converter adds rate caps of its own; output_caps stays unused.
        ({**SIZE, "output_caps.fps": 30, "source_fps": 30, "use_videorate": True,
          "video_rate_fps": 15}, ["width", "height", "fps"]),
    ]],
    # RTSP MJPEG decodes at a size or rate given in output_caps unless a decoder option or the
    # scaler takes its place.
    ("MJPEG", {**SIZE, "use_videoscale": True}, ["width", "height"]),
    ("MJPEG", {**SIZE, "dec_width": 640}, ["width"]),
    ("MJPEG", {**SIZE, "dec_height": 480}, ["height"]),
    ("MJPEG", {**SIZE, "output_caps.fps": 15, "dec_fps": 15}, ["fps"]),
    ("MJPEG", {"output_caps.fps": 15, "source_fps": 15}, ["fps"]),
])
def test_live_group_warns_about_unused_output_caps(capfd, kind, settings, unused):
  opt, build, project, group = _live_group(kind)
  _set_options(opt, settings)
  capfd.readouterr()
  project(opt)
  assert _unused_caps_warnings(capfd.readouterr().err) == []
  build(opt)
  build(opt)
  names = ", ".join(f"output_caps.{name}" for name in unused)
  assert _unused_caps_warnings(capfd.readouterr().err) == [
      f"[WARN] {group}: output_caps.enable=false, so these fields are not applied as output "
      f"constraints: {names}. Set output_caps.enable=true to apply them or clear the unused fields."
  ] * 2


@pytest.mark.parametrize("kind", ["H264", "H265", "MJPEG", "http"])
@pytest.mark.parametrize("settings", [
    {},
    {"output_caps.width": 0, "output_caps.height": -1, "output_caps.fps": 0},
    {"output_caps.format": pyneat.Format.RGB, "output_caps.memory": pyneat.CapsMemory.SystemMemory},
    {**SIZE, "output_caps.enable": True, "output_caps.fps": 30, "source_fps": 30},
])
def test_live_group_does_not_warn_about_used_output_caps(capfd, kind, settings):
  opt, build, _, _ = _live_group(kind)
  _set_options(opt, settings)
  capfd.readouterr()
  build(opt)
  assert _unused_caps_warnings(capfd.readouterr().err) == []


def test_rtsp_mjpeg_does_not_warn_about_decoder_fallbacks(capfd):
  opt, build, _, _ = _live_group("MJPEG")
  _set_options(opt, {**SIZE, "output_caps.fps": 15})
  capfd.readouterr()
  build(opt)
  assert _unused_caps_warnings(capfd.readouterr().err) == []


def test_live_group_does_not_warn_when_refused(capfd):
  opt, build, _, _ = _live_group("H264")
  _set_options(opt, {**SIZE, "output_caps.fps": 15, "source_fps": 30})
  capfd.readouterr()
  with pytest.raises(pyneat.NeatError, match="output_caps.fps conflicts with source_fps") as error:
    build(opt)
  assert error.value.error_code == "misconfig.caps"
  assert _unused_caps_warnings(capfd.readouterr().err) == []


@pytest.mark.parametrize("explicit", [False, True])
@pytest.mark.parametrize("out_format,name,remedy", [
    (pyneat.Format.RGB, "RGB", "decoder_raw_output=false"),
    (pyneat.Format.BGR, "BGR", "decoder_raw_output=false"),
    (pyneat.Format.ByteStream, "BYTESTREAM", "out_format=NV12 (the default) or I420"),
])
@pytest.mark.parametrize("kind", ["H264", "H265", "MJPEG", "http"])
def test_live_group_refuses_unsupported_raw_format(kind, out_format, name, remedy, explicit):
  opt, build, project, group = _live_group(kind)
  opt.out_format = out_format
  if explicit:
    opt.decoder_raw_output = True
  for call, entry in ((build, group), (project, f"{group}OutputSpec")):
    with pytest.raises(pyneat.NeatError) as error:
      call(opt)
    _assert_option_error(
        error.value, "misconfig.option_out_of_range",
        f"{entry}: out_format={name} is incompatible with decoder_raw_output=true. "
        f"Set {remedy}")


def test_mla_group_helper_present_and_accepts_model():
  model_path = _strict_resnet50_model_path()
  assert model_path.exists(), f"missing fixture: {model_path}"

  model = pyneat.Model(str(model_path))

  assert hasattr(pyneat.groups, "mla")
  _assert_not_type_error(lambda: pyneat.groups.mla(model))
  assert isinstance(model.preprocess(), pyneat.Graph)
  assert isinstance(model.inference(), pyneat.Graph)
  assert isinstance(model.postprocess(), pyneat.Graph)
  assert isinstance(pyneat.groups.mla(model), pyneat.Graph)


def _resnet_model_with_preproc(*, normalize: pyneat.AutoFlag = pyneat.AutoFlag.On):
  opt = pyneat.ModelOptions()
  # Force a real Preproc route through explicit planner intent.  When normalize
  # is disabled, resize=On keeps the route in the Preproc family without relying
  # on legacy per-stage JSON files.
  opt.preprocess.normalize.enable = normalize
  if normalize == pyneat.AutoFlag.Off:
    opt.preprocess.resize.enable = pyneat.AutoFlag.On
  return pyneat.Model(str(_strict_resnet50_model_path()), opt)


def _yolo_model_with_boxdecode():
  opt = pyneat.ModelOptions()
  opt.decode_type = pyneat.BoxDecodeType.YoloV8
  return pyneat.Model(str(_strict_yolo_model_path()), opt)


@pytest.mark.parametrize("field,value,reason", [
    ("model_managed_contract", True, "q_scale and q_zp"),
    ("num_buffers_locked", True, "num_buffers must be"),
    ("single_output_handoff", False, "single_output_handoff"),
])
def test_invalid_preproc_contract_has_error_code(field, value, reason):
  options = pyneat.PreprocOptions()
  options.tessellate = False
  options.input_img_type = "RGB"
  options.output_dtype = "EVXX_INT8"
  options.input_shape, options.output_shape = [480, 640, 3], [640, 640, 3]
  options.scaled_width = options.scaled_height = 640
  setattr(options, field, value)
  frame = pyneat.Tensor.from_numpy(np.zeros((480, 640, 3), dtype=np.uint8), copy=True,
                                   image_format=pyneat.PixelFormat.RGB, memory=pyneat.TensorMemory.DSP)
  with pytest.raises(pyneat.NeatError, match=reason) as error:
    graph = pyneat.Graph()
    graph.add(pyneat.nodes.input("in"))
    graph.add(pyneat.nodes.preproc(options))
    graph.add(pyneat.nodes.output("out"))
    graph.build([frame])
  assert error.value.error_code == "misconfig.option_out_of_range"


def test_model_managed_preproc_requires_input_contract():
  options = pyneat.PreprocOptions()
  options.model_managed_contract = True
  with pytest.raises(pyneat.NeatError, match="input contract") as error:
    pyneat.nodes.preproc(options)
  assert error.value.error_code == "misconfig.option_out_of_range"


def _assert_option_error(error, code, reason):
  assert error.error_code == code
  prefix = f"[{code}]"
  assert str(error).startswith(f"{prefix} ")
  assert str(error).count(prefix) == 1
  assert reason in str(error)
  assert reason in error.repro_note
  report = json.loads(error.report_json)
  assert report["error_code"] == code
  assert report["repro_note"] == error.repro_note


@pytest.mark.parametrize("settings,code,reason", [
    ({"quantization_step": float("nan")}, "misconfig.option_out_of_range",
     "preprocess.quantization_step must be finite and positive"),
    ({"rescale_factor": float("nan")}, "misconfig.option_out_of_range",
     "preprocess.rescale_factor must be finite"),
    ({"normalize.enable": pyneat.AutoFlag.On, "normalize.stddev": [1.0, 0.0, 1.0]},
     "misconfig.option_out_of_range", "preprocess.normalize.stddev values must be > 0"),
    ({"resize.shorter_side": 256}, "misconfig.pipeline_shape",
     "preprocess.resize.shorter_side requires Crop and a size in 1..4096"),
    ({"resize.mode": pyneat.ResizeMode.Crop, "resize.shorter_side": 4097},
     "misconfig.option_out_of_range",
     "preprocess.resize.shorter_side requires Crop and a size in 1..4096"),
    ({"layout_convert.perm": [0, -1, 2]}, "misconfig.option_out_of_range",
     "preprocess.layout_convert.perm must contain only non-negative axis indices"),
    ({"layout_convert.perm": [0, 1, 1]}, "misconfig.option_out_of_range",
     "preprocess.layout_convert.perm must not contain duplicate axis indices"),
    ({"resize.interpolation": pyneat.ResizeInterpolation.Bicubic,
      "resize.scaling_type": "NEAREST"}, "misconfig.pipeline_shape",
     "preprocess.resize.interpolation conflicts with legacy scaling_type"),
])
def test_model_option_errors(settings, code, reason):
  path = str(_strict_yolo_model_path())
  options = pyneat.ModelOptions()
  options.preprocess.kind = pyneat.InputKind.Image
  for field, value in settings.items():
    owner = options.preprocess
    parts = field.split(".")
    if len(parts) == 2:
      owner = getattr(owner, parts[0])
    setattr(owner, parts[-1], value)
  with pytest.raises(pyneat.NeatError) as failure:
    pyneat.Model(path, options)
  _assert_option_error(failure.value, code, reason)


def _yolo_image():
  return pyneat.Tensor.from_numpy(np.zeros((480, 640, 3), np.uint8), copy=True,
                                  image_format=pyneat.PixelFormat.RGB,
                                  memory=pyneat.TensorMemory.DSP)


@pytest.mark.parametrize("field,value,reason", [
    ("last_stage_index", 99, "index out of range: requested=99 infer_size="),
    ("last_stage_name", "no_such_stage", "by name='no_such_stage' infer_stages=["),
    ("last_plugin_id", "no_such_plugin", "by plugin='no_such_plugin' infer_stages=["),
    ("last_processor", "GPU", "by processor='GPU' infer_stages=["),
    ("last_stage_index", 0, None),
])
def test_model_terminal_selection_on_first_run(field, value, reason):
  options = pyneat.ModelOptions()
  options.preprocess.kind = pyneat.InputKind.Image
  options.preprocess.preset = pyneat.NormalizePreset.COCO_YOLO
  setattr(options.inference_terminal, field, value)
  model = pyneat.Model(str(_strict_yolo_model_path()), options)
  frame = _yolo_image()
  if reason is None:
    assert model.run([frame], timeout_ms=30000)
  else:
    with pytest.raises(pyneat.NeatError) as failure:
      model.run([frame], timeout_ms=30000)
    _assert_option_error(failure.value, "misconfig.pipeline_shape", reason)


def test_preproc_unsupported_output_dtype_boundaries():
  managed = pyneat.PreprocOptions(_resnet_model_with_preproc())
  assert pyneat.nodes.preproc(managed) is not None
  managed.output_dtype = "INT9"
  with pytest.raises(pyneat.NeatError) as failure:
    pyneat.nodes.preproc(managed)
  _assert_option_error(failure.value, "misconfig.pipeline_shape",
                       "Preproc: unsupported output_dtype token 'INT9'")

  standalone = pyneat.PreprocOptions()
  standalone.input_img_type = "RGB"
  standalone.output_dtype = "INT9"
  standalone.tessellate = False
  standalone.input_shape, standalone.output_shape = [480, 640, 3], [640, 640, 3]
  standalone.scaled_width = standalone.scaled_height = 640
  graph = pyneat.Graph()
  graph.add(pyneat.nodes.input("in"))
  graph.add(pyneat.nodes.preproc(standalone))
  graph.add(pyneat.nodes.output("out"))
  with pytest.raises(pyneat.NeatError) as failure:
    graph.build([_yolo_image()])
  assert failure.value.error_code == "misconfig.pipeline_shape"
  assert "INT9" in str(failure.value)


def test_model_runner_pull_returns_none_without_output():
  options = pyneat.ModelOptions()
  options.preprocess.kind = pyneat.InputKind.Tensor
  options.preprocess.enable = pyneat.AutoFlag.Off
  model = pyneat.Model(str(_strict_yolo_model_path()), options)
  frame = pyneat.Tensor.from_numpy(np.zeros(list(model.input_specs()[0].shape), np.float32),
                                   copy=True, memory=pyneat.TensorMemory.EV74)
  runner = model.build([frame])
  try:
    assert runner.pull(timeout_ms=500) is None
    assert runner.push([frame])
    assert runner.pull(timeout_ms=30000) is not None
    with pytest.raises(pyneat.NeatError) as count_failure:
      runner.run([frame, frame], timeout_ms=30000)
    _assert_option_error(count_failure.value, "misconfig.input_shape",
                         "Model::Runner::run: expected exactly 1 ingress tensor inputs")
    assert "got 2" in count_failure.value.repro_note
    assert runner.run([frame], timeout_ms=30000)
    runner.close_input()
    with pytest.raises(pyneat.NeatError) as closed_input:
      runner.run([frame], timeout_ms=30000)
    _assert_option_error(closed_input.value, "runtime.push",
                         "Run::run: push returned false: Run::push: input is closed")
    assert "[runtime.pull]" not in str(closed_input.value)
    assert runner.pull(timeout_ms=1000) is None
  finally:
    runner.close()


def test_infer_only_skips_unused_physical_decoder_contract():
  options = pyneat.ModelOptions()
  options.decode_type = pyneat.BoxDecodeType.YoloV8
  options.num_classes = 37  # Different from the fixture's 80-class export.
  options.preprocess.kind = pyneat.InputKind.Image
  options.preprocess.enable = pyneat.AutoFlag.On
  options.preprocess.resize.enable = pyneat.AutoFlag.On
  options.preprocess.normalize.enable = pyneat.AutoFlag.On
  model = pyneat.Model(str(_strict_yolo_model_path()), options)
  frame = pyneat.Tensor.from_numpy(np.zeros((640, 640, 3), dtype=np.uint8), copy=True,
                                   image_format=pyneat.PixelFormat.RGB, memory=pyneat.TensorMemory.DSP)
  graph = pyneat.Graph()
  graph.add(pyneat.nodes.input(model.input_appsrc_options(False)))
  graph.add_graph(model.preprocess())
  graph.add_graph(model.inference())
  graph.add(pyneat.nodes.output())
  run = graph.build([frame])
  try:
    assert run.push([frame])
    assert run.pull(timeout_ms=10000) is not None
  finally:
    run.close()
  with pytest.raises(pyneat.NeatError) as failure:
    model.run([frame], timeout_ms=10000)
  assert failure.value.error_code == "misconfig.pipeline_shape"


def test_incompatible_decoder_is_rejected_at_model_load():
  options = pyneat.ModelOptions()
  options.decode_type = pyneat.BoxDecodeType.Detr
  with pytest.raises(pyneat.NeatError) as error:
    pyneat.Model(str(_strict_yolo_model_path()), options)
  assert error.value.error_code == "misconfig.pipeline_shape"


@pytest.mark.parametrize("decode_type",
                         [pyneat.BoxDecodeType.YoloV26, pyneat.BoxDecodeType.YoloV6])
def test_distance_decoder_is_rejected_on_dfl_box_heads(decode_type):
  options = pyneat.ModelOptions()
  options.decode_type = decode_type
  options.top_k = 100
  options.preprocess.kind = pyneat.InputKind.Image
  options.preprocess.enable = pyneat.AutoFlag.On
  options.preprocess.resize.enable = pyneat.AutoFlag.On
  options.preprocess.normalize.enable = pyneat.AutoFlag.On
  frame = pyneat.Tensor.from_numpy(np.zeros((640, 640, 3), dtype=np.uint8), copy=True,
                                   image_format=pyneat.PixelFormat.RGB, memory=pyneat.TensorMemory.DSP)
  with pytest.raises(pyneat.NeatError, match=r"4 l/t/r/b distance channels.*Input \d+ has 64.*YoloV8") as error:
    pyneat.Model(str(_strict_yolo_model_path()), options).run([frame], timeout_ms=10000)
  assert error.value.error_code == "misconfig.pipeline_shape"


def test_model_bound_node_rejects_incompatible_decoder():
  model = _yolo_model_with_boxdecode()
  with pytest.raises(pyneat.NeatError, match="does not match") as error:
    pyneat.nodes.sima_box_decode(model, decode_type=pyneat.BoxDecodeType.Detr)
  assert error.value.error_code == "misconfig.pipeline_shape"


def test_inference_terminal_omits_incompatible_decoder():
  options = pyneat.ModelOptions()
  options.decode_type = pyneat.BoxDecodeType.Detr
  options.inference_terminal.mla_only = True
  options.preprocess.kind = pyneat.InputKind.Image
  options.preprocess.enable = pyneat.AutoFlag.On
  options.preprocess.resize.enable = pyneat.AutoFlag.On
  options.preprocess.normalize.enable = pyneat.AutoFlag.On
  model = pyneat.Model(str(_strict_yolo_model_path()), options)
  frame = pyneat.Tensor.from_numpy(np.zeros((640, 640, 3), dtype=np.uint8), copy=True,
                                   image_format=pyneat.PixelFormat.RGB, memory=pyneat.TensorMemory.DSP)
  assert model.run([frame], timeout_ms=10000) is not None
  with pytest.raises(pyneat.NeatError, match="DETR") as error:
    model.postprocess()
  assert error.value.error_code == "misconfig.pipeline_shape"


@pytest.mark.parametrize("decoded,raw", [(False, False), (True, False), (True, True)])
def test_missing_explicit_rtsp_caps_has_error_code(decoded, raw):
  if decoded:
    options = pyneat.RtspDecodedInputOptions()
    options.decoder_raw_output = raw
    factory = pyneat.groups.rtsp_decoded_input
  else:
    options = pyneat.RtspEncodedInputOptions()
    factory = pyneat.groups.rtsp_encoded_input
  options.url = "rtsp://127.0.0.1/stream"
  options.auto_caps_from_stream = False
  with pytest.raises(pyneat.NeatError) as error:
    factory(options)
  assert error.value.error_code == "misconfig.caps"


@pytest.mark.parametrize("decoded,settings,output_fps,reason", [
    (False, {"source_fps": 30, "h264_fps": 25}, None, "source_fps conflicts with h264_fps"),
    (True, {"source_fps": 30, "h264_fps": 25}, None, "source_fps conflicts with h264_fps"),
    (True, {"source_fps": 30, "video_rate_fps": 15}, None,
     "video_rate_fps requires use_videorate=true"),
    (True, {"use_videorate": True, "fallback_h264_fps": -1}, None,
     "use_videorate requires video_rate_fps or source_fps"),
    (True, {"source_fps": 30}, 25,
     "output_caps.fps conflicts with source_fps; use video_rate_fps for rate conversion"),
    (True, {"source_fps": 30, "use_videorate": True, "video_rate_fps": 15}, 25,
     "output_caps.fps conflicts with video_rate_fps"),
])
def test_rtsp_fps_errors(decoded, settings, output_fps, reason):
  if decoded:
    options = pyneat.RtspDecodedInputOptions()
    factory = pyneat.groups.rtsp_decoded_input
    group = "RtspDecodedInput"
  else:
    options = pyneat.RtspEncodedInputOptions()
    factory = pyneat.groups.rtsp_encoded_input
    group = "RtspEncodedInput"
  options.url = "rtsp://127.0.0.1:1/stream"
  assert isinstance(factory(options), pyneat.Graph)
  for field, value in settings.items():
    setattr(options, field, value)
  if output_fps is not None:
    options.output_caps.enable = True
    options.output_caps.fps = output_fps
  with pytest.raises(pyneat.NeatError) as failure:
    factory(options)
  _assert_option_error(failure.value, "misconfig.caps", f"{group}: {reason}")


def test_graph_describe_backend_includes_preproc_stage():
  model = _resnet_model_with_preproc()
  pre = pyneat.PreprocOptions(model)

  graph = pyneat.Graph()
  graph.add(pyneat.nodes.input(model.input_appsrc_options(False)))
  graph.add(pyneat.nodes.preproc(pre))
  graph.add(pyneat.nodes.output())

  text = graph.describe_backend().lower()
  assert "preproc" in text
  assert pre.normalize is True


def test_graph_describe_backend_includes_quant_tess_stage():
  graph = pyneat.Graph()
  graph.add(pyneat.nodes.input())
  graph.add(pyneat.nodes.quant_tess())
  graph.add(pyneat.nodes.output())

  text = graph.describe_backend().lower()
  assert "quanttess" in text or "quant_tess" in text


def test_graph_describe_backend_includes_detess_dequant_stage():
  # Explicit options instead of DetessDequantOptions(Model): the Model Browser YOLOv8s
  # dequantizes without detessellation, and this checks the stage itself.
  detess = pyneat.DetessDequantOptions()
  detess.num_buffers_locked = True
  detess.num_buffers_model = 1
  detess.num_buffers = 1
  detess.config_json = {
      "graph_name": "detessdequant", "input_width": 640, "input_height": 640, "input_depth": 3,
      "output_width": 640, "output_height": 640, "output_depth": 3,
  }

  graph = pyneat.Graph()
  graph.add(pyneat.nodes.input())
  graph.add(pyneat.nodes.detess_dequant(detess))
  graph.add(pyneat.nodes.output())

  assert "detessdequant" in graph.describe().lower()
  assert "neatkernelrunner" in graph.describe_backend().lower()


def test_graph_describe_backend_includes_sima_box_decode_stage(tmp_path):
  model = _yolo_model_with_boxdecode()

  graph = pyneat.Graph()
  graph.add(pyneat.nodes.input())
  graph.add(pyneat.groups.mla(model))
  graph.add(pyneat.nodes.sima_box_decode(model, decode_type=pyneat.BoxDecodeType.YoloV8))
  graph.add(pyneat.nodes.output())

  text = graph.describe_backend().lower()
  assert "boxdecode" in text


def test_model_preproc_normalize_explicit_on_resolves_preproc_semantics(tmp_path):
  model = _resnet_model_with_preproc(normalize=pyneat.AutoFlag.On)
  pre = pyneat.PreprocOptions(model)

  graph = pyneat.Graph()
  graph.add(pyneat.nodes.input(model.input_appsrc_options(False)))
  graph.add(pyneat.nodes.preproc(pre))
  graph.add(pyneat.nodes.output())

  backend = graph.describe_backend().lower()
  assert "preproc" in backend
  assert pre.normalize is True


def test_model_preproc_normalize_false_keeps_pack_quantizer_for_quantized_model_pack(tmp_path):
  model = _resnet_model_with_preproc(normalize=pyneat.AutoFlag.Off)

  # Normalization Off is valid for raw 0-255 models; the stage still quantizes with the
  # pack's quantizer rather than handing raw bytes to the MLA.
  requirements = model.preprocess_requirements()
  pre = pyneat.PreprocOptions(model)
  assert pre.normalize is False
  assert pre.output_dtype == "INT8"
  assert pre.q_scale == requirements.q_scale
  assert pre.q_zp == requirements.q_zp


def test_model_image_normalize_auto_resolves_on_and_off_keeps_raw_pixels(tmp_path):
  # Image input scales pixels by 1/255 unless normalization is Off; the stage keeps the
  # pack's quantizer in every case.
  resolved = {}
  for flag in (pyneat.AutoFlag.Auto, pyneat.AutoFlag.On, pyneat.AutoFlag.Off):
    opt = pyneat.ModelOptions()
    opt.preprocess.kind = pyneat.InputKind.Image
    opt.preprocess.color_convert.input_format = pyneat.PreprocessColorFormat.RGB
    opt.preprocess.normalize.enable = flag
    model = pyneat.Model(str(_strict_resnet50_model_path()), opt)
    plan = model.resolved_preprocess_plan()
    assert plan.requested.normalize.enable == flag
    pre = pyneat.PreprocOptions(model)
    requirements = model.preprocess_requirements()
    assert pre.output_dtype == "INT8"
    assert (pre.q_scale, pre.q_zp) == (requirements.q_scale, requirements.q_zp)
    resolved[flag] = (plan.effective.normalize.enable, pre.normalize, list(pre.channel_mean),
                      list(pre.channel_stddev), pre.rescale_factor)
  normalized = (pyneat.AutoFlag.On, True, [0.0, 0.0, 0.0], [1.0, 1.0, 1.0], None)
  assert resolved[pyneat.AutoFlag.Auto] == normalized
  assert resolved[pyneat.AutoFlag.On] == normalized
  assert resolved[pyneat.AutoFlag.Off][:2] == (pyneat.AutoFlag.Off, False)


def test_model_yuyv_preproc_normalizes_by_default(tmp_path):
  opt = pyneat.ModelOptions()
  opt.preprocess.color_convert.input_format = pyneat.PreprocessColorFormat.YUYV
  opt.preprocess.input_max_width = 640
  opt.preprocess.input_max_height = 480
  model = pyneat.Model(str(_strict_resnet50_model_path()), opt)
  pre = pyneat.PreprocOptions(model)
  assert pre.normalize is True
  assert pre.rescale_factor is None
  color = pyneat.ImageColorOptions()
  color.matrix = pyneat.ImageColorMatrix.Bt709
  color.range = pyneat.ImageYuvRange.Limited
  pre.input_color = color
  assert pyneat.nodes.preproc(pre) is not None


def test_sima_box_decode_without_runtime_dims_uses_model_pack_defaults(tmp_path):
  model = _yolo_model_with_boxdecode()

  graph = pyneat.Graph()
  graph.add(pyneat.nodes.input())
  graph.add(pyneat.groups.mla(model))
  graph.add(pyneat.nodes.sima_box_decode(model, decode_type=pyneat.BoxDecodeType.YoloV8))
  graph.add(pyneat.nodes.output())

  backend = graph.describe_backend().lower()
  assert "boxdecode" in backend
  assert "detection-threshold=" not in backend
  assert "nms-iou-threshold=" not in backend
  assert "topk=" not in backend


def test_sima_box_decode_runtime_dims_override_backend_config(tmp_path):
  model = _yolo_model_with_boxdecode()

  graph = pyneat.Graph()
  graph.add(pyneat.nodes.input())
  graph.add(pyneat.groups.mla(model))
  graph.add(
      pyneat.nodes.sima_box_decode(
          model,
          decode_type=pyneat.BoxDecodeType.YoloV8,
          original_width=640,
          original_height=360,
          detection_threshold=0.25,
          nms_iou_threshold=0.55,
          top_k=120,
      )
  )
  graph.add(pyneat.nodes.output())

  backend = graph.describe_backend().lower()
  # Numerical options are carried by typed admission, not GObject properties.
  # Their effect is covered by the real-input geometry test and C++ admission
  # tests; this API test owns constructor acceptance and logical identity.
  assert "simaboxdecode" in graph.describe().lower()
  assert "boxdecode" in backend
  assert backend == graph.describe_backend().lower()


def test_graph_describe_backend_includes_explicit_h264_udp_output_chain():
  parse = pyneat.H264ParseOptions()
  parse.config_interval = 2
  parse.enforce_caps = True
  parse.alignment = pyneat.H264ParseAlignment.AU
  parse.stream_format = pyneat.H264ParseStreamFormat.ByteStream

  udp = pyneat.UdpOutputOptions()
  udp.host = "10.0.0.5"
  udp.port = 5500
  udp.sync = True
  udp.async_ = False

  graph = pyneat.Graph()
  graph.add(pyneat.nodes.input())
  graph.add(
      pyneat.nodes.h264_encode_sima(
          1280, 720, 30, bitrate_kbps=2500, profile="main", level="4.1"
      )
  )
  graph.add(pyneat.nodes.h264_parse(parse))
  graph.add(pyneat.nodes.h264_packetize(payload_type=98, config_interval=2))
  graph.add(pyneat.nodes.udp_output(udp))

  text = graph.describe_backend().lower()
  assert "neatencoder" in text
  assert "h264parse" in text
  assert "alignment=(string)au" in text
  assert "stream-format=(string)byte-stream" in text
  assert "rtph264pay" in text
  assert "pt=98" in text
  assert "udpsink" in text
  assert "host=10.0.0.5" in text
  assert "port=5500" in text


def test_graph_describe_backend_uses_h264_packetize_defaults():
  graph = pyneat.Graph()
  graph.add(pyneat.nodes.input())
  graph.add(pyneat.nodes.h264_parse())
  graph.add(pyneat.nodes.h264_packetize())
  graph.add(pyneat.nodes.udp_output())

  # h264parse also has a config-interval. Read only the payloader's properties.
  pay = graph.describe_backend().split("rtph264pay", 1)[1].split("!", 1)[0].split()
  assert "pt=96" in pay
  assert "config-interval=1" in pay


def test_graph_describe_backend_includes_udp_h264_output_group():
  opt = pyneat.UdpH264OutputGroupOptions()
  opt.h264_caps = 'video/x-h264,profile="high"'
  opt.payload_type = 97
  opt.config_interval = 2
  opt.udp_host = "127.0.0.1"
  opt.udp_port = 5600
  opt.udp_sync = False
  opt.udp_async = False

  graph = pyneat.Graph()
  graph.add(pyneat.nodes.input())
  graph.add(pyneat.groups.udp_h264_output_group(opt))

  text = graph.describe_backend().lower()
  assert "h264parse" in text
  assert "capsfilter" in text
  assert 'profile=\\"high\\"' in text
  assert "rtph264pay" in text
  assert "pt=97" in text
  assert "udpsink" in text
  assert "port=5600" in text


def test_model_surface_fixtures_are_real_strict_model_tars():
  for model_path in (_strict_resnet50_model_path(), _strict_yolo_model_path()):
    assert model_path.name.endswith(".tar.gz")
    assert model_fixtures.has_strict_mpk_json(model_path)


def test_postprocess_stage_api_parity_guards_supported_call_surface(tmp_path):
  detess_path = _strict_yolo_model_path()
  box_path = _strict_yolo_model_path()
  detess_model = pyneat.Model(str(detess_path))
  box_model = pyneat.Model(str(box_path))

  _assert_not_type_error(lambda: pyneat.nodes.detess_dequant(pyneat.DetessDequantOptions(detess_model)))
  _assert_not_type_error(lambda: pyneat.nodes.sima_box_decode(box_model, pyneat.BoxDecodeType.YoloV8, 640, 640, 0.25, 0.55, 120))

  with pytest.raises(TypeError):
    pyneat.nodes.detess_dequant(detess_model)

  with pytest.raises(TypeError):
    pyneat.nodes.sima_box_decode(box_model, threshold=0.25)


def test_output_stage_api_parity_guards_supported_call_surface():
  udp = pyneat.UdpOutputOptions()
  parse = pyneat.H264ParseOptions()
  group = pyneat.UdpH264OutputGroupOptions()

  for name in ("udp_output", "h264_encode_sima", "h264_parse", "h264_packetize"):
    assert hasattr(pyneat.nodes, name), name
  assert hasattr(pyneat.groups, "udp_h264_output_group")

  assert hasattr(udp, "async_")
  assert hasattr(udp, "async")
  assert udp.host == "127.0.0.1"
  assert udp.port == 5000
  assert udp.sync is False
  assert udp.async_ is False

  assert parse.config_interval == 1
  assert parse.alignment == pyneat.H264ParseAlignment.Auto
  assert parse.stream_format == pyneat.H264ParseStreamFormat.Auto
  assert parse.enforce_caps is False

  assert group.h264_caps == ""
  assert group.payload_type == 96
  assert group.config_interval == 1
  assert group.udp_host == "127.0.0.1"
  assert group.udp_port == 5000
  assert group.udp_sync is False
  assert group.udp_async is False

  _assert_not_type_error(lambda: pyneat.nodes.input())
  _assert_not_type_error(lambda: pyneat.nodes.output())
  _assert_not_type_error(lambda: pyneat.nodes.video_convert())
  _assert_not_type_error(lambda: pyneat.nodes.h264_parse(1))
  _assert_not_type_error(lambda: pyneat.nodes.h264_parse(parse))
  _assert_not_type_error(lambda: pyneat.nodes.h264_packetize(96, 1))
  _assert_not_type_error(lambda: pyneat.nodes.udp_output(udp))
  _assert_not_type_error(lambda: pyneat.groups.udp_h264_output_group(group))


def test_error_code_constants_present():
  expected = {
    "ERROR_PIPELINE_SHAPE": "misconfig.pipeline_shape",
    "ERROR_CAPS": "misconfig.caps",
    "ERROR_INPUT_SHAPE": "misconfig.input_shape",
    "ERROR_SAMPLE_ATTRIBUTES": "misconfig.sample_attributes",
    "ERROR_RUNTIME_ABI_MISMATCH": "misconfig.runtime_abi_mismatch",
    "ERROR_GRAPH_ELEMENT_NAME": "misconfig.graph_element_name",
    "ERROR_MEDIA_CAPS": "misconfig.media_caps",
    "ERROR_MEDIA_FORMAT": "misconfig.media_format",
    "ERROR_INPUT_CAPACITY": "misconfig.input_capacity",
    "ERROR_TENSOR_DTYPE_MISSING": "misconfig.tensor_dtype_missing",
    "ERROR_OPTION_OUT_OF_RANGE": "misconfig.option_out_of_range",
    "ERROR_KERNEL_REQUEST": "misconfig.kernel_request",
    "ERROR_KERNEL_UNSUPPORTED": "misconfig.kernel_unsupported",
    "ERROR_PARSE_LAUNCH": "build.parse_launch",
    "ERROR_PIPELINE_SYNTAX": "build.pipeline_syntax",
    "ERROR_PLUGIN_MISSING": "build.plugin_missing",
    "ERROR_PROPERTY_INVALID": "build.property_invalid",
    "ERROR_RUNTIME_PULL": "runtime.pull",
    "ERROR_RUNTIME_PUSH": "runtime.push",
    "ERROR_RUNTIME_ELEMENT_FAILED": "runtime.element_failed",
    "ERROR_OUTPUT_TIMEOUT": "runtime.output_timeout",
    "ERROR_UNEXPECTED_EOS": "runtime.unexpected_eos",
    "ERROR_KERNEL_BINDING": "runtime.kernel_binding",
    "ERROR_KERNEL_DEPENDENCY": "runtime.kernel_dependency",
    "ERROR_IO_PARSE": "io.parse",
    "ERROR_IO_OPEN": "io.open",
    "ERROR_FILE_NOT_FOUND": "io.file_not_found",
    "ERROR_PERMISSION_DENIED": "io.permission_denied",
    "ERROR_RTSP_CONNECTION_FAILED": "io.rtsp_connection_failed",
    "ERROR_CAMERA_NOT_FOUND": "io.camera_not_found",
    "ERROR_MODEL_NOT_FOUND": "io.model_not_found",
    "ERROR_SOURCE_ENDED": "io.source_ended",
    "ERROR_INVALID_H264_STREAM": "codec.invalid_h264_stream",
    "ERROR_DECODE_FAILED": "codec.decode_failed",
    "ERROR_ENCODE_FAILED": "codec.encode_failed",
    "ERROR_MEMORY_ALLOCATION_FAILED": "resource.memory_allocation_failed",
    "ERROR_DEVICE_MEMORY_EXHAUSTED": "resource.device_memory_exhausted",
    "ERROR_OUTPUT_POOL_EXHAUSTED": "resource.output_pool_exhausted",
    "ERROR_BUFFER_TOO_SMALL": "resource.buffer_too_small",
    "ERROR_DISK_FULL": "resource.disk_full",
    "ERROR_DISPATCHER_UNAVAILABLE": "infra.dispatcher_unavailable",
    "ERROR_ACCELERATOR_EXECUTION_FAILED": "infra.accelerator_execution_failed",
    "ERROR_DISPATCHER_UNAVAILABLE_LEGACY": "DispatcherUnavailable",
    "ERROR_INTERNAL_PLUGIN_FAILURE": "internal.plugin_failure",
  }
  for name, value in expected.items():
    assert getattr(pyneat, name) == value


def test_memory_and_image_type_aliases_present():
  assert pyneat.Memory is pyneat.TensorMemory
  assert pyneat.ImageType is pyneat.PixelFormat


@pytest.mark.parametrize("enum,old,new", [
    (pyneat.TensorMemory, "EV74", "DSP"),
    (pyneat.DeviceType, "SIMA_CVU", "DSP"),
    (pyneat.DeviceType, "SIMA_MLA", "MLA"),
    (pyneat.SimaKernelTarget, "A65", "CPU"),
    (pyneat.SimaKernelTarget, "EV74", "DSP"),
])
def test_legacy_processor_names_warn_and_resolve_to_the_same_enum_member(enum, old, new):
  with pytest.warns(DeprecationWarning, match=f"Use {enum.__name__}\\.{new}"):
    legacy = getattr(enum, old)
  assert legacy is enum[old] is enum[new]


def test_distinct_legacy_device_and_memory_values_are_retained():
  with pytest.warns(DeprecationWarning, match=r"Use DeviceType\.CPU"):
    apu = pyneat.DeviceType.SIMA_APU
  with pytest.warns(DeprecationWarning, match=r"Use TensorMemory\.CPU"):
    a65 = pyneat.TensorMemory.A65
  assert apu is pyneat.DeviceType(1)
  assert a65 is pyneat.TensorMemory(3)


def test_runtime_overload_methods_present():
  assert hasattr(pyneat.Run, "push")
  assert hasattr(pyneat.Run, "try_push")
  assert hasattr(pyneat.Run, "run")
  assert hasattr(pyneat.Graph, "build")
  assert hasattr(pyneat.Graph, "run")
  assert hasattr(pyneat.ModelRunner, "push")
  assert hasattr(pyneat.ModelRunner, "try_push_samples")
  assert hasattr(pyneat.ModelRunner, "try_push_tensors")
  assert hasattr(pyneat.ModelRunner, "run")
  assert hasattr(pyneat.Model, "build")
  assert hasattr(pyneat.Model, "run")


def test_runtime_tensor_sample_aliases_are_not_public():
  for cls in (pyneat.Run, pyneat.Graph, pyneat.ModelRunner, pyneat.Model):
    assert not hasattr(cls, "run_tensors"), cls
    assert not hasattr(cls, "run_samples"), cls

  for cls in (pyneat.Graph, pyneat.Model):
    assert not hasattr(cls, "build_tensors"), cls
    assert not hasattr(cls, "build_samples"), cls


def test_graph_build_accepts_numpy_without_type_error():
  graph = pyneat.Graph()
  arr = np.zeros((8, 8, 3), dtype=np.uint8)

  _assert_not_type_error(lambda: graph.build([arr]))
  _assert_not_type_error(lambda: graph.build([arr], copy=True))
  _assert_not_type_error(
      lambda: graph.build([arr], layout=pyneat.TensorLayout.HWC, image_format=pyneat.PixelFormat.RGB)
  )


def test_graph_run_accepts_numpy_without_type_error():
  graph = pyneat.Graph()
  arr = np.zeros((8, 8, 3), dtype=np.uint8)

  _assert_not_type_error(lambda: graph.run([arr]))
  _assert_not_type_error(lambda: graph.run([arr], copy=True))
  _assert_not_type_error(
      lambda: graph.run([arr], layout=pyneat.TensorLayout.HWC, image_format=pyneat.PixelFormat.RGB)
  )


def test_measure_input_stats_extended_fields_present():
  assert not hasattr(pyneat, "RuntimeInputStreamMetrics")
  s = pyneat.MeasureInputStats()
  assert hasattr(s, "alloc_grows")
  assert hasattr(s, "growth_blocked")
  assert hasattr(s, "renegotiation_blocked")



def test_native_build_overload_marker_present():
  import pyneat._pyneat_core as core

  assert bool(getattr(core, "_HAS_NATIVE_BUILD_OBJECT_OVERLOADS", False))


@pytest.mark.parametrize("form", ["run_pos", "run_kw", "route_pos", "route_kw", "alias_pos", "alias_kw"])
def test_model_unseeded_build_forwards_options(form):
  opt = pyneat.ModelOptions()
  opt.preprocess.kind = pyneat.InputKind.Image
  opt.preprocess.color_convert.input_format = pyneat.PreprocessColorFormat.RGB
  opt.preprocess.input_max_width = opt.preprocess.input_max_height = 224
  opt.preprocess.input_max_depth = 3
  opt.preprocess.preset = pyneat.NormalizePreset.ImageNet
  model = pyneat.Model(str(_strict_resnet50_model_path()), opt)
  route = pyneat.ModelRouteOptions()
  run_opt = pyneat.RunOptions()
  run_opt.overflow_policy = pyneat.OverflowPolicy.DropIncoming
  build = {
      "run_pos": lambda: model.build(run_opt),
      "run_kw": lambda: model.build(run_options=run_opt),
      "route_pos": lambda: model.build(route, run_opt),
      "route_kw": lambda: model.build(route_options=route, run_options=run_opt),
      "alias_pos": lambda: model.build_with_route_options(route, run_opt),
      "alias_kw": lambda: model.build_with_route_options(options=route, run_options=run_opt),
  }[form]

  run_opt.queue_depth = -2
  with pytest.raises(pyneat.NeatError, match=r"RunOptions\.queue_depth must be -1 \(preset default\) or >= 0") as invalid:
    build()
  assert invalid.value.error_code == pyneat.ERROR_OPTION_OUT_OF_RANGE
  run_opt.queue_depth = 1
  if not form.startswith("run_"):
    route.output.max_buffers = -1
    with pytest.raises(pyneat.NeatError, match=r"OutputOptions\.max_buffers must be >= 0") as invalid:
      build()
    assert invalid.value.error_code == pyneat.ERROR_OPTION_OUT_OF_RANGE
    route.output.max_buffers = 0

  tensor = pyneat.Tensor.from_numpy(np.full((224, 224, 3), 80, dtype=np.uint8),
                                    copy=True, image_format=pyneat.PixelFormat.RGB)
  sample = pyneat.Sample()
  sample.kind = pyneat.SampleKind.Tensor
  sample.tensor = tensor
  runner = build()
  try:
    for submit, inputs in ((runner.push, [tensor]), (runner.try_push_tensors, [tensor]),
                           (runner.try_push_samples, sample)):
      assert submit(inputs)
      output = runner.pull(30000)
      assert output is not None and (output.tensor is not None or output.tensors)
      del output
  finally:
    runner.close()

  if form == "route_pos":
    for legacy_build in (lambda: model.build(), lambda: model.build_with_route_options(options=route),
                         lambda: model.build([tensor]), lambda: model.build((tensor,))):
      legacy_build().close()
    for wrong in (lambda: model.build(run_options=route), lambda: model.build(route_options=route),
                  lambda: model.build_with_route_options(route_options=route, run_options=run_opt)):
      with pytest.raises(TypeError):
        wrong()
    for bare in (tensor, sample):
      with pytest.raises(RuntimeError, match="expects"):
        model.build(bare)
    with pytest.raises(TypeError, match=r"build_with_route_options\(route\)"):
      model.build(route)
    with pytest.raises((RuntimeError, pyneat.NeatError), match="empty tensor list"):
      model.build([])


def test_model_build_accepts_numpy_without_type_error():
  model_path = _strict_resnet50_model_path()
  assert model_path.exists(), f"missing fixture: {model_path}"

  model = pyneat.Model(str(model_path))
  arr = np.zeros((8, 8, 3), dtype=np.uint8)

  _assert_not_type_error(lambda: model.build([arr]))
  _assert_not_type_error(lambda: model.build([arr], copy=True))



def test_graph_build_accepts_torch_without_type_error():
  try:
    import torch
  except Exception:
    return

  graph = pyneat.Graph()
  # Use an intentionally invalid rank to keep this as API-overload coverage
  # only: this should fail fast in conversion/validation, but never with TypeError.
  tensor = torch.zeros((8, 8), dtype=torch.uint8)
  _assert_not_type_error(
      lambda: graph.build(
          [tensor], layout=pyneat.TensorLayout.HWC, image_format=pyneat.PixelFormat.RGB
      )
  )


def test_model_build_accepts_torch_without_type_error():
  try:
    import torch
  except Exception:
    return

  model_path = _strict_resnet50_model_path()
  assert model_path.exists(), f"missing fixture: {model_path}"

  model = pyneat.Model(str(model_path))
  # Same fast-path API-overload validation strategy as Graph test.
  tensor = torch.zeros((8, 8), dtype=torch.uint8)

  _assert_not_type_error(lambda: model.build([tensor]))


def test_model_build_requires_explicit_image_semantic_for_image_tensor():
  model_path = _strict_resnet50_model_path()
  assert model_path.exists(), f"missing fixture: {model_path}"

  opt = pyneat.ModelOptions()
  opt.preprocess.kind = pyneat.InputKind.Image
  opt.preprocess.enable = pyneat.AutoFlag.On
  opt.preprocess.resize.enable = pyneat.AutoFlag.On
  opt.preprocess.normalize.enable = pyneat.AutoFlag.On
  model = pyneat.Model(str(model_path), opt)
  tensor = pyneat.Tensor.from_numpy(np.zeros((8, 8, 3), dtype=np.uint8), copy=True)

  # Model input-contract violations now surface as pyneat.NeatError (was std::invalid_argument
  # auto-translated to ValueError). The message is preserved as the NeatError repro_note, so the
  # substring match still holds, and the structured error_code is populated.
  with pytest.raises(pyneat.NeatError, match="requires explicit image format") as excinfo:
    model.build([tensor])
  assert excinfo.value.error_code == "misconfig.input_shape"


def test_tensor_from_numpy_byte_stream_marks_opaque_transport():
  spec = pyneat.ByteStreamSpec()
  spec.format = pyneat.ByteFormat.Raw
  spec.description = "opaque raw bytes"
  assert spec.format == pyneat.ByteFormat.Raw
  assert spec.description == "opaque raw bytes"

  tensor = pyneat.Tensor.from_numpy(
      np.arange(16, dtype=np.int8),
      copy=True,
      byte_format=pyneat.ByteFormat.Raw,
      memory=pyneat.TensorMemory.CPU,
  )

  assert tensor.semantic.byte_stream is not None
  assert tensor.semantic.byte_stream.format == pyneat.ByteFormat.Raw
  assert tensor.layout == pyneat.TensorLayout.Unknown
  ok, err = tensor.validate()
  assert ok, err
  assert "ByteStream" in tensor.debug_string()


def test_byte_stream_is_incompatible_with_image_semantic():
  with pytest.raises(RuntimeError, match="byte_format tensors cannot also specify image_format"):
    pyneat.Tensor.from_numpy(
        np.zeros((2, 2, 3), dtype=np.uint8),
        copy=True,
        image_format=pyneat.PixelFormat.RGB,
        byte_format=pyneat.ByteFormat.Raw,
        memory=pyneat.TensorMemory.CPU,
    )


def test_model_run_accepts_chw_torch_without_layout_or_image_format():
  try:
    import torch
  except Exception:
    return

  model_path = _strict_resnet50_model_path()
  assert model_path.exists(), f"missing fixture: {model_path}"

  model = pyneat.Model(str(model_path))
  tensor = torch.zeros((3, 8, 8), dtype=torch.uint8)
  _assert_not_type_error(lambda: model.run([tensor], timeout_ms=1))


def test_model_run_build_reject_layout_and_image_format_kwargs():
  model_path = _strict_resnet50_model_path()
  assert model_path.exists(), f"missing fixture: {model_path}"

  model = pyneat.Model(str(model_path))
  arr = np.zeros((8, 8, 3), dtype=np.uint8)

  try:
    model.build([arr], layout=pyneat.TensorLayout.HWC)
  except TypeError:
    pass
  else:
    raise AssertionError("expected model.build(..., layout=...) to fail with TypeError")

  try:
    model.run([arr], image_format=pyneat.PixelFormat.RGB, timeout_ms=1)
  except TypeError:
    pass
  else:
    raise AssertionError("expected model.run(..., image_format=...) to fail with TypeError")


def test_http_pull_timeout_logs_only_the_origin(capfd):
  # A listening socket with no response keeps the live HTTP source waiting for data.
  with socket.create_server(("127.0.0.1", 0)) as server:
    host, port = server.getsockname()
    http = pyneat.HttpSourceOptions()
    http.location = f"http://camera-user:camera-pass@{host}:{port}/private-feed?channel=private-channel"
    http.is_live = True
    graph = pyneat.Graph()
    graph.add(pyneat.nodes.http_source(http))
    graph.add(pyneat.nodes.output())
    options = pyneat.RunOptions()
    options.startup_preflight = False
    run = graph.build(options)
    try:
      capfd.readouterr()
      assert run.pull(50) is None
      log = capfd.readouterr().err
      assert "Pipeline:" in log and "souphttpsrc" in log
      assert f'location="http://{host}:{port}"' in log
      for private in ("camera-user", "camera-pass", "private-feed", "private-channel"):
        assert private not in log
    finally:
      run.close()


def test_graph_video_push_uses_input_format_without_image_semantic():
  graph = pyneat.Graph()
  opt = pyneat.InputOptions()
  opt.payload_type = pyneat.PayloadType.Image
  opt.format = pyneat.Format.RGB
  graph.add(pyneat.nodes.input(opt))
  graph.add(pyneat.nodes.output())

  frame = np.zeros((16, 16, 3), dtype=np.uint8)
  tensor = pyneat.Tensor.from_numpy(frame, copy=True, memory=pyneat.TensorMemory.CPU)
  run = graph.build([tensor])
  try:
    assert run.push([tensor])
    out = run.pull(1000)
    assert out is not None
  finally:
    run.close_input()
    run.close()


@pytest.mark.parametrize("options_type,field", [
    (pyneat.ProcessCvuOptions, "pre_run_target"),
    (pyneat.ProcessCvuOptions, "post_run_target"),
    (pyneat.AdvancedExecutionOptions, "preprocess_target"),
    (pyneat.AdvancedExecutionOptions, "postprocess_target"),
])
def test_legacy_executor_target_assignments_warn(options_type, field):
  options = options_type()
  if options_type is pyneat.AdvancedExecutionOptions:
    assert getattr(options, field) is None

  for legacy, canonical in (("EV74", "DSP"), ("cvu", "DSP"), ("A65", "CPU")):
    with pytest.warns(DeprecationWarning, match=rf"Use '{canonical}'.*removed in 1\.0"):
      setattr(options, field, legacy)
    assert getattr(options, field) == legacy

  with warnings.catch_warnings():
    warnings.simplefilter("error", DeprecationWarning)
    for canonical in ("CPU", "DSP", "AUTO"):
      setattr(options, field, canonical)
      assert getattr(options, field) == canonical


def test_input_options_use_simaai_pool_is_deprecated_compatibility_property():
  opt = pyneat.InputOptions()
  with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    opt.use_simaai_pool = False
  assert opt.use_simaai_pool is False
  assert any("use_simaai_pool is deprecated" in str(w.message) for w in caught)


def test_input_options_automatic_memory_policy_is_quiet():
  with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    options = pyneat.InputOptions()
    assert options.memory_policy == pyneat.InputMemoryPolicy.Auto
    options.memory_policy = pyneat.InputMemoryPolicy.Auto
    pyneat.nodes.input(options)
  assert not caught


@pytest.mark.parametrize("policy", [
    pyneat.InputMemoryPolicy.Ev74,
    pyneat.InputMemoryPolicy.Dms0,
    pyneat.InputMemoryPolicy.SystemMemory,
])
def test_input_options_explicit_memory_policy_warns_and_is_retained(policy):
  options = pyneat.InputOptions()
  with pytest.warns(DeprecationWarning, match=r"InputOptions\.memory_policy is deprecated in 0\.7"):
    options.memory_policy = policy
  assert options.memory_policy == policy
  pyneat.nodes.input("in", options)


def test_preproc_next_cpu_assignments_warn():
  with warnings.catch_warnings():
    warnings.simplefilter("error", DeprecationWarning)
    options = pyneat.PreprocOptions()
    assert options.next_cpu == ""
    options.next_cpu = ""
    assert options.next_cpu == ""
    with pytest.raises(DeprecationWarning):
      options.next_cpu = "APU"
    assert options.next_cpu == ""

  for target in ("APU", "CVU", "apu", "cvu", "CPU", "DSP"):
    with pytest.warns(DeprecationWarning, match=r"PreprocOptions\.next_cpu.*Leave it unset") as seen:
      options.next_cpu = target
    assert len(seen) == 1
    assert seen[0].filename == __file__
    assert options.next_cpu == target


@pytest.mark.parametrize("field,value", [
    ("fps_n", -1), ("fps_d", -1), ("fps_d", 0),
    ("pool_min_buffers", -1), ("pool_max_buffers", -1),
    ("caps_override", "bogus_value"), ("caps_override", "video/x-raw;bogus_value"),
    ("caps_override", "ANY"), ("caps_override", "EMPTY"),
    ("caps_override", "video/x-raw,format=(string){RGB,BGR}"),
])
def test_invalid_input_options(field, value):
  options = pyneat.InputOptions()
  setattr(options, field, value)
  with pytest.raises(pyneat.NeatError, match=field):
    pyneat.Graph().add(pyneat.nodes.input("in", options))


def test_run_and_output_queue_limits():
  out = pyneat.OutputOptions()
  out.max_buffers = -1
  with pytest.raises(pyneat.NeatError, match="max_buffers"):
    pyneat.Graph().add(pyneat.nodes.output("out", out))
  out.max_buffers = 0
  graph = pyneat.Graph()
  graph.add(pyneat.nodes.input("in"))
  graph.add(pyneat.nodes.output("out", out))
  frame = pyneat.Tensor.from_numpy(np.zeros((4, 4), dtype=np.uint8), copy=True)
  options = pyneat.RunOptions()
  options.queue_depth = -2
  with pytest.raises(pyneat.NeatError, match="queue_depth"):
    graph.build([frame], options)
  options.queue_depth = 0
  run = graph.build([frame], options)
  try:
    assert run.push([frame])
    assert run.pull(timeout_ms=2000) is not None
  finally:
    run.close()


@pytest.mark.parametrize("host,port,field", [
    ("127.0.0.1", 0, "port"), ("127.0.0.1", -1, "port"),
    ("127.0.0.1", 65536, "port"), ("", 5004, "host"),
])
def test_invalid_udp_destination(host, port, field):
  udp = pyneat.UdpOutputOptions()
  udp.host, udp.port = host, port
  with pytest.raises(pyneat.NeatError, match=field):
    pyneat.Graph().add(pyneat.nodes.udp_output(udp))
  group = pyneat.UdpH264OutputGroupOptions()
  group.udp_host, group.udp_port = host, port
  with pytest.raises(pyneat.NeatError, match=field):
    pyneat.groups.udp_h264_output_group(group)


def test_udp_host_is_resolved_on_target(tmp_path):
  host = "no-such-host.invalid"
  options = pyneat.UdpOutputOptions()
  options.host = host
  group = pyneat.UdpH264OutputGroupOptions()
  group.udp_host = host
  assert host in pyneat.groups.udp_h264_output_group(group).describe_backend()

  graph = pyneat.Graph()
  graph.add(pyneat.nodes.input())
  graph.add(pyneat.nodes.udp_output(options))
  graph.save(str(tmp_path / "udp.json"))
  frame = pyneat.Tensor.from_numpy(np.zeros((4, 4), dtype=np.uint8), copy=True)
  with pytest.raises(pyneat.NeatError, match=host) as failure:
    graph.build([frame])
  assert "io.open" in str(failure.value)


@pytest.mark.parametrize("host", ["127.0.0.1", "localhost"])
def test_udp_destination_accepts_resolvable_host(host):
  options = pyneat.UdpOutputOptions()
  options.host = host
  graph = pyneat.Graph()
  input_options = pyneat.InputOptions()
  input_options.caps_override = "application/octet-stream"
  graph.add(pyneat.nodes.input("in", input_options))
  graph.add(pyneat.nodes.udp_output(options))
  frame = pyneat.Tensor.from_numpy(np.zeros((4, 4), dtype=np.uint8), copy=True)
  run = graph.build([frame])
  try:
    assert run.push([frame])
  finally:
    run.close()


def test_udp_resolution_uses_the_typed_sink():
  options = pyneat.UdpOutputOptions()
  options.host = "127.0.0.1"
  input_options = pyneat.InputOptions()
  input_options.caps_override = "application/octet-stream"
  graph = pyneat.Graph()
  graph.add(pyneat.nodes.input("in", input_options))
  graph.add(pyneat.nodes.custom(
      'tee name=split ! queue ! udpsink host=127.0.0.1 clients="" async=false split. ! queue'))
  graph.add(pyneat.nodes.udp_output(options))
  frame = pyneat.Tensor.from_numpy(np.zeros((4, 4), dtype=np.uint8), copy=True)
  run = graph.build([frame])
  try:
    assert run.push([frame])
  finally:
    run.close()


def test_graph_error_in_python_exposes_structured_fields():
  graph = pyneat.Graph()
  tensor = pyneat.Tensor.from_numpy(
      np.zeros((8, 8, 3), dtype=np.uint8),
      copy=True,
      memory=pyneat.TensorMemory.CPU,
  )

  try:
    graph.build([tensor])
  except pyneat.NeatError as exc:
    text = str(exc)
    assert text
    assert text != "["
    assert isinstance(exc.error_code, str)
    assert exc.error_code
    assert isinstance(exc.repro_note, str)
    assert isinstance(exc.report_json, str)
    assert exc.report_json
    assert "error_code" in exc.report_json
  else:
    raise AssertionError("expected NeatError for empty pipeline")


def test_low_level_runtime_graph_removed_from_python_surface():
  opt = pyneat.RtspDecodedInputOptions()
  opt.url = "rtsp://example.com/live"

  fragment = pyneat.groups.rtsp_decoded_input(opt)
  assert isinstance(fragment, pyneat.Graph)
  with pytest.raises(AttributeError, match="removed"):
    getattr(pyneat, "_graph")


def test_graph_build_rejects_legacy_mode_argument():
  graph = pyneat.Graph()
  tensor = pyneat.Tensor.from_numpy(
      np.zeros((8, 8, 3), dtype=np.uint8),
      copy=True,
      image_format=pyneat.PixelFormat.RGB,
  )

  with pytest.raises(TypeError):
    graph.build([tensor], mode="Sync")
  with pytest.raises(TypeError):
    graph.build([tensor], "Sync", pyneat.RunOptions())


def test_runner_legacy_measurement_methods_are_not_public():
  run = pyneat.Run()
  assert not hasattr(run, "stats")
  assert not hasattr(run, "input_stats")
  assert not hasattr(run, "measurement_summary")
  assert not hasattr(run, "metrics_report")
  assert not hasattr(run, "metrics")
  assert not hasattr(run, "measure")
  assert not hasattr(run, "report")
  assert not hasattr(run, "diag_snapshot")
  assert not hasattr(run, "power_summary")
  assert not hasattr(run, "diagnostics_summary")
  assert not hasattr(pyneat, "RunMode")
  assert not hasattr(pyneat, "InputStreamStats")
  assert not hasattr(pyneat, "RunStats")
  assert not hasattr(pyneat, "RunDiagSnapshot")
  assert not hasattr(pyneat, "RunReportOptions")


def test_model_runner_measurement_surface_matches_run():
  assert hasattr(pyneat.ModelRunner, "start_measurement")
  assert hasattr(pyneat.ModelRunner, "close_input")
  assert not hasattr(pyneat.ModelRunner, "metrics")
  assert not hasattr(pyneat.ModelRunner, "measure")
  assert not hasattr(pyneat.ModelRunner, "warmup")
  assert not hasattr(pyneat.ModelRunner, "stats")
  assert not hasattr(pyneat.ModelRunner, "input_stats")
  assert not hasattr(pyneat.ModelRunner, "measurement_summary")
  assert not hasattr(pyneat.ModelRunner, "metrics_report")
  assert not hasattr(pyneat.ModelRunner, "diag_snapshot")
  assert not hasattr(pyneat.ModelRunner, "report")


def test_measurement_bool_overload_surface():
  _assert_not_type_error(lambda: pyneat.Run().start_measurement(False))
  _assert_not_type_error(lambda: pyneat.Run().start_measurement(True))
  _assert_not_type_error(lambda: pyneat.ModelRunner().start_measurement(False))
  _assert_not_type_error(lambda: pyneat.ModelRunner().start_measurement(True))

@pytest.mark.parametrize('codec', [
    pyneat.SimaEncodeType.H264,
    pyneat.SimaEncodeType.H265,
    pyneat.SimaEncodeType.MJPEG,
])
def test_sima_encode_and_sender_options(codec):
  encode = pyneat.SimaEncodeOptions()
  encode.type = codec
  encode.fps = 30
  assert not hasattr(encode, "width") and not hasattr(encode, "height")
  assert pyneat.nodes.sima_encode() is not None
  encode.num_buffers = 4
  assert encode.bitrate_kbps is None and encode.quality is None
  graph = pyneat.Graph()
  graph.add(pyneat.nodes.sima_encode(encode))
  text = graph.describe_backend()
  assert text.count('neatencoderinput') == 1
  assert 'num-output-buffers=4' in text
  assert 'enc-width=' not in text and 'enc-height=' not in text
  sender = pyneat.VideoSenderOptions.from_raw(encode)
  encode.fps = 60
  assert sender.width == 0 and sender.height == 0
  assert sender.fps == 30 and sender.is_raw_input()
  assert not sender.is_encoded_input()
  assert pyneat.SimaEncodeType.AVC == pyneat.SimaEncodeType.H264
  assert pyneat.SimaEncodeType.HEVC == pyneat.SimaEncodeType.H265
  if codec == pyneat.SimaEncodeType.MJPEG:
    assert sender.rtp.payload_type == 26
    assert 'enc-bitrate=' not in text
    encode.gop_length = 0
    with pytest.raises(pyneat.NeatError) as failure:
      pyneat.nodes.sima_encode(encode)
    _assert_option_error(failure.value, "misconfig.option_out_of_range",
                         "SimaEncode: MJPEG does not accept bitrate")
    sender.encoder.bitrate_kbps = 3000
    with pytest.raises(pyneat.NeatError) as failure:
      pyneat.groups.video_sender(sender)
    _assert_option_error(failure.value, "misconfig.option_out_of_range",
                         "VideoSender: MJPEG does not accept legacy video encoder overrides")
  else:
    changed = pyneat.VideoSenderEncoderOptions()
    changed.bitrate_kbps, changed.profile, changed.level = 3000, 'main', '4.1'
    sender.encoder = changed
    text = pyneat.groups.video_sender(sender).describe_backend()
    assert 'enc-bitrate=3000' in text and 'enc-profile=main' in text
    assert 'enc-level=4.1' in text and text.count('neatencoderinput') == 1
    encode.quality = 80
    with pytest.raises(pyneat.NeatError) as failure:
      pyneat.nodes.sima_encode(encode)
    _assert_option_error(failure.value, "misconfig.option_out_of_range",
                         "SimaEncode: quality applies only to MJPEG")


def test_shared_encoder_option_errors():
  encode = pyneat.SimaEncodeOptions()
  encode.num_buffers = 21
  for factory in (pyneat.nodes.sima_encode, pyneat.VideoSenderOptions.from_raw):
    with pytest.raises(pyneat.NeatError) as failure:
      factory(encode)
    _assert_option_error(failure.value, "misconfig.option_out_of_range",
                         "SimaEncode: num_buffers must be -1 or within 1..20")
  encode.num_buffers = 20
  sender = pyneat.VideoSenderOptions.from_raw(encode)
  assert "num-output-buffers=20" in pyneat.groups.video_sender(sender).describe_backend()
  sender.encoder.level = "3.1"
  with pytest.raises(pyneat.NeatError) as failure:
    pyneat.groups.video_sender(sender)
  _assert_option_error(failure.value, "misconfig.option_out_of_range",
                       "SimaEncode: H.264 level must be")


def test_strict_encoder_input_requires_h264():
  encode = pyneat.SimaEncodeOptions()
  encode.type = pyneat.SimaEncodeType.H265
  encode.input_policy = pyneat.EncoderInputPolicy.RequireDirect
  with pytest.raises(pyneat.NeatError) as failure:
    pyneat.nodes.sima_encode(encode)
  _assert_option_error(failure.value, "misconfig.pipeline_shape",
                       "Strict encoder color signaling currently supports H.264 only")
  with pytest.raises(pyneat.NeatError) as failure:
    pyneat.groups.video_sender(pyneat.VideoSenderOptions.from_raw(encode))
  _assert_option_error(failure.value, "misconfig.pipeline_shape",
                       "Strict VideoSender currently supports H.264 only")


@pytest.mark.parametrize("payload_type", [-1, 128])
def test_video_sender_rejects_rtp_payload_type(payload_type):
  sender = pyneat.VideoSenderOptions.passthrough(pyneat.RtspCodec.H264)
  sender.rtp.payload_type = payload_type
  with pytest.raises(pyneat.NeatError) as failure:
    pyneat.groups.video_sender(sender)
  _assert_option_error(failure.value, "misconfig.option_out_of_range",
                       "VideoSender: RTP payload_type must be within 0..127")


@pytest.mark.parametrize("fields,code,reason", [
    ({"source_fps": 25, "dec_fps": 30}, "misconfig.caps",
     "HttpMjpegDecodedInput: source_fps conflicts with dec_fps"),
    ({"source_fps": 25, "video_rate_fps": 15}, "misconfig.caps",
     "HttpMjpegDecodedInput: video_rate_fps requires use_videorate=true"),
    ({"source_fps": 25, "output_caps.enable": True, "output_caps.fps": 15}, "misconfig.caps",
     "HttpMjpegDecodedInput: output_caps.fps conflicts with source_fps"),
    ({"use_videorate": True}, "misconfig.caps",
     "HttpMjpegDecodedInput: use_videorate requires video_rate_fps or source_fps"),
    ({"source_fps": 25, "use_videorate": True, "video_rate_fps": 15, "output_caps.enable": True,
      "output_caps.fps": 10}, "misconfig.caps",
     "HttpMjpegDecodedInput: output_caps.fps conflicts with video_rate_fps"),
    ({}, "misconfig.caps", "HttpMjpegDecodedInput: source_fps is required"),
    ({"url": "", "source_fps": 25}, "misconfig.option_out_of_range",
     "HttpSource: location must not be empty"),
])
def test_http_mjpeg_option_errors(fields, code, reason):
  opt = pyneat.HttpMjpegDecodedInputOptions()
  opt.url = "http://example.local/mjpeg"
  for path, value in fields.items():
    owner, _, name = path.rpartition(".")
    setattr(getattr(opt, owner) if owner else opt, name, value)
  with pytest.raises(pyneat.NeatError) as failure:
    pyneat.groups.http_mjpeg_decoded_input(opt)
  _assert_option_error(failure.value, code, reason)


def test_sima_decode_rejects_unknown_decoder_tuning():
  # The factory refuses an unknown tuning; the attribute write itself does not.
  opt = pyneat.SimaDecodeOptions()
  opt.decoder_tuning = "bogus_value"
  with pytest.raises(pyneat.NeatError) as excinfo:
    pyneat.nodes.sima_decode(opt)
  assert excinfo.value.error_code == pyneat.ERROR_OPTION_OUT_OF_RANGE


def test_rtsp_reconnect_configuration():
  for options, factory in (
      (pyneat.RtspEncodedInputOptions(), pyneat.groups.rtsp_encoded_input),
      (pyneat.RtspDecodedInputOptions(), pyneat.groups.rtsp_decoded_input),
  ):
    options.url = "rtsp://example/camera"
    options.reconnect_interval_sec = 10
    options.reconnect_attempts = 3
    assert isinstance(factory(options), pyneat.Graph)
    options.reconnect_interval_sec = -1
    with pytest.raises(pyneat.NeatError) as failure:
      factory(options)
    _assert_option_error(failure.value, "misconfig.option_out_of_range",
                         "RTSPInput: reconnect_interval_sec must be nonnegative")
  assert pyneat.nodes.rtsp_input("rtsp://example/camera", reconnect_interval_sec=10,
                                reconnect_attempts=2) is not None
  with pytest.raises(pyneat.NeatError) as failure:
    pyneat.nodes.rtsp_input("rtsp://example/camera", reconnect_attempts=-2)
  _assert_option_error(failure.value, "misconfig.option_out_of_range",
                       "RTSPInput: reconnect_attempts must be -1 or nonnegative")
