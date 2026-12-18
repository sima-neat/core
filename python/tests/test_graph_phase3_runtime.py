import os
import json
import subprocess
import sys
import time
from pathlib import Path

import model_fixture_helpers as model_fixtures
import numpy as np
import pytest

import pyneat

_TOOLS_DIR = Path(__file__).resolve().parents[2] / "tests" / "perf" / "tools"
if _TOOLS_DIR.is_dir() and str(_TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(_TOOLS_DIR))
try:
    import graph_run_schema
except Exception:  # pragma: no cover - source-tree tests have it; installed wheels may not.
    graph_run_schema = None


def _phase3_runtime_enabled():
    return os.environ.get("SIMA_GRAPH_PHASE3_PY_RUNTIME", "0") not in ("", "0", "false", "False", "no")


def _require_phase3_runtime():
    if not _phase3_runtime_enabled():
        pytest.skip("set SIMA_GRAPH_PHASE3_PY_RUNTIME=1 to run pyneat Graph Phase 3 runtime smoke")


def _resnet_tar_or_skip():
    raw = os.environ.get("SIMA_RESNET50_TAR") or os.environ.get("SIMA_MODEL_TAR")
    if not raw:
        pytest.skip("set SIMA_RESNET50_TAR for pyneat Graph.add(Model) runtime smoke")
    path = Path(raw)
    if not path.is_file():
        pytest.skip(f"missing ResNet model tarball: {path}")
    return path


def test_graph_connect_tensor_runtime_smoke():
    _require_phase3_runtime()

    source = pyneat.Graph()
    source.add(pyneat.nodes.input())
    sink = pyneat.Graph()
    sink.add(pyneat.nodes.output())

    app = pyneat.Graph()
    app.connect(source, sink)

    arr = np.full((24, 32, 3), 0x44, dtype=np.uint8)
    run = app.build()
    try:
        assert run.push([arr], layout=pyneat.TensorLayout.HWC, image_format=pyneat.PixelFormat.RGB)
        out = run.pull_tensors(5000)
        assert len(out) >= 1
    finally:
        run.close()


def test_graph_named_endpoint_runtime_smoke():
    _require_phase3_runtime()

    source = pyneat.Graph("image")
    source.add(pyneat.nodes.input("image"))
    sink = pyneat.Graph("classes")
    sink.add(pyneat.nodes.output("classes"))

    app = pyneat.Graph()
    app.connect(source, sink)

    arr = np.full((24, 32, 3), 0x55, dtype=np.uint8)
    run = app.build()
    try:
        assert "image" in run.input_names()
        assert "classes" in run.output_names()
        assert run.push(
            "image",
            [arr],
            layout=pyneat.TensorLayout.HWC,
            image_format=pyneat.PixelFormat.RGB,
        )
        out = run.pull_tensors("classes", 5000)
        assert len(out) >= 1
    finally:
        run.close()


def test_graph_open_input_caps_error_surfaces_on_pull():
    _require_phase3_runtime()

    # A caps request the converter cannot satisfy must raise from pull() while the input is open.
    graph = pyneat.Graph("open_input_caps_error")
    graph.add(pyneat.nodes.input("in"))
    graph.add(
        pyneat.nodes.custom(
            'videoconvert ! capsfilter caps="video/x-raw,format=RGB,interlace-mode=interleaved"'
        )
    )
    graph.add(pyneat.nodes.output())

    frame = pyneat.Tensor.from_numpy(
        np.full((240, 320, 3), 0x40, dtype=np.uint8),
        copy=True,
        memory=pyneat.TensorMemory.CPU,
        image_format=pyneat.PixelFormat.RGB,
    )
    run = graph.build([frame])
    try:
        assert run.push([frame])
        with pytest.raises(pyneat.NeatError) as excinfo:
            run.pull(timeout_ms=5000)
        assert excinfo.value.error_code == "misconfig.media_caps"
        assert run.last_error()
        assert run.last_error() == str(excinfo.value)
    finally:
        run.close()


def test_graph_named_input_rejects_frame_over_seed_capacity():
    _require_phase3_runtime()

    def frame(value, width, height):
        return pyneat.Tensor.from_numpy(
            np.full((height, width, 3), value, dtype=np.uint8),
            copy=True,
            memory=pyneat.TensorMemory.CPU,
            image_format=pyneat.PixelFormat.RGB,
        )

    graph = pyneat.Graph("seed_capacity")
    graph.add(pyneat.nodes.input("in"))
    graph.add(pyneat.nodes.output())
    run = graph.build([frame(0, 320, 240)])
    try:
        with pytest.raises(pyneat.NeatError) as excinfo:
            run.push([frame(1, 640, 480)])
        assert excinfo.value.error_code == "misconfig.input_capacity"
        with pytest.raises(pyneat.NeatError) as excinfo:
            run.push(
                [
                    pyneat.make_tensor_sample("in", frame(9, 320, 240)),
                    pyneat.make_tensor_sample("in", frame(1, 640, 480)),
                ]
            )
        assert excinfo.value.error_code == "misconfig.input_capacity"
        assert run.push([frame(2, 320, 240)])
        out = run.pull_tensors(5000)
        assert len(out) == 1
        assert np.array_equal(out[0].to_numpy(), np.full((240, 320, 3), 2, dtype=np.uint8))
    finally:
        run.close()


def test_run_export_runtime_smoke(tmp_path):
    _require_phase3_runtime()

    source = pyneat.Graph("image")
    source.add(pyneat.nodes.input("image"))
    sink = pyneat.Graph("classes")
    sink.add(pyneat.nodes.output("classes"))

    app = pyneat.Graph("exportable")
    app.connect(source, sink)

    auto_path = tmp_path / "auto.graph_run.json"
    build_opt = pyneat.RunOptions()
    build_opt.run_export.path = str(auto_path)
    build_opt.run_export.label = "py_auto_export"

    arr = np.full((24, 32, 3), 0x57, dtype=np.uint8)
    run = app.build(build_opt)
    try:
        assert auto_path.exists()
        auto_json = json.loads(auto_path.read_text())
        assert auto_json["schema"] == "sima.neat.graph_run"
        assert auto_json["label"] == "py_auto_export"
        if graph_run_schema is not None:
            graph_run_schema.validate_graph_run(auto_json)
        assert auto_json["graph"]["public_view"]["nodes"]
        assert any(
            edge.get("from_endpoint") == "image" and edge.get("to_endpoint") == "classes"
            for edge in auto_json["graph"]["public_view"]["edges"]
        )
        assert auto_json["graph"]["lowered_view"]["nodes"]

        assert run.push(
            "image",
            [arr],
            layout=pyneat.TensorLayout.HWC,
            image_format=pyneat.PixelFormat.RGB,
        )
        out = run.pull_tensors("classes", 5000)
        assert len(out) >= 1

        export_opt = pyneat.RunExportOptions()
        export_opt.label = "py_post_export"
        body = run.json(export_opt)
        post_json = json.loads(body)
        assert post_json["label"] == "py_post_export"
        if graph_run_schema is not None:
            graph_run_schema.validate_graph_run(post_json)
        assert post_json["run"]["stats"]["outputs_pulled"] >= 1
        assert post_json["graph"]["public_view"]["edges"]

        post_path = tmp_path / "post.graph_run.json"
        pyneat.save_run_json(run, str(post_path), export_opt)
        assert json.loads(post_path.read_text())["schema"] == "sima.neat.graph_run"

        export_opt.indent = 1025
        with pytest.raises(pyneat.NeatError) as exc:
            run.json(export_opt)
        assert exc.value.error_code == pyneat.ERROR_OPTION_OUT_OF_RANGE
    finally:
        run.close()


def test_graph_named_output_auto_suffix_runtime_smoke():
    _require_phase3_runtime()

    source = pyneat.Graph("image")
    source.add(pyneat.nodes.input("image"))
    sinks = pyneat.Graph("classes")
    sinks.add(pyneat.nodes.output())
    sinks.add(pyneat.nodes.output())
    sinks.add(pyneat.nodes.output())

    app = pyneat.Graph()
    app.connect(source, sinks)

    arr = np.full((24, 32, 3), 0x56, dtype=np.uint8)
    run = app.build()
    try:
        assert run.output_names() == ["classes_0", "classes_1", "classes_2"]
        assert run.push(
            "image",
            [arr],
            layout=pyneat.TensorLayout.HWC,
            image_format=pyneat.PixelFormat.RGB,
        )
        for name in ("classes_0", "classes_1", "classes_2"):
            out = run.pull_tensors(name, 5000)
            assert len(out) >= 1
    finally:
        run.close()


def test_graph_add_model_resnet_runtime_smoke():
    _require_phase3_runtime()
    tar = _resnet_tar_or_skip()

    opt = pyneat.ModelOptions()
    opt.preprocess.kind = pyneat.InputKind.Image
    opt.preprocess.enable = pyneat.AutoFlag.On
    opt.preprocess.color_convert.enable = pyneat.AutoFlag.On
    opt.preprocess.color_convert.input_format = pyneat.PreprocessColorFormat.BGR
    opt.preprocess.preset = pyneat.NormalizePreset.ImageNet
    opt.upstream_name = "decoder"

    model = pyneat.Model(str(tar), opt)
    graph = pyneat.Graph()
    graph.add(pyneat.nodes.input())
    graph.add(model)
    graph.add(pyneat.nodes.output())

    img = np.full((224, 224, 3), 37, dtype=np.uint8)
    run = graph.build([img])
    try:
        assert run.push([img])
        out = run.pull_tensors(20000)
        assert len(out) >= 1
    finally:
        run.close()


def test_graph_ambiguous_default_diagnostic_python():
    _require_phase3_runtime()

    input_a = pyneat.Graph()
    input_a.add(pyneat.nodes.input())
    input_b = pyneat.Graph()
    input_b.add(pyneat.nodes.input())
    sink_a = pyneat.Graph()
    sink_a.add(pyneat.nodes.output())
    sink_b = pyneat.Graph()
    sink_b.add(pyneat.nodes.output())

    app = pyneat.Graph()
    app.connect(input_a, sink_a)
    app.connect(input_b, sink_b)

    run = app.build()
    try:
        arr = np.zeros((8, 8, 3), dtype=np.uint8)
        with pytest.raises(Exception, match="no unambiguous default input"):
            run.push([arr], layout=pyneat.TensorLayout.HWC, image_format=pyneat.PixelFormat.RGB)
    finally:
        run.close()


def _rgb_tensor(width, height):
    return pyneat.Tensor.from_numpy(np.zeros((height, width, 3), np.uint8), copy=True,
                                    image_format=pyneat.PixelFormat.RGB)


def _resize_capacity_run(input_max, resize_max):
    resize = pyneat.ResizeOptions()
    resize.width, resize.height = 32, 24
    input_options = pyneat.InputOptions()
    if input_max:
        input_options.max_width, input_options.max_height = 128, 96
    if resize_max:
        resize.max_input_width, resize.max_input_height = 128, 96
    graph = pyneat.Graph("resize_capacity")
    graph.add(pyneat.nodes.input("in", input_options))
    graph.add(pyneat.nodes.resize(resize))
    graph.add(pyneat.nodes.output())
    return graph.build([_rgb_tensor(64, 48)])


@pytest.mark.parametrize("input_max", [False, True])
def test_resize_graph_accepts_frames_up_to_declared_max(input_max):
    _require_phase3_runtime()

    run = _resize_capacity_run(input_max, resize_max=True)
    try:
        assert list(run.run([_rgb_tensor(128, 96)], timeout_ms=10000)[0].shape) == [24, 32, 3]
        with pytest.raises(Exception, match="input width 129 exceeds configured capacity 128"):
            run.run([_rgb_tensor(129, 96)], timeout_ms=10000)
    finally:
        run.close()


def test_input_max_alone_reaches_the_resize_bound():
    _require_phase3_runtime()

    run = _resize_capacity_run(input_max=True, resize_max=False)
    try:
        with pytest.raises(Exception, match="Set ResizeOptions.max_input_width"):
            run.run([_rgb_tensor(128, 96)], timeout_ms=10000)
    finally:
        run.close()


@pytest.mark.parametrize("shape,axes", [((1, 8, 8, 4), "NHWC"), ((8, 8, 4), "HWC"),
                                       ((1, 8, 8, 4), "")])
@pytest.mark.parametrize("with_quant_metadata", [False, True])
def test_standalone_dequant_from_graph_input(shape, axes, with_quant_metadata):
    _require_phase3_runtime()
    values = np.arange(np.prod(shape), dtype=np.int8).reshape(shape)
    tensor = pyneat.Tensor.from_numpy(values, copy=True, memory=pyneat.TensorMemory.DSP)
    if with_quant_metadata:
        quant = pyneat.QuantSpec()
        # The node explicitly requests (x - 3) / 20, even when ingress metadata differs.
        quant.scale, quant.zero_point = 0.25, -7
        tensor.semantic.quant = quant
    if axes:
        tensor.axis_semantics = [getattr(pyneat.TensorAxisSemantic, axis) for axis in axes]
    options = pyneat.DequantOptions()
    options.q_scale, options.q_zp = 20.0, 3
    graph = pyneat.Graph()
    graph.add(pyneat.nodes.input("in"))
    graph.add(pyneat.nodes.dequant(options))
    graph.add(pyneat.nodes.output("out"))
    run = graph.build([tensor])
    try:
        assert run.push([tensor])
        result, = run.pull_tensors(5000)
        assert result.dtype == pyneat.TensorDType.Float32
        np.testing.assert_allclose(result.to_numpy(copy=True),
                                   (values.astype(np.float32) - 3) * 0.05, rtol=1e-6)
    finally:
        run.close()


def _model_outputs(model, tensor, dequant_options=None):
    """Run one frame through the model's MLA stage, then an optional Dequant node."""
    graph = pyneat.Graph()
    graph.add(pyneat.nodes.input("in"))
    graph.add(model.preprocess())
    graph.add(model.inference())
    if dequant_options is not None:
        graph.add(pyneat.nodes.dequant(dequant_options))
    graph.add(pyneat.nodes.output("out"))
    run = graph.build([tensor])
    try:
        assert run.push([tensor])
        return [(t.route.name, t.to_numpy(copy=True)) for t in run.pull_tensors(10000)]
    finally:
        run.close()


def test_model_bound_dequant_uses_explicit_quantization():
    _require_phase3_runtime()
    model = pyneat.Model(str(model_fixtures.strict_model_tar_path("SIMA_RESNET50_TAR")))
    shape = model.input_specs()[0].shape
    values = np.random.default_rng(0).normal(size=shape).astype(np.float32)
    tensor = pyneat.Tensor.from_numpy(values, copy=True)

    def run_graph(options=None):
        (name, result), = _model_outputs(model, tensor, options)
        return name, result

    _, raw = run_graph()
    assert raw.dtype == np.int8
    reference, = model.run([tensor], 10000)
    name, default = run_graph(pyneat.DequantOptions(model))
    assert name == reference.route.name
    assert default.dtype == np.float32
    np.testing.assert_allclose(default, reference.to_numpy(copy=True), rtol=1e-6, atol=1e-6)

    opt = pyneat.DequantOptions(model)
    default_scale, default_zero = opt.q_scale, opt.q_zp
    opt.q_scale, opt.q_zp = 20.0, 3
    expected = (raw.astype(np.float32) - 3) / 20.0
    assert not np.allclose(default, expected)
    _, actual = run_graph(opt)
    np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=1e-6)

    # Each parameter falls back independently; the live mapping must reach the kernel.
    opt.q_scale = {name: 20.0}
    opt.q_scale[name] = 5.0
    opt.q_zp = None
    _, actual = run_graph(opt)
    np.testing.assert_allclose(
        actual, (raw.astype(np.float32) - default_zero) / 5.0, rtol=1e-6, atol=1e-6)

    opt.q_scale = None
    opt.q_zp = {name: 3}
    opt.q_zp[name] = -7
    _, actual = run_graph(opt)
    np.testing.assert_allclose(
        actual, (raw.astype(np.float32) + 7) / default_scale, rtol=1e-6, atol=1e-6)

    opt.q_zp = None
    assert opt.q_scale is None and opt.q_zp is None
    _, restored = run_graph(opt)
    np.testing.assert_allclose(restored, default, rtol=1e-6, atol=1e-6)

    opt.q_scale = {name: 5.0}
    assert dict(opt.q_scale.items()) == {name: 5.0}
    _, actual = run_graph(opt)
    np.testing.assert_allclose(
        actual, (raw.astype(np.float32) - default_zero) / 5.0, rtol=1e-6, atol=1e-6)


def test_model_bound_dequant_changes_only_the_named_output():
    _require_phase3_runtime()
    model = pyneat.Model(str(model_fixtures.strict_model_tar_path("SIMA_YOLO_TAR")))
    shape = model.input_specs()[0].shape
    values = np.random.default_rng(0).normal(size=shape).astype(np.float32)
    tensor = pyneat.Tensor.from_numpy(values, copy=True)
    defaults = pyneat.DequantOptions(model)
    scales, zeros = dict(defaults.q_scale.items()), dict(defaults.q_zp.items())
    assert len(scales) == 6 and scales.keys() == zeros.keys()

    raw = _model_outputs(model, tensor)
    default = _model_outputs(model, tensor, defaults)
    assert len(raw) == 6 and {name for name, _ in default} == scales.keys()
    for (_, quantized), (name, value) in zip(raw, default):
        assert quantized.dtype == np.int8 and quantized.shape == value.shape
        np.testing.assert_allclose(
            value, (quantized.astype(np.float32) - zeros[name]) / scales[name],
            rtol=1e-6, atol=1e-6)

    # Edit one output in the middle of the group, in place in the returned mapping.
    changed = default[4][0]
    edited = pyneat.DequantOptions(model)
    edited.q_scale[changed] = scales[changed] * 2.0
    result = _model_outputs(model, tensor, edited)
    assert [name for name, _ in result] == [name for name, _ in default]
    for (_, quantized), (name, before), (_, after) in zip(raw, default, result):
        if name == changed:
            np.testing.assert_allclose(
                after, (quantized.astype(np.float32) - zeros[name]) / (scales[name] * 2.0),
                rtol=1e-6, atol=1e-6)
            assert not np.allclose(after, before)
        else:
            np.testing.assert_array_equal(after, before)


def test_model_bound_dequant_placement():
    _require_phase3_runtime()
    path = str(model_fixtures.strict_model_tar_path("SIMA_RESNET50_TAR"))
    model = pyneat.Model(path)
    shape = model.input_specs()[0].shape
    values = np.random.default_rng(0).normal(size=shape).astype(np.float32)
    tensor = pyneat.Tensor.from_numpy(values, copy=True)
    reference, = model.run([tensor], 10000)
    (_, raw), = _model_outputs(model, tensor)

    def make_graph(nodes):
        graph = pyneat.Graph()
        graph.add(pyneat.nodes.input("in"))
        for node in nodes:
            graph.add(node)
        graph.add(pyneat.nodes.output("out"))
        return graph

    def run_graph(nodes, frame):
        run = make_graph(nodes).build([frame])
        try:
            assert run.push([frame])
            result, = run.pull_tensors(10000)
            return result.to_numpy(copy=True)
        finally:
            run.close()

    # After the model's inference with a pass-through node between, or with options taken
    # from another Model of the same archive, the node still gives the model's result.
    for options, between in ((pyneat.DequantOptions(model), [pyneat.nodes.queue()]),
                             (pyneat.DequantOptions(pyneat.Model(path)), [])):
        nodes = [model.preprocess(), model.inference(), *between, pyneat.nodes.dequant(options)]
        np.testing.assert_allclose(run_graph(nodes, tensor), reference.to_numpy(copy=True),
                                   rtol=1e-6, atol=1e-6)

    # INT8 tensors pushed from a graph input are refused when the graph is built.
    int8 = pyneat.Tensor.from_numpy(raw, copy=True, memory=pyneat.TensorMemory.DSP)
    graph = make_graph([pyneat.nodes.dequant(pyneat.DequantOptions(model))])
    with pytest.raises(pyneat.NeatError) as error:
        graph.build([int8])
    assert error.value.error_code == pyneat.ERROR_PIPELINE_SHAPE


def test_standalone_dequant_rejects_int16():
    _require_phase3_runtime()
    tensor = pyneat.Tensor.from_numpy(np.ones((1, 8, 8, 4), dtype=np.int16), copy=True,
                                      memory=pyneat.TensorMemory.DSP)
    options = pyneat.DequantOptions()
    options.q_scale, options.q_zp = 20.0, 3
    graph = pyneat.Graph()
    graph.add(pyneat.nodes.input("in"))
    graph.add(pyneat.nodes.dequant(options))
    graph.add(pyneat.nodes.output("out"))
    with pytest.raises(pyneat.NeatError, match="Dequant requires INT8 input and FP32 output"):
        graph.build([tensor])


@pytest.fixture(scope="module")
def source_id_clip(tmp_path_factory):
    _require_phase3_runtime()
    path = tmp_path_factory.mktemp("frame_ids") / "frames.mp4"
    frame_count = 90
    subprocess.run(
        [
            "gst-launch-1.0", "-q",
            "videotestsrc", f"num-buffers={frame_count}", "pattern=black", "!",
            "video/x-raw,format=I420,width=640,height=480,framerate=30/1", "!",
            "openh264enc", "!", "h264parse", "!", "mp4mux", "!",
            "filesink", f"location={path}",
        ],
        check=True,
        timeout=45,
    )
    return path, frame_count


def _video_decoder(path):
    options = pyneat.VideoInputGroupOptions()
    options.path = str(path)
    return pyneat.groups.video_input(options)


def _video_resnet():
    options = pyneat.ModelOptions()
    options.preprocess.kind = pyneat.InputKind.Image
    options.preprocess.color_convert.input_format = pyneat.PreprocessColorFormat.NV12
    options.preprocess.input_max_width = 640
    options.preprocess.input_max_height = 480
    options.preprocess.preset = pyneat.NormalizePreset.ImageNet
    return pyneat.Model(str(_resnet_tar_or_skip()), options)


def _lossless_run(graph):
    options = pyneat.RunOptions()
    options.overflow_policy = pyneat.OverflowPolicy.Block
    options.preset = pyneat.RunPreset.Reliable
    return graph.build(options)


def test_video_frame_ids_restart_after_model(source_id_clip):
    path, count = source_id_clip
    for with_model in (False, True, True):
        graph = pyneat.Graph()
        graph.add(_video_decoder(path))
        if with_model:
            graph.add(_video_resnet())
        graph.add(pyneat.nodes.output(pyneat.OutputOptions.every_frame(4)))
        run = _lossless_run(graph)
        try:
            previous_pts = -1
            for expected in range(count):
                status, sample, error = run.pull_status(8000)
                assert status == pyneat.PullStatus.Ok, (status, error.message, expected)
                assert sample.frame_id == expected
                assert sample.pts_ns > previous_pts
                assert round(sample.pts_ns * 30 / 1e9) == expected
                previous_pts = sample.pts_ns
                del sample
            assert run.pull_status(8000)[0] == pyneat.PullStatus.Closed
        finally:
            run.close()


def _realtime_video_frame_ids(path, fanout):
    graph = pyneat.Graph()
    sources = []
    for index in range(1 if fanout else 2):
        source = pyneat.Graph(f"file{index}")
        source.add(_video_decoder(path))
        source.add(pyneat.nodes.caps_raw("NV12", 640, 480, 30, pyneat.CapsMemory.Any))
        source.custom("identity sync=true")
        source.add(pyneat.nodes.output("raw"))
        sources.append(source)

    endpoints = ["scores0", "scores1"] if fanout else ["scores"]
    for index, endpoint in enumerate(endpoints):
        model = _video_resnet()
        options = model.input_appsrc_options(False)
        options.block = True
        branch = pyneat.Graph(f"model{index}")
        branch.connect(pyneat.nodes.input("raw", options), model)
        for i, source in enumerate(sources):
            link = pyneat.GraphLinkOptions()
            link.stream_id = f"file{i}"
            link.policy = pyneat.GraphLinkPolicy.RealtimeLatestByStream
            graph.connect(source, branch, link)
        sink = pyneat.Graph(f"results{index}")
        sink.add(pyneat.nodes.output(endpoint, pyneat.OutputOptions.every_frame(4)))
        graph.connect(branch, sink)

    delivered = {key: [] for key in (endpoints if fanout else ["file0", "file1"])}
    run = _lossless_run(graph)
    deadline = time.monotonic() + 30
    next_slow_pull = 0
    try:
        pending = set(endpoints)
        while pending:
            assert time.monotonic() < deadline, (pending, delivered)
            for endpoint in endpoints:
                if endpoint not in pending:
                    continue
                if endpoint == "scores1" and time.monotonic() < next_slow_pull:
                    continue
                status, sample, error = run.pull_status(endpoint, 5)
                if status == pyneat.PullStatus.Timeout:
                    continue
                if status == pyneat.PullStatus.Closed:
                    pending.remove(endpoint)
                    continue
                assert status == pyneat.PullStatus.Ok, (status, error.message)
                if endpoint == "scores1":
                    next_slow_pull = time.monotonic() + 0.06
                assert sample.frame_id == round(sample.pts_ns * 30 / 1e9)
                delivered[endpoint if fanout else sample.stream_id].append(sample.frame_id)
                del sample
            time.sleep(0.002)
    finally:
        run.close()

    return delivered


@pytest.mark.parametrize("case", ["mux", "slow_fanout"])
def test_realtime_video_frame_ids(source_id_clip, case, record_testsuite_property):
    path, count = source_id_clip
    # Select the native stop counters before GStreamer installs its process-wide
    # log filter. A subprocess also bounds a failure to drain a blocked branch.
    env = dict(os.environ, SIMA_GRAPH_DIAG_ON_STOP="1", SIMA_GST_SUPPRESS_DEVICE_LOGS="0")
    env.pop("GST_PLUGIN_SYSTEM_PATH_1_0", None)
    result = subprocess.run(
        [sys.executable, str(Path(__file__).resolve()), case, str(path)],
        capture_output=True,
        text=True,
        timeout=60,
        env=env,
    )
    assert result.returncode == 0, result.stderr
    rows = [line for line in result.stdout.splitlines() if line.startswith("delivered=")]
    assert len(rows) == 1, result.stdout
    delivered = json.loads(rows[0].split("=", 1)[1])

    # A fan-in can fuse into a GStreamer mux. The shared source in fan-out
    # always uses graph links, which report their admission counters on stop.
    diagnostics = result.stderr.splitlines()
    links = [line for line in diagnostics if "[GRAPH] realtime_link index=" in line]
    registered = 0
    for line in links:
        fields = dict(item.split("=", 1) for item in line.split() if item.startswith("credit_"))
        assert int(fields["credit_missing_key"]) == 0, line
        if int(fields["credit_registered"]):
            # Shutdown can drain outstanding credits without delivering a frame.
            by_output, _ = fields["credit_released"].split("/")
            assert int(by_output) > 0, line
            registered += int(fields["credit_registered"])
    if case == "slow_fanout":
        assert registered > 0, diagnostics[-10:]

    for key, ids in delivered.items():
        record_testsuite_property(f"{key}_drops", count - len(ids))
        assert len(ids) >= 2 and ids == sorted(set(ids)), (key, ids)
        assert 0 <= ids[0] and count // 2 <= ids[-1] < count, (key, ids)


if __name__ == "__main__":
    if len(sys.argv) != 3 or sys.argv[1] not in ("mux", "slow_fanout"):
        raise SystemExit("expected <mux|slow_fanout> <video path>")
    frames = _realtime_video_frame_ids(Path(sys.argv[2]), sys.argv[1] == "slow_fanout")
    print("delivered=" + json.dumps(frames))
