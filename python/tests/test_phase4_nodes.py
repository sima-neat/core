"""Build-time node factory tests; model-bound cases use the strict ResNet-50 w8a8 fixture."""

from __future__ import annotations

import model_fixture_helpers as model_fixtures
import pyneat
import pytest


NEW_FACTORIES = (
    "custom",
    "caps_raw",
    "format_filter",
    "caps_nv12_sys_mem",
    "camera_input",
    "file_input",
    "image_decode",
    "jpeg_decode",
    "video_scale",
    "video_rate",
    "image_freeze",
    "video_track_select",
    "still_image_input",
    "sima_render",
    "sima_argmax",
    "cast",
    "cast_tess",
    "dequant",
    "detess",
    "detess_cast",
)


def test_phase4_node_factories_present():
  for name in NEW_FACTORIES:
    assert hasattr(pyneat.nodes, name), name
  # caps_i420 is deferred (S8/S10) — must not be bound yet.
  assert not hasattr(pyneat.nodes, "caps_i420")


def test_caps_and_media_nodes_construct():
  # Each returns a real Node (build-time description). still_image_input reads an image file at
  # construction, so it is exercised separately.
  built = [
      pyneat.nodes.caps_raw("NV12", width=640, height=640, fps=30),
      pyneat.nodes.caps_raw("RGB"),
      pyneat.nodes.format_filter(format="NV12"),
      pyneat.nodes.caps_nv12_sys_mem(1920, 1080, 30),
      pyneat.nodes.camera_input(),
      pyneat.nodes.file_input("input.mp4"),
      pyneat.nodes.image_decode(),
      pyneat.nodes.jpeg_decode(),
      pyneat.nodes.video_scale(),
      pyneat.nodes.video_rate(),
      pyneat.nodes.image_freeze(),
      pyneat.nodes.image_freeze(num_buffers=1),
      pyneat.nodes.video_track_select(),
      pyneat.nodes.video_track_select(video_pad_index=1),
  ]
  for node in built:
    assert isinstance(node, pyneat.Node)


@pytest.mark.parametrize("name", ["YUYV", "YUY2", "yuyv", "yuy2"])
def test_caps_raw_delivers_packed_frames_for_every_yuyv_spelling(name):
  graph = pyneat.Graph()
  graph.custom_with_role(
      "videotestsrc num-buffers=1 is-live=false ! "
      "video/x-raw,format=RGB,width=32,height=24,framerate=30/1",
      pyneat.InputRole.Source,
  )
  graph.add(pyneat.nodes.video_convert())
  graph.add(pyneat.nodes.caps_raw(name))
  graph.add(pyneat.nodes.output())
  run = graph.build()
  try:
    sample = run.pull(5000)
  finally:
    run.close()
  assert sample.format == "YUY2"
  [tensor] = sample.tensors
  assert tensor.dtype == pyneat.TensorDType.UInt8
  assert list(tensor.shape) == [24, 32, 2]


def test_video_rate_drops_only():
  graph = pyneat.Graph()
  graph.add(pyneat.nodes.video_rate())
  assert "drop-only=true" in graph.describe_backend()


def test_video_track_select_defaults_to_video_pad_0():
  graph = pyneat.Graph()
  graph.add(pyneat.nodes.video_track_select())
  assert graph.describe_backend().endswith(".video_0")

  graph = pyneat.Graph()
  graph.add(pyneat.nodes.video_track_select(video_pad_index=1))
  assert graph.describe_backend().endswith(".video_1")


def test_camera_input_options_roundtrip():
  opt = pyneat.CameraInputOptions()
  assert opt.width == 1920
  assert opt.height == 1080
  assert opt.framerate_num == 30
  assert opt.framerate_den == 1
  assert opt.format == "NV12"
  assert opt.buffer_name == "camera"
  assert opt.insert_queue is True
  assert opt.leaky_queue is True
  assert opt.queue_depth == 2
  assert opt.allow_cpu_fallback is False

  opt.camera_name = "imx477 5-001a"
  opt.width = 1280
  opt.height = 720
  opt.framerate_num = 60
  opt.framerate_den = 1
  opt.format = "NV12"
  opt.buffer_name = "camera0"
  opt.insert_queue = False
  opt.leaky_queue = False
  opt.queue_depth = 4
  opt.allow_cpu_fallback = True

  assert opt.camera_name == "imx477 5-001a"
  assert opt.width == 1280
  assert opt.height == 720
  assert opt.framerate_num == 60
  assert opt.buffer_name == "camera0"
  assert opt.insert_queue is False
  assert opt.leaky_queue is False
  assert opt.queue_depth == 4
  assert opt.allow_cpu_fallback is True
  opt.camera_name = None
  assert opt.camera_name is None
  assert isinstance(pyneat.nodes.camera_input(opt, capture_buffer_count=32), pyneat.Node)


CAMERA_CONTROL_FIELDS = (
    "auto_exposure",
    "auto_white_balance",
    "exposure_time_us",
    "analogue_gain",
    "digital_gain",
    "color_gains",
)


def _manual_camera_controls():
  opt = pyneat.CameraInputOptions()
  opt.auto_exposure = False
  opt.exposure_time_us = 5000
  opt.analogue_gain = 2.0
  opt.digital_gain = 1.25
  opt.auto_white_balance = False
  opt.color_gains = (256.0, 320.5)
  return opt


def test_camera_input_controls_reach_libcamerasrc(tmp_path):
  opt = pyneat.CameraInputOptions()
  for field in CAMERA_CONTROL_FIELDS:
    assert getattr(opt, field) is None, field
  plain = pyneat.Graph()
  plain.add(pyneat.nodes.camera_input(opt))
  for prop in ("ae-enable", "awb-enable", "exposure-time", "gain"):
    assert prop not in plain.describe_backend()

  opt = _manual_camera_controls()
  assert opt.auto_exposure is False
  assert opt.auto_white_balance is False
  assert opt.exposure_time_us == 5000
  assert opt.analogue_gain == 2.0
  assert opt.digital_gain == 1.25
  assert opt.color_gains == (256.0, 320.5)
  expected = ("ae-enable=false awb-enable=false exposure-time=5000 analogue-gain=2 "
              'digital-gain=1.25 colour-gains="<(float)256,(float)320.5>" ! capsfilter')
  graph = pyneat.Graph()
  graph.add(pyneat.nodes.camera_input(opt))
  assert expected in graph.describe_backend()
  graph.add(pyneat.nodes.output())
  path = tmp_path / "camera.json"
  graph.save(str(path))
  saved = path.read_text()
  assert "ae-enable=false" in saved
  assert "(float)320.5" in saved

  for field in CAMERA_CONTROL_FIELDS:
    setattr(opt, field, None)
    assert getattr(opt, field) is None, field
  with pytest.raises(TypeError):
    opt.color_gains = (1.0,)


def test_camera_input_controls_boundaries():
  opt = _manual_camera_controls()
  opt.color_gains = [256.0, 384.0]
  assert opt.color_gains == (256.0, 384.0)
  opt.exposure_time_us = 1
  opt.analogue_gain = 1.0
  opt.digital_gain = 1.0
  graph = pyneat.Graph()
  graph.add(pyneat.nodes.camera_input(opt, capture_buffer_count=0))
  assert ("exposure-time=1 analogue-gain=1 digital-gain=1 "
          'colour-gains="<(float)256,(float)384>"') in graph.describe_backend()
  with pytest.raises(TypeError):
    opt.exposure_time_us = 2**31
  assert opt.exposure_time_us == 1


@pytest.mark.parametrize(
    "field,value,fragment",
    [
        ("auto_exposure", None, "exposure_time_us=5000 requires auto_exposure=false (got unset)"),
        ("auto_exposure", True, "exposure_time_us=5000 requires auto_exposure=false (got true)"),
        ("auto_white_balance", None,
         "color_gains=(256, 320.5) requires auto_white_balance=false (got unset)"),
        ("exposure_time_us", 0, "exposure_time_us=0 is out of range"),
        ("analogue_gain", 0.5, "analogue_gain=0.5 is out of range"),
        ("digital_gain", float("nan"), "digital_gain=nan is out of range"),
        ("color_gains", (256.0, -1.0), "color_gains=(256, -1) is out of range"),
    ],
)
def test_camera_input_controls_refuse_invalid_requests(field, value, fragment):
  opt = _manual_camera_controls()
  setattr(opt, field, value)
  with pytest.raises(pyneat.NeatError) as failure:
    pyneat.nodes.camera_input(opt)
  assert failure.value.error_code == pyneat.ERROR_OPTION_OUT_OF_RANGE
  assert "CameraInput: " + fragment in str(failure.value)


def test_format_filter_accepts_memory_enum():
  node = pyneat.nodes.format_filter("NV12", memory=pyneat.CapsMemory.Any)
  assert isinstance(node, pyneat.Node)


def test_custom_node_is_connectable_vertex():
  # S5: nodes.custom returns a Node object usable as a graph vertex (connect()-able), which the
  # linear-only Graph.custom method cannot express. Graph.custom remains a fluent method.
  node = pyneat.nodes.custom(
      "videotestsrc num-buffers=1 is-live=false ! "
      "video/x-raw,format=RGB,width=16,height=16,framerate=1/1",
      pyneat.InputRole.Source,
  )
  assert isinstance(node, pyneat.Node)
  graph = pyneat.Graph()
  assert graph.add(node) is graph
  assert "videotestsrc" in graph.describe_backend()
  # The two APIs are distinct surfaces, not duplicates.
  assert callable(pyneat.Graph.custom)


def test_custom_defaults_to_internal_role():
  node = pyneat.nodes.custom("identity")
  assert isinstance(node, pyneat.Node)


def test_still_image_input_signature():
  # Present and bound with plain-int geometry (strong-typedef args wrapped). Not constructed here
  # because the C++ constructor loads/encodes the image file at build time.
  assert hasattr(pyneat.nodes, "still_image_input")


def test_sima_render_and_argmax_nodes():
  # S6: sima_render is bound so the bbox-overlay power isn't stranded by the deferred UdpOutputGroupG.
  render_opt = pyneat.SimaRenderOptions()
  render_opt.transmit = True
  render_opt.silent = False
  assert render_opt.transmit is True
  assert isinstance(pyneat.nodes.sima_render(), pyneat.Node)
  assert isinstance(pyneat.nodes.sima_render(render_opt), pyneat.Node)

  argmax_opt = pyneat.SimaArgMaxOptions()
  argmax_opt.sima_allocator_type = 2
  argmax_opt.axis = 0
  argmax_opt.keepdims = True
  assert isinstance(pyneat.nodes.sima_argmax(), pyneat.Node)
  assert isinstance(pyneat.nodes.sima_argmax(argmax_opt), pyneat.Node)


def test_sima_argmax_options_roundtrip():
  opt = pyneat.SimaArgMaxOptions()
  assert opt.axis == -1
  assert opt.keepdims is False
  for axis, keepdims in ((0, True), (-2, False), (1, True), (-1, False)):
    opt.axis = axis
    opt.keepdims = keepdims
    assert opt.axis == axis
    assert opt.keepdims is keepdims


def test_cvu_atom_options_roundtrip():
  cast = pyneat.CastOptions()
  cast.direction = pyneat.CastDirection.Fp32ToBf16
  cast.num_buffers = 4
  assert cast.direction == pyneat.CastDirection.Fp32ToBf16
  assert cast.num_buffers == 4

  dq = pyneat.DequantOptions()
  dq.model_managed = True
  dq.q_scale = 0.5
  dq.q_zp = 3
  assert dq.model_managed is True
  assert dq.q_scale == 0.5
  assert dq.q_zp == 3

  for cls in (pyneat.CastTessOptions, pyneat.DetessOptions, pyneat.DetessCastOptions):
    opt = cls()
    opt.num_buffers = 2
    assert opt.num_buffers == 2


def test_cvu_atom_nodes_construct_standalone():
  # The forms that don't need model-managed params construct standalone.
  dq_opt = pyneat.DequantOptions()
  dq_opt.q_scale = 0.5
  dq_opt.q_zp = 0
  built = [
      pyneat.nodes.cast(),
      pyneat.nodes.cast(pyneat.CastOptions()),
      pyneat.nodes.cast_tess(),
      pyneat.nodes.dequant(dq_opt),
      pyneat.nodes.detess(),
  ]
  for node in built:
    assert isinstance(node, pyneat.Node)


def test_dequant_requires_quant_params():
  import pytest

  with pytest.raises(RuntimeError, match="q_scale"):
    pyneat.nodes.dequant()

  opt = pyneat.DequantOptions()
  opt.model_managed = True
  with pytest.raises(RuntimeError, match="q_scale"):
    pyneat.nodes.dequant(opt)


def test_dequant_options_from_model():
  import pytest

  path = model_fixtures.strict_model_tar_path("SIMA_RESNET50_TAR")
  model = pyneat.Model(str(path))
  opt = pyneat.DequantOptions(model)
  assert isinstance(pyneat.nodes.dequant(opt), pyneat.Node)
  assert opt.model_managed is True
  assert opt.q_scale is not None and opt.q_scale > 0
  assert isinstance(opt.q_zp, int)
  assert opt.num_buffers_locked is True
  assert (opt.num_buffers, opt.num_buffers_model) == (4, 4)

  opt.q_scale *= 2
  opt.q_zp += 1
  assert isinstance(pyneat.nodes.dequant(opt), pyneat.Node)

  opt.q_scale = {"not-an-output": 1.0}
  saved_mapping = opt.q_scale
  with pytest.raises(pyneat.NeatError, match="unknown output 'not-an-output'") as error:
    pyneat.nodes.dequant(opt)
  assert error.value.error_code == pyneat.ERROR_OPTION_OUT_OF_RANGE
  del opt
  saved_mapping["not-an-output"] = 2.0
  assert saved_mapping["not-an-output"] == 2.0

  opt = pyneat.DequantOptions(model)
  for invalid in (0.0, float("nan"), float("inf"), 1e-100):
    opt.q_scale = invalid
    with pytest.raises(pyneat.NeatError, match="finite positive multiplier") as error:
      pyneat.nodes.dequant(opt)
    assert error.value.error_code == pyneat.ERROR_OPTION_OUT_OF_RANGE
    assert f"q_scale value {invalid:g} is invalid" in str(error.value)
  opt.q_scale = None
  opt.q_zp = -129
  with pytest.raises(pyneat.NeatError, match="INT8 zero point") as error:
    pyneat.nodes.dequant(opt)
  assert error.value.error_code == pyneat.ERROR_OPTION_OUT_OF_RANGE
  opt.q_zp = None
  # None means the model's own values, and reads back as set.
  assert opt.q_scale is None and opt.q_zp is None
  assert isinstance(pyneat.nodes.dequant(opt), pyneat.Node)

  standalone = pyneat.DequantOptions()
  standalone.q_scale = {"output": 0.5}
  standalone.q_zp = 0
  with pytest.raises(pyneat.NeatError, match=r"requires DequantOptions\(Model\)") as error:
    pyneat.nodes.dequant(standalone)
  assert error.value.error_code == pyneat.ERROR_OPTION_OUT_OF_RANGE


def test_dequant_option_values_that_do_not_convert():
  import pytest

  opt = pyneat.DequantOptions()
  opt.q_scale = {"out": 0.25}
  opt.q_zp = 3
  for parameter, value, expected in (
      ("q_zp", 2**70, "q_zp value 1180591620717411303424 is not"),
      ("q_zp", {"out": 2**70}, "q_zp value 1180591620717411303424 for output 'out' is not"),
      ("q_zp", "x", "q_zp value 'x' is not"),
      ("q_zp", {3: 0}, "q_zp output name 3 is not a string"),
      ("q_scale", {"out": "x"}, "q_scale value 'x' for output 'out' is not"),
  ):
    with pytest.raises(pyneat.NeatError) as error:
      setattr(opt, parameter, value)
    assert error.value.error_code == pyneat.ERROR_OPTION_OUT_OF_RANGE
    assert expected in str(error.value)
    # A refused edit keeps the previous value.
    assert len(opt.q_scale) == 1 and opt.q_scale["out"] == 0.25 and opt.q_zp == 3


def test_cvu_atom_from_model_constructors_registered():
  # The optional atoms may be absent from this model's route. When admitted, the model supplies
  # the options needed for the node factory.
  path = model_fixtures.strict_model_tar_path("SIMA_RESNET50_TAR")
  model = pyneat.Model(str(path))
  atoms = {
      pyneat.CastTessOptions: pyneat.nodes.cast_tess,
      pyneat.DetessOptions: pyneat.nodes.detess,
      pyneat.DetessCastOptions: pyneat.nodes.detess_cast,
  }
  for opt_cls, factory in atoms.items():
    try:
      opt = opt_cls(model)
    except RuntimeError:
      continue  # stage not in this model's route — overload exists and validated correctly
    except TypeError as exc:  # pragma: no cover - registration regression guard
      raise AssertionError(f"{opt_cls.__name__}(Model) overload not registered: {exc}")
    assert isinstance(factory(opt), pyneat.Node)
