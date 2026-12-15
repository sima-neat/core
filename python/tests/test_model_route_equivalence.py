"""Model.run, ModelRunner.run, ModelRunner push/pull and a Graph with the Model give one answer.

These are the four ways the docs run a model. For one input frame they must return the same
tensors, and Model.run must return the same tensors every time it sees that frame. The claim is
exact equality: every route runs the same package on the same pixels. Model.run gets its own
Model because it keeps its runner. The ModelRunner is closed before the Graph builds, so no
route can reuse a runner that another route built.

Named YOLOv8 graphs also check that discovery matches the endpoints used for a live frame.

Needs SIMA_RESNET50_TAR, SIMA_YOLO_TAR, pcie_host/tutorials/assets/labrador.jpg and
tests/images/people.jpg.
"""
from pathlib import Path

import cv2
import numpy as np

import model_fixture_helpers as model_fixtures
import pyneat
from test_decode_bbox import _yolov8_image_model
from test_real_model_fixtures import (
    _decode_rgb_image,
    _image_input_model,
    _release_accelerator_outputs,
    _resolve_fixture_image,
    _rgb_tensor,
    _sample_tensors,
    _single_sample,
)

TIMEOUT_MS = 30000
REPEATS = 10
LABRADOR = "pcie_host/tutorials/assets/labrador.jpg"
PEOPLE = "tests/images/people.jpg"
# Same image and class as tutorial 026 and test_real_model_fixtures.py.
LABRADOR_CLASS = 208


def _image(rel_path):
  # A missing fixture must fail, not skip, or the check silently stops running.
  path = _resolve_fixture_image(Path(rel_path))
  assert path is not None, f"{rel_path} is not installed"
  return _decode_rgb_image(path)


def _resnet50():
  return _image_input_model(model_fixtures.strict_model_tar_path("SIMA_RESNET50_TAR"))


def _yolov8s():
  # The helper's defaults are the options of the Graph example in hello-neat/run_an_app.md.
  return _yolov8_image_model(model_fixtures.strict_model_tar_path("SIMA_YOLO_TAR"))


def _tensor_arrays(tensors):
  return [tensor.to_numpy(copy=True) for tensor in tensors]


def _decoded_rows(tensors):
  return [rows.to_numpy(copy=True) for rows in pyneat.decode_bbox(list(tensors))]


def _route_outputs(make_model, image, convert):
  """`convert` of each route's output for one frame, keyed by route.

  Outputs become NumPy copies at once and the device-side objects are dropped before the next
  route builds, as _release_accelerator_outputs asks.
  """
  outputs = {}

  model = make_model()
  repeats = [convert(model.run([_rgb_tensor(image)], timeout_ms=TIMEOUT_MS))
             for _ in range(REPEATS)]
  # Model.run keeps its runner until the Model goes away (Model::Impl::run_sync).
  del model
  _release_accelerator_outputs()
  outputs["Model.run"] = repeats[0]

  model = make_model()
  runner = model.build([_rgb_tensor(image)])
  try:
    outputs["ModelRunner.run"] = convert(runner.run([_rgb_tensor(image)], timeout_ms=TIMEOUT_MS))
    assert runner.push([_rgb_tensor(image)])
    sample = runner.pull(TIMEOUT_MS)
    assert sample is not None, "ModelRunner.pull timed out"
    outputs["ModelRunner.push/pull"] = convert(_sample_tensors(_single_sample(sample)))
    del sample
  finally:
    runner.close()
  _release_accelerator_outputs()

  graph = pyneat.Graph()
  graph.add(pyneat.nodes.input())
  graph.add(model)
  graph.add(pyneat.nodes.output())
  run = graph.build([_rgb_tensor(image)])
  try:
    assert run.push([_rgb_tensor(image)])
    outputs["Graph"] = convert(run.pull_tensors(TIMEOUT_MS))
  finally:
    run.close()
  del model
  _release_accelerator_outputs()

  return repeats, outputs


def _assert_same(got, expected, what):
  assert len(got) == len(expected), f"{what}: {len(got)} outputs, expected {len(expected)}"
  for index, (actual, reference) in enumerate(zip(got, expected)):
    context = f"{what}, output {index}"
    assert actual.dtype == reference.dtype, f"{context}: {actual.dtype} vs {reference.dtype}"
    assert actual.shape == reference.shape, f"{context}: {actual.shape} vs {reference.shape}"
    assert np.array_equal(actual, reference), f"{context}:\n{actual}\nexpected\n{reference}"
    # array_equal takes +0.0 and -0.0 as equal.
    assert actual.tobytes() == reference.tobytes(), f"{context}: equal values, different bytes"


def _assert_routes_agree(repeats, outputs):
  for index, repeat in enumerate(repeats[1:], start=2):
    _assert_same(repeat, repeats[0], f"Model.run call {index} against call 1")
  for route, got in outputs.items():
    _assert_same(got, outputs["Model.run"], f"{route} against Model.run")


def test_resnet50_routes_give_the_same_logits():
  repeats, outputs = _route_outputs(_resnet50, _image(LABRADOR), _tensor_arrays)

  logits = outputs["Model.run"]
  assert len(logits) == 1 and logits[0].shape == (1, 1000), [a.shape for a in logits]
  # A known answer first, so that four equal but wrong outputs cannot pass.
  assert int(logits[0].argmax()) == LABRADOR_CLASS
  _assert_routes_agree(repeats, outputs)


def test_yolov8_routes_give_the_same_detections():
  repeats, outputs = _route_outputs(_yolov8s, _image(PEOPLE), _decoded_rows)

  rows = outputs["Model.run"]
  assert len(rows) == 1 and rows[0].shape[1] == 6, [a.shape for a in rows]
  # Equal empty results would prove nothing.
  assert len(rows[0]) > 0, "Model.run found no detections on people.jpg"
  _assert_routes_agree(repeats, outputs)


def _yolov8_endpoint_fixture():
  opt = pyneat.ModelOptions()
  opt.preprocess.kind = pyneat.InputKind.Image
  opt.preprocess.preset = pyneat.NormalizePreset.COCO_YOLO
  opt.decode_type = pyneat.BoxDecodeType.YoloV8
  opt.top_k = 100
  model = pyneat.Model(str(model_fixtures.strict_model_tar_path("SIMA_YOLO_TAR")), opt)
  return model, cv2.resize(_image(PEOPLE), (640, 640))


def _assert_yolov8_detections(detections):
  rows, = detections
  assert rows.ndim == 2 and rows.shape[1] == 6 and len(rows) > 0, rows.shape


def test_yolov8_linear_graph_exposes_only_live_endpoints():
  model, image = _yolov8_endpoint_fixture()
  graph = pyneat.Graph("classifier")
  graph.add(pyneat.nodes.input("image"))
  graph.add(model)
  graph.add(pyneat.nodes.output("classes"))
  graph_names = graph.inputs(), graph.outputs()

  run = graph.build()
  try:
    run_names = run.input_names(), run.output_names()
    assert run_names == (["image"], ["classes"])
    assert run.push("image", [_rgb_tensor(image)]), run.last_error()
    detections = _decoded_rows(run.pull_tensors("classes", timeout_ms=TIMEOUT_MS))
  finally:
    run.close()
    _release_accelerator_outputs()

  _assert_yolov8_detections(detections)
  assert graph_names == run_names


def test_yolov8_branch_combine_exposes_only_live_endpoints():
  model, image = _yolov8_endpoint_fixture()
  branch = pyneat.graphs.branch("image_input", ["model_image", "original_image"])
  inference = pyneat.Graph("model_inference_graph")
  inference.add(pyneat.nodes.input("model_image"))
  inference.add(model)
  inference.add(pyneat.nodes.output("bbox"))
  combine = pyneat.graphs.combine(
      ["original_image", "bbox"], "render_inputs", pyneat.CombinePolicy.ByFrame)
  app = pyneat.Graph("app")
  app.connect(branch, inference)
  app.connect(branch, combine)
  app.connect(inference, combine)
  graph_names = app.inputs(), app.outputs()

  frame = pyneat.make_tensor_sample("image_input", _rgb_tensor(image))
  frame.frame_id = 0
  run = app.build()
  sample = None
  try:
    run_names = run.input_names(), run.output_names()
    assert run_names == (["image_input"], ["render_inputs"])
    assert run.push("image_input", [frame]), run.last_error()
    sample = run.pull("render_inputs", timeout_ms=TIMEOUT_MS)
    assert sample is not None, run.last_error()
    assert sample.kind == pyneat.SampleKind.Bundle
    assert sample.frame_id == frame.frame_id
    assert [field.stream_label for field in sample.fields] == ["original_image", "bbox"]
    preview = _tensor_arrays(_sample_tensors(sample.fields[0]))
    detections = _decoded_rows(_sample_tensors(sample.fields[1]))
  finally:
    del sample
    run.close()
    _release_accelerator_outputs()

  _assert_same(preview, [image], "original_image")
  _assert_yolov8_detections(detections)
  assert graph_names == run_names
