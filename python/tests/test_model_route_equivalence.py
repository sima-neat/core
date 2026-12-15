"""Model.run, ModelRunner.run, ModelRunner push/pull and a Graph with the Model give one answer.

These are the four ways the docs run a model. For one input frame they must return the same
tensors, and Model.run must return the same tensors every time it sees that frame. The claim is
exact equality: every route runs the same package on the same pixels. Model.run gets its own
Model because it keeps its runner. The ModelRunner is closed before the Graph builds, so no
route can reuse a runner that another route built.

Named YOLOv8 graphs also check that discovery matches the endpoints used for a live frame.
The ResNet save/load fixture checks aggregate naming and replays an older connected name.

Needs SIMA_RESNET50_TAR, SIMA_YOLO_TAR, pcie_host/tutorials/assets/labrador.jpg and
tests/images/people.jpg.
"""
from pathlib import Path
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile

import cv2
import numpy as np
import pytest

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
RESNET50_MPK_NAME = "resnet_50_w8a8"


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


def _named_graph_outputs(graph, image, *, seeded=False, convert=_tensor_arrays):
  names = (["image"], ["classes"])
  tensor = _rgb_tensor(image)
  run = graph.build([tensor]) if seeded else graph.build()
  try:
    assert (run.input_names(), run.output_names()) == names
    assert run.push("image", [tensor]), run.last_error()
    outputs = convert(run.pull_tensors("classes", timeout_ms=TIMEOUT_MS))
  finally:
    run.close()
    _release_accelerator_outputs()
  assert (graph.inputs(), graph.outputs()) == names
  return outputs


def _classifier_graph(model=None):
  graph = pyneat.Graph("classifier")
  graph.add(pyneat.nodes.input("image"))
  if model is not None:
    graph.add(model)
  graph.add(pyneat.nodes.output("classes"))
  return graph


def _classifier_logits(graph, image, *, seeded=False):
  outputs = _named_graph_outputs(graph, image, seeded=seeded)
  logits, = outputs
  assert logits.shape == (1, 1000) and logits.dtype == np.float32
  assert int(logits.argmax()) == LABRADOR_CLASS
  return logits


def _classifier_egress(document):
  edge, = [edge for edge in document["edges"]
           if edge["kind"] == "public_endpoint" and edge.get("to_endpoint") == "classes"]
  return edge


def _save_legacy_classifier(route, path):
  ingress = pyneat.Graph()
  ingress.add(pyneat.nodes.input("image"))
  egress = pyneat.Graph()
  egress.add(pyneat.nodes.output("classes"))
  graph = pyneat.Graph("classifier")
  graph.connect(ingress, route)
  graph.connect(route, egress)
  graph.save(str(path))

  document = json.loads(path.read_text())
  fragment, = document["model_fragments"]
  assert not fragment["route_options"].pop("buffer_name", "")
  edge = _classifier_egress(document)
  assert edge["from_endpoint"] == RESNET50_MPK_NAME
  # Older Graphs saved the sanitized extraction path as the aggregate edge label.
  edge["from_endpoint"] = "tmp_ng-old_resnet_etc"
  path.write_text(json.dumps(document))


def _assert_missing_classifier_archive(saved):
  archive = saved.parent / "missing-resnet.tar.gz"
  path = saved.parent / "classifier-missing.json"
  document = json.loads(saved.read_text())
  document["model_fragments"][0]["source_path"] = str(archive)
  path.write_text(json.dumps(document))

  with pytest.raises(pyneat.NeatError) as direct:
    pyneat.Model(str(archive))
  with pytest.raises(pyneat.NeatError) as loaded:
    pyneat.Graph.load(str(path))
  error = loaded.value
  assert error.error_code == direct.value.error_code == "io.model_not_found"
  upstream = json.loads(direct.value.report_json)
  restored = json.loads(error.report_json)
  assert restored.pop("repro_note") == error.repro_note
  detail, hint = error.repro_note.split("\nHint: ")
  assert hint and hint == upstream.pop("repro_note").split("\nHint: ", 1)[1]
  assert restored == upstream
  for context in ("Graph::load", "model_fragments", "index=0", str(path), str(archive)):
    assert context in detail
  prefix = f"[{error.error_code}]"
  assert prefix not in error.repro_note
  assert str(error) == f"{prefix} {error.repro_note}"


def _classifier_roundtrip_process(phase, directory):
  image = cv2.resize(_image(LABRADOR), (224, 224))
  saved = directory / "classifier.json"
  again = directory / "classifier-resaved.json"
  control = directory / "identity.json"
  open_route = directory / "open-route.json"
  legacy = directory / "legacy-classifier.json"
  options = pyneat.ModelOptions()
  options.preprocess.kind = pyneat.InputKind.Image
  options.preprocess.preset = pyneat.NormalizePreset.ImageNet
  archive = model_fixtures.strict_model_tar_path("SIMA_RESNET50_TAR")
  if phase == "save":
    model = pyneat.Model(str(archive), options)
    route = model.graph()
    assert route.outputs() == [RESNET50_MPK_NAME]
    route.save(str(open_route))
    _save_legacy_classifier(route, legacy)
    graph = _classifier_graph(model)
    reference = _classifier_logits(graph, image)
    _assert_same([_classifier_logits(graph, image, seeded=True)], [reference], "original seeded")
    np.save(directory / "logits.npy", reference)
    graph.save(str(saved))
    _classifier_graph().save(str(control))
    loaded = pyneat.Graph.load(str(saved))
    for seeded in (False, True):
      _assert_same([_classifier_logits(loaded, image, seeded=seeded)], [reference],
                   f"same-process reload (seeded={seeded})")
    loaded.save(str(again))
  else:
    reference = np.load(directory / "logits.npy", allow_pickle=False)
    for path in (saved, again):
      graph = pyneat.Graph.load(str(path))
      for seeded in (False, True):
        _assert_same([_classifier_logits(graph, image, seeded=seeded)], [reference],
                     f"fresh process ({path.name}, seeded={seeded})")

    names = pyneat.Graph.load(str(open_route)).outputs()
    assert names == [RESNET50_MPK_NAME]
    renamed = directory / "renamed-classifier.tar.gz"
    shutil.copyfile(archive, renamed)
    assert pyneat.Model(str(renamed), options).graph().outputs() == names

    graph = pyneat.Graph.load(str(legacy))
    _assert_same([_classifier_logits(graph, image)], [reference], "legacy endpoint replay")
    legacy_again = directory / "legacy-resaved.json"
    graph.save(str(legacy_again))
    old_edge = _classifier_egress(json.loads(legacy.read_text()))
    new_edge = _classifier_egress(json.loads(legacy_again.read_text()))
    assert new_edge["from_endpoint"] == old_edge["from_endpoint"]
    _assert_missing_classifier_archive(saved)
  _assert_same(_named_graph_outputs(pyneat.Graph.load(str(control)), image), [image],
               "no-model save/load")


def test_resnet50_saved_graph_runs_in_a_fresh_process(tmp_path, capfd):
  archive = model_fixtures.strict_model_tar_path("SIMA_RESNET50_TAR").resolve()

  def digest():
    value = hashlib.sha256()
    with archive.open("rb") as source:
      for chunk in iter(lambda: source.read(1024 * 1024), b""):
        value.update(chunk)
    return value.digest()

  before = digest()
  # Use a short, private extraction path that is retained on failure.
  mpk = Path(tempfile.mkdtemp(prefix="ng-", dir=os.environ.get("SIMA_MPK_EXTRACT_ROOT")))
  env = dict(os.environ, SIMA_RESNET50_TAR=str(archive), SIMA_MPK_CLEANUP_EXTRACTED="1",
             SIMA_MPK_EXTRACT_ROOT=str(mpk), SIMA_MPK_EXTRACT_GC_STALE_PROC="0")

  def phase(name):
    # Send diagnostics to the outer owner, even under pytest's default capture.
    with capfd.disabled():
      child = subprocess.Popen(
          [sys.executable, str(Path(__file__).resolve()), name, str(tmp_path)], env=env)
    # A reporting interruption must not kill a child that may still own accelerator buffers.
    code = child.wait()
    assert code == 0, f"classifier {name} exited with {code}; extraction root: {mpk}"
    assert not any(mpk.iterdir()), f"classifier {name} left files in {mpk}"

  phase("save")
  original = json.loads((tmp_path / "classifier.json").read_text())
  fragment, = original["model_fragments"]
  resaved = json.loads((tmp_path / "classifier-resaved.json").read_text())
  assert Path(fragment["source_path"]) == archive
  assert resaved["model_fragments"][0]["model_id"] == fragment["model_id"]
  extraction = Path(fragment["model_id"])
  assert mpk.resolve() in extraction.parents
  assert not extraction.exists(), "save process did not retire its extraction directory"
  phase("load")
  assert digest() == before
  mpk.rmdir()


def test_yolov8_connected_saved_graph_keeps_named_detections(tmp_path):
  model, image = _yolov8_endpoint_fixture()
  ingress = pyneat.Graph("ingress")
  ingress.add(pyneat.nodes.input("image"))
  route = model.graph()
  egress = pyneat.Graph("egress")
  egress.add(pyneat.nodes.output("classes"))
  graph = pyneat.Graph("detector")
  graph.connect(ingress, route)
  graph.connect(route, egress)

  expected = _named_graph_outputs(graph, image, convert=_decoded_rows)
  _assert_yolov8_detections(expected)
  saved = str(tmp_path / "detector.json")
  graph.save(saved)
  loaded = pyneat.Graph.load(saved)
  _assert_same(_named_graph_outputs(loaded, image, convert=_decoded_rows), expected,
               "connected YOLO reload")


if __name__ == "__main__":
  _classifier_roundtrip_process(sys.argv[1], Path(sys.argv[2]))
