"""Matching branches by capture time (OutputOptions.match_within_ms, reuse_last) in Python.

The programs of docs/develop-apps/development-workflow/match-by-capture-time.mdx run here with small
arrays; the page's code blocks are the parts between the "docs" marks. The options' own rules are
in test_api_surface.py. Runs on the Dataflow backend, in a child process when this one has the other.
"""

from __future__ import annotations

import os
import subprocess
import sys
import time

import numpy as np
import pytest

import pyneat

_START_NS = 1_000_000_000


def _at_ms(ms: int) -> int:
  return _START_NS + ms * 1_000_000


# docs: stamped
def stamped(array, captured_ns, frame_id=-1, memory=pyneat.TensorMemory.CPU):
  """The array as an item, captured at `captured_ns` of time.monotonic_ns()."""
  stamp = pyneat.Stamp(
      frame_id=frame_id,
      source_time=pyneat.TimePoint(captured_ns, pyneat.ClockId.Monotonic))
  tensor = pyneat.Tensor.from_numpy(array, copy=True, memory=memory)
  return tensor.with_stamp(stamp)
# docs: end


def _filled(value: float, shape) -> np.ndarray:
  return np.full(shape, value, dtype=np.float32)


def detections_and_points() -> None:
  boxes, points = _filled(1, (100, 6)), _filled(2, (1024, 3))
  boxes_captured_ns, points_captured_ns = _at_ms(100), _at_ms(112)

  # docs: first
  boxes_input = pyneat.InputOptions()  # an Input of a match declares its shape
  boxes_input.shape = [100, 6]
  boxes_input.dtype = pyneat.TensorDType.Float32
  points_input = pyneat.InputOptions()
  points_input.shape = [1024, 3]
  points_input.dtype = pyneat.TensorDType.Float32

  options = pyneat.OutputOptions()
  options.match_within_ms = 20
  scene = pyneat.nodes.output("scene", options)

  app = pyneat.Graph()
  app.connect(pyneat.nodes.input("objects", boxes_input), scene)
  app.connect(pyneat.nodes.input("cloud", points_input), scene)
  run = app.build()

  run.push("cloud", [stamped(points, points_captured_ns)])
  run.push("objects", [stamped(boxes, boxes_captured_ns)])

  result = run.pull_result("scene", 1000)
  if result:
    objects = result["objects"]
    cloud = result["cloud"]
    apart_ns = cloud.stamp.source_time.ns - objects.stamp.source_time.ns  # at most 20 ms
    print(f"the points are {apart_ns / 1e6} ms younger")
  else:
    print(result.error.message)  # which branch the pull waited for
  # docs: end
  assert result, result.error.message
  assert (objects.to_numpy(copy=True) == boxes).all()
  assert (cloud.to_numpy(copy=True) == points).all()
  assert cloud.stamp.source_time == pyneat.TimePoint(points_captured_ns, pyneat.ClockId.Monotonic)
  with pytest.raises(KeyError, match='its branches are "objects", "cloud"'):
    result["clouds"]
  timeout = run.pull_result("scene", 20)
  assert timeout.status == pyneat.PullStatus.Timeout
  with pytest.raises(pyneat.NeatError):
    timeout["cloud"]
  with pytest.raises(pyneat.NeatError, match="and this item has none"):
    run.push("cloud", [pyneat.Tensor.from_numpy(points, copy=True, memory=pyneat.TensorMemory.CPU)])
  run.close()


def a_position_used_again() -> None:
  inputs = {}
  for name, shape in (("objects", [100, 6]), ("cloud", [1024, 3]), ("position", [7])):
    inputs[name] = pyneat.InputOptions()
    inputs[name].shape = shape
    inputs[name].dtype = pyneat.TensorDType.Float32

  # docs: reuse
  options = pyneat.OutputOptions()
  options.match_within_ms = 20
  options.reuse_last = {"position": 500}  # None instead of 500: any age
  scene = pyneat.nodes.output("scene", options)
  # docs: end
  app = pyneat.Graph()
  for name, declared in inputs.items():
    app.connect(pyneat.nodes.input(name, declared), scene)
  run = app.build()
  run.push("position", [stamped(_filled(7, (7,)), _at_ms(0))])
  for ms in (100, 200):
    run.push("objects", [stamped(_filled(1, (100, 6)), _at_ms(ms))])
    run.push("cloud", [stamped(_filled(2, (1024, 3)), _at_ms(ms + 5))])
    result = run.pull_result("scene", 5000)
    assert result, result.error.message
    assert result["position"].to_numpy(copy=True)[0] == 7
  run.close()


def the_newest_stereo_pair() -> None:
  image_input = pyneat.InputOptions()
  image_input.shape = [4, 4, 1]
  image_input.dtype = pyneat.TensorDType.Float32

  # docs: newest
  options = pyneat.OutputOptions.latest()
  options.match_within_ms = 5
  stereo = pyneat.nodes.output("stereo", options)

  app = pyneat.Graph()
  app.connect(pyneat.nodes.input("left", image_input), stereo)
  app.connect(pyneat.nodes.input("right", image_input), stereo)
  run = app.build()
  # docs: end
  for k in (1, 2, 3):
    run.push("left", [stamped(_filled(1, (4, 4, 1)), _at_ms(33 * k), k)])
    run.push("right", [stamped(_filled(2, (4, 4, 1)), _at_ms(33 * k + 1), k)])
  frame = 0
  while frame != 3:
    pair = run.pull_result("stereo", 5000)
    assert pair, pair.error.message
    assert pair["left"].stamp.frame_id == pair["right"].stamp.frame_id > frame
    frame = pair["left"].stamp.frame_id
  run.close()


def a_camera_and_its_model(package: str) -> None:
  points_input = pyneat.InputOptions()
  points_input.shape = [1024, 3]
  points_input.dtype = pyneat.TensorDType.Float32
  model_options = pyneat.ModelOptions()
  model_options.preprocess.kind = pyneat.InputKind.Image
  model_options.preprocess.color_convert.input_format = pyneat.PreprocessColorFormat.NV12
  model_options.decode_type = pyneat.BoxDecodeType.YoloV8
  model_options.score_threshold = 0.5
  model_options.top_k = 100
  detector = pyneat.Model(package, model_options)

  # docs: camera
  camera_options = pyneat.CameraInputOptions()
  camera_options.camera_name = "cam0"
  camera = pyneat.nodes.camera_input(camera_options)

  frames = pyneat.nodes.output("frames")  # names the branch
  objects = pyneat.nodes.output("objects")
  options = pyneat.OutputOptions()
  options.match_within_ms = 50
  scene = pyneat.nodes.output("scene", options)

  app = pyneat.Graph()
  app.connect(camera, frames).connect(frames, scene)
  app.connect(camera, detector).connect(detector, objects).connect(objects, scene)
  app.connect(pyneat.nodes.input("cloud", points_input), scene)
  # docs: end
  # A board without that camera answers the build with the camera's own error.
  try:
    run = app.build()
  except pyneat.NeatError as error:
    assert "io.camera_not_found" in str(error)
    return
  result = None
  for _ in range(200):
    run.push("cloud", [stamped(_filled(2, (1024, 3)), time.monotonic_ns())])
    result = run.pull_result("scene", 50)
    if result:
      break
  assert result, result.error.message
  assert result["frames"].stamp.source_time == result["objects"].stamp.source_time
  run.close()


def pushed_frames_and_their_model(package: str) -> None:
  model_options = pyneat.ModelOptions()
  model_options.preprocess.kind = pyneat.InputKind.Image
  model_options.preprocess.color_convert.input_format = pyneat.PreprocessColorFormat.BGR
  model_options.decode_type = pyneat.BoxDecodeType.YoloV8
  model_options.score_threshold = 0.5
  model_options.top_k = 100
  detector = pyneat.Model(package, model_options)
  frame = np.full((480, 640, 3), 7, dtype=np.uint8)
  captured_ns = _at_ms(100)

  # docs: pushed
  image_input = pyneat.InputOptions()  # every frame has this size
  image_input.payload_type = pyneat.PayloadType.Image
  image_input.format = pyneat.FormatTag.BGR
  image_input.width = 640
  image_input.height = 480
  image_input.depth = 3

  image = pyneat.nodes.input("image", image_input)
  objects = pyneat.nodes.output("objects")
  options = pyneat.OutputOptions()
  options.match_within_ms = 0
  scene = pyneat.nodes.output("scene", options)

  app = pyneat.Graph()
  app.connect(image, scene)
  app.connect(image, detector).connect(detector, objects).connect(objects, scene)
  run = app.build()

  tensor = pyneat.Tensor.from_numpy(
      frame, copy=True, image_format=pyneat.PixelFormat.BGR, memory=pyneat.TensorMemory.DSP)
  stamp = pyneat.Stamp(source_time=pyneat.TimePoint(captured_ns, pyneat.ClockId.Monotonic))
  run.push("image", [tensor.with_stamp(stamp)])
  result = run.pull_result("scene", 1000)
  # docs: end
  assert result, result.error.message
  assert (result["image"].to_numpy(copy=True) == frame).all()
  assert result["objects"].stamp.source_time.ns == captured_ns
  # Every frame meets its own result, also when many wait for the model.
  for k in range(20):
    stamp = pyneat.Stamp(
        frame_id=k, source_time=pyneat.TimePoint(_at_ms(200 + k), pyneat.ClockId.Monotonic))
    run.push("image", [tensor.with_stamp(stamp)])
    if k >= 3:
      result = run.pull_result("scene", 10000)
      assert result, result.error.message
      assert result["image"].stamp.frame_id == result["objects"].stamp.frame_id == k - 3
  run.close()


def the_inputs_of_a_model(package: str) -> None:
  # docs: model inputs
  tensors = pyneat.ModelOptions()
  tensors.preprocess.kind = pyneat.InputKind.Tensor  # ready tensors, no image
  matcher = pyneat.Model(package, tensors)

  route = pyneat.ModelRouteOptions()
  route.match_within_ms = 10
  match = matcher.graph(route)  # connect this one object to every branch

  app = pyneat.Graph()
  for name in match.inputs():  # encoding0, descriptors0, encoding1, descriptors1
    app.connect(pyneat.nodes.input(name), match)  # no shape: the model knows it
  app.connect(match, pyneat.nodes.output("scores"))
  run = app.build()
  # docs: end
  specs = matcher.input_specs()
  for frame in range(3):
    for k, name in enumerate(match.inputs()):
      item = stamped(_filled(0.5, tuple(specs[k].shape)), _at_ms(100 * frame + k), 10 * k + frame,
                     memory=pyneat.TensorMemory.DSP)
      run.push(name, [item])
    scores = run.pull_result("scores", 10000)
    assert scores, scores.error.message
    stamp = scores.value()[0].stamp
    assert (stamp.frame_id, stamp.source_time.ns) == (frame, _at_ms(100 * frame))
  run.close()


def test_the_programs_of_the_docs_page():
  # The backend is the process's, so they run in a child of their own.
  child = subprocess.run([sys.executable, __file__], capture_output=True, text=True, timeout=300)
  if child.returncode == 3:
    pytest.skip("built without the Dataflow backend")
  assert child.returncode == 0, child.stdout + child.stderr


if __name__ == "__main__":
  try:
    pyneat.set_backend(pyneat.RunBackend.Dataflow)
  except pyneat.NeatError as error:
    raise SystemExit(3 if "built without the Dataflow backend" in str(error) else 1)
  detections_and_points()
  a_position_used_again()
  the_newest_stereo_pair()
  if "SIMA_YOLO_TAR" in os.environ:
    a_camera_and_its_model(os.environ["SIMA_YOLO_TAR"])
    pushed_frames_and_their_model(os.environ["SIMA_YOLO_TAR"])
  if "SIMA_TEST_INPUTS_MODEL_PACKAGE" in os.environ:
    the_inputs_of_a_model(os.environ["SIMA_TEST_INPUTS_MODEL_PACKAGE"])
