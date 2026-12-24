"""One image-input YOLOv8 Model runs BGR and RGB frames in any order.

Model.run keeps a runner built for one image format. A frame in another format must get a new
runner, not fail with misconfig.input_shape.

Needs SIMA_YOLO_TAR and tests/images/people.jpg.
"""
import os
import re
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

import model_fixture_helpers as model_fixtures
import pyneat
from test_decode_bbox import _yolov8_image_model
from test_model_image_route_two_images import TWO_IMAGES
from test_real_model_fixtures import (
    _decode_rgb_image,
    _release_accelerator_outputs,
    _resolve_fixture_image,
    _sample_from_tensor,
    _sample_tensors,
    _single_sample,
)

TIMEOUT_MS = 30000


def _rows(model, frame, as_sample):
  """Decoded rows (x1, y1, x2, y2, score, class_id) of one Model.run call."""
  if as_sample:
    outputs = model.run([_sample_from_tensor(frame)], timeout_ms=TIMEOUT_MS)
    tensors = _sample_tensors(_single_sample(outputs))
  else:
    tensors = model.run([frame], timeout_ms=TIMEOUT_MS)
  return pyneat.decode_bbox(tensors)[0].to_numpy(copy=True)


@pytest.mark.parametrize("as_sample", [False, True], ids=["tensor", "sample"])
def test_model_run_accepts_a_new_image_format_on_any_call(as_sample):
  # A missing fixture must fail, not skip, or the check silently stops running.
  path = _resolve_fixture_image(Path("tests/images/people.jpg"))
  assert path is not None, "tests/images/people.jpg is not installed"
  rgb = _decode_rgb_image(path)
  images = {"RGB": rgb, "BGR": cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)}
  frames = {
      name: pyneat.Tensor.from_numpy(
          image, copy=True, image_format=getattr(pyneat.PixelFormat, name))
      for name, image in images.items()
  }
  model_tar = model_fixtures.strict_model_tar_path("SIMA_YOLO_TAR")

  expected = {}
  for name, frame in frames.items():
    model = _yolov8_image_model(model_tar)
    expected[name] = _rows(model, frame, as_sample)
    assert expected[name].size > 0, f"no detections for {name} on a new Model"
    del model
    _release_accelerator_outputs()

  model = _yolov8_image_model(model_tar)
  for call, name in enumerate(["BGR", "RGB", "RGB", "BGR", "BGR"], start=1):
    np.testing.assert_array_equal(
        _rows(model, frames[name], as_sample), expected[name], err_msg=f"call {call}, {name}")


_WARNING = "Model::run rebuilt its runner because the image format changed"
_FAILED_SWITCH_DONE = "failed RGB switch done"


def _warm_then_fail_then_switch():
  """BGR call, an RGB call with two tensors that cannot build, then a valid RGB call."""
  path = _resolve_fixture_image(Path("tests/images/people.jpg"))
  assert path is not None, "tests/images/people.jpg is not installed"
  rgb = _decode_rgb_image(path)
  bgr = pyneat.Tensor.from_numpy(
      cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), copy=True, image_format=pyneat.PixelFormat.BGR)
  rgb = pyneat.Tensor.from_numpy(rgb, copy=True, image_format=pyneat.PixelFormat.RGB)
  model = _yolov8_image_model(model_fixtures.strict_model_tar_path("SIMA_YOLO_TAR"))
  model.run([bgr], timeout_ms=TIMEOUT_MS)
  # This fails in model.build, after the BGR runner is dropped.
  with pytest.raises((RuntimeError, pyneat.NeatError), match=re.escape(TWO_IMAGES)):
    model.run([rgb, rgb], timeout_ms=TIMEOUT_MS)
  print(_FAILED_SWITCH_DONE, file=sys.stderr, flush=True)
  model.run([rgb], timeout_ms=TIMEOUT_MS)


def test_failed_format_switch_does_not_use_up_the_rebuild_warning():
  # The warning prints once per process, so the calls run in a fresh one.
  # Core refuses to start with the plugin path that an earlier test in this process set.
  env = os.environ.copy()
  env.pop("GST_PLUGIN_SYSTEM_PATH_1_0", None)
  child = subprocess.Popen(
      [sys.executable, str(Path(__file__).resolve()), "--child"],
      cwd=Path(__file__).resolve().parent, env=env, stderr=subprocess.PIPE, text=True)
  # No timeout: the child owns accelerator buffers and must never be killed.
  _, stderr = child.communicate()
  assert child.returncode == 0, stderr
  before, marker, after = stderr.partition(_FAILED_SWITCH_DONE)
  assert marker, stderr
  assert _WARNING not in before, "the failed RGB call printed the rebuild warning"
  assert after.count(_WARNING) == 1, stderr


if __name__ == "__main__":
  if sys.argv[1:] != ["--child"]:
    raise SystemExit("expected --child")
  _warm_then_fail_then_switch()
