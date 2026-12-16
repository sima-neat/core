"""One image-input YOLOv8 Model runs BGR and RGB frames in any order.

Model.run keeps a runner built for one image format. A frame in another format must get a new
runner, not fail with misconfig.input_shape.

Needs SIMA_YOLO_TAR and tests/images/people.jpg.
"""
from pathlib import Path

import cv2
import numpy as np
import pytest

import model_fixture_helpers as model_fixtures
import pyneat
from test_decode_bbox import _yolov8_image_model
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
