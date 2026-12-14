"""ResNet-50 image route: the same picture as an RGB frame and as a BGR frame gives one answer.

Each frame declares its channel order through its pixel format. With color_convert.input_format
left at Auto, the route builds its preprocessing for the format of the frame it is built with.
test_yolo_model_run_respects_input_format checks this on YOLOv8 detections. This file checks the
raw logits of a classifier.

Needs SIMA_RESNET50_TAR and pcie_host/tutorials/assets/labrador.jpg.
"""
from pathlib import Path

import cv2
import numpy as np

import model_fixture_helpers as model_fixtures
import pyneat
from test_real_model_fixtures import (
    _decode_rgb_image,
    _image_input_model,
    _release_accelerator_outputs,
    _resolve_fixture_image,
)

TIMEOUT_MS = 30000
# Same image and class as tutorial 026 and test_real_model_fixtures.py.
LABRADOR_CLASS = 208
LABRADOR = Path("pcie_host/tutorials/assets/labrador.jpg")


def _logits(image, pixel_format):
  # One Model per format: Model.run keeps the runner its first frame built.
  model = _image_input_model(model_fixtures.strict_model_tar_path("SIMA_RESNET50_TAR"))
  frame = pyneat.Tensor.from_numpy(image, copy=True, image_format=pixel_format)
  outputs = model.run([frame], timeout_ms=TIMEOUT_MS)
  assert len(outputs) == 1, [list(tensor.shape) for tensor in outputs]
  logits = outputs[0].to_numpy(copy=True)
  del outputs, model
  _release_accelerator_outputs()
  return logits


def test_resnet50_rgb_and_bgr_frames_give_the_same_logits():
  # A missing fixture must fail, not skip, or the check silently stops running.
  path = _resolve_fixture_image(LABRADOR)
  assert path is not None, f"{LABRADOR} is not installed"
  rgb = _decode_rgb_image(path)

  from_rgb = _logits(rgb, pyneat.PixelFormat.RGB)
  from_bgr = _logits(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), pyneat.PixelFormat.BGR)

  for name, logits in (("RGB", from_rgb), ("BGR", from_bgr)):
    assert logits.shape == (1, 1000), f"{name} logits shape {logits.shape}"
    assert int(logits.argmax()) == LABRADOR_CLASS, f"{name} top-1 {int(logits.argmax())}"
  # Swapping channels loses nothing. Any difference between the two is a finding, not noise.
  assert from_rgb.dtype == from_bgr.dtype
  assert np.array_equal(from_rgb, from_bgr), (
      f"max abs difference {float(np.max(np.abs(from_rgb - from_bgr)))}")
