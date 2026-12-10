"""An image-input YOLOv8 Model gives the same detections for an NV12 or I420 frame as for RGB.

Needs SIMA_YOLO_TAR and tests/images/people.jpg.
"""
from pathlib import Path

import cv2
import numpy as np
import pytest

import model_fixture_helpers as model_fixtures
import pyneat
from test_real_model_fixtures import _decode_rgb_image, _resolve_fixture_image, _rgb_tensor

# 4:2:0 frames need an even height; people.jpg is 640x427.
FRAME_WIDTH = 640
FRAME_HEIGHT = 426

# The YUV frames carry half the chroma resolution, and Neat converts them back with its own
# coefficients, not OpenCV's, so the result is close to the RGB run but not equal. On the board
# every coordinate was within 1 px of the RGB run and every score within 0.022. The score
# tolerance is what catches swapped chroma: with U and V exchanged the boxes still moved only
# 2 px, but one score dropped by 0.105.
BOX_TOLERANCE_PX = 3.0
SCORE_TOLERANCE = 0.05


def _yolov8_image_model():
  opt = pyneat.ModelOptions()
  opt.preprocess.kind = pyneat.InputKind.Image
  opt.preprocess.preset = pyneat.NormalizePreset.COCO_YOLO
  opt.preprocess.input_max_width = FRAME_WIDTH
  opt.preprocess.input_max_height = FRAME_HEIGHT
  opt.decode_type = pyneat.BoxDecodeType.YoloV8
  opt.score_threshold = 0.5
  opt.nms_iou_threshold = 0.45
  opt.top_k = 100
  model_tar = model_fixtures.strict_model_tar_path("SIMA_YOLO_TAR")
  return pyneat.Model(str(model_tar), opt)


def _plane(role, rows, cols, offset):
  plane = pyneat.Plane()
  plane.role = role
  plane.shape = [rows, cols]
  plane.strides_bytes = [cols, 1]
  plane.byte_offset = offset
  return plane


def _yuv_tensor(rgb, pixel_format):
  """A contiguous NV12 or I420 frame of `rgb`, converted by OpenCV on the host."""
  height, width = rgb.shape[:2]
  luma = width * height
  i420 = cv2.cvtColor(rgb, cv2.COLOR_RGB2YUV_I420).reshape(-1)
  y, u, v = i420[:luma], i420[luma:luma + luma // 4], i420[luma + luma // 4:]
  if pixel_format == pyneat.PixelFormat.NV12:
    data = np.concatenate([y, np.stack([u, v], axis=1).reshape(-1)])
    planes = [
        _plane(pyneat.PlaneRole.Y, height, width, 0),
        _plane(pyneat.PlaneRole.UV, height // 2, width, luma),
    ]
  else:
    data = i420
    planes = [
        _plane(pyneat.PlaneRole.Y, height, width, 0),
        _plane(pyneat.PlaneRole.U, height // 2, width // 2, luma),
        _plane(pyneat.PlaneRole.V, height // 2, width // 2, luma + luma // 4),
    ]
  # The planes are described after import, so the import stays on the CPU and the planar
  # tensor is then copied to DSP memory, which the Model's image route requires.
  tensor = pyneat.Tensor.from_numpy(
      data.reshape(-1, width), copy=True, image_format=pixel_format,
      memory=pyneat.TensorMemory.CPU)
  tensor.shape = [height, width]
  tensor.strides_bytes = []
  tensor.layout = pyneat.TensorLayout.HW
  tensor.planes = planes
  return tensor.dsp()


def _rows(tensor):
  """Decoded rows (x1, y1, x2, y2, score, class_id) of one run on a new Model."""
  outputs = _yolov8_image_model().run([tensor], timeout_ms=30000)
  return pyneat.decode_bbox(outputs)[0].to_numpy(copy=True).reshape(-1, 6)


@pytest.mark.parametrize("pixel_format", [pyneat.PixelFormat.NV12, pyneat.PixelFormat.I420],
                         ids=["nv12", "i420"])
def test_model_yuv_frame_matches_rgb_detections(pixel_format):
  # A missing fixture must fail, not skip, or the check silently stops running.
  image_path = _resolve_fixture_image(Path("tests/images/people.jpg"))
  assert image_path is not None, "tests/images/people.jpg is not installed"
  image = _decode_rgb_image(image_path)
  rgb = cv2.resize(image, (FRAME_WIDTH, FRAME_HEIGHT), interpolation=cv2.INTER_AREA)

  expected = _rows(_rgb_tensor(rgb))
  got = _rows(_yuv_tensor(rgb, pixel_format))

  assert len(expected) > 0
  assert len(got) == len(expected), f"RGB: {expected}\n{pixel_format}: {got}"
  # Pair by geometry, since small score differences can reorder close scores.
  pairing = [int(np.argmin(np.abs(got[:, :4] - box).max(axis=1))) for box in expected[:, :4]]
  assert sorted(pairing) == list(range(len(expected))), f"RGB: {expected}\n{pixel_format}: {got}"
  got = got[pairing]
  np.testing.assert_array_equal(got[:, 5], expected[:, 5])
  np.testing.assert_allclose(got[:, :4], expected[:, :4], rtol=0, atol=BOX_TOLERANCE_PX)
  np.testing.assert_allclose(got[:, 4], expected[:, 4], rtol=0, atol=SCORE_TOLERANCE)
