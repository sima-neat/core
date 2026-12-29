"""An image-input YOLOv8 Model gives the same detections for an NV12 or I420 frame as for RGB.

Model.run takes NV12 and I420 tensors whose planes are described by hand. For each format, a second
route is built with a synthetic stacked seed and then receives the real frame, both imported with
Tensor.from_numpy(stacked, image_format=...). Needs SIMA_YOLO_TAR and tests/images/people.jpg.
"""
import cv2
import numpy as np
import pytest

import model_fixture_helpers as model_fixtures
import pyneat
from test_decode_bbox import _yolov8_image_options
from test_real_model_fixtures import _decode_rgb_image, _required_fixture_image, _rgb_tensor

# 4:2:0 frames need an even height; people.jpg is 640x427.
FRAME_WIDTH = 640
FRAME_HEIGHT = 426

# The DevKit stayed within 1 px and 0.022 of the RGB run. With U and V swapped the boxes moved
# only 2 px but one score dropped by 0.105, so the score tolerance is what catches it.
BOX_TOLERANCE_PX = 3.0
SCORE_TOLERANCE = 0.05


def _yolov8_image_model():
  opt = _yolov8_image_options(score_threshold=0.5)
  opt.preprocess.input_max_width = FRAME_WIDTH
  opt.preprocess.input_max_height = FRAME_HEIGHT
  model_tar = model_fixtures.strict_model_tar_path("SIMA_YOLO_TAR")
  return pyneat.Model(str(model_tar), opt)


def _plane(role, rows, cols, offset):
  plane = pyneat.Plane()
  plane.role = role
  plane.shape = [rows, cols]
  plane.strides_bytes = [cols, 1]
  plane.byte_offset = offset
  return plane


def _stacked_nv12(rgb):
  """The NV12 frame of `rgb` as OpenCV and cameras hand it over: H rows of Y, H/2 rows of UV."""
  height, width = rgb.shape[:2]
  luma = width * height
  i420 = cv2.cvtColor(rgb, cv2.COLOR_RGB2YUV_I420).reshape(-1)
  y, u, v = i420[:luma], i420[luma:luma + luma // 4], i420[luma + luma // 4:]
  return np.concatenate([y, np.stack([u, v], axis=1).reshape(-1)]).reshape(-1, width)


def _yuv_tensor(rgb, pixel_format):
  """A contiguous NV12 or I420 frame of `rgb`, its planes described by hand."""
  height, width = rgb.shape[:2]
  luma = width * height
  if pixel_format == pyneat.PixelFormat.NV12:
    data = _stacked_nv12(rgb).reshape(-1)
    planes = [
        _plane(pyneat.PlaneRole.Y, height, width, 0),
        _plane(pyneat.PlaneRole.UV, height // 2, width, luma),
    ]
  else:
    data = cv2.cvtColor(rgb, cv2.COLOR_RGB2YUV_I420).reshape(-1)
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


def _decoded(outputs):
  return pyneat.decode_bbox(outputs)[0].to_numpy(copy=True).reshape(-1, 6)


def _rows(tensor):
  """Decoded rows (x1, y1, x2, y2, score, class_id) of one run on a new Model."""
  return _decoded(_yolov8_image_model().run([tensor], timeout_ms=30000))


def _seeded_yuv_rows(rgb, pixel_format):
  """Rows of the real frame pushed into a route built with a different, synthetic seed."""
  if pixel_format == pyneat.PixelFormat.NV12:
    stacked = _stacked_nv12(rgb)
  else:
    stacked = cv2.cvtColor(rgb, cv2.COLOR_RGB2YUV_I420)
  seed = (np.arange(stacked.size) % 251).astype(np.uint8).reshape(stacked.shape)
  runner = _yolov8_image_model().build(
      [pyneat.Tensor.from_numpy(seed, image_format=pixel_format)])
  try:
    assert runner.push([pyneat.Tensor.from_numpy(stacked, image_format=pixel_format)])
    sample = runner.pull(timeout_ms=30000)
    assert sample is not None, f"no output for the pushed {pixel_format} frame"
    return _decoded(sample.tensors)
  finally:
    runner.close()


@pytest.mark.parametrize("case", ["nv12-direct", "nv12-seeded", "i420-direct", "i420-seeded"])
def test_model_yuv_frame_matches_rgb_detections(case):
  image = _decode_rgb_image(_required_fixture_image("tests/images/people.jpg"))
  rgb = cv2.resize(image, (FRAME_WIDTH, FRAME_HEIGHT), interpolation=cv2.INTER_AREA)

  expected = _rows(_rgb_tensor(rgb))
  pixel_format = pyneat.PixelFormat.NV12 if case.startswith("nv12") else pyneat.PixelFormat.I420
  if case.endswith("seeded"):
    got = _seeded_yuv_rows(rgb, pixel_format)
  else:
    got = _rows(_yuv_tensor(rgb, pixel_format))

  assert len(expected) > 0
  assert len(got) == len(expected), f"RGB: {expected}\n{case}: {got}"
  # Pair by geometry, since small score differences can reorder close scores.
  pairing = [int(np.argmin(np.abs(got[:, :4] - box).max(axis=1))) for box in expected[:, :4]]
  assert sorted(pairing) == list(range(len(expected))), f"RGB: {expected}\n{case}: {got}"
  got = got[pairing]
  np.testing.assert_array_equal(got[:, 5], expected[:, 5])
  np.testing.assert_allclose(got[:, :4], expected[:, :4], rtol=0, atol=BOX_TOLERANCE_PX)
  np.testing.assert_allclose(got[:, 4], expected[:, 4], rtol=0, atol=SCORE_TOLERANCE)
