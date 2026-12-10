"""One image-input YOLOv8 Model maps its boxes to the size of each frame it runs.

Needs SIMA_YOLO_TAR and tests/images/people.jpg.
"""
from pathlib import Path

import cv2
import numpy as np

import model_fixture_helpers as model_fixtures
import pyneat
from test_real_model_fixtures import _decode_rgb_image, _resolve_fixture_image, _rgb_tensor

# A 2x frame is letterboxed at scale 0.5, so one pixel of the 640x640 model input is two
# frame pixels. On the board every coordinate of the 2x run was within 2 px of twice the
# 1x run; 4 px allows one more input pixel of rounding on a newer build.
SCALED_BOX_TOLERANCE_PX = 4.0


def _yolov8_image_model(max_width, max_height):
  opt = pyneat.ModelOptions()
  opt.preprocess.kind = pyneat.InputKind.Image
  opt.preprocess.preset = pyneat.NormalizePreset.COCO_YOLO
  opt.preprocess.input_max_width = max_width
  opt.preprocess.input_max_height = max_height
  opt.decode_type = pyneat.BoxDecodeType.YoloV8
  opt.score_threshold = 0.5
  opt.nms_iou_threshold = 0.45
  opt.top_k = 100
  model_tar = model_fixtures.strict_model_tar_path("SIMA_YOLO_TAR")
  return pyneat.Model(str(model_tar), opt)


def _rows(model, image):
  """Decoded rows (x1, y1, x2, y2, score, class_id) of one run."""
  outputs = model.run([_rgb_tensor(image)], timeout_ms=30000)
  return pyneat.decode_bbox(outputs)[0].to_numpy(copy=True).reshape(-1, 6)


def test_model_boxes_follow_the_frame_size_of_each_run():
  # A missing fixture must fail, not skip, or the check silently stops running.
  image_path = _resolve_fixture_image(Path("tests/images/people.jpg"))
  assert image_path is not None, "tests/images/people.jpg is not installed"
  small = _decode_rgb_image(image_path)
  height, width = small.shape[:2]
  large = cv2.resize(small, (2 * width, 2 * height), interpolation=cv2.INTER_LINEAR)
  model = _yolov8_image_model(2 * width, 2 * height)

  first = _rows(model, small)
  scaled = _rows(model, large)
  again = _rows(model, small)

  assert len(first) > 0
  assert len(scaled) == len(first), f"1x: {first}\n2x: {scaled}"
  # Pair by geometry: two people tie on score at 1x and swap places at 2x.
  expected = 2 * first[:, :4]
  pairing = [int(np.argmin(np.abs(scaled[:, :4] - box).max(axis=1))) for box in expected]
  assert sorted(pairing) == list(range(len(first))), f"1x: {first}\n2x: {scaled}"
  scaled = scaled[pairing]
  np.testing.assert_array_equal(scaled[:, 5], first[:, 5])
  np.testing.assert_allclose(scaled[:, :4], expected, rtol=0, atol=SCALED_BOX_TOLERANCE_PX)

  # The 2x frame must not leave its size behind for the next frame.
  np.testing.assert_array_equal(again, first)
