"""Edge values of score_threshold and top_k on the YOLOv8 Model route, and option ownership.

A threshold above every score must give an empty result of the usual shape, and top_k 1 must keep
exactly the best row of a wider decode. A Model must also keep the options it was built with when
the caller changes its own ModelOptions object afterwards.

top_k 0 is not tested: SimaBoxDecode.h documents 0 as "inherit the resolved Model value", and
Model.h says bounding-box routes need a positive resolved value, so it is not an output edge.

Needs SIMA_YOLO_TAR and tests/images/people.jpg.
"""
from pathlib import Path

import numpy as np
import pytest

import model_fixture_helpers as model_fixtures
import pyneat
from test_real_model_fixtures import (
    _decode_rgb_image,
    _release_accelerator_outputs,
    _resolve_fixture_image,
    _rgb_tensor,
)

TIMEOUT_MS = 30000
# The wide reference decode of test_decode_bbox.py (#1775).
LOW_THRESHOLD = 0.05
WIDE_TOP_K = 300
BBOX_RECORD_BYTES = 24


def _yolov8_options(score_threshold, top_k):
  opt = pyneat.ModelOptions()
  opt.preprocess.kind = pyneat.InputKind.Image
  opt.preprocess.preset = pyneat.NormalizePreset.COCO_YOLO
  opt.decode_type = pyneat.BoxDecodeType.YoloV8
  opt.score_threshold = score_threshold
  opt.nms_iou_threshold = 0.45
  opt.top_k = top_k
  return opt


def _model(opt):
  return pyneat.Model(str(model_fixtures.strict_model_tar_path("SIMA_YOLO_TAR")), opt)


def _by_score(rows):
  """Rows highest score first; equal scores ordered by box and class."""
  keys = (rows[:, 5], rows[:, 3], rows[:, 2], rows[:, 1], rows[:, 0], -rows[:, 4])
  return rows[np.lexsort(keys)]


def _run(model, image):
  """(raw output shapes and dtypes, decoded rows sorted by score) of one Model.run."""
  outputs = model.run([_rgb_tensor(image)], timeout_ms=TIMEOUT_MS)
  layout = [(list(tensor.shape), tensor.dtype) for tensor in outputs]
  # decode_bbox without strict: open PR #1740 changes what strict does together with top_k.
  decoded = pyneat.decode_bbox(outputs)
  assert len(decoded) == 1, f"expected one BBOX output, got {layout}"
  rows = decoded[0].to_numpy(copy=True)
  assert rows.dtype == np.float32 and rows.ndim == 2 and rows.shape[1] == 6, rows.shape
  del outputs, decoded
  return layout, _by_score(rows)


def _run_new_model(opt, image):
  result = _run(_model(opt), image)
  _release_accelerator_outputs()
  return result


@pytest.fixture(scope="module")
def image():
  # A missing fixture must fail, not skip, or the check silently stops running.
  path = _resolve_fixture_image(Path("tests/images/people.jpg"))
  assert path is not None, "tests/images/people.jpg is not installed"
  return _decode_rgb_image(path)


@pytest.fixture(scope="module")
def wide(image):
  """(layout, rows) for score_threshold 0.05 and top_k 300."""
  return _run_new_model(_yolov8_options(LOW_THRESHOLD, WIDE_TOP_K), image)


def test_threshold_above_every_score_gives_an_empty_result_of_the_usual_shape(image, wide):
  wide_layout, wide_rows = wide
  assert len(wide_rows) > 0, "the wide decode found nothing on people.jpg"
  best = float(wide_rows[0, 4])
  # Halfway between the best score and 1, so it stays inside the score range.
  assert best < 1.0, f"best score {best} leaves no threshold above it"
  threshold = (best + 1.0) / 2

  layout, rows = _run_new_model(_yolov8_options(threshold, WIDE_TOP_K), image)

  assert rows.shape == (0, 6), f"threshold {threshold} above best {best} kept:\n{rows}"
  # Same top_k, so the raw output keeps the shape and dtype of the wide run.
  assert layout == wide_layout


def test_top_k_one_keeps_exactly_the_best_row_of_a_wider_decode(image, wide):
  _wide_layout, wide_rows = wide
  assert len(wide_rows) > 1 and wide_rows[0, 4] != wide_rows[1, 4], (
      f"need one best score without a tie, got {wide_rows[:, 4]}")

  _layout, rows = _run_new_model(_yolov8_options(LOW_THRESHOLD, 1), image)

  np.testing.assert_array_equal(rows, wide_rows[:1])


def test_model_keeps_the_options_it_was_built_with(image):
  opt = _yolov8_options(0.5, 100)
  built = _model(opt)
  # The binding hands the caller's struct to Model by const reference and Model::Impl copies it
  # (python/src/module.cpp Model init, src/model/Model.cpp Model::Impl). Model.run builds its
  # pipeline only on the first call and reads score_threshold and top_k there, so these edits
  # come before that call: a Model that read the caller's struct would build with them.
  opt.score_threshold = LOW_THRESHOLD
  opt.top_k = WIDE_TOP_K

  first_layout, first = _run(built, image)
  rebuilt = _model(opt)
  wider_layout, wider = _run(rebuilt, image)
  again_layout, again = _run(built, image)

  # A fixed-capacity BBOX tensor of 4 count bytes and top_k records shows top_k as built.
  assert first_layout == [([4 + 100 * BBOX_RECORD_BYTES], pyneat.TensorDType.UInt8)]
  assert wider_layout == [([4 + WIDE_TOP_K * BBOX_RECORD_BYTES], pyneat.TensorDType.UInt8)]
  # The edited options change the result, so an unchanged result is not an accident.
  assert len(first) > 0 and np.any(wider[:, 4] < np.float32(0.5)), (
      f"need rows on both sides of score 0.5:\nat 0.5: {first}\nat 0.05: {wider}")
  assert np.all(first[:, 4] >= np.float32(0.5)), f"rows below the built threshold:\n{first}"
  np.testing.assert_array_equal(first, wider[wider[:, 4] >= np.float32(0.5)])
  # A second Model from the same package must not change what the first one returns.
  assert again_layout == first_layout
  np.testing.assert_array_equal(again, first)
