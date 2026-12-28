"""A ResNet-50 Model and a YOLOv8 Model stay alive together and each keeps its own answer.

YOLOv8 first runs alone on people.jpg. Then a ResNet-50 Model is created and the two run in
turn for two rounds, each Model keeping its cached runner. ResNet-50 must give class 208 for
labrador.jpg every time, and every YOLOv8 run must decode to exactly the rows of the run alone.

Needs SIMA_RESNET50_TAR, SIMA_YOLO_TAR, pcie_host/tutorials/assets/labrador.jpg and
tests/images/people.jpg.
"""
from pathlib import Path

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
)

TIMEOUT_MS = 30000
ROUNDS = 2
# Same image and class as tutorial 026 and test_real_model_fixtures.py.
LABRADOR_CLASS = 208


def _image(rel_path):
  # A missing fixture must fail, not skip, or the check silently stops running.
  path = _resolve_fixture_image(Path(rel_path))
  assert path is not None, f"{rel_path} is not installed"
  return _decode_rgb_image(path)


def _yolo_rows(model, image):
  outputs = model.run([_rgb_tensor(image)], timeout_ms=TIMEOUT_MS)
  return [rows.to_numpy(copy=True) for rows in pyneat.decode_bbox(list(outputs))]


def _resnet_top1(model, image):
  arrays = [t.to_numpy(copy=True) for t in model.run([_rgb_tensor(image)], timeout_ms=TIMEOUT_MS)]
  assert len(arrays) == 1 and arrays[0].shape == (1, 1000), [a.shape for a in arrays]
  return int(arrays[0].argmax())


def test_resnet50_and_yolov8_models_alive_together_keep_their_answers():
  labrador = _image("pcie_host/tutorials/assets/labrador.jpg")
  people = _image("tests/images/people.jpg")
  yolo = _yolov8_image_model(model_fixtures.strict_model_tar_path("SIMA_YOLO_TAR"))

  alone = _yolo_rows(yolo, people)
  assert len(alone) == 1 and alone[0].shape[1] == 6, [a.shape for a in alone]
  # Equal empty results would prove nothing.
  assert len(alone[0]) > 0, "YOLOv8 found no detections on people.jpg"
  _release_accelerator_outputs()

  resnet = _image_input_model(model_fixtures.strict_model_tar_path("SIMA_RESNET50_TAR"))
  for round_index in range(ROUNDS):
    assert _resnet_top1(resnet, labrador) == LABRADOR_CLASS, f"round {round_index}"
    _release_accelerator_outputs()
    rows = _yolo_rows(yolo, people)
    _release_accelerator_outputs()
    context = f"YOLOv8 round {round_index} against the run alone"
    assert len(rows) == len(alone), context
    assert rows[0].dtype == alone[0].dtype and rows[0].shape == alone[0].shape, context
    assert np.array_equal(rows[0], alone[0]), f"{context}:\n{rows[0]}\nexpected\n{alone[0]}"
