"""ModelRunner returns frames pushed before any pull in push order, each with its own answer.

A streaming application pushes the next frames before it pulls the first result. Three different
pictures are pushed before any pull, and each pull must give exactly the tensors ModelRunner.run
gives for the picture pushed at that place. Three frames fit in the default queue depth of four
(RunOptions.queue_depth, OutputOptions.max_buffers), and no push has to wait for a pull. After the
three results the runner gives nothing more.

Needs SIMA_RESNET50_TAR, pcie_host/tutorials/assets/labrador.jpg, tests/images/people.jpg and
test.jpg.
"""
from pathlib import Path

import cv2
import numpy as np

import model_fixture_helpers as model_fixtures
from test_real_model_fixtures import (
    _decode_rgb_image,
    _image_input_model,
    _resolve_fixture_image,
    _rgb_tensor,
    _sample_tensors,
    _single_sample,
)

TIMEOUT_MS = 30000
IMAGES = ("pcie_host/tutorials/assets/labrador.jpg", "tests/images/people.jpg", "test.jpg")
# Same image and class as tutorial 026 and test_real_model_fixtures.py.
LABRADOR_CLASS = 208


def _image(rel_path):
  # A missing fixture must fail, not skip, or the check silently stops running.
  path = _resolve_fixture_image(Path(rel_path))
  assert path is not None, f"{rel_path} is not installed"
  return _decode_rgb_image(path)


def _arrays(tensors):
  return [tensor.to_numpy(copy=True) for tensor in tensors]


def _same(got, want):
  return (len(got) == len(want) and
          all(a.dtype == b.dtype and np.array_equal(a, b) for a, b in zip(got, want)))


def test_resnet50_runner_returns_frames_in_flight_in_push_order():
  labrador = _image(IMAGES[0])
  height, width = labrador.shape[:2]
  # Every frame has the seed frame's size: only the content changes between frames.
  frames = [labrador] + [
      cv2.resize(_image(rel_path), (width, height), interpolation=cv2.INTER_LINEAR)
      for rel_path in IMAGES[1:]
  ]
  model = _image_input_model(model_fixtures.strict_model_tar_path("SIMA_RESNET50_TAR"))
  runner = model.build([_rgb_tensor(labrador)])
  try:
    expected = [_arrays(runner.run([_rgb_tensor(frame)], timeout_ms=TIMEOUT_MS))
                for frame in frames]
    shapes = [[a.shape for a in arrays] for arrays in expected]
    assert shapes == [[(1, 1000)]] * len(frames), shapes
    assert int(expected[0][0].argmax()) == LABRADOR_CLASS
    # Two frames with equal answers could not show a swap.
    for first in range(len(frames)):
      for second in range(first + 1, len(frames)):
        assert not _same(expected[first], expected[second]), (
            f"{IMAGES[first]} and {IMAGES[second]} give the same answer")

    for frame in frames:
      assert runner.push([_rgb_tensor(frame)]), "push was refused"
    for index, rel_path in enumerate(IMAGES):
      sample = runner.pull(TIMEOUT_MS)
      assert sample is not None, f"pull {index + 1} timed out"
      got = _arrays(_sample_tensors(_single_sample(sample)))
      del sample
      matches = [IMAGES[i] for i, want in enumerate(expected) if _same(got, want)]
      assert matches == [rel_path], f"pull {index + 1} matches {matches}, expected {rel_path}"

    runner.close_input()
    assert runner.pull(timeout_ms=1000) is None, "an output came after the three pushed frames"
  finally:
    runner.close()
