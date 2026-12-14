"""ResNet-50 output tensors keep their values after later runs and after the runner closes.

A caller may keep the tensors of one run while the runner processes more frames. The runner
reuses its output buffers (the MLA output pool holds 4 by default, GraphOptions.h), so the later
frames outnumber the pool, and each one gives a different answer from the kept run.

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
)

TIMEOUT_MS = 30000
LATER_RUNS = 8
# Same image and class as tutorial 026 and test_real_model_fixtures.py.
LABRADOR_CLASS = 208


def _image(rel_path):
  # A missing fixture must fail, not skip, or the check silently stops running.
  path = _resolve_fixture_image(Path(rel_path))
  assert path is not None, f"{rel_path} is not installed"
  return _decode_rgb_image(path)


def _arrays(tensors):
  return [tensor.to_numpy(copy=True) for tensor in tensors]


def _assert_unchanged(kept, copies, when):
  for index, (tensor, copy) in enumerate(zip(kept, copies)):
    now = tensor.to_numpy(copy=True)
    assert now.dtype == copy.dtype and now.shape == copy.shape, f"output {index} {when}"
    assert np.array_equal(now, copy), f"output {index} changed {when}"


def test_resnet50_outputs_outlive_later_runs_and_the_runner():
  labrador = _image("pcie_host/tutorials/assets/labrador.jpg")
  height, width = labrador.shape[:2]
  # Later frames keep the seed frame's size, so only the content changes between runs.
  others = [
      cv2.resize(_image(rel_path), (width, height), interpolation=cv2.INTER_LINEAR)
      for rel_path in ("tests/images/people.jpg", "test.jpg")
  ]
  model = _image_input_model(model_fixtures.strict_model_tar_path("SIMA_RESNET50_TAR"))
  runner = model.build([_rgb_tensor(labrador)])
  try:
    kept = runner.run([_rgb_tensor(labrador)], timeout_ms=TIMEOUT_MS)
    copies = _arrays(kept)
    assert len(copies) == 1 and copies[0].shape == (1, 1000), [c.shape for c in copies]
    assert int(copies[0].argmax()) == LABRADOR_CLASS

    for run_index in range(LATER_RUNS):
      later = _arrays(runner.run([_rgb_tensor(others[run_index % len(others)])],
                                 timeout_ms=TIMEOUT_MS))
      # A later run that repeated the kept values could not show an overwrite.
      assert not np.array_equal(later[0], copies[0]), f"later run {run_index} equals the kept run"
    _assert_unchanged(kept, copies, f"after {LATER_RUNS} later runs")
  finally:
    runner.close()

  _assert_unchanged(kept, copies, "after runner.close()")
