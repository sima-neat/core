"""ResNet-50 image route: three threads share one Model and each Model.run gets the right answer.

Three threads start together on a Model that has no runner yet and call Model.run four times
each. All 12 calls must return without error and give the same logits, with class 208 for
labrador.jpg. The pyneat binding releases the GIL only around the native Model::run call, and
converting inputs and outputs holds it. The calls therefore meet in Model::run, where one lock
guards building and using the cached runner. The test cannot show which thread built it.

Needs SIMA_RESNET50_TAR and pcie_host/tutorials/assets/labrador.jpg.
"""
import threading
import time
from pathlib import Path

import numpy as np

import model_fixture_helpers as model_fixtures
from test_real_model_fixtures import (
    _decode_rgb_image,
    _image_input_model,
    _resolve_fixture_image,
    _rgb_tensor,
)

TIMEOUT_MS = 30000
THREADS = 3
RUNS_PER_THREAD = 4
# Covers one runner build plus every run waiting its turn for the lock.
JOIN_TIMEOUT_S = 300
# Same image and class as tutorial 026 and test_real_model_fixtures.py.
LABRADOR_CLASS = 208


def _image(rel_path):
  # A missing fixture must fail, not skip, or the check silently stops running.
  path = _resolve_fixture_image(Path(rel_path))
  assert path is not None, f"{rel_path} is not installed"
  return _decode_rgb_image(path)


def test_threads_sharing_one_model_get_the_right_answer():
  labrador = _image("pcie_host/tutorials/assets/labrador.jpg")
  model = _image_input_model(model_fixtures.strict_model_tar_path("SIMA_RESNET50_TAR"))
  start = threading.Barrier(THREADS)
  results = []
  errors = []

  def worker(index):
    try:
      start.wait()
      for run in range(RUNS_PER_THREAD):
        outputs = model.run([_rgb_tensor(labrador)], timeout_ms=TIMEOUT_MS)
        results.append((index, run, [tensor.to_numpy(copy=True) for tensor in outputs]))
        del outputs
    except Exception as error:
      errors.append((index, repr(error)))

  # Daemon threads let pytest exit and report a hung call instead of waiting on it.
  threads = [threading.Thread(target=worker, args=(i,), daemon=True) for i in range(THREADS)]
  for thread in threads:
    thread.start()
  deadline = time.monotonic() + JOIN_TIMEOUT_S
  for thread in threads:
    thread.join(max(0.0, deadline - time.monotonic()))
  hung = [thread.name for thread in threads if thread.is_alive()]
  assert not hung, f"Model.run did not return within {JOIN_TIMEOUT_S} s in {hung}"
  assert not errors, errors
  assert len(results) == THREADS * RUNS_PER_THREAD, len(results)

  index, run, reference = results[0]
  assert len(reference) == 1 and reference[0].shape == (1, 1000), [a.shape for a in reference]
  # A known answer first: 12 equal but wrong outputs must not pass.
  assert int(reference[0].argmax()) == LABRADOR_CLASS
  for other_index, other_run, arrays in results[1:]:
    context = f"thread {other_index} run {other_run} against thread {index} run {run}"
    assert len(arrays) == 1, context
    assert arrays[0].dtype == reference[0].dtype and arrays[0].shape == reference[0].shape, context
    assert np.array_equal(arrays[0], reference[0]), context
