"""Run.stop() and Run.close() do not hold the GIL while they wait for Core's workers.

A ByFrame combine keeps a sample whose partner never arrives. When that sample is a zero-copy
NumPy import and the combine holds the last reference to it, the combine's worker releases the
array during teardown, and releasing a NumPy array needs the GIL. A teardown call that kept the
GIL made the worker wait for the caller while the caller waited for the worker, until the
worker-stop timeout (2 s) expired.

Needs no model package; the graph runs on the host.
"""
import gc
import threading
import time
import weakref

import numpy as np
import pytest

import pyneat

TIMEOUT_MS = 10000
# Far above a healthy teardown (milliseconds) and below the 2 s worker-stop timeout.
TEARDOWN_BOUND_S = 1.0


def _zero_copy_sample(port, frame_id):
  """Returns a Sample that shares its bytes with a NumPy array, and a weak reference to it."""
  array = np.full((48, 64, 3), frame_id, np.uint8)
  tensor = pyneat.Tensor.from_numpy(
      array,
      copy=False,
      image_format=pyneat.PixelFormat.RGB,
      memory=pyneat.TensorMemory.CPU,
  )
  sample = pyneat.make_tensor_sample(port, tensor)
  sample.frame_id = frame_id
  sample.stream_id = port
  return sample, weakref.ref(array)


def _combine_with_one_unmatched_sample():
  """Builds a ByFrame combine, leaves frame 0 of "left" pending and delivers the pair of frame 1.

  The delivered pair shows that the combine has already taken the unmatched sample.
  """
  run = pyneat.graphs.combine(["left", "right"], "combined", pyneat.CombinePolicy.ByFrame).build()
  unmatched, unmatched_array = _zero_copy_sample("left", 0)
  assert run.push("left", [unmatched]), run.last_error()
  for port in ("left", "right"):
    sample, _ = _zero_copy_sample(port, 1)
    assert run.push(port, [sample]), run.last_error()
    del sample
  bundle = run.pull("combined", TIMEOUT_MS)
  assert bundle is not None, run.last_error()
  assert bundle.kind == pyneat.SampleKind.Bundle and bundle.frame_id == 1
  del bundle
  gc.collect()
  return run, unmatched, unmatched_array


def _timed(call):
  started = time.monotonic()
  call()
  return time.monotonic() - started


@pytest.mark.parametrize("teardown", ["stop", "close"])
@pytest.mark.parametrize("retain_sample", [False, True], ids=["join_owns", "caller_owns"])
def test_run_teardown_does_not_wait_for_a_worker_that_needs_the_gil(teardown, retain_sample):
  run, unmatched, unmatched_array = _combine_with_one_unmatched_sample()
  try:
    if not retain_sample:
      del unmatched
      gc.collect()
    # No copy was made: the pending sample in the combine is what keeps the array alive.
    assert unmatched_array() is not None

    elapsed = _timed(getattr(run, teardown))
    assert elapsed < TEARDOWN_BOUND_S, f"Run.{teardown}() took {elapsed:.3f} s"
    assert run.last_error() == ""

    gc.collect()
    # The teardown released the pending sample, so only the caller's reference can remain.
    assert (unmatched_array() is not None) == retain_sample
  finally:
    elapsed = _timed(run.close)
    assert elapsed < TEARDOWN_BOUND_S, f"Run.close() after {teardown} took {elapsed:.3f} s"


def test_stop_and_close_from_two_threads_at_once():
  # Without the GIL the two calls overlap; each must keep the run alive for the other.
  for _ in range(20):
    run, unmatched, unmatched_array = _combine_with_one_unmatched_sample()
    del unmatched
    start = threading.Barrier(3)
    errors = []

    def call(teardown):
      try:
        start.wait(5)
        teardown()
      except Exception as error:
        errors.append(error)

    threads = [threading.Thread(target=call, args=(method,)) for method in (run.stop, run.close)]
    for thread in threads:
      thread.start()
    start.wait(5)
    started = time.monotonic()
    for thread in threads:
      thread.join(TIMEOUT_MS / 1000)
    elapsed = time.monotonic() - started

    assert not any(thread.is_alive() for thread in threads)
    assert not errors, errors
    assert elapsed < TEARDOWN_BOUND_S, f"concurrent stop() and close() took {elapsed:.3f} s"
    assert not run
    gc.collect()
    assert unmatched_array() is None
