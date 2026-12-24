"""RunOptions.on_input_drop reports every input that try_push's overflow policy drops."""

import gc
import sys
import threading
import weakref

import numpy as np
import pytest

import pyneat as pn

_MAX_PUSHES = 20000
_MAX_ATTEMPTS = 1000


def _tensor(value=0.0):
  return pn.Tensor.from_numpy(np.full((2,), value, dtype=np.float32), copy=True,
                              memory=pn.TensorMemory.CPU)


def _sample(frame_id):
  sample = pn.Sample()
  sample.kind = pn.SampleKind.TensorSet
  sample.tensors = [_tensor(frame_id)]
  sample.frame_id = frame_id
  return sample


def _build(named, policy, on_input_drop):
  options = pn.InputOptions()
  options.payload_type = pn.PayloadType.Tensor
  options.format = pn.Format.FP32
  options.memory_policy = pn.InputMemoryPolicy.SystemMemory
  graph = pn.Graph()
  # A named input runs as a graph; an unnamed Input -> Output runs as one pipeline.
  graph.add(pn.nodes.input("in", options) if named else pn.nodes.input(options))
  outputs = pn.OutputOptions.every_frame(1)
  graph.add(pn.nodes.output("out", outputs) if named else pn.nodes.output(outputs))
  run_options = pn.RunOptions()
  run_options.queue_depth = 1
  run_options.overflow_policy = policy
  run_options.startup_preflight = False
  run_options.on_input_drop = on_input_drop
  return graph.build([_tensor()], run_options)


def _push_until_dropped(run, drops, push):
  """Pushes without pulling until the stalled Run has dropped a few inputs."""
  results = []
  for i in range(_MAX_PUSHES):
    results.append(push(i))
    if len(drops) >= 3:
      # A few more pushes, so the checks also cover drops after the first ones.
      for j in range(i + 1, i + 6):
        results.append(push(j))
      return results
  pytest.fail(f"no input was dropped after {_MAX_PUSHES} pushes")


@pytest.mark.parametrize("named", [False, True])
@pytest.mark.parametrize("policy",
                         [pn.OverflowPolicy.DropIncoming, pn.OverflowPolicy.KeepLatest])
def test_tensor_list_drops_are_reported_with_the_ingress(named, policy):
  drops = []
  run = _build(named, policy, drops.append)
  try:
    scope = run.start_measurement()
    frame = _tensor(1.0)
    _push_until_dropped(run, drops, lambda _: run.try_push([frame]))
    report = scope.stop()
  finally:
    run.close()

  assert len(drops) == report.counters.inputs_dropped
  # input.dropped_frames counts inputs waiting for a format change, not overflow drops.
  assert report.input.dropped_frames == 0
  expected_reason = ("overflow_keep_latest" if policy == pn.OverflowPolicy.KeepLatest else
                     "overflow_drop_incoming")
  ingress = "in" if named else "default"
  for drop in drops:
    assert drop.reason == expected_reason
    # A TensorList becomes a TensorSet Sample, which carries no frame ID.
    assert drop.kind == pn.SampleKind.TensorSet
    assert drop.frame_id == -1
    assert drop.stream_id == ingress and drop.port_name == ingress


@pytest.mark.parametrize("named", [False, True])
@pytest.mark.parametrize("policy",
                         [pn.OverflowPolicy.DropIncoming, pn.OverflowPolicy.KeepLatest])
def test_sample_drops_report_the_dropped_frame_id(named, policy):
  drops = []
  run = _build(named, policy, drops.append)
  try:
    accepted = _push_until_dropped(run, drops, lambda i: run.try_push([_sample(i)]))
    run.close_input()
    pulled = []
    while (out := run.pull("out", 5000) if named else run.pull(5000)) is not None:
      pulled.append(out.frame_id)
  finally:
    run.close()

  dropped = [drop.frame_id for drop in drops]
  assert len(set(dropped)) == len(dropped)
  if policy == pn.OverflowPolicy.DropIncoming:
    # The refused Samples are exactly the pushes that returned False.
    assert dropped == [i for i, ok in enumerate(accepted) if not ok]
  else:
    assert all(accepted)
  # Every pushed Sample was either processed or reported as dropped, never both.
  assert sorted(pulled + dropped) == list(range(len(accepted)))


@pytest.mark.parametrize("named", [False, True])
@pytest.mark.parametrize("policy",
                         [pn.OverflowPolicy.DropIncoming, pn.OverflowPolicy.KeepLatest])
def test_sample_list_is_admitted_before_its_drops_are_reported(named, policy):
  """try_push of several Samples finishes its admission attempts before the first report, so
  a callback that closes the Run cannot interrupt the call."""
  drops = []
  measurement = []
  at_first_report = []

  def on_drop(info):
    drops.append(info.frame_id)
    if measurement:
      # Dropping the scope here breaks its cycle through this callback.
      at_first_report.append(measurement.pop().stop().counters)
      run.close()

  run = _build(named, policy, on_drop)
  try:
    _push_until_dropped(run, drops, lambda i: run.try_push([_sample(i)]))
    # The input worker can make room between calls, so a call may drop nothing; repeat the
    # call with new IDs until one drops an input and its first callback closes the Run.
    for attempt in range(_MAX_ATTEMPTS):
      first = 1000 + 10 * attempt
      before = len(drops)
      measurement.append(run.start_measurement())
      result = run.try_push([_sample(first), _sample(first + 1), _sample(first + 2)])
      if at_first_report:
        break
      measurement.pop().stop()
  finally:
    run.close()

  assert at_first_report, f"no 3-Sample call dropped an input in {_MAX_ATTEMPTS} attempts"
  # How many items find room varies; the counters read in the first callback show that every
  # admission of the call had already happened.
  reported = drops[before:]
  counters = at_first_report[0]
  if policy == pn.OverflowPolicy.KeepLatest:
    # Every item was admitted; each report names an input it replaced, in admission order: at
    # most the input queued before the call, then earlier items of the call. The last item
    # stays queued.
    assert result
    assert counters.inputs_enqueued == 3 and counters.inputs_dropped == len(reported) >= 1
    victims = reported[1:] if reported[0] < first else reported
    assert victims == sorted(set(victims)) and set(victims) <= {first, first + 1}
  else:
    # The call stopped at its first refused item: the items before it were admitted, and the
    # items after it were not attempted.
    assert not result
    assert counters.inputs_dropped == 1 and counters.inputs_enqueued <= 2
    assert reported == [first + counters.inputs_enqueued]


def _image(width, height, frame_id):
  tensor = pn.Tensor.from_numpy(np.full((height, width, 3), frame_id, dtype=np.uint8), copy=True,
                                image_format=pn.PixelFormat.RGB, memory=pn.TensorMemory.CPU)
  sample = pn.Sample()
  sample.kind = pn.SampleKind.Tensor
  sample.tensor = tensor
  sample.frame_id = frame_id
  return sample


def test_format_change_drop_is_reported_from_the_input_worker():
  """A format-change drop is reported on the Run's input worker, which takes the GIL itself."""
  options = pn.InputOptions()
  options.payload_type = pn.PayloadType.Image
  options.format = pn.Format.RGB
  options.max_width = 96
  options.max_height = 96
  options.max_depth = 3
  graph = pn.Graph()
  graph.add(pn.nodes.input(options))
  graph.add(pn.nodes.output(pn.OutputOptions.every_frame(8)))
  drops = []

  def on_drop(info):
    drops.append((info.reason, info.frame_id, info.width, info.height, threading.get_ident()))

  run_options = pn.RunOptions()
  run_options.preset = pn.RunPreset.Balanced
  run_options.on_input_drop = on_drop
  run = graph.build([_image(64, 48, 0).tensor], run_options)
  try:
    # Blocking push releases the GIL while the worker handles the size change.
    for sample in (_image(64, 48, 1), _image(32, 24, 2), _image(64, 48, 3)):
      assert run.push([sample])
    for _ in range(2):
      assert run.pull(3000) is not None
  finally:
    run.close()

  assert [drop[:4] for drop in drops] == [("pending_regime_cancelled", 2, 32, 24)]
  assert drops[0][4] != threading.get_ident()


class _Recorder:

  def __init__(self):
    self.drops = []

  def __call__(self, info):
    self.drops.append(info)


def test_replaced_and_released_callbacks():
  first, second = _Recorder(), _Recorder()
  first_ref, second_ref = weakref.ref(first), weakref.ref(second)
  options = pn.RunOptions()
  options.on_input_drop = first
  options.on_input_drop = second
  assert options.on_input_drop is second
  del first, options
  gc.collect()
  assert first_ref() is None, "a replaced callback must be released"

  run = _build(False, pn.OverflowPolicy.DropIncoming, second)
  try:
    _push_until_dropped(run, second.drops, lambda _: run.try_push([_tensor(1.0)]))
  finally:
    run.close()
  # The reported records are copies that outlive the dispatch and the Run.
  assert all(drop.reason == "overflow_drop_incoming" and drop.frame_id == -1
             for drop in second.drops)
  del run, second
  gc.collect()
  assert second_ref() is None, "a destroyed Run must release its callback"


def test_callback_exception_is_unraisable_and_keeps_the_admission():
  seen = []

  def hook(unraisable):
    seen.append(unraisable.exc_type)

  def callback(info):
    raise ValueError("on_input_drop test exception")

  run = _build(False, pn.OverflowPolicy.DropIncoming, callback)
  previous = sys.unraisablehook
  sys.unraisablehook = hook
  try:
    frame = _tensor(1.0)
    refused = 0
    for _ in range(_MAX_PUSHES):
      if not run.try_push([frame]):
        refused += 1
        if refused == 3:
          break
  finally:
    sys.unraisablehook = previous
    run.close()
  assert refused == 3
  assert seen == [ValueError] * 3


def test_on_input_drop_returns_the_assigned_callable():
  options = pn.RunOptions()
  assert options.on_input_drop is None

  def callback(info):
    pass

  options.on_input_drop = callback
  assert options.on_input_drop is callback
  options.on_input_drop = None
  assert options.on_input_drop is None
  with pytest.raises(TypeError):
    options.on_input_drop = 1
