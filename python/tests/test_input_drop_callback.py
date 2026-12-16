"""RunOptions.on_input_drop reports every input that try_push's overflow policy drops."""

import sys

import numpy as np
import pytest

import pyneat as pn

_MAX_PUSHES = 20000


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
