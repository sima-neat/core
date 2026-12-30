"""pyneat.benchmark_pipeline() with stand-in stages: plain callables in place of models and CPU
steps, so no model archive or board is required."""

import os
import subprocess
import sys
import threading
import time

import numpy as np
import pytest

import pyneat

CALLING_THREAD = threading.get_ident()


def in_latency_pass():
  # The latency pass calls stages on the calling thread, the throughput pass on stage threads.
  return threading.get_ident() == CALLING_THREAD


def quick_options(sequences, warmup=0, num_samples=5):
  options = pyneat.PipelineBenchmarkOptions()
  options.sequences = sequences
  options.warmup_samples = warmup
  options.num_samples = num_samples
  options.min_duration_ms = 0
  return options


def test_connected_stages_count_each_result_once():
  calls = {"model_a": [0, 0], "model_b": [0, 0]}
  seen = []

  def counted(name):
    def stage(item):
      calls[name][0 if in_latency_pass() else 1] += 1
      if name == "model_b" and not in_latency_pass():
        seen.append(item)
      return item
    return stage

  report = pyneat.benchmark_pipeline([("model_a", counted("model_a")), ("model_b", counted("model_b"))],
                                     quick_options([[0, 1, 2, 3]], warmup=5, num_samples=20))

  assert report.throughput_samples == 20
  assert calls["model_a"][0] == calls["model_b"][0] == 25
  # Inputs still queued when the window closes reach the last stage, in feed order.
  assert calls["model_a"][1] == calls["model_b"][1] == len(seen) >= 25
  assert seen == [i % 4 for i in range(len(seen))]
  assert report.input == "provided"
  assert [stage.name for stage in report.pipeline_stages] == ["model_a", "model_b"]


def test_items_are_any_python_objects():
  frame = np.arange(12, dtype=np.uint8).reshape(3, 4)
  results = []

  def to_tuple(item):
    return (item, item.sum())

  def to_dict(item):
    array, total = item
    return {"array": array, "total": int(total)}

  def last(item):
    results.append(item)
    return item

  pyneat.benchmark_pipeline([("tuple", to_tuple), ("dict", to_dict), ("last", last)],
                            quick_options([[frame]], num_samples=3))

  assert results
  for result in results:
    assert result["array"] is frame and result["total"] == 66


def test_stateful_sequence_matches_manual_run():
  state = {"value": 0}
  recorded = {True: [], False: []}
  resets = []

  def step(value, item):
    return (value * 31 + item + 1) % 1000003

  def tracker(item):
    state["value"] = step(state["value"], item)
    return state["value"]

  def record(item):
    recorded[in_latency_pass()].append(item)
    return item

  def reset():
    resets.append(len(recorded[True]) + len(recorded[False]))
    state["value"] = 0

  sequences = [[10, 11, 12], [20, 21, 22, 23, 24]]
  options = quick_options(sequences, warmup=3, num_samples=17)
  options.reset = reset
  report = pyneat.benchmark_pipeline([("tracker", tracker), ("record", record)], options)

  def manual(count):
    out = []
    while len(out) < count:
      for sequence in sequences:
        value = 0
        for item in sequence[:count - len(out)]:
          value = step(value, item)
          out.append(value)
    return out

  assert recorded[True] == manual(20)
  assert recorded[False] == manual(len(recorded[False]))
  assert recorded[False][:20] == recorded[True]
  assert report.throughput_samples == 17
  assert options.reset is reset
  assert resets


def test_reset_replaces_the_state_object():
  # As a streaming speech model: infer() updates the state it is given and returns only the text,
  # and a new state ends the previous recording.
  class Stream:
    active = None

    def new_state(self):
      self.active = {"heard": []}
      return self.active

    def infer(self, window, state):
      if state is not self.active:
        raise ValueError("the state belongs to an earlier recording")
      state["heard"].append(window)
      return "".join(state["heard"])

  stream = Stream()
  current = {"state": stream.new_state()}
  texts = {True: [], False: []}

  def transcribe(window):
    return stream.infer(window, current["state"])

  def record(text):
    texts[in_latency_pass()].append(text)
    return text

  def reset():
    current["state"] = stream.new_state()

  options = quick_options([["a", "b"], ["c", "d", "e"]], num_samples=10)
  options.reset = reset
  pyneat.benchmark_pipeline([("transcribe", transcribe), ("record", record)], options)

  expected = ["a", "ab", "c", "cd", "cde"]
  for seen in texts.values():
    assert len(seen) >= 10
    assert seen == [expected[i % 5] for i in range(len(seen))]


def test_thread_local_state_lasts_for_the_whole_pass():
  # Each stage keeps a cache in threading.local(), as code that runs on its own thread does.
  initialised = {True: [], False: []}
  totals = {True: [], False: []}

  def caching(name):
    local = threading.local()

    def stage(item):
      if not hasattr(local, "total"):
        initialised[in_latency_pass()].append(name)
        local.total = 0
      local.total += item
      if name == "model_b":
        totals[in_latency_pass()].append(local.total)
      return item
    return stage

  pyneat.benchmark_pipeline([("model_a", caching("model_a")), ("model_b", caching("model_b"))],
                            quick_options([[1]], num_samples=10))

  assert sorted(initialised[True]) == ["model_a", "model_b"]
  assert sorted(initialised[False]) == ["model_a", "model_b"]
  for seen in totals.values():
    assert seen == list(range(1, len(seen) + 1))


def test_stage_rows_time_each_stage():
  def sleep_5ms(item):
    time.sleep(0.005)
    return item

  report = pyneat.benchmark_pipeline([("model_a", sleep_5ms), ("model_b", sleep_5ms)],
                                     quick_options([[None]], num_samples=5))

  assert all(stage.latency_ms >= 5.0 for stage in report.pipeline_stages)
  total = sum(stage.latency_ms for stage in report.pipeline_stages)
  assert total == pytest.approx(report.latency_ms, rel=1e-9)
  assert report.fps * report.throughput_duration_ms == pytest.approx(5 * 1000.0)


def test_push_and_pull_stages_keep_six_inputs_in_flight():
  changed = threading.Condition()
  pushed, pulled, reached_six = 0, 0, False

  def push(item):
    nonlocal pushed
    if not in_latency_pass():
      with changed:
        pushed += 1
        changed.notify_all()
    return item

  def pull(item):
    nonlocal pulled, reached_six
    if not in_latency_pass():
      with changed:
        if pulled == 0:
          # Only a push stage that runs ahead of this call gets six inputs in.
          reached_six = changed.wait_for(lambda: pushed >= 6, timeout=20)
        pulled += 1
    return item

  report = pyneat.benchmark_pipeline([("push", push), ("pull", pull)],
                                     quick_options([[None]], warmup=2, num_samples=40))

  assert reached_six
  assert report.throughput_samples == 40
  assert pushed == pulled


class StandInError(RuntimeError):
  pass


def test_latency_pass_error_keeps_type_and_message():
  def failing(item):
    raise StandInError("stand-in model failed")

  with pytest.raises(StandInError, match="stand-in model failed"):
    pyneat.benchmark_pipeline([("model", failing)], quick_options([[1]]))


def test_throughput_pass_error_runs_cancel_once():
  cancels = []

  def failing(item):
    if not in_latency_pass():
      raise StandInError("stand-in pull failed")
    return item

  options = quick_options([[1, 2]])
  options.cancel = lambda: cancels.append(True)
  with pytest.raises(StandInError, match="stand-in pull failed"):
    pyneat.benchmark_pipeline([("push", lambda item: item), ("pull", failing)], options)
  assert cancels == [True]


def test_reset_error_ends_the_throughput_pass():
  in_throughput_pass = threading.Event()

  def model(item):
    if not in_latency_pass():
      in_throughput_pass.set()
    return item

  def reset():
    if in_throughput_pass.is_set():
      raise StandInError("reset failed")

  options = quick_options([[1, 2]], num_samples=1000)
  options.reset = reset
  with pytest.raises(StandInError, match="reset failed"):
    pyneat.benchmark_pipeline([("model", model)], options)


def test_cancel_error_does_not_hide_the_stage_error():
  cancels = []

  def failing(item):
    if not in_latency_pass():
      raise StandInError("stand-in pull failed")
    return item

  def cancel():
    cancels.append(True)
    raise ValueError("cancel failed")

  options = quick_options([[1, 2]])
  options.cancel = cancel
  with pytest.raises(StandInError, match="stand-in pull failed"):
    pyneat.benchmark_pipeline([("pull", failing)], options)
  assert cancels == [True]


def test_callbacks_are_callables_or_none():
  options = pyneat.PipelineBenchmarkOptions()
  for field in ("reset", "cancel"):
    assert getattr(options, field) is None
    with pytest.raises(TypeError):
      setattr(options, field, 1)
    setattr(options, field, print)
    assert getattr(options, field) is print
    setattr(options, field, None)
    assert getattr(options, field) is None


@pytest.mark.parametrize("setting", [
    "options.reset = lambda: None",
    "options.cancel = lambda: None",
    "options.sequences = [[lambda: options]]",
])
def test_module_level_options_are_released_at_exit(setting):
  # Module-level names, as in a script: the lambda refers to the module, which holds the options.
  script = f"""
import pyneat

options = pyneat.PipelineBenchmarkOptions()
options.sequences = [[0]]
options.num_samples = 3
options.min_duration_ms = 0
options.warmup_samples = 0
{setting}
pyneat.benchmark_pipeline([("model", lambda item: item)], options)
print("benchmark completed")
"""
  env = os.environ.copy()
  env.pop("GST_PLUGIN_SYSTEM_PATH_1_0", None)
  result = subprocess.run([sys.executable, "-c", script], check=False, capture_output=True,
                          text=True, timeout=120, env=env)
  assert result.returncode == 0, result.stderr
  assert "benchmark completed" in result.stdout
  assert "nanobind: leaked" not in result.stderr, result.stderr


@pytest.mark.parametrize("stages, change, fragment", [
    ([], None, "stages must not be empty"),
    ([("", lambda item: item)], None, "needs a name"),
    ([("model", lambda item: item)] * 2, None, "is used twice"),
    ([("model", lambda item: item)], {"sequences": []}, "at least one sequence"),
    ([("model", lambda item: item)], {"sequences": [[1], []]}, "sequence 1 is empty"),
    ([("model", lambda item: item)], {"num_samples": 0}, "num_samples must be > 0"),
    ([("model", lambda item: item)], {"min_duration_ms": -1}, "min_duration_ms must be >= 0"),
    ([("model", lambda item: item)], {"warmup_samples": -1}, "warmup_samples must be >= 0"),
])
def test_invalid_options_are_refused(stages, change, fragment):
  options = quick_options([[1]])
  for field, value in (change or {}).items():
    setattr(options, field, value)
  with pytest.raises(pyneat.NeatError, match=fragment) as error:
    pyneat.benchmark_pipeline(stages, options)
  assert error.value.error_code == pyneat.ERROR_OPTION_OUT_OF_RANGE


def test_stage_must_be_callable():
  with pytest.raises(TypeError):
    pyneat.benchmark_pipeline([("model", 1)], quick_options([[1]]))
