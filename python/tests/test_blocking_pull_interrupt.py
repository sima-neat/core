"""Regression coverage for ending blocking PyNeat calls with Ctrl+C."""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest


# A linear Run and a connected-graph Run wait in different code.
_PULLS = {
    "pull": lambda run: run.pull(),
    "pull_finite_timeout": lambda run: run.pull(timeout_ms=60000),
    "pull_tensors": lambda run: run.pull_tensors(),
    "pull_samples": lambda run: run.pull_samples(),
    "pull_status": lambda run: run.pull_status(),
}
_NAMED_PULLS = {
    "pull_named": lambda run: run.pull("output"),
    "pull_tensors_named": lambda run: run.pull_tensors("output"),
    "pull_samples_named": lambda run: run.pull_samples("output"),
    "pull_status_named": lambda run: run.pull_status("output"),
}
_CASES = (
    *(f"linear:{name}" for name in _PULLS),
    *(f"connected:{name}" for name in (*_PULLS, *_NAMED_PULLS)),
    "linear:worker_pull",
    "linear:push",
    "linear:run_reentered",
    "connected:graph_run",
    "connected:pull_finite_deadline",
    "model:run",
    "model:run_reentered",
    "model:runner_pull",
    "model:runner_push",
    "model:runner_run",
    "model:runner_run_reentered",
    "linear:run",
    "linear:second_sigint",
    "linear:graph_run_teardown",
    "linear:run_close_in_handler",
    "linear:run_close_while_enqueuing",
    "linear:graph_run",
    "linear:graph_run_reentered",
    "linear:graph_run_other_in_handler",
    "linear:graph_run_changed_in_handler",
    "linear:close_in_handler",
    "connected:close_in_handler",
    "linear:push_in_handler",
    "connected:push_in_handler",
)
_CHILD_COMPLETE = "blocking call ended"
_SIGNAL_DELAY_S = 0.5
_SECOND_SIGNAL_DELAY_S = 0.2
_WATCHDOG_S = 10.0
_WATCHDOG_EXIT_CODE = 3
_HARDWARE_FREE_CASES = tuple(case for case in _CASES if not case.startswith("model:"))
_MODEL_CASES = tuple(case for case in _CASES if case.startswith("model:"))
_CASE_BATCHES = tuple(
    tuple(_HARDWARE_FREE_CASES[index:index + 6])
    for index in range(0, len(_HARDWARE_FREE_CASES), 6)
) + tuple((case,) for case in _MODEL_CASES)


def _exercise(case: str) -> None:
  import numpy as np
  import pyneat

  topology, call = case.split(":")
  original_call = call
  graph_run = call.startswith("graph_run")
  explicit_run = call in ("run", "run_close_in_handler", "run_reentered")
  if topology != "model":
    array = np.zeros((24, 32, 3), dtype=np.uint8)
    tensor = pyneat.Tensor.from_numpy(
        array, copy=True, image_format=pyneat.PixelFormat.RGB, memory=pyneat.TensorMemory.CPU
    )

    input_options = pyneat.InputOptions()
    input_options.payload_type = pyneat.PayloadType.Image
    input_options.format = pyneat.Format.RGB
    input_options.width, input_options.height, input_options.depth = 32, 24, 3
    input_options.max_width, input_options.max_height, input_options.max_depth = 32, 24, 3
    input_options.memory_policy = pyneat.InputMemoryPolicy.SystemMemory

  options = pyneat.RunOptions()
  options.queue_depth = 1
  options.overflow_policy = pyneat.OverflowPolicy.Block
  options.output_memory = pyneat.OutputMemory.Owned
  options.startup_preflight = False
  options.input_timeout_ms = 60000

  graph = pyneat.Graph("pull_interrupt")
  if topology == "model":
    from test_real_model_fixtures import _env_path, _image_input_model, _rgb_tensor

    # Retained device buffers eventually block output without assuming a model's inference time.
    os.environ["SIMA_OUTPUT_MEMORY_DEFAULT"] = "zerocopy"
    tensor = _rgb_tensor(np.zeros((224, 224, 3), dtype=np.uint8))
    model = _image_input_model(_env_path("SIMA_RESNET50_TAR"))
    if call.startswith("runner_"):
      options.output_memory = pyneat.OutputMemory.ZeroCopy
      run = model.build([tensor], run_options=options)
      call = call.removeprefix("runner_")
    else:
      run = model
    assert len(run.run([tensor], timeout_ms=20000)) == 1
  elif topology == "linear":
    graph.add(pyneat.nodes.input(input_options))
    if call == "graph_run_teardown":
      graph.custom("identity sleep-time=1500000")
    elif explicit_run or graph_run:
      graph.custom("identity drop-probability=1")
    graph.add(pyneat.nodes.output(pyneat.OutputOptions.every_frame(1)))
  else:
    source = pyneat.Graph("input")
    source.add(pyneat.nodes.input("input", input_options))
    if graph_run:
      source.custom("identity drop-probability=1")
    sink = pyneat.Graph("output")
    sink.add(pyneat.nodes.output("output", pyneat.OutputOptions.every_frame(1)))
    graph.connect(source, sink)

  build_started = time.monotonic()
  if topology != "model":
    run = graph.build([tensor], options) if topology == "linear" else graph.build(options)
  limit = 5.0 if topology == "model" or graph_run else 1.0
  if graph_run:
    # Graph.run() builds and closes its own Run, which a signal cannot cut short.
    if run is not None:
      run.close()
    run = None
    limit += time.monotonic() - build_started

  held = []
  push_attempts = []
  progress_probe = []
  worker_outputs = []

  def block():
    if call == "worker_pull":
      time.sleep(_WATCHDOG_S)
    if topology == "model" and call in ("run", "run_reentered"):
      while True:
        held.append(run.run([tensor]))
    if call == "push":
      while True:
        push_attempts.append(None)
        run.push([tensor])
    if explicit_run or call == "run_close_while_enqueuing":
      return run.run([tensor])
    if graph_run:
      return graph.run([tensor], options)
    if call == "pull_finite_deadline":
      # The timeout covers lazy startup and ends before the next 200 ms signal-check boundary.
      started = time.monotonic()
      result = run.pull("output", 625)
      duration = time.monotonic() - started
      assert 0.59 <= duration < 0.79, f"startup wait took {duration:.3f} s"
      return result
    return {**_PULLS, **_NAMED_PULLS}.get(call, _PULLS["pull"])(run)

  watchdog = threading.Timer(_WATCHDOG_S, os._exit, (_WATCHDOG_EXIT_CODE,))
  watchdog.daemon = True
  watchdog.start()
  expected, message = KeyboardInterrupt, ""
  closes_run = call in ("close_in_handler", "run_close_in_handler", "run_close_while_enqueuing")
  if closes_run:
    signal.signal(signal.SIGINT, lambda signum, frame: run.close())
    if explicit_run:
      expected, message = RuntimeError, "status=Closed"
    elif call == "run_close_while_enqueuing":
      # Fill the input queue so run() is still waiting to enqueue when the handler closes it.
      full_since = time.monotonic()
      while time.monotonic() - full_since < 0.2:
        if run.try_push([tensor]):
          full_since = time.monotonic()
      expected, message = pyneat.NeatError, "Run::run: stream is closed"
    limit = 5.0  # Includes closing the Run.
  elif call == "push_in_handler":
    def push_in_handler(signum, frame):
      pushed = run.push([tensor]) if topology == "linear" else run.push("input", [tensor])
      assert pushed, run.last_error()

    signal.signal(signal.SIGINT, push_in_handler)
  elif call == "worker_pull":
    worker = threading.Thread(target=lambda: worker_outputs.append(run.pull(timeout_ms=5000)))
    worker.start()
  elif call == "run_reentered":
    signal.signal(signal.SIGINT, lambda signum, frame: run.run([tensor]))
    expected = RuntimeError
    message = f"{type(run).__name__}.run()"
  elif call == "graph_run_reentered":
    signal.signal(signal.SIGINT, lambda signum, frame: graph.run([tensor], options))
    expected, message = RuntimeError, "Graph.run()"
  elif call == "graph_run_other_in_handler":
    other = pyneat.Graph("other")
    other.add(pyneat.nodes.input(input_options))
    other.add(pyneat.nodes.output(pyneat.OutputOptions.every_frame(1)))

    def run_other(signum, frame):
      assert len(other.run([tensor], options)) == 1
      raise KeyboardInterrupt

    signal.signal(signal.SIGINT, run_other)
    limit = 5.0  # Includes building the other graph's Run.
  elif call == "graph_run_changed_in_handler":
    # The handler returns, so the call waits on until its own timeout.
    signal.signal(signal.SIGINT, lambda signum, frame: graph.custom("identity"))
    options.input_timeout_ms = 1000
    expected, message = RuntimeError, "timeout waiting for output"
    limit = 5.0
  elif call == "graph_run_teardown":
    # A cached Run must finish the sleeping element while unwinding the first signal.
    assert len(graph.run([tensor], options)) == 1
    unwinding = threading.Event()
    signal_count = []

    def interrupt_graph(signum, frame):
      signal_count.append(signum)
      if len(signal_count) == 1:
        unwinding.set()
        raise KeyboardInterrupt

    signal.signal(signal.SIGINT, interrupt_graph)
  elif call == "second_sigint":
    signal_count = []

    def wait_for_second_signal(signum, frame):
      signal_count.append(signum)
      if len(signal_count) == 2:
        raise KeyboardInterrupt

    signal.signal(signal.SIGINT, wait_for_second_signal)
  elif call == "pull_finite_deadline":
    signal.signal(signal.SIGINT, lambda signum, frame: None)

  sent_at: list[float] = []

  def send_sigint() -> None:
    if original_call in ("run", "runner_run", "runner_push") and topology == "model":
      before = (len(held), len(push_attempts))
      time.sleep(0.1)
      after = (len(held), len(push_attempts))
      progress_probe.append(after == before)
    sent_at.append(time.monotonic())
    os.kill(os.getpid(), signal.SIGINT)

  def send_during_teardown():
    if unwinding.wait(_WATCHDOG_S):
      # The sender can acquire the GIL once the first handler has raised.
      send_sigint()

  sender = threading.Timer(_SIGNAL_DELAY_S, send_sigint)
  sender.start()
  second_sender = None
  if call == "second_sigint":
    second_sender = threading.Timer(_SIGNAL_DELAY_S + _SECOND_SIGNAL_DELAY_S, send_sigint)
    second_sender.start()
  elif call == "graph_run_teardown":
    second_sender = threading.Thread(target=send_during_teardown, daemon=True)
    second_sender.start()
  try:
    result = block()
  except expected as error:
    assert call != "push_in_handler", "the returning handler interrupted the pull"
    assert not closes_run or expected is not KeyboardInterrupt, (
        "closing during pull should return None")
    assert message in str(error), error
    if call.endswith("_reentered"):
      assert "signal handler cannot call run()" in str(error) and "Set a flag" in str(error)
  else:
    assert (closes_run and expected is KeyboardInterrupt and result is None) or (
        call == "pull_finite_deadline" and result is None
    ) or (call == "push_in_handler" and result is not None), f"{call} returned {result!r}"
  if call == "graph_run_teardown":
    assert len(sent_at) == 2, "Graph.run() returned before the second SIGINT"
  elapsed = time.monotonic() - sent_at[0]
  sender.join()
  if progress_probe:
    assert progress_probe[0], f"{original_call} was still making progress before SIGINT"
  if second_sender is not None:
    second_sender.join()
    elapsed = time.monotonic() - sent_at[-1]
    assert len(signal_count) == 2, f"expected two signal-handler calls, received {signal_count}"
  assert elapsed < limit, f"{call} ended {elapsed:.3f} s after SIGINT"

  if topology == "model":
    held.clear()
    if run is model:
      assert len(model.run([tensor], timeout_ms=20000)) == 1
    else:
      run.close()
  elif call == "worker_pull":
    assert run.push([tensor])
    worker.join()
    assert len(worker_outputs) == 1 and worker_outputs[0] is not None
    run.close()
  elif run is not None and not closes_run:
    assert run.running(), run.last_error()
    if call == "push":
      assert run.pull(timeout_ms=5000) is not None
    elif not explicit_run:
      pushed = run.push([tensor]) if topology == "linear" else run.push("input", [tensor])
      assert pushed and run.pull(timeout_ms=5000) is not None
    run.close()
  if call == "graph_run_reentered":
    options.input_timeout_ms = 200
    with pytest.raises(RuntimeError, match="timeout waiting for output"):
      graph.run([tensor], options)
  watchdog.cancel()
  signal.signal(signal.SIGINT, signal.default_int_handler)
  print(_CHILD_COMPLETE)


@pytest.mark.parametrize("cases", _CASE_BATCHES)
def test_ctrl_c_ends_blocking_calls(cases: tuple[str, ...]) -> None:
  env = os.environ.copy()
  env.pop("GST_PLUGIN_SYSTEM_PATH_1_0", None)
  result = subprocess.run(
      [sys.executable, str(Path(__file__).resolve()), "--batch", *cases],
      check=False,
      capture_output=True,
      text=True,
      timeout=60,
      env=env,
  )
  assert result.returncode != _WATCHDOG_EXIT_CODE, f"still blocked after SIGINT batch: {result.stderr}"
  assert result.returncode == 0, result.stderr
  assert result.stdout.count(_CHILD_COMPLETE) == len(cases), result.stdout


if __name__ == "__main__":
  if len(sys.argv) < 3 or sys.argv[1] not in ("--child", "--batch"):
    raise SystemExit("expected --child <case> or --batch <case> [case ...]")
  cases = sys.argv[2:]
  if any(case not in _CASES for case in cases) or (sys.argv[1] == "--child" and len(cases) != 1):
    raise SystemExit("unknown case or invalid child arguments")
  for case in cases:
    _exercise(case)
