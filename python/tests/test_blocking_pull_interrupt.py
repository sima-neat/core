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
    "linear:push",
    "linear:run",
    "linear:run_close_in_handler",
    "linear:graph_run",
    "linear:graph_run_reentered",
    "linear:graph_run_other_in_handler",
    "linear:graph_run_changed_in_handler",
    "linear:close_in_handler",
    "connected:close_in_handler",
)
_CHILD_COMPLETE = "blocking call ended"
_SIGNAL_DELAY_S = 0.5
_WATCHDOG_S = 10.0
_WATCHDOG_EXIT_CODE = 3


def _exercise(case: str) -> None:
  import numpy as np
  import pyneat

  topology, call = case.split(":")
  graph_run = call.startswith("graph_run")
  explicit_run = call in ("run", "run_close_in_handler")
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
  if topology == "linear":
    graph.add(pyneat.nodes.input(input_options))
    if explicit_run or graph_run:
      graph.custom("identity drop-probability=1")
    graph.add(pyneat.nodes.output(pyneat.OutputOptions.every_frame(1)))
  else:
    source = pyneat.Graph("input")
    source.add(pyneat.nodes.input("input", input_options))
    sink = pyneat.Graph("output")
    sink.add(pyneat.nodes.output("output", pyneat.OutputOptions.every_frame(1)))
    graph.connect(source, sink)

  build_started = time.monotonic()
  run = graph.build([tensor], options) if topology == "linear" else graph.build(options)
  limit = 1.0
  if graph_run:
    # Graph.run() builds and closes its own Run, which a signal cannot cut short.
    run.close()
    run = None
    limit += time.monotonic() - build_started

  def block():
    if call == "push":
      while True:
        run.push([tensor])
    if explicit_run:
      return run.run([tensor])
    if graph_run:
      return graph.run([tensor], options)
    return {**_PULLS, **_NAMED_PULLS}.get(call, _PULLS["pull"])(run)

  watchdog = threading.Timer(_WATCHDOG_S, os._exit, (_WATCHDOG_EXIT_CODE,))
  watchdog.daemon = True
  watchdog.start()
  expected, message = KeyboardInterrupt, ""
  closes_run = call in ("close_in_handler", "run_close_in_handler")
  if closes_run:
    signal.signal(signal.SIGINT, lambda signum, frame: run.close())
    if explicit_run:
      expected, message = RuntimeError, "status=Closed"
    limit = 5.0  # Includes closing the Run.
  elif call == "graph_run_reentered":
    signal.signal(signal.SIGINT, lambda signum, frame: graph.run([tensor], options))
    expected, message = RuntimeError, "signal handler cannot call run()"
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

  sent_at: list[float] = []

  def send_sigint() -> None:
    sent_at.append(time.monotonic())
    os.kill(os.getpid(), signal.SIGINT)

  sender = threading.Timer(_SIGNAL_DELAY_S, send_sigint)
  sender.start()
  try:
    result = block()
  except expected as error:
    assert not closes_run or explicit_run, "closing during pull should return None"
    assert message in str(error), error
  else:
    assert closes_run and not explicit_run and result is None, f"{call} returned {result!r}"
  elapsed = time.monotonic() - sent_at[0]
  sender.join()
  assert elapsed < limit, f"{call} ended {elapsed:.3f} s after SIGINT"

  if run is not None and not closes_run:
    assert run.running(), run.last_error()
    if call == "push":
      assert run.pull(timeout_ms=5000) is not None
    elif call != "run":
      pushed = run.push([tensor]) if topology == "linear" else run.push("input", [tensor])
      assert pushed and run.pull(timeout_ms=5000) is not None
    run.close()
  if call == "graph_run_reentered":
    options.input_timeout_ms = 200
    with pytest.raises(RuntimeError, match="timeout waiting for output"):
      graph.run([tensor], options)
  watchdog.cancel()
  print(_CHILD_COMPLETE)


@pytest.mark.parametrize("case", _CASES)
def test_ctrl_c_ends_blocking_call(case: str) -> None:
  env = os.environ.copy()
  env.pop("GST_PLUGIN_SYSTEM_PATH_1_0", None)
  result = subprocess.run(
      [sys.executable, str(Path(__file__).resolve()), "--child", case],
      check=False,
      capture_output=True,
      text=True,
      timeout=60,
      env=env,
  )
  assert result.returncode != _WATCHDOG_EXIT_CODE, f"still blocked after SIGINT: {result.stderr}"
  assert result.returncode == 0, result.stderr
  assert _CHILD_COMPLETE in result.stdout


if __name__ == "__main__":
  if len(sys.argv) != 3 or sys.argv[1] != "--child" or sys.argv[2] not in _CASES:
    raise SystemExit("expected --child <case>")
  _exercise(sys.argv[2])
