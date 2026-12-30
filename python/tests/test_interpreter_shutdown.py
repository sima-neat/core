"""Python exits while a thread is inside a PyNeat call (core#1652). No model, no device."""

from __future__ import annotations

import os
import subprocess
import sys

import pytest

_PRELUDE = """
import os
import sys
import threading
import time
import types

import pyneat as pn


def at_module_teardown(name, value):
  # Destroyed while Python clears modules, after the interpreter started to shut down.
  holder = types.ModuleType(name)
  holder.value = value
  sys.modules[name] = holder


class SlowTeardown:
  def __del__(self, sleep=time.sleep):
    sleep(0.3)


def source_graph(buffers):
  graph = pn.Graph("shutdown_source")
  graph.custom_with_role(
      f"videotestsrc name=test_src num-buffers={buffers} pattern=black ! capsfilter "
      "name=test_caps caps=video/x-raw,format=RGB,width=320,height=240", pn.InputRole.Source)
  graph.add(pn.nodes.output("out", pn.OutputOptions.every_frame(5)))
  return graph
"""

_WORKER_IN_RELEASED_CALL = _PRELUDE + """
monitor = pn.TelemetryMonitor()


def worker():
  while True:
    monitor.read()


at_module_teardown("slow_teardown_holder", SlowTeardown())
threading.Thread(target=worker, daemon=True).start()
time.sleep(0.05)
raise RuntimeError("main thread ends")
"""

_WORKER_IN_SOURCE_RUN = _PRELUDE + """
graph = source_graph(-1)
started = threading.Event()


def on_tensor(tensor):
  started.set()
  return True


graph.set_tensor_callback(on_tensor)
at_module_teardown("slow_teardown_holder", SlowTeardown())
threading.Thread(target=graph.run, daemon=True).start()
assert started.wait(60)
raise RuntimeError("main thread ends")
"""

_DROPPING_RUN = _PRELUDE + """
import numpy as np


def image(width, height, frame_id):
  tensor = pn.Tensor.from_numpy(np.full((height, width, 3), frame_id % 256, dtype=np.uint8),
                                copy=True, image_format=pn.PixelFormat.RGB,
                                memory=pn.TensorMemory.CPU)
  sample = pn.Sample()
  sample.kind = pn.SampleKind.Tensor
  sample.tensor = tensor
  sample.frame_id = frame_id
  return sample


options = pn.InputOptions()
options.payload_type = pn.PayloadType.Image
options.format = pn.Format.RGB
options.max_width = 96
options.max_height = 96
options.max_depth = 3
graph = pn.Graph()
graph.add(pn.nodes.input(options))
graph.add(pn.nodes.output(pn.OutputOptions.every_frame(8)))
reported = threading.Event()
run_options = pn.RunOptions()
run_options.preset = pn.RunPreset.Balanced
"""

# The caller sets run_options.on_input_drop between the two parts.
_DROP_WORKER = """
run = graph.build([image(64, 48, 0).tensor], run_options)


def worker():
  # Every size change makes the Run's input worker drop a frame and report it.
  frame_id = 1
  while True:
    for size in ((64, 48), (32, 24)):
      run.push([image(*size, frame_id)])
      frame_id += 1
    while run.pull(0) is not None:
      pass


at_module_teardown("slow_teardown_holder", SlowTeardown())
threading.Thread(target=worker, daemon=True).start()
assert reported.wait(60)
time.sleep(0.2)
raise RuntimeError("main thread ends")
"""

_WORKER_GETS_DROP_REPORTS = _DROPPING_RUN + """
run_options.on_input_drop = lambda info: reported.set()
""" + _DROP_WORKER

# The callback raises, and Python exits while the hook that reports the exception is running.
_WORKER_IN_UNRAISABLE_HOOK = _DROPPING_RUN + """
def report(unraisable, reported=reported.set, sleep=time.sleep):
  reported()
  sleep(0.1)


def on_drop(info):
  raise ValueError("on_input_drop fails")


sys.unraisablehook = report
run_options.on_input_drop = on_drop
""" + _DROP_WORKER

# The worker is a native thread: giving up the GIL destroys its thread state, which runs the
# finalizers of its threading.local values, and Python exits while one of them sleeps.
_WORKER_HAS_A_THREAD_LOCAL_FINALIZER = _DROPPING_RUN + """
local = threading.local()


class PerThread:
  def __del__(self, reported=reported.set, sleep=time.sleep):
    reported()
    sleep(0.1)


def on_drop(info):
  local.value = PerThread()


run_options.on_input_drop = on_drop
""" + _DROP_WORKER

# The finalizer of an object that only the binding references: it sleeps, and Python exits.
_SLOW_FINALIZER = """
reported = threading.Event()


class SlowFinalizer:
  def __del__(self, reported=reported.set, sleep=time.sleep):
    reported()
    sleep(0.1)
"""

_DROP_CALLBACK_RESULT_HAS_A_FINALIZER = _DROPPING_RUN + _SLOW_FINALIZER + """
run_options.on_input_drop = lambda info: SlowFinalizer()
""" + _DROP_WORKER

# The result is not a bool, so the source run ends with TypeError and releases it.
_TENSOR_CALLBACK_RESULT_HAS_A_FINALIZER = _PRELUDE + _SLOW_FINALIZER + """
threading.excepthook = lambda args: None  # a traceback printed while Python exits can abort it
graph = source_graph(-1)
graph.set_tensor_callback(lambda tensor: SlowFinalizer())
at_module_teardown("slow_teardown_holder", SlowTeardown())
threading.Thread(target=graph.run, daemon=True).start()
assert reported.wait(60)
raise RuntimeError("main thread ends")
"""

# A negative stride is refused after the capsule is consumed, so the import releases the array.
_REFUSED_DLPACK_ARRAY_HAS_A_FINALIZER = _PRELUDE + _SLOW_FINALIZER + """
import numpy as np

threading.excepthook = lambda args: None  # a traceback printed while Python exits can abort it


class Array(np.ndarray, SlowFinalizer):
  pass


def worker():
  pn.Tensor.from_dlpack(np.arange(4)[::-1].view(Array).__dlpack__())


at_module_teardown("slow_teardown_holder", SlowTeardown())
threading.Thread(target=worker, daemon=True).start()
assert reported.wait(60)
raise RuntimeError("main thread ends")
"""

_FINALIZER_RUNS_SOURCE_GRAPH = _PRELUDE + """
graph = source_graph(5)
graph.set_tensor_callback(lambda tensor, write=os.write: write(2, b"[callback ran]\\n") > 0)


class RunsAtTeardown:
  def __del__(self, run=graph.run, write=os.write):
    run()
    write(2, b"[run returned]\\n")


at_module_teardown("runs_at_teardown_holder", RunsAtTeardown())
"""


def _run(script):
  # Core sets this in the test process; a child interpreter that inherits it is refused.
  env = dict(os.environ)
  env.pop("GST_PLUGIN_SYSTEM_PATH_1_0", None)
  return subprocess.run([sys.executable, "-c", script], check=False, capture_output=True,
                        text=True, timeout=120, env=env)


@pytest.mark.parametrize(
    "script", [
        _WORKER_IN_RELEASED_CALL, _WORKER_IN_SOURCE_RUN, _WORKER_GETS_DROP_REPORTS,
        _WORKER_IN_UNRAISABLE_HOOK, _WORKER_HAS_A_THREAD_LOCAL_FINALIZER,
        _DROP_CALLBACK_RESULT_HAS_A_FINALIZER, _TENSOR_CALLBACK_RESULT_HAS_A_FINALIZER,
        _REFUSED_DLPACK_ARRAY_HAS_A_FINALIZER
    ],
    ids=[
        "released_call", "source_run_with_tensor_callback", "drop_reports_from_the_input_worker",
        "raising_drop_callback", "thread_local_finalizer", "drop_callback_result_finalizer",
        "tensor_callback_result_finalizer", "refused_dlpack_array_finalizer"
    ])
def test_exit_while_worker_is_in_a_pyneat_call(script):
  result = _run(script)
  assert "RuntimeError: main thread ends" in result.stderr
  assert "terminate called" not in result.stderr
  assert result.returncode == 1, result.stderr


def test_finalizer_can_run_a_source_graph_with_a_tensor_callback():
  result = _run(_FINALIZER_RUNS_SOURCE_GRAPH)
  assert result.stderr.count("[callback ran]") == 5, result.stderr
  assert "[run returned]" in result.stderr
  assert result.returncode == 0, result.stderr
