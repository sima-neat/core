"""Python exits while a thread is inside a PyNeatPCIe call (core#1652). No card needed."""

from __future__ import annotations

import subprocess
import sys

_WORKER_IN_RETRIEVE = """
import sys
import threading
import time
import types

import pyneatpcie as pcie


class SlowTeardown:
  def __del__(self, sleep=time.sleep):
    sleep(0.3)


# Destroyed while Python clears modules, so the worker is still running at that point.
holder = types.ModuleType("slow_teardown_holder")
holder.slow = SlowTeardown()
sys.modules["slow_teardown_holder"] = holder
del holder

runtime = pcie.Runtime()


def worker():
  while True:
    runtime.retrieve(1)


threading.Thread(target=worker, daemon=True).start()
time.sleep(0.05)
raise RuntimeError("main thread ends")
"""


def test_exit_while_worker_is_in_a_released_call():
  result = subprocess.run([sys.executable, "-c", _WORKER_IN_RETRIEVE], check=False,
                          capture_output=True, text=True, timeout=60)
  assert "RuntimeError: main thread ends" in result.stderr
  assert "terminate called" not in result.stderr
  assert result.returncode == 1, result.stderr
