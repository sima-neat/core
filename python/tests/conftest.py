"""Shared pytest configuration for installed pyneat tests."""

import os
import subprocess
import sys

import pytest


# The Python runtime tests exercise the actual runner outputs explicitly.  The
# hidden build-time startup preflight does an extra push/pull before each run,
# which can exhaust or time out on the DevKit's finite EV/MLA channels when the
# full installed suite is run as one pytest process.  Keep the functional checks
# deterministic by default while preserving an opt-in escape hatch for focused
# preflight debugging.
os.environ.setdefault("SIMA_INPUTSTREAM_PREFLIGHT_RUN", "0")


# A process runs on one backend, and this one keeps the default. A test marked `gstreamer` has a
# subject that GStreamer alone has (launch strings, custom fragments), so it runs in a process of
# its own on that backend.
def pytest_configure(config):
  config.addinivalue_line(
      "markers", "gstreamer: tests GStreamer itself; runs in a child process on that backend")
  if os.environ.get("SIMA_TEST_BACKEND") == "gstreamer":
    import pyneat
    pyneat.set_backend(pyneat.RunBackend.GStreamer)


@pytest.hookimpl(tryfirst=True)
def pytest_pyfunc_call(pyfuncitem):
  if pyfuncitem.get_closest_marker("gstreamer") is None:
    return None
  import pyneat
  if pyneat.backend() == pyneat.RunBackend.GStreamer:
    return None
  child = subprocess.run(
      [sys.executable, "-m", "pytest", "-q", "-rs", "-p", "no:cacheprovider",
       f"{pyfuncitem.path}::{pyfuncitem.name}"],
      env={**os.environ, "SIMA_TEST_BACKEND": "gstreamer"},
      capture_output=True, text=True, timeout=300)
  if child.returncode == 0 and "1 skipped" in child.stdout:
    pytest.skip(child.stdout)
  assert child.returncode == 0 and "1 passed" in child.stdout, child.stdout + child.stderr
  return True
