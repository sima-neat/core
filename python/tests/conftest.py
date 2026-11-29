"""Shared pytest configuration for installed pyneat tests."""

import os
from pathlib import Path

import pytest


# The Python runtime tests exercise the actual runner outputs explicitly.  The
# hidden build-time startup preflight does an extra push/pull before each run,
# which can exhaust or time out on the DevKit's finite EV/MLA channels when the
# full installed suite is run as one pytest process.  Keep the functional checks
# deterministic by default while preserving an opt-in escape hatch for focused
# preflight debugging.
os.environ.setdefault("SIMA_INPUTSTREAM_PREFLIGHT_RUN", "0")

# Kernels loads every SIMA_KERNEL_PATH provider on its registry's first use,
# before a test loads its own. Drop an ambient search path before any test can
# import pyneat, so provider tests see only the providers they load.
os.environ.pop("SIMA_KERNEL_PATH", None)


@pytest.fixture
def kernels_provider():
  """Path of a provider library of the loaded kernels build, by file name."""
  import pyneat

  return lambda file: str(Path(pyneat.kernel_provider_directory()) / file)
