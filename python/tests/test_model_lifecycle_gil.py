"""Other Python threads keep running while a model loads, builds and closes."""

from __future__ import annotations

import io
import sys
import tarfile
import threading
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pyneat
import pytest

import model_fixture_helpers as model_fixtures


def _ticks_during(call: Callable[[], object]) -> int:
  """Count how often a pure-Python thread ran while `call` was in progress."""
  ticks = 0
  stop = threading.Event()
  started = threading.Event()

  def tick() -> None:
    nonlocal ticks
    while not stop.is_set():
      ticks += 1
      started.set()
      time.sleep(0.001)

  ticker = threading.Thread(target=tick)
  switch_interval = sys.getswitchinterval()
  ticker.start()
  assert started.wait(5)
  # The ticker can now only run when the main thread gives up the GIL itself.
  sys.setswitchinterval(60)
  try:
    before = ticks
    call()
    return ticks - before
  finally:
    sys.setswitchinterval(switch_interval)
    stop.set()
    ticker.join(5)


def _image_run() -> pyneat.Run:
  options = pyneat.InputOptions()
  options.payload_type = pyneat.PayloadType.Image
  options.format = pyneat.Format.RGB
  options.width = options.max_width = 32
  options.height = options.max_height = 24
  options.depth = options.max_depth = 3

  source = pyneat.Graph("input")
  source.add(pyneat.nodes.input("input", options))
  sink = pyneat.Graph("output")
  sink.add(pyneat.nodes.output("output", pyneat.OutputOptions.every_frame(1)))
  graph = pyneat.Graph("lifecycle_gil")
  graph.connect(source, sink)
  return graph.build(pyneat.RunOptions())


def _run_together(calls: list[Callable[[], None]]) -> None:
  ready = threading.Barrier(len(calls))
  errors: list[BaseException] = []

  def work(call: Callable[[], None]) -> None:
    try:
      ready.wait(10)
      call()
    except BaseException as error:
      errors.append(error)

  threads = [threading.Thread(target=work, args=(call,)) for call in calls]
  for thread in threads:
    thread.start()
  for thread in threads:
    thread.join(60)
  assert not any(thread.is_alive() for thread in threads)
  assert not errors, errors


@pytest.mark.parametrize("with_options", [False, True])
def test_model_load_releases_gil(tmp_path: Path, with_options: bool) -> None:
  # No manifest, so loading fails after the archive was read: no model fixture needed.
  archive = tmp_path / "no_manifest_mpk.tar.gz"
  payload = bytes(64 * 1024 * 1024)
  with tarfile.open(archive, "w:gz", compresslevel=1) as tar:
    member = tarfile.TarInfo("share/payload.bin")
    member.size = len(payload)
    tar.addfile(member, io.BytesIO(payload))
  args = (archive, pyneat.ModelOptions()) if with_options else (archive,)

  def load() -> None:
    with pytest.raises(Exception):
      pyneat.Model(*args)

  assert _ticks_during(load) > 0


@pytest.mark.parametrize("method", ["stop", "close"])
def test_run_teardown_releases_gil(method: str) -> None:
  run = _image_run()
  try:
    assert _ticks_during(getattr(run, method)) > 0
  finally:
    run.close()


def test_run_close_from_two_threads() -> None:
  for _ in range(10):
    run = _image_run()
    _run_together([run.close, run.close])
    assert not run.running()


def _resnet() -> tuple[pyneat.Model, pyneat.Tensor]:
  options = pyneat.ModelOptions()
  options.preprocess.kind = pyneat.InputKind.Tensor
  model = pyneat.Model(model_fixtures.strict_model_tar_path("SIMA_RESNET50_TAR"), options)
  frame = pyneat.Tensor.from_numpy(np.zeros((1, 224, 224, 3), dtype=np.float32), copy=True)
  return model, frame


def test_model_build_and_close_release_gil() -> None:
  model, frame = _resnet()
  builds = {
      "build()": lambda: model.build(),
      "build_with_route_options()": lambda: model.build_with_route_options(
          pyneat.ModelRouteOptions()
      ),
      "build(input)": lambda: model.build([frame]),
  }
  for name, build in builds.items():
    runners = []
    assert _ticks_during(lambda: runners.append(build())) > 0, name
    assert _ticks_during(runners[0].close) > 0, f"close() after {name}"


def test_one_model_builds_from_two_threads() -> None:
  model, frame = _resnet()

  def build_run_close() -> None:
    runner = model.build()
    try:
      outputs = runner.run([frame], timeout_ms=30000)
      assert [output.to_numpy(copy=True).shape for output in outputs] == [(1, 1000)]
    finally:
      runner.close()

  _run_together([build_run_close, build_run_close])
