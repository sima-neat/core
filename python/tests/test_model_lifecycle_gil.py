"""Other Python threads keep running while a model loads, builds and closes."""

from __future__ import annotations

import io
import os
import socket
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

  ticker = threading.Thread(target=tick, daemon=True)
  switch_interval = sys.getswitchinterval()
  ticker.start()
  try:
    assert started.wait(5)
    # The ticker can now only run when the main thread gives up the GIL itself.
    sys.setswitchinterval(60)
    # A ticker already waiting for the GIL still uses the old interval, so wait until it has run.
    seen = ticks
    while ticks == seen:
      time.sleep(0.001)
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


def _source_run(tail: str = "") -> pyneat.Run:
  graph = pyneat.Graph("lifecycle_gil_source")
  graph.add(
      pyneat.nodes.custom(
          "videotestsrc is-live=true ! video/x-raw,format=RGB,width=32,height=24,framerate=30/1"
          + tail,
          pyneat.InputRole.Source,
      )
  )
  graph.add(pyneat.nodes.output("output", pyneat.OutputOptions.every_frame(1)))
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
  # Teardown waits for the frame inside identity, so it always lasts long enough to see a tick.
  run = _source_run(" ! identity sleep-time=100000")
  try:
    assert run.pull(5000) is not None
    assert _ticks_during(getattr(run, method)) > 0
  finally:
    run.close()


@pytest.mark.parametrize("owner", ["Run", "ModelRunner"])
@pytest.mark.parametrize("form", ["options", "include_plugin_latency"])
def test_lttng_measurement_releases_gil(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, form: str, owner: str
) -> None:
  # Slow stand-ins for the lttng and babeltrace2 commands that LTTng tracing runs.
  for name in ("lttng", "babeltrace2"):
    tool = tmp_path / name
    tool.write_text("#!/bin/sh\nsleep 0.05\n")
    tool.chmod(0o755)
  monkeypatch.setenv("PATH", f"{tmp_path}{os.pathsep}{os.environ['PATH']}")
  options = pyneat.MeasureOptions()
  options.include_message_latency = True
  run = _source_run() if owner == "Run" else _resnet()[0].build()
  start = {
      "options": lambda: run.start_measurement(options),
      "include_plugin_latency": lambda: run.start_measurement(True),
  }[form]
  scopes: list[pyneat.MeasureScope] = []
  try:
    assert _ticks_during(lambda: scopes.append(start())) > 0
    assert _ticks_during(scopes[0].stop) > 0
  finally:
    for scope in scopes:
      if not scope.stopped():
        scope.stop()
    run.close()


@pytest.mark.parametrize("make_run", [_image_run, _source_run])
@pytest.mark.parametrize("other", ["stop", "close"])
def test_run_close_from_two_threads(make_run: Callable[[], pyneat.Run], other: str) -> None:
  for _ in range(10):
    run = make_run()
    _run_together([run.close, getattr(run, other)])
    run.close()
    assert not run.running()


def test_every_close_returns_with_the_source_released() -> None:
  # The UDP port stands for a camera: only one owner at a time.
  with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
    probe.bind(("0.0.0.0", 0))
    port = probe.getsockname()[1]
  stop = threading.Event()

  def send() -> None:
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sender:
      while not stop.wait(0.01):
        sender.sendto(bytes(32 * 24 * 3), ("127.0.0.1", port))

  def open_run() -> pyneat.Run:
    graph = pyneat.Graph("lifecycle_gil_udp")
    graph.add(
        pyneat.nodes.custom(
            f"udpsrc port={port} reuse=false do-timestamp=true "
            'caps="video/x-raw,format=RGB,width=32,height=24,framerate=30/1"',
            pyneat.InputRole.Source,
        )
    )
    graph.add(pyneat.nodes.output("output", pyneat.OutputOptions.every_frame(1)))
    return graph.build(pyneat.RunOptions())

  sender = threading.Thread(target=send)
  sender.start()
  try:
    for _ in range(5):
      run = open_run()
      in_turn = threading.Lock()

      def close_and_claim() -> None:
        run.close()
        with in_turn, socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as claim:
          claim.bind(("0.0.0.0", port))

      _run_together([close_and_claim, close_and_claim])
  finally:
    stop.set()
    sender.join(5)


def _resnet() -> tuple[pyneat.Model, pyneat.Tensor]:
  options = pyneat.ModelOptions()
  options.preprocess.kind = pyneat.InputKind.Tensor
  model = pyneat.Model(model_fixtures.strict_model_tar_path("SIMA_RESNET50_TAR"), options)
  frame = pyneat.Tensor.from_numpy(np.zeros((1, 224, 224, 3), dtype=np.float32), copy=True)
  return model, frame


@pytest.mark.parametrize("form", ["build()", "build_with_route_options()", "build(input)"])
def test_model_build_and_close_release_gil(form: str) -> None:
  model, frame = _resnet()
  build = {
      "build()": lambda: model.build(),
      "build_with_route_options()": lambda: model.build_with_route_options(
          pyneat.ModelRouteOptions()
      ),
      "build(input)": lambda: model.build([frame]),
  }[form]
  runners: list[pyneat.ModelRunner] = []
  ticks = {"build": _ticks_during(lambda: runners.append(build()))}
  # Both counts are checked only after the close, so a failure never leaves the runner open.
  ticks["close"] = _ticks_during(runners[0].close)
  assert all(ticks.values()), ticks


@pytest.mark.parametrize(
    "call",
    ["preprocess()", "inference()", "postprocess()", "graph()", "fragment(Inference)"],
)
def test_model_stage_graphs_release_gil(call: str) -> None:
  # A fresh model, so the call also builds the execution plan, the slow part.
  model, _ = _resnet()
  stage = {
      "preprocess()": model.preprocess,
      "inference()": model.inference,
      "postprocess()": model.postprocess,
      "graph()": model.graph,
      "fragment(Inference)": lambda: model.fragment(pyneat.ModelStage.Inference),
  }[call]
  assert _ticks_during(stage)


def _yolo() -> pyneat.Model:
  options = pyneat.ModelOptions()
  options.preprocess.kind = pyneat.InputKind.Image
  options.preprocess.enable = pyneat.AutoFlag.On
  options.decode_type = pyneat.BoxDecodeType.YoloV8  # So the route includes the BoxDecode stage.
  return pyneat.Model(model_fixtures.strict_model_tar_path("SIMA_YOLO_TAR"), options)


@pytest.mark.parametrize(
    "call",
    [
        "Graph.add(model)",
        "Graph.connect(node, model)",
        "groups.mla(model)",
        "PreprocOptions(model)",
        "nodes.sima_box_decode(model)",
    ],
)
def test_calls_that_take_a_model_release_gil(call: str) -> None:
  # A fresh model, so the call also builds the execution plan, the slow part.
  model = _yolo()
  graph = pyneat.Graph()
  run = {
      "Graph.add(model)": lambda: graph.add(model),
      "Graph.connect(node, model)": lambda: graph.connect(
          pyneat.nodes.input(model.input_appsrc_options(False)), model
      ),
      "groups.mla(model)": lambda: pyneat.groups.mla(model),
      "PreprocOptions(model)": lambda: pyneat.PreprocOptions(model),
      "nodes.sima_box_decode(model)": lambda: pyneat.nodes.sima_box_decode(
          model, decode_type=pyneat.BoxDecodeType.YoloV8
      ),
  }[call]
  assert _ticks_during(run)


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
