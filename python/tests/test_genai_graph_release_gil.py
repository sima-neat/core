"""Other Python threads keep running while GenAI models load and Graph calls load models."""

from __future__ import annotations

import json
import sys
import threading
import time
from collections.abc import Callable
from pathlib import Path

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
    ticker.join()


@pytest.fixture(scope="module")
def slow_asr_package(tmp_path_factory: pytest.TempPathFactory) -> str:
  """A speech model package whose large config takes a while to read. ASR loads no model until
  its first request, so reading the config is the whole load."""
  root = tmp_path_factory.mktemp("slow_asr")
  (root / "elf_files").mkdir()
  (root / "devkit").mkdir()
  (root / "devkit" / "whisper_config.json").write_text(json.dumps({"pad": "a" * (16 << 20)}))
  return str(root)


def _vision_language_model(model_dir: str, *options: pyneat.GenAIModelOptions) -> None:
  with pytest.raises(RuntimeError, match="not a vision-language model"):
    pyneat.VisionLanguageModel(model_dir, *options)


_GENAI_LOADS: dict[str, Callable[[str], object]] = {
    "VisionLanguageModel": _vision_language_model,
    "VisionLanguageModel-options":
        lambda d: _vision_language_model(d, pyneat.GenAIModelOptions()),
    "GenAIModel": pyneat.GenAIModel,
    "GenAIModel-options": lambda d: pyneat.GenAIModel(d, pyneat.GenAIModelOptions()),
    "GenAIServer.add_model": lambda d: pyneat.GenAIServer().add_model(d),
    "GenAIServer.add_model-name": lambda d: pyneat.GenAIServer().add_model(d, "asr"),
    "GenAIServer.add_model-options":
        lambda d: pyneat.GenAIServer().add_model(d, "asr", pyneat.GenAIModelOptions()),
}


@pytest.mark.parametrize("load", list(_GENAI_LOADS))
def test_genai_model_load_releases_gil(slow_asr_package: str, load: str) -> None:
  assert _ticks_during(lambda: _GENAI_LOADS[load](slow_asr_package)) > 0


def test_graph_validate_releases_gil() -> None:
  # A live source graph waits for its first frames while it is validated.
  graph = pyneat.Graph("release_gil_validate")
  graph.add(
      pyneat.nodes.custom(
          "videotestsrc name=validate_src is-live=true ! capsfilter name=validate_caps "
          "caps=video/x-raw,format=RGB,width=32,height=24,framerate=30/1",
          pyneat.InputRole.Source,
      )
  )
  graph.add(pyneat.nodes.output("output", pyneat.OutputOptions.every_frame(1)))
  assert _ticks_during(graph.validate) > 0


@pytest.mark.parametrize("method", ["describe", "describe_backend", "save"])
def test_graph_describe_releases_gil(tmp_path: Path, method: str) -> None:
  # Describing or saving a graph with a box decode stage loads its model.
  options = pyneat.ModelOptions()
  options.decode_type = pyneat.BoxDecodeType.YoloV8
  model = pyneat.Model(str(model_fixtures.strict_model_tar_path("SIMA_YOLO_TAR")), options)
  graph = pyneat.Graph()
  graph.add(pyneat.nodes.input())
  graph.add(pyneat.groups.mla(model))
  graph.add(pyneat.nodes.sima_box_decode(model, decode_type=pyneat.BoxDecodeType.YoloV8))
  graph.add(pyneat.nodes.output())
  args = [str(tmp_path / "graph.json")] if method == "save" else []
  assert _ticks_during(lambda: getattr(graph, method)(*args)) > 0


def test_graph_load_releases_gil(tmp_path: Path) -> None:
  # Loading a saved graph loads its model again.
  model = pyneat.Model(str(model_fixtures.strict_model_tar_path("SIMA_RESNET50_TAR")))
  path = tmp_path / "classifier.json"
  model.graph().save(str(path))
  assert _ticks_during(lambda: pyneat.Graph.load(str(path))) > 0
