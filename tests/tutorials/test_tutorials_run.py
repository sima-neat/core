"""Smoke test: each CTest-enabled Python tutorial exits 0.

Requires these env vars to actually exercise the tutorials (skipped otherwise):
  SIMA_NEAT_TUTORIAL_MODEL_RESNET=/path/to/resnet_50.tar.gz
  SIMA_NEAT_TUTORIAL_MODEL_YOLO=/path/to/yolo_v8s.tar.gz
"""
from __future__ import annotations

import importlib.util
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest


REPO_ROOT = Path(__file__).resolve().parents[2]
TUTORIALS_ROOT = REPO_ROOT / "tutorials"
TIMEOUT_SEC = int(os.environ.get("SIMA_TUTORIAL_TIMEOUT_SEC", "180"))
REQUIRE_RUNTIME = os.environ.get("SIMA_NEAT_TUTORIAL_REQUIRE_RUNTIME") == "1"

MODEL_RESNET = os.environ.get("SIMA_NEAT_TUTORIAL_MODEL_RESNET")
MODEL_YOLO = os.environ.get("SIMA_NEAT_TUTORIAL_MODEL_YOLO")
PYNEAT_AVAILABLE = importlib.util.find_spec("pyneat") is not None

MODEL_ENV_BY_NAME = {
    "resnet_50": "SIMA_NEAT_TUTORIAL_MODEL_RESNET",
    "yolo_v8s": "SIMA_NEAT_TUTORIAL_MODEL_YOLO",
}
MODEL_PATH_BY_NAME = {
    "resnet_50": MODEL_RESNET,
    "yolo_v8s": MODEL_YOLO,
}
RTSP_URL = os.environ.get("SIMANEAT_TEST_RTSP_H264_URL")
if not RTSP_URL:
  rtsp_urls = os.environ.get("SIMANEAT_TEST_RTSP_H264_URLS", "")
  RTSP_URL = re.split(r"[ ,;]+", rtsp_urls.strip(), maxsplit=1)[0] if rtsp_urls.strip() else None
SMOKE_ARGS_BY_CHAPTER = {
    "003": ["--samples", "10"],
}
# Further runs of a chapter with other arguments; the lossy policies have their own checks.
EXTRA_RUN_ARGS_BY_CHAPTER = {
    "016": [["--drop", "incoming"], ["--drop", "latest"]],
}
EXTRA_RUNTIME_CHAPTERS = {"018"}


def _chapter_id(folder: str) -> str:
  return folder[:3]


def _tutorial_script_path(folder: Path) -> Path:
  return folder / f"{folder.name[4:]}.py"


def _tutorial_py_files() -> list[tuple[str, Path]]:
  out: list[tuple[str, Path]] = []
  for d in sorted(TUTORIALS_ROOT.glob("[0-9][0-9][0-9]_*/")):
    py = _tutorial_script_path(d)
    if py.exists():
      out.append((d.name, py))
  return out


def _ctested_tutorial_py_files() -> list[tuple[str, Path]]:
  ctested_chapters = _ctested_chapters()
  return [
      (folder, path)
      for folder, path in _tutorial_py_files()
      if _chapter_id(folder) in ctested_chapters or _chapter_id(folder) in EXTRA_RUNTIME_CHAPTERS
  ]


def _ctested_tutorial_runs() -> list:
  runs = []
  for folder, py_path in _ctested_tutorial_py_files():
    runs.append(pytest.param(folder, py_path, [], id=f"{folder}-{py_path.name}"))
    for args in EXTRA_RUN_ARGS_BY_CHAPTER.get(_chapter_id(folder), []):
      run_id = "-".join([folder, py_path.name, *(a.lstrip("-") for a in args)])
      runs.append(pytest.param(folder, py_path, args, id=run_id))
  return runs


def _skip_or_fail(reason: str) -> None:
  if REQUIRE_RUNTIME:
    pytest.fail(reason)
  pytest.skip(reason)


def _readme_models() -> dict[str, str]:
  models: dict[str, str] = {}
  for d in sorted(TUTORIALS_ROOT.glob("[0-9][0-9][0-9]_*/")):
    readme = d / "README.md"
    if not readme.exists():
      continue
    match = re.search(r"^\|\s*Model\s*\|\s*([^|]+?)\s*\|", readme.read_text(), re.MULTILINE)
    assert match, f"{readme} does not declare '| Model | ... |' metadata"
    models[_chapter_id(d.name)] = match.group(1).strip()
  return models


def _cmake_tutorial_blocks() -> dict[str, str]:
  cmake = (TUTORIALS_ROOT / "CMakeLists.txt").read_text()
  return {
      match.group(1): match.group(0)
      for match in re.finditer(
          r"add_tutorial\(\s*tutorial_(\d{3})_[^\s]+\s+.*?\)(?=\n\n|$)",
          cmake,
          re.DOTALL,
      )
  }


def _ctested_chapters() -> set[str]:
  return {
      chapter
      for chapter, block in _cmake_tutorial_blocks().items()
      if not re.search(r"^\s*NO_TEST\b", block, re.MULTILINE)
  }


def _cmake_models() -> dict[str, str]:
  models: dict[str, str] = {}
  for chapter, block in _cmake_tutorial_blocks().items():
    model_match = re.search(r"^\s*MODEL\s+([^\s)]+)", block, re.MULTILINE)
    if model_match:
      models[chapter] = model_match.group(1)
  return models


def test_tutorial_model_metadata_matches_cmake_and_smoke_selection() -> None:
  readme_models = _readme_models()
  cmake_models = _cmake_models()
  ctested_chapters = _ctested_chapters()

  for chapter, model in readme_models.items():
    if model == "None":
      assert chapter not in cmake_models, (
          f"chapter {chapter} has README Model None but CMake MODEL "
          f"{cmake_models[chapter]}"
      )
      continue

    if chapter not in ctested_chapters:
      continue

    assert model in MODEL_ENV_BY_NAME, (
        f"chapter {chapter} uses CTest model {model}, but the Python smoke "
        "test has no model env mapping"
    )
    assert cmake_models.get(chapter) == model, (
        f"chapter {chapter} README Model {model} does not match "
        f"CMake MODEL {cmake_models.get(chapter)}"
    )


_STEP_ANCHOR_RE = re.compile(r"\{#step-([a-z0-9][a-z0-9_-]*)\}")
_STEP_MARKER_RE = re.compile(r"^\s*(?://|#)\s*STEP\s+([a-z0-9][a-z0-9_-]*)\s*$", re.MULTILINE)
_STEP_END_RE = re.compile(r"^\s*(?://|#)\s*END STEP(?:\s+[a-z0-9_-]+)?\s*$", re.MULTILINE)


def _walkthrough_step_names(readme_text: str) -> list[str]:
  """The {#step:<name>} anchors declared in a README's Walkthrough section."""
  return _STEP_ANCHOR_RE.findall(readme_text)


def test_walkthrough_segments_pair_across_languages() -> None:
  """For every tutorial with a `## Walkthrough`, each `{#step:<name>}` prose
  anchor must have a matching `STEP <name>` region in BOTH the .cpp and .py,
  with balanced END markers and no duplicate names. Comment-only markers, so
  this never affects whether the program runs."""
  for d in sorted(TUTORIALS_ROOT.glob("[0-9][0-9][0-9]_*/")):
    readme = d / "README.md"
    if not readme.exists():
      continue
    readme_text = readme.read_text()
    if not re.search(r"^##\s+Walkthrough\s*$", readme_text, re.MULTILINE):
      continue

    anchors = _walkthrough_step_names(readme_text)
    assert anchors, f"{readme} has a Walkthrough but no {{#step:<name>}} anchors"

    for src in (next(d.glob("*.cpp"), None), _tutorial_script_path(d)):
      assert src is not None, f"{d.name}: missing a .cpp/.py source"
      assert src.exists(), f"{d.name}: missing source {src}"
      text = src.read_text()
      starts = _STEP_MARKER_RE.findall(text)
      assert len(starts) == len(set(starts)), (
          f"{src}: duplicate STEP names {sorted(set(s for s in starts if starts.count(s) > 1))}"
      )
      assert len(starts) == len(_STEP_END_RE.findall(text)), (
          f"{src}: unbalanced STEP / END STEP markers"
      )
      missing = [name for name in anchors if name not in set(starts)]
      assert not missing, (
          f"{src}: walkthrough steps {missing} have no matching STEP marker"
      )


def test_walkthrough_002_python_pull_reads_tensor_set() -> None:
  """Tutorial 002 pulls a tensor set, whose `sample.tensor` is None, so the
  Python pull-results prose must use `sample.tensors[0]` like the script's
  `first_tensor` (core#1859). The tutorial generator keeps the translations'
  code spans identical to these."""
  folder = TUTORIALS_ROOT / "002_run_inference_async"
  assert "return sample.tensors[0]" in _tutorial_script_path(folder).read_text()

  readme_text = (folder / "README.md").read_text()
  step = re.search(
      r"\{#step-pull-results\}(.*?)(?=^#{2,3} )", readme_text, re.DOTALL | re.MULTILINE
  )
  assert step, "002 README has no {#step-pull-results} section"
  python = re.search(
      r"^\*\*Python:\*\*(.*?)(?=\n\s*\n|\Z)", step.group(1), re.DOTALL | re.MULTILINE
  )
  assert python, "002 pull-results step has no **Python:** paragraph"
  paragraph = python.group(1)
  assert not re.search(r"\bsample\.tensor\.", paragraph), paragraph
  assert "sample.tensors[0].to_numpy()" in re.findall(r"`([^`]+)`", paragraph), paragraph


def test_ctested_python_usage_comments_use_current_script_names() -> None:
  ctested_chapters = _ctested_chapters()
  for _, py_path in _tutorial_py_files():
    if _chapter_id(py_path.parent.name) not in ctested_chapters:
      continue
    match = re.search(r"^\s*python3\s+([^\s]+)", py_path.read_text(), re.MULTILINE)
    assert match, f"{py_path} does not include a python3 usage line"
    assert match.group(1) == py_path.name, (
        f"{py_path} usage references {match.group(1)}, expected {py_path.name}"
    )


@pytest.mark.parametrize("folder,py_path,extra_args", _ctested_tutorial_runs())
def test_tutorial_runs(folder: str, py_path: Path, extra_args: list[str]) -> None:
  tid = _chapter_id(folder)
  model_name = _cmake_models().get(tid)
  needs_model = model_name is not None
  model_path = MODEL_PATH_BY_NAME.get(model_name) if needs_model else None

  if not PYNEAT_AVAILABLE:
    _skip_or_fail("pyneat is not importable in this Python environment")
  if needs_model and model_name not in MODEL_ENV_BY_NAME:
    _skip_or_fail(f"{folder} uses unsupported smoke-test model {model_name}")
  if needs_model and not model_path:
    _skip_or_fail(f"set {MODEL_ENV_BY_NAME[model_name]} to run {folder}")
  if tid == "018" and not RTSP_URL:
    _skip_or_fail("set SIMANEAT_TEST_RTSP_H264_URL or SIMANEAT_TEST_RTSP_H264_URLS to run 018")

  cmd = [sys.executable, str(py_path)]
  if model_path:
    cmd += ["--model", model_path]
  if tid == "018":
    cmd += ["--url", RTSP_URL, "--frames", "10"]
  cmd += SMOKE_ARGS_BY_CHAPTER.get(tid, []) + extra_args

  r = subprocess.run(
      cmd,
      cwd=str(REPO_ROOT),
      capture_output=True,
      text=True,
      timeout=TIMEOUT_SEC,
  )
  assert r.returncode == 0, (
      f"{folder} exited {r.returncode}\n"
      f"--- STDOUT ---\n{r.stdout}\n"
      f"--- STDERR ---\n{r.stderr}"
  )
  if tid == "018":
    assert "rtsp_timeout" not in r.stdout, (
        f"{folder} timed out while pulling RTSP frames\n"
        f"--- STDOUT ---\n{r.stdout}\n"
        f"--- STDERR ---\n{r.stderr}"
    )
    shape_count = len(re.findall(r"^frame=\d+ shape=", r.stdout, re.MULTILINE))
    assert shape_count == 10, (
        f"{folder} expected 10 decoded frames, got {shape_count}\n"
        f"--- STDOUT ---\n{r.stdout}\n"
        f"--- STDERR ---\n{r.stderr}"
    )
  if tid == "007":
    # The fallback for raw heads also exits 0; the smoke model must reach the BBOX count check.
    assert re.search(r"^detections=\d+$", r.stdout, re.MULTILINE), r.stdout
  elif tid == "012":
    lines = r.stdout.splitlines()
    assert not any(line.startswith("validate_error_code=") for line in lines), r.stdout
    assert "inputs_enqueued=1 outputs_pulled=1" in lines, r.stdout
    assert any(re.fullmatch(r"measure_text_size=[1-9][0-9]*", line) for line in lines), r.stdout
  elif tid == "015":
    lines = r.stdout.splitlines()
    assert "received=32 fields=2" in lines, r.stdout
    assert "[OK] 015_run_multiple_streams" in lines, r.stdout


def _load_tutorial_015():
  if not PYNEAT_AVAILABLE:
    _skip_or_fail("pyneat is not importable in this Python environment")
  script = _tutorial_script_path(TUTORIALS_ROOT / "015_run_multiple_streams")
  spec = importlib.util.spec_from_file_location("tutorial_015_run_multiple_streams", script)
  assert spec is not None and spec.loader is not None
  tutorial = importlib.util.module_from_spec(spec)
  spec.loader.exec_module(tutorial)
  return script, tutorial


@pytest.mark.parametrize(
    "stream_id,frame_id",
    [("0", 1), ("wrong-stream", 0)],
    ids=["frame", "stream"],
)
def test_015_rejects_wrong_identity(
    stream_id: str,
    frame_id: int,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
  script, tutorial = _load_tutorial_015()
  make_rgb_sample = tutorial.make_rgb_sample

  # Misstamp both inputs so the join still succeeds and the tutorial must reject the result.
  def make_wrong_sample(_stream_id: str, _frame_id: int):
    return make_rgb_sample(stream_id, frame_id)

  monkeypatch.setattr(tutorial, "make_rgb_sample", make_wrong_sample)
  diagnostic = (
      "combined: expected stream_id=0 frame_id=0, "
      f"got stream_id={stream_id} frame_id={frame_id}"
  )
  with pytest.raises(RuntimeError, match=re.escape(diagnostic)):
    tutorial.main([str(script), "--streams", "1", "--frames", "1"])
  assert "[OK]" not in capsys.readouterr().out


@pytest.mark.parametrize("field", [0, 1])
def test_015_rejects_wrong_bundle_field(
    field: int,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
  script, tutorial = _load_tutorial_015()
  combine = tutorial.pyneat.graphs.combine

  # Keep the bundle header right and restamp one field, so only that field's check can fail.
  class WrongFieldRun:
    def __init__(self, run) -> None:
      self._run = run

    def __getattr__(self, name: str):
      return getattr(self._run, name)

    def pull(self, *args):
      bundle = self._run.pull(*args)
      fields = bundle.fields
      fields[field].stream_id = "wrong-stream"
      bundle.fields = fields
      return bundle

  class WrongFieldGraph:
    def __init__(self, graph) -> None:
      self._graph = graph

    def build(self):
      return WrongFieldRun(self._graph.build())

  monkeypatch.setattr(
      tutorial.pyneat.graphs, "combine", lambda *args: WrongFieldGraph(combine(*args))
  )
  diagnostic = (
      f"combined.fields[{field}]: expected stream_id=0 frame_id=0, "
      "got stream_id=wrong-stream frame_id=0"
  )
  with pytest.raises(RuntimeError, match=re.escape(diagnostic)):
    tutorial.main([str(script), "--streams", "1", "--frames", "1"])
  assert "[OK]" not in capsys.readouterr().out


@pytest.mark.parametrize("option", ["--streams", "--frames"])
def test_015_rejects_non_positive_counts(option: str, capsys: pytest.CaptureFixture[str]) -> None:
  script, tutorial = _load_tutorial_015()
  with pytest.raises(RuntimeError, match="both must be positive"):
    tutorial.main([str(script), option, "0"])
  assert "[OK]" not in capsys.readouterr().out
