"""Phase 1 (plan S2/S3/S4): AdvancedExecutionOptions — jargon-free execution surface.

The merge semantics (resolve into legacy fields; explicit false beats truthy default) are
verified at the C++ level (header-only resolve_advanced_execution); these tests cover the Python
binding surface, the S2 "no raw fields on GraphOptions" tiering, and an end-to-end Graph build.
"""

from __future__ import annotations

import pytest

import pyneat


def test_advanced_execution_options_roundtrip():
  ae = pyneat.AdvancedExecutionOptions()
  # Optionals default to unset (None), not a value.
  assert ae.inference_async is None
  assert ae.preprocess_target is None
  ae.preprocess_target = "EV74"
  ae.postprocess_target = "A65"
  ae.preprocess_async = True
  ae.inference_async = False  # explicit false must round-trip as False, not None
  ae.inference_output_buffers = 8
  ae.defer_output_cache_sync = False
  ae.internal_queue_depth = 3
  assert ae.preprocess_target == "EV74"
  assert ae.postprocess_target == "A65"
  assert ae.preprocess_async is True
  assert ae.inference_async is False
  assert ae.inference_output_buffers == 8
  assert ae.defer_output_cache_sync is False
  assert ae.internal_queue_depth == 3
  for field in FIELDS:
    setattr(ae, field, None)
    assert getattr(ae, field) is None, field


def test_prepared_runner_options():
  pr = pyneat.PreparedRunnerOptions()
  pr.mode = "dequant"
  pr.ring_depth = 2
  pr.profile = True
  pr.dequant_flags = "fused,half"
  assert pr.mode == "dequant"
  assert pr.ring_depth == 2
  assert pr.profile is True
  ae = pyneat.AdvancedExecutionOptions()
  ae.prepared_runner = pr
  assert ae.prepared_runner.mode == "dequant"


def _describe_with_prepared_runner(prepared_runner):
  execution = pyneat.AdvancedExecutionOptions()
  execution.prepared_runner = prepared_runner
  options = pyneat.GraphOptions()
  options.advanced_execution = execution
  graph = pyneat.Graph(options=options)
  graph.add(pyneat.nodes.input())
  graph.add(pyneat.nodes.output())
  return graph.describe_backend()


@pytest.mark.parametrize("mode", ["", "passthrough", "off"], ids=lambda mode: mode or "empty")
def test_prepared_runner_defaults_with_an_allowed_mode_build(mode):
  prepared_runner = pyneat.PreparedRunnerOptions()
  prepared_runner.mode = mode
  assert isinstance(_describe_with_prepared_runner(prepared_runner), str)


@pytest.mark.parametrize("field,value", [("dequant_flags", "fused"), ("mode", "dequant")])
def test_prepared_runner_retired_field_fails_the_graph_build(field, value):
  prepared_runner = pyneat.PreparedRunnerOptions()
  setattr(prepared_runner, field, value)
  # Graph construction is inside the check too, since the header comment does not say which call
  # refuses.
  with pytest.raises(pyneat.NeatError):
    _describe_with_prepared_runner(prepared_runner)


def test_graph_options_execution_surface_is_advanced_only():
  go = pyneat.GraphOptions()
  assert hasattr(go, "advanced_execution")
  assert hasattr(go, "verbose")
  go.advanced_execution.inference_async = False
  assert go.advanced_execution.inference_async is False  # nested in-place mutation persists
  # S2: raw legacy execution fields are NOT bound on GraphOptions.
  for raw in ("processcvu", "processmla", "async_queue_depth", "prepared_runner"):
    assert not hasattr(go, raw), raw


def test_model_options_have_advanced_execution():
  assert hasattr(pyneat.ModelOptions(), "advanced_execution")
  assert hasattr(pyneat.ModelRouteOptions(), "advanced_execution")


FIELDS = (
    "preprocess_target",
    "postprocess_target",
    "preprocess_async",
    "inference_async",
    "inference_output_buffers",
    "defer_output_cache_sync",
    "internal_queue_depth",
)


@pytest.mark.parametrize("owner", [pyneat.GraphOptions, pyneat.ModelOptions])
def test_default_advanced_execution_fields_read_none(owner):
  execution = owner().advanced_execution
  for field in FIELDS:
    assert getattr(execution, field) is None, field


def test_graph_builds_with_advanced_execution():
  # End-to-end: the Graph constructor folds advanced_execution into the legacy fields (resolve).
  # This exercises that path without error.
  go = pyneat.GraphOptions()
  go.advanced_execution.preprocess_target = "EV74"
  go.advanced_execution.inference_async = False
  go.advanced_execution.internal_queue_depth = 4
  graph = pyneat.Graph(options=go)
  graph.add(pyneat.nodes.input())
  graph.add(pyneat.nodes.output())
  assert isinstance(graph.describe_backend(), str)


def test_graph_kernel_runner_worker_budget():
  options = pyneat.GraphOptions()
  assert options.kernel_runner_a65_workers == 2
  options.kernel_runner_a65_workers = 1
  assert options.kernel_runner_a65_workers == 1


@pytest.mark.parametrize("field", ["preprocess_target", "postprocess_target"])
def test_unknown_execution_target(field):
  options = pyneat.GraphOptions()
  setattr(options.advanced_execution, field, "EV47")
  with pytest.raises(pyneat.NeatError) as exc:
    pyneat.Graph(options=options)
  assert exc.value.error_code == pyneat.ERROR_OPTION_OUT_OF_RANGE
  assert f"advanced_execution.{field}" in str(exc.value)
  assert "EV47" in str(exc.value)


@pytest.mark.parametrize("target", ["AUTO", "CPU"])
def test_unknown_execution_target_override(monkeypatch, target):
  monkeypatch.setenv("SIMA_PROCESSCVU_RUN_TARGET", "EV47")
  options = pyneat.GraphOptions()
  options.advanced_execution.preprocess_target = target
  with pytest.raises(pyneat.NeatError, match="SIMA_PROCESSCVU_RUN_TARGET") as exc:
    pyneat.Graph(options=options)
  assert exc.value.error_code == pyneat.ERROR_OPTION_OUT_OF_RANGE
