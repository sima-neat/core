"""Retired PreparedRunnerOptions values fail when a Graph is built, and defaults build.

The PreparedRunnerOptions comment in GraphOptions.h says to leave the fields at their defaults,
that empty, "passthrough" and "off" modes select no legacy behavior, and that requests for retired
modes or tuning fail during graph construction. The dequant_flags comment says nonempty values are
rejected at graph build. Each case sets the options through GraphOptions.advanced_execution and
asks an Input -> Output Graph for its backend description. The accepting cases set every field to
its default with each allowed mode. The refusing cases move mode or dequant_flags away from its
default. ring_depth and profile are not named in the comment and have no refusing case.

Needs no fixtures.
"""

import pytest

import pyneat as pn

ACCEPTED_MODES = ("", "passthrough", "off")
DEFAULT_RING_DEPTH = 0
DEFAULT_PROFILE = False
DEFAULT_DEQUANT_FLAGS = ""

REFUSED_VALUES = {
    "mode": "dequant",
    "dequant_flags": "fused",
}


def _describe_with(prepared_runner):
  execution = pn.AdvancedExecutionOptions()
  execution.prepared_runner = prepared_runner
  options = pn.GraphOptions()
  options.advanced_execution = execution
  graph = pn.Graph(options=options)
  graph.add(pn.nodes.input())
  graph.add(pn.nodes.output())
  return graph.describe_backend()


@pytest.mark.parametrize("mode", ACCEPTED_MODES, ids=lambda mode: mode or "empty")
def test_default_fields_with_an_allowed_mode_build(mode):
  prepared_runner = pn.PreparedRunnerOptions()
  prepared_runner.mode = mode
  prepared_runner.ring_depth = DEFAULT_RING_DEPTH
  prepared_runner.profile = DEFAULT_PROFILE
  prepared_runner.dequant_flags = DEFAULT_DEQUANT_FLAGS
  assert isinstance(_describe_with(prepared_runner), str)


@pytest.mark.parametrize("field", sorted(REFUSED_VALUES))
def test_one_retired_field_fails_the_graph_build(field):
  prepared_runner = pn.PreparedRunnerOptions()
  setattr(prepared_runner, field, REFUSED_VALUES[field])
  # Graph construction and the description are both inside the check, since the header comment
  # does not say which of them refuses.
  with pytest.raises(pn.NeatError):
    _describe_with(prepared_runner)
