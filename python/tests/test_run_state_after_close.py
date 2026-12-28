"""A built host graph Run reports what it still accepts after close_input() and after close().

While open, bool(run) and can_push() are True, the named endpoints are listed and a frame goes
through. After close_input() can_push() is False, push() returns False and last_error() ends
with "Run::push: input is closed". After close() bool(run), can_push(), can_pull() and running()
are False, the endpoint lists and last_error() are empty, push() is refused with "Run::push:
stream is closed", and a second close() changes nothing.

Needs no model package; the graph runs on the host.
"""
import re

import pytest

import pyneat
from test_graph_last_pipeline import _frame, _named_graph

TIMEOUT_MS = 10000
# The code and type of push refusals are under review (#1701); the reason is the claim here.
STREAM_CLOSED = "Run::push: stream is closed"


def _assert_closed(run):
  assert not run
  assert (run.can_push(), run.can_pull(), run.running()) == (False, False, False)
  assert (run.input_names(), run.output_names(), run.last_error()) == ([], [], "")
  with pytest.raises((RuntimeError, pyneat.NeatError), match=re.escape(STREAM_CLOSED)):
    run.push([_frame()])


def test_run_state_after_close_input_and_close():
  frame = _frame()
  graph = _named_graph()
  run = graph.build([frame])
  try:
    assert run and run.can_push()
    # Named endpoints make this a graph-backed Run, the one the endpoint lists describe.
    assert (run.input_names(), run.output_names()) == (["in"], ["out"])
    assert run.push([frame]) is True
    assert run.pull(TIMEOUT_MS) is not None

    run.close_input()
    assert not run.can_push()
    assert run.push([frame]) is False
    assert run.last_error().endswith("Run::push: input is closed"), run.last_error()
  finally:
    run.close()
  _assert_closed(run)
  run.close()
  _assert_closed(run)
