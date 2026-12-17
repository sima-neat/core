"""Graph.connect refuses endpoints it cannot resolve and names the endpoints it has.

On a Graph with Input "in" and Output "out", an unknown source or destination name raises
RuntimeError naming the missing endpoint and listing the available inputs and outputs. A blank
name raises "endpoint name must not be empty", connecting names in an empty Graph raises "cannot
resolve endpoints in an empty Graph", and an empty source fragment raises "cannot connect empty
Graph fragments". Each refusal comes before connect adds a vertex or an edge. The Graph with "in"
and "out" still lists both after every case run on it. Rollback after a fragment import is not
covered.

Needs no fixtures; nothing is built.
"""
import re

import pytest

import pyneat as pn


def _host_graph():
  graph = pn.Graph()
  graph.add(pn.nodes.input("in"))
  graph.add(pn.nodes.output("out"))
  return graph


def _sink():
  sink = pn.Graph()
  sink.add(pn.nodes.output("sink"))
  return sink


def test_graph_connect_names_unresolved_endpoints():
  graph = _host_graph()
  available = "; available inputs: in; available outputs: out"
  cases = [
      (lambda: graph.connect("nope", "out"), "missing source endpoint 'nope'" + available),
      (lambda: graph.connect("in", "nope"), "missing destination endpoint 'nope'" + available),
      (lambda: graph.connect("  ", "out"), "endpoint name must not be empty"),
      (lambda: graph.connect("in", ""), "endpoint name must not be empty"),
      (lambda: graph.connect(pn.Graph(), _sink()), "cannot connect empty Graph fragments"),
  ]
  for call, reason in cases:
    with pytest.raises(RuntimeError, match=f"^{re.escape('Graph::connect: ' + reason)}$"):
      call()
    assert graph.inputs() == ["in"]
    assert graph.outputs() == ["out"]


def test_graph_connect_refuses_names_in_an_empty_graph():
  message = "Graph::connect: cannot resolve endpoints in an empty Graph"
  with pytest.raises(RuntimeError, match=f"^{re.escape(message)}$"):
    pn.Graph().connect("in", "out")
