"""QueueOptions reach the queue element of a Queue node, and a max_buffers below 1 is refused.

A set max_buffers n gives max-size-buffers=n with max-size-bytes=0 and max-size-time=0, and an
unset one adds no limit. KeepLatest gives leaky=downstream and DropIncoming gives leaky=upstream;
Block and Auto add no leaky property. Every limit is checked with every policy, and every
policy is accepted. nodes.queue() without options gives the same bare queue as QueueOptions().
nodes.queue raises ValueError for max_buffers 0 or -1.

Needs no fixtures.
"""
import pytest

import pyneat as pn
from test_metadata_sender_refusals import _exactly

SOURCE = ("videotestsrc num-buffers=1 is-live=false ! "
          "video/x-raw,format=RGB,width=16,height=16,framerate=1/1")
# A Graph with an empty suffix gets a per-process counter instead, which would change the name.
SUFFIX = "_queue_test"
# The source is node 0, which makes the queue node 1.
BARE_QUEUE = ["queue", f"name=n1_queue{SUFFIX}"]
ACCEPTED_MAX_BUFFERS = [None, 1, 3]
REFUSED_MAX_BUFFERS = [0, -1]
LEAKY = {
    pn.OverflowPolicy.Block: [],
    pn.OverflowPolicy.Auto: [],
    pn.OverflowPolicy.KeepLatest: ["leaky=downstream"],
    pn.OverflowPolicy.DropIncoming: ["leaky=upstream"],
}
NOT_POSITIVE = "QueueOptions.max_buffers must be positive when set"


def _options(max_buffers, policy):
  options = pn.QueueOptions()
  options.max_buffers = max_buffers
  options.overflow_policy = policy
  return options


def _limits(max_buffers):
  if max_buffers is None:
    return []
  return [f"max-size-buffers={max_buffers}", "max-size-bytes=0", "max-size-time=0"]


def _queue_element(queue_node):
  graph_options = pn.GraphOptions()
  graph_options.element_name_suffix = SUFFIX
  graph = pn.Graph(options=graph_options)
  graph.custom_with_role(SOURCE, pn.InputRole.Source)
  graph.add(queue_node)
  graph.add(pn.nodes.output())
  elements = [part.split() for part in graph.describe_backend().split(" ! ")]
  queues = [element for element in elements if element[0] == "queue"]
  assert len(queues) == 1, elements
  return queues[0]


@pytest.mark.parametrize("policy", list(LEAKY))
@pytest.mark.parametrize("max_buffers", ACCEPTED_MAX_BUFFERS)
def test_queue_options_reach_the_queue_element(max_buffers, policy):
  element = _queue_element(pn.nodes.queue(_options(max_buffers, policy)))
  # Property order is not part of the contract.
  assert sorted(element) == sorted(BARE_QUEUE + _limits(max_buffers) + LEAKY[policy])


def test_queue_max_buffers_can_be_cleared():
  options = _options(3, pn.OverflowPolicy.KeepLatest)
  assert options.max_buffers == 3

  options.max_buffers = None
  assert options.max_buffers is None
  assert options.overflow_policy == pn.OverflowPolicy.KeepLatest
  element = _queue_element(pn.nodes.queue(options))
  assert sorted(element) == sorted(BARE_QUEUE + LEAKY[pn.OverflowPolicy.KeepLatest])

  options.max_buffers = 1
  assert options.max_buffers == 1


def test_queue_without_options_matches_default_options():
  assert _queue_element(pn.nodes.queue()) == BARE_QUEUE
  assert _queue_element(pn.nodes.queue(pn.QueueOptions())) == BARE_QUEUE


@pytest.mark.parametrize("max_buffers", REFUSED_MAX_BUFFERS)
def test_queue_refuses_a_max_buffers_below_one(max_buffers):
  options = _options(max_buffers, pn.OverflowPolicy.Block)
  with pytest.raises(ValueError, match=_exactly(NOT_POSITIVE)):
    pn.nodes.queue(options)
