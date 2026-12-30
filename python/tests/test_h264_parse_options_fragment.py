"""H264ParseOptions reach the h264parse element and its optional capsfilter.

h264parse always carries disable-passthrough=true and the configured config_interval. h264_parse()
without options, and H264ParseOptions(), use config_interval 1. With enforce_caps False the node
is a single h264parse element with Dynamic caps, whatever alignment and stream_format say. With
enforce_caps True a capsfilter follows with video/x-h264 and one field per non-Auto setting: AU
gives alignment=(string)au, NAL gives alignment=(string)nal, AVC gives stream-format=(string)avc
and ByteStream gives stream-format=(string)byte-stream. The node then has Static caps. Every
alignment is checked with every stream format, with enforce_caps on and off.

Needs no fixtures.
"""
import pytest

import pyneat as pn

SOURCE = "videotestsrc num-buffers=1 is-live=false ! x264enc"
# A Graph with an empty suffix gets a per-process counter instead, which would change the names.
SUFFIX = "_parse_test"
# The source is node 0, which makes the parser node 1.
PARSE_NAME = f"n1_h264parse{SUFFIX}"
CAPS_NAME = f"n1_h264_caps{SUFFIX}"
SOURCE_FACTORIES = ["videotestsrc", "x264enc"]
SINK_FACTORY = "appsink"
PARSE_FACTORY = "h264parse"
CAPS_FACTORY = "capsfilter"
MEDIA_TYPE = "video/x-h264"
DEFAULT_CONFIG_INTERVAL = 1
CONFIG_INTERVALS = [-1, 0, 5]
ALIGNMENT = {
    pn.H264ParseAlignment.Auto: [],
    pn.H264ParseAlignment.AU: ["alignment=(string)au"],
    pn.H264ParseAlignment.NAL: ["alignment=(string)nal"],
}
STREAM_FORMAT = {
    pn.H264ParseStreamFormat.Auto: [],
    pn.H264ParseStreamFormat.AVC: ["stream-format=(string)avc"],
    pn.H264ParseStreamFormat.ByteStream: ["stream-format=(string)byte-stream"],
}


def _options(enforce_caps, alignment, stream_format):
  options = pn.H264ParseOptions()
  options.enforce_caps = enforce_caps
  options.alignment = alignment
  options.stream_format = stream_format
  return options


def _properties(tokens):
  pairs = [token.split("=", 1) for token in tokens]
  assert all(len(pair) == 2 for pair in pairs), tokens
  properties = dict(pairs)
  assert len(properties) == len(pairs), tokens
  return properties


def _backend_elements(source, node, suffix):
  graph_options = pn.GraphOptions()
  graph_options.element_name_suffix = suffix
  graph = pn.Graph(options=graph_options)
  graph.custom_with_role(source, pn.InputRole.Source)
  graph.add(node)
  graph.add(pn.nodes.output())
  return [part.split() for part in graph.describe_backend().split(" ! ")]


def _parser_elements(parse_node):
  elements = _backend_elements(SOURCE, parse_node, SUFFIX)
  # The source and the output node are fixed, so everything between them belongs to the parser.
  assert [element[0] for element in elements[:2]] == SOURCE_FACTORIES, elements
  assert elements[-1][0] == SINK_FACTORY, elements
  # Property order is not part of the contract.
  return [(element[0], _properties(element[1:])) for element in elements[2:-1]]


def _parse_element(config_interval):
  return (PARSE_FACTORY, {
      "name": PARSE_NAME,
      "disable-passthrough": "true",
      "config-interval": str(config_interval),
  })


def _caps_fields(caps):
  assert caps.startswith('"') and caps.endswith('"'), caps
  fields = caps[1:-1].split(",")
  return fields[0], sorted(fields[1:])


@pytest.mark.parametrize("stream_format", list(STREAM_FORMAT))
@pytest.mark.parametrize("alignment", list(ALIGNMENT))
def test_enforced_caps_follow_alignment_and_stream_format(alignment, stream_format):
  node = pn.nodes.h264_parse(_options(True, alignment, stream_format))
  assert node.caps_behavior() == pn.NodeCapsBehavior.Static
  elements = _parser_elements(node)
  assert len(elements) == 2, elements
  parse, caps = elements
  assert parse == _parse_element(DEFAULT_CONFIG_INTERVAL)
  assert caps[0] == CAPS_FACTORY
  assert set(caps[1]) == {"name", "caps"}
  assert caps[1]["name"] == CAPS_NAME
  assert _caps_fields(caps[1]["caps"]) == (
      MEDIA_TYPE, sorted(ALIGNMENT[alignment] + STREAM_FORMAT[stream_format]))


@pytest.mark.parametrize("stream_format", list(STREAM_FORMAT))
@pytest.mark.parametrize("alignment", list(ALIGNMENT))
def test_alignment_and_stream_format_need_enforce_caps(alignment, stream_format):
  node = pn.nodes.h264_parse(_options(False, alignment, stream_format))
  assert node.caps_behavior() == pn.NodeCapsBehavior.Dynamic
  assert _parser_elements(node) == [_parse_element(DEFAULT_CONFIG_INTERVAL)]


@pytest.mark.parametrize("config_interval", CONFIG_INTERVALS)
def test_config_interval_reaches_h264parse(config_interval):
  options = pn.H264ParseOptions()
  options.config_interval = config_interval
  expected = [_parse_element(config_interval)]
  assert _parser_elements(pn.nodes.h264_parse(options)) == expected
  assert _parser_elements(pn.nodes.h264_parse(config_interval)) == expected


def test_h264_parse_defaults_add_no_capsfilter():
  expected = [_parse_element(DEFAULT_CONFIG_INTERVAL)]
  assert _parser_elements(pn.nodes.h264_parse()) == expected
  assert _parser_elements(pn.nodes.h264_parse(pn.H264ParseOptions())) == expected
