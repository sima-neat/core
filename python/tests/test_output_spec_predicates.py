"""OutputSpec.is_unknown and OutputSpec.has_shape answer as the OutputSpec header says.

A default OutputSpec knows nothing: payload_type Auto, empty media_type and format, width, height
and depth -1, byte_size 0 and certainty Unknown. is_unknown() is True for it, and setting any one
of those fields to a known value makes it False. has_shape() is True only when both width and
height are positive.

Needs no fixtures.
"""
import pytest

import pyneat as pn

WIDTH = 640
HEIGHT = 480
DEPTH = 3
UNKNOWN_EXTENT = -1
ZERO_EXTENT = 0
SMALLEST_EXTENT = 1

# One known value for each field that is_unknown() reads in the header.
KNOWN_VALUES = {
    "payload_type": pn.PayloadType.Image,
    "media_type": "video/x-raw",
    "format": "RGB",
    "width": WIDTH,
    "height": HEIGHT,
    "depth": DEPTH,
    "byte_size": WIDTH * HEIGHT * DEPTH,
    "certainty": pn.SpecCertainty.Hint,
}


def test_default_spec_knows_nothing():
  spec = pn.OutputSpec()
  assert spec.payload_type == pn.PayloadType.Auto
  assert spec.media_type == ""
  assert spec.format == ""
  assert (spec.width, spec.height, spec.depth) == (UNKNOWN_EXTENT,) * 3
  assert spec.byte_size == 0
  assert spec.certainty == pn.SpecCertainty.Unknown
  assert spec.is_unknown() is True
  assert spec.has_shape() is False


@pytest.mark.parametrize("field", sorted(KNOWN_VALUES))
def test_one_known_field_makes_spec_known(field):
  spec = pn.OutputSpec()
  setattr(spec, field, KNOWN_VALUES[field])
  assert getattr(spec, field) == KNOWN_VALUES[field]
  assert spec.is_unknown() is False


@pytest.mark.parametrize("width,height,expected", [
    (WIDTH, HEIGHT, True),
    (SMALLEST_EXTENT, SMALLEST_EXTENT, True),
    (WIDTH, UNKNOWN_EXTENT, False),
    (UNKNOWN_EXTENT, HEIGHT, False),
    (WIDTH, ZERO_EXTENT, False),
    (ZERO_EXTENT, HEIGHT, False),
])
def test_has_shape_needs_positive_width_and_height(width, height, expected):
  spec = pn.OutputSpec()
  spec.width = width
  spec.height = height
  assert spec.has_shape() is expected
