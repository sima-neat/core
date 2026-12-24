"""advanced.is_raw_video_format and is_tensor_payload_format sort the tags FormatSpec.h lists.

The FormatSpec.h comments list RGB, BGR, GRAY8, NV12, I420 and YUYV as raw video and FP32, INT8,
UINT8 and BF16 as tensor element types. Each predicate is True for its own group and False for
the other. Auto, ENCODED, H264 and H265 are neither.

Needs no fixtures.
"""

import pytest

import pyneat as pn

RAW_VIDEO = (
    pn.Format.RGB,
    pn.Format.BGR,
    pn.Format.GRAY8,
    pn.Format.NV12,
    pn.Format.I420,
    pn.Format.YUYV,
)
TENSOR_PAYLOAD = (
    pn.Format.FP32,
    pn.Format.INT8,
    pn.Format.UINT8,
    pn.Format.BF16,
)
NEITHER = (
    pn.Format.Auto,
    pn.Format.ENCODED,
    pn.Format.H264,
    pn.Format.H265,
)


def _name(tag):
  return tag.name


@pytest.mark.parametrize("tag", RAW_VIDEO, ids=_name)
def test_raw_video_format_is_not_a_tensor_payload(tag):
  assert pn.advanced.is_raw_video_format(tag) is True
  assert pn.advanced.is_tensor_payload_format(tag) is False


@pytest.mark.parametrize("tag", TENSOR_PAYLOAD, ids=_name)
def test_tensor_payload_format_is_not_raw_video(tag):
  assert pn.advanced.is_tensor_payload_format(tag) is True
  assert pn.advanced.is_raw_video_format(tag) is False


@pytest.mark.parametrize("tag", NEITHER, ids=_name)
def test_unset_and_encoded_formats_are_neither(tag):
  assert pn.advanced.is_raw_video_format(tag) is False
  assert pn.advanced.is_tensor_payload_format(tag) is False
