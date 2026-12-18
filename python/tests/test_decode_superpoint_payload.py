"""decode_superpoint returns the counted rows of a FEATURE_POINTS_V1 payload, packed tight.

The payload is built here in Python: the 68-byte header, then keypoints, scores and Int8
descriptors with room for three points, of which two are counted. Each keypoint row carries four
bytes of padding. The decoder returns two rows of each section with the dtypes the header names,
without the padding and without the third slot. A payload without the V1 magic, a count above the
capacity and overlapping sections each raise RuntimeError naming the input position.

Needs no model or device.
"""
import re
import struct

import numpy as np
import pytest

import pyneat
from test_decode_segmentation_pose import _tensor

MAGIC_V1 = 0x31565046  # "FPV1", little endian
HEADER = "<IHHIIIHBBBBHIIIIII4I"
HEADER_BYTES = 68
FLOAT32 = 3
INT8 = 1
STRUCTURE_OF_ARRAYS = 1
CAPACITY = 3
DESCRIPTOR_DIM = 4
KEYPOINTS_OFFSET = HEADER_BYTES
KEYPOINTS_STRIDE = 12  # two float32 values and four bytes of padding
SCORES_OFFSET = KEYPOINTS_OFFSET + CAPACITY * KEYPOINTS_STRIDE
SCORES_STRIDE = 4
DESCRIPTORS_OFFSET = SCORES_OFFSET + CAPACITY * SCORES_STRIDE
DESCRIPTORS_STRIDE = DESCRIPTOR_DIM
TOTAL_BYTES = DESCRIPTORS_OFFSET + CAPACITY * DESCRIPTORS_STRIDE

KEYPOINTS = [(1.0, 2.0), (3.0, 4.0), (5.0, 6.0)]
SCORES = [0.75, 0.5, 0.25]
DESCRIPTORS = [(1, -1, 2, -2), (3, -3, 4, -4), (5, -5, 6, -6)]


def _payload(magic=MAGIC_V1, count=2, scores_offset=SCORES_OFFSET):
  header = struct.pack(
      HEADER, magic, 1, HEADER_BYTES, TOTAL_BYTES, count, CAPACITY, DESCRIPTOR_DIM, FLOAT32,
      FLOAT32, INT8, STRUCTURE_OF_ARRAYS, 0, KEYPOINTS_OFFSET, KEYPOINTS_STRIDE, scores_offset,
      SCORES_STRIDE, DESCRIPTORS_OFFSET, DESCRIPTORS_STRIDE, 0, 0, 0, 0)
  assert len(header) == HEADER_BYTES
  out = bytearray(header)
  for x, y in KEYPOINTS:
    out += struct.pack("<ff", x, y) + b"\xee" * 4
  for score in SCORES:
    out += struct.pack("<f", score)
  for row in DESCRIPTORS:
    out += struct.pack("<4b", *row)
  assert len(out) == TOTAL_BYTES
  return bytes(out)


def test_counted_rows_come_back_without_padding():
  results = pyneat.decode_superpoint([_tensor(_payload())])
  assert len(results) == 1
  keypoints = results[0].keypoints.to_numpy(copy=True)
  scores = results[0].scores.to_numpy(copy=True)
  descriptors = results[0].descriptors.to_numpy(copy=True)

  assert keypoints.dtype == np.float32
  np.testing.assert_array_equal(keypoints, np.array(KEYPOINTS[:2], dtype=np.float32))
  assert scores.dtype == np.float32
  np.testing.assert_array_equal(scores, np.array(SCORES[:2], dtype=np.float32))
  # Descriptor code 1 is Int8; the third slot is capacity, not a detection.
  assert descriptors.dtype == np.int8
  np.testing.assert_array_equal(descriptors, np.array(DESCRIPTORS[:2], dtype=np.int8))


@pytest.mark.parametrize("payloads,message", [
    ([_payload(), _payload(magic=0)],
     "input tensor 1: SuperPoint output is neither FEATURE_POINTS_V1 nor explicitly tagged "
     "legacy V0"),
    ([_payload(count=CAPACITY + 1)],
     "input tensor 0: SuperPoint V1 count, descriptor dimension, or layout is invalid"),
    # Aligned and in bounds, but inside the keypoint section: only the overlap check refuses it.
    ([_payload(scores_offset=KEYPOINTS_OFFSET + 2 * KEYPOINTS_STRIDE)],
     "input tensor 0: SuperPoint V1 payload sections overlap"),
], ids=["no_magic", "count_above_capacity", "overlap"])
def test_bad_header_is_refused(payloads, message):
  expected = f"decode_superpoint: {message}"
  with pytest.raises(RuntimeError, match=f"^{re.escape(expected)}$"):
    pyneat.decode_superpoint([_tensor(payload) for payload in payloads])
