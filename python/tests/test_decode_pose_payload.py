"""decode_pose drops a box with no area and keeps every other pose with its own box.

The payload is built here in Python: a count, three 24-byte boxes, then three 204-byte pose
records, each slot with distinct values. The middle box has zero width. Without strict the decoder
drops it and returns the poses of slots 0 and 2, not of slots 0 and 1. clamp_to changes box
corners and leaves every keypoint as sent. An untagged tensor that is not a rank-1 uint8 buffer
raises TypeError, and a payload that fits no slot count raises RuntimeError.

Needs no model or device.
"""
import re
import struct

import numpy as np
import pytest

import pyneat
from test_decode_segmentation_pose import BOX_BYTES, POSE_BYTES, POSE_POINTS, _tensor

# x, y, w, h, score, class. Slot 1 has zero width.
BOXES = [(10, 20, 30, 40, 0.5, 1), (50, 60, 0, 40, 0.625, 5), (70, 80, 60, 50, 0.75, 2)]
PAYLOAD_BYTES = 4 + len(BOXES) * (BOX_BYTES + POSE_BYTES)


def _payload():
  out = bytearray(struct.pack("<I", len(BOXES)))
  for box in BOXES:
    out += struct.pack("<iiiifi", *box)
  for slot in range(len(BOXES)):
    for point in range(POSE_POINTS):
      out += struct.pack("<IIf", 1000 * (slot + 1) + point, 2000 * (slot + 1) + point,
                         0.25 * (slot + 1))
  assert len(out) == PAYLOAD_BYTES
  return bytes(out)


def _pose(slot):
  return np.array(
      [[1000 * (slot + 1) + point, 2000 * (slot + 1) + point, 0.25 * (slot + 1)]
       for point in range(POSE_POINTS)],
      dtype=np.float32,
  )


def _decode(payload, **kwargs):
  results = pyneat.decode_pose([_tensor(payload)], **kwargs)
  assert len(results) == 1
  return results[0].boxes.to_numpy(copy=True), results[0].keypoints.to_numpy(copy=True)


def test_box_with_no_area_is_dropped_with_its_pose():
  boxes, keypoints = _decode(_payload())
  assert boxes.dtype == np.float32
  np.testing.assert_array_equal(
      boxes,
      np.array([[10, 20, 40, 60, 0.5, 1], [70, 80, 130, 130, 0.75, 2]], dtype=np.float32),
  )
  assert keypoints.dtype == np.float32
  assert keypoints.shape == (2, POSE_POINTS, 3)
  np.testing.assert_array_equal(keypoints[0], _pose(0))
  np.testing.assert_array_equal(keypoints[1], _pose(2))


def test_clamp_to_moves_boxes_and_not_keypoints():
  _, plain_keypoints = _decode(_payload())
  boxes, keypoints = _decode(_payload(), clamp_to=(100, 100))
  np.testing.assert_array_equal(
      boxes,
      np.array([[10, 20, 40, 60, 0.5, 1], [70, 80, 100, 100, 0.75, 2]], dtype=np.float32),
  )
  # Every keypoint lies outside the 100 x 100 rectangle and must still come back as sent.
  assert keypoints.tobytes() == plain_keypoints.tobytes()


# Both hold the bytes of a three-slot payload: only the tensor type is wrong.
@pytest.mark.parametrize("array", [
    np.zeros((1, PAYLOAD_BYTES), dtype=np.uint8),
    np.zeros(PAYLOAD_BYTES // 4, dtype=np.float32),
], ids=["rank2_uint8", "rank1_float32"])
def test_untagged_tensor_that_is_not_a_byte_buffer_is_a_type_error(array):
  tensor = pyneat.Tensor.from_numpy(array, copy=True, memory=pyneat.TensorMemory.CPU)
  message = ("decode_pose: input tensor 0: pose tensor is not a pose tensor "
             "(no detection tag and not a rank-1 UInt8 buffer)")
  with pytest.raises(TypeError, match=f"^{re.escape(message)}$"):
    pyneat.decode_pose([tensor])
  for name, kind in (("decode_segmentation", "segmentation"),
                     ("decode_segmentation_pose", "segmentation-pose")):
    message = (f"{name}: input tensor 0: {kind} tensor is not a {kind} tensor "
               "(no detection tag and not a rank-1 UInt8 buffer)")
    with pytest.raises(TypeError, match=f"^{re.escape(message)}$"):
      getattr(pyneat, name)([tensor])


def test_payload_that_fits_no_slot_count_is_a_runtime_error():
  message = "decode_pose: input tensor 0: pose payload size does not match BoxDecode wire layout"
  with pytest.raises(RuntimeError, match=f"^{re.escape(message)}$"):
    pyneat.decode_pose([_tensor(_payload()[:-1])])
