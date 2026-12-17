"""MetadataSender refuses bad metadata before it sends, and leaves out keys it was not given.

send_metadata raises RuntimeError for an empty type, data_json that does not parse, and data_json
that is not a JSON object. send_raw_json raises RuntimeError for a payload above 65507 bytes.
None of these reaches the socket: send_attempts stays 0, and the first datagram received is the
next valid message. A negative timestamp_ms and an empty frame_id leave "timestamp" and
"frame_id" out of the message; timestamp_ms 0 is sent.

Needs no fixtures; the receiver is a 127.0.0.1 socket on a free port.
"""
import json
import re

import pytest

import pyneat as pn
from test_metadata_sender_bindings import _udp_receiver


def _exactly(message):
  return f"^{re.escape(message)}$"


def _received(rx):
  payload, _ = rx.recvfrom(4096)
  return json.loads(payload.decode("utf-8"))


def test_refusals_send_nothing_and_unset_keys_are_left_out():
  rx = _udp_receiver()
  try:
    options = pn.MetadataSenderOptions()
    options.host = "127.0.0.1"
    options.metadata_port_base = rx.getsockname()[1]
    sender = pn.MetadataSender(options)

    cases = [
        (lambda: sender.send_metadata("", "{}", -1, ""),
         _exactly("MetadataSender metadata type must not be empty")),
        # The rest of the message is the JSON parser's own text.
        (lambda: sender.send_metadata("t", "{bad-json", -1, ""),
         "^" + re.escape("MetadataSender data_json parse failed: ")),
        (lambda: sender.send_metadata("t", "[]", -1, ""),
         _exactly("MetadataSender data_json must be a JSON object")),
        (lambda: sender.send_raw_json("x" * 65508),
         _exactly("MetadataSender payload exceeds 65507 bytes")),
    ]
    for call, message in cases:
      with pytest.raises(RuntimeError, match=message):
        call()
    assert sender.stats().send_attempts == 0

    assert sender.send_metadata("t", "{}", -1, "") is True
    assert _received(rx) == {"type": "t", "data": {}}
    assert sender.send_metadata("t", '{"n": 1}', 0, "f-1") is True
    assert _received(rx) == {"type": "t", "data": {"n": 1}, "timestamp": 0, "frame_id": "f-1"}
    assert sender.stats().send_attempts == 2
  finally:
    rx.close()
