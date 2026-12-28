"""Graph.run_rtsp refuses an RTSP port or RTP port range it cannot honour, before it builds.

RtspServerOptions() defaults to mount "image", port 8554, rtp_port_base -1 and rtp_port_count 0.
A port outside [0, 65535], or the RTP range (47001, 2), which holds no even RTP port with the
RTCP port after it, raises NeatError with error_code misconfig.option_out_of_range and a message
naming the option. Ports 0, 8554 and 65535 without a range, and the range (1, 3), pass that check:
on an empty Graph run_rtsp then raises RuntimeError "Graph::run_rtsp: missing StillImageInput
node".

Needs the appsrc, rtph264pay and h264parse GStreamer elements; no fixtures, every Graph is empty
and no server starts.
"""
import pytest

import pyneat as pn
from test_metadata_sender_refusals import _exactly

PORT_MAX = 65535
DEFAULT_PORT = 8554
NO_RANGE_BASE = -1
NO_RANGE_COUNT = 0
TAG = f"[{pn.ERROR_OPTION_OUT_OF_RANGE}] "
PORT_REFUSAL = f"RtspServerOptions.port must be in [0, {PORT_MAX}]."
MISSING_STILL_IMAGE = "Graph::run_rtsp: missing StillImageInput node"


def _range_refusal(base, count):
  return (f"RtspServerOptions.rtp_port_base/rtp_port_count ({base}, {count}) must name a range"
          f" in [1, {PORT_MAX}] that holds an even RTP port and the RTCP port after it; leave"
          f" them at {NO_RANGE_BASE} and {NO_RANGE_COUNT} for no restriction.")


def _options(port, base, count):
  opt = pn.RtspServerOptions()
  opt.port = port
  opt.rtp_port_base = base
  opt.rtp_port_count = count
  return opt


def test_defaults():
  opt = pn.RtspServerOptions()
  assert opt.mount == "image"
  assert opt.port == DEFAULT_PORT
  assert opt.rtp_port_base == NO_RANGE_BASE
  assert opt.rtp_port_count == NO_RANGE_COUNT


@pytest.mark.parametrize("port, base, count, summary", [
    (-1, NO_RANGE_BASE, NO_RANGE_COUNT, PORT_REFUSAL),
    (PORT_MAX + 1, NO_RANGE_BASE, NO_RANGE_COUNT, PORT_REFUSAL),
    (0, 47001, 2, _range_refusal(47001, 2)),
])
def test_refuses_option_out_of_range(port, base, count, summary):
  with pytest.raises(pn.NeatError, match=_exactly(TAG + summary)) as exc:
    pn.Graph().run_rtsp(_options(port, base, count))
  assert exc.value.error_code == pn.ERROR_OPTION_OUT_OF_RANGE
  assert exc.value.repro_note == summary


@pytest.mark.parametrize("port, base, count", [
    (0, NO_RANGE_BASE, NO_RANGE_COUNT),
    (DEFAULT_PORT, NO_RANGE_BASE, NO_RANGE_COUNT),
    (PORT_MAX, NO_RANGE_BASE, NO_RANGE_COUNT),
    (0, 1, 3),
])
def test_accepted_options_reach_the_still_image_check(port, base, count):
  # The still-image lookup runs only after both option checks have passed.
  with pytest.raises(RuntimeError, match=_exactly(MISSING_STILL_IMAGE)):
    pn.Graph().run_rtsp(_options(port, base, count))
