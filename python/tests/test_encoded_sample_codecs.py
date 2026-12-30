"""make_encoded_sample names the codec from the caps in any letter case, and refuses empty input.

Each caps string gives its EncodedCodec on the tensor and the matching payload_tag on the sample:
H264, H265, RTP_H264, RTP_H265 or JPEG, and an empty tag for caps it does not know. The sample is
an Encoded TensorSet that keeps the caps as given, with one read-only uint8 CPU tensor of the
payload's length, and its timestamps default to -1. Empty bytes and empty caps each raise
ValueError.

Needs no model or device.
"""
import re

import pytest

import pyneat

DATA = b"\x00\x00\x00\x01\x67"


@pytest.mark.parametrize("caps,codec,tag", [
    ("video/x-h264", pyneat.EncodedCodec.H264, "H264"),
    ("VIDEO/X-H265", pyneat.EncodedCodec.H265, "H265"),
    ("application/x-rtp,media=video,encoding-name=H264", pyneat.EncodedCodec.RTP_H264,
     "RTP_H264"),
    ("application/x-rtp,media=video,encoding-name=H265", pyneat.EncodedCodec.RTP_H265,
     "RTP_H265"),
    # #1940: the form gst_caps_to_string() writes.
    ("application/x-rtp, media=(string)video, encoding-name=(string)H264",
     pyneat.EncodedCodec.RTP_H264, "RTP_H264"),
    ("application/x-rtp, media=(string)video, encoding-name=(string)H265",
     pyneat.EncodedCodec.RTP_H265, "RTP_H265"),
    # Another field or a longer value does not name the codec.
    ("application/x-rtp,media=video,encoding-name=VP8,x-encoding-name=H264",
     pyneat.EncodedCodec.UNKNOWN, ""),
    ("application/x-rtp,media=video,encoding-name=H264-SVC", pyneat.EncodedCodec.UNKNOWN, ""),
    ("application/x-rtp,media=video,encoding-name=H265,x-encoding-name=H264",
     pyneat.EncodedCodec.RTP_H265, "RTP_H265"),
    ("image/jpeg,width=(int)16,height=(int)16", pyneat.EncodedCodec.JPEG, "JPEG"),
    ("video/x-vp8", pyneat.EncodedCodec.UNKNOWN, ""),
], ids=["h264", "h265_upper_case", "rtp_h264", "rtp_h265", "rtp_h264_typed", "rtp_h265_typed",
        "rtp_other_field", "rtp_longer_value", "rtp_h265_with_other_field", "jpeg", "unknown"])
def test_codec_and_tag_follow_the_caps(caps, codec, tag):
  sample = pyneat.make_encoded_sample(DATA, caps)
  assert sample.kind == pyneat.SampleKind.TensorSet
  assert sample.payload_type == pyneat.PayloadType.Encoded
  assert sample.caps_string == caps
  assert sample.payload_tag == tag
  assert (sample.pts_ns, sample.dts_ns, sample.duration_ns) == (-1, -1, -1)

  assert len(sample.tensors) == 1
  tensor = sample.tensors[0]
  assert tensor.semantic.encoded.codec == codec
  assert tensor.dtype == pyneat.TensorDType.UInt8
  assert tensor.layout == pyneat.TensorLayout.Unknown
  assert tensor.shape == [len(DATA)]
  assert tensor.read_only is True
  assert tensor.device.type == pyneat.DeviceType.CPU


@pytest.mark.parametrize("data,caps,message", [
    # Both are empty here: the bytes are checked first.
    (b"", "", "make_encoded_sample: bytes are empty"),
    (DATA, "", "make_encoded_sample: caps_string is empty"),
], ids=["empty_bytes", "empty_caps"])
def test_empty_input_is_refused(data, caps, message):
  with pytest.raises(ValueError, match=f"^{re.escape(message)}$"):
    pyneat.make_encoded_sample(data, caps)
