"""GraphReport.to_json writes valid JSON, escapes strings and redacts URL credentials.

A default GraphReport serialises to the twelve top-level keys, with empty strings and lists,
has_build_adaptation false and the build_adaptation defaults. A string with a quote, a backslash and
control characters is written with JSON escapes and reads back unchanged. The user and password of
an RTSP URL in pipeline_string, and the user-pw property of an rtspsrc launch line in
repro_gst_launch, become "<redacted>" in the JSON, which still parses.

Needs no fixtures.
"""
import json

import pyneat as pn

_DEFAULT_REPORT = {
    "pipeline_string": "",
    "error_code": "",
    "nodes": [],
    "bus": [],
    "boundaries": [],
    "caps_dump": "",
    "dot_paths": [],
    "repro_gst_launch": "",
    "repro_env": "",
    "repro_note": "",
    "has_build_adaptation": False,
    "build_adaptation": {
        "shape_policy": "",
        "dynamic_capability": "",
        "seed_width": -1,
        "seed_height": -1,
        "seed_depth": -1,
        "seed_width_origin": "",
        "seed_height_origin": "",
        "seed_depth_origin": "",
        "max_width": -1,
        "max_height": -1,
        "max_depth": -1,
        "max_width_origin": "",
        "max_height_origin": "",
        "max_depth_origin": "",
        "max_input_bytes_guard": 0,
        "byte_guard_origin": "",
        "allow_ingress_cvu_format_renegotiation": False,
        "actions": [],
    },
}


def test_graph_report_default_json_has_every_key_and_default():
  parsed = json.loads(pn.GraphReport().to_json())
  assert parsed == _DEFAULT_REPORT
  # Dict equality takes False for 0; JSON false must arrive as a bool.
  assert parsed["has_build_adaptation"] is False
  assert parsed["build_adaptation"]["allow_ingress_cvu_format_renegotiation"] is False


def test_graph_report_json_escapes_quote_backslash_and_control_characters():
  report = pn.GraphReport()
  note = 'a"b\\c\b\f\n\r\t\x01\x1f'
  report.repro_note = note
  text = report.to_json()
  assert r'"repro_note":"a\"b\\c\b\f\n\r\t\u0001\u001f"' in text
  assert json.loads(text)["repro_note"] == note


def test_graph_report_json_redacts_rtsp_user_and_password():
  report = pn.GraphReport()
  report.pipeline_string = "rtsp://user:secret@cam.test/live"
  report.repro_gst_launch = "rtspsrc location=rtsp://cam.test/live user-id=admin user-pw=secret"
  text = report.to_json()
  assert "secret" not in text
  parsed = json.loads(text)
  assert parsed["pipeline_string"] == "rtsp://<redacted>@cam.test/live"
  assert parsed["repro_gst_launch"].endswith(" user-pw=<redacted>")
