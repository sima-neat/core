#!/usr/bin/env python3

from __future__ import annotations

from pathlib import Path
import json
import subprocess
import sys
import tempfile
import unittest

THIS_DIR = Path(__file__).resolve().parent
ROOT = THIS_DIR.parents[2]
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from test_graph_run_schema import valid_payload


class GraphRunVisualizerTest(unittest.TestCase):
    def test_visualizer_writes_offline_html(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            source = root / "graph_run.json"
            out = root / "graph_run.html"
            source.write_text(json.dumps(valid_payload()))
            subprocess.check_call(
                [sys.executable, str(ROOT / "tools" / "visualize_graph_run.py"), str(source), "-o", str(out)]
            )
            body = out.read_text()
            self.assertIn("<svg", body)
            self.assertIn("image", body)
            self.assertIn("classes", body)
            self.assertIn("Throughput", body)
            self.assertIn("Node metrics", body)
            self.assertIn("Attributed plugin metrics", body)
            self.assertIn("Unattributed plugin metrics", body)
            self.assertIn("n0_identity", body)
            self.assertIn("unknown_stage", body)
            self.assertIn("0.200 ms", body)
            self.assertNotIn("unpkg.com", body)

    def test_edge_window_availability(self) -> None:
        payload = valid_payload()
        payload["graph"]["lowered_view"]["edges"][0]["id"] = "e0"
        payload["run"]["edge_metrics"] = [
            {
                "edge_id": "boundary count", "lowered_edge_id": "e0", "samples": 20,
                "source": "diagnostics", "timing_semantics": "boundary_flow", "reliable": False,
                "latency_ms": {
                    "samples": 20, "avg_ms": 0, "max_ms": 0, "p50_ms": 0, "p95_ms": 0,
                    "percentiles_available": False, "min_max_available": False,
                    "max_semantics": "unavailable",
                },
            },
            {
                "edge_id": "exact queue", "samples": 4, "source": "diagnostics",
                "timing_semantics": "queue_residence", "reliable": True,
                "latency_ms": {
                    "samples": 4, "avg_ms": 2.5, "max_ms": 4, "p50_ms": 2.5, "p95_ms": 3.85,
                    "percentiles_available": True, "min_max_available": True,
                    "max_semantics": "measured_window_sample_max",
                },
            },
            {
                "edge_id": "capped queue", "samples": 4097, "source": "diagnostics",
                "timing_semantics": "queue_residence", "reliable": False,
                "latency_ms": {
                    "samples": 4097, "avg_ms": 0, "max_ms": 7, "p50_ms": 0, "p95_ms": 0,
                    "percentiles_available": False, "min_max_available": True,
                    "max_semantics": "measured_window_sample_max",
                },
            },
            {
                "edge_id": "legacy boundary", "samples": 5, "source": "diagnostics",
                "timing_semantics": "boundary_flow",
                "latency_ms": {"samples": 5, "avg_ms": 8.7, "max_ms": 8.7, "p50_ms": 0, "p95_ms": 0},
            },
        ]
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            source = root / "graph_run.json"
            out = root / "graph_run.html"
            source.write_text(json.dumps(payload))
            subprocess.check_call(
                [sys.executable, str(ROOT / "tools" / "visualize_graph_run.py"),
                 str(source), "-o", str(out), "--view", "lowered"]
            )
            body = out.read_text()
        row = lambda label: body.split(f"<td>{label}</td>", 1)[1].split("</tr>", 1)[0]
        self.assertIn("handoff N/A / 1 rows", body)
        self.assertIn("<td>20</td>" + "<td>N/A</td>" * 4, row("boundary count"))
        self.assertIn("<td>3.850 ms</td><td>4.000 ms</td>", row("exact queue"))
        self.assertIn("<td>0.000 ms</td><td>N/A</td><td>N/A</td><td>7.000 ms</td>", row("capped queue"))
        self.assertIn("<td>8.700 ms</td>", row("legacy boundary"))


if __name__ == "__main__":
    unittest.main()
