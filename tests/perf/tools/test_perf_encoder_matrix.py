#!/usr/bin/env python3
"""Runner control-flow checks with synthetic process results; no encoder/device execution."""
from dataclasses import asdict, replace
import json
import math
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch, Mock

import perf_schema as schema
import run_perf_matrix as runner
from test_perf_matrix_failfast import component_baseline


class EncoderMatrixTest(unittest.TestCase):
    def setUp(self):
        fixture_env = dict(runner.os.environ)
        fixture_env.pop("SIMA_HARDWARE_SUPERVISOR_SOCKET", None)
        fixture_env.update(SIMA_PERF_ENCODER_QUALIFICATION="0")
        env = patch.dict(runner.os.environ, fixture_env, clear=True)
        env.start()
        self.addCleanup(env.stop)
        self.spec = next(s for s in runner.ENCODER_SCENARIOS if s.scenario_id ==
                         "runtime_encoder_raw_sender_h264_dma")
        self.profile = schema.PerfProfile("profile", "board", "sdk", "cc", "gst", "bundle")
        self.workload = {"warmup_frames": 200, "pattern": "static-blocks-v1",
                         "input_fingerprint": {"sha256": "a" * 64,
                                               "layout": {"y_stride": 1280, "uv_stride": 1280,
                                                          "y_offset": 0, "uv_offset": 921600}}}
        self.settings = {"num-output-buffers": "4"}
        original = component_baseline()
        self.baseline = replace(
            original, scenario_id=self.spec.scenario_id, run_mode="unpaced",
            component_latency_thresholds={},
            metrics_thresholds=replace(original.metrics_thresholds, throughput_min=100),
            encoder_reference={"workload": self.workload, "native_encoder_settings": self.settings},
        )
        self.calls = []

    def payload(self, fps, paced=False):
        minimum_frames, minimum_seconds, paced_seconds = runner.encoder_limits()
        iterations = max(minimum_frames, math.ceil(fps * (paced_seconds if paced else minimum_seconds)))
        duration = iterations / fps
        return {
            "scenario_id": self.spec.scenario_id, "run_mode": "paced" if paced else "unpaced",
            "throughput": iterations / duration, "p50": fps / 10,
            "p95": 20, "startup": 100, "rss_peak_kb": 10000,
            "input_drop_count": 0, "output_drop_count": 0, "failure": "",
            "iterations": iterations, "measured_seconds": duration,
            "workload": self.workload, "native_encoder_settings": self.settings,
            "counts": {key: iterations + 200 for key in (
                "attempted", "accepted", "completed", "output", "sent_frames", "sent_packets", "received_packets")},
            "completion": {"fps": fps, "p50_ms": 1, "p95_ms": 2, "seconds": duration},
            "pacing": {"target_fps": fps, "target_frames": iterations, "shortfall_frames": 0,
                       "producer_seconds": duration},
        }

    def run_case(self, alter=None):
        def fake_run(command, **kwargs):
            self.calls.append((command, kwargs))
            index = len(self.calls) - 1
            payload = self.payload(float(command[-1]) * .90, True) if index == 3 else self.payload((120, 100, 110)[index])
            if alter:
                alter(index, payload)
            return subprocess.CompletedProcess(command, 0, json.dumps(payload), "diagnostic")
        with tempfile.TemporaryDirectory() as tmp, patch.object(runner, "run_cmd", side_effect=fake_run):
            result = runner.run_scenario(
                repo_root=Path(tmp), executable_dir=Path(tmp), results_dir=Path(tmp)/"results",
                profile=self.profile, spec=self.spec, baseline=self.baseline,
                timeout_sec=10, iterations_override=1,
            )
            artifacts = Path(result.run_meta["artifacts"])
            self.assertTrue((artifacts/"unpaced-1.stdout.json").exists())
            return result

    def test_median_run_metrics_and_separate_paced_json_are_retained(self):
        result = self.run_case()
        self.assertEqual(result.status, schema.ResultStatus.PASS)
        self.assertAlmostEqual(result.metrics["throughput"], 110)
        self.assertEqual(result.metrics["p50"], 11)
        self.assertEqual(result.run_meta["median_run"], 3)
        self.assertEqual(len(result.run_meta["runs"]), 4)
        self.assertIn("completion", result.run_meta["runs"][3]["payload"])
        self.assertEqual(self.calls[-1][0][-2], "--median-fps")
        self.assertAlmostEqual(float(self.calls[-1][0][-1]), 110)
        self.assertEqual(self.calls[-1][1]["timeout_sec"], 300)
        self.assertNotIn("SIMA_PERF_ITERS", self.calls[0][1]["env"])

    def test_sender_loss_cannot_pass_or_continue_to_pacing(self):
        def lose(index, payload):
            if index == 1:
                payload["counts"]["received_packets"] -= 1
        result = self.run_case(lose)
        self.assertEqual(result.status, schema.ResultStatus.FAIL)
        self.assertEqual(len(self.calls), 2)
        self.assertIn("sender/receiver", result.run_meta["error"])

    def test_paced_shortfall_fails_even_when_process_returns_zero(self):
        result = self.run_case(lambda index, payload: payload["pacing"].update(shortfall_frames=1) if index == 3 else None)
        self.assertEqual(result.status, schema.ResultStatus.FAIL)
        self.assertEqual(len(self.calls), 4)
        self.assertIn("shortfall", result.run_meta["error"])

    def test_mismatched_reference_does_not_become_a_regression_result(self):
        variants = []
        for key, value in (("sha256", "b" * 64), ("layout", {"y_stride": 1344})):
            workload = json.loads(json.dumps(self.workload))
            workload["input_fingerprint"][key] = value
            variants.append({"workload": workload})
        variants.append({"native_encoder_settings": {"num-output-buffers": "8"}})
        for variant in variants:
            with self.subTest(variant=variant):
                self.calls.clear()
                result = self.run_case(lambda index, payload: payload.update(variant))
                self.assertEqual(result.failure_class, schema.FailureClass.HARNESS_ERROR)
                self.assertEqual(len(self.calls), 1)
                self.assertIn("saved Core reference", result.run_meta["error"])

    def test_only_median_compares_to_saved_reference(self):
        self.baseline = replace(self.baseline, metrics_thresholds=replace(
            self.baseline.metrics_thresholds, throughput_min=123,
        ))
        result = self.run_case()
        self.assertEqual(result.reason_code, schema.ReasonCode.REGRESSION_THROUGHPUT)
        self.assertEqual(len(self.calls), 4)

        self.baseline = replace(self.baseline, metrics_thresholds=replace(
            self.baseline.metrics_thresholds, throughput_min=100, p50_max=1, p95_max=1,
        ))
        self.calls.clear()
        result = self.run_case()
        self.assertEqual(result.status, schema.ResultStatus.PASS)
        self.assertEqual(result.run_meta["warnings"], ["REGRESSION_P50", "REGRESSION_P95"])
        self.calls.clear()
        with patch.dict(runner.os.environ, {"SIMA_PERF_ENCODER_QUALIFICATION": "1"}):
            result = self.run_case()
        self.assertEqual(result.reason_code, schema.ReasonCode.REGRESSION_P50)
        self.assertEqual(result.run_meta["regression_reasons"], ["REGRESSION_P50", "REGRESSION_P95"])

    def test_fractional_h264_dma_references_match_commands(self):
        root = Path(__file__).resolve().parents[1] / "baselines/v2/modalix_encoder"
        cases = [s for s in runner.ENCODER_SCENARIOS if "30000/1001" in s.args]
        self.assertEqual({s.args[1] for s in cases}, {"standalone", "raw-sender"})
        for spec in cases:
            data = json.loads((root / f"{spec.scenario_id}.json").read_text())
            baseline = schema.parse_scenario_baseline(data)
            self.assertEqual(baseline.scenario_id, spec.scenario_id)
            self.assertGreater(baseline.metrics_thresholds.first_au_ms_max, 0)
            workload = baseline.encoder_reference["workload"]
            self.assertEqual((workload["input_fps"], workload["input_fps_den"]), (30000, 1001))

    def test_first_access_unit_limit_uses_median_of_three_cold_starts(self):
        self.baseline = replace(self.baseline, metrics_thresholds=replace(
            self.baseline.metrics_thresholds, first_au_ms_max=28))
        def measure(first):
            self.calls.clear()
            return self.run_case(lambda i, row: row.update(first_au_ms=first[i]))

        self.assertEqual(measure([28, 28, 45, 50]).status, schema.ResultStatus.PASS)
        late = measure([29, 29, 20, 10])
        self.assertEqual(late.reason_code, schema.ReasonCode.REGRESSION_STARTUP)
        self.assertEqual(late.run_meta["median_first_au_ms"], 29)
        self.assertEqual(measure([0, 10, 10, 10]).reason_code, schema.ReasonCode.HARNESS_SCHEMA_INVALID)
        self.calls.clear()
        self.assertEqual(self.run_case().reason_code, schema.ReasonCode.HARNESS_SCHEMA_INVALID)

    def test_encoder_references_cannot_omit_identity_or_allow_zero_fps_or_loss(self):
        good = asdict(self.baseline)
        self.assertEqual(schema.parse_scenario_baseline(good), self.baseline)
        for field, value in (("throughput_min", 0), ("p50_max", 0), ("p95_max", 0),
                             ("regression_tolerance_percent", 11),
                             ("input_drop_count_max", 1), ("output_drop_count_max", 1)):
            bad = asdict(self.baseline)
            bad["metrics_thresholds"][field] = value
            with self.subTest(field=field), self.assertRaises(schema.SchemaError):
                schema.parse_scenario_baseline(bad)
        missing_input = asdict(self.baseline)
        del missing_input["encoder_reference"]["workload"]["input_fingerprint"]
        with self.assertRaises(schema.SchemaError):
            schema.parse_scenario_baseline(missing_input)
        del good["encoder_reference"]
        with self.assertRaises(schema.SchemaError):
            schema.parse_scenario_baseline(good)

    def test_unknown_completion_stops_before_next_encoder_owner(self):
        for status in ("timeout", "unknown", "completed"):
            with self.subTest(status=status), tempfile.TemporaryDirectory() as tmp:
                owned = {"status": status, "retirement_proven": False,
                         "returncode": 0, "stdout": "partial payload", "stderr": "retained owner"}
                launch = Mock(return_value=owned)
                with patch.dict(runner.os.environ, {"SIMA_HARDWARE_SUPERVISOR_SOCKET": "fixture"}), \
                     patch.object(runner, "hardware_runner", return_value=launch), \
                     patch.object(runner, "run_cmd", side_effect=AssertionError("local target execution")):
                    result = runner.run_encoder_scenario(
                        repo_root=Path(tmp), executable_dir=Path(tmp), results_dir=Path(tmp)/"results",
                        profile=self.profile, spec=self.spec, baseline=self.baseline, timeout_sec=10)
                self.assertEqual(launch.call_count, 1)
                self.assertEqual(result.status, schema.ResultStatus.FAIL)
                self.assertTrue(result.run_meta["hardware_fail_stop"])
                self.assertEqual(result.run_meta["runs"][0]["supervisor"], owned)
                self.assertEqual((Path(result.run_meta["artifacts"])/"unpaced-1.stderr.log").read_text(),
                                 "retained owner")

    def test_direct_execution_without_socket_keeps_four_runs_on_every_architecture(self):
        for architecture in ("x86_64", "aarch64", "arm64"):
            with self.subTest(architecture=architecture), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                marker = root / "children.jsonl"
                executable = root / self.spec.target
                payloads = [self.payload(rate) for rate in (120, 100, 110)]
                payloads.append(self.payload(payloads[2]["throughput"] * .90, True))
                # Real subprocesses emit synthetic control-flow fixtures, never encoder work.
                executable.write_text(
                    "#!/usr/bin/env python3\nimport json, os, pathlib, sys\n"
                    f"marker = pathlib.Path({str(marker)!r})\n"
                    "index = len(marker.read_text().splitlines()) if marker.exists() else 0\n"
                    "with marker.open('a') as stream:\n"
                    "    stream.write(json.dumps({'args': sys.argv[1:], 'cwd': os.getcwd(), "
                    "'iterations': os.environ.get('SIMA_PERF_ITERS')}) + '\\n')\n"
                    f"print(json.dumps({payloads!r}[index]))\n"
                )
                executable.chmod(0o755)
                environment = {"PATH": runner.os.environ["PATH"], "SIMA_PERF_ITERS": "999"}
                with patch("platform.machine", return_value=architecture), \
                     patch.dict(runner.os.environ, environment, clear=True), \
                     patch.object(runner, "hardware_runner", side_effect=AssertionError("unexpected guard")), \
                     patch.object(runner, "run_cmd", wraps=runner.run_cmd) as launch:
                    result = runner.run_encoder_scenario(
                        repo_root=root, executable_dir=root, results_dir=root / "results",
                        profile=self.profile, spec=self.spec, baseline=self.baseline, timeout_sec=10)
                self.assertEqual(result.status, schema.ResultStatus.PASS, result.run_meta)
                self.assertEqual(launch.call_count, 4)
                children = [json.loads(line) for line in marker.read_text().splitlines()]
                self.assertEqual(len(children), 4)
                self.assertEqual(children[-1]["args"][-2], "--median-fps")
                self.assertEqual(float(children[-1]["args"][-1]), payloads[2]["throughput"])
                self.assertEqual(children[0]["args"][-2], "--capture")
                for child, call in zip(children, launch.call_args_list):
                    self.assertEqual(child["args"][:len(self.spec.args)], list(self.spec.args))
                    self.assertEqual(child["cwd"], str(root))
                    self.assertIsNone(child["iterations"])
                    self.assertEqual(call.kwargs["timeout_sec"], 300)

    def test_explicit_invalid_guard_never_falls_back_to_direct_execution(self):
        with tempfile.TemporaryDirectory() as tmp:
            for endpoint in ("", str(Path(tmp) / "missing.sock")):
                with self.subTest(endpoint=endpoint), \
                     patch.dict(runner.os.environ, {"SIMA_HARDWARE_SUPERVISOR_SOCKET": endpoint}), \
                     patch.object(runner, "run_cmd") as launch:
                    result = runner.run_encoder_scenario(
                        repo_root=Path(tmp), executable_dir=Path(tmp), results_dir=Path(tmp)/"results",
                        profile=self.profile, spec=self.spec, baseline=self.baseline, timeout_sec=10)
                launch.assert_not_called()
                self.assertEqual(result.failure_class, schema.FailureClass.ENV_BROKEN)
                self.assertTrue(result.run_meta["hardware_fail_stop"])
                self.assertEqual(len(result.run_meta["runs"]), 1)

    def test_failed_and_timed_out_processes_retain_diagnostics(self):
        with tempfile.TemporaryDirectory() as tmp:
            kwargs = dict(repo_root=Path(tmp), executable_dir=Path(tmp), results_dir=Path(tmp)/"results",
                          profile=self.profile, spec=self.spec, baseline=self.baseline, timeout_sec=10)
            with patch.object(runner, "run_cmd", return_value=subprocess.CompletedProcess([], 77, "partial", "missing native plugin")):
                result = runner.run_encoder_scenario(**kwargs)
            self.assertEqual(result.status, schema.ResultStatus.FAIL)
            self.assertEqual(result.run_meta["runs"][0]["exit_code"], 77)
            with patch.object(runner, "run_cmd", side_effect=subprocess.TimeoutExpired("encoder", 300, output=b"partial")):
                result = runner.run_encoder_scenario(**kwargs)
            self.assertEqual(result.reason_code, schema.ReasonCode.ENV_TIMEOUT)
            self.assertEqual((Path(result.run_meta["artifacts"])/"unpaced-1.stdout.json").read_text(), "partial")


if __name__ == "__main__":
    unittest.main()
