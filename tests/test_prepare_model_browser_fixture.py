import importlib.util
import io
import json
import os
import stat
import sys
import tempfile
import textwrap
import unittest
from unittest import mock
import zipfile
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "ci" / "prepare_model_browser_fixture.py"
SPEC = importlib.util.spec_from_file_location("prepare_model_browser_fixture", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)

MPK = b"resnet mpk bytes"


def write_zip(path: Path, members: dict[str, bytes]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w") as archive:
        for name, data in members.items():
            archive.writestr(name, data)
    return path


def fake_cli(directory: Path, body: str) -> str:
    script = directory / "sima-cli"
    script.write_text("#!/usr/bin/env python3\nimport json, sys\n" + textwrap.dedent(body))
    script.chmod(script.stat().st_mode | stat.S_IEXEC)
    return str(script)


class PrepareModelBrowserFixtureTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.tmp = Path(temp.name)
        self.out = self.tmp / "out"

    def run_main(self, sima_cli: str, model_id: str = "resnet_50", variant: str = "w8a8",
                 extra: list[str] | None = None) -> tuple[int, str, str]:
        stdout, stderr = io.StringIO(), io.StringIO()
        with redirect_stdout(stdout), redirect_stderr(stderr):
            code = MODULE.main([
                "--id", model_id, "--variant", variant, "--output", str(self.out),
                "--sima-cli", sima_cli, *(extra or []),
            ])
        return code, stdout.getvalue(), stderr.getvalue()

    def cli_returning(self, zip_members: dict[str, bytes]) -> str:
        zip_path = write_zip(self.tmp / "dl" / "resnet_50_w8a8_default.zip", zip_members)
        info = {"path": str(zip_path), "run_id": "run-1", "sha256": "abc123"}
        return fake_cli(self.tmp, f"print(json.dumps({info!r}))\n")

    def counting_cli(self, zip_members: dict[str, bytes]) -> tuple[str, Path]:
        zip_path = write_zip(self.tmp / "dl" / "rf_detr_small_w8a8_w16a16_default.zip", zip_members)
        calls = self.tmp / "calls"
        info = {"path": str(zip_path), "run_id": "run-2", "sha256": "def456"}
        body = (f"open({str(calls)!r}, 'a').write('download\\n')\n"
                f"print(json.dumps({info!r}))\n")
        return fake_cli(self.tmp, body), calls

    def test_selects_the_expected_mpk_and_logs_the_package(self):
        cli = self.cli_returning({
            "licenses/LICENSE": b"license",
            "resnet_50_w8a16_mpk.tar.gz": b"other variant",
            "resnet_50_w8a8_mpk.tar.gz": MPK,
        })
        code, stdout, stderr = self.run_main(cli)
        self.assertEqual(code, 0, stderr)
        mpk = Path(stdout.strip())
        self.assertEqual(mpk, self.out / "resnet_50_w8a8_mpk.tar.gz")
        self.assertEqual(mpk.read_bytes(), MPK)
        self.assertIn("run_id=run-1", stderr)
        self.assertIn("sha256=abc123", stderr)

    def home_reporting_cli(self, report: Path) -> str:
        zip_path = write_zip(self.tmp / "dl" / "resnet_50_w8a8_default.zip",
                             {"resnet_50_w8a8_mpk.tar.gz": MPK})
        return fake_cli(self.tmp, f"""            import os
            home = os.environ["HOME"]
            with open({str(report)!r}, "w") as f:
                json.dump({{"home": home, "entries": os.listdir(home)}}, f)
            print(json.dumps({{"path": {str(zip_path)!r}}}))
            """)

    def test_on_github_actions_the_cli_runs_with_an_empty_home(self):
        report = self.tmp / "home-report.json"
        cli = self.home_reporting_cli(report)
        with mock.patch.dict(os.environ, {"GITHUB_ACTIONS": "true"}):
            code, _, stderr = self.run_main(cli)
        self.assertEqual(code, 0, stderr)
        seen = json.loads(report.read_text())
        self.assertEqual(seen["entries"], [])
        self.assertNotEqual(Path(seen["home"]).resolve(), Path.home().resolve())
        self.assertIn(f"empty HOME={seen['home']}", stderr)

    def test_outside_github_actions_the_cli_keeps_the_user_home(self):
        report = self.tmp / "home-report.json"
        cli = self.home_reporting_cli(report)
        user_home = self.tmp / "user-home"
        user_home.mkdir()
        env = {k: v for k, v in os.environ.items() if k != "GITHUB_ACTIONS"}
        env["HOME"] = str(user_home)
        with mock.patch.dict(os.environ, env, clear=True):
            code, _, stderr = self.run_main(cli)
        self.assertEqual(code, 0, stderr)
        self.assertEqual(Path(json.loads(report.read_text())["home"]), user_home)
        self.assertNotIn("empty HOME", stderr)

    def test_missing_mpk_names_what_the_zip_holds(self):
        cli = self.cli_returning({"licenses/LICENSE": b"x", "resnet_50_w8a16_mpk.tar.gz": b"y"})
        code, stdout, stderr = self.run_main(cli)
        self.assertEqual(code, 1)
        self.assertEqual(stdout, "")
        self.assertIn("has no resnet_50_w8a8_mpk.tar.gz; MPKs in it: resnet_50_w8a16_mpk.tar.gz", stderr)

    def test_empty_mpk_is_refused(self):
        cli = self.cli_returning({"resnet_50_w8a8_mpk.tar.gz": b""})
        code, _, stderr = self.run_main(cli)
        self.assertEqual(code, 1)
        self.assertIn("is empty", stderr)

    def test_invalid_zip_is_refused(self):
        bad = self.tmp / "dl" / "bad.zip"
        bad.parent.mkdir(parents=True)
        bad.write_bytes(b"<html>login</html>")
        cli = fake_cli(self.tmp, f"print(json.dumps({{'path': {str(bad)!r}}}))\n")
        code, _, stderr = self.run_main(cli)
        self.assertEqual(code, 1)
        self.assertIn("is not a readable ZIP", stderr)

    def test_cli_failure_reports_its_output(self):
        cli = fake_cli(self.tmp, "print('Error: No such option: --json', file=sys.stderr)\nsys.exit(2)\n")
        code, _, stderr = self.run_main(cli)
        self.assertEqual(code, 1)
        self.assertIn("exited 2", stderr)
        self.assertIn("No such option: --json", stderr)

    def test_non_json_output_is_refused(self):
        cli = fake_cli(self.tmp, "print('Downloaded to somewhere')\n")
        code, _, stderr = self.run_main(cli)
        self.assertEqual(code, 1)
        self.assertIn("did not print JSON", stderr)

    def test_components_come_from_one_download_in_argument_order(self):
        cli, calls = self.counting_cli({
            "rf_detr_small_w8a8_w16a16_backbone_mpk.tar.gz": b"backbone",
            "rf_detr_small_w8a8_w16a16_decoder_mpk.tar.gz": b"decoder",
        })
        code, stdout, stderr = self.run_main(
            cli, "rf_detr_small", "w8a8_w16a16",
            ["--component", "decoder", "--component", "backbone"])
        self.assertEqual(code, 0, stderr)
        paths = [Path(line) for line in stdout.splitlines()]
        self.assertEqual(paths, [
            self.out / "rf_detr_small_w8a8_w16a16_decoder_mpk.tar.gz",
            self.out / "rf_detr_small_w8a8_w16a16_backbone_mpk.tar.gz",
        ])
        self.assertEqual([p.read_bytes() for p in paths], [b"decoder", b"backbone"])
        self.assertEqual(calls.read_text().splitlines(), ["download"])

    def test_missing_component_names_what_the_zip_holds(self):
        cli, _ = self.counting_cli({
            "rf_detr_small_w8a8_w16a16_backbone_mpk.tar.gz": b"backbone",
            "rf_detr_small_w8a8_w16a16_decoder_mpk.tar.gz": b"decoder",
        })
        code, stdout, stderr = self.run_main(
            cli, "rf_detr_small", "w8a8_w16a16", ["--component", "encoder"])
        self.assertEqual(code, 1)
        self.assertEqual(stdout, "")
        self.assertIn(
            "has no rf_detr_small_w8a8_w16a16_encoder_mpk.tar.gz; MPKs in it: "
            "rf_detr_small_w8a8_w16a16_backbone_mpk.tar.gz, "
            "rf_detr_small_w8a8_w16a16_decoder_mpk.tar.gz", stderr)

    def test_a_component_with_a_slash_is_a_zip_member(self):
        cli, calls = self.counting_cli({
            "clip_vit_b_16_w16a16_text_encoder_mpk.tar.gz": b"text",
            "text_encoder/token_embeddings.npy": b"table",
        })
        code, stdout, stderr = self.run_main(
            cli, "clip_vit_b_16", "w16a16",
            ["--component", "text_encoder", "--component", "text_encoder/token_embeddings.npy"])
        self.assertEqual(code, 0, stderr)
        paths = [Path(line) for line in stdout.splitlines()]
        self.assertEqual(paths, [
            self.out / "clip_vit_b_16_w16a16_text_encoder_mpk.tar.gz",
            self.out / "text_encoder" / "token_embeddings.npy",
        ])
        self.assertEqual([p.read_bytes() for p in paths], [b"text", b"table"])
        self.assertEqual(calls.read_text().splitlines(), ["download"])

    def test_a_member_path_outside_the_output_is_refused(self):
        outside = self.tmp / "outside.npy"
        for component in (str(outside), "../outside.npy", "text_encoder/../../outside.npy",
                          "./text_encoder/x.npy"):
            cli, _ = self.counting_cli({component: b"payload"})
            code, stdout, stderr = self.run_main(cli, "clip_vit_b_16", "w16a16",
                                                 ["--component", component])
            self.assertEqual(code, 1, component)
            self.assertEqual(stdout, "")
            self.assertIn("must be a relative path inside the ZIP", stderr)
            self.assertFalse(outside.exists())

    def test_without_components_stdout_is_one_path(self):
        cli = self.cli_returning({"resnet_50_w8a8_mpk.tar.gz": MPK})
        code, stdout, stderr = self.run_main(cli)
        self.assertEqual(code, 0, stderr)
        self.assertEqual(stdout, f"{self.out / 'resnet_50_w8a8_mpk.tar.gz'}\n")

    def test_json_without_a_path_is_refused(self):
        cli = fake_cli(self.tmp, "print(json.dumps({'run_id': 'r'}))\n")
        code, _, stderr = self.run_main(cli)
        self.assertEqual(code, 1)
        self.assertIn("gave no ZIP path", stderr)


if __name__ == "__main__":
    unittest.main()
