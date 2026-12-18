from __future__ import annotations

import os
import json
import re
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import yaml


ROOT = Path(__file__).resolve().parents[2]
WORKFLOW = ROOT / ".github/workflows/vulcan-ci.yml"


# Standard keeps its artifact name; each sanitizer call in one run gets its own.
MODE_DIST = ("${{ (inputs.build_mode || 'standard') == 'standard' && 'neat-core-dist' "
             "|| format('neat-core-dist-{0}', inputs.build_mode) }}")


def job_block(name: str) -> str:
    workflow = WORKFLOW.read_text(encoding="utf-8")
    match = re.search(
        rf"(?ms)^  {re.escape(name)}:\n(?P<body>.*?)(?=^  [a-zA-Z0-9_-]+:\n|\Z)",
        workflow,
    )
    if match is None:
        raise AssertionError(f"Workflow job not found: {name}")
    return match.group("body")


class VulcanCiDocsOnlyTests(unittest.TestCase):
    def test_devkit_uses_platform_resolved_runner_group(self) -> None:
        resolver = yaml.safe_load(job_block("resolve-test-runner"))
        self.assertEqual(
            resolver["uses"],
            "sima-neat/.github/.github/workflows/vulcan-resolve-modalix-runner.yml@main",
        )
        self.assertEqual({key: resolver["with"][key] for key in ("legacy_runner_group", "versioned_runner_group_prefix")}, {
            "legacy_runner_group": "modalix-devkit",
            "versioned_runner_group_prefix": "modalix-devkit-",
        })
        self.assertEqual(resolver["needs"], ["detect-changes", "resolve-vulcan-config", "build"])
        self.assertEqual(resolver["with"]["manifest_artifact"], MODE_DIST)
        self.assertEqual(resolver["with"]["manifest_path"], "scheduler-sdk-policy.json")
        self.assertEqual(resolver["with"]["shared_workflow_ref"], "main")
        self.assertIs(resolver["with"]["allow-version-fallback"], False)
        self.assertEqual(resolver["secrets"]["app_id"], "${{ secrets.NEAT_RELEASES_APP_ID }}")
        # Sanitizer builds resolve their DevKit with the same resolver, from their own build.
        self.assertEqual(resolver["if"], "${{ needs.detect-changes.outputs.docs_only != 'true' }}")
        devkit = yaml.safe_load(job_block("test-devkit-shard"))
        self.assertEqual(devkit["runs-on"]["group"],
                         "${{ needs.resolve-test-runner.outputs.modalix_runner_group }}")

    def test_devkit_target_uses_dependency_sdk_policy(self) -> None:
        resolver = yaml.safe_load(job_block("resolve-test-runner"))
        dependencies = json.loads((ROOT / "deps/manifest.json").read_text())
        self.assertEqual(resolver["with"]["manifest_artifact"], MODE_DIST)
        self.assertEqual(resolver["with"]["manifest_path"], "scheduler-sdk-policy.json")
        self.assertNotIn("elxr_version", dependencies)
        self.assertEqual(dependencies["scheduler"], {"policy": "snap"})
        self.assertIn("--output dist/scheduler-sdk-policy.json", (ROOT / "build.sh").read_text())

    def test_devkit_guard_requires_actual_selected_firmware_without_fallback(self) -> None:
        expected_firmware = "3.0.0_master_B2501"
        guard = yaml.safe_load(job_block("test-devkit-shard"))["steps"][0]
        script = guard["run"].split("<<'PYFIRMWARE'\n", 1)[1].rsplit("\nPYFIRMWARE", 1)[0]
        for firmware, fallback, accepted in (
            (expected_firmware, "false", True),
            ("3.0.0_master_B2499", "false", False),
            (expected_firmware, "true", False),
            ("", "false", False),
        ):
            with self.subTest(firmware=firmware, fallback=fallback), \
                    mock.patch.dict(os.environ, {
                        "EXPECTED_ELXR_VERSION": expected_firmware,
                        "VERSION_FALLBACK": fallback, "RUNNER_NAME": "fixture",
                    }), \
                    mock.patch.object(Path, "is_file", return_value=True), \
                    mock.patch.object(Path, "read_text", return_value=f"SIMA_BUILD_VERSION={firmware}\n"):
                if accepted:
                    exec(compile(script, "devkit-firmware-guard", "exec"), {})
                else:
                    with self.assertRaises(SystemExit):
                        exec(compile(script, "devkit-firmware-guard", "exec"), {})

    def test_devkit_labels_preserve_capabilities_and_artifact_environment(self) -> None:
        devkit = yaml.safe_load(job_block("test-devkit-shard"))
        env = "needs.resolve-vulcan-config.outputs.vulcan_env"
        self.assertEqual(devkit["runs-on"]["labels"],
                         "${{ matrix.labels }}")
        resolver = yaml.safe_load(job_block("resolve-test-runner"))
        self.assertEqual(json.loads(resolver["with"]["runner-labels"]), [
            "self-hosted", "Linux", "ARM64", "modalix",
            "vulcan-${{ " + env + " == 'prod' && 'production' || " + env + " }}",
        ])
        guard = devkit["steps"][0]
        self.assertEqual(guard["name"], "Verify selected DevKit firmware")
        self.assertEqual(guard["env"]["EXPECTED_ELXR_VERSION"],
                         "${{ needs.resolve-test-runner.outputs.devkit_firmware }}")
        # Human-readable runner labels must not change the resolved publisher
        # environment, SDK selection, or artifact-acquisition environment.
        self.assertEqual(devkit["env"]["VULCAN_ENV"], "${{ " + env + " }}")
        self.assertEqual(
            yaml.safe_load(job_block("resolve-vulcan-config"))["with"]["vulcan_env"],
            "${{ vars.VULCAN_ENV || 'production' }}",
        )

    def test_docs_only_configures_without_runtime_but_real_analysis_requires_it(self) -> None:
        # These are real source configurations, not an empty stand-in project
        # or an imported Scheduler stub. Keep host checks out of the SDK's
        # cross-compiler environment; the product build remains unchanged.
        cmake = shutil.which("cmake")
        compiler = shutil.which("c++")
        self.assertIsNotNone(cmake, "Host tooling tests require CMake")
        self.assertIsNotNone(compiler, "Host tooling tests require a C++ compiler")
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            env = {"PATH": os.environ["PATH"], "HOME": temporary, "LANG": "C"}
            # Reuse the exact tree in both directions: CMake caches mode options.
            build = root / "reused-build"
            for iteration, docs_only in enumerate((True, False, True)):
                with self.subTest(docs_only=docs_only):
                    result = subprocess.run(
                        [cmake, "-S", str(ROOT), "-B", str(build),
                         "-G", "Unix Makefiles", f"-DCMAKE_CXX_COMPILER={compiler}",
                         "-DSIMANEAT_BUILD_DOCS=ON",
                         f"-DSIMANEAT_DOCS_ONLY_CONFIGURE={'ON' if docs_only else 'OFF'}",
                         f"-DSIMANEAT_CPP_TIDY={'OFF' if docs_only else 'ON'}",
                         "-DSIMANEAT_BUILD_TESTS=OFF",
                         "-DSIMANEAT_BUILD_TUTORIALS=OFF",
                         "-DCMAKE_DISABLE_FIND_PACKAGE_SimaScheduler=TRUE",
                         "-DCMAKE_DISABLE_FIND_PACKAGE_SimaLMM=TRUE"],
                        env=env, text=True, capture_output=True)
                    if docs_only:
                        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                        targets = subprocess.run(
                            [cmake, "--build", str(build), "--target", "help"],
                            env=env, text=True, capture_output=True)
                        self.assertEqual(targets.returncode, 0, targets.stderr)
                        self.assertNotIn("sima_neat", targets.stdout)
                        if iteration == 0:
                            self.assertNotIn("... package", targets.stdout)
                        # CMake may retain a package target from the intervening
                        # failed configure's CPackConfig.cmake. Docs mode never
                        # invokes it; no runtime build targets may survive.
                    else:
                        self.assertNotEqual(result.returncode, 0)
                        self.assertIn("SimaScheduler", result.stderr)
                        self.assertIn("REQUIRED", result.stderr)

    def test_localization_runs_independently_of_docs_only_detection(self) -> None:
        localization = job_block("documentation-localization")

        self.assertNotIn("needs:", localization)
        self.assertNotIn("if:", localization)
        self.assertIn(
            "run: bash scripts/ci/check_documentation_localization.sh", localization
        )
        self.assertIn("doxygen docs/doxygen/Doxyfile", localization)

    def test_protected_branch_pushes_are_never_docs_only(self) -> None:
        detect = job_block("detect-changes")

        self.assertIn(
            '[[ "${GITHUB_REF_NAME}" == "develop" || "${GITHUB_REF_NAME}" == "main" ]]',
            detect,
        )
        self.assertIn(
            'echo "Protected branch push; treating changeset as code-impacting."',
            detect,
        )
        self.assertNotIn("github.event.before", detect)

    def test_core_build_skips_docs_only_changes(self) -> None:
        build = job_block("build")

        self.assertIn("- detect-changes", build)
        self.assertIn("needs.detect-changes.outputs.docs_only != 'true'", build)

    def test_pcie_package_matrix_skips_docs_only_changes(self) -> None:
        build_pcie = job_block("build-pciehost-packages")

        self.assertIn("- detect-changes", build_pcie)
        self.assertIn(
            "needs.detect-changes.outputs.docs_only != 'true'", build_pcie
        )

    def test_pcie_hardware_job_runs_for_standard_code_changes(self) -> None:
        hardware = yaml.safe_load(job_block("test-pciehost-hardware"))
        self.assertEqual(hardware["name"], "Test PCIe Host Hardware")
        self.assertEqual(hardware["if"],
                         "${{ !cancelled() && (inputs.build_mode || 'standard') == 'standard' "
                         "&& needs.detect-changes.outputs.docs_only != 'true' "
                         "&& needs.build.result == 'success' && needs.build-pciehost-packages.result == 'success' "
                         "&& ((inputs.validation_only && needs.publish-vulcan-artifacts.result == 'skipped' "
                         "&& needs.publish-pciehost-package.result == 'skipped') "
                         "|| (!inputs.validation_only && needs.publish-vulcan-artifacts.result == 'success' "
                         "&& needs.publish-pciehost-package.result == 'success')) }}")
        self.assertEqual(hardware["runs-on"], ["self-hosted", "Linux", "X64", "pcie", "3.0.0-pcie-test"])
        self.assertEqual(hardware["env"]["SIMAPCIE_CARD_HOST"], "10.0.0.2")
        self.assertEqual(hardware["env"]["DEVKIT_PASSWORD"], "${{ secrets.DEVKIT_PASSWORD }}")
        self.assertEqual(hardware["env"]["SUDO_PASSWORD"], "${{ secrets.PCIEHOST_SUDO_PASSWORD }}")

    def test_pcie_hardware_job_retains_complete_qualification_steps(self) -> None:
        hardware = yaml.safe_load(job_block("test-pciehost-hardware"))
        commands = [step.get("run", "") for step in hardware["steps"]]
        previous = -1
        for script in (
            "preflight.sh", "pcie-setup.sh", "prepare_card_prerequisites.sh",
            "check_card_compatibility.sh", "install_host_package.sh", "install_host_test_deps.sh",
            "install_card_runtime.sh", "extract_extras.sh", "resolve_assets.sh", "verify_card_runtime.sh",
            "prepare_pcie_genai_models.sh", "run_ctest.sh", "run_pytest.sh", "collect_artifacts.sh",
        ):
            with self.subTest(script=script):
                matches = [index for index, command in enumerate(commands) if script in command]
                self.assertEqual(len(matches), 1)
                self.assertGreater(matches[0], previous)
                previous = matches[0]
        cleanup = [step for step in hardware["steps"] if "cleanup_queue.sh" in step.get("run", "")]
        self.assertTrue(any(step.get("if") == "${{ always() }}" for step in cleanup))
        self.assertTrue(any(step.get("uses", "").startswith("actions/upload-artifact@")
                            and step.get("if") == "${{ always() }}" for step in hardware["steps"]))


def sanitizer_step(name: str) -> dict:
    steps = yaml.safe_load(job_block("test-sanitizer"))["steps"]
    [step] = [step for step in steps if step.get("name") == name]
    return step


def run_step(step: dict, cwd: Path, env: dict) -> subprocess.CompletedProcess:
    if "retry_artifact_install.sh" in step["run"]:
        target = cwd / "scripts/ci/retry_artifact_install.sh"
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / "scripts/ci/retry_artifact_install.sh", target)
    # The shell GitHub uses for a run step on Linux.
    return subprocess.run(["bash", "--noprofile", "--norc", "-eo", "pipefail", "-c", step["run"]],
                          cwd=cwd, env={"PATH": f"{cwd / 'bin'}:/usr/bin:/bin", **env},
                          text=True, capture_output=True)


def stub(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("#!/bin/bash\n" + text)
    path.chmod(0o755)


class SanitizerLaneTests(unittest.TestCase):
    def test_each_mode_builds_publishes_and_tests_its_own_package(self) -> None:
        build = yaml.safe_load(job_block("build"))
        publish = yaml.safe_load(job_block("publish-vulcan-artifacts"))
        self.assertEqual(build["with"]["artifact_name"], MODE_DIST)
        self.assertEqual(publish["with"]["artifact_pattern"], MODE_DIST)
        self.assertEqual(publish["with"]["artifact_folder"],
                         "${{ (inputs.build_mode || 'standard') == 'standard' && '.' "
                         "|| format('core-{0}', inputs.build_mode) }}")
        sanitizer = yaml.safe_load(job_block("test-sanitizer"))
        # A skipped check on a standard run must not show an unrendered expression.
        self.assertEqual(sanitizer["name"], "Sanitizer gate")
        self.assertEqual(sanitizer["needs"],
                         ["resolve-vulcan-config", "resolve-test-runner", "publish-vulcan-artifacts"])
        self.assertEqual(sanitizer["runs-on"]["group"],
                         "${{ needs.resolve-test-runner.outputs.modalix_runner_group }}")
        # The same firmware guard, storage cleanup and environment as the standard DevKit shards.
        shard = yaml.safe_load(job_block("test-devkit-shard"))
        self.assertEqual(sanitizer["steps"][0], shard["steps"][0])
        cleanup = "Pre-install devkit storage cleanup"
        self.assertEqual(sanitizer_step(cleanup), next(s for s in shard["steps"] if s.get("name") == cleanup))
        self.assertEqual(sanitizer["env"]["VULCAN_ENV"], shard["env"]["VULCAN_ENV"])
        self.assertEqual(sanitizer_step("Download this run's sanitizer package")["with"]["name"],
                         "neat-core-dist-${{ inputs.build_mode }}")
        self.assertEqual(sanitizer_step("Prepare ResNet-50 package")["if"],
                         "${{ inputs.build_mode == 'asan-ubsan' }}")
        self.assertEqual(sanitizer_step("Run sanitizer gate")["run"],
                         'bash scripts/ci/run_sanitizer_gate.sh --mode "${BUILD_MODE}" '
                         '--test-dir "$(cat _work/test_dir.txt)"')
        caller = yaml.safe_load((ROOT / ".github/workflows/sanitizers.yml").read_text())
        matrix = caller["jobs"]["sanitizer"]
        # The shared runner resolver uploads one fixed-name artifact: the modes must not overlap.
        self.assertEqual(matrix["strategy"], {"fail-fast": False, "max-parallel": 1,
                                              "matrix": {"build_mode": ["asan-ubsan", "tsan"]}})
        self.assertEqual(matrix["uses"], "./.github/workflows/vulcan-ci.yml")
        promote = yaml.safe_load(job_block("promote-latest-tag"))
        self.assertIn("(inputs.build_mode || 'standard') == 'standard'", promote["if"])
        # Without the mode each leg would build, publish and promote a standard package.
        self.assertEqual(matrix["with"], {"build_mode": "${{ matrix.build_mode }}"})
        self.assertEqual(matrix["secrets"], "inherit")
        # A called workflow cannot gain permissions that its caller does not grant.
        self.assertEqual(caller["permissions"], yaml.safe_load(WORKFLOW.read_text())["permissions"])
        # The scheduled dispatcher only starts a workflow run.
        self.assertEqual(caller["jobs"]["dispatch-develop"]["permissions"], {"actions": "write"})
        self.assertFalse((ROOT / ".github/workflows/vulcan-fuzz-nightly.yml").exists())
        # Only sanitizers.yml starts sanitizer builds, so two runs of one mode cannot share a folder.
        triggers = yaml.safe_load(WORKFLOW.read_text())[True]
        self.assertIn("build_mode", triggers["workflow_call"]["inputs"])
        self.assertNotIn("build_mode", triggers["workflow_dispatch"]["inputs"])

    def test_sanitizer_gate_runs_only_for_a_published_sanitizer_package(self) -> None:
        condition = yaml.safe_load(job_block("test-sanitizer"))["if"]
        expression = re.fullmatch(r"\$\{\{ (.*) \}\}", condition)[1]
        self.assertNotIn("!=", expression)
        for mode in ("asan-ubsan", "tsan", "standard", ""):
            for publish in ("success", "failure", "skipped"):
                for resolve in ("success", "failure", "skipped"):
                    for cancelled in (False, True):
                        values = {"cancelled()": cancelled, "inputs.build_mode": mode,
                                  "needs.publish-vulcan-artifacts.result": publish,
                                  "needs.resolve-test-runner.result": resolve}
                        python = expression
                        for key, value in values.items():
                            python = python.replace(key, repr(value))
                        python = python.replace("&&", " and ").replace("||", " or ").replace("!", " not ")
                        runs = eval(python, {"__builtins__": {}}, {"true": True, "false": False})
                        with self.subTest(mode=mode, publish=publish, resolve=resolve,
                                          cancelled=cancelled):
                            self.assertIs(bool(runs), mode in ("asan-ubsan", "tsan") and not cancelled
                                          and publish == "success" and resolve == "success")

    def test_model_fixture_must_be_a_file_accessible_from_ctest(self) -> None:
        nightly = yaml.safe_load((ROOT / ".github/workflows/test-stress-nightly.yml").read_text())
        name = "Prepare ResNet-50 package"
        [stress] = [s for s in nightly["jobs"]["stress-gate"]["steps"] if s.get("name") == name]
        for step in (stress, sanitizer_step(name)):
            with tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                (root / "scripts").symlink_to(ROOT / "scripts", target_is_directory=True)
                output = root / "github-env"
                env = {"GITHUB_ENV": str(output), "SIMA_RESNET50_TAR": "."}
                self.assertNotEqual(run_step(step, root, env).returncode, 0)
                model = root / "model file.tar.gz"
                env["SIMA_RESNET50_TAR"] = model.name
                model.touch()
                self.assertNotEqual(run_step(step, root, env).returncode, 0)
                model.write_bytes(b"model")
                model.chmod(0)
                # Root can still open mode-000 files.
                if not os.access(model, os.R_OK):
                    self.assertNotEqual(run_step(step, root, env).returncode, 0)
                model.chmod(0o600)
                self.assertEqual(run_step(step, root, env).returncode, 0)
                self.assertEqual(output.read_text(), f"SIMA_RESNET50_TAR={model}\n")

    def test_standard_restore_is_staged_before_install_and_runs_even_after_failure(self) -> None:
        steps = yaml.safe_load(job_block("test-sanitizer"))["steps"]
        stage = sanitizer_step("Stage standard Core for restoration")
        install = sanitizer_step("Install this run's sanitizer publication")
        restore = sanitizer_step("Restore standard Core")
        cleanup = sanitizer_step("Clean staged Core packages")
        self.assertLess(steps.index(stage), steps.index(install))
        self.assertEqual(steps[-3:], [sanitizer_step("Run sanitizer gate"), restore, cleanup])
        self.assertEqual(restore["if"], "${{ always() && steps.instrument.outputs.restore == 'true' }}")
        self.assertEqual(install["id"], "instrument")
        self.assertEqual(restore["env"]["DEVKIT_PASSWORD"], "${{ secrets.DEVKIT_PASSWORD }}")
        self.assertEqual(cleanup["if"], "${{ always() && steps.stage.outcome != 'skipped' }}")
        self.assertEqual(stage["id"], "stage")
        for failure in ("stage", "install", "verify", "retry", "none"):
            with self.subTest(failure=failure), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                env = {"VULCAN_ENV": "staging", "GITHUB_HEAD_REF": "feature/x",
                       "GITHUB_SHA": "a" * 40, "FAIL": failure}
                (root / "_work").mkdir()
                stub(root / "bin/python3", """
echo "$*" >> calls
if [[ "$1" == tools/ci/acquire_core_qualification.py ]]; then
  mkdir _work/standard
  [[ $FAIL != stage ]]
else
  [[ $FAIL != verify ]]
fi
""")
                stub(root / "bin/sleep", "exit 0")
                result = run_step(stage, root, env)
                self.assertEqual(result.returncode == 0, failure != "stage", result.stderr)
                log = (root / "calls").read_text()
                self.assertIn("--branch feature/x --commit " + env["GITHUB_SHA"], log)
                self.assertIn("--environment staging --output _work/standard --require-source-commit", log)
                self.assertIn("--write-package-inventory _work/standard.json", log)
                if failure != "stage":
                    stub(root / "_work/standard/install_neat_framework.sh", """
echo "local $*" >> ../../calls
[[ $FAIL != install ]] && [[ $FAIL != retry || -f retried ]] && exit 0
touch retried
exit 1
""")
                    result = run_step(restore, root, env)
                    self.assertEqual(result.returncode == 0, failure in ("none", "retry"), result.stderr)
                    log = (root / "calls").read_text()
                    self.assertEqual(log.count("local --local"), {"install": 4, "retry": 2}.get(failure, 1))
                    if failure != "install":
                        self.assertIn("--read-package-inventory _work/standard.json --verify-installed", log)
                (root / "_work/producer").mkdir()
                self.assertEqual(run_step(cleanup, root, env).returncode, 0)
                self.assertFalse((root / "_work/standard").exists())
                self.assertFalse((root / "_work/producer").exists())

    def test_install_reads_only_this_runs_publication(self) -> None:
        step = sanitizer_step("Install this run's sanitizer publication")
        # The installer needs the DevKit's sudo password, as in the standard install.
        self.assertEqual(step["env"]["DEVKIT_PASSWORD"], "${{ secrets.DEVKIT_PASSWORD }}")
        for mode in ("asan-ubsan", "tsan"):
            for published, curl_status, failed_installs, installed in (
                    ("this run", 0, 4, False), ("this run", 0, 0, True), ("this run", 0, 1, True), ("older build", 0, 0, False),
                    ("", 22, 0, False)):
                with self.subTest(mode=mode, published=published, curl_status=curl_status,
                                  failed_installs=failed_installs), \
                        tempfile.TemporaryDirectory() as temporary:
                    root = Path(temporary)
                    calls = root / "calls"
                    stub(root / "bin/curl", f'echo "curl $*" >> {calls}\n'
                         f'[[ {curl_status} == 0 ]] || exit {curl_status}\n'
                         f'printf "%s" "{published}" > "${{@: -1}}"\n')
                    # The resolver prints a notice before its JSON, as sima-cli does.
                    stub(root / "bin/sima-cli", f'echo "sima-cli $*" >> {calls}\n'
                         'if [[ "${@: -1}" == --json ]]; then\n'
                         '  printf \'Environment: board\\n{"metadata_url": "https://artifacts.example/%s/m.json"}\\n\' "$5"\n'
                         '  exit 0\nfi\n'
                         f'[[ "$(cat "$GITHUB_OUTPUT")" == restore=true ]] || echo "not armed" >> {calls}\n'
                         f'[[ ! -e _work/producer ]] || echo "producer copy kept" >> {calls}\n'
                         f'echo x >> {root}/installs\n'
                         f'(( $(wc -l < {root}/installs) > {failed_installs} ))\n')
                    stub(root / "bin/sleep", f'echo "sleep $*" >> {calls}\n')
                    (root / "_work/producer").mkdir(parents=True)
                    (root / "_work/producer/metadata-all.json").write_text("this run")
                    output = root / "output"
                    result = run_step(step, root, {"GITHUB_OUTPUT": str(output),
                                                   "BUILD_MODE": mode, "VULCAN_ENV": "staging",
                                                   "GITHUB_REF_NAME": "feature/x",
                                                   "GITHUB_SHA": "0123456789ab" + "c" * 28})
                    spec = f"core/core-{mode}@feature/x:0123456789ab"
                    install = f"sima-cli install --neat --env staging {spec} -t all"
                    log = calls.read_text()
                    self.assertIn(f"{install} --json\n", log)
                    self.assertIn(f"curl -fsSL https://artifacts.example/{spec}/m.json "
                                  "-o _work/published-metadata-all.json", log)
                    self.assertEqual(result.returncode == 0, installed, result.stderr)
                    attempts = min(4, failed_installs + 1) if published == "this run" else 0
                    self.assertEqual(log.count(f"{install}\n"), attempts)
                    self.assertEqual(output.read_text().strip() if output.exists() else "",
                                     "restore=true" if published == "this run" else "")
                    self.assertEqual("sleep 10" in log, failed_installs > 0)
                    # Only the metadata comparison needs the producer copy; it must not use DevKit disk.
                    self.assertNotIn("not armed", log)
                    self.assertNotIn("producer copy kept", log)
                    self.assertFalse((root / "_work/producer").exists())
                    if published == "older build":
                        self.assertIn(f"is not this run's {mode} package", result.stderr)

    def test_installed_package_must_carry_the_modes_instrumentation(self) -> None:
        step = sanitizer_step("Locate installed tests and check instrumentation")
        markers = {"asan-ubsan": "__asan_init __ubsan_handle_add_overflow", "tsan": "__tsan_init"}
        for mode in ("asan-ubsan", "tsan"):
            for built, linked, accepted in (("asan-ubsan", True, mode == "asan-ubsan"),
                                            ("tsan", True, mode == "tsan"),
                                            ("asan-only", True, False), (mode, False, False)):
                with self.subTest(mode=mode, built=built, linked=linked), \
                        tempfile.TemporaryDirectory() as temporary:
                    root = Path(temporary)
                    tests = root / "sima-neat-extras/lib/sima-neat/tests"
                    tests.mkdir(parents=True)
                    (tests / "CTestTestfile.cmake").write_text("")
                    content = "__asan_init" if built == "asan-only" else markers[built]
                    library = root / "usr/lib/libsima_neat.so.8"
                    library.parent.mkdir(parents=True)
                    for path in (library, tests / "unit_builder_test",
                                 tests / "graph_validate_report_regression_test"):
                        path.write_text(f"{content}\n")
                    # As in the real packages: unit_builder_test uses Core headers only and does not
                    # link libsima_neat; the regression test does.
                    resolved = f"{library} (0x0)" if linked else "not found"
                    stub(root / "bin/ldd", 'echo "\tlibc.so.6 => /lib/libc.so.6 (0x0)"\n'
                         f'[[ "$1" != */graph_validate_report_regression_test ]] || '
                         f'echo "\tlibsima_neat.so.8 => {resolved}"\n')
                    # readelf --dyn-syms -W: the symbol name is the eighth field.
                    stub(root / "bin/readelf", 'for s in $(cat "${@: -1}"); do '
                         'echo "  1: 0 0 NOTYPE GLOBAL DEFAULT UND $s"; done\n')
                    (root / "_work").mkdir()
                    result = run_step(step, root, {"BUILD_MODE": mode, "GITHUB_WORKSPACE": str(root)})
                    self.assertEqual(result.returncode == 0, accepted, result.stdout + result.stderr)
                    if accepted:
                        self.assertEqual((root / "_work/test_dir.txt").read_text().strip(), str(tests))
                    elif linked:
                        self.assertIn(f"this is not a {mode} build", result.stderr)
                    else:
                        self.assertIn(f"{tests}/graph_validate_report_regression_test", result.stderr)
                        self.assertIn("libsima_neat.so.8 => not found", result.stderr)


if __name__ == "__main__":
    unittest.main()
