"""Exercise the Neat CLI with isolated package, command, and artifact fixtures."""

from __future__ import annotations

import json
import os
import re
import shutil
import signal
import subprocess
import sys
import textwrap
import time
import venv
from pathlib import Path

import pytest


REPO_ROOT = Path(__file__).resolve().parents[2]
NEAT = REPO_ROOT / "scripts" / "neat"
ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")


def write_exe(path: Path, content: str) -> None:
    path.write_text(textwrap.dedent(content), encoding="utf-8")
    path.chmod(0o755)


def run_neat(
    tmp_path: Path, args: list[str], env: dict[str, str], *, script: Path = NEAT,
) -> subprocess.CompletedProcess[str]:
    # CLI fixtures describe the complete environment. In particular, do not
    # inherit a real Insight venv, shell startup file, or package registry.
    merged = {"LC_ALL": "C", **env}
    merged.setdefault("NO_COLOR", "1")
    return subprocess.run(
        [str(script), *args],
        cwd=tmp_path,
        env=merged,
        text=True,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
        timeout=20,
    )


def base_env(tmp_path: Path, bin_dir: Path) -> dict[str, str]:
    home = tmp_path / "home"
    home.mkdir()
    tools = tmp_path / "tools"
    tools.mkdir()
    for name in (
        "awk", "basename", "bash", "cat", "dirname", "env", "find", "grep",
        "head", "mkdir", "mktemp", "python3", "rm", "sed", "sort", "tail", "tar", "tr",
    ):
        executable = shutil.which(name, path="/usr/bin:/bin")
        assert executable is not None, f"required CLI test tool is missing: {name}"
        (tools / name).symlink_to(executable)
    # Block resolve_sima_cli's real /data fallback; individual tests replace
    # this fixture when they need playbooks or update calls.
    if not (bin_dir / "sima-cli").exists():
        make_sima_cli_with_playbooks(bin_dir, output="")
    return {
        "PATH": f"{bin_dir}:{tools}",
        "HOME": str(home),
        "ELXR_SDK_RELEASE_FILE": str(tmp_path / "missing-sdk-release"),
        "NEAT_BUILDINFO_FILE": str(tmp_path / "missing-buildinfo"),
        "NEAT_PACKAGE_BUILDINFO_FILE": str(tmp_path / "missing-package-buildinfo"),
        "NEAT_ARTIFACTS_BASE_URL": "https://core.test",
        "NEAT_INSIGHT_BASE_URL": "https://insight.test",
        "NEAT_PORT_MAP_FILE": str(tmp_path / "missing-port-map.json"),
        "NEAT_INSIGHT_VENV_DIR": str(tmp_path / "missing-insight-venv"),
        "NEAT_SYSTEM_PYTHON": str(tmp_path / "system-python" / "bin" / "python3"),
        "NEAT_MODEL_COMPILER_DIR": str(tmp_path / "missing-model-compiler"),
        "SIMA_CLI_BIN": "",
        "SIMA_CLI_REGISTRY_FILE": str(home / ".sima-cli" / "registry.json"),
        "SYSROOT": str(tmp_path / "missing-sysroot"),
    }


def write_neat_debs(
    cache: Path,
    version: str,
    *,
    core: bool = True,
    dev: bool = True,
) -> None:
    if core:
        (cache / f"sima-neat-{version}-Linux-core.deb").write_text("", encoding="utf-8")
    if dev:
        (cache / f"sima-neat-{version}-Linux-dev.deb").write_text("", encoding="utf-8")


def component_line(stdout: str, name: str) -> str:
    return next(line for line in stdout.splitlines() if ANSI_RE.sub("", line).strip().startswith(name))


def make_curl(
    bin_dir: Path,
    log_path: Path | None = None,
    *,
    insight_channel: str = "main",
    insight_latest_tag: str = "7654321",
    insight_version: str = "0.0.0+main.7654321",
) -> None:
    log_line = f'echo "$url" >> "{log_path}"' if log_path else ":"
    write_exe(
        bin_dir / "curl",
        f"""\
        #!/usr/bin/env bash
        set -euo pipefail
        url="${{@: -1}}"
        {log_line}
        case "$url" in
          https://core.test/main/latest.tag) printf 'abcdef0\\n' ;;
          https://core.test/main/abcdef0/metadata-minimal.json) printf '{{"version":"0.0.0+main-abcdef0"}}\\n' ;;
          https://core.test/develop/latest.tag) printf '1234567\\n' ;;
          https://core.test/develop/1234567/metadata-minimal.json) printf '{{"version":"0.0.0+develop-1234567"}}\\n' ;;
          https://insight.test/{insight_channel}/latest.tag) printf '{insight_latest_tag}\\n' ;;
          https://insight.test/{insight_channel}/{insight_latest_tag}/metadata.json) printf '{{"version":"{insight_version}"}}\\n' ;;
          *) echo "unexpected curl url: $url" >&2; exit 22 ;;
        esac
        """,
    )


def make_pip(path: Path, package: str, version: str) -> None:
    write_exe(
        path,
        f"""\
        #!/usr/bin/env bash
        set -euo pipefail
        if [[ "${{1:-}}" == "show" && "${{2:-}}" == "{package}" ]]; then
          printf 'Name: {package}\\nVersion: {version}\\n'
          exit 0
        fi
        exit 1
        """,
    )


def make_sima_cli_with_playbooks(bin_dir: Path, output: str = "sima-neat\nuse-neat-insight\n") -> None:
    write_exe(
        bin_dir / "sima-cli",
        f"""\
        #!/usr/bin/env bash
        set -euo pipefail
        if [[ "${{1:-}}" == "playbooks" && "${{2:-}}" == "list" ]]; then
          printf '%s' {output!r}
          exit 0
        fi
        echo "unexpected sima-cli $*" >&2
        exit 2
        """,
    )


def make_sima_cli_executable(path: Path, output: str = "sima-neat\nuse-neat-insight\n") -> None:
    write_exe(
        path,
        f"""\
        #!/usr/bin/env bash
        set -euo pipefail
        if [[ "${{1:-}}" == "playbooks" && "${{2:-}}" == "list" ]]; then
          printf '%s' {output!r}
          exit 0
        fi
        if [[ "${{1:-}}" == "playbooks" && "${{2:-}}" == "update" ]]; then
          exit 0
        fi
        if [[ "${{1:-}}" == "install" ]]; then
          exit 0
        fi
        echo "unexpected sima-cli $*" >&2
        exit 2
        """,
    )


def make_insight_admin(bin_dir: Path, calls: Path | None = None, running: bool = True) -> None:
    log_line = f'echo "insight-admin $*" >> "{calls}"' if calls else ":"
    status_line = (
        "neat-insight                     RUNNING   pid 18108, uptime 0:13:28"
        if running
        else "neat-insight                     STOPPED   Not started"
    )
    write_exe(
        bin_dir / "insight-admin",
        f"""\
        #!/usr/bin/env bash
        set -euo pipefail
        {log_line}
        if [[ "${{1:-}}" == "status" ]]; then
          printf '%s\\n' {status_line!r}
          exit 0
        fi
        if [[ "${{1:-}}" == "update" ]]; then
          exit 0
        fi
        echo "unexpected insight-admin $*" >&2
        exit 2
        """,
    )


def test_sdk_status_parses_sysroot_cache_and_checks_updates(tmp_path: Path) -> None:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    make_curl(bin_dir)
    make_sima_cli_with_playbooks(bin_dir)
    make_insight_admin(bin_dir, running=True)
    env = base_env(tmp_path, bin_dir)
    sdk_release = tmp_path / "sdk-release"
    sdk_release.write_text("SDK Version = 10.0.0.244\neLXr Version = 2.0.0\n", encoding="utf-8")
    sysroot = tmp_path / "sysroot"
    cache = sysroot / "neat-install-packages"
    cache.mkdir(parents=True)
    write_neat_debs(cache, "0.0.0+main-1111111")
    (cache / "pyneat-0.0.0-cp311-cp311-linux_aarch64.whl").write_text("", encoding="utf-8")
    (cache / "neat-runtime_0.0.1-main-2222222_arm64.deb").write_text("", encoding="utf-8")
    (cache / "neat-gst-plugins_0.0.1-main-2222222_arm64.deb").write_text("", encoding="utf-8")
    insight_venv = tmp_path / "insight" / "venv"
    (insight_venv / "bin").mkdir(parents=True)
    make_pip(insight_venv / "bin" / "pip3", "neat-insight", "0.0.0+main.3333333")
    env.update(
        {
            "ELXR_SDK_RELEASE_FILE": str(sdk_release),
            "SYSROOT": str(sysroot),
            "NEAT_INSIGHT_VENV_DIR": str(insight_venv),
        }
    )

    proc = run_neat(tmp_path, ["--color=never"], env)

    assert proc.returncode == 0, proc.stderr
    assert "Mode               Neat SDK" in proc.stdout
    assert "SDK Version        10.0.0.244" in proc.stdout
    assert "Neat core" in proc.stdout
    assert "0.0.0+main-1111111" in proc.stdout
    assert "latest=abcdef0" in proc.stdout
    assert "0.0.0" in component_line(proc.stdout, "PyNeat")
    assert "import not verified" in component_line(proc.stdout, "PyNeat")
    assert "neat-insight" in proc.stdout and "0.0.0+main.3333333" in proc.stdout
    assert "status=Running" in proc.stdout
    assert (
        proc.stdout.count(
            "Update available: yellow component versions indicate available updates. "
            "Run: neat update."
        )
        == 1
    )
    assert "Coding Agent Playbooks" in proc.stdout
    assert "sima-neat" in proc.stdout
    assert "use-neat-insight" in proc.stdout


def test_status_update_available_note_is_yellow(tmp_path: Path) -> None:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    make_curl(bin_dir)
    env = base_env(tmp_path, bin_dir)
    env["NO_COLOR"] = ""
    sdk_release = tmp_path / "sdk-release"
    sdk_release.write_text("SDK Version = 10.0.0.244\neLXr Version = 2.0.0\n", encoding="utf-8")
    sysroot = tmp_path / "sysroot"
    cache = sysroot / "neat-install-packages"
    cache.mkdir(parents=True)
    write_neat_debs(cache, "0.0.0+main-1111111")
    env.update({"ELXR_SDK_RELEASE_FILE": str(sdk_release), "SYSROOT": str(sysroot)})

    proc = run_neat(tmp_path, ["--color=always"], env)

    assert proc.returncode == 0, proc.stderr
    assert "\x1b[0;33m0.0.0+main-1111111" in proc.stdout
    assert (
        "\x1b[0;33mUpdate available: yellow component versions indicate "
        "available updates. Run: neat update.\x1b[0m"
    ) in proc.stdout


def test_sdk_status_requires_neat_core_and_dev_debs(tmp_path: Path) -> None:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    env = base_env(tmp_path, bin_dir)
    env["NO_COLOR"] = ""
    sdk_release = tmp_path / "sdk-release"
    sdk_release.write_text("SDK Version = 10.0.0.244\neLXr Version = 2.0.0\n", encoding="utf-8")
    env["ELXR_SDK_RELEASE_FILE"] = str(sdk_release)

    cases = (
        ("missing-dev", {"dev": False}, "missing dev artifact"),
        ("missing-core", {"core": False}, "missing core artifact"),
        (
            "mismatch",
            {"core": True, "dev": False},
            "core/dev version mismatch core=0.0.0+main-1111111 dev=0.0.0+main-2222222",
        ),
    )
    for name, deb_kwargs, detail in cases:
        sysroot = tmp_path / name / "sysroot"
        cache = sysroot / "neat-install-packages"
        cache.mkdir(parents=True)
        write_neat_debs(cache, "0.0.0+main-1111111", **deb_kwargs)
        if name == "mismatch":
            write_neat_debs(cache, "0.0.0+main-2222222", core=False)
        env["SYSROOT"] = str(sysroot)

        proc = run_neat(tmp_path, ["--offline", "--color=always"], env)

        assert proc.returncode == 0, proc.stderr
        neat_core_line = component_line(proc.stdout, "Neat core")
        assert "\x1b[0;33mnot installed" in neat_core_line
        assert detail in neat_core_line


def test_sdk_status_prints_exposed_ports_from_port_map(tmp_path: Path) -> None:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    env = base_env(tmp_path, bin_dir)
    sdk_release = tmp_path / "sdk-release"
    sdk_release.write_text("SDK Version = 10.0.0.244\neLXr Version = 2.0.0\n", encoding="utf-8")
    sysroot = tmp_path / "sysroot"
    (sysroot / "neat-install-packages").mkdir(parents=True)
    port_map = tmp_path / "neat-port-map.json"
    port_map.write_text(
        json.dumps(
            {
                "cert": {
                    "certFile": "/sdk-cert/neat-sdk.pem",
                    "keyFile": "/sdk-cert/neat-sdk-key.pem",
                    "mount": "/sdk-cert",
                },
                "mainUI": {"container": 9900, "host": 9900, "protocol": "tcp"},
                "metadataUDP": {
                    "containerEnd": 9179,
                    "containerStart": 9100,
                    "hostEnd": 9179,
                    "hostStart": 9100,
                    "protocol": "udp",
                },
                "rtsp": {"tcp": {"container": 8554, "host": 8554}},
                "schema": "sima.neat.port-map.v1",
                "videoUDP": {
                    "containerEnd": 9079,
                    "containerStart": 9000,
                    "hostEnd": 9079,
                    "hostStart": 9000,
                    "protocol": "udp",
                },
            }
        ),
        encoding="utf-8",
    )
    env.update(
        {
            "ELXR_SDK_RELEASE_FILE": str(sdk_release),
            "SYSROOT": str(sysroot),
            "NEAT_PORT_MAP_FILE": str(port_map),
            "CONTAINER_HOST_IP": "192.0.2.10",
            "NFS_SERVER_HOST_IP": "192.0.2.20",
            "OPENVSCODE_SERVER_HTTPS_PORT": "10000",
            "OPENVSCODE_SERVER_TOKEN": "test-token",
            "OPENVSCODE_WORKSPACE": "/workspace",
        }
    )

    proc = run_neat(tmp_path, ["--offline", "--color=never"], env)

    assert proc.returncode == 0, proc.stderr
    assert "Web Access" in proc.stdout
    assert any(
        line.split() == ["Insight", "(local)", "https://127.0.0.1:9900"]
        for line in proc.stdout.splitlines()
    )
    assert any(
        line.split() == ["Insight", "(remote)", "https://192.0.2.20:9900"]
        for line in proc.stdout.splitlines()
    )
    assert any(
        line.split()
        == ["VS", "Code", "(local)", "https://127.0.0.1:10000/?tkn=test-token&folder=/workspace"]
        for line in proc.stdout.splitlines()
    )
    assert any(
        line.split()
        == ["VS", "Code", "(remote)", "https://192.0.2.20:10000/?tkn=test-token&folder=/workspace"]
        for line in proc.stdout.splitlines()
    )
    assert "Local access uses a browser on this SDK host; remote access uses another machine." in proc.stdout
    assert "Prefer the local URL on this host; it remains valid even if the host network IP changes." in proc.stdout
    assert "VS Code URLs contain an access token; do not share them." in proc.stdout
    assert "Exposed Ports" in proc.stdout
    assert "Name               Protocol Host Port (Start) Host Port (End)" in proc.stdout
    assert any(line.split() == ["mainUI", "tcp", "9900", "-"] for line in proc.stdout.splitlines())
    assert any(
        line.split() == ["metadataUDP", "udp", "9100", "9179"]
        for line in proc.stdout.splitlines()
    )
    assert any(line.split() == ["rtsp.tcp", "tcp", "8554", "-"] for line in proc.stdout.splitlines())
    assert any(
        line.split() == ["videoUDP", "udp", "9000", "9079"] for line in proc.stdout.splitlines()
    )
    assert "containerStart" not in proc.stdout
    assert "certFile" not in proc.stdout


def test_sdk_status_colorizes_insight_web_ui_url(tmp_path: Path) -> None:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    env = base_env(tmp_path, bin_dir)
    env["NO_COLOR"] = ""
    sdk_release = tmp_path / "sdk-release"
    sdk_release.write_text("SDK Version = 10.0.0.244\neLXr Version = 2.0.0\n", encoding="utf-8")
    sysroot = tmp_path / "sysroot"
    (sysroot / "neat-install-packages").mkdir(parents=True)
    port_map = tmp_path / "neat-port-map.json"
    port_map.write_text(
        json.dumps({"mainUI": {"container": 9900, "host": 9900, "protocol": "tcp"}}),
        encoding="utf-8",
    )
    env.update(
        {
            "ELXR_SDK_RELEASE_FILE": str(sdk_release),
            "SYSROOT": str(sysroot),
            "NEAT_PORT_MAP_FILE": str(port_map),
            "CONTAINER_HOST_IP": "192.0.2.10",
            "NFS_SERVER_HOST_IP": "192.0.2.20",
            "OPENVSCODE_SERVER_HTTPS_PORT": "10000",
            "OPENVSCODE_SERVER_TOKEN": "test-token",
        }
    )

    proc = run_neat(tmp_path, ["--offline", "--color=always"], env)

    assert proc.returncode == 0, proc.stderr
    assert "\x1b[1m\x1b[0;32mInsight (local)" in proc.stdout
    assert "\x1b[1m\x1b[0;32mhttps://127.0.0.1:9900\x1b[0m" in proc.stdout
    assert "\x1b[1m\x1b[0;32mVS Code (remote)" in proc.stdout
    assert "\x1b[1m\x1b[0;32mhttps://192.0.2.20:10000/?tkn=test-token&folder=/workspace\x1b[0m" in proc.stdout


def test_sdk_status_prints_vscode_urls_without_port_map(tmp_path: Path) -> None:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    env = base_env(tmp_path, bin_dir)
    sdk_release = tmp_path / "sdk-release"
    sdk_release.write_text("SDK Version = 10.0.0.244\neLXr Version = 2.0.0\n", encoding="utf-8")
    env.update(
        {
            "ELXR_SDK_RELEASE_FILE": str(sdk_release),
            "NFS_SERVER_HOST_IP": "192.0.2.20",
            "OPENVSCODE_SERVER_HTTPS_PORT": "10000",
            "OPENVSCODE_SERVER_TOKEN": "test-token",
            "OPENVSCODE_WORKSPACE": "/workspace",
        }
    )

    proc = run_neat(tmp_path, ["--offline", "--color=never"], env)

    assert proc.returncode == 0, proc.stderr
    assert "Insight (local)" not in proc.stdout
    assert "https://127.0.0.1:10000/?tkn=test-token&folder=/workspace" in proc.stdout
    assert "https://192.0.2.20:10000/?tkn=test-token&folder=/workspace" in proc.stdout
    assert "Exposed Ports" not in proc.stdout


def test_json_status_exports_components_and_ports(tmp_path: Path) -> None:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    make_curl(bin_dir)
    make_insight_admin(bin_dir, running=True)
    env = base_env(tmp_path, bin_dir)
    sdk_release = tmp_path / "sdk-release"
    sdk_release.write_text("SDK Version = 10.0.0.244\neLXr Version = 2.0.0\n", encoding="utf-8")
    sysroot = tmp_path / "sysroot"
    cache = sysroot / "neat-install-packages"
    cache.mkdir(parents=True)
    write_neat_debs(cache, "0.0.0+main-1111111")
    (cache / "pyneat-0.0.0-cp311-cp311-linux_aarch64.whl").write_text("", encoding="utf-8")
    (cache / "neat-runtime_0.0.1-main-2222222_arm64.deb").write_text("", encoding="utf-8")
    (cache / "neat-gst-plugins_0.0.1-main-2222222_arm64.deb").write_text("", encoding="utf-8")
    insight_venv = tmp_path / "insight" / "venv"
    (insight_venv / "bin").mkdir(parents=True)
    make_pip(insight_venv / "bin" / "pip3", "neat-insight", "0.0.0+main.3333333")
    port_map = tmp_path / "neat-port-map.json"
    port_map.write_text(
        json.dumps(
            {
                "mainUI": {"container": 9900, "host": 9900, "protocol": "tcp"},
                "metadataUDP": {
                    "containerEnd": 9179,
                    "containerStart": 9100,
                    "hostEnd": 9179,
                    "hostStart": 9100,
                    "protocol": "udp",
                },
                "rtsp": {"tcp": {"container": 8554, "host": 8554}},
                "schema": "sima.neat.port-map.v1",
            }
        ),
        encoding="utf-8",
    )
    env.update(
        {
            "ELXR_SDK_RELEASE_FILE": str(sdk_release),
            "SYSROOT": str(sysroot),
            "NEAT_INSIGHT_VENV_DIR": str(insight_venv),
            "NEAT_PORT_MAP_FILE": str(port_map),
            "CONTAINER_HOST_IP": "192.0.2.10",
        }
    )

    proc = run_neat(tmp_path, ["--json"], env)

    assert proc.returncode == 0, proc.stderr
    payload = json.loads(proc.stdout)
    assert payload["schema"] == "sima.neat.status.v1"
    assert payload["environment"]["mode"] == "elxr-sdk"
    assert payload["environment"]["sdkVersion"] == "10.0.0.244"
    assert payload["updateCheck"] == {"offline": False, "status": "ok"}
    assert payload["components"]["core"]["version"] == "0.0.0+main-1111111"
    assert payload["components"]["core"]["latestTag"] == "abcdef0"
    assert payload["components"]["core"]["updateAvailable"] is True
    assert payload["components"]["pyneat"]["version"] == "0.0.0"
    assert payload["components"]["pyneat"]["versionState"] == "metadataOnly"
    assert "metadataVersion" not in payload["components"]["pyneat"]
    assert payload["components"]["insight"]["version"] == "0.0.0+main.3333333"
    assert payload["components"]["insight"]["versionState"] == "installed"
    assert payload["components"]["insight"]["updateAvailable"] is True
    assert payload["components"]["insight"]["venv"] == payload["insight"]["venv"] == str(insight_venv)
    assert payload["components"]["insight"]["serviceState"] == "Running"
    assert payload["insight"]["webUiUrl"] == "https://192.0.2.10:9900"
    assert {
        "name": "metadataUDP",
        "protocol": "udp",
        "hostPortStart": 9100,
        "hostPortEnd": 9179,
    } in payload["exposedPorts"]
    assert {
        "name": "rtsp.tcp",
        "protocol": "tcp",
        "hostPortStart": 8554,
        "hostPortEnd": None,
    } in payload["exposedPorts"]
    assert "Coding Agent Playbooks" not in proc.stdout

    env["NFS_SERVER_HOST_IP"] = "192.0.2.20"
    proc = run_neat(tmp_path, ["--json"], env)

    assert proc.returncode == 0, proc.stderr
    payload = json.loads(proc.stdout)
    assert payload["insight"]["webUiUrl"] == "https://192.0.2.20:9900"


def test_json_status_offline_skips_network(tmp_path: Path) -> None:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    write_exe(
        bin_dir / "curl",
        """\
        #!/usr/bin/env bash
        echo "curl should not be called" >&2
        exit 99
        """,
    )
    env = base_env(tmp_path, bin_dir)

    proc = run_neat(tmp_path, ["--json", "--offline"], env)

    assert proc.returncode == 0, proc.stderr
    payload = json.loads(proc.stdout)
    assert payload["environment"]["sdkVersion"] is None
    assert payload["updateCheck"] == {"offline": True, "status": "skipped"}
    assert payload["components"]["core"]["latestTag"] is None


def test_status_finds_sima_cli_in_user_install_location(tmp_path: Path) -> None:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    env = base_env(tmp_path, bin_dir)
    make_sima_cli_with_playbooks(bin_dir, output="global-playbook\n")
    sima_cli = Path(env["HOME"]) / ".sima-cli" / ".venv" / "bin" / "sima-cli"
    sima_cli.parent.mkdir(parents=True)
    make_sima_cli_executable(sima_cli)

    proc = run_neat(tmp_path, ["--offline", "--color=never"], env)

    assert proc.returncode == 0, proc.stderr
    assert "Coding Agent Playbooks" in proc.stdout
    assert "sima-cli not found" not in proc.stdout
    assert "sima-neat" in proc.stdout
    assert "use-neat-insight" in proc.stdout
    assert "global-playbook" not in proc.stdout


def test_insight_status_reports_stopped_when_insight_admin_is_not_running(tmp_path: Path) -> None:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    make_insight_admin(bin_dir, running=False)
    env = base_env(tmp_path, bin_dir)
    insight_venv = tmp_path / "insight" / "venv"
    (insight_venv / "bin").mkdir(parents=True)
    make_pip(insight_venv / "bin" / "pip3", "neat-insight", "0.0.0+main.3333333")
    env["NEAT_INSIGHT_VENV_DIR"] = str(insight_venv)

    proc = run_neat(tmp_path, ["--offline", "--color=never"], env)

    assert proc.returncode == 0, proc.stderr
    assert "neat-insight" in proc.stdout
    assert "status=Stopped" in proc.stdout


def test_insight_status_colorizes_running_and_stopped(tmp_path: Path) -> None:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    make_insight_admin(bin_dir, running=True)
    env = base_env(tmp_path, bin_dir)
    env["NO_COLOR"] = ""
    insight_venv = tmp_path / "insight" / "venv"
    (insight_venv / "bin").mkdir(parents=True)
    make_pip(insight_venv / "bin" / "pip3", "neat-insight", "0.0.0+main.3333333")
    env["NEAT_INSIGHT_VENV_DIR"] = str(insight_venv)

    proc = run_neat(tmp_path, ["--offline", "--color=always"], env)

    assert proc.returncode == 0, proc.stderr
    assert "status=\x1b[0;32mRunning\x1b[0m" in proc.stdout

    make_insight_admin(bin_dir, running=False)

    proc = run_neat(tmp_path, ["--offline", "--color=always"], env)

    assert proc.returncode == 0, proc.stderr
    assert "status=\x1b[0;33mStopped\x1b[0m" in proc.stdout


def test_offline_status_does_not_contact_network(tmp_path: Path) -> None:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    write_exe(
        bin_dir / "curl",
        """\
        #!/usr/bin/env bash
        echo "curl should not be called" >&2
        exit 99
        """,
    )
    env = base_env(tmp_path, bin_dir)

    proc = run_neat(tmp_path, ["--offline", "--color=never"], env)

    assert proc.returncode == 0, proc.stderr
    assert "Update check       offline" in proc.stdout
    assert "latest=" not in proc.stdout


def test_status_update_check_failure_prints_download_reason(tmp_path: Path) -> None:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    write_exe(
        bin_dir / "curl",
        """\
        #!/usr/bin/env bash
        echo "curl: (28) Operation timed out after 8000 milliseconds" >&2
        exit 28
        """,
    )
    env = base_env(tmp_path, bin_dir)

    proc = run_neat(tmp_path, ["--color=never"], env)

    assert proc.returncode == 0, proc.stderr
    assert "update check failed" in proc.stdout
    assert "Neat core latest tag: https://core.test/" in proc.stdout
    assert "/latest.tag failed" in proc.stdout
    assert "neat-insight latest tag: https://insight.test/" in proc.stdout
    assert "curl: (28) Operation timed out after 8000 milliseconds" in proc.stdout
    assert "Try --offline to skip update checks" in proc.stdout


def test_status_update_check_failure_details_are_yellow(tmp_path: Path) -> None:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    write_exe(
        bin_dir / "curl",
        """\
        #!/usr/bin/env bash
        printf ''
        """,
    )
    env = base_env(tmp_path, bin_dir)
    env["NO_COLOR"] = ""

    proc = run_neat(tmp_path, ["--color=always"], env)

    assert proc.returncode == 0, proc.stderr
    assert "\x1b[0;33mupdate check failed\x1b[0m" in proc.stdout
    assert "\x1b[0;33mNeat core latest tag: https://core.test/" in proc.stdout
    assert "/latest.tag returned an empty response\x1b[0m" in proc.stdout
    assert (
        "\x1b[0;33mTry --offline to skip update checks when network access is unavailable.\x1b[0m"
    ) in proc.stdout


def test_json_status_update_check_failure_exports_errors(tmp_path: Path) -> None:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    write_exe(
        bin_dir / "curl",
        """\
        #!/usr/bin/env bash
        echo "curl: (28) Operation timed out after 8000 milliseconds" >&2
        exit 28
        """,
    )
    env = base_env(tmp_path, bin_dir)

    proc = run_neat(tmp_path, ["--json"], env)

    assert proc.returncode == 0, proc.stderr
    payload = json.loads(proc.stdout)
    assert payload["updateCheck"]["status"] == "failed"
    errors = payload["updateCheck"]["errors"]
    # One entry per failed download, and no false empty-response entry.
    assert len(errors) == 2, errors
    assert errors[0].startswith("Neat core latest tag: https://core.test/")
    assert errors[1].startswith("neat-insight latest tag: https://insight.test/")
    for err in errors:
        assert "/latest.tag failed" in err
        assert "curl: (28) Operation timed out" in err


def test_status_infers_non_main_channel_from_core_version(tmp_path: Path) -> None:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    env = base_env(tmp_path, bin_dir)
    sdk_release = tmp_path / "sdk-release"
    sdk_release.write_text("SDK Version = 10.0.0.244\neLXr Version = 2.0.0\n", encoding="utf-8")
    sysroot = tmp_path / "sysroot"
    cache = sysroot / "neat-install-packages"
    cache.mkdir(parents=True)
    write_neat_debs(cache, "0.0.0+feature-dash-name-9999999")
    env.update({"ELXR_SDK_RELEASE_FILE": str(sdk_release), "SYSROOT": str(sysroot)})

    proc = run_neat(tmp_path, ["--offline", "--color=never"], env)

    assert proc.returncode == 0, proc.stderr
    assert "channel=feature-dash-name" in proc.stdout
    assert "(assumed)" not in proc.stdout.split("Neat core", 1)[1].splitlines()[0]


def test_model_compiler_installed_from_extension_dir(tmp_path: Path) -> None:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    env = base_env(tmp_path, bin_dir)
    model_compiler = tmp_path / "sdk-extensions" / "model-compiler"
    site_packages = model_compiler / "lib" / "python3.10" / "site-packages"
    dist_info = site_packages / "sima_frontend-2.0.0.dev0+master.371.dist-info"
    dist_info.mkdir(parents=True)
    (dist_info / "METADATA").write_text(
        "Metadata-Version: 2.1\n"
        "Name: sima-frontend\n"
        "Version: 2.0.0.dev0+master.371\n",
        encoding="utf-8",
    )
    (model_compiler / "bin").mkdir(parents=True)
    write_exe(
        model_compiler / "bin" / "python",
        f"""\
        #!/usr/bin/env bash
        PYTHONPATH="{site_packages}" python3 "$@"
        """,
    )
    env["NEAT_MODEL_COMPILER_DIR"] = str(model_compiler)

    proc = run_neat(tmp_path, ["--offline", "--color=never"], env)

    assert proc.returncode == 0, proc.stderr
    assert "Model Compiler" in proc.stdout
    assert "2.0.0.dev0+master.371" in proc.stdout
    assert f"source {model_compiler}/bin/activate to activate" in proc.stdout

    proc = run_neat(tmp_path, ["--json", "--offline"], env)

    assert proc.returncode == 0, proc.stderr
    payload = json.loads(proc.stdout)
    assert payload["components"]["modelCompiler"] == {
        "name": "Model Compiler",
        "installed": True,
        "version": "2.0.0.dev0+master.371",
        "detail": f"source {model_compiler}/bin/activate to activate",
    }


def test_model_compiler_installed_from_legacy_sima_cli_registry(tmp_path: Path) -> None:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    env = base_env(tmp_path, bin_dir)
    registry = Path(env["HOME"]) / ".sima-cli" / "registry.json"
    registry.parent.mkdir(parents=True)
    registry.write_text(
        json.dumps(
            [
                {
                    "package_name": "sima-neat-model-sdk",
                    "version": "2.0.0.neat+main-1ebbc39",
                    "state": "installed",
                    "install_path": "/home/jim",
                    "updated_at": "2026-05-05T20:09:34.188287Z",
                    "metadata": {"version": "2.0.0.neat+main-1ebbc39"},
                }
            ]
        ),
        encoding="utf-8",
    )

    proc = run_neat(tmp_path, ["--offline", "--color=never"], env)

    assert proc.returncode == 0, proc.stderr
    assert "Model Compiler" in proc.stdout
    assert "2.0.0.neat+main-1ebbc39" in proc.stdout
    assert "run activate-model-compiler to activate" in proc.stdout
    assert "sima-cli registry" not in proc.stdout
    assert "install_path=/home/jim" not in proc.stdout


def test_model_compiler_ignores_non_installed_registry_state(tmp_path: Path) -> None:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    env = base_env(tmp_path, bin_dir)
    registry = Path(env["HOME"]) / ".sima-cli" / "registry.json"
    registry.parent.mkdir(parents=True)
    registry.write_text(
        json.dumps(
            [
                {
                    "package_name": "sima-neat-model-sdk",
                    "version": "2.0.0.neat+main-1ebbc39",
                    "state": "aborted",
                }
            ]
        ),
        encoding="utf-8",
    )

    proc = run_neat(tmp_path, ["--offline", "--color=never"], env)

    assert proc.returncode == 0, proc.stderr
    model_compiler_line = next(line for line in proc.stdout.splitlines() if "Model Compiler" in line)
    assert "not installed" in model_compiler_line


def test_model_compiler_ignores_activate_function_without_install(tmp_path: Path) -> None:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    env = base_env(tmp_path, bin_dir)
    bashrc = Path(env["HOME"]) / ".bashrc"
    bashrc.write_text("activate-model-compiler() { :; }\n", encoding="utf-8")

    proc = run_neat(tmp_path, ["--offline", "--color=never"], env)

    assert proc.returncode == 0, proc.stderr
    model_compiler_line = next(line for line in proc.stdout.splitlines() if "Model Compiler" in line)
    assert "not installed" in model_compiler_line


def test_devkit_status_uses_dpkg_and_pyneat_venv(tmp_path: Path) -> None:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    buildinfo = tmp_path / "buildinfo"
    buildinfo.write_text(
        "DISTRO = eLxr\n"
        "DISTRO_VERSION = 2.0.0\n"
        "MACHINE = modalix\n"
        "SIMA_BUILD_VERSION = 2.0.0_master_B827\n",
        encoding="utf-8",
    )
    write_exe(
        bin_dir / "dpkg-query",
        """\
        #!/usr/bin/env bash
        pkg="${@: -1}"
        case "$pkg" in
          sima-neat) printf 'installed 0.0.0+main-4444444' ;;
          sima-neat-dev) printf 'installed 0.0.0+main-4444444' ;;
          neat-runtime) printf 'installed 0.0.1-main-5555555' ;;
          neat-gst-plugins) printf 'installed 0.0.1-main-5555555' ;;
          *) exit 1 ;;
        esac
        """,
    )
    env = base_env(tmp_path, bin_dir)
    env["NEAT_BUILDINFO_FILE"] = str(buildinfo)
    pyneat_venv = Path(env["HOME"]) / "pyneat"
    (pyneat_venv / "bin").mkdir(parents=True)
    make_pip(pyneat_venv / "bin" / "pip3", "pyneat", "0.0.0")

    proc = run_neat(tmp_path, ["--offline", "--color=never"], env)

    assert proc.returncode == 0, proc.stderr
    assert "Mode               Modalix DevKit" in proc.stdout
    assert "DevKit Version     2.0.0_master_B827" in proc.stdout
    assert "0.0.0+main-4444444" in proc.stdout
    assert "0.0.1-main-5555555" in proc.stdout
    assert "0.0.0" in component_line(proc.stdout, "PyNeat")
    assert "import not verified" in component_line(proc.stdout, "PyNeat")

    proc = run_neat(tmp_path, ["--json", "--offline"], env)

    assert proc.returncode == 0, proc.stderr
    payload = json.loads(proc.stdout)
    assert payload["environment"]["mode"] == "modalix-board"
    assert payload["environment"]["devkitBuildVersion"] == "2.0.0_master_B827"
    assert payload["components"]["pyneat"]["version"] == "0.0.0"
    assert payload["components"]["pyneat"]["versionState"] == "metadataOnly"
    assert "metadataVersion" not in payload["components"]["pyneat"]


@pytest.mark.parametrize("mode", ["devkit", "sdk"])
@pytest.mark.parametrize("cohort", ["split", "runner-only", "scheduler-only", "legacy", "mixed"])
def test_status_reports_actual_split_and_legacy_components(
    tmp_path: Path, mode: str, cohort: str
) -> None:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    env = base_env(tmp_path, bin_dir)
    versions = {}
    if cohort in ("split", "runner-only", "mixed"):
        versions["simaai-runner"] = "0.1.0+runner.fixture"
    if cohort in ("split", "scheduler-only", "mixed"):
        versions["simaai-scheduler"] = "0.2.0+scheduler.fixture"
    if cohort in ("legacy", "mixed"):
        versions["neat-runtime"] = "0.5.0+legacy.fixture"
        versions["neat-gst-plugins"] = "0.5.0+legacy.fixture"
    if mode == "devkit":
        buildinfo = tmp_path / "buildinfo"
        buildinfo.write_text("DISTRO = eLxr\nMACHINE = modalix\n", encoding="utf-8")
        env["NEAT_BUILDINFO_FILE"] = str(buildinfo)
        cases = "\n".join(f"{name}) printf 'installed %s' '{version}' ;;" for name, version in versions.items())
        write_exe(
            bin_dir / "dpkg-query",
            f'#!/usr/bin/env bash\ncase "${{@: -1}}" in\n{cases}\n*) exit 1 ;;\nesac\n',
        )
    else:
        release = tmp_path / "sdk-release"
        release.write_text("SDK Version = fixture\n", encoding="utf-8")
        env["ELXR_SDK_RELEASE_FILE"] = str(release)
        cache = tmp_path / "sysroot" / "neat-install-packages"
        cache.mkdir(parents=True)
        env["SYSROOT"] = str(cache.parent)
        (bin_dir / "dpkg-deb").symlink_to(shutil.which("dpkg-deb", path="/usr/bin:/bin"))
        for name, version in versions.items():
            if name.startswith("simaai-"):
                write_status_deb(tmp_path, cache / f"{name}.deb", name, version)
            else:
                (cache / f"{name}_{version}_arm64.deb").write_text("", encoding="utf-8")

    text = run_neat(tmp_path, ["status", "--offline", "--color=never"], env)
    result = run_neat(tmp_path, ["status", "--offline", "--json"], env)
    assert text.returncode == result.returncode == 0, text.stderr + result.stderr
    components = json.loads(result.stdout)["components"]
    split = "simaai-runner" in versions or "simaai-scheduler" in versions
    for key, name in (
        ("runtime", "neat-runtime"), ("gstPlugins", "neat-gst-plugins"),
        ("runner", "simaai-runner"), ("scheduler", "simaai-scheduler"),
    ):
        assert components[key] == {"name": name, "version": versions.get(name)}
        visible = split if key in ("runner", "scheduler") else name in versions or not split
        if visible:
            assert versions.get(name, "not installed") in component_line(text.stdout, name)
        else:
            assert name not in text.stdout


def write_status_deb(tmp_path: Path, archive: Path, name: str, version: str) -> None:
    package = tmp_path / ("package-" + archive.name)
    control = package / "DEBIAN"
    control.mkdir(parents=True)
    (control / "control").write_text(
        f"Package: {name}\nVersion: {version}\nArchitecture: all\n"
        "Maintainer: Test <test@example.invalid>\nDescription: status fixture\n",
        encoding="utf-8",
    )
    subprocess.run(
        ["/usr/bin/dpkg-deb", "--build", "--root-owner-group", str(package), str(archive)],
        check=True, capture_output=True, text=True,
    )


def test_sdk_split_status_uses_control_identity_not_filename(tmp_path: Path) -> None:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    env = base_env(tmp_path, bin_dir)
    release = tmp_path / "sdk-release"
    release.write_text("SDK Version = fixture\n", encoding="utf-8")
    env["ELXR_SDK_RELEASE_FILE"] = str(release)
    cache = tmp_path / "sysroot with spaces" / "neat-install-packages"
    cache.mkdir(parents=True)
    env["SYSROOT"] = str(cache.parent)
    (bin_dir / "dpkg-deb").symlink_to(shutil.which("dpkg-deb", path="/usr/bin:/bin"))
    write_status_deb(tmp_path, cache / "simaai-runner.deb", "unrelated-package", "9.9.9")
    write_status_deb(tmp_path, cache / "runner renamed.deb", "simaai-runner", "0.1.0+actual")
    write_status_deb(tmp_path, cache / "simaai-scheduler_9.9.9_arm64.deb", "simaai-scheduler", "0.2.0+actual")
    (cache / "simaai-scheduler.deb").write_text("not a package", encoding="utf-8")
    result = run_neat(tmp_path, ["status", "--offline", "--json"], env)
    assert result.returncode == 0, result.stderr
    components = json.loads(result.stdout)["components"]
    assert components["runner"]["version"] == "0.1.0+actual"
    assert components["scheduler"]["version"] == "0.2.0+actual"
    # An ambiguous cache is not evidence for either version being selected.
    write_status_deb(tmp_path, cache / "conflicting runner.deb", "simaai-runner", "0.1.0+other")
    result = run_neat(tmp_path, ["status", "--offline", "--json"], env)
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout)["components"]["runner"]["version"] is None
    assert "conflicting cached versions of simaai-runner" in result.stderr


def test_update_yes_dispatches_core_and_insight_commands(tmp_path: Path) -> None:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    make_curl(bin_dir)
    calls = tmp_path / "calls.log"
    write_exe(
        bin_dir / "sima-cli",
        f"""\
        #!/usr/bin/env bash
        echo "sima-cli $*" >> "{calls}"
        """,
    )
    make_insight_admin(bin_dir, calls=calls, running=True)
    env = base_env(tmp_path, bin_dir)
    sdk_release = tmp_path / "sdk-release"
    sdk_release.write_text("SDK Version = 10.0.0.244\neLXr Version = 2.0.0\n", encoding="utf-8")
    sysroot = tmp_path / "sysroot"
    cache = sysroot / "neat-install-packages"
    cache.mkdir(parents=True)
    write_neat_debs(cache, "0.0.0+main-1111111")
    insight_venv = tmp_path / "insight" / "venv"
    (insight_venv / "bin").mkdir(parents=True)
    make_pip(insight_venv / "bin" / "pip3", "neat-insight", "0.0.0+main.3333333")
    env.update(
        {
            "ELXR_SDK_RELEASE_FILE": str(sdk_release),
            "SYSROOT": str(sysroot),
            "NEAT_INSIGHT_VENV_DIR": str(insight_venv),
        }
    )

    proc = run_neat(tmp_path, ["update", "--yes", "--tag", "latest", "--color=never"], env)

    assert proc.returncode == 0, proc.stderr
    assert "Update Plan" in proc.stdout
    call_text = calls.read_text(encoding="utf-8")
    assert "sima-cli install -m https://core.test/main/abcdef0/metadata-minimal.json" in call_text
    assert "sima-cli playbooks update" in call_text
    assert "insight-admin update main 7654321" in call_text


def test_update_skips_current_core_and_insight_but_updates_playbooks(tmp_path: Path) -> None:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    make_curl(bin_dir)
    calls = tmp_path / "calls.log"
    write_exe(
        bin_dir / "sima-cli",
        f"""\
        #!/usr/bin/env bash
        echo "sima-cli $*" >> "{calls}"
        """,
    )
    make_insight_admin(bin_dir, calls=calls, running=True)
    env = base_env(tmp_path, bin_dir)
    sdk_release = tmp_path / "sdk-release"
    sdk_release.write_text("SDK Version = 10.0.0.244\neLXr Version = 2.0.0\n", encoding="utf-8")
    sysroot = tmp_path / "sysroot"
    cache = sysroot / "neat-install-packages"
    cache.mkdir(parents=True)
    write_neat_debs(cache, "0.0.0+main-abcdef0")
    insight_venv = tmp_path / "insight" / "venv"
    (insight_venv / "bin").mkdir(parents=True)
    make_pip(insight_venv / "bin" / "pip3", "neat-insight", "0.0.0+main.7654321")
    env.update(
        {
            "ELXR_SDK_RELEASE_FILE": str(sdk_release),
            "SYSROOT": str(sysroot),
            "NEAT_INSIGHT_VENV_DIR": str(insight_venv),
        }
    )

    proc = run_neat(tmp_path, ["update", "--yes", "--color=never"], env)

    assert proc.returncode == 0, proc.stderr
    assert "Neat core     0.0.0+main-abcdef0 (already current)" in proc.stdout
    assert "neat-insight  0.0.0+main.7654321 (already current)" in proc.stdout
    assert "only playbooks will be checked" in proc.stdout
    call_text = calls.read_text(encoding="utf-8")
    assert "sima-cli playbooks update" in call_text
    assert "sima-cli install -m" not in call_text
    assert "insight-admin update" not in call_text


def test_matching_insight_sha_prefix_is_current_across_status_json_and_update(
    tmp_path: Path,
    monkeypatch,
) -> None:
    # Installed-extras tests run beside real package provenance. Prove the
    # synthetic CLI environment does not inherit that unrelated Core state.
    ambient_package_buildinfo = tmp_path / "ambient-package-buildinfo.json"
    ambient_package_buildinfo.write_text(
        json.dumps(
            {
                "vulcan": {
                    "environment": "prod",
                    "ref": "main",
                    "ref_key": "main",
                    "spec": "deadbeef1234",
                }
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("NEAT_PACKAGE_BUILDINFO_FILE", str(ambient_package_buildinfo))
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    make_curl(
        bin_dir,
        insight_latest_tag="5dd1a18b62a5",
        insight_version="0.0.0+main.5dd1a18",
    )
    write_exe(
        bin_dir / "dpkg-query",
        """\
        #!/usr/bin/env bash
        case "${@: -1}" in
          sima-neat) printf 'installed 0.0.0+main-abcdef0' ;;
          *) exit 1 ;;
        esac
        """,
    )
    calls = tmp_path / "calls.log"
    make_insight_admin(bin_dir, calls=calls, running=True)
    env = base_env(tmp_path, bin_dir)
    env["NO_COLOR"] = ""
    insight_venv = tmp_path / "insight" / "venv"
    (insight_venv / "bin").mkdir(parents=True)
    make_pip(insight_venv / "bin" / "pip3", "neat-insight", "0.0.0+main.5dd1a18")
    env["NEAT_INSIGHT_VENV_DIR"] = str(insight_venv)

    status_proc = run_neat(tmp_path, ["--color=always"], env)

    assert status_proc.returncode == 0, status_proc.stderr
    insight_line = component_line(status_proc.stdout, "neat-insight")
    assert "\x1b[0;32m0.0.0+main.5dd1a18\x1b[0m" in insight_line
    assert "Update available:" not in status_proc.stdout

    json_proc = run_neat(tmp_path, ["--json"], env)

    assert json_proc.returncode == 0, json_proc.stderr
    insight = json.loads(json_proc.stdout)["components"]["insight"]
    assert insight["tag"] == "5dd1a18"
    assert insight["latestTag"] == "5dd1a18b62a5"
    assert insight["updateAvailable"] is False

    update_proc = run_neat(
        tmp_path,
        ["update", "--insight-only", "--yes", "--color=never"],
        env,
    )

    assert update_proc.returncode == 0, update_proc.stderr
    assert "neat-insight  0.0.0+main.5dd1a18 (already current)" in update_proc.stdout
    assert "All selected components are already current." in update_proc.stdout
    assert "insight-admin update" not in calls.read_text(encoding="utf-8")


def test_update_core_only_current_exits_without_confirmation_or_sima_cli(tmp_path: Path) -> None:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    make_curl(bin_dir)
    calls = tmp_path / "calls.log"
    write_exe(
        bin_dir / "sima-cli",
        f"""\
        #!/usr/bin/env bash
        echo "sima-cli $*" >> "{calls}"
        """,
    )
    env = base_env(tmp_path, bin_dir)
    sdk_release = tmp_path / "sdk-release"
    sdk_release.write_text("SDK Version = 10.0.0.244\neLXr Version = 2.0.0\n", encoding="utf-8")
    sysroot = tmp_path / "sysroot"
    cache = sysroot / "neat-install-packages"
    cache.mkdir(parents=True)
    write_neat_debs(cache, "0.0.0+main-abcdef0")
    env.update({"ELXR_SDK_RELEASE_FILE": str(sdk_release), "SYSROOT": str(sysroot)})

    proc = run_neat(tmp_path, ["update", "--core-only", "--color=never"], env)

    assert proc.returncode == 0, proc.stderr
    assert "All selected components are already current." in proc.stdout
    assert not calls.exists()


def test_update_channel_and_tag_override_core_only(tmp_path: Path) -> None:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    make_curl(bin_dir)
    calls = tmp_path / "calls.log"
    write_exe(
        bin_dir / "sima-cli",
        f"""\
        #!/usr/bin/env bash
        echo "sima-cli $*" >> "{calls}"
        """,
    )
    env = base_env(tmp_path, bin_dir)
    buildinfo = tmp_path / "buildinfo"
    buildinfo.write_text("MACHINE = modalix\n", encoding="utf-8")
    env["NEAT_BUILDINFO_FILE"] = str(buildinfo)
    write_exe(
        bin_dir / "dpkg-query",
        """\
        #!/usr/bin/env bash
        case "${@: -1}" in
          sima-neat) printf 'installed 0.0.0+main-1111111' ;;
          *) exit 1 ;;
        esac
        """,
    )

    proc = run_neat(
        tmp_path,
        ["update", "--yes", "--core-only", "--channel", "develop", "--tag", "1234567", "--color=never"],
        env,
    )

    assert proc.returncode == 0, proc.stderr
    assert "https://core.test/develop/1234567/metadata-minimal.json" in calls.read_text(
        encoding="utf-8"
    )


@pytest.mark.parametrize("component", ["--core-only", "--insight-only"])
def test_update_tag_without_metadata_is_refused_before_the_plan(tmp_path: Path, component: str) -> None:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    make_curl(bin_dir)
    calls = tmp_path / "calls.log"
    write_exe(bin_dir / "sima-cli", f'#!/usr/bin/env bash\necho "sima-cli $*" >> "{calls}"\n')
    make_insight_admin(bin_dir, calls=calls)
    env = base_env(tmp_path, bin_dir)
    write_exe(
        bin_dir / "dpkg-query",
        """\
        #!/usr/bin/env bash
        case "${@: -1}" in
          sima-neat) printf 'installed 0.0.0+main-1111111' ;;
          *) exit 1 ;;
        esac
        """,
    )

    proc = run_neat(tmp_path, ["update", "--yes", component, "--tag", "0000000", "--color=never"], env)

    assert proc.returncode != 0
    assert "Update Plan" not in proc.stdout
    assert "/main/0000000/metadata" in proc.stderr
    assert "unexpected curl url" in proc.stderr
    call_text = calls.read_text(encoding="utf-8") if calls.exists() else ""
    assert "sima-cli install" not in call_text
    assert "insight-admin update" not in call_text


@pytest.mark.parametrize(
    "body",
    [
        "",
        "  \\t",
        "\\n\\n",
        "{}",
        '{"version":null}',
        '{"version":""}',
        '{"version":"  "}',
        '{"version":1}',
        '{"version":["1.0.0"]}',
        '{"version":{"v":"1.0.0"}}',
        '{"version":null,"short_sha":null}',
        '{"version":null,"short_sha":" "}',
    ],
)
@pytest.mark.parametrize("component", ["--core-only", "--insight-only"])
def test_update_tag_with_empty_metadata_is_refused_before_the_plan(
    tmp_path: Path, component: str, body: str
) -> None:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    write_exe(
        bin_dir / "curl",
        f"""\
        #!/usr/bin/env bash
        case "${{@: -1}}" in
          */main/0000000/metadata*) printf '%b' '{body}' ;;
          *) echo "unexpected curl url: ${{@: -1}}" >&2; exit 22 ;;
        esac
        """,
    )
    calls = tmp_path / "calls.log"
    write_exe(bin_dir / "sima-cli", f'#!/usr/bin/env bash\necho "sima-cli $*" >> "{calls}"\n')
    make_insight_admin(bin_dir, calls=calls)
    env = base_env(tmp_path, bin_dir)

    proc = run_neat(tmp_path, ["update", "--yes", component, "--tag", "0000000", "--color=never"], env)

    assert proc.returncode != 0
    assert "Update Plan" not in proc.stdout
    assert "/main/0000000/metadata" in proc.stderr
    assert "returned no version" in proc.stderr
    assert "artifact for tag 0000000" in proc.stderr
    call_text = calls.read_text(encoding="utf-8") if calls.exists() else ""
    assert "sima-cli install" not in call_text
    assert "insight-admin update" not in call_text


def test_update_insight_tag_accepts_legacy_short_sha_metadata(tmp_path: Path) -> None:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    write_exe(
        bin_dir / "curl",
        """\
        #!/usr/bin/env bash
        case "${@: -1}" in
          https://insight.test/main/0000000/metadata.json) printf '{"version":null,"short_sha":"0000000"}' ;;
          *) echo "unexpected curl url: ${@: -1}" >&2; exit 22 ;;
        esac
        """,
    )
    calls = tmp_path / "calls.log"
    make_insight_admin(bin_dir, calls=calls)
    env = base_env(tmp_path, bin_dir)

    proc = run_neat(tmp_path, ["update", "--yes", "--insight-only", "--tag", "0000000", "--color=never"], env)

    assert proc.returncode == 0, proc.stderr
    assert "Update Plan" in proc.stdout
    assert "0.0.0+main.0000000" in proc.stdout
    assert "insight-admin update" in calls.read_text(encoding="utf-8")


def test_update_tag_requires_one_component(tmp_path: Path) -> None:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    curl_log = tmp_path / "curl.log"
    make_curl(bin_dir, log_path=curl_log)
    env = base_env(tmp_path, bin_dir)

    proc = run_neat(tmp_path, ["update", "--yes", "--tag", "abcdef0", "--color=never"], env)

    assert proc.returncode != 0
    assert "--tag requires --core-only or --insight-only" in proc.stderr
    assert "Update Plan" not in proc.stdout
    assert not curl_log.exists()


@pytest.mark.parametrize(
    ("args", "error"),
    [
        (["--channel", "bogus", "--offline", "--json"], "--channel is only supported with update"),
        (["--tag", "deadbeef"], "--tag is only supported with update"),
        (["status", "--tag", "latest"], "--tag is only supported with update"),
        (["status", "--yes"], "--yes is only supported with update"),
        (["-y"], "-y is only supported with update"),
        (["--core-only"], "--core-only is only supported with update"),
        (["status", "--insight-only"], "--insight-only is only supported with update"),
        (["update", "--offline"], "--offline is only supported with status"),
        (["update", "--json"], "--json is only supported with status"),
        (["update", "--core-only", "--insight-only"], "--core-only and --insight-only are mutually exclusive"),
        (["update", "--insight-only", "--core-only"], "--core-only and --insight-only are mutually exclusive"),
        (["update", "--channel", "--yes"], "--channel requires a value"),
        (["update", "--tag", "--yes"], "--tag requires a value"),
        (["update", "--core-only", "--tag"], "--tag requires a value"),
    ],
)
def test_invalid_cli_options_fail_before_discovery(
    tmp_path: Path, args: list[str], error: str,
) -> None:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    env = base_env(tmp_path, bin_dir)
    calls = tmp_path / "calls"
    for tool in ("dpkg-query", "curl", "sima-cli", "insight-admin"):
        write_exe(bin_dir / tool, f'#!/usr/bin/env bash\necho "$0 $*" >> "{calls}"\nexit 2\n')

    proc = run_neat(tmp_path, args, env)

    assert proc.returncode == 1
    assert proc.stderr.strip() == f"neat: {error}"
    assert proc.stdout == ""
    assert not calls.exists()


def test_vulcan_buildinfo_selects_core_update_environment(tmp_path: Path) -> None:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    curl_log = tmp_path / "curl.log"
    calls = tmp_path / "calls.log"
    write_exe(
        bin_dir / "curl",
        f"""\
        #!/usr/bin/env bash
        set -euo pipefail
        url="${{@: -1}}"
        echo "$url" >> "{curl_log}"
        case "$url" in
          https://artifacts.neat.paconsultings.com/core/feat%2Fx/latest.tag) printf 'abcdef123456\\n' ;;
          https://artifacts.neat.paconsultings.com/core/feat%2Fx/abcdef123456/metadata-minimal.json) printf '{{"version":"2.0.0+feat.x.abcdef1"}}\\n' ;;
          *) echo "unexpected curl url: $url" >&2; exit 22 ;;
        esac
        """,
    )
    write_exe(
        bin_dir / "sima-cli",
        f"""\
        #!/usr/bin/env bash
        echo "sima-cli $*" >> "{calls}"
        """,
    )
    write_exe(
        bin_dir / "dpkg-query",
        """\
        #!/usr/bin/env bash
        case "${@: -1}" in
          sima-neat) printf 'installed 2.0.0+feat.x.1111111' ;;
          *) exit 1 ;;
        esac
        """,
    )

    package_buildinfo = tmp_path / "package-buildinfo.json"
    package_buildinfo.write_text(
        json.dumps(
            {
                "format_version": 1,
                "package": "sima-neat",
                "version": "2.0.0+feat.x.1111111",
                "source": "vulcan",
                "vulcan": {
                    "environment": "dev",
                    "repository": "core",
                    "ref": "feat/x",
                    "ref_key": "feat%2Fx",
                    "spec": "111111111111",
                },
            }
        ),
        encoding="utf-8",
    )

    env = base_env(tmp_path, bin_dir)
    env.pop("NEAT_ARTIFACTS_BASE_URL")
    buildinfo = tmp_path / "buildinfo"
    buildinfo.write_text("MACHINE = modalix\n", encoding="utf-8")
    env["NEAT_BUILDINFO_FILE"] = str(buildinfo)
    env["NEAT_PACKAGE_BUILDINFO_FILE"] = str(package_buildinfo)

    proc = run_neat(tmp_path, ["update", "--yes", "--core-only", "--color=never"], env)

    assert proc.returncode == 0, proc.stderr
    assert "https://artifacts.neat.paconsultings.com/core/feat%2Fx/latest.tag" in curl_log.read_text(
        encoding="utf-8"
    )
    assert "https://artifacts.neat.paconsultings.com/core/feat%2Fx/abcdef123456/metadata-minimal.json" in calls.read_text(
        encoding="utf-8"
    )


def optional_distribution_env(
    tmp_path: Path,
    component: str,
) -> tuple[dict[str, str], Path, str, str]:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    env = base_env(tmp_path, bin_dir)
    if component == "pyneat":
        venv = Path(env["HOME"]) / "pyneat"
        package, label = "pyneat", "PyNeat"
    else:
        venv = tmp_path / "insight-venv"
        env["NEAT_INSIGHT_VENV_DIR"] = str(venv)
        package, label = "neat-insight", "neat-insight"
    (venv / "bin").mkdir(parents=True)
    return env, venv, package, label


def make_metadata_python(venv_dir: Path, package: str, version: str | None) -> Path:
    # A no-pip venv exercises isolated standard-library metadata discovery.
    # Write synthetic dist-info directly; do not install host dependencies.
    venv.EnvBuilder(with_pip=False, symlinks=True).create(venv_dir)
    site_packages = next((venv_dir / "lib").glob("python*/site-packages"))
    if version is not None:
        dist_info = site_packages / f"{package.replace('-', '_')}-test.dist-info"
        dist_info.mkdir()
        (dist_info / "METADATA").write_text(
            f"Metadata-Version: 2.1\nName: {package}\nVersion: {version}\n",
            encoding="utf-8",
        )
    return site_packages


def make_pyneat_python(venv_dir: Path, version: str | None, source: str = "") -> None:
    site_packages = make_metadata_python(venv_dir, "pyneat", version)
    if version is not None:
        (site_packages / "pyneat.py").write_text(textwrap.dedent(source), encoding="utf-8")


@pytest.mark.parametrize(
    ("source", "reason"),
    [
        (None, "ModuleNotFoundError: No module named 'pyneat'"),
        (
            "raise ImportError('synthetic dependency failure')",
            "ImportError: synthetic dependency failure",
        ),
        (
            "import os; os.write(1, b'installed\\t9.9.9\\n'); os._exit(0)",
            "probe exited before reporting an import result",
        ),
        (
            "import os; os._exit(124)",
            "probe exited before reporting an import result",
        ),
        (
            "import os; os._exit(137)",
            "probe exited before reporting an import result",
        ),
        (
            "import os, signal; os.kill(os.getpid(), signal.SIGKILL)",
            "probe exited before reporting an import result",
        ),
        (
            "import atexit, os; atexit.register(os._exit, 3)",
            "PyNeat was imported, then Python ended with an error",
        ),
        (
            "import atexit, os; atexit.register(os._exit, 139)",
            "PyNeat was imported, then Python ended with an error",
        ),
        (
            "import atexit, os, signal; atexit.register(os.kill, os.getpid(), signal.SIGSEGV)",
            "PyNeat was imported, then Python ended with an error",
        ),
        (
            "import atexit, os, signal; atexit.register(os.kill, os.getpid(), signal.SIGKILL)",
            "PyNeat was imported, then Python ended with an error",
        ),
    ],
    ids=[
        "no-module", "import-error", "early-exit", "exit-124", "exit-137", "killed",
        "exit-after-import", "exit-139-after-import", "crash-after-import", "killed-after-import",
    ],
)
def test_devkit_pyneat_import_failure_does_not_fall_back(
    tmp_path: Path, source: str | None, reason: str,
) -> None:
    env, selected_venv, package, label = optional_distribution_env(tmp_path, "pyneat")
    if source is None:
        make_metadata_python(selected_venv, package, "9.9.9")
    else:
        make_pyneat_python(selected_venv, "9.9.9", source)
    system_marker = tmp_path / "system-import"
    make_pyneat_python(
        Path(env["NEAT_SYSTEM_PYTHON"]).parents[1], "1.0",
        f"from pathlib import Path\nPath({str(system_marker)!r}).touch()\n",
    )
    text = run_neat(tmp_path, ["status", "--offline"], env)
    line = component_line(text.stdout, label)
    assert text.returncode == 0, text.stderr
    assert "import failed" in line
    assert "9.9.9" in line and reason in line
    assert "not installed" not in line and "import timed out" not in line
    result = run_neat(tmp_path, ["status", "--offline", "--json"], env)
    assert result.returncode == 0, result.stderr
    payload = json.loads(result.stdout)
    assert payload["schema"] == "sima.neat.status.v1"
    pyneat = payload["components"]["pyneat"]
    assert pyneat["version"] is None
    assert pyneat["metadataVersion"] == "9.9.9"
    assert pyneat["versionState"] == "importFailed"
    assert not system_marker.exists()
    assert text.stderr == result.stderr == ""


def test_devkit_pyneat_import_is_neutral_and_keeps_probe_output_separate(tmp_path: Path) -> None:
    env, selected_venv, _, _ = optional_distribution_env(tmp_path, "pyneat")
    marker = tmp_path / "import-cwd"
    env["SIMA_NEAT_LIBRARY_PATH"] = str(tmp_path / "explicit-runtime")
    make_pyneat_python(
        selected_venv, "1.0",
        f"""\
        import os
        import warnings
        from pathlib import Path

        assert os.environ["SIMA_NEAT_LIBRARY_PATH"] == {env["SIMA_NEAT_LIBRARY_PATH"]!r}
        assert not Path("unrelated-extras").exists()
        Path({str(marker)!r}).write_text(os.getcwd())
        os.write(1, b"installed\\t9.9.9\\n")
        os.write(2, b"missing\\n")
        print("buffered Python output")
        warnings.warn("synthetic import warning")
        """,
    )
    (tmp_path / "unrelated-extras").mkdir()
    insight_marker = tmp_path / "insight-import"
    insight_packages = make_metadata_python(Path(env["NEAT_INSIGHT_VENV_DIR"]), "neat-insight", "1.0")
    (insight_packages / "neat_insight.py").write_text(
        f"from pathlib import Path\nPath({str(insight_marker)!r}).touch()\n", encoding="utf-8",
    )
    result = run_neat(tmp_path, ["status", "--offline", "--json"], env)
    assert result.returncode == 0, result.stderr
    components = json.loads(result.stdout)["components"]
    assert marker.read_text(encoding="utf-8") == "/"
    assert not insight_marker.exists()
    assert components["pyneat"]["version"] == "1.0"
    assert components["pyneat"]["versionState"] == "installed"
    assert "metadataVersion" not in components["pyneat"]
    assert components["insight"]["versionState"] == "installed"
    assert result.stderr == ""


def test_devkit_pyneat_import_diagnostic_is_bounded_and_isolated(tmp_path: Path) -> None:
    env, selected_venv, _, _ = optional_distribution_env(tmp_path, "pyneat")
    make_pyneat_python(
        selected_venv, "1.0",
        """\
        import os

        os.write(2, b"raw native stderr\\n")
        os.write(1, b"installed\\n")
        raise ImportError("synthetic dependency failure\\x1b[31m\\x00\\t\\r\\n" + "x" * 2000)
        """,
    )
    text = run_neat(tmp_path, ["status", "--offline"], env)
    assert text.returncode == 0, text.stderr
    line = component_line(text.stdout, "PyNeat")
    reason = line.split("import failed: ", 1)[1]
    assert reason.startswith("ImportError: synthetic dependency failure")
    assert len(reason) <= 160
    assert all(" " <= char <= "~" for char in reason)
    assert "\x1b" not in text.stdout and "\x00" not in text.stdout
    assert "raw native stderr" not in text.stdout
    result = run_neat(tmp_path, ["status", "--offline", "--json"], env)
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout)["components"]["pyneat"]["versionState"] == "importFailed"
    assert "synthetic dependency failure" not in result.stdout
    assert "raw native stderr" not in result.stdout
    assert text.stderr == result.stderr == ""


def test_devkit_pyneat_probe_stderr_is_not_a_reply(tmp_path: Path) -> None:
    env, selected_venv, _, _ = optional_distribution_env(tmp_path, "pyneat")
    write_exe(
        selected_venv / "bin" / "python",
        "#!/usr/bin/env bash\nprintf 'importing\\t9.9.9\\ninstalled\\n' >&2\nexit 7\n",
    )
    result = run_neat(tmp_path, ["status", "--offline", "--json"], env)
    assert result.returncode == 0, result.stderr
    pyneat = json.loads(result.stdout)["components"]["pyneat"]
    assert pyneat["version"] is None
    assert pyneat["versionState"] == "unknown"
    assert "metadataVersion" not in pyneat
    assert "metadata query failed (exit 7)" in result.stderr
    assert "9.9.9" not in result.stderr


def start_pyneat_supervisor(probe: str, deadline_s: int = 15) -> subprocess.Popen[bytes]:
    # Test the actual embedded watchdog, with a directly owned supervisor handle.
    prefix = "probe_cmd=(/usr/bin/python3 -I -B -S -c '\n"
    source = NEAT.read_text(encoding="utf-8")
    assert source.count(prefix) == 1
    code, _ = source.split(prefix, 1)[1].split("\n' \"${probe_bin}\")", 1)
    deadline = "deadline = time.monotonic() + 15"
    assert code.count(deadline) == 1
    code = code.replace(deadline, f"deadline = time.monotonic() + {deadline_s}")
    return subprocess.Popen(
        ["/usr/bin/python3", "-I", "-B", "-S", "-c", code,
         sys.executable, "-I", "-B", "-S", "-c", probe],
        stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
    )


def assert_probe_stopped(pid: int, name: str) -> None:
    stat = Path(f"/proc/{pid}/stat")
    # A helper may become a zombie briefly if the host has not reaped it.
    until = time.monotonic() + 1
    while True:
        try:
            state = stat.read_text(encoding="utf-8").rsplit(") ", 1)[1].split()[0]
        except FileNotFoundError:
            return
        if state == "Z":
            return
        assert time.monotonic() < until, f"{name} survived supervisor cleanup"
        time.sleep(0.01)


@pytest.mark.parametrize("sig", [signal.SIGINT, signal.SIGTERM, signal.SIGHUP],
                         ids=["int", "term", "hup"])
def test_devkit_pyneat_supervisor_interrupt_reclaims_probe(
    tmp_path: Path, sig: signal.Signals,
) -> None:
    leader = tmp_path / "leader"
    helper = tmp_path / "helper"
    probe = textwrap.dedent(f"""\
        import os
        import signal
        import time
        from pathlib import Path

        print("importing\t1.0", flush=True)
        if os.fork() == 0:
            signal.signal(signal.SIGTERM, signal.SIG_IGN)
            os.close(1)
            os.close(2)
            marker = Path({str(helper)!r})
        else:
            marker = Path({str(leader)!r})
        marker.write_text(f"{{os.getpid()}} started", encoding="utf-8")
        time.sleep(8)
        marker.write_text(f"{{os.getpid()}} finished", encoding="utf-8")
        os._exit(0)
        """)
    with start_pyneat_supervisor(probe) as supervisor:
        until = time.monotonic() + 4
        while True:
            if leader.exists() and helper.exists():
                states = [p.read_text(encoding="utf-8").split() for p in (leader, helper)]
                if all(len(state) == 2 and state[1] == "started" for state in states):
                    break
            assert time.monotonic() < until, "private probe and helper never became ready"
            time.sleep(0.01)
        leader_pid, helper_pid = (int(state[0]) for state in states)
        assert os.getpgid(leader_pid) == os.getpgid(helper_pid) == leader_pid
        supervisor.send_signal(sig)
        output, errors = supervisor.communicate(timeout=4)

    with pytest.raises(ProcessLookupError):
        os.kill(leader_pid, 0)
    assert_probe_stopped(helper_pid, "same-group helper")
    assert leader.read_text(encoding="utf-8") == f"{leader_pid} started"
    assert helper.read_text(encoding="utf-8") == f"{helper_pid} started"
    assert supervisor.returncode == 128 + sig
    # Cancellation can arrive before the supervisor reads the first header.
    assert output in (b"", b"importing\t1.0\n")
    assert errors == b""


def test_devkit_pyneat_supervisor_preserves_slow_success_reply() -> None:
    with start_pyneat_supervisor(
        'import time; print("importing\\t1.0", flush=True); time.sleep(0.4); print("installed")'
    ) as supervisor:
        output, errors = supervisor.communicate(timeout=4)
    assert supervisor.returncode == 0
    assert output == b"importing\t1.0\ninstalled\n"
    assert errors == b""


def test_devkit_pyneat_supervisor_stops_helper_that_outlives_the_leader(tmp_path: Path) -> None:
    leader = tmp_path / "leader"
    helper = tmp_path / "helper"
    probe = textwrap.dedent(f"""\
        import os
        import signal
        import time
        from pathlib import Path

        print("importing\t1.0", flush=True)
        if os.fork() == 0:
            # The helper keeps the reply pipe open after the leader is gone.
            signal.signal(signal.SIGTERM, signal.SIG_IGN)
            marker = Path({str(helper)!r})
            marker.write_text(f"{{os.getpid()}} started", encoding="utf-8")
            time.sleep(8)
            marker.write_text(f"{{os.getpid()}} finished", encoding="utf-8")
        else:
            Path({str(leader)!r}).write_text(f"{{os.getpid()}} exited", encoding="utf-8")
        os._exit(0)
        """)

    def proc_state(pid: int) -> str:
        try:
            stat = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8")
        except FileNotFoundError:
            return "gone"
        return stat.rsplit(") ", 1)[1].split()[0]

    with start_pyneat_supervisor(probe, deadline_s=3) as supervisor:
        try:
            until = time.monotonic() + 10
            while True:
                states = [
                    p.read_text(encoding="utf-8").split() if p.exists() else []
                    for p in (leader, helper)
                ]
                if states[0][1:] == ["exited"] and states[1][1:] == ["started"]:
                    break
                assert time.monotonic() < until, "probe leader and helper never became ready"
                time.sleep(0.01)
            leader_pid, helper_pid = (int(state[0]) for state in states)
            # The exited leader stays unreaped while the helper holds the reply pipe.
            while (leader_state := proc_state(leader_pid)) != "Z" and supervisor.poll() is None:
                assert time.monotonic() < until, f"probe leader stayed in state {leader_state}"
                time.sleep(0.01)
            assert leader_state == "Z", "the leader did not exit before the deadline"
            output, errors = supervisor.communicate(timeout=10)
        finally:
            # A failed check must not leave the context waiting on a live supervisor.
            if supervisor.poll() is None:
                supervisor.terminate()
                try:
                    supervisor.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    supervisor.kill()
                    supervisor.wait()

    assert supervisor.returncode == 124
    assert output == b"importing\t1.0\n"
    assert errors == b""
    with pytest.raises(ProcessLookupError):
        os.kill(leader_pid, 0)
    assert_probe_stopped(helper_pid, "helper that kept the reply pipe")
    assert helper.read_text(encoding="utf-8") == f"{helper_pid} started"


@pytest.mark.parametrize(
    ("ignore_term", "spawn_helper"),
    [(False, False), (True, False), (False, True)],
    ids=["term", "kill-after", "kill-helper-after-leader-exits"],
)
def test_devkit_pyneat_import_timeout_is_nonfatal(
    tmp_path: Path, ignore_term: bool, spawn_helper: bool,
) -> None:
    env, selected_venv, _, _ = optional_distribution_env(tmp_path, "pyneat")
    marker = tmp_path / "import-progress"
    probe_pid = tmp_path / "import-pid"
    helper_marker = tmp_path / "helper-progress"
    helper_source = textwrap.dedent(f"""\
        import os
        import signal
        import time
        from pathlib import Path

        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        progress = Path({str(helper_marker)!r})
        progress.write_text(f"{{os.getpid()}} started", encoding="utf-8")
        time.sleep(8)
        progress.write_text(f"{{os.getpid()}} finished", encoding="utf-8")
        """)
    handler = "SIG_IGN" if ignore_term else "SIG_DFL"
    make_pyneat_python(
        selected_venv,
        "1.0",
        f"""\
        import os
        import signal
        import subprocess
        import sys
        import time
        from pathlib import Path

        signal.signal(signal.SIGTERM, signal.{handler})
        if {spawn_helper!r}:
            # Inherit the private process group, but not the supervisor reply pipe.
            subprocess.Popen(
                [sys.executable, "-I", "-B", "-c", {helper_source!r}],
                stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            )
        Path({str(probe_pid)!r}).write_text(str(os.getpid()), encoding="utf-8")
        progress = Path({str(marker)!r})
        progress.write_text("started", encoding="utf-8")
        time.sleep(10)
        progress.write_text("finished", encoding="utf-8")
        """,
    )
    # Run the real supervisor with a shorter deadline and the same TERM grace.
    script = tmp_path / "neat"
    source = NEAT.read_text(encoding="utf-8")
    deadline = "deadline = time.monotonic() + 15"
    assert source.count(deadline) == 1
    write_exe(script, source.replace(deadline, "deadline = time.monotonic() + 2"))

    def assert_probe_reaped() -> None:
        assert marker.read_text(encoding="utf-8") == "started"
        with pytest.raises(ProcessLookupError):
            os.kill(int(probe_pid.read_text(encoding="utf-8")), 0)
        if spawn_helper:
            helper_pid, state = helper_marker.read_text(encoding="utf-8").split()
            assert state == "started"
            assert_probe_stopped(int(helper_pid), "same-group helper")
            assert helper_marker.read_text(encoding="utf-8") == f"{helper_pid} started"

    text = run_neat(tmp_path, ["status", "--offline"], env, script=script)
    assert text.returncode == 0, text.stderr
    assert_probe_reaped()
    line = component_line(text.stdout, "PyNeat")
    assert "1.0" in line and "import timed out" in line
    assert "import failed" not in line and "not installed" not in line
    marker.unlink()
    probe_pid.unlink()
    if spawn_helper:
        helper_marker.unlink()
    result = run_neat(tmp_path, ["status", "--offline", "--json"], env, script=script)
    assert result.returncode == 0, result.stderr
    assert_probe_reaped()
    payload = json.loads(result.stdout)
    assert payload["schema"] == "sima.neat.status.v1"
    pyneat = payload["components"]["pyneat"]
    assert pyneat["version"] is None
    assert pyneat["metadataVersion"] == "1.0"
    assert pyneat["versionState"] == "importTimedOut"
    assert text.stderr == result.stderr == ""


@pytest.mark.parametrize("provider", ["missing", "broken", "untagged"])
def test_insight_status_has_no_update_without_comparable_tag(tmp_path: Path, provider: str) -> None:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    env = base_env(tmp_path, bin_dir)
    make_curl(bin_dir)
    write_exe(
        bin_dir / "dpkg-query",
        '#!/usr/bin/env bash\n[[ ${@: -1} == sima-neat ]] && echo "installed 0.0.0+develop-1234567"\n',
    )
    insight_venv = Path(env["NEAT_INSIGHT_VENV_DIR"])
    if provider != "missing":
        (insight_venv / "bin").mkdir(parents=True)
        if provider == "broken":
            write_exe(insight_venv / "bin" / "python", "#!/usr/bin/env bash\nexit 7\n")
        else:
            make_pip(insight_venv / "bin" / "pip3", "neat-insight", "1.0")

    proc = run_neat(tmp_path, ["--json"], env)
    assert proc.returncode == 0, proc.stderr
    payload = json.loads(proc.stdout)
    insight = payload["components"]["insight"]
    assert insight["latestTag"] == "7654321"
    assert insight["channel"] == "main" and insight["channelAssumed"] is True
    assert insight["updateAvailable"] is None
    assert insight["version"] == ("1.0" if provider == "untagged" else None)
    assert insight["versionState"] == {
        "missing": "missing", "broken": "unknown", "untagged": "installed",
    }[provider]
    found_venv = str(insight_venv) if provider != "missing" else None
    assert insight["venv"] == payload["insight"]["venv"] == found_venv
    assert payload["components"]["core"]["channel"] == "develop"
    assert payload["components"]["core"]["updateAvailable"] is False

    text = run_neat(tmp_path, [], env)
    assert text.returncode == 0, text.stderr
    line = component_line(text.stdout, "neat-insight")
    assert "channel=main (assumed)" in line
    assert ("venv=" in line) == (found_venv is not None)
    assert "Update available:" not in text.stdout

    if provider == "untagged":
        # Explicit update planning keeps its own rule, as for an untagged Core.
        plan = run_neat(tmp_path, ["update", "--insight-only", "--color=never"], env)
        assert plan.returncode == 1
        assert "refusing to update without confirmation" in plan.stderr
        assert "neat-insight  1.0 -> 0.0.0+main.7654321 (" in plan.stdout


@pytest.mark.parametrize("insight_outdated", [True, False], ids=["insight-update", "insight-current"])
def test_untagged_core_is_not_reported_as_outdated(tmp_path: Path, insight_outdated: bool) -> None:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    make_curl(bin_dir)
    # A Core version without a commit and without package provenance has no tag.
    write_exe(
        bin_dir / "dpkg-query",
        '#!/usr/bin/env bash\n[[ ${@: -1} == sima-neat ]] && echo "installed 0.2.2"\n',
    )
    make_insight_admin(bin_dir, running=True)
    env = base_env(tmp_path, bin_dir)
    env["NO_COLOR"] = ""
    insight_venv = Path(env["NEAT_INSIGHT_VENV_DIR"])
    (insight_venv / "bin").mkdir(parents=True)
    insight_version = "0.0.0+main." + ("1111111" if insight_outdated else "7654321")
    make_pip(insight_venv / "bin" / "pip3", "neat-insight", insight_version)

    text = run_neat(tmp_path, ["--color=always"], env)
    assert text.returncode == 0, text.stderr
    assert "\x1b[0;32m0.2.2" in component_line(text.stdout, "Neat core")
    insight_color = "\x1b[0;33m" if insight_outdated else "\x1b[0;32m"
    assert insight_color + insight_version in component_line(text.stdout, "neat-insight")
    assert ("Update available:" in text.stdout) is insight_outdated

    result = run_neat(tmp_path, ["--json"], env)
    assert result.returncode == 0, result.stderr
    components = json.loads(result.stdout)["components"]
    assert components["core"]["version"] == "0.2.2"
    assert components["core"]["tag"] is None
    assert components["core"]["latestTag"] == "abcdef0"
    assert components["core"]["updateAvailable"] is None
    assert components["insight"]["updateAvailable"] is insight_outdated

    # Explicit update planning keeps its own rule: it offers the latest Core.
    plan = run_neat(tmp_path, ["update", "--core-only", "--color=never"], env)
    assert plan.returncode == 1
    assert "refusing to update without confirmation" in plan.stderr
    assert "Neat core     0.2.2 -> 0.0.0+main-abcdef0 (" in plan.stdout


@pytest.mark.parametrize(
    ("channel", "broken"), [("main", False), ("develop", False), ("main", True)],
)
def test_insight_update_plan_distinguishes_first_install_from_unknown(
    tmp_path: Path, channel: str, broken: bool,
) -> None:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    env = base_env(tmp_path, bin_dir)
    calls = tmp_path / "admin-calls"
    make_insight_admin(bin_dir, calls=calls)
    target = f"0.0.0+{channel}.7654321"
    make_curl(bin_dir, insight_channel=channel, insight_version=target)
    if broken:
        insight_bin = Path(env["NEAT_INSIGHT_VENV_DIR"]) / "bin"
        insight_bin.mkdir(parents=True)
        write_exe(insight_bin / "python", "#!/usr/bin/env bash\nexit 7\n")
    marker = tmp_path / "pyneat-import"
    make_pyneat_python(
        Path(env["HOME"]) / "pyneat", "1.0",
        f"from pathlib import Path\nPath({str(marker)!r}).touch()\n",
    )
    args = ["update", "--insight-only"]
    if channel != "main":
        args += ["--channel", channel, "--tag", "7654321"]

    proc = run_neat(tmp_path, args, env)
    assert proc.returncode == 1
    assert "refusing to update without confirmation" in proc.stderr
    line = component_line(proc.stdout, "neat-insight")
    if broken:
        assert f"unknown -> {target}" in line
        assert f"install {target}" not in line
    else:
        assumed = " (assumed)" if channel == "main" else ""
        assert f"install {target} (channel={channel}{assumed}," in line
    assert f"https://insight.test/{channel}/7654321/metadata.json" in line
    assert calls.read_text(encoding="utf-8").splitlines() == ["insight-admin status"]
    assert not marker.exists()


@pytest.mark.parametrize("home_install", ["absent", "empty", "installed"])
def test_devkit_status_runtime_only_system_pyneat(tmp_path: Path, home_install: str) -> None:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    env = base_env(tmp_path, bin_dir)
    (bin_dir / "dpkg-query").symlink_to("/usr/bin/dpkg-query")
    admindir = tmp_path / "dpkg"
    admindir.mkdir()
    status = admindir / "status"
    status.write_text(
        "Package: sima-neat\nStatus: install ok installed\nVersion: 0.6.2\n"
        "Architecture: arm64\nMaintainer: Test <test@example.org>\nDescription: runtime\n",
        encoding="utf-8",
    )
    env["DPKG_ADMINDIR"] = str(admindir)
    make_pyneat_python(Path(env["NEAT_SYSTEM_PYTHON"]).parents[1], "0.6.2")
    if home_install != "absent":
        make_pyneat_python(
            Path(env["HOME"]) / "pyneat", "0.7.0" if home_install == "installed" else None
        )
    expected = "0.7.0" if home_install == "installed" else "0.6.2"

    text = run_neat(tmp_path, ["status", "--offline"], env)
    assert text.returncode == 0, text.stderr
    assert "0.6.2" in component_line(text.stdout, "Neat core")
    assert expected in component_line(text.stdout, "PyNeat")
    result = run_neat(tmp_path, ["status", "--offline", "--json"], env)
    assert result.returncode == 0, result.stderr
    components = json.loads(result.stdout)["components"]
    assert components["core"]["version"] == "0.6.2"
    assert components["pyneat"]["version"] == expected
    assert components["pyneat"]["versionState"] == "installed"

    if home_install == "absent":
        status.write_text(
            status.read_text(encoding="utf-8").replace("install ok installed", "deinstall ok config-files"),
            encoding="utf-8",
        )
        removed = run_neat(tmp_path, ["status", "--offline"], env)
        assert removed.returncode == 0, removed.stderr
        assert "not installed" in component_line(removed.stdout, "Neat core")


def test_devkit_status_reports_incomplete_dpkg_packages(tmp_path: Path) -> None:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    env = base_env(tmp_path, bin_dir)
    (bin_dir / "dpkg-query").symlink_to("/usr/bin/dpkg-query")
    packages = {
        "sima-neat": ("hold ok installed", "0.6.2"),
        "simaai-runner": ("install ok half-configured", "0.6.3"),
        "simaai-scheduler": ("install ok unpacked", "0.6.4"),
        "neat-runtime": ("deinstall ok config-files", "0.5.0"),
    }
    (tmp_path / "status").write_text("\n".join(
        f"Package: {package}\nStatus: {state}\nVersion: {version}\n"
        "Architecture: arm64\nMaintainer: Test <test@example.org>\nDescription: runtime\n"
        for package, (state, version) in packages.items()
    ), encoding="utf-8")
    env["DPKG_ADMINDIR"] = str(tmp_path)

    text = run_neat(tmp_path, ["status", "--offline"], env)
    assert text.returncode == 0, text.stderr
    assert "0.6.2" in component_line(text.stdout, "Neat core")
    assert component_line(text.stdout, "simaai-runner").split()[1:] == ["0.6.3", "half-configured"]
    assert component_line(text.stdout, "simaai-scheduler").split()[1:] == ["0.6.4", "unpacked"]
    assert "neat-runtime" not in text.stdout
    assert "neat-gst-plugins" not in text.stdout

    result = run_neat(tmp_path, ["status", "--offline", "--json"], env)
    assert result.returncode == 0, result.stderr
    components = json.loads(result.stdout)["components"]
    assert components["runner"]["version"] == "0.6.3"
    assert components["runner"]["dpkgState"] == "half-configured"
    assert components["scheduler"]["version"] == "0.6.4"
    assert components["scheduler"]["dpkgState"] == "unpacked"
    assert components["runtime"]["version"] is None


def test_devkit_update_repairs_incomplete_core_on_recorded_channel(tmp_path: Path) -> None:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    env = base_env(tmp_path, bin_dir)
    (bin_dir / "dpkg-query").symlink_to("/usr/bin/dpkg-query")
    (tmp_path / "status").write_text(
        "Package: sima-neat\nStatus: install ok half-configured\nVersion: 0.0.0+develop-1234567\n"
        "Architecture: arm64\nMaintainer: Test <test@example.org>\nDescription: runtime\n",
        encoding="utf-8",
    )
    env["DPKG_ADMINDIR"] = str(tmp_path)
    import_marker = tmp_path / "pyneat-import"
    make_pyneat_python(
        Path(env["HOME"]) / "pyneat", "1.0",
        f"from pathlib import Path\nPath({str(import_marker)!r}).touch()\n",
    )
    make_curl(bin_dir)
    calls = tmp_path / "calls.log"
    write_exe(
        bin_dir / "sima-cli",
        f"""\
        #!/usr/bin/env bash
        echo "$*" >> "{calls}"
        """,
    )

    proc = run_neat(tmp_path, ["update", "--yes", "--core-only"], env)

    assert proc.returncode == 0, proc.stderr
    assert not import_marker.exists()
    assert calls.read_text(encoding="utf-8").splitlines() == [
        "install -m https://core.test/develop/1234567/metadata-minimal.json"
    ]


@pytest.mark.parametrize("component", ["pyneat", "insight"])
@pytest.mark.parametrize("version", ["0.0.0+develop.1234567", None])
@pytest.mark.parametrize("python_name", ["python", "python3"])
def test_optional_distribution_uses_selected_python_metadata_without_pip(
    tmp_path: Path, component: str, version: str | None, python_name: str,
) -> None:
    env, venv, package, label = optional_distribution_env(tmp_path, component)
    if component == "pyneat":
        make_pyneat_python(venv, version)
    else:
        make_metadata_python(venv, package, version)
    if python_name == "python3":
        (venv / "bin" / "python").unlink()
    assert not (venv / "bin" / "pip3").exists()
    proc = run_neat(tmp_path, ["--offline", "--color=never"], env)
    assert proc.returncode == 0, proc.stderr
    assert (version or "not installed") in component_line(proc.stdout, label)
    assert "cannot determine" not in proc.stderr
    json_proc = run_neat(tmp_path, ["--offline", "--json"], env)
    assert json_proc.returncode == 0, json_proc.stderr
    payload = json.loads(json_proc.stdout)
    assert payload["schema"] == "sima.neat.status.v1"
    assert payload["components"][component]["version"] == version
    assert payload["components"][component]["versionState"] == ("installed" if version else "missing")
    assert "metadataVersion" not in payload["components"][component]
    if component == "insight" and version is not None:
        assert payload["components"][component]["channel"] == "develop"
        assert payload["components"][component]["tag"] == "1234567"


@pytest.mark.parametrize("component", ["pyneat", "insight"])
@pytest.mark.parametrize("version", ["0.0.0+main.1234567", None])
def test_optional_distribution_python_does_not_consult_stale_pip(
    tmp_path: Path, component: str, version: str | None,
) -> None:
    env, venv, package, _ = optional_distribution_env(tmp_path, component)
    if component == "pyneat":
        make_pyneat_python(venv, version)
    else:
        make_metadata_python(venv, package, version)
    calls = tmp_path / "pip-calls"
    write_exe(venv / "bin" / "pip3", f'#!/usr/bin/env bash\necho called > "{calls}"\nexit 99\n')
    proc = run_neat(tmp_path, ["--json", "--offline"], env)
    assert proc.returncode == 0, proc.stderr
    assert json.loads(proc.stdout)["components"][component]["version"] == version
    assert not calls.exists()
    assert proc.stderr == ""


@pytest.mark.parametrize("component", ["pyneat", "insight"])
def test_optional_distribution_python_isolates_ambient_metadata(tmp_path: Path, component: str) -> None:
    env, selected_venv, package, label = optional_distribution_env(tmp_path, component)
    make_metadata_python(selected_venv, package, None)
    unrelated_packages = tmp_path / "unrelated-site-packages"
    dist_info = unrelated_packages / f"{package.replace('-', '_')}-9.9.9.dist-info"
    dist_info.mkdir(parents=True)
    (dist_info / "METADATA").write_text(
        f"Metadata-Version: 2.1\nName: {package}\nVersion: 9.9.9\n", encoding="utf-8",
    )
    env["PYTHONPATH"] = str(unrelated_packages)
    proc = run_neat(tmp_path, ["--offline", "--color=never"], env)
    assert proc.returncode == 0, proc.stderr
    assert "not installed" in component_line(proc.stdout, label)
    assert "9.9.9" not in proc.stdout
    assert proc.stderr == ""


@pytest.mark.parametrize("component", ["pyneat", "insight"])
def test_optional_distribution_unexpected_metadata_exception_is_nonfatal(
    tmp_path: Path, component: str,
) -> None:
    env, selected_venv, package, label = optional_distribution_env(tmp_path, component)
    make_metadata_python(selected_venv, package, "1.0")
    metadata_file = next((selected_venv / "lib").glob("python*/site-packages/*.dist-info/METADATA"))
    # A corrupt installed distribution yields None instead of a version.
    metadata_file.write_text(f"Metadata-Version: 2.1\nName: {package}\n", encoding="utf-8")
    proc = run_neat(tmp_path, ["--offline", "--color=never"], env)
    assert proc.returncode == 0, proc.stderr
    assert "unknown" in component_line(proc.stdout, label)
    assert "metadata query failed (exit 1)" in proc.stderr
    assert "TypeError" in proc.stderr
    json_proc = run_neat(tmp_path, ["--offline", "--json"], env)
    assert json_proc.returncode == 0, json_proc.stderr
    result = json.loads(json_proc.stdout)["components"][component]
    assert result["version"] is None
    assert result["versionState"] == "unknown"
    assert "TypeError" in json_proc.stderr


@pytest.mark.parametrize("component", ["pyneat", "insight"])
@pytest.mark.parametrize(
    ("provider", "output", "exit_code", "reason"),
    [
        ("pip3", "provider failed in another language", 1, "pip show failed (exit 1)"),
        ("pip3", "provider is broken", 7, "pip show failed (exit 7)"),
        ("pip3", "Name: package\n", 0, "malformed pip show response"),
        ("pip3", "Version: 1.0\nVersion: 2.0\n", 0, "malformed pip show response"),
        ("python", "interpreter unavailable", 7, "metadata query failed (exit 7)"),
        ("python", "unexpected response", 0, "malformed metadata response"),
        ("python", "installed\t", 0, "invalid version"),
    ],
)
def test_optional_distribution_provider_fault_is_unknown_not_missing(
    tmp_path: Path, component: str, provider: str, output: str, exit_code: int, reason: str,
) -> None:
    env, venv, package, label = optional_distribution_env(tmp_path, component)
    write_exe(
        venv / "bin" / provider,
        f"#!/usr/bin/env bash\nprintf '%b' {output!r}\nexit {exit_code}\n",
    )
    if provider == "python":
        # A broken selected interpreter must not be hidden by stale pip data.
        make_pip(venv / "bin" / "pip3", package, "9.9.9")
    proc = run_neat(tmp_path, ["--offline", "--color=never"], env)
    assert proc.returncode == 0, proc.stderr
    line = component_line(proc.stdout, label)
    assert "unknown" in line and "version unavailable" in line
    assert "not installed" not in line and "9.9.9" not in line
    assert f"cannot determine {package} version" in proc.stderr
    assert str(venv / "bin" / provider) in proc.stderr
    assert reason in proc.stderr
    json_proc = run_neat(tmp_path, ["--offline", "--json"], env)
    assert json_proc.returncode == 0, json_proc.stderr
    payload = json.loads(json_proc.stdout)
    assert payload["components"][component]["version"] is None
    assert payload["components"][component]["versionState"] == "unknown"
    assert reason in json_proc.stderr


@pytest.mark.parametrize(
    "original_test",
    [
        "test_status_update_available_note_is_yellow",
        "test_sdk_status_requires_neat_core_and_dev_debs",
        "test_sdk_status_prints_exposed_ports_from_port_map",
        "test_sdk_status_colorizes_insight_web_ui_url",
        "test_sdk_status_prints_vscode_urls_without_port_map",
        "test_status_infers_non_main_channel_from_core_version",
        "test_update_core_only_current_exits_without_confirmation_or_sima_cli",
    ],
)
def test_original_cli_contracts_survive_optional_pip_failure(
    tmp_path: Path, monkeypatch, original_test: str,
) -> None:
    original_base_env = base_env
    calls = tmp_path / "optional-pip-calls"

    def failed_insight_env(path: Path, bin_dir: Path) -> dict[str, str]:
        env = original_base_env(path, bin_dir)
        venv = path / "broken-insight-venv"
        (venv / "bin").mkdir(parents=True)
        write_exe(
            venv / "bin" / "pip3",
            f'#!/usr/bin/env bash\necho called >> "{calls}"\nexit 1\n',
        )
        env["NEAT_INSIGHT_VENV_DIR"] = str(venv)
        return env

    monkeypatch.setitem(globals(), "base_env", failed_insight_env)
    # Execute, rather than replace or weaken, every original failing oracle.
    globals()[original_test](tmp_path)
    assert calls.exists() == ("core_only" not in original_test)


@pytest.mark.parametrize("core_current", [True, False])
def test_core_only_update_never_probes_insight(tmp_path: Path, core_current: bool) -> None:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    env = base_env(tmp_path, bin_dir)
    sdk_release = tmp_path / "sdk-release"
    sdk_release.write_text("SDK Version = 10.0.0.244\n", encoding="utf-8")
    sysroot = tmp_path / "sysroot"
    cache = sysroot / "neat-install-packages"
    cache.mkdir(parents=True)
    write_neat_debs(cache, "0.0.0+main-abcdef0" if core_current else "0.0.0+main-1111111")
    env.update({"ELXR_SDK_RELEASE_FILE": str(sdk_release), "SYSROOT": str(sysroot)})
    insight_venv = tmp_path / "insight-venv"
    (insight_venv / "bin").mkdir(parents=True)
    env["NEAT_INSIGHT_VENV_DIR"] = str(insight_venv)
    forbidden_calls = tmp_path / "insight-calls"
    for provider in (insight_venv / "bin" / "python", insight_venv / "bin" / "pip3", bin_dir / "insight-admin"):
        write_exe(provider, f'#!/usr/bin/env bash\necho "$0 $*" >> "{forbidden_calls}"\nexit 99\n')
    curl_log = tmp_path / "curl-calls"
    make_curl(bin_dir, log_path=curl_log)
    core_calls = tmp_path / "core-calls"
    write_exe(bin_dir / "sima-cli", f'#!/usr/bin/env bash\necho "$*" >> "{core_calls}"\n')
    proc = run_neat(tmp_path, ["update", "--core-only", "--yes"], env)
    assert proc.returncode == 0, proc.stderr
    assert not forbidden_calls.exists()
    assert "insight.test" not in curl_log.read_text(encoding="utf-8")
    assert core_calls.exists() == (not core_current)
    if not core_current:
        assert core_calls.read_text(encoding="utf-8").splitlines() == [
            "install -m https://core.test/main/abcdef0/metadata-minimal.json"
        ]
    assert proc.stderr == ""


def test_cli_fixtures_ignore_ambient_installations_and_shell_startup(tmp_path: Path, monkeypatch) -> None:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    env = base_env(tmp_path, bin_dir)
    before = run_neat(tmp_path, ["--json", "--offline"], env)
    assert before.returncode == 0, before.stderr
    calls = tmp_path / "ambient-calls"
    contaminated_bin = tmp_path / "ambient-bin"
    contaminated_bin.mkdir()
    for name in ("sima-cli", "insight-admin", "dpkg-query", "curl", "activate-model-compiler"):
        write_exe(contaminated_bin / name, f'#!/usr/bin/env bash\necho "$0" >> "{calls}"\nexit 99\n')
    startup = tmp_path / "ambient-bash-env"
    startup.write_text(f'echo startup >> "{calls}"\nexit 99\n', encoding="utf-8")
    for name, value in {
        "PATH": str(contaminated_bin),
        "HOME": str(tmp_path / "ambient-home"),
        "BASH_ENV": str(startup),
        "PYTHONPATH": str(tmp_path / "ambient-python"),
        "NEAT_INSIGHT_VENV_DIR": "/opt/neat-insight/venv",
        "NEAT_MODEL_COMPILER_DIR": "/sdk-extensions/model-compiler",
        "NEAT_PACKAGE_BUILDINFO_FILE": "/usr/share/sima-neat/buildinfo.json",
        "SIMA_CLI_BIN": str(contaminated_bin / "sima-cli"),
        "CONTAINER_HOST_IP": "192.0.2.99",
    }.items():
        monkeypatch.setenv(name, value)
    after = run_neat(tmp_path, ["--json", "--offline"], env)
    assert after.returncode == 0, after.stderr
    assert (after.stdout, after.stderr) == (before.stdout, before.stderr)
    assert not calls.exists()


@pytest.mark.parametrize("failure", ["metadata", "confirmation", "installer"])
def test_core_only_required_update_failures_remain_fatal(tmp_path: Path, failure: str) -> None:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    env = base_env(tmp_path, bin_dir)
    make_curl(bin_dir)
    if failure == "metadata":
        write_exe(bin_dir / "curl", "#!/usr/bin/env bash\necho download-failed >&2\nexit 28\n")
    calls = tmp_path / "installer-calls"
    write_exe(
        bin_dir / "sima-cli",
        f'#!/usr/bin/env bash\necho "$*" >> "{calls}"\nexit 7\n',
    )
    args = ["update", "--core-only", "--color=never"]
    if failure != "confirmation":
        args.append("--yes")
    proc = run_neat(tmp_path, args, env)
    assert proc.returncode != 0
    if failure == "metadata":
        assert "unable to resolve latest Neat core artifact" in proc.stderr
        assert "download-failed" in proc.stderr
        assert not calls.exists()
    elif failure == "confirmation":
        assert "refusing to update without confirmation" in proc.stderr
        assert not calls.exists()
    else:
        assert proc.returncode == 7
        assert calls.read_text(encoding="utf-8").splitlines() == [
            "install -m https://core.test/main/abcdef0/metadata-minimal.json"
        ]


def test_code_server_access_text_and_json_preserve_legacy_compatibility(tmp_path: Path) -> None:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    env = base_env(tmp_path, bin_dir)
    sdk_release = tmp_path / "sdk-release"
    sdk_release.write_text("SDK Version = 10.0.0.244\n", encoding="utf-8")
    server_dir = tmp_path / "code-server"
    (server_dir / "bin").mkdir(parents=True)
    port_map = tmp_path / "ports.json"
    port_map.write_text(json.dumps({"codeUIHttps": {"host": 28760, "container": 10000}}))
    env.update({
        "ELXR_SDK_RELEASE_FILE": str(sdk_release),
        "NEAT_PORT_MAP_FILE": str(port_map),
        "CODE_SERVER_DIR": str(server_dir),
        "CODE_SERVER_PASSWORD": 'test-"password',
        "CODE_SERVER_HTTPS_PORT": "10000",
        "OPENVSCODE_SERVER_HTTPS_PORT": "10000",
        "OPENVSCODE_SERVER_TOKEN": "legacy-token",
        "CONTAINER_HOST_IP": "192.0.2.10",
    })

    # The CLI sends both contracts to older images: password presence alone
    # must not switch an OpenVSCode image to code-server behavior.
    legacy = run_neat(tmp_path, ["--offline", "--json"], env)
    assert legacy.returncode == 0, legacy.stderr
    legacy_access = json.loads(legacy.stdout)["codeUI"]
    assert legacy_access["backend"] == "openvscode"
    assert "tkn=legacy-token" in legacy_access["localUrl"]
    assert legacy_access["password"] is None

    write_exe(server_dir / "bin" / "code-server", "#!/bin/sh\nexit 0\n")
    for password, without_password in [('test-"password', "0"), ("", "0"), ('test-"password', "1")]:
        env["CODE_SERVER_PASSWORD"] = password
        env["CODE_SERVER_WITHOUT_PASSWORD"] = without_password
        proc = run_neat(tmp_path, ["--offline", "--color=never"], env)
        assert proc.returncode == 0, proc.stderr
        assert "https://127.0.0.1:28760/?folder=/workspace" in proc.stdout
        assert "https://192.0.2.10:28760/?folder=/workspace" in proc.stdout
        assert "tkn=" not in proc.stdout
        assert "URLs contain an access token" not in proc.stdout
        result = run_neat(tmp_path, ["--offline", "--json"], env)
        assert result.returncode == 0, result.stderr
        access = json.loads(result.stdout)["codeUI"]
        assert access["backend"] == "code-server"
        assert "tkn=" not in access["localUrl"]
        if without_password == "1":
            assert access["auth"] == "none"
            assert access["password"] is None
            assert "VS Code password" not in proc.stdout
        else:
            assert access["auth"] == "password"
            assert access["password"] == (password or "legacy-token")
            assert "Enter this password when prompted by code-server." in proc.stdout

    env["CODE_SERVER_PASSWORD"] = ""
    env["OPENVSCODE_SERVER_TOKEN"] = ""
    env["CODE_SERVER_WITHOUT_PASSWORD"] = "0"
    proc = run_neat(tmp_path, ["--offline", "--color=never"], env)
    assert proc.returncode == 0, proc.stderr
    assert "CODE_SERVER_PASSWORD is not available" in proc.stdout
