"""Check that sourcing scripts/use_neatdecoder.sh leaves the caller's shell options alone."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "use_neatdecoder.sh"
LIB_NAME = "libgstneatdecoder.so"

# A caller with errexit, nounset and pipefail off. The last line prints only if
# the caller is still running after the script returns.
CALLER = """
set +e +u
set +o pipefail
flags_before="$-"
options_before="$(set +o)"
source "$1" >/dev/null 2>&1
echo "status=$?"
echo "flags_before=${flags_before}"
echo "flags=$-"
if [[ -o pipefail ]]; then echo "pipefail=on"; else echo "pipefail=off"; fi
options="changed"
[[ "$(set +o)" == "${options_before}" ]] && options="same"
echo "options=${options}"
echo "path=$(printenv GST_PLUGIN_PATH_1_0)"
echo "caller=alive"
"""


def source_script(plugin_dir: Path) -> dict[str, str]:
    env = {key: value for key, value in os.environ.items()
           if not key.startswith(("GST_", "SIMA_"))}
    env["SIMA_GST_PLUGIN_DIR"] = str(plugin_dir)
    result = subprocess.run(
        ["bash", "-c", CALLER, "caller", str(SCRIPT)],
        check=False,
        text=True,
        capture_output=True,
        env=env,
    )
    return dict(line.split("=", 1) for line in result.stdout.splitlines() if "=" in line)


def test_sourcing_keeps_caller_options_and_exports_plugin_path(tmp_path: Path) -> None:
    plugin_dir = tmp_path / "plugins"
    plugin_dir.mkdir()
    (plugin_dir / LIB_NAME).write_bytes(b"")

    out = source_script(plugin_dir)

    assert out.get("status") == "0", out
    assert out["flags"] == out["flags_before"], out
    assert out["pipefail"] == "off", out
    assert out["options"] == "same", out
    assert out["path"] == str(plugin_dir), out


@pytest.mark.parametrize("missing", ["directory", "library"])
def test_failed_source_returns_without_ending_caller(tmp_path: Path, missing: str) -> None:
    plugin_dir = tmp_path / "plugins"
    if missing == "library":
        plugin_dir.mkdir()

    out = source_script(plugin_dir)

    assert out.get("caller") == "alive", out
    assert out["status"] == "1", out
    assert out["options"] == "same", out
    assert out["path"] == "", out
