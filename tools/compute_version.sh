#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT_DIR}"

package_version="$(python3 - <<'PY'
import json
from pathlib import Path

manifest_path = Path("deps/manifest.json")
data = json.loads(manifest_path.read_text(encoding="utf-8"))
version = str(data.get("package-version", "")).strip()
if not version:
    raise SystemExit(f"Missing or empty 'package-version' in {manifest_path}")
print(version)
PY
)"

# A release tag (vP or vP_BN) must agree with deps/manifest.json.
version="$(python3 tools/release_version.py)"

if [[ -z "${version}" ]]; then
  version="${package_version}"
  branch="$(git rev-parse --abbrev-ref HEAD 2>/dev/null || true)"
  hash="$(git rev-parse --short=12 HEAD 2>/dev/null || true)"

  if [[ -z "${branch}" || "${branch}" == "HEAD" ]]; then
    branch="${GITHUB_HEAD_REF:-${GITHUB_REF_NAME:-}}"
  fi
  if [[ -z "${hash}" && -n "${GITHUB_SHA:-}" ]]; then
    hash="${GITHUB_SHA:0:12}"
  fi

  if [[ -n "${branch}" && -n "${hash}" ]]; then
    branch="$(
      printf '%s' "${branch}" \
        | tr '[:upper:]' '[:lower:]' \
        | sed -E 's#[^a-z0-9.+~-]+#-#g; s#^-+##; s#-+$##'
    )"
    if [[ -z "${branch}" ]]; then
      branch="branch"
    fi
    version="${package_version}+${branch}.${hash}"
  fi
fi

version="$(printf '%s' "${version}" | sed -E 's#[^A-Za-z0-9.+~-]+#-#g')"

echo "${version}"
