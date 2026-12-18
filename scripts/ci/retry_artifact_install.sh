#!/usr/bin/env bash
set -euo pipefail

for attempt in 1 2 3 4; do
  if "$@"; then
    exit 0
  fi
  if [[ "${attempt}" -eq 4 ]]; then
    echo "Artifact installation failed after ${attempt} attempts." >&2
    exit 1
  fi
  delay=$((attempt * 10))
  echo "Artifact installation attempt ${attempt} failed; retrying in ${delay}s." >&2
  sleep "${delay}"
done
