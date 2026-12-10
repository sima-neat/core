#!/usr/bin/env bash
# Run tools/ci/remove_dataflow.sh on the PCIe card: copy it over ssh, pass DEVKIT_PASSWORD as the first line of
# the session's stdin (never on a command line, never printed), remove the copy. The card's last line is
# `remove_dataflow: OK, ...` or `remove_dataflow: FAILED, ...`; the exit status is the script's. No set -x here.
set -euo pipefail
set +x

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=common.sh
source "${SCRIPT_DIR}/common.sh"

ssh_card 'mkdir -p "$HOME/tmp" && cat > "$HOME/tmp/remove_dataflow.sh"' < "${WORKSPACE}/tools/ci/remove_dataflow.sh"
printf '%s\n' "${DEVKIT_PASSWORD:-}" | ssh_card "IFS= read -r DEVKIT_PASSWORD; export DEVKIT_PASSWORD; \
  RUNNER_NAME='card behind ${RUNNER_NAME:-$(hostname)}' bash \"\$HOME/tmp/remove_dataflow.sh\" </dev/null; rc=\$?; \
  rm -f \"\$HOME/tmp/remove_dataflow.sh\"; exit \$rc"
