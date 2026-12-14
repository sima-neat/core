#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=common.sh
source "${SCRIPT_DIR}/common.sh"

# The DevKit firmware for this build's SDK, such as 3.1.0_develop_B3120. CI takes
# it from the runner resolver: for official builds it differs from the manifest's
# elxr_version.
expected="${EXPECTED_ELXR_VERSION:-}"
if [[ ! "${expected}" =~ ^[0-9]+\.[0-9]+\.[0-9]+_(master|develop)_B[1-9][0-9]*$ ]]; then
  echo "ERROR: EXPECTED_ELXR_VERSION must name the exact build the PCIe card needs, got '${expected}'." >&2
  exit 1
fi
# Neat Dataflow installs only on the prep card: the build required here must be exactly DATAFLOW_PREP_FIRMWARE
# (vulcan-ci.yml env), so the card check below also proves the card is on it.
if [[ -z "${DATAFLOW_PREP_FIRMWARE:-}" || "${expected}" != "${DATAFLOW_PREP_FIRMWARE}" ]]; then
  echo "ERROR: This build needs ${expected}, but Neat Dataflow installs only on a card on ${DATAFLOW_PREP_FIRMWARE:-<DATAFLOW_PREP_FIRMWARE unset>}; refusing before any install." >&2
  exit 1
fi

# The echo keeps the files apart when the first has no final newline.
build_files="$(ssh_card 'for file in /etc/build /etc/buildinfo; do cat "$file" 2>/dev/null; echo; done')"
actual="$(sed -nE 's/^[[:space:]]*SIMA_BUILD_VERSION[[:space:]]*=[[:space:]]*([^[:space:]]+)[[:space:]]*$/\1/p' \
  <<<"${build_files}" | sort -u | paste -sd, -)"

write_state_var PCIE_CARD_BUILD_EXPECTED "${expected}"
write_state_var PCIE_CARD_BUILD_ACTUAL "${actual}"

compatible=false
if [[ "${actual}" == "${expected}" ]]; then
  compatible=true
fi
if [[ -n "${GITHUB_OUTPUT:-}" ]]; then
  printf 'compatible=%s\n' "${compatible}" >>"${GITHUB_OUTPUT}"
fi
if [[ "${compatible}" != true ]]; then
  echo "ERROR: The PCIe card is on ${actual:-an unknown build}, but this build needs ${expected}. Update the card before rerunning." >&2
  exit 1
fi
echo "PCIe card is on the exact build: ${actual}"
