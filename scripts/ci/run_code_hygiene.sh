#!/usr/bin/env bash
set -euo pipefail

MODE="changed"
BASE_REF="${HYGIENE_BASE_REF:-}"
FORMAT_VERBOSE=0

usage() {
  cat <<USAGE
Usage: scripts/ci/run_code_hygiene.sh [--changed-only|--all] [--base-ref <ref>] [--format-verbose]
USAGE
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --changed-only)
      MODE="changed"
      shift
      ;;
    --all)
      MODE="all"
      shift
      ;;
    --base-ref)
      BASE_REF="${2:-}"
      shift 2
      ;;
    --format-verbose)
      FORMAT_VERBOSE=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "Unknown option: $1" >&2
      usage
      exit 1
      ;;
  esac
done

args=()
if [[ "${MODE}" == "all" ]]; then
  args+=(--all)
else
  args+=(--changed-only)
fi
if [[ -n "${BASE_REF}" ]]; then
  args+=(--base-ref "${BASE_REF}")
fi

format_args=("${args[@]}")
if [[ "${FORMAT_VERBOSE}" -eq 1 ]]; then
  format_args+=(--verbose)
fi

echo "[code-hygiene] checking internal header boundaries"
./scripts/check_internal_headers.sh

echo "[code-hygiene] checking Python binding GIL guards"
stock_gil_use='(nb|nanobind)::gil_scoped_(release|acquire)|Py_(BEGIN|END)_ALLOW_THREADS'
stock_gil_use+='|PyEval_(Save|Restore|Acquire|Release)Thread|PyGILState_(Ensure|Release)'
status=0
grep -rnE "${stock_gil_use}" python/src pcie_host/python/src || status=$?
# Only "no match" passes: a match and a grep error, such as a missing directory, both fail.
if [[ "${status}" -ne 1 ]]; then
  echo "[error] Python bindings must release and take the GIL with the guards of shared/python/Gil.h" >&2
  exit 1
fi

echo "[code-hygiene] checking C/C++ formatting"
./scripts/check_format.sh "${format_args[@]}"

echo "[code-hygiene] checking CMake style"
./scripts/check_cmake_format.sh "${args[@]}"

echo "[code-hygiene] checking duplicate includes"
./scripts/check_duplicate_includes.sh "${args[@]}"

echo "[code-hygiene] checking clang-tidy"
SIMANEAT_STRICT_WARNINGS="${SIMANEAT_STRICT_WARNINGS:-ON}" ./scripts/run_cpp_tidy.sh "${args[@]}"

echo "[code-hygiene] OK"
