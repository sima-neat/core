#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${ROOT_DIR}"

MODE="${SANITIZER_MODE:-asan-ubsan}"
CMAKE_BUILD_PARALLEL_LEVEL="${CMAKE_BUILD_PARALLEL_LEVEL:-8}"
SKIP_BUILD="${SANITIZER_SKIP_BUILD:-0}"
TEST_DIR_OVERRIDE="${SANITIZER_TEST_DIR:-}"
export CMAKE_BUILD_PARALLEL_LEVEL

usage() {
  cat <<USAGE
Usage: SANITIZER_MODE=<asan-ubsan|tsan> bash scripts/ci/run_sanitizer_gate.sh [options]

Options:
  --mode <asan-ubsan|tsan>    Override sanitizer mode
  --test-dir <path>           Run tests from prebuilt installed artifacts (no build)
  --build-dir <path>          Override local CMake build directory
  -h, --help                  Show this help
USAGE
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --mode)
      MODE="${2:-}"
      shift 2
      ;;
    --test-dir)
      TEST_DIR_OVERRIDE="${2:-}"
      SKIP_BUILD=1
      shift 2
      ;;
    --build-dir)
      BUILD_DIR="${2:-}"
      shift 2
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

asan_ubsan_tests=(
  unit_builder_test
  unit_caps_bridge_test
  unit_graph_compiler_topology_test
  unit_graph_compiler_spec_validation_test
  unit_graph_join_bundle_test
  unit_graph_join_encoded_with_meta_test
  unit_graph_stamp_frame_id_test
  unit_graph_strict_sync_store_test
  unit_contracts_test
  unit_detection_types_bbox_test
  unit_gst_data_adapter_edge_test
  unit_node_metadata_sender_test
  unit_video_sender_test
  unit_transport_output_nodes_test
  unit_nodes_test
  unit_outputspec_test
  unit_pipeline_internal_build_test
  unit_graph_naming_transform_test
  unit_model_infer_output_name_test
  unit_model_input_spec_contract_test
  unit_model_output_spec_contract_test
  unit_model_metadata_test
  unit_model_stage_fragments_test
  unit_run_api_matrix_test
  unit_graph_io_contract_test
  unit_simaai_guard_test
  unit_stage_metadata_query_test
  unit_tensor_conversion_policy_test
  unit_tensor_image_mapping_test
  caps_negotiation_matrix_regression_test
  gst_data_adapter_runtime_regression_test
  pull_timeout_regression_test
  graph_naming_pipeline_integration_test
  graph_rtsp_lifecycle_regression_test
  graph_validate_report_regression_test
  stage_routing_regression_test
  graph_deterministic_routing_regression_test
  hybrid_graph_basic_test
)

tsan_tests=(
  unit_builder_test
  unit_contracts_test
  unit_graph_strict_sync_store_test
  unit_run_api_matrix_test
  unit_graph_naming_transform_test
  graph_validate_report_regression_test
  graph_naming_pipeline_integration_test
  stage_routing_regression_test
  graph_deterministic_routing_regression_test
  hybrid_graph_fanout_test
)

join_regex() {
  local -n arr_ref=$1
  local regex=""
  local t
  for t in "${arr_ref[@]}"; do
    if [[ -n "${regex}" ]]; then
      regex+="|"
    fi
    regex+="${t}"
  done
  printf '^(%s)$\n' "${regex}"
}

BUILD_DIR="${BUILD_DIR:-build-${MODE}-gate}"
TEST_DIR=""
PREFLIGHT_DIR=""

# Each report also goes to its own file, report.<executable>.<pid>. Core passes stdout and stderr
# through a filter thread, and a sanitizer that stops the process can leave its report in that pipe.
REPORTS="${ROOT_DIR}/_work/sanitizer-${MODE}-reports"
REPORT_OPTIONS="log_path=${REPORTS}/report:log_exe_name=1"
if [[ "${MODE}" == "asan-ubsan" ]]; then
  TESTS=("${asan_ubsan_tests[@]}")
  # Disable default leak detection in this gate because third-party runtime
  # initialization can report non-actionable leaks and hide project findings.
  export ASAN_OPTIONS="${ASAN_OPTIONS:-detect_leaks=0:abort_on_error=1:halt_on_error=1}:${REPORT_OPTIONS}"
  export UBSAN_OPTIONS="${UBSAN_OPTIONS:-print_stacktrace=1:halt_on_error=1}:${REPORT_OPTIONS}"
elif [[ "${MODE}" == "tsan" ]]; then
  TESTS=("${tsan_tests[@]}")
  export TSAN_OPTIONS="${TSAN_OPTIONS:-halt_on_error=1:history_size=7}:${REPORT_OPTIONS}"
else
  echo "ERROR: Unsupported SANITIZER_MODE='${MODE}'. Use asan-ubsan or tsan." >&2
  exit 1
fi

echo "[sanitizer-gate] mode=${MODE} skip_build=${SKIP_BUILD}"

if [[ "${SKIP_BUILD}" == "1" ]]; then
  TEST_DIR="${TEST_DIR_OVERRIDE}"
  if [[ -z "${TEST_DIR}" ]]; then
    echo "ERROR: SANITIZER_TEST_DIR is required when SANITIZER_SKIP_BUILD=1." >&2
    exit 1
  fi
  if [[ ! -d "${TEST_DIR}" ]]; then
    echo "ERROR: SANITIZER_TEST_DIR does not exist: ${TEST_DIR}" >&2
    exit 1
  fi
  # One absolute spelling, so a relative path or a trailing slash still matches and rebases.
  TEST_DIR="$(cd -- "${TEST_DIR}" && pwd -P)"
  PREFLIGHT_DIR="${TEST_DIR}"
  if [[ "${TEST_DIR}" == */lib/sima-neat/tests ]]; then
    # Installed extras keep the producer's build-tree paths; point them at this install.
    EXTRAS_LIB_DIR="${TEST_DIR%/tests}"
    mapfile -t REBASE_FILES < <(find "${EXTRAS_LIB_DIR}" -type f -name CTestTestfile.cmake | sort)
    if [[ "${#REBASE_FILES[@]}" -eq 0 ]]; then
      echo "[sanitizer-gate] setup failure: no CTestTestfile.cmake under ${EXTRAS_LIB_DIR}." >&2
      exit 1
    fi
    # Escape the replacement, so an install path may contain & or |.
    sed_escape() { printf '%s' "$1" | sed -e 's/[\\&|]/\\&/g'; }
    sed -E -i \
      -e "s|/[^\"[:space:]]*/build/tests/|$(sed_escape "${TEST_DIR}")/|g" \
      -e "s|/[^\"[:space:]]*/build/tutorials/|$(sed_escape "${EXTRAS_LIB_DIR}")/tutorials/|g" \
      "${REBASE_FILES[@]}"
    if grep -nE '/build/(tests|tutorials)/' "${REBASE_FILES[@]}" >&2; then
      echo "[sanitizer-gate] setup failure: build-tree paths remain in the installed CTest files above." >&2
      exit 1
    fi
  fi
else
  if [[ "${MODE}" == "asan-ubsan" ]]; then
    cmake -S . -B "${BUILD_DIR}" \
      -DSIMA_ENABLE_ASAN=ON \
      -DSIMA_ENABLE_UBSAN=ON \
      -DSIMA_ENABLE_TSAN=OFF
  else
    cmake -S . -B "${BUILD_DIR}" \
      -DSIMA_ENABLE_ASAN=OFF \
      -DSIMA_ENABLE_UBSAN=OFF \
      -DSIMA_ENABLE_TSAN=ON
  fi
fi

regex="$(join_regex TESTS)"

if [[ "${SKIP_BUILD}" != "1" ]]; then
  echo "[sanitizer-gate] building test targets..."
  build_targets=(unit_modalix_contract_preflight_test "${TESTS[@]}")
  cmake --build "${BUILD_DIR}" --target "${build_targets[@]}" -j"${CMAKE_BUILD_PARALLEL_LEVEL:-8}"
  TEST_DIR="${BUILD_DIR}/tests"
  PREFLIGHT_DIR="${BUILD_DIR}"
fi

#echo "[sanitizer-gate] running Modalix preflight..."
#ctest --test-dir "${PREFLIGHT_DIR}" --output-on-failure -R "^unit_modalix_contract_preflight_test$" --no-tests=error

python3 tools/ci/verify_ctest_exact_selection.py --test-dir "${TEST_DIR}" --regex "${regex}"

# CTest resolves a relative JUnit path against the test directory; keep one absolute file per mode.
JUNIT="${ROOT_DIR}/_work/sanitizer-${MODE}.xml"
mkdir -p "$(dirname "${JUNIT}")"
rm -rf "${JUNIT}" "${REPORTS}"
mkdir -p "${REPORTS}"
echo "[sanitizer-gate] running ${#TESTS[@]} tests; results in ${JUNIT}"
ctest_rc=0
ctest --test-dir "${TEST_DIR}" --output-on-failure --no-tests=error -R "${regex}" \
  --output-junit "${JUNIT}" || ctest_rc=$?
if [[ ! -s "${JUNIT}" ]]; then
  echo "[sanitizer-gate] setup failure: CTest exited ${ctest_rc} without writing ${JUNIT}." >&2
  exit "$(( ctest_rc == 0 ? 1 : ctest_rc ))"
fi

for report in "${REPORTS}"/report.*; do
  [[ -f "${report}" ]] || continue
  echo "[sanitizer-gate] ${report##*/}:"
  cat "${report}"
done

# Name each test that did not pass: sanitizer report, functional failure or not run.
if ! python3 - "${JUNIT}" "${REPORTS}" <<'PYCLASSIFY'
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

markers = ('ERROR: AddressSanitizer', 'ERROR: LeakSanitizer', 'WARNING: ThreadSanitizer',
           'runtime error:')
for case in ET.parse(sys.argv[1]).getroot().iter('testcase'):
    if case.get('status') == 'run' and case.find('failure') is None:
        continue
    if case.find('failure') is None:
        kind = 'not run'
    elif (any(Path(sys.argv[2]).glob(f"report.{case.get('name')}.*"))
          or any(marker in ''.join(case.itertext()) for marker in markers)):
        kind = 'sanitizer report'
    else:
        kind = 'functional failure'
    print(f"[sanitizer-gate] {kind}: {case.get('name')} (status {case.get('status')})")
PYCLASSIFY
then
  echo "[sanitizer-gate] setup failure: ${JUNIT} is not readable JUnit." >&2
  # The result check below refuses it when CTest itself exited 0.
fi

if [[ "${ctest_rc}" -ne 0 ]]; then
  echo "[sanitizer-gate] ${MODE}: CTest exited ${ctest_rc}." >&2
  exit "${ctest_rc}"
fi
# CTest exits 0 when a test skips; the results must show that every selected ID passed.
python3 tools/ci/verify_ctest_exact_selection.py --test-dir "${TEST_DIR}" --regex "${regex}" --junit "${JUNIT}"

echo "[sanitizer-gate] ${MODE}: all ${#TESTS[@]} tests passed."
