#!/usr/bin/env bash
set -euo pipefail

# ------------------------------------------------------------------------------
# Configuration
# ------------------------------------------------------------------------------
BUILD_DIR=build
BUILD_TYPE=Release
OS_NAME="$(uname -s)"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="${SCRIPT_DIR}"
WORKSPACE_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
ORIGINAL_SOURCE_DIR="${SIMANEAT_ORIGINAL_SOURCE_DIR:-${SCRIPT_DIR}}"
ORIGINAL_WORKSPACE_ROOT="${SIMANEAT_ORIGINAL_WORKSPACE_ROOT:-${WORKSPACE_ROOT}}"
SHADOW_BUILD_MODE="${SIMANEAT_SHADOW_BUILD:-auto}"
SHADOW_BUILD_ACTIVE="${SIMANEAT_SHADOW_BUILD_ACTIVE:-OFF}"
SOURCE_FS_TYPE=""
# Relative --scheduler/--llima paths name folders from where build.sh was called.
CALLER_DIR="${SIMANEAT_CALLER_DIR:-${PWD}}"
cd "${REPO_ROOT}"

# Defaults
BUILD_TESTS=OFF
BUILD_TUTORIALS=OFF
BUILD_DOCS=OFF
BUILD_ALL=OFF
DO_CLEAN=OFF
DOCS_ONLY=OFF
INSTALL_NODE=ON
SKIP_DOCS=OFF
INSTALL_DEPS_ONLY=OFF
INSTALL_AFTER_BUILD=OFF
SKIP_DIST=OFF
BUILD_PYTHON=OFF
BUILD_FUZZ=OFF
ALLOW_FUZZ_IN_NEAT_SDK="${SIMANEAT_ALLOW_FUZZ_IN_NEAT_SDK:-OFF}"
BUILD_SANITIZER_MODE=""
SIMA_ENABLE_ASAN=OFF
SIMA_ENABLE_UBSAN=OFF
SIMA_ENABLE_TSAN=OFF
SIMANEAT_SANITIZER_GATE_ONLY_EXTRAS=OFF
INSTALL_NEAT_LLIMA=OFF
SKIP_NEAT_LLIMA=OFF
STRICT_WARNINGS="${SIMANEAT_STRICT_WARNINGS:-OFF}"
NEAT_DEPS_MANIFEST="${NEAT_DEPS_MANIFEST:-deps/manifest.json}"
NEAT_VULCAN_ENV="${NEAT_VULCAN_ENV:-production}"
NEAT_VULCAN_BASE_URL="${NEAT_VULCAN_BASE_URL:-}"
NEAT_LLIMA_VULCAN_REPOSITORY="${NEAT_LLIMA_VULCAN_REPOSITORY:-llima/debs}"
NEAT_LLIMA_ARTIFACT_DIR="${NEAT_LLIMA_ARTIFACT_DIR:-}"
NEAT_RESOLVED_MANIFEST="${NEAT_RESOLVED_MANIFEST:-${BUILD_DIR}/resolved_manifest.json}"
NEAT_PACKAGE_BUILDINFO_JSON="${NEAT_PACKAGE_BUILDINFO_JSON:-${BUILD_DIR}/buildinfo.json}"
NEAT_DEPS_DIR="${NEAT_DEPS_DIR:-deps}"
NEAT_DEP_HEADERS_DIR="${REPO_ROOT}/deps/headers"
NEAT_BACKEND_DIR="${REPO_ROOT}/deps/backend"
NEAT_BACKEND_DEB_DIR="${NEAT_BACKEND_DIR}/debs"
NEAT_SCHEDULER_DEPS_DIR="${REPO_ROOT}/deps/scheduler"
NEAT_SCHEDULER_ARTIFACT_DIR="${NEAT_SCHEDULER_ARTIFACT_DIR:-}"
NEAT_DATAFLOW_DEPS_DIR="${REPO_ROOT}/deps/dataflow"
NEAT_DATAFLOW_ARTIFACT_DIR=""
# Hashes of the LLiMa packages last unpacked into the SDK sysroot.
NEAT_SYSROOT_LLIMA_RECORD="var/lib/sima-neat/llima.sha256"
UPDATE_SYSROOT=OFF
NEAT_LLIMA_DEB_DIR="${NEAT_LLIMA_DEB_DIR:-${NEAT_DEPS_DIR}/llima-debs}"
NEAT_LLIMA_RESOLVED_REF=""
NEAT_LLIMA_REQUESTED_REF=""
NEAT_LLIMA_SNAP_POLICY=OFF
NEAT_LLIMA_SNAP_TAG_POLICY=OFF
ELXR_SDK_RELEASE_FILE="${ELXR_SDK_RELEASE_FILE:-/etc/sdk-release}"
ELXR_INIT_SCRIPT="${ELXR_INIT_SCRIPT:-/opt/bin/simaai-init-build-env}"
ELXR_MACHINE="${ELXR_MACHINE:-modalix}"
ELXR_SDK=OFF
ELXR_SDK_VERSION=""
ELXR_VERSION=""
ELXR_WHEEL_HOST_PLATFORM="${ELXR_WHEEL_HOST_PLATFORM:-}"
ELXR_HOST_PYTHON_EXECUTABLE=""
ELXR_TARGET_PYTHON_VERSION=""
ELXR_TARGET_PYTHON_INCLUDE_DIR=""
DEVKIT_DEPLOY_USER="${DEVKIT_DEPLOY_USER:-sima}"
NEAT_PACKAGE_NAME="${NEAT_PACKAGE_NAME:-sima-neat}"
NEAT_PACKAGE_DESCRIPTION="${NEAT_PACKAGE_DESCRIPTION:-SiMa.ai Palette Neat}"
NEAT_PACKAGE_INSTALL_SCRIPT="${NEAT_PACKAGE_INSTALL_SCRIPT:-install_neat_framework.sh}"
NEAT_INSTALL_MANIFEST="${NEAT_INSTALL_MANIFEST:-neat-install-manifest.txt}"
NEAT_EXTRAS_SELECTABLE_NAME="${NEAT_EXTRAS_SELECTABLE_NAME:-SiMa Neat extras (tutorials/tests)}"
SIMA_CLI_BIN="${SIMA_CLI_BIN:-sima-cli}"
SIMANEAT_BOOTSTRAP_SIMA_CLI="${SIMANEAT_BOOTSTRAP_SIMA_CLI:-auto}"
SIMANEAT_SCCACHE="${SIMANEAT_SCCACHE:-auto}"

# shellcheck source=scripts/configure_sccache.sh
source "${REPO_ROOT}/scripts/configure_sccache.sh"

# ------------------------------------------------------------------------------
# System dependencies
# ------------------------------------------------------------------------------
SYSTEM_DEPS_LINUX=(
  build-essential
  cmake
  pkg-config
  git
  curl
  wget
  doxygen
  graphviz
  ffmpeg
  libgstreamer1.0-dev
  libgstreamer-plugins-base1.0-dev
  libgstreamer-plugins-bad1.0-dev
  gstreamer1.0-plugins-base
  gstreamer1.0-plugins-good
  gstreamer1.0-plugins-bad
  gstreamer1.0-plugins-ugly
  gstreamer1.0-libav
  gstreamer1.0-tools
  libopenh264-dev
  libgstrtspserver-1.0-dev
  libglib2.0-dev
  libopencv-dev
  nlohmann-json3-dev
  libcpp-httplib-dev
  libyaml-cpp-dev
  clang
  clang-format
  ripgrep
)

SYSTEM_DEPS_MAC=(
  cmake
  pkg-config
  git
  curl
  wget
  doxygen
  graphviz
  gstreamer
  gst-plugins-base
  gst-plugins-bad
  gst-rtsp-server
  glib
  opencv
  nlohmann-json
  cpp-httplib
  yaml-cpp
)

SELECTED_SYSTEM_DEPS_LINUX=()
SELECTED_SYSTEM_DEPS_MAC=()
BUILD_JOBS=""

detect_fs_type() {
  local path="$1"
  local fs_type=""

  if command -v findmnt >/dev/null 2>&1; then
    fs_type="$(findmnt -T "${path}" -n -o FSTYPE 2>/dev/null | head -n1 || true)"
  fi

  if [[ -z "${fs_type}" ]]; then
    if [[ "${OS_NAME}" == "Darwin" ]]; then
      fs_type="$(stat -f %T "${path}" 2>/dev/null || true)"
    else
      fs_type="$(stat -f -c %T "${path}" 2>/dev/null || true)"
    fi
  fi

  printf '%s\n' "${fs_type}"
}

lowercase() {
  printf '%s' "$1" | tr '[:upper:]' '[:lower:]'
}

is_remote_fs_type() {
  local fs_type
  fs_type="$(lowercase "$1")"
  case "${fs_type}" in
    cifs|nfs|nfs4|smb2|smb3|smbfs|fuse.sshfs)
      return 0
      ;;
    *)
      return 1
      ;;
  esac
}

shadow_workspace_path() {
  local key
  key="$(printf '%s\n' "${ORIGINAL_WORKSPACE_ROOT}" | cksum | awk '{print $1}')"
  printf '%s\n' "${SIMANEAT_SHADOW_ROOT:-/tmp/sima-neat-shadow-${key}}"
}

copy_shadow_source() {
  local source="$1" destination="$2"
  mkdir -p "${destination}"
  tar -C "${source}" --exclude='./.git' --exclude='./build' \
    --exclude='./build-*' --exclude='./dist' --exclude='./tmp' \
    --exclude='./deps/backend' --exclude='./deps/scheduler' --exclude='./website/node_modules' \
    --exclude='__pycache__' --exclude='.pytest_cache' -cf - . | tar -C "${destination}" -xf -
}

prepare_shadow_workspace() {
  local shadow_root="$1"

  rm -rf "${shadow_root}"
  mkdir -p "${shadow_root}"

  copy_shadow_source "${REPO_ROOT}" "${shadow_root}/core"
}

maybe_reexec_from_shadow() {
  if [[ "${SHADOW_BUILD_ACTIVE}" == "ON" || "${INSTALL_DEPS_ONLY}" == "ON" ]]; then
    return 0
  fi

  SOURCE_FS_TYPE="$(detect_fs_type "${ORIGINAL_SOURCE_DIR}")"

  case "$(lowercase "${SHADOW_BUILD_MODE}")" in
    off|0|false|no)
      return 0
      ;;
    force|on|1|true|yes)
      ;;
    auto|"")
      if ! is_remote_fs_type "${SOURCE_FS_TYPE}"; then
        return 0
      fi
      ;;
    *)
      echo "ERROR: Unsupported SIMANEAT_SHADOW_BUILD mode: ${SHADOW_BUILD_MODE}" >&2
      echo "Use one of: auto, off, force" >&2
      exit 1
      ;;
  esac

  local shadow_root
  shadow_root="$(shadow_workspace_path)"

  echo "Detected remote source filesystem: ${SOURCE_FS_TYPE:-unknown}"
  echo "Preparing local shadow workspace at ${shadow_root}"
  prepare_shadow_workspace "${shadow_root}"

  echo "Re-running build from shadow workspace..."
  (
    cd "${shadow_root}/core"
    SIMANEAT_SHADOW_BUILD_ACTIVE=ON \
    SIMANEAT_ORIGINAL_SOURCE_DIR="${ORIGINAL_SOURCE_DIR}" \
    SIMANEAT_ORIGINAL_WORKSPACE_ROOT="${ORIGINAL_WORKSPACE_ROOT}" \
    SIMANEAT_CALLER_DIR="${CALLER_DIR}" \
    bash "${shadow_root}/core/build.sh" "$@"
  )
  local rc=$?
  if [[ "${rc}" -ne 0 ]]; then
    echo "Shadow build failed. Workspace retained at ${shadow_root}" >&2
    exit "${rc}"
  fi

  echo
  echo "Shadow build completed successfully."
  echo "Shadow source   : ${shadow_root}/core"
  echo "Shadow build dir: ${shadow_root}/core/${BUILD_DIR}"
  exit 0
}

usage() {
  cat <<USAGE
Usage: ./build.sh [options]

Options:
  --dev-only     Build only the core library + headers (DEFAULT)
  --all          Build library + tests + tutorials + Python wheel
  --python       Build Python bindings (pyneat) in addition to selected targets
  --fuzz         Build fuzz-enabled package artifacts (core + dev + extras + wheel)
  --asan-ubsan   Enable ASan+UBSan instrumentation for this build
  --tsan         Enable TSan instrumentation for this build
  --scheduler PATH
                 Use the Scheduler DEB folder at PATH instead of downloading it from Vulcan
  --llima PATH   Use the LLiMa DEB folder at PATH instead of downloading it from Vulcan
  --dataflow PATH
                 Use the Neat Dataflow runtime DEB folder at PATH (neat-dataflow,
                 neat-dataflow-dev and optionally neat-dataflow-test-dev, as the runtime's
                 cpack writes them) instead of the package deps/manifest.json names. This is
                 the one way to build Core against a local runtime.
  --update-sysroot
                 Update the SDK sysroot to the Scheduler set's pinned version first
                 (runs sudo sysroot update). Without it, build.sh only warns on a mismatch.
  --install-neat-internals, --install-deps
                 Prepare Scheduler dependencies and existing LLiMa dependencies
  --no-llima     Build LLiMa-independent Core targets using the unavailable stubs
  --doc          Build only docs
  --install      After build/package, install artifacts into the current environment.
                 In paired eLxr SDK mode, also deploy/install on the paired DevKit.
  --no-dist      Skip DEB packaging
  --clean        Remove build directory before building
  --no-doc       Skip documentation build (even with --all)
  --no-node      Skip Node.js install (docs build will not work)
  --install-deps-only
                 Install system dependencies and dependency headers, then exit
  -h, --help     Show this help

Environment:
  SIMANEAT_SHADOW_BUILD=auto|off|force
                 Auto-stage a local shadow workspace for builds from remote filesystems.
  SIMANEAT_SHADOW_ROOT=/tmp/sima-neat-shadow-<id>
                 Override where the shadow workspace is created.
  NEAT_DEPS_MANIFEST=deps/manifest.json
                 Manifest used to resolve Vulcan dependency artifacts.
  NEAT_VULCAN_ENV=production
                 Vulcan environment used for dependency artifact installs.
  NEAT_SCHEDULER_ARTIFACT_DIR=/path/to/scheduler-debs
                 Same as --scheduler. The folder holds the complete Scheduler set:
                 simaai-scheduler, the simaai-runner and simaai-kernels-dev it was
                 built with, and the firmware and Codecs packages it consumed.
  NEAT_LLIMA_ARTIFACT_DIR=/path/to/llima/dist/debs
                 Same as --llima.
  SIMA_CLI_BIN=sima-cli
                 sima-cli executable used for Vulcan installs and metadata generation.
  SIMANEAT_SCCACHE=auto|on|off
                 Enable the persistent compiler cache. auto bootstraps a pinned,
                 checksum-verified sccache binary when needed.
  SCCACHE_DIR=~/.cache/sima-neat/sccache
                 Persistent local compiler-cache directory.
  SCCACHE_CACHE_SIZE=10G
                 Maximum local compiler-cache size.

Examples:
  ./build.sh
  ./build.sh --dev-only
  ./build.sh --all
  ./build.sh --fuzz
  ./build.sh --doc
  ./build.sh --all --clean
  ./build.sh --scheduler ../scheduler-debs --llima ../llima/dist/debs
USAGE
}

absolute_input_dir() {
  local option="$1" path="$2" resolved
  if [[ -z "${path}" ]] || ! resolved="$(cd "${CALLER_DIR}" && cd "${path}" 2>/dev/null && pwd -P)"; then
    echo "ERROR: ${option} needs an existing directory: ${path}" >&2
    return 1
  fi
  printf '%s\n' "${resolved}"
}

select_scheduler_set() {
  # Core consumes one complete Scheduler set; Scheduler checks its lower packages.
  local variable selected
  for variable in "${!NEAT_KERNELS_@}" "${!NEAT_RUNNER_@}" "${!NEAT_SCHEDULER_@}" "${!NEAT_CODECS_@}"; do
    if [[ "${variable}" == *_SOURCE || "${variable}" == *_PACKAGE_DIR ]] && [[ -n "${!variable}" ]]; then
      echo "ERROR: ${variable} is not read by build.sh; pass a Scheduler DEB folder with --scheduler PATH." >&2
      exit 1
    fi
  done

  rm -rf -- "${NEAT_SCHEDULER_DEPS_DIR}"
  mkdir -p "${NEAT_SCHEDULER_DEPS_DIR}"
  if [[ -n "${NEAT_SCHEDULER_ARTIFACT_DIR}" ]]; then
    local deb scheduler_deb=""
    for deb in "${NEAT_SCHEDULER_ARTIFACT_DIR}"/*.deb; do
      [[ -f "${deb}" && "$(dpkg-deb -f "${deb}" Package)" == simaai-scheduler ]] || continue
      if [[ -n "${scheduler_deb}" ]]; then
        echo "ERROR: More than one simaai-scheduler package in ${NEAT_SCHEDULER_ARTIFACT_DIR}" >&2
        exit 1
      fi
      scheduler_deb="${deb}"
    done
    if [[ -z "${scheduler_deb}" ]]; then
      echo "ERROR: No simaai-scheduler package in ${NEAT_SCHEDULER_ARTIFACT_DIR}" >&2
      exit 1
    fi
    echo "Using local Scheduler packages: ${NEAT_SCHEDULER_ARTIFACT_DIR}"
    # The coordinator shipped in this Scheduler package checks the whole folder.
    dpkg-deb -x "${scheduler_deb}" "${NEAT_SCHEDULER_DEPS_DIR}/bootstrap"
    selected="$(NEAT_SCHEDULER_PACKAGE_DIR="${NEAT_SCHEDULER_DEPS_DIR}/bootstrap" \
      python3 tools/build_dependencies.py select --core "${REPO_ROOT}" --require \
      --cohort-dir "${NEAT_SCHEDULER_ARTIFACT_DIR}" --output "${NEAT_SCHEDULER_DEPS_DIR}/local")"
  else
    require_sima_cli_neat_install
    echo "Acquiring Scheduler packages from Vulcan."
    selected="$(python3 tools/ci/acquire_scheduler.py --core "${REPO_ROOT}" \
      --branch "$(current_core_branch)" --environment "${NEAT_VULCAN_ENV}" \
      --cli "${SIMA_CLI_BIN}" --output "${NEAT_SCHEDULER_DEPS_DIR}/vulcan")"
  fi
  eval "${selected}"
}

select_and_normalize_local_artifact_paths() {
  local variable_name artifact_dir
  local selected
  # Source documentation does not compile or package the runtime closure.
  if [[ "${DOCS_ONLY}" != "ON" ]]; then
    select_scheduler_set
    local -a selection_args=(--require)
    [[ "${INSTALL_DEPS_ONLY}" == "ON" ]] && selection_args+=(--headers-only)
    selected="$(python3 tools/build_dependencies.py select --core "${REPO_ROOT}" "${selection_args[@]}")"
    eval "${selected}"
    select_dataflow_package
  fi

  for variable_name in NEAT_LLIMA_ARTIFACT_DIR; do
    artifact_dir="${!variable_name}"
    if [[ -z "${artifact_dir}" ]]; then
      continue
    fi
    if [[ ! -d "${artifact_dir}" ]]; then
      echo "ERROR: Local artifact directory does not exist: ${artifact_dir}" >&2
      exit 1
    fi
    printf -v "${variable_name}" '%s' "$(cd "${artifact_dir}" && pwd -P)"
    export "${variable_name}"
  done
}

select_dataflow_package() {
  # The Neat Dataflow runtime package (tools/ci/acquire_dataflow.py): the published one
  # deps/manifest.json names, or --dataflow PATH.
  local -a args=(--core "${REPO_ROOT}" --output "${NEAT_DATAFLOW_DEPS_DIR}/selected")
  if [[ -n "${NEAT_DATAFLOW_ARTIFACT_DIR}" ]]; then
    echo "Using local Neat Dataflow packages: ${NEAT_DATAFLOW_ARTIFACT_DIR}"
    args+=(--local "${NEAT_DATAFLOW_ARTIFACT_DIR}")
  else
    require_sima_cli_neat_install
    echo "Acquiring the Neat Dataflow runtime package from Vulcan."
    args+=(--environment "${NEAT_VULCAN_ENV}" --cli "${SIMA_CLI_BIN}" --branch "$(current_core_branch)")
  fi
  rm -rf -- "${NEAT_DATAFLOW_DEPS_DIR}"
  mkdir -p "${NEAT_DATAFLOW_DEPS_DIR}"
  local selected
  selected="$(python3 tools/ci/acquire_dataflow.py "${args[@]}")"
  eval "${selected}"
}

record_dataflow_receipt() {
  # The selected runtime package's receipt joins the backend receipt (written by the Scheduler set's
  # prepare), so the dist's resolved-deps-manifest.json names the exact runtime DEB the dist carries.
  [[ -n "${NEAT_DATAFLOW_RECEIPT:-}" ]] || return 0
  python3 - "${NEAT_BACKEND_DIR}/resolved_manifest.json" "${NEAT_DATAFLOW_RECEIPT}" <<'PYDATAFLOW'
import json, sys
from pathlib import Path
backend, dataflow = Path(sys.argv[1]), Path(sys.argv[2])
data = json.loads(backend.read_text())
receipt = json.loads(dataflow.read_text())
# neat-dataflow Depends on the exact Runner DEB it was built against: the Scheduler set must carry
# that one, or APT refuses the dist on the board after every build-time check passed.
built = receipt.get("buildinfo", {}).get("cohort", {}).get("runner", {}).get("debian_version")
selected = data.get("runner", {}).get("debian_version")
if built != selected:
    raise SystemExit(
        f"ERROR: the Neat Dataflow package {receipt.get('debian_version')} was built against "
        f"simaai-runner {built}, the selected Scheduler set carries simaai-runner {selected}; "
        "publish the runtime against this Scheduler set or move Core's Scheduler pin to the one "
        "the package names (buildinfo.json cohort.scheduler).")
data["dataflow"] = receipt
backend.write_text(json.dumps(data, indent=2) + "\n")
PYDATAFLOW
}

modify_sysroot() {
  "$@" 2>/dev/null || run_privileged "$@"
}

prepare_scheduler_sdk() {
  # Validate the active target SDK; selected NEAT packages stay in deps/.
  if [[ "${DOCS_ONLY}" != "ON" && "${ELXR_SDK}" == "ON" &&
        "${INSTALL_DEPS_ONLY}" != "ON" ]]; then
    local sdk_exports
    rm -rf -- "${NEAT_SCHEDULER_DEPS_DIR}/sdk-verification"
    sdk_exports="$(NEAT_UPDATE_SYSROOT="${UPDATE_SYSROOT}" SDK_PKG_LIST="${SDK_PKG_LIST:+${SDK_PKG_LIST},}nlohmann-json3-dev,libyaml-cpp-dev" \
      bash scripts/ci/prepare_scheduler_sdk.sh "${NEAT_SCHEDULER_DEPS_DIR}/sdk-verification")"
    eval "${sdk_exports}"
  fi
}

parse_args() {
  # Parse CLI flags and map them directly to build-mode toggles.
  while [[ $# -gt 0 ]]; do
    case "$1" in
      --dev-only)
        BUILD_TESTS=OFF
        shift
        ;;
      --all)
        BUILD_TESTS=ON
        BUILD_TUTORIALS=ON
        BUILD_DOCS=ON
        BUILD_PYTHON=ON
        INSTALL_NEAT_LLIMA=ON
        BUILD_ALL=ON
        shift
        ;;
      --doc)
        BUILD_TESTS=OFF
        BUILD_DOCS=ON
        DOCS_ONLY=ON
        shift
        ;;
      --install)
        INSTALL_AFTER_BUILD=ON
        BUILD_ALL=ON
        BUILD_TESTS=ON
        BUILD_TUTORIALS=ON
        BUILD_DOCS=ON
        BUILD_PYTHON=ON
        INSTALL_NEAT_LLIMA=ON
        shift
        ;;
      --python)
        BUILD_PYTHON=ON
        shift
        ;;
      --fuzz)
        BUILD_TESTS=ON
        BUILD_TUTORIALS=ON
        BUILD_DOCS=OFF
        BUILD_PYTHON=ON
        BUILD_ALL=ON
        BUILD_FUZZ=ON
        INSTALL_NEAT_LLIMA=ON
        shift
        ;;
      --asan-ubsan)
        if [[ "${BUILD_SANITIZER_MODE}" == "tsan" ]]; then
          echo "ERROR: --asan-ubsan and --tsan are mutually exclusive." >&2
          exit 1
        fi
        BUILD_SANITIZER_MODE="asan-ubsan"
        SIMA_ENABLE_ASAN=ON
        SIMA_ENABLE_UBSAN=ON
        SIMA_ENABLE_TSAN=OFF
        BUILD_TUTORIALS=OFF
        shift
        ;;
      --tsan)
        if [[ "${BUILD_SANITIZER_MODE}" == "asan-ubsan" ]]; then
          echo "ERROR: --asan-ubsan and --tsan are mutually exclusive." >&2
          exit 1
        fi
        BUILD_SANITIZER_MODE="tsan"
        SIMA_ENABLE_ASAN=OFF
        SIMA_ENABLE_UBSAN=OFF
        SIMA_ENABLE_TSAN=ON
        BUILD_TUTORIALS=OFF
        shift
        ;;
      --scheduler)
        NEAT_SCHEDULER_ARTIFACT_DIR="$(absolute_input_dir --scheduler "${2:-}")"
        shift 2
        ;;
      --llima)
        NEAT_LLIMA_ARTIFACT_DIR="$(absolute_input_dir --llima "${2:-}")"
        shift 2
        ;;
      --dataflow)
        NEAT_DATAFLOW_ARTIFACT_DIR="$(absolute_input_dir --dataflow "${2:-}")"
        shift 2
        ;;
      --update-sysroot)
        UPDATE_SYSROOT=ON
        shift
        ;;
      --install-neat-internals|--install-deps)
        INSTALL_NEAT_LLIMA=ON
        shift
        ;;
      --no-llima)
        SKIP_NEAT_LLIMA=ON
        shift
        ;;
      --example)
        echo "ERROR: Core no longer builds examples. Use the separate apps repository for curated examples." >&2
        exit 1
        ;;
      --clean)
        DO_CLEAN=ON
        shift
        ;;
      --no-node)
        INSTALL_NODE=OFF
        shift
        ;;
      --no-doc)
        SKIP_DOCS=ON
        BUILD_DOCS=OFF
        shift
        ;;
      --no-dist)
        if [[ "${INSTALL_AFTER_BUILD}" == "ON" ]]; then
          echo "WARNING: --no-dist ignored because --install requires distribution packages." >&2
          SKIP_DIST=OFF
        else
          SKIP_DIST=ON
        fi
        shift
        ;;
      --install-deps-only)
        INSTALL_DEPS_ONLY=ON
        shift
        ;;
      -h|--help)
        usage
        exit 0
        ;;
      *)
        echo "Unknown option: $1"
        usage
        exit 1
        ;;
    esac
  done
}

validate_build_mode_combinations() {
  if [[ "${SKIP_NEAT_LLIMA}" == "ON" ]]; then
    INSTALL_NEAT_LLIMA=OFF
  fi

  if [[ "${INSTALL_AFTER_BUILD}" == "ON" ]]; then
    SKIP_DIST=OFF
  fi

  if [[ "${BUILD_FUZZ}" == "ON" && -n "${BUILD_SANITIZER_MODE}" ]]; then
    echo "ERROR: --fuzz cannot be combined with sanitizer modes (--asan-ubsan/--tsan)." >&2
    exit 1
  fi
}

apply_sanitizer_build_profile() {
  if [[ -z "${BUILD_SANITIZER_MODE}" ]]; then
    return 0
  fi

  # Sanitizer lanes are test-focused; skip tutorials to keep payloads small.
  BUILD_TUTORIALS=OFF
  # Keep sanitizer extras payloads small by shipping only gate test binaries.
  SIMANEAT_SANITIZER_GATE_ONLY_EXTRAS=ON
}

detect_elxr_sdk() {
  # Detect eLxr SDK environments from /etc/sdk-release style metadata.
  ELXR_SDK=OFF
  ELXR_SDK_VERSION=""
  ELXR_VERSION=""
  if [[ ! -f "${ELXR_SDK_RELEASE_FILE}" ]]; then
    return 0
  fi

  ELXR_SDK_VERSION="$(sed -n 's/^SDK Version[[:space:]]*=[[:space:]]*//p' "${ELXR_SDK_RELEASE_FILE}" | head -n1)"
  ELXR_VERSION="$(sed -n 's/^eLXr Version[[:space:]]*=[[:space:]]*//p' "${ELXR_SDK_RELEASE_FILE}" | head -n1)"
  if [[ -n "${ELXR_SDK_VERSION}" && -n "${ELXR_VERSION}" ]]; then
    ELXR_SDK=ON
  fi
}

detect_elxr_wheel_platform() {
  # Prefer explicit override; otherwise derive from target-arch hints set by SDK env.
  if [[ -n "${ELXR_WHEEL_HOST_PLATFORM}" ]]; then
    return 0
  fi

  case "${OECORE_TARGET_ARCH:-}" in
    aarch64|arm64)
      ELXR_WHEEL_HOST_PLATFORM="linux-aarch64"
      ;;
    x86_64|amd64)
      ELXR_WHEEL_HOST_PLATFORM="linux-x86_64"
      ;;
    armv7*|armhf)
      ELXR_WHEEL_HOST_PLATFORM="linux-armv7l"
      ;;
    *)
      ELXR_WHEEL_HOST_PLATFORM="linux-aarch64"
      ;;
  esac
}

elxr_ext_platform_triplet() {
  case "${ELXR_WHEEL_HOST_PLATFORM}" in
    linux-aarch64)
      printf '%s\n' "aarch64-linux-gnu"
      ;;
    linux-x86_64)
      printf '%s\n' "x86_64-linux-gnu"
      ;;
    linux-armv7l)
      printf '%s\n' "arm-linux-gnueabihf"
      ;;
    *)
      printf '%s\n' "aarch64-linux-gnu"
      ;;
  esac
}

activate_elxr_build_env_if_needed() {
  # eLxr SDK builds must source SiMa's init script so CMake/builds run in SDK sysroot context.
  if [[ "${ELXR_SDK}" != "ON" ]]; then
    return 0
  fi
  if [[ ! -f "${ELXR_INIT_SCRIPT}" ]]; then
    echo "ERROR: eLxr SDK detected, but init script is missing: ${ELXR_INIT_SCRIPT}" >&2
    exit 1
  fi

  echo "Detected eLxr SDK:"
  echo "  SDK Version  : ${ELXR_SDK_VERSION}"
  echo "  eLXr Version : ${ELXR_VERSION}"
  echo "Activating eLxr build environment: source ${ELXR_INIT_SCRIPT} ${ELXR_MACHINE}"
  # shellcheck disable=SC1090
  source "${ELXR_INIT_SCRIPT}" "${ELXR_MACHINE}"
  # The init script puts the sysroot headers first with -I, ahead of the
  # Scheduler set's include directories in deps/. As -isystem, simaai/ comes
  # after those but still before the sysroot's usr/include, which GCC searches
  # last on its own; LLiMa needs the nlohmann-json copy in simaai/.
  local variable
  for variable in CFLAGS CXXFLAGS CPPFLAGS; do
    printf -v "${variable}" '%s' "${!variable//" -I${SYSROOT}/usr/include/simaai"/" -isystem ${SYSROOT}/usr/include/simaai"}"
    printf -v "${variable}" '%s' "${!variable//" -I${SYSROOT}/usr/include"/}"
    export "${variable}"
  done
  detect_elxr_wheel_platform
}

detect_elxr_host_python() {
  if [[ "${ELXR_SDK}" != "ON" ]]; then
    return 0
  fi

  local candidate="${SIMANEAT_HOST_PYTHON:-${Python3_EXECUTABLE:-${PYTHON3_EXECUTABLE:-}}}"
  if [[ -z "${candidate}" ]]; then
    candidate="$(command -v python3 || command -v python || true)"
  fi

  if [[ -z "${candidate}" || ! -x "${candidate}" ]]; then
    echo "ERROR: eLxr SDK cross-build requires an executable host python3." >&2
    echo "Set SIMANEAT_HOST_PYTHON to the host Python interpreter path." >&2
    exit 1
  fi

  if ! "${candidate}" -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")' >/dev/null 2>&1; then
    echo "ERROR: selected Python cannot run in this SDK container: ${candidate}" >&2
    echo "Set SIMANEAT_HOST_PYTHON to a host-runnable Python interpreter." >&2
    exit 1
  fi

  ELXR_HOST_PYTHON_EXECUTABLE="${candidate}"
}

detect_elxr_target_python() {
  if [[ "${ELXR_SDK}" != "ON" ]]; then
    return 0
  fi

  local include_dir
  for include_dir in "${SYSROOT:-}/usr/include"/python3.*; do
    if [[ -f "${include_dir}/Python.h" ]]; then
      ELXR_TARGET_PYTHON_INCLUDE_DIR="${include_dir}"
      ELXR_TARGET_PYTHON_VERSION="${include_dir##*/python}"
      return 0
    fi
  done

  echo "ERROR: eLxr SDK cross-build requires target Python headers in the SDK sysroot." >&2
  echo "Expected ${SYSROOT:-<unset>}/usr/include/python3.x/Python.h." >&2
  exit 1
}

select_system_deps() {
  # Start from the baseline dependency lists for each OS.
  if [[ "${DOCS_ONLY}" == "ON" ]]; then
    SELECTED_SYSTEM_DEPS_LINUX=(
      build-essential
      cmake
      pkg-config
      git
      curl
      doxygen
      graphviz
      nlohmann-json3-dev
    )
    SELECTED_SYSTEM_DEPS_MAC=(
      cmake
      pkg-config
      git
      doxygen
      graphviz
      nlohmann-json
    )
  else
    SELECTED_SYSTEM_DEPS_LINUX=("${SYSTEM_DEPS_LINUX[@]}")
    SELECTED_SYSTEM_DEPS_MAC=("${SYSTEM_DEPS_MAC[@]}")
  fi

  # libjpeg sampling for the short decoder accuracy fixtures.
  if [[ "${BUILD_TESTS}" == "ON" ]]; then
    SELECTED_SYSTEM_DEPS_LINUX+=(python3-pil)
  fi

  # Python runtime is required for docs helper scripts and wheel builds.
  if [[ "${BUILD_DOCS}" == "ON" || "${BUILD_PYTHON}" == "ON" ]]; then
    SELECTED_SYSTEM_DEPS_LINUX+=(python3 python3-venv)
    SELECTED_SYSTEM_DEPS_MAC+=(python)
  fi
}

run_privileged() {
  # Run command as root when possible:
  # 1) direct if already root
  # 2) non-interactive sudo if available
  # 3) password-based sudo via env in non-interactive sessions
  # 4) interactive sudo only in TTY sessions
  if [[ "$(id -u)" -eq 0 ]]; then
    "$@"
    return $?
  fi

  if command -v sudo >/dev/null 2>&1; then
    local -a sudo_env=()
    if [[ -v SDK_APT_CHANNEL ]]; then
      sudo_env+=("--preserve-env=SDK_APT_CHANNEL")
    fi
    if sudo -n true 2>/dev/null; then
      sudo -n "${sudo_env[@]}" "$@"
      return $?
    fi

    local sudo_pw="${SUDO_PASSWORD:-${DEVKIT_PASSWORD:-}}"
    if [[ -n "${sudo_pw}" ]]; then
      if printf '%s\n' "${sudo_pw}" | sudo -S -v >/dev/null 2>&1; then
        printf '%s\n' "${sudo_pw}" | sudo -S "${sudo_env[@]}" "$@"
        return $?
      fi
    fi

    # Fallback for local/dev environments where sudo requires a password.
    if [[ -t 0 && -t 1 ]]; then
      sudo "${sudo_env[@]}" "$@"
      return $?
    fi
  fi

  return 1
}

ensure_core_yaml_sdk_deps() {
  if [[ "${ELXR_SDK}" != "ON" || "${DOCS_ONLY}" == "ON" ]]; then
    return
  fi
  if [[ -f "${SYSROOT}/usr/include/yaml-cpp/yaml.h" &&
        -f "${SYSROOT}/usr/lib/aarch64-linux-gnu/pkgconfig/yaml-cpp.pc" &&
        -e "${SYSROOT}/usr/lib/aarch64-linux-gnu/libyaml-cpp.so" ]]; then
    return
  fi
  local yaml_stage
  yaml_stage="$(mktemp -d /tmp/sima-neat-yaml-deps-XXXXXX)"
  (cd "${yaml_stage}" && apt-get download libyaml-cpp-dev:arm64 libyaml-cpp0.8:arm64)
  local yaml_deb
  for yaml_deb in "${yaml_stage}"/*.deb; do
    if ! dpkg-deb -x "${yaml_deb}" "${SYSROOT}" 2>/dev/null; then
      run_privileged dpkg-deb -x "${yaml_deb}" "${SYSROOT}"
    fi
  done
  rm -rf "${yaml_stage}"
}

ensure_llima_sdk_sysroot_deps() {
  if [[ "${ELXR_SDK}" != "ON" ]]; then
    return
  fi

  local install_root="${SYSROOT:-}"
  if [[ -z "${install_root}" ]]; then
    echo "ERROR: eLxr SDK mode requires SYSROOT to be set before installing LLiMa dependencies." >&2
    exit 1
  fi

  if ! command -v apt-get >/dev/null 2>&1 || ! command -v dpkg-deb >/dev/null 2>&1; then
    echo "ERROR: apt-get and dpkg-deb are required to install LLiMa dependencies into the SDK sysroot." >&2
    exit 1
  fi

  local -a missing_packages=()
  if [[ ! -f "${install_root}/usr/include/eigen3/unsupported/Eigen/CXX11/Tensor" ||
        ! -f "${install_root}/usr/share/eigen3/cmake/Eigen3Config.cmake" ]]; then
    missing_packages+=("libeigen3-dev")
  fi
  if [[ ! -f "${install_root}/usr/include/fmt/core.h" ||
        ! -e "${install_root}/usr/lib/aarch64-linux-gnu/libfmt.so" ]]; then
    missing_packages+=("libfmt-dev:arm64" "libfmt10:arm64")
  fi
  if [[ ! -f "${install_root}/usr/include/spdlog/spdlog.h" ||
        ! -e "${install_root}/usr/lib/aarch64-linux-gnu/libspdlog.so" ]]; then
    missing_packages+=("libspdlog-dev:arm64" "libspdlog1.15:arm64")
  fi
  if [[ ! -f "${install_root}/usr/include/nlohmann/json.hpp" ]]; then
    missing_packages+=("nlohmann-json3-dev")
  fi
  if [[ ! -f "${install_root}/usr/lib/aarch64-linux-gnu/pkgconfig/libbrotlicommon.pc" ||
        ! -f "${install_root}/usr/lib/aarch64-linux-gnu/pkgconfig/libbrotlidec.pc" ||
        ! -f "${install_root}/usr/lib/aarch64-linux-gnu/pkgconfig/libbrotlienc.pc" ]]; then
    missing_packages+=("libbrotli-dev:arm64")
  fi
  if [[ ! -f "${install_root}/usr/include/httplib.h" ||
        ! -e "${install_root}/usr/lib/aarch64-linux-gnu/libcpp-httplib.so" ]]; then
    missing_packages+=("libcpp-httplib-dev:arm64" "libcpp-httplib0.18:arm64")
  fi
  if [[ ! -f "${install_root}/usr/include/fftw3.h" ||
        ! -e "${install_root}/usr/lib/aarch64-linux-gnu/libfftw3.so" ]]; then
    missing_packages+=("libfftw3-dev:arm64" "libfftw3-double3:arm64")
  fi
  if [[ ! -f "${install_root}/usr/include/aarch64-linux-gnu/libavcodec/avcodec.h" ||
        ! -e "${install_root}/usr/lib/aarch64-linux-gnu/libavcodec.so" ]]; then
    missing_packages+=("libavcodec-dev:arm64" "libavcodec61:arm64")
  fi
  if [[ ! -f "${install_root}/usr/include/aarch64-linux-gnu/libavformat/avformat.h" ||
        ! -e "${install_root}/usr/lib/aarch64-linux-gnu/libavformat.so" ]]; then
    missing_packages+=("libavformat-dev:arm64" "libavformat61:arm64")
  fi
  if [[ ! -f "${install_root}/usr/include/aarch64-linux-gnu/libavutil/avutil.h" ||
        ! -e "${install_root}/usr/lib/aarch64-linux-gnu/libavutil.so" ]]; then
    missing_packages+=("libavutil-dev:arm64" "libavutil59:arm64")
  fi
  if [[ ! -f "${install_root}/usr/include/aarch64-linux-gnu/libswresample/swresample.h" ||
        ! -e "${install_root}/usr/lib/aarch64-linux-gnu/libswresample.so" ]]; then
    missing_packages+=("libswresample-dev:arm64" "libswresample5:arm64")
  fi

  if (( ${#missing_packages[@]} == 0 )); then
    return
  fi

  local tmp_dir
  tmp_dir="$(mktemp -d /tmp/sima-neat-llima-deps-XXXXXX)"

  echo "Installing LLiMa SDK sysroot dependencies:"
  printf '  %s\n' "${missing_packages[@]}"
  (
    cd "${tmp_dir}"
    apt-get download "${missing_packages[@]}"
  )

  mapfile -t downloaded_debs < <(find "${tmp_dir}" -maxdepth 1 -type f -name '*.deb' | sort)
  if (( ${#downloaded_debs[@]} == 0 )); then
    echo "ERROR: Failed to download LLiMa SDK sysroot dependencies." >&2
    rm -rf "${tmp_dir}"
    exit 1
  fi

  local dep_deb
  for dep_deb in "${downloaded_debs[@]}"; do
    echo "  $(basename "${dep_deb}")"
    if ! dpkg-deb -x "${dep_deb}" "${install_root}" 2>/dev/null; then
      if ! run_privileged dpkg-deb -x "${dep_deb}" "${install_root}"; then
        echo "ERROR: Failed to install $(basename "${dep_deb}") into SYSROOT=${install_root}" >&2
        rm -rf "${tmp_dir}"
        exit 1
      fi
    fi
  done

  if [[ ! -f "${install_root}/usr/include/eigen3/unsupported/Eigen/CXX11/Tensor" ||
        ! -f "${install_root}/usr/include/fmt/core.h" ||
        ! -e "${install_root}/usr/lib/aarch64-linux-gnu/libfmt.so" ||
        ! -f "${install_root}/usr/include/spdlog/spdlog.h" ||
        ! -e "${install_root}/usr/lib/aarch64-linux-gnu/libspdlog.so" ||
        ! -f "${install_root}/usr/include/httplib.h" ||
        ! -e "${install_root}/usr/lib/aarch64-linux-gnu/libcpp-httplib.so" ||
        ! -f "${install_root}/usr/include/fftw3.h" ||
        ! -e "${install_root}/usr/lib/aarch64-linux-gnu/libfftw3.so" ||
        ! -f "${install_root}/usr/include/aarch64-linux-gnu/libavcodec/avcodec.h" ||
        ! -e "${install_root}/usr/lib/aarch64-linux-gnu/libavcodec.so" ||
        ! -f "${install_root}/usr/include/aarch64-linux-gnu/libavformat/avformat.h" ||
        ! -e "${install_root}/usr/lib/aarch64-linux-gnu/libavformat.so" ||
        ! -f "${install_root}/usr/include/aarch64-linux-gnu/libavutil/avutil.h" ||
        ! -e "${install_root}/usr/lib/aarch64-linux-gnu/libavutil.so" ||
        ! -f "${install_root}/usr/include/aarch64-linux-gnu/libswresample/swresample.h" ||
        ! -e "${install_root}/usr/lib/aarch64-linux-gnu/libswresample.so" ||
        ! -f "${install_root}/usr/include/nlohmann/json.hpp" ]]; then
      echo "ERROR: LLiMa SDK sysroot dependencies are still incomplete after install." >&2
      rm -rf "${tmp_dir}"
      exit 1
  fi

  rm -rf "${tmp_dir}"
}

is_dep_satisfied_linux() {
  local pkg="$1"
  # Some tools are version-suffixed on devkits, so check common aliases first.
  case "${pkg}" in
    clang)
      command -v clang >/dev/null 2>&1 || command -v clang-18 >/dev/null 2>&1 || command -v clang-17 >/dev/null 2>&1
      return $?
      ;;
    clang-format)
      command -v clang-format >/dev/null 2>&1 || command -v clang-format-18 >/dev/null 2>&1 || command -v clang-format-17 >/dev/null 2>&1
      return $?
      ;;
    ripgrep)
      command -v rg >/dev/null 2>&1
      return $?
      ;;
    cmake|pkg-config|git|curl|wget|doxygen|ffmpeg|python3)
      command -v "${pkg}" >/dev/null 2>&1
      return $?
      ;;
  esac

  # Default path for package-style dependencies.
  dpkg -s "${pkg}" >/dev/null 2>&1
}

install_system_deps_mac() {
  # Homebrew is required for dependency bootstrap on macOS.
  if ! command -v brew >/dev/null 2>&1; then
    echo "Error: Homebrew not found. Please install Homebrew, then re-run this script."
    exit 1
  fi

  local missing_deps=()
  local pkg
  # Build a minimal install set by checking only missing formulas.
  for pkg in "${SELECTED_SYSTEM_DEPS_MAC[@]}"; do
    if ! brew list --formula "${pkg}" >/dev/null 2>&1; then
      missing_deps+=("${pkg}")
    fi
  done

  if (( ${#missing_deps[@]} > 0 )); then
    echo "Missing system dependencies: ${missing_deps[*]}"
    echo "Installing system dependencies via Homebrew..."
    brew install "${missing_deps[@]}"
  fi
}

install_system_deps_linux() {
  # apt-get is the supported package manager path on Linux.
  if ! command -v apt-get >/dev/null 2>&1; then
    echo "Error: apt-get not found. This script currently supports Debian/Ubuntu or macOS."
    echo "Please install build dependencies manually on your OS."
    exit 1
  fi

  local missing_deps=()
  local pkg
  # Only install packages that are genuinely missing.
  for pkg in "${SELECTED_SYSTEM_DEPS_LINUX[@]}"; do
    if ! is_dep_satisfied_linux "${pkg}"; then
      missing_deps+=("${pkg}")
    fi
  done

  if (( ${#missing_deps[@]} > 0 )); then
    echo "Missing system dependencies: ${missing_deps[*]}"
    echo "Updating package index..."
    if ! run_privileged apt-get update; then
      echo "Cannot run apt-get update without root or passwordless sudo."
      echo "Please preinstall: ${missing_deps[*]}"
      exit 1
    fi

    echo "Installing system dependencies..."
    if ! run_privileged apt-get install -y "${missing_deps[@]}"; then
      echo "Cannot install dependencies without root or passwordless sudo."
      echo "Please preinstall: ${missing_deps[*]}"
      exit 1
    fi
  fi
}

install_system_deps() {
  # Dispatch dependency installation by host OS.
  if [[ "${OS_NAME}" == "Darwin" ]]; then
    install_system_deps_mac
  else
    install_system_deps_linux
  fi
}

manifest_dependency_spec() {
  local key="$1"
  local file="$2"
  python3 - "${key}" "${file}" <<'PY'
import json
import sys
from pathlib import Path

key = sys.argv[1]
manifest_path = Path(sys.argv[2])
data = json.loads(manifest_path.read_text(encoding="utf-8"))
if key not in data:
    raise SystemExit(f"ERROR: {manifest_path} must define '{key}'.")

value = data[key]
if isinstance(value, str):
    print("__SNAP__" if not value.strip() else value.strip())
    raise SystemExit(0)

if isinstance(value, dict):
    policy = str(value.get("policy", "")).strip().lower()
    if policy == "snap":
        print("__SNAP__")
        raise SystemExit(0)
    if policy:
        raise SystemExit(f"ERROR: unsupported {key}.policy in {manifest_path}: {policy!r}")

    spec = str(value.get("spec", "")).strip()
    branch = str(value.get("branch", value.get("ref", ""))).strip()
    if branch:
        print(f"{branch}:{spec or 'latest'}")
        raise SystemExit(0)

raise SystemExit(
    f"ERROR: {manifest_path} field '{key}' must be a string, "
    "or an object with {'policy':'snap'} or {'branch':'...', 'spec':'...'}."
)
PY
}

current_core_branch() {
  if [[ -n "${GITHUB_HEAD_REF:-}" ]]; then
    printf '%s\n' "${GITHUB_HEAD_REF}"
    return 0
  fi
  if [[ -n "${GITHUB_REF_NAME:-}" ]]; then
    printf '%s\n' "${GITHUB_REF_NAME}"
    return 0
  fi
  if command -v git >/dev/null 2>&1 &&
     git -C "${REPO_ROOT}" rev-parse --is-inside-work-tree >/dev/null 2>&1; then
    git -C "${REPO_ROOT}" rev-parse --abbrev-ref HEAD 2>/dev/null
    return 0
  fi
  printf '\n'
}

current_core_tag() {
  if [[ "${GITHUB_REF_TYPE:-}" == "tag" && -n "${GITHUB_REF_NAME:-}" ]]; then
    printf '%s\n' "${GITHUB_REF_NAME}"
    return 0
  fi
  if command -v git >/dev/null 2>&1 &&
     git -C "${REPO_ROOT}" rev-parse --is-inside-work-tree >/dev/null 2>&1; then
    git -C "${REPO_ROOT}" describe --tags --exact-match HEAD 2>/dev/null || true
    return 0
  fi
  printf '\n'
}


resolve_neat_llima_ref() {
  NEAT_LLIMA_SNAP_TAG_POLICY=OFF
  if [[ ! -f "${NEAT_DEPS_MANIFEST}" ]]; then
    echo "ERROR: Missing manifest: ${NEAT_DEPS_MANIFEST}" >&2
    return 1
  fi

  local manifest_spec
  if ! manifest_spec="$(manifest_dependency_spec "llima" "${NEAT_DEPS_MANIFEST}")"; then
    return 1
  fi

  local branch spec tag
  if [[ "${manifest_spec}" == "__SNAP__" ]]; then
    NEAT_LLIMA_SNAP_POLICY=ON
    tag="$(current_core_tag)"
    if [[ -n "${tag}" ]]; then
      NEAT_LLIMA_SNAP_TAG_POLICY=ON
      branch="${tag}"
    else
      branch="$(current_core_branch)"
      if [[ -z "${branch}" || "${branch}" == "HEAD" ]]; then
        echo "Could not determine current branch for LLiMa snap; using develop." >&2
        branch="develop"
      fi
    fi
  elif [[ "${manifest_spec}" == *":"* ]]; then
    branch="${manifest_spec%%:*}"
    spec="${manifest_spec#*:}"
  else
    branch="${manifest_spec}"
  fi
  spec="${spec:-latest}"

  NEAT_LLIMA_REQUESTED_REF="${branch}:${spec}"
}





bootstrap_sima_cli_for_ci_if_needed() {
  case "${SIMANEAT_BOOTSTRAP_SIMA_CLI}" in
    OFF|off|0|false|FALSE|False)
      return 1
      ;;
  esac

  if [[ "${SIMANEAT_BOOTSTRAP_SIMA_CLI}" != "ON" &&
        "${SIMANEAT_BOOTSTRAP_SIMA_CLI}" != "on" &&
        "${SIMANEAT_BOOTSTRAP_SIMA_CLI}" != "1" &&
        -z "${GITHUB_ACTIONS:-}" &&
        -z "${CI:-}" ]]; then
    return 1
  fi

  echo "Installing sima-cli with Neat artifact support for CI..."
  "${SCRIPT_DIR}/scripts/ci/install_sima_cli_main.sh"

  export PATH="${HOME}/.sima-cli/.venv/bin:${PATH}"
  if [[ -x "${HOME}/.sima-cli/.venv/bin/sima-cli" ]]; then
    SIMA_CLI_BIN="${HOME}/.sima-cli/.venv/bin/sima-cli"
  else
    SIMA_CLI_BIN="$(command -v sima-cli || true)"
  fi
}

require_sima_cli_neat_install() {
  if ! command -v "${SIMA_CLI_BIN}" >/dev/null 2>&1 ||
     ! "${SIMA_CLI_BIN}" neat install --help >/dev/null 2>&1; then
    bootstrap_sima_cli_for_ci_if_needed || true
  fi

  if ! command -v "${SIMA_CLI_BIN}" >/dev/null 2>&1; then
    echo "ERROR: sima-cli is required for Neat artifact access." >&2
    echo "Set SIMA_CLI_BIN to a sima-cli executable with Neat artifact install support if needed." >&2
    exit 1
  fi

  if ! "${SIMA_CLI_BIN}" neat install --help >/dev/null 2>&1; then
    echo "ERROR: sima-cli with Neat artifact install support is required." >&2
    echo "Set SIMA_CLI_BIN to a sima-cli executable with 'neat install' support if needed." >&2
    exit 1
  fi
}


fetch_neat_llima_vulcan_artifacts() {
  local llima_ref="$1"
  local output_dir="$2"

  require_sima_cli_neat_install

  local -a base_args=(neat install --env "${NEAT_VULCAN_ENV}")
  if [[ -n "${NEAT_VULCAN_BASE_URL}" ]]; then
    base_args+=(--base-url "${NEAT_VULCAN_BASE_URL}")
  fi

  local resolve_output resolved_ref
  if ! resolve_output="$("${SIMA_CLI_BIN}" "${base_args[@]}" "${NEAT_LLIMA_VULCAN_REPOSITORY}@${llima_ref}" --json)"; then
    if [[ "${NEAT_LLIMA_SNAP_TAG_POLICY}" == "ON" ]]; then
      echo "ERROR: Failed to resolve exact tag-snap LLiMa Vulcan artifact: ${NEAT_LLIMA_VULCAN_REPOSITORY}@${llima_ref}" >&2
      exit 1
    fi
    if [[ "${NEAT_LLIMA_SNAP_POLICY}" != "ON" || "${llima_ref}" == "develop:latest" ]]; then
      echo "ERROR: Failed to resolve LLiMa Vulcan artifact: ${NEAT_LLIMA_VULCAN_REPOSITORY}@${llima_ref}" >&2
      exit 1
    fi

    echo "No LLiMa Vulcan artifact found for '${llima_ref}'; retrying develop:latest." >&2
    llima_ref="develop:latest"
    if ! resolve_output="$("${SIMA_CLI_BIN}" "${base_args[@]}" "${NEAT_LLIMA_VULCAN_REPOSITORY}@${llima_ref}" --json)"; then
      echo "ERROR: Failed to resolve fallback LLiMa Vulcan artifact: ${NEAT_LLIMA_VULCAN_REPOSITORY}@${llima_ref}" >&2
      exit 1
    fi
  fi

  resolved_ref="$(python3 - <<'PY' "${resolve_output}"
import json
import sys

text = sys.argv[1]
start = text.find("{")
if start < 0:
    raise SystemExit("missing JSON object in sima-cli neat install --json output")
payload = json.loads(text[start:])
ref = str(payload.get("ref", "")).strip()
spec = str(payload.get("resolved_spec", "")).strip()
if not ref or not spec:
    raise SystemExit("sima-cli neat install --json did not return ref and resolved_spec")
print(f"{ref}:{spec}")
PY
  )"
  NEAT_LLIMA_RESOLVED_REF="${resolved_ref}"

  local -a install_args=(
    "${base_args[@]}"
    -d "${output_dir}"
    "${NEAT_LLIMA_VULCAN_REPOSITORY}@${resolved_ref}"
  )

  echo "Fetching LLiMa packages from Vulcan: ${NEAT_LLIMA_VULCAN_REPOSITORY}@${resolved_ref}"
  rm -rf "${output_dir}"
  mkdir -p "${output_dir}"
  if ! "${SIMA_CLI_BIN}" "${install_args[@]}"; then
    echo "ERROR: Failed to fetch LLiMa Vulcan artifact: ${NEAT_LLIMA_VULCAN_REPOSITORY}@${resolved_ref}" >&2
    exit 1
  fi
}




ensure_neat_llima() {
  # Sync LLiMa packages from Vulcan artifacts. Only core/dev are installed into
  # the SDK sysroot; cli is cached for the final DevKit install artifact.
  local llima_ref
  if ! resolve_neat_llima_ref; then
    exit 1
  fi
  llima_ref="${NEAT_LLIMA_REQUESTED_REF}"
  NEAT_LLIMA_RESOLVED_REF="${llima_ref}"

  local marker_file="${NEAT_DEPS_DIR}/.llima"
  local deb_cache_dir="${NEAT_LLIMA_DEB_DIR}"

  local tmp_dir
  tmp_dir="$(mktemp -d /tmp/sima-neat-llima-XXXXXX)"

  local artifact_dir="${tmp_dir}/package"
  local using_deb_cache=0
  if [[ -n "${NEAT_LLIMA_ARTIFACT_DIR}" ]]; then
    artifact_dir="${NEAT_LLIMA_ARTIFACT_DIR}"
    echo "Using local LLiMa packages: ${artifact_dir}"
  elif [[ -f "${marker_file}" ]] &&
     [[ "$(tr -d '[:space:]' < "${marker_file}")" == "${llima_ref}" ]] &&
     compgen -G "${deb_cache_dir}/sima-lmm-*-Linux-core.deb" >/dev/null 2>&1 &&
     compgen -G "${deb_cache_dir}/sima-lmm-*-Linux-dev.deb" >/dev/null 2>&1 &&
     compgen -G "${deb_cache_dir}/sima-lmm-*-Linux-cli.deb" >/dev/null 2>&1; then
    echo "Using cached LLiMa debs (${llima_ref})."
    artifact_dir="${deb_cache_dir}"
    using_deb_cache=1
  else
    fetch_neat_llima_vulcan_artifacts "${llima_ref}" "${artifact_dir}"
    llima_ref="${NEAT_LLIMA_RESOLVED_REF:-${llima_ref}}"
  fi

  # Match check_llima's root-only publication inventory, not build-tree DEBs.
  local core_deb dev_deb cli_deb
  core_deb="$(find "${artifact_dir}" -maxdepth 1 -type f -name 'sima-lmm-*-Linux-core.deb' | sort | head -n 1)"
  dev_deb="$(find "${artifact_dir}" -maxdepth 1 -type f -name 'sima-lmm-*-Linux-dev.deb' | sort | head -n 1)"
  cli_deb="$(find "${artifact_dir}" -maxdepth 1 -type f -name 'sima-lmm-*-Linux-cli.deb' | sort | head -n 1)"
  if [[ -z "${core_deb}" || -z "${dev_deb}" || -z "${cli_deb}" ]]; then
    echo "ERROR: Expected sima-lmm core/dev/cli debs were not found in Vulcan LLiMa artifact." >&2
    find "${artifact_dir}" -maxdepth 1 -type f -name '*.deb' -printf '  %f\n' | sort >&2
    rm -rf "${tmp_dir}"
    exit 1
  fi

  # Compare the exact selected LLiMa publication with Scheduler before installation.
  local scheduler_policy
  scheduler_policy="$(python3 tools/build_dependencies.py sdk-policy --core "${REPO_ROOT}")"
  local -a compatibility_args=(--policy-json "${scheduler_policy}" --llima-dir "${artifact_dir}")
  if [[ -z "${NEAT_LLIMA_ARTIFACT_DIR}" && "${using_deb_cache}" != "1" ]]; then
    compatibility_args+=(--llima-selector "${NEAT_LLIMA_RESOLVED_REF}"
      --environment "${NEAT_VULCAN_ENV}" --cli "${SIMA_CLI_BIN}")
  fi
  # Documentation-only runs prepare no Scheduler set to compare against.
  if [[ "${DOCS_ONLY}" != "ON" ]]; then
    compatibility_args+=(--cohort-receipt "${NEAT_BACKEND_DIR}/resolved_manifest.json")
  fi
  python3 tools/ci/scheduler_sdk_policy.py "${compatibility_args[@]}"

  if [[ "${using_deb_cache}" != "1" ]]; then
    mkdir -p "${deb_cache_dir}"
    rm -f "${deb_cache_dir}"/sima-lmm-*.deb
    cp -f "${core_deb}" "${deb_cache_dir}/$(basename "${core_deb}")"
    cp -f "${dev_deb}" "${deb_cache_dir}/$(basename "${dev_deb}")"
    cp -f "${cli_deb}" "${deb_cache_dir}/$(basename "${cli_deb}")"
    cp -f "${artifact_dir}/llima-package-manifest.json" "${artifact_dir}/llima-policy-metadata.json" "${deb_cache_dir}/"
    rm -f "${deb_cache_dir}/resolved-dependencies.lock.json"
    if [[ -f "${artifact_dir}/resolved-dependencies.lock.json" ]]; then
      cp -f "${artifact_dir}/resolved-dependencies.lock.json" "${deb_cache_dir}/"
    fi
  fi

  local -a llima_debs=("${core_deb}" "${dev_deb}")
  local install_root="${SYSROOT:-}"

  if [[ "${ELXR_SDK}" == "ON" ]]; then
    if [[ -z "${install_root}" ]]; then
      echo "ERROR: eLxr SDK mode requires SYSROOT to be set before installing LLiMa packages." >&2
      rm -rf "${tmp_dir}"
      exit 1
    fi
    if ! mkdir -p "${install_root}" 2>/dev/null; then
      if ! run_privileged mkdir -p "${install_root}"; then
        echo "ERROR: Unable to create SYSROOT directory: ${install_root}" >&2
        rm -rf "${tmp_dir}"
        exit 1
      fi
    fi
    ensure_llima_sdk_sysroot_deps
    # Skip the unpack when the sysroot already holds these exact packages.
    local llima_record="${install_root}/${NEAT_SYSROOT_LLIMA_RECORD}"
    sha256sum "${llima_debs[@]}" | cut -d ' ' -f 1 > "${tmp_dir}/llima.sha256"
    if cmp -s "${tmp_dir}/llima.sha256" "${llima_record}"; then
      echo "LLiMa packages already in eLxr sysroot: ${install_root}"
    else
      echo "Installing LLiMa .deb payloads into eLxr sysroot: ${install_root}"
      local deb_path
      for deb_path in "${llima_debs[@]}"; do
        echo "  $(basename "${deb_path}")"
        if ! dpkg-deb -x "${deb_path}" "${install_root}" 2>/dev/null; then
          if ! run_privileged dpkg-deb -x "${deb_path}" "${install_root}"; then
            echo "ERROR: Failed to install $(basename "${deb_path}") into SYSROOT=${install_root}" >&2
            rm -rf "${tmp_dir}"
            exit 1
          fi
        fi
      done
      modify_sysroot install -D -m 644 "${tmp_dir}/llima.sha256" "${llima_record}"
    fi
  else
    if ! command -v dpkg >/dev/null 2>&1; then
      echo "ERROR: dpkg is required to install LLiMa .deb packages." >&2
      rm -rf "${tmp_dir}"
      exit 1
    fi
    echo "Installing LLiMa .deb packages into host system..."
    if command -v apt >/dev/null 2>&1; then
      mapfile -t llima_deb_abs_files < <(for deb in "${llima_debs[@]}"; do realpath "${deb}"; done)
      if ! run_privileged apt install -y --allow-downgrades -o Dpkg::Options::=--force-overwrite "${llima_deb_abs_files[@]}"; then
        echo "ERROR: Failed to install LLiMa packages via apt." >&2
        rm -rf "${tmp_dir}"
        exit 1
      fi
    else
      if ! run_privileged dpkg -i "${llima_debs[@]}"; then
        echo "ERROR: Failed to install LLiMa packages." >&2
        rm -rf "${tmp_dir}"
        exit 1
      fi
    fi
  fi

  local cmake_config runtime_lib
  if [[ "${ELXR_SDK}" == "ON" ]]; then
    cmake_config="${install_root}/usr/lib/aarch64-linux-gnu/cmake/SimaLMM/SimaLMMConfig.cmake"
    runtime_lib="${install_root}/usr/lib/aarch64-linux-gnu/libsima_lmm_runtime.so"
  else
    cmake_config="/usr/lib/aarch64-linux-gnu/cmake/SimaLMM/SimaLMMConfig.cmake"
    runtime_lib="/usr/lib/aarch64-linux-gnu/libsima_lmm_runtime.so"
  fi

  if [[ ! -f "${cmake_config}" ]]; then
    echo "ERROR: SimaLMM CMake package not found after install: ${cmake_config}" >&2
    rm -rf "${tmp_dir}"
    exit 1
  fi
  if [[ ! -f "${runtime_lib}" ]]; then
    echo "ERROR: LLiMa runtime library not found after install: ${runtime_lib}" >&2
    rm -rf "${tmp_dir}"
    exit 1
  fi

  if [[ -n "${NEAT_LLIMA_ARTIFACT_DIR}" ]]; then
    # Local packages are not the Vulcan ref; the next default build must download.
    rm -f "${marker_file}"
  else
    printf '%s\n' "${llima_ref}" > "${marker_file}"
  fi
  rm -rf "${tmp_dir}"
}

copy_deb_usr_include_to_header_cache() {
  local deb_path="$1"
  local extract_dir="$2"

  mkdir -p "${extract_dir}"
  dpkg-deb -x "${deb_path}" "${extract_dir}"
  if [[ -d "${extract_dir}/usr/include" ]]; then
    mkdir -p "${NEAT_DEP_HEADERS_DIR}/usr"
    cp -a "${extract_dir}/usr/include" "${NEAT_DEP_HEADERS_DIR}/usr/"
  fi
}


ensure_neat_llima_headers() {
  # Header-only bootstrap for x86 analysis jobs. GenAI tidy may still be skipped
  # unless a full SimaLMM CMake package/runtime is available.
  local llima_ref
  if ! resolve_neat_llima_ref; then
    exit 1
  fi
  llima_ref="${NEAT_LLIMA_REQUESTED_REF}"
  NEAT_LLIMA_RESOLVED_REF="${llima_ref}"

  local marker_file="${NEAT_DEP_HEADERS_DIR}/.llima_headers"

  local tmp_dir
  tmp_dir="$(mktemp -d /tmp/sima-neat-llima-headers-XXXXXX)"
  local artifact_dir="${tmp_dir}/package"
  local deb_extract_dir="${tmp_dir}/deb-extract"

  if [[ -f "${marker_file}" ]] &&
     [[ "$(tr -d '[:space:]' < "${marker_file}")" == "${llima_ref}" ]] &&
     [[ -f "${NEAT_DEP_HEADERS_DIR}/usr/include/sima_lmm/Chat.hpp" ]]; then
    echo "Using cached LLiMa headers (${llima_ref})."
    rm -rf "${tmp_dir}"
    return 0
  fi

  if [[ -n "${NEAT_LLIMA_ARTIFACT_DIR}" ]]; then
    artifact_dir="${NEAT_LLIMA_ARTIFACT_DIR}"
    echo "Using local LLiMa headers: ${artifact_dir}"
  else
    fetch_neat_llima_vulcan_artifacts "${llima_ref}" "${artifact_dir}"
    llima_ref="${NEAT_LLIMA_RESOLVED_REF:-${llima_ref}}"
  fi

  local dev_deb
  dev_deb="$(find "${artifact_dir}" -maxdepth 3 -type f -name 'sima-lmm-*-Linux-dev.deb' | sort | head -n 1)"
  if [[ -z "${dev_deb}" ]]; then
    echo "ERROR: sima-lmm dev package was not found in Vulcan LLiMa artifact." >&2
    rm -rf "${tmp_dir}"
    exit 1
  fi

  mkdir -p "${NEAT_LLIMA_DEB_DIR}"
  cp -f "${dev_deb}" "${NEAT_LLIMA_DEB_DIR}/$(basename "${dev_deb}")"
  copy_deb_usr_include_to_header_cache "${dev_deb}" "${deb_extract_dir}"

  if [[ ! -f "${NEAT_DEP_HEADERS_DIR}/usr/include/sima_lmm/Chat.hpp" ]]; then
    echo "ERROR: LLiMa headers are incomplete under ${NEAT_DEP_HEADERS_DIR}" >&2
    rm -rf "${tmp_dir}"
    exit 1
  fi

  mkdir -p "${NEAT_DEP_HEADERS_DIR}"
  printf '%s\n' "${llima_ref}" > "${marker_file}"
  rm -rf "${tmp_dir}"
}

ensure_dependency_headers() {
  if [[ "${OS_NAME}" == "Darwin" ]]; then
    echo "Skipping NEAT/LLiMa header artifact extraction on macOS."
    return 0
  fi
  python3 tools/build_dependencies.py prepare --core "${REPO_ROOT}" \
    --output "${NEAT_BACKEND_DIR}" --headers-only
  mkdir -p "${NEAT_DEP_HEADERS_DIR}/usr"
  cp -a "${NEAT_BACKEND_DIR}/headers/usr/include" "${NEAT_DEP_HEADERS_DIR}/usr/"
  if [[ "${SKIP_NEAT_LLIMA}" != "ON" ]]; then
    ensure_neat_llima_headers
  fi
}

is_customer_deb() {
  case "$(dpkg-deb -f "$1" Package)" in
    neat-internals-dev|simaai-memory-lib-dev|sima-lmm-dev) return 1 ;;
  esac
}

collect_install_artifact_files() {
  local -n out_files_ref="$1"
  out_files_ref=()

  local -A seen_basenames=()
  local file
  local basename_file

  for file in dist/*.deb ./sima-neat-*.deb ./sima-neat_*.deb; do
    [[ -e "${file}" ]] || continue
    is_customer_deb "${file}" || continue
    basename_file="$(basename "${file}")"
    if [[ "${SKIP_NEAT_LLIMA}" == "ON" && "${basename_file}" == sima-lmm-*.deb ]]; then
      continue
    fi
    [[ -n "${seen_basenames[${basename_file}]:-}" ]] && continue
    seen_basenames["${basename_file}"]=1
    out_files_ref+=("${file}")
  done

  for file in "${NEAT_BACKEND_DEB_DIR}"/*.deb; do
    [[ -e "${file}" ]] || continue
    is_customer_deb "${file}" || continue
    basename_file="$(basename "${file}")"
    [[ -n "${seen_basenames[${basename_file}]:-}" ]] && continue
    seen_basenames["${basename_file}"]=1
    out_files_ref+=("${file}")
  done

  if [[ "${SKIP_NEAT_LLIMA}" != "ON" ]]; then
    for file in "${NEAT_LLIMA_DEB_DIR}"/sima-lmm-*.deb; do
      [[ -e "${file}" ]] || continue
      is_customer_deb "${file}" || continue
      basename_file="$(basename "${file}")"
      [[ -n "${seen_basenames[${basename_file}]:-}" ]] && continue
      seen_basenames["${basename_file}"]=1
      out_files_ref+=("${file}")
    done
  fi

  for file in dist/*.whl; do
    [[ -e "${file}" ]] || continue
    basename_file="$(basename "${file}")"
    [[ -n "${seen_basenames[${basename_file}]:-}" ]] && continue
    seen_basenames["${basename_file}"]=1
    out_files_ref+=("${file}")
  done

  for file in dist/resolved-deps-manifest.json dist/neat-install-manifest.txt; do
    [[ -f "${file}" ]] || continue
    out_files_ref+=("${file}")
  done

  for file in dist/manifest.json "${NEAT_DEPS_MANIFEST}"; do
    [[ -e "${file}" ]] || continue
    basename_file="manifest.json"
    [[ -n "${seen_basenames[${basename_file}]:-}" ]] && continue
    seen_basenames["${basename_file}"]=1
    out_files_ref+=("${file}")
  done
}

node_version_meets_docs_minimum() {
  local version="$1"

  if [[ ! "${version}" =~ ^([0-9]+)\.([0-9]+)\.([0-9]+)([-+].*)?$ ]]; then
    return 1
  fi

  local major="${BASH_REMATCH[1]}"
  local minor="${BASH_REMATCH[2]}"
  local patch="${BASH_REMATCH[3]}"
  ((major > 22 || (major == 22 && (minor > 12 || (minor == 12 && patch >= 0)))))
}

ensure_node22_for_docs() {
  # Docs dependencies require Node.js 22.12.0 or newer.
  if [[ "${INSTALL_NODE}" != "ON" || "${BUILD_DOCS}" != "ON" ]]; then
    return 0
  fi

  local node_version=""
  if command -v node >/dev/null 2>&1; then
    node_version="$(node -v | sed 's/^v//' || true)"
  fi

  # Auto-install Node 22 when the current version is missing or below 22.12.0.
  if ! node_version_meets_docs_minimum "${node_version}"; then
    if [[ "${OS_NAME}" == "Darwin" ]]; then
      echo "Installing Node.js 22.x via Homebrew..."
      brew install node@22
      # node@22 is keg-only. Prefer it for this build without relinking the
      # user's global Node installation; /usr/local/bin may otherwise continue
      # to resolve an older Node even after Homebrew installs the requested one.
      local node22_prefix
      node22_prefix="$(brew --prefix node@22)"
      export PATH="${node22_prefix}/bin:${PATH}"
      hash -r
    else
      echo "Installing Node.js 22.x..."
      if ! run_privileged bash -c "curl -fsSL https://deb.nodesource.com/setup_22.x | bash -"; then
        echo "Cannot configure NodeSource without root or passwordless sudo."
        echo "Please preinstall Node.js 22.x or run with --no-node."
        exit 1
      fi
      if ! run_privileged apt-get install -y nodejs; then
        echo "Cannot install Node.js without root or passwordless sudo."
        echo "Please preinstall Node.js 22.x or run with --no-node."
        exit 1
      fi
    fi

    node_version="$(node -v | sed 's/^v//' || true)"
    if ! node_version_meets_docs_minimum "${node_version}"; then
      echo "Node.js 22.12.0 or newer is required for docs; found ${node_version:-none}." >&2
      exit 1
    fi
  else
    echo "Node.js ${node_version} already installed."
  fi
}

detect_build_jobs() {
  # Derive parallelism from env override or machine CPU count.
  if [[ -n "${CMAKE_BUILD_PARALLEL_LEVEL:-}" ]]; then
    BUILD_JOBS="${CMAKE_BUILD_PARALLEL_LEVEL}"
  elif command -v nproc >/dev/null 2>&1; then
    BUILD_JOBS="$(nproc)"
  elif [[ "${OS_NAME}" == "Darwin" ]]; then
    BUILD_JOBS="$(sysctl -n hw.logicalcpu 2>/dev/null || true)"
  else
    BUILD_JOBS=""
  fi

  if [[ -z "${BUILD_JOBS}" || "${BUILD_JOBS}" -lt 1 ]]; then
    BUILD_JOBS=8
  fi
}

configure_fuzz_toolchain_if_needed() {
  if [[ "${BUILD_FUZZ}" != "ON" ]]; then
    return 0
  fi

  if [[ "${ELXR_SDK}" == "ON" && "${ALLOW_FUZZ_IN_NEAT_SDK}" != "ON" ]]; then
    echo "ERROR: --fuzz is not supported in local NEAT SDK environments by default." >&2
    echo "Run fuzz builds on Modalix ARM64 runners/devkits where libFuzzer targets execute natively." >&2
    echo "Set SIMANEAT_ALLOW_FUZZ_IN_NEAT_SDK=ON only for the Vulcan CI container fuzz lane." >&2
    exit 1
  fi

  if [[ -n "${CC:-}" && -n "${CXX:-}" ]]; then
    echo "Using user-provided fuzz toolchain: CC=${CC} CXX=${CXX}"
    return 0
  fi

  local clang_bin=""
  local clangxx_bin=""

  for c in clang clang-18 clang-17 clang-16; do
    if command -v "${c}" >/dev/null 2>&1; then
      clang_bin="${c}"
      break
    fi
  done
  for cxx in clang++ clang++-18 clang++-17 clang++-16; do
    if command -v "${cxx}" >/dev/null 2>&1; then
      clangxx_bin="${cxx}"
      break
    fi
  done

  if [[ -z "${clang_bin}" || -z "${clangxx_bin}" ]]; then
    echo "ERROR: --fuzz requires Clang/libFuzzer, but clang/clang++ were not found." >&2
    echo "Set CC/CXX explicitly or install clang and clang++ on this runner." >&2
    exit 1
  fi

  export CC="${CC:-${clang_bin}}"
  export CXX="${CXX:-${clangxx_bin}}"
  echo "Auto-selected fuzz toolchain: CC=${CC} CXX=${CXX}"
}

print_build_config() {
  # Emit resolved configuration so build-mode decisions are explicit.
  echo "========================================"
  echo " SiMa Neat build configuration"
  echo "========================================"
  echo "Build type     : ${BUILD_TYPE}"
  echo "Build tests    : ${BUILD_TESTS}"
  echo "Build tutorials: ${BUILD_TUTORIALS}"
  echo "Build docs     : ${BUILD_DOCS}"
  echo "Build python   : ${BUILD_PYTHON}"
  echo "Build all      : ${BUILD_ALL}"
  echo "Build fuzz     : ${BUILD_FUZZ}"
  echo "Sanitizer mode : ${BUILD_SANITIZER_MODE:-none}"
  echo "Gate-only extras: ${SIMANEAT_SANITIZER_GATE_ONLY_EXTRAS}"
  echo "Native backends: local Kernels → Runner"
  echo "Skip dist      : ${SKIP_DIST}"
  echo "Install after  : ${INSTALL_AFTER_BUILD}"
  echo "Skip docs      : ${SKIP_DOCS}"
  echo "Clean build    : ${DO_CLEAN}"
  echo "Strict warns   : ${STRICT_WARNINGS}"
  echo "Build dir      : ${BUILD_DIR}"
  echo "Build jobs     : ${BUILD_JOBS}"
  echo "sccache        : ${SIMANEAT_SCCACHE_ACTIVE:-OFF}"
  echo "eLxr SDK       : ${ELXR_SDK}"
  echo "Neat LLiMa     : ${INSTALL_NEAT_LLIMA}"
  echo "Skip LLiMa     : ${SKIP_NEAT_LLIMA}"
  if [[ "${ELXR_SDK}" == "ON" ]]; then
    echo "eLxr SDK ver   : ${ELXR_SDK_VERSION}"
    echo "eLXr ver       : ${ELXR_VERSION}"
    echo "Wheel platform : ${ELXR_WHEEL_HOST_PLATFORM}"
  fi
  echo "========================================"
}

clean_build_dir_if_requested() {
  if [[ "${DO_CLEAN}" == "ON" ]]; then
    echo
    echo "Cleaning build directory: ${BUILD_DIR}"
    rm -rf "${BUILD_DIR}"
  fi
}

configure_cmake() {
  # Configure once; subsequent steps reuse this build tree.
  local -a cmake_args=(
    -U "SKBUILD_*"
    -S . -B "${BUILD_DIR}"
    -DCMAKE_BUILD_TYPE="${BUILD_TYPE}"
    -DSIMANEAT_GUARDED_HARDWARE_TESTS="${NEAT_GUARDED_HARDWARE_TESTS:-OFF}"
    -DCMAKE_INSTALL_PREFIX=/usr/local
    -DSIMANEAT_BUILD_TESTS="${BUILD_TESTS}"
    -DSIMANEAT_BUILD_TUTORIALS="${BUILD_TUTORIALS}"
    -DSIMANEAT_BUILD_PYTHON="${BUILD_PYTHON}"
    -DSIMANEAT_BUILD_DOCS="${BUILD_DOCS}"
    -DSIMANEAT_DOCS_ONLY_CONFIGURE="${DOCS_ONLY}"
    -DSIMANEAT_STRICT_WARNINGS="${STRICT_WARNINGS}"
    -DSIMA_ENABLE_ASAN="${SIMA_ENABLE_ASAN}"
    -DSIMA_ENABLE_UBSAN="${SIMA_ENABLE_UBSAN}"
    -DSIMA_ENABLE_TSAN="${SIMA_ENABLE_TSAN}"
    -DSIMANEAT_SANITIZER_GATE_ONLY_EXTRAS="${SIMANEAT_SANITIZER_GATE_ONLY_EXTRAS}"
    -DFUZZING="${BUILD_FUZZ}"
  )

  if [[ "${SIMANEAT_SCCACHE_ACTIVE:-OFF}" == "ON" ]]; then
    cmake_args+=(
      -DCMAKE_C_COMPILER_LAUNCHER="${SIMANEAT_SCCACHE_BIN}"
      -DCMAKE_CXX_COMPILER_LAUNCHER="${SIMANEAT_SCCACHE_BIN}"
    )
  else
    # CMake retains launcher values in an existing build tree. Clear them
    # explicitly so SIMANEAT_SCCACHE=off is honored without requiring --clean.
    cmake_args+=(
      -DCMAKE_C_COMPILER_LAUNCHER=
      -DCMAKE_CXX_COMPILER_LAUNCHER=
    )
  fi

  if [[ -f "${NEAT_PACKAGE_BUILDINFO_JSON}" ]]; then
    local buildinfo_json_path="${NEAT_PACKAGE_BUILDINFO_JSON}"
    if [[ "${buildinfo_json_path}" != /* ]]; then
      buildinfo_json_path="${REPO_ROOT}/${buildinfo_json_path}"
    fi
    cmake_args+=("-DSIMANEAT_BUILDINFO_JSON=${buildinfo_json_path}")
  fi

  if [[ "${DOCS_ONLY}" == "ON" ]]; then
    # The docs job only needs the Doxygen target and public headers.  Some
    # x64 docs runners do not have the ARM NEAT/GStreamer runtime artifacts
    # installed, so do not make those runtime libraries configure-time
    # requirements for docs-only builds.
    cmake_args+=(
      -DSIMANEAT_REQUIRE_NEAT_RUNTIME_ARTIFACTS=OFF
      -DSIMANEAT_REQUIRE_LLIMA_ARTIFACTS=OFF
    )
  fi

  if [[ "${SKIP_NEAT_LLIMA}" == "ON" ]]; then
    cmake_args+=(
      -DSIMANEAT_REQUIRE_LLIMA_ARTIFACTS=OFF
      -DCMAKE_DISABLE_FIND_PACKAGE_SimaLMM=TRUE
    )
  fi

  if [[ "${ELXR_SDK}" == "ON" && -n "${SYSROOT:-}" ]]; then
    local -a pkgconfig_dirs=(
      "${SYSROOT}/usr/lib/aarch64-linux-gnu/pkgconfig"
      "${SYSROOT}/usr/lib/pkgconfig"
      "${SYSROOT}/usr/share/pkgconfig"
    )
    local pkg_config_executable
    pkg_config_executable="${PKG_CONFIG_EXECUTABLE:-$(command -v pkg-config)}"
    export PKG_CONFIG_SYSROOT_DIR="${PKG_CONFIG_SYSROOT_DIR:-${SYSROOT}}"
    export PKG_CONFIG_LIBDIR="${PKG_CONFIG_LIBDIR:-$(IFS=:; echo "${pkgconfig_dirs[*]}")}"
    export PKG_CONFIG_EXECUTABLE="${pkg_config_executable}"
    local compiler_identity cross_gcc_major cross_target
    # CMake accepts CXX as a quoted command with arguments, not just a filename.
    # Query that same argv without evaluating shell substitutions or operators.
    compiler_identity="$(python3 - "${CXX:-aarch64-linux-gnu-g++}" <<'PY'
import shlex
import subprocess
import sys

compiler = shlex.split(sys.argv[1])
if not compiler:
    raise SystemExit("ERROR: Empty CXX compiler command.")
for query in ("-dumpversion", "-dumpmachine"):
    print(subprocess.check_output([*compiler, query], text=True).strip())
PY
)"
    cross_gcc_major="${compiler_identity%%$'\n'*}"
    cross_gcc_major="${cross_gcc_major%%.*}"
    cross_target="${compiler_identity#*$'\n'}"
    if [[ ! "${cross_gcc_major}" =~ ^[0-9]+$ ]]; then
      echo "ERROR: Cannot determine the cross compiler major version." >&2
      exit 1
    fi
    if [[ ! "${cross_target}" =~ ^[A-Za-z0-9_-]+$ ]]; then
      echo "ERROR: Cannot determine the cross compiler target." >&2
      exit 1
    fi
    local cxx_headers="${SYSROOT}/usr/include/c++/${cross_gcc_major}"
    local target_headers="${SYSROOT}/usr/include/${cross_target}"
    if [[ ! -f "${cxx_headers}/vector" ||
          ! -f "${target_headers}/c++/${cross_gcc_major}/bits/c++config.h" ||
          ! -f "${SYSROOT}/usr/include/stdlib.h" ]]; then
      echo "ERROR: Selected SDK lacks the ${cross_target} GCC ${cross_gcc_major} C++/C header cohort." >&2
      exit 1
    fi
    # Select one SDK libstdc++ cohort. Otherwise #include_next in its C wrappers
    # can reach the compiler's second wrapper (same guard) instead of target libc.
    # Keep target libc after C++ wrappers and never borrow missing C++ headers.
    local -a cpp_header_dirs=("${cxx_headers}" "${target_headers}/c++/${cross_gcc_major}")
    [[ ! -d "${cxx_headers}/backward" ]] || cpp_header_dirs+=("${cxx_headers}/backward")
    # GCC searches ${SYSROOT}/usr/include after these, so deps/ headers win.
    cpp_header_dirs+=("${target_headers}")
    local cpp_header_flags
    printf -v cpp_header_flags ' -isystem %q' "${cpp_header_dirs[@]}"
    export CXXFLAGS="${CXXFLAGS:-} -nostdinc++${cpp_header_flags}"
    if [[ -f "${BUILD_DIR}/CMakeCache.txt" ]]; then
      # CXXFLAGS only initializes a new cache. Preserve cached caller flags and
      # add missing SDK policy in place; never silently retarget an old tree.
      local cached_cxx_flags
      cached_cxx_flags="$(python3 - "${BUILD_DIR}" "${SYSROOT}" \
        "${CXX:-aarch64-linux-gnu-g++}" "${cross_gcc_major}" "${cpp_header_dirs[@]}" <<'PYSDKCACHE'
from pathlib import Path
import re
import shlex
import shutil
import sys

build, sysroot, command, major, *directories = sys.argv[1:]

def reject(reason):
    raise SystemExit(f"ERROR: {reason}; rerun build.sh with --clean to select the SDK/compiler safely.")

cache = {}
for line in (Path(build) / "CMakeCache.txt").read_text().splitlines():
    match = re.fullmatch(r"([^#/:][^:]*):[^=]+=(.*)", line)
    if match:
        cache[match[1]] = match[2]
if not cache.get("CMAKE_SYSROOT") or Path(cache["CMAKE_SYSROOT"]).resolve() != Path(sysroot).resolve():
    reject("The cached CMake sysroot differs from the selected SDK")

# CMAKE_CXX_COMPILER can be a normal (not cache) variable when supplied by a
# preload/toolchain. CMake's generated compiler record remains authoritative.
def scalar(text, key):
    match = re.search(r'^set\(' + key + r' "((?:[^"\\]|\\.)*)"\)$', text, re.MULTILINE)
    return re.sub(r'\\([\\"])', r'\1', match[1]) if match else None

records = set()
for path in Path(build).glob("CMakeFiles/*/CMakeCXXCompiler.cmake"):
    text = path.read_text()
    records.add(tuple(scalar(text, key) for key in
                      ("CMAKE_CXX_COMPILER", "CMAKE_CXX_COMPILER_ARG1", "CMAKE_CXX_COMPILER_VERSION")))
if len(records) != 1:
    reject("Cannot identify the cached CMake C++ compiler")
compiler, arguments, version = records.pop()
if not compiler or arguments is None or not version:
    reject("The cached CMake C++ compiler record is incomplete")
selected = shlex.split(command)
selected_path = shutil.which(selected[0])
if (not selected_path or Path(compiler).resolve() != Path(selected_path).resolve()
        or shlex.split(arguments) != selected[1:] or version.split(".")[0] != major):
    reject("The cached CMake C++ compiler differs from the selected compiler")
if cache.get("CMAKE_CXX_COMPILER") and Path(cache["CMAKE_CXX_COMPILER"]).resolve() != Path(compiler).resolve():
    reject("The cached CMake C++ compiler authorities disagree")
if "CMAKE_CXX_COMPILER_ARG1" in cache and shlex.split(cache["CMAKE_CXX_COMPILER_ARG1"]) != shlex.split(arguments):
    reject("The cached CMake C++ compiler argument authorities disagree")
if "CMAKE_CXX_FLAGS" not in cache:
    reject("The cached CMake C++ flags are missing")

flags = cache["CMAKE_CXX_FLAGS"]
try:
    tokens = shlex.split(flags)
except ValueError:
    reject("The cached CMake C++ flags cannot be parsed safely")
# Inspect without reconstructing caller text, quoting or option order. Existing
# -isystemDIR and -isystem DIR spellings both count as present.
includes = []
for index, token in enumerate(tokens):
    if token == "-isystem" and index + 1 < len(tokens):
        includes.append(tokens[index + 1])
    elif token.startswith("-isystem"):
        includes.append(token[len("-isystem"):])
# Older non-clean configures could update CMAKE_SYSROOT while retaining flags
# from the previous SDK. Reject only recognizable foreign libstdc++ cohorts;
# unrelated caller include directories remain untouched.
target = Path(directories[1]).parts[-3]
for directory in includes:
    cohort = re.fullmatch(r"(.*)/usr/include/(?:([^/]+)/)?c\+\+/([0-9]+)(?:/backward)?",
                          str(Path(directory)))
    if cohort and (Path(cohort[1] or "/").resolve() != Path(sysroot).resolve()
                   or cohort[3] != major or cohort[2] not in (None, target)):
        reject("The cached C++ header cohort differs from the selected SDK/compiler")
missing = [] if "-nostdinc++" in tokens else ["-nostdinc++"]
for directory in directories:
    if directory not in includes:
        missing.extend(("-isystem", directory))
        includes.append(directory)
if str(Path(sysroot) / "usr/include") in includes:
    reject("The cached SDK header order searches the sysroot before the Scheduler set")
ordered = list(dict.fromkeys(path for path in includes if path in directories))
if ordered != directories:
    reject("The cached SDK header order cannot be preserved by appending missing flags")
print(flags + (" " + shlex.join(missing) if missing else ""))
PYSDKCACHE
)"
      cmake_args+=("-DCMAKE_CXX_FLAGS=${cached_cxx_flags}")
    fi

    cmake_args+=(
      -DCMAKE_SYSROOT="${SYSROOT}"
      -DCMAKE_FIND_ROOT_PATH="${SYSROOT}"
      -DCMAKE_FIND_ROOT_PATH_MODE_PROGRAM=NEVER
      -DCMAKE_FIND_ROOT_PATH_MODE_LIBRARY=ONLY
      -DCMAKE_FIND_ROOT_PATH_MODE_INCLUDE=ONLY
      -DCMAKE_FIND_ROOT_PATH_MODE_PACKAGE=ONLY
      -DCMAKE_PREFIX_PATH="${SYSROOT}/usr;${SYSROOT}/usr/lib/aarch64-linux-gnu/cmake;${SYSROOT}/usr/lib/cmake"
      -DPKG_CONFIG_EXECUTABLE="${pkg_config_executable}"
      -DPython3_EXECUTABLE="${ELXR_HOST_PYTHON_EXECUTABLE}"
      -DPython_EXECUTABLE="${ELXR_HOST_PYTHON_EXECUTABLE}"
      -DPython_INCLUDE_DIR="${ELXR_TARGET_PYTHON_INCLUDE_DIR}"
      -DPYNEAT_EXT_SUFFIX=".cpython-${ELXR_TARGET_PYTHON_VERSION/./}-$(elxr_ext_platform_triplet).so"
      -DSIMANEAT_CTEST_FOR_DEVKIT=ON
    )
    # Let the linker find the selected set's own library dependencies.
    local package_dir
    for package_dir in "${NEAT_KERNELS_PACKAGE_DIR:-}" "${NEAT_RUNNER_PACKAGE_DIR:-}" \
        "${NEAT_SCHEDULER_PACKAGE_DIR:-}" "${NEAT_CODECS_PACKAGE_DIR:-}"; do
      if [[ -n "${package_dir}" && -d "${package_dir}/usr/lib/aarch64-linux-gnu" ]]; then
        export LDFLAGS="-Wl,-rpath-link,${package_dir}/usr/lib/aarch64-linux-gnu ${LDFLAGS:-}"
      fi
    done
    # The Neat Dataflow runtime package and the Runner libraries it links (neat/runtime).
    for package_dir in "${NEAT_RUNNER_PACKAGE_DIR:-}" "${NEAT_DATAFLOW_PACKAGE_DIR:-}"; do
      if [[ -n "${package_dir}" && -d "${package_dir}/usr/lib/aarch64-linux-gnu/neat/runtime" ]]; then
        export LDFLAGS="-Wl,-rpath-link,${package_dir}/usr/lib/aarch64-linux-gnu/neat/runtime ${LDFLAGS:-}"
      fi
    done
  fi

  if [[ "${DOCS_ONLY}" != "ON" ]]; then
    cmake_args=(-C "${NEAT_BACKEND_DIR}/dependencies.cmake" "${cmake_args[@]}")
  fi
  if [[ -n "${NEAT_DATAFLOW_PACKAGE_DIR:-}" ]]; then
    cmake_args+=("-DNeatDataflow_DIR=${NEAT_DATAFLOW_PACKAGE_DIR}/usr/lib/aarch64-linux-gnu/cmake/NeatDataflow")
  fi
  cmake "${cmake_args[@]}"
}

ensure_fixture_python_dependencies() {
  [[ "${BUILD_TESTS}" == "ON" ]] || return 0
  local fixture_python
  fixture_python="$(sed -n 's/^_Python3_EXECUTABLE:INTERNAL=//p' "${BUILD_DIR}/CMakeCache.txt")"
  if [[ ! -x "${fixture_python}" ]]; then
    echo "ERROR: Cannot find the configured fixture Python in ${BUILD_DIR}/CMakeCache.txt." >&2
    return 1
  fi
  if ! "${fixture_python}" -c 'from PIL import Image' >/dev/null 2>&1; then
    echo "Installing Pillow for fixture Python: ${fixture_python}"
    "${fixture_python}" -m pip install 'Pillow>=10.0.0'
  fi
}

build_docs_site() {
  # Shared docs pipeline used by both --doc and --all/--no-doc flows.
  cd "${REPO_ROOT}"
  echo
  echo "Refreshing compatibility snapshot..."
  sync_compatibility_snapshot
  echo
  echo "Building docs..."
  cmake --build "${BUILD_DIR}" --target docs -j"${BUILD_JOBS}"
  echo
  echo "Generating API docs from Doxygen XML..."
  bash tools/generate_api_docs.sh
  echo
  echo "Generating Python API reference placeholders..."
  python3 tools/generate_python_api_docs.py --repo-root .
  echo
  echo "Generating tutorial docs from C++ sources..."
  python3 tools/generate_tutorial_docs.py --repo-root .
  echo
  echo "Running autodoc (pull external repo docs)..."
  python3 tools/autodoc.py \
    --conf "${REPO_ROOT}/tools/autodoc.conf.json" \
    --repo-root "${REPO_ROOT}" \
    --build-dir "${BUILD_DIR}" \
    --out-root "${REPO_ROOT}/docs" \
    --i18n-root "${REPO_ROOT}/website/i18n"
  echo
  echo "Expanding code tabs..."
  local expanded_docs_dir
  expanded_docs_dir="${REPO_ROOT}/${BUILD_DIR}/docs-expanded"
  python3 tools/expand_code_tabs.py --src "${REPO_ROOT}/docs" --dst "${expanded_docs_dir}"
  echo
  echo "Resetting website build caches..."
  rm -rf "${REPO_ROOT}/website/node_modules/.cache"
  rm -rf "${REPO_ROOT}/website/.docusaurus"
  rm -rf "${REPO_ROOT}/website/build"
  if [[ "${INSTALL_NODE}" == "ON" ]]; then
    echo
    echo "Installing website dependencies..."
    npm --prefix "${REPO_ROOT}/website" ci --no-audit --no-fund
  fi
  echo
  echo "Generating Insight API reference from OpenAPI..."
  local insight_openapi_spec
  local insight_api_output
  insight_openapi_spec="${INSIGHT_OPENAPI_SPEC:-$(cd "${BUILD_DIR}" && pwd)/autodoc/insight/neat_insight/openapi.json}"
  insight_api_output="${expanded_docs_dir}/tools/insight/api"
  if [[ -f "${insight_openapi_spec}" ]]; then
    insight_openapi_spec="$(cd "$(dirname "${insight_openapi_spec}")" && pwd -P)/$(basename "${insight_openapi_spec}")"
    INSIGHT_OPENAPI_SPEC="${insight_openapi_spec}" \
      INSIGHT_API_OUTPUT="${insight_api_output}" \
      npm --prefix "${REPO_ROOT}/website" run gen-api-docs
  else
    echo "Skipping Insight API reference: OpenAPI spec not found at ${insight_openapi_spec}"
  fi
  echo
  echo "Building Docusaurus site..."
  DOCS_PATH="${expanded_docs_dir}" \
    INSIGHT_API_OUTPUT="${insight_api_output}" \
    npm --prefix "${REPO_ROOT}/website" run build
  if [[ "${DOCS_STRICT_LINKS:-0}" == "1" ]]; then
    echo
    echo "Checking rendered docs links..."
    bash "${REPO_ROOT}/scripts/ci/check_docs_links.sh"
  fi
}

build_docs_only_if_requested() {
  if [[ "${DOCS_ONLY}" != "ON" ]]; then
    return 0
  fi

  echo
  echo "Building docs only..."
  build_docs_site
  echo
  echo "========================================"
  echo " Docs build completed successfully"
  echo "========================================"
  exit 0
}

build_targets() {
  # For dev-only builds, avoid building tests/tutorials by targeting core lib.
  if [[ "${BUILD_TESTS}" == "OFF" && "${BUILD_TUTORIALS}" == "OFF" && "${BUILD_DOCS}" == "OFF" ]]; then
    local -a targets=(sima_neat_libraries)
    if [[ "${BUILD_PYTHON}" == "ON" ]]; then
      targets+=(_pyneat_core)
    fi
    cmake --build "${BUILD_DIR}" --target "${targets[@]}" -j"${BUILD_JOBS}"
  else
    cmake --build "${BUILD_DIR}" -j"${BUILD_JOBS}"
  fi
}

copy_test_images() {
  # Ensure runtime tests/examples can find expected image assets in build tree.
  if [[ -d "tests/images" ]]; then
    mkdir -p "${BUILD_DIR}/tests/images"
    cp -a tests/images/. "${BUILD_DIR}/tests/images/"
  fi
}

build_docs_if_requested() {
  if [[ "${BUILD_DOCS}" == "ON" && "${SKIP_DOCS}" == "OFF" ]]; then
    build_docs_site
  fi
}

generate_platform_version_artifacts() {
  # Keep C++ and Python consumers aligned with deps/manifest.json.
  python3 tools/generate_platform_version_artifacts.py --repo-root "${REPO_ROOT}"
}

compute_neat_package_version() {
  "${REPO_ROOT}/tools/compute_version.sh"
}

compute_neat_platform_version() {
  python3 - "${NEAT_DEPS_MANIFEST}" <<'PY'
import json
import sys
from pathlib import Path

manifest_path = Path(sys.argv[1])
data = json.loads(manifest_path.read_text(encoding="utf-8"))
version = str(data.get("platform-version", "")).strip()
if not version:
    raise SystemExit(f"Missing or empty 'platform-version' in {manifest_path}")
print(version)
PY
}

generate_package_buildinfo_json() {
  local output_path="${NEAT_PACKAGE_BUILDINFO_JSON}"
  local package_version
  local platform_version
  package_version="$(compute_neat_package_version)"
  platform_version="$(compute_neat_platform_version)"

  local phase="${1:?buildinfo phase is required}"
  local -a selected_args=(--phase "${phase}" --python-enabled "${BUILD_PYTHON,,}"
                          --sdk-release-file "${ELXR_SDK_RELEASE_FILE}")
  if [[ "${ELXR_SDK}" == "ON" && -n "${SYSROOT:-}" ]]; then
    selected_args+=(--sysroot "${SYSROOT}")
    if [[ "${BUILD_PYTHON}" == "ON" && -n "${ELXR_TARGET_PYTHON_INCLUDE_DIR}" ]]; then
      selected_args+=(--python-include-dir "${ELXR_TARGET_PYTHON_INCLUDE_DIR}")
    fi
  fi
  if [[ -n "${NEAT_SDK_VERIFICATION_JSON:-}" ]]; then
    if [[ "${phase}" == "final" ]]; then
      # Re-observe the target after compilation; never carry stale preflight
      # identity into the installed package metadata.
      python3 tools/build_dependencies.py verify-sdk --core "${REPO_ROOT}" \
        --sysroot "${SYSROOT}" --compiler "${CXX}" > "${NEAT_SDK_VERIFICATION_JSON}"
    fi
    selected_args+=(--sdk-verification-json "${NEAT_SDK_VERIFICATION_JSON}")
  fi
  if [[ -n "${NEAT_TARGET_SDK_RELEASE_FILE:-}" ]]; then
    selected_args+=(--target-sdk-release-file "${NEAT_TARGET_SDK_RELEASE_FILE}")
  fi
  if [[ -n "${NEAT_BUILDINFO_TOOLCHAIN:-}" ]]; then
    selected_args+=(--toolchain "${NEAT_BUILDINFO_TOOLCHAIN}")
  fi
  if [[ "${phase}" == "final" ]]; then
    selected_args+=(--cmake-cache "${BUILD_DIR}/CMakeCache.txt")
    if [[ "${BUILD_PYTHON}" == "ON" ]]; then
      local -a extensions=()
      mapfile -d '' -t extensions < <(find "${BUILD_DIR}/python" -maxdepth 1 -type f -name '_pyneat_core*.so' -print0)
      if [[ "${#extensions[@]}" != "1" ]]; then
        echo "ERROR: Final buildinfo requires exactly one built Python extension." >&2
        return 1
      fi
      selected_args+=(--python-extension "${extensions[0]}")
    fi
  fi

  python3 scripts/build/generate_package_buildinfo.py \
    --repo-root "${REPO_ROOT}" \
    --output "${output_path}" \
    --package-name "${NEAT_PACKAGE_NAME}" \
    --package-version "${package_version}" \
    --platform-version "${platform_version}" \
    --vulcan-env "${NEAT_VULCAN_ENV}" \
    --llima-ref "${NEAT_LLIMA_RESOLVED_REF}" \
    "${selected_args[@]}"
  if [[ -f "${NEAT_BACKEND_DIR}/resolved_manifest.json" ]]; then
    python3 - "${output_path}" "${NEAT_BACKEND_DIR}/resolved_manifest.json" <<'PYINFO'
import json, sys
from pathlib import Path
path = Path(sys.argv[1])
data = json.loads(path.read_text())
data["native_dependencies"] = json.loads(Path(sys.argv[2]).read_text())
path.write_text(json.dumps(data, indent=2) + "\n")
PYINFO
  fi
  echo "Generated package build info: ${output_path}"
}

sync_compatibility_snapshot() {
  # Refresh the committed buildinfo snapshot the Compatibility doc renders from,
  # whenever a freshly generated buildinfo is available. Standalone --doc builds
  # (no package build) keep the existing committed snapshot.
  local src="${NEAT_PACKAGE_BUILDINFO_JSON}"
  if [[ "${src}" != /* ]]; then
    src="${REPO_ROOT}/${src}"
  fi
  local dst="${REPO_ROOT}/website/src/data/buildinfo.json"
  if [[ -f "${src}" ]]; then
    mkdir -p "$(dirname "${dst}")"
    cp "${src}" "${dst}"
    echo "Synced compatibility snapshot: ${dst}"
  else
    echo "No fresh buildinfo.json; keeping committed compatibility snapshot at ${dst}."
  fi
}

write_resolved_dependencies_manifest() {
  local output_path="${NEAT_RESOLVED_MANIFEST}"
  mkdir -p "$(dirname "${output_path}")"
  python3 - "${NEAT_DEPS_MANIFEST}" "${NEAT_BACKEND_DIR}/resolved_manifest.json" \
    "${NEAT_LLIMA_RESOLVED_REF}" "${output_path}" <<'PYDEPS'
import json, sys
from pathlib import Path
data = json.loads(Path(sys.argv[1]).read_text())
data.pop("internals", None)
selected = Path(sys.argv[2])
if selected.is_file():
    data.update(json.loads(selected.read_text()))
if sys.argv[3]:
    data["llima"] = sys.argv[3]
Path(sys.argv[4]).write_text(json.dumps(data, indent=2) + "\n")
PYDEPS
  echo "Resolved dependencies: ${output_path}"
}

build_python_wheel_if_requested() {
  if [[ "${BUILD_PYTHON}" != "ON" ]]; then
    return 0
  fi

  echo
  echo "Building Python wheel (pyneat)..."
  if ! command -v python3 >/dev/null 2>&1; then
    echo "ERROR: python3 not found; cannot build wheel."
    exit 1
  fi

  local pyneat_package_version
  local python_tag
  local abi_tag
  local platform_tag
  local -a extension_candidates=()

  pyneat_package_version="$(compute_neat_package_version)"
  echo "Using pyneat package version: ${pyneat_package_version}"

  mapfile -t extension_candidates < <(
    find "${BUILD_DIR}/python" -maxdepth 1 -type f -name '_pyneat_core*.so' | sort
  )
  if [[ "${#extension_candidates[@]}" -ne 1 ]]; then
    echo "ERROR: expected exactly one prebuilt pyneat extension, found ${#extension_candidates[@]}." >&2
    printf '  %s\n' "${extension_candidates[@]}" >&2
    exit 1
  fi

  if [[ "${ELXR_SDK}" == "ON" ]]; then
    local py_abi="${ELXR_TARGET_PYTHON_VERSION/./}"
    python_tag="cp${py_abi}"
    abi_tag="cp${py_abi}"
    platform_tag="${ELXR_WHEEL_HOST_PLATFORM//-/_}"
  else
    read -r python_tag abi_tag platform_tag < <(
      python3 - "${extension_candidates[0]}" <<'PY'
import re
import sys
import sysconfig
from pathlib import Path

extension = Path(sys.argv[1]).name
match = re.search(r"\.cpython-(\d+)([a-z]*)-", extension)
if not match:
    raise SystemExit(f"Cannot determine CPython ABI from extension name: {extension}")
python_tag = f"cp{match.group(1)}"
abi_tag = f"{python_tag}{match.group(2)}"
platform_tag = sysconfig.get_platform().replace("-", "_").replace(".", "_")
print(python_tag, abi_tag, platform_tag)
PY
    )
  fi

  rm -rf dist
  python3 scripts/build/build_pyneat_wheel.py \
    --project-root "${REPO_ROOT}" \
    --extension "${extension_candidates[0]}" \
    --output-dir "${REPO_ROOT}/dist" \
    --version "${pyneat_package_version}" \
    --python-tag "${python_tag}" \
    --abi-tag "${abi_tag}" \
    --platform-tag "${platform_tag}"
  echo "Built wheel from the existing CMake extension:"
  ls -lh dist/*.whl
}

run_install_sanity_check() {
  echo
  echo "Running install sanity check..."
  # Use the configured GNUInstallDirs layout, not a hard-coded lib directory.
  # These checks install into isolated prefixes: reject absolute/escaping paths
  # before invoking cmake --install so the sanity check cannot write globally.
  local install_libdir=""
  install_libdir="$(sed -n 's/^CMAKE_INSTALL_LIBDIR:[^=]*=//p' "${BUILD_DIR}/CMakeCache.txt")"
  if [[ -z "${install_libdir}" || "${install_libdir}" == /* ||
        "/${install_libdir}/" == *"/../"* || "${install_libdir}" == *$'\n'* ]]; then
    echo "ERROR: install sanity check requires a relative CMAKE_INSTALL_LIBDIR inside its staging prefix." >&2
    exit 1
  fi
  # Fresh directory per run: the fixed path could hold artifacts left by a
  # previous build. Removed on success, kept on failure for inspection.
  local install_test_dir=""
  install_test_dir="$(mktemp -d "${TMPDIR:-/tmp}/sima-neat-install-test.XXXXXX")" || {
    echo "ERROR: unable to create the install sanity check directory."
    exit 1
  }
  echo "Install sanity check directory: ${install_test_dir}"
  local core_install_dir="${install_test_dir}/core"
  local dev_install_dir="${install_test_dir}/dev"
  local core_lib_dir="${core_install_dir}/${install_libdir}"
  local dev_lib_dir="${dev_install_dir}/${install_libdir}"

  cmake --install "${BUILD_DIR}" --component core --prefix "${core_install_dir}"
  cmake --install "${BUILD_DIR}" --component dev --prefix "${dev_install_dir}"

  echo "Installed core files:"
  find "${core_install_dir}" | sed 's|^|  |'
  echo "Installed dev files:"
  find "${dev_install_dir}" | sed 's|^|  |'

  local -a core_real_libs=()
  local -a core_soname_links=()
  local expected_abi=""
  expected_abi="$(sed -n 's/^set(SimaNeat_ABI_VERSION "\([0-9][0-9]*\)")$/\1/p' \
    "${BUILD_DIR}/SimaNeatConfig.cmake")"
  if [[ ! "${expected_abi}" =~ ^[1-9][0-9]*$ ]]; then
    echo
    echo "ERROR: unable to read a valid public ABI from ${BUILD_DIR}/SimaNeatConfig.cmake."
    echo "Refusing to package a library without an explicit ABI contract."
    exit 1
  fi
  mapfile -t core_real_libs < <(find "${core_lib_dir}" -maxdepth 1 -type f -name 'libsima_neat.so.*' | sort)
  mapfile -t core_soname_links < <(find "${core_lib_dir}" -maxdepth 1 -type l -name 'libsima_neat.so.*' | sort)
  if [[ "${#core_real_libs[@]}" -lt 1 ]]; then
    echo
    echo "ERROR: versioned libsima_neat shared object missing from core install tree."
    echo "Refusing to package an incomplete core .deb."
    exit 1
  fi
  if [[ ! -L "${core_lib_dir}/libsima_neat.so.${expected_abi}" ]]; then
    echo
    echo "ERROR: expected ABI ${expected_abi} SONAME link missing from core install tree."
    echo "Refusing to package a core .deb with a stale or missing public-library ABI."
    exit 1
  fi
  if [[ "${#core_soname_links[@]}" -lt 1 ]]; then
    echo
    echo "ERROR: SONAME libsima_neat.so.* symlink missing from core install tree."
    echo "Refusing to package an incomplete core .deb."
    exit 1
  fi
  if [[ -e "${core_lib_dir}/libsima_neat.so" ||
        -e "${core_lib_dir}/libsima_neat.a" ||
        -d "${core_install_dir}/include" ||
        -d "${core_lib_dir}/cmake/SimaNeat" ]]; then
    echo
    echo "ERROR: core install tree contains development files."
    echo "Refusing to package an incorrectly split core .deb."
    exit 1
  fi
  if [[ ! -L "${dev_lib_dir}/libsima_neat.so" ||
        ! -f "${dev_lib_dir}/libsima_neat.a" ||
        ! -f "${dev_install_dir}/include/neat.h" ||
        ! -f "${dev_lib_dir}/cmake/SimaNeat/SimaNeatConfig.cmake" ]]; then
    echo
    echo "ERROR: dev install tree is missing headers, CMake config, libsima_neat.so linker symlink, or libsima_neat.a."
    echo "Refusing to package an incomplete dev .deb."
    exit 1
  fi
  local dev_link_target=""
  dev_link_target="$(readlink "${dev_lib_dir}/libsima_neat.so")"
  if [[ "$(basename "${dev_link_target}")" != "libsima_neat.so.${expected_abi}" ]]; then
    echo
    echo "ERROR: dev linker symlink targets '${dev_link_target}', expected ABI ${expected_abi}."
    echo "Refusing to package mismatched core and development packages."
    exit 1
  fi
  rm -rf "${install_test_dir}"
}

build_deb_if_requested() {
  # Package only in Linux full-build mode unless explicitly disabled.
  if [[ "${OS_NAME}" == "Darwin" ]]; then
    echo
    echo "Skipping DEB packaging on macOS."
  elif [[ "${SKIP_DIST}" == "ON" ]]; then
    echo
    echo "Skipping DEB packaging (--no-dist)."
  elif [[ "${BUILD_ALL}" != "ON" ]]; then
    echo
    echo "Skipping DEB packaging (requires --all)."
  else
    echo
    echo "Building DEB packages (core + dev)..."
    # Remove stale debs so it's obvious what was generated
    rm -f ./sima-neat-*.deb ./sima-neat_*.deb
    cpack --config "${BUILD_DIR}/CPackConfig.cmake"
  fi
}

build_extras_archive_if_requested() {
  # Package extras as a relocatable tarball for user-chosen install prefixes.
  if [[ "${OS_NAME}" == "Darwin" ]]; then
    echo
    echo "Skipping extras tarball packaging on macOS."
  elif [[ "${SKIP_DIST}" == "ON" ]]; then
    echo
    echo "Skipping extras tarball packaging (--no-dist)."
  elif [[ "${BUILD_ALL}" != "ON" ]]; then
    echo
    echo "Skipping extras tarball packaging (requires --all)."
  else
    echo
    echo "Building extras tarball..."
    local stage_root
    local keep_stage_root=OFF
    if [[ -n "${SIMANEAT_EXTRAS_STAGE_ROOT:-}" ]]; then
      stage_root="${SIMANEAT_EXTRAS_STAGE_ROOT%/}/extras-stage"
      keep_stage_root=ON
    else
      stage_root="$(mktemp -d /tmp/sima-neat-extras-stage.XXXXXX)"
    fi
    local install_prefix="${stage_root}/prefix"
    local package_version="unknown"
    local core_deb
    local archive_name

    (
      trap 'if [[ "${keep_stage_root}" != "ON" ]]; then rm -rf "${stage_root}"; fi' EXIT

      rm -rf "${stage_root}"
      mkdir -p "${install_prefix}"
      cmake --install "${BUILD_DIR}" --component extras --prefix "${install_prefix}"

      # Include source-side CMake manifests so downstream jobs can inspect and
      # reason about test/tutorial layout from extras alone.
      mkdir -p \
        "${install_prefix}/share/sima-neat/tests" \
        "${install_prefix}/share/sima-neat/tutorials"
      cp -f "tests/CMakeLists.txt" "${install_prefix}/share/sima-neat/tests/CMakeLists.txt"
      cp -f "tutorials/CMakeLists.txt" "${install_prefix}/share/sima-neat/tutorials/CMakeLists.txt"

      if [[ ! -x "${install_prefix}/build.sh" ]]; then
        echo "ERROR: extras install tree is missing root build.sh." >&2
        echo "Expected layout: build.sh next to lib/ and share/." >&2
        exit 1
      fi

      if [[ ! -d "${install_prefix}/lib/sima-neat" ]] && [[ ! -d "${install_prefix}/share/sima-neat" ]]; then
        echo "ERROR: extras install tree is empty under ${install_prefix}." >&2
        exit 1
      fi

      # Keep extras version aligned with the generated core .deb version.
      core_deb="$(ls -1 ./sima-neat-*-Linux-core.deb 2>/dev/null | head -n1 || true)"
      if [[ -n "${core_deb}" ]]; then
        local core_base
        core_base="$(basename "${core_deb}")"
        if [[ "${core_base}" =~ ^sima-neat-(.+)-Linux-core\.deb$ ]]; then
          package_version="${BASH_REMATCH[1]}"
        fi
      fi

      if [[ "${package_version}" == "unknown" ]] && [[ -f "${BUILD_DIR}/CPackConfig.cmake" ]]; then
        package_version="$(sed -n 's/^[[:space:]]*set(CPACK_PACKAGE_VERSION[[:space:]]*\"\\([^\"]*\\)\").*$/\\1/p' "${BUILD_DIR}/CPackConfig.cmake" | head -n1)"
        [[ -z "${package_version}" ]] && package_version="unknown"
      fi

      archive_name="sima-neat-${package_version}-Linux-extras.tar.gz"
      rm -f "./${archive_name}"
      tar -C "${install_prefix}" -czf "./${archive_name}" .
      echo "Built extras archive: ${archive_name}"
    )

    if [[ "${keep_stage_root}" == "ON" ]]; then
      echo "Preserved extras staging directory: ${stage_root}"
    fi
  fi
}

stage_package_artifacts_to_dist() {
  if [[ "${SKIP_DIST}" == "ON" || "${BUILD_ALL}" != "ON" ]]; then
    return 0
  fi

  mkdir -p dist
  rm -f \
    dist/*.deb \
    dist/*-Linux-extras.tar.gz \
    "dist/${NEAT_PACKAGE_INSTALL_SCRIPT}" \
    dist/install_sentinel.sh \
    dist/scheduler_platform_admission.py \
    "dist/${NEAT_INSTALL_MANIFEST}" \
    dist/metadata*.json \
    dist/manifest.json \
    dist/internals-manifest.json \
    dist/resolved-deps-manifest.json

  local staged_any=OFF
  local file
  for file in ./sima-neat-*.deb ./sima-neat_*deb ./*extras.tar.gz; do
    [[ -e "${file}" ]] || continue
    mv -f "${file}" "dist/$(basename "${file}")"
    staged_any=ON
  done
  for file in "${NEAT_BACKEND_DEB_DIR}"/*.deb; do
    [[ -e "${file}" ]] || continue
    is_customer_deb "${file}" || continue
    cp -f "${file}" "dist/$(basename "${file}")"
    staged_any=ON
  done
  # The Neat Dataflow runtime DEB this build linked (its -dev package is build-time only).
  if [[ -n "${NEAT_DATAFLOW_DEB:-}" ]]; then
    cp -f "${NEAT_DATAFLOW_DEB}" "dist/$(basename "${NEAT_DATAFLOW_DEB}")"
    staged_any=ON
  fi
  if [[ "${SKIP_NEAT_LLIMA}" != "ON" ]]; then
    for file in "${NEAT_LLIMA_DEB_DIR}"/*.deb; do
      [[ -e "${file}" ]] || continue
      is_customer_deb "${file}" || continue
      cp -f "${file}" "dist/$(basename "${file}")"
      staged_any=ON
    done
  fi

  if [[ -f "${NEAT_BACKEND_DIR}/resolved_manifest.json" ]]; then
    cp "${NEAT_BACKEND_DIR}/resolved_manifest.json" dist/resolved-deps-manifest.json
  fi

  if [[ -f "tools/install_neat_framework.sh" ]]; then
    # install_neat_framework.sh runs install_sentinel.sh from its own directory.
    cp -f "tools/install_neat_framework.sh" "tools/install_sentinel.sh" \
      "tools/scheduler_platform_admission.py" dist/
    chmod +x "dist/install_neat_framework.sh" "dist/install_sentinel.sh"
    staged_any=ON
  fi

  if [[ "${staged_any}" == "ON" ]]; then
    echo
    echo "Moved package artifacts into dist/:"
    ls -lh dist/*.deb dist/*.whl dist/*extras.tar.gz dist/install_neat_framework.sh dist/install_sentinel.sh dist/manifest.json 2>/dev/null || true
  fi
}

write_dist_package_contract_manifest_fields() {
  if [[ "${SKIP_DIST}" == "ON" || "${BUILD_ALL}" != "ON" ]]; then
    return 0
  fi
  if [[ ! -d dist ]]; then
    return 0
  fi

  python3 - "${NEAT_DEPS_MANIFEST}" "dist/manifest.json" <<'PY'
import json
import sys
from pathlib import Path

source_path = Path(sys.argv[1])
target_path = Path(sys.argv[2])

source = json.loads(source_path.read_text(encoding="utf-8"))
platform_version = str(source.get("platform-version", "")).strip()
modelzoo_version = str(source.get("modelzoo-version", "")).strip() or platform_version
abi_version = str(source.get("abi-version", "")).strip()
if not platform_version:
    raise SystemExit(f"Missing or empty platform-version in {source_path}")
if not abi_version.isdigit() or int(abi_version) < 1:
    raise SystemExit(f"Missing or invalid abi-version in {source_path}")

if target_path.exists():
    target = json.loads(target_path.read_text(encoding="utf-8"))
else:
    target = {}
if not isinstance(target, dict):
    raise SystemExit(f"{target_path} must contain a JSON object")

target["platform-version"] = platform_version
target["modelzoo-version"] = modelzoo_version
target["abi-version"] = abi_version
target_path.write_text(json.dumps(target, indent=2, sort_keys=False) + "\n", encoding="utf-8")
PY

  echo "Updated dist/manifest.json platform-version, modelzoo-version, and abi-version from ${NEAT_DEPS_MANIFEST}"
}

append_dist_manifest_matches() {
  local manifest_path="$1"
  local pattern="$2"
  local -a matches=()
  local file

  while IFS= read -r file; do
    matches+=("${file}")
  done < <(find dist -maxdepth 1 -type f -name "${pattern}" | sort)

  for file in "${matches[@]}"; do
    basename "${file}" >> "${manifest_path}"
  done
}

write_install_manifest() {
  if [[ "${SKIP_DIST}" == "ON" || "${BUILD_ALL}" != "ON" ]]; then
    return 0
  fi

  local manifest_path="dist/${NEAT_INSTALL_MANIFEST}"
  if [[ ! -d dist ]]; then
    echo "ERROR: Cannot write install manifest; missing dist/." >&2
    exit 1
  fi

  {
    echo "# Generated by build.sh. The installer must only consume artifacts listed here."
    echo "# Keep this file next to ${NEAT_PACKAGE_INSTALL_SCRIPT}."
  } > "${manifest_path}"

  append_dist_manifest_matches "${manifest_path}" '*.deb'
  append_dist_manifest_matches "${manifest_path}" '*.whl'

  echo "Built install manifest: ${manifest_path}"
}

require_sima_cli_packages_build() {
  if ! command -v "${SIMA_CLI_BIN}" >/dev/null 2>&1; then
    echo "ERROR: sima-cli is required to build package metadata." >&2
    echo "Set SIMA_CLI_BIN to a sima-cli executable with packages build support if needed." >&2
    exit 1
  fi
  if ! "${SIMA_CLI_BIN}" packages build --help >/dev/null 2>&1; then
    echo "ERROR: sima-cli packages build support is required to build package metadata." >&2
    echo "Set SIMA_CLI_BIN to a sima-cli executable with packages build support if needed." >&2
    exit 1
  fi
}

sima_cli_packages_build_supports_platform_compatibility() {
  local help_text
  help_text="$("${SIMA_CLI_BIN}" packages build --help 2>/dev/null || true)"
  [[ "${help_text}" == *"--board-platform"* && "${help_text}" == *"--palette-platform"* ]]
}

read_package_compatibility_args() {
  local manifest_path="${NEAT_DEPS_MANIFEST}"
  local -n out_ref="$1"

  mapfile -t out_ref < <(python3 - "${manifest_path}" <<'PY'
import json
import sys
from pathlib import Path

manifest_path = Path(sys.argv[1])
data = json.loads(manifest_path.read_text(encoding="utf-8"))
platform_version = str(data.get("platform-version", "")).strip()
if not platform_version:
    raise SystemExit(f"Missing or empty 'platform-version' in {manifest_path}")

board_platform = f"modalix@{platform_version}"
for arg in ("--board-platform", board_platform, "--palette-platform", platform_version):
    print(arg)
PY
  )
}

collect_single_dist_artifact() {
  local pattern="$1"
  local label="$2"
  local -n out_ref="$3"
  local -a matches=()

  while IFS= read -r file; do
    matches+=("${file}")
  done < <(find dist -maxdepth 1 -type f -name "${pattern}" | sort)

  if [[ "${#matches[@]}" -ne 1 ]]; then
    echo "ERROR: Expected exactly one ${label} in dist; found ${#matches[@]}." >&2
    printf '  %s\n' "${matches[@]}" >&2 || true
    exit 1
  fi

  out_ref="${matches[0]}"
}

generate_package_metadata_if_requested() {
  if [[ "${SKIP_DIST}" == "ON" ]]; then
    echo
    echo "Skipping package metadata generation (--no-dist)."
    return 0
  fi
  if [[ "${BUILD_ALL}" != "ON" ]]; then
    echo
    echo "Skipping package metadata generation (requires --all)."
    return 0
  fi
  if [[ "${OS_NAME}" == "Darwin" ]]; then
    echo
    echo "Skipping package metadata generation on macOS."
    return 0
  fi

  echo
  echo "Building package metadata variants..."
  require_sima_cli_packages_build

  local core_deb=""
  local dev_deb=""
  local extras_tar=""
  local wheel_path=""
  collect_single_dist_artifact 'sima-neat-*-Linux-core.deb' 'NEAT core .deb' core_deb
  collect_single_dist_artifact 'sima-neat-*-Linux-dev.deb' 'NEAT dev .deb' dev_deb
  collect_single_dist_artifact '*-Linux-extras.tar.gz' 'extras tarball' extras_tar
  collect_single_dist_artifact '*.whl' 'Python wheel' wheel_path

  local install_script_path="dist/${NEAT_PACKAGE_INSTALL_SCRIPT}"
  if [[ ! -f "${install_script_path}" ]]; then
    echo "ERROR: Missing install script: ${install_script_path}" >&2
    exit 1
  fi
  if [[ ! -f "dist/${NEAT_INSTALL_MANIFEST}" ]]; then
    echo "ERROR: Missing install manifest: dist/${NEAT_INSTALL_MANIFEST}" >&2
    exit 1
  fi

  local core_deb_basename
  local package_version
  local extras_basename
  core_deb_basename="$(basename "${core_deb}")"
  package_version="${core_deb_basename#sima-neat-}"
  package_version="${package_version%-Linux-core.deb}"
  extras_basename="$(basename "${extras_tar}")"

  local -a package_compatibility_args=()
  if sima_cli_packages_build_supports_platform_compatibility; then
    read_package_compatibility_args package_compatibility_args
    echo "Using package compatibility: ${package_compatibility_args[*]}"
  else
    echo "sima-cli packages build does not support platform compatibility flags; metadata platforms will remain empty."
  fi

  rm -f dist/metadata.json dist/metadata-minimal.json dist/metadata-all.json dist/metadata-pyneat.json dist/metadata-extras.json

  "${SIMA_CLI_BIN}" packages build dist \
    --name "${NEAT_PACKAGE_NAME}" \
    --version "${package_version}" \
    --description "${NEAT_PACKAGE_DESCRIPTION}" \
    --install-script "${NEAT_PACKAGE_INSTALL_SCRIPT}" \
    --selectables "${NEAT_EXTRAS_SELECTABLE_NAME}:${extras_basename}" \
    "${package_compatibility_args[@]}"

  "${SIMA_CLI_BIN}" packages build dist \
    --name "${NEAT_PACKAGE_NAME}" \
    --version "${package_version}" \
    --description "${NEAT_PACKAGE_DESCRIPTION}" \
    --install-script "${NEAT_PACKAGE_INSTALL_SCRIPT}" \
    --exclude "${extras_basename}" \
    --variant minimal \
    "${package_compatibility_args[@]}"

  "${SIMA_CLI_BIN}" packages build dist \
    --name "${NEAT_PACKAGE_NAME}" \
    --version "${package_version}" \
    --description "${NEAT_PACKAGE_DESCRIPTION}" \
    --install-script "${NEAT_PACKAGE_INSTALL_SCRIPT}" \
    --variant all \
    "${package_compatibility_args[@]}"

  "${SIMA_CLI_BIN}" packages build dist \
    --name "${NEAT_PACKAGE_NAME}" \
    --version "${package_version}" \
    --description "PyNeat wheel for ${NEAT_PACKAGE_DESCRIPTION}" \
    --install-script ":" \
    --exclude ".deb" \
    --exclude ".tar.gz" \
    --exclude ".sh" \
    --exclude ".py" \
    --exclude ".txt" \
    --exclude ".json" \
    --download-compatible-files-only \
    --variant pyneat \
    "${package_compatibility_args[@]}"

  "${SIMA_CLI_BIN}" packages build dist \
    --name "${NEAT_PACKAGE_NAME}" \
    --version "${package_version}" \
    --description "SiMa.ai Neat extras for ${NEAT_PACKAGE_DESCRIPTION}" \
    --install-script ":" \
    --exclude ".deb" \
    --exclude ".whl" \
    --exclude ".sh" \
    --exclude ".py" \
    --exclude ".txt" \
    --exclude ".json" \
    --variant extras

  WHEEL_BASENAME="$(basename "${wheel_path}")" NEAT_BUILDINFO_JSON="${NEAT_PACKAGE_BUILDINFO_JSON}" python3 - <<'PY'
import json
import os
from pathlib import Path

metadata_path = Path("dist/metadata-pyneat.json")
metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
wheel_name = os.environ["WHEEL_BASENAME"]
buildinfo = json.loads(Path(os.environ["NEAT_BUILDINFO_JSON"]).read_text(encoding="utf-8"))
pyneat = buildinfo["compatibility"]["pyneat"]
if buildinfo.get("metadata_phase") != "final" or pyneat.get("status") != "observed":
    raise SystemExit("Wheel installation instructions require final selected-target ABI metadata")
wheel_tags = wheel_name.removesuffix(".whl").rsplit("-", 3)
if len(wheel_tags) != 4 or wheel_tags[1:3] != [f"cp{pyneat['major']}{pyneat['minor']}", pyneat["abi_tag"]]:
    raise SystemExit("Wheel tags contradict final selected-target ABI metadata")
metadata.setdefault("installation", {})["post-message"] = (
    "[bold]PyNeat wheel downloaded.[/bold]\n"
    f"The PyNeat wheel has been downloaded to this directory: {wheel_name}\n"
    f"Install it into a {pyneat['python_abi']} virtual environment with:\n"
    f"  pip install ./{wheel_name}\n\n"
    "PyNeat requires the matching Neat Library runtime packages on this system. "
    "If they are not already installed, run:\n"
    "  sima-cli neat install core\n"
)
metadata_path.write_text(json.dumps(metadata, indent=4) + "\n", encoding="utf-8")
PY

  EXTRAS_BASENAME="${extras_basename}" python3 - <<'PY'
import json
import os
from pathlib import Path

metadata_path = Path("dist/metadata-extras.json")
metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
extras_name = os.environ["EXTRAS_BASENAME"]
resources = metadata.get("resources", [])
if resources != [extras_name]:
    raise SystemExit(
        f"metadata-extras.json must contain only {extras_name!r}; got {resources!r}"
    )
metadata.setdefault("installation", {})["post-message"] = (
    "[bold]SiMa.ai Neat extras downloaded.[/bold]\n"
    f"The extras archive has been downloaded and extracted from: {extras_name}\n"
    "It contains tutorial source, prebuilt tutorial binaries, and supporting "
    "test/sample files.\n"
)
metadata_path.write_text(json.dumps(metadata, indent=4) + "\n", encoding="utf-8")
PY

  echo "Built package metadata:"
  ls -lh dist/metadata.json dist/metadata-minimal.json dist/metadata-all.json dist/metadata-pyneat.json dist/metadata-extras.json
  local -a verify_args=(--dist dist --expected-manifest "${NEAT_DEPS_MANIFEST}"
    --expected-receipt "${NEAT_BACKEND_DIR}/resolved_manifest.json"
    --expected-deb-dir "${NEAT_BACKEND_DEB_DIR}")
  if [[ "${SKIP_NEAT_LLIMA}" != "ON" ]]; then
    verify_args+=(--expected-deb-dir "${NEAT_LLIMA_DEB_DIR}")
  fi
  SIMA_CLI_BIN="${SIMA_CLI_BIN}" bash scripts/ci/verify_core_dist.sh "${verify_args[@]}"
}

print_artifact_summary() {
  # Final artifact listing for CI logs and local developer visibility.
  echo
  echo "========================================"
  echo " Build completed successfully"
  echo "========================================"
  if compgen -G "./*.deb" >/dev/null 2>&1; then
    echo "DEB artifacts:"
    ls -lh ./*.deb
  fi
  if compgen -G "./*extras.tar.gz" >/dev/null 2>&1; then
    echo "Extras tarball artifacts:"
    ls -lh ./*extras.tar.gz
  fi
  if [[ "${BUILD_PYTHON}" == "ON" ]] && compgen -G "dist/*.whl" >/dev/null 2>&1; then
    echo "Python wheel artifacts:"
    ls -lh dist/*.whl
  fi
  if compgen -G "dist/*.deb" >/dev/null 2>&1 || compgen -G "dist/*extras.tar.gz" >/dev/null 2>&1; then
    echo "Dist package artifacts:"
    ls -lh dist/*.deb dist/*extras.tar.gz 2>/dev/null || true
  fi
  if compgen -G "dist/metadata*.json" >/dev/null 2>&1; then
    echo "Package metadata:"
    ls -lh dist/metadata*.json
  fi
}

should_deploy_to_devkit() {
  [[ "${INSTALL_AFTER_BUILD}" == "ON" ]] || return 1
  [[ "${ELXR_SDK}" == "ON" ]] || return 1
  [[ -n "${DEVKIT_SYNC_DEVKIT_IP:-}" ]] || return 1
  [[ "${OS_NAME}" != "Darwin" ]] || return 1

  compgen -G "./*.deb" >/dev/null 2>&1 ||
    compgen -G "dist/*.deb" >/dev/null 2>&1 ||
    [[ "${BUILD_PYTHON}" == "ON" && -n "$(compgen -G 'dist/*.whl' || true)" ]] ||
    return 1
}

run_devkit_ssh() {
  if command -v ssh >/dev/null 2>&1; then
    ssh "$@"
    return 0
  fi
  if command -v sima-ssh >/dev/null 2>&1; then
    sima-ssh "$@"
    return 0
  fi
  echo "ERROR: ssh/sima-ssh is required for DevKit deployment in paired SDK mode." >&2
  exit 1
}

run_devkit_scp() {
  if command -v scp >/dev/null 2>&1; then
    scp "$@"
    return 0
  fi
  if command -v sima-scp >/dev/null 2>&1; then
    sima-scp "$@"
    return 0
  fi
  echo "ERROR: scp/sima-scp is required for DevKit deployment in paired SDK mode." >&2
  exit 1
}

install_artifacts_into_current_environment_if_requested() {
  [[ "${INSTALL_AFTER_BUILD}" == "ON" ]] || return 0

  if [[ "${SKIP_DIST}" == "ON" ]]; then
    echo "ERROR: --install cannot be used with --no-dist." >&2
    exit 1
  fi

  local -a staged_files=()
  collect_install_artifact_files staged_files
  local artifact_stage
  artifact_stage="$(mktemp -d "/tmp/sima-neat-install.XXXXXX")"

  local file
  for file in "${staged_files[@]}"; do
    cp "${file}" "${artifact_stage}/"
  done

  if [[ "${#staged_files[@]}" -eq 0 ]]; then
    rm -rf "${artifact_stage}"
    echo "ERROR: --install requested, but no .deb/.whl artifacts were generated." >&2
    exit 1
  fi

  echo
  echo "Installing generated artifacts into the current environment..."
  (
    cd "${artifact_stage}"
    NEAT_INSTALLER_SKIP_DEVKIT_SYNC=ON bash "${REPO_ROOT}/tools/install_neat_framework.sh"
  )
  rm -rf "${artifact_stage}"
}

deploy_artifacts_to_devkit_if_requested() {
  if ! should_deploy_to_devkit; then
    return 0
  fi

  echo
  echo "SDK/DevKit deploy context detected for --install:"
  echo "  ELXR_SDK=${ELXR_SDK}"
  echo "  SYSROOT=${SYSROOT:-<unset>}"
  echo "  DEVKIT_SYNC_DEVKIT_IP=${DEVKIT_SYNC_DEVKIT_IP}"

  local ssh_target="${DEVKIT_DEPLOY_USER}@${DEVKIT_SYNC_DEVKIT_IP}"
  if ! run_devkit_ssh -o ConnectTimeout=5 "${ssh_target}" "true" >/dev/null 2>&1; then
    echo "ERROR: Paired DevKit ${ssh_target} is not reachable over SSH." >&2
    echo "Fix network/pairing, or unset DEVKIT_SYNC_DEVKIT_IP to run SDK-only installs." >&2
    exit 1
  fi

  local remote_dir="/tmp/sima-neat-build-$(date +%Y%m%d-%H%M%S)"
  local -a deploy_files=()
  collect_install_artifact_files deploy_files
  local installer_path="${REPO_ROOT}/tools/install_neat_framework.sh"
  local sentinel_installer_path="${REPO_ROOT}/tools/install_sentinel.sh"
  local installer_basename
  installer_basename="$(basename "${installer_path}")"

  if [[ "${#deploy_files[@]}" -eq 0 ]]; then
    echo "No deployable .deb or .whl artifacts found."
    return 0
  fi
  deploy_files+=("${installer_path}" "${sentinel_installer_path}" \
    "${REPO_ROOT}/tools/scheduler_platform_admission.py")

  echo
  echo "Deploying artifacts to ${ssh_target}:${remote_dir}"
  run_devkit_ssh "${ssh_target}" "mkdir -p '${remote_dir}'"
  run_devkit_scp "${deploy_files[@]}" "${ssh_target}:${remote_dir}/"

  local remote_install_cmd
  remote_install_cmd="set -euo pipefail
remote_dir=$(printf '%q' "${remote_dir}")
installer_name=$(printf '%q' "${installer_basename}")
cleanup_remote_artifacts() {
  rm -rf \"\${remote_dir}\"
}
trap cleanup_remote_artifacts EXIT
chmod +x \"\${remote_dir}/\${installer_name}\"
cd \"\${remote_dir}\"
NEAT_INSTALLER_SKIP_DEVKIT_SYNC=ON bash \"./\${installer_name}\" --local"

  run_devkit_ssh -t "${ssh_target}" "bash -lc $(printf '%q' "${remote_install_cmd}")"

  echo
  echo "DevKit deployment completed successfully."
  echo "Remote artifact directory cleaned: ${remote_dir}"
}

main() {
  # High-level pipeline:
  # Resolve local dependencies once: Kernels -> Runner -> Core -> one install.
  parse_args "$@"
  maybe_reexec_from_shadow "$@"
  select_and_normalize_local_artifact_paths
  validate_build_mode_combinations
  apply_sanitizer_build_profile
  detect_elxr_sdk
  # SDK builds install LLiMa into the sysroot by default; --no-llima opts out.
  if [[ "${ELXR_SDK}" == "ON" && "${DOCS_ONLY}" != "ON" &&
        "${INSTALL_DEPS_ONLY}" != "ON" && "${SKIP_NEAT_LLIMA}" != "ON" ]]; then
    INSTALL_NEAT_LLIMA=ON
  fi
  select_system_deps
  install_system_deps
  ensure_node22_for_docs
  activate_elxr_build_env_if_needed
  prepare_scheduler_sdk
  ensure_core_yaml_sdk_deps
  detect_elxr_host_python

  if [[ "${INSTALL_DEPS_ONLY}" == "ON" ]]; then
    ensure_dependency_headers
  fi

  if [[ "${INSTALL_DEPS_ONLY}" != "ON" && "${DOCS_ONLY}" != "ON" ]]; then
    detect_build_jobs
    local -a dependency_args=()
    [[ "${DO_CLEAN}" == "ON" ]] && dependency_args+=(--clean)
    [[ "${BUILD_TESTS}" == "ON" ]] && dependency_args+=(--client-test-support)
    python3 tools/build_dependencies.py prepare --core "${REPO_ROOT}" \
      --output "${NEAT_BACKEND_DIR}" --jobs "${BUILD_JOBS}" "${dependency_args[@]}"
    record_dataflow_receipt
  fi
  if [[ "${OS_NAME}" != "Darwin" && "${INSTALL_NEAT_LLIMA}" == "ON" ]]; then
    ensure_neat_llima
  fi
  detect_elxr_target_python

  if [[ "${INSTALL_DEPS_ONLY}" == "ON" ]]; then
    echo
    echo "System dependencies and dependency headers installed. Exiting due to --install-deps-only."
    exit 0
  fi

  detect_build_jobs
  configure_fuzz_toolchain_if_needed
  if [[ "${DOCS_ONLY}" == "ON" ]]; then
    SIMANEAT_SCCACHE_ACTIVE=OFF
  else
    simaneat_configure_sccache "${REPO_ROOT}"
  fi
  generate_platform_version_artifacts
  print_build_config
  clean_build_dir_if_requested
  write_resolved_dependencies_manifest
  # CMake needs the install source path at configure time. This first document
  # is provisional: never infer a target ABI from the Python running this script.
  generate_package_buildinfo_json provisional
  configure_cmake
  ensure_fixture_python_dependencies
  build_docs_only_if_requested
  build_targets
  # Mandatory refresh from this configured build and its actual extension before
  # normal-build install, packaging or compatibility-document consumers.
  # The separate docs-only path exits earlier and may retain provisional data.
  generate_package_buildinfo_json final
  copy_test_images
  build_docs_if_requested
  run_install_sanity_check
  build_deb_if_requested
  build_extras_archive_if_requested
  # The wheel backend reconfigures the shared CMake tree for its staging path,
  # so all other CMake/CPack consumers must finish before this step.
  build_python_wheel_if_requested
  stage_package_artifacts_to_dist
  write_dist_package_contract_manifest_fields
  write_install_manifest
  generate_package_metadata_if_requested
  if [[ "${SKIP_DIST}" != "ON" && "${BUILD_ALL}" == "ON" ]]; then
    local scheduler_policy
    scheduler_policy="$(python3 tools/build_dependencies.py sdk-policy --core "${REPO_ROOT}")"
    python3 tools/ci/scheduler_sdk_policy.py --policy-json "${scheduler_policy}" \
      --output dist/scheduler-sdk-policy.json
  fi
  print_artifact_summary
  install_artifacts_into_current_environment_if_requested
  deploy_artifacts_to_devkit_if_requested
  simaneat_show_sccache_stats
}

main "$@"
