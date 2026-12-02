---
title: Build
description: Build SiMa.ai Neat from source with build.sh
sidebar_position: 1
slug: /develop-apps/contribute/build
---

# Build Neat

This guide covers source builds of Neat.
For prebuilt package installation, see [Neat Library](/getting-started/neat-library/).

`build.sh` is the supported build entry point. It handles dependency checks, optional deps sync, CMake configure/build, optional docs generation, install sanity checks, and packaging.

## Build Environments

`build.sh` automatically detects the active environment:

- Modalix DevKit native environment
- Palette SDK environment (cross-compilation)

You can run the same `build.sh` commands in either environment.

### Cross Compilation Prerequisites

Use the Palette SDK for cross-compilation. Follow [Install the SDK](/getting-started/dev-environment/install-the-environment/) to set it up on a supported Ubuntu, Windows/WSL, or macOS host, then open its shell:

```bash
sima-cli sdk neat
```

The SDK includes the toolchain and `sima-cli`. Core's `build.sh` prepares the matching Scheduler and LLiMa dependencies; see [Local dependencies](/develop-apps/contribute/build-test/local-dependencies/). In a paired SDK, `./build.sh --install` also deploys matching artifacts to the DevKit. Native DevKit builds do not require the SDK.

## Build Options

Supported `build.sh` options:

- `--dev-only`: Build only the core library and headers (default).
- `--all`: Build library + tests + tutorials + Python wheel; enables docs and deps.
- `--python`: Build Python bindings (`pyneat`) in addition to selected targets.
- `--install-neat-internals`, `--install-deps`: Download and install deps artifacts before build.
- `--doc`: Build docs only.
- `--install`: After build/package, install generated artifacts into the current environment. In paired Palette SDK mode, this also deploys and installs matching artifacts on the paired DevKit.
- `--no-dist`: Skip distribution packaging.
- `--clean`: Remove `build/` before configuring.
- `--no-doc`: Skip docs build (even with `--all`).
- `--no-node`: Skip Node.js install (docs build may fail if Node is missing).
- `--install-deps-only`: Install system dependencies and dependency headers, then exit.

## Compiler Cache

`build.sh` enables `sccache` automatically, and its cache remains available
after `--clean`. Local builds use a user-local disk cache. Vulcan gives
`develop` and `main` separate protected caches; a feature branch seeds an
isolated writable cache from its closest protected base and keeps it until the
branch is deleted.

See the [Neat sccache Cheatsheet](/develop-apps/contribute/sccache) for local
controls, cloud access rules, cache namespaces, statistics, verification, and
troubleshooting.

## Typical Builds

Core library only (default):

```bash
./build.sh
```

Full build (library, tests, tutorials, docs, wheel, packaging):

```bash
./build.sh --all
```

Core library + Python bindings:

```bash
./build.sh --dev-only --python
```

Docs only:

This command also works on macOS.

```bash
./build.sh --doc
```

The docs build generates the Insight API reference from the OpenAPI specification
downloaded by autodoc at
`build/autodoc/insight/neat_insight/openapi.json`. For local development, you can
override that default with `INSIGHT_OPENAPI_SPEC`:

```bash
INSIGHT_OPENAPI_SPEC=../insight/neat_insight/openapi.json ./build.sh --doc
```

Relative override paths are resolved from the Core repository root and converted
to absolute paths before the Docusaurus generator runs. If the selected file does
not exist, the Insight API generation step is skipped and the path is reported.

Clean full build:

```bash
./build.sh --all --clean
```

Install dependencies without building core:

```bash
./build.sh --install-deps-only
```

## Outputs

- Build tree: `build/`
- Docusaurus site output (when docs build runs): `website/build/`
- Install sanity-check prefix: a unique temporary directory (`${TMPDIR:-/tmp}/sima-neat-install-test.XXXXXX`) printed during the build; removed on success, kept on failure for inspection.
- Neat package artifacts (`*.deb`) are generated on Linux full builds unless `--no-dist` is used.
- Extras package (`*extras.tar.gz`) is generated on Linux full builds unless `--no-dist` is used.
- Python wheel (`dist/*.whl`) is generated when Python build is enabled.

The Python wheel packages the `_pyneat_core` extension produced by the main
CMake build. Wheel creation does not configure or compile a second CMake tree,
so the library, DEBs, extras archive, and wheel share one compilation.

## CMake Options

`build.sh` passes the options below to CMake. Set them yourself only when you
configure CMake directly. The top-level `CMakeLists.txt` is the source of truth
for option names and defaults.

| Option | CMake default | Turned on by `build.sh` | Effect |
|--------|---------|---------|--------|
| `SIMANEAT_BUILD_TESTS` | `ON` | `--all`, `--install`, `--fuzz` | Build the test targets. |
| `SIMANEAT_BUILD_TUTORIALS` | `ON` | `--all`, `--install`, `--fuzz` | Build the tutorial applications. |
| `SIMANEAT_BUILD_PYTHON` | `OFF` | `--python`, `--all`, `--install`, `--fuzz` | Build the `pyneat` nanobind module. |
| `SIMANEAT_BUILD_DOCS` | `OFF` | `--doc`, `--all`, `--install` | Configure the documentation targets. |
| `SIMANEAT_STRICT_WARNINGS` | `OFF` | `SIMANEAT_STRICT_WARNINGS=ON` | Enable strict compiler warnings and treat them as errors. `build.sh` reads this environment variable. |
| `SIMA_ENABLE_ASAN`, `SIMA_ENABLE_UBSAN` | `OFF` | `--asan-ubsan` | Enable AddressSanitizer and UndefinedBehaviorSanitizer instrumentation. |
| `SIMA_ENABLE_TSAN` | `OFF` | `--tsan` | Enable ThreadSanitizer instrumentation. |
| `FUZZING` | `OFF` | `--fuzz` | Build the fuzzing harnesses and corpus runners. |
| `SIMA_WITH_OPENCV` | `ON` | Not passed | Enable the OpenCV convenience APIs. |

`build.sh` passes every option in the table except `SIMA_WITH_OPENCV`. Without
those flags it passes `OFF`, so `./build.sh` builds no tests, tutorials, or
Python bindings, while a plain `cmake` configure builds tests and tutorials but
not the Python bindings. The sanitizer flags also turn tutorials off.

There is no CMake toolchain file. For Modalix cross-compilation in the Palette
SDK, `build.sh` points CMake at the SDK sysroot; use `build.sh` for those builds.

To list the cache variables of a configured build tree:

```bash
cmake -L -B build       # list all cache variables
cmake -LA -B build      # include advanced
```

Core inherits firmware and the exact sysroot from the selected Scheduler package receipt; it does not declare firmware separately. The receipt must match Core’s platform and SDK channel. CI retains that policy with the build artifacts and uses it to select the exact DevKit without fallback. Before installing LLiMa, Core checks its published firmware, platform and SDK channel against Scheduler and verifies the selected DEBs against the same publication. LLiMa does not publish an exact sysroot receipt, so this check establishes declared firmware compatibility, not identical sysroot inventories. For local `--llima PATH` builds, provide the root LLiMa distribution containing the core/dev/cli DEBs, `llima-package-manifest.json` and `metadata.json`. Missing or conflicting evidence stops the build. Rebuild and publish Kernels → Runner → Scheduler, and matching LLiMa, before rebuilding Core.
