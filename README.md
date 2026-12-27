# SiMa NEAT Framework

[![Vulcan CI](https://github.com/sima-neat/core/actions/workflows/vulcan-ci.yml/badge.svg)](https://github.com/sima-neat/core/actions/workflows/vulcan-ci.yml)
![SDK](https://img.shields.io/badge/SDK-2.0-green)
![Language](https://img.shields.io/badge/C%2B%2B-20-informational)

SiMa NEAT is a C++20 library for building, validating, running, and debugging GStreamer pipelines with a typed, composable API.

It helps teams ship production media/ML pipelines with reproducible pipeline generation, strong diagnostics, and clean C++ integration.

<img src="docs/images/concepts.jpg" alt="NEAT concepts diagram" width="80%" />

## Programming Model

NEAT is built around three core concepts:

- `Model`: loads a compiled model archive (`.tar.gz`) and exposes reusable `Graph`
  fragments (`preprocess`, `inference`, `postprocess`, or the full model route).
- `Graph` + `Run`: composes typed `Node`, `Model`, and reusable `Graph` fragments into
  a deterministic pipeline, then executes it in `Sync` or `Async` mode via push/pull APIs.
- `Tensor` + `Sample`: `Tensor` is the typed data container (dtype/layout/shape/device/storage), while `Sample` wraps tensors with stream metadata (timestamps, caps, routing info, bundles).

Typical flow:

1. Build a `Model` from a compiled `.tar.gz` model archive.
2. Add model routes, reusable fragments, and optional custom nodes to a `Graph`.
3. Use `run(...)` for one-shot execution, or `build(...)` to get a reusable `Run` for `push()/pull()`.

```cpp
#include <neat.h>

simaai::neat::Model model("resnet_50.tar.gz");

simaai::neat::Graph graph;
graph.add(simaai::neat::nodes::Input());
graph.add(model);
graph.add(simaai::neat::nodes::Output());

auto out = graph.run(simaai::neat::TensorList{input_tensor});
```

Measure your workload and, optionally, collect board telemetry in a separate
window around it. Include `<iostream>` for `std::cout` in addition to `<neat.h>`:

```cpp
const simaai::neat::TensorList inputs{input_tensor};
auto run = graph.build(inputs);

simaai::neat::TelemetryMonitor telemetry_monitor;
telemetry_monitor.start();
auto scope = run.start_measurement();
(void)run.run(inputs, 5000);
auto report = scope.stop();
auto telemetry = telemetry_monitor.stop();
std::cout << report.to_text() << telemetry;
```

With the default measurement options, `scope.stop()` returns a `MeasureReport`
with throughput, end-to-end latency, and counters. Board power, temperatures,
CPU usage, and memory come from the separate `Telemetry` result, not from the
report's legacy power section. Sentinel samples the board every 2 seconds, so a
short workload may finish without a sample. Check `telemetry.status` and measure
a longer workload if the window was too short.

## Build NEAT

For source builds, use `build.sh`:

```bash
./build.sh
```

Common build modes:

```bash
./build.sh --all           # library + samples + tests + docs
./build.sh --doc           # docs only
./build.sh --all --clean   # clean full build
```

Build output is generated under `build/`.

## Python Bindings (`pyneat`)

This repository now includes a production-oriented Python binding layer powered by `nanobind`.

Key points:

- Python package source lives under `python/`.
- Extension module is `pyneat._pyneat_core`.
- High-level Python wrappers provide ergonomic APIs on top of the C++ layer.
- NumPy/PyTorch interop is supported through DLPack (`Tensor.from_numpy`, `Tensor.to_numpy`, `Tensor.from_torch`, `Tensor.to_torch`).

Build/install from source:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install .
```

Run Python tests:

```bash
python -m pip install -e .[dev]
pytest -q
```

## Install

If you are installing from release artifacts for C++ development, install the Neat `.deb` packages and extract prebuilt examples, tutorials from `.tar.gz`:

```bash
sudo apt install ./sima-neat-*.deb
mkdir -p "${HOME}/sima-neat-extras"
tar -xzf ./sima-neat-*-Linux-extras.tar.gz -C "${HOME}/sima-neat-extras"
```

## Documentation

Full documentation, guides, and API references are published [here](https://developer.sima.ai/software).
Contributor and agent quality guidance is documented in `AGENTS.md` at the repository root.

### Build related repositories together

From the Core checkout, `./build.sh --all --install` delegates dependency
preparation to Scheduler, then builds Core against the installed Scheduler
frontend. Scheduler prepares the matching Kernels, Runner and Codecs providers.
Local source and package selections support mixed-source development; CI uses
`tools/ci/acquire_scheduler.py` for explicit published dependency acquisition.
See `docs/develop-apps/contribute/build-test/local-dependencies.md` for details.
Use `./build.sh --doc` to generate documentation without runtime providers.
