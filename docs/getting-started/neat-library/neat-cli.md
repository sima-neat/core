---
title: Neat CLI
description: Use the neat command to inspect and update an installed Neat environment
sidebar_position: 5
---

The installed library provides the `neat` environment command. Run it from either
the SDK or DevKit to see installed component versions, installed `sima-cli`
playbooks, and whether newer artifacts are available.

In the SDK, the status output also includes Insight host-port mappings from
`$HOME/.insight-config/neat-port-map.json`.

Missing PyNeat or Insight installations do not prevent status reporting. On a
DevKit, status checks whether PyNeat imports in the selected Python environment.
Each status call that checks the import starts Python and imports PyNeat, so do
not poll `neat` or `neat --json` in a tight loop.
When package metadata is readable, text output shows its version even if
the import fails (`import failed` with a short reason) or exceeds the 15-second
probe deadline (`import timed out`).
A cached SDK wheel or a pip-only PyNeat probe can report a version without
verifying the import. Insight and PCIe status read package metadata without
importing native modules. Failed Python package version queries write a
diagnostic to standard error.

Split installations report `simaai-runner` and `simaai-scheduler`. On the DevKit, versions come
from the installed package database; in the SDK, they come from the cached DEB control metadata.
Legacy `neat-runtime` and `neat-gst-plugins` rows remain visible when those packages are present
or no split component is detected. JSON adds `components.runner` and `components.scheduler`
while preserving the legacy `runtime` and `gstPlugins` keys; absent versions remain `null`.

<ShellCommand prompt="sdk|devkit">
neat
</ShellCommand>

Example output from a legacy installation:

```text
Neat Environment
  Mode               Palette SDK
  Sysroot            /opt/toolchain/aarch64/modalix
  Update check       online

Components
  Neat core              %%release.core%% channel=release latest=%%release.core%%
  PyNeat                 %%release.core%% import not verified
  neat-runtime           %%release.core%%
  neat-gst-plugins       %%release.core%%
  neat-insight           %%release.insight%% channel=release status=Running venv=/opt/neat-insight/venv
  Model Compiler         %%release.model_compiler%% run activate-model-compiler to activate

Exposed Ports
  Insight Web UI     https://10.0.0.22:9900

  Name               Protocol Host Port (Start) Host Port (End)
  ------------------ -------- ----------------- ---------------
  mainUI             tcp      9900              -
  metadataUDP        udp      9100              9179
  rtsp.tcp           tcp      8554              -
  videoUDP           udp      9000              9079
  videoUI            tcp      8081              -
  webRTC             udp      40000             40199
  webSSH             tcp      8022              -
```

## JSON Output

For automation and tool integrations, use JSON output:

<ShellCommand prompt="sdk|devkit">
neat --json
</ShellCommand>

The `sima.neat.status.v1` schema identifier is unchanged. For SDK and DevKit
status, `components.pyneat` and `components.insight` use `versionState` to
distinguish `installed`, `missing`, and `unknown` (unreadable version).
For PyNeat, `importFailed` and `importTimedOut` keep `version` set to `null`
and report the package version separately in `metadataVersion`. This field does
not indicate a usable installation. With `metadataOnly`, `version` comes
from package metadata and the import was not checked. Use `versionState` to
tell whether the import succeeded. Unavailable versions are `null`.
For Core and Insight, `updateAvailable` is `null` when either tag is unavailable.
For Insight, `venv` is `null` if the directory does not exist.

## Update Installed Components

To update the Neat Library runtime, `neat-insight`, and installed `sima-cli`
playbooks, run:

<ShellCommand prompt="sdk|devkit">
neat update
</ShellCommand>

If Insight is missing, the plan shows an install with its target and channel.
Insight uses `--channel` if supplied, its installed channel if known, or
`main` otherwise, shown as `channel=main (assumed)`. This fallback does not
follow the Core channel.

The update plan compares tags on its own terms. For a Core or Insight
installation without a tag, it offers the latest build of the channel it shows,
unless `--tag` names another build, even though status reports no update for
that component. The update runs only after you confirm it or pass `--yes`.

Use `--offline` and `--json` only with status. Use `--yes` (or `-y`),
`--channel`, `--tag`, and component selectors only with update. Use at most
one of `--core-only` and `--insight-only`. A `--tag` other than `latest`
requires one of the selectors.

To update only the Neat Library runtime, without inspecting or updating Insight
or playbooks, run:

<ShellCommand prompt="sdk|devkit">
neat update --core-only
</ShellCommand>

## Next Step

Continue to [Compile a Model](/compile-a-model/) to prepare a model for Modalix —
this runs in the SDK and needs no DevKit. To run a full application on hardware,
see [Hello Neat!](/develop-apps/hello-neat/minimal/), which requires a paired
DevKit.

## PCIe host and card status

The `sima-pcie-host` package also installs `neat` on Ubuntu. Run `neat` or `neat --json` to read installed host packages, PyNeatPCIe, and the board and installed software on each SiMa PCIe card. Cards are listed by PCI address and interface. A PCI address describes the current attachment, not a permanent board serial number.

```bash
neat
neat --json
neat --offline
```

Card queries use the provisioned `10.0.N.1` host interface and `10.0.N.2` card address, matching `pcie-setup.sh`. Configure network access and trusted SSH keys first. The command does not configure interfaces, enroll host keys, prompt for passwords, use sudo on cards, or modify packages. Missing interfaces, nonstandard addresses, SSH failures, and unavailable software are reported per card; reachable cards still report their versions.

`NEAT_PCIE_SSH_USER` selects the card SSH user (default `sima`). `NEAT_PCIE_SSH_KEY` selects a private key (default `~/.ssh/sima_neat_pcie_ed25519`); existing SSH configuration and agent authentication remain available. `--offline` skips Internet update checks but still reads attached cards over local SSH. PCIe host status skips artifact update checks; use `sima-cli neat install core/pciehost/<distro>/<arch>@<ref>` to update the host package. `neat update` does not update PCIe cards.

JSON retains `sima.neat.status.v1` and adds `components.pcieHost`, `components.pcieScheduler`, `components.pyneatpcie`, and `pcie`. The `pcie` object contains host software, a `cards` array with PCI address, interfaces, address, state, software and error fields, and topology errors. Missing remote software is `null`, not an inferred installed version.

PyNeat and PyNeatPCIe status lists each detected installation with its version and virtual environment path. Separate environments are reported as multiple environments, not a version conflict. For packages outside a virtual environment, the output shows the package directory instead. Status reads package metadata without importing native modules.

Each Python entry in JSON adds an `installations` array. Each record contains `version`, `environment`, and `path` (the package directory). `environment` is `null` outside a virtual environment. The summary `version` is `null` when installed versions differ; multiple installations alone do not set `error`. Symlinked paths to the same installation are listed once.
