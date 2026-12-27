# Core SDK and DevKit dependency admission

Core uses `scheduler: snap` to select the published current-branch Scheduler,
and retries only when the branch index confirms the branch is unpublished.
If the manifest pins `elxr_version`, Scheduler and LLiMa use the platform's
prep branch for retries. Otherwise they retry `develop`. Scheduler's
verified publication owns the exact Runner, Kernels and Codecs cohort; Core does
not select independent latest versions of those providers. LLiMa uses its own snap
selection and must declare matching firmware, platform and SDK channel.

The selected Scheduler receipt supplies the SDK firmware and exact sysroot. An
explicit `sdk.sysroot-version` supports an official release such as B2499 / 3.0.0.
If Core pins firmware, the Scheduler receipt must match it.

`prepare_scheduler_sdk.sh` validates the active target firmware and exact
Palette/base-files versions. Matching target overlays are accepted even when the
container's original SDK label is older. Official releases reuse the active
sysroot. Daily/pre-release builds also reuse a matching active sysroot, including
the image-provided sysroot, and still run SDK verification. `--update-sysroot`
updates daily/pre-release targets only when their exact revision differs.
Scheduler compares the observed `build_platform` with its own and Runner's build
records, without downloading platform DEBs. Core records that identity, refreshes
validation after compilation, and checks the final configured sysroot and target.
Old producers missing this record must be rebuilt in Runner → Scheduler → Core
order. NEAT dependency package integrity and target qualification remain separate.

Core already uses the shared `.github` Modalix resolver and Vulcan build on
`main`. The resolver reads the selected Scheduler policy artifact and chooses the
compatible physical firmware separately from the SDK identity. Each DevKit
verifies `devkit_firmware` before installation, with fallback disabled. Existing
capability-aware sharding and 16 GB GenAI admission remain in force. The PCIe
host test requires the card to report that same `devkit_firmware`, not only the
platform version, so update the card before moving Core to a new build.
