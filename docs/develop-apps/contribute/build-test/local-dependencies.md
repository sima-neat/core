# Build Core with its Scheduler and LLiMa dependencies

Core builds against two dependencies: Scheduler and LLiMa. Run `build.sh` from
your Core checkout in the Palette SDK:

```bash
./build.sh --all --no-doc
```

By default, `build.sh`:

1. Downloads the published Scheduler set and the LLiMa packages from Vulcan.
2. Unpacks the Scheduler set into the checkout's `deps/` folder and installs
   LLiMa into the SDK sysroot.
3. Builds Core.

`build.sh` does not install the Scheduler set into the SDK sysroot, so several
Core checkouts can build against different Scheduler sets in one SDK container
at the same time. They share the sysroot's LLiMa: `build.sh` skips the LLiMa
install when the sysroot already holds the same packages.

## Match the SDK sysroot to the Scheduler set

Each Scheduler set records the sysroot version it was built for. `build.sh`
compares it with `sysroot status` and prints a warning with the exact
`sysroot update` command when they differ. To update the sysroot as part of the
build, pass `--update-sysroot`:

```bash
./build.sh --all --no-doc --update-sysroot
```

This runs `sudo sysroot update <version>` with the platform packages Core
compiles against. CI always passes it.

## Use local Scheduler or LLiMa packages

To build Core against your own Scheduler or LLiMa build, pass its DEB folder:

```bash
./build.sh --scheduler ../scheduler-debs --llima ../llima/dist/debs
```

Either option can be used alone when your build uses the same Runner build as the
published version of the other dependency, which `build.sh` still downloads. The
given Scheduler set replaces the published one in this checkout's `deps/`
folder, and the given LLiMa packages replace the LLiMa in the SDK sysroot.

The Scheduler folder holds the complete set that Scheduler was built with:

- `simaai-scheduler`
- the `simaai-runner` and `simaai-kernels-dev` packages it was built against
- the matching `simaai-kernels-firmware` package for EV-enabled builds
- the `neat-codecs` and `neat-codecs-dev` pair when Scheduler uses Codecs
- optionally `simaai-runtime` and, for test builds, `simaai-scheduler-client-test-dev`

Core does not select Kernels, Runner or Codecs. To test a change in one of them,
build Scheduler against it using Scheduler's build guide, put the resulting
packages in one folder, and pass that folder with `--scheduler`. Scheduler's
coordinator checks that the packages belong together and stops the build if they
do not.

LLiMa and the Scheduler set must use the same Runner build: `sima-lmm-core` and
`simaai-scheduler` each require one exact `simaai-runner` version. `build.sh`
compares the Runner version recorded in LLiMa's `resolved-dependencies.lock.json`
with the `simaai-runner` package in the selected Scheduler set and stops before
installing LLiMa when they differ. LLiMa packages built without this file are not
compared. A Scheduler set built on its own Runner build therefore also needs a
LLiMa built on that Runner build, passed with `--llima`, or `--no-llima`.

`build.sh` stops with an error when a `NEAT_KERNELS_*`, `NEAT_RUNNER_*`,
`NEAT_SCHEDULER_*` or `NEAT_CODECS_*` source or package variable is set. Use
`--no-llima` to build without LLiMa.

## Platform dependencies

Build Kernels, Runner, Scheduler and Core with the same Platform 3.0 SDK/toolchain. Set
`CMAKE_TOOLCHAIN_FILE` when selecting a nondefault toolchain. Kernels and Runner
receipts must agree on target/compiler, kernel contracts and consumed build
configuration. The canonical package workflow also requires the exact consumed
Kernels payload identity. Rebuild the Runner package against the selected SDK
after a Kernels package change, even when Runner source does not change. Core
then relinks against the matching Scheduler client implementation; Scheduler
consumes the lower numerical packages.
Core's source-first DEBs pin the selected Scheduler and numerical SDK versions.
Runner pins Kernels; Scheduler pins Runner, Kernels and its enabled codec backend.
Test-enabled Core builds also require Scheduler's separate
`simaai-scheduler-client-test-dev` package from that exact producer, in the
same Scheduler folder. The coordinator checks its production receipt, source, payload and archive before
exposing the test-only CMake component. Runtime-only builds do not require it.
The build composes metadata-only `simaai-runtime` compatibility with exact Runner
and Scheduler dependencies. Canonical packages own their files once; Runner alone
owns the existing loader configuration. Always
install the complete matching distribution rather than replacing one package.

### Migrating GStreamer header ownership

The Core `0.6.0` moves ownership to Scheduler for
`/usr/include/gst/SimaaiGstErrors.h`. The include path remains unchanged. Core
no longer carries its own implementation or installs that file; consumers use
the installed Scheduler headers and `SimaScheduler::Headers` target.

Upgrade Core and Scheduler together using the complete matching distribution.
Scheduler declares the header transfer for the 0.6.0 package lineage
without marking corrected Core 0.6.0 packages incompatible. Before APT changes
files, the installer uses Scheduler's authenticated ownership check: the former
owner must be replaced in the same package set with that file removed, or be
covered by an explicitly declared and approved retirement. Duplicate incoming
owners and unrelated ownership conflicts are rejected.

On Platform 3.0, the complete split cohort also retires the monolithic
`neat-runtime`, `neat-gst-plugins`, and `neat-internals-dev` 0.4, 0.5, and
0.6.0 package lines, including development builds. Retirement requires matching
bounded `Breaks` and `Replaces` declarations from the incoming owners; versions
at or above `0.6.1~` are not covered. This does not authorize unrelated package
removal or claim compatibility with the retired APIs. Scheduler declares the
runtime/plugin file transfers; the complete runtime still requires the matching
Runner execution dependency. Installing Runner alone does not retire the
monolithic 0.6.0 packages.

EV-enabled Modalix distributions require the matching `simaai-kernels-firmware`
package selected by Scheduler. Missing or mismatched firmware fails admission.
Replacing an older `neat-ev74-firmware` package requires that exact selected
firmware package to declare version-matched `Replaces` and `Breaks` or `Conflicts`;
the normal transaction and removal checks still apply.
Firmware activation uses only the unique incoming package that delivers the
activation helper. The installed package identity, helper ownership, executable
mode, and bytes must match that selected package. A selected but mismatched helper
fails installation. For distributions that do not require EV74 firmware, a missing
helper leaves existing firmware unchanged. The installer never uses a helper
left by an earlier installation.

If installation on the DevKit was interrupted, rerun the complete verified distribution. The
installer can recover incomplete packages only when they belong to that incoming
package set and match its architectures. Recovery must install the exact selected
versions without changing unrelated packages. It can remove only configured,
unheld predecessor packages whose retirement is explicitly declared by the
incoming cohort and approved by the existing removal checks. Recovery first
completes the admitted transition, checks package state, then reinstalls every
selected package with removals disabled. Installation succeeds only after this
final reinstall. An unrelated broken package database still requires separate
repair; the installer does not
perform a general APT repair or guarantee rollback.

Do not install the Scheduler DEB alone over an existing Core development package,
use `--force-overwrite`, or delete dpkg-owned files. A standalone Scheduler test
image does not need Core installed; an existing Core installation needs the
coordinated upgrade.

## Incremental builds and installation

Each build refreshes the selected Scheduler set in `deps/scheduler/` and stages
its packages in `deps/backend/`. CMake builds Core incrementally; `--clean` also
removes Core's build.

Before linking, Scheduler's dependency coordinator verifies installed kernel
headers against their receipt and checks Runner's consumed contract and
Scheduler's exact Runner input. Before staging deployment
packages, it verifies each Debian package's `/usr` payload matches the selected
installed tree. Old Internals packages are not selected or downloaded.

Core consumes the installed `SimaScheduler` client component, not sibling source
includes or lower development interfaces. Lower runtime identities remain in the
validated dependency closure.
The generated dependency selection is recorded in `build/resolved_manifest.json`
and `build/buildinfo.json`. Only a complete build reaches final installation;
this is not a transactional rollback guarantee for SDK or device installation.

Package build info is provisional before CMake configuration. After compilation,
`build.sh` refreshes it from that build's CMake cache, configured compiler, target
Python headers and built extension, before install checks or packaging. Target
Python ABI flags must agree with the extension suffix; the host Python version
is not used. Python-disabled builds record that profile without a Python ABI.

`compatibility.host_sdk` describes the build host's observed SDK release;
`compatibility.target_sdk` describes the selected sysroot and compiler. A missing
target SDK release remains unavailable, even when the host has an SDK release.
The manifest's platform version is a separate compatibility requirement, not a
replacement for an unobserved SDK version. `ELXR_SDK_RELEASE_FILE` selects the
host release file. `NEAT_TARGET_SDK_RELEASE_FILE` can explicitly supply the target
release file, but must agree with a release file in the selected sysroot.
`NEAT_BUILDINFO_TOOLCHAIN` preserves an explicit display label alongside, not in
place of, the configured compiler identity.

The metadata check rejects conflicting compile sysroots, headers and extension
ABI tags. Separate compile/link sysroots and additional CMake compiler
argument/target/toolchain contexts are not supported by this metadata path;
it fails rather than reporting an unverified target identity. Marker-qualified
NumPy requirements are retained verbatim from `pyproject.toml`, not reduced to
one unconditional minimum.

The source record uses the actual checkout commit and dirty status. It records
tracked changes and nonignored untracked file/symlink identities separately;
ignored build products are not a source snapshot. The metadata output itself is
excluded from the untracked-content digest to avoid self-reference. A dirty local
candidate is not identified as a clean published artifact.

For header-only dependency preparation, `--install-deps-only` uses the
`--scheduler` folder or downloads the published set. It copies headers
without building or executing A65/EV code.
For native clang-tidy analysis, use `scripts/run_cpp_tidy.sh` with the selected
Scheduler and matching test-support package prefixes. `TIDY_INSTALL_DEPS=1` installs
native host analysis prerequisites. The script uses their public CMake exports
directly, without activating or modifying an SDK sysroot. LLiMa-backed
GenAI implementation files remain outside this host-only analysis profile.
The script does not substitute an ambient SDK LLiMa package for the selected
build's dependency. Documentation-only builds do not prepare native dependencies.

EV device builds remain a separate licensed workflow. None of these commands
implicitly invokes MetaWare, replaces firmware, or qualifies a firmware change.

## Published CI dependencies {#published-ci-dependencies}

The normal Vulcan build resolves the Scheduler policy in `deps/manifest.json`
through `sima-cli`, then downloads the selected immutable publication. As with
LLiMa, branch `snap` first tries the current Core branch. If resolution fails and
Scheduler's published branch index confirms that branch is absent, it reports
the fallback. If the manifest pins `elxr_version`, Scheduler and LLiMa retry
the prep branch for `platform-version` (for example, `3.1.0-prep:latest`).
Otherwise they retry `develop:latest`. Other lookup failures remain errors,
including an unavailable or invalid branch index. Tag snaps and explicit
branch/commit selectors never fall back. Device and PCIe-host acquisition share
this policy; PCIe `--scheduler-spec <commit>` also remains strict. Downloads,
verification, bootstrap and staging failures after resolution remain errors.
Receipts retain the branch and immutable commit actually selected.
`tools/ci/acquire_scheduler.py` verifies publisher hashes before
running Scheduler's bootstrap. The installed Scheduler coordinator partitions and
validates the bundled Runner, Kernels and Codecs archives. Core does not resolve
those repositories independently. If the selected LLiMa publication was built on a
different Runner build than the selected Scheduler set, the build stops;
`build.sh` does not try another LLiMa build.

The selected Scheduler package installs its exact SDK policy. In the SDK,
`build.sh` runs `scripts/ci/prepare_scheduler_sdk.sh`, which validates the active
target sysroot through Scheduler's `verify-sdk` command and saves its observations
under `deps/`. The shared `build_platform` record contains `elxr_version`, the
complete `sysroot_version`, and the compiler `target`. These values must agree
with the Runner and Scheduler build records. Platform DEBs are not downloaded.
`sysroot update` runs only with `--update-sysroot` for daily/pre-release targets;
official releases use the existing active target sysroot. A matching overlay can
be newer than the original container image. Native ARM64 and cross compilers
must use the same target ABI and selected platform; compiler executable bytes
need not be identical. This step does not install on or qualify a DevKit.

A `--scheduler` folder is never mixed with or replaced by a download. The existing
`tools/ci/materialize_dependencies.py --manifest ... --output-root ...` command
remains an optional transport for a separately reviewed immutable manifest. It is
not the default workflow and there is no implicit `ci/dependencies.json`.

Code hygiene uses `tools/ci/acquire_scheduler.py` to acquire a published Scheduler
independently under the same dependency policy, without waiting for the Core build.
Scheduler's bootstrap validates the package cohort. Host analysis consumes its
frontend and matching test-support CMake exports without SDK activation or target
execution.

See [Hardware test ownership](./hardware-test-safety.md) for the target-side
supervisor required by the guarded performance lane.

## Verify the finished distribution

`build.sh --all` checks the completed distribution after generating package
metadata. `scripts/ci/verify_core_dist.sh` runs the same read-only check in CI,
using the selected `sima-cli` Python environment. Set `SIMA_CLI_PYTHON` explicitly
if the interpreter is not beside the selected CLI executable.

The check validates dependency package bytes, compatibility fields, the installer
allowlist, all resource checksums, public-wheel isolation and installed CTest
trees. It consumes existing producer receipts; it does not resolve or repair
dependencies. Keep these documents distinct:

- `dist/manifest.json`: platform, Model Zoo and ABI compatibility.
- `dist/resolved-deps-manifest.json`: the selected backend receipt, copied exactly.
- `build/resolved_manifest.json`: the fuller Core build resolution.

Do not replace files or recompute selected checksums after this check. Rebuild
metadata and verify the complete distribution again if an artifact changes.


## Explicit platform provider packages

Core's production box/mask publication uses int32 coordinates. Select a Scheduler
built with canonical Kernels rendering and the matching Runner execution APIs.
`SIMANEAT_REQUIRE_INT32_RENDERER` defaults to the runtime-artifact requirement and
fails configuration if the installed Scheduler lacks this capability. Set it to
`OFF` only for a Core profile that does not use Core box/mask rendering.

Rendering uses the selected Kernels/Runner packages, not a separate platform
renderer archive. Rebuild the cohort together for request API revision 2.

Platform SimaHeap, MLA and TVM libraries come from the selected SDK/sysroot.
Do not provide `NEAT_RUNNER_PLATFORM_RUNTIME_DEBS` or fetch platform archives to
prove their provenance. Scheduler validates the actual SDK identity against its
own and Runner's `build_platform` records. Core records the verified identity in
its installed `buildinfo.json`, rechecks it after compilation, and verifies the
final CMake sysroot and compiler target before publishing package metadata.

For this metadata transition, rebuild Runner, then Scheduler, then Core. A
producer without `build_platform` must be rebuilt; an old record does not bypass
SDK admission. The NEAT dependency DEBs still have exact package, checksum and
payload-ownership checks. Platform-owned libraries remain outside Core's
installable package set. Existing device installation and hardware qualification
remain separate; build metadata does not prove numerical execution or retirement.
