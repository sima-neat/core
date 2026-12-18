---
title: MPK contract
description: How the MPK inference contract relates to .tar.gz model archives.
sidebar_position: 1
slug: /develop-apps/advanced-concepts/mpk_contract
---

# MPK contract

**MPK** is the inference contract embedded in a compiled model archive. It is a JSON
file named `mpk.json` or `*_mpk.json` that the route planner and downstream extractors
read. Model archives themselves are ordinary `.tar.gz` files loaded through `Model`.

This page separates the two concerns:

- **The archive** — a `.tar.gz` distribution unit containing binaries, configs, weights,
  and the MPK contract JSON.
- **The contract** — the `*_mpk.json` JSON document that is the source of truth for
  inference routing.

For byte-level contract and security rules, see
[MPK Contract (contributor reference)](/develop-apps/contribute/mpk_contract).

## Why a single `.tar.gz` archive

Models on Modalix have many moving parts (compiled MLA graph, CVU kernels, configs,
weights). Bundling them into one `.tar.gz` archive means:

- **Atomicity** — either the whole model loads or none of it does.
- **Provenance** — distributors can checksum or sign the archive before shipping it.
  Neat checks the archive's structure and MPK contract; it does not verify a signature.
- **Reproducibility** — given the same archive and MPK contract, the framework's planner
  makes the same routing decisions.

## The MPK contract is the only authoritative JSON

A model archive may contain other JSON files; the framework treats only `mpk.json` or
`*_mpk.json` as the inference contract. Don't infer model topology from other JSON in
the archive — the contract is "if it's not in the MPK contract, it doesn't exist."

This rule keeps the framework's planner deterministic.

## Loading model archives

Applications do not call an archive-loader API directly. Construct `Model` with the
`.tar.gz` path; `Model` performs archive validation, extracts the safe contents into an
internal layout, parses the MPK contract, and runs route planning.

Only exact lowercase `.tar.gz` model archives are accepted. `.mpk`, `.tgz`, `.tar`, and
bare `.gz` files are rejected before archive inspection.

## What Neat checks in a model archive {#archive-trust}

Load only model archives that you trust, as you would install a program. Neat checks that an
archive is well formed. It does not check who made the archive.

### What Neat checks

When `Model` unpacks a `.tar.gz` file, its archive checks refuse the archive with a `NeatError`
in these cases:

| Case | Error code |
| --- | --- |
| The `.tar.gz` file does not exist. | `io.model_not_found` |
| The file name does not end in `.tar.gz` (lowercase), the path is not a regular file, or the file is not a valid gzip-compressed tar archive with at least one entry. | `io.parse` |
| An entry path is absolute, has a `..` component, or starts with a drive letter such as `C:`. | `io.parse` |
| An entry path is not valid UTF-8, contains one of the selected slash, backslash or dot look-alike characters, or repeats another entry. | `io.parse` |
| An entry is a link, a device or another special file. | `io.parse` |
| The archive has no MPK manifest (`mpk.json` or `*_mpk.json`), or the manifest is not valid JSON, repeats a key, or is nested more than 64 levels deep. | `io.parse` |
| The archive has no model binary (`*.elf` or `*.so`). | `io.parse` |
| The archive is over a current limit: more than 2,048 entries, more than 32 MiB of JSON files in total, or more than 8 GiB for the archive file, for the unpacked tar data or for one entry. | `io.open` |
| The free-space check finds too little space to unpack the archive. | `io.open` |

A failure outside these checks can reach you without an error code. For example, if Neat cannot
create its extraction directory because the disk is full, `Model` throws an exception without a
code.

Neat extracts only `.json`, `.so`, `.elf`, `.yaml` and `.yml` files. It skips other regular
files. It unpacks the archive into a new directory that only the user who runs the application
can open.

Other JSON files in the archive do not get the checks of the MPK manifest. All these checks run
only when Neat unpacks a `.tar.gz` file. They do not run on a directory that is already unpacked.

For each error code, see the [error code catalog](/reference/error-codes/).

### What Neat does not check

- **Who made the archive, and whether someone changed it.** Neat checks no signature, and it
  does not compare the archive with a digest that you trust.
- **What the programs in the archive do.** A model archive contains programs. MLA binaries run
  on the accelerator. Some models also contain modules that run on the Arm CPU, inside your
  application's process.
- **Files outside the archive.** The MPK manifest names the executables that a model runs. Neat
  can load such a file from outside the archive in three cases:
  - The manifest gives an absolute path.
  - The manifest gives a relative path that contains `..`.
  - No regular file exists at the named path inside the unpacked package. Neat then tries the path
    relative to the application's working directory and uses a file it finds there. This can happen even when the archive has
    the file in a subdirectory, because Neat unpacks files without their directories.

  The path checks above do not cover these files. Deploy and authenticate them the same way as
  the archive.

The checks above keep the files of an archive inside its directory. They do not make an
untrusted archive safe to load.

### What you must do

1. When you build your application package, record the SHA-256 checksum of each model archive
   in a place that the archive's supplier cannot change, for example a script inside your
   signed application package.
2. On the device, compare the checksum before your application constructs `Model`, and stop if
   it does not match:

   ```bash
   #!/bin/sh
   MODEL=/opt/myapp/models/yolov8s-1.2.0.tar.gz
   EXPECTED="<SHA-256 recorded when you built the application package>"
   echo "${EXPECTED}  ${MODEL}" | sha256sum --check --status || {
     echo "model checksum mismatch: ${MODEL}" >&2
     exit 1
   }
   exec /opt/myapp/bin/myapp "${MODEL}"
   ```

3. Give each archive a file name with a version, and never rewrite an archive in place. Only the
   account that deploys models should be able to write to the model directory.
4. Run the application as a normal user, not as `root`. Start it from a working directory that
   only the account that deploys models can write to.

### What belongs to the platform

Secure boot, disk encryption and trusted execution are features of the platform that runs Neat.
Neat does not configure or check them. See the documentation of your platform.

## Related types

- [`Model`](/reference/cppapi/classes/simaai-neat-model) — the public entry point that
  loads `.tar.gz` model archives and exposes route fragments.
- `MpkContract` and related internal structs — the parsed inference contract from
  `mpk.json` / `*_mpk.json`.

## Further reading

- [MPK Contract (contributor reference)](/develop-apps/contribute/mpk_contract) — byte-level rules and field semantics.
