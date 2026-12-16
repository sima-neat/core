---
title: MPK Contract
description: Model archive ingestion contract, validation, and security rules
sidebar_position: 1
slug: /develop-apps/contribute/mpk_contract
---

# MPK Contract

This document defines the authoritative contract for model-archive ingestion and MPK-contract parsing.

## Scope

The contract applies to:

- `src/model/ModelPack.cpp`
- `src/model/ModelArchiveLoader.cpp`
- `src/model/internal/ModelArchiveLoader.h`
- `src/pipeline/internal/sima/MpkContract.cpp`
- `src/pipeline/internal/sima/static_contract/MpkDecoder.cpp`

## Accepted Archive Format

Accepted package extension: exact lowercase `.tar.gz` only. `.mpk`, `.tgz`, `.tar`, and bare `.gz` are rejected before tar inspection.

Archive requirements:

- Archive must be readable as a tar stream.
- Archive size must be <= loader configured `max_archive_bytes`.
- Number of entries must be <= loader configured `max_entries`.
- Entry payload size must be <= loader configured `max_entry_bytes`.

## Allowed Layout

Only regular files are extracted. Directory entries are allowed but ignored. Link entries and
other entry types are rejected (see below).

Extracted file classes:

- JSON config files (`*.json`) -> extracted under `etc/`
- YAML files (`*.yaml`, `*.yml`) -> extracted under `etc/`
- Shared objects (`*.so`) -> extracted under `lib/`
- ELF binaries (`*.elf`) -> extracted under `share/`

Each file is extracted under its file name only; the directories of its archive path are dropped.
When two entries get the same destination, the later one overwrites the earlier one with only a
warning, unless `reject_destination_collisions` is set (default `false`).

Other regular files: `ModelArchiveLoaderOptions::reject_unsupported_file_types` (default `true`)
rejects them as `schema_error`. `Model` sets it to `false`, so `Model` skips them without
extracting them.

Required package content:

- The MPK inference contract (`mpk.json` or `*_mpk.json`)
- At least one model binary artifact (`*.elf` or `*.so`)

Other JSON, for example `pipeline_sequence.json` or `metadata.json`, is optional and is not
validated when the archive is loaded.

## MPK Manifest Loading

Model loading, prepared-runtime builds, and the PCIe host read `mpk.json` through
`MpkDecoder::load`. It reads the manifest once, builds the semantic `MpkContract` from those bytes,
and resolves each stage executable. An absolute name is used unchanged. A relative name is tried
under `share/`, `lib/`, then the package root for MLA executables, and under `lib/`, the package
root, then `share/` for A65 modules; then as given, relative to the working directory. The first
existing file wins. A relative name may contain `..`, so executables are not confined to the
package. `ModelPack` likewise prefixes `simaai__params.model_path` with `<package>/share/` and
`model_info.path` with `<package>/lib/` without a check. Execution
admission and the PCIe host decode the same bytes with the executables' ELF and GraphExecutor
evidence, so the plan and the contract come from the same bytes.

## Extraction Safety Rules

Extraction must be fail-closed.

Rejected path forms:

- Absolute paths (for example `/etc/passwd`)
- Path components equal to `..` (a name such as `v1..2.json` is allowed)
- Windows drive prefixes (`C:`)
- Mixed separator traversal forms (`..\\`, `..//`)
- Invalid UTF-8 path bytes
- Any of these six Unicode characters anywhere in the path: `U+FF0F`, `U+2215`, `U+FF3C`, `U+FF0E`, `U+2024`, `U+FE52`. Other look-alikes, for
  example `U+2044`, are not rejected.

Rejected entry types:

- Symlink entries
- Hardlink entries
- Device entries
- FIFO entries

Extraction behavior:

- Never write archive paths directly to filesystem output paths.
- Normalize and validate archive entry path first.
- Extract approved entries by content stream into a controlled temp root.
- Never allow writes outside extraction root.
- Duplicate normalized tar paths are rejected as `invalid_archive`.
- Tar header/checksum corruption is rejected as `invalid_archive`.

## JSON Validation

Only MPK manifests (`mpk.json` and `*_mpk.json`) are parsed when the archive is validated:

- Invalid JSON is rejected.
- Duplicate JSON keys at any depth are rejected.
- JSON nesting deeper than loader `max_json_depth` is rejected.

These failures are `schema_error`. Other JSON entries only count towards
`max_total_json_bytes`.

## Error Taxonomy

Every `ModelArchiveLoader` failure (`ModelArchiveError`) maps to one of the following classes:

- `invalid_archive`
- `path_traversal`
- `schema_error`
- `unsupported_version`
- `size_limit_exceeded`
- `unsupported_extension`
- `output_storage_unavailable`
- `not_found`

Public error messages must include the taxonomy key so tests can assert deterministic classification.
`Model` reports these loader errors: `not_found` as `io.model_not_found`, `size_limit_exceeded` and
`output_storage_unavailable` as `io.open`, and every other class as `io.parse`. Failures outside the
loader, for example when `ModelPack` cannot create the extraction root, are not mapped and can
reach the caller without a code. The customer-facing
summary is [What Neat checks in a model archive](/develop-apps/advanced-concepts/mpk_contract#archive-trust).

## Determinism Requirements

- Sequence ordering must be deterministic across repeated runs.
- Fixture archives under `tests/assets/mpk` must be reproducible bit-for-bit.
- Generated fixture manifest checksums under `test-assets/model-archive/fixtures_manifest.json` are the source of truth for build-tree security fixtures.

## Test Mapping Requirement

Every negative model-archive/MPK-contract test must assert one of the taxonomy keys above.
