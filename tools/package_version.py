#!/usr/bin/env python3
"""Decide a CRACKLS package version from a git tag and deps/manifest.json.

One rule for every repository:

* ``vP`` is an official release. The package version is ``P``.
* ``vP_BN`` is a build-cohort release for eLxr build ``N`` (daily or
  pre-release). The package version is ``P+bN``.
* Anything else, including no tag at all, is a development build. The helper
  reports ``development`` and the repository keeps its own development version.

A tag is refused when it does not agree with the manifest: ``P`` must equal
``package-version``, ``N`` must equal the build in ``elxr_version``, and a plain
``vP`` tag needs an official ``sdk.sysroot-version`` pin. Manifests from before
``elxr_version`` existed (for example core and apps ``v0.6.2``) only have
``P`` checked.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import sys

OFFICIAL_TAG = re.compile(r"v([0-9]+\.[0-9]+\.[0-9]+)")
BUILD_TAG = re.compile(r"v([0-9]+\.[0-9]+\.[0-9]+)_B([1-9][0-9]*)")
FIRMWARE = re.compile(r"([0-9]+\.[0-9]+\.[0-9]+)_(master|develop)_B([1-9][0-9]*)")


def decide(manifest: dict, tag: str | None) -> dict:
    """Return ``{"kind", "package_version", "tag"}`` or raise ValueError."""
    if not isinstance(manifest, dict):
        raise ValueError("dependency manifest must be a JSON object")
    package = manifest.get("package-version")
    if not isinstance(package, str) or not re.fullmatch(r"[0-9]+\.[0-9]+\.[0-9]+", package):
        raise ValueError("manifest package-version must be X.Y.Z")
    tag = (tag or "").strip()
    development = {"kind": "development", "package_version": None, "tag": tag or None}
    if not tag.startswith("v") or not tag[1:2].isdigit():
        return development

    firmware = manifest.get("elxr_version")
    identity = None
    if firmware is not None:
        identity = FIRMWARE.fullmatch(firmware) if isinstance(firmware, str) else None
        if not identity:
            raise ValueError("manifest elxr_version must be X.Y.Z_master_BN or X.Y.Z_develop_BN")
    sdk = manifest.get("sdk") if isinstance(manifest.get("sdk"), dict) else {}
    official_pin = sdk.get("sysroot-version")
    if official_pin is not None:
        # Same rule as resolve_sysroot.manifest_selection(): an official pin is
        # the master firmware's platform base, optionally with a release suffix.
        if not identity:
            raise ValueError("an official sdk.sysroot-version pin needs elxr_version in the manifest")
        if (identity[2] != "master" or not isinstance(official_pin, str)
                or not re.fullmatch(re.escape(identity[1]) + r"(?:[-+][0-9A-Za-z.+-]+)?", official_pin)):
            raise ValueError("sdk.sysroot-version must pin an official release matching the master firmware base")

    if match := OFFICIAL_TAG.fullmatch(tag):
        if match[1] != package:
            raise ValueError(f"release tag {tag} differs from package-version {package}")
        # A pin, when present, was checked above (master firmware, matching base).
        if identity and official_pin is None:
            raise ValueError(f"official tag {tag} needs an official sdk.sysroot-version pin in the manifest")
        return {"kind": "official", "package_version": package, "tag": tag}

    if match := BUILD_TAG.fullmatch(tag):
        if match[1] != package:
            raise ValueError(f"build tag {tag} differs from package-version {package}")
        if not identity:
            raise ValueError(f"build tag {tag} needs elxr_version in the manifest")
        if match[2] != identity[3]:
            raise ValueError(f"build tag {tag} differs from elxr_version {firmware}")
        if official_pin is not None:
            raise ValueError(f"build tag {tag} cannot be used with an official sdk.sysroot-version pin")
        return {"kind": "build", "package_version": f"{package}+b{match[2]}", "tag": tag}

    raise ValueError(f"tag {tag} is neither vX.Y.Z nor vX.Y.Z_BN")


def current_tag(env=os.environ) -> str | None:
    if env.get("GITHUB_REF_TYPE") == "tag":
        return env.get("GITHUB_REF_NAME")
    return None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--manifest", type=Path, default=Path("deps/manifest.json"))
    parser.add_argument("--tag", help="tag to check (default: GITHUB_REF_NAME when GITHUB_REF_TYPE is tag)")
    parser.add_argument("--field", choices=("kind", "package_version"),
                        help="print only this field (package_version prints nothing for development)")
    args = parser.parse_args(argv)
    try:
        result = decide(json.loads(args.manifest.read_text()),
                        args.tag if args.tag is not None else current_tag())
    except (ValueError, OSError, json.JSONDecodeError) as error:
        print(f"Package version refused: {error}", file=sys.stderr)
        return 1
    if args.field:
        value = result[args.field]
        if value is not None:
            print(value)
    else:
        print(json.dumps(result))
    return 0


if __name__ == "__main__":
    sys.exit(main())
