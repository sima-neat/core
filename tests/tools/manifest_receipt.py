"""Sysroot receipts derived from deps/manifest.json, so tests survive eLxr bumps.

The shared resolver turns ``elxr_version`` (plus an optional official
``sdk.sysroot-version`` pin) into an exact sysroot version. Tests that check
the committed manifest build a receipt of the same shape here instead of
quoting one build's resolved string.
"""
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[2]
MANIFEST = ROOT / 'deps/manifest.json'
FIRMWARE = re.compile(r'([0-9]+)\.([0-9]+)\.([0-9]+)_(master|develop)_B([1-9][0-9]*)')


def committed():
    return json.loads(MANIFEST.read_text())


def identity(data):
    match = FIRMWARE.fullmatch(data['elxr_version'])
    if not match:
        raise ValueError('elxr_version must be X.Y.Z_master_BN or X.Y.Z_develop_BN')
    major, minor, patch, branch, build = match.groups()
    return f'{major}.{minor}.{patch}', branch, int(build)


def receipt(data, *, build_offset=0, base=None):
    """Return a resolver receipt for the manifest's build (or a neighbouring one)."""
    line, branch, build = identity(data)
    pin = data.get('sdk', {}).get('sysroot-version')
    if pin is not None and not build_offset and base is None:
        return pin
    line = base or line
    build += build_offset
    if branch == 'master':
        return f'{line}~pre{build}'
    return f'{line}~git202601010000.0123456-{build}'


def other_line(data):
    """The next patch line, for receipts that must be refused."""
    major, minor, patch = identity(data)[0].split('.')
    return f'{major}.{minor}.{int(patch) + 1}'
