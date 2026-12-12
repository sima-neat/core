#!/usr/bin/env python3
"""Print this checkout's release package version, or nothing for a development build.

package_version.py, the shared sima-neat/.github rule, decides: ``vP`` is ``P``
and ``vP_BN`` is ``P+bN``. The tag CI is building must agree with
deps/manifest.json, so a wrong tag fails instead of mislabelling packages. A
local build uses a release tag on HEAD only when it agrees; HEAD may also carry
unrelated tags.
"""
import json
from pathlib import Path
import subprocess
import sys

sys.dont_write_bytecode = True  # Version queries must not touch the source tree.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from package_version import current_tag, decide

ROOT = Path(__file__).resolve().parents[1]


def head_tags(root):
    # Vulcan stages sources without .git; CI names the tag in the environment.
    try:
        result = subprocess.run(['git', '-C', str(root), 'tag', '--points-at', 'HEAD'],
                                stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, check=False)
    except OSError:
        return []  # A source tree can be built where git is not installed.
    return result.stdout.split() if result.returncode == 0 else []


def release_version(root=ROOT, manifest=None):
    declared = json.loads(Path(manifest or Path(root) / 'deps/manifest.json').read_text(encoding='utf-8'))
    tag = current_tag()
    if tag:
        return decide(declared, tag)['package_version']
    for tag in head_tags(root):
        try:
            version = decide(declared, tag)['package_version']
        except ValueError:
            continue
        if version:
            return version
    return None


if __name__ == '__main__':
    try:
        print(release_version(manifest=sys.argv[1] if len(sys.argv) > 1 else None) or '', end='')
    except (OSError, ValueError) as error:
        raise SystemExit(f'Package version refused: {error}') from error
