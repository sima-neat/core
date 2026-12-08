#!/usr/bin/env python3
"""Select the Neat Dataflow runtime package Core builds against (CONTRACT.md sections 3-5).

Two sources, one result:
  published: deps/manifest.json["dataflow"] names {repository, branch, spec} (or {repository, policy: snap});
             the publication is fetched with published_artifact.acquire and its publisher checked.
  --local:   a folder holding the two DEBs a developer built (cpack); nothing is fetched.
Both DEBs are extracted into <output>/prefix; a receipt is written to <output>/receipt.json; the shell
exports for build.sh are printed on stdout. Nothing is installed or executed from the package.
"""
import argparse
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys

from published_artifact import acquire, digest

RUNTIME, DEV, TEST = 'neat-dataflow', 'neat-dataflow-dev', 'neat-dataflow-test-dev'
BUILDINFO = 'usr/share/NeatDataflow/buildinfo.json'


def selection(core, branch):
    """The manifest's dataflow entry as (publisher, branch, spec)."""
    entry = json.loads((Path(core) / 'deps/manifest.json').read_text()).get('dataflow')
    if not isinstance(entry, dict):
        raise ValueError("deps/manifest.json has no 'dataflow' entry")
    publisher = entry.get('repository')
    if not isinstance(publisher, str) or not re.fullmatch(r'sima-neat/[a-z][a-z0-9-]*', publisher):
        raise ValueError("deps/manifest.json dataflow.repository must name a sima-neat repository")
    if entry.get('policy') == 'snap' and set(entry) == {'repository', 'policy'}:
        if not branch or branch == 'HEAD':
            raise ValueError('Dataflow snap needs the Core branch name')
        return publisher, branch, 'latest'
    if set(entry) == {'repository', 'branch', 'spec'} and re.fullmatch(r'[0-9a-f]{12,40}', str(entry['spec'])):
        return publisher, entry['branch'], entry['spec']
    raise ValueError("deps/manifest.json dataflow must be {repository, branch, spec<12-40 hex>} "
                     "or {repository, policy: 'snap'}")


def control(deb):
    fields = {}
    for line in subprocess.check_output(['dpkg-deb', '-f', str(deb)], text=True).splitlines():
        if line and not line[0].isspace() and ':' in line:
            key, _, value = line.partition(':')
            fields[key] = value.strip()
    return fields


def pair(directory):
    """The runtime and dev DEB of one version in a folder (and the optional test-support DEB), nothing ambiguous."""
    found = {}
    for deb in sorted(Path(directory).glob('*.deb')):
        name = control(deb).get('Package')
        if name in (RUNTIME, DEV, TEST):
            if name in found:
                raise ValueError(f'More than one {name} package in {directory}')
            found[name] = deb
    if not {RUNTIME, DEV} <= set(found):
        raise ValueError(f'{directory} must hold one {RUNTIME} and one {DEV} package')
    versions = {control(deb)['Version'] for deb in found.values()}
    if len(versions) != 1:
        raise ValueError(f'{RUNTIME} and {DEV} versions differ: {sorted(versions)}')
    # The runtime's test support (header-only) goes with the dev package when the folder holds it.
    return found[RUNTIME], [found[DEV], *([found[TEST]] if TEST in found else [])], versions.pop()


def extract(runtime, dev, prefix):
    prefix.mkdir(parents=True, exist_ok=False)
    for deb in (runtime, *dev):
        subprocess.run(['dpkg-deb', '-x', str(deb), str(prefix)], check=True)
    info = json.loads((prefix / BUILDINFO).read_text())
    if info.get('component') != 'dataflow' or info.get('schema_version') != 1:
        raise ValueError('Not a Dataflow runtime build receipt: ' + BUILDINFO)
    return info


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--core', type=Path, default=Path.cwd())
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--local', type=Path, help='folder with the two DEBs; no fetch')
    parser.add_argument('--environment')
    parser.add_argument('--branch', default='')
    parser.add_argument('--cli', default='sima-cli')
    args = parser.parse_args()
    if any(name.startswith('NEAT_DATAFLOW_') for name in os.environ):
        raise ValueError('NEAT_DATAFLOW_* is set already; pass a local package with --local')
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=False)
    if args.local:
        runtime, dev, version = pair(args.local.resolve())
        info = extract(runtime, dev, root / 'prefix')
        selector = 'local:' + str(args.local.resolve())
        if info.get('dirty'):
            print(f'WARNING: local Dataflow package {version} was built from an uncommitted tree', file=sys.stderr)
    else:
        if not args.environment:
            parser.error('a published package needs --environment')
        publisher, branch, spec = selection(args.core, args.branch)
        receipt = acquire(args.cli, 'dataflow', branch, spec, args.environment, root / 'publication',
                          publisher=publisher)
        runtime, dev, version = pair(root / 'publication')
        info = extract(runtime, dev, root / 'prefix')
        published = json.loads((root / 'publication/buildinfo.json').read_text())
        if (published != info or info.get('repository') != publisher or info.get('commit') != receipt['commit']
                or info.get('dirty') is not False):
            raise ValueError('Published Dataflow build receipt differs from its publication')
        selector = receipt['selector']
    if info.get('debian_version') != version:
        raise ValueError(f"Dataflow build receipt names {info.get('debian_version')}, the packages are {version}")
    result = {'schema_version': 1, 'debian_version': version, 'deb': runtime.name, 'deb_sha256': digest(runtime),
              'commit': info.get('commit'), 'dirty': bool(info.get('dirty')), 'selector': selector,
              'buildinfo': info}
    (root / 'receipt.json').write_text(json.dumps(result, indent=2, sort_keys=True) + '\n')
    for key, value in (('NEAT_DATAFLOW_PACKAGE_DIR', root / 'prefix'), ('NEAT_DATAFLOW_DEB', runtime),
                       ('NEAT_DATAFLOW_RECEIPT', root / 'receipt.json')):
        print(f'export {key}={shlex.quote(str(value))}')


if __name__ == '__main__':
    try:
        main()
    except (ValueError, OSError, subprocess.CalledProcessError) as error:
        print(f'ERROR: {error}', file=sys.stderr)
        raise SystemExit(1)
