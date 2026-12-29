#!/usr/bin/env python3
"""Publish the PCIe host packages from Vulcan CI. Not part of the shipped packages."""
import argparse
import os
from pathlib import Path
import subprocess
import sys

from offline import ci
from pcie_delivery import publication_paths

# metadata.json is written last, so an interrupted promotion never exposes it first.
METADATA = ('metadata-extras.json', 'metadata-pyneatpcie.json', 'metadata.json')
REPLACEMENT = 'rebuild of the same commit'


def stage(bucket, base_url, distribution, kms, ref, commit):
    """Upload one tuple's resources, and its metadata under .pending names."""
    prefix = ci.prefix(ref, commit, os.environ['DISTRO'], os.environ['DEB_ARCH'])
    directory = Path('pcie_host/dist')
    with ci.verified_delivery(bucket, base_url, distribution) as (heads, replaced):
        for path in publication_paths(directory):
            if path.name not in METADATA:
                key = f'{prefix}/{path.name}'
                heads[key] = ci.put_resource(bucket, key, path, kms, REPLACEMENT, replaced)
    for name in METADATA:
        ci.put(bucket, f'{prefix}/{name}.pending', directory / name, kms)
    print(f'Staged s3://{bucket}/{prefix}/')


def promote(bucket, base_url, distribution, kms, ref, commit):
    """Expose the final metadata only after every tuple passes its audit."""
    ready = []
    for distro, arch in ci.TUPLES:
        prefix = ci.prefix(ref, commit, distro, arch)
        work = Path('_vulcan/pciehost') / distro / arch
        subprocess.run([sys.executable, '-B', Path(__file__).with_name('verify_published.py'),
                        '--bucket', bucket, '--prefix', prefix, '--distro', distro, '--arch', arch,
                        '--commit', commit, '--output', work], check=True)
        ready.append((prefix, work))
    with ci.verified_delivery(bucket, base_url, distribution) as (heads, replaced):
        for prefix, work in ready:
            for name in METADATA:
                key = f'{prefix}/{name}'
                heads[key] = ci.put_resource(bucket, key, work / name, kms, REPLACEMENT, replaced)
    print('Published PCIe host metadata for all four tuples.')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('command', choices=['stage', 'promote'])
    command = stage if p.parse_args().command == 'stage' else promote
    base_url = os.environ.get('VULCAN_ARTIFACT_BASE_URL', '')
    distribution = os.environ.get('CLOUDFRONT_DISTRIBUTION_ID', '')
    if distribution and not base_url:
        p.error('CLOUDFRONT_DISTRIBUTION_ID requires VULCAN_ARTIFACT_BASE_URL')
    command(os.environ['ARTIFACT_BUCKET'], base_url, distribution, os.environ.get('SSE_KMS_KEY_ID', ''),
            os.environ['REF_NAME'], os.environ['GITHUB_SHA'])


if __name__ == '__main__':
    main()
