#!/usr/bin/env python3
"""Core composition tests use a provider seam, not copied Scheduler policy."""
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import importlib.util
import io
import json
import os
import shutil
import subprocess
from pathlib import Path
import sys
import tempfile
import textwrap
import threading
import unittest
from unittest.mock import Mock, patch
from urllib.parse import unquote

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import pcie_delivery as delivery
spec = importlib.util.spec_from_file_location('native_acquisition', ROOT / 'scripts/acquire_scheduler.py')
acquisition = importlib.util.module_from_spec(spec); spec.loader.exec_module(acquisition)
spec = importlib.util.spec_from_file_location('native_publication', ROOT / 'scripts/verify_published.py')
publication = importlib.util.module_from_spec(spec); spec.loader.exec_module(publication)


# Stands in for the AWS CLI: objects are files below $BUCKET_ROOT and every call is logged.
FAKE_AWS = r"""#!/usr/bin/env python3
import base64, hashlib, json, os, sys
from pathlib import Path
args, root = sys.argv[1:], Path(os.environ['BUCKET_ROOT'])
option = lambda name: args[args.index(name) + 1] if name in args else None

def log(**entry):
    with open(os.environ['AWS_LOG'], 'a') as stream:
        stream.write(json.dumps({'args': args, **entry}) + '\n')

def write(key, source, content_type):
    target = root / key
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(Path(source).read_bytes())
    log(written=key, type=content_type, conditional='--if-none-match' in args)

def s3_error(code, operation):
    log()
    sys.exit(f'An error occurred ({code}) when calling the {operation} operation: fixture')

command, key = args[:2], option('--key')
if command == ['s3', 'cp'] and args[3].startswith('s3://'):
    write(args[3].split('/', 3)[3], args[2], option('--content-type'))
elif command == ['s3', 'cp']:
    log()
    Path(args[3]).write_bytes((root / args[2].split('/', 3)[3]).read_bytes())
elif command == ['s3api', 'put-object']:
    digest = hashlib.sha256(Path(option('--body')).read_bytes()).digest()
    if base64.b64encode(digest).decode() != option('--checksum-sha256'):
        s3_error('BadDigest', 'PutObject')
    if option('--if-none-match') == '*' and (root / key).exists():
        s3_error('PreconditionFailed', 'PutObject')
    if key == os.environ.get('FAIL_PUT'):
        s3_error('SlowDown', 'PutObject')
    write(key, option('--body'), option('--content-type'))
elif command == ['s3api', 'head-object']:
    log()
    data = (root / key).read_bytes()
    print(json.dumps({'ETag': '"' + hashlib.md5(data).hexdigest() + '"', 'ContentLength': len(data),
                      'ChecksumSHA256': base64.b64encode(hashlib.sha256(data).digest()).decode()}))
elif command[0] == 'cloudfront' and os.environ.get('ALLOW_INVALIDATION'):
    log()
    if os.environ.get('FAIL_CLOUDFRONT'):
        sys.exit('fixture')
    print('INVALIDATION')
else:
    log()
    sys.exit(99)
"""

# Replaces the native closure audit, which needs real packages; rejects $REJECT_TUPLE.
FAKE_VERIFIER = """import os, shutil, sys
from pathlib import Path
option = lambda name: sys.argv[sys.argv.index(name) + 1]
output = Path(option('--output'))
output.mkdir(parents=True)
with open(os.environ['AWS_LOG'], 'a') as stream:
    stream.write('{"audit": "%s"}\\n' % option('--prefix'))
if option('--prefix').endswith(os.environ.get('REJECT_TUPLE') or 'none'):
    sys.exit('rejected')
for name in ('metadata.json', 'metadata-extras.json', 'metadata-pyneatpcie.json'):
    shutil.copy(Path(os.environ['BUCKET_ROOT']) / option('--prefix') / (name + '.pending'), output / name)
"""

TUPLES = [(distro, arch) for distro in ('ubuntu22', 'ubuntu24') for arch in ('amd64', 'arm64')]
METADATA = ('metadata.json', 'metadata-extras.json', 'metadata-pyneatpcie.json')
COMMIT = 'a' * 40


class PublicationFixture:
    """Runs the actual workflow steps against a local bucket and viewer."""

    def __init__(self, root):
        self.root, self.bucket, self.log = root, root / 'bucket', root / 'aws.jsonl'
        self.bucket.mkdir()
        self.dist = root / 'pcie_host/dist'
        scripts = root / 'pcie_host/scripts'; scripts.mkdir(parents=True)
        for path in (ROOT / 'scripts').iterdir(): (scripts / path.name).symlink_to(path)
        (scripts / 'verify_published.py').unlink()
        (scripts / 'verify_published.py').write_text(FAKE_VERIFIER)
        (root / 'bin').mkdir()
        (root / 'bin/aws').write_text(FAKE_AWS); (root / 'bin/aws').chmod(0o755)
        self.requests = requests = []
        bucket = self.bucket

        class Viewer(BaseHTTPRequestHandler):
            def do_GET(self):
                requests.append((self.command, self.path))
                path = bucket / unquote(self.path[1:])
                data = path.read_bytes() if path.is_file() else b''
                self.send_response(200 if path.is_file() else 404)
                self.send_header('ETag', '"' + hashlib.md5(data).hexdigest() + '"')
                self.send_header('Content-Length', str(len(data)))
                self.end_headers()
                if self.command == 'GET': self.wfile.write(data)
            do_HEAD = do_GET
            def log_message(self, *args): pass

        self.server = ThreadingHTTPServer(('127.0.0.1', 0), Viewer)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self):
        self.server.shutdown(); self.server.server_close()

    def build(self, provider='platform-source.tar.gz', sidecar=True, stamp='1', changed=''):
        """Create one tuple's dist directory; return the published file names."""
        shutil.rmtree(self.dist, ignore_errors=True); self.dist.mkdir(parents=True)
        resources = ['scheduler.deb', provider, 'core-extras.tar.gz', 'pyneatpcie-1.whl',
                     'platform-source.json', 'native_artifacts.py', 'install_pciehost.sh']
        for name in resources + ['not-a-resource.txt']:
            (self.dist / name).write_text(name + (stamp if name == changed else ''))
        hashes = {name: delivery.sha(self.dist / name) for name in resources}
        sidecars = [name for name in resources if name.endswith(('.deb', '.tar.gz', '.whl'))
                    and (sidecar or name != provider)]
        for name in sidecars:
            (self.dist / (name + '.sha256')).write_text(hashes[name] + '  pcie_host/dist/' + name + '\n')
        for name in METADATA:
            (self.dist / name).write_text(json.dumps({'published_at_utc': stamp, 'name': name,
                'commit': COMMIT, 'branch': 'feature/source',
                'artifact': {'distro': self.distro, 'arches': [self.arch]},
                'resources': resources, 'resources-checksum': hashes}))
        return resources + [name + '.sha256' for name in sidecars] + list(METADATA)

    def select(self, distro, arch):
        self.distro, self.arch = distro, arch
        self.prefix = f'core/feature%2Fsource/{COMMIT[:12]}/pciehost/{distro}/{arch}/'

    def run(self, step, distribution='cdn', **env):
        """Run a workflow step on a fresh runner; return its result and the log entries."""
        workflow = (ROOT.parent / '.github/workflows/vulcan-ci.yml').read_text()
        block = workflow.split('- name: ' + step, 1)[1]
        script = textwrap.dedent(block.split('run: |\n', 1)[1].split('\n        env:', 1)[0])
        shutil.rmtree(self.root / '_vulcan', ignore_errors=True)
        self.log.write_text(''); self.requests.clear()
        self.summary = self.root / 'summary.md'; self.summary.write_text('')
        result = subprocess.run(['bash', '-c', script], cwd=self.root, text=True, capture_output=True, env={
            'PATH': f'{self.root}/bin:/usr/bin:/bin', 'REF_NAME': 'feature/source', 'GITHUB_SHA': COMMIT,
            'DISTRO': self.distro, 'DEB_ARCH': self.arch, 'ARTIFACT_BUCKET': 'fixture',
            'CLOUDFRONT_DISTRIBUTION_ID': distribution, 'GITHUB_STEP_SUMMARY': str(self.summary),
            'VULCAN_ARTIFACT_BASE_URL': f'http://127.0.0.1:{self.server.server_port}/',
            'BUCKET_ROOT': str(self.bucket), 'AWS_LOG': str(self.log), **env})
        return result, [json.loads(line) for line in self.log.read_text().splitlines()]


def written(entries):
    return [entry['written'] for entry in entries if 'written' in entry]


def invalidated(entries):
    """Return the paths of each create-invalidation request."""
    return [[arg for arg in entry['args'] if arg.startswith('/')]
            for entry in entries if entry.get('args', [''])[:2] == ['cloudfront', 'create-invalidation']]


class PublicationInventory(unittest.TestCase):
    STAGE = 'Publish PCIe host Debian packages'
    PROMOTE = 'Write PCIe host package metadata'

    def setUp(self):
        temporary = tempfile.TemporaryDirectory(); self.addCleanup(temporary.cleanup)
        self.fixture = PublicationFixture(Path(temporary.name)); self.addCleanup(self.fixture.close)
        self.fixture.select('ubuntu22', 'amd64')

    def succeed(self, step, **kwargs):
        result, entries = self.fixture.run(step, **kwargs)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        return entries

    def seed(self, *suffixes):
        """Put every built tuple in the bucket, with its metadata under each suffix."""
        for distro, arch in TUPLES:
            self.fixture.select(distro, arch)
            target = self.fixture.bucket / self.fixture.prefix; target.mkdir(parents=True)
            for name in self.fixture.build():
                for suffix in suffixes if name in METADATA else ('',):
                    shutil.copy(self.fixture.dist / name, target / (name + suffix))

    def test_ci_uploads_source_archives_and_keeps_metadata_pending(self):
        types = {'.deb': 'application/vnd.debian.binary-package', '.gz': 'application/gzip',
                 '.sha256': 'text/plain'}
        for (distro, arch), provider, sidecar in zip(
                TUPLES, ('official-platform-source.deb', 'platform-source.tar.gz', 'platform-source.tar.gz',
                         'official-platform-source.deb'), (True, False, True, False)):
            with self.subTest(distro=distro, arch=arch, provider=provider, sidecar=sidecar):
                self.fixture.select(distro, arch)
                names = self.fixture.build(provider, sidecar)
                entries = self.succeed(self.STAGE, SSE_KMS_KEY_ID='kms-key')
                prefix = self.fixture.prefix
                self.assertCountEqual(written(entries), [
                    prefix + name + ('.pending' if name in METADATA else '') for name in names])
                for entry in entries:
                    if 'written' in entry:
                        self.assertEqual(entry['conditional'], not entry['written'].endswith('.pending'))
                        self.assertEqual(entry['type'], types.get(Path(entry['written']).suffix,
                                                                  'application/octet-stream'))
                        self.assertIn('kms-key', entry['args'])
                # The S3 key contains "%2F", so the viewer URL contains "%252F".
                viewer = '/' + prefix.replace('%', '%25')
                self.assertCountEqual(self.fixture.requests, [
                    ('HEAD', viewer + name) for name in names if name not in METADATA])
                self.assertEqual(invalidated(entries), [])
                self.assertIn(', 0 invalidation paths', self.fixture.summary.read_text())

    def test_distribution_requires_base_url(self):
        self.fixture.build()
        result, entries = self.fixture.run(self.STAGE, VULCAN_ARTIFACT_BASE_URL='')
        self.assertIn('VULCAN_ARTIFACT_BASE_URL', result.stderr)
        self.assertEqual((result.returncode, entries), (2, []))

    def test_rebuild_replaces_and_invalidates_only_changed_objects(self):
        pending = [name + '.pending' for name in METADATA]
        changed = ['scheduler.deb', 'scheduler.deb.sha256']
        for published in (False, True):
            with self.subTest(published=published):
                shutil.rmtree(self.fixture.bucket); self.fixture.bucket.mkdir()
                self.seed('.pending', *([''] if published else []))
                prefix = self.fixture.prefix; tuple_root = self.fixture.bucket / prefix
                self.assertEqual((tuple_root / 'metadata.json').exists(), published)
                (tuple_root / 'platform-source.json').unlink()
                self.fixture.build(stamp='2', changed='scheduler.deb')
                entries = self.succeed(self.STAGE, ALLOW_INVALIDATION='1')
                self.assertCountEqual(written(entries), [
                    prefix + name for name in changed + pending + ['platform-source.json']])
                viewer = '/' + prefix.replace('%', '%25')
                self.assertEqual(invalidated(entries), [[viewer + name for name in changed]])
                summary = self.fixture.summary.read_text()
                self.assertIn('2 invalidation paths', summary)
                self.assertIn(f'- `{viewer}scheduler.deb`: rebuild of the same commit', summary)
                self.assertIn('INVALIDATION', summary)
                entries = self.succeed(self.PROMOTE, ALLOW_INVALIDATION='1')
                self.assertCountEqual(invalidated(entries), [
                    sorted(viewer + name for name in METADATA)] if published else [])
                self.assertIn('"2"', (tuple_root / 'metadata.json').read_text())

    def test_identical_replay_keeps_published_objects_and_invalidates_nothing(self):
        self.seed('.pending', '')
        for step, writes in ((self.STAGE, 3), (self.PROMOTE, 0)):
            entries = self.succeed(step)
            self.assertEqual(sum(key.endswith('.pending') for key in written(entries)), writes)
            self.assertEqual((len(written(entries)), invalidated(entries)), (writes, []))
            self.assertTrue(self.fixture.requests)

    def test_failed_promotion_still_invalidates_what_it_replaced(self):
        for failing in ('', '1'):
            with self.subTest(failing=failing):
                shutil.rmtree(self.fixture.bucket); self.fixture.bucket.mkdir()
                self.seed('.pending', '')
                prefix = self.fixture.prefix
                self.fixture.build(stamp='2')
                for name in METADATA:
                    shutil.copy(self.fixture.dist / name, self.fixture.bucket / prefix / (name + '.pending'))
                result, entries = self.fixture.run(self.PROMOTE, ALLOW_INVALIDATION='1', FAIL_CLOUDFRONT=failing,
                                                   FAIL_PUT=prefix + 'metadata.json')
                # The upload error fails the job, also when the invalidation fails too.
                self.assertNotEqual(result.returncode, 0)
                self.assertIn('RuntimeError: Cannot upload ' + prefix + 'metadata.json',
                              result.stderr.strip().split('Traceback')[-1])
                self.assertEqual(written(entries), [
                    prefix + name for name in ('metadata-extras.json', 'metadata-pyneatpcie.json')])
                # The failed upload may have reached S3, so its path is included.
                viewer = '/' + prefix.replace('%', '%25')
                self.assertEqual(invalidated(entries), [sorted(viewer + name for name in METADATA)])
                self.assertIn('Invalidation failed' if failing else 'Invalidation completed',
                              self.fixture.summary.read_text())

    def test_promotion_audits_every_tuple_before_the_first_final_write(self):
        self.seed('.pending')
        result, entries = self.fixture.run(self.PROMOTE, distribution='', REJECT_TUPLE='ubuntu24/arm64')
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(sum('audit' in entry for entry in entries), 4)
        self.assertEqual(written(entries), [])

        entries = self.succeed(self.PROMOTE)
        finals = written(entries)
        self.assertEqual(len(finals), 12)
        self.assertLess(max(i for i, entry in enumerate(entries) if 'audit' in entry),
                        min(i for i, entry in enumerate(entries) if 'written' in entry))
        self.assertEqual({key.rsplit('/', 1)[1] for key in finals[2::3]}, {'metadata.json'})
        self.assertEqual({entry['type'] for entry in entries if 'written' in entry}, {'application/json'})
        self.assertCountEqual(self.fixture.requests, [
            ('GET', '/' + key.replace('%', '%25')) for key in finals])

    def test_interrupted_promotion_completes_missing_documents(self):
        self.seed('.pending', '')
        missing = [self.fixture.prefix + name for name in ('metadata.json', 'metadata-extras.json')]
        for key in missing: (self.fixture.bucket / key).unlink()
        entries = self.succeed(self.PROMOTE)
        self.assertEqual(written(entries), missing[::-1])
        self.assertEqual(len(self.fixture.requests), 12)

    def test_complete_inventory_and_each_required_role(self):
        for arch in ('amd64', 'arm64'):
            with tempfile.TemporaryDirectory() as temporary:
                directory = Path(temporary)
                selection = {'architecture': arch, 'resources': {'provider.deb': {}}}
                names = ['provider.deb', 'scheduler-native-selection.json', 'pcie_delivery.py',
                         'install_pciehost.sh', f'sima-pcie-host_1_{arch}.deb',
                         f'sima-pcie-host-dev_1_{arch}.deb', 'core-extras.tar.gz', 'pyneatpcie-1.whl']
                for name in names: (directory / name).touch()
                delivery.verify_publication_inventory(directory, selection, names)
                for name in names:
                    with self.subTest(arch=arch, missing=name):
                        (directory / name).unlink()
                        with self.assertRaises(ValueError):
                            delivery.verify_publication_inventory(
                                directory, selection, [item for item in names if item != name])
                        (directory / name).touch()
                for duplicate in (f'sima-pcie-host_2_{arch}.deb', f'sima-pcie-host-dev_2_{arch}.deb',
                                  'other-extras.tar.gz', 'pyneatpcie-2.whl'):
                    with self.subTest(arch=arch, duplicate=duplicate):
                        (directory / duplicate).touch()
                        with self.assertRaisesRegex(ValueError, 'Expected one'):
                            delivery.verify_publication_inventory(directory, selection, names + [duplicate])
                        (directory / duplicate).unlink()
                for invalid in ([], names + [names[0]], names + ['foreign.deb']):
                    with self.subTest(arch=arch, invalid=invalid), self.assertRaises(ValueError):
                        delivery.verify_publication_inventory(directory, selection, invalid)
                with self.assertRaises(ValueError):
                    delivery.verify_publication_inventory(directory, {**selection, 'architecture': 'other'}, names)

    def test_publisher_authentication_shared_inventory_and_variant_checks(self):
        for mutation in ('complete', 'fallback', 'explicit-provider-branch', 'identity',
                         'hash', 'duplicate', 'missing', 'extra', 'scheduler-distro',
                         'scheduler-architecture', 'producer', 'variant'):
            with self.subTest(mutation=mutation), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary); source = root / 'source'; source.mkdir()
                selection = {'architecture': 'amd64', 'distro': 'ubuntu22', 'branch': 'feature/cpu',
                             'resources': {'native_artifacts.py': {}}}
                names = ['native_artifacts.py', 'scheduler-native-selection.json', 'pcie_delivery.py',
                         'install_pciehost.sh', 'sima-pcie-host_1_amd64.deb',
                         'sima-pcie-host-dev_1_amd64.deb', 'core-extras.tar.gz', 'pyneatpcie-1.whl']
                if mutation == 'missing': names.remove('pyneatpcie-1.whl')
                if mutation == 'extra': names.append('foreign.deb')
                for name in names: (source / name).write_text('authenticated transport fixture')
                hashes = {name: delivery.sha(source / name) for name in names}
                data = {'commit': 'a' * 40, 'branch': 'feature/cpu',
                        'artifact': {'distro': 'ubuntu22', 'arches': ['amd64']},
                        'resources': names[:], 'resources-checksum': hashes}
                if mutation == 'identity': data['commit'] = 'b' * 40
                if mutation == 'hash': (source / names[0]).write_text('changed bytes')
                if mutation == 'duplicate': data['resources'].append(names[0])
                (source / 'metadata.json.pending').write_text(json.dumps(data))
                for name, resource in [('metadata-extras.json', 'core-extras.tar.gz'),
                                       ('metadata-pyneatpcie.json', 'pyneatpcie-1.whl')]:
                    subset = {'commit': 'b' * 40 if mutation == 'variant' else 'a' * 40,
                              'resources': [resource], 'resources-checksum': {resource: hashes.get(resource)},
                              'installation': {'script': ':'}}
                    (source / (name + '.pending')).write_text(json.dumps(subset))
                if mutation == 'fallback': selection['branch'] = 'develop'
                if mutation == 'explicit-provider-branch': selection['branch'] = 'release/runtime'
                if mutation == 'scheduler-distro': selection['distro'] = 'ubuntu24'
                if mutation == 'scheduler-architecture': selection['architecture'] = 'arm64'
                output = root / 'download'; events = []
                def download(argv, **kwargs):
                    self.assertEqual(argv[:3], ['aws', 's3', 'cp'])
                    shutil.copy2(source / argv[3].rsplit('/', 1)[1], argv[4])
                def verify(directory):
                    events.append('producer')
                    for name, digest in hashes.items():
                        self.assertEqual(delivery.sha(Path(directory) / name), digest)
                    if mutation == 'producer': raise ValueError('producer rejected')
                    return selection, []
                def inventory(directory, selected, resources):
                    events.append('inventory')
                    return delivery.verify_publication_inventory(directory, selected, resources)
                argv = ['verify_published.py', '--bucket', 'fixture', '--prefix', 'native',
                        '--distro', 'ubuntu22', '--arch', 'amd64', '--commit', 'a' * 40,
                        '--output', str(output)]
                with patch.object(sys, 'argv', argv), patch.object(publication.subprocess, 'run', side_effect=download), \
                     patch.object(publication, 'verify', side_effect=verify), \
                     patch.object(publication, 'verify_publication_inventory', side_effect=inventory), \
                     patch('sys.stdout', new_callable=io.StringIO) as report:
                    if mutation in ('complete', 'fallback', 'explicit-provider-branch'):
                        publication.main()
                        self.assertEqual(json.loads(report.getvalue())['resources'], len(names))
                    else:
                        with self.assertRaises(ValueError): publication.main()
                if mutation in ('identity', 'hash', 'duplicate'):
                    self.assertEqual(events, [], 'authentication must precede both checkers')
                elif mutation in ('producer', 'scheduler-distro', 'scheduler-architecture'):
                    self.assertEqual(events, ['producer'])
                else:
                    self.assertEqual(events, ['producer', 'inventory'])


class Delivery(unittest.TestCase):
    def test_card_runtime_verification_uses_installed_plugins_without_legacy_wrapper(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            commands = root / 'bin'; commands.mkdir()
            remote = root / 'card-bin'; remote.mkdir()
            log = root / 'inspect.log'
            (commands / 'ssh').write_text('''#!/bin/bash
[[ "$SSH_FAILURE" == 0 ]] || exit "$SSH_FAILURE"
export PATH="$CARD_BIN"
exec /bin/bash -c "${!#}"
''')
            builder = remote / 'pcie-pipeline-builder'
            builder.write_text('#!/bin/bash\nexit 0\n')
            (remote / 'gst-inspect-1.0').write_text('''#!/bin/bash
[[ "$GST_PLUGIN_PATH_1_0" == /usr/lib/aarch64-linux-gnu/neat/gst-plugins ]] || exit 90
[[ ! ${GST_PLUGIN_PATH+x} ]] || exit 91
printf '%s\\n' "$*" >> "$INSPECT_LOG"
[[ "$1" != "$MISSING_PLUGIN" ]] || exit 42
''')
            for path in (*commands.iterdir(), *remote.iterdir()):
                path.chmod(0o755)
            for case in ('success', 'missing-source', 'missing-sink', 'missing-builder', 'ssh-failure'):
                with self.subTest(case=case):
                    log.unlink(missing_ok=True)
                    if case == 'missing-builder':
                        builder.rename(remote / 'builder-disabled')
                    elif not builder.exists():
                        (remote / 'builder-disabled').rename(builder)
                    missing = {'missing-source': 'neatpciesrc', 'missing-sink': 'neatpciesink'}
                    env = {'PATH': str(commands) + ':/usr/bin:/bin', 'HOME': str(root),
                           'GITHUB_WORKSPACE': str(ROOT.parent), 'CARD_BIN': str(remote),
                           'INSPECT_LOG': str(log), 'MISSING_PLUGIN': missing.get(case, ''),
                           'SSH_FAILURE': '255' if case == 'ssh-failure' else '0',
                           'GST_PLUGIN_PATH': '/stale/plugins',
                           'GST_PLUGIN_PATH_1_0': '/stale/versioned-plugins'}
                    result = subprocess.run(
                        ['bash', str(ROOT.parent / 'scripts/ci/pciehost/verify_card_runtime.sh')],
                        env=env, text=True, capture_output=True)
                    self.assertEqual(result.returncode == 0, case == 'success',
                                     result.stdout + result.stderr)
                    expected = ([] if case in ('missing-builder', 'ssh-failure') else
                                ['neatpciesrc'] if case == 'missing-source' else
                                ['neatpciesrc', 'neatpciesink'])
                    self.assertEqual(log.read_text().splitlines() if log.exists() else [], expected)

    def test_dependency_bootstrap_reuses_existing_host_privilege_helper(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp); commands = root / 'bin'; commands.mkdir()
            log = root / 'commands.log'
            (commands / 'id').write_text('#!/bin/bash\nprintf "1000\\n"\n')
            (commands / 'sudo').write_text('''#!/bin/bash
printf '%s\\n' "$*" >> "$COMMAND_LOG"
if [[ "$1" == -n ]]; then exit "$REQUIRE_PASSWORD"; fi
if [[ "$1" == -S ]]; then
  IFS= read -r password
  [[ "$password" == "$SUDO_PASSWORD" ]] || exit 99
  printf 'existing host secret received on stdin\\n' >> "$COMMAND_LOG"
fi
''')
            for path in commands.iterdir():
                path.chmod(0o755)
            script = '''set -euo pipefail
source scripts/ci/pciehost/common.sh
[[ ! -e "$COMMAND_LOG" ]]
run_host_sudo ./pcie_host/build.sh --python --install-deps-only
'''
            for password_required in (False, True):
                with self.subTest(password_required=password_required):
                    log.unlink(missing_ok=True)
                    env = {'PATH': str(commands) + ':/usr/bin:/bin', 'HOME': str(root),
                           'GITHUB_WORKSPACE': str(ROOT.parent), 'COMMAND_LOG': str(log),
                           'REQUIRE_PASSWORD': str(int(password_required)),
                           'SUDO_PASSWORD': 'test-only-existing-host-secret'}
                    result = subprocess.run(['bash', '-c', script], cwd=ROOT.parent,
                                            env=env, text=True, capture_output=True)
                    self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                    expected = ['-n true']
                    command = './pcie_host/build.sh --python --install-deps-only'
                    expected += (['-S -p  ' + command, 'existing host secret received on stdin']
                                 if password_required else [command])
                    self.assertEqual(log.read_text().splitlines(), expected)

    def test_dependency_only_mode_uses_existing_bootstrap_and_stops_before_build(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp); commands = root / 'bin'; commands.mkdir()
            log = root / 'commands.log'
            for name in ('apt-get', 'apt-cache', 'gcc-14', 'g++-14', 'add-apt-repository', 'sudo',
                         'cmake', 'python3', 'sima-cli', 'git', 'rm'):
                script = commands / name
                script.write_text('''#!/bin/bash
printf '%s %s\\n' "${0##*/}" "$*" >> "$COMMAND_LOG"
case "${0##*/}" in
  apt-get|apt-cache) exit 0 ;;
  sudo) exec "$@" ;;
  *) echo 'unexpected post-bootstrap command' >&2; exit 99 ;;
esac
''')
                script.chmod(0o755)
            preserved = root / 'existing-build'; preserved.mkdir()
            (preserved / 'keep').write_text('must not clean in dependency-only mode')
            env = {'PATH': str(commands) + ':/usr/bin:/bin', 'HOME': str(root),
                   'COMMAND_LOG': str(log)}
            argv = ['bash', str(ROOT / 'build.sh'), '--python', '--install-deps-only',
                    '--clean', '--build-dir', str(preserved)]
            result = subprocess.run(argv, env=env, text=True, capture_output=True)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertTrue((preserved / 'keep').is_file())
            calls = log.read_text()
            self.assertIn('apt-get update', calls)
            self.assertIn('apt-get install -y --no-install-recommends build-essential', calls)
            self.assertIn('python3-venv', calls)
            self.assertNotIn('gcc-14', calls)
            self.assertNotIn('g++-14', calls)
            self.assertNotIn('add-apt-repository', calls)
            self.assertNotIn('software-properties-common', calls)
            executed = {line.split()[0] for line in calls.splitlines()}
            self.assertFalse(executed.intersection({'cmake', 'python3', 'sima-cli', 'git', 'rm'}))
            self.assertNotIn('dkms', calls)
            self.assertNotIn('simaai-pcie', calls)
            log.unlink()
            result = subprocess.run(argv, env={**env, 'CXXFLAGS': '-target-sdk-flag'},
                                    text=True, capture_output=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertFalse(log.exists(), 'SDK environment must fail before dependency installation')

    def test_installer_one_transaction_and_runtime_subset(self):
        source = (ROOT / 'scripts/install_pciehost.sh').read_text()
        self.assertIn('pcie_delivery.py', source)
        self.assertIn('closure_args+=(--runtime-only)', source)
        self.assertEqual(source.count('run_sudo apt-get "${apt_install_opts[@]}"'), 1)
        self.assertLess(source.index('package_list="$(python3'), source.index('run_sudo apt-get "${apt_install_opts[@]}"'))
        self.assertIn('closure_args+=(--extra-dependency "$dependency")', source)

    def test_build_consumes_staged_component_without_privileged_install(self):
        source = (ROOT / 'build.sh').read_text()
        block = source.split('GENAI_CMAKE_ARGS=()\n', 1)[1].split('\ncmake -S .', 1)[0]
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp)
            scheduler_dir = directory / 'private prefix/usr/lib/x86_64-linux-gnu/cmake/SimaScheduler'
            selection = directory / 'fixture.json'
            selection.write_text(json.dumps({'scheduler_dir': str(scheduler_dir), 'package_version': '1.2.3'}))
            script = r'''
set -euo pipefail
MAKE_DEB=ON; HOST_DISTRO=ubuntu24; DEB_ARCH=amd64
SCHEDULER_SPEC=latest; SCHEDULER_ENVIRONMENT=production; SCHEDULER_CANDIDATE=''
current_core_branch() { printf 'feature/native'; }
run_privileged() { echo 'unexpected privileged installation' >&2; exit 99; }
python3() {
  if [[ "$1" == scripts/acquire_scheduler.py ]]; then
    mkdir -p "$native_root/selected"
    cp "$fixture" "$native_root/selected/selection.json"
  else
    command python3 "$@"
  fi
}
GENAI_CMAKE_ARGS=()
''' + block + '\nprintf "%s\\n" "${GENAI_CMAKE_ARGS[@]}"\n'
            env = dict(os.environ, TMPDIR=temp, fixture=str(selection))
            result = subprocess.run(['bash', '-c', script], env=env, text=True,
                                    check=True, capture_output=True)
            self.assertEqual(result.stdout.splitlines(), [
                f'-DSimaScheduler_DIR={scheduler_dir}', '-DSIMAPCIE_SCHEDULER_PACKAGE_VERSION=1.2.3'])

    def test_install_list_delegates_complete_plan_before_emitting_paths(self):
        selection = {'distro': 'ubuntu24', 'architecture': 'amd64', 'commit': 'a' * 40}
        packages = ['/dist/scheduler.deb', '/dist/core.deb']
        argv = ['pcie_delivery.py', 'install-list', '--directory', '/dist',
                '--runtime-only', '--extra-dependency', 'python3-venv']
        for failure in (False, True):
            with self.subTest(provider_rejected=failure), patch.object(sys, 'argv', argv), \
                 patch.object(delivery, 'verify', return_value=(selection, packages)), \
                 patch.object(Path, 'read_text', return_value='ID=ubuntu\nVERSION_ID="24.04"\n'), \
                 patch.object(delivery.subprocess, 'check_output', return_value='amd64\n'), \
                 patch.object(delivery, 'load_provider') as provider, \
                 patch.object(sys, 'stdout', io.StringIO()) as output:
                if failure:
                    provider.return_value.validate_install_plan.side_effect = ValueError('Platform mismatch')
                    with self.assertRaisesRegex(ValueError, 'Platform mismatch'):
                        delivery.main()
                    self.assertEqual(output.getvalue(), '')
                else:
                    delivery.main()
                    self.assertEqual(output.getvalue().splitlines(), packages)
                provider.return_value.validate_install_plan.assert_called_once_with(
                    '/dist', packages, 'ubuntu24', 'amd64', 'a' * 40,
                    extra_dependencies=['python3-venv'])

    def test_platform_source_resource_never_becomes_an_install_package(self):
        for runtime_only in (False, True):
            with self.subTest(runtime_only=runtime_only), tempfile.TemporaryDirectory() as temp:
                root = Path(temp)
                candidate = root / 'host-candidate.json'
                candidate.write_text('{}')
                selection = {'profile': 'pcie-host', 'candidate_sha256': delivery.sha(candidate),
                             'resources': {}, 'distro': 'ubuntu24', 'architecture': 'amd64',
                             'commit': 'a' * 40, 'package_version': '1.0'}
                (root / 'scheduler-native-selection.json').write_text(json.dumps(selection))
                runtime = root / 'sima-pcie-host_0.6.0_amd64.deb'
                development = root / 'sima-pcie-host-dev_0.6.0_amd64.deb'
                runtime.touch(); development.touch()
                provider = Mock()
                provider.verify.return_value = {
                    'packages': {
                        'runtime': {'resource': 'scheduler.deb', 'payload': {'control': {'Version': '1.0'}}},
                        'development': {'resource': 'scheduler-dev.deb', 'payload': {'control': {'Version': '1.0'}}},
                    },
                    'platform_source': {'resource': 'official-platform-source.deb'},
                }
                provider.inspect_deb.side_effect = [
                    {'control': {'Package': 'sima-pcie-host', 'Version': '0.6.0'}},
                    {'control': {'Package': 'sima-pcie-host-dev', 'Version': '0.6.0'}},
                ]
                with patch.object(delivery, 'load_provider', return_value=provider), \
                     patch.object(delivery.subprocess, 'check_output', side_effect=[
                         'simaai-scheduler-pcie-host (= 1.0)',
                         'simaai-scheduler-pcie-host-dev (= 1.0)']):
                    _, packages = delivery.verify(root, runtime_only=runtime_only)
                expected = ['scheduler.deb']
                if not runtime_only: expected.append('scheduler-dev.deb')
                expected.append(runtime.name)
                if not runtime_only: expected.append(development.name)
                self.assertEqual([Path(path).name for path in packages], expected)
                provider.check_ownership.assert_called_once()

    def test_staging_delegates_provider_and_extracts_only_core_pair(self):
        selection = {'distro': 'ubuntu24', 'architecture': 'amd64', 'commit': 'a' * 40}
        packages = ['/dist/scheduler.deb', '/dist/scheduler-dev.deb',
                    '/dist/core.deb', '/dist/core-dev.deb']
        with tempfile.TemporaryDirectory() as temp:
            destination = Path(temp) / 'stage'
            with patch.object(delivery, 'verify', return_value=(selection, packages)), \
                 patch.object(delivery, 'load_provider') as provider, \
                 patch.object(delivery.subprocess, 'run') as extract:
                self.assertEqual(delivery.stage('/dist', destination), selection)
                provider.return_value.stage.assert_called_once_with(
                    Path('/dist'), destination, 'ubuntu24', 'amd64', 'a' * 40)
                self.assertEqual([call.args[0] for call in extract.call_args_list], [
                    ['dpkg-deb', '-x', '/dist/core.deb', str(destination)],
                    ['dpkg-deb', '-x', '/dist/core-dev.deb', str(destination)]])
                provider.return_value.preflight_installed.assert_not_called()
            destination.mkdir()
            with patch.object(delivery, 'verify', return_value=(selection, packages)), \
                 patch.object(delivery, 'load_provider') as provider:
                with self.assertRaisesRegex(ValueError, 'fresh private destination'):
                    delivery.stage('/dist', destination)
                provider.assert_not_called()

    def test_ci_stages_packages_without_device_installation(self):
        workflow = (ROOT.parent / '.github/workflows/vulcan-ci.yml').read_text()
        smoke = workflow.split('- name: Smoke test staged PCIe host packages and wheel', 1)[1]
        smoke = smoke.split('- name: Configure AWS credentials', 1)[0]
        self.assertIn('pcie_delivery.py stage', smoke)
        self.assertIn('-DCMAKE_PREFIX_PATH="${prefix}/usr"', smoke)
        self.assertIn('mv "${prefix}" "${prefix}-relocated"', smoke)
        self.assertIn('import pyneatpcie', smoke)
        self.assertNotIn('install_pciehost.sh', smoke)

    def test_exact_cmake_dependency_guard(self):
        source = (ROOT / 'CMakeLists.txt').read_text()
        self.assertIn('simaai-scheduler-pcie-host (= ${SIMAPCIE_SCHEDULER_PACKAGE_VERSION})', source)
        self.assertIn('simaai-scheduler-pcie-host-dev (= ${SIMAPCIE_SCHEDULER_PACKAGE_VERSION})', source)
        self.assertIn('NativePackageGuard.cmake', source)
        self.assertIn('set(CMAKE_CXX_STANDARD 20)', source)
        self.assertIn('set(CMAKE_CXX_STANDARD_REQUIRED ON)', source)
        self.assertNotIn('libstdc++6 (>= 14)', source)

    def test_default_native_compiler_reaches_required_scheduler_component(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            package = root / 'scheduler'; package.mkdir()
            (package / 'SimaSchedulerConfig.cmake').write_text(
                'if(NOT SimaScheduler_FIND_COMPONENTS STREQUAL "pcie_host;pcie_service_headers")\n'
                '  message(FATAL_ERROR "wrong Scheduler component selection")\n'
                'endif()\n'
                'message(FATAL_ERROR "native compiler reached required Scheduler components")\n')
            # Exercise real CMake/compiler discovery without inherited SDK flags.
            # The component seam stops configuration before any provider loading.
            result = subprocess.run(
                ['cmake', '-S', str(ROOT), '-B', str(root / 'build'),
                 '-DSimaScheduler_DIR=' + str(package)],
                env={'PATH': '/usr/bin:/bin', 'HOME': str(root)},
                text=True, capture_output=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn('native compiler reached required Scheduler components',
                          result.stdout + result.stderr)
            source = (ROOT / 'build.sh').read_text()
            self.assertNotIn('-DCMAKE_CXX_COMPILER=', source)
            self.assertNotIn('ppa:ubuntu-toolchain-r/test', source)

    def test_acquisition_selects_exact_native_profile_and_stages_verified_commit(self):
        commit = 'a' * 40
        for distro in ('ubuntu22', 'ubuntu24'):
            for arch in ('amd64', 'arm64'):
                with self.subTest(distro=distro, arch=arch), tempfile.TemporaryDirectory() as temp:
                    root = Path(temp) / 'selected'
                    candidate = root / 'candidate'
                    core = Path(temp) / 'core'
                    (core / 'deps').mkdir(parents=True)
                    (core / 'deps/manifest.json').write_text(
                        json.dumps({'scheduler': {'policy': 'snap'}}))

                    def acquire(*args, **kwargs):
                        # The transport seam represents an already hash-verified
                        # publication; the real entry point must stage its commit.
                        candidate.mkdir()
                        (candidate / 'host-candidate.json').write_text('{}')
                        (candidate / 'native_artifacts.py').write_text(
                            'import hashlib, json\n'
                            'def sha(path):\n'
                            '    return hashlib.sha256(path.read_bytes()).hexdigest()\n'
                            'def stage(candidate, prefix, distro, arch, commit):\n'
                            '    prefix.mkdir()\n'
                            '    (prefix / "arguments.json").write_text(json.dumps([distro, arch, commit]))\n'
                            '    return {"packages": {"runtime": {"payload": {"control": {"Version": "0.1.0"}}}}}\n')
                        return {'commit': commit, 'branch': 'feature/native'}

                    argv = ['acquire_scheduler.py', '--cli', 'test-cli', '--branch', 'feature/native',
                            '--spec', 'latest', '--environment', 'production', '--distro', distro,
                            '--arch', arch, '--output', str(root)]
                    # This fixture models a branch checkout, regardless of the
                    # release tag inherited from the CI environment or Git.
                    with patch('scheduler_dependency.current_core_tag', return_value=''), \
                         patch.object(acquisition, 'CORE', core), \
                         patch.object(sys, 'argv', argv), patch.object(sys, 'stdout', io.StringIO()), \
                         patch('scheduler_dependency.acquire', side_effect=acquire) as transport:
                        acquisition.main()
                    transport.assert_called_once_with(
                        'test-cli', 'scheduler', 'feature/native', 'latest', 'production', candidate,
                        package_path=f'pcie-host-{distro}-{arch}')
                    self.assertEqual(json.loads((root / 'prefix/arguments.json').read_text()),
                                     [distro, arch, commit])
                    selection = json.loads((root / 'selection.json').read_text())
                    self.assertEqual((selection['distro'], selection['architecture'], selection['commit']),
                                     (distro, arch, commit))
                    self.assertEqual(selection['package_version'], '0.1.0')

    def test_selected_environment_reaches_native_acquisition(self):
        source = (ROOT / 'build.sh').read_text()
        parser = source.split('while [[ $# -gt 0 ]]; do', 1)[1].split('\ndone\n', 1)[0]
        parser = 'while [[ $# -gt 0 ]]; do' + parser + '\ndone\n'
        for environment in ('production', 'staging', 'dev'):
            with self.subTest(environment=environment):
                command = 'set -eu; SCHEDULER_ENVIRONMENT=production; ' + parser + 'printf "%s" "$SCHEDULER_ENVIRONMENT"'
                result = subprocess.run(['bash', '-c', command, 'parser-test', '--scheduler-environment', environment],
                                        check=True, text=True, capture_output=True)
                self.assertEqual(result.stdout, environment)
        self.assertIn('--environment "$SCHEDULER_ENVIRONMENT"', source)

    def test_candidate_hash_checked_before_provider_execution(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp); candidate = root / 'candidate'; candidate.mkdir()
            (candidate / 'host-candidate.json').write_text('{}')
            selection = root / 'selection.json'
            selection.write_text(json.dumps({'candidate': str(candidate), 'candidate_sha256': '0' * 64}))
            with patch.object(delivery, 'load_provider') as provider:
                with self.assertRaises(ValueError): delivery.compose(selection, root / 'dist')
                provider.assert_not_called()

    def test_composition_preserves_provider_bytes_and_ownership(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp); candidate = root / 'candidate'; candidate.mkdir()
            (candidate / 'native_artifacts.py').write_text('# producer helper test seam\n')
            helper = candidate / 'native_artifacts.py'
            (candidate / 'host-candidate.json').write_text(json.dumps({'resources': {'native_artifacts.py': {'sha256': delivery.sha(helper), 'size': helper.stat().st_size}}}))
            (candidate / 'platform.deb').write_bytes(b'authentic bytes represented by a unit seam')
            resources = {'platform.deb': {'sha256': delivery.sha(candidate / 'platform.deb'), 'size': (candidate / 'platform.deb').stat().st_size}}
            selection = {'schema_version': 1, 'profile': 'pcie-host', 'candidate': str(candidate),
                         'candidate_sha256': delivery.sha(candidate / 'host-candidate.json'), 'distro': 'ubuntu24',
                         'architecture': 'amd64', 'branch': 'feature/native', 'commit': '1' * 40, 'package_version': '1.0'}
            path = root / 'selection.json'; path.write_text(json.dumps(selection))
            with patch.object(delivery, 'load_provider') as provider:
                provider.return_value.verify.return_value = {'resources': resources}
                delivery.compose(path, root / 'out')
                provider.return_value.verify.assert_called_once_with(candidate, 'ubuntu24', 'amd64', '1' * 40)
            self.assertEqual((root / 'out/platform.deb').read_bytes(), (candidate / 'platform.deb').read_bytes())
            self.assertFalse((root / 'out/usr').exists())
            (root / 'out/platform.deb').write_bytes(b'collision')
            with patch.object(delivery, 'load_provider') as provider:
                provider.return_value.verify.return_value = {'resources': resources}
                with self.assertRaises(ValueError): delivery.compose(path, root / 'out')


if __name__ == '__main__': unittest.main()
