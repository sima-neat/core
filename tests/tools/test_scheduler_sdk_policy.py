"""Receipt selection and LLiMa compatibility without network or SDK mutation."""
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'tools/ci'))
import scheduler_sdk_policy as policy
sys.path.insert(0, str(Path(__file__).resolve().parent))
import manifest_receipt

CORE = {'platform-version': '3.0.0', 'sdk': {'channel': 'develop'}}
RUNNER = '1.0.0+fixture.aaaaaaaaaaaa'
OTHER_RUNNER = '1.0.0+fixture.bbbbbbbbbbbb'


@pytest.fixture
def core_manifest(tmp_path):
    manifest = tmp_path / 'core-manifest.json'
    manifest.write_text(json.dumps(CORE))
    return manifest


def receipt(firmware='3.0.0_master_B2372', version='3.0.0~pre2372'):
    return dict(CORE, elxr_version=firmware, **{'sysroot-version': version})


@pytest.mark.parametrize('firmware,version', [
    ('3.0.0_master_B2372', '3.0.0~pre2372'),
    ('3.0.0_master_B2400', '3.0.0~pre2400'),
    ('3.0.0_develop_B2121', '3.0.0~git202610140145.e5ece50-2121'),
])
def test_inherit_firmware_and_exact_version_without_core_pin(firmware, version):
    selected = receipt(firmware, version)
    assert policy.validate(selected, CORE) == selected
    assert 'elxr_version' not in CORE


@pytest.mark.parametrize('update', [
    {'elxr_version': None}, {'elxr_version': 'malformed'},
    {'elxr_version': '3.0.0_master_B2371'}, {'sysroot-version': None},
    {'sysroot-version': '3.0.0~git202610140145.e5ece50-2372'},
    {'platform-version': '2.0.0'}, {'sdk': {'channel': 'official'}},
])
def test_reject_missing_or_conflicting_scheduler_policy(update):
    with pytest.raises(ValueError):
        policy.validate(dict(receipt(), **update), CORE)


def fixture(directory, update=None, runner=None):
    manifest = dict(CORE, elxr_version='3.0.0_master_B2372')
    manifest.update(update or {})
    (directory / 'llima-package-manifest.json').write_text(json.dumps(manifest))
    if runner is not None:
        (directory / policy.LOCK).write_text(json.dumps({'packages': {'simaai-runner': {'version': runner}}}))
    for role in ('core', 'dev', 'cli'):
        (directory / f'sima-lmm-0.6.0-Linux-{role}.deb').write_bytes(role.encode())
    metadata = {'resources-checksum': {p.name: policy.digest(p) for p in directory.iterdir()}}
    (directory / 'metadata.json').write_text(json.dumps(metadata))


def test_llima_matching_publication_and_cached_evidence(tmp_path):
    fixture(tmp_path)
    policy.check_llima(receipt(), tmp_path)
    (tmp_path / 'metadata.json').unlink()
    policy.check_llima(receipt(), tmp_path)


def test_llima_rebuilt_in_place_refreshes_cached_metadata(tmp_path):
    fixture(tmp_path)
    policy.check_llima(receipt(), tmp_path)
    cached = tmp_path / 'llima-policy-metadata.json'
    previous = cached.read_bytes()
    root = tmp_path / 'metadata.json'
    metadata = json.loads(root.read_text())
    for package in tmp_path.glob('*.deb'):
        package.write_bytes(package.read_bytes() + b' rebuilt')
        metadata['resources-checksum'][package.name] = policy.digest(package)
    root.write_text(json.dumps(metadata))
    current = root.read_bytes()
    assert cached.read_bytes() == previous != current

    policy.check_llima(receipt(), tmp_path)

    assert root.read_bytes() == cached.read_bytes() == current
    root.unlink()
    policy.check_llima(receipt(), tmp_path)


@pytest.mark.parametrize('resource', [None, 'llima-package-manifest.json',
                                    'sima-lmm-0.6.0-Linux-core.deb',
                                    'sima-lmm-0.6.0-Linux-dev.deb',
                                    'sima-lmm-0.6.0-Linux-cli.deb'])
def test_invalid_current_metadata_does_not_fall_back_to_cache(tmp_path, resource):
    fixture(tmp_path)
    policy.check_llima(receipt(), tmp_path)
    cached = tmp_path / 'llima-policy-metadata.json'
    previous = cached.read_bytes()
    root = tmp_path / 'metadata.json'
    metadata = json.loads(root.read_text())
    if resource is None:
        root.write_text('not JSON')
    else:
        metadata['resources-checksum'][resource] = '0' * 64
        root.write_text(json.dumps(metadata))

    with pytest.raises(ValueError):
        policy.check_llima(receipt(), tmp_path)
    assert cached.read_bytes() == previous


@pytest.mark.parametrize('update', [
    {'elxr_version': '3.0.0_master_B2371'}, {'elxr_version': None},
    {'platform-version': '2.0.0'}, {'sdk': {'channel': 'official'}},
])
def test_reject_llima_incompatible_firmware_or_sdk(tmp_path, update):
    fixture(tmp_path, update)
    with pytest.raises(ValueError, match='differs from selected Scheduler'):
        policy.check_llima(receipt(), tmp_path)


def test_llima_without_runner_lock_is_not_compared(tmp_path):
    fixture(tmp_path)
    policy.check_llima(receipt(), tmp_path, RUNNER)


@pytest.mark.parametrize('cached_only', [False, True])
def test_llima_built_on_selected_runner_is_admitted(tmp_path, cached_only):
    fixture(tmp_path, runner=RUNNER)
    policy.check_llima(receipt(), tmp_path, RUNNER)
    if cached_only:
        (tmp_path / 'metadata.json').unlink()
    policy.check_llima(receipt(), tmp_path, RUNNER)
    policy.check_llima(receipt(), tmp_path)


def test_llima_built_on_other_runner_is_rejected(tmp_path):
    fixture(tmp_path, runner=OTHER_RUNNER)
    with pytest.raises(ValueError, match=re.escape(f'LLiMa was built on simaai-runner {OTHER_RUNNER}, '
                                                   f'but the selected Scheduler set provides simaai-runner {RUNNER}')
                       + '.*using --no-llima$'):
        policy.check_llima(receipt(), tmp_path, RUNNER)
    assert not (tmp_path / 'llima-policy-metadata.json').exists()


def test_declared_runner_lock_is_read_only_for_a_comparison(tmp_path):
    fixture(tmp_path, runner=RUNNER)
    (tmp_path / policy.LOCK).write_text('{}')
    metadata = json.loads((tmp_path / 'metadata.json').read_text())
    metadata['resources-checksum'][policy.LOCK] = policy.digest(tmp_path / policy.LOCK)
    (tmp_path / 'metadata.json').write_text(json.dumps(metadata))
    policy.check_llima(receipt(), tmp_path)


@pytest.mark.parametrize('state', ['missing', 'tampered'])
def test_declared_runner_lock_must_match_publication(tmp_path, state):
    fixture(tmp_path, runner=OTHER_RUNNER)
    lock = tmp_path / policy.LOCK
    if state == 'missing':
        lock.unlink()
    else:
        lock.write_text(json.dumps({'packages': {'simaai-runner': {'version': RUNNER}}}))
    with pytest.raises(ValueError, match='LLiMa Runner lock differs from its publication'):
        policy.check_llima(receipt(), tmp_path, RUNNER)


@pytest.mark.parametrize('name', ['llima-package-manifest.json', 'sima-lmm-0.6.0-Linux-core.deb',
                                  'sima-lmm-0.6.0-Linux-dev.deb', 'sima-lmm-0.6.0-Linux-cli.deb'])
@pytest.mark.parametrize('cached_only', [False, True])
def test_reject_swapped_or_missing_publication_bytes(tmp_path, name, cached_only):
    fixture(tmp_path)
    policy.check_llima(receipt(), tmp_path)
    if cached_only:
        (tmp_path / 'metadata.json').unlink()
    target = tmp_path / name
    original = target.read_bytes()
    target.write_bytes(original + b' ')
    with pytest.raises(ValueError, match='differs from'):
        policy.check_llima(receipt(), tmp_path)
    target.unlink()
    with pytest.raises((ValueError, FileNotFoundError)):
        policy.check_llima(receipt(), tmp_path)


def test_llima_checked_before_installation_and_policy_retained_after_packaging():
    source = (ROOT / 'build.sh').read_text()
    ensure = source.split('ensure_neat_llima() {', 1)[1].split('ensure_neat_llima_headers()', 1)[0]
    assert ensure.index('scheduler_sdk_policy.py') < ensure.index('dpkg-deb -x')
    main = source.split('main() {', 1)[1]
    assert main.index('generate_package_metadata_if_requested') < main.index('--output dist/scheduler-sdk-policy.json')


@pytest.mark.parametrize('role', ['core', 'dev', 'cli'])
@pytest.mark.parametrize('root_state', ['valid', 'missing', 'tampered', 'duplicate', 'runner-mismatch', 'docs-only'])
def test_llima_installs_and_caches_only_validated_root_packages(tmp_path, core_manifest, role, root_state):
    publication = tmp_path / 'local publication'
    publication.mkdir()
    fixture(publication, runner=RUNNER if root_state == 'valid' else OTHER_RUNNER)
    backend = tmp_path / 'backend'
    if root_state != 'docs-only':
        backend.mkdir()
        (backend / 'resolved_manifest.json').write_text(json.dumps({'runner': {'debian_version': RUNNER}}))
    package = publication / f'sima-lmm-0.6.0-Linux-{role}.deb'
    nested = publication / 'build' / package.name
    nested.parent.mkdir()
    nested.write_bytes(b'stale nested package')
    assert str(nested) < str(package)
    if root_state == 'missing':
        package.unlink()
    elif root_state == 'tampered':
        package.write_bytes(b'unpublished root bytes')
    elif root_state == 'duplicate':
        (publication / f'sima-lmm-0.5.0-Linux-{role}.deb').write_bytes(b'duplicate')

    cache = tmp_path / 'cache'
    sysroot = tmp_path / 'sysroot'
    for name in ('cmake/SimaLMM/SimaLMMConfig.cmake', 'libsima_lmm_runtime.so'):
        path = sysroot / 'usr/lib/aarch64-linux-gnu' / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    source = (ROOT / 'build.sh').read_text()
    start = source.index('ensure_neat_llima() {')
    function = source[start:source.index('\n}\n', start) + 2]
    # Run the real selection, validation and cache copy, mocking installation.
    script = '''set -euo pipefail
resolve_neat_llima_ref() { NEAT_LLIMA_REQUESTED_REF=develop:fixture; }
fetch_neat_llima_vulcan_artifacts() { echo 'unexpected download' >&2; return 99; }
ensure_llima_sdk_sysroot_deps() { :; }
run_privileged() { echo 'unexpected privileged operation' >&2; return 99; }
modify_sysroot() { "$@"; }
dpkg-deb() {
  [[ "$1" == -x && "$3" == "$SYSROOT" ]] || return 99
  printf '%s\\n' "$2" >> "$TEST_TMP/extracted"
}
mktemp() { command mktemp -d "$TEST_TMP/work.XXXXXX"; }
python3() {
  if [[ "$1" == tools/build_dependencies.py ]]; then
    printf '%s\\n' "$SCHEDULER_POLICY"
  elif [[ "$1" == tools/ci/scheduler_sdk_policy.py ]]; then
    command python3 "$@" --core-manifest "$CORE_MANIFEST"
  else
    command python3 "$@"
  fi
}
'''
    run = lambda: subprocess.run(['/bin/bash', '-c', script + function + '\nensure_neat_llima\n'],
                            cwd=ROOT, text=True, capture_output=True,
                            env={'PATH': '/usr/bin:/bin', 'TEST_TMP': str(tmp_path),
                                 'CORE_MANIFEST': str(core_manifest), 'PYTHONDONTWRITEBYTECODE': '1',
                                 'NEAT_LLIMA_ARTIFACT_DIR': str(publication),
                                 'NEAT_DEPS_DIR': str(tmp_path), 'NEAT_LLIMA_DEB_DIR': str(cache),
                                 'NEAT_BACKEND_DIR': str(backend),
                                 'DOCS_ONLY': 'ON' if root_state == 'docs-only' else 'OFF',
                                 'REPO_ROOT': str(ROOT), 'ELXR_SDK': 'ON', 'SYSROOT': str(sysroot),
                                 'NEAT_SYSROOT_LLIMA_RECORD': 'var/lib/sima-neat/llima.sha256',
                                 'SCHEDULER_POLICY': json.dumps(receipt())})
    result = run()
    if root_state not in ('valid', 'docs-only'):
        assert result.returncode != 0, result.stdout
        if root_state == 'missing':
            assert 'debs were not found' in result.stderr
        elif root_state == 'runner-mismatch':
            assert f'LLiMa was built on simaai-runner {OTHER_RUNNER}' in result.stderr
        else:
            assert 'differs from the firmware publication' in result.stderr
        assert not cache.exists()
        assert not (sysroot / 'var/lib/sima-neat/llima.sha256').exists()
        assert not (tmp_path / 'extracted').exists()
        return
    assert result.returncode == 0, result.stderr
    expected = [str(publication / f'sima-lmm-0.6.0-Linux-{r}.deb') for r in ('core', 'dev')]
    assert (tmp_path / 'extracted').read_text().splitlines() == expected
    assert (sysroot / 'var/lib/sima-neat/llima.sha256').read_text().splitlines() == [
        hashlib.sha256(Path(deb).read_bytes()).hexdigest() for deb in expected]
    # A rebuild with the same packages skips the unpack.
    result = run()
    assert result.returncode == 0, result.stderr
    assert 'already in eLxr sysroot' in result.stdout
    assert (tmp_path / 'extracted').read_text().splitlines() == expected
    for root_package in publication.glob('*.deb'):
        assert (cache / root_package.name).read_bytes() == root_package.read_bytes()
    assert (cache / policy.LOCK).read_bytes() == (publication / policy.LOCK).read_bytes()
    policy.check_llima(receipt(), cache, RUNNER if root_state == 'valid' else None)


@pytest.mark.parametrize('runner', [None, RUNNER, OTHER_RUNNER])
def test_remote_policy_uses_selected_immutable_llima_commit(tmp_path, core_manifest, monkeypatch, runner):
    fixture(tmp_path, runner=runner)
    published = {name: (tmp_path / name).read_bytes()
                 for name in ('llima-package-manifest.json', 'metadata.json', policy.LOCK)
                 if (tmp_path / name).exists()}
    for name in published:
        (tmp_path / name).unlink()
    (tmp_path / 'cohort.json').write_text(json.dumps({'runner': {'debian_version': RUNNER}}))
    calls = []

    def acquire(cli, component, branch, commit, environment, output, **kwargs):
        calls.append((component, branch, commit, kwargs['resource_pattern']))
        output.mkdir()
        (output / 'metadata.json').write_bytes(published['metadata.json'])
        name = 'llima-package-manifest.json' if 'manifest' in kwargs['resource_pattern'] else policy.LOCK
        (output / name).write_bytes(published[name])

    monkeypatch.setattr(policy, 'acquire', acquire)
    monkeypatch.setattr(sys, 'argv', ['policy', '--policy-json', json.dumps(receipt()),
        '--core-manifest', str(core_manifest), '--llima-dir', str(tmp_path), '--llima-selector', 'develop:' + 'a' * 40,
        '--environment', 'production', '--output', str(tmp_path / 'scheduler-policy.json'),
        '--cohort-receipt', str(tmp_path / 'cohort.json')])
    if runner == OTHER_RUNNER:
        with pytest.raises(ValueError, match='LLiMa was built on simaai-runner'):
            policy.main()
    else:
        policy.main()
        assert json.loads((tmp_path / 'scheduler-policy.json').read_text()) == receipt()
    expected = [('llima', 'develop', 'a' * 40, r'llima-package-manifest\.json')]
    if runner is not None:
        expected.append(('llima', 'develop', 'a' * 40, r'resolved\-dependencies\.lock\.json'))
        assert (tmp_path / policy.LOCK).read_bytes() == published[policy.LOCK]
    assert calls == expected


def test_release_scheduler_accepts_matching_llima_without_duplicate_sysroot_pin(tmp_path):
    selected = receipt('3.0.0_master_B2499', '3.0.0')
    selected['sdk'] = {'channel': 'develop', 'sysroot-version': '3.0.0'}
    fixture(tmp_path, {'elxr_version': selected['elxr_version']})
    policy.check_llima(selected, tmp_path)
    fixture(tmp_path, {'elxr_version': selected['elxr_version'],
                       'sdk': {'channel': 'develop', 'sysroot-version': '3.0.1'}})
    with pytest.raises(ValueError, match='LLiMa sdk differs'):
        policy.check_llima(selected, tmp_path)


def test_current_core_requires_its_declared_scheduler_build():
    core = manifest_receipt.committed()
    selected = dict(core, **{'sysroot-version': manifest_receipt.receipt(core)})
    assert policy.validate(selected, core) == selected
    line, branch, build = manifest_receipt.identity(core)
    neighbour = dict(core, elxr_version=f'{line}_{branch}_B{build + 1}')
    wrong = dict(neighbour, **{'sysroot-version': manifest_receipt.receipt(neighbour)})
    with pytest.raises(ValueError, match='Core firmware declaration'):
        policy.validate(wrong, core)


@pytest.mark.parametrize('firmware, expected', [(None, 'develop'), ('3.1.0_develop_B3393', '3.1.0-prep')])
def test_unpublished_branch_uses_matching_scheduler_and_llima(tmp_path, monkeypatch, firmware, expected):
    import scheduler_dependency as scheduler

    manifest = {'scheduler': {'policy': 'snap'}, 'platform-version': '3.1.0'}
    if firmware:
        manifest['elxr_version'] = firmware
    (tmp_path / 'deps').mkdir()
    (tmp_path / 'deps/manifest.json').write_text(json.dumps(manifest))
    attempts = []

    def acquire(cli, repo, branch, spec, environment, output, **kwargs):
        attempts.append(branch)
        if branch == 'topic':
            raise scheduler.PublicationResolutionError(1, 'resolve')

    monkeypatch.setattr(scheduler, 'current_core_tag', lambda core: '')
    monkeypatch.setattr(scheduler, 'branch_is_unpublished', lambda *args: True)
    monkeypatch.setattr(scheduler, 'acquire', acquire)
    scheduler.acquire_scheduler('cli', tmp_path, 'topic', '', 'production', tmp_path)
    assert attempts == ['topic', expected]

    source = (ROOT / 'build.sh').read_text()
    fetch = source[source.index('fetch_neat_llima_vulcan_artifacts()'):source.index('ensure_neat_llima()')]
    script = """
set -eu
REPO_ROOT=$1
NEAT_DEPS_MANIFEST=deps/manifest.json
NEAT_LLIMA_SNAP_POLICY=ON
NEAT_LLIMA_SNAP_TAG_POLICY=OFF
NEAT_VULCAN_ENV=production
NEAT_LLIMA_VULCAN_REPOSITORY=llima
NEAT_VULCAN_BASE_URL=
SIMA_CLI_BIN=cli
require_sima_cli_neat_install() { :; }
cli() {
  echo "$*" >> calls
  [[ "$*" != *"llima@topic:latest"* ]] || return 1
  echo '{"ref":"resolved","resolved_spec":"123456789abc"}'
}
""" + fetch + '\nfetch_neat_llima_vulcan_artifacts topic:latest package'
    subprocess.run(['bash', '-c', script, 'test', str(ROOT)], cwd=tmp_path, check=True)
    assert f'llima@{expected}:latest' in (tmp_path / 'calls').read_text().splitlines()[1]
