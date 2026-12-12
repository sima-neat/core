"""Release bundles bind the source revision through the hashed Core receipt."""
import importlib.util
import io
import hashlib
import json
import os
import shutil
import subprocess
from pathlib import Path
import tarfile
from unittest.mock import patch

import pytest

ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location('release_assembly', ROOT / 'pcie_host/scripts/offline/assemble.py')
assembly = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(assembly)
SHA = 'a' * 40


def receipt():
    return {'version': '0.6.0', 'build': {
        'repository': 'sima-neat/core', 'git_ref': 'v0.6.0', 'git_ref_type': 'tag',
        'source_status': 'unavailable', 'git_dirty': None, 'git_sha': '',
        'ci_requested_git_sha': SHA}}


def publication(root, role, document=None, duplicate=False, link=False, version="0.6.0"):
    root.mkdir()
    runtime = f'sima-neat-{version}-Linux-core.deb' if role == 'card' else 'host.deb'
    # The subprocess seam below supplies the fsys tar stream, just as dpkg-deb
    # does. Hash verification and receipt parsing remain real.
    with tarfile.open(root / runtime, 'w') as archive:
        if document is not None:
            for _ in range(2 if duplicate else 1):
                data = json.dumps(document).encode()
                entry = tarfile.TarInfo('./usr/share/sima-neat/buildinfo.json')
                if link:
                    entry.type = tarfile.SYMTYPE
                    entry.linkname = 'other.json'
                    archive.addfile(entry)
                else:
                    entry.size = len(data)
                    archive.addfile(entry, io.BytesIO(data))
    (root / 'runtime.whl').write_bytes(b'wheel')
    metadata = {'version': version, 'resources': [runtime, 'runtime.whl']}
    metadata['resources-checksum'] = {name: assembly.sha(root / name) for name in metadata['resources']}
    if role == 'host':
        metadata['commit'] = SHA
    extra = root / f'sima-neat-{version}-Linux-extras.tar.gz'
    with tarfile.open(extra, 'w:gz') as archive:
        entry = tarfile.TarInfo('share/tutorials/README.md')
        entry.size = len(b'extras')
        archive.addfile(entry, io.BytesIO(b'extras'))
    metadata['selectable-resources'] = [{'resource': extra.name, 'checksum': assembly.sha(extra)}]
    (root / 'metadata.json').write_text(json.dumps(metadata))
    return {'publication': str(root), 'metadata_sha256': assembly.sha(root / 'metadata.json'),
            'core_revision': SHA[:12], 'image': 'sha256:' + 'b' * 64,
            'architecture': 'arm64' if role == 'card' else 'amd64',
            'os_id': 'elxr' if role == 'card' else 'ubuntu',
            'os_version': '26.04' if role == 'card' else '22.04'}


def fsys_tar(command, *, stdout, **kwargs):
    assert command[:2] == ['dpkg-deb', '--fsys-tarfile']
    stdout.write(Path(command[2]).read_bytes())


@pytest.mark.parametrize('scope', ['core', 'pcie'])
@pytest.mark.parametrize('source', ['archive', 'clean_git'])
def test_release_assembly_uses_exact_receipt_revision(tmp_path, scope, source):
    document = receipt()
    if source == 'clean_git':
        document['build'].update(source_status='clean', git_dirty=False, git_sha=SHA)
    targets = {'card': publication(tmp_path / 'card', 'card', document)}
    if scope == 'pcie':
        targets['host'] = publication(tmp_path / 'host', 'host')
    output = tmp_path / 'bundle'
    with patch.object(assembly.subprocess, 'run', side_effect=fsys_tar), patch.object(assembly, 'run') as docker:
        assembly.assemble({'scope': scope, 'targets': targets}, output)
    assert docker.call_count == 2 * len(targets)
    assert assembly.verify_bundle(output)['core_revision'] == SHA[:12]


@pytest.mark.parametrize('mutation', ['wrong_commit', 'dirty', 'wrong_version', 'wrong_ref',
                                     'wrong_repository', 'missing', 'duplicate', 'symlink'])
def test_bad_release_receipt_fails_before_any_container(tmp_path, mutation):
    document = receipt()
    if mutation == 'wrong_commit':
        document['build']['ci_requested_git_sha'] = 'c' * 40
    elif mutation == 'dirty':
        document['build'].update(source_status='dirty', git_dirty=True, git_sha=SHA)
    elif mutation == 'wrong_version':
        document['version'] = '0.5.0'
    elif mutation == 'wrong_ref':
        document['build']['git_ref'] = 'v0.5.0'
    elif mutation == 'wrong_repository':
        document['build']['repository'] = 'other/core'
    target = publication(tmp_path / 'card', 'card', None if mutation == 'missing' else document,
                         duplicate=mutation == 'duplicate', link=mutation == 'symlink')
    with patch.object(assembly.subprocess, 'run', side_effect=fsys_tar), patch.object(assembly, 'run') as docker:
        with pytest.raises(ValueError):
            assembly.assemble({'scope': 'core', 'targets': {'card': target}}, tmp_path / 'bundle')
    docker.assert_not_called()
    assert not (tmp_path / 'bundle').exists()


def test_cohort_source_receipt_retains_the_exact_build_tag(tmp_path):
    document = receipt()
    document['version'] = '1.0.0+b3120'
    document['build']['git_ref'] = 'v1.0.0_B3120'
    row = publication(tmp_path/'card', 'card', document, version='1.0.0+b3120')
    root = Path(row['publication'])
    metadata = json.loads((root/'metadata.json').read_text())
    with patch.object(assembly.subprocess, 'run', side_effect=fsys_tar):
        assert assembly.release_source_revision(root, metadata) == SHA
    bad = publication(tmp_path/'other', 'card', {**document, 'build': {
        **document['build'], 'git_ref': 'v1.0.0_B3125'}}, version='1.0.0+b3120')
    with patch.object(assembly.subprocess, 'run', side_effect=fsys_tar):
        with pytest.raises(ValueError, match='source receipt differs'):
            assembly.release_source_revision(Path(bad['publication']), metadata)


DAILY = {'package-version': '1.0.0', 'elxr_version': '3.1.0_develop_B3393', 'sdk': {'channel': 'develop'}}
PRERELEASE = {'package-version': '1.0.0', 'elxr_version': '3.0.1_master_B2722', 'sdk': {'channel': 'develop'}}
OFFICIAL = {'package-version': '1.0.0', 'elxr_version': '3.0.1_master_B2796',
            'sdk': {'channel': 'develop', 'sysroot-version': '3.0.1'}}
ACCEPTED = [('v1.0.0_B3393', DAILY, '1.0.0+b3393'), ('v1.0.0_B2722', PRERELEASE, '1.0.0+b2722'),
            ('v1.0.0', OFFICIAL, '1.0.0')]
REFUSED = [('v1.0.0_B3120', DAILY), ('v1.1.0_B3393', DAILY), ('v1.0.0', DAILY),
           ('v1.0.0_B2796', OFFICIAL), ('v1.1.0', OFFICIAL), ('v1.0.0-rc1', DAILY)]


@pytest.fixture
def versioned_source(tmp_path, monkeypatch):
    """Run the real shell and CMake version logic against one manifest."""
    for name in ('GITHUB_REF_TYPE', 'GITHUB_REF_NAME', 'GITHUB_HEAD_REF', 'GITHUB_SHA'):
        monkeypatch.delenv(name, raising=False)
    fixture = tmp_path/'source'
    (fixture/'tools').mkdir(parents=True)
    (fixture/'deps').mkdir()
    for name in ('compute_version.sh', 'package_version.py', 'release_version.py'):
        shutil.copyfile(ROOT/'tools'/name, fixture/'tools'/name)
    cmake = (ROOT/'CMakeLists.txt').read_text()
    start = cmake.index('set(SIMANEAT_VERSION "${SIMANEAT_PACKAGE_BASE_VERSION}")')
    end = cmake.index('if (SIMANEAT_STRICT_WARNINGS)', start)
    script = tmp_path/'version.cmake'
    script.write_text('set(SIMANEAT_PACKAGE_BASE_VERSION "1.0.0")\n'+cmake[start:end]+
                      '\nfile(WRITE "${OUTPUT}" "${SIMANEAT_VERSION}")\n')

    def run():
        output = tmp_path/'version.txt'
        output.unlink(missing_ok=True)
        shell = subprocess.run(['bash', str(fixture/'tools/compute_version.sh')],
                               capture_output=True, text=True)
        native = subprocess.run(['cmake', f'-DOUTPUT={output}', '-P', str(script)], cwd=fixture,
                                capture_output=True, text=True)
        return shell, native, output.read_text() if output.exists() else None
    return fixture, run


@pytest.mark.parametrize('tag,manifest,expected', ACCEPTED)
def test_native_and_shell_release_version_stamping(tag, manifest, expected, versioned_source, monkeypatch):
    fixture, run = versioned_source
    (fixture/'deps/manifest.json').write_text(json.dumps(manifest))
    monkeypatch.setenv('GITHUB_REF_TYPE', 'tag')
    monkeypatch.setenv('GITHUB_REF_NAME', tag)
    monkeypatch.setenv('GITHUB_SHA', 'a'*40)
    shell, native, version = run()
    assert (shell.returncode, shell.stdout.strip()) == (0, expected), shell.stderr
    assert (native.returncode, version) == (0, expected), native.stderr


@pytest.mark.parametrize('tag,manifest', REFUSED)
def test_release_tag_that_disagrees_with_the_manifest_is_refused(tag, manifest, versioned_source, monkeypatch):
    fixture, run = versioned_source
    (fixture/'deps/manifest.json').write_text(json.dumps(manifest))
    monkeypatch.setenv('GITHUB_REF_TYPE', 'tag')
    monkeypatch.setenv('GITHUB_REF_NAME', tag)
    monkeypatch.setenv('GITHUB_SHA', 'a'*40)
    shell, native, version = run()
    assert shell.returncode != 0 and shell.stdout == '' and f'tag {tag}' in shell.stderr
    assert native.returncode != 0 and version is None and f'tag {tag}' in native.stderr


def test_local_checkout_uses_only_a_release_tag_that_agrees(versioned_source):
    fixture, run = versioned_source
    (fixture/'deps/manifest.json').write_text(json.dumps(DAILY))
    def git(*args):
        subprocess.run(['git', '-c', 'user.name=t', '-c', 'user.email=t@example.invalid',
                        '-c', 'commit.gpgsign=false', '-c', 'tag.gpgsign=false', *args], cwd=fixture, check=True)
    git('init', '-q', '-b', 'topic'); git('add', '.'); git('commit', '-qm', 'fixture')
    for tag in ('v1.0.0', 'v1.0.0_B3120', 'elxr_3.0.0_B2038'):
        git('tag', tag)
    shell, native, version = run()
    assert shell.stdout.strip() == version and version.startswith('1.0.0+topic.'), shell.stderr+native.stderr
    git('tag', 'v1.0.0_B3393')
    shell, native, version = run()
    assert shell.stdout.strip() == version == '1.0.0+b3393', shell.stderr+native.stderr


def test_branch_build_without_git_uses_the_event_identity(versioned_source, monkeypatch):
    fixture, run = versioned_source
    (fixture/'deps/manifest.json').write_text(json.dumps(DAILY))
    monkeypatch.setenv('GITHUB_REF_TYPE', 'branch')
    monkeypatch.setenv('GITHUB_REF_NAME', 'codex/Some_Branch')
    monkeypatch.setenv('GITHUB_SHA', 'a'*40)
    shell, native, version = run()
    assert shell.stdout.strip() == version == '1.0.0+codex-some-branch.'+'a'*12


def test_source_tree_builds_where_git_is_not_installed(versioned_source, tmp_path, monkeypatch):
    fixture, run = versioned_source
    (fixture/'deps/manifest.json').write_text(json.dumps(DAILY))
    path = tmp_path/'bin'
    path.mkdir()
    for name in ('bash', 'cmake', 'dirname', 'python3', 'sed', 'tr'):
        (path/name).symlink_to(shutil.which(name))
    monkeypatch.setenv('PATH', str(path))
    assert shutil.which('git') is None
    shell, native, version = run()
    assert shell.stdout.strip() == version == '1.0.0', shell.stderr+native.stderr


def test_shared_version_rule_is_the_unmodified_github_helper():
    # scripts/package_version.py in sima-neat/.github at 056e60bdbe8e15fff7c2a1c34dd046c53099b60f.
    digest = hashlib.sha256((ROOT / 'tools/package_version.py').read_bytes()).hexdigest()
    assert digest == 'd13a619e231389b1bb4c6e89ec41d125752e7ddbaab2be9d9afbd685379bed97'
