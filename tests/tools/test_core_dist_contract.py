"""Small artifact-set fixtures; deep dependency receipt tests live elsewhere."""
from __future__ import annotations

import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import platform
import copy
import re
import shutil
import struct
import subprocess
import sys
import tarfile
import textwrap
import venv
import zipfile
from unittest.mock import patch

import pytest

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location('verify_core_dist', ROOT / 'tools/ci/verify_core_dist.py')
verifier = importlib.util.module_from_spec(spec)
spec.loader.exec_module(verifier)


@pytest.fixture
def cli_launcher_layout(tmp_path):
    tools = tmp_path / 'tools'; tools.mkdir()
    for name in ('dirname', 'readlink'):
        (tools / name).symlink_to(shutil.which(name))
    cache = tmp_path / 'portable cache'
    selected = cache / '.sima-cli/.venv'
    venv.EnvBuilder(with_pip=False).create(selected)
    entry = selected / 'bin/sima-cli'
    entry.write_text('#!/usr/bin/env python3\n')
    entry.chmod(0o755)
    launcher = cache / 'bin/sima-cli'; launcher.parent.mkdir()
    # The installed Vulcan cache launcher's path-relative interpreter binding.
    launcher.write_text('''#!/usr/bin/env bash
set -euo pipefail
wrapper_dir="$(CDPATH= cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cache_root="$(CDPATH= cd -- "${wrapper_dir}/.." && pwd)"
exec "${cache_root}/.sima-cli/.venv/bin/python" "${cache_root}/.sima-cli/.venv/bin/sima-cli" "$@"
''')
    launcher.chmod(0o755)
    env = {key: value for key, value in os.environ.items()
           if key not in ('SIMA_CLI_BIN', 'SIMA_CLI_PYTHON', 'PYTHONPATH', 'PYTHONHOME')}
    env['PATH'] = str(tools)
    return selected, entry, launcher, env


def resolve_cli_python(layout, **overrides):
    _, _, launcher, env = layout
    # Run the actual resolver with a relocated cache path; never create or
    # mutate the real /mnt/vulcan installation in a host test.
    script = (ROOT / 'scripts/ci/verify_core_dist.sh').read_text()
    assert '${1:-/mnt/vulcan/bin/sima-cli}' in script
    resolver = script.split('\nroot=', 1)[0]
    return subprocess.run(['/bin/bash', '-c', resolver + '\nresolve_sima_cli_python "$1"',
                           'test', str(launcher)], env={**env, **overrides}, text=True, capture_output=True)


@pytest.mark.parametrize('selection', ['venv', 'path', 'symlink', 'portable', 'portable_path', 'fallback'])
def test_verifier_selects_python_from_installed_cli_layout(cli_launcher_layout, selection, tmp_path):
    selected, entry, launcher, env = cli_launcher_layout
    if selection == 'symlink':
        alias = tmp_path / 'sima-cli'; alias.symlink_to(entry)
        overrides = {'SIMA_CLI_BIN': str(alias)}
    elif selection in ('path', 'portable_path'):
        directory = entry.parent if selection == 'path' else launcher.parent
        overrides = {'PATH': str(directory) + os.pathsep + env['PATH']}
    elif selection == 'fallback':
        overrides = {}
    else:
        overrides = {'SIMA_CLI_BIN': str(entry if selection == 'venv' else launcher)}
    result = resolve_cli_python(cli_launcher_layout, **overrides)
    assert result.returncode == 0, result.stderr
    python = Path(result.stdout.strip())
    assert python.samefile(selected / 'bin/python')
    # Preserve venv identity, not just the underlying system executable.
    probe = subprocess.run([str(python), '-c', 'import sys; print(sys.prefix)'],
                           env=env, text=True, capture_output=True, check=True)
    assert Path(probe.stdout.strip()).resolve() == selected.resolve()
    if selection != 'fallback':
        help_result = subprocess.run(['/bin/bash', str(ROOT / 'scripts/ci/verify_core_dist.sh'), '--help'],
                                     env={**env, **overrides}, text=True, capture_output=True)
        assert help_result.returncode == 0, help_result.stderr
        assert '--expected-receipt' in help_result.stdout


def test_verifier_honors_explicit_python_without_cli(cli_launcher_layout):
    selected, _, _, env = cli_launcher_layout
    overrides = {'SIMA_CLI_PYTHON': str(selected / 'bin/python'), 'SIMA_CLI_BIN': '/missing/cli'}
    result = resolve_cli_python(cli_launcher_layout, **overrides)
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == str(selected / 'bin/python')
    result = subprocess.run(['/bin/bash', str(ROOT / 'scripts/ci/verify_core_dist.sh'), '--invalid-option'],
                            env={**env, **overrides}, text=True, capture_output=True)
    assert result.returncode == 2  # The real verifier's argparse failure is not masked.
    assert 'unrecognized arguments' in result.stderr


@pytest.mark.parametrize('override', ['SIMA_CLI_BIN', 'SIMA_CLI_PYTHON'])
def test_verifier_missing_explicit_selection_never_falls_back(cli_launcher_layout, override):
    result = resolve_cli_python(cli_launcher_layout, **{override: '/missing/selected'})
    assert result.returncode != 0
    assert f'explicit {override}' in result.stderr
    assert not result.stdout


@pytest.mark.parametrize('missing', ['pyvenv.cfg', 'bin/python', 'bin/sima-cli'])
def test_verifier_rejects_incomplete_portable_cli(cli_launcher_layout, missing):
    selected, _, launcher, _ = cli_launcher_layout
    (selected / missing).unlink()
    result = resolve_cli_python(cli_launcher_layout, SIMA_CLI_BIN=str(launcher))
    assert result.returncode != 0
    assert 'Python belonging to selected sima-cli' in result.stderr
    assert not result.stdout


def test_verifier_missing_cli_has_actionable_error(cli_launcher_layout):
    _, _, launcher, _ = cli_launcher_layout
    launcher.unlink()
    result = resolve_cli_python(cli_launcher_layout)
    assert result.returncode != 0
    assert 'Cannot locate sima-cli on PATH' in result.stderr
    assert not result.stdout


def test_verifier_unknown_explicit_layout_never_uses_other_cache(cli_launcher_layout, tmp_path):
    unrelated = tmp_path / 'other-cli'
    unrelated.write_text('#!/bin/sh\nexit 0\n'); unrelated.chmod(0o755)
    result = resolve_cli_python(cli_launcher_layout, SIMA_CLI_BIN=str(unrelated))
    assert result.returncode != 0
    assert 'Python belonging to selected sima-cli' in result.stderr
    assert not result.stdout


def test_verifier_missing_selected_schema_does_not_use_ambient_python(cli_launcher_layout, tmp_path):
    _, entry, _, env = cli_launcher_layout
    result = subprocess.run(['/bin/bash', str(ROOT / 'scripts/ci/verify_core_dist.sh'), '--dist', str(tmp_path)],
                            env={**env, 'SIMA_CLI_BIN': str(entry)}, text=True, capture_output=True)
    assert result.returncode != 0
    assert "No module named 'sima_cli'" in result.stderr


def fixture(root, metadata_name='sima-neat'):
    debs = {
        'sima-neat-1-Linux-core.deb': 'sima-neat',
        'sima-neat-1-Linux-dev.deb': 'sima-neat-dev',
        'kernels.deb': 'simaai-kernels-dev',
        'runner.deb': 'simaai-runner',
        'scheduler.deb': 'simaai-scheduler',
        'runtime-compat.deb': 'simaai-runtime',
        'dataflow.deb': 'neat-dataflow',
    }
    for name in [*debs, 'pyneat-1-py3-none-any.whl', 'install_neat_framework.sh', 'install_sentinel.sh', 'scheduler_platform_admission.py']:
        (root / name).write_bytes(name.encode())
    with zipfile.ZipFile(root / 'pyneat-1-py3-none-any.whl', 'w') as archive:
        archive.writestr('pyneat-1.dist-info/METADATA', 'Name: pyneat\nVersion: 1\n')
        archive.writestr('pyneat/__init__.py', '# public namespace')
    manifest = {'platform-version': '3.0.0', 'modelzoo-version': '2.1.3', 'abi-version': '4'}
    (root / 'manifest.json').write_text(json.dumps(manifest))
    (root / 'resolved-deps-manifest.json').write_text(json.dumps({
        'kernels': {'debian_version': '1'}, 'runner': {'debian_version': '1'},
        'scheduler': {'debian_version': '1'}, 'runtime_compat': {'debian_version': '1'},
        'dataflow': {'debian_version': '1', 'deb_sha256': verifier.digest(root / 'dataflow.deb')}}))
    (root / 'neat-install-manifest.txt').write_text('\n'.join([*debs, 'pyneat-1-py3-none-any.whl']) + '\n')
    extras = 'sima-neat-1-Linux-extras.tar.gz'
    with tarfile.open(root / extras, 'w:gz') as archive:
        for tree in ('tests', 'tutorials'):
            member = tarfile.TarInfo('./lib/sima-neat/' + tree + '/CTestTestfile.cmake')
            data = b'add_test(fixture /usr/bin/true)\n'
            member.size = len(data)
            archive.addfile(member, io.BytesIO(data))
    base = [*debs, 'pyneat-1-py3-none-any.whl', 'manifest.json', 'resolved-deps-manifest.json',
            'neat-install-manifest.txt', 'install_neat_framework.sh', 'install_sentinel.sh', 'scheduler_platform_admission.py']
    for name, resources, selectables in (
        ('metadata.json', base, [extras]), ('metadata-minimal.json', base, []),
        ('metadata-all.json', base + [extras], []), ('metadata-pyneat.json', ['pyneat-1-py3-none-any.whl'], []),
        ('metadata-extras.json', [extras], []),
    ):
        metadata = {'name': metadata_name, 'version': '1', 'release': '',
                    'platforms': [{'type': 'board', 'version': '3.0.0', 'compatible_with': ['modalix']},
                                  {'type': 'palette', 'version': '3.0.0'}],
                    'resources': resources,
                    'resources-checksum': {p: verifier.digest(root / p) for p in resources},
                    'selectable-resources': [{'resource': p, 'checksum': verifier.digest(root / p)} for p in selectables],
                    'installation': {'script': ':' if name in ('metadata-pyneat.json', 'metadata-extras.json') else './install_neat_framework.sh'}}
        (root / name).write_text(json.dumps(metadata))
    def controls(path, fields=('Package', 'Version', 'Architecture')):
        # neat-dataflow depends on the exact Runner it was built against: the dist's (Version 1).
        if tuple(fields) == ('Depends',):
            return {'Depends': 'libc6, simaai-runner (= 1)'} if debs[Path(path).name] == 'neat-dataflow' else {}
        return {'Package': debs[Path(path).name], 'Version': '1', 'Architecture': 'arm64'}
    return controls


def change(root, file, mutate):
    path = root / file
    value = json.loads(path.read_text())
    mutate(value)
    path.write_text(json.dumps(value))


def run(root, **kwargs):
    # Artifact-shape fixtures inject only the producer-owned description. Real
    # DEB extraction/authentication/delegation is exercised independently below.
    description = getattr(verifier.control, 'fixture_description', {
        'schema_version': 1, 'redistributed_provider_controls': [], 'platform_packages': {},
        'firmware': {'required': False, 'debian_package': None}})
    with patch.object(verifier, 'scheduler_platform_description', return_value=description) as describe:
        result = verifier.verify(root, validate_metadata=lambda _: None, **kwargs)
        describe.assert_called_once_with(root)
        return result


@pytest.mark.parametrize('metadata_name', ['sima-neat', 'gh:sima-neat/core'])
def test_golden_set_is_read_only(tmp_path, monkeypatch, metadata_name):
    monkeypatch.setenv('NEAT_PACKAGE_NAME', 'gh:foreign/core')
    controls = fixture(tmp_path, metadata_name=metadata_name)
    before = {p.name: (p.read_bytes(), p.stat().st_mtime_ns) for p in tmp_path.iterdir()}
    with patch.object(verifier, 'control', controls):
        assert run(tmp_path)['status'] == 'PASS'
    assert before == {p.name: (p.read_bytes(), p.stat().st_mtime_ns) for p in tmp_path.iterdir()}


@pytest.mark.parametrize('mutate,message', [
    (lambda value: value.pop('dataflow'), 'Missing dataflow receipt'),
    (lambda value: value['dataflow'].update(deb_sha256='0' * 64), 'Dataflow archive differs'),
    (lambda value: value['dataflow'].update(debian_version='2'), 'Missing/mismatched neat-dataflow'),
    (lambda value: value['runner'].update(debian_version='2'), 'neat-dataflow depends on'),
])
def test_dataflow_runtime_package_is_the_selected_one(tmp_path, mutate, message):
    # The Neat Dataflow runtime DEB in the dist is exactly the one build.sh selected (CONTRACT.md 5.6).
    controls = fixture(tmp_path)
    change(tmp_path, 'resolved-deps-manifest.json', mutate)
    with patch.object(verifier, 'control', controls), pytest.raises(verifier.ContractError, match=message):
        run(tmp_path)


@pytest.mark.parametrize('name', ['foreign', 'gh:foreign/core', 'gh:sima-neat/scheduler'])
def test_metadata_rejects_uniform_foreign_identity_even_from_environment(tmp_path, monkeypatch, name):
    monkeypatch.setenv('NEAT_PACKAGE_NAME', name)
    controls = fixture(tmp_path, metadata_name=name)
    with patch.object(verifier, 'control', controls), pytest.raises(verifier.ContractError) as error:
        run(tmp_path)
    assert 'Metadata variants disagree with Core package identity' in str(error.value)
    assert repr((name, '1')) in str(error.value)


@pytest.mark.parametrize('original,other', [
    ('sima-neat', 'gh:sima-neat/core'), ('gh:sima-neat/core', 'sima-neat')])
@pytest.mark.parametrize('filename', [
    'metadata.json', 'metadata-minimal.json', 'metadata-all.json',
    'metadata-pyneat.json', 'metadata-extras.json'])
def test_metadata_rejects_mixed_allowed_aliases(tmp_path, original, other, filename):
    controls = fixture(tmp_path, metadata_name=original)
    change(tmp_path, filename, lambda value: value.update(name=other))
    with patch.object(verifier, 'control', controls), pytest.raises(
            verifier.ContractError, match='Metadata variants disagree with Core package identity'):
        run(tmp_path)


@pytest.mark.parametrize('metadata_name', ['sima-neat', 'gh:sima-neat/core'])
@pytest.mark.parametrize('uniform', [False, True])
def test_metadata_version_must_match_actual_deb(tmp_path, metadata_name, uniform):
    controls = fixture(tmp_path, metadata_name=metadata_name)
    targets = list(tmp_path.glob('metadata*.json')) if uniform else [tmp_path / 'metadata-pyneat.json']
    for path in targets:
        change(tmp_path, path.name, lambda value: value.update(version='2'))
    with patch.object(verifier, 'control', controls), pytest.raises(verifier.ContractError) as error:
        run(tmp_path)
    assert 'Metadata variants disagree with Core package identity' in str(error.value)
    assert repr((metadata_name, '2')) in str(error.value)
    assert repr((metadata_name, '1')) in str(error.value)


@pytest.mark.parametrize('mutation', [
    lambda r: (r / 'manifest.json').write_text('{}'),
    lambda r: (r / 'runner.deb').unlink(),
    lambda r: (r / 'install_sentinel.sh').unlink(),
    lambda r: (r / 'scheduler_platform_admission.py').unlink(),
    lambda r: (r / 'install_sentinel.sh').write_bytes(b'changed installer'),
    lambda r: (r / 'scheduler.deb').unlink(),
    lambda r: (r / 'runtime-compat.deb').unlink(),
    lambda r: (r / 'pyneat-1-py3-none-any.whl').write_bytes(b'corrupt'),
    lambda r: change(r, 'metadata.json', lambda v: v['resources'].append(v['resources'][0])),
    lambda r: change(r, 'metadata.json', lambda v: v['resources-checksum'].pop('pyneat-1-py3-none-any.whl')),
    lambda r: change(r, 'metadata.json', lambda v: v['resources'].append('../escape')),
    lambda r: (r / 'neat-install-manifest.txt').write_text('foreign.deb\n'),
    lambda r: change(r, 'metadata-pyneat.json', lambda v: v['resources'].append('runner.deb')),
    lambda r: change(r, 'metadata.json', lambda v: v['platforms'].clear()),
    lambda r: change(r, 'metadata-minimal.json', lambda v: v.update(version='2')),
    lambda r: change(r, 'metadata.json', lambda v: v['selectable-resources'][0].update(checksum='0' * 64)),
])
def test_rejects_invalid_set(tmp_path, mutation):
    controls = fixture(tmp_path)
    mutation(tmp_path)
    with patch.object(verifier, 'control', controls), pytest.raises((verifier.ContractError, zipfile.BadZipFile)):
        run(tmp_path)


def test_expected_receipt_and_dependency_are_explicit(tmp_path):
    root = tmp_path / 'dist'; root.mkdir()
    controls = fixture(root)
    expected = tmp_path / 'expected'; expected.mkdir()
    (expected / 'runner.deb').write_bytes(b'changed producer bytes')
    (expected / 'receipt.json').write_text('{}')
    with patch.object(verifier, 'control', controls):
        with pytest.raises(verifier.ContractError, match='receipt differs'):
            run(root, expected_receipt=expected / 'receipt.json')
        with pytest.raises(verifier.ContractError, match='dependency differs'):
            run(root, expected_deb_dirs=[expected])


def test_missing_extras_tree(tmp_path):
    controls = fixture(tmp_path)
    extras = tmp_path / 'sima-neat-1-Linux-extras.tar.gz'
    with tarfile.open(extras, 'w:gz'):
        pass
    for name in ('metadata.json', 'metadata-all.json', 'metadata-extras.json'):
        def update(value):
            if extras.name in value['resources-checksum']:
                value['resources-checksum'][extras.name] = verifier.digest(extras)
            for entry in value['selectable-resources']:
                entry['checksum'] = verifier.digest(extras)
        change(tmp_path, name, update)
    with patch.object(verifier, 'control', controls), pytest.raises(verifier.ContractError, match='CTest tree'):
        run(tmp_path)


@pytest.mark.parametrize('name', [
    'lib/sima-neat/tutorials/CMakeFiles/tutorial.dir/example.cpp.o',
    'lib/sima-neat/tutorials/CMakeFiles',
    'lib/sima-neat/tutorials/CMakeCache.txt',
    'lib/sima-neat/tutorials/cmake_install.cmake',
    'lib/sima-neat/tests/fixture.obj',
])
def test_extras_rejects_generated_build_internals(tmp_path, name):
    controls = fixture(tmp_path)
    extras = tmp_path / 'sima-neat-1-Linux-extras.tar.gz'
    with tarfile.open(extras, 'w:gz') as archive:
        for member_name in ('lib/sima-neat/tests/CTestTestfile.cmake',
                            'lib/sima-neat/tutorials/CTestTestfile.cmake', name):
            member = tarfile.TarInfo(member_name)
            archive.addfile(member, io.BytesIO())
    for metadata in ('metadata.json', 'metadata-all.json', 'metadata-extras.json'):
        def update(value):
            if extras.name in value['resources-checksum']:
                value['resources-checksum'][extras.name] = verifier.digest(extras)
            for entry in value['selectable-resources']:
                entry['checksum'] = verifier.digest(extras)
        change(tmp_path, metadata, update)
    with patch.object(verifier, 'control', controls), pytest.raises(
            verifier.ContractError, match='generated build internals'):
        run(tmp_path)


def test_actual_tutorial_install_rules_preserve_targets_without_build_internals(tmp_path):
    """Exercise the real CMake rules, with tiny native sources, never run tutorials."""
    source = tmp_path / 'source'; source.mkdir()
    tutorials = source / 'tutorials'; tutorials.mkdir()
    rules = (ROOT / 'tutorials/CMakeLists.txt').read_text()
    (tutorials / 'CMakeLists.txt').write_text(rules)
    targets = dict(re.findall(r'add_tutorial\((\w+)\s+(\S+\.cpp)', rules))
    assert targets
    for relative in targets.values():
        path = tutorials / relative; path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text('extern "C" int dependency(); int main() { return dependency(); }\n')
    for relative in ('cmake/NeatGuardedTests.cmake', 'tools/hardware_test_supervisor.py',
                     'tutorials/build.sh', 'tutorials/run_with_modelzoo.sh',
                     'scripts/ci/prepare_model_browser_fixture.py'):
        path = source / relative; path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / relative, path)
    (tutorials / 'fixture.jpg').write_bytes(b'asset-preservation-control')
    (source / 'dependency.cpp').write_text('extern "C" int dependency() { return 0; }\n')
    (source / 'CMakeLists.txt').write_text('''cmake_minimum_required(VERSION 3.16)
project(TutorialInstallContract LANGUAGES CXX)
enable_testing()
add_library(sima_neat SHARED dependency.cpp)
add_library(opencv_videoio INTERFACE)
set(CMAKE_INSTALL_RPATH "$ORIGIN/../runtime")
add_subdirectory(tutorials)
''')
    env = os.environ.copy()
    for key in ('CC', 'CXX', 'CFLAGS', 'CXXFLAGS', 'CPPFLAGS', 'LDFLAGS', 'CPATH',
                'CPLUS_INCLUDE_PATH', 'LIBRARY_PATH', 'LD_LIBRARY_PATH', 'LD_PRELOAD',
                'CMAKE_TOOLCHAIN_FILE', 'CMAKE_PREFIX_PATH', 'DESTDIR'):
        env.pop(key, None)
    build = tmp_path / 'build'; installed = tmp_path / 'installed'
    def command(*args):
        return subprocess.check_output(list(map(str, args)), env=env, text=True,
                                       stderr=subprocess.STDOUT)
    command('cmake', '-S', source, '-B', build, '-DCMAKE_CXX_COMPILER=/usr/bin/c++',
            '-DCMAKE_BUILD_TYPE=Release', '-DCMAKE_INSTALL_PREFIX=' + str(installed))
    command('cmake', '--build', build, '--parallel', '4')
    command('cmake', '--install', build, '--component', 'extras')
    runtime = installed / 'lib/sima-neat/tutorials'
    assert {p.name for p in runtime.iterdir()} == set(targets) | {'CTestTestfile.cmake'}
    assert (installed / 'share/sima-neat/tutorials/fixture.jpg').read_bytes() == b'asset-preservation-control'
    # build.sh --download-models-only looks for the Model Browser helper here in the extras.
    helper = 'scripts/ci/prepare_model_browser_fixture.py'
    assert (installed / 'share/sima-neat' / helper).read_bytes() == (ROOT / helper).read_bytes()
    for target in targets:
        path = runtime / target
        assert path.read_bytes().startswith(b'\x7fELF')
        assert os.access(path, os.X_OK)
        dynamic = command('readelf', '-d', path)
        assert '$ORIGIN/../runtime' in dynamic
        assert str(tmp_path) not in dynamic
    assert not any(p.name in {'CMakeFiles', 'CMakeCache.txt', 'cmake_install.cmake'}
                   or p.suffix in {'.o', '.obj'} for p in installed.rglob('*'))


@pytest.fixture
def installed_bootstrap_contract(tmp_path):
    """Configure/install the actual Python registration and its complete inputs."""
    source = tmp_path / 'producer'
    for relative in ('tests/tools/test_python_runtime_bootstrap.py',
                     'python/pyneat/__init__.py', 'cmake/NeatGuardedTests.cmake'):
        path = source / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / relative, path)
    rules = (ROOT / 'tests/CMakeLists.txt').read_text()
    registration = rules.split('foreach(host_contract', 1)[0]
    install_rules = rules.split('install(\n  DIRECTORY ${CMAKE_BINARY_DIR}/tests/', 1)[1]
    install_rules = 'install(\n  DIRECTORY ${CMAKE_BINARY_DIR}/tests/' + install_rules.split(
        '\n\nforeach(_target', 1)[0]
    (source / 'tests/CMakeLists.txt').write_text(registration + '\n' + install_rules)
    (source / 'CMakeLists.txt').write_text('''cmake_minimum_required(VERSION 3.16)
project(InstalledPythonContract NONE)
enable_testing()
add_subdirectory(tests)
''')
    env = os.environ.copy()
    for name in ('CMAKE_TOOLCHAIN_FILE', 'CMAKE_PREFIX_PATH', 'DESTDIR',
                 'PYTHONPATH', 'PYTHONHOME', 'SIMA_HARDWARE_SUPERVISOR_SOCKET'):
        env.pop(name, None)
    env['PYTHONDONTWRITEBYTECODE'] = '1'

    def command(*args):
        return subprocess.check_output(list(map(str, args)), env=env, text=True,
                                       stderr=subprocess.STDOUT, cwd=tmp_path)

    build = source / 'build'
    installed = tmp_path / 'installed'
    command('cmake', '-S', source, '-B', build, '-DPython3_EXECUTABLE=' + sys.executable)
    command('cmake', '--install', build, '--prefix', installed, '--component', 'extras')
    relocated = tmp_path / 'relocated'
    installed.rename(relocated)
    runtime = relocated / 'lib/sima-neat/tests'
    work = tmp_path / '_work'
    work.mkdir()
    (work / 'extras_prefix.txt').write_text(str(relocated))
    (work / 'extras_lib_dir.txt').write_text(str(relocated / 'lib/sima-neat'))
    workflow = (ROOT / '.github/workflows/vulcan-ci.yml').read_text()
    step = workflow.split('      - name: Rebase CTest paths to runner workspace\n', 1)[1]
    step = step.split('\n      - name:', 1)[0].split('        run: |\n', 1)[1]
    command('bash', '-euc', textwrap.dedent(step))
    source.rename(tmp_path / 'producer-removed')
    inventory = json.loads(command('ctest', '--test-dir', runtime, '--show-only=json-v1'))
    assert [test['name'] for test in inventory['tests']] == ['unit_python_runtime_bootstrap']
    test = inventory['tests'][0]
    properties = {item['name']: item['value'] for item in test['properties']}
    assert properties['TIMEOUT'] == 10
    assert set(properties['LABELS']) == {'strict', 'unit', 'python', 'host'}
    assert test['command'][2] == '--bootstrap'
    for argument in (test['command'][1], test['command'][3]):
        assert Path(argument).is_file() and Path(argument).is_relative_to(runtime)
    assert Path(test['command'][1]).read_bytes() == (
        ROOT / 'tests/tools/test_python_runtime_bootstrap.py').read_bytes()
    assert Path(test['command'][3]).read_bytes() == (ROOT / 'python/pyneat/__init__.py').read_bytes()
    assert not source.exists() and not build.exists() and not installed.exists()
    return runtime, Path(test['command'][3]), env


@pytest.mark.parametrize('subject_state', ['original', 'missing', 'regressed'])
def test_installed_python_contract_executes_real_assertions_after_relocation(
        installed_bootstrap_contract, tmp_path, subject_state):
    runtime, subject, env = installed_bootstrap_contract
    if subject_state == 'missing':
        subject.unlink()
    elif subject_state == 'regressed':
        original = subject.read_text()
        changed = original.replace('(path / "libgstneatkernelrunner.so").exists()',
                                   '(path / "libgstneatprocesscvu.so").exists()', 1)
        assert changed != original
        subject.write_text(changed)
    output = tmp_path / 'coverage'
    gate = [sys.executable, str(ROOT / 'tools/ci/check_test_coverage.py'),
            '--profile', 'required', '--output-dir', str(output)]
    ctest = ['ctest', '--test-dir', str(runtime), '-R', '^unit_python_runtime_bootstrap$',
             '-V', '--no-tests=error']
    result = subprocess.run(gate + ['--'] + ctest, env=env, text=True, capture_output=True)
    assert (result.returncode == 0) == (subject_state == 'original'), result.stdout + result.stderr
    assert 'Ran 2 tests' in result.stdout
    if subject_state == 'original':
        assert json.loads((output / 'coverage.json').read_text()) == {
            'status': 'PASS', 'selected': 1, 'passed': 1, 'skipped': 0}
        guarded = subprocess.run(
            gate[:-1] + [str(tmp_path / 'guarded-coverage'), '--require-guarded', '--'] + ctest,
            env=env, text=True, capture_output=True)
        assert guarded.returncode == 0, guarded.stdout + guarded.stderr
    else:
        assert 'Required tests did not pass' in result.stderr
        assert ('FileNotFoundError' if subject_state == 'missing' else 'FAILED (failures=2)') in result.stdout
        assert not (output / 'coverage.json').exists()


def test_bootstrap_explicit_missing_subject_never_uses_available_source_default(tmp_path):
    result = subprocess.run(
        [sys.executable, str(ROOT / 'tests/tools/test_python_runtime_bootstrap.py'),
         '--bootstrap', str(tmp_path / 'missing.py')], text=True, capture_output=True)
    assert result.returncode != 0
    assert 'FileNotFoundError' in result.stderr
    assert 'Ran 2 tests' in result.stderr


def test_raising_cli_validator_is_called(tmp_path):
    controls = fixture(tmp_path)
    def reject(_):
        raise RuntimeError('CLI-owned schema rejection')
    with patch.object(verifier, 'control', controls), patch.object(
            verifier, 'scheduler_platform_description', return_value={
                'schema_version': 1, 'platform_packages': {}, 'redistributed_provider_controls': [],
                'firmware': {'required': False, 'debian_package': None}}), \
            pytest.raises(RuntimeError, match='CLI-owned'):
        verifier.verify(tmp_path, validate_metadata=reject)


def test_public_wheel_cannot_vendor_runtime(tmp_path):
    controls = fixture(tmp_path)
    with zipfile.ZipFile(tmp_path / 'pyneat-1-py3-none-any.whl', 'a') as archive:
        archive.writestr('pyneat/libsima_runtime.so', b'foreign runtime')
    with patch.object(verifier, 'control', controls), pytest.raises(verifier.ContractError, match='Runtime provider'):
        run(tmp_path)


def test_compatibility_projection_uses_selected_input(tmp_path):
    root = tmp_path / 'dist'; root.mkdir()
    controls = fixture(root)
    expected = tmp_path / 'manifest.json'
    expected.write_text(json.dumps({'platform-version': '2.1.0', 'modelzoo-version': '2.1.3', 'abi-version': '4'}))
    with patch.object(verifier, 'control', controls), pytest.raises(verifier.ContractError, match='projection differs'):
        run(root, expected_manifest=expected)


def provider_fixture(tmp_path, architecture='arm64'):
    """Real small provider DEBs plus the existing artifact-set control doubles."""
    root = tmp_path / 'dist'; root.mkdir()
    base_controls = fixture(root)
    actual_control = verifier.control

    def package(name, arch='arm64', version='1', payload_suffix=''):
        source = tmp_path / ('producer-' + name)
        (source / 'DEBIAN').mkdir(parents=True, exist_ok=True)
        (source / 'DEBIAN/control').write_text(
            f'Package: {name}\nVersion: {version}\nArchitecture: {arch}\n'
            'Maintainer: Fixture <fixture@example.invalid>\nDescription: provider control fixture\n')
        payload = source / 'usr/share' / name
        payload.mkdir(parents=True, exist_ok=True)
        (payload / 'identity').write_text(name + ':' + version + payload_suffix)
        target = root / (name + '.deb')
        subprocess.run(['dpkg-deb', '--build', '--root-owner-group', str(source), str(target)],
                       check=True, capture_output=True)
        return {**actual_control(target), 'deb_sha256': verifier.digest(target)}

    backend = package('fixture-backend', architecture)
    draw = package('fixture-renderer')
    draw_dev = package('fixture-renderer-dev')
    provider = {'component': 'boxrender-provider', 'packages': {'runtime': draw, 'development': draw_dev}}
    receipt_path = root / 'resolved-deps-manifest.json'
    receipt = json.loads(receipt_path.read_text())
    receipt['runner']['buildinfo'] = {
        'external_dependencies': {'ArbitraryBackend': {'loader_name': 'fixture.so', 'debian_provider': backend}},
        'debian_dependencies': [backend]}
    receipt['scheduler']['buildinfo'] = {
        'external_dependencies': {'BoxRender': provider}, 'debian_dependencies': [draw]}
    receipt['external_dependencies'] = {
        'RunnerBackends': {'ArbitraryBackend': {'kind': 'external-platform-runtime',
            'archive': '/must/not/read/this/source/path.deb', 'debian_provider': copy.deepcopy(backend)}},
        'BoxRender': {'kind': 'external-platform-package', 'package': '/must/not/read/this/prefix',
                      'buildinfo': copy.deepcopy(provider)}}
    receipt_path.write_text(json.dumps(receipt))
    refresh_provider_metadata(root)

    def controls(path, *fields):
        return actual_control(path, *fields) if Path(path).name.startswith('fixture-') else base_controls(path, *fields)
    controls.fixture_description = {'schema_version': 1, 'platform_packages': {},
                                    'redistributed_provider_controls': [backend, draw, draw_dev],
                                    'firmware': {'required': False, 'debian_package': None}}
    return root, controls, package


def refresh_provider_metadata(root, extra=()):
    providers = sorted({p.name for p in root.glob('fixture-*.deb')} | set(extra))
    install = root / 'neat-install-manifest.txt'
    entries = set(install.read_text().splitlines()) | set(providers)
    install.write_text('\n'.join(sorted(entries)) + '\n')
    for name in ('metadata.json', 'metadata-minimal.json', 'metadata-all.json'):
        def update(value):
            value['resources'] = sorted(set(value['resources']) | set(providers))
            value['resources-checksum'] = {p: verifier.digest(root / p) for p in value['resources']}
        change(root, name, update)


@pytest.mark.parametrize('architecture', ['arm64', 'all'])
def test_consumed_provider_archives_are_admitted_read_only(tmp_path, architecture):
    root, controls, _ = provider_fixture(tmp_path, architecture)
    before = {p.name: (p.read_bytes(), p.stat().st_mtime_ns) for p in root.iterdir()}
    with patch.object(verifier, 'control', controls):
        result = run(root)
    assert {'fixture-backend', 'fixture-renderer', 'fixture-renderer-dev'} <= set(result['dependency_roles'])
    assert before == {p.name: (p.read_bytes(), p.stat().st_mtime_ns) for p in root.iterdir()}


def firmware_distribution_fixture(tmp_path):
    # Scheduler owns the deep firmware seal/cohort check. This boundary fixture
    # supplies its authenticated description and exercises Core's real DEB
    # control/hash, complete metadata and allowlist accounting.
    root, base_controls, package = provider_fixture(tmp_path)
    entry = package('simaai-kernels-firmware')
    actual_control = verifier.control

    def controls(path, *fields):
        if Path(path).name == 'simaai-kernels-firmware.deb':
            return actual_control(path, *fields)
        return base_controls(path, *fields)

    controls.fixture_description = copy.deepcopy(base_controls.fixture_description)
    controls.fixture_description['firmware'] = {'required': True, 'debian_package': entry}
    refresh_provider_metadata(root, ['simaai-kernels-firmware.deb'])
    return root, controls, entry


def test_required_firmware_is_part_of_the_complete_read_only_distribution(tmp_path):
    root, controls, _ = firmware_distribution_fixture(tmp_path)
    before = {p.name: (p.read_bytes(), p.stat().st_mtime_ns) for p in root.iterdir()}
    with patch.object(verifier, 'control', controls):
        result = run(root)
    assert 'simaai-kernels-firmware' in result['dependency_roles']
    assert before == {p.name: (p.read_bytes(), p.stat().st_mtime_ns) for p in root.iterdir()}


@pytest.mark.parametrize('mutation', [
    'missing', 'tampered', 'version', 'architecture', 'no-classification', 'undeclared', 'allowlist'])
def test_required_firmware_distribution_cannot_be_incomplete_or_substituted(tmp_path, mutation):
    root, controls, entry = firmware_distribution_fixture(tmp_path)
    archive = root / 'simaai-kernels-firmware.deb'
    if mutation == 'missing':
        archive.unlink()
    elif mutation == 'tampered':
        # A still-readable DEB with different archive bytes must not qualify.
        with archive.open('ab') as stream:
            stream.write(b'changed after producer admission')
    elif mutation == 'version':
        entry['Version'] = '2'
    elif mutation == 'architecture':
        entry['Architecture'] = 'all'
    elif mutation == 'no-classification':
        controls.fixture_description.pop('firmware')
    elif mutation == 'undeclared':
        controls.fixture_description['firmware'] = {'required': False, 'debian_package': None}
    else:
        path = root / 'neat-install-manifest.txt'
        path.write_text(path.read_text().replace(archive.name + '\n', ''))
    with patch.object(verifier, 'control', controls), pytest.raises(verifier.ContractError):
        run(root)


@pytest.mark.parametrize('mutation,diagnostic', [
    (lambda r, p: (r / 'fixture-backend.deb').unlink(), 'provider control'),
    (lambda r, p: (r / 'fixture-renderer-dev.deb').unlink(), 'provider control'),
    (lambda r, p: p('fixture-backend', version='2'), 'provider control'),
    (lambda r, p: p('fixture-backend', arch='amd64'), 'architecture'),
    (lambda r, p: p('fixture-backend', payload_suffix=':changed'), 'archive differs'),
    (lambda r, p: p('fixture-unrecorded'), 'Foreign DEB'),
    (lambda r, p: shutil.copy2(r / 'fixture-backend.deb', r / 'fixture-duplicate.deb'), 'Duplicate DEB package role'),
    (lambda r, p: p('fixture-renderer', payload_suffix=':changed'), 'archive differs'),
])
def test_rejects_unconsumed_or_changed_provider_archives(tmp_path, mutation, diagnostic):
    root, controls, package = provider_fixture(tmp_path)
    mutation(root, package)
    with patch.object(verifier, 'control', controls), pytest.raises(verifier.ContractError, match=diagnostic):
        run(root)


def inventory_fixture(tmp_path, profile='core'):
    root = tmp_path / 'packages'; root.mkdir()
    for name in verifier.PACKAGE_PROFILES[profile]:
        source = tmp_path / ('source-' + name)
        (source / 'DEBIAN').mkdir(parents=True)
        (source / 'DEBIAN/control').write_text(
            f'Package: {name}\nVersion: 1\nArchitecture: arm64\n'
            + ('Depends: simaai-runner (= 1)\n' if name == 'neat-dataflow' else '')
            + 'Maintainer: Fixture <fixture@example.invalid>\nDescription: inventory fixture\n')
        payload = source / 'usr/share' / name
        payload.mkdir(parents=True)
        (payload / 'identity').write_text(name + ':1')
        (payload / 'identity-link').symlink_to('identity')
        subprocess.run(['dpkg-deb', '--build', '--root-owner-group', str(source), str(root / (name + '.deb'))],
                       check=True, capture_output=True)
    return root


@pytest.mark.parametrize('profile', ['core', 'core-codecs', 'core-codecs-llima'])
def test_selected_profile_inventory_is_expected_data_from_real_debs(tmp_path, profile):
    root = inventory_fixture(tmp_path, profile)
    inventory = verifier.package_inventory(root, profile=profile)
    assert set(inventory['packages']) == verifier.PACKAGE_PROFILES[profile]
    assert inventory['scope'] == 'expected-installed-packages'
    assert 'status' not in inventory
    assert inventory['payload']['/usr/share/simaai-runner/identity']['sha256'] == hashlib.sha256(b'simaai-runner:1').hexdigest()
    assert inventory['payload']['/usr/share/simaai-runner/identity-link']['symlink'] == 'identity'
    if profile != 'core-codecs-llima':
        assert 'sima-lmm-core' not in inventory['packages']
    assert 'simaai-memory-lib' not in inventory['packages']


def test_firmware_non_host_elf_is_hashed_as_owned_data_not_executed(tmp_path):
    root = inventory_fixture(tmp_path)
    source = tmp_path / 'firmware-package'
    (source / 'DEBIAN').mkdir(parents=True)
    (source / 'DEBIAN/control').write_text(
        'Package: simaai-kernels-firmware\nVersion: 1\nArchitecture: arm64\n'
        'Maintainer: Fixture <fixture@example.invalid>\nDescription: firmware data fixture\n')
    image = source / 'usr/share/sima-neat-firmware/modalix-cvu-fw'
    image.parent.mkdir(parents=True)
    # A minimal EM_ARCV2 ELF header, with no host dynamic loader or executable
    # code. readelf can inspect this foreign architecture without running it.
    payload = (b'\x7fELF' + bytes([1, 1, 1, 0]) + bytes(8)
               + struct.pack('<HHIIIIIHHHHHH', 2, 195, 1, 0, 0, 0, 0, 52, 0, 0, 0, 0, 0))
    image.write_bytes(payload)
    subprocess.run(['dpkg-deb', '--build', '--root-owner-group', str(source),
                    str(root / 'simaai-kernels-firmware.deb')], check=True, capture_output=True)
    inventory = verifier.package_inventory(root, profile='core')
    assert inventory['payload']['/usr/share/sima-neat-firmware/modalix-cvu-fw'] == {
        'package': 'simaai-kernels-firmware', 'sha256': hashlib.sha256(payload).hexdigest()}


def test_profile_cannot_be_satisfied_by_missing_roles(tmp_path):
    root = inventory_fixture(tmp_path)
    with pytest.raises(verifier.ContractError, match='required profile roles'):
        verifier.package_inventory(root, profile='core-codecs')
    (root / 'simaai-runner.deb').unlink()
    with pytest.raises(verifier.ContractError, match='required profile roles'):
        verifier.package_inventory(root, profile='core')


def test_conflicting_archive_ownership_rejected(tmp_path):
    root = inventory_fixture(tmp_path)
    original = verifier.deb_payload
    def collision(path):
        return {**original(path), '/usr/lib/duplicated.so': {'sha256': '0' * 64}}
    with patch.object(verifier, 'deb_payload', collision), pytest.raises(verifier.ContractError, match='Conflicting payload ownership'):
        verifier.package_inventory(root, profile='core')


def fake_installed_fixture(tmp_path):
    # Files are real and independent of the mocked dpkg observation. No package
    # is installed and this unit fixture is not an installed qualification pass.
    names = verifier.PACKAGE_PROFILES['core']
    packages = {name: {'Package': name, 'Version': '1', 'Architecture': 'arm64'} for name in names}
    actual = {name: {**entry, 'Status': 'install ok installed'} for name, entry in packages.items()}
    path = tmp_path / 'selected.so'; path.write_bytes(b'expected binary bytes')
    link = tmp_path / 'selected-link.so'; link.symlink_to(path.name)
    inventory = {'schema_version': 1, 'scope': 'expected-installed-packages', 'profile': 'core',
                 'packages': packages, 'payload': {
                     str(path): {'package': 'simaai-runner', 'sha256': hashlib.sha256(path.read_bytes()).hexdigest()},
                     str(link): {'package': 'simaai-runner', 'symlink': path.name}}}
    owners = {str(path): 'simaai-runner', str(link): 'simaai-runner'}
    return inventory, actual, owners, path, link


def test_installed_check_reads_files_and_dpkg_not_a_receipt_pass(tmp_path):
    inventory, actual, owners, path, link = fake_installed_fixture(tmp_path)
    with patch.object(verifier, 'installed_controls', return_value=actual), patch.object(verifier, 'installed_owners', return_value=owners):
        assert verifier.verify_installed(inventory)['scope'] == 'actual-dpkg-and-payload'
        path.write_bytes(b'altered after package selection')
        with pytest.raises(verifier.ContractError, match='Installed payload differs'):
            verifier.verify_installed(inventory)


@pytest.mark.parametrize('mutation,diagnostic', [
    (lambda i, a, o, p, l: a['simaai-runner'].update(Version='2'), 'identity differs'),
    (lambda i, a, o, p, l: a['simaai-runner'].update(Architecture='amd64'), 'identity differs'),
    (lambda i, a, o, p, l: a['simaai-runner'].update(Status='deinstall ok config-files'), 'identity differs'),
    (lambda i, a, o, p, l: a.pop('simaai-runner'), 'identity differs'),
    (lambda i, a, o, p, l: i['packages'].pop('simaai-runner'), 'required profile roles'),
    (lambda i, a, o, p, l: i['payload'].clear(), 'Missing expected package payload'),
    (lambda i, a, o, p, l: o.update({str(p): 'other-provider'}), 'owner differs'),
    (lambda i, a, o, p, l: p.unlink(), 'payload differs'),
    (lambda i, a, o, p, l: (l.unlink(), l.symlink_to('other.so')), 'symlink differs'),
    (lambda i, a, o, p, l: (p.unlink(), p.symlink_to(l)), 'payload differs'),
])
def test_installed_failures_cannot_be_hidden_by_expected_inventory(tmp_path, mutation, diagnostic):
    inventory, actual, owners, path, link = fake_installed_fixture(tmp_path)
    mutation(inventory, actual, owners, path, link)
    with patch.object(verifier, 'installed_controls', return_value=actual), patch.object(verifier, 'installed_owners', return_value=owners), pytest.raises(verifier.ContractError, match=diagnostic):
        verifier.verify_installed(inventory)


def test_inventory_input_checks_fresh_installed_and_platform_state_without_archives(tmp_path, monkeypatch, capsys):
    inventory, actual, owners, payload, _ = fake_installed_fixture(tmp_path)
    expected = tmp_path / 'expected.json'; expected.write_text(json.dumps(inventory))
    before = platform_fixture()
    baseline = tmp_path / 'before.json'; baseline.write_text(json.dumps(before))
    current = copy.deepcopy(before)
    monkeypatch.setattr(sys, 'argv', ['verify_core_dist.py', '--read-package-inventory', str(expected),
                                    '--verify-installed', '--platform-baseline', str(baseline)])
    with patch.object(verifier, 'verify', side_effect=AssertionError('archive requalification')), \
            patch.object(verifier, 'package_inventory', side_effect=AssertionError('archive projection')), \
            patch.object(verifier, 'installed_controls', return_value=actual), \
            patch.object(verifier, 'installed_owners', return_value=owners), \
            patch.object(verifier, 'platform_inventory', return_value=current):
        verifier.main()
        result = json.loads(capsys.readouterr().out)
        assert result['installed']['payload_files_verified'] == 2
        assert result['platform']['scope'] == 'native-platform-preservation'
        current['ota_sha256'] = 'b' * 64
        with pytest.raises(verifier.ContractError, match='OTA command changed'):
            verifier.main()
        payload.write_bytes(b'changed after acquisition')
        with pytest.raises(verifier.ContractError, match='Installed payload differs'):
            verifier.main()
    assert json.loads(expected.read_text()) == inventory


@pytest.mark.parametrize('extra', [[], ['--verify-installed', '--dist', 'unused'],
                                   ['--verify-installed', '--package-profile', 'core']])
def test_inventory_input_rejects_incomplete_or_conflicting_actions(tmp_path, monkeypatch, extra):
    monkeypatch.setattr(sys, 'argv', ['verify_core_dist.py', '--read-package-inventory',
                                    str(tmp_path / 'not-read.json'), *extra])
    with pytest.raises(SystemExit) as error:
        verifier.main()
    assert error.value.code == 2


def test_dpkg_query_parses_actual_status_and_multiarch_owners():
    with patch.object(verifier.subprocess, 'check_output', return_value='simaai-runner\t1\tarm64\tinstall ok installed\n') as command:
        assert verifier.installed_controls(['simaai-runner'])['simaai-runner']['Architecture'] == 'arm64'
        assert command.call_args.args[0][0] == 'dpkg-query'
    with patch.object(verifier.subprocess, 'check_output', return_value='simaai-runner:arm64: /usr/lib/example.so\n'):
        assert verifier.installed_owners(['/usr/lib/example.so']) == {'/usr/lib/example.so': 'simaai-runner'}
    with patch.object(verifier.subprocess, 'check_output', side_effect=subprocess.CalledProcessError(1, ['dpkg-query'])):
        with pytest.raises(verifier.ContractError, match='private prefixes do not qualify'):
            verifier.installed_controls(['simaai-runner'])
    with patch.object(verifier.subprocess, 'check_output', return_value='owner1, owner2: /usr/lib/example.so\n'):
        with pytest.raises(verifier.ContractError, match='Conflicting'):
            verifier.installed_owners(['/usr/lib/example.so'])


def test_platform_preservation_is_separate_and_checks_ota():
    before = {'schema_version': 2, 'scope': 'native-platform-before-install',
              'packages': {name: {'Package': name, 'Version': '1', 'Architecture': 'arm64',
                                  'Status': 'install ok installed'} for name in verifier.NATIVE_PLATFORM_ROLES},
              'absent_packages': [],
              'ota_present': True, 'ota_path': '/opt/sima/bin/simaai-ota', 'ota_sha256': 'a' * 64, 'ota_owner': 'simaai-palette-modalix'}
    current = copy.deepcopy(before)
    with patch.object(verifier, 'platform_inventory', return_value=current):
        assert verifier.verify_platform(before, {})['status'] == 'PASS'
        current['packages']['simaai-mlart-modalix']['Version'] = '2'
        with pytest.raises(verifier.ContractError, match='Unselected platform package changed'):
            verifier.verify_platform(before, {})
        # Explicit selected provider upgrade is covered by verify_installed.
        verifier.verify_platform(before, {'simaai-mlart-modalix': {}})
        current['ota_sha256'] = 'b' * 64
        with pytest.raises(verifier.ContractError, match='OTA command changed'):
            verifier.verify_platform(before, {'simaai-mlart-modalix': {}})


def test_workflow_uses_actual_installed_verification_not_prefix_pass():
    workflow = (ROOT / '.github/workflows/vulcan-ci.yml').read_text()
    assert workflow.index('--capture-platform-baseline') < workflow.index('- name: Install test runtime from Vulcan artifact')
    assert '--verify-installed --platform-baseline' in workflow
    assert 'export SIMA_TEST_PACKAGE_INVENTORY=' in workflow
    assert 'export SIMA_TEST_PLATFORM_BASELINE="${GITHUB_WORKSPACE}/_work/platform-before-install.json"' in workflow
    assert workflow.index('--capture-platform-baseline') < workflow.index('export SIMA_TEST_PLATFORM_BASELINE=')
    assert '--package-profile core-codecs-llima' in workflow
    native = (ROOT / 'tests/unit_testing/unit_000_devkit_package_inventory_test.cpp').read_text()
    assert '{"simaai-memory-lib", "native-sima"}' not in native
    assert 'SIMA_TEST_PACKAGE_INVENTORY' in native
    assert 'sima_neat_version()' in native


def test_installed_workflow_verifies_complete_producer_not_cli_resource_workspace(tmp_path):
    """Exercise the real verifier against both acquisition layouts.

    Remote metadata installation downloads metadata.resources, not the remote
    metadata documents themselves. The complete build artifact must therefore
    be an independent workflow input. Real small DEBs keep this test at the
    filesystem/control boundary rather than only asserting YAML text.
    """
    import shlex
    import yaml
    producer = tmp_path / 'producer'; producer.mkdir()
    original_controls = fixture(producer)
    packages_root = tmp_path / 'real-packages'; packages_root.mkdir()
    packages = inventory_fixture(packages_root, profile='core-codecs-llima')
    for deb in producer.glob('*.deb'):
        package_name = original_controls(deb)['Package']
        shutil.copyfile(packages / (package_name + '.deb'), deb)
    extra_roles = verifier.PACKAGE_PROFILES['core-codecs-llima'] - verifier.PACKAGE_PROFILES['core']
    extra_files = sorted(name + '.deb' for name in extra_roles)
    for filename in extra_files:
        shutil.copyfile(packages / filename, producer / filename)
    receipt_path = producer / 'resolved-deps-manifest.json'
    receipt = json.loads(receipt_path.read_text())
    receipt['external_dependencies'] = {'SimaCodecs': {'debian_packages': [
        {**verifier.control(producer / (name + '.deb')), 'sha256': verifier.digest(producer / (name + '.deb'))}
        for name in ('neat-codecs', 'neat-codecs-dev')]}}
    receipt['dataflow']['deb_sha256'] = verifier.digest(producer / 'dataflow.deb')
    receipt_path.write_text(json.dumps(receipt))
    allowlist = producer / 'neat-install-manifest.txt'
    allowlist.write_text(allowlist.read_text() + '\n'.join(extra_files) + '\n')
    for metadata in producer.glob('metadata*.json'):
        value = json.loads(metadata.read_text())
        if metadata.name in ('metadata.json', 'metadata-minimal.json', 'metadata-all.json'):
            value['resources'].extend(extra_files)
        value['resources-checksum'] = {name: verifier.digest(producer / name) for name in value['resources']}
        metadata.write_text(json.dumps(value))
    workspace = tmp_path / 'workspace'; workspace.mkdir()
    # This is the CLI's selected all-variant resource layout: full data payload,
    # but no surviving metadata*.json from its TemporaryDirectory.
    selected = json.loads((producer / 'metadata-all.json').read_text())
    for filename in selected['resources']:
        shutil.copyfile(producer / filename, workspace / filename)
    assert not list(workspace.glob('metadata*.json'))
    with pytest.raises(verifier.ContractError, match='metadata.json'):
        run(workspace)

    workflow = yaml.safe_load((ROOT / '.github/workflows/vulcan-ci.yml').read_text())
    steps = workflow['jobs']['test-devkit-shard']['steps']
    acquisition = next(step for step in steps if step.get('name') == "Download this build's installed-qualification inputs")
    acquisition_command = shlex.split(acquisition['run'].replace('\\\n', ' '))
    assert acquisition_command[:2] == ['python3', 'tools/ci/acquire_core_qualification.py']
    assert acquisition_command[acquisition_command.index('--branch') + 1] == '${GITHUB_HEAD_REF:-${GITHUB_REF_NAME}}'
    assert acquisition_command[acquisition_command.index('--commit') + 1] == '${GITHUB_SHA}'
    assert acquisition_command[acquisition_command.index('--environment') + 1] == '${VULCAN_ENV}'
    artifact_root = workspace / acquisition_command[acquisition_command.index('--output') + 1]
    shutil.copytree(producer, artifact_root)
    inventory_step = next(step for step in steps if step.get('name') == 'Run Installed DevKit Package Inventory Test')
    baseline = next(step for step in steps if step.get('name') == 'Capture native platform before NEAT installation')
    install = next(step for step in steps if step.get('name') == 'Install test runtime from Vulcan artifact')
    assert steps.index(acquisition) < steps.index(baseline) < steps.index(install) < steps.index(inventory_step)
    # No mocked controls, no synthesized metadata, and no installed-state data:
    # all exact expected inputs came from this run's independently built artifact.
    assert run(artifact_root)['status'] == 'PASS'
    selected_profile = acquisition_command[acquisition_command.index('--package-profile') + 1]
    expected = verifier.package_inventory(artifact_root, profile=selected_profile)
    assert set(expected['packages']) == verifier.PACKAGE_PROFILES[selected_profile]
    inventory_path = workspace / acquisition_command[acquisition_command.index('--write-package-inventory') + 1]
    inventory_path.write_text(json.dumps(expected))
    command = next(line for line in inventory_step['run'].replace('\\\n', ' ').splitlines()
                   if line.strip().startswith('python3 tools/ci/verify_core_dist.py '))
    argv = shlex.split(command)
    assert workspace / argv[argv.index('--read-package-inventory') + 1] == inventory_path
    assert '--verify-installed' in argv and '--platform-baseline' in argv
    assert '--dist' not in argv
    (artifact_root / 'runner.deb').write_bytes(b'changed during acquisition')
    with pytest.raises((verifier.ContractError, subprocess.CalledProcessError)):
        run(artifact_root)


def platform_fixture(absent=('appcomplex', 'simaai-common')):
    return {'schema_version': 2, 'scope': 'native-platform-before-install',
            'packages': {name: {'Package': name, 'Version': '1', 'Architecture': 'arm64',
                                'Status': 'install ok installed'}
                         for name in verifier.NATIVE_PLATFORM_ROLES if name not in absent},
            'absent_packages': sorted(absent), 'ota_present': True, 'ota_path': '/opt/sima/bin/simaai-ota', 'ota_sha256': 'a' * 64,
            'ota_owner': 'simaai-palette-modalix'}


def test_platform_capture_records_real_present_and_absent_roles():
    expected = platform_fixture()
    rows = ''.join('\t'.join(row.values()) + '\n' for row in expected['packages'].values())
    # Unrelated multiarch packages must not affect the native-platform projection.
    rows += 'other\t1\tarm64\tinstall ok installed\nother\t1\tarmhf\tinstall ok installed\n'
    with patch.object(verifier.subprocess, 'check_output', side_effect=[rows, '/opt/sima/bin/simaai-ota\n']) as query, \
         patch.object(verifier, 'installed_owners', return_value={'/opt/sima/bin/simaai-ota': 'simaai-palette-modalix'}), \
         patch.object(verifier.Path, 'is_file', return_value=True), patch.object(verifier, 'digest', return_value='a' * 64), \
         patch.object(verifier.shutil, 'which', return_value='/opt/sima/bin/simaai-ota'), \
         patch.object(verifier.Path, 'resolve', return_value=Path('/opt/sima/bin/simaai-ota')):
        assert verifier.platform_inventory() == expected
        assert len(query.call_args_list[0].args[0]) == 3  # full dpkg query, no historical names


@pytest.mark.parametrize('change', ['disappear', 'appear', 'wrong-version', 'wrong-architecture'])
def test_platform_preserves_actual_presence_absence_and_identity(change):
    before = platform_fixture()
    current = copy.deepcopy(before)
    if change == 'disappear':
        current['packages'].pop('simaai-log')
        current['absent_packages'].append('simaai-log')
    elif change == 'appear':
        current['packages']['appcomplex'] = {'Package': 'appcomplex', 'Version': '1', 'Architecture': 'arm64', 'Status': 'install ok installed'}
        current['absent_packages'].remove('appcomplex')
    elif change == 'wrong-version':
        current['packages']['simaai-log']['Version'] = '2'
    else:
        current['packages']['simaai-log']['Architecture'] = 'amd64'
    with patch.object(verifier, 'platform_inventory', return_value=current), pytest.raises(verifier.ContractError, match='Unselected platform package changed'):
        verifier.verify_platform(before, {})


@pytest.mark.parametrize('change', ['missing', 'duplicate', 'overlap', 'palette-absent', 'old-schema'])
def test_platform_baseline_cannot_omit_presence_authority(change):
    before = platform_fixture()
    if change == 'missing': before['absent_packages'].remove('appcomplex')
    elif change == 'duplicate': before['absent_packages'].append('appcomplex')
    elif change == 'overlap': before['absent_packages'].append('simaai-log')
    elif change == 'palette-absent':
        before['packages'].pop('simaai-palette-modalix')
        before['absent_packages'].append('simaai-palette-modalix')
    else: before['schema_version'] = 1
    with pytest.raises(verifier.ContractError): verifier.verify_platform(before, {})


@pytest.mark.parametrize('rows,diagnostic', [
    ('simaai-log\t1\tarm64\tinstall ok half-configured\n', 'not fully installed'),
    ('simaai-log\t1\tarm64\tinstall ok installed\nsimaai-log\t1\tarmhf\tinstall ok installed\n', 'Ambiguous'),
    ('other\t1\tarm64\tinstall ok installed\n', 'Palette'),
    ('malformed\n', 'Malformed'),
])
def test_platform_capture_rejects_incomplete_or_ambiguous_dpkg_state(rows, diagnostic):
    with patch.object(verifier.subprocess, 'check_output', return_value=rows), pytest.raises(verifier.ContractError, match=diagnostic):
        verifier.platform_inventory()


def test_platform_query_failure_is_not_absence():
    with patch.object(verifier.subprocess, 'check_output', side_effect=subprocess.CalledProcessError(1, ['dpkg-query'])), pytest.raises(verifier.ContractError, match='Cannot capture'):
        verifier.platform_inventory()


def test_platform_capture_preserves_supported_ota_absence():
    expected = platform_fixture()
    expected.update(ota_present=False, ota_path=None, ota_owner=None, ota_sha256=None)
    rows = ''.join('\t'.join(row.values()) + '\n' for row in expected['packages'].values())
    with patch.object(verifier.subprocess, 'check_output', return_value=rows), patch.object(verifier.shutil, 'which', return_value=None), patch.object(verifier, 'installed_owners') as owners:
        assert verifier.platform_inventory() == expected
        owners.assert_not_called()
    with patch.object(verifier, 'platform_inventory', return_value=expected):
        assert verifier.verify_platform(expected, {})['status'] == 'PASS'


@pytest.mark.parametrize('change', ['appears', 'disappears', 'path', 'owner', 'hash'])
def test_platform_detects_every_ota_presence_identity_transition(change):
    before = platform_fixture()
    current = copy.deepcopy(before)
    if change == 'appears': before.update(ota_present=False, ota_path=None, ota_owner=None, ota_sha256=None)
    elif change == 'disappears': current.update(ota_present=False, ota_path=None, ota_owner=None, ota_sha256=None)
    elif change == 'path': current['ota_path'] = '/other/bin/simaai-ota'
    elif change == 'owner': current['ota_owner'] = 'not-palette'
    else: current['ota_sha256'] = 'b' * 64
    with patch.object(verifier, 'platform_inventory', return_value=current), pytest.raises(verifier.ContractError, match='OTA command changed'):
        verifier.verify_platform(before, {})


@pytest.mark.parametrize('change', ['missing', 'null-presence', 'false-with-path', 'true-with-no-hash'])
def test_platform_rejects_ambiguous_ota_authority(change):
    before = platform_fixture()
    if change == 'missing': before.pop('ota_present')
    elif change == 'null-presence': before['ota_present'] = None
    elif change == 'false-with-path': before['ota_present'] = False
    else: before['ota_sha256'] = None
    with pytest.raises(verifier.ContractError): verifier.verify_platform(before, {})


def test_platform_capture_rejects_declared_but_missing_ota():
    expected = platform_fixture()
    rows = ''.join('\t'.join(row.values()) + '\n' for row in expected['packages'].values())
    with patch.object(verifier.subprocess, 'check_output', side_effect=[rows, '/opt/sima/bin/simaai-ota\n']), patch.object(verifier.shutil, 'which', return_value=None), pytest.raises(verifier.ContractError, match='declares OTA'):
        verifier.platform_inventory()


def test_platform_capture_rejects_undeclared_ota_on_path():
    expected = platform_fixture()
    rows = ''.join('\t'.join(row.values()) + '\n' for row in expected['packages'].values())
    with patch.object(verifier.subprocess, 'check_output', side_effect=[rows, '/usr/bin/simaai-pdiff\n']), patch.object(verifier.shutil, 'which', return_value='/other/simaai-ota'), patch.object(verifier.Path, 'resolve', return_value=Path('/other/simaai-ota')), pytest.raises(verifier.ContractError, match='not the Palette-declared'):
        verifier.platform_inventory()


def test_client_test_support_is_exact_optional_development_input(tmp_path):
    controls = fixture(tmp_path)
    name = 'simaai-scheduler-client-test-dev.deb'
    (tmp_path / name).write_bytes(b'closed development archive fixture')
    receipt_path = tmp_path / 'resolved-deps-manifest.json'
    receipt = json.loads(receipt_path.read_text())
    entry = {'Package': 'simaai-scheduler-client-test-dev', 'Version': '1', 'Architecture': 'arm64',
             'deb_sha256': verifier.digest(tmp_path / name)}
    receipt['client_test_support'] = {'debian_package': entry}
    receipt_path.write_text(json.dumps(receipt))
    allowlist = tmp_path / 'neat-install-manifest.txt'
    allowlist.write_text(allowlist.read_text() + name + '\n')
    for path in tmp_path.glob('metadata*.json'):
        metadata = json.loads(path.read_text())
        if receipt_path.name not in metadata['resources']:
            continue
        metadata['resources'].append(name)
        metadata['resources-checksum'] = {p: verifier.digest(tmp_path / p) for p in metadata['resources']}
        path.write_text(json.dumps(metadata))
    actual_control = {key: entry[key] for key in ('Package', 'Version', 'Architecture')}
    def control(path, *fields):
        if Path(path).name == name:
            return actual_control
        return controls(path, *fields)
    with patch.object(verifier, 'control', control):
        assert 'simaai-scheduler-client-test-dev' in run(tmp_path)['dependency_roles']
        for field, invalid in [('Version', 'wrong'), ('Architecture', 'amd64'), ('deb_sha256', '0' * 64)]:
            original = entry[field]
            entry[field] = invalid
            receipt_path.write_text(json.dumps(receipt))
            with pytest.raises(verifier.ContractError, match='Client test-support'):
                run(tmp_path)
            entry[field] = original
        receipt.pop('client_test_support')
        receipt_path.write_text(json.dumps(receipt))
        with pytest.raises(verifier.ContractError, match='Foreign DEB'):
            run(tmp_path)


# Authentication is tested with real incoming DEBs, independently of the small
# artifact-shape doubles above. The stub is a producer entrypoint, not an ABI
# compatibility oracle; Scheduler's own suite owns real provider/ELF semantics.
admission_spec = importlib.util.spec_from_file_location(
    'scheduler_platform_admission', ROOT / 'tools/scheduler_platform_admission.py')
admission = importlib.util.module_from_spec(admission_spec)
admission_spec.loader.exec_module(admission)


def admission_fixture(tmp_path, *, transaction_error=None, empty_platform=False,
                      retirements=None, retirement_error=None, final_transaction_error=None,
                      firmware=None, omit_firmware=False, preflight_error=None,
                      ordinary_dependency=None, prepared=False):
    root = tmp_path / 'admission-dist'; root.mkdir()
    source = tmp_path / 'scheduler-source'
    prefix = source / 'usr'
    tool_dir = prefix / 'share/SimaScheduler/tools'; tool_dir.mkdir(parents=True)
    marker = tmp_path / 'executed'
    firmware = firmware if firmware is not None else {'required': False, 'debian_package': None}
    tool = tool_dir / 'platform_admission.py'
    tool.write_text('''import hashlib, json, pathlib, sys
from fixture_policy import RESULT
pathlib.Path(''' + repr(str(marker)) + ''').write_text('executed')
pathlib.Path(''' + repr(str(marker.with_suffix('.argv'))) + ''').write_text(json.dumps(sys.argv[1:]))
with pathlib.Path(''' + repr(str(marker.with_suffix('.calls'))) + ''').open('a') as stream:
    stream.write(json.dumps(sys.argv[1:]) + '\\n')
if sys.argv[1] == 'retirements' and ''' + repr(retirement_error) + ''' is not None:
    raise SystemExit(''' + repr(retirement_error) + ''')
if sys.argv[1] == 'transaction' and '--resume-incomplete' not in sys.argv and ''' + repr(final_transaction_error) + ''' is not None:
    raise SystemExit(''' + repr(final_transaction_error) + ''')
if sys.argv[1] == 'transaction' and ''' + repr(transaction_error) + ''' is not None:
    raise SystemExit(''' + repr(transaction_error) + ''')
if sys.argv[1] == 'preflight' and ''' + repr(preflight_error) + ''' is not None:
    raise SystemExit(''' + repr(preflight_error) + ''')
if sys.argv[1] == 'check' and ''' + repr(ordinary_dependency is not None) + ''' and not pathlib.Path(''' + repr(str(ordinary_dependency)) + ''').is_file():
    raise SystemExit('producer rejected missing ordinary dependency')
directory = pathlib.Path(sys.argv[sys.argv.index('--directory') + 1])
receipt = json.loads((directory / 'resolved-deps-manifest.json').read_text())
if receipt.get('runner', {}).get('buildinfo', {}).get('platform_runtime_packages') != ['fixture-platform']:
    raise SystemExit('producer rejected missing Platform declaration')
if 'PlatformRuntime' not in receipt.get('external_dependencies', {}):
    raise SystemExit('producer rejected missing Platform evidence')
preparation = None
if ''' + repr(prepared) + ''' and '--prepare' in sys.argv:
    context = pathlib.Path(sys.argv[sys.argv.index('--prepare') + 1])
    context.mkdir(mode=0o700)
    context = context / 'context.json'
    context.write_text('{"fixture": "prepared candidate"}')
    preparation = {'path': str(context), 'sha256': hashlib.sha256(context.read_bytes()).hexdigest()}
elif '--prepared' in sys.argv:
    context = pathlib.Path(sys.argv[sys.argv.index('--prepared') + 1])
    digest = sys.argv[sys.argv.index('--prepared-sha256') + 1]
    if hashlib.sha256(context.read_bytes()).hexdigest() != digest:
        raise SystemExit('producer rejected changed preparation')
    preparation = {'path': str(context), 'sha256': digest}
if sys.argv[1] == 'retirements':
    result = ''' + repr({'schema_version': 1, 'status': 'PASS',
        'scope': 'read-only-package-retirement-proposal', 'repair_incomplete': True,
        'incomplete_packages': [], 'retirements': retirements or {}, 'firmware': firmware}) + '''
else:
    result = dict(RESULT)
if preparation is not None:
    result['preparation'] = preparation
print(json.dumps(result))
''')
    result = {'schema_version': 1, 'redistributed_provider_controls': [],
              'platform_packages': {'fixture-platform': 'arm64'},
              'packages': {'fixture-platform': {'Package': 'fixture-platform', 'Version': '2',
                                                'Architecture': 'arm64'}},
              'providers': {'libfixture.so': {'package': 'fixture-platform',
                                            'path': '/usr/lib/libfixture.so', 'sha256': 'a' * 64}}}
    if not omit_firmware:
        result['firmware'] = firmware
    if empty_platform:
        for key in ('platform_packages', 'packages', 'providers'):
            result[key] = {}
    (tool_dir / 'fixture_policy.py').write_text('RESULT = ' + repr(result) + '\n')
    files = {}
    for path in tool_dir.iterdir():
        path.chmod(0o644)
        files[path.relative_to(prefix).as_posix()] = {
            'kind': 'file', 'sha256': admission.sha(path), 'mode': 0o644}
    info = {'schema_version': 1, 'component': 'scheduler', 'installed_files': files,
            'installed_payload_sha256': admission.canonical(files)}
    info['package_sha256'] = admission.canonical(info)
    (prefix / 'share/SimaScheduler/buildinfo.json').write_text(json.dumps(info))
    (source / 'DEBIAN').mkdir()
    (source / 'DEBIAN/control').write_text(
        'Package: simaai-scheduler\nVersion: 1\nArchitecture: arm64\n'
        'Maintainer: Test <test@example.invalid>\nDescription: authenticated tooling fixture\n')
    receipt = {'scheduler': {'buildinfo': info},
               'runner': {'buildinfo': {'platform_runtime_packages': ['fixture-platform']}},
               'external_dependencies': {'PlatformRuntime': {'schema_version': 1}}}
    (root / 'resolved-deps-manifest.json').write_text(json.dumps(receipt))
    archive = root / 'scheduler.deb'
    def rebuild():
        subprocess.run(['dpkg-deb', '--build', '--root-owner-group', str(source), str(archive)],
                       check=True, capture_output=True)
    rebuild()
    return root, source, tool, marker, result, rebuild


def test_installed_scheduler_tool_is_authenticated_and_read_only(tmp_path):
    root, source, tool, marker, expected, _ = admission_fixture(tmp_path)
    before = {p.relative_to(root): p.read_bytes() for p in root.rglob('*') if p.is_file()}
    assert admission.invoke(root, 'describe') == expected
    assert marker.read_text() == 'executed'
    assert before == {p.relative_to(root): p.read_bytes() for p in root.rglob('*') if p.is_file()}
    assert not list(source.rglob('__pycache__'))


def test_optional_split_admission_discovers_archives_once(tmp_path):
    root, _, _, marker, expected, _ = admission_fixture(tmp_path)
    with patch.object(admission.subprocess, 'check_output', wraps=subprocess.check_output) as query:
        assert admission.optional_admission(root, 'check', installed=True) == {**expected, 'split_cohort': True}
    package_queries = [call.args[0] for call in query.call_args_list if call.args[0][0] == 'dpkg-deb']
    assert package_queries == [['dpkg-deb', '-f', str(root / 'scheduler.deb'), 'Package']]
    assert marker.read_text() == 'executed'
    assert json.loads(marker.with_suffix('.argv').read_text()) == ['check', '--directory', str(root), '--installed']


@pytest.mark.parametrize('kind', ['duplicate', 'symlink'])
def test_optional_admission_rejects_ambiguous_or_nonregular_archives_before_import(tmp_path, kind):
    root, _, _, marker, _, _ = admission_fixture(tmp_path)
    extra = root / 'another.deb'
    if kind == 'duplicate':
        shutil.copyfile(root / 'scheduler.deb', extra)
    else:
        extra.symlink_to('scheduler.deb')
    with pytest.raises(admission.AdmissionError, match='Exactly one|Nonregular'):
        admission.optional_admission(root, 'check')
    assert not marker.exists()


@pytest.mark.parametrize('action,installed,expected_action', [
    ('preflight-if-declared', False, 'preflight'),
    ('check-if-declared', False, 'check'),
    ('check-if-declared', True, 'check'),
])
def test_cli_admission_phases_delegate_exact_authenticated_action(tmp_path, action, installed, expected_action):
    root, _, _, marker, expected, _ = admission_fixture(tmp_path)
    result = subprocess.run([sys.executable, str(ROOT / 'tools/scheduler_platform_admission.py'),
                             action, '--directory', str(root), *(['--installed'] if installed else [])],
                            text=True, capture_output=True)
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout) == {**expected, 'split_cohort': True}
    assert json.loads(marker.with_suffix('.argv').read_text()) == [
        expected_action, '--directory', str(root), *(['--installed'] if installed else [])]


@pytest.mark.parametrize('action', ['preflight-if-declared', 'check-if-declared',
                                  'transaction-if-declared', 'retirements'])
def test_preparation_token_is_forwarded_only_to_authenticated_owner(tmp_path, action):
    root, _, _, marker, expected, _ = admission_fixture(tmp_path, prepared=True)
    context_dir, baseline = tmp_path / 'prepared', tmp_path / 'before.json'
    command = [sys.executable, str(ROOT / 'tools/scheduler_platform_admission.py')]
    initial = subprocess.run([*command, 'preflight-if-declared', '--directory', str(root),
                              '--prepare', str(context_dir), '--output', str(baseline)],
                             text=True, capture_output=True)
    assert initial.returncode == 0, initial.stderr
    report = json.loads(baseline.read_text())
    token = report['preparation']
    assert token['path'] == str(context_dir / 'context.json')
    assert token['sha256'] == admission.sha(context_dir / 'context.json')
    if action in ('transaction-if-declared', 'retirements'):
        # These commands reuse preparation without comparing provider policy.
        report['providers'] = {'unrelated': {}}
        baseline.write_text(json.dumps(report))
        options = ['--prepared-from', str(baseline)]
    else:
        options = ['--baseline', str(baseline)]
    if action == 'transaction-if-declared':
        simulation = tmp_path / 'simulation'; simulation.write_text('')
        options += ['--simulation', str(simulation)]
    elif action == 'check-if-declared':
        options += ['--installed']
    result = subprocess.run([*command, action, '--directory', str(root), *options],
                            text=True, capture_output=True)
    assert result.returncode == 0, result.stderr
    calls = [json.loads(line) for line in marker.with_suffix('.calls').read_text().splitlines()]
    assert len(calls) == 2
    assert calls[0] == ['preflight', '--directory', str(root), '--prepare', str(context_dir)]
    assert calls[1][-4:] == ['--prepared', token['path'], '--prepared-sha256', token['sha256']]
    if action != 'retirements':
        assert json.loads(result.stdout) == {**expected, 'preparation': token, 'split_cohort': True}


@pytest.mark.parametrize('mutation', ['null', 'missing', 'relative', 'digest', 'symlink'])
def test_malformed_preparation_token_is_rejected_before_owner_import(tmp_path, mutation):
    root, _, _, marker, expected, _ = admission_fixture(tmp_path)
    context = tmp_path / 'context.json'; context.write_text('{}')
    token = {'path': str(context), 'sha256': admission.sha(context)}
    if mutation == 'null': token = None
    elif mutation == 'missing': token = {}
    elif mutation == 'relative': token['path'] = 'context.json'
    elif mutation == 'digest': token['sha256'] = 'not-a-digest'
    else:
        link = tmp_path / 'linked-context'; link.symlink_to(context)
        token['path'] = str(link)
    baseline = tmp_path / 'before.json'
    baseline.write_text(json.dumps({**expected, 'preparation': token}))
    result = subprocess.run([sys.executable, str(ROOT / 'tools/scheduler_platform_admission.py'),
                             'preflight-if-declared', '--directory', str(root), '--baseline', str(baseline)],
                            text=True, capture_output=True)
    assert result.returncode != 0
    assert 'preparation' in result.stderr.lower()
    assert not marker.exists()


@pytest.mark.parametrize('mutation', ['context', 'digest'])
def test_changed_preparation_is_rejected_by_owner_without_retry_or_execution(tmp_path, mutation):
    root, _, _, marker, _, _ = admission_fixture(tmp_path, prepared=True)
    report = admission.invoke(root, 'preflight', prepare=tmp_path / 'prepared')
    token = dict(report['preparation'])
    untrusted = tmp_path / 'untrusted-executed'
    if mutation == 'context':
        Path(token['path']).write_text(f'from pathlib import Path; Path({str(untrusted)!r}).touch()\n')
    else:
        token['sha256'] = '0' * 64
    with pytest.raises(subprocess.CalledProcessError):
        admission.invoke(root, 'check', installed=True, prepared=token)
    calls = [json.loads(line) for line in marker.with_suffix('.calls').read_text().splitlines()]
    assert [call[0] for call in calls] == ['preflight', 'check']
    assert not untrusted.exists()


def test_absent_preparation_token_keeps_fresh_admission_path(tmp_path):
    root, _, _, marker, expected, _ = admission_fixture(tmp_path)
    baseline = tmp_path / 'before.json'; baseline.write_text(json.dumps(expected))
    result = subprocess.run([sys.executable, str(ROOT / 'tools/scheduler_platform_admission.py'),
                             'preflight-if-declared', '--directory', str(root), '--baseline', str(baseline)],
                            text=True, capture_output=True)
    assert result.returncode == 0, result.stderr
    assert json.loads(marker.with_suffix('.argv').read_text()) == ['preflight', '--directory', str(root)]


@pytest.mark.parametrize('installed', [False, True])
def test_explicit_full_check_never_falls_back_to_preflight(tmp_path, installed):
    dependency = tmp_path / 'ordinary-provider-installed'
    root, _, _, marker, _, _ = admission_fixture(tmp_path, ordinary_dependency=dependency)
    result = subprocess.run([sys.executable, str(ROOT / 'tools/scheduler_platform_admission.py'),
                             'check-if-declared', '--directory', str(root),
                             *(['--installed'] if installed else [])], text=True, capture_output=True)
    assert result.returncode != 0
    assert 'producer rejected missing ordinary dependency' in result.stderr
    calls = [json.loads(line) for line in marker.with_suffix('.calls').read_text().splitlines()]
    assert calls == [['check', '--directory', str(root), *(['--installed'] if installed else [])]]


@pytest.mark.parametrize('options', [
    ['--installed'], ['--simulation', 'simulation'], ['--repair-incomplete'], ['--resume-incomplete'],
])
def test_preflight_cannot_accept_other_phase_options(tmp_path, options):
    root, _, _, marker, _, _ = admission_fixture(tmp_path)
    result = subprocess.run([sys.executable, str(ROOT / 'tools/scheduler_platform_admission.py'),
                             'preflight-if-declared', '--directory', str(root), *options],
                            text=True, capture_output=True)
    assert result.returncode != 0
    assert not marker.exists()


@pytest.mark.parametrize('action', ['preflight-if-declared', 'check-if-declared'])
def test_legacy_optional_admission_does_not_invent_split_providers(tmp_path, action):
    result = subprocess.run([sys.executable, str(ROOT / 'tools/scheduler_platform_admission.py'),
                             action, '--directory', str(tmp_path)], text=True, capture_output=True)
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout) == {
        'schema_version': 1, 'platform_packages': {}, 'packages': {}, 'providers': {},
        'split_cohort': False, 'firmware': {'required': False, 'debian_package': None}}


def test_authenticated_firmware_requirement_is_forwarded_without_reclassification(tmp_path):
    firmware = {'required': True, 'debian_package': {
        'Package': 'simaai-kernels-firmware', 'Version': '1.2+cohort',
        'Architecture': 'arm64', 'deb_sha256': 'b' * 64}}
    root, _, _, _, expected, _ = admission_fixture(tmp_path, firmware=firmware)
    result = admission.optional_board_check(root)
    assert result == {**expected, 'split_cohort': True}
    assert admission.firmware_control(result) == firmware['debian_package']
    # A later provider check must retain the exact firmware package identity.
    changed = copy.deepcopy(result)
    changed['firmware']['debian_package']['deb_sha256'] = 'c' * 64
    with pytest.raises(admission.AdmissionError, match='firmware identity changed'):
        admission.same_providers(result, changed)


@pytest.mark.parametrize('firmware', [
    {}, {'required': 'false', 'debian_package': None},
    {'required': False, 'debian_package': {}},
    {'required': True, 'debian_package': None},
    {'required': True, 'debian_package': {'Package': '../firmware', 'Version': '1',
                                       'Architecture': 'arm64', 'deb_sha256': 'a' * 64}},
    {'required': True, 'debian_package': {'Package': 'firmware', 'Version': '1\nother',
                                       'Architecture': 'arm64', 'deb_sha256': 'a' * 64}},
    {'required': True, 'debian_package': {'Package': 'firmware', 'Version': '1',
                                       'Architecture': 'all', 'deb_sha256': 'a' * 64}},
    {'required': True, 'debian_package': {'Package': 'firmware', 'Version': '1',
                                       'Architecture': 'arm64', 'deb_sha256': 'missing'}},
])
def test_authenticated_split_response_cannot_omit_or_malformed_firmware_policy(tmp_path, firmware):
    root, _, _, _, _, _ = admission_fixture(tmp_path, firmware=firmware)
    with pytest.raises(admission.AdmissionError, match='firmware'):
        admission.optional_board_check(root)


def test_old_split_tooling_cannot_silently_omit_firmware_requirement(tmp_path):
    root, _, _, _, _, _ = admission_fixture(tmp_path, omit_firmware=True)
    with pytest.raises(admission.AdmissionError, match='firmware classification'):
        admission.invoke(root, 'describe')


@pytest.mark.parametrize('repair,resume', [(False, False), (True, False), (True, True)])
def test_transaction_delegates_regular_plan_with_exact_arguments(tmp_path, repair, resume):
    root, _, _, marker, expected, _ = admission_fixture(tmp_path)
    simulation = tmp_path / 'apt simulation.log'; simulation.write_text('Inst fixture (2 local-deb)\n')
    result = admission.optional_admission(root, 'transaction', simulation=simulation,
                                         repair_incomplete=repair, resume_incomplete=resume)
    assert result == {**expected, 'split_cohort': True}
    arguments = json.loads(marker.with_suffix('.argv').read_text())
    assert arguments == ['transaction', '--directory', str(root), '--simulation', str(simulation),
                         *(['--repair-incomplete'] if repair else []),
                         *(['--resume-incomplete'] if resume else [])]


@pytest.mark.parametrize('kind', ['missing', 'directory', 'symlink'])
def test_transaction_rejects_nonregular_simulation_before_import(tmp_path, kind):
    root, _, _, marker, _, _ = admission_fixture(tmp_path)
    simulation = tmp_path / 'simulation'
    if kind == 'directory':
        simulation.mkdir()
    elif kind == 'symlink':
        target = tmp_path / 'target'; target.write_text('')
        simulation.symlink_to(target)
    with pytest.raises(admission.AdmissionError, match='regular file'):
        admission.invoke(root, 'transaction', simulation=simulation)
    assert not marker.exists()


def test_legacy_transaction_cannot_request_incomplete_repair(tmp_path):
    simulation = tmp_path / 'simulation'; simulation.write_text('')
    assert admission.optional_admission(tmp_path, 'transaction', simulation=simulation)['split_cohort'] is False
    with pytest.raises(admission.AdmissionError, match='authenticated split'):
        admission.optional_admission(tmp_path, 'transaction', simulation=simulation, repair_incomplete=True)


@pytest.mark.parametrize('mutation', ['helper', 'sibling', 'mode', 'extra', 'missing', 'symlink', 'receipt', 'inventory_digest'])
@pytest.mark.parametrize('action', ['describe', 'preflight', 'check', 'transaction', 'retirements'])
def test_scheduler_tampering_rejected_before_import(tmp_path, mutation, action):
    root, source, tool, marker, _, rebuild = admission_fixture(tmp_path)
    if mutation == 'helper':
        tool.write_text('raise SystemExit("untrusted helper executed")\n')
    elif mutation == 'sibling':
        tool.with_name('fixture_policy.py').write_text('raise SystemExit("untrusted sibling executed")\n')
    elif mutation == 'mode':
        tool.chmod(0o755)
    elif mutation == 'extra':
        tool.with_name('unrecorded.py').write_text('raise SystemExit("unrecorded")\n')
    elif mutation == 'missing':
        tool.unlink()
    elif mutation == 'symlink':
        sibling = tool.with_name('fixture_policy.py')
        target = source / 'usr/share/fixture_policy.py'
        sibling.rename(target)
        sibling.symlink_to('../../fixture_policy.py')
    elif mutation == 'receipt':
        change(root, 'resolved-deps-manifest.json', lambda value: value['scheduler']['buildinfo'].update(component='other'))
    elif mutation == 'inventory_digest':
        receipt = source / 'usr/share/SimaScheduler/buildinfo.json'
        data = json.loads(receipt.read_text()); data['installed_payload_sha256'] = '0' * 64
        data['package_sha256'] = admission.canonical({k: v for k, v in data.items() if k != 'package_sha256'})
        receipt.write_text(json.dumps(data))
        change(root, 'resolved-deps-manifest.json', lambda value: value['scheduler'].update(buildinfo=data))
    rebuild()
    options = {}
    if action == 'transaction':
        simulation = tmp_path / 'simulation'; simulation.write_text('')
        options = {'simulation': simulation, 'repair_incomplete': True}
    with pytest.raises(admission.AdmissionError):
        admission.invoke(root, action, **options)
    assert not marker.exists()


@pytest.mark.parametrize('mutation', ['declaration', 'evidence', 'runner', 'receipt'])
@pytest.mark.parametrize('action', ['preflight', 'check'])
def test_actual_split_owner_cannot_skip_admission_by_stripping_receipt(tmp_path, mutation, action):
    root, _, _, marker, _, _ = admission_fixture(tmp_path)
    if mutation == 'declaration':
        change(root, 'resolved-deps-manifest.json', lambda value: value['runner']['buildinfo'].clear())
    elif mutation == 'evidence':
        change(root, 'resolved-deps-manifest.json', lambda value: value['external_dependencies'].clear())
    elif mutation == 'runner':
        change(root, 'resolved-deps-manifest.json', lambda value: value.pop('runner'))
    else:
        (root / 'resolved-deps-manifest.json').unlink()
    with pytest.raises((admission.AdmissionError, subprocess.CalledProcessError)):
        admission.optional_admission(root, action)
    if mutation == 'receipt':
        assert not marker.exists()


@pytest.mark.parametrize('action', ['Inst', 'Remv'])
@pytest.mark.parametrize('package', ['fixture-platform', 'fixture-platform:arm64'])
def test_apt_cannot_mutate_admitted_platform_provider(tmp_path, action, package):
    path = tmp_path / 'plan'; path.write_text(action + ' ' + package + ' [2] (1 local-deb)\n')
    with pytest.raises(admission.AdmissionError, match='replace or remove'):
        admission.verify_plan({'platform_packages': {'fixture-platform': 'arm64'}}, path)


def test_same_platform_identity_and_product_only_plan_pass(tmp_path):
    _, _, _, _, result, _ = admission_fixture(tmp_path)
    admission.same_providers(result, copy.deepcopy(result))
    plan = tmp_path / 'plan'; plan.write_text('Inst sima-neat [1] (2 local-deb)\n')
    admission.verify_plan(result, plan)
    for key in ('packages', 'providers', 'platform_packages'):
        changed = copy.deepcopy(result); changed[key] = {}
        with pytest.raises(admission.AdmissionError, match='identity changed'):
            admission.same_providers(result, changed)


def test_verifier_uses_genuine_authenticated_scheduler_description(tmp_path):
    root, _, tool, marker, expected, rebuild = admission_fixture(tmp_path)
    assert verifier.scheduler_platform_description(root) == expected
    marker.unlink()
    tool.unlink(); rebuild()
    with pytest.raises(verifier.ContractError, match='classification failed'):
        verifier.scheduler_platform_description(root)
    assert not marker.exists()


def test_delegated_platform_package_cannot_be_redistributed(tmp_path):
    controls = fixture(tmp_path)
    controls.fixture_description = {'schema_version': 1, 'redistributed_provider_controls': [],
                                    'platform_packages': {'simaai-runner': 'arm64'},
                                    'firmware': {'required': False, 'debian_package': None}}
    with patch.object(verifier, 'control', controls), pytest.raises(
            verifier.ContractError, match='Platform-owned provider DEB'):
        run(tmp_path)


def installer_shell(root, body):
    return subprocess.run(['bash', '-c', 'source "$1"; cd "$2"; ' + body,
                           'bash', str(ROOT / 'tools/install_neat_framework.sh'), str(root)],
                          text=True, capture_output=True)


# These tests exercise the real shell/delegate/DEB authentication boundary. The
# sealed producer double owns its yes/no decision; Scheduler's package suite
# tests real dpkg ownership, pending states and APT action admission.
TRANSACTION_SETUP = '''
DEBS=(./scheduler.deb)
refresh_apt_metadata_for_board_install() { :; }
stop_board_runtime_before_install() { :; }
collect_board_heal_specs() { :; }
install_python_environment() { echo PYNEAT >> commands; }
dpkg_package_database_is_configured() { return 0; }
board_runtime_is_legacy() { return 0; }
complete_board_install_after_packages() { install_python_environment; echo COMPLETE; }
remove_installed_local_deb_packages() { echo REMOVE >> commands; }
run_sudo() {
  printf '%s\\n' "$*" >> commands
  if [[ " $* " == *" --simulate "* ]]; then
    echo 'Inst simaai-scheduler (1 local-deb [arm64])'
    echo 'Conf simaai-scheduler (1 local-deb [arm64])'
    return 0
  fi
  if [[ "$1 ${2:-}" == 'apt-get install' ]]; then
    echo APPLY >> commands
    return "${APPLY_STATUS:-0}"
  fi
  [[ "$1 ${2:-}" == 'apt-get check' || "$1" == */ldconfig || "$1" == ldconfig ]]
}
'''


@pytest.mark.parametrize('repair', [False, True])
@pytest.mark.parametrize('allowed', [False, True])
def test_board_applies_only_authenticated_admitted_transaction(tmp_path, repair, allowed):
    root, _, _, marker, _, _ = admission_fixture(
        tmp_path, empty_platform=True, transaction_error=None if allowed else 'foreign pending package')
    result = installer_shell(root, TRANSACTION_SETUP +
                             ('apt_package_database_is_healthy() { grep -q APPLY commands 2>/dev/null; }\n'
                              if repair else 'apt_package_database_is_healthy() { return 0; }\n') +
                             'install_debs_on_board\n')
    assert (result.returncode == 0) == allowed, result.stdout + result.stderr
    commands = (root / 'commands').read_text()
    assert ('APPLY' in commands) == allowed
    assert ('COMPLETE' in result.stdout) == allowed
    assert ('PYNEAT' in commands) == allowed
    if allowed:
        assert commands.rindex('APPLY') < commands.index('PYNEAT')
    calls = [json.loads(line) for line in marker.with_suffix('.calls').read_text().splitlines()]
    admissions = [call for call in calls if call[0] == 'transaction']
    assert len(admissions) == (2 if allowed and repair else 1)
    assert ('--repair-incomplete' in admissions[0]) == repair
    assert ('--resume-incomplete' in admissions[0]) == repair
    if allowed and repair:
        assert '--repair-incomplete' in admissions[1] and '--resume-incomplete' not in admissions[1]
    assert sum(call[0] == 'retirements' for call in calls) == int(repair)
    transactions = [line for line in commands.splitlines() if line.startswith('apt-get install')]
    assert len(transactions) == ((4 if repair else 2) if allowed else 1)
    for i, command in enumerate(transactions):
        assert ('--no-remove' in command) == repair
        assert ('--reinstall' in command) == (not repair or i >= 2)
        assert './scheduler.deb simaai-scheduler:arm64=1' in command
    assert 'REMOVE' not in commands and 'dpkg -i' not in commands


def test_failed_admitted_repair_never_enters_opted_in_maintenance(tmp_path):
    root, _, _, _, _, _ = admission_fixture(tmp_path)
    result = installer_shell(root, TRANSACTION_SETUP + '''
apt_package_database_is_healthy() { return 1; }
NEAT_INSTALLER_ALLOW_PACKAGE_REMOVAL=ON
NEAT_INSTALLER_ALLOW_DPKG_FALLBACK=ON
APPLY_STATUS=100
install_debs_on_board
''')
    assert result.returncode != 0
    assert 'Exact split-cohort recovery failed' in result.stderr
    commands = (root / 'commands').read_text()
    assert commands.count('APPLY') == 1
    assert 'REMOVE' not in commands and 'dpkg -i' not in commands
    assert 'COMPLETE' not in result.stdout


@pytest.mark.parametrize('state', [1, 2])
def test_split_pending_state_or_query_error_cannot_use_healthy_transaction(tmp_path, state):
    root, _, _, marker, _, _ = admission_fixture(tmp_path, empty_platform=True)
    result = installer_shell(root, TRANSACTION_SETUP + f'''
apt_package_database_is_healthy() {{ return 0; }}
dpkg_package_database_is_configured() {{ if grep -q APPLY commands 2>/dev/null; then return 0; fi; return {state}; }}
install_debs_on_board
''')
    calls = [json.loads(line) for line in marker.with_suffix('.calls').read_text().splitlines()]
    transactions = [call for call in calls if call[0] == 'transaction']
    if state == 1:
        assert result.returncode == 0, result.stdout + result.stderr
        assert len(transactions) == 2 and '--repair-incomplete' in transactions[0]
        assert '--repair-incomplete' in transactions[1] and '--resume-incomplete' not in transactions[1]
        commands = (root / 'commands').read_text().splitlines()
        assert all('--no-remove' in line for line in commands if line.startswith('apt-get install'))
    else:
        assert result.returncode != 0
        assert 'Cannot read dpkg package states' in result.stderr
        assert not transactions
        assert not (root / 'commands').exists()


def test_split_maintenance_retry_is_readmitted_and_never_direct_dpkg(tmp_path):
    root, _, _, marker, _, _ = admission_fixture(tmp_path, empty_platform=True)
    result = installer_shell(root, TRANSACTION_SETUP + '''
apt_package_database_is_healthy() { return 0; }
NEAT_INSTALLER_ALLOW_PACKAGE_REMOVAL=ON
NEAT_INSTALLER_ALLOW_DPKG_FALLBACK=ON
APPLY_STATUS=100
install_debs_on_board
''')
    assert result.returncode != 0
    assert 'refusing direct dpkg' in result.stderr
    calls = [json.loads(line) for line in marker.with_suffix('.calls').read_text().splitlines()]
    assert len([call for call in calls if call[0] == 'transaction']) == 2
    commands = (root / 'commands').read_text()
    assert commands.count('APPLY') == 2
    assert commands.count('REMOVE') == 1
    assert commands.count('--simulate') == 2
    assert 'dpkg -i' not in commands
    assert 'COMPLETE' not in result.stdout


def test_unhealthy_legacy_board_still_refuses_before_simulation(tmp_path):
    result = installer_shell(tmp_path, TRANSACTION_SETUP + '''
DEBS=()
apt_package_database_is_healthy() { return 1; }
install_debs_on_board
''')
    assert result.returncode != 0
    assert 'APT package state is unhealthy' in result.stderr
    assert not (tmp_path / 'commands').exists()


@pytest.mark.parametrize('allowed', [False, True])
def test_ros2_uses_same_ownership_gate_without_board_provider_admission(tmp_path, allowed):
    root, _, _, marker, _, _ = admission_fixture(
        tmp_path, transaction_error=None if allowed else 'undeclared file transfer')
    result = installer_shell(root, TRANSACTION_SETUP + '''
apt_package_database_is_healthy() { return 0; }
validate_ros2_sdk_native_host() { :; }
validate_single_sima_neat_package_pair() { :; }
validate_ros2_sdk_deb_architectures() { :; }
validate_ros2_sdk_tvm_runtime() { :; }
install_ros2_sdk_tvm_runtime() { :; }
verify_ros2_sdk_deb_packages_installed() { :; }
repair_global_sima_neat_lib_links() { :; }
verify_global_sima_neat_lib_links() { :; }
install_debs_in_ros2_sdk
''')
    assert (result.returncode == 0) == allowed, result.stdout + result.stderr
    calls = [json.loads(line) for line in marker.with_suffix('.calls').read_text().splitlines()]
    assert [call[0] for call in calls] == ['transaction']
    assert all('--repair-incomplete' not in call for call in calls)
    commands = (root / 'commands').read_text()
    assert ('APPLY' in commands) == allowed
    for line in commands.splitlines():
        if line.startswith('apt-get install'):
            assert '--no-remove' in line and '--fix-broken' not in line


def test_ros2_unhealthy_state_does_not_enter_board_repair(tmp_path):
    root, _, _, marker, _, _ = admission_fixture(tmp_path)
    result = installer_shell(root, TRANSACTION_SETUP + '''
apt_package_database_is_healthy() { return 1; }
validate_ros2_sdk_native_host() { :; }
validate_single_sima_neat_package_pair() { :; }
validate_ros2_sdk_deb_architectures() { :; }
validate_ros2_sdk_tvm_runtime() { :; }
install_debs_in_ros2_sdk
''')
    assert result.returncode != 0
    assert 'Repair the container package database first' in result.stderr
    assert not marker.exists()
    assert not (root / 'commands').exists()


@pytest.mark.parametrize('override', ['FORCE_INSTALL=1', 'NEAT_INSTALLER_SKIP_PLATFORM_CHECK=ON'])
@pytest.mark.parametrize('valid', [False, True])
def test_board_overrides_allow_prerequisites_but_cannot_skip_package_admission(tmp_path, override, valid):
    root, _, tool, marker, _, rebuild = admission_fixture(tmp_path)
    if not valid:
        tool.unlink(); rebuild()
    result = installer_shell(root, f'''ENV_MODE=modalix-board; {override};
run_sudo() {{ echo "$1"; }}
ensure_platform_compatible
[[ ! -e ../executed ]]
run_sudo PREREQUISITE
prepare_board_platform_admission
run_sudo NEAT-PACKAGES
''')
    assert (result.returncode == 0) == valid, result.stderr
    assert 'PREREQUISITE' in result.stdout
    assert ('NEAT-PACKAGES' in result.stdout) == valid
    assert marker.exists() == valid


def test_cheap_platform_mismatch_still_precedes_prerequisites(tmp_path):
    root, _, _, marker, _, _ = admission_fixture(tmp_path)
    (root / 'manifest.json').write_text(json.dumps({'platform-version': '3.0.0'}))
    (root / 'buildinfo').write_text('MACHINE=modalix\nDISTRO_VERSION=2.1.3\n')
    result = installer_shell(root, '''ENV_MODE=modalix-board; FORCE_INSTALL=0
NEAT_INSTALLER_SKIP_PLATFORM_CHECK=OFF; NEAT_BUILDINFO_FILE="$PWD/buildinfo"
ensure_platform_compatible
echo PREREQUISITE
''')
    assert result.returncode != 0
    assert 'Incompatible platform version' in result.stderr
    assert 'PREREQUISITE' not in result.stdout
    assert not marker.exists()


@pytest.mark.parametrize('mode', ['elxr-sdk', 'ros2-sdk'])
def test_sdk_mode_does_not_admit_host_as_board(tmp_path, mode):
    root, _, tool, marker, _, rebuild = admission_fixture(tmp_path)
    tool.unlink(); rebuild()
    result = installer_shell(root, f'ENV_MODE={mode}; FORCE_INSTALL=1; ensure_platform_compatible')
    assert result.returncode == 0, result.stderr
    assert not marker.exists()


@pytest.mark.parametrize('action', ['Inst', 'Remv'])
def test_installer_rejects_provider_solver_mutation_before_execution(tmp_path, action):
    root, _, _, _, _, _ = admission_fixture(tmp_path)
    result = installer_shell(root, f'''prepare_board_platform_admission
printf '{action} fixture-platform:arm64 [2] (1 fixture)\\n' > simulation
verify_board_platform_plan simulation
echo MUTATION
''')
    assert result.returncode != 0
    assert 'MUTATION' not in result.stdout


@pytest.mark.parametrize('recheck', ['prepare_board_platform_admission',
                                   'complete_board_install_after_packages'])
def test_installer_rechecks_providers_before_context_reuse_or_runtime_restart(tmp_path, recheck):
    root, _, _, _, _, _ = admission_fixture(tmp_path)
    result = installer_shell(root, '''prepare_board_platform_admission
verify_board_platform_admission --installed
python3 - "$BOARD_PLATFORM_ADMISSION_DIR/before.json" <<'MUTATE'
import json, pathlib, sys
p = pathlib.Path(sys.argv[1]); v = json.loads(p.read_text())
v['providers']['libfixture.so']['sha256'] = 'b' * 64
p.write_text(json.dumps(v))
MUTATE
activate_board_runtime_after_install() { echo MUTATION; }
''' + recheck + '\n')
    assert result.returncode != 0
    assert 'MUTATION' not in result.stdout
    assert 'identity changed' in result.stderr


@pytest.mark.parametrize('repair', [False, True])
@pytest.mark.parametrize('failure', [None, 'protected', 'ordinary', 'changed_provider'])
def test_board_stages_protected_preflight_then_full_installed_admission(tmp_path, repair, failure):
    """Exercise shell/DEB/delegate ordering; producer ELF policy belongs to Scheduler."""
    dependency = tmp_path / 'ordinary-provider-installed'
    root, _, _, marker, _, _ = admission_fixture(
        tmp_path, ordinary_dependency=dependency,
        preflight_error='producer rejected protected provider' if failure == 'protected' else None,
        prepared=True)
    body = '''original_complete=$(declare -f complete_board_install_after_packages)
''' + TRANSACTION_SETUP + '''
eval "$original_complete"
EVENTS="${PWD%/*}/executed.calls"
install_board_sentinel() { printf '%s\\n' '["sentinel"]' >> "$EVENTS"; }
require_board_pyneat_wheel() { :; }
install_python_environment() { printf '%s\\n' '["python"]' >> "$EVENTS"; }
install_agent_skills_for_current_user() { :; }
board_runtime_is_legacy() { return 1; }
capture_direct_platform_identity() { echo fixture-platform-identity; }
repair_global_sima_neat_lib_links() { :; }
verify_global_sima_neat_lib_links() { :; }
verify_canonical_palette_installation() { :; }
activate_board_runtime_after_install() {
  echo ACTIVATE >> commands
  printf '%s\\n' '["activate"]' >> "$EVENTS"
}
restart_board_codec_services() {
  echo RESTART >> commands
  printf '%s\\n' '["restart"]' >> "$EVENTS"
}
verify_board_codec_services() { :; }
''' + ('apt_package_database_is_healthy() { grep -q APPLY commands 2>/dev/null; }\n'
       if repair else 'apt_package_database_is_healthy() { return 0; }\n') + r'''
run_sudo() {
  printf '%s\n' "$*" >> commands
  if [[ " $* " == *" --simulate "* ]]; then
    echo 'Inst fixture-ordinary (1 repository [arm64])'
    echo 'Inst simaai-scheduler (1 local-deb [arm64])'
    echo 'Conf simaai-scheduler (1 local-deb [arm64])'
  elif [[ "$1 ${2:-}" == 'apt-get install' ]]; then
    echo APPLY >> commands
    printf '%s\n' '["apply"]' >> "$EVENTS"
    if [[ "$FAILURE" != ordinary ]]; then touch "$DEPENDENCY"; fi
    if [[ "$FAILURE" == changed_provider ]]; then
      python3 - "$BOARD_PLATFORM_ADMISSION_DIR/before.json" <<'MUTATE'
import json, pathlib, sys
p = pathlib.Path(sys.argv[1]); v = json.loads(p.read_text())
v['providers']['libfixture.so']['sha256'] = 'b' * 64
p.write_text(json.dumps(v))
MUTATE
    fi
  elif [[ "$1 ${2:-}" == 'apt-get check' ]]; then
    printf '%s\n' '["apt-check"]' >> "$EVENTS"
  fi
}
ENV_MODE=modalix-board; FORCE_INSTALL=1
ensure_platform_compatible
install_for_environment
'''
    result = installer_shell(root, f'FAILURE={failure}; DEPENDENCY="{dependency}";\n' + body)
    assert (result.returncode == 0) == (failure is None), result.stdout + result.stderr
    commands = (root / 'commands').read_text() if (root / 'commands').exists() else ''
    assert ('APPLY' in commands) == (failure != 'protected')
    assert ('ACTIVATE' in commands) == (failure is None)
    assert ('RESTART' in commands) == (failure is None)
    events = [json.loads(line) for line in marker.with_suffix('.calls').read_text().splitlines()]
    assert events[0] == ['sentinel']
    assert sum(event == ['python'] for event in events) == int(failure is None)
    if failure is None:
        python_index = events.index(['python'])
        last_apply = max(i for i, event in enumerate(events) if event == ['apply'])
        assert last_apply < events.index(['apt-check']) < python_index
        assert events[python_index - 1][0] == 'check'
        assert '--installed' in events[python_index - 1]
        assert events[python_index + 1] == ['activate']
        assert sum(event[0] == 'check' and '--installed' in event for event in events) == 1
        assert python_index < events.index(['activate']) < events.index(['restart'])
    calls = [event for event in events
             if event[0] in ('preflight', 'transaction', 'check', 'retirements')]
    assert calls[0][0] == 'preflight'
    assert '--prepare' in calls[0]
    assert sum(call[0] == 'preflight' for call in calls) == (2 if repair and failure != 'protected' else 1)
    if failure != 'protected':
        context = str(Path(calls[0][calls[0].index('--prepare') + 1]) / 'context.json')
        token_args = ['--prepared', context, '--prepared-sha256',
                      hashlib.sha256(b'{"fixture": "prepared candidate"}').hexdigest()]
        assert all(call[-4:] == token_args and '--prepare' not in call for call in calls[1:])
    if failure == 'protected':
        assert len(calls) == 1
        assert 'producer rejected protected provider' in result.stderr
    elif failure == 'changed_provider' and repair:
        assert calls[-1][0] == 'preflight'
        assert 'identity changed' in result.stderr
    else:
        assert calls[-1] == ['check', '--directory', str(root), '--installed', *token_args]
        checks = [call for call in calls if call[0] == 'check']
        assert len(checks) == 1
        assert calls[-len(checks):] == checks
        assert sum(call[0] == 'transaction' for call in calls) == (2 if repair else 1)
        if failure == 'ordinary':
            assert 'producer rejected missing ordinary dependency' in result.stderr
        elif failure == 'changed_provider':
            assert 'identity changed' in result.stderr


def test_packaging_carries_shared_delegate_and_selected_receipt():
    build = (ROOT / 'build.sh').read_text()
    installer = (ROOT / 'tools/install_neat_framework.sh').read_text()
    assert 'dist/resolved-deps-manifest.json dist/neat-install-manifest.txt' in build
    assert '"tools/scheduler_platform_admission.py" dist/' in build
    assert '"${REPO_ROOT}/tools/scheduler_platform_admission.py"' in build
    assert 'for admission_resource in scheduler_platform_admission.py resolved-deps-manifest.json' in installer
    assert 'cp -f ./resolved-deps-manifest.json "${cache_dir}/"' in installer


@pytest.mark.parametrize('removed,allowed', [
    ('fixture-platform:arm64', False), ('unrelated-dependent', False), ('simaai-scheduler', True),
])
@pytest.mark.parametrize('empty_platform', [False, True])
def test_maintenance_removal_is_still_product_only(tmp_path, removed, allowed, empty_platform):
    root, _, _, _, _, _ = admission_fixture(tmp_path, empty_platform=empty_platform)
    result = installer_shell(root, f'''prepare_board_platform_admission
DEBS=(./scheduler.deb)
dpkg-query() {{ printf 'ii'; }}
run_sudo() {{
  if [[ "$*" == *--simulate* ]]; then
    printf 'Remv {removed} [1]\\n'
  else
    echo MUTATION
  fi
}}
remove_installed_local_deb_packages
''')
    assert (result.returncode == 0) == allowed, result.stdout + result.stderr
    assert ('MUTATION' in result.stdout) == allowed


@pytest.mark.parametrize('libdir,runtime_dir,plugin_dir', [
    ('lib', 'lib/neat/runtime', 'lib/neat/gst-plugins'),
    ('lib64', 'lib64/neat/runtime', 'lib64/neat/gst-plugins'),
    ('lib/aarch64-linux-gnu', 'lib/aarch64-linux-gnu/neat/runtime',
     'lib/aarch64-linux-gnu/neat/gst-plugins'),
    ('lib', 'lib/aarch64-linux-gnu/neat/runtime', 'lib/aarch64-linux-gnu/neat/gst-plugins'),
    ('lib/aarch64-linux-gnu', 'lib/neat/runtime', 'lib/neat/gst-plugins'),
    ('lib64', 'lib/x86_64-linux-gnu/neat/runtime', 'lib/x86_64-linux-gnu/neat/gst-plugins'),
    ('lib/core', 'support/runtime', 'plugins/frontend'),
])
@pytest.mark.parametrize('legacy_abi', ['5', 'previous', 'next'])
def test_actual_core_install_rpath_is_relative_and_shared_only(tmp_path, libdir, runtime_dir, plugin_dir, legacy_abi):
    """Compile the production target properties; static clients own their path.

    These are explicit native host doubles, not cross-target execution. Both
    private DSOs are direct dependencies, matching Scheduler's frontend support.
    Core and Scheduler independently select their install directories.
    """
    production = (ROOT / 'CMakeLists.txt').read_text()
    manifest = json.loads((ROOT / 'deps/manifest.json').read_text())
    abi = manifest['abi-version']
    platform_version = manifest['platform-version']
    # Preserve the released ABI5 witness and both adjacent incompatible SONAMEs.
    # Read the current ABI from the manifest, so future bumps cannot turn the
    # negative fixture into a same-ABI provider.
    if legacy_abi == 'previous':
        legacy_abi = str(int(abi) - 1)
    elif legacy_abi == 'next':
        legacy_abi = str(int(abi) + 1)
    assert int(abi) > 5
    assert legacy_abi != abi
    properties = re.search(r'set_target_properties\(sima_neat PROPERTIES.*?\n\)',
                           production, re.DOTALL).group(0)
    static_properties = re.search(r'set_target_properties\(sima_neat_static PROPERTIES.*?\n\)',
                                  production, re.DOTALL).group(0)
    assert 'INSTALL_RPATH "${SIMANEAT_SCHEDULER_INSTALL_RPATH}"' in properties
    assert 'include(cmake/SchedulerInstallRpath.cmake)' in production
    assert 'simaneat_scheduler_install_rpath(SIMANEAT_SCHEDULER_INSTALL_RPATH)' in production
    assert 'RPATH' not in static_properties
    assert not re.search(r'set\(CMAKE_INSTALL_RPATH', production)
    source = tmp_path / 'source'; source.mkdir()
    (source / 'runtime.cpp').write_text('extern "C" int fixture_plugin();\n'
                                      'extern "C" int fixture_runtime() { return fixture_plugin() - 2; }\n')
    (source / 'plugin.cpp').write_text('extern "C" int fixture_plugin() { return 22; }\n')
    (source / 'core.cpp').write_text('extern "C" int fixture_runtime();\n'
                                    'extern "C" int fixture_plugin();\n'
                                    'extern "C" int fixture_core() { return fixture_runtime() + fixture_plugin(); }\n')
    (source / 'main.cpp').write_text('extern "C" int fixture_core();\n'
                                    'int main() { return fixture_core() == 42 ? 0 : 1; }\n')
    (source / 'CMakeLists.txt').write_text("""cmake_minimum_required(VERSION 3.16)
project(CoreInstalledLoaderFixture LANGUAGES CXX)
include(GNUInstallDirs)
""" + f'''set(SIMANEAT_PLATFORM_VERSION {platform_version})
set(SIMANEAT_ABI_VERSION {abi})
# The namespaced exports retain the selected staging prefix even when a
# transitive dependency has overwritten CMake's ambient PACKAGE_PREFIX_DIR.
# No receipt file is required for this declared-layout calculation.
set(SimaScheduler_BUILD_RECEIPT "{tmp_path}/selected scheduler/share/SimaScheduler/buildinfo.json")
set(SimaScheduler_RUNTIME_DIR "{tmp_path}/selected scheduler/{runtime_dir}")
set(SimaScheduler_PLUGIN_DIR "{tmp_path}/selected scheduler/{plugin_dir}")
set(PACKAGE_PREFIX_DIR "{tmp_path}/unrelated-dependency")
include("{ROOT}/cmake/SchedulerInstallRpath.cmake")
simaneat_scheduler_install_rpath(SIMANEAT_SCHEDULER_INSTALL_RPATH)
set(PROVIDER_RUNTIME_DIR "{runtime_dir}")
set(PROVIDER_PLUGIN_DIR "{plugin_dir}")
''' + """
add_library(fixture_runtime SHARED runtime.cpp)
add_library(fixture_plugin SHARED plugin.cpp)
target_link_libraries(fixture_runtime PRIVATE fixture_plugin)
""" + f'''set_target_properties(fixture_runtime PROPERTIES INSTALL_RPATH
  "$ORIGIN;$ORIGIN/{os.path.relpath(plugin_dir, runtime_dir)}")
''' + """
add_library(sima_neat SHARED core.cpp)
add_library(sima_neat_static STATIC core.cpp)
""" + properties + '\n' + static_properties + """
target_link_libraries(sima_neat PRIVATE fixture_runtime fixture_plugin)
target_link_libraries(sima_neat_static PRIVATE fixture_runtime fixture_plugin)
install(TARGETS sima_neat sima_neat_static DESTINATION ${CMAKE_INSTALL_LIBDIR})
install(TARGETS fixture_runtime DESTINATION ${PROVIDER_RUNTIME_DIR})
install(TARGETS fixture_plugin DESTINATION ${PROVIDER_PLUGIN_DIR})
add_executable(shared_client main.cpp)
target_link_libraries(shared_client PRIVATE sima_neat)
set_target_properties(shared_client PROPERTIES INSTALL_RPATH "$ORIGIN/../${CMAKE_INSTALL_LIBDIR}")
add_executable(static_client main.cpp)
target_link_libraries(static_client PRIVATE sima_neat_static)
# This belongs to the final static consumer, not Core's archive/interface.
set_target_properties(static_client PROPERTIES INSTALL_RPATH
  "$ORIGIN/../${PROVIDER_RUNTIME_DIR};$ORIGIN/../${PROVIDER_PLUGIN_DIR}")
add_executable(static_without_path main.cpp)
target_link_libraries(static_without_path PRIVATE sima_neat_static)
install(TARGETS shared_client static_client static_without_path DESTINATION bin)
""")
    env = os.environ.copy()
    for key in ('CC', 'CXX', 'CFLAGS', 'CXXFLAGS', 'CPPFLAGS', 'LDFLAGS', 'CPATH',
                'CPLUS_INCLUDE_PATH', 'LIBRARY_PATH', 'LD_LIBRARY_PATH', 'LD_PRELOAD',
                'LD_AUDIT', 'CMAKE_TOOLCHAIN_FILE', 'CMAKE_PREFIX_PATH', 'DESTDIR', 'SYSROOT'):
        env.pop(key, None)
    build = tmp_path / 'build'; installed = tmp_path / 'installed'
    def command(*args, check=True):
        return subprocess.run(list(map(str, args)), env=env, text=True, capture_output=True, check=check)
    command('cmake', '-S', source, '-B', build, '-DCMAKE_CXX_COMPILER=/usr/bin/c++',
            '-DCMAKE_INSTALL_LIBDIR=' + libdir, '-DCMAKE_INSTALL_PREFIX=' + str(installed))
    command('cmake', '--build', build, '--parallel', '4')
    command('cmake', '--install', build)
    legacy = tmp_path / ('abi' + legacy_abi)
    (legacy / libdir).mkdir(parents=True)
    (legacy / 'bin').mkdir()
    (source / 'legacy.cpp').write_text('extern "C" int fixture_core() { return 42; }\n')
    command('/usr/bin/c++', '-shared', '-fPIC', source / 'legacy.cpp',
            f'-Wl,-soname,libsima_neat.so.{legacy_abi}', '-o', legacy / libdir / f'libsima_neat.so.{legacy_abi}')
    old_client = legacy / 'bin/legacy_client'
    command('/usr/bin/c++', source / 'main.cpp', legacy / libdir / f'libsima_neat.so.{legacy_abi}',
            '-Wl,-rpath,$ORIGIN/../' + libdir, '-o', old_client)
    assert 'x86-64' in command('file', old_client).stdout
    command(old_client)  # The old consumer works with its actual old ABI provider.
    shutil.copy2(old_client, installed / 'bin/legacy_client')
    relocated = tmp_path / 'relocated'
    shutil.copytree(installed, relocated, symlinks=True)
    # Remove the original directory name from lookup, proving relocation rather
    # than accidentally finding the original installation or build tree.
    installed.rename(tmp_path / 'original-install-not-at-its-old-path')
    shutil.rmtree(build)
    expected_rpath = ':'.join('$ORIGIN/' + os.path.relpath(directory, libdir)
                              for directory in (runtime_dir, plugin_dir))
    for prefix in (tmp_path / 'original-install-not-at-its-old-path', relocated):
        dynamic = command('readelf', '-d', prefix / libdir / f'libsima_neat.so.{platform_version}').stdout
        assert f'Library soname: [libsima_neat.so.{abi}]' in dynamic
        assert (prefix / libdir / 'libsima_neat.so').readlink().name == f'libsima_neat.so.{abi}'
        assert not (prefix / libdir / f'libsima_neat.so.{legacy_abi}').exists()
        assert '[' + expected_rpath + ']' in dynamic
        assert str(tmp_path) not in dynamic
        assert 'libfixture_plugin' in dynamic and 'libfixture_runtime' in dynamic
        runtime_dynamic = command('readelf', '-d', prefix / runtime_dir / 'libfixture_runtime.so').stdout
        assert 'libfixture_plugin' in runtime_dynamic
        needed = command('readelf', '-d', prefix / 'bin/shared_client').stdout
        assert f'Shared library: [libsima_neat.so.{abi}]' in needed
        assert f'Shared library: [libsima_neat.so.{legacy_abi}]' in command(
            'readelf', '-d', prefix / 'bin/legacy_client').stdout
        for client in ('shared_client', 'static_client', 'static_without_path', 'legacy_client'):
            executable = prefix / 'bin' / client
            identity = command('file', executable).stdout
            assert 'ELF' in identity and 'x86-64' in identity, identity
            result = command(executable, check=False)
            assert (result.returncode == 0) == (client in ('shared_client', 'static_client')), result.stderr
            if client == 'legacy_client':
                assert f'libsima_neat.so.{legacy_abi}' in result.stderr
        static_dynamic = command('readelf', '-d', prefix / 'bin/static_client').stdout
        assert 'Shared library: [libsima_neat' not in static_dynamic
        assert 'libfixture_plugin' in static_dynamic and 'libfixture_runtime' in static_dynamic


@pytest.mark.parametrize('overrides,error', [
    ({'SimaScheduler_BUILD_RECEIPT': ''}, 'absolute SimaScheduler_BUILD_RECEIPT'),
    ({'SimaScheduler_BUILD_RECEIPT': 'share/SimaScheduler/buildinfo.json'},
     'absolute SimaScheduler_BUILD_RECEIPT'),
    ({'SimaScheduler_BUILD_RECEIPT': '/selected/share/other/buildinfo.json'},
     'receipt must use share/SimaScheduler/buildinfo.json'),
    ({'SimaScheduler_RUNTIME_DIR': ''}, 'absolute SimaScheduler_RUNTIME_DIR'),
    ({'SimaScheduler_PLUGIN_DIR': 'lib/neat/gst-plugins'}, 'absolute SimaScheduler_PLUGIN_DIR'),
    ({'SimaScheduler_RUNTIME_DIR': '/selected/../other/runtime'},
     'SimaScheduler_RUNTIME_DIR must remain within'),
    ({'SimaScheduler_PLUGIN_DIR': '/selected-sibling/plugins'},
     'SimaScheduler_PLUGIN_DIR must remain within'),
    ({'CMAKE_INSTALL_LIBDIR': '../lib'}, 'CMAKE_INSTALL_LIBDIR must remain within'),
    ({'CMAKE_INSTALL_LIBDIR': '/other/lib'}, 'CMAKE_INSTALL_LIBDIR must remain within'),
    ({'CMAKE_INSTALL_LIBDIR': ''}, 'CMAKE_INSTALL_LIBDIR must not be empty'),
    ({'CMAKE_INSTALL_LIBDIR': '/core/lib'}, None),
    ({'SimaScheduler_RUNTIME_DIR': '/selected/lib/../lib/neat/runtime'}, None),
])
def test_scheduler_install_rpath_uses_confined_declared_layout(tmp_path, overrides, error):
    variables = {
        'CMAKE_INSTALL_PREFIX': '/core', 'CMAKE_INSTALL_LIBDIR': 'lib',
        'SimaScheduler_BUILD_RECEIPT': '/selected/share/SimaScheduler/buildinfo.json',
        'SimaScheduler_RUNTIME_DIR': '/selected/lib/neat/runtime',
        'SimaScheduler_PLUGIN_DIR': '/selected/lib/neat/gst-plugins',
        'PACKAGE_PREFIX_DIR': '/unrelated-dependency',
        **overrides,
    }
    script = tmp_path / 'layout.cmake'
    script.write_text('\n'.join(f'set({key} "{value}")' for key, value in variables.items()) + f'''
include("{ROOT}/cmake/SchedulerInstallRpath.cmake")
simaneat_scheduler_install_rpath(result)
message(STATUS "selected-rpath=${{result}}")
''')
    result = subprocess.run(['cmake', '-P', str(script)], text=True, capture_output=True)
    assert (result.returncode != 0) == bool(error), result.stdout + result.stderr
    if error:
        assert error in result.stderr
        assert 'selected-rpath=' not in result.stdout
    else:
        assert 'selected-rpath=$ORIGIN/neat/runtime;$ORIGIN/neat/gst-plugins' in result.stdout


@pytest.mark.parametrize('installed_abi', ['5', '7', 'selected'])
def test_install_smoke_requires_selected_manifest_abi(tmp_path, installed_abi):
    manifest = json.loads((ROOT / 'deps/manifest.json').read_text())
    expected = manifest['abi-version']
    selected = expected if installed_abi == 'selected' else installed_abi
    source = tmp_path / 'source/tests/install_smoke'
    source.mkdir(parents=True)
    (tmp_path / 'source/deps').mkdir()
    shutil.copy2(ROOT / 'deps/manifest.json', tmp_path / 'source/deps/manifest.json')
    # Exercise the actual consumer's admission block, not a duplicated check.
    block = (ROOT / 'tests/install_smoke/CMakeLists.txt').read_text().split('add_executable(', 1)[0]
    (source / 'CMakeLists.txt').write_text(block)
    package = tmp_path / 'package'; package.mkdir()
    (package / 'SimaNeatConfig.cmake').write_text(f'set(SimaNeat_ABI_VERSION "{selected}")\n')
    env = {'PATH': os.environ['PATH'], 'HOME': str(tmp_path), 'LANG': 'C'}
    result = subprocess.run(['cmake', '-S', str(source), '-B', str(tmp_path / 'build'),
                             '-DCMAKE_CXX_COMPILER=/usr/bin/c++', f'-DSimaNeat_DIR={package}'],
                            env=env, text=True, capture_output=True)
    assert (result.returncode == 0) == (selected == expected), result.stdout + result.stderr
    if selected != expected:
        assert f"Expected SimaNeat public ABI {expected}, got '{selected}'" in result.stderr


@pytest.mark.parametrize(('runtime_abi', 'storage_available'), [
    ('selected', True), ('selected', False), ('previous', True), ('next', True),
])
def test_install_smoke_executables_check_selected_abi_and_allocate(
        tmp_path, runtime_abi, storage_available):
    expected = json.loads((ROOT / 'deps/manifest.json').read_text())['abi-version']
    runtime_abi = {'selected': expected, 'previous': str(int(expected) - 1),
                   'next': str(int(expected) + 1)}[runtime_abi]
    source = tmp_path / 'source/tests/install_smoke'
    source.mkdir(parents=True)
    (tmp_path / 'source/deps').mkdir()
    shutil.copy2(ROOT / 'deps/manifest.json', tmp_path / 'source/deps/manifest.json')
    for name in ('CMakeLists.txt', 'main.cpp'):
        shutil.copy2(ROOT / 'tests/install_smoke' / name, source / name)
    provider = tmp_path / 'provider'
    provider.mkdir()
    for name in ('neat/version.h', 'pipeline/TensorCore.h', 'pipeline/TensorTypes.h'):
        target = provider / 'include' / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / 'include' / name, target)
    # Isolate the executable's ABI/allocation oracles, using its actual public
    # declarations. This fixture is not a replacement for installed Core tests.
    (provider / 'provider.cpp').write_text(f'''
#include "neat/version.h"
#include "pipeline/TensorCore.h"
#include <fstream>
extern "C" const char* sima_neat_abi_version() {{ return "{runtime_abi}"; }}
namespace simaai::neat {{
std::shared_ptr<TensorBuffer> make_cpu_owned_storage(std::size_t size_bytes) {{
    std::ofstream("allocation-called") << size_bytes;
    return {"std::make_shared<TensorBuffer>()" if storage_available else "nullptr"};
}}
}}
''')
    (provider / 'CMakeLists.txt').write_text('''
cmake_minimum_required(VERSION 3.16)
project(SmokeOracleProvider LANGUAGES CXX)
add_library(smoke_shared SHARED provider.cpp)
add_library(smoke_static STATIC provider.cpp)
foreach(target smoke_shared smoke_static)
  target_include_directories(${target} PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/include")
  target_compile_features(${target} PRIVATE cxx_std_20)
endforeach()
''')
    provider_build = tmp_path / 'provider-build'
    package = tmp_path / 'package'
    package.mkdir()
    (package / 'SimaNeatConfig.cmake').write_text(f'''
set(SimaNeat_ABI_VERSION "{expected}")
set(SimaNeat_Static_FOUND TRUE)
if(NOT TARGET SimaNeat::sima_neat)
  add_library(SimaNeat::sima_neat SHARED IMPORTED)
  set_target_properties(SimaNeat::sima_neat PROPERTIES
    IMPORTED_LOCATION "{provider_build}/libsmoke_shared.so"
    INTERFACE_INCLUDE_DIRECTORIES "{provider}/include"
    INTERFACE_COMPILE_FEATURES cxx_std_20)
  add_library(SimaNeat::sima_neat_static STATIC IMPORTED)
  set_target_properties(SimaNeat::sima_neat_static PROPERTIES
    IMPORTED_LOCATION "{provider_build}/libsmoke_static.a"
    INTERFACE_INCLUDE_DIRECTORIES "{provider}/include"
    INTERFACE_COMPILE_FEATURES cxx_std_20)
endif()
''')
    env = {'PATH': os.environ['PATH'], 'HOME': str(tmp_path), 'LANG': 'C'}
    machine = platform.machine()
    native_elf = {'x86_64': 'x86-64', 'aarch64': 'aarch64'}
    assert machine in native_elf, f'Unsupported native test architecture: {machine}'
    compiler = subprocess.check_output(['file', '-L', '/usr/bin/c++'], text=True)
    assert 'ELF' in compiler and native_elf[machine] in compiler, compiler
    build = tmp_path / 'build'
    for command in (
        ['cmake', '-S', str(provider), '-B', str(provider_build),
         '-DCMAKE_CXX_COMPILER=/usr/bin/c++'],
        ['cmake', '--build', str(provider_build)],
        ['cmake', '-S', str(source), '-B', str(build),
         '-DCMAKE_CXX_COMPILER=/usr/bin/c++', f'-DSimaNeat_DIR={package}',
         '-DSIMANEAT_SMOKE_STATIC=ON'],
        ['cmake', '--build', str(build)],
    ):
        result = subprocess.run(command, env=env, text=True, capture_output=True)
        assert result.returncode == 0, result.stdout + result.stderr
    expected_exit = 1 if runtime_abi != expected else (0 if storage_available else 2)
    for target in ('install_smoke_app', 'install_smoke_static_app'):
        executable = build / target
        identity = subprocess.check_output(['file', '-L', str(executable)], text=True)
        assert 'ELF' in identity and native_elf[machine] in identity, identity
        working = tmp_path / target
        working.mkdir()
        result = subprocess.run([str(executable)], cwd=working, env=env,
                                text=True, capture_output=True)
        assert result.returncode == expected_exit, result.stdout + result.stderr
        marker = working / 'allocation-called'
        if runtime_abi == expected:
            assert marker.read_text() == '64'
        else:
            assert not marker.exists()


def test_retirement_proposal_delegation_renders_exact_installed_identity(tmp_path):
    expected = {'neat-runtime:arm64': {'version': '0.6.0+develop.arbitrary',
                                      'architecture': 'arm64', 'status': 'install ok installed'}}
    root, _, _, marker, _, _ = admission_fixture(tmp_path, retirements=expected)
    result = admission.invoke(root, 'retirements')
    assert result['retirements'] == expected
    assert json.loads(marker.with_suffix('.argv').read_text()) == [
        'retirements', '--directory', str(root)]
    assert admission.retirement_plan(result) == 'Remv neat-runtime:arm64 [0.6.0+develop.arbitrary]\n'


@pytest.mark.parametrize('mutation', ['status', 'scope', 'repair', 'map', 'name', 'version',
                                     'architecture', 'qualified_architecture', 'held', 'duplicate_arch'])
def test_retirement_proposal_transport_rejects_malformed_identity(mutation):
    result = {'schema_version': 1, 'status': 'PASS', 'scope': 'read-only-package-retirement-proposal',
              'repair_incomplete': True, 'incomplete_packages': [],
              'retirements': {'old-role': {'version': '0.6.0', 'architecture': 'arm64',
                                           'status': 'install ok installed'}}}
    state = result['retirements']['old-role']
    if mutation == 'status': result['status'] = 'UNKNOWN'
    elif mutation == 'scope': result['scope'] = 'other'
    elif mutation == 'repair': result['repair_incomplete'] = False
    elif mutation == 'map': result['retirements'] = []
    elif mutation == 'name': result['retirements'] = {'--allow-anything': state}
    elif mutation == 'version': state['version'] = '1]\nRemv foreign [1'
    elif mutation == 'architecture': state['architecture'] = 'arm64 bad'
    elif mutation == 'qualified_architecture': result['retirements'] = {'old-role:amd64': state}
    elif mutation == 'held': state['status'] = 'hold ok installed'
    elif mutation == 'duplicate_arch': result['retirements']['old-role:arm64'] = state
    with pytest.raises(admission.AdmissionError):
        admission.retirement_plan(result)


def test_authenticated_repair_uses_only_guarded_explicit_retirement_selectors(tmp_path):
    root, _, _, marker, _, _ = admission_fixture(tmp_path, empty_platform=True,
        retirements={'neat-internals-dev': {'version': '0.6.0+develop.arbitrary',
                                            'architecture': 'all', 'status': 'install ok installed'}})
    result = installer_shell(root, TRANSACTION_SETUP + r"""
apt_package_database_is_healthy() { grep -q APPLY commands 2>/dev/null; }
run_sudo() {
  printf '%s\n' "$*" >> commands
  if [[ " $* " == *" --simulate "* ]]; then
    if [[ " $* " == *" --reinstall "* ]]; then
      [[ " $* " != *" neat-internals-dev- "* && " $* " == *" --no-remove "* ]] || return 100
    else
      [[ " $* " == *" neat-internals-dev- "* && " $* " != *" --no-remove "* ]] || return 100
      echo 'Remv neat-internals-dev [0.6.0+develop.arbitrary]'
    fi
    echo 'Inst simaai-scheduler (1 local-deb [arm64])'
    echo 'Conf simaai-scheduler (1 local-deb [arm64])'
  elif [[ "$1 ${2:-}" == 'apt-get install' ]]; then
    echo APPLY >> commands
  fi
}
install_debs_on_board
""")
    assert result.returncode == 0, result.stdout + result.stderr
    commands = (root / 'commands').read_text()
    installs = [line for line in commands.splitlines() if line.startswith('apt-get install')]
    assert len(installs) == 4
    assert all('neat-internals-dev-' in line and '--no-remove' not in line and '--reinstall' not in line
               for line in installs[:2])
    assert all('neat-internals-dev-' not in line and '--no-remove' in line and '--reinstall' in line
               for line in installs[2:])
    assert 'APPLY' in commands and 'COMPLETE' in result.stdout
    calls = [json.loads(line) for line in marker.with_suffix('.calls').read_text().splitlines()]
    assert [call[0] for call in calls].count('transaction') == 2
    transactions = [call for call in calls if call[0] == 'transaction']
    assert '--resume-incomplete' in transactions[0]
    assert '--repair-incomplete' in transactions[1] and '--resume-incomplete' not in transactions[1]


@pytest.mark.parametrize('name', ['foreign-package', 'fixture-platform'])
def test_unapproved_retirement_proposal_refuses_before_apt_simulation(tmp_path, name):
    root, _, _, marker, _, _ = admission_fixture(tmp_path,
        retirements={name: {'version': '1', 'architecture': 'arm64', 'status': 'install ok installed'}})
    result = installer_shell(root, TRANSACTION_SETUP + r"""
apt_package_database_is_healthy() { return 1; }
install_debs_on_board
""")
    assert result.returncode != 0
    assert not (root / 'commands').exists()
    assert 'COMPLETE' not in result.stdout
    calls = [json.loads(line) for line in marker.with_suffix('.calls').read_text().splitlines()]
    assert calls[-1][0] == 'retirements'
    assert not any(call[0] == 'transaction' for call in calls)


def test_rejected_retirement_proposal_cannot_reach_simulation(tmp_path):
    root, _, _, _, _, _ = admission_fixture(tmp_path, retirement_error='unrelated pending package')
    result = installer_shell(root, TRANSACTION_SETUP +
                             'apt_package_database_is_healthy() { return 1; }; install_debs_on_board')
    assert result.returncode != 0
    assert not (root / 'commands').exists()
    assert 'unrelated pending package' in result.stderr


@pytest.mark.parametrize('failure', ['extra_removal', 'producer', 'apply'])
def test_retirement_repair_failure_preserves_both_guards_and_no_fallback(tmp_path, failure):
    root, _, _, marker, _, _ = admission_fixture(tmp_path, empty_platform=True,
        transaction_error='incomplete cohort rejected' if failure == 'producer' else None,
        retirements={'neat-internals-dev': {'version': '0.6.0', 'architecture': 'all',
                                            'status': 'install ok installed'}})
    result = installer_shell(root, TRANSACTION_SETUP + r"""
apt_package_database_is_healthy() { return 1; }
NEAT_INSTALLER_ALLOW_PACKAGE_REMOVAL=ON
NEAT_INSTALLER_ALLOW_DPKG_FALLBACK=ON
run_sudo() {
  printf '%s\n' "$*" >> commands
  if [[ " $* " == *" --simulate "* ]]; then
    echo 'Remv neat-internals-dev [0.6.0]'
    [[ "$FAILURE" != extra_removal ]] || echo 'Remv foreign-dependent [1]'
    echo 'Inst simaai-scheduler (1 local-deb [arm64])'
    echo 'Conf simaai-scheduler (1 local-deb [arm64])'
    return 0
  fi
  echo APPLY >> commands
  return 100
}
""" + f'FAILURE={failure}; install_debs_on_board\n')
    assert result.returncode != 0
    commands = (root / 'commands').read_text()
    assert commands.count('APPLY') == int(failure == 'apply')
    assert 'REMOVE' not in commands and 'dpkg -i' not in commands
    assert 'COMPLETE' not in result.stdout
    calls = [json.loads(line) for line in marker.with_suffix('.calls').read_text().splitlines()]
    assert sum(call[0] == 'transaction' for call in calls) == int(failure != 'extra_removal')


def test_legacy_distribution_cannot_propose_retirements(tmp_path):
    result = subprocess.run([sys.executable, str(ROOT / 'tools/scheduler_platform_admission.py'),
                             'retirements', '--directory', str(tmp_path)], text=True, capture_output=True)
    assert result.returncode != 0
    assert 'Missing selected dependency receipt' in result.stderr


@pytest.mark.parametrize('failure', ['health', 'dpkg', 'platform', 'simulation', 'extra_removal', 'foreign_install', 'apply'])
def test_recovery_requires_fresh_strict_reinstall_before_completion(tmp_path, failure):
    root, _, _, marker, _, _ = admission_fixture(tmp_path, empty_platform=True,
        final_transaction_error='repair would install outside incoming cohort' if failure == 'foreign_install' else None)
    result = installer_shell(root, TRANSACTION_SETUP + r"""
NEAT_INSTALLER_ALLOW_PACKAGE_REMOVAL=ON
NEAT_INSTALLER_ALLOW_DPKG_FALLBACK=ON
apt_package_database_is_healthy() {
  [[ "$FAILURE" != health ]] && grep -q APPLY commands 2>/dev/null
}
dpkg_package_database_is_configured() {
  if [[ "$FAILURE" == dpkg ]] && grep -q APPLY commands 2>/dev/null; then return 1; fi
}
# The first platform check still uses the real authenticated helper.
original_verify=$(declare -f verify_board_platform_admission)
eval "${original_verify/verify_board_platform_admission/original_platform_check}"
verify_board_platform_admission() {
  if [[ "$FAILURE" == platform ]] && grep -q APPLY commands 2>/dev/null; then return 1; fi
  original_platform_check "$@"
}
run_sudo() {
  printf '%s\n' "$*" >> commands
  if [[ " $* " == *" --simulate "* ]]; then
    if [[ " $* " == *" --reinstall "* ]]; then
      [[ "$FAILURE" != simulation ]] || return 100
      [[ "$FAILURE" != extra_removal ]] || echo 'Remv foreign-dependent [1]'
      if [[ "$FAILURE" == foreign_install ]]; then
        echo 'Inst new-prerequisite (1 repo [arm64])'
        echo 'Conf new-prerequisite (1 repo [arm64])'
      fi
    fi
    echo 'Inst simaai-scheduler (1 local-deb [arm64])'
    echo 'Conf simaai-scheduler (1 local-deb [arm64])'
    return 0
  fi
  if [[ "$1 ${2:-}" == 'apt-get install' ]]; then
    echo APPLY >> commands
    if [[ " $* " == *" --reinstall "* ]]; then return 100; fi
  fi
}
""" + f'FAILURE={failure}; install_debs_on_board\n')
    assert result.returncode != 0
    commands = (root / 'commands').read_text()
    assert commands.count('APPLY') == (2 if failure == 'apply' else 1)
    assert 'REMOVE' not in commands and 'dpkg -i' not in commands
    assert 'COMPLETE' not in result.stdout
    calls = [json.loads(line) for line in marker.with_suffix('.calls').read_text().splitlines()]
    admissions = [call for call in calls if call[0] == 'transaction']
    assert '--resume-incomplete' in admissions[0]
    assert len(admissions) == (2 if failure in ('apply', 'foreign_install') else 1)
    if failure in ('apply', 'foreign_install'):
        assert '--repair-incomplete' in admissions[1] and '--resume-incomplete' not in admissions[1]


def test_resume_transport_requires_repair_transaction(tmp_path):
    root, _, _, marker, _, _ = admission_fixture(tmp_path)
    simulation = tmp_path / 'simulation'; simulation.write_text('')
    with pytest.raises(admission.AdmissionError, match='resume requires repair'):
        admission.invoke(root, 'transaction', simulation=simulation, resume_incomplete=True)
    assert not marker.exists()


def test_installed_python_extras_include_pcie_status_test_dependencies(tmp_path):
    source = tmp_path/'producer'
    tests = source/'python/tests'
    tests.mkdir(parents=True)
    (source/'scripts').mkdir()
    shutil.copy2(ROOT/'python/tests/test_neat_pcie_status.py', tests)
    for name in ('neat', 'neat_pcie_status.py'):
        shutil.copy2(ROOT/'scripts'/name, source/'scripts'/name)
    # Execute the producer's real extras install rules without building bindings.
    rules = (ROOT/'python/CMakeLists.txt').read_text()
    install_rules = rules[rules.index('install(\n  DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/tests/'):]
    (source/'python/CMakeLists.txt').write_text(install_rules)
    (source/'CMakeLists.txt').write_text('''cmake_minimum_required(VERSION 3.16)
project(PythonExtrasDependencies NONE)
add_subdirectory(python)
''')
    env = os.environ.copy()
    for name in ('CMAKE_TOOLCHAIN_FILE', 'CMAKE_PREFIX_PATH', 'DESTDIR', 'PYTHONPATH', 'PYTHONHOME'):
        env.pop(name, None)
    env['PYTHONDONTWRITEBYTECODE'] = '1'
    build, installed = tmp_path/'build', tmp_path/'installed'
    def command(*args):
        return subprocess.check_output(list(map(str, args)), env=env, text=True,
                                       stderr=subprocess.STDOUT, cwd=tmp_path)
    command('cmake', '-S', source, '-B', build, '-DCMAKE_INSTALL_PREFIX='+str(installed))
    command('cmake', '--install', build, '--component', 'extras')
    relocated = tmp_path/'relocated'
    installed.rename(relocated)
    source.rename(tmp_path/'producer-removed')
    test_file = relocated/'share/sima-neat/python/tests/test_neat_pcie_status.py'
    # Collection reproduces the CI failure; execution also verifies that the
    # packaged CLI and helper work without the producer checkout.
    command(sys.executable, '-B', '-m', 'pytest', '-p', 'no:cacheprovider', '--collect-only', '-q', test_file)
    # Reproduce an occupied DevKit without changing its real installations.
    # These distributions live outside every nested test's tmp_path.
    sites = []
    for python, version in [('python3.11', '0.5.0'), ('python3.13', '0.6.0+ci')]:
        site = tmp_path/'ambient'/'pyneat'/'lib'/python/'site-packages'
        metadata = site/f'pyneat-{version}.dist-info'
        metadata.mkdir(parents=True)
        (metadata/'METADATA').write_text(f'Name: pyneat\nVersion: {version}\n')
        sites.append(str(site))
    (tmp_path/'ambient/pyneat/pyvenv.cfg').write_text('include-system-site-packages = false\n')
    (tmp_path/'ambient_pyneat.py').write_text(f'''import pytest
from pathlib import Path

@pytest.fixture(autouse=True)
def ambient_pyneat(monkeypatch):
    original = Path.glob
    def glob(path, pattern):
        if str(path) == '/media/nvme/pyneat' and pattern == 'lib/python*/site-packages':
            return iter(Path(site) for site in {sites!r})
        return original(path, pattern)
    monkeypatch.setattr(Path, 'glob', glob)
''')
    result = command(sys.executable, '-B', '-m', 'pytest', '-p', 'no:cacheprovider',
                     '-p', 'ambient_pyneat', '-q', test_file)
    assert re.search(r'\b[1-9][0-9]* passed', result)
    assert 'skipped' not in result


def _control_deb(folder, package, version, depends=''):
    tree = folder / f'{package}-tree'
    (tree / 'DEBIAN').mkdir(parents=True)
    fields = [f'Package: {package}', f'Version: {version}', 'Architecture: arm64',
              'Maintainer: fixture <fixture@example.com>', 'Description: fixture']
    if depends:
        fields.append(f'Depends: {depends}')
    (tree / 'DEBIAN/control').write_text('\n'.join(fields) + '\n')
    subprocess.run(['dpkg-deb', '--build', '--root-owner-group', str(tree), str(folder / f'{package}.deb')],
                   check=True, capture_output=True)
    shutil.rmtree(tree)


def test_dist_dependencies_must_be_satisfied_by_the_dist(tmp_path):
    # Run 48195481263's fleet failure, one build job earlier: a DEB of the dist pins another DEB
    # of the dist to a version the dist does not carry.
    _control_deb(tmp_path, 'simaai-runner', '0.6.2+local.7fe171bd0674')
    _control_deb(tmp_path, 'sima-lmm-core', '1.0',
                 'simaai-runner (= 0.7.0+local.dbc92212d95c), libc6 (>= 2.36) | musl')
    with pytest.raises(verifier.ContractError,
                       match=r'sima-lmm-core 1\.0: Depends: simaai-runner \(= 0\.7\.0\+local\.dbc92212d95c\), '
                             r'but the dist carries simaai-runner 0\.6\.2\+local\.7fe171bd0674'):
        verifier.verify_dist_dependencies(tmp_path)
    (tmp_path / 'simaai-runner.deb').unlink()
    _control_deb(tmp_path, 'simaai-runner', '0.7.0+local.dbc92212d95c')
    assert verifier.verify_dist_dependencies(tmp_path) == {
        'debs': 2, 'terms_checked': 1, 'terms_left_to_the_image': 1}


def test_dist_dependencies_refuse_two_debs_of_one_package(tmp_path):
    _control_deb(tmp_path, 'simaai-runner', '1')
    (tmp_path / 'simaai-runner.deb').rename(tmp_path / 'a.deb')
    _control_deb(tmp_path, 'simaai-runner', '2')
    with pytest.raises(verifier.ContractError, match='a second DEB of simaai-runner'):
        verifier.verify_dist_dependencies(tmp_path)
