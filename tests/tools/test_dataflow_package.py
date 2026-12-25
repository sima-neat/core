"""The Neat Dataflow runtime package as Core selects it (CONTRACT.md sections 3-5)."""
import json
from pathlib import Path
import subprocess
import sys
from unittest import mock

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'tools/ci'))
import acquire_dataflow as dataflow  # noqa: E402

VERSION = '0.1.0+git.' + 'a' * 12


def buildinfo(**overrides):
    info = {'schema_version': 1, 'component': 'dataflow', 'repository': 'sima-neat/scheduler',
            'commit': 'a' * 40, 'dirty': False, 'version': '0.1.0', 'debian_version': VERSION,
            'components': {name: True for name in ('media', 'runner_memory', 'soc', 'kernel_op', 'decode_op')}}
    info.update(overrides)
    return info


def make_deb(folder, package, version, files):
    tree = folder / ('tree-' + package)
    (tree / 'DEBIAN').mkdir(parents=True)
    (tree / 'DEBIAN/control').write_text(
        f'Package: {package}\nVersion: {version}\nArchitecture: arm64\nMaintainer: fixture\nDescription: fixture\n')
    for name, data in files.items():
        path = tree / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    deb = folder / f'{package}_{version}_arm64.deb'
    subprocess.run(['dpkg-deb', '--root-owner-group', '-Zgzip', '--build', str(tree), str(deb)],
                   check=True, capture_output=True)
    return deb


def make_pair(folder, *, info=None, dev_version=VERSION, runtime=True, dev=True, test=False):
    folder.mkdir(parents=True, exist_ok=True)
    info = buildinfo() if info is None else info
    data = json.dumps(info).encode()
    debs = []
    if runtime:
        debs.append(make_deb(folder, 'neat-dataflow', VERSION, {
            'usr/lib/aarch64-linux-gnu/neat/runtime/libsimaai_dataflow.so.0.1.0': b'elf',
            'usr/share/NeatDataflow/buildinfo.json': data}))
    if dev:
        debs.append(make_deb(folder, 'neat-dataflow-dev', dev_version, {
            'usr/include/dataflow/dataflow.h': b'#pragma once\n',
            'usr/lib/aarch64-linux-gnu/cmake/NeatDataflow/NeatDataflowConfig.cmake': b'# fixture\n'}))
    if test:
        debs.append(make_deb(folder, 'neat-dataflow-test-dev', dev_version, {
            'usr/include/dataflow_test/support/rtsp_script_server.h': b'#pragma once\n'}))
    for path in folder.iterdir():
        if path.is_dir():
            subprocess.run(['rm', '-rf', str(path)], check=True)
    (folder / 'buildinfo.json').write_bytes(data)
    return debs


def run(args, env=None):
    return subprocess.run([sys.executable, str(ROOT / 'tools/ci/acquire_dataflow.py'), *args],
                          text=True, capture_output=True, env=env, cwd=ROOT)


def clean_env():
    import os
    return {key: value for key, value in os.environ.items() if not key.startswith('NEAT_DATAFLOW_')}


@pytest.mark.parametrize('entry,branch,expected', [
    ({'repository': 'sima-neat/scheduler', 'branch': 'feature/neat-dataflow', 'spec': 'b' * 12}, '',
     ('sima-neat/scheduler', 'feature/neat-dataflow', 'b' * 12)),
    ({'repository': 'sima-neat/dataflow', 'policy': 'snap'}, 'feature/x', ('sima-neat/dataflow', 'feature/x', 'latest')),
])
def test_manifest_entry_forms(tmp_path, entry, branch, expected):
    (tmp_path / 'deps').mkdir()
    (tmp_path / 'deps/manifest.json').write_text(json.dumps({'dataflow': entry}))
    assert dataflow.selection(tmp_path, branch) == expected


@pytest.mark.parametrize('entry', [
    None, {'branch': 'x', 'spec': 'b' * 12}, {'repository': 'other/x', 'branch': 'x', 'spec': 'b' * 12},
    {'repository': 'sima-neat/scheduler', 'branch': 'x', 'spec': 'latest'},
    {'repository': 'sima-neat/scheduler', 'branch': 'x', 'spec': 'b' * 12, 'extra': 1},
    {'repository': 'sima-neat/dataflow', 'policy': 'snap', 'branch': 'x'},
])
def test_manifest_entry_rejects_other_forms(tmp_path, entry):
    (tmp_path / 'deps').mkdir()
    (tmp_path / 'deps/manifest.json').write_text(json.dumps({} if entry is None else {'dataflow': entry}))
    with pytest.raises(ValueError):
        dataflow.selection(tmp_path, 'feature/x')


def test_snap_needs_a_branch(tmp_path):
    (tmp_path / 'deps').mkdir()
    (tmp_path / 'deps/manifest.json').write_text(json.dumps({'dataflow': {'repository': 'sima-neat/dataflow',
                                                                          'policy': 'snap'}}))
    with pytest.raises(ValueError, match='branch'):
        dataflow.selection(tmp_path, 'HEAD')


def test_local_pair_extracts_and_exports(tmp_path):
    runtime, _ = make_pair(tmp_path / 'debs')
    result = run(['--local', str(tmp_path / 'debs'), '--output', str(tmp_path / 'out')], env=clean_env())
    assert result.returncode == 0, result.stderr
    exports = dict(line.removeprefix('export ').split('=', 1) for line in result.stdout.splitlines())
    assert exports['NEAT_DATAFLOW_PACKAGE_DIR'] == str(tmp_path / 'out/prefix')
    assert exports['NEAT_DATAFLOW_DEB'] == str(runtime)
    prefix = tmp_path / 'out/prefix'
    assert (prefix / 'usr/lib/aarch64-linux-gnu/cmake/NeatDataflow/NeatDataflowConfig.cmake').is_file()
    receipt = json.loads((tmp_path / 'out/receipt.json').read_text())
    assert receipt['debian_version'] == VERSION and receipt['commit'] == 'a' * 40 and receipt['dirty'] is False
    assert receipt['deb'] == runtime.name and receipt['selector'].startswith('local:')


def test_local_dirty_tree_warns(tmp_path):
    make_pair(tmp_path / 'debs', info=buildinfo(dirty=True))
    result = run(['--local', str(tmp_path / 'debs'), '--output', str(tmp_path / 'out')], env=clean_env())
    assert result.returncode == 0 and 'uncommitted tree' in result.stderr


@pytest.mark.parametrize('kwargs,message', [
    ({'dev': False}, 'must hold one'),
    ({'test': True, 'dev_version': '0.1.0+git.' + 'c' * 12}, 'versions differ'),
    ({'dev_version': '0.1.0+git.' + 'c' * 12}, 'versions differ'),
    ({'info': buildinfo(debian_version='9')}, 'build receipt names'),
    ({'info': buildinfo(component='scheduler')}, 'Not a Dataflow'),
])
def test_local_pair_refusals(tmp_path, kwargs, message):
    make_pair(tmp_path / 'debs', **kwargs)
    result = run(['--local', str(tmp_path / 'debs'), '--output', str(tmp_path / 'out')], env=clean_env())
    assert result.returncode == 1 and message in result.stderr


def test_explicit_environment_is_refused(tmp_path):
    make_pair(tmp_path / 'debs')
    result = run(['--local', str(tmp_path / 'debs'), '--output', str(tmp_path / 'out')],
                 env={**clean_env(), 'NEAT_DATAFLOW_PACKAGE_DIR': '/x'})
    assert result.returncode == 1 and 'NEAT_DATAFLOW_' in result.stderr


def published(tmp_path, info, commit='a' * 40):
    (tmp_path / 'deps').mkdir()
    (tmp_path / 'deps/manifest.json').write_text(json.dumps({'dataflow': {
        'repository': 'sima-neat/scheduler', 'branch': 'feature/neat-dataflow', 'spec': 'a' * 12}}))
    calls = []

    def fake_acquire(cli, component, branch, spec, environment, output, **kwargs):
        calls.append((component, branch, spec, environment, kwargs))
        make_pair(Path(output), info=info)
        return {'commit': commit, 'selector': f'dataflow@{branch}:{spec}'}
    argv = ['acquire_dataflow.py', '--core', str(tmp_path), '--output', str(tmp_path / 'out'),
            '--environment', 'production']
    return calls, fake_acquire, argv


def test_published_package_names_its_publisher(tmp_path, capsys):
    calls, fake, argv = published(tmp_path, buildinfo())
    with mock.patch.object(dataflow, 'acquire', side_effect=fake), mock.patch.object(sys, 'argv', argv), \
            mock.patch.dict('os.environ', clean_env(), clear=True):
        dataflow.main()
    assert calls == [('dataflow', 'feature/neat-dataflow', 'a' * 12, 'production',
                      {'publisher': 'sima-neat/scheduler'})]
    assert 'NEAT_DATAFLOW_RECEIPT' in capsys.readouterr().out


@pytest.mark.parametrize('info,commit', [
    (buildinfo(dirty=True), 'a' * 40),
    (buildinfo(repository='sima-neat/other'), 'a' * 40),
    (buildinfo(), 'b' * 40),
])
def test_published_package_must_match_its_publication(tmp_path, info, commit):
    _, fake, argv = published(tmp_path, info, commit)
    with mock.patch.object(dataflow, 'acquire', side_effect=fake), mock.patch.object(sys, 'argv', argv), \
            mock.patch.dict('os.environ', clean_env(), clear=True), \
            pytest.raises(ValueError, match='differs from its publication'):
        dataflow.main()


def test_build_uses_the_selected_package_only():
    build = (ROOT / 'build.sh').read_text()
    assert 'select_dataflow_package\n' in build
    assert '--dataflow)' in build and 'args+=(--local "${NEAT_DATAFLOW_ARTIFACT_DIR}")' in build
    assert ('"-DNeatDataflow_DIR=${NEAT_DATAFLOW_PACKAGE_DIR}/usr/lib/aarch64-linux-gnu/cmake/NeatDataflow"'
            in build)
    assert 'cp -f "${NEAT_DATAFLOW_DEB}" "dist/$(basename "${NEAT_DATAFLOW_DEB}")"' in build
    cmake = (ROOT / 'CMakeLists.txt').read_text()
    assert 'SIMANEAT_DATAFLOW_SOURCE_DIR' not in cmake and 'add_subdirectory("${source_dir}"' not in cmake
    assert ('find_package(NeatDataflow 0.1 CONFIG REQUIRED\n'
            '    COMPONENTS media runner_memory soc kernel_op decode_op\n'
            '    OPTIONAL_COMPONENTS test_support)') in cmake
    assert 'neat_dataflow_check_cohort("${SimaScheduler_BUILD_RECEIPT}")' in cmake
    # Headers without the library only for analysis (tidy, docs); the package's own definitions are taken.
    assert 'if (SIMANEAT_CPP_TIDY OR SIMANEAT_DOCS_ONLY_CONFIGURE)' in cmake
    assert '$<TARGET_PROPERTY:NeatDataflow::dataflow,INTERFACE_COMPILE_DEFINITIONS>' in cmake
    tests = (ROOT / 'tests/CMakeLists.txt').read_text()
    # Every test compiled against the runtime's headers takes the package's own definitions with them
    # (unit_dataflow_camera_open_test, unit_tensor_metadata_test's Dataflow row,
    # unit_dataflow_error_map_test, unit_dataflow_route_plan_test, unit_dataflow_match_plan_test,
    # unit_dataflow_combine_frames_test, unit_dataflow_node_plan_test, unit_dataflow_nodes_test,
    # unit_dataflow_image_nodes_test, unit_dataflow_media_reader_test): none sets them by hand.
    defs = tests.count('$<TARGET_PROPERTY:NeatDataflow::dataflow,INTERFACE_COMPILE_DEFINITIONS>')
    assert defs == 10
    assert tests.count('$<TARGET_PROPERTY:NeatDataflow::dataflow,INTERFACE_INCLUDE_DIRECTORIES>') == defs
    assert '"neat-dataflow (= ${NeatDataflow_DEBIAN_VERSION})"' in cmake
    for tree in ('tests/CMakeLists.txt', 'tests/qualification/CMakeLists.txt'):
        assert 'SIMANEAT_DATAFLOW_SOURCE_DIR' not in (ROOT / tree).read_text()


def test_analysis_reads_the_package_headers():
    assert '"${NEAT_DATAFLOW_PACKAGE_DIR:-}"; do' in (ROOT / 'scripts/run_cpp_tidy.sh').read_text()
    workflow = (ROOT / '.github/workflows/vulcan-ci.yml').read_text()
    assert 'python3 tools/ci/acquire_dataflow.py' in workflow and "'NEAT_DATAFLOW_PACKAGE_DIR'):" in workflow


def test_test_support_package_goes_with_the_dev_package(tmp_path):
    make_pair(tmp_path / 'debs', test=True)
    result = run(['--local', str(tmp_path / 'debs'), '--output', str(tmp_path / 'out')], env=clean_env())
    assert result.returncode == 0, result.stderr
    assert (tmp_path / 'out/prefix/usr/include/dataflow_test/support/rtsp_script_server.h').is_file()


def test_core_pins_a_published_runtime_package():
    # The branch's runtime: an explicit publication of the runtime repository (CONTRACT.md section 4).
    entry = json.loads((ROOT / 'deps/manifest.json').read_text())['dataflow']
    assert dataflow.selection(ROOT, '') == (entry['repository'], entry['branch'], entry['spec'])
    assert entry['repository'] == 'sima-neat/scheduler' and len(entry['spec']) == 12


def record_receipt(tmp_path, built_runner, selected_runner):
    import re
    body = re.search(r'^record_dataflow_receipt\(\) \{\n.*?^\}\n', (ROOT / 'build.sh').read_text(), re.M | re.S).group(0)
    backend = tmp_path / 'resolved_manifest.json'
    backend.write_text(json.dumps({'runner': {'debian_version': selected_runner}}))
    receipt = tmp_path / 'receipt.json'
    receipt.write_text(json.dumps({'debian_version': VERSION,
                                   'buildinfo': {'cohort': {'runner': {'debian_version': built_runner}}}}))
    script = body + f'NEAT_BACKEND_DIR={tmp_path} NEAT_DATAFLOW_RECEIPT={receipt} record_dataflow_receipt\n'
    return subprocess.run(['bash', '-c', script], text=True, capture_output=True), backend


def test_receipt_joins_the_backend_receipt_when_the_runner_is_the_one_the_package_names(tmp_path):
    result, backend = record_receipt(tmp_path, '0.6.2+local.a', '0.6.2+local.a')
    assert result.returncode == 0, result.stderr
    assert json.loads(backend.read_text())['dataflow']['debian_version'] == VERSION


def test_receipt_refuses_another_runner_than_the_package_names(tmp_path):
    # neat-dataflow Depends: simaai-runner (= its build's); another Runner in the set fails in APT on the board.
    result, backend = record_receipt(tmp_path, '0.6.2+local.a', '0.6.2+local.b')
    assert result.returncode != 0
    assert 'built against simaai-runner 0.6.2+local.a' in result.stderr and 'carries simaai-runner 0.6.2+local.b' in result.stderr
    assert 'dataflow' not in json.loads(backend.read_text())
