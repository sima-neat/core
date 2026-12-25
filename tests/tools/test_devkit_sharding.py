"""Scheduling/coverage contracts, with real host-only CTest fixtures."""
import importlib.util
import json
import os
from pathlib import Path
import re
import subprocess
import sys

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]


def load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / f'tools/ci/{name}.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


planner = load('plan_devkit_shards')
partitioner = load('partition_devkit_e2e')


def runner(i, *, busy=False, status='online', labels=('firmware', 'regular-only', 'modalix-som-16gig')):
    return {'name': f'devkit-{i}', 'busy': busy, 'status': status,
            'labels': [{'name': x} for x in labels]}


def plan(runners=None, **kwargs):
    return planner.make_plan(runners or [runner(i) for i in range(9)], ['firmware'], 'sha', **kwargs)


@pytest.mark.parametrize('count', range(1, 10))
def test_adapts_to_capacity_and_preserves_every_lane(count):
    p = plan([runner(i) for i in range(count)])
    assert sorted(t for s in p['shards'] for t in s['tasks']) == sorted(planner.LANES)
    assert all('rtsp' not in s['labels'] for s in p['shards'])
    assert len({s['candidate'] for s in p['shards']}) == min(count, 7)
    planner.validate_plan(p)


def test_standard_lanes_and_memory_admission():
    p = plan([runner(0, labels=('firmware', 'regular-only'))] + [runner(i) for i in range(1, 8)])
    for s in p['shards']:
        if any(t.startswith('genai') for t in s['tasks']):
            assert s['pool'] == 'llm-16gb' and 'modalix-som-16gig' in s['labels']
        assert 'rtsp' not in s['labels']
    with pytest.raises(ValueError, match='llm-16gb'):
        plan([runner(0, labels=('firmware', 'regular-only'))])


@pytest.mark.parametrize('profile', ('http', 'all', 'none'))
def test_weekly_streams_use_the_default_pool_without_rtsp_runners(profile):
    p = plan(weekly=True, stream_profile=profile)
    stream = next(s for s in p['shards'] if 'streams' in s['tasks'])
    assert stream['pool'] == 'default'
    assert sum(s['pool'] == 'default' for s in p['shards']) == 6
    assert sum(s['pool'] == 'llm-16gb' for s in p['shards']) == 2
    assert len({s['candidate'] for s in p['shards']}) == 8
    assert all('rtsp' not in s['labels'] for s in p['shards'])


def test_busy_fallback_exact_firmware_and_no_online_runner():
    p = plan([runner(1, busy=True), runner(2, status='offline'),
              runner(3, labels=('wrong-firmware', 'regular-only', 'modalix-som-16gig'))])
    assert all(not s['idle_at_planning'] for s in p['shards'])
    assert {s['candidate'] for s in p['shards']} == {'devkit-1'}
    with pytest.raises(ValueError, match='No safe online'):
        plan([runner(1, status='offline')])
    with pytest.raises(ValueError, match='Base runner'):
        planner.make_plan([runner(1)], ['rtsp'], 'sha')


def test_legacy_rtsp_runner_is_eligible_without_its_label():
    legacy = runner(1, labels=('firmware', 'modalix-som-16gig', 'rtsp'))
    p = plan([legacy], weekly=True, stream_profile='all')
    assert {s['candidate'] for s in p['shards']} == {legacy['name']}
    assert all('rtsp' not in s['labels'] for s in p['shards'])


def test_unready_runner_exclusion_applies_to_full_selector():
    bad = runner('unready')
    with pytest.raises(ValueError, match='No safe online'):
        plan([runner(1), bad], excluded_names=[bad['name']])


@pytest.mark.parametrize('damage', ('missing', 'duplicate', 'wrong-pool', 'missing-memory', 'rtsp-leak'))
def test_invalid_plan_is_rejected(damage):
    p = plan()
    if damage == 'missing': p['shards'][0]['tasks'].pop()
    if damage == 'duplicate': p['shards'][0]['tasks'].append('genai')
    if damage == 'wrong-pool': p['shards'][0]['pool'] = 'default'
    if damage == 'missing-memory': p['shards'][0]['labels'].remove('modalix-som-16gig')
    if damage == 'rtsp-leak': p['shards'][0]['labels'].append('rtsp')
    with pytest.raises(ValueError): planner.validate_plan(p)


def results(tmp_path):
    p = plan()
    for s in p['shards']:
        d = tmp_path / s['id']; d.mkdir()
        (d / 'shard-receipt.json').write_text(json.dumps(
            {'id': s['id'], 'plan_id': p['plan_id'], 'sha': 'sha', 'tasks': s['tasks'], 'result': 'success'}))
    for i in range(2):
        (tmp_path / p['shards'][i]['id'] / 'e2e-partition.json').write_text(json.dumps(
            {'index': i, 'canonical': ['a', 'b'], 'selected': [['a'], ['b']][i]}))
    return p


@pytest.mark.parametrize('damage', (None, 'missing', 'failed', 'sha', 'tasks', 'overlap', 'inventory', 'generation'))
def test_aggregate_requires_exact_results_and_partition_union(tmp_path, damage):
    p = results(tmp_path)
    path = next(tmp_path.rglob('shard-receipt.json'))
    if damage == 'missing': path.unlink()
    elif damage in ('failed', 'sha', 'tasks', 'generation'):
        data = json.loads(path.read_text())
        data[{'failed': 'result', 'sha': 'sha', 'tasks': 'tasks', 'generation': 'plan_id'}[damage]] = (
            [] if damage == 'tasks' else 'bad')
        path.write_text(json.dumps(data))
    elif damage in ('overlap', 'inventory'):
        path = next(tmp_path.rglob('e2e-partition.json'))
        data = json.loads(path.read_text())
        data['selected' if damage == 'overlap' else 'canonical'] = ['a', 'b', 'extra']
        path.write_text(json.dumps(data))
    if damage:
        with pytest.raises(ValueError): planner.verify_results(p, tmp_path)
    else: planner.verify_results(p, tmp_path)


def test_weighted_partition_is_deterministic_and_complete():
    names = ['a', 'b', 'c', 'd']
    weights = {'a': 100, 'b': 90, 'c': 10, 'd': 20}
    bins = partitioner.partition([[n] for n in names], weights)
    assert bins == partitioner.partition([[n] for n in reversed(names)], weights)
    assert sorted(n for b in bins for n in b) == names
    assert set(bins[0]).isdisjoint(bins[1])
    with pytest.raises(ValueError): partitioner.partition([['a'], ['a']], {})


def test_tests_that_share_a_ctest_fixture_go_to_one_board():
    def test(name, **fixtures):
        return {'name': name, 'properties': [{'name': 'LABELS', 'value': ['e2e']}] + [
            {'name': 'FIXTURES_' + kind, 'value': values} for kind, values in fixtures.items()]}
    tests = [test('one_dataflow', REQUIRED=['one']), test('alone'), test('both', REQUIRED=['one', 'two']),
             test('two', SETUP=['two']), test('one', SETUP=['one']),
             test('pair', SETUP=['pair']), test('pair_dataflow', REQUIRED=['pair'])]
    groups = partitioner.fixture_groups(tests)
    assert sorted(groups) == [['alone'], ['both', 'one', 'one_dataflow', 'two'], ['pair', 'pair_dataflow']]
    bins = partitioner.partition(groups, {'pair': 25, 'pair_dataflow': 5})  # 40 against 30, then 10
    assert bins == [['both', 'one', 'one_dataflow', 'two'], ['alone', 'pair', 'pair_dataflow']]


def test_fixtures_are_prepared_only_for_selected_tests(monkeypatch):
    calls = []

    def fake_prepare(model_id, variant, output, components=()):
        calls.append((model_id, variant, tuple(components)))
        if components:
            return [f'/fixtures/{model_id}_{variant}_{c}_mpk.tar.gz' for c in components]
        return f'/fixtures/{model_id}_{variant}_mpk.tar.gz'

    monkeypatch.setattr(partitioner, 'prepare_fixture', fake_prepare)
    env = {}
    partitioner.prepare_selected_fixtures(['detr_resnet50_multi_output_test', 'other_test'], env,
                                          '/tmp')
    assert calls == [('detr_resnet_50', 'w8a8_mixed', ())]
    assert env == {'SIMA_DETR_RESNET50_TAR': '/fixtures/detr_resnet_50_w8a8_mixed_mpk.tar.gz'}
    calls.clear()
    preset = {'SIMA_DETR_RESNET50_TAR': '/preset.tar.gz'}
    partitioner.prepare_selected_fixtures(['detr_resnet50_multi_output_test', 'sync_yolov8_test'],
                                          preset, '/tmp')
    assert calls == [('yolov8s', 'w8a8', ())]
    assert preset['SIMA_DETR_RESNET50_TAR'] == '/preset.tar.gz'
    calls.clear()
    env = {}
    partitioner.prepare_selected_fixtures(['rf_detr_small_pipeline_test', 'other_test'], env,
                                          '/tmp')
    assert calls == [('rf_detr_small', 'w8a16_w16a16', ('backbone', 'decoder'))]
    assert env == {
        'SIMA_RF_DETR_BACKBONE_TAR': '/fixtures/rf_detr_small_w8a16_w16a16_backbone_mpk.tar.gz',
        'SIMA_RF_DETR_DECODER_TAR': '/fixtures/rf_detr_small_w8a16_w16a16_decoder_mpk.tar.gz',
    }
    for name in ('model_inputs_stamp_test', 'model_inputs_stamp_test_dataflow',
                 'model_inputs_stamp_test_gstreamer'):
        calls.clear()
        env = {}
        partitioner.prepare_selected_fixtures([name], env, '/tmp')
        assert calls == [('rf_detr_small', 'w8a16_w16a16', ('backbone', 'decoder'))]
        assert env['SIMA_RF_DETR_DECODER_TAR'].endswith('_decoder_mpk.tar.gz')
    calls.clear()
    preset = {'SIMA_RF_DETR_BACKBONE_TAR': '/b.tar.gz', 'SIMA_RF_DETR_DECODER_TAR': '/d.tar.gz'}
    partitioner.prepare_selected_fixtures(['rf_detr_small_pipeline_test', 'sync_yolov8_test'],
                                          preset, '/tmp')
    assert calls == [('yolov8s', 'w8a8', ())]
    assert preset['SIMA_RF_DETR_BACKBONE_TAR'] == '/b.tar.gz'
    assert preset['SIMA_RF_DETR_DECODER_TAR'] == '/d.tar.gz'


def test_supertonic_fixture_prepares_both_components(monkeypatch):
    calls = []

    def fake_prepare(model_id, variant, output, components=()):
        calls.append((model_id, variant, tuple(components)))
        return [f'/fixtures/{c}_mpk.tar.gz' for c in components]

    monkeypatch.setattr(partitioner, 'prepare_fixture', fake_prepare)
    env = {}
    partitioner.prepare_selected_fixtures(['supertonic3_batch2_test'], env, '/tmp')
    assert calls == [('supertonic_3', 'w8a16_w16a16', ('vector_estimator', 'vocoder'))]
    assert env == {
        'SIMA_SUPERTONIC_VECTOR_TAR': '/fixtures/vector_estimator_mpk.tar.gz',
        'SIMA_SUPERTONIC_VOCODER_TAR': '/fixtures/vocoder_mpk.tar.gz',
    }


def test_clip_fixture_prepares_both_encoders_and_the_token_table(monkeypatch):
    calls = []

    def fake_prepare(model_id, variant, output, components=()):
        calls.append((model_id, variant, tuple(components)))
        return [f'/fixtures/{c}' for c in components]

    monkeypatch.setattr(partitioner, 'prepare_fixture', fake_prepare)
    env = {}
    partitioner.prepare_selected_fixtures(['clip_zero_shot_test'], env, '/tmp')
    assert calls == [('clip_vit_b_16', 'w16a16',
                      ('image_encoder', 'text_encoder', 'text_encoder/token_embeddings.npy'))]
    assert env == {
        'SIMA_CLIP_IMAGE_ENCODER_TAR': '/fixtures/image_encoder',
        'SIMA_CLIP_TEXT_ENCODER_TAR': '/fixtures/text_encoder',
        'SIMA_CLIP_TOKEN_EMBEDDINGS': '/fixtures/text_encoder/token_embeddings.npy',
    }


def test_model_browser_suite_prepares_only_selected_packages(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(partitioner, 'prepare_fixture',
                        lambda model_id, variant, output: calls.append((model_id, variant, output)))
    env = {}
    partitioner.prepare_model_browser_suite({'model_browser_contract_yolox_s', 'other'}, env, tmp_path)
    assert calls == [('yolox_s', 'w8a8', tmp_path / 'model-browser-suite')]
    assert env['SIMA_MODEL_BROWSER_DIR'] == str(tmp_path / 'model-browser-suite')

    calls.clear()
    preset = {'SIMA_MODEL_BROWSER_DIR': '/preset'}
    partitioner.prepare_model_browser_suite(set(partitioner.MODEL_BROWSER_SUITE), preset, tmp_path)
    assert calls == [] and preset == {'SIMA_MODEL_BROWSER_DIR': '/preset'}

    empty = {}
    partitioner.prepare_model_browser_suite({'other'}, empty, tmp_path)
    assert calls == [] and empty == {}


def test_real_ctest_partition_executes_all_selected_tests(tmp_path):
    # Uses harmless host Python registrations; no aarch64 binary is executed.
    marker = tmp_path / 'executed'
    helper = tmp_path / 'fixture.py'
    helper.write_text('from pathlib import Path\nimport sys\n'
                      f'with Path({str(marker)!r}).open("a") as f: f.write(sys.argv[1]+"\\n")\n')
    (tmp_path / 'CTestTestfile.cmake').write_text(''.join(
        f'add_test(case_{i} "{sys.executable}" "{helper}" "{i}")\n'
        f'set_tests_properties(case_{i} PROPERTIES LABELS "e2e")\n' for i in range(6)))
    for i in range(2):
        env = dict(os.environ, COVERAGE_DIR=str(tmp_path / f'results-{i}'), COVERAGE_PROFILE='required')
        subprocess.run([sys.executable, str(ROOT / 'tools/ci/partition_devkit_e2e.py'),
                        '--index', str(i), '--', 'ctest', '--test-dir', str(tmp_path),
                        '-L', 'e2e', '--no-tests=error', '--output-on-failure'], env=env, check=True)
    assert sorted(marker.read_text().splitlines()) == list('012345')


def test_workflow_guards_and_reruns():
    jobs = yaml.safe_load((ROOT / '.github/workflows/vulcan-ci.yml').read_text())['jobs']
    shard = jobs['test-devkit-shard']
    assert shard['strategy']['fail-fast'] is False
    assert 'rtsp' not in json.loads(jobs['resolve-test-runner']['with']['runner-labels'])
    assert jobs['test-devkit']['name'] == 'Test Core on DevKit'
    assert '!inputs.offline_source_run_id' in jobs['test-devkit']['if']
    for gate in ('publish-offline-develop', 'validation-complete'):
        assert {'plan-devkit-tests', 'test-devkit-shard', 'test-devkit'} <= set(jobs[gate]['needs'])
    assert 'test-devkit' in jobs['promote-latest-tag']['needs']
    steps = {s.get('name'): s for s in shard['steps']}
    stream_test = steps['Run declared weekly stream capability profile']
    media_setup = steps['Set up Colo media fixtures']
    assert "'streams'" in stream_test['if']
    assert media_setup['if'] == stream_test['if']
    assert shard['steps'].index(media_setup) < shard['steps'].index(stream_test)
    assert 'vars.SIMANEAT_TEST_' not in (ROOT / '.github/workflows/vulcan-ci.yml').read_text()
    assert "'genai-python'" in steps['Run Python GenAI E2E tests from installed extras']['if']
    assert "'genai-python'" in steps['Prepare GenAI models']['if']
    assert "'python-tutorials'" not in steps['Prepare GenAI models']['if']
    # Every E2E worker must discover the same canonical selection.
    e2e = steps['Run E2E Tests'], steps['Run E2E Tests (partition 2)']
    assert e2e[0]['env'] == e2e[1]['env']
    shard_0 = e2e[0]['run'].replace('--index 0', '--index 1')
    assert shard_0.replace('e2e-0', 'e2e-1').replace('e2e-tail-0', 'e2e-tail-1') == e2e[1]['run']
    upload = steps['Upload selected coverage and outcomes']['with']
    assert upload['overwrite'] is True and 'github.run_attempt' not in upload['name']
    assert '${{ matrix.plan_id }}' in upload['name']
    # A failed-job re-run keeps plan_id, so only run_attempt keeps both perf uploads.
    perf = steps['Upload Modalix Performance Results']['with']
    assert '${{ github.run_attempt }}' in perf['name'] and 'overwrite' not in perf
    download = next(s for s in jobs['test-devkit']['steps'] if 'pattern' in s.get('with', {}))['with']
    assert download['pattern'] == 'core-selected-coverage-${{ needs.plan-devkit-tests.outputs.plan_id }}-*'


def test_group_visibility_and_pagination():
    def get(path):
        if '/repositories?' in path: return {'repositories': [{'full_name': 'sima-neat/core'}]}
        if '/runners?' in path: return {'runners': [runner(1)]}
        return {'runner_groups': [{'name': 'devkits', 'id': 7, 'visibility': 'selected'}]}
    assert planner.discover_runners(get, 'sima-neat/core', 'devkits', True)[0]['name'] == 'devkit-1'
    with pytest.raises(ValueError, match='no access'):
        planner.discover_runners(get, 'sima-neat/other', 'devkits', True)
    with pytest.raises(ValueError, match='public'):
        planner.discover_runners(get, 'sima-neat/core', 'devkits', False)
    def pages(path):
        return {'runners': [runner(i) for i in range(100)] if path.endswith('&page=1') else [runner(100)]}
    assert len(planner.collect(pages, '/runners', 'runners')) == 101


def test_planner_exports_generation_and_capabilities(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, 'argv', ['planner', '--group', 'devkits', '--labels', '["firmware"]'])
    for key, value in {'RUNNER_DISCOVERY_TOKEN': 'fixture', 'GITHUB_REPOSITORY': 'sima-neat/core',
                       'GITHUB_SHA': 'sha', 'GITHUB_RUN_ID': '123', 'GITHUB_RUN_ATTEMPT': '2',
                       'RUN_LONG_TESTS': 'false', 'GITHUB_OUTPUT': str(tmp_path / 'outputs'),
                       'GITHUB_STEP_SUMMARY': str(tmp_path / 'summary')}.items():
        monkeypatch.setenv(key, value)
    monkeypatch.setattr(planner, 'discover_runners', lambda *a: [runner(i) for i in range(9)])
    planner.main()
    p = json.loads((tmp_path / 'devkit-shard-plan.json').read_text())
    output = dict(line.split('=', 1) for line in (tmp_path / 'outputs').read_text().splitlines())
    matrix = json.loads(output['matrix'])
    assert output['plan_id'] == p['plan_id'] == matrix['include'][0]['plan_id'] == '123-2'
    assert json.loads(matrix['include'][0]['tasks']) == p['shards'][0]['tasks']
    old = plan(plan_id='123-1')
    new = plan([runner(0)], plan_id='123-2')
    assert len(old['shards']) > len(new['shards']) and old['plan_id'] != new['plan_id']


def test_fresh_genai_worker_creates_model_root_before_lock(tmp_path):
    jobs = yaml.safe_load((ROOT / '.github/workflows/vulcan-ci.yml').read_text())['jobs']
    body = next(s['run'] for s in jobs['test-devkit-shard']['steps'] if s.get('name') == 'Prepare GenAI models')
    prefix = body[:body.index('flock ')]
    work = tmp_path / '_work'; work.mkdir()
    extras = tmp_path / 'extras'; helper = extras / 'share/sima-neat/tests/tools/prepare_genai_models.sh'
    helper.parent.mkdir(parents=True); helper.write_text('#!/bin/sh\nexit 0\n'); helper.chmod(0o755)
    (work / 'extras_prefix.txt').write_text(str(extras))
    binary = tmp_path / 'bin'; binary.mkdir()
    (binary / 'mountpoint').write_text('#!/bin/sh\nexit 0\n'); (binary / 'mountpoint').chmod(0o755)
    model_root = tmp_path / 'fresh/models'
    env = dict(os.environ, PATH=str(binary) + os.pathsep + os.environ['PATH'], LLIMA_MODELS_PATH=str(model_root))
    subprocess.run(['bash', '-c', prefix + '\ntouch "$prepare_models_lock"\n'], env=env, cwd=tmp_path, check=True)
    assert (model_root / '.prepare-models.lock').is_file()


def test_default_selectors_do_not_inherit_memory_or_appliance_labels():
    runners = [runner(i, labels=('firmware', 'model-registry', 'modalix-som-16gig', 'appliance-specific'))
               for i in range(9)]
    runners.append(runner('rtsp', labels=('firmware', 'rtsp', 'modalix-som-16gig')))
    p = plan(runners)
    for shard in p['shards']:
        assert 'appliance-specific' not in shard['labels']
        assert 'rtsp' not in shard['labels']
        assert ('modalix-som-16gig' in shard['labels']) == (shard['pool'] == 'llm-16gb')


def test_every_dataflow_registration_is_in_a_ci_lane():
    """The lanes select by label: a test without `strict` is built and never run."""
    cmake = (ROOT / 'tests/CMakeLists.txt').read_text()
    names = re.findall(r'simaneat_add_test\(NAME (\S*dataflow\S*)', cmake)
    assert 'dataflow_camera_model_match_test' in names
    assert 'dataflow_video_file_model_test' in names
    for name in names:
        if f'set_property(TEST {name} PROPERTY ${{' in cmake:
            continue  # a pair's second half: every property is copied from the first
        labels = re.findall(
            r'set_property\(TEST ' + re.escape(name) + r' APPEND PROPERTY LABELS\s+"([^"]*)"', cmake)
        assert any('strict' in value.split(';') for value in labels), name
    # set_tests_properties replaces the labels that add_pipeline_test gave.
    assert not re.findall(r'set_tests_properties\(unit_dataflow\w* PROPERTIES[^)]*LABELS', cmake)
    assert not re.findall(r'add_pipeline_test_long\(unit_dataflow\w*', cmake)  # a long test may skip


def test_a_registration_that_can_skip_says_so_or_is_given_its_package():
    """ctest takes a skip (exit code 77) for a failure unless it is told; e2e tests must not skip."""
    cmake = (ROOT / 'tests/CMakeLists.txt').read_text()
    sources = {p.stem: p.read_text() for p in (ROOT / 'tests').rglob('*.cpp')}
    can_skip = {n for n, text in sources.items() if re.search(r'\bskip_test\(|\breturn 77;', text)}
    registered = [(n, n) for n in re.findall(r'add_pipeline_test(?:_strict)?\((\w+)', cmake)]
    registered += re.findall(r'simaneat_add_test\(\s*NAME\s+(\S+)\s+COMMAND\s+([^\s)]+)', cmake)
    packaged = set().union(*(consumers for *_, consumers in partitioner.FIXTURES))
    checked = set()
    for name, program in registered:
        if program not in can_skip:
            continue
        checked.add(name)
        properties = ' '.join(re.findall(
            r'set(?:_tests_properties|_property)\((?:TEST )?' + re.escape(name) + r'\s([^)]*)\)', cmake))
        labels = set(re.split(r'[\s";]+', properties))
        if 'e2e' in labels and re.search(r'_MODEL_PACKAGE|SIMA_YOLO_TAR', sources[program]):
            assert name.removesuffix('_dataflow') in packaged and 'long' not in labels, name
        elif not name.startswith('unit_run_statistics_test'):  # it skips with --model-rows alone
            assert 'e2e' in labels or 'SKIP_RETURN_CODE' in properties, name
    assert {'unit_run_held_outputs_test_dataflow', 'unit_dataflow_packed_route_test'} <= checked
