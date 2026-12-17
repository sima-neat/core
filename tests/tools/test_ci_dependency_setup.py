"""Check the workflow's SDK build setup and the Scheduler SDK preparation shell."""
from pathlib import Path
import subprocess

import pytest

ROOT = Path(__file__).resolve().parents[2]
WORKFLOW = (ROOT / '.github/workflows/vulcan-ci.yml').read_text()


def test_no_absent_manifest_or_fake_sysroot_control():
    assert 'ci/dependencies.json' not in WORKFLOW
    assert 'NEAT_SYNC_SYSROOT' not in WORKFLOW
    assert 'source /opt/bin/simaai-init-build-env modalix' in WORKFLOW
    assert 'Expected exactly one running SDK container' in WORKFLOW
    assert 'docker image inspect' in WORKFLOW


def test_native_tooling_prerequisites_precede_compilation():
    assert WORKFLOW.index('Install native build-tooling prerequisites') < WORKFLOW.index('Run build-tooling tests')
    assert 'build-essential file nlohmann-json3-dev python3-venv' in WORKFLOW


@pytest.mark.parametrize('mode', ['standard', 'asan-ubsan', 'tsan', 'fuzz'])
@pytest.mark.parametrize(('image_matches', 'configure_status', 'build_status'), [
    (True, 0, 0), (True, 23, 0), (True, 0, 37), (False, 0, 0),
])
def test_sdk_configuration_precedes_build_and_preserves_failures(
        tmp_path, mode, image_matches, configure_status, build_status):
    """Execute the workflow shell with Docker mocked; never run dpkg or APT."""
    import json
    import re
    import sys
    import textwrap

    script = textwrap.dedent(WORKFLOW.split('      build_command: |\n', 1)[1]
                            .split('\n      post_build_command:', 1)[0])
    values = {"inputs.build_mode || 'standard'": mode,
              'needs.resolve-vulcan-config.outputs.vulcan_env': 'production',
              'github.head_ref': 'feature/sdk', 'github.ref_name': 'feature/sdk',
              'github.ref_type': 'branch', 'github.sha': 'a' * 40}
    script = re.sub(r'\$\{\{\s*(.*?)\s*\}\}', lambda m: values[m[1]], script)
    commands = tmp_path / 'commands.jsonl'
    docker = tmp_path / 'docker'
    docker.write_text(f'#!{sys.executable}\n' + '''import json, os, sys
from pathlib import Path
args = sys.argv[1:]
log = Path(os.environ['COMMANDS'])
with log.open('a') as output:
    output.write(json.dumps(args) + '\\n')
if args == ['ps', '--format', '{{.ID}}']:
    print('selected-sdk')
elif args == ['exec', 'selected-sdk', 'test', '-f', '/etc/sdk-release']:
    pass
elif args == ['images', '--format', '{{.Repository}}:{{.Tag}}']:
    print('ghcr.io/sima-neat/sdk-develop:latest')
elif args[:2] == ['image', 'inspect']:
    print('sha256:' + 'a' * 64)
elif args[0] == 'inspect':
    print('sha256:' + ('a' if os.environ['IMAGE_MATCHES'] == '1' else 'b') * 64)
elif args == ['shared-helper', 'selected-sdk', 'configure']:
    if int(os.environ['CONFIGURE_STATUS']):
        print('fixture package configuration failed', file=sys.stderr)
    sys.exit(int(os.environ['CONFIGURE_STATUS']))
elif args[0] == 'exec' and args[-3:-1] == ['bash', '-lc']:
    assert args[-4] == 'selected-sdk'
    assert './build.sh ${CORE_BUILD_ARGS}' in args[-1]
    sys.exit(int(os.environ['BUILD_STATUS']))
else:
    raise AssertionError(args)
''')
    docker.chmod(0o755)
    helper = tmp_path / 'sdk-package'
    helper.write_text('#!/bin/sh\nexec docker shared-helper "$@"\n')
    helper.chmod(0o755)
    result = subprocess.run(['/bin/bash', '-c', script], cwd=tmp_path,
                            text=True, capture_output=True,
                            env={'PATH': f'{tmp_path}:/usr/bin:/bin', 'HOME': str(tmp_path),
                                 'COMMANDS': str(commands), 'IMAGE_MATCHES': str(int(image_matches)),
                                 'CONFIGURE_STATUS': str(configure_status),
                                 'SDK_PACKAGE_HELPER': str(helper), 'BUILD_STATUS': str(build_status),
                                 'SCCACHE_IDLE_TIMEOUT': '120'})
    if mode == 'fuzz':
        assert result.returncode == 1
        assert "build_mode: unknown mode 'fuzz'; use standard, asan-ubsan or tsan." in result.stderr
        assert not commands.exists()
        return
    calls = [json.loads(line) for line in commands.read_text().splitlines()]
    configuration = [i for i, args in enumerate(calls) if args == ['shared-helper', 'selected-sdk', 'configure']]
    build = [i for i, args in enumerate(calls) if args[-3:-1] == ['bash', '-lc']]
    expected_status = (configure_status or build_status) if image_matches else 1
    assert result.returncode == expected_status, result.stderr
    assert len(configuration) == int(image_matches)
    if not image_matches or configure_status:
        assert not build
    else:
        assert len(build) == 1 and configuration[0] < build[0]
        sanitizer = '' if mode == 'standard' else f' --{mode}'
        assert f'CORE_BUILD_ARGS=--all --clean --no-doc --update-sysroot{sanitizer}' in calls[build[0]]
        assert f'CORE_BUILD_MODE={mode}' in calls[build[0]]
        # Only sanitizer builds keep the compiler cache server through one very long compilation;
        # a value already set on the runner must not reach a standard build.
        idle = [arg for arg in calls[build[0]] if arg.startswith('SCCACHE_IDLE_TIMEOUT')]
        assert idle == ([] if mode == 'standard' else ['SCCACHE_IDLE_TIMEOUT=0'])
    if configure_status and image_matches:
        assert 'fixture package configuration failed' in result.stderr


# overlay None is a fresh SDK image: no overlay, so the sysroot is the image's platform.
@pytest.mark.parametrize('legacy', [False, True])
@pytest.mark.parametrize(('update', 'image', 'overlay', 'code'), [
    ('OFF', '3.0.0~pre2371', '3.0.0~pre2372', 0), ('ON', '3.0.0~pre2371', '3.0.0~pre2372', 0),
    ('OFF', '3.0.0~pre2372', '3.0.0~pre2371', 0),
    ('OFF', '3.0.0~pre2372', None, 0), ('ON', '3.0.0~pre2372', None, 0),
    ('OFF', '3.0.0~pre2371', None, 0), ('ON', '3.0.0~pre2371', None, 1),
])
def test_sdk_shell_checks_active_sysroot_without_platform_downloads(tmp_path, update, image, overlay, code, legacy):
    """Run the real shell; any APT download is a regression."""
    import json
    import os
    import shlex
    calls = tmp_path / 'calls'
    tools = tmp_path / 'tools'; tools.mkdir()
    (tools / 'build_dependencies.py').write_text('''import json, os, pathlib, shlex, sys
command = sys.argv[1]
if command == 'sdk-policy': print(json.dumps({'elxr_version':'3.0.0_master_B2372', 'sysroot-version':'3.0.0~pre2372', 'platform-version':'3.0.0', 'sdk':{'channel':'develop'}}))
elif command == 'verify-sdk' and os.environ.get('TEST_LEGACY_COORDINATOR') == '1': print(json.dumps({'status':'verified'}))
elif command == 'verify-sdk': print(json.dumps({'build_platform': {'elxr_version':'3.0.0_master_B2372', 'sysroot_version':'3.0.0~pre2372','target':'aarch64-linux-gnu'}, 'sysroot':'/opt/toolchain/aarch64/modalix', 'compiler': {'target':'aarch64-linux-gnu'}}))
else: raise AssertionError('unexpected coordinator command: ' + command)
''')
    stubs = tmp_path / 'bin'; stubs.mkdir()
    (stubs / 'sysroot').write_text(f'#!/bin/sh\necho "sysroot $* SDK_PKG_LIST=$SDK_PKG_LIST" >> {calls}\n'
                                   f'[ "$1" = status ] && printf "%s\\n" "SDK image platform:       {image}" '
                                   f'"Sysroot overlay state:    {"active" if overlay else "inactive"}" '
                                   f'"Sysroot overlay revision: {overlay or "none"}"\nexit 0\n')
    (stubs / 'apt-get').write_text(f'#!/bin/sh\necho "apt-get $* APT_CONFIG=$APT_CONFIG" >> {calls}\n'
                                   'exit 99\n')
    for stub in stubs.iterdir():
        stub.chmod(0o755)
    env_script = tmp_path / 'env.sh'; env_script.write_text('export CXX=cross-g++-14\n')
    script = (ROOT / 'scripts/ci/prepare_scheduler_sdk.sh').read_text()
    script = script.replace('/opt/bin/simaai-init-build-env', str(env_script))
    policy_cli = ROOT / 'tools/ci/scheduler_sdk_policy.py'
    script = script.replace('tools/ci/scheduler_sdk_policy.py',
                            f'"{policy_cli}" --core-manifest deps/manifest.json')
    script = script.replace('[[ $(id -u) == 0 ]]', '[[ 0 == 0 ]]')
    (tmp_path / 'deps').mkdir()
    (tmp_path / 'deps/manifest.json').write_text(json.dumps({'platform-version': '3.0.0', 'sdk': {'channel': 'develop'}}))
    cache = tmp_path / 'cache'
    result = subprocess.run(['/bin/bash', '-c', script, 'sdk-test', str(cache)], cwd=tmp_path, text=True,
                            capture_output=True, env={**os.environ, 'PATH': f'{stubs}:{os.environ["PATH"]}',
                                                      'SDK_PKG_LIST': '\tfixture-dev,\t,extra-dev',
                                                      'NEAT_UPDATE_SYSROOT': update,
                                                      'TEST_LEGACY_COORDINATOR': str(int(legacy)),
                                                      'NEAT_SCHEDULER_PACKAGE_DIR': str(tmp_path / 'scheduler'),
                                                      'NEAT_RUNNER_PACKAGE_DIR': str(tmp_path / 'runner')})
    log = calls.read_text().splitlines()
    updates = [line for line in log if line.startswith('sysroot update')]
    assert updates == ([f'sysroot update 3.0.0~pre2372 SDK_PKG_LIST=fixture-dev,extra-dev'] if update == 'ON' else [])
    assert result.returncode == (1 if legacy else code), result.stderr
    assert not any(line.startswith('apt-get ') for line in log)
    assert not (cache / 'apt').exists()
    assert not list(cache.rglob('*.deb'))
    if code:
        assert 'after updating' in result.stderr
        return
    if legacy:
        assert 'rebuild Runner, then Scheduler' in result.stderr
        assert not result.stdout.strip()
        return
    mismatch = (overlay or image) != '3.0.0~pre2372'
    assert ('sudo env SDK_PKG_LIST=fixture-dev,extra-dev sysroot update 3.0.0~pre2372' in result.stderr) == mismatch
    assert result.stdout.strip() == 'export NEAT_SDK_VERIFICATION_JSON=' + shlex.quote(str(cache / 'sdk-verification.json'))
    verified = json.loads((cache / 'sdk-verification.json').read_text())
    assert verified['build_platform']['sysroot_version'] == '3.0.0~pre2372'



@pytest.mark.parametrize('version', ['', '3.0.0~pre2371'])
def test_invalid_scheduler_receipt_stops_before_sdk_mutation(tmp_path, version):
    import json
    tools = tmp_path / 'tools'
    tools.mkdir()
    policy = {'platform-version': '3.0.0', 'sdk': {'channel': 'develop'},
              'elxr_version': '3.0.0_master_B2372', 'sysroot-version': version}
    (tools / 'build_dependencies.py').write_text('print(' + repr(json.dumps(policy)) + ')\n')
    script = (ROOT / 'scripts/ci/prepare_scheduler_sdk.sh').read_text()
    policy_cli = ROOT / 'tools/ci/scheduler_sdk_policy.py'
    script = script.replace('tools/ci/scheduler_sdk_policy.py',
                            f'"{policy_cli}" --core-manifest deps/manifest.json')
    (tmp_path / 'deps').mkdir()
    (tmp_path / 'deps/manifest.json').write_text(json.dumps({
        'platform-version': policy['platform-version'], 'sdk': policy['sdk'],
    }))
    marker = tmp_path / 'mutation'
    script = script.replace('sysroot update', f'touch {marker}; false')
    result = subprocess.run(['/bin/bash', '-c', script, 'policy-test', str(tmp_path / 'cache')],
                            cwd=tmp_path, capture_output=True, text=True)
    assert result.returncode != 0
    assert 'Scheduler exact sysroot receipt differs' in result.stderr
    assert not marker.exists()
