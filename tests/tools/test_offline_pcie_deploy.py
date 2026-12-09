"""Offline target adapter keeps APT/Python configuration private."""
import importlib.util
import json
import os
from pathlib import Path
import sys

import pytest

HERE = Path(__file__).resolve().parents[2]/'pcie_host/scripts/offline'
sys.path.insert(0, str(HERE))
spec = importlib.util.spec_from_file_location('offline_deploy', HERE/'deploy.py')
deploy = importlib.util.module_from_spec(spec)
spec.loader.exec_module(deploy)


def test_private_apt_sources_and_hooks(tmp_path, monkeypatch):
    monkeypatch.setenv('APT_CONFIG', '/untrusted/config')
    deploy.configure(tmp_path/'repo', tmp_path/'state')
    config = Path(os.environ['APT_CONFIG']).read_text()
    assert 'Dir::Etc::main "/dev/null"' in config
    assert str(tmp_path/'state/empty') in config
    assert (tmp_path/'state/sources.list').read_text() == f'deb [trusted=yes] {(tmp_path/"repo").as_uri()} ./\n'
    assert 'Acquire::IndexTargets::deb::Packages::CompressionTypes "uncompressed";' in config
    assert 'https:' not in config


@pytest.mark.parametrize('sdk', [False, True])
def test_apt_reads_and_downloads_from_encoded_bundle_path(tmp_path, sdk):
    import subprocess
    repo = tmp_path/'offline space # café'/'repo'
    repo.mkdir(parents=True)
    package = tmp_path/'package'
    (package/'DEBIAN').mkdir(parents=True)
    (package/'DEBIAN/control').write_text(
        'Package: neat-offline-path-test\nVersion: 1.0\nArchitecture: all\n'
        'Maintainer: Test <test@example.com>\nDescription: Offline path fixture\n')
    deb = repo/'neat-offline-path-test_1.0_all.deb'
    subprocess.run(['dpkg-deb', '--build', str(package), str(deb)], check=True, capture_output=True)
    with (repo/'Packages').open('w') as stream:
        subprocess.run(['dpkg-scanpackages', '.', '/dev/null'], cwd=repo,
                       stdout=stream, stderr=subprocess.PIPE, check=True)
    destination = tmp_path/'download'
    destination.mkdir()
    # Exercise real APT parsing and fetching without changing installed packages.
    with deploy.private_apt(repo) as state:
        if sdk:
            from sdk_install import local_apt_methods
            local_apt_methods(state)
        subprocess.run(['apt-get', 'update'], check=True, capture_output=True, timeout=30)
        subprocess.run(['apt-get', 'download', 'neat-offline-path-test=1.0'], cwd=destination,
                       check=True, capture_output=True, timeout=30)
    assert (destination/deb.name).read_bytes() == deb.read_bytes()


def test_pip_resolves_dependencies_from_encoded_wheelhouse(tmp_path, monkeypatch):
    import subprocess
    from zipfile import ZipFile
    root = tmp_path/'offline space # café'
    wheels = root/'card/wheels'
    wheels.mkdir(parents=True)
    wheel = wheels/'neat_offline_path_test-1.0-py3-none-any.whl'
    dist = 'neat_offline_path_test-1.0.dist-info'
    with ZipFile(wheel, 'w') as archive:
        archive.writestr(dist+'/METADATA', 'Metadata-Version: 2.1\nName: neat-offline-path-test\nVersion: 1.0\n')
        archive.writestr(dist+'/WHEEL', 'Wheel-Version: 1.0\nRoot-Is-Purelib: true\nTag: py3-none-any\n')
        archive.writestr(dist+'/RECORD', '')
    monkeypatch.setattr(deploy, 'verify_bundle', lambda *args: None)
    monkeypatch.setattr(deploy, 'environment', lambda *args: None)
    monkeypatch.setattr(deploy, 'missing_prerequisites', lambda: [])
    monkeypatch.setattr(deploy, 'check_space', lambda *args: None)
    monkeypatch.setattr(deploy, 'run', lambda *args, **kwargs: None)
    with monkeypatch.context() as context:
        context.setattr(deploy.os, 'environ', os.environ.copy())
        deploy.execute(root, 'card', 'preflight')
        env = dict(deploy.os.environ)
    destination = tmp_path/'download'
    # Resolve by name, as pip must do for dependencies of the payload wheels.
    subprocess.run([sys.executable, '-m', 'pip', 'download', '--no-deps', '--only-binary=:all:',
                    '--dest', str(destination), 'neat-offline-path-test==1.0'], env=env,
                   check=True, capture_output=True, timeout=30)
    assert (destination/wheel.name).read_bytes() == wheel.read_bytes()


@pytest.mark.parametrize('role', ['host', 'card'])
def test_preflight_runs_admission_without_package_install(tmp_path, monkeypatch, role):
    calls = []
    tmp_path = tmp_path/'offline space # café'
    (tmp_path/role/'payload').mkdir(parents=True)
    (tmp_path/role/'payload/test.deb').touch()
    monkeypatch.setattr(deploy, 'verify_bundle', lambda *args: None)
    monkeypatch.setattr(deploy, 'environment', lambda *args: None)
    monkeypatch.setattr(deploy, 'missing_prerequisites', lambda: ['python3-venv'])
    monkeypatch.setattr(deploy, 'run', lambda args, **kwargs: calls.append(args))
    monkeypatch.setenv('PIP_EXTRA_INDEX_URL', 'https://untrusted.invalid')
    monkeypatch.setenv('NEAT_INSTALLER_SKIP_PLATFORM_CHECK', 'ON')
    with monkeypatch.context() as context:
        context.setattr(deploy.os, 'environ', os.environ.copy())
        deploy.execute(tmp_path, role, 'preflight')
        assert 'PIP_EXTRA_INDEX_URL' not in deploy.os.environ
        assert 'NEAT_INSTALLER_SKIP_PLATFORM_CHECK' not in deploy.os.environ
        assert deploy.os.environ['PIP_NO_INDEX'] == '1'
        assert deploy.os.environ['PIP_FIND_LINKS'] == (tmp_path/role/'wheels').as_uri()
        assert deploy.os.environ['LC_ALL'] == 'C'
    assert not any('--clear' in c for c in calls)
    assert not any('install' in c and '--simulate' not in c for c in calls)
    assert calls[-1][2:4] == [role, 'preflight']
    plan = next(c for c in calls if '--simulate' in c)
    assert ('--no-remove' in plan) == (role == 'host')
    assert '--allow-downgrades' in plan
    assert ('--reinstall' in plan) == (role == 'card')


def test_integrity_failure_precedes_environment_or_commands(tmp_path, monkeypatch):
    def fail(*args):
        raise ValueError('checksum')
    monkeypatch.setattr(deploy, 'verify_bundle', fail)
    monkeypatch.setattr(deploy, 'environment', lambda *args: pytest.fail('must not reach environment'))
    with pytest.raises(ValueError, match='checksum'):
        deploy.execute(tmp_path, 'host', 'install')


def test_card_adapter_retains_admission_and_lifecycle_without_online_sentinel(tmp_path):
    import subprocess
    payload = tmp_path/'payload'
    payload.mkdir()
    (payload/'install_neat_framework.sh').write_text('''
parse_args() { echo parse; }
collect_debs_in_install_order() { DEBS=(test.deb); echo collect; }
detect_env_mode() { echo modalix-board; }
ensure_platform_compatible() { echo platform; }
prepare_board_platform_admission() { echo admission; }
verify_board_platform_plan() { echo plan; }
verify_simulated_package_removals() { echo replacements; }
verify_scheduler_transaction() { echo transaction; }
log() { echo "$*"; }
install_board_sentinel() { echo ONLINE_SENTINEL; exit 77; }
install_python_environment() { echo SYSTEM_PYTHON; exit 78; }
install_for_environment() { install_board_sentinel; install_python_environment; echo runtime_lifecycle; }
''')
    result = subprocess.run(['bash', str(HERE/'lifecycle.sh'), 'card', 'install', str(payload), '/tmp/plan'],
                            text=True, capture_output=True, check=True)
    assert 'ONLINE_SENTINEL' not in result.stdout
    assert 'SYSTEM_PYTHON' not in result.stdout
    assert 'retaining prepared isolated Python environment' in result.stdout
    assert result.stdout.splitlines()[:4] == ['parse', 'collect', 'platform', 'admission']
    assert 'plan\nreplacements\ntransaction\n' in result.stdout
    assert result.stdout.endswith('runtime_lifecycle\n')


def test_card_admission_failure_never_reaches_runtime_install(tmp_path):
    import subprocess
    payload = tmp_path/'payload'
    payload.mkdir()
    (payload/'install_neat_framework.sh').write_text('''
parse_args() { :; }
collect_debs_in_install_order() { DEBS=(test.deb); }
detect_env_mode() { echo modalix-board; }
ensure_platform_compatible() { return 42; }
prepare_board_platform_admission() { echo admission; }
install_for_environment() { echo MUTATED; }
''')
    result = subprocess.run(['bash', str(HERE/'lifecycle.sh'), 'card', 'install', str(payload), '/tmp/plan'],
                            text=True, capture_output=True)
    assert result.returncode == 42
    assert 'MUTATED' not in result.stdout


def test_card_replacement_rejection_precedes_install(tmp_path):
    import subprocess
    payload = tmp_path/'payload'
    payload.mkdir()
    (payload/'install_neat_framework.sh').write_text("""
parse_args() { :; }
collect_debs_in_install_order() { DEBS=(test.deb); }
detect_env_mode() { echo modalix-board; }
ensure_platform_compatible() { :; }
prepare_board_platform_admission() { :; }
verify_board_platform_plan() { :; }
verify_simulated_package_removals() { return 43; }
verify_scheduler_transaction() { echo TRANSACTION; }
install_for_environment() { echo MUTATED; }
""")
    result = subprocess.run(['bash', str(HERE/'lifecycle.sh'), 'card', 'install', str(payload), '/tmp/plan'],
                            text=True, capture_output=True)
    assert result.returncode == 43
    assert 'MUTATED' not in result.stdout
    assert 'TRANSACTION' not in result.stdout


def test_prerequisites_preserve_installed_system_packages(monkeypatch):
    import subprocess
    states = {'python3-venv': (0, ''), 'python3-pip': (1, ''),
              'gstreamer1.0-tools': (0, 'installed'), 'ca-certificates': (0, 'installed')}
    def query(args, **kwargs):
        status, stdout = states[args[-1]]
        return subprocess.CompletedProcess(args, status, stdout=stdout)
    monkeypatch.setattr(deploy.subprocess, 'run', query)
    assert deploy.missing_prerequisites() == ['python3-venv', 'python3-pip']


def test_install_refreshes_plan_after_prerequisites(tmp_path, monkeypatch):
    import pwd
    monkeypatch.setattr(deploy, 'python_location', lambda role: (pwd.getpwuid(os.getuid()), tmp_path/'venv'))
    monkeypatch.setattr(deploy, 'finish_python_location', lambda *args: None)
    calls = []
    (tmp_path/'card/payload').mkdir(parents=True)
    (tmp_path/'card/payload/test.deb').touch()
    monkeypatch.setattr(deploy, 'verify_bundle', lambda *args: None)
    monkeypatch.setattr(deploy, 'environment', lambda *args: None)
    monkeypatch.setattr(deploy, 'missing_prerequisites', lambda: ['python3-venv'])
    monkeypatch.setattr(deploy, 'verify', lambda *args: None)
    monkeypatch.setattr(deploy, 'run', lambda args, **kwargs: calls.append(list(args)))
    with monkeypatch.context() as context:
        context.setattr(deploy.os, 'environ', os.environ.copy())
        deploy.execute(tmp_path, 'card', 'install')
    simulations = [i for i, c in enumerate(calls) if '--simulate' in c]
    prerequisite = next(i for i, c in enumerate(calls)
                        if c[0] == 'apt-get' and 'install' in c and '--simulate' not in c)
    assert len(simulations) == 2
    assert simulations[0] < prerequisite < simulations[1]
    assert calls[simulations[1]+1][2:4] == ['card', 'install']
    assert 'python3-venv' in calls[simulations[0]]
    assert 'python3-venv' not in calls[simulations[1]]
    assert '--reinstall' in calls[simulations[1]]


def test_generated_bootstrap_reads_only_uncompressed_package_index(tmp_path):
    spec = importlib.util.spec_from_file_location('offline_target', HERE/'target.py')
    target = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(target)
    target.write_bootstrap(tmp_path)
    script = (tmp_path/'bootstrap.sh').read_text()
    assert 'Acquire::IndexTargets::deb::Packages::CompressionTypes "uncompressed";' in script
    assert 'apt-get update' in script
    assert 'Dir::Etc::parts "$root/apt/empty"' in script


@pytest.mark.parametrize('fails', [False, True])
@pytest.mark.parametrize('previous', [None, '/etc/apt/custom.conf'])
def test_private_apt_restores_environment_before_cleanup(tmp_path, monkeypatch, fails, previous):
    if previous is None:
        monkeypatch.delenv('APT_CONFIG', raising=False)
    else:
        monkeypatch.setenv('APT_CONFIG', previous)
    config = None
    try:
        with deploy.private_apt(tmp_path/'repo'):
            config = Path(os.environ['APT_CONFIG'])
            assert config.is_file()
            if fails:
                raise RuntimeError('simulated APT failure')
    except RuntimeError:
        assert fails
    assert os.environ.get('APT_CONFIG') == previous
    assert not config.exists()


def test_space_budget_excludes_staged_archives_and_counts_expanded_wheels(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from zipfile import ZipFile
    mib = 1024**2
    (tmp_path/'repo').mkdir()
    (tmp_path/'repo/runtime.deb').write_bytes(b'archive')
    (tmp_path/'payload').mkdir()
    # Duplicates/staging are already allocated, not future root growth.
    (tmp_path/'payload/runtime.deb').write_bytes(b'duplicate' * mib)
    (tmp_path/'wheels').mkdir()
    with ZipFile(tmp_path/'wheels/runtime.whl', 'w') as wheel:
        wheel.writestr('module.py', b'x' * mib)
    monkeypatch.setattr(deploy, 'output', lambda args: '1024')
    required = 3 * (mib + mib) + 128 * mib
    monkeypatch.setattr(deploy.shutil, 'disk_usage', lambda path: SimpleNamespace(free=required))
    deploy.check_space(tmp_path)
    monkeypatch.setattr(deploy.shutil, 'disk_usage', lambda path: SimpleNamespace(free=required-1))
    with pytest.raises(ValueError, match='133 MiB available, 134 MiB required; free at least 1 MiB on /'):
        deploy.check_space(tmp_path)


def test_space_budget_counts_packages_without_installed_size(tmp_path, monkeypatch):
    import io
    import tarfile
    from types import SimpleNamespace
    (tmp_path/'repo').mkdir()
    (tmp_path/'repo/runtime.deb').touch()
    monkeypatch.setattr(deploy, 'output', lambda args: '')
    def contents(args, stdout):
        assert args[0:2] == ['dpkg-deb', '--fsys-tarfile']
        with tarfile.open(fileobj=stdout, mode='w') as archive:
            member = tarfile.TarInfo('./usr/lib/runtime.so')
            member.size = 4097
            archive.addfile(member, io.BytesIO(b'x' * member.size))
    monkeypatch.setattr(deploy, 'run', contents)
    required = 3 * 8192 + 128 * 1024**2
    monkeypatch.setattr(deploy.shutil, 'disk_usage', lambda path: SimpleNamespace(free=required-1))
    with pytest.raises(ValueError, match='Insufficient free root filesystem space'):
        deploy.check_space(tmp_path)
    monkeypatch.setattr(deploy.shutil, 'disk_usage', lambda path: SimpleNamespace(free=required))
    deploy.check_space(tmp_path)


def test_space_budget_rejects_unreadable_package_without_size(tmp_path, monkeypatch):
    import subprocess
    (tmp_path/'repo').mkdir()
    (tmp_path/'repo/runtime.deb').touch()
    monkeypatch.setattr(deploy, 'output', lambda args: '0')
    def fail(*args, **kwargs):
        raise subprocess.CalledProcessError(2, args[0])
    monkeypatch.setattr(deploy, 'run', fail)
    with pytest.raises(subprocess.CalledProcessError):
        deploy.check_space(tmp_path)


def test_verification_does_not_reserve_installation_space(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(deploy, 'verify_bundle', lambda *args: None)
    monkeypatch.setattr(deploy, 'environment', lambda *args: None)
    monkeypatch.setattr(deploy, 'prepare_python_environment', lambda *args: pytest.fail('verification must not clear venv'))
    monkeypatch.setattr(deploy, 'check_space', lambda *args: pytest.fail('verification must not reserve install space'))
    monkeypatch.setattr(deploy, 'run', lambda *args, **kwargs: None)
    monkeypatch.setattr(deploy, 'missing_prerequisites', lambda: [])
    monkeypatch.setattr(deploy, 'verify', lambda *args: calls.append(args))
    with monkeypatch.context() as context:
        context.setattr(deploy.os, 'environ', os.environ.copy())
        deploy.execute(tmp_path, 'card', 'verify')
    assert len(calls) == 1


def test_space_budget_uses_apt_plan_and_retains_explicit_reinstalls(tmp_path, monkeypatch):
    from types import SimpleNamespace
    mib = 1024**2
    (tmp_path/'repo').mkdir()
    for name in ('runtime', 'dependency'):
        (tmp_path/'repo'/f'{name}.deb').touch()
    plan = tmp_path/'plan.txt'
    plan.write_text('Inst runtime:arm64 [1] (1 offline [arm64])\nConf runtime (1 offline [arm64])\n')
    def metadata(args):
        return Path(args[2]).stem if args[-1] == 'Package' else '1024'
    monkeypatch.setattr(deploy, 'output', metadata)
    monkeypatch.setattr(deploy.shutil, 'disk_usage', lambda path: SimpleNamespace(free=131*mib))
    deploy.check_space(tmp_path, plan)
    # An uninstalled dependency is charged when the solver adds it to the plan.
    plan.write_text(plan.read_text()+'Inst dependency (1 offline [arm64])\n')
    with pytest.raises(ValueError, match='134 MiB required'):
        deploy.check_space(tmp_path, plan)


def test_space_budget_rejects_unaccounted_planned_package(tmp_path):
    plan = tmp_path/'plan.txt'
    plan.write_text('Inst missing-package (1 offline [arm64])\n')
    with pytest.raises(ValueError, match='Planned packages missing.*missing-package'):
        deploy.check_space(tmp_path, plan)


@pytest.mark.parametrize('role,nvme_exists,writable,expected', [
    ('host', True, True, 'home/pyneatpcie'),
    ('card', False, False, 'home/pyneat'),
    ('card', True, False, 'home/pyneat'),
    ('card', True, True, 'nvme/pyneat'),
])
def test_python_paths_match_online_defaults(tmp_path, monkeypatch, role, nvme_exists, writable, expected):
    from types import SimpleNamespace
    user = SimpleNamespace(pw_uid=os.getuid(), pw_gid=os.getgid(), pw_dir=str(tmp_path/'home'))
    monkeypatch.setenv('HOME', '/root')
    monkeypatch.setenv('SUDO_UID', str(user.pw_uid))
    monkeypatch.setattr(deploy.pwd, 'getpwuid', lambda uid: user)
    monkeypatch.setattr(deploy.os, 'access', lambda *args: writable)
    if nvme_exists:
        (tmp_path/'nvme').mkdir()
    assert deploy.python_location(role, tmp_path/'nvme') == (user, tmp_path/expected)


def test_nvme_activation_refuses_to_replace_existing_home_environment(tmp_path, monkeypatch):
    from types import SimpleNamespace
    user = SimpleNamespace(pw_uid=os.getuid(), pw_gid=os.getgid(), pw_dir=str(tmp_path))
    monkeypatch.setattr(deploy.pwd, 'getpwuid', lambda uid: user)
    old = tmp_path/'pyneat'
    old.mkdir()
    (old/'user-package').write_text('keep')
    path = tmp_path/'nvme/pyneat'
    path.mkdir(parents=True)
    monkeypatch.setattr(deploy.os, 'chown', lambda *args, **kwargs: None)
    with pytest.raises(ValueError, match='Refusing to replace existing Python environment'):
        deploy.finish_python_location(user, path, 'card')
    assert not old.is_symlink()
    assert (old/'user-package').read_text() == 'keep'
    assert deploy.python_location('card', tmp_path/'nvme')[1] == old


def test_sudo_selects_invoking_user_and_checks_nvme_as_that_user(tmp_path, monkeypatch):
    from types import SimpleNamespace
    user = SimpleNamespace(pw_uid=1234, pw_gid=2345, pw_name='installer', pw_dir=str(tmp_path/'home'))
    monkeypatch.setenv('SUDO_UID', '1234')
    monkeypatch.setenv('HOME', '/root')
    monkeypatch.setattr(deploy.os, 'getuid', lambda: 0)
    def account(uid):
        assert uid == 1234
        return user
    monkeypatch.setattr(deploy.pwd, 'getpwuid', account)
    monkeypatch.setattr(deploy.os, 'getgrouplist', lambda *args: [2345, 3456])
    nvme = tmp_path/'nvme'
    nvme.mkdir()
    def writable(args, **kwargs):
        assert args == ['test', '-w', str(nvme)]
        assert kwargs['user'] == 1234 and kwargs['group'] == 2345
        assert kwargs['extra_groups'] == [2345, 3456]
        return SimpleNamespace(returncode=1)
    monkeypatch.setattr(deploy.subprocess, 'run', writable)
    assert deploy.python_location('card', nvme)[1] == tmp_path/'home/pyneat'
    assert not (tmp_path/'home').exists()


def test_host_lifecycle_does_not_reopen_prepared_python_environment(tmp_path):
    import subprocess
    (tmp_path/'install_pciehost.sh').write_text('printf "%s\\n" "$@"\n')
    result = subprocess.run(['bash', str(HERE/'lifecycle.sh'), 'host', 'install', str(tmp_path), '/tmp/plan'],
                            text=True, capture_output=True, check=True)
    assert result.stdout.splitlines() == ['--skip-setup']


@pytest.mark.parametrize('name', ['pyneatpcie', 'pyneat'])
@pytest.mark.parametrize('symlink', [False, True])
def test_broken_venv_is_preserved_until_explicit_recreation(tmp_path, name, symlink):
    import json
    import subprocess
    import sys
    path = tmp_path/name
    if symlink:
        target = tmp_path/'nvme'/name
        target.mkdir(parents=True)
        path.symlink_to(target.relative_to(tmp_path), target_is_directory=True)
    unrelated = tmp_path/'unrelated'
    unrelated.mkdir()
    (unrelated/'keep').write_text('keep')
    subprocess.run([sys.executable, '-m', 'venv', str(path.resolve())], check=True)
    python = str(path/'bin/python')
    site = Path(subprocess.check_output([python, '-c',
        'import sysconfig; print(sysconfig.get_path("purelib"))'], text=True).strip())
    metadata = site/'pytest-9.1.1.dist-info'
    metadata.mkdir()
    (metadata/'METADATA').write_text('Metadata-Version: 2.1\nName: pytest\nVersion: 9.1.1\n'
                                   'Requires-Dist: packaging\nRequires-Dist: pygments\n')
    broken = subprocess.run([python, '-m', 'pip', 'check'], capture_output=True, text=True)
    assert broken.returncode == 1
    assert 'packaging' in broken.stdout and 'pygments' in broken.stdout
    with pytest.raises(ValueError, match='Existing Python environment is broken') as error:
        deploy.check_python_environment(path, 'before installation')
    assert str(path) in str(error.value)
    assert 'packaging' in str(error.value) and 'pygments' in str(error.value)
    assert '--recreate-venv' in str(error.value)
    assert metadata.exists()
    deploy.prepare_python_environment(path, recreate=True)
    subprocess.run([python, '-m', 'pip', 'check'], check=True, capture_output=True)
    names = json.loads(subprocess.check_output([python, '-m', 'pip', 'list', '--format=json'], text=True))
    assert 'pytest' not in {row['name'] for row in names}
    assert not list(tmp_path.glob('*before-offline-*'))
    assert path.is_symlink() == symlink
    assert (unrelated/'keep').read_text() == 'keep'
    assert not metadata.exists()


def test_venv_creation_failure_propagates_without_backup_or_restore(tmp_path, monkeypatch):
    import subprocess
    path = tmp_path/'pyneat'
    def fail(args):
        assert args == ['python3', '-m', 'venv', '--clear', str(path)]
        path.mkdir()
        (path/'partial').touch()
        raise subprocess.CalledProcessError(1, args)
    monkeypatch.setattr(deploy, 'run', fail)
    with pytest.raises(subprocess.CalledProcessError):
        deploy.prepare_python_environment(path, recreate=True)
    assert (path/'partial').exists()
    assert not list(tmp_path.glob('*before-offline-*'))


@pytest.mark.parametrize('symlink', [False, True])
def test_healthy_venv_and_extra_packages_survive_offline_install(tmp_path, symlink):
    import subprocess
    from zipfile import ZipFile
    path = tmp_path/'pyneat'
    if symlink:
        target = tmp_path/'nvme/pyneat'
        target.mkdir(parents=True)
        path.symlink_to(target.relative_to(tmp_path), target_is_directory=True)
        subprocess.run([sys.executable, '-m', 'venv', str(target)], check=True, capture_output=True)
    deploy.prepare_python_environment(path)
    python = str(path/'bin/python')
    site = Path(subprocess.check_output([python, '-c',
        'import sysconfig; print(sysconfig.get_path("purelib"))'], text=True).strip())
    metadata = site/'user_application-1.0.dist-info'
    metadata.mkdir()
    (metadata/'METADATA').write_text('Metadata-Version: 2.1\nName: user-application\nVersion: 1.0\n')
    marker = path/'application-settings'
    marker.write_text('keep')
    deploy.check_python_environment(path, 'before installation')
    deploy.prepare_python_environment(path)
    wheel = tmp_path/'neat_fixture-1.0-py3-none-any.whl'
    dist = 'neat_fixture-1.0.dist-info'
    with ZipFile(wheel, 'w') as archive:
        archive.writestr(dist+'/METADATA', 'Metadata-Version: 2.1\nName: neat-fixture\nVersion: 1.0\n')
        archive.writestr(dist+'/WHEEL', 'Wheel-Version: 1.0\nRoot-Is-Purelib: true\nTag: py3-none-any\n')
        archive.writestr(dist+'/RECORD', '')
    subprocess.run([python, '-m', 'pip', 'install', '--no-index', str(wheel)], check=True, capture_output=True)
    deploy.check_python_environment(path, 'after installation or during verification')
    assert marker.read_text() == 'keep'
    assert metadata.exists()
    assert path.is_symlink() == symlink


@pytest.mark.parametrize('phase', ['preflight', 'install'])
def test_broken_environment_stops_before_any_package_mutation(tmp_path, monkeypatch, phase):
    import subprocess
    path = tmp_path/'pyneat'
    path.mkdir()
    monkeypatch.setattr(deploy, 'verify_bundle', lambda *args: None)
    monkeypatch.setattr(deploy, 'environment', lambda *args: None)
    monkeypatch.setattr(deploy, 'python_location', lambda role: (deploy.pwd.getpwuid(os.getuid()), path))
    calls = []
    def fail(args, **kwargs):
        calls.append(args)
        raise subprocess.CalledProcessError(1, args, output='pytest requires packaging, which is not installed.')
    monkeypatch.setattr(deploy, 'run', fail)
    with monkeypatch.context() as context:
        context.setattr(deploy.os, 'environ', os.environ.copy())
        with pytest.raises(ValueError, match='before package changes'):
            deploy.execute(tmp_path, 'card', phase)
    assert calls == [[str(path/'bin/python'), '-m', 'pip', 'check']]


def test_dependency_conflict_after_installation_has_distinct_diagnostics(tmp_path, monkeypatch):
    import subprocess
    def fail(args, **kwargs):
        raise subprocess.CalledProcessError(1, args, output='user-app requires numpy<2, but you have numpy 2.0.')
    monkeypatch.setattr(deploy, 'run', fail)
    with pytest.raises(ValueError, match='installation may have changed packages') as error:
        deploy.check_python_environment(tmp_path/'pyneat', 'after installation or during verification')
    assert 'user-app requires numpy<2' in str(error.value)
    assert 'Existing Python environment is broken' not in str(error.value)


@pytest.mark.parametrize('phase', ['preflight', 'verify'])
def test_recreate_option_does_not_clear_on_read_only_operations(tmp_path, monkeypatch, phase):
    (tmp_path/'card/payload').mkdir(parents=True)
    monkeypatch.setattr(deploy, 'verify_bundle', lambda *args: None)
    monkeypatch.setattr(deploy, 'environment', lambda *args: None)
    monkeypatch.setattr(deploy, 'missing_prerequisites', lambda: [])
    monkeypatch.setattr(deploy, 'check_space', lambda *args: None)
    monkeypatch.setattr(deploy, 'verify', lambda *args: None)
    monkeypatch.setattr(deploy, 'prepare_python_environment', lambda *args: pytest.fail('must not clear'))
    monkeypatch.setattr(deploy, 'run', lambda *args, **kwargs: None)
    with monkeypatch.context() as context:
        context.setattr(deploy.os, 'environ', os.environ.copy())
        deploy.execute(tmp_path, 'card', phase, recreate_venv=True)


@pytest.mark.parametrize('failure', ['missing-pip', 'missing-interpreter'])
def test_unusable_existing_environment_reports_path_and_recovery(tmp_path, monkeypatch, failure):
    import subprocess
    def fail(args, **kwargs):
        if failure == 'missing-interpreter':
            raise FileNotFoundError(str(args[0]))
        raise subprocess.CalledProcessError(1, args, stderr='No module named pip')
    monkeypatch.setattr(deploy, 'run', fail)
    with pytest.raises(ValueError, match='Existing Python environment is broken') as error:
        deploy.check_python_environment(tmp_path, 'before installation')
    assert str(tmp_path) in str(error.value)
    assert '--recreate-venv' in str(error.value)


def test_pip_install_error_reports_environment_and_resolver_diagnostics(tmp_path, monkeypatch):
    import subprocess
    (tmp_path/'card/payload').mkdir(parents=True)
    path = tmp_path/'new-venv'
    monkeypatch.setattr(deploy, 'python_location', lambda role: (deploy.pwd.getpwuid(os.getuid()), path))
    monkeypatch.setattr(deploy, 'verify_bundle', lambda *args: None)
    monkeypatch.setattr(deploy, 'environment', lambda *args: None)
    monkeypatch.setattr(deploy, 'missing_prerequisites', lambda: [])
    monkeypatch.setattr(deploy, 'check_space', lambda *args: None)
    def run(args, **kwargs):
        if 'pip' in args and 'install' in args:
            raise subprocess.CalledProcessError(1, args, stderr='No matching distribution found for application-dep')
    monkeypatch.setattr(deploy, 'run', run)
    with monkeypatch.context() as context:
        context.setattr(deploy.os, 'environ', os.environ.copy())
        with pytest.raises(ValueError, match='Offline Python installation failed') as error:
            deploy.execute(tmp_path, 'card', 'install')
    assert str(path) in str(error.value)
    assert 'No matching distribution found for application-dep' in str(error.value)
    assert 'packages may have changed' in str(error.value)


@pytest.mark.parametrize(('expected', 'observed', 'accepted'), [
    ('3.0.0', '3.0.0', True), ('3.1.0', '3.1.0', True),
    ('3.1.0', '3.0.1', False), ('3.0.0', '3.1.0', False),
    ('3.1.0', '', False), ('4.0.0', '4.0.0', False),
])
def test_card_platform_matches_bundle_manifest(tmp_path, monkeypatch, expected, observed, accepted):
    target = tmp_path/'card'
    (target/'payload').mkdir(parents=True)
    (target/'target.json').write_text(json.dumps({
        'os_id': 'elxr', 'os_version': '26.04', 'architecture': 'arm64'}))
    (target/'dependencies.json').write_text(json.dumps({'python_abi': 'test-abi'}))
    (target/'payload/manifest.json').write_text(json.dumps({'platform-version': expected}))
    read = Path.read_text
    def read_environment(path, *args, **kwargs):
        if str(path) == '/etc/os-release':
            return 'ID=elxr\nVERSION_ID=26.04\n'
        if str(path) == '/etc/buildinfo':
            return f'DISTRO_VERSION = {observed}\nSIMA_BUILD_VERSION = 3.1.0_develop_B3120\n'
        return read(path, *args, **kwargs)
    monkeypatch.setattr(Path, 'read_text', read_environment)
    monkeypatch.setattr(deploy, 'output', lambda args: 'arm64' if args == ['dpkg', '--print-architecture'] else '')
    import sysconfig
    monkeypatch.setattr(sysconfig, 'get_config_var', lambda _: 'test-abi')
    if accepted:
        deploy.environment(target, 'card')
    else:
        with pytest.raises(ValueError, match='Card requires Platform'):
            deploy.environment(target, 'card')


@pytest.mark.parametrize(('required', 'expected_dependency'), [('1', '1.0'), ('2', '2.0')])
def test_exact_wheel_reinstall_keeps_compatible_dependencies(tmp_path, monkeypatch, required, expected_dependency):
    import subprocess
    from zipfile import ZipFile
    def wheel(directory, name, version, requirement='', value=''):
        directory.mkdir(exist_ok=True)
        path = directory/f'{name}-{version}-py3-none-any.whl'
        dist = f'{name}-{version}.dist-info'
        with ZipFile(path, 'w') as archive:
            archive.writestr(dist+'/METADATA', f'Metadata-Version: 2.1\nName: {name}\nVersion: {version}\n'+
                             (f'Requires-Dist: {requirement}\n' if requirement else ''))
            archive.writestr(dist+'/WHEEL', 'Wheel-Version: 1.0\nRoot-Is-Purelib: true\nTag: py3-none-any\n')
            archive.writestr(dist+'/RECORD', '')
            archive.writestr(name+'.py', 'VALUE='+repr(value)+'\n')
        return path
    path = tmp_path/'venv'
    deploy.prepare_python_environment(path)
    python = str(path/'bin/python')
    initial = [wheel(tmp_path/'initial', 'shared_dependency', '1.0'),
               wheel(tmp_path/'initial', 'existing_application', '1.0', 'shared_dependency<'+('2' if required == '1' else '3')),
               wheel(tmp_path/'initial', 'producer_payload', '1.0', 'shared_dependency>=1', 'old')]
    subprocess.run([python, '-m', 'pip', 'install', '--no-index', '--no-deps', *map(str, initial)],
                   check=True, capture_output=True)
    wheel(tmp_path/'wheels', 'shared_dependency', '2.0')
    payload = wheel(tmp_path/'wheels', 'producer_payload', '1.0', 'shared_dependency>='+required, 'exact-bundle')
    monkeypatch.setenv('PIP_NO_INDEX', '1')
    monkeypatch.setenv('PIP_FIND_LINKS', str(tmp_path/'wheels'))
    deploy.install_python_wheels(path, [payload])
    subprocess.run([python, '-m', 'pip', 'check'], check=True, capture_output=True)
    result = subprocess.check_output([python, '-c',
        'import importlib.metadata as m,producer_payload; '
        'print(m.version("shared_dependency"));print(producer_payload.VALUE)'], text=True).splitlines()
    assert result == [expected_dependency, 'exact-bundle']
    assert (path/'lib').exists()
