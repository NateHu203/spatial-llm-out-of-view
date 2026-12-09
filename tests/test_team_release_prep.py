"""Release preparation (2026-12-08): who may run release checks, and the shape of the platform locks."""
import json
import re

import pytest

from team_fixtures import REPO, make_bundle


def _cli(*args):
    from tools import team_run
    try:
        return team_run.main(list(args))
    except SystemExit as e:
        return e.code


def _last(capsys):
    return json.loads([x for x in capsys.readouterr().out.strip().splitlines() if x.startswith('{')][-1])


def _base(tmp_path, b, member):
    return ['--config', 'configs/team/d3_chartqa.json', '--bundle', b, '--member', member, '--work', str(tmp_path / 'w'),
            '--candidate', '--fake', '--dry-run']


def test_integrator_may_run_release_checks_on_any_domain(tmp_path, capsys):
    b = make_bundle(tmp_path / 'b', n_groups=3, q_per_group=1)
    assert _cli('smoke', *_base(tmp_path, b, 'yitong'), '--n', '2') == 0
    assert _cli('table-fidelity', *_base(tmp_path, b, 'yitong'), '--backend', 'vlm_readout', '--n', '2') == 0


def test_integrator_may_not_run_pilots_and_others_may_not_smoke(tmp_path, capsys):
    b = make_bundle(tmp_path / 'b', n_groups=3, q_per_group=1)
    assert _cli('pilot', *_base(tmp_path, b, 'yitong'), '--limit', '2') == 2
    assert 'does not submit domain d3' in _last(capsys)['error']
    assert _cli('smoke', *_base(tmp_path, b, 'nate'), '--n', '2') == 2


LOCKS = json.loads((REPO / 'configs/team/runtime_inventory.json').read_text())['platform_locks']
PINS = json.loads((REPO / 'configs/team/protocol_v1.json').read_text())['required_pins']


@pytest.mark.parametrize('platform', sorted(LOCKS))
def test_platform_lock_is_complete_and_well_formed(platform):
    p = REPO / LOCKS[platform]
    if not p.exists():
        pytest.skip(f'{LOCKS[platform]} not frozen yet')
    pins = {}
    for line in p.read_text(encoding='utf-8').splitlines():
        line = line.split('#', 1)[0].strip()
        if line:
            m = re.fullmatch(r'([A-Za-z0-9][A-Za-z0-9._-]*)==([A-Za-z0-9.+!_-]+)', line)
            assert m, line
            pins[re.sub(r'[-_.]+', '-', m.group(1).lower())] = m.group(2)
    assert set(PINS) <= set(pins), set(PINS) - set(pins)
    assert 'torchvision' in PINS                       # the Qwen processor needs it (clean-venv finding)
