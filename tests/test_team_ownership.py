"""Ownership guard on real temporary Git histories (INSTRUCTIONS_v2 section 3.2; reviews v0.5 R4-R6, v0.6 section 4)."""
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from tools import check_ownership as co  # noqa: E402

POLICY = json.loads((REPO / 'configs/team/owners.json').read_text(encoding='utf-8'))
pytestmark = pytest.mark.skipif(shutil.which('git') is None, reason='git not installed')


def g(repo, *args, env=None):
    e = dict(os.environ, GIT_AUTHOR_NAME='t', GIT_AUTHOR_EMAIL='t@x', GIT_COMMITTER_NAME='t', GIT_COMMITTER_EMAIL='t@x',
             **(env or {}))
    r = subprocess.run(['git', '-C', str(repo), *args], capture_output=True, text=True, env=e)
    assert r.returncode == 0, r.stderr
    return r.stdout.strip()


def write(repo, rel, text='x\n'):
    p = Path(repo) / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text, encoding='utf-8')


def commit(repo, msg='c'):
    g(repo, 'add', '-A'); g(repo, 'commit', '-q', '-m', msg)
    return g(repo, 'rev-parse', 'HEAD')


@pytest.fixture
def repo(tmp_path):
    r = tmp_path / 'r'
    r.mkdir(); g(r, 'init', '-q', '-b', 'evidence-pipeline')
    write(r, 'README.md'); commit(r, 'root')
    # setup PR content: policy + checker exist on the base from here on
    write(r, co.POLICY_PATH, json.dumps(POLICY)); write(r, 'tools/check_ownership.py', '# checker\n')
    write(r, 'agent/team/runner.py'); commit(r, 'setup')
    return r


def run(repo, *args, ids=None):
    argv = ['--repo', str(repo), *args]
    if ids is not None:
        f = Path(repo).parent / 'ids.json'; f.write_text(json.dumps(ids)); argv += ['--identities', str(f)]
    else:
        argv += ['--identities', str(Path(repo).parent / 'none.json')]
    return co.main(argv)


def branch(repo, name, base='evidence-pipeline'):
    g(repo, 'switch', '-q', '-c', name, base)


def test_policy_is_valid_and_maps_agree():
    P = co.validate_policy(POLICY)
    assert co.owner_of(P, 'agent/team/tools/chart_table.py') == 'elaine'
    assert co.owner_of(P, 'agent/team/tools/timeline.py') == 'nate'
    assert co.owner_of(P, 'agent/team/tools/crop.py') == 'yitong'
    assert co.owner_of(P, 'tests/fixtures/team/timeline/a/b.json') == 'nate'        # nested
    assert co.owner_of(P, 'Agent/team/tools/timeline.py') == 'yitong'               # case-sensitive
    assert co.owner_of(P, 'some/future/file.py') == 'yitong'                         # unknown future path
    bad = json.loads(json.dumps(POLICY)); bad['domains']['d3']['tools']['chart_table'] = 'nate'
    with pytest.raises(co.PolicyError):
        co.validate_policy(bad)                                                      # file map vs domain map
    bad = json.loads(json.dumps(POLICY)); bad['paths'].append(['agent/*.py', 'nate'])
    with pytest.raises(co.PolicyError):
        co.validate_policy(bad)                                                      # no glob patterns


def test_setup_mode_never_passes():
    assert co.main(['--mode', 'setup']) == co.SETUP


def test_member_own_edit_passes_and_cross_owner_fails(repo):
    branch(repo, 'team/nate-dec09'); write(repo, 'agent/team/tools/timeline.py'); commit(repo)
    assert run(repo, '--mode', 'member', '--member', 'nate', '--base', 'evidence-pipeline', '--head', 'HEAD',
               '--branch', 'team/nate-dec09') == co.OK
    write(repo, 'agent/team/tools/chart_table.py'); commit(repo)
    assert run(repo, '--mode', 'member', '--member', 'nate', '--base', 'evidence-pipeline', '--head', 'HEAD') == co.VIOLATION


def test_cross_owner_rename_and_delete_fail(repo):
    branch(repo, 'team/nate-x')
    (Path(repo) / 'agent/team/tools').mkdir(parents=True, exist_ok=True)
    g(repo, 'mv', 'agent/team/runner.py', 'agent/team/tools/timeline.py'); commit(repo)
    assert run(repo, '--mode', 'member', '--member', 'nate', '--base', 'evidence-pipeline', '--head', 'HEAD') == co.VIOLATION
    g(repo, 'switch', '-q', 'evidence-pipeline'); branch(repo, 'team/nate-y')
    g(repo, 'rm', '-q', 'agent/team/runner.py'); commit(repo)
    assert run(repo, '--mode', 'member', '--member', 'nate', '--base', 'evidence-pipeline', '--head', 'HEAD') == co.VIOLATION


def test_already_merged_shared_fix_does_not_count(repo):
    branch(repo, 'team/nate-dec09'); write(repo, 'agent/team/tools/timeline.py'); commit(repo)
    g(repo, 'switch', '-q', 'evidence-pipeline'); write(repo, 'agent/team/runner.py', 'fix\n'); commit(repo, 'shared fix')
    g(repo, 'switch', '-q', 'team/nate-dec09'); g(repo, 'merge', '-q', '--no-edit', 'evidence-pipeline')
    assert run(repo, '--mode', 'member', '--member', 'nate', '--base', 'evidence-pipeline', '--head', 'HEAD') == co.OK


def test_branch_predating_policy_change_uses_current_policy(repo):
    branch(repo, 'team/elaine-old'); write(repo, 'agent/team/tools/newtool.py'); commit(repo)
    g(repo, 'switch', '-q', 'evidence-pipeline')
    P = json.loads(json.dumps(POLICY)); P['paths'].insert(0, ['agent/team/tools/newtool.py', 'elaine'])
    write(repo, co.POLICY_PATH, json.dumps(P)); commit(repo, 'policy update')
    args = ['--mode', 'member', '--member', 'elaine', '--base', 'evidence-pipeline', '--head', 'team/elaine-old']
    assert run(repo, *args, '--policy-ref', 'evidence-pipeline') == co.OK                 # current base policy
    mb = g(repo, 'merge-base', 'evidence-pipeline', 'team/elaine-old')
    assert run(repo, *args, '--policy-ref', mb) == co.VIOLATION                           # the stale merge-base policy


def test_integrator_adds_starters_but_cannot_modify_member_files(repo):
    branch(repo, 'team/shared-dec09-v1')
    write(repo, 'agent/team/tools/timeline.py'); write(repo, 'agent/team/runner.py', 'v2\n'); commit(repo)
    base = ['--base', 'evidence-pipeline', '--head', 'HEAD', '--branch', 'team/shared-dec09-v1']
    assert run(repo, '--mode', 'integrator', '--member', 'yitong', *base) == co.OK       # bootstrap starters
    assert run(repo, '--mode', 'integrator', '--member', 'nate', *base) == co.VIOLATION   # no integrator role
    g(repo, 'switch', '-q', 'evidence-pipeline'); g(repo, 'merge', '-q', 'team/shared-dec09-v1')
    branch(repo, 'team/shared-fix'); write(repo, 'agent/team/tools/timeline.py', 'edit\n'); commit(repo)
    assert run(repo, '--mode', 'integrator', '--member', 'yitong', '--base', 'evidence-pipeline', '--head', 'HEAD') == co.VIOLATION


def test_on_behalf_paths_and_trailer(repo):
    write(repo, 'agent/team/tools/timeline.py'); commit(repo, 'starter')
    branch(repo, 'team/shared-patch'); write(repo, 'agent/team/tools/timeline.py', 'patched\n')
    g(repo, 'add', '-A')
    staged = ['--staged', '--mode', 'on-behalf', '--member', 'yitong', '--on-behalf', 'nate']
    assert run(repo, *staged, '--paths', 'agent/team/tools/timeline.py', '--policy-ref', 'evidence-pipeline') == co.OK
    assert run(repo, *staged, '--paths', 'other.py', '--policy-ref', 'evidence-pipeline') == co.VIOLATION
    g(repo, 'commit', '-q', '-m', 'patch', '-m', 'Co-authored-by: Nate <123+natelogin@users.noreply.github.com>')
    head = ['--mode', 'on-behalf', '--member', 'yitong', '--on-behalf', 'nate', '--paths', 'agent/team/tools/timeline.py',
            '--base', 'evidence-pipeline', '--head', 'HEAD', '--check-trailer']
    assert run(repo, *head, ids={'nate': 'natelogin'}) == co.OK
    assert run(repo, *head) == co.INCOMPLETE                                               # identities not configured
    # shared files are integrator-mode, never on-behalf
    write(repo, 'agent/team/runner.py', 'shared\n'); g(repo, 'add', '-A')
    assert run(repo, *staged, '--paths', 'agent/team/runner.py', '--policy-ref', 'evidence-pipeline') == co.VIOLATION


def test_unknown_prefix_spoofed_author_and_auto_member(repo):
    branch(repo, 'feature/x'); write(repo, 'agent/team/tools/timeline.py'); commit(repo)
    assert run(repo, '--mode', 'member', '--member', 'auto', '--base', 'evidence-pipeline', '--head', 'HEAD',
               '--branch', 'feature/x') == co.VIOLATION
    g(repo, 'switch', '-q', 'evidence-pipeline'); branch(repo, 'team/nate-dec09')
    write(repo, 'agent/team/tools/timeline.py'); commit(repo)
    args = ['--mode', 'member', '--member', 'auto', '--base', 'evidence-pipeline', '--head', 'HEAD', '--branch', 'team/nate-dec09']
    assert run(repo, *args, '--author', 'natelogin', ids={'nate': 'natelogin'}) == co.OK
    assert run(repo, *args, '--author', 'someoneelse', ids={'nate': 'natelogin'}) == co.VIOLATION
    assert run(repo, *args, '--author', 'natelogin') == co.INCOMPLETE                      # routing not configured


def test_policy_self_edit_and_missing_base_policy(repo):
    branch(repo, 'team/nate-p'); write(repo, co.POLICY_PATH, json.dumps(POLICY) + '\n'); commit(repo)
    assert run(repo, '--mode', 'member', '--member', 'nate', '--base', 'evidence-pipeline', '--head', 'HEAD') == co.VIOLATION
    g(repo, 'switch', '-q', 'evidence-pipeline'); g(repo, 'rm', '-q', co.POLICY_PATH); commit(repo, 'policy deleted')
    branch(repo, 'team/nate-q'); write(repo, 'agent/team/tools/timeline.py'); commit(repo)
    assert run(repo, '--mode', 'member', '--member', 'nate', '--base', 'evidence-pipeline', '--head', 'HEAD') == co.VIOLATION


def test_missing_history_and_empty_stage(repo):
    assert run(repo, '--mode', 'member', '--member', 'nate', '--base', 'nope', '--head', 'HEAD') == co.USAGE
    assert run(repo, '--staged', '--mode', 'member', '--member', 'nate', '--policy-ref', 'HEAD') == co.INCOMPLETE


def test_parse_name_status_z():
    raw = b'M\0a.py\0R100\0old.py\0new.py\0D\0gone.py\0'
    assert co.parse_name_status_z(raw) == [('M', 'a.py', 'a.py'), ('R', 'old.py', 'new.py'), ('D', 'gone.py', 'gone.py')]


# ------------------------------------------------------------------------------------------------ review v0.7 R10
def test_ci_on_behalf_route_auto_paths_and_trailers_on_every_commit(repo):
    write(repo, 'agent/team/tools/timeline.py'); commit(repo, 'starter')
    branch(repo, 'team/shared-onbehalf-nate-fix')
    write(repo, 'agent/team/tools/timeline.py', 'v2\n')
    g(repo, 'add', '-A'); g(repo, 'commit', '-q', '-m', 'patch 1', '-m', 'Co-authored-by: Nate <1+natelogin@users.noreply.github.com>')
    args = ['--mode', 'on-behalf', '--member', 'auto', '--on-behalf', 'auto', '--paths', 'auto', '--check-trailer',
            '--base', 'evidence-pipeline', '--head', 'HEAD', '--branch', 'team/shared-onbehalf-nate-fix']
    assert run(repo, *args, ids={'nate': 'natelogin'}) == co.OK
    write(repo, 'agent/team/tools/timeline.py', 'v3\n'); commit(repo, 'patch 2 without trailer')
    assert run(repo, *args, ids={'nate': 'natelogin'}) == co.VIOLATION                    # every commit needs it
    g(repo, 'reset', '-q', '--hard', 'HEAD~1')
    write(repo, 'agent/team/runner.py', 'shared\n')
    g(repo, 'add', '-A'); g(repo, 'commit', '-q', '-m', 'shared', '-m', 'Co-authored-by: Nate <1+natelogin@users.noreply.github.com>')
    assert run(repo, *args, ids={'nate': 'natelogin'}) == co.VIOLATION                    # shared file: not on-behalf


@pytest.mark.skipif(shutil.which('sh') is None, reason='sh not available')
def test_hook_handles_release_tags_and_branches(repo, tmp_path):
    shutil.copy(REPO / '.githooks' / 'pre-push', Path(repo) / 'pre-push')
    shutil.copy(REPO / 'tools' / 'check_ownership.py', Path(repo) / 'tools' / 'check_ownership.py')
    commit(repo, 'install hook and checker on the base branch')
    g(repo, 'remote', 'add', 'origin', str(repo)); g(repo, 'fetch', '-q', 'origin')
    head = g(repo, 'rev-parse', 'HEAD')

    def hook(member, line):
        g(repo, 'config', 'team.member', member)
        r = subprocess.run(['sh', 'pre-push'], cwd=str(repo), input=line + '\n', capture_output=True, text=True)
        return r.returncode
    assert hook('yitong', f'refs/tags/team-v1-descriptor {head} refs/tags/team-v1-descriptor {"0" * 40}') == 0
    assert hook('nate', f'refs/tags/team-v1-descriptor {head} refs/tags/team-v1-descriptor {"0" * 40}') == 1
    assert hook('yitong', f'refs/tags/random {head} refs/tags/random {"0" * 40}') == 1
    branch(repo, 'team/nate-x'); write(repo, 'agent/team/tools/timeline.py'); sha = commit(repo)
    assert hook('nate', f'refs/heads/team/nate-x {sha} refs/heads/team/nate-x {"0" * 40}') == 0
    write(repo, 'agent/team/runner.py', 'bad\n'); sha = commit(repo)
    assert hook('nate', f'refs/heads/team/nate-x {sha} refs/heads/team/nate-x {"0" * 40}') == 1
