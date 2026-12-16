#!/usr/bin/env python3
"""B-30 GITTAG_FALLBACK in a legacy child (core/parity_sitecustomize/sitecustomize.py): the check that the tree
exopipe.common.phase2_config was loaded from is the top of its own checkout reads the .git entries above the module and
never runs git (FINDING-20261216-V2-B30-CHILD-GIT-FORK-ENOMEM-REFUSES-SUBLST-STACK: the 08h 2026-12-12 64 MHz stack child,
holding its cubes, could not fork `git rev-parse --show-toplevel` - [Errno 12] Cannot allocate memory - and the unit refused).

  test_check_never_forks   a child whose every fork after production's own resolution fails with ENOMEM imports the module
                           with its commit, tries no fork and reaches no fallback site (the old check refused here); a
                           child whose own resolution cannot fork still refuses ('clv15')
  test_git_env_refuses     GIT_DIR in the child's environment: git read the repository named there, not the tree's - refused
  test_toplevel_rules      _gt_toplevel / _gt_gitdir_ok against git itself: a .git directory, a linked worktree's .git file,
                           a subdirectory; an empty .git directory and a .git file that names nothing refuse

Data-free (a scratch git repository; the child runs this checkout's phase2_config). The copy-inside-another-repository and
GIT_DIR-pointing-nowhere cases stay in tests/test_core_v2.py test_item7g_gittag_fallback_child (cluster suite).
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BOOT = os.path.join(REPO, 'exopipe', 'phase3', 'core', 'parity_sitecustomize')
K = 'fallbacks.GITTAG_FALLBACK'

CHILD = """
import errno, os, subprocess, sys
sys.path.insert(0, %r)
MODE = %r
_failed, _armed = [0], [False]
_Popen = subprocess.Popen


class NoFork(_Popen):
    # 'after': every fork after production's own resolution (git rev-parse --short HEAD) fails as a fork of a large
    # process does; 'git': every git fork fails, production's own too
    def __init__(self, *a, **k):
        argv = a[0] if a else k.get('args')
        git = isinstance(argv, (list, tuple)) and len(argv) > 0 and os.path.basename(str(argv[0])) == 'git'
        if _armed[0] or (MODE == 'git' and git):
            _failed[0] += 1
            raise OSError(errno.ENOMEM, 'Cannot allocate memory')
        if git and 'rev-parse' in argv and '--short' in argv:
            _armed[0] = True
        super(NoFork, self).__init__(*a, **k)


subprocess.Popen = NoFork
try:
    from exopipe.common import phase2_config
    print('GITTAG', phase2_config.PIPELINE_GITTAG, 'resolved', _armed[0], 'failed forks', _failed[0])
except Exception as e:                  # swallowed, as a legacy script may: the parent reads the refusal from the output
    print('import failed:', type(e).__name__, e, 'failed forks', _failed[0])
"""

PROBE = """
import json, sys
import sitecustomize as s
print(json.dumps({p: list(s._gt_toplevel(p)) for p in sys.argv[1:]}))
"""


def _scratch():
    r = os.environ.get('EXOPIPE3_TEST_SCRATCH') or tempfile.gettempdir()
    os.makedirs(r, exist_ok=True)
    return tempfile.mkdtemp(prefix='test_b30_child_no_fork_', dir=r)


def _env(**extra):
    env = {k: v for k, v in os.environ.items()
           if k != 'PYTHONPATH' and not k.startswith('EXOPIPE3_') and not k.startswith('GIT_')}
    env.update(PYTHONPATH=BOOT, EXOPIPE3_FALLBACK_POLICY=json.dumps({K: 'refuse'}), **extra)
    return env


def _child(d, mode, **extra):
    script = os.path.join(d, f'child_{mode}.py')
    with open(script, 'w') as f:
        f.write(CHILD % (REPO, mode))
    p = subprocess.run([sys.executable, script], env=_env(**extra), stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                       universal_newlines=True, timeout=300)
    return p.returncode, p.stdout


def _git(*a, cwd=None):
    return subprocess.run(['git'] + list(a), cwd=cwd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                          universal_newlines=True).stdout.strip()


def test_check_never_forks():
    import re
    d = _scratch()
    try:
        # after production's own resolution (git rev-parse --short HEAD) the check tries no fork at all
        rc, out = _child(d, 'after')
        assert rc == 0 and re.search(r'^GITTAG [0-9a-f]{7,40} resolved True failed forks 0$', out, re.M), out[-1500:]
        assert 'FallbackRefused' not in out and 'Cannot allocate memory' not in out, out[-1500:]
        # when production's own git fork fails it keeps 'clv15' and the check refuses - the site is still reached
        rc, out = _child(d, 'git')
        assert 'import failed: FallbackRefused' in out and "GITTAG would be 'clv15'" in out, out[-1500:]
    finally:
        shutil.rmtree(d, ignore_errors=True)


def test_git_env_refuses():
    d = _scratch()
    try:
        gd = _git('rev-parse', '--absolute-git-dir', cwd=REPO)          # this checkout's own git directory: a hex commit
        rc, out = _child(d, 'after', GIT_DIR=gd)
        assert 'import failed: FallbackRefused' in out and 'GIT_DIR set in its environment' in out, out[-1500:]
        assert K in out, out[-1500:]
    finally:
        shutil.rmtree(d, ignore_errors=True)


def test_toplevel_rules():
    d = _scratch()
    try:
        a = os.path.join(d, 'a')
        os.makedirs(os.path.join(a, 'x', 'y'))
        _git('init', '-q', a)
        _git('-C', a, '-c', 'user.name=t', '-c', 'user.email=t@t', 'commit', '-q', '--allow-empty', '-m', 'a')
        w = os.path.join(d, 'w')
        _git('-C', a, 'worktree', 'add', '-q', w)                       # a linked worktree: .git is a file + commondir
        os.makedirs(os.path.join(w, 'sub'))
        bad = os.path.join(d, 'bad')                                    # an empty .git directory: not a git directory
        os.makedirs(os.path.join(bad, '.git'))
        os.makedirs(os.path.join(bad, 'x'))
        junk = os.path.join(d, 'junk')                                  # a .git file that names nothing
        os.makedirs(junk)
        with open(os.path.join(junk, '.git'), 'w') as f:
            f.write('not a gitfile\n')
        gone = os.path.join(d, 'gone')                                  # a .git file whose directory does not exist
        os.makedirs(gone)
        with open(os.path.join(gone, '.git'), 'w') as f:
            f.write('gitdir: ../no_such_dir\n')
        paths = [os.path.join(a, 'x', 'y'), a, os.path.join(w, 'sub'), w, os.path.join(bad, 'x'), junk, gone]
        p = subprocess.run([sys.executable, '-c', PROBE] + paths, env=_env(), stdout=subprocess.PIPE,
                           stderr=subprocess.PIPE, universal_newlines=True, timeout=120)
        assert p.returncode == 0, p.stderr[-1500:]
        got = json.loads(p.stdout.strip().splitlines()[-1])
        rp = os.path.realpath
        for path, top in ((os.path.join(a, 'x', 'y'), a), (a, a), (os.path.join(w, 'sub'), w), (w, w)):
            t, why = got[path]
            assert t and rp(t) == rp(top) and why == '', (path, t, why)
            assert rp(_git('-C', path, 'rev-parse', '--show-toplevel')) == rp(t), path    # git agrees
        for path, dot in ((os.path.join(bad, 'x'), os.path.join(bad, '.git')), (junk, os.path.join(junk, '.git')),
                          (gone, os.path.join(gone, '.git'))):
            t, why = got[path]
            assert t is None and why == f'{rp(dot)} is not a git directory', (path, t, why)
    finally:
        shutil.rmtree(d, ignore_errors=True)


TESTS = [test_check_never_forks, test_git_env_refuses, test_toplevel_rules]


def main():
    failed = 0
    for t in TESTS:
        try:
            t()
            print(f'PASS  {t.__name__}', flush=True)
        except Exception as e:                 # noqa: BLE001
            failed += 1
            import traceback
            traceback.print_exc()
            print(f'FAIL  {t.__name__}: {type(e).__name__}: {e}', flush=True)
    print(f'{len(TESTS) - failed}/{len(TESTS)} passed')
    return 1 if failed else 0


if __name__ == '__main__':
    sys.exit(main())
