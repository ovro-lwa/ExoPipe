#!/usr/bin/env python3
"""B-30 GITTAG_FALLBACK in a legacy child (core/parity_sitecustomize/sitecustomize.py): the check that the tree
exopipe.common.phase2_config was loaded from is the top of its own checkout reads the .git entries above the module and
never runs git (FINDING-20261216-V2-B30-CHILD-GIT-FORK-ENOMEM-REFUSES-SUBLST-STACK: the 08h 2026-12-12 64 MHz stack child,
holding its cubes, could not fork `git rev-parse --show-toplevel` - [Errno 12] Cannot allocate memory - and the unit refused).

  test_check_never_forks   a child whose every fork after production's own resolution fails with ENOMEM imports the module
                           with its commit, tries no fork and reaches no fallback site (the old check refused here); a
                           child whose own resolution cannot fork still refuses ('clv15')
  test_git_env_refuses     GIT_DIR in the child's environment: git read the repository named there, not the tree's - refused
  test_toplevel_rules      _gt_toplevel / _gt_commit against git itself (see its docstring); a broken HEAD inside an outer
                           checkout, core.bare and a core.worktree elsewhere refuse
  test_gittag_must_be_the_checkouts_head_commit
                           a GITTAG that is not the commit its checkout's HEAD names refuses
  test_step_resolves_tags  the step process (core/record.check_code_identity) exports EXOPIPE3_GITTAG_TREES: the tag of each
                           code tree that names its commit, byte for byte `git rev-parse --short HEAD` there; a git that does
                           not answer is asked again (GIT_ATTEMPTS)
  test_child_takes_step_tag
                           FINDING-20261221-V2-CHILD-GITTAG-REV-PARSE-TIMEOUT-ON-PRODUCTION-TREE: a child whose own `git
                           rev-parse` times out (production keeps 'clv15') stamps the step's tag of its tree when that tag is
                           the commit its checkout's HEAD names; no tag, a tag of another tree, a stale or wrong tag, a tree
                           that is not the top of its checkout, GIT_DIR, or a module that resolved a (wrong) commit of its
                           own still refuse; under 'fallback' the module keeps 'clv15', counted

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


def _guard(name):                       # a fork that bypasses subprocess fails the same way once armed
    real = getattr(os, name, None)
    if real is None:
        return

    def w(*a, **k):
        if _armed[0]:
            _failed[0] += 1
            raise OSError(errno.ENOMEM, 'Cannot allocate memory')
        return real(*a, **k)
    setattr(os, name, w)


for _name in ('fork', 'forkpty', 'system', 'popen', 'posix_spawn', 'posix_spawnp', 'spawnv', 'spawnve', 'spawnvp',
              'spawnvpe', 'spawnl', 'spawnle', 'spawnlp', 'spawnlpe'):
    _guard(_name)
try:
    from exopipe.common import phase2_config
    print('GITTAG', phase2_config.PIPELINE_GITTAG, 'resolved', _armed[0], 'failed forks', _failed[0])
except Exception as e:                  # swallowed, as a legacy script may: the parent reads the refusal from the output
    print('import failed:', type(e).__name__, e, 'failed forks', _failed[0])
"""

PROBE = """
import json, os, sys, types
import sitecustomize as s
out = {}
for p in sys.argv[1:]:
    top, why, gd, common = s._gt_toplevel(p)
    out[p] = [top, why, s._gt_commit(gd, common) if gd else None]
print(json.dumps(out))
"""

PROBLEM = """
import json, sys, types
import sitecustomize as s
f, tags = sys.argv[1], sys.argv[2:]
print(json.dumps({g: s._gt_problem(types.SimpleNamespace(PIPELINE_GITTAG=g, __file__=f)) for g in tags}))
"""


def _scratch():
    r = os.environ.get('EXOPIPE3_TEST_SCRATCH') or tempfile.gettempdir()
    os.makedirs(r, exist_ok=True)
    return tempfile.mkdtemp(prefix='test_b30_child_no_fork_', dir=r)


def _env(**extra):
    env = {k: v for k, v in os.environ.items()
           if k != 'PYTHONPATH' and not k.startswith('EXOPIPE3_') and not k.startswith('GIT_')}
    env.update(PYTHONPATH=BOOT, EXOPIPE3_FALLBACK_POLICY=json.dumps({K: 'refuse'}))
    env.update(extra)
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


def _repo(path, commit=True):
    os.makedirs(path, exist_ok=True)
    _git('init', '-q', path)
    if commit:
        _git('-C', path, '-c', 'user.name=t', '-c', 'user.email=t@t', 'commit', '-q', '--allow-empty', '-m', 'c')
    return path


def _probe(code, args, **extra):
    p = subprocess.run([sys.executable, '-c', code] + list(args), env=_env(**extra), stdout=subprocess.PIPE,
                       stderr=subprocess.PIPE, universal_newlines=True, timeout=120)
    assert p.returncode == 0, p.stderr[-1500:]
    return json.loads(p.stdout.strip().splitlines()[-1])


def test_toplevel_rules():
    """_gt_toplevel / _gt_commit against git itself. Found as git finds them: a .git directory (HEAD on a loose ref, then on
    a packed one), a subdirectory, a linked worktree (.git file + commondir), a detached HEAD, a symbolic-link start path, a
    relative gitdir, a linked worktree of a repository whose config sets core.bare or core.worktree (git applies neither
    to it), a non-ASCII config read by a child under the C locale. Refused (git would look further up, or would not call the directory the top): an empty .git
    directory, a .git file naming nothing or a missing directory, a .git directory with a 0-byte or junk HEAD inside an
    outer checkout (review of PR 253: production stamps the OUTER commit there), core.bare, a core.worktree elsewhere."""
    d = _scratch()
    try:
        rp = os.path.realpath
        a = _repo(os.path.join(d, 'a'))
        os.makedirs(os.path.join(a, 'x', 'y'))
        w = os.path.join(d, 'w')
        _git('-C', a, 'worktree', 'add', '-q', w)                       # a linked worktree: .git is a file + commondir
        os.makedirs(os.path.join(w, 'sub'))
        det = os.path.join(d, 'det')
        _git('-C', a, 'worktree', 'add', '-q', '--detach', det)         # a detached HEAD (as jobs/_code/<sha>)
        packed = _repo(os.path.join(d, 'packed'))
        _git('-C', packed, 'pack-refs', '--all')                        # the branch only in packed-refs
        assert not os.path.exists(os.path.join(packed, '.git', 'refs', 'heads', 'master')) and \
            not os.path.exists(os.path.join(packed, '.git', 'refs', 'heads', 'main'))
        link = os.path.join(d, 'link')
        os.symlink(os.path.join(a, 'x'), link)                          # a start path through a symbolic link
        rel = os.path.join(d, 'rel')                                    # a relative gitdir to a's git directory
        os.makedirs(rel)
        with open(os.path.join(rel, '.git'), 'w') as f:
            f.write('gitdir: ../a/.git\n')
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
        outer = _repo(os.path.join(d, 'outer'))                         # copies with a broken HEAD inside a checkout
        heads = {}
        for name, head in (('empty_head', ''), ('junk_head', 'garbage\n')):
            inner = _repo(os.path.join(outer, name))
            with open(os.path.join(inner, '.git', 'HEAD'), 'w') as f:
                f.write(head)
            os.makedirs(os.path.join(inner, 'x'))
            heads[name] = inner
            # what production would stamp there: git skips the inner .git and reads the OUTER checkout
            assert rp(_git('-C', os.path.join(inner, 'x'), 'rev-parse', '--show-toplevel')) == rp(outer), name
        bare = _repo(os.path.join(d, 'bare'))
        bare_w = os.path.join(d, 'bare_w')                              # linked worktrees ignore the common core.bare ...
        _git('-C', bare, 'worktree', 'add', '-q', '--detach', bare_w)
        _git('-C', bare, 'config', 'core.bare', 'true')
        away = _repo(os.path.join(d, 'away'))
        away_w = os.path.join(d, 'away_w')                              # ... and the common core.worktree (review round 2)
        _git('-C', away, 'worktree', 'add', '-q', '--detach', away_w)
        _git('-C', away, 'config', 'core.worktree', os.path.join(d, 'elsewhere'))
        uni = _repo(os.path.join(d, 'uni'))                             # a non-ASCII config, read by a child under C
        _git('-C', uni, 'config', 'user.name', '\u00dcn\u00efc\u00f8d\u00e9')
        _git('-C', uni, '-c', 'user.email=t@t', 'commit', '-q', '--allow-empty', '-m', 'c2')
        _git('-C', uni, 'pack-refs', '--all')
        home = _repo(os.path.join(d, 'home'))
        _git('-C', home, 'config', 'core.worktree', home)               # core.worktree naming the directory itself
        found = [(os.path.join(a, 'x', 'y'), a), (a, a), (os.path.join(w, 'sub'), w), (w, w), (det, det),
                 (packed, packed), (link, a), (rel, rel), (home, home), (bare_w, bare_w), (away_w, away_w), (uni, uni)]
        refused = [(os.path.join(bad, 'x'), f'{rp(os.path.join(bad, ".git"))} is not a git directory'),
                   (junk, f'{rp(os.path.join(junk, ".git"))} is not a git directory'),
                   (gone, f'{rp(os.path.join(gone, ".git"))} is not a git directory'),
                   (os.path.join(heads['empty_head'], 'x'),
                    f'{rp(os.path.join(heads["empty_head"], ".git"))} is not a git directory'),
                   (os.path.join(heads['junk_head'], 'x'),
                    f'{rp(os.path.join(heads["junk_head"], ".git"))} is not a git directory'),
                   (bare, f'{rp(os.path.join(bare, ".git"))} is a bare repository (core.bare)'),
                   (away, f'sets core.worktree {os.path.join(d, "elsewhere")}: its work tree is not {rp(away)}')]
        got = _probe(PROBE, [p for p, _ in found] + [p for p, _ in refused], LC_ALL='C', LANG='C')
        for path, top in found:
            t, why, commit = got[path]
            assert t and rp(t) == rp(top) and why == '', (path, t, why)
            if path != rel:                     # git itself: the same top and the commit its HEAD names
                assert rp(_git('-C', path, 'rev-parse', '--show-toplevel')) == rp(t), path
            assert commit == _git('-C', top, 'rev-parse', 'HEAD'), (path, commit)
        for path, why_end in refused:
            t, why, commit = got[path]
            assert t is None and commit is None and why.endswith(why_end), (path, t, why)
    finally:
        shutil.rmtree(d, ignore_errors=True)


def test_gittag_must_be_the_checkouts_head_commit():
    """_gt_problem on a module of a checkout: its HEAD commit (short or full) passes; any other commit refuses, naming the
    commit HEAD names; a copy of the module inside the checkout (a's commit is the one production would stamp) refuses; a
    module whose checkout HEAD cannot be read refuses."""
    d = _scratch()
    try:
        a = _repo(os.path.join(d, 'a'))
        os.makedirs(os.path.join(a, 'exopipe', 'common'))
        f = os.path.join(a, 'exopipe', 'common', 'phase2_config.py')
        open(f, 'w').close()
        full = _git('-C', a, 'rev-parse', 'HEAD')
        short = _git('-C', a, 'rev-parse', '--short', 'HEAD')
        other = ('0' if full[0] != '0' else '1') + full[1:8]
        got = _probe(PROBLEM, [f, short, full, other])
        assert got[short] == '' and got[full] == '', got
        assert f'is not the commit {full[:12]} that the HEAD of its code tree' in got[other], got[other]
        nested = os.path.join(a, 'nested', 'exopipe', 'common')        # a copy inside the checkout: a's commit, not its own
        os.makedirs(nested)
        nf = os.path.join(nested, 'phase2_config.py')
        open(nf, 'w').close()
        got = _probe(PROBLEM, [nf, short])
        assert 'is the commit of the checkout' in got[short] and '(a copy inside another repository)' in got[short], got
        ref = _git('-C', a, 'symbolic-ref', 'HEAD')                     # the branch file vanishes: no commit to compare
        os.remove(os.path.join(a, '.git', *ref.split('/')))
        got = _probe(PROBLEM, [f, short])
        assert 'names no commit that can be read' in got[short], got
    finally:
        shutil.rmtree(d, ignore_errors=True)


# a child of a step: production's phase2_config from the code tree TREE, its own `git rev-parse` failing as MODE says -
# 'sleep': a git on PATH that never answers (production's 10 s timeout, for real); 'raise': subprocess raises the timeout at
# once; 'wrong': git answers a commit that is not the tree's; 'none': git as it is
STEP_CHILD = """
import os, subprocess, sys
sys.path.insert(0, %r)
MODE = %r
_run = subprocess.run


def run(*a, **k):
    argv = a[0] if a else k.get('args')
    if isinstance(argv, (list, tuple)) and argv and os.path.basename(str(argv[0])) == 'git':
        if MODE == 'raise':
            raise subprocess.TimeoutExpired(argv, k.get('timeout'))
        if MODE == 'wrong':
            return subprocess.CompletedProcess(argv, 0, '0123abcd\\n', '')
    return _run(*a, **k)


subprocess.run = run
try:
    from exopipe.common.phase2_config import PIPELINE_GITTAG
    from exopipe.common import phase2_config
    print('GITTAG', PIPELINE_GITTAG, phase2_config.PIPELINE_GITTAG)
except Exception as e:                  # swallowed, as a legacy script may: the parent reads the refusal from the output
    print('import failed:', type(e).__name__, e)
import json
fb = sys.modules.get('exopipe.phase3.core.fallback')           # the site's counts in this process (B-30)
print('COUNTS', json.dumps(dict(fb.COUNTS) if fb else {}))
"""

STEP_TAG = """
import json, sys, types
import sitecustomize as s
print(json.dumps([s._GT_TAGS_ENV, s._gt_step_tag(types.SimpleNamespace(PIPELINE_GITTAG='clv15'))]))
"""


def _code_tree(path):
    """A checkout of its own holding production's phase2_config (byte-identical in the branch) and pipeline_config."""
    os.makedirs(os.path.join(path, 'exopipe', 'common'))
    for f in (('exopipe', '__init__.py'), ('exopipe', 'common', '__init__.py')):
        open(os.path.join(path, *f), 'w').close()
    for f in ('phase2_config.py', 'pipeline_config.py'):
        shutil.copy(os.path.join(REPO, 'exopipe', 'common', f), os.path.join(path, 'exopipe', 'common', f))
    _git('init', '-q', path)
    _git('-C', path, 'add', '-A')
    _git('-C', path, '-c', 'user.name=t', '-c', 'user.email=t@t', 'commit', '-q', '-m', 'code')
    return path


def _step_child(d, tree, mode, **extra):
    script = os.path.join(d, 'step_child.py')
    with open(script, 'w') as f:
        f.write(STEP_CHILD % (tree, mode))
    p = subprocess.run([sys.executable, script], env=_env(**extra), stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                       universal_newlines=True, timeout=300)
    return p.returncode, p.stdout


def _fake_git(d, body):
    """A directory holding a `git` that runs ``body`` (sh), for PATH."""
    b = os.path.join(d, 'fakegit_%d' % len(os.listdir(d)))
    os.makedirs(b)
    with open(os.path.join(b, 'git'), 'w') as f:
        f.write('#!/bin/sh\n' + body + '\n')
    os.chmod(os.path.join(b, 'git'), 0o755)
    return b


def _record():
    if REPO not in sys.path:
        sys.path.insert(0, REPO)
    from exopipe.phase3.core import record
    return record


def test_step_resolves_tags():
    from unittest import mock
    record = _record()
    from exopipe.phase3.config import CFG
    from exopipe.phase3.core import fallback
    d = _scratch()
    keep = os.environ.get(record.GITTAG_TREES_ENV)
    try:
        tree = _code_tree(os.path.join(d, 'tree'))
        plain = os.path.join(d, 'plain')                                # not a checkout
        os.makedirs(plain)
        short = _git('-C', os.path.join(tree, 'exopipe', 'common'), 'rev-parse', '--short', 'HEAD')    # production's call
        pkg = os.path.realpath(REPO)
        os.environ[record.GITTAG_TREES_ENV] = json.dumps({'/inherited/tree': 'abcdef1'})
        with mock.patch.object(CFG.site, 'LEGACY_CODE_ROOTS', [tree, os.path.join(d, 'absent')]):
            record.check_code_identity()
            tags = json.loads(os.environ[record.GITTAG_TREES_ENV])
            assert tags == {pkg: _git('-C', REPO, 'rev-parse', '--short', 'HEAD'), os.path.realpath(tree): short}, tags
        with mock.patch.object(CFG.site, 'LEGACY_CODE_ROOTS', [tree, plain]):
            try:
                record.check_code_identity()
                raise AssertionError('a tree that is not a checkout must refuse')
            except fallback.FallbackRefused as e:
                assert plain in str(e), str(e)
            tags = json.loads(os.environ[record.GITTAG_TREES_ENV])     # set before the site refuses; no tag for plain
            assert sorted(tags) == sorted([pkg, os.path.realpath(tree)]), tags
        real_tag = record.tree_tag

        def stub(root):                                                 # the package tree's git fails, the others answer
            return ('', 'git rev-parse failed (stub)') if os.path.realpath(root) == pkg else real_tag(root)
        with mock.patch.object(CFG.site, 'LEGACY_CODE_ROOTS', [tree]), mock.patch.object(record, 'tree_tag', stub):
            try:
                record.check_code_identity()
                raise AssertionError('the package tree names no commit: must refuse')
            except fallback.FallbackRefused as e:
                assert 'git rev-parse failed (stub)' in str(e), str(e)
            tags = json.loads(os.environ[record.GITTAG_TREES_ENV])     # the package tree passes no tag
            assert tags == {os.path.realpath(tree): short}, tags
        with mock.patch.object(CFG.site, 'LEGACY_CODE_ROOTS', [tree]), \
                mock.patch.object(record, 'tree_tag', lambda root: ('', 'git rev-parse failed (stub)')):
            try:
                record.check_code_identity()
                raise AssertionError('no tree names its commit: must refuse')
            except fallback.FallbackRefused:
                pass
            assert record.GITTAG_TREES_ENV not in os.environ, os.environ.get(record.GITTAG_TREES_ENV)   # none inherited
        # a git that does not answer is asked again; an answer is final
        real = shutil.which('git')
        n = os.path.join(d, 'calls')
        once = _fake_git(d, f'echo x >> {n}\n[ $(wc -l < {n}) -ge 2 ] || exec sleep 30\nexec {real} "$@"')
        never = _fake_git(d, f'echo x >> {n}\nexec sleep 30')
        with mock.patch.object(record, 'GIT_TIMEOUT_S', 2), mock.patch.object(record, 'GIT_RETRY_PAUSE_S', 0), \
                mock.patch.dict(os.environ, {'PATH': once + os.pathsep + os.environ['PATH']}):
            assert record.tree_tag(tree) == (short, ''), record.tree_tag(tree)
            assert open(n).read().count('x') == 2
        os.remove(n)
        with mock.patch.object(record, 'GIT_TIMEOUT_S', 2), mock.patch.object(record, 'GIT_RETRY_PAUSE_S', 0), \
                mock.patch.dict(os.environ, {'PATH': never + os.pathsep + os.environ['PATH']}):
            tag, why = record.tree_tag(tree)
            assert tag == '' and 'git rev-parse failed' in why and f'{record.GIT_ATTEMPTS} attempts' in why, why
            assert open(n).read().count('x') == record.GIT_ATTEMPTS == 3
        os.remove(n)
        bad = _fake_git(d, f'echo x >> {n}\necho "fatal: stub" >&2\nexit 128')
        with mock.patch.object(record, 'GIT_RETRY_PAUSE_S', 0), \
                mock.patch.dict(os.environ, {'PATH': bad + os.pathsep + os.environ['PATH']}):
            assert record.tree_tag(tree) == ('', 'git rev-parse failed (fatal: stub)'), record.tree_tag(tree)
            assert open(n).read().count('x') == 1
        assert record.GIT_TIMEOUT_S >= 60
        # the child's name of the variable is the step's
        got = _probe(STEP_TAG, [], **{record.GITTAG_TREES_ENV: json.dumps({'/x': 'abcdef1'})})
        assert got == [record.GITTAG_TREES_ENV, [None, '']], got
    finally:
        if keep is None:
            os.environ.pop(record.GITTAG_TREES_ENV, None)
        else:
            os.environ[record.GITTAG_TREES_ENV] = keep
        shutil.rmtree(d, ignore_errors=True)


def test_child_takes_step_tag():
    import re
    record = _record()
    E = record.GITTAG_TREES_ENV
    d = _scratch()
    try:
        tree = _code_tree(os.path.join(d, 'tree'))
        rt = os.path.realpath(tree)
        short = _git('-C', os.path.join(tree, 'exopipe', 'common'), 'rev-parse', '--short', 'HEAD')    # production's call
        tag, why = record.tree_tag(tree)                                # what the step process exports
        assert (tag, why) == (short, ''), (tag, why, short)
        good = json.dumps({rt: tag})
        ok = re.compile(r'^GITTAG %s %s$' % (short, short), re.M)
        note = "its own git rev-parse gave 'clv15'"

        def refused(out, *why):
            assert 'import failed: FallbackRefused' in out and "GITTAG would be 'clv15' in child process" in out, out[-1500:]
            for w in why:
                assert w in out, (w, out[-1500:])

        # the normal path: production resolves its own tag; no note, no site, nothing passed needed
        rc, out = _step_child(d, tree, 'none')
        assert rc == 0 and ok.search(out) and 'GITTAG:' not in out and 'COUNTS {}' in out, out[-1500:]
        # production's own git never answers (the real 10 s timeout): the step's tag, seen by both kinds of reader
        slow = _fake_git(d, 'exec sleep 30')
        rc, out = _step_child(d, tree, 'sleep', PATH=slow + os.pathsep + os.environ['PATH'], **{E: good})
        assert rc == 0 and ok.search(out) and note in out and 'COUNTS {}' in out, out[-1500:]
        rc, out = _step_child(d, tree, 'raise', **{E: good})
        assert rc == 0 and ok.search(out) and note in out, out[-1500:]
        link = os.path.join(d, 'link_to_tree')                          # imported through a symbolic link: the real tree
        os.symlink(tree, link)
        rc, out = _step_child(d, link, 'raise', **{E: good})
        assert rc == 0 and ok.search(out) and note in out and link + '/exopipe' in out, out[-1500:]
        # still refused: nothing passed, not a JSON object, no tag for this tree, a tag that is not a commit
        rc, out = _step_child(d, tree, 'raise')
        refused(out, f'the step process passed no tags ({E} unset)')
        for raw in ('not json', '[]'):
            rc, out = _step_child(d, tree, 'raise', **{E: raw})
            refused(out, f'{E} is not a JSON object')
        rc, out = _step_child(d, tree, 'raise', **{E: json.dumps({rt + '_other': tag})})
        refused(out, f'the step process passed no tag for {rt} ({E})')
        rc, out = _step_child(d, tree, 'raise', **{E: json.dumps({rt: 'clv15'})})
        refused(out, 'the tag the step process passed for it does not hold')
        # a tag of a commit HEAD no longer names (a commit made after the step resolved it), and a made-up one
        _git('-C', tree, '-c', 'user.name=t', '-c', 'user.email=t@t', 'commit', '-q', '--allow-empty', '-m', 'later')
        head = _git('-C', tree, 'rev-parse', 'HEAD')
        rc, out = _step_child(d, tree, 'raise', **{E: good})
        refused(out, 'the tag the step process passed for it does not hold', f'is not the commit {head[:12]}')
        other = ('0' if head[0] != '0' else '1') + head[1:8]
        rc, out = _step_child(d, tree, 'raise', **{E: json.dumps({rt: other})})
        refused(out, f'GITTAG {other} in child process', f'is not the commit {head[:12]}')
        good = json.dumps({rt: _git('-C', tree, 'rev-parse', '--short', 'HEAD')})
        # GIT_DIR in the environment: the tag is not checked against a repository git was told about
        rc, out = _step_child(d, tree, 'raise', GIT_DIR=os.path.join(tree, '.git'), **{E: good})
        refused(out, 'GIT_DIR set in its environment')
        # a copy inside another repository, passed the outer checkout's own HEAD tag: not the top of its own checkout
        outer = _repo(os.path.join(d, 'outer'))
        nested = os.path.join(outer, 'nested')
        shutil.copytree(os.path.join(tree, 'exopipe'), os.path.join(nested, 'exopipe'))
        otag = _git('-C', outer, 'rev-parse', '--short', 'HEAD')
        rc, out = _step_child(d, nested, 'raise', **{E: json.dumps({os.path.realpath(nested): otag})})
        refused(out, '(a copy inside another repository)')
        # the module resolved a commit of its own, a wrong one: refused, never replaced by the step's tag
        rc, out = _step_child(d, tree, 'wrong', **{E: good})
        assert 'import failed: FallbackRefused' in out and 'GITTAG 0123abcd in child process' in out, out[-1500:]
        # under 'fallback' (production's behavior, the parity file) the module keeps 'clv15' and the site counts it
        rc, out = _step_child(d, tree, 'raise', EXOPIPE3_FALLBACK_POLICY=json.dumps({K: 'fallback'}), **{E: good})
        assert rc == 0 and 'GITTAG clv15 clv15' in out and 'GITTAG:' not in out and 'COUNTS {"%s": 1}' % K in out, out[-1500:]
    finally:
        shutil.rmtree(d, ignore_errors=True)


TESTS = [test_check_never_forks, test_git_env_refuses, test_toplevel_rules, test_gittag_must_be_the_checkouts_head_commit,
         test_step_resolves_tags, test_child_takes_step_tag]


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
