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
  test_step_resolves_tags  the step process (core/record.check_code_identity) exports EXOPIPE3_GITTAG_TREES: its pid and
                           start time and the tag of each code tree that names its commit, byte for byte `git rev-parse
                           --short HEAD` there (core.abbrev 12 in the scratch tree), keyed by real path (a package imported
                           through a symbolic link); a git that does not answer is asked again (GIT_ATTEMPTS), within one
                           deadline for all trees, resolved concurrently, and every tree stuck returns at one end
                           (deadline + 2 * GIT_KILL_WAIT_S), not a grace each; a git that cannot be killed is left behind;
                           cli.main removes a value it inherited before anything else
  test_child_takes_step_tag
                           FINDING-20261221-V2-CHILD-GITTAG-REV-PARSE-TIMEOUT-ON-PRODUCTION-TREE: a child whose own `git
                           rev-parse` times out (production keeps 'clv15') stamps the step's tag of its tree, exactly as the
                           step's git printed it, when the step process is its ancestor and the tag abbreviates the commit
                           its checkout's HEAD names, and notes it in its fallback dump; no tag, a value of a process that
                           is not an ancestor, a tag of another tree, a stale, wrong, wrong-suffix or whole-id tag, a tree
                           that is not the top of its checkout, GIT_DIR / GIT_WORK_TREE / GIT_COMMON_DIR (any value), a
                           GIT_CEILING_DIRECTORIES / GIT_DISCOVERY_ACROSS_FILESYSTEM that git applies (which values: git's
                           own reading; one git ignores or reads as false is taken, and a child whose own git resolved
                           its commit is never refused for them), or a module that resolved a (wrong) commit of its own
                           still refuse; under 'fallback' the module keeps 'clv15', counted
  test_grandchild_takes_step_tag
                           the step's tag reaches a child two levels down - through `sh -c '...; true'` and in a 'spawn'
                           pool worker - and three (a pool under a shell), the first intermediate in a session of its own
                           (the walk follows parents, not process groups, and has no depth limit)
  test_filesystem_boundary as git, the checkout top is never looked for across a filesystem boundary: exopipe/common on a
                           device of its own (os.stat mocked; and a real tmpfs mount in a user namespace where the system
                           allows one) refuses, the step's tag passed or not
  test_code_roots_of_another_user
                           git refuses the code trees of another user; core/env.legacy names the site's to git: their commits are
                           read here and in a child, a tree that is not one of them is refused as before, and nothing is set for
                           a user who owns them all
  test_end_to_end          check_code_identity in the step process, then core.legacy.run, then the child: the child stamps
                           the step's tag and the call's result and unit record carry the note; with the tags removed the
                           call refuses

Data-free (a scratch git repository; the child runs this checkout's phase2_config). The copy-inside-another-repository and
GIT_DIR-pointing-nowhere cases stay in tests/test_core_v2.py test_item7g_gittag_fallback_child (cluster suite).
"""
import collections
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

# _gt_git_walk_env for each GIT_CEILING_DIRECTORIES value (argv[1], JSON), then each GIT_DISCOVERY_ACROSS_FILESYSTEM one
WALK = """
import json, os, sys
import sitecustomize as s
out = []
for k, vs in (('GIT_CEILING_DIRECTORIES', sys.argv[1]), ('GIT_DISCOVERY_ACROSS_FILESYSTEM', sys.argv[2])):
    out.append([])
    for v in json.loads(vs):
        os.environ[k] = v
        out[-1].append([v, [w.split('=')[0] for w in s._gt_git_walk_env()] == [k]])
    del os.environ[k]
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
print('PARENT', os.getppid())           # before the import: the parent is checked apart from the tag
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
    _git('-C', path, 'config', 'core.abbrev', '12')     # git's --short: 12 characters, not 7 (production's tree prints 8)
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


def _trees(record):
    """The trees of the step's exported value, after checking it names this process."""
    v = json.loads(os.environ[record.GITTAG_TREES_ENV])
    assert sorted(v) == ['pid', 'start', 'trees'] and v['pid'] == os.getpid(), v
    assert v['start'] and v['start'] == record.proc_start(os.getpid()), v
    return v['trees']


def test_step_resolves_tags():
    import threading
    import time
    from unittest import mock
    record = _record()
    from exopipe.common import phase2_config
    from exopipe.phase3.config import CFG
    from exopipe.phase3.core import fallback
    d = _scratch()
    try:
        with mock.patch.dict(os.environ):
            tree = _code_tree(os.path.join(d, 'tree'))
            plain = os.path.join(d, 'plain')                            # not a checkout
            os.makedirs(plain)
            short = _git('-C', os.path.join(tree, 'exopipe', 'common'), 'rev-parse', '--short', 'HEAD')  # production's
            assert len(short) == 12, short                              # core.abbrev 12
            assert record.tree_tag(tree) == (short, ''), record.tree_tag(tree)
            pkg = os.path.realpath(REPO)
            ptag = _git('-C', REPO, 'rev-parse', '--short', 'HEAD')
            os.environ[record.GITTAG_TREES_ENV] = json.dumps({'/inherited/tree': 'abcdef1'})
            with mock.patch.object(CFG.site, 'LEGACY_CODE_ROOTS', [tree, os.path.join(d, 'absent')]):
                record.check_code_identity()
                assert _trees(record) == {pkg: ptag, os.path.realpath(tree): short}, _trees(record)
            # the package and a legacy root imported through symbolic links: keyed by their real paths
            plink, tlink = os.path.join(d, 'pkg_link'), os.path.join(d, 'tree_link')
            os.symlink(REPO, plink)
            os.symlink(tree, tlink)
            with mock.patch.object(phase2_config, '__file__', os.path.join(plink, 'exopipe', 'common', 'phase2_config.py')), \
                    mock.patch.object(CFG.site, 'LEGACY_CODE_ROOTS', [tlink]):
                record.check_code_identity()
                assert _trees(record) == {pkg: ptag, os.path.realpath(tree): short}, _trees(record)
            with mock.patch.object(CFG.site, 'LEGACY_CODE_ROOTS', [tree, plain]):
                try:
                    record.check_code_identity()
                    raise AssertionError('a tree that is not a checkout must refuse')
                except fallback.FallbackRefused as e:
                    assert plain in str(e), str(e)
                assert sorted(_trees(record)) == sorted([pkg, os.path.realpath(tree)]), _trees(record)  # no tag for plain
            real_tag = record.tree_tag

            def stub(root, deadline=None):                              # the package tree's git fails, the others answer
                return ('', 'git rev-parse failed (stub)') if os.path.realpath(root) == pkg else real_tag(root, deadline)
            with mock.patch.object(CFG.site, 'LEGACY_CODE_ROOTS', [tree]), mock.patch.object(record, 'tree_tag', stub):
                try:
                    record.check_code_identity()
                    raise AssertionError('the package tree names no commit: must refuse')
                except fallback.FallbackRefused as e:
                    assert 'git rev-parse failed (stub)' in str(e), str(e)
                assert _trees(record) == {os.path.realpath(tree): short}, _trees(record)   # the package passes no tag
            with mock.patch.object(CFG.site, 'LEGACY_CODE_ROOTS', [tree]), \
                    mock.patch.object(record, 'tree_tag', lambda root, deadline=None: ('', 'git rev-parse failed (stub)')):
                try:
                    record.check_code_identity()
                    raise AssertionError('no tree names its commit: must refuse')
                except fallback.FallbackRefused:
                    pass
                assert record.GITTAG_TREES_ENV not in os.environ, os.environ.get(record.GITTAG_TREES_ENV)  # none inherited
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
            os.remove(n)
            assert record.GIT_TIMEOUT_S >= 60 and record.GIT_DEADLINE_S <= 120
            # one deadline: a git that never answers ends the attempts when the deadline passes, not after 3 timeouts
            with mock.patch.object(record, 'GIT_DEADLINE_S', 3), mock.patch.object(record, 'GIT_TIMEOUT_S', 60), \
                    mock.patch.dict(os.environ, {'PATH': never + os.pathsep + os.environ['PATH']}):
                t0 = time.monotonic()
                tag, why = record.tree_tag(tree)
                took = time.monotonic() - t0
                assert tag == '' and 'deadline 3 s' in why and took < 3 + record.GIT_KILL_WAIT_S + 2, (why, took)
                assert open(n).read().count('x') == 1, open(n).read()
            os.remove(n)
            # the trees resolved concurrently: four gits of 2 s each take about 2 s, not 8
            slow = _fake_git(d, f'sleep 2\nexec {real} "$@"')
            trees = [tree] + [_code_tree(os.path.join(d, f'tree{i}')) for i in range(3)]
            with mock.patch.dict(os.environ, {'PATH': slow + os.pathsep + os.environ['PATH']}):
                t0 = time.monotonic()
                got = record._tree_tags(trees)
                took = time.monotonic() - t0
            assert all(got[t][1] == '' and len(got[t][0]) == 12 for t in trees) and got[tree] == (short, ''), got
            assert took < 6, took
            # a resolution that has not ended by the deadline (its git in D state) is reported, never waited for
            hold = threading.Event()

            def stuck(root, deadline=None):
                if root == tree:
                    hold.wait(30)
                    return short, ''
                return real_tag(root, deadline)
            with mock.patch.object(record, 'tree_tag', stuck), mock.patch.object(record, 'GIT_DEADLINE_S', 2), \
                    mock.patch.object(record, 'GIT_KILL_WAIT_S', 0.5):
                t0 = time.monotonic()
                got = record._tree_tags(trees[:2])
                took = time.monotonic() - t0
            hold.set()
            assert got[tree] == ('', 'git rev-parse did not end within the 2 s deadline'), got
            assert got[trees[1]][1] == '' and took < 2 + 1 + 1.5, (got, took)
            # every tree stuck: the joins share one end, deadline + 2 * GIT_KILL_WAIT_S (4 trees: 6 s, not a grace each:
            # 2 + 4 * 4 = 18 s, nor 3 kill waits: 8 s), and wait until then for a killed git to end
            hold = threading.Event()

            def stuck_all(root, deadline=None):
                hold.wait(60)
                return short, ''
            with mock.patch.object(record, 'tree_tag', stuck_all), mock.patch.object(record, 'GIT_DEADLINE_S', 2), \
                    mock.patch.object(record, 'GIT_KILL_WAIT_S', 2):
                t0 = time.monotonic()
                got = record._tree_tags(trees)
                took = time.monotonic() - t0
            hold.set()
            assert len(trees) == 4 and got == {t: ('', 'git rev-parse did not end within the 2 s deadline') for t in trees}, got
            assert 2 + 2 * 2 - 0.1 < took < 2 + 2 * 2 + 1.5, took
            # a git that does not die when killed: the attempt fails after GIT_KILL_WAIT_S, and tree_tag returns
            import subprocess as sp
            calls = []

            class Unkillable(object):
                def __init__(self, argv, **k):
                    self.returncode = None

                def communicate(self, timeout=None):
                    calls.append(timeout)
                    raise sp.TimeoutExpired('git', timeout)

                def kill(self):
                    calls.append('kill')
            with mock.patch.object(sp, 'Popen', Unkillable), mock.patch.object(record, 'GIT_RETRY_PAUSE_S', 0), \
                    mock.patch.object(record, 'GIT_TIMEOUT_S', 7):
                tag, why = record.tree_tag(tree)
            assert tag == '' and f'{record.GIT_ATTEMPTS} attempts' in why, why
            assert calls == [7, 'kill', record.GIT_KILL_WAIT_S] * record.GIT_ATTEMPTS, calls
            # cli.main removes an inherited value before anything else: a step that skips the check (WRITES or PRODUCTS
            # False: drive, run, verify, notify, retention, status) passes none to its children
            import contextlib
            import io
            from exopipe.phase3 import cli
            os.environ[record.GITTAG_TREES_ENV] = record.code_tags_value({pkg: ptag})
            with contextlib.redirect_stdout(io.StringIO()):
                assert cli.main(['--help']) == 0
            assert record.GITTAG_TREES_ENV not in os.environ, os.environ.get(record.GITTAG_TREES_ENV)
            # the child's name of the variable is the step's
            got = _probe(STEP_TAG, [], **{record.GITTAG_TREES_ENV: json.dumps({'/x': 'abcdef1'})})
            assert got == [record.GITTAG_TREES_ENV, [None, '']], got
    finally:
        shutil.rmtree(d, ignore_errors=True)


def test_child_takes_step_tag():
    import re
    record = _record()
    from exopipe.phase3.core import fallback
    E = record.GITTAG_TREES_ENV
    d = _scratch()
    sib = None
    try:
        tree = _code_tree(os.path.join(d, 'tree'))
        rt = os.path.realpath(tree)
        full = _git('-C', tree, 'rev-parse', 'HEAD')
        short = _git('-C', os.path.join(tree, 'exopipe', 'common'), 'rev-parse', '--short', 'HEAD')    # production's call
        tag, why = record.tree_tag(tree)                                # what the step process exports
        assert (tag, why) == (short, '') and len(short) == 12, (tag, why, short)
        good = record.code_tags_value({rt: tag})                        # from this process, the child's parent
        ok = re.compile(r'^GITTAG %s %s$' % (short, short), re.M)        # exactly the step's 12 characters, both readers
        note = "its own git rev-parse gave 'clv15'"

        def refused(out, *why):
            assert 'import failed: FallbackRefused' in out and "GITTAG would be 'clv15' in child process" in out, out[-1500:]
            assert 'GITTAG:' not in out, out[-1500:]
            for w in why:
                assert w in out, (w, out[-1500:])

        # the normal path: production resolves its own tag; no note, no site, nothing passed needed
        rc, out = _step_child(d, tree, 'none')
        assert rc == 0 and ok.search(out) and 'GITTAG:' not in out and 'COUNTS {}' in out, out[-1500:]
        # production's own git never answers (the real 10 s timeout): the step's tag, seen by both kinds of reader
        slow = _fake_git(d, 'exec sleep 30')
        rc, out = _step_child(d, tree, 'sleep', PATH=slow + os.pathsep + os.environ['PATH'], **{E: good})
        assert rc == 0 and ok.search(out) and note in out and 'COUNTS {}' in out, out[-1500:]
        fb = os.path.join(d, 'fb_out.json')                             # the substitution is in the child's fallback dump
        rc, out = _step_child(d, tree, 'raise', EXOPIPE3_FALLBACK_OUT=fb, **{E: good})
        assert rc == 0 and ok.search(out) and note in out, out[-1500:]
        notes = []
        assert fallback.load(fb, notes=notes) == ({}, []), 'no count, no refusal'
        assert len(notes) == 1 and notes[0][0] == K and note in notes[0][1] and f'PIPELINE_GITTAG = {short},' in notes[0][1], \
            notes
        link = os.path.join(d, 'link_to_tree')                          # imported through a symbolic link: the real tree
        os.symlink(tree, link)
        rc, out = _step_child(d, link, 'raise', **{E: good})
        assert rc == 0 and ok.search(out) and note in out and link + '/exopipe' in out, out[-1500:]
        # still refused: nothing passed, not a value of the step process, no tag for this tree, a tag that is not a commit
        rc, out = _step_child(d, tree, 'raise')
        refused(out, f'the step process passed no tags ({E} unset)')
        for raw in ('not json', '[]', json.dumps({rt: tag})):           # the last: the trees alone, no process named
            rc, out = _step_child(d, tree, 'raise', **{E: raw})
            refused(out, f'{E} is not a JSON object naming a step process and its trees')
        rc, out = _step_child(d, tree, 'raise', **{E: json.dumps({'trees': {rt: tag}})})
        refused(out, f'{E} is not from a step process this child descends from: it names no process')
        # a process that is not an ancestor (a sibling of the child), and this process under another start time (a pid
        # that was reused)
        sib = subprocess.Popen(['sleep', '60'])
        val = json.dumps({'pid': sib.pid, 'start': record.proc_start(sib.pid), 'trees': {rt: tag}})
        rc, out = _step_child(d, tree, 'raise', **{E: val})
        refused(out, f'its process {sib.pid} is not an ancestor of child process')
        val = json.loads(good)
        val['start'] = str(int(val['start']) + 1)
        rc, out = _step_child(d, tree, 'raise', **{E: json.dumps(val)})
        refused(out, f'its process {os.getpid()} is an ancestor started at', 'another process with that pid')
        rc, out = _step_child(d, tree, 'raise', **{E: record.code_tags_value({rt + '_other': tag})})
        refused(out, f'the step process passed no tag for {rt} ({E})')
        rc, out = _step_child(d, tree, 'raise', **{E: record.code_tags_value({rt: 'clv15'})})
        refused(out, 'the tag the step process passed for it does not hold')
        # the whole commit id (git --short never prints it), and the right first 7 characters with the rest wrong
        rc, out = _step_child(d, tree, 'raise', **{E: record.code_tags_value({rt: full})})
        refused(out, f'GITTAG {full} passed to child process', 'is the whole commit id')
        wrong = short[:7] + ('0' if short[7] != '0' else '1') + short[8:]
        rc, out = _step_child(d, tree, 'raise', **{E: record.code_tags_value({rt: wrong})})
        refused(out, f'GITTAG {wrong} in child process', f'is not the commit {full[:12]}')
        # a tag of a commit HEAD no longer names (a commit made after the step resolved it), and a made-up one
        _git('-C', tree, '-c', 'user.name=t', '-c', 'user.email=t@t', 'commit', '-q', '--allow-empty', '-m', 'later')
        head = _git('-C', tree, 'rev-parse', 'HEAD')
        rc, out = _step_child(d, tree, 'raise', **{E: good})
        refused(out, 'the tag the step process passed for it does not hold', f'is not the commit {head[:12]}')
        other = ('0' if head[0] != '0' else '1') + head[1:8]
        rc, out = _step_child(d, tree, 'raise', **{E: record.code_tags_value({rt: other})})
        refused(out, f'GITTAG {other} in child process', f'is not the commit {head[:12]}')
        cur = _git('-C', tree, 'rev-parse', '--short', 'HEAD')
        good = record.code_tags_value({rt: cur})
        ok_cur = re.compile(r'^GITTAG %s %s$' % (cur, cur), re.M)
        # git told which repository to read (any value, an empty one too: git takes it, and fails): not checked against it
        for var, val in (('GIT_DIR', os.path.join(tree, '.git')), ('GIT_DIR', ''), ('GIT_WORK_TREE', ''),
                         ('GIT_COMMON_DIR', '')):
            rc, out = _step_child(d, tree, 'raise', **{var: val, E: good})
            refused(out, f'{var} set in its environment, so git read the repository named there')
        # git told how far up to look, with a value git applies: the child's own git may have failed for that reason, so
        # the step's tag is not taken; with a value git ignores or reads as false it is. Which values count is git's own
        # reading: a ceiling stops git's walk from exopipe/common below the tree (an absolute entry; git drops empty and
        # relative ones), and `git -c` reads a boolean as git reads GIT_DISCOVERY_ACROSS_FILESYSTEM (git_parse_maybe_bool;
        # a value it cannot read stops git, so it counts)
        common = os.path.join(rt, 'exopipe', 'common')
        ceil = ['', ':', 'relative/dir', rt, ':' + rt, 'relative/dir:' + rt, rt + '/', rt + '//']
        bools = ['1', 'true', 'YES', 'On', '2', '-1', '1k', '010', '0x1', 'bogus', '0x', '08', '0 ', ' false', '0\n', '0t',
                 '', '0', '00', '-0', '+0', '0x0', '0k', '0G', ' 0', '\t0', 'false', 'False', 'no', 'OFF']
        git_on = {}
        for v in ceil:
            git_on['C', v] = subprocess.run(['git', '-C', common, 'rev-parse', '--show-toplevel'], env=_env(
                GIT_CEILING_DIRECTORIES=v), stdout=subprocess.PIPE, stderr=subprocess.PIPE).returncode != 0
        for v in bools:
            p = subprocess.run(['git', '-c', 'probe.flag=' + v, 'config', '--bool', 'probe.flag'], stdout=subprocess.PIPE,
                               stderr=subprocess.PIPE, universal_newlines=True)
            git_on['D', v] = p.stdout.strip() != 'false'
        assert sorted(k[1] for k in git_on if k[0] == 'D' and not git_on[k]) == sorted(bools[16:]), git_on
        assert [v for v in ceil if git_on['C', v]] == ceil[3:], git_on
        got = _probe(WALK, [json.dumps(ceil), json.dumps(bools)])
        assert {('C', v): b for v, b in got[0]} == {k: b for k, b in git_on.items() if k[0] == 'C'}, (got, git_on)
        assert {('D', v): b for v, b in got[1]} == {k: b for k, b in git_on.items() if k[0] == 'D'}, (got, git_on)
        # the child, end to end: refused with a value git applies, the step's tag taken with one it does not
        for var, val in (('GIT_CEILING_DIRECTORIES', rt), ('GIT_DISCOVERY_ACROSS_FILESYSTEM', '1'),
                         ('GIT_DISCOVERY_ACROSS_FILESYSTEM', 'bogus')):
            rc, out = _step_child(d, tree, 'raise', **{var: val, E: good})
            refused(out, f'GITTAG {cur} passed to child process', f'{var}={val!r} set in its environment')
        for var, val in (('GIT_CEILING_DIRECTORIES', 'relative/dir'), ('GIT_DISCOVERY_ACROSS_FILESYSTEM', '0'),
                         ('GIT_DISCOVERY_ACROSS_FILESYSTEM', 'false'), ('GIT_DISCOVERY_ACROSS_FILESYSTEM', '')):
            rc, out = _step_child(d, tree, 'raise', **{var: val, E: good})
            assert rc == 0 and ok_cur.search(out) and note in out and 'COUNTS {}' in out, (var, val, out[-1500:])
        # a child whose own git resolved its commit with one set (a ceiling above the tree, discovery across filesystems
        # on): checked as git found it, never refused for the variable
        for var, val in (('GIT_CEILING_DIRECTORIES', os.path.dirname(rt)), ('GIT_DISCOVERY_ACROSS_FILESYSTEM', '1')):
            rc, out = _step_child(d, tree, 'none', **{var: val, E: good})
            assert rc == 0 and ok_cur.search(out) and 'GITTAG:' not in out and 'COUNTS {}' in out, (var, val, out[-1500:])
        # a copy inside another repository, passed the outer checkout's own HEAD tag: not the top of its own checkout
        outer = _repo(os.path.join(d, 'outer'))
        nested = os.path.join(outer, 'nested')
        shutil.copytree(os.path.join(tree, 'exopipe'), os.path.join(nested, 'exopipe'))
        otag = _git('-C', outer, 'rev-parse', '--short', 'HEAD')
        rc, out = _step_child(d, nested, 'raise', **{E: record.code_tags_value({os.path.realpath(nested): otag})})
        refused(out, '(a copy inside another repository)')
        # the module resolved a commit of its own, a wrong one: refused, never replaced by the step's tag
        rc, out = _step_child(d, tree, 'wrong', **{E: good})
        assert 'import failed: FallbackRefused' in out and 'GITTAG 0123abcd in child process' in out, out[-1500:]
        # under 'fallback' (production's behavior, the parity file) the module keeps 'clv15' and the site counts it
        rc, out = _step_child(d, tree, 'raise', EXOPIPE3_FALLBACK_POLICY=json.dumps({K: 'fallback'}), **{E: good})
        assert rc == 0 and 'GITTAG clv15 clv15' in out and 'GITTAG:' not in out and 'COUNTS {"%s": 1}' % K in out, out[-1500:]
    finally:
        if sib is not None:
            sib.kill()
            sib.wait()
        shutil.rmtree(d, ignore_errors=True)


# a worker of a 'spawn' pool, the step's grandchild (or further down): production's phase2_config from the code tree TREE,
# its own `git rev-parse` raising the timeout (subprocess is patched at the top level, which spawn runs again there)
SPAWN_CHILD = """
import multiprocessing, os, subprocess, sys
sys.path.insert(0, %r)
_run = subprocess.run


def run(*a, **k):
    argv = a[0] if a else k.get('args')
    if isinstance(argv, (list, tuple)) and argv and os.path.basename(str(argv[0])) == 'git':
        raise subprocess.TimeoutExpired(argv, k.get('timeout'))
    return _run(*a, **k)


subprocess.run = run


def work(_):
    try:
        from exopipe.common.phase2_config import PIPELINE_GITTAG
        from exopipe.common import phase2_config
        return os.getppid(), f'GITTAG {PIPELINE_GITTAG} {phase2_config.PIPELINE_GITTAG}'
    except Exception as e:              # returned, not raised: the refusal need not pickle
        return os.getppid(), f'import failed: {type(e).__name__} {e}'


if __name__ == '__main__':
    with multiprocessing.get_context('spawn').Pool(1) as pool:
        ppid, line = pool.map(work, [0])[0]
    print('POOL', os.getpid(), 'PARENT', os.getppid(), 'WORKER PARENT', ppid)
    print(line)
"""


def test_grandchild_takes_step_tag():
    """The step's tag reaches a child two levels down - through a shell that forks it (`sh -c '...; true'`) and in a
    worker of a 'spawn' pool - and three levels down (a pool worker under a shell), and the ancestor walk follows parents,
    not process groups: the first intermediate leads a session of its own (as a shell with job control makes it), so its
    process group is not the step's."""
    import re
    record = _record()
    E = record.GITTAG_TREES_ENV
    d = _scratch()
    try:
        tree = _code_tree(os.path.join(d, 'tree'))
        tag, why = record.tree_tag(tree)
        assert why == '' and len(tag) == 12, (tag, why)
        good = record.code_tags_value({os.path.realpath(tree): tag})
        ok = re.compile(r'^GITTAG %s %s$' % (tag, tag), re.M)
        note = "its own git rev-parse gave 'clv15'"

        def run(argv, **extra):
            p = subprocess.run(argv, env=_env(**extra), stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                               universal_newlines=True, timeout=300, start_new_session=True)
            return p.returncode, p.stdout
        script = os.path.join(d, 'step_child.py')
        with open(script, 'w') as f:
            f.write(STEP_CHILD % (tree, 'raise'))
        shell = ['sh', '-c', 'echo SHELL $$; "$0" "$1"; true', sys.executable, script]
        rc, out = run(shell, **{E: good})
        sh_pid = re.search(r'^SHELL (\d+)$', out, re.M)
        assert rc == 0 and sh_pid and f'PARENT {sh_pid.group(1)}\n' in out, out[-1500:]          # the shell's child
        assert int(sh_pid.group(1)) != os.getpid() and ok.search(out) and note in out and 'COUNTS {}' in out, out[-1500:]
        rc, out = run(shell)                                            # nothing passed: refused there too
        assert 'import failed: FallbackRefused' in out and 'the step process passed no tags' in out, out[-1500:]
        script = os.path.join(d, 'spawn_child.py')
        with open(script, 'w') as f:
            f.write(SPAWN_CHILD % tree)
        pool = re.compile(r'^POOL (\d+) PARENT (\d+) WORKER PARENT (\d+)$', re.M)
        rc, out = run([sys.executable, script], **{E: good})
        m = pool.search(out)
        assert rc == 0 and m and m.group(2) == str(os.getpid()) and m.group(3) == m.group(1), out[-1500:]  # pool's child
        assert ok.search(out) and note in out, out[-1500:]
        rc, out = run([sys.executable, script])
        assert 'import failed: FallbackRefused' in out and 'the step process passed no tags' in out, out[-1500:]
        # the note is written at once: a process that ends without a clean exit (a pool worker under load) still leaves it
        gone = os.path.join(d, 'ends_early.py')
        with open(gone, 'w') as f:
            f.write((SPAWN_CHILD % tree).split('def work(_):')[0] + 'import exopipe.common.phase2_config\nos._exit(7)\n')
        rc, out = run([sys.executable, gone], **{E: good})
        assert rc == 7 and note in out, (rc, out[-1500:])
        # three levels: the pool under a shell (the step, then the shell, then the pool, then the worker)
        shell = ['sh', '-c', 'echo SHELL $$; "$0" "$1"; true', sys.executable, script]
        rc, out = run(shell, **{E: good})
        sh_pid, m = re.search(r'^SHELL (\d+)$', out, re.M), pool.search(out)
        assert rc == 0 and sh_pid and m and m.group(2) == sh_pid.group(1) and m.group(3) == m.group(1), out[-1500:]
        assert ok.search(out) and note in out, out[-1500:]
    finally:
        shutil.rmtree(d, ignore_errors=True)


# _gt_toplevel with os.stat reporting the module's directory on a device of its own (a mount over exopipe/common)
BOUNDARY = """
import json, os, sys, types
import sitecustomize as s
f, tag, mounted = sys.argv[1], sys.argv[2], sys.argv[3]
_stat = os.stat


def stat(p, *a, **k):
    st = _stat(p, *a, **k)
    if mounted and os.path.realpath(p) == mounted:
        st = os.stat_result((st.st_mode, st.st_ino, st.st_dev + 1, st.st_nlink, st.st_uid, st.st_gid, st.st_size,
                             int(st.st_atime), int(st.st_mtime), int(st.st_ctime)))
    return st


os.stat = stat
m = types.SimpleNamespace(PIPELINE_GITTAG=tag, __file__=f)
print(json.dumps([s._gt_problem(m), s._gt_problem(types.SimpleNamespace(PIPELINE_GITTAG='clv15', __file__=f), tag)]))
"""


def test_filesystem_boundary():
    record = _record()
    d = _scratch()
    try:
        tree = _code_tree(os.path.join(d, 'tree'))
        common = os.path.realpath(os.path.join(tree, 'exopipe', 'common'))
        f = os.path.join(common, 'phase2_config.py')
        short = _git('-C', common, 'rev-parse', '--short', 'HEAD')
        assert _probe(BOUNDARY, [f, short, '']) == ['', ''], 'one filesystem: the tag holds'
        got = _probe(BOUNDARY, [f, short, common])
        want = f'no .git at or above {common} on its filesystem: {os.path.dirname(common)} is on another device'
        assert all(want in g for g in got), got
        # a real mount: a tmpfs over exopipe/common holding code in no commit (an unprivileged mount namespace, where the
        # system allows one: not every CI runner does)
        if subprocess.run(['unshare', '-r', '-m', 'true'], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode:
            print('  test_filesystem_boundary: no unprivileged mount namespace here; the tmpfs case did not run', flush=True)
            return
        script = os.path.join(d, 'step_child.py')
        with open(script, 'w') as fh:
            fh.write(STEP_CHILD % (tree, 'none'))
        saved = os.path.join(d, 'saved')
        shutil.copytree(common, saved)
        with open(os.path.join(saved, 'phase2_config.py'), 'a') as fh:
            fh.write('\nNOT_IN_ANY_COMMIT = 1\n')
        sh = 'mount -t tmpfs none "$1" && cp "$2"/*.py "$1"/ && { git -C "$1" rev-parse --short HEAD 2>&1; exec "$3" "$4"; }'
        p = subprocess.run(['unshare', '-r', '-m', 'sh', '-c', sh, 'sh', common, saved, sys.executable, script],
                           env=_env(**{record.GITTAG_TREES_ENV: record.code_tags_value({os.path.realpath(tree): short})}),
                           stdout=subprocess.PIPE, stderr=subprocess.STDOUT, universal_newlines=True, timeout=300)
        out = p.stdout
        assert 'Stopping at filesystem boundary' in out, out[-1500:]           # git itself
        assert 'import failed: FallbackRefused' in out and "GITTAG would be 'clv15'" in out, out[-1500:]
        assert 'on another device, and the checkout top is never looked for across that boundary' in out, out[-1500:]
        assert 'GITTAG:' not in out, out[-1500:]
    finally:
        shutil.rmtree(d, ignore_errors=True)


def test_end_to_end():
    import re
    import types
    from unittest import mock
    record = _record()
    from exopipe.phase3.config import CFG
    from exopipe.phase3.core import fallback, legacy
    d = _scratch()
    state = (list(fallback.EVENTS), collections.Counter(fallback.COUNTS), list(fallback.REFUSALS), list(fallback.NOTES))
    try:
        with mock.patch.dict(os.environ):
            for k in [k for k in os.environ if k.startswith(('EXOPIPE3_', 'GIT_'))]:
                del os.environ[k]
            tree = _code_tree(os.path.join(d, 'tree'))
            short = _git('-C', os.path.join(tree, 'exopipe', 'common'), 'rev-parse', '--short', 'HEAD')
            script = os.path.join(d, 'step_child.py')
            with open(script, 'w') as fh:
                fh.write(STEP_CHILD % (tree, 'raise'))
            log = os.path.join(d, 'child.log')
            with mock.patch.object(CFG.site, 'LEGACY_CODE_ROOTS', [tree]), \
                    mock.patch.object(CFG.site, 'PYTHON', {'default': sys.executable}):
                record.check_code_identity()
                unit = types.SimpleNamespace(meta={})
                res = legacy.run(script, log=log, unit=unit)
                out = open(log).read()
                assert res.rc == 0 and not res.refused and res.fallback_refusals == [], (res.reason, out[-1500:])
                assert re.search(r'^GITTAG %s %s$' % (short, short), out, re.M), out[-1500:]
                assert len(res.notes) == 1 and res.notes[0][0] == K and f'PIPELINE_GITTAG = {short},' in res.notes[0][1], \
                    res.notes
                assert unit.meta['legacy_calls'][-1]['notes'] == [list(res.notes[0])], unit.meta['legacy_calls']
                assert fallback.NOTES[-1] == res.notes[0], fallback.NOTES      # this process's state: a nested call's
                                                                                # notes go up with its own dump
                del os.environ[record.GITTAG_TREES_ENV]                  # a step that passes no tags: the child refuses
                res = legacy.run(script, log=log)
                assert res.refused and res.fallback_refusals and res.fallback_refusals[0][0] == K and not res.notes, \
                    (res.reason, res.notes)
                assert f'the step process passed no tags ({record.GITTAG_TREES_ENV} unset)' in res.reason, res.reason
    finally:
        fallback.EVENTS[:], fallback.REFUSALS[:], fallback.NOTES[:] = state[0], state[2], state[3]
        fallback.COUNTS.clear()
        fallback.COUNTS.update(state[1])
        shutil.rmtree(d, ignore_errors=True)


def test_code_roots_of_another_user():
    """GIT_TEST_ASSUME_DIFFERENT_OWNER: git treats every repository as another user's (its own test switch)"""
    code = ("import json, os, subprocess, sys; from exopipe.phase3.config import CFG; from exopipe.phase3.core import env, record; "
            "a, b, own = sys.argv[1:4]; CFG.site.LEGACY_CODE_ROOTS = [a, a + '_not_there']; me = os.geteuid(); "
            "os.geteuid = (lambda: me) if own == 'own' else (lambda: me + 1); before = record.tree_tag(a); env.legacy(); env.legacy(); "
            "child = subprocess.run(['git', '-C', a, 'rev-parse', '--short', 'HEAD'], stdout=subprocess.PIPE, universal_newlines=True); "
            "print(json.dumps([before, record.tree_tag(a), child.stdout.strip(), record.tree_tag(b)[1], "
            "{k: v for k, v in os.environ.items() if k.startswith(('GIT_CONFIG_COUNT', 'GIT_CONFIG_KEY_', 'GIT_CONFIG_VALUE_'))}]))")
    with tempfile.TemporaryDirectory(prefix='exopipe3_trust_') as d:
        d = os.path.realpath(d); tag = {}
        for name in ('code', 'other'):
            p = os.path.join(d, name)
            subprocess.run(['git', 'init', '-q', p], check=True)
            subprocess.run(['git', '-C', p, '-c', 'user.name=t', '-c', 'user.email=t@t', 'commit', '-q', '--allow-empty', '-m', name], check=True)
            tag[name] = subprocess.run(['git', '-C', p, 'rev-parse', '--short', 'HEAD'], stdout=subprocess.PIPE, universal_newlines=True,
                                       check=True).stdout.strip()
        os.symlink(os.path.join(d, 'code'), os.path.join(d, 'link'))
        base = {k: v for k, v in os.environ.items() if not k.startswith('GIT_')}
        base.update(PYTHONPATH=REPO, GIT_CONFIG_COUNT='1', GIT_CONFIG_KEY_0='core.abbrev', GIT_CONFIG_VALUE_0='7',
                    GIT_CONFIG_NOSYSTEM='1', GIT_CONFIG_GLOBAL=os.devnull)  # GitHub's machines name every folder safe in /etc/gitconfig

        def run(root, own):
            e = dict(base) if own == 'own' else dict(base, GIT_TEST_ASSUME_DIFFERENT_OWNER='1')
            r = subprocess.run([sys.executable, '-c', code, os.path.join(d, root), os.path.join(d, 'other'), own], cwd=d, env=e,
                               stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True)
            assert r.returncode == 0, r.stderr[-800:]
            return json.loads(r.stdout.splitlines()[-1])
        for root, named in (('code', ['code']), ('link', ['link', 'code'])):
            before, after, child, other, env = run(root, 'another')
            assert 'dubious ownership' in before[1] and child == tag['code'] and 'dubious ownership' in other, (before, child, other)
            assert after == [tag['code'], ''] or root == 'link', after
            assert env == dict({'GIT_CONFIG_COUNT': str(1 + len(named)), 'GIT_CONFIG_KEY_0': 'core.abbrev', 'GIT_CONFIG_VALUE_0': '7'},
                               **{f'GIT_CONFIG_KEY_{i + 1}': 'safe.directory' for i in range(len(named))},
                               **{f'GIT_CONFIG_VALUE_{i + 1}': os.path.join(d, x) for i, x in enumerate(named)}), env
        before, after, child, other, env = run('code', 'own')
        assert before == after == [tag['code'], ''] and other == '' and env['GIT_CONFIG_COUNT'] == '1' and len(env) == 3, (before, after, env)


TESTS = [test_check_never_forks, test_git_env_refuses, test_toplevel_rules, test_gittag_must_be_the_checkouts_head_commit,
         test_step_resolves_tags, test_child_takes_step_tag, test_grandchild_takes_step_tag, test_filesystem_boundary,
         test_code_roots_of_another_user, test_end_to_end]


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
