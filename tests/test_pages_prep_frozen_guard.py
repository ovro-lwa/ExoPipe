#!/usr/bin/env python3
"""The prep wrapper (lib/pages/wraps/prep_catalog.py) of the sub-LST pages under the REAL frozen-code guard.

FIX-20261218-V2-PAGES-SUBLST-PREP-WRAPPER-UNDER-FROZEN-GUARD: the 23h 2026-12-10 per-hour retry on v2 a267ba18, the first
production run of pages:sublst:epoch, refused at 23h:prep. code_env puts the frozen tree's guard
(exopipe_ops/sublst_frozen_guard/sitecustomize.py) first on the child's PYTHONPATH, and the guard refuses a main script
under a live code root (/lustre/gh/main/{clv15,exopipe_ops,exopipe}/), where a production job's code tree lives
(<exopipe_ops>/jobs/_code/<commit>). stage_prep now runs the wrapper from a byte-identical copy in a private temporary
directory on node-local disk (tier_sublst.launch_prep_wrapper / prep_wrapper_copy), the records naming the pinned file
(core.legacy.run's record_as).

The guard is the real one: tests/fixtures/sublst_frozen_guard_sitecustomize.py is a byte copy of
/lustre/gh/main/phase3/sublst/code_frozen/cumulative_20261217T114008Z/exopipe_ops/sublst_frozen_guard/sitecustomize.py
(sha1 d0b4ca3ee317710756eda80367727cfa77b985e6, the copy in every frozen tree and in exopipe_ops on 2026-12-18). The
test rewrites its live tuple to add this checkout (the test's own code location, standing in for the job's code tree)
and installs it in a fake frozen tree with a MANIFEST.sha256.

  test_guard_fixture     the fixture is the vendored guard (sha1); where production's guard is on this node, it is
                         byte-identical; the rewrite adds this checkout to the live roots and changes nothing else
  test_old_launch        the wrapper launched from the package path, as stage_prep did (common.lrun of PREP_WRAPPER
                         with code_env's variables): FrozenCodeRefusal, "the main script ... is LIVE code"; the stub
                         frozen script never runs
  test_new_launch        tier_sublst.launch_prep_wrapper: the guard is installed and checked the main script, the
                         wrapper runs the frozen script as __main__ with its own directory first on sys.path; the copy
                         is gone after; meta.prep_wrapper names the pinned file, its sha1 and the copy; meta.legacy_code
                         and this process's code fingerprint name the pinned file, never the copy (no 'missing'); the
                         guard still refuses an import from a live root in the copy's run; a refusal of the wrapper
                         (missing environment) also removes the copy; the result's fingerprint names the pinned file
                         too, with and without a unit; the log's ===== header and meta.legacy_calls name the pinned
                         file beside the deleted copy (review of PR 281)
  test_copy_refusals     prep_wrapper_copy REFUSES, launching nothing and removing its directory: a copy whose sha1
                         differs, a copy under a live code root, a copy on a filesystem not in LOCAL_FS (Lustre, NFS,
                         an unknown type: an allow-list); core.legacy.run's record_as REFUSES a target that is not a
                         byte-identical copy (no child started)
  test_sweep             sweep_prep_wrapper_copies: a directory whose owner (pid and start time) no longer runs is
                         removed unless a running process names it on its command line; one of a running owner, or
                         without a readable record, is left; prep_wrapper_copy records its own pid and start time
  test_fs_type           fs_type reads a mount point's octal escapes (\\040, \\011, \\012, \\134) back to their
                         characters, and takes the longest mount point above the path

Data-free. Path redirects (tempfile.tempdir, the site interpreter) are made by an autouse fixture under pytest and by
main() as a script, each asserting the scratch lies under TMPDIR; scratch removed at the end.
"""
import contextlib
import hashlib
import os
import shutil
import sys
import tempfile

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

from exopipe.phase3.core import legacy, record  # noqa: E402
from exopipe.phase3.lib.pages import common, tier_sublst as TS  # noqa: E402
from exopipe.phase3.lib.pages.wraps import prep_catalog as PC  # noqa: E402

GUARD_FIXTURE = os.path.join(REPO, 'tests', 'fixtures', 'sublst_frozen_guard_sitecustomize.py')
GUARD_SHA1 = 'd0b4ca3ee317710756eda80367727cfa77b985e6'
GUARD_PROD = '/lustre/gh/main/exopipe_ops/sublst_frozen_guard/sitecustomize.py'
LIVE_LINE = "_LIVE = tuple('/lustre/gh/main/%s/' % _n for _n in ('clv15', 'exopipe_ops', 'exopipe'))\n"
TMP = None          # the scratch directory (under TMPDIR), set by the redirects

# the frozen tree's sublst_pages_prep.py, stubbed: the catalog assignment and tie path the wrapper replaces, an import
# after the wrapper hands over (the guard is asked again), the guard's state, and an import from a live root on request
STUB_PREP = '''import os, sys
LST = os.environ.get('SUBLST_LST', ''); ARM, OUT = sys.argv[1], sys.argv[2]
SL = '/nowhere'; CAT = f'{SL}/compare_{LST}/new_{ARM}/catalog'; OLD = f'{SL}/compare_{LST}/old'
_RT = f'{SL}/compare_{LST}/new_{ARM}/tie/tie_members.csv'
import decimal  # noqa
G = [f for f in sys.meta_path if type(f).__name__ == 'FrozenCodeGuard']
print('STUB', __name__, os.path.basename(__file__), sys.argv[1:], CAT, _RT,
      sys.path[0] == os.path.dirname(os.path.abspath(__file__)), 'guards', len(G), [g.main_checked for g in G])
if os.environ.get('STUB_IMPORT_FROM'):
    sys.path.insert(0, os.environ['STUB_IMPORT_FROM'])
    import prep_catalog  # noqa
    print('STUB imported live code')
'''


def _under(p, root):
    p, root = os.path.realpath(p), os.path.realpath(root)
    return p == root or p.startswith(root.rstrip('/') + '/')


@contextlib.contextmanager
def redirects():
    """The scratch (under TMPDIR) and every path redirect of this file, restored on exit: tempfile.tempdir (the wrapper's
    copy and core.legacy.run's temporary files) and the site's 'default' interpreter (this one)."""
    global TMP
    base = tempfile.gettempdir()
    TMP = tempfile.mkdtemp(prefix='test_pages_prep_frozen_guard_')
    assert _under(TMP, base) and not _under(TMP, REPO), (TMP, base, REPO)
    site = common.CFG().site
    saved = (tempfile.tempdir, site.PYTHON)
    tmp = os.path.join(TMP, 'tmp')
    os.makedirs(tmp)
    tempfile.tempdir = tmp
    site.PYTHON = dict(site.PYTHON or {}, default=sys.executable)
    try:
        assert _under(tempfile.gettempdir(), base) and _under(tempfile.gettempdir(), TMP), tempfile.gettempdir()
        yield
    finally:
        tempfile.tempdir, site.PYTHON = saved
        shutil.rmtree(TMP, ignore_errors=True)
        TMP = None


try:
    import pytest
except ImportError:         # run as a script
    pytest = None
if pytest is not None:
    @pytest.fixture(autouse=True)
    def _redirects():
        with redirects():
            yield


def sha1(p):
    with open(p, 'rb') as f:
        return hashlib.sha1(f.read()).hexdigest()


def put(p, text):
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p, 'w') as f:
        f.write(text)


def guard_text():
    """The vendored guard with this checkout added to its live roots (the job's code tree stands under one)."""
    src = open(GUARD_FIXTURE).read()
    assert src.count(LIVE_LINE) == 1, 'the vendored guard\'s live tuple is not the one this test rewrites'
    live = os.path.realpath(REPO).rstrip('/') + '/'
    return src.replace(LIVE_LINE, LIVE_LINE.rstrip('\n') + f' + ({live!r},)\n'), live


def frozen_tree():
    """A fake frozen tree under TMP: MANIFEST.sha256, the rewritten guard, the stubbed sublst_pages_prep.py, a catalog
    directory with its tie table; returns (tree, script, env as code_env + stage_prep give it, out)."""
    tree = os.path.join(TMP, 'code_frozen', 'cumulative_test')
    script = os.path.join(tree, 'exopipe_ops', 'sublst_pages_prep.py')
    put(script, STUB_PREP)
    put(os.path.join(tree, 'exopipe_ops', 'sublst_frozen_guard', 'sitecustomize.py'), guard_text()[0])
    put(os.path.join(tree, 'MANIFEST.sha256'), f'{sha1(script)}  exopipe_ops/sublst_pages_prep.py\n')
    cat = os.path.join(TMP, 'catalog')
    put(os.path.join(cat, 'tie_members.csv'), 'tie\n')
    out = os.path.join(TMP, 'out', 'Run_SLST23B')
    os.makedirs(os.path.join(out, 'logs'))
    env = dict(SUBLST_CODE_ROOT=tree, PYTHONPATH=os.path.join(tree, 'exopipe_ops', 'sublst_frozen_guard'),
               SUBLST_LST='23h', EXOPIPE3_PAGES_CATALOG=cat, EXOPIPE3_PAGES_TIE=os.path.join(cat, 'tie_members.csv'),
               EXOPIPE3_PAGES_PREP_SHA1=PC.normalized_sha1(script, STUB_PREP))
    return tree, script, env, out


def unit():
    return record.UnitRecord(None, '23h:prep', {})


def copies_left():
    return [n for n in os.listdir(tempfile.gettempdir()) if n.startswith('exopipe3_pages_prep_wrapper_')]


def test_guard_fixture():
    assert sha1(GUARD_FIXTURE) == GUARD_SHA1, sha1(GUARD_FIXTURE)
    if os.path.isfile(GUARD_PROD):
        assert sha1(GUARD_PROD) == GUARD_SHA1, f'production\'s guard changed: {sha1(GUARD_PROD)} - vendor it again'
    text, live = guard_text()
    old = open(GUARD_FIXTURE).read()
    assert text != old and text.replace(f' + ({live!r},)', '') == old
    ns = {'__name__': 'guard_probe', '__file__': GUARD_FIXTURE}
    saved = os.environ.pop('SUBLST_CODE_ROOT', None)
    try:
        exec(compile(text.split('# chain to any other sitecustomize')[0], GUARD_FIXTURE, 'exec'), ns)
    finally:
        if saved is not None:
            os.environ['SUBLST_CODE_ROOT'] = saved
    assert ns['_LIVE'] == ('/lustre/gh/main/clv15/', '/lustre/gh/main/exopipe_ops/', '/lustre/gh/main/exopipe/', live)
    assert ns['_live'](TS.PREP_WRAPPER) and not ns['_live'](os.path.join(TMP, 'x.py'))


def test_old_launch():
    """The launch before the fix: the package's wrapper as the main script under the guard - refused."""
    tree, script, env, out = frozen_tree()
    u, log = unit(), os.path.join(out, 'logs', 'prep.log')
    res = common.lrun(u, TS.PREP_WRAPPER, [script, 'B', out], env=env, cwd=out, log=log)
    text = open(log).read()
    assert not res.ok and 'FrozenCodeRefusal' in text, text[-2000:]
    assert (f'REFUSING (frozen-code run, SUBLST_CODE_ROOT={tree}): the main script {TS.PREP_WRAPPER} is LIVE code'
            in text), text[-2000:]
    assert 'STUB' not in text and 'PAGES-PREP done' not in text, text[-2000:]


def test_new_launch():
    tree, script, env, out = frozen_tree()
    u, log = unit(), os.path.join(out, 'logs', 'prep.log')
    before = record.code_fingerprint()
    res = TS.launch_prep_wrapper(u, script, ['B', out], env, out, log)
    text = open(log).read()
    cat = env['EXOPIPE3_PAGES_CATALOG']
    assert res.ok and 'FrozenCodeRefusal' not in text and 'REFUSING' not in text, text[-2000:]
    assert (f"STUB __main__ sublst_pages_prep.py ['B', '{out}'] {cat} {env['EXOPIPE3_PAGES_TIE']} True guards 1 [True]"
            in text and 'PAGES-PREP done' in text), text[-2000:]
    m = u.meta['prep_wrapper']
    assert m['pinned'] == TS.PREP_WRAPPER and m['sha1'] == sha1(TS.PREP_WRAPPER), m
    assert os.path.basename(m['copy']) == 'prep_catalog.py' and _under(m['copy'], tempfile.gettempdir()), m
    assert not os.path.lexists(m['copy']) and not os.path.lexists(os.path.dirname(m['copy'])) and not copies_left()
    assert m['filesystem'] in TS.LOCAL_FS, m
    assert res.argv[1] == m['copy'] and res.argv[2:] == [script, 'B', out], res.argv
    # the argv that ran names the deleted copy; the header and the call's record name the pinned file beside it
    head = [ln for ln in text.splitlines() if ln.startswith('===== ')]
    assert len(head) == 1 and m['copy'] in head[0], head
    note = f'(the script is a byte-identical copy of {TS.PREP_WRAPPER}, deleted after the launch)'
    assert head[0].endswith(note), head
    calls = u.meta['legacy_calls']
    assert len(calls) == 1 and calls[0]['argv'] == res.argv and calls[0]['record_as'] == TS.PREP_WRAPPER, calls
    assert not [k for k in res.fingerprint if _under(k, TMP) and k != script], res.fingerprint
    lc = u.meta['legacy_code']
    assert lc.get(TS.PREP_WRAPPER) == sha1(TS.PREP_WRAPPER)[:12], lc
    assert not [k for k in lc if _under(k, TMP) and k != script], lc
    changed = {}
    fp = record.code_fingerprint(changed)
    key = 'script:exopipe.phase3.lib.pages.wraps.prep_catalog'
    assert fp.get(key) == sha1(TS.PREP_WRAPPER)[:12] and record.script_file(key) == TS.PREP_WRAPPER, fp
    assert not [k for k in fp if TMP in k] and not [k for k in changed if k not in before], (fp, changed)
    ok, why = record.code_current({'code': {key: fp[key]}, 'meta': {'legacy_code': {TS.PREP_WRAPPER: lc[TS.PREP_WRAPPER]}}})
    assert ok, why
    assert any('run from its byte-identical copy' in n for n in u.notes), u.notes

    # the guard still governs the copy's run: an import from a live root (this checkout) is refused
    u2, log2 = unit(), os.path.join(out, 'logs', 'prep_live.log')
    env2 = dict(env, STUB_IMPORT_FROM=os.path.dirname(TS.PREP_WRAPPER))
    res = TS.launch_prep_wrapper(u2, script, ['B', out], env2, out, log2)
    text = open(log2).read()
    assert not res.ok and 'FrozenCodeRefusal' in text and 'module prep_catalog resolves to LIVE code' in text, text[-2000:]
    assert 'STUB imported live code' not in text and not copies_left()

    # a refusal of the wrapper itself (no catalog named): the guard let it run, it refused, the copy is gone
    u3, log3 = unit(), os.path.join(out, 'logs', 'prep_noenv.log')
    env3 = {k: v for k, v in env.items() if k != 'EXOPIPE3_PAGES_CATALOG'}
    res = TS.launch_prep_wrapper(u3, script, ['B', out], env3, out, log3)
    text = open(log3).read()
    assert res.refused and 'PAGES-PREP REFUSING' in text and 'FrozenCodeRefusal' not in text, text[-2000:]
    assert not os.path.lexists(u3.meta['prep_wrapper']['copy']) and not copies_left()
    assert u3.meta['legacy_code'].get(TS.PREP_WRAPPER) == sha1(TS.PREP_WRAPPER)[:12], u3.meta['legacy_code']
    assert not [k for k in u3.meta['legacy_code'] if _under(k, TMP) and k != script], u3.meta['legacy_code']
    # the wrapper exited before it handed over, so the child's main script at exit is the copy: the RESULT's
    # fingerprint names the pinned file too (renamed before the result is built; review of PR 281)
    assert res.fingerprint.get(TS.PREP_WRAPPER) == sha1(TS.PREP_WRAPPER)[:12], res.fingerprint
    assert not [k for k in res.fingerprint if _under(k, TMP)], res.fingerprint

    # without a unit, the same early exit: the result's fingerprint names the pinned file all the same
    log4 = os.path.join(out, 'logs', 'prep_nounit.log')
    d = tempfile.mkdtemp(prefix='nounit_', dir=TMP)
    try:
        copy = os.path.join(d, 'prep_catalog.py')
        shutil.copyfile(TS.PREP_WRAPPER, copy)
        res = legacy.run(copy, [script, 'B', out], env=env3, cwd=out, log=log4, record_as=TS.PREP_WRAPPER)
    finally:
        shutil.rmtree(d)
    assert res.refused and 'PAGES-PREP REFUSING' in open(log4).read(), open(log4).read()[-2000:]
    assert res.fingerprint.get(TS.PREP_WRAPPER) == sha1(TS.PREP_WRAPPER)[:12], res.fingerprint
    assert not [k for k in res.fingerprint if _under(k, TMP)], res.fingerprint
    legacy.run(script, ['B', out], env=env, cwd=out, log=os.path.join(out, 'plain.log'))     # no record_as: no note
    plain = [ln for ln in open(os.path.join(out, 'plain.log')).read().splitlines() if ln.startswith('===== ')]
    assert len(plain) == 1 and 'byte-identical copy' not in plain[0], plain


def refused(fn, *words):
    try:
        fn()
    except record.Refusal as e:
        for w in words:
            assert w in str(e), (w, str(e))
        return str(e)
    raise AssertionError(f'no refusal (wanted {words})')


def test_copy_refusals():
    launched = []

    def attempt(u):
        with TS.prep_wrapper_copy(u):
            launched.append(1)

    real_write, real_fs = TS._write_copy, TS.fs_type
    try:
        TS._write_copy = lambda src, dst: (real_write(src, dst), open(dst, 'a').write('# changed\n'))
        u = unit()
        refused(lambda: attempt(u), 'is not byte-identical to the pinned', 'nothing launched')
        assert 'prep_wrapper' not in u.meta
    finally:
        TS._write_copy = real_write
    assert not launched and not copies_left()
    for fs, says in (('lustre', 'lustre'), ('nfs4', 'nfs4'), ('fuse.sshfs', 'fuse.sshfs'), ('', 'unknown')):
        try:
            TS.fs_type = lambda p, mounts=None, fs=fs: fs
            refused(lambda: attempt(unit()), f'is on a {says} filesystem, not node-local disk (xfs, ext4, tmpfs, zfs, '
                                             f'btrfs)')
        finally:
            TS.fs_type = real_fs
        assert not launched and not copies_left()
    for fs in TS.LOCAL_FS:
        try:
            TS.fs_type = lambda p, mounts=None, fs=fs: fs
            attempt(unit())
        finally:
            TS.fs_type = real_fs
    assert launched == [1] * len(TS.LOCAL_FS) and not copies_left(), launched
    launched.clear()
    site = common.CFG().site
    saved = site.LEGACY_CODE_ROOTS
    try:
        site.LEGACY_CODE_ROOTS = list(saved or []) + [TMP]
        refused(lambda: attempt(unit()), 'lies under the live code root', 'frozen-code guard would refuse it')
    finally:
        site.LEGACY_CODE_ROOTS = saved
    assert not launched and not copies_left()
    assert os.path.realpath(REPO).rstrip('/') + '/' in TS.live_code_roots(), TS.live_code_roots()
    assert all(os.path.realpath(r).rstrip('/') + '/' in TS.live_code_roots()
               for r in common.CFG().site.LEGACY_CODE_ROOTS or ()), TS.live_code_roots()
    if os.path.isdir('/lustre/gh/main'):
        assert TS.fs_type('/lustre/gh/main') == 'lustre'
    assert TS.fs_type(tempfile.gettempdir()) in TS.LOCAL_FS

    # core.legacy.run's record_as: a target that is not a byte-identical copy is refused before any child starts
    other = os.path.join(TMP, 'other.py')
    put(other, open(TS.PREP_WRAPPER).read() + '# changed\n')
    log = os.path.join(TMP, 'never.log')
    refused(lambda: legacy.run(other, [], record_as=TS.PREP_WRAPPER, log=log), 'is not a byte-identical copy of')
    refused(lambda: legacy.run(TS.PREP_WRAPPER, [], record_as=TS.PREP_WRAPPER, log=log), 'is not a byte-identical copy')
    refused(lambda: legacy.run(os.path.join(TMP, 'gone.py'), [], record_as=TS.PREP_WRAPPER, log=log), 'cannot be read')
    assert not os.path.exists(log)


def test_sweep():
    """sweep_prep_wrapper_copies (at the start of every prep_wrapper_copy): a directory whose owner record names this
    host and a process that no longer runs is removed - its pid gone, or taken by a process started at another time -
    unless a running process names it on its command line (the wrapper launched from it, its holder killed); a
    directory of a running owner, without a readable record, or whose record names no host or another host (the review
    of #286: a temporary directory another node shares) is left; prep_wrapper_copy records its own pid, start time and
    host."""
    import json
    import socket
    import subprocess
    root = tempfile.gettempdir()
    me, me_start, host = os.getpid(), TS._proc_start(os.getpid()), socket.gethostname()
    gone = subprocess.Popen([sys.executable, '-c', 'pass'])
    gone.wait()
    assert me_start is not None and TS._proc_start(gone.pid) is None

    def mk(name, owner):
        d = os.path.join(root, TS.PREP_WRAPPER_PREFIX + name)
        os.makedirs(d)
        put(os.path.join(d, 'prep_catalog.py'), '# a copy\n')
        if owner is not None:
            put(os.path.join(d, TS.PREP_WRAPPER_OWNER), owner if isinstance(owner, str) else json.dumps(owner))
        return d
    dead = mk('dead', dict(pid=gone.pid, start=12345, host=host))
    reused = mk('reused', dict(pid=me, start=me_start + 1, host=host))
    live = mk('live', dict(pid=me, start=me_start, host=host))
    bare = mk('bare', None)
    junk = mk('junk', '{"pid": "x"')
    held = mk('held', dict(pid=gone.pid, start=12345, host=host))
    other = mk('other', dict(pid=gone.pid, start=12345, host=host + '-another'))
    nohost = mk('nohost', dict(pid=gone.pid, start=12345))
    child = subprocess.Popen([sys.executable, '-c', 'import sys, time; time.sleep(60)',
                              os.path.join(held, 'prep_catalog.py')])
    try:
        u = unit()
        TS.sweep_prep_wrapper_copies(u)
        assert [os.path.lexists(d) for d in (dead, reused, live, bare, junk, held, other, nohost)] == \
            [False, False, True, True, True, True, True, True], copies_left()
        assert sorted(x['path'] for x in u.meta['prep_wrapper_swept']) == sorted([dead, reused]), u.meta
        assert TS._cmdlines_naming(held) == [child.pid]
    finally:
        child.kill()
        child.wait()
    u = unit()
    TS.sweep_prep_wrapper_copies(u)
    assert not os.path.lexists(held) and [x['path'] for x in u.meta['prep_wrapper_swept']] == [held], u.meta
    u = unit()
    TS.sweep_prep_wrapper_copies(u)
    assert 'prep_wrapper_swept' not in u.meta
    dead = mk('dead2', dict(pid=gone.pid, start=12345, host=host))     # prep_wrapper_copy sweeps first
    u = unit()
    with TS.prep_wrapper_copy(u) as copy:
        assert not os.path.lexists(dead) and [x['path'] for x in u.meta['prep_wrapper_swept']] == [dead], u.meta
        own = json.load(open(os.path.join(os.path.dirname(copy), TS.PREP_WRAPPER_OWNER)))
        assert own == dict(pid=me, start=me_start, host=host), own
    for d in (live, bare, junk, other, nohost):
        shutil.rmtree(d)
    assert not copies_left(), copies_left()


def test_fs_type():
    """fs_type: a mount point's octal escapes read back (the kernel's \\040 space, \\011 tab, \\012 newline, \\134
    backslash), the longest mount point above the path wins, '' when none or the table cannot be read."""
    mounts = os.path.join(TMP, 'mounts')
    names = {'sp': 'a b', 'tab': 'a\tb', 'nl': 'a\nb', 'bs': 'a\\b', 'all': ' \t\n\\x'}
    esc = {n: v.replace('\\', '\\134').replace(' ', '\\040').replace('\t', '\\011').replace('\n', '\\012')
           for n, v in names.items()}
    lines = ['rootfs / rootfs rw 0 0', f'srv {TMP} lustre rw 0 0']
    lines += [f'dev_{n} {TMP}/{e} {"ext4" if n != "all" else "btrfs"} rw 0 0' for n, e in esc.items()]
    lines += [f'dev_in {TMP}/{esc["sp"]}/inner xfs rw 0 0', 'short']
    put(mounts, '\n'.join(lines) + '\n')
    assert esc['bs'] == 'a\\134b' and esc['sp'] == 'a\\040b', esc
    for n, v in names.items():
        os.makedirs(os.path.join(TMP, v, 'x'), exist_ok=True)
        assert TS.fs_type(os.path.join(TMP, v, 'x'), mounts) == ('btrfs' if n == 'all' else 'ext4'), n
    os.makedirs(os.path.join(TMP, 'a b', 'inner', 'y'), exist_ok=True)
    assert TS.fs_type(os.path.join(TMP, 'a b', 'inner', 'y'), mounts) == 'xfs'
    assert TS.fs_type(os.path.join(TMP, 'a b', 'innerx'), mounts) == 'ext4'
    os.makedirs(os.path.join(TMP, 'a\\134b'), exist_ok=True)     # a literal backslash-134 name is not 'a\b'
    assert TS.fs_type(os.path.join(TMP, 'a\\134b'), mounts) == 'lustre'
    assert TS.fs_type(os.path.join(TMP, 'other'), mounts) == 'lustre'
    assert TS.fs_type('/', mounts) == 'rootfs'
    assert TS.fs_type(TMP, os.path.join(TMP, 'no_such_table')) == ''
    assert TS.MOUNTS == '/proc/self/mounts' and TS.fs_type(TMP) in TS.LOCAL_FS


def main():
    names = sys.argv[1:] or [n for n in list(globals()) if n.startswith('test_')]
    for n in names:
        with redirects():
            globals()[n]()
        print(f'PASS {n}')
    print(f'{len(names)}/{len(names)} passed')
    return 0


if __name__ == '__main__':
    sys.exit(main())
