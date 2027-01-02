#!/usr/bin/env python3
"""Tests of the deep and per-LST publishes on the versioned pointer (lib/serve/versions.py WORK section, lib/serve/deep.py
THE VERSIONED DEEP RUN, lib/pages/tier_sublst.py place_version, the G31 pins of lib/serve/sublst_build.py): data-free, plain
checks, runnable with python, under a minute. Scratch under $TMPDIR.

    NUMPY_MADVISE_HUGEPAGE=0 /opt/devel/pipeline/envs/py38_orca_nkosogor/bin/python3 tests/test_publish_versions_deep_lst.py

1. The work directory: work_path / work_root; writable(U) of a legacy run is U, of a pointer its work directory, of a pointer
   without one a refusal - the writer lock (beside the versions root, the same file before and after a conversion) taken
   shared and kept; writer_out takes it for a run that may be converted (its lock file exists, or it lies in the deep
   served-run root) and leaves any other directory unchanged.
2. clone and same_content: the clone holds the run (copy-on-write where the file system makes them, else a full copy under
   serve.RUN_VERSIONS_COPY_MAX_BYTES, a larger run refused with nothing copied); a write to the clone never reaches the source;
   same_content passes a copy and fails a changed content of equal size, an added file, a changed link; the review state is
   left out.
3. snapshot, seal and discard: the snapshot waits for a writer step's shared lock (G32 after serve.WRITER_LOCK_WAIT_S, no
   version left) and reads the source once under it (SOURCE_MANIFEST.tsv); the clone is never rewritten (a log or a summary
   naming the work directory stays as written and passes the seal); served_read classes paths by serve.SERVED_READS, a log
   never; the seal refuses (G33) a version whose served reads (queue, page JSON/CSV, HTML, merge links) name the work
   directory or whose link resolves into it (absolute, or relative climbing out), a clone whose file of the source's size and
   time has other content, and - strict - any change since the snapshot; a failed snapshot is
   discarded, and a discard that fails too is added to the cause; a writer step does not snapshot its own run; discard
   removes an unsealed version (logged), refuses a served one.
4. Conversion (switch with to_work): the legacy run is the work directory, U a pointer to its sealed clone; a failure to write
   the pointer moves it back; a work directory already there refuses with nothing moved.
5. stamp / pinned / moved: a switch during the block (also away and back) is seen, a log written into a legacy run is not;
   the pinned versions are held; journal_dirs; unshare_mutable.
6. The per-LST placement as a version: the first placement adopts the legacy run, the next one is a new version with the
   unchanged files hard-linked from the served one and the review state on its own inodes; the previous version is unchanged;
   a placement that is not the page run, or whose page run fails its own content tests, is discarded before the switch, U
   unchanged; the seal's page-run tests are the unit's output tests when the version is unchanged since, else run again.
7. G31: the cumulative build refuses when an LST run was switched while the merge read it, not when nothing was switched (a
   log written in a legacy LST run included); the read versions are held during the merge and recorded.
8. The deep serve on a versioned run: a writer step started before the conversion blocks it (G32 after
   serve.WRITER_LOCK_WAIT_S, nothing converted; with the full wait the conversion follows the writer); a writer step that
   waited for the conversion writes the work directory; convert (the journal lines written on the legacy run during the
   conversion caught up), a publish (snapshot of the work directory, a log naming it served as written, the served journals
   copied in, the lines written on the old version during the publish caught up, a journal begun on it during the publish -
   a first label - in the served version, the old version unchanged), a journal begun on the old version across the switch
   merged with its lines first, G33 refuses an HTML page naming the work directory and an absolute link into it, G32 in a
   publish refuses and frees the coalescing slot, the served-removals gate (a served catalog row the work directory
   lost without a cause refuses the seal, named, the snapshot discarded; the dry form says so; with one it switches), a refused stage
   discards the snapshot, a switch of U by another serve during the publish refuses, a
   failed catch-up is owed and completed by the next serve, a partial stage selection refuses, convert twice is no-input, a
   parity convert refuses, retire runs for deep (a dry run; with --retire-apply its own plan applied, the served version kept).
   Page rows with new names: each label is served under its row's present id by a carried copy, of both Stokes, also one given
   during the publish; a label "real" without a row refuses at the seal, and under the journal locks when it was given
   after it; the next publish of the same rows adds no line.
   The switch to an earlier version (serve --switch-to): U names it again with every label of the version left (posted
   during the switch, on a page first labelled since, included), the work directory and the version left unchanged, what is
   served no longer and again counted; it refuses - nothing changed - an unknown, unsealed, never served, served, damaged
   version, one without a page's queue, one showing a cell excluded today, an unconverted run, a parity serve, another
   option beside it, another tier, and at once while a publish holds the slot; a publish requested meanwhile is named; an
   owed catch-up is completed first, a failed one owed; the dry form says the same and changes nothing; the next publish
   serves the work directory's newer state again.
9. cli: an injected run with --out U (a versioned run) is guarded on U's work directory and its writer lock, never on the
   version U names; nothing is written into the version.
10. Review of #278 round 4: every test - run by main() as a script, or collected one by one under pytest - sees a
   scratch deep served-run root (make_world: main() and the module fixture _world), and a test that makes runs in the
   root refuses before writing unless it lies under TMP (scratch_root; M1); another path to a run of
   the deep root under any name takes the root entry's writer lock, held off by a snapshot's exclusive lock, and a
   sealed version's path is never convertible and gets no lock inside it (S1).

Run it as a script or under pytest (each test then asserts its own checks):

    env TMPDIR=<scratch> python -m pytest -q tests/test_publish_versions_deep_lst.py
"""
import argparse
import contextlib
import fcntl
import io
import json
import os
import select
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import types

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
TMP = os.path.join(tempfile.gettempdir(), 'exopipe3_tests_publish_versions_deep_lst')

from exopipe.phase3.config import CFG                      # noqa: E402
from exopipe.phase3.core.record import Refusal, Run        # noqa: E402
from exopipe.phase3.lib.serve import versions              # noqa: E402
from exopipe.phase3.lib.serve import served_removals as SR  # noqa: E402

FAILS, N = [], [0]


def make_world():
    """THE SCRATCH WORLD every test runs in, as a script (main) and under pytest (the module fixture _world): TMP made
    fresh and the deep served-run root (paths[serve.RUN_ROOT_KEY['deep']]) redirected to TMP/deeproot (a test that makes
    runs in a root patches its own under TMP). Returns the function that drops the writer locks, restores the root and
    removes TMP. Review of #278 round 4, M1: pytest collects each test on its own, outside main()."""
    key = CFG.serve.RUN_ROOT_KEY['deep']
    was = getattr(CFG.paths, key)

    def restore():
        release_writers()
        setattr(CFG.paths, key, was)
        shutil.rmtree(TMP, ignore_errors=True)
    shutil.rmtree(TMP, ignore_errors=True)
    os.makedirs(f'{TMP}/deeproot')
    setattr(CFG.paths, key, f'{TMP}/deeproot')
    return restore


def scratch_root():
    """versions._deep_root(), REFUSED (AssertionError, before the caller writes anything) unless its real path lies under
    TMP's: every test that makes runs in the deep served-run root takes the root from here (M1)."""
    root = versions._deep_root()
    real, tmp = os.path.realpath(root), os.path.realpath(TMP)
    if not real.startswith(tmp + os.sep):
        raise AssertionError(f'the deep served-run root {root} (real path {real}) is not under the test scratch {tmp}: '
                             f'a test makes runs in it - REFUSED, nothing written')
    return root


try:
    import pytest
except ImportError:                  # run as a script: main() makes the world
    pytest = None
if pytest is not None:
    @pytest.fixture(autouse=True, scope='module')
    def _world():
        restore = make_world()
        try:
            yield
        finally:
            restore()

    @pytest.fixture(autouse=True)
    def _each(request):
        """Every collected test: the deep served-run root under TMP before it runs (each_test_guard), and none of its
        checks failed (check records a failure without raising)."""
        each_test_guard(request.node.name)
        before = len(FAILS)
        yield
        release_writers()
        assert len(FAILS) == before, FAILS[before:]


EACH = []       # the tests each_test_guard passed (under pytest, through _each): test_scratch_root_guard reads it


def each_test_guard(name):
    """The guard of every collected test (the autouse fixture _each): scratch_root, then ``name`` noted in EACH - so
    test_scratch_root_guard notices a missing _each, or one that no longer calls this (review of #278, NIT 3)."""
    scratch_root()
    EACH.append(name)


def check(what, ok, detail=''):
    N[0] += 1
    if not ok:
        FAILS.append(f'{what}: {detail}')
        print('FAIL ', what, detail)


def refuses(fn, *a, **k):
    try:
        fn(*a, **k)
    except Refusal as e:
        return str(e)
    return None


def write(path, text, mode='w'):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, mode) as f:
        f.write(text)


def read(path):
    with open(path) as f:
        return f.read()


def cat_text(*ids):
    """The text of a catalog of the cand_ids <any>_<number>: one cell, each at the place its number gives."""
    return ','.join(SR.PLACE_COLS) + '\n' + ''.join(f'{c},05h,2025-01-01,23MHz,V,{c.split("_")[-1]},10\n' for c in ids)


def cat_ids(path):
    """The cand_ids of a catalog."""
    return [x.split(',')[0] for x in read(path).split()[1:]]


def release_writers():
    """Drop the writer locks this process holds (a writer step holds its lock until it ends; the tests run many steps)."""
    for fd in versions._WRITER.values():
        with contextlib.suppress(OSError):
            fcntl.flock(fd, fcntl.LOCK_UN)
            os.close(fd)
    versions._WRITER.clear()


WRITER = """
import sys, time
sys.path.insert(0, sys.argv[1])
from exopipe.phase3.lib.serve import versions
p = versions.writable(sys.argv[2])
print('LOCKED', p, flush=True)
time.sleep(float(sys.argv[3]))
"""


def writer_step(U, hold):
    """A writer step in its own process: versions.writable(U) (the writer lock shared, kept), then ``hold`` s; prints its path."""
    return subprocess.Popen([sys.executable, '-c', WRITER, REPO, U, str(hold)], stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE, universal_newlines=True,
                            env=dict(os.environ, NUMPY_MADVISE_HUGEPAGE='0'))


def line_with(stream, text, timeout=120):
    """Read ``stream`` until a line holding ``text`` (returned), its end or ``timeout`` s (None)."""
    end = time.time() + timeout
    while time.time() < end:
        r, _, _ = select.select([stream], [], [], max(0.0, end - time.time()))
        if not r:
            return None
        ln = stream.readline()
        if not ln:
            return None
        if text in ln:
            return ln
    return None


@contextlib.contextmanager
def patch(*items):
    saved = [(o, k, getattr(o, k)) for o, k, _ in items]
    for o, k, v in items:
        setattr(o, k, v)
    try:
        yield
    finally:
        for o, k, v in reversed(saved):
            setattr(o, k, v)


def patched_served_read_of_log():
    """served_read of a log is None even when a class names every path (serve.SERVED_READS_NEVER)"""
    with patch((CFG.serve, 'SERVED_READS', {'everything': ('*',)})):
        return versions.served_read('candidates/V/J1/build.log') is None and versions.served_read('x.csv') == 'everything'


def legacy_run(U, tag='A'):
    write(f'{U}/a.txt', tag * 100)
    write(f'{U}/sub/b.csv', 'x,y\n1,2\n')
    write(f'{U}/candidates/I/J1/panel.png', 'P' * 3000)
    os.symlink('/nonexistent/v110', f'{U}/v110_link')
    return U


# ---- 1. the work directory --------------------------------------------------------------------------------------------------
def test_work():
    d = f'{TMP}/work'
    U = legacy_run(f'{d}/Run_W')
    R = versions.root_of(U)
    check('work_path is R/work/<name>', versions.work_path(U) == os.path.join(R, 'work', 'Run_W'), versions.work_path(U))
    lockf = versions.writer_lock_file(R)
    check('writable of a legacy run: U itself, its writer lock taken shared and kept - a file beside the versions root, which '
          'is not made', versions.writable(U) == os.path.abspath(U) and os.path.realpath(R) in versions._WRITER
          and os.path.isfile(lockf) and os.path.dirname(lockf) == os.path.realpath(d) and not os.path.exists(R),
          (versions._WRITER, lockf))
    release_writers()
    check('writer_out of a plain directory: unchanged, no lock', versions.writer_out(f'{d}/out') == f'{d}/out'
          and versions.writer_lock_of(f'{d}/out') is None and not versions._WRITER, versions._WRITER)
    check('writer_out of a legacy run whose writer lock file exists: U, with its lock (a conversion waits for it)',
          versions.writer_out(U) == os.path.abspath(U) and os.path.realpath(R) in versions._WRITER
          and versions.writer_lock_of(U) == lockf, versions._WRITER)
    release_writers()
    key = CFG.serve.RUN_ROOT_KEY['deep']
    with patch((CFG.paths, key, d)):
        fresh = f'{scratch_root()}/Run_NEW'                 # M1: the root under TMP before a run is made in it
        os.makedirs(fresh)
        check('a run in the deep served-run root may be converted: its writer steps lock it before any lock file exists',
              versions.convertible(fresh) and versions.writer_lock_of(fresh) == versions.writer_lock_file(versions.root_of(fresh))
              and not versions.convertible(f'{d}/out/Run_X'), versions.writer_lock_of(fresh))
    v = versions.begin(U, note='test')
    write(os.path.join(v.run, 'x.txt'), 'x')
    versions.publish(U, v)                              # adopts the legacy run; U a pointer without a work directory
    why = refuses(versions.writable, U)
    check('writable of a pointer without a work directory refuses (a placed run is never written in place)',
          why and 'without a work directory' in why, why)
    why = refuses(versions.writer_out, U)
    check('writer_out of such a pointer refuses too', why and 'without a work directory' in why, why)
    W = versions.work_path(U)
    os.makedirs(W)
    check('work_root of the work directory is R; of U and of a version None', versions.work_root(W) == os.path.realpath(R)
          and versions.work_root(U) is None and versions.work_root(v.run) is None, versions.work_root(W))
    check('writable of a pointer with a work directory: it, the writer lock taken and kept',
          versions.writable(U) == W and os.path.realpath(R) in versions._WRITER, versions._WRITER)
    check('reads(U): the work directory, no lock needed', versions.reads(U) == W)
    check('writer_out of the pointer: its work directory', versions.writer_out(U) == W)
    release_writers()
    check('writer_out of the work directory given as the output: it, with its lock', versions.writer_out(W) == W
          and os.path.realpath(R) in versions._WRITER, versions._WRITER)
    release_writers()


# ---- 2. clone and same_content ----------------------------------------------------------------------------------------------
def test_clone_content():
    d = f'{TMP}/clone'
    src = legacy_run(f'{d}/src')
    write(f'{src}/judgements_V/judgements.jsonl', '{"a": 1}\n')
    os.link(f'{src}/a.txt', f'{src}/a_hardlink.txt')
    dst = f'{d}/dst'
    os.makedirs(dst)
    info = versions.clone(src, dst)
    ok, detail = versions.same_content(src, dst)
    check('the clone holds the run (same_content passes)', ok and info['method'] in ('reflink', 'copy'), (info, detail))
    check('the clone keeps hard links within the run, and its files are not the source\'s inodes',
          os.stat(f'{dst}/a.txt').st_ino == os.stat(f'{dst}/a_hardlink.txt').st_ino
          and os.stat(f'{dst}/a.txt').st_ino != os.stat(f'{src}/a.txt').st_ino, info)
    write(f'{dst}/a.txt', 'B' * 100)
    check('a write to the clone never reaches the source', read(f'{src}/a.txt') == 'A' * 100)
    ok, detail = versions.same_content(src, dst)
    check('same_content fails a changed content of equal size (sha256; the file and its hard link)',
          not ok and '2 with other content' in detail, detail)
    write(f'{dst}/a.txt', 'A' * 100)
    write(f'{dst}/judgements_V/judgements.jsonl', '{"b": 2}\n', mode='a')
    ok, detail = versions.same_content(src, dst)
    check('the review state (a journal) is left out of the comparison', ok, detail)
    write(f'{dst}/new.txt', 'n')
    ok, detail = versions.same_content(src, dst)
    check('an added file fails', not ok and '1 added' in detail, detail)
    os.unlink(f'{dst}/new.txt')
    os.unlink(f'{dst}/v110_link')
    os.symlink('/nonexistent/other', f'{dst}/v110_link')
    ok, detail = versions.same_content(src, dst)
    check('a link with another target fails', not ok and '1 links or kinds differ' in detail, detail)
    ok, _ = versions.same_content(src, dst, exclude=('v110_link',))
    check('an excluded path is left out on both sides', ok)
    # no copy-on-write: a full copy only up to the cap
    dst2, dst3 = f'{d}/dst2', f'{d}/dst3'
    os.makedirs(dst2)
    os.makedirs(dst3)
    with patch((versions, '_probe_reflink', lambda dd: False), (CFG.serve, 'RUN_VERSIONS_COPY_MAX_BYTES', 10)):
        why = refuses(versions.clone, src, dst2)
    check('no copy-on-write and the run over RUN_VERSIONS_COPY_MAX_BYTES: refused, nothing copied',
          why and 'RUN_VERSIONS_COPY_MAX_BYTES' in why and not os.listdir(dst2), why)
    with patch((versions, '_probe_reflink', lambda dd: False)):
        info = versions.clone(src, dst3)
    check('no copy-on-write, a small run: a full copy, its bytes recorded', info['method'] == 'copy' and info['bytes'] > 3000
          and versions.same_content(src, dst3)[0], info)
    # a directory of the work directory that no version holds: neither walked nor cloned, by both ways of copying
    write(f'{src}/_nights/10h/n.csv', 'n')
    for way, name in ((versions._probe_reflink, 'dst4'), (lambda dd: False, 'dst5')):
        os.makedirs(f'{d}/{name}')
        with patch((versions, '_probe_reflink', way)):
            versions.clone(src, f'{d}/{name}', without=('_nights', 'absent'))
        a, b = versions.walk(src, without=('_nights',)), versions.walk(f'{d}/{name}')
        check('clone without a directory: everything else, the same entries, links and hard links',
              a == b and not os.path.exists(f'{d}/{name}/_nights') and len(versions.walk(src)) == len(a) + 1
              and os.stat(f'{d}/{name}/a.txt').st_ino == os.stat(f'{d}/{name}/a_hardlink.txt').st_ino, (len(a), len(b)))
    shutil.rmtree(f'{src}/_nights')
    why = refuses(versions.clone, src, dst3)
    check('clone into a directory that is not empty refuses', why and 'not empty' in why, why)


# ---- 3. snapshot, seal and discard -----------------------------------------------------------------------------------------
def test_snapshot():
    d = f'{TMP}/snap'
    U = legacy_run(f'{d}/Run_S')
    write(f'{U}/logs/build.log', f'DONE -> {U}\n')     # a writer step names its output directory in a log
    write(f'{U}/fit_summary.json', json.dumps({'run': U}))   # and in a summary nothing serves
    os.symlink('a.txt', f'{U}/rel_link')               # a link made relative by its writer
    R = versions.root_of(U)
    os.makedirs(R)
    lockf = versions.writer_lock_file(R)
    got, release = threading.Event(), threading.Event()

    def holder():                                      # a writer step of another process: its own open file, SHARED
        fd = os.open(lockf, os.O_RDWR | os.O_CREAT)
        fcntl.flock(fd, fcntl.LOCK_SH)
        got.set()
        release.wait(10)
        fcntl.flock(fd, fcntl.LOCK_UN)
        os.close(fd)

    def hold(seconds):
        got.clear()
        release.clear()
        th = threading.Thread(target=holder)
        th.start()
        got.wait(5)
        if seconds is not None:
            threading.Timer(seconds, release.set).start()
        return th
    th = hold(1.0)
    t0 = time.time()
    v, info = versions.snapshot(U, U, note='test')
    waited = time.time() - t0
    th.join(5)
    check('the snapshot waits for a writer step holding the writer lock shared', waited >= 0.9 and info['lock_wait_s'] >= 0.9,
          (waited, info.get('lock_wait_s')))
    src = versions._read_manifest(v.path(versions.SOURCE_MANIFEST))
    check('the snapshot: an unsealed version holding the run as written (never rewritten), the source read once under the '
          'lock (its manifest, SOURCE_MANIFEST.tsv)', v.record() is None and versions.same_content(U, v.run)[0]
          and len(src) == 7 and info['source']['n_hashed'] >= 4 and 'lock_s' in info and 'public' not in info,
          (v.record(), info, len(src)))
    rec = versions.seal(v, note='test', forbid=[U])
    sc = rec.get('source_check') or {}
    check('its seal: a log and a summary naming the work directory are not served reads and stay as written (G33 passes), '
          'the clone is its source (the file of the same size and time: same sha256)', sc.get('differ') == 0
          and sc.get('n_compared', 0) >= 4 and sc.get('n_source') == 7 and read(f'{v.run}/logs/build.log') ==
          f'DONE -> {U}\n' and json.loads(read(f'{v.run}/fit_summary.json')) == {'run': U}
          and rec.get('n_served_reads_scanned') == 0, (sc, rec.get('n_served_reads_scanned')))
    check('served_read: the classes of serve.SERVED_READS by path; a log never, whatever the classes say',
          [versions.served_read(r) for r in ('judgements/queue_p3s3_V.txt', 'source_catalogs_V/18MHz_sources_survivors.csv',
                                             'source_catalogs_V/18MHz_source_members.csv', 'candidates/V/J1/p1.page.json',
                                             'index.html', 'candidates/V/J1/build.log', 'fork_I/fit_positions.log',
                                             'fit_positions_summary.json', 'TRANSIENT_LIST_P3S5_20261101T0000.csv')]
          == ['queue', 'merge_links', 'page_data', 'page_data', 'html', None, None, None, None]
          and patched_served_read_of_log(), None)
    v2, _ = versions.snapshot(U, U, note='test')
    for name in ('builder_frozen.json', 'grouping_table.json', 'builder_delta.json'):
        write(f'{v2.run}/source_catalogs_V_wb/{name}', json.dumps({'table': f'{U}/grouping_V/detections.csv'}))
    rec = versions.seal(v2, note='test', forbid=[U])
    check('G33: the records of the catalog builder beside its tables name the grouping table in the work directory and are no '
          'served read: the version is sealed', v2.record() is not None and rec.get('n_served_reads_scanned') == 0, rec)
    v2, _ = versions.snapshot(U, U, note='test')
    for name in ('builder_frozen.json', 'grouping_table.json', 'builder_delta.json', '18MHz_source_members.csv', 'E_params.json'):
        write(f'{v2.run}/source_catalogs_V_wb/{name}', json.dumps({'table': f'{U}/grouping_V/detections.csv'}))
    why = refuses(versions.seal, v2, note='test', forbid=[U])
    check('G33: beside those records, a table of the same directory that the page server reads, and any other JSON file there, '
          'that name the work directory still refuse the seal, and only they are named', why and why.startswith('G33 work path')
          and '2 served files name it' in why and '18MHz_source_members.csv' in why and 'E_params.json' in why
          and 'builder_' not in why and 'grouping_table' not in why and v2.record() is None, why)
    versions.discard(v2, note='test')
    v2, _ = versions.snapshot(U, U, note='test')
    for rel in ('judgements/queue_p3s3_V.txt', 'candidates/V/J1/p1.page.json', 'index.html',
                'source_catalogs_V/18MHz_sources_survivors.csv'):
        write(f'{v2.run}/{rel}', f'x,{U}/candidates/V/J1\n')
    write(f'{v2.run}/candidates/V/J1/build.log', f'built in {U}\n')
    os.symlink(f'{U}/a.txt', f'{v2.run}/abs_link')                                     # absolute, into the work directory
    os.symlink(os.path.relpath(f'{U}/a.txt', v2.run), f'{v2.run}/up_link')            # relative, climbing into it
    os.symlink(os.path.abspath(f'{v2.run}/a.txt'), f'{v2.run}/own_link')             # absolute, into the version itself
    why = refuses(versions.seal, v2, note='test', forbid=[U])
    check('G33: a version whose served reads (a queue, a page JSON, an HTML page, a merge-link catalog) name the work '
          'directory, or whose link resolves into it (absolute or relative), is not sealed; its log and a link into the '
          'version are not named', why and why.startswith('G33 work path') and '4 served files name it' in why
          and '[queue]' in why and '[html]' in why and '2 links resolve into it' in why and 'abs_link' in why
          and 'up_link' in why and 'build.log' not in why and 'own_link' not in why and v2.record() is None, why)
    versions.discard(v2, note='test')
    v3, _ = versions.snapshot(U, U, note='test')
    st = os.stat(f'{v3.run}/a.txt')
    write(f'{v3.run}/a.txt', 'B' * 100)
    os.utime(f'{v3.run}/a.txt', ns=(st.st_atime_ns, st.st_mtime_ns))
    why = refuses(versions.seal, v3, note='test')
    check('a clone whose file has the source\'s size and time but other content is not its source: not sealed',
          why and 'the clone is not its source' in why and '1 of' in why and v3.record() is None, why)
    versions.discard(v3, note='test')
    v4, _ = versions.snapshot(U, U, note='test')
    write(f'{v4.run}/new.txt', 'n')
    why = refuses(versions.seal, v4, note='test', source_strict=True)
    check('strict (a conversion): a file added since the snapshot refuses the seal', why and '1 added' in why
          and 'none may differ' in why, why)
    versions.discard(v4, note='test')
    log = [json.loads(l) for l in open(os.path.join(R, 'RETIRE_LOG.jsonl'))]
    check('discard removes the unsealed version and logs it', not os.path.exists(v4.dir) and log[-1]['version'] == v4.vid
          and log[-1]['discarded'], log[-1])
    n = len(versions.all_versions(U))

    def bad_clone(a, b, without=()):
        raise Refusal('stand-in clone failure')
    with patch((versions, 'clone', bad_clone)):
        why = refuses(versions.snapshot, U, U, note='test')
    check('a failed snapshot is refused and discarded', why == 'stand-in clone failure'
          and len(versions.all_versions(U)) == n, (why, versions.all_versions(U)))
    real_discard = versions.discard

    def bad_discard(v, note=''):
        raise OSError(5, 'stand-in discard failure')
    with patch((versions, 'clone', bad_clone), (versions, 'discard', bad_discard)):
        why = refuses(versions.snapshot, U, U, note='test')
    check('a failed snapshot whose discard fails too: the cause raised, the discard failure added to it',
          why and why.startswith('stand-in clone failure') and 'could not be discarded' in why
          and 'stand-in discard failure' in why, why)
    for x in versions.all_versions(U):
        if x.record() is None:
            real_discard(x, note='test')
    th = hold(None)
    with patch((CFG.serve, 'WRITER_LOCK_WAIT_S', 0.3)):
        why = refuses(versions.snapshot, U, U, note='test')
    release.set()
    th.join(5)
    check('G32: a writer step holding the lock past serve.WRITER_LOCK_WAIT_S refuses the snapshot, no version left',
          why and why.startswith('G32 writer lock') and len(versions.all_versions(U)) == n, (why, versions.all_versions(U)))
    versions.hold_writer(R)
    why = refuses(versions.snapshot, U, U, note='test')
    release_writers()
    check('a writer step does not snapshot its own run', why and 'writer step' in why
          and len(versions.all_versions(U)) == n, why)
    v = versions.begin(U, note='test')
    write(os.path.join(v.run, 'a.txt'), 'x')
    versions.publish(U, v)
    why = refuses(versions.discard, v, note='test')
    check('discard of a served version refuses', why and 'was served' in why and os.path.isdir(v.run), why)


# ---- 4. conversion ----------------------------------------------------------------------------------------------------------
def test_convert():
    d = f'{TMP}/convert'
    os.makedirs(f'{d}/real')
    real = legacy_run(f'{d}/real/Run_C')
    U = f'{d}/served/Run_C'
    os.makedirs(os.path.dirname(U))
    os.symlink(real, U)                                # the deep run: a link on the review disk to the run elsewhere
    R = versions.root_of(U)
    check('the versions root of a link is beside the directory it names', R == f'{real}.versions'
          or os.path.realpath(R) == os.path.realpath(f'{real}.versions'), R)
    os.makedirs(R)
    v, _ = versions.snapshot(U, os.path.realpath(U), note='test')
    rec = versions.seal(v, note='test')
    real_symlink = os.symlink

    def broken(*a):
        raise OSError('stand-in: no pointer written')
    with patch((os, 'symlink', broken)):
        why = refuses(versions.switch, U, v, note='test', record=rec, to_work=True)
    check('a pointer that cannot be written: the run moved back, U unchanged, no work directory',
          why and 'stand-in' in why and os.readlink(U) == real and os.path.isfile(f'{real}/a.txt')
          and not os.path.exists(versions.work_path(U)) and os.symlink is real_symlink, why)
    sw = versions.switch(U, v, note='test', record=rec, to_work=True)
    W = versions.work_path(U)
    check('converted: U a pointer to the sealed clone, the legacy run is the work directory, nothing adopted',
          versions.served(U).vid == v.vid and sw['converted'] == W and sw['adopted'] is None and sw['previous'] is None
          and not os.path.exists(real) and read(f'{W}/a.txt') == 'A' * 100 and versions.verify(v)[0], sw)
    log = [json.loads(l) for l in open(os.path.join(R, 'POINTER_LOG.jsonl'))]
    check('the pointer log names the conversion', log[-1].get('converted_from') == real and log[-1].get('work') == W, log[-1])
    # a work directory already there: refused, nothing moved
    d2 = f'{TMP}/convert2'
    U2 = legacy_run(f'{d2}/Run_D')
    R2 = versions.root_of(U2)
    os.makedirs(os.path.join(R2, 'work', 'Run_D'))
    v2, _ = versions.snapshot(U2, U2, note='test')
    rec2 = versions.seal(v2, note='test')
    why = refuses(versions.switch, U2, v2, note='test', record=rec2, to_work=True)
    check('a work directory already there: refused, nothing moved', why and 'exists already' in why and os.path.isdir(U2)
          and not os.path.islink(U2) and os.path.isfile(f'{U2}/a.txt'), why)
    release_writers()


# ---- 5. stamp, pinned, moved, journal_dirs, unshare_mutable ----------------------------------------------------------------
def test_pins():
    d = f'{TMP}/pins'
    U = f'{d}/Run_P'
    os.makedirs(d)
    vs = []
    for tag in 'ABC':
        v = versions.begin(U, note='test')
        write(os.path.join(v.run, 'a.txt'), tag)
        vs.append(v)
    versions.publish(U, vs[0])
    with versions.pinned([U], note='test') as pins:
        held = vs[0].holds()
        check('pinned holds the version U names', pins[U][0] == vs[0].run and len(held) == 1, (pins, held))
        check('nothing switched: moved is empty', versions.moved(pins) == [])
        versions.publish(U, vs[1])
        check('a switch during the block: moved names U', versions.moved(pins) == [U])
    check('the hold is released after the block', vs[0].holds() == [], vs[0].holds())
    with versions.pinned([U], note='test') as pins:
        versions.publish(U, vs[2])
        versions.switch(U, vs[1], note='test back')
        check('a switch away and back during the block: moved names U', versions.moved(pins) == [U],
              (pins[U][1], versions.stamp(U)))
    L = legacy_run(f'{d}/Run_L')
    with versions.pinned([L], note='test') as pins:
        write(f'{L}/server.log', 'a log written into the legacy run')
        check('a log written into a legacy run: not a switch', versions.moved(pins) == [], (pins[L][1], versions.stamp(L)))
    # journal_dirs: the directories of the journal patterns holding a journal
    J = f'{d}/J'
    for jd in ('judgements', 'judgements_V', 'judgements_fpsample_I_20261022', 'notes'):
        write(f'{J}/{jd}/judgements.jsonl', '{}\n')
    os.makedirs(f'{J}/judgements_I')
    check('journal_dirs: every journal directory holding a judgements.jsonl, sorted',
          versions.journal_dirs(J, None, f'{d}/none') == ['judgements', 'judgements_V', 'judgements_fpsample_I_20261022'],
          versions.journal_dirs(J))
    # unshare_mutable
    a, b = f'{d}/ua', f'{d}/ub'
    write(f'{a}/judgements/judgements.jsonl', '{"x": 1}\n')
    write(f'{a}/data.csv', 'd\n')
    os.makedirs(f'{b}/judgements')
    g2 = next((g for g in os.getgroups() if g != os.getegid()), os.getegid())       # the product's group: not the writer's
    os.chown(f'{a}/judgements/judgements.jsonl', -1, g2)
    os.chmod(f'{a}/judgements/judgements.jsonl', 0o660)
    os.link(f'{a}/judgements/judgements.jsonl', f'{b}/judgements/judgements.jsonl')
    os.link(f'{a}/data.csv', f'{b}/data.csv')
    got = versions.unshare_mutable(b)
    sj = os.stat(f'{b}/judgements/judgements.jsonl')
    write(f'{b}/judgements/judgements.jsonl', '{"y": 2}\n', mode='a')
    check('unshare_mutable: the hard-linked journal gets its own inode (an append stays in its run), other files stay linked',
          got == ['judgements/judgements.jsonl'] and read(f'{a}/judgements/judgements.jsonl') == '{"x": 1}\n'
          and os.stat(f'{a}/data.csv').st_ino == os.stat(f'{b}/data.csv').st_ino, got)
    check('unshare_mutable: the copy is placed - it keeps the journal\'s own group and mode (core/placement), not the '
          'writer\'s group; no temporary file is left',
          (sj.st_gid, sj.st_mode & 0o777, sj.st_nlink) == (g2, 0o660, 1)
          and sorted(os.listdir(f'{b}/judgements')) == ['judgements.jsonl'], (sj.st_gid, oct(sj.st_mode), os.listdir(f'{b}/judgements')))


# ---- 6. the per-LST placement as a version ----------------------------------------------------------------------------------
def test_place():
    from exopipe.phase3.lib.pages import night, tier_sublst
    d = f'{TMP}/place'
    lst = '10h'
    c = types.SimpleNamespace(out=f'{d}/pages_out', place_target=f'{d}/transients', sets=[], night_dir=None,
                              frozen=None, catalog_dir=None, root=f'{d}/sublst')
    P = tier_sublst.P_of(c, lst)
    name = os.path.basename(P)
    U = f'{d}/transients/{name}'
    write(f'{U}/old.txt', 'the legacy placement')     # production's placed run, written in place
    write(f'{P}/candidates/V/x.txt', 'hour 1')
    write(f'{P}/loo/master.fits', 'M' * 5000)
    write(f'{P}/judgements/queue_p3s3_V_sb.txt', 'J1\n')
    write(f'{P}/judgements/judgements.jsonl', '{"j": 1}\n')
    write(f'{P}/{night.REDUCED_DIR}/sel.csv', 'reduced')

    page_ok = {'ok': True}
    from exopipe.phase3.core import validate
    real_validate, ran = validate.run, []

    def page_run_check(r, cat_dir):                    # the seal's check: its results kept as page_run_check keeps them
        tier_sublst._PAGE_RUN[os.path.realpath(r)] = [{'name': 'stand_in_page_run', 'passed': page_ok['ok'], 'value': None,
                                                       'detail': 'stand-in page-run test'}]
        return page_ok['ok'], f'stand-in page-run test on {r}'

    def counting(cls, path, **ctx):
        if cls == 'sublst_page_run':
            ran.append(path)
            return []
        return real_validate(cls, path, **ctx)

    def place(*extra):
        run = Run('pages', ['test'], f'{d}/records', CFG, config_sections=None)
        with patch((tier_sublst, 'page_run_check', page_run_check), (validate, 'run', counting), *extra):
            tier_sublst.stage_place(c, run, {}, lst)
        return run.units[-1]
    u = place()
    v1 = versions.served(U)
    adopted = [x for x in versions.all_versions(U) if x.vid.endswith('-adopted')]
    check('the first placement adopts the legacy run and switches U to a version holding exactly P (no reduced selections)',
          v1 is not None and len(adopted) == 1 and os.path.isfile(f'{adopted[0].run}/old.txt')
          and not os.path.exists(f'{U}/old.txt') and read(f'{U}/candidates/V/x.txt') == 'hour 1'
          and not os.path.exists(f'{U}/{night.REDUCED_DIR}') and versions.verify(v1)[0]
          and u.meta.get('version', {}).get('vid') == v1.vid, (u.status, u.reason, u.meta.get('version')))
    write(f'{P}/candidates/V/x.txt', 'hour 2')
    u = place()
    v2 = versions.served(U)
    check('the next placement: a new version, the changed file new, an unchanged one hard-linked from the served version',
          v2.vid != v1.vid and read(f'{U}/candidates/V/x.txt') == 'hour 2' and read(f'{v1.run}/candidates/V/x.txt') == 'hour 1'
          and os.stat(f'{v2.run}/loo/master.fits').st_ino == os.stat(f'{v1.run}/loo/master.fits').st_ino
          and u.meta['version']['linked_from'] == v1.run, (u.meta.get('version'), u.meta.get('rsync')))
    check('the review state of the new version is on its own inode', u.meta.get('unshared') == ['judgements/judgements.jsonl']
          and os.stat(f'{v2.run}/judgements/judgements.jsonl').st_ino != os.stat(f'{v1.run}/judgements/judgements.jsonl').st_ino,
          u.meta.get('unshared'))
    check('the previous version is unchanged (verify against its manifest)', versions.verify(v1)[0], versions.verify(v1))
    write(f'{P}/candidates/V/x.txt', 'hour 3')
    from exopipe.phase3.lib.serve import versions as V
    with patch((V, 'same_content', lambda a, b, **k: (False, 'stand-in: not the page run'))):
        u = place()
    check('a placement whose content test fails: refused, the version discarded, U unchanged',
          u.status == 'refused' and 'stand-in' in (u.reason or '') and versions.served(U).vid == v2.vid
          and len(versions.all_versions(U)) == 3, (u.status, u.reason, [x.vid for x in versions.all_versions(U)]))
    page_ok['ok'] = False
    u = place()
    page_ok['ok'] = True
    check('a page run whose own content tests fail (sublst_page_run): refused before the switch, discarded, U unchanged',
          u.status == 'refused' and 'sublst_page_run' in (u.reason or '') and versions.served(U).vid == v2.vid
          and len(versions.all_versions(U)) == 3, (u.status, u.reason))
    # the seal's page-run tests stand for the unit's output tests only while the version is the one sealed
    write(f'{P}/candidates/V/x.txt', 'hour 4')
    ran.clear()
    u = place()
    mine = [t for t in u.tests if t.get('cls') == 'sublst_page_run']
    check('the placed version unchanged since its seal: the seal\'s page-run tests (keyed by its manifest sha256) are the '
          'output\'s, not run again', u.status == 'done' and not ran and len(mine) == 1
          and mine[0]['name'] == 'stand_in_page_run' and 'the seal\'s test of version' in mine[0]['detail']
          and versions.served(U).record()['manifest_sha256'][:16] in mine[0]['detail'], (u.status, ran, mine))
    write(f'{P}/candidates/V/x.txt', 'hour 5')
    real_pv = tier_sublst.place_version

    def changed_after_seal(u, P_, U_, note, cat_dir, guard=None):
        sw = real_pv(u, P_, U_, note, cat_dir, guard)
        write(f'{sw["current"].run}/candidates/V/x.txt', 'written after the seal')
        return sw
    ran.clear()
    u = place((tier_sublst, 'place_version', changed_after_seal))
    check('a version changed since its seal: the page-run tests run again on the placed run', ran == [U]
          and any('run again' in n for n in u.notes), (ran, u.notes[-2:]))
    # the unattended retire (serve --retire-apply: keep_adopted) never plans the adopted legacy run (the branch itself:
    # test_publish_pointer; here the versions of one second sort the adopted one last, so it is also the newest)
    a0 = adopted[0].vid
    rows_k = {v.vid: act for v, act, _ in versions.retention(U, keep=1, keep_adopted=True)}
    check('keep_adopted keeps the adopted legacy run of a placement', rows_k[a0] == 'keep' and 'retire' in rows_k.values(),
          rows_k)
    dry = versions.retire(U, keep=1, keep_adopted=True)
    check('its dry run records keep_adopted and does not plan the adopted run', a0 not in [r['version'] for r in dry['retire']]
          and json.load(open(dry['plan']))['keep_adopted'] is True, dry)


def test_place_retires():
    """Each placement retires the versions of its run that retention no longer keeps; a failure there leaves the placement."""
    from exopipe.phase3.core import validate
    from exopipe.phase3.lib.pages import tier_sublst
    d, lst, keep = f'{TMP}/place_retires', '11h', CFG.serve.RUN_VERSIONS_KEEP
    c = types.SimpleNamespace(out=f'{d}/pages_out', place_target=f'{d}/transients', sets=[], night_dir=None,
                              frozen=None, catalog_dir=None, root=f'{d}/sublst')
    P = tier_sublst.P_of(c, lst)
    U = f'{d}/transients/{os.path.basename(P)}'
    write(f'{U}/old.txt', 'the legacy placement')
    write(f'{P}/loo/master.fits', 'M' * 5000)
    write(f'{P}/judgements/judgements.jsonl', '{"j": 1}\n')
    placed = []
    for i in range(60):
        write(f'{d}/old/{i % 3}/{i}.txt', 'x')
    t0 = time.monotonic()
    with patch((CFG.serve, 'RETIRE_FILES_PER_S', 50)):
        versions._rmtree_racing(f'{d}/old')
    check('a retired version is deleted no faster than RETIRE_FILES_PER_S', time.monotonic() - t0 > 0.9
          and not os.path.exists(f'{d}/old'), time.monotonic() - t0)

    def place(*extra):
        time.sleep(1.1)                                # a version is named by its second
        write(f'{P}/candidates/V/x.txt', f'hour {len(placed)}')
        run = Run('pages', ['test'], f'{d}/records', CFG, config_sections=None)
        with patch((tier_sublst, 'page_run_check', lambda r, cat_dir: (True, 'stand-in')),
                   (validate, 'run', lambda *a, **k: []), *extra):
            tier_sublst.stage_place(c, run, {}, lst)
        placed.append(versions.served(U).vid)
        return run.units[-1]

    def there():
        return {v.vid for v in versions.all_versions(U)}
    place()
    adopted = next(v for v in there() if v.endswith('-adopted'))
    us = [place() for _ in range(keep + 1)]
    check(f'placements: the newest {keep} versions and the adopted legacy run stay, the older ones are deleted and recorded',
          there() == {adopted, *placed[-keep:]} and [v for u in us for v in u.meta.get('retired', {}).get('versions', [])] == placed[:-keep]
          and all(u.status == 'done' for u in us) and read(f'{U}/candidates/V/x.txt') == f'hour {keep + 1}'
          and versions.verify(versions.served(U))[0]
          and not [x for x in os.listdir(versions.root_of(U)) if x.startswith('.retiring_')],
          (there(), placed, [u.meta.get('retired') for u in us]))

    def broken(*a, **k):
        raise OSError('forced: the disk refuses')
    before = there()
    u = place((versions, 'retire', broken))
    check('the older versions cannot be retired: the placement stands, the reason is noted, nothing is deleted',
          u.status == 'done' and there() == before | {placed[-1]} and 'forced' in u.meta['retired']['error']
          and any('NOT retired' in n for n in u.notes), (u.status, u.meta.get('retired')))
    with versions.hold(U, note='a reader'):
        held = placed[-1]
        for _ in range(keep + 1):
            place()
        check('a version a reader holds stays', there() == {adopted, held, *placed[-keep:]}, (there(), held, placed))
    place()
    check('it goes at the next placement after the reader ended', there() == {adopted, *placed[-keep:]}, (there(), held))


# ---- 7. G31: the LST runs read by the cumulative build are pinned -----------------------------------------------------------
def test_g30():
    from exopipe.phase3.lib.catalog import deep_omission, grouping_stage
    from exopipe.phase3.lib.serve import scripts, sublst_build
    d = f'{TMP}/g30'
    tr = f'{d}/transients'
    os.makedirs(tr)
    lsts = ['05h', '06h']
    U5 = f'{tr}/Run_SLST05B'
    v5 = versions.begin(U5, note='test')
    for f in ('master_catalog.csv', 'pertie_detections.csv'):
        write(os.path.join(v5.run, f), 'source_id\nJ1\n')
    versions.publish(U5, v5)
    U6 = legacy_run(f'{tr}/Run_SLST06B')                # a legacy (unplaced as a version) LST run
    for f in ('master_catalog.csv', 'pertie_detections.csv'):
        write(f'{U6}/{f}', 'source_id\nJ1\n')
    seen = {}

    def merge(switch):
        def fake_run(name, args=(), env=None, **kw):
            if name == 'sublst_cumulative':
                seen['holds'] = len(v5.holds())
                write(f'{U6}/merge.log', 'a log in the legacy LST run')
                if switch:
                    v = versions.begin(U5, note='a placement during the build')
                    for f in ('master_catalog.csv', 'pertie_detections.csv'):
                        write(os.path.join(v.run, f), 'source_id\nJ2\n')
                    versions.publish(U5, v)
            return types.SimpleNamespace(ok=True, rc=0, tail='', reason='', refused=False)
        return fake_run
    plan = types.SimpleNamespace(run_name='Run_SLSTB', lsts=lsts, parity=True, U=f'{d}/out/sublst/Run_SLSTB',
                                 U_src=f'{d}/out/sublst/Run_SLSTB', out=f'{d}/out', tier='sublst')
    from exopipe.phase3.lib.serve import flow
    common = [(flow, 'excl_note', lambda u, tier=None: None),     # no exclusion list on a CI runner (not the subject)
              (sublst_build, 'generation_mix', lambda l: []), (sublst_build, 'lst_run', lambda l: f'{tr}/Run_SLST{l[:2]}B'),
              (sublst_build, 'omission_table', lambda p, u: f'{d}/table.csv'),
              (grouping_stage, 'mode', lambda: types.SimpleNamespace(design_b=False)),
              (deep_omission, 'tenmin_rule_check', lambda l: None),
              (deep_omission, 'tenmin_size_gate', lambda lst: ('1.7', {}, 'production'))]
    with patch(*common, (scripts, 'run', merge(False))):
        u = sublst_build.build_stage(Run('serve', ['test'], f'{d}/rec', CFG, config_sections=None), plan)
    check('no switch during the merge (a log written into a legacy LST run): no G31 refusal (the next gate refuses this '
          'stand-in merge), the version read held during the merge and recorded',
          u.status == 'refused' and 'G31' not in (u.reason or '') and 'no deep omission' in (u.reason or '')
          and seen['holds'] == 1 and u.meta['lst_versions'] == {'05h': v5.run, '06h': os.path.abspath(U6)}
          and v5.holds() == [], (u.status, u.reason, seen, u.meta.get('lst_versions')))
    from exopipe.phase3.core import guard
    outside = f'{d}/elsewhere'
    os.makedirs(outside)
    for roots, n, why in (((outside,), 0, 'a parity guard whose roots leave the LST runs out: no hold is written in them'),
                          ((d,), 1, 'a parity guard whose roots hold the LST runs: held as always')):
        with patch(*common, (scripts, 'run', merge(False)), (guard, 'active', lambda: True),
                   (guard, 'allowed_roots', lambda roots=roots: roots)):
            u = sublst_build.build_stage(Run('serve', ['test'], f'{d}/rec', CFG, config_sections=None), plan)
        check(why + '; the versions read recorded', seen['holds'] == n and 'G31' not in (u.reason or '')
              and u.meta['lst_versions'] == {'05h': v5.run, '06h': os.path.abspath(U6)} and v5.holds() == [],
              (u.status, u.reason, seen, u.meta.get('lst_versions')))
    with patch(*common, (scripts, 'run', merge(True)), (guard, 'active', lambda: True),
               (guard, 'allowed_roots', lambda: (outside,))):
        with versions.pinned([U5], read_only=True) as pins:
            v = versions.begin(U5, note='a placement while a parity build reads')
            for f in ('master_catalog.csv', 'pertie_detections.csv'):
                write(os.path.join(v.run, f), 'source_id\nJ1\n')
            check('read-only pin: nothing written in the run, no switch seen', versions.moved(pins) in ([], {}) and v5.holds() == [],
                  versions.moved(pins))
            versions.publish(U5, v)
            check('read-only pin: a switch is seen afterwards', bool(versions.moved(pins)), versions.moved(pins))
    v5 = v
    with patch(*common, (scripts, 'run', merge(True))):
        u = sublst_build.build_stage(Run('serve', ['test'], f'{d}/rec', CFG, config_sections=None), plan)
    check('an LST run switched while the merge read it: G31 refuses the build', u.status == 'refused'
          and 'G31' in (u.reason or '') and U5 in u.reason and v5.holds() == [] and os.path.isdir(v5.run),
          (u.status, u.reason))


# ---- 7b. G6c: the cumulative merge's drop is bound to the grouping's recorded table ------------------------------------------
def test_g6c():
    """Design B: the serve build's merge drops by THE deep-omission decision table the 10-minute grouping recorded (path and
    sha256 of the table and its coverage record; one table of both Stokes), every detection merged in a cell it decides, and
    after the merge the drop's named table and its copy in the build carry that sha256 - else REFUSED."""
    import hashlib
    import json
    from exopipe.phase3.lib.catalog import grouping_stage
    from exopipe.phase3.lib.catalog.wraps import builder_grouping as BG
    from exopipe.phase3.lib.serve import sublst_build
    d = f'{TMP}/g6c'
    runs, gdir = f'{d}/runs', f'{d}/grouping'
    cid = {'05h': 'I_05h_2030-01-01T05_46MHz_0001', '06h': 'V_06h_2030-01-02T06_50MHz_0002'}
    for L, c in cid.items():
        write(f'{runs}/Run_SLST{L[:2]}B/master_catalog.csv', f'cand_id,stokes\n{c},{c[0]}\n')
        write(f'{runs}/Run_SLST{L[:2]}B/pertie_detections.csv', f'cand_id\n{c}\n')

    def table(name, omit_v=False):
        p = f'{d}/{name}/deep_omission.csv'
        write(p, 'lst,band,night,stokes,verdict\n05h,46MHz,2030-01-01,I,KEEP\n'
              + ('06h,50MHz,2030-01-02,V,OMIT\n' if omit_v else ''))
        BG.write_cells(p, {('05h', '46MHz', '2030-01-01', 'I'): 1, ('06h', '50MHz', '2030-01-02', 'V'): 1})
        return p

    def sha(p):
        return hashlib.sha256(open(p, 'rb').read()).hexdigest()

    def record(S, t, finished='2030-01-01T00:00:00Z'):
        om = dict(path=t, sha256=sha(t), cells_path=BG.cells_path(t), cells_sha256=sha(BG.cells_path(t)))
        write(f'{gdir}/_records/catalog/Run_{S}.group.json', json.dumps(dict(
            unit=f'Run_{S}.group', status='done', finished=finished, meta=dict(stage='group', stokes=[S], omission=om))))

    class Unit:
        def __init__(self):
            self.meta, self.notes, self.inputs = {}, [], []

        def refuse(self, why):
            raise RuntimeError(why)

        def note(self, m):
            self.notes.append(m)

        def add_input(self, p):
            self.inputs.append(p)

    plan = types.SimpleNamespace(lsts=['05h', '06h'])

    def bind(u=None):
        try:
            with patch((sublst_build, 'lst_run', lambda l: f'{runs}/Run_SLST{l[:2]}B')):
                return sublst_build.grouping_omission_table(plan, u or Unit(), gdir)
        except (RuntimeError, grouping_stage.StageRefusal) as e:
            return str(e)
    t = table('t', omit_v=True)
    record('I', t)
    record('V', t)
    u = Unit()
    om = bind(u)
    check('G6c: the grouping\'s one table read once (both Stokes), every merged detection in a cell it decides; recorded as '
          'inputs (table and coverage record)', isinstance(om, BG.Omission) and om.path == t and om.sha256 == sha(t)
          and u.inputs == [t, BG.cells_path(t)] and u.meta['grouping_omission']['sha256'] == sha(t), om)
    record('V', table('other'))
    got = bind()
    check('G6c: Stokes I and V groupings filtered by different tables REFUSE', 'different deep-omission decision tables' in
          str(got), got)
    record('V', t)
    write(f'{runs}/Run_SLST06B/pertie_detections.csv', f'cand_id\n{cid["06h"]}\nV_06h_2030-01-09T06_50MHz_0003\n')
    got = bind()
    check('G6c: a merged detection of a cell the table does not decide (a night it predates) REFUSES, naming the cell',
          '06h/50MHz/2030-01-09/V' in str(got) and 'have no verdict' in str(got), got)
    write(f'{runs}/Run_SLST06B/pertie_detections.csv', f'cand_id\n{cid["06h"]}\n')
    B = f'{d}/B'
    os.makedirs(B)
    shutil.copy(t, f'{B}/deep_omission.csv')
    write(f'{B}/deep_omission_summary.txt', f'1 detections omitted\ndecision table: {t}; 1 (lst, band, night, Stokes) omitted\n')
    u = Unit()
    try:
        sublst_build.check_merge_omission(B, om, u)
        got = 'bound'
    except RuntimeError as e:
        got = str(e)
    check('G6c: the merge named the grouping\'s table and its copy in the build has the recorded sha256: bound',
          got == 'bound' and u.meta['merge_omission']['sha256'] == sha(t), got)
    data = bytearray(open(f'{B}/deep_omission.csv', 'rb').read())
    data[-2] = ord('X') if data[-2] != ord('X') else ord('Y')                     # one byte changed
    open(f'{B}/deep_omission.csv', 'wb').write(bytes(data))
    try:
        sublst_build.check_merge_omission(B, om, Unit())
        got = 'bound'
    except RuntimeError as e:
        got = str(e)
    check('G6c: a copy in the build that differs by one byte from the recorded table REFUSES (the drop read another table)',
          'G6c' in got and 'read another table' in got and sha(t)[:12] in got, got)
    write(f'{B}/deep_omission_summary.txt', f'1 detections omitted\ndecision table: {d}/other/deep_omission.csv; 0 omitted\n')
    try:
        sublst_build.check_merge_omission(B, om, Unit())
        got = 'bound'
    except RuntimeError as e:
        got = str(e)
    check('G6c: a merge whose drop names another table REFUSES', 'G6c' in got and 'not the grouping' in got, got)


# ---- 8. the deep serve on a versioned run -----------------------------------------------------------------------------------
def test_deep():
    from exopipe.phase3.lib.serve import deep, flow, sublst_build
    d = f'{TMP}/deep'
    os.makedirs(f'{d}/real')
    real = legacy_run(f'{d}/real/Run_P3SX')
    write(f'{real}/judgements_V/judgements.jsonl', '{"line": 0}\n')
    # what the served-removals gate compares (a served version without a catalog or a source refuses): a row, a source
    for name in ('master_catalog.csv', 'selected_all.csv'):
        write(f'{real}/{name}', cat_text('VD_0'))
    write(f'{real}/source_catalogs_V/23MHz_sources_survivors.csv', 'source_id\nJ1\n')
    write(f'{real}/source_catalogs_I/README.txt', 'no Stokes I source in this stand-in\n')   # a served run holds both
    U = f'{d}/served/Run_P3SX'
    os.makedirs(os.path.dirname(U))
    os.symlink(real, U)
    rels = {'queue': 'judgements/queue_p3s3_V.txt', 'catalog': 'source_catalogs_V'}
    page = types.SimpleNamespace(key='V', kind='single', stokes='V',
                                 at=lambda f, root=None: os.path.join(root, rels[f]) if f in rels else None)
    plan = types.SimpleNamespace(U=U, U_src=U, run_name='Run_P3SX', parity=False, pages=[page], tier='deep', label='TEST',
                                 log_path=f'{U}/incremental.log', family='deep', out=f'{d}/out', retired=[])
    args = types.SimpleNamespace(carry_from=None, no_hub=False, retire_plan=None)
    calls, hooks = [], {}

    def build_index(u, R, publisher=False):
        calls.append(('index', R))
        write(f'{R}/page_index/manifest.json', '{}')
        if hooks.get('index'):
            hooks.pop('index')()

    def views(run, p, state, marker=True):
        calls.append(('views', p.U, marker))
        if not hooks.get('no_queue'):
            write(f'{p.U}/judgements/queue_p3s3_V.txt', hooks.get('queue', 'J1_05h_2025-01-01_23MHz\n'))  # page id
            write(f'{p.U}/source_catalogs_V/23MHz_sources_survivors.csv', 'source_id\nJ1\n')
        if hooks.get('views'):
            return hooks.pop('views')(run, p)
        return None

    def test_stage(run, p, state, name, root=None, probe=True):
        calls.append(('test', root))

    def start(run, p, state):
        calls.append(('start', os.path.realpath(p.U)))
    rec_dir = f'{d}/rec'

    def serve(stages):
        run = Run('serve', ['test'], rec_dir, CFG, config_sections=None)
        try:
            deep.run(args, run, plan, stages)
        finally:
            release_writers()
        return run
    stubs = [(flow, 'build_page_index', build_index), (flow, '_index_current', lambda R: '' if os.path.isfile(
                 f'{R}/page_index/manifest.json') else 'no index'), (deep, 'views_stage', views),
             (flow, 'test_stage', test_stage), (flow, 'start_stage', start),
             (flow, 'hub_stage', lambda run, p, s, remove=(): calls.append(('hub',) + tuple(remove))),
             (flow, 'verify_stage', lambda run, p: calls.append(('verify',)))]
    # the production config's APPROVED_SERVED_REMOVALS stay in force: they are Run_P3S5's, ignored by this run's switch
    stubs.append((CFG.paths, CFG.serve.RUN_ROOT_KEY['deep'], f'{d}/deeproot'))
    # the publishes below run under the configured MULTIPLES_RULE 'one-rule' (the views stage is stubbed; the retirement of
    # the multiples pages it makes is tests/test_retired_multiples.py's)
    default = [s for s in deep.STAGES if s not in deep.DEFAULT_OFF]
    with patch(*stubs):
        os.makedirs(scratch_root())                 # M1: the root under TMP before a run is made in it
        # THE DEEP TIER PUBLISHES ONLY THROUGH VERSIONS: a production (non-parity) serve of the unconverted run refuses,
        # naming the convert, nothing done; the dry form says so; a parity serve runs in place as before
        before = sorted(os.listdir(real))
        why = refuses(serve, default)
        check('a non-parity serve of an unconverted deep run: REFUSED (convert first), nothing done', why
              and f'{U} is not a versioned run: the deep tier publishes only through versions - convert first: '
              'exopipe3 serve --tier deep --run TEST --stages convert; without it the pass rewrites the served run in '
              'place; nothing done' in why and not calls and os.readlink(U) == real
              and sorted(os.listdir(real)) == before
              and not versions.all_versions(U), (why, calls))
        buf = io.StringIO()
        try:
            with contextlib.redirect_stdout(buf):
                deep.describe(types.SimpleNamespace(**dict(vars(plan), pages=[])), default, args)
        except Exception as e:                      # noqa: BLE001 - reported by the check
            buf.write(f'describe raised {type(e).__name__}: {e}')
        check('its dry form: WOULD REFUSE, convert first', f'  WOULD REFUSE: {U} is not a versioned run - convert '
              'first: exopipe3 serve --tier deep --run TEST' in buf.getvalue(), buf.getvalue())
        ran = []
        with patch((deep, 'in_place', lambda a, r, p, st: ran.append((p.parity, list(st))))):
            why = refuses(serve, default)
            with patch((plan, 'parity', True)):
                serve(default)
        check('the refusal comes before the in-place stages; a parity serve of the unconverted run runs them in place '
              'as before', why and 'convert first' in why and ran == [(True, default)], (why, ran))
        # a writer step started before the conversion (on the legacy run, no versions root yet) blocks it
        wp = writer_step(U, 4)
        ln = line_with(wp.stdout, 'LOCKED')
        with patch((CFG.serve, 'WRITER_LOCK_WAIT_S', 0.3)):
            run = serve(['convert'])
        u = run.units[-1]
        check('a writer step started before the conversion blocks it: G32 past serve.WRITER_LOCK_WAIT_S, nothing converted',
              ln and ln.split()[1] == os.path.abspath(U) and u.status == 'refused' and 'G32' in (u.reason or '')
              and os.readlink(U) == real and not versions.all_versions(U), (ln, u.status, u.reason))
        # convert: it waits for that writer; the legacy run's journal line written during the conversion (here: while the
        # page index is built) is caught up into the version; a writer step started during it waits, then writes the work
        # directory
        late = {}

        def during_convert():
            write(f'{real}/judgements_V/judgements.jsonl', '{"line": "during convert"}\n', mode='a')
            late['p'] = writer_step(U, 0)
            late['waits'] = line_with(late['p'].stderr, 'waits up to')
        hooks['index'] = during_convert
        t0 = time.time()
        run = serve(['convert'])
        waited = time.time() - t0
        wp.wait(30)
        out2, _ = late['p'].communicate(timeout=120)
        u = run.units[-1]
        v1 = versions.served(U)
        W = versions.work_path(U)
        check('the conversion waits for the writer step started before it (shared lock), then converts', waited >= 1.0
              and u.status == 'done' and wp.returncode == 0, (waited, u.status, u.reason))
        check('a writer step started during the conversion waits for it, then writes the work directory, never the version',
              late.get('waits') and out2.split() == ['LOCKED', W], (late.get('waits'), out2))
        check('convert (alone): U a pointer to the sealed clone, the legacy run the '
              'work directory, the journal line written during the conversion caught up',
              u.name == 'deep_Run_P3SX_convert' and u.status == 'done' and v1 is not None
              and os.path.isdir(W) and not os.path.exists(real) and versions.verify(v1)[0]
              and read(f'{U}/judgements_V/judgements.jsonl').splitlines() == ['{"line": 0}', '{"line": "during convert"}']
              and u.meta.get('journals') == ['judgements_V'], (u.status, u.reason, u.meta.get('caught_up')))
        run = serve(['convert'])
        check('convert twice: no-input, nothing changed', run.units[-1].status == 'no-input'
              and versions.served(U).vid == v1.vid, (run.units[-1].status, run.units[-1].reason))
        # a publish: a writer step wrote the work directory; a label is posted on the served version during the publish
        write(f'{W}/a.txt', 'C' * 100)
        write(f'{W}/new_product.csv', 'n\n')
        write(f'{W}/logs/build.log', f'DONE -> {W}\n')     # the pages builder names its output directory in its log
        calls.clear()

        def during_publish(run, p):
            write(f'{v1.run}/judgements_V/judgements.jsonl', '{"line": "during publish"}\n', mode='a')
            write(f'{v1.run}/judgements_I/judgements.jsonl', '{"first": "label on page I"}\n')   # a journal begun
        hooks['views'] = during_publish
        run = serve(default)
        v2 = versions.served(U)
        names = [x.name for x in run.units]
        check('a publish: the units in order, views and tests on the snapshot without a publish marker, start on U after the '
              'switch', names[0] == 'deep_Run_P3SX_snapshot' and 'deep_Run_P3SX_switch' in names
              and [c[0] for c in calls] == ['views', 'test', 'index', 'start', 'hub', 'verify']
              and calls[0][1] == v2.run and calls[0][2] is False and calls[1][1] == v2.run and calls[3][1] == v2.run,
              (names, calls))
        check('the new version holds the work directory\'s products; the old version is unchanged',
              v2.vid != v1.vid and read(f'{U}/a.txt') == 'C' * 100 and os.path.isfile(f'{U}/new_product.csv')
              and read(f'{v1.run}/a.txt') == 'A' * 100 and versions.verify(v1)[0] and versions.verify(v2)[0],
              (v2.vid, versions.verify(v1)))
        check('the served journal copied in, the line posted on the old version during the publish caught up',
              read(f'{U}/judgements_V/judgements.jsonl').splitlines() == ['{"line": 0}', '{"line": "during convert"}',
                                                                          '{"line": "during publish"}'],
              read(f'{U}/judgements_V/judgements.jsonl'))
        sw = [x for x in run.units if x.name == 'deep_Run_P3SX_switch'][0]
        check('the switch unit is done, its journal recorded with the old version\'s as its source', sw.status == 'done'
              and any(o.get('cls') == 'judgement_journal' or o.get('class') == 'judgement_journal' for o in sw.outputs),
              (sw.status, sw.reason, sw.outputs))
        check('the first label on a page during the publish (a journal begun on the old version after the snapshot) reaches '
              'the served version', read(f'{U}/judgements_I/judgements.jsonl') == '{"first": "label on page I"}\n'
              and sw.meta.get('journals') == ['judgements_I', 'judgements_V'], sw.meta.get('journals'))
        sn = [x for x in run.units if x.name == 'deep_Run_P3SX_snapshot'][0]
        check('a log naming the work directory is served as its writer wrote it (never rewritten), the publish sealed',
              sn.status == 'done' and sw.status == 'done' and read(f'{U}/logs/build.log') == f'DONE -> {W}\n'
              and 'public' not in sn.meta, (sn.status, sn.meta.keys(), read(f'{U}/logs/build.log')))
        # a journal begun on the old version across the switch (its POST held that journal's lock, which the switch did
        # not hold), and a label on the new version's page of it after the switch: merged, the old line first
        real_cu = sublst_build.catch_up

        def cu_then_late(prev_run, *a, **k):
            got = real_cu(prev_run, *a, **k)
            write(f'{prev_run}/judgements_Q/judgements.jsonl', '{"q": "old page, across the switch"}\n')
            write(f'{U}/judgements_Q/judgements.jsonl', '{"q": "new page, after the switch"}\n')
            return got
        with patch((sublst_build, 'catch_up', cu_then_late)):
            run = serve(default)
        sw = [x for x in run.units if x.name == 'deep_Run_P3SX_switch'][0]
        check('a journal begun on the old version across the switch: merged into the served version, the old line first',
              sw.status == 'done' and read(f'{U}/judgements_Q/judgements.jsonl').splitlines() == [
                  '{"q": "old page, across the switch"}', '{"q": "new page, after the switch"}']
              and sw.meta.get('late_journals') == {'judgements_Q': 1}, (sw.status, sw.reason, sw.meta.get('late_journals')))
        v2 = versions.served(U)
        # G33: a page the server reads naming the work directory, written after the snapshot (by the views stage), refuses
        # the seal; so does an absolute link into it - the writer makes it relative (the transient list's latest link)
        for what, hook in (('an HTML page naming the work directory', lambda run, p: write(
                               f'{p.U}/late.html', f'<a href="file://{W}/a.txt">written by the views stage</a>\n')),
                           ('an absolute link into the work directory', lambda run, p: os.symlink(
                               f'{W}/a.txt', f'{p.U}/TRANSIENT_LIST_P3SX_latest.csv'))):
            n, cur = len(versions.all_versions(U)), versions.served(U).vid
            hooks['views'] = hook
            run = serve(default)
            check(f'G33 in a publish: {what} - not sealed, the snapshot discarded, U unchanged',
                  any(x.status == 'refused' and 'G33' in (x.reason or '') for x in run.units)
                  and versions.served(U).vid == cur and len(versions.all_versions(U)) == n,
                  [(x.name, x.status, (x.reason or '')[:160]) for x in run.units])
        # THE SERVED-REMOVALS GATE: the work directory serves two catalog rows; a publish without one of them, which no record names,
        # refuses at the seal, naming it, the snapshot discarded, U unchanged, and the dry form says so; once the judge-again's report
        # names the rule it switches, its unit with the counts
        hooks.pop('views', None)
        write(f'{W}/master_catalog.csv', cat_text('VD_0', 'VD_1', 'VD_2'))
        write(f'{W}/selected_all.csv', cat_text('VD_0', 'VD_1', 'VD_2'))
        # the pass's union and singles tier of J1, from which the dry form derives the view the stub writes
        gin = [f'{W}/source_catalogs/23MHz_sources_survivors.csv',
               f'{W}/source_catalogs_V_wb/23MHz_sources_survivors.csv', f'{W}/judgements/queue_p3s3_V_wb.txt']
        write(gin[0], 'source_id,band,stokes,multiple\nJ1,23MHz,V,0\n')
        write(gin[1], 'source_id,band\nJ1,23MHz\n')
        write(gin[2], 'J1_05h_2025-01-01_23MHz\n')        # its tier queue, from which the dry form derives the queue
        run = serve(default)
        gcur = versions.served(U)
        check('the served-removals gate: rows added pass, three rows served', cat_ids(f'{U}/master_catalog.csv')
              == ['VD_0', 'VD_1', 'VD_2'] and gcur.vid != cur, [(x.name, x.status, (x.reason or '')[:200])
                                                                   for x in run.units])
        write(f'{W}/master_catalog.csv', cat_text('VD_0', 'VD_1'))
        write(f'{W}/selected_all.csv', cat_text('VD_0', 'VD_1'))
        write(f'{W}/{SR.REASON_REPORT}', 'rule,cand_id\n')
        gn, dry = len(versions.all_versions(U)), deep.removals_describe(U, plan.label)
        buf = io.StringIO()
        try:
            with contextlib.redirect_stdout(buf):          # (the stand-in page carries no family: no page scan)
                deep.describe(types.SimpleNamespace(**dict(vars(plan), pages=[])), default, args)
        except Exception as e:                      # noqa: BLE001 - reported by the check
            buf.write(f'describe raised {type(e).__name__}: {e}')
        fault = 'on no page : VD_2 (): unexplained - '
        check('serve --dry-run (describe) prints the dry form: it would refuse the switch, naming the row',
              'REFUSES: 1 losses without an approved rule' in buf.getvalue() and fault in buf.getvalue(), buf.getvalue())
        run = serve(default)
        sw = [x for x in run.units if x.name == 'deep_Run_P3SX_switch'][0]
        check('a served row the work directory lost without a cause: the switch refused at the seal (served_removals_approved), the '
              'row named, the snapshot discarded, U unchanged; the dry form would refuse, naming it',
              sw.status == 'refused' and (sw.reason or '').startswith('served_removals_approved: the version') and fault in sw.reason
              and versions.served(U).vid == gcur.vid and len(versions.all_versions(U)) == gn
              and 'REFUSES: 1 losses without' in dry[0] and fault in dry[0], (sw.status, sw.reason, dry))
        write(f'{W}/{SR.REASON_REPORT}', 'rule,cand_id\ntable,VD_2\n')
        dry = deep.removals_describe(U, plan.label)
        run = serve(default)
        sw = [x for x in run.units if x.name == 'deep_Run_P3SX_switch'][0]
        count = f'  table: 1 detections ({SR.RULES["table"]}: {", ".join(CFG.ruled(SR.RULES["table"]))})'
        check('its rule named by the judge-again: the dry form says that the switch passes; it switches, its unit with the counts',
              'the switch passes this check' in dry[0] and f'  {count}' in dry and sw.status == 'done'
              and versions.served(U).vid != gcur.vid and cat_ids(f'{U}/master_catalog.csv') == ['VD_0', 'VD_1']
              and count in '\n'.join(sw.notes) and os.path.isfile(f'{os.path.dirname(versions.served(U).run)}/{SR.LIST_FILE}')
              and sw.meta.get('served_removals')['pages']['catalog, Stokes V']['causes'] == {'table': [1, 0]},
              (dry, sw.status, sw.reason, sw.notes[-1:], sw.meta.get('served_removals')))
        # a served queue's source the new queue no longer names (its catalog source kept): refused at the seal, named
        gq, gn = versions.served(U), len(versions.all_versions(U))
        hooks['queue'] = 'J2_05h_2025-01-01_23MHz\n'
        run = serve(default)
        hooks.pop('queue')
        sw = [x for x in run.units if x.name == 'deep_Run_P3SX_switch'][0]
        check('a source the served queue names that the new queue drops: the switch refused at the seal, the page and the source '
              'named, the snapshot discarded, U unchanged', sw.status == 'refused'
              and '  V J1: J1 (23MHz): unexplained - ' in (sw.reason or '') and versions.served(U).vid == gq.vid and len(versions.all_versions(U)) == gn,
              (sw.status, (sw.reason or '')[:600]))
        for p in gin:
            os.remove(p)
            if not os.listdir(os.path.dirname(p)):
                os.rmdir(os.path.dirname(p))
        for name in ('master_catalog.csv', 'selected_all.csv'):
            write(f'{W}/{name}', cat_text('VD_0'))
        versions.switch(U, v2, note='back')
        n, cur = len(versions.all_versions(U)), versions.served(U).vid
        # G32 in a publish: a writer step holds the lock past the wait; the snapshot refuses, the coalescing slot is free
        from exopipe.phase3.lib.serve import coalesce
        wp = writer_step(U, 3)
        ln = line_with(wp.stdout, 'LOCKED')
        with patch((CFG.serve, 'WRITER_LOCK_WAIT_S', 0.3)):
            run = serve(default)
        wp.wait(30)
        slot = coalesce.slot_for(U)
        fd = slot._try_lock()
        if fd is not None:
            os.close(fd)
        check('G32 in a publish: the snapshot refuses, nothing published, the coalescing slot free (no build pending)',
              ln and ln.split()[1] == W and any(x.name == 'deep_Run_P3SX_snapshot' and x.status == 'refused'
                                                and 'G32' in (x.reason or '') for x in run.units)
              and versions.served(U).vid == cur and len(versions.all_versions(U)) == n and fd is not None
              and not slot.pending(), (ln, [(x.name, x.status, (x.reason or '')[:120]) for x in run.units]))
        # a refused stage before the switch discards the snapshot
        n = len(versions.all_versions(U))
        hooks['no_queue'] = True
        run = serve(default)
        hooks.pop('no_queue')
        check('a version without a page\'s queue: the seal refuses, the snapshot discarded, U unchanged',
              any(x.status == 'refused' and 'switch' in x.name for x in run.units) and versions.served(U).vid == v2.vid
              and len(versions.all_versions(U)) == n, ([(x.name, x.status, x.reason) for x in run.units]))
        # another serve switches U during this publish: refused, discarded
        other = versions.begin(U, note='another serve')
        write(os.path.join(other.run, 'a.txt'), 'other')
        for name in ('master_catalog.csv', 'selected_all.csv'):          # what the served-removals gate compares
            write(os.path.join(other.run, name), cat_text('VD_0'))
        write(os.path.join(other.run, 'source_catalogs_V/23MHz_sources_survivors.csv'), 'source_id\nJ1\n')
        write(os.path.join(other.run, 'source_catalogs_I/README.txt'), 'no Stokes I source\n')
        orec = versions.seal(other, note='another serve')

        def switch_away(run, p):
            versions.switch(U, other, note='another serve', record=orec)
        hooks['views'] = switch_away
        run = serve(default)
        check('U switched by another serve during the publish: the switch refuses, the snapshot discarded',
              any(x.status == 'refused' and 'whose journals the snapshot holds' in (x.reason or '') for x in run.units)
              and versions.served(U).vid == other.vid and len(versions.all_versions(U)) == n + 1,
              [(x.name, x.status, (x.reason or '')[:120]) for x in run.units])
        # U serving a version without master_catalog.csv (a wrong path, not "nothing served"): the gate refuses
        bare = versions.begin(U, note='a version without a catalog')
        write(os.path.join(bare.run, 'a.txt'), 'bare')
        versions.switch(U, bare, note='bare', record=versions.seal(bare, note='bare'))
        nb = len(versions.all_versions(U))
        run = serve(default)
        check('U serving a version without master_catalog.csv: the switch refuses at the seal '
              '(served_removals_approved), the snapshot discarded, U unchanged',
              any(x.status == 'refused' and 'holds no master_catalog.csv' in (x.reason or '') for x in run.units)
              and versions.served(U).vid == bare.vid and len(versions.all_versions(U)) == nb,
              [(x.name, x.status, (x.reason or '')[:160]) for x in run.units])
        # U serving a version without source_catalogs_I (its rows and V sources there): the gate refuses, never "nothing
        # of it served"
        noI = versions.begin(U, note='a version without source_catalogs_I')
        for name in ('master_catalog.csv', 'selected_all.csv'):
            write(os.path.join(noI.run, name), cat_text('VD_0'))
        write(os.path.join(noI.run, 'source_catalogs_V/23MHz_sources_survivors.csv'), 'source_id\nJ1\n')
        versions.switch(U, noI, note='noI', record=versions.seal(noI, note='noI'))
        nb = len(versions.all_versions(U))
        run = serve(default)
        check('U serving a version without source_catalogs_I: the switch refuses at the seal, the snapshot discarded, '
              'U unchanged', any(x.status == 'refused' and 'holds no source_catalogs_I - a served version is compared '
                               'whole' in (x.reason or '') for x in run.units)
              and versions.served(U).vid == noI.vid and len(versions.all_versions(U)) == nb,
              [(x.name, x.status, (x.reason or '')[:160]) for x in run.units])
        versions.switch(U, v2, note='back')
        # a failed catch-up after the switch is owed; the next serve completes it first
        real_cu = sublst_build.catch_up
        state = {'n': 0}

        def failing(*a, **k):
            state['n'] += 1
            raise OSError('stand-in: the catch-up failed')
        hooks['views'] = lambda run, p: write(f'{v2.run}/judgements_V/judgements.jsonl', '{"line": "owed"}\n', mode='a')
        with patch((sublst_build, 'catch_up', failing)):
            run = serve(default)
        v3 = versions.served(U)
        owed = versions.owed_catchup(U)
        check('a failed catch-up after the switch: refused, OWED recorded with the deep journals, U on the new version',
              v3.vid != v2.vid and owed and owed['from_version'] == v2.vid and 'judgements_V' in owed['journals']
              and any('OWED' in (x.reason or '') for x in run.units) and 'start' not in [c[0] for c in calls[-1:]],
              (owed, [(x.name, x.status) for x in run.units]))
        run = serve(default)
        cu = [x for x in run.units if x.name == 'deep_Run_P3SX_catchup']
        check('the next serve completes the owed catch-up first, then publishes', cu and cu[0].status == 'done'
              and versions.owed_catchup(U) is None and '{"line": "owed"}' in read(f'{U}/judgements_V/judgements.jsonl')
              and sublst_build.catch_up is real_cu, [(x.name, x.status, (x.reason or '')[:100]) for x in run.units])
        # a partial stage selection on a versioned run refuses
        why = refuses(serve, ['views'])
        check('views without test and start on a versioned run: refused', why and 'not selected' in why, why)
        # retire for deep
        run = serve(['retire'])
        r = run.units[-1]
        check('retire runs for the deep run (a dry run: its plan written)', r.name == 'deep_Run_P3SX_retire'
              and r.status == 'done' and os.path.isfile(r.meta.get('plan', '')), (r.name, r.status, r.reason))
        # --retire-apply (the per-hour driver's daily job): the dry run, then exactly its plan applied in the same unit
        before, now_served = [v.vid for v in versions.all_versions(U)], versions.served(U).vid
        args.retire_apply = True
        try:
            run = serve(['retire'])
        finally:
            args.retire_apply = False
        r = run.units[-1]
        after = [v.vid for v in versions.all_versions(U)]
        check('retire --retire-apply: the planned versions retired, the served one kept',
              r.status == 'done' and os.path.isfile(r.meta.get('plan', '')) and r.meta.get('planned') == r.meta.get('retired')
              and len(r.meta['planned']) == len(before) - len(after) and not set(r.meta['planned']) & set(after)
              and versions.served(U).vid == now_served and now_served in after,
              (r.status, r.reason, r.meta, before, after))
    # parity convert refuses
    pplan = types.SimpleNamespace(**dict(vars(plan), parity=True, U=f'{d}/parity/Run_P3SX'))
    os.makedirs(pplan.U)
    run = Run('serve', ['test'], rec_dir, CFG, config_sections=None)
    deep.run(args, run, pplan, ['convert'])
    release_writers()
    check('convert of a parity serve: refused', run.units[-1].status == 'refused' and 'parity' in run.units[-1].reason,
          (run.units[-1].status, run.units[-1].reason))


# ---- 9. cli: an injected run with --out U ---------------------------------------------------------------------------------
def test_switch_to():
    """serve --tier deep --switch-to VERSION (lib/serve/deep.switch_to, steps/serve.switch_to)."""
    from exopipe.phase3 import cli
    from exopipe.phase3.lib.serve import coalesce, deep, exclusion_gate, flow, journals, sublst_build
    from exopipe.phase3.lib.serve import plan as planmod
    from exopipe.phase3.steps import serve as step
    d = f'{TMP}/switch_to'
    os.makedirs(f'{d}/real')
    real = legacy_run(f'{d}/real/Run_P3SX')
    write(f'{real}/judgements_V/judgements.jsonl', '{"line": 0}\n')

    def catalogs(R, rows, sources):
        for name in ('master_catalog.csv', 'selected_all.csv'):
            write(f'{R}/{name}', cat_text(*rows))
        write(f'{R}/source_catalogs_V/23MHz_sources_survivors.csv', 'source_id\n' + ''.join(f'{x}\n' for x in sources))
        write(f'{R}/judgements/queue_p3s3_V.txt', ''.join(f'{x}_05h_2025-01-01_23MHz\n' for x in sources))
    catalogs(real, ('VD_0', 'VD_1'), ('J1', 'J2'))
    write(f'{real}/source_catalogs_I/README.txt', 'no Stokes I source in this stand-in\n')
    U = f'{d}/served/Run_P3SX'
    os.makedirs(os.path.dirname(U))
    os.symlink(real, U)
    rels = {'queue': 'judgements/queue_p3s3_V.txt', 'catalog': 'source_catalogs_V'}
    page = types.SimpleNamespace(key='V', kind='single', stokes='V', extra_argv=lambda *a, **k: [],
                                 at=lambda f, root=None: os.path.join(root, rels[f]) if f in rels else None)
    plan = types.SimpleNamespace(U=U, U_src=U, run_name='Run_P3SX', parity=False, pages=[page], tier='deep', label='TEST',
                                 log_path=f'{U}/incremental.log', family='deep', out=f'{d}/out', gates=[],
                                 retired=[])
    hooks, excluded = {}, set()

    def views(run, p, state, marker=True):
        if hooks.get('views'):
            hooks.pop('views')(run, p)

    def build_index(u, R, publisher=False):
        write(f'{R}/page_index/manifest.json', '{}')
        if hooks.get('index'):
            hooks.pop('index')()

    def runs_as(fn, *a):
        run = Run('serve', ['test'], f'{d}/rec', CFG, config_sections=None)
        try:
            fn(run, *a)
        finally:
            release_writers()
        return run

    def publish():
        pargs = types.SimpleNamespace(carry_from=None, no_hub=False, retire_plan=None)
        return runs_as(lambda run: deep.run(pargs, run, plan, [s for s in deep.STAGES if s not in deep.DEFAULT_OFF]))

    def back(vid):
        return runs_as(deep.switch_to, plan, vid)

    def tree(R):
        paths = [os.path.join(p, f) for p, _, fs in os.walk(R) for f in fs]
        return {os.path.relpath(x, R): os.readlink(x) if os.path.islink(x) else read(x) for x in paths}
    ex = types.SimpleNamespace(is_excluded=lambda lst, band, date: (lst, band, date) in excluded)
    stubs = [(flow, 'build_page_index', build_index), (deep, 'views_stage', views),
             (flow, '_index_current', lambda R: '' if os.path.isfile(f'{R}/page_index/manifest.json') else 'no index'),
             (flow, 'test_stage', lambda *a, **k: None), (flow, 'start_stage', lambda *a: None),
             (flow, 'hub_stage', lambda *a, **k: None), (flow, 'verify_stage', lambda *a: None),
             (exclusion_gate, 'fresh_exclusions', lambda tier=None: ex),
             (CFG.paths, CFG.serve.RUN_ROOT_KEY['deep'], f'{d}/deeproot'),
             (CFG.catalog_grouping, 'MULTIPLES_RULE', 'production')]
    J = 'judgements_V/judgements.jsonl'
    with patch(*stubs):
        os.makedirs(scratch_root())
        why = refuses(back, '20260101T000000Z')
        check('--switch-to on a run that is not versioned: refused (convert first), nothing done', why
              and 'is not a versioned run, it has no earlier version - convert first' in why and os.readlink(U) == real, why)
        runs_as(lambda run: deep.convert_stage(run, plan))
        v1, W = versions.served(U), versions.work_path(U)
        # the newer state: J2 and its row gone (by the tables), VD_2 and J3 new; a label on a page first labelled since
        catalogs(W, ('VD_0', 'VD_2'), ('J1', 'J3'))
        write(f'{W}/{SR.REASON_REPORT}', 'rule,cand_id\ntable,VD_1\ntable,J2\n')
        pub = publish()
        v2 = versions.served(U)
        check('the fixture: a second version is served, without J2 and VD_1', v2.vid != v1.vid
              and cat_ids(f'{U}/master_catalog.csv') == ['VD_0', 'VD_2'],
              [(x.name, x.status, (x.reason or '')[:300]) for x in pub.units])
        write(f'{U}/{J}', '{"line": "on v2"}\n', mode='a')
        write(f'{U}/judgements_I/judgements.jsonl', '{"first": "page I, on v2"}\n')

        # ---- the refusals: nothing changed by any of them, the dry form says the same
        state = {'link': os.readlink(U), 'v1': tree(v1.run), 'v2': tree(v2.run), 'W': tree(W)}

        def unchanged():
            return (os.readlink(U) == state['link'] and tree(v1.run) == state['v1'] and tree(v2.run) == state['v2']
                    and tree(W) == state['W'] and coalesce.slot_for(U).builder() is None)

        def refused_both(what, vid, words, by_unit=True):
            dry = '\n'.join(deep.describe_switch_to(plan, vid))
            why, run = None, None
            try:
                run = back(vid)
            except Refusal as e:
                why = str(e)
            u = run.units[-1] if run and run.units else None
            if u is not None:
                why = u.reason if u.status == 'refused' else None
            check(f'--switch-to {what}: refused{" (its unit)" if by_unit else ""}, the dry form WOULD REFUSE, nothing changed',
                  why and words in why and (u is not None) == by_unit and 'WOULD REFUSE: ' in dry
                  and words in dry.split('WOULD REFUSE: ', 1)[1] and 'would switch' not in dry and unchanged(), (why, dry))
        refused_both('an unknown version', '20260101T000000Z', f'no version of {U}; its versions: {v1.vid}, {v2.vid} '
                     f'({v2.vid} is served)', by_unit=False)
        refused_both('the version served now', v2.vid, f'serves version {v2.vid} already')
        other = versions.begin(U, note='another build')
        write(f'{other.run}/a.txt', 'other')
        refused_both('a version not sealed', other.vid, 'is not sealed')
        versions.seal(other, note='another build')
        refused_both('a sealed version never served', other.vid, 'was never served')
        excluded.add(('05h', '23MHz', '2025-01-01'))
        refused_both('a version showing rows on a cell excluded today', v1.vid, f'page V of version {v1.vid} shows rows on '
                     f'cells excluded today')
        excluded.clear()
        os.rename(f'{v1.run}/judgements/queue_p3s3_V.txt', f'{d}/q')
        state['v1'] = tree(v1.run)
        refused_both('a version without a page\'s queue', v1.vid, f'version {v1.vid} holds no judgements/queue_p3s3_V.txt: page '
                     f'V cannot be built on it')
        os.rename(f'{d}/q', f'{v1.run}/judgements/queue_p3s3_V.txt')
        os.rename(f'{v1.run}/source_catalogs_V', f'{d}/c')
        state['v1'] = tree(v1.run)
        refused_both('a version without a page\'s catalog', v1.vid, f'version {v1.vid} holds no source_catalogs_V: page V '
                     f'cannot be built on it')
        os.rename(f'{d}/c', f'{v1.run}/source_catalogs_V')
        st = os.stat(f'{v1.run}/sub/b.csv')
        good = read(f'{v1.run}/sub/b.csv')
        write(f'{v1.run}/sub/b.csv', good.replace('1', '7'))
        os.utime(f'{v1.run}/sub/b.csv', ns=(st.st_atime_ns, st.st_mtime_ns))      # size and time as sealed: content only
        state['v1'] = tree(v1.run)
        run = back(v1.vid)
        u = run.units[-1]
        check('--switch-to a version whose content is not its manifest\'s (size and time as sealed): refused, nothing changed',
              u.status == 'refused' and 'not switched: ' in u.reason and 'sub/b.csv' in u.reason and unchanged(),
              (u.status, u.reason))
        write(f'{v1.run}/sub/b.csv', good)
        os.utime(f'{v1.run}/sub/b.csv', ns=(st.st_atime_ns, st.st_mtime_ns))
        state['v1'] = tree(v1.run)
        slot = coalesce.slot_for(U)
        fd = slot._try_lock()                              # a publish of U holds the slot
        t0 = time.time()
        why = refuses(back, v1.vid)
        os.close(fd)
        check('--switch-to while a publish holds the slot: refused at once, no request left to it, nothing changed', why
              and f'a publish of {U} runs' in why and time.time() - t0 < 5 and not slot.pending() and unchanged(), why)
        why = refuses(runs_as, deep.switch_to, types.SimpleNamespace(**dict(vars(plan), parity=True)), v1.vid)
        check('--switch-to of a parity serve: refused', why and 'a parity serve serves its mirror in place' in why
              and unchanged(), why)

        # ---- the step: the option runs alone, for the deep tier, behind the plan's gates
        def cmd(*argv):
            sp = argparse.ArgumentParser(prog='exopipe3 serve')
            step.add_arguments(sp)
            cli._common(sp, step)
            return sp.parse_args(list(argv))
        made = []

        def make(args, out):
            made.append(args.switch_to)
            return plan
        for what, argv, words in (
                ('a stage', ['--tier', 'deep', '--run', 'P3SX', '--switch-to', v1.vid, '--stages', 'start'], '--stages given'),
                ('--no-hub', ['--tier', 'deep', '--run', 'P3SX', '--switch-to', v1.vid, '--no-hub'], '--no-hub given'),
                ('a Stokes', ['--tier', 'deep', '--run', 'P3SX', '--switch-to', v1.vid, '--stokes', 'V'], '--stokes given'),
                ('an empty value', ['--tier', 'deep', '--run', 'P3SX', '--switch-to', ''], 'names no version (an empty value)'),
                ('a blank value', ['--tier', 'deep', '--run', 'P3SX', '--switch-to', ' '], 'names no version (an empty value)'),
                ('another tier', ['--tier', 'snapshot', '--switch-to', v1.vid], 'is the deep and the sub-LST tier\'s')):
            with patch((planmod, 'make', make)):
                why = refuses(runs_as, lambda run: step.run(cmd(*argv), run))
            check(f'--switch-to with {what}: refused before the plan is made', why and words in why and not made
                  and unchanged(), (why, made))
        alone = cmd('--tier', 'deep', '--run', 'P3SX', '--switch-to', v1.vid)
        with patch((planmod, 'make', make), (plan, 'gates', [('G25', 'another host')])):
            why = refuses(runs_as, lambda run: step.run(alone, run))
        check('--switch-to behind the plan\'s gates (G25): refused', why == 'G25: another host' and unchanged(), why)

        # ---- the dry run, then the switch, a label posted on the version left during it
        run = Run('serve', ['test'], f'{d}/rec', CFG, config_sections=None)
        run.dry_run = True
        buf = io.StringIO()
        with patch((planmod, 'make', make), (flow, 'print_plan_header', lambda p, s: None)), \
                contextlib.redirect_stdout(buf):
            step.run(alone, run)
        dry = buf.getvalue()
        check('the dry form: the versions, what is served no longer and again, the notes; nothing changed',
              f'would switch {U} from version {v2.vid} back to {v1.vid}' in dry and 'WOULD REFUSE' not in dry
              and f'served by {v2.vid} and not by {v1.vid}: 1 catalog rows, 1 of 2 sources and 1 of 2 queue entries; served by '
              f'{v1.vid} and not by {v2.vid}: 1 catalog rows, 1 of 2 sources and 1 of 2 queue entries' in dry
              and 'keeps the newer state' in dry and 'is a separate step after this one' in dry and not run.units
              and unchanged(), dry)

        def label_during():                                # posted while the version's content is read
            write(f'{v2.run}/{J}', '{"line": "during the switch"}\n', mode='a')
            write(f'{v2.run}/judgements_Q/judgements.jsonl', '{"first": "page Q, during the switch"}\n')
            slot.request('a publish asked for meanwhile')
        pointed = versions.switch

        def begun_at_the_switch(*a, **k):                  # a page's first label, after the journals to lock were listed
            write(f'{v2.run}/judgements_R/judgements.jsonl', '{"first": "page R, at the switch"}\n')
            return pointed(*a, **k)
        hooks['index'] = label_during
        out, err = io.StringIO(), io.StringIO()
        with patch((planmod, 'make', make), (versions, 'switch', begun_at_the_switch)), contextlib.redirect_stderr(err), \
                contextlib.redirect_stdout(out):
            run = runs_as(lambda run: step.run(alone, run))
        u = run.units[-1]
        check('--switch-to: U names the earlier version again, its content as sealed', [x.name for x in run.units] == [
              'deep_Run_P3SX_switch_to'] and u.status == 'done' and versions.served(U).vid == v1.vid
              and versions.verify(v1)[0] and cat_ids(f'{U}/master_catalog.csv') == ['VD_0', 'VD_1'],
              (u.status, u.reason))
        check('every label of the version left is served: posted on it since the publish, during the switch, on pages first '
              'labelled on it', read(f'{U}/{J}').splitlines() == ['{"line": 0}', '{"line": "on v2"}',
                                                                  '{"line": "during the switch"}']
              and read(f'{U}/judgements_I/judgements.jsonl') == '{"first": "page I, on v2"}\n'
              and read(f'{U}/judgements_Q/judgements.jsonl') == '{"first": "page Q, during the switch"}\n'
              and os.path.isfile(f'{U}/judgements_R/judgements.jsonl')
              and read(f'{U}/judgements_R/judgements.jsonl') == '{"first": "page R, at the switch"}\n'
              and list(u.meta.get('late_journals') or ()) == ['judgements_R'],
              (read(f'{U}/{J}'), sorted(os.listdir(U)), u.meta.get('late_journals')))
        check('it says, on the screen and in its unit, that the work directory keeps the newer state and that the former page '
              'entries are a step of their own, by its command', all(any(w in x for x in u.notes) and w in out.getvalue() for w in (
                  'keeps the newer state', 'is a separate step after this one',
                  '(exopipe3 serve --tier deep --run TEST --stages restore-pages)')), (out.getvalue(), u.notes))
        diff = u.meta.get('differences') or {}
        check('the unit records the versions, the journals, and by name the sources and queue entries served no longer and again',
              u.meta.get('version') == v1.vid and u.meta.get('previous') == v2.vid
              and u.meta.get('journals') == ['judgements_I', 'judgements_Q', 'judgements_V']
              and diff.get('no_longer_served') == {'rows': 1, 'sources': ['V/23MHz:J3'],
                                                   'queues': ['queue_p3s3_V.txt V/23MHz:J3']}
              and diff.get('served_again') == {'rows': 1, 'sources': ['V/23MHz:J2'],
                                               'queues': ['queue_p3s3_V.txt V/23MHz:J2']}, u.meta)
        check('the work directory and the version left are as they were (its two labels aside)', tree(W) == state['W']
              and {k: x for k, x in tree(v2.run).items() if not k.startswith('judgements_')}
              == {k: x for k, x in state['v2'].items() if not k.startswith('judgements_')})
        check('a publish requested during the switch: named, its request kept', slot.pending()
              and 'was requested while the switch' in err.getvalue(), err.getvalue())
        slot._take()

        # ---- the next publish serves the work directory again, every label with it
        pub = publish()
        v3 = versions.served(U)
        check('the next publish serves the work directory\'s newer state again, the labels with it', v3.vid not in (
              v1.vid, v2.vid) and cat_ids(f'{U}/master_catalog.csv') == ['VD_0', 'VD_2']
              and read(f'{U}/{J}').splitlines()[-1] == '{"line": "during the switch"}'
              and os.path.isfile(f'{U}/judgements_Q/judgements.jsonl'), [(x.name, x.status, x.reason) for x in pub.units])

        # ---- U switched by another while the content is read; a failed catch-up is owed, the next one completes it first
        hooks['index'] = lambda: versions.switch(U, v2, note='another')
        run = back(v1.vid)
        u = run.units[-1]
        check('U switched by another process meanwhile: refused, the other\'s version served', u.status == 'refused'
              and f'names {v2.vid}, not {v3.vid} as when this began' in u.reason and versions.served(U).vid == v2.vid,
              (u.status, u.reason))
        real_cu = sublst_build.catch_up

        def failing(*a, **k):                              # (and a line written past the locks: only the old version has it)
            write(f'{v2.run}/{J}', '{"line": "owed"}\n', mode='a')
            raise OSError('stand-in: the catch-up failed')
        write(f'{U}/{J}', '{"line": "before the switch"}\n', mode='a')
        with patch((sublst_build, 'catch_up', failing)):
            run = back(v1.vid)
        u, owed = run.units[-1], versions.owed_catchup(U)
        check('a failed catch-up: the switch made, the catch-up OWED; what was posted before the switch is served', u.status
              == 'refused' and 'OWED' in u.reason and versions.served(U).vid == v1.vid and owed
              and owed['from_version'] == v2.vid and '{"line": "owed"}' not in read(f'{U}/{J}')
              and read(f'{U}/{J}').count('{"line": "before the switch"}') == 1, (u.status, u.reason, owed))
        dry = '\n'.join(deep.describe_switch_to(plan, v3.vid))

        def refusing(*a, **k):
            raise Refusal('stand-in: the catch-up refused')
        with patch((sublst_build, 'catch_up', refusing)):
            run = back(v3.vid)
        check('an owed catch-up that fails again stops the switch: U unchanged, still owed', [(x.name, x.status) for x in
              run.units] == [('deep_Run_P3SX_catchup', 'refused')] and versions.served(U).vid == v1.vid
              and versions.owed_catchup(U), [(x.name, x.status, x.reason) for x in run.units])
        run = back(v3.vid)
        check('the next --switch-to completes the owed catch-up first (its dry form says so), then switches', [
              (x.name, x.status) for x in run.units] == [('deep_Run_P3SX_catchup', 'done'), ('deep_Run_P3SX_switch_to', 'done')]
              and f'first the owed journal catch-up of version {v2.vid} into {v1.vid}' in dry
              and versions.served(U).vid == v3.vid and versions.owed_catchup(U) is None
              and '{"line": "owed"}' in read(f'{U}/{J}'), ([(x.name, x.status, x.reason) for x in run.units], dry))
        # the labels cannot be copied before the switch: refused, nothing switched, nothing owed
        write(f'{U}/{J}', '{"line": "not copied"}\n', mode='a')
        for what, exc in (('fails', OSError(28, 'stand-in: no space left')), ('refuses', Refusal('stand-in: placement'))):
            def no_copy(*a, **k):
                raise exc
            with patch((journals, 'returned_labels', no_copy)):
                run = back(v1.vid)
            u = run.units[-1]
            check(f'the copy of the labels before the switch {what}: refused, U unchanged, nothing owed', u.status == 'refused'
                  and f'not switched: the labels of {v3.run} could not be copied into version {v1.vid}' in u.reason
                  and 'stand-in' in u.reason and versions.served(U).vid == v3.vid and versions.owed_catchup(U) is None,
                  (u.status, u.reason))
        # a version left whose catalogs cannot be read is what a switch back is for: named, not a refusal
        os.remove(f'{v3.run}/master_catalog.csv')
        run = back(v1.vid)
        u = run.units[-1]
        check('the version left lost its master_catalog.csv: stated, the switch made', u.status == 'done'
              and versions.served(U).vid == v1.vid and any(f'version {v3.vid} holds no master_catalog.csv - nothing of it is '
                                                           f'counted' in x for x in u.notes), (u.status, u.reason, u.notes))
        write(f'{v3.run}/selected_all.csv', 'other\nVD_0\n')          # no cand_id column: its rows cannot be read
        out = '\n'.join(deep.describe_switch_to(plan, v3.vid))
        check('a version that cannot be read for the comparison: named, no refusal', 'could not be compared (Refusal: ' in out
              and 'has no column cand_id' in out and f'would switch {U}' in out and 'WOULD REFUSE' not in out, out)


def killed_at(points, sig, fn):
    """fn() in a child process that gets the signal ``sig`` at a point: ``points(kill)`` returns the patch items (patch) that
    call kill() there. Returns True when the child ended by it (SIGINT: as the KeyboardInterrupt it raises)."""
    sys.stdout.flush()
    pid = os.fork()
    if pid == 0:
        code = 98
        try:
            null = os.open(os.devnull, os.O_WRONLY)
            os.dup2(null, 1)
            os.dup2(null, 2)
            signal.signal(signal.SIGINT, signal.default_int_handler)

            def kill():
                os.kill(os.getpid(), sig)
                time.sleep(30)                             # (the interrupt is raised here at once)
            for item in points(kill):                      # one by one: a later one wraps the earlier (the child ends anyway)
                setattr(*item())
            fn()
            code = 97
        except KeyboardInterrupt:
            code = 42
        finally:
            os._exit(code)
    st = os.waitpid(pid, 0)[1]
    return (os.WIFSIGNALED(st) and os.WTERMSIG(st) == sig) if sig == signal.SIGKILL else \
        (os.WIFEXITED(st) and os.WEXITSTATUS(st) == 42)


def at(mod, name, kill, after=False, only=lambda *a: True, do=None, nth=1):
    """A patch item, made when it is applied: ``mod.name`` that calls ``do()`` and then kill() before (``after``: after) its
    ``nth`` call for which ``only(*args)`` holds."""
    def make():
        real, left = getattr(mod, name), [nth]

        def w(*a, **k):
            left[0] -= bool(only(*a))
            now = not left[0] and only(*a)
            if now:
                if do:
                    do()
                if not after and kill:
                    kill()
            got = real(*a, **k)
            if now and after and kill:
                kill()
            return got
        return mod, name, w
    return make


def test_killed_switch():
    """No label is lost, and none is served twice, whatever moment a switch of the deep run is killed at (SIGKILL, SIGINT): what
    was posted before the switch is served without a further command; a rerun or the next publish completes the rest first."""
    from exopipe.phase3.core import placement
    from exopipe.phase3.lib.serve import deep, flow, journals
    page_j, conflicts = 'judgements_V/judgements.jsonl', 'judgements_V/merge_conflicts.jsonl'
    rels = {'queue': 'judgements/queue_p3s3_V.txt', 'catalog': 'source_catalogs_V'}
    page = types.SimpleNamespace(key='V', kind='single', stokes='V', extra_argv=lambda *a, **k: [],
                                 at=lambda f, root=None: os.path.join(root, rels[f]) if f in rels else None)
    ex = types.SimpleNamespace(is_excluded=lambda lst, band, date: False)

    def world(name):
        d = f'{TMP}/killed/{name}'
        os.makedirs(f'{d}/real')
        real, U = legacy_run(f'{d}/real/Run_P3SX'), f'{d}/served/Run_P3SX'
        write(f'{real}/{page_j}', '{"line": 0}\n')
        for f in ('master_catalog.csv', 'selected_all.csv'):
            write(f'{real}/{f}', cat_text('VD_0'))
        write(f'{real}/source_catalogs_V/23MHz_sources_survivors.csv', 'source_id\nJ1\n')
        write(f'{real}/source_catalogs_I/README.txt', 'no Stokes I source in this stand-in\n')
        write(f'{real}/{rels["queue"]}', 'J1_05h_2025-01-01_23MHz\n')
        os.makedirs(os.path.dirname(U))
        os.symlink(real, U)
        plan = types.SimpleNamespace(U=U, U_src=U, run_name='Run_P3SX', parity=False, pages=[page], tier='deep', label='TEST',
                                     log_path=f'{U}/incremental.log', family='deep', out=f'{d}/out', gates=[], retired=[])

        def runs(fn, *a):
            run = Run('serve', ['test'], f'{d}/rec', CFG, config_sections=None)
            try:
                fn(run, *a)
            finally:
                release_writers()
            return run
        pargs = types.SimpleNamespace(carry_from=None, no_hub=False, retire_plan=None)
        # the function that copies the labels before the switch, and which call of append_between is the copy after it
        w = types.SimpleNamespace(U=U, plan=plan, real=real, want={page_j: ['{"line": 0}']}, first='append_between', second=2)
        w.convert = lambda: runs(lambda run: deep.run(pargs, run, plan, ['convert']))
        w.publish = lambda: runs(lambda run: deep.run(pargs, run, plan, [s for s in deep.STAGES if s not in deep.DEFAULT_OFF]))
        w.back = lambda vid: runs(deep.switch_to, plan, vid)

        def post(R, f, line):                              # a page's server, on the run R it serves
            write(f'{R}/{f}', line + '\n', mode='a')
            w.want.setdefault(f, []).append(line)
        w.post = post
        w.labels = lambda: {os.path.relpath(x, os.path.realpath(U)): read(x).splitlines() for x in
                            [os.path.join(p, f) for p, _, fs in os.walk(os.path.realpath(U)) for f in fs
                             if os.path.basename(p).startswith('judgements') and f.endswith('.jsonl')]}
        return w

    # the moments, in the order a switch passes them: (name, the pointer has moved, points(world, the served run) -> patch items)
    def label(w, old):                                     # a first label on a page of the old version, at the switch
        return at(versions, 'switch', None, do=lambda: write(f'{old}/judgements_S/judgements.jsonl', LATE + '\n', mode='a'))
    moments = [
        ('before the labels are copied', 0, lambda w, old, kill: [at(journals, w.first, kill)]),
        ('while a label file is written', 0, lambda w, old, kill: [
            at(placement, 'replace', kill, only=lambda tmp, dst, *a: dst.endswith('/judgements.jsonl'))]),
        ('after the copy, before the switch', 0, lambda w, old, kill: [at(versions, 'switch', kill)]),
        ('between the owed record and the pointer', 0, lambda w, old, kill: [
            at(os, 'replace', kill, only=lambda a, b: b == w.U)]),
        ('right after the pointer moved', 1, lambda w, old, kill: [
            label(w, old), at(os, 'replace', kill, after=True, only=lambda a, b: b == w.U)]),
        ('before the second copy', 1, lambda w, old, kill: [
            label(w, old), at(journals, 'append_between', kill, nth=w.second)]),
        ('after the second copy', 1, lambda w, old, kill: [
            label(w, old), at(journals, 'append_between', kill, after=True, nth=w.second)]),
        ('before the owed record is removed', 1, lambda w, old, kill: [label(w, old), at(versions, 'settled', kill)]),
        ('after the owed record is removed', 1, lambda w, old, kill: [
            label(w, old), at(versions, 'settled', kill, after=True)])]

    def one(w, k, what, moved, points, sig, act, target, again, hand=None):
        """Label, kill ``act`` at the moment, ``hand()`` (what a person does then), label again, ``again()``; the labels each
        time against what was posted."""
        global LATE
        name = f'{act.__name__}, killed ({sig.name}) {what}'
        old, before, LATE = os.path.realpath(w.U), versions.served(w.U), f'{{"line": "first, {k}"}}'
        w.post(old, page_j, f'{{"line": "before {k}"}}')
        w.post(old, conflicts, f'{{"conflict": "before {k}"}}')
        during = f'{{"line": "during {k}"}}'                # (posted while the command runs, before its first copy)
        ended = killed_at(lambda kill: points(w, old, kill) + [at(
            journals, w.first, None, do=lambda: write(f'{old}/{page_j}', during + '\n', mode='a'))], sig, act)
        w.want[page_j].append(during)
        if hand:
            hand()
        if moved:                                          # (it reached the switch: the late first label is on the old run)
            w.want.setdefault('judgements_S/judgements.jsonl', []).append(LATE)
        now = versions.served(w.U)
        have = w.labels()
        late = 'judgements_S/judgements.jsonl'
        check(f'{name}: {"switched" if moved else "not switched"}, every label posted before is served without a further command',
              ended and (now is not None and (before is None or now.vid != before.vid) if moved else
                         (now and now.vid) == (before and before.vid))
              and all(have.get(f) == v for f, v in w.want.items() if f != late)
              and (target is None or not moved or now.vid == target), (ended, now and now.vid, have, w.want))
        w.post(os.path.realpath(w.U), page_j, f'{{"line": "after {k}"}}')
        if moved and what != 'after the owed record is removed':   # the page of the late label, on the version served now
            w.post(os.path.realpath(w.U), late, f'{{"line": "first page, after {k}"}}')
        elif moved:
            check(f'{name}: the first label posted at the switch is served too', have.get(late) == w.want[late], have)
        run = again()
        v = versions.served(w.U)
        check(f'{name}: the next command leaves every label served once, in the order posted, nothing owed; the version is its '
              f'manifest', w.labels() == w.want and versions.owed_catchup(w.U) is None and versions.verify(v)[0]
              and versions.verify(versions.Version(v.root, now.vid, v.name) if now else v)[0],
              ([(x.name, x.status, (x.reason or '')[:300]) for x in run.units], w.labels(), w.want, versions.verify(v)))
        return run

    def build_index(u, R, publisher=False):
        write(f'{R}/page_index/manifest.json', '{}')
    with patch((flow, 'build_page_index', build_index), (deep, 'views_stage', lambda *a, **k: None),
               (flow, '_index_current', lambda R: '' if os.path.isfile(f'{R}/page_index/manifest.json') else 'no index'),
               (flow, 'test_stage', lambda *a, **k: None), (flow, 'start_stage', lambda *a: None),
               (flow, 'hub_stage', lambda *a, **k: None), (flow, 'verify_stage', lambda *a: None),
               (deep.exclusion_gate, 'fresh_exclusions', lambda tier=None: ex),
               (CFG.paths, CFG.serve.RUN_ROOT_KEY['deep'], f'{TMP}/killed/deeproot')):
        os.makedirs(scratch_root())
        w = world('switch')
        w.convert()
        first = versions.served(w.U)
        w.publish()
        for k, (what, moved, points) in enumerate(moments):
            for sig in (signal.SIGKILL, signal.SIGINT):
                def switch_to():
                    w.back(first.vid)
                w.first, w.second = 'returned_labels', 1
                run = one(w, f'{k}{sig.name}', what, moved, points, sig, switch_to, first.vid, lambda: w.back(first.vid))
                w.first, w.second = 'append_between', 2
                got = [(x.name[len('deep_Run_P3SX_'):], x.status) for x in run.units]
                want = ([] if not moved or what == 'after the owed record is removed' else [('catchup', 'done')]) + [
                    ('switch_to', 'refused' if moved else 'done')]
                check(f'switch_to, killed ({sig.name}) {what}, run again: '
                      + (f'the owed copy completed first, then "serves version X already"' if len(want) > 1 else
                         'the version is served already' if moved else 'switched'), got == want
                      and versions.served(w.U).vid == first.vid
                      and (not moved or f'serves version {first.vid} already' in (run.units[-1].reason or '')),
                      [(x.name, x.status, x.reason) for x in run.units])
                w.publish()
                check(f'switch_to, killed ({sig.name}) {what}: the next publish serves every label once',
                      versions.served(w.U).vid != first.vid and w.labels() == w.want, (w.labels(), w.want))
        for k, (what, moved, points) in enumerate(moments):
            for sig in (signal.SIGKILL, signal.SIGINT):
                def publish():
                    w.publish()
                n = len(versions.all_versions(w.U))
                run = one(w, f'p{k}{sig.name}', what, moved, points, sig, publish, None, w.publish)
                check(f'publish, killed ({sig.name}) {what}: the next publish {"completes the owed copy and " if moved else ""}'
                      f'serves a new version', [x.name for x in run.units if x.name.endswith('_catchup')]
                      == (['deep_Run_P3SX_catchup'] if moved and what != 'after the owed record is removed' else [])
                      and run.units[-1].status == 'done' and len(versions.all_versions(w.U)) > n,
                      [(x.name, x.status, x.reason) for x in run.units])
        for k, (what, moved, points) in enumerate(moments):
            for sig in (signal.SIGKILL, signal.SIGINT):
                w = world(f'convert{k}{sig.name}')

                def put_back():
                    # killed between the two renames: the run is in the work directory and U names nothing. By hand: the run moved
                    # back to where it was, then the command again (an interrupt moves it back itself)
                    W, dead = versions.work_path(w.U), sig == signal.SIGKILL
                    check(f'convert, killed ({sig.name}) {what}: ' + ('the run is in the work directory, U names nothing' if dead
                                                                       else 'the run is back, U unchanged'),
                          os.path.isdir(W) is dead and os.path.isdir(w.real) is not dead and os.readlink(w.U) == w.real)
                    if dead:
                        os.rename(W, w.real)

                def convert():
                    w.convert()
                run = one(w, f'c{k}{sig.name}', what, moved, points, sig, convert, None, w.convert,
                          put_back if what == 'between the owed record and the pointer' else None)
                check(f'convert, killed ({sig.name}) {what}, run again: converted', versions.served(w.U) is not None
                      and os.path.isdir(versions.work_path(w.U)), [(x.name, x.status, x.reason) for x in run.units])


LATE = ''


def test_labels_on_their_rows():
    """A deep publish whose pass gave page rows new names: the served version shows each label under its row's present id only, by a
    carried copy; the way back (--switch-to) ends "done" and shows what the earlier version showed, with the labels given since; a label
    "real" whose row has no successor refuses, also one given after the seal; both Stokes or neither."""
    from exopipe.phase3.lib.catalog import grouping_stage as GS
    from exopipe.phase3.lib.serve import deep, flow, journals
    d = f'{TMP}/on_their_rows'
    os.makedirs(f'{d}/real')
    real, U = legacy_run(f'{d}/real/Run_P3SX'), f'{d}/served/Run_P3SX'
    dets = {S: [f'{S}D_05h_2025-01-0{k}_23MHz_000{k}' for k in range(1, 5)] for S in 'VI'}

    def catalogs(R, names):                                # {Stokes: {page row: the index of its detection}}
        for f in ('master_catalog.csv', 'selected_all.csv'):
            write(f'{R}/{f}', ','.join(SR.PLACE_COLS) + '\n' + ''.join(
                f'{dets[S][k]},05h,{dets[S][k].split("_")[2]},23MHz,{S},{15 * k},10\n' for S in names for k in names[S].values()))
        for S, rows in names.items():
            write(f'{R}/source_catalogs_{S}/23MHz_sources_survivors.csv', 'source_id,identity_id,band,ra,dec,pos_err_arcsec,best_snr,'
                  'best_cand_id\n' + ''.join(f'{n},{n},23MHz,{15 * k}.0,10.0,60.0,8.0,{dets[S][k]}\n' for n, k in rows.items()))
            write(f'{R}/source_catalogs_{S}/23MHz_source_members.csv', 'source_id,band,cand_id,det_ra,det_dec,det_date\n' + ''.join(
                f'{n},23MHz,{dets[S][k]},{15 * k}.0,10.0,{dets[S][k].split("_")[2]}\n' for n, k in rows.items()))
            # the tier catalogs the views are made of
            shutil.rmtree(f'{R}/source_catalogs_{S}_wb', ignore_errors=True)
            shutil.copytree(f'{R}/source_catalogs_{S}', f'{R}/source_catalogs_{S}_wb')
            for q in (S, f'{S}_wb'):
                write(f'{R}/judgements/queue_p3s3_{q}.txt', ''.join(f'{n}_05h_2025-01-01_23MHz\n' for n in rows))
        write(f'{R}/source_catalogs/23MHz_sources_survivors.csv', 'source_id,band,stokes,multiple\n' + ''.join(
            f'{n},23MHz,{S},0\n' for S, rows in names.items() for n in rows))

    def label(R, S, sid, verdict, **more):
        write(f'{R}/judgements_{S}/judgements.jsonl', json.dumps(dict(dict(
            action='classify', scope='source', source_id=sid, presentation_id='p1', judge_confidence=verdict, judge_fp_reason='',
            judge_fp_reason_2='', judge_note='', src_ra='', src_dec='', ts='2026-12-01T00:00:00Z'), **more)) + '\n', mode='a')

    def shown(R, S):
        return {k: (r['judge_confidence'], r.get('carried_from_source'), r.get('carried_from_line'))
                for k, r in GS._latest_state(f'{R}/judgements_{S}/judgements.jsonl').items()}
    first = {'V': {'J0100+1000': 1, 'J0200+1000': 2}, 'I': {'J0300+1000': 3}}
    catalogs(real, first)
    label(real, 'V', 'J0100+1000', 'real')
    for _ in range(2):                                     # (sent twice within a second)
        label(real, 'I', 'J0300+1000', 'FP')
    label(real, 'I', 'J0301+1000', 'real', src_ra='45.0', src_dec='10.0')      # at the position of that row; its next name
    os.makedirs(os.path.dirname(U))
    os.symlink(real, U)
    rels = {'queue': 'judgements/queue_p3s3_V.txt', 'catalog': 'source_catalogs_V'}
    page = types.SimpleNamespace(key='V', kind='single', stokes='V', extra_argv=lambda *a, **k: [],
                                 at=lambda f, root=None: os.path.join(root, rels[f]) if f in rels else None)
    plan = types.SimpleNamespace(U=U, U_src=U, run_name='Run_P3SX', parity=False, pages=[page], tier='deep', label='TEST',
                                 log_path=f'{U}/incremental.log', family='deep', out=f'{d}/out', gates=[], retired=[])
    hooks = {}

    def run_stages(stages):
        run = Run('serve', ['test'], f'{d}/rec', CFG, config_sections=None)
        try:
            deep.run(types.SimpleNamespace(carry_from=None, no_hub=False, retire_plan=None), run, plan, stages)
        finally:
            release_writers()
        return run.units[-1] if stages == ['convert'] else [u for u in run.units if u.name.endswith('_switch')][0]

    def approved(*keys):
        return patch((CFG.catalog_conform, 'APPROVED_SERVED_REMOVALS', tuple((plan.label, k, 'R-TEST-GATE') for k in keys)))

    def publish(*keys):
        with approved(*keys):
            return run_stages([s for s in deep.STAGES if s not in deep.DEFAULT_OFF])

    def switch_back(vid):
        run = Run('serve', ['test'], f'{d}/rec', CFG, config_sections=None)
        try:
            deep.switch_to(run, plan, vid)
        finally:
            release_writers()
        return [u for u in run.units if u.name.endswith('_switch_to')][0]

    def views(run, p, state, marker=True):
        if hooks.get('views'):
            hooks.pop('views')()
    real_seal = versions.seal

    def seal(*a, **k):
        got = real_seal(*a, **k)
        if hooks.get('sealed'):
            hooks.pop('sealed')()
        return got

    parked = {'J0301+1000 (no page row, line 3)': ('real', 'J0301+1000', 3)}
    ex = types.SimpleNamespace(is_excluded=lambda lst, band, date: False)
    with patch((flow, 'build_page_index', lambda u, R, publisher=False: write(f'{R}/page_index/manifest.json', '{}')),
               (flow, '_index_current', lambda R: '' if os.path.isfile(f'{R}/page_index/manifest.json') else 'no index'),
               (deep, 'views_stage', views), (flow, 'test_stage', lambda *a, **k: None), (flow, 'start_stage', lambda *a: None),
               (flow, 'hub_stage', lambda *a, **k: None), (flow, 'verify_stage', lambda *a: None), (versions, 'seal', seal),
               (deep.exclusion_gate, 'fresh_exclusions', lambda tier=None: ex),
               (CFG.paths, CFG.serve.RUN_ROOT_KEY['deep'], f'{d}/deeproot')):
        os.makedirs(scratch_root())
        run_stages(['convert'])
        v1, W = versions.served(U), versions.work_path(U)
        # the pass renames all three rows; a label is given on the served page of J0200+1000 while the publish runs
        catalogs(W, {'V': {'J0101+1000': 1, 'J0201+1000': 2}, 'I': {'J0301+1000': 3}})
        dry = deep.labels_describe(U, plan.label)
        hooks['views'] = lambda: label(v1.run, 'V', 'J0200+1000', 'lean-real')
        sw = publish()
        v2 = versions.served(U)
        check('a publish whose rows have new names: each label is served under its row\'s present id too, of both Stokes, also the one '
              'given during the publish; the lines before are the old version\'s', sw.status == 'done' and v2.vid != v1.vid
              and shown(U, 'V') == {'J0101+1000': ('real', 'J0100+1000', 1), 'J0201+1000': ('lean-real', 'J0200+1000', 2)}
              and shown(U, 'I') == {'J0301+1000': ('FP', 'J0300+1000', 2), **parked}
              and all(read(f'{U}/judgements_{S}/judgements.jsonl').startswith(read(f'{v1.run}/judgements_{S}/judgements.jsonl'))
                      for S in 'VI'), (sw.status, sw.reason, shown(U, 'V'), shown(U, 'I')))
        check('its unit names the copies; the dry form named those due before', sw.meta.get('labels_on_their_rows') == {
            'judgements_V': [('J0100+1000', 'J0100+1000', 'moved'), ('J0100+1000', 'J0101+1000', 'real'),
                             ('J0200+1000', 'J0200+1000', 'moved'), ('J0200+1000', 'J0201+1000', 'lean-real')],
            'judgements_I': [('J0300+1000', 'J0300+1000', 'moved'), ('J0300+1000', 'J0301+1000', 'FP'), ('J0301+1000', *parked, 'real')]}
            and any('J0100+1000 -> J0101+1000 (real)' in x for x in sw.notes)
            and any('J0100+1000 -> J0101+1000 (real)' in x for x in dry), (sw.meta.get('labels_on_their_rows'), sw.notes, dry))
        text = {S: read(f'{U}/judgements_{S}/judgements.jsonl') for S in 'VI'}
        sw = publish()
        check('the next publish of the same rows adds no line', sw.status == 'done' and versions.served(U).vid != v2.vid
              and text == {S: read(f'{U}/judgements_{S}/judgements.jsonl') for S in 'VI'}
              and not sw.meta.get('labels_on_their_rows'), (sw.status, sw.reason, shown(U, 'V')))
        # the way back, first with nothing written since, then with a label of the later version's page; and the next publish
        was = {S: read(f'{v1.run}/judgements_{S}/judgements.jsonl') for S in 'VI'}
        back = switch_back(v1.vid)
        check('--switch-to the version before a publish that wrote copies: done, that version served, no line added to its journals',
              back.status == 'done' and versions.served(U).vid == v1.vid
              and was == {S: read(f'{U}/judgements_{S}/judgements.jsonl') for S in 'VI'}, (back.status, back.reason, shown(U, 'V')))
        sw = publish()
        v3 = versions.served(U)
        label(v3.run, 'V', 'J0201+1000', 'uncertain')
        back = switch_back(v1.vid)
        check('a label given on a page of the later version: the earlier one shows it on its row of the same detection, and nothing '
              'under a name it does not have', sw.status == back.status == 'done' and versions.served(U).vid == v1.vid
              and {k: x[0] for k, x in shown(U, 'V').items()} == {'J0100+1000': 'real', 'J0200+1000': 'uncertain'}
              and read(f'{U}/judgements_V/judgements.jsonl').startswith(was['V']) and was['I'] == read(f'{U}/judgements_I/judgements.jsonl')
              and any('1 lines written since on the pages of later versions' in x for x in back.notes),
              (sw.reason, back.status, back.reason, shown(U, 'V'), back.notes))
        sw = publish()
        check('and the publish after that puts it on the row\'s present name', sw.status == 'done'
              and {k: x[0] for k, x in shown(U, 'V').items()} == {'J0101+1000': 'real', 'J0201+1000': 'uncertain'},
              (sw.status, sw.reason, shown(U, 'V')))
        label(U, 'V', 'J0201+1000', 'real')
        # the row of a label "real" leaves with its detection, by the tables: refused until an entry names the label; given after the
        # seal the entry does not count for it, and no journal of either Stokes is written
        catalogs(W, {'V': {'J0102+1000': 1}, 'I': {'J0302+1000': 3, 'J0401+1000': 0}})
        write(f'{W}/{SR.REASON_REPORT}', f'rule,cand_id\ntable,{dets["V"][2]}\n')
        n, cur, key = len(versions.all_versions(U)), versions.served(U), 'judgements_V:J0201+1000'
        sw, dry = publish(), deep.removals_describe(U, plan.label) + deep.labels_describe(U, plan.label)
        check('a page row labeled real would disappear: refused at the seal, by name with the key, U unchanged, the snapshot discarded; '
              'the dry forms of the removals and of the labels too', sw.status == 'refused' and versions.served(U).vid == cur.vid
              and len(versions.all_versions(U)) == n and all(
                  '1 page rows with the label "real" would disappear' in x and f'the key of an approval: {key}' in x
                  for x in (sw.reason, dry[0])) and any('labels on their rows: WOULD REFUSE THE SWITCH' in x and key in x for x in dry),
              (sw.status, sw.reason, dry))
        with approved(key):
            dry = deep.removals_describe(U, plan.label) + deep.labels_describe(U, plan.label)
        check('... with an entry that names the label: the dry forms pass', dry[0].endswith('the switch passes this check')
              and any(f'labeled real, approved to leave: {key} (R-TEST-GATE)' in x for x in dry) and 'WOULD REFUSE' not in ''.join(dry), dry)
        with patch((journals, 'moved_refusals', lambda *a, **k: ['J9 (stand-in)'])):
            hooks['sealed'] = lambda: None
            sw, dry = publish(key), deep.labels_describe(U, plan.label)
        check('a label "real" without a row, by the labels\' own check: refused at the seal, by name; its dry form too',
              hooks.pop('sealed', None) and sw.status == 'refused' and (sw.reason or '').startswith('labels_on_their_rows: ')
              and 'J9 (stand-in)' in sw.reason and versions.served(U).vid == cur.vid and len(versions.all_versions(U)) == n
              and 'WOULD REFUSE THE SWITCH' in dry[0] and 'J9 (stand-in)' in dry[0], (sw.status, sw.reason, dry))
        label(cur.run, 'V', 'J0201+1000', 'probably-real')         # (its label "real" replaced by a later one)
        text = {S: read(f'{cur.run}/judgements_{S}/judgements.jsonl') for S in 'VI'}
        hooks['sealed'] = lambda: label(cur.run, 'V', 'J0201+1000', 'real')
        sw = publish(key)
        check('a label "real" given after the seal on a row that leaves: refused under the journal locks, U unchanged, the '
              'served journals as they were but for that label', sw.status == 'refused' and 'J0201+1000 (real, judgements_V)' in (sw.reason or '')
              and 'approved before this label was given' in sw.reason and versions.served(U).vid == cur.vid
              and len(versions.all_versions(U)) == n and read(f'{U}/judgements_I/judgements.jsonl') == text['I']
              and read(f'{U}/judgements_V/judgements.jsonl').splitlines()[:-1] == text['V'].splitlines(),
              (sw.status, sw.reason, shown(U, 'V')))
        hooks['sealed'] = lambda: label(cur.run, 'I', 'J0301+1000', 'uncertain')
        sw = publish(key)
        check('the same publish again, the label there from the start: it switches, the label named as approved to leave; a label of '
              'another row given after the seal shows under that row\'s next name', sw.status == 'done'
              and versions.served(U).vid != cur.vid and shown(U, 'V')['J0102+1000'] == ('real', 'J0100+1000', 1)
              and shown(U, 'I') == {'J0302+1000': ('uncertain', 'J0301+1000', len(text['I'].splitlines()) + 1), **parked}
              and any('J0201+1000 (real): no page row of the new version holds a detection of its page row J0201+1000: approved '
                      'to leave (R-TEST-GATE)' in x for x in sw.notes)
              and any(f'labeled real, approved to leave: {key} (R-TEST-GATE)' in x for x in sw.notes),
              (sw.status, sw.reason, sw.notes, shown(U, 'V'), shown(U, 'I')))


def test_slot_held():
    """coalesce.Slot.held: the lock for work that is no build."""
    from exopipe.phase3.lib.serve import coalesce
    U = f'{TMP}/held/Run_X'
    os.makedirs(U)
    a, b = coalesce.slot_for(U), coalesce.slot_for(U)
    with a.held('mine') as mine:
        who = b.builder() or {}
        with b.held('second') as second:
            pass
        b.request('a build')
        got = b.drain(lambda: 0)
        still = a.builder()
        check('held: ours, its holder recorded; a second holder is told no at once and leaves the record; a build coalesces, its '
              'request kept', mine is True and second is False and who.get('pid') == os.getpid() and still
              and got['status'] == 'coalesced' and not got['builds'] and b.pending(), (mine, second, who, got))
    built = []
    with contextlib.suppress(ValueError):
        with a.held('fails') as mine:
            raise ValueError
    got = b.drain(lambda: built.append(1) or 0)
    check('released at the end and after an exception: no holder recorded, the kept request built once', a.builder() is None
          and built == [1] and got['status'] == 'built' and not b.pending(), (a.builder(), built, got))


def test_cli_injected():
    d = f'{TMP}/cli'
    U = f'{d}/served/Run_INJ'
    v = versions.begin(U, note='test')
    write(os.path.join(v.run, 'a.txt'), 'x')
    versions.publish(U, v)
    W = versions.work_path(U)
    os.makedirs(W)
    audit = f'{d}/audit.csv'
    write(audit, 'a\n1\n')
    env = {k: x for k, x in os.environ.items() if k not in ('EXOPIPE3_INJECTED', 'P3_SNAP_INJECTED', 'EXOPIPE3_PARITY_ROOT',
                                                            'EXOPIPE3_PARITY_LOG')}
    env.update(PYTHONPATH=REPO, NUMPY_MADVISE_HUGEPAGE='0')
    r = subprocess.run([sys.executable, '-m', 'exopipe.phase3', 'status', 'register', audit, '--out', U, '--injected',
                        '--cores', 'none'], cwd=REPO, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                       universal_newlines=True, timeout=300)
    g = [x for x in r.stderr.splitlines() if x.startswith('INJECTED-RUN GUARD (')]
    lockf = versions.writer_lock_file(versions.root_of(U))
    check('an injected run with --out U: its guard allows U\'s work directory and writer lock, never the version U names',
          g and g[0].split('writes allowed only under ', 1)[1].split(', ')[:2] == [W, lockf] and v.run not in g[0]
          and 'os.open refused' not in r.stderr, (r.returncode, g, r.stderr[-600:]))
    check('... its records written in the work directory, nothing into the version', os.path.isdir(f'{W}/_records')
          and versions.verify(v)[0] and sorted(os.listdir(v.run)) == ['a.txt'], (os.listdir(W), versions.verify(v)))


# ---- 10. other paths to a deep run; sealed versions (review of #278 round 4, S1) ---------------------------------
def test_aliases():
    """S1: the writer lock is named after the run's name (writer_lock_file), so another path to a run of the deep
    served-run root under another name - deep_current -> the root's run, a link to the directory a root entry links to,
    a link to a run directory of the root - took a lock of its own that a snapshot's exclusive lock never held off. Each
    is resolved and locked as the root entry (root_entry; writer_lock_of, writer_out) and waits for the snapshot (G32
    here); a link to a converted run's work directory takes the run's lock. A sealed version's path - a placed run's (no
    work directory) and a converted run's - is never convertible: no writer lock, none made inside the version
    (hold_writer refuses)."""
    d = f'{TMP}/aliases'
    with patch((CFG.paths, CFG.serve.RUN_ROOT_KEY['deep'], f'{d}/root')):
        root = scratch_root()                       # M1: before any write - this test makes runs in the deep root
        real = legacy_run(f'{d}/elsewhere/Run_AL')                  # a root entry linking out, as Run_P3S5
        os.makedirs(root)
        os.symlink(real, f'{root}/Run_AL')
        legacy_run(f'{root}/Run_AD')                                # a run directory in the root
        os.makedirs(f'{d}/links')
        links = {n: f'{d}/links/{n}' for n in ('deep_current', 'real_alias', 'ad_alias')}
        for n, target in (('deep_current', f'{root}/Run_AL'), ('real_alias', real), ('ad_alias', f'{root}/Run_AD')):
            os.symlink(target, links[n])
        want = {'deep_current': f'{root}/Run_AL', 'real_alias': f'{root}/Run_AL', 'ad_alias': f'{root}/Run_AD'}
        got = {n: (versions.root_entry(p), versions.writer_lock_of(p), versions.writer_out(p, lock=False))
               for n, p in links.items()}
        check('S1: another path to a root run under another name: resolved as the root entry, its writer lock the '
              'entry\'s; the entry itself and an unrelated directory are no alias',
              all(got[n] == (want[n], versions.writer_lock_file(versions.root_of(want[n])), want[n]) for n in links)
              and versions.root_entry(f'{root}/Run_AL') is None and versions.root_entry(f'{d}/links') is None
              and not versions.convertible(f'{d}/links'), got)
        out = {}
        with patch((CFG.serve, 'WRITER_LOCK_WAIT_S', 0.2)):
            with versions.writer_lock(f'{root}/Run_AL', what='the test snapshot'):
                for n in ('deep_current', 'real_alias'):
                    out[n] = refuses(versions.writer_out, links[n])
                    release_writers()
            with versions.writer_lock(f'{root}/Run_AD', what='the test snapshot'):
                out['ad_alias'] = refuses(versions.writable, links['ad_alias'])
                release_writers()
        stray = [f for top in (f'{d}/elsewhere', root, f'{d}/links') for f in os.listdir(top)
                 if f.endswith('.writer.lock') and not f.startswith(('.Run_AL', '.Run_AD'))]
        check('S1: a writer of each alias waits for the snapshot of the root entry (G32 past the wait); no lock file '
              'of its own name', all(w and w.startswith('G32 writer lock') for w in out.values()) and len(out) == 3
              and not stray, (out, stray))
        # a link to a converted run's work directory
        C = legacy_run(f'{d}/conv/Run_CV')
        v = versions.begin(C, note='test')
        write(os.path.join(v.run, 'x.txt'), 'x')
        versions.publish(C, v)
        W = versions.work_path(C)
        os.makedirs(W)
        os.symlink(W, f'{d}/links/work_alias')
        check('S1: a link to a converted run\'s work directory under another name: the run\'s writer lock',
              versions.work_root(f'{d}/links/work_alias') == os.path.realpath(versions.root_of(C))
              and versions.writer_lock_of(f'{d}/links/work_alias') == versions.writer_lock_file(versions.root_of(C)),
              versions.writer_lock_of(f'{d}/links/work_alias'))
        # sealed versions: a placed run of the root (no work directory, as Run_SLST02B) and a converted one
        P = f'{root}/Run_PT'
        v = versions.begin(P, note='test')
        write(os.path.join(v.run, 'a.txt'), 'x')
        versions.publish(P, v)
        K = legacy_run(f'{root}/Run_KV')
        v = versions.begin(K, note='test')
        write(os.path.join(v.run, 'a.txt'), 'x')
        versions.publish(K, v)
        os.makedirs(versions.work_path(K))
        os.symlink(P, f'{d}/links/pt_alias')
        os.symlink(versions.root_of(P), f'{d}/links/vroot_alias')
        release_writers()

        def snapshot_lock(U):
            with versions.writer_lock(U):
                pass
        res = {}
        for U in (P, K):
            vrun = versions.served(U).run
            vdir = os.path.dirname(vrun)
            before = sorted(os.listdir(vdir))
            res[U] = (versions.convertible(vrun), versions.writer_lock_of(vrun), versions.writer_out(vrun),
                      dict(versions._WRITER), refuses(versions.hold_writer, versions.root_of(vrun)),
                      sorted(os.listdir(vdir)) == before and not [f for f in before if f.endswith('.lock')],
                      refuses(snapshot_lock, vrun), sorted(os.listdir(vdir)) == before)
            release_writers()
        check('S1: a sealed version\'s path (a placed run, a converted run): not convertible, no writer lock, '
              'writer_out unchanged with no lock taken; hold_writer refuses a lock inside the version; nothing made '
              'in it',
              all(r[:4] == (False, None, versions.served(U).run, {}) and r[4]
                  and 'would be made inside a version' in r[4] and 'lies inside the versions root' in r[4] and r[5]
                  and r[6] and 'would be made inside a version' in r[6] and r[7] for U, r in res.items()), res)
        check('S1: a link to a pointer of the root is no alias (its real path is the sealed version): not convertible, '
              'refused by sealed_out', versions.root_entry(f'{d}/links/pt_alias') is None
              and not versions.convertible(f'{d}/links/pt_alias') and versions.writer_lock_of(f'{d}/links/pt_alias')
              is None and versions.sealed_out(f'{d}/links/pt_alias'), versions.sealed_out(f'{d}/links/pt_alias'))
        check('S1: a link to a versions root of the root is no alias: not convertible',
              versions.root_entry(f'{d}/links/vroot_alias') is None
              and not versions.convertible(f'{d}/links/vroot_alias')
              and versions.writer_lock_of(f'{d}/links/vroot_alias') is None,
              versions.root_entry(f'{d}/links/vroot_alias'))


def test_root_entries():
    """Review of #278: NIT 1 - a path directly in the deep served-run root was never resolved (root_entry returned
    None), so a link in the root to another entry took a writer lock of its own: a link in the root sharing its real
    path with a directory entry is refused (root_entry, convertible, writer_lock_of, writer_out, writable; no lock
    made), the directory entry is its own run and a path from outside resolves to it; two links of the root to one
    directory refuse every path to it. NIT 2 - <root>/<run><suffix> (a versions root) was convertible, being directly
    in the root, and cli took a writer lock beside it before the sealed check: never convertible, no writer lock,
    writer_out unchanged with no lock taken, and sealed_out refuses it."""
    d = f'{TMP}/rootent'
    with patch((CFG.paths, CFG.serve.RUN_ROOT_KEY['deep'], f'{d}/root')):
        root = scratch_root()                       # M1: before any write - this test makes runs in the deep root
        os.makedirs(root)
        legacy_run(f'{root}/Run_RD')                                # a run directory in the root
        os.symlink(f'{root}/Run_RD', f'{root}/rd_alias')            # a link in the root to it
        os.makedirs(f'{d}/links')
        os.symlink(f'{root}/Run_RD', f'{d}/links/rd_out')           # a path from outside
        before = sorted(os.listdir(root))
        a = f'{root}/rd_alias'
        why = [refuses(f, a) for f in (versions.root_entry, versions.convertible, versions.writer_lock_of,
                                       versions.writer_out, versions.writable)]
        check('NIT 1: a link in the root to a directory entry: refused by every resolver, naming the entry; no lock '
              'taken or made', all(w and 'rd_alias is a link to it, not the run\'s own entry Run_RD' in w
                                    and 'nothing written' in w for w in why)
              and versions._WRITER == {} and sorted(os.listdir(root)) == before, why)
        check('NIT 1: ... the directory entry is its own run (no alias) and a path from outside resolves to it',
              versions.root_entry(f'{root}/Run_RD') is None and versions.convertible(f'{root}/Run_RD')
              and versions.root_entry(f'{d}/links/rd_out') == f'{root}/Run_RD'
              and versions.writer_out(f'{d}/links/rd_out', lock=False) == f'{root}/Run_RD',
              versions.root_entry(f'{d}/links/rd_out'))
        real = legacy_run(f'{d}/elsewhere/Run_RL')
        os.symlink(real, f'{root}/Run_RL')                          # a root entry linking out, as Run_P3S5
        check('NIT 1: a root entry linking out with no second name is its own run',
              versions.root_entry(f'{root}/Run_RL') is None and versions.convertible(f'{root}/Run_RL'))
        os.symlink(real, f'{root}/rl_second')                       # a second link of the root to the same directory
        os.symlink(real, f'{d}/links/rl_out')
        why = [refuses(versions.root_entry, p) for p in (f'{root}/Run_RL', f'{root}/rl_second', f'{d}/links/rl_out')]
        check('NIT 1: two links of the root to one directory: every path to it refused, none of them the run\'s '
              'own directory', all(w and 'none of them is the run\'s own directory' in w for w in why), why)
        os.remove(f'{root}/rl_second')
        check('NIT 1: ... the second link removed, the entry is its own run again',
              versions.root_entry(f'{root}/Run_RL') is None
              and versions.root_entry(f'{d}/links/rl_out') == f'{root}/Run_RL')
        # NIT 2: a versions root of the root (a converted run) and a name with the suffix that does not exist
        K = legacy_run(f'{root}/Run_RK')
        v = versions.begin(K, note='test')
        write(os.path.join(v.run, 'a.txt'), 'x')
        versions.publish(K, v)
        release_writers()
        R = versions.root_of(K)
        before = sorted(os.listdir(root))
        got = {p: (versions.convertible(p), versions.writer_lock_of(p), versions.writer_out(p, lock=True),
                   dict(versions._WRITER), sorted(os.listdir(root)) == before)
               for p in (R, f'{root}/Run_NEW' + versions._suffix())}
        check('NIT 2: <root>/<run><suffix>: not convertible, no writer lock, writer_out unchanged with no lock taken, '
              'nothing made in the root', all(g == (False, None, p, {}, True) for p, g in got.items()), got)
        sealed = versions.sealed_out(R)
        check('NIT 2: ... and the sealed check refuses it as an --out',
              sealed and 'lies inside the versions root' in sealed, sealed)


def test_scratch_root_guard():
    """M1 (round 4): with the deep served-run root outside TMP (_deep_root patched elsewhere), a test that makes runs in
    the root refuses before any write - no check run, nothing written under TMP or the outside root; a root under TMP
    that is a link out of it refuses too."""
    out = f'{TMP}_outside'               # outside TMP; a scratch path still, never a production one
    shutil.rmtree(out, ignore_errors=True)
    os.makedirs(f'{out}/deeproot')
    tree = lambda: sorted((os.path.join(dp, f), os.lstat(os.path.join(dp, f)).st_mtime_ns)
                          for top in (TMP, out) for dp, ds, fs in os.walk(top) for f in fs + ds)
    real_deep_root = versions._deep_root
    t0, n0, f0 = tree(), N[0], len(FAILS)
    try:
        versions._deep_root = lambda: f'{out}/deeproot'
        try:
            test_aliases()
            why = 'ran'
        except AssertionError as e:
            why = str(e)
        finally:
            versions._deep_root = real_deep_root
        same = tree() == t0 and N[0] == n0 and len(FAILS) == f0
        os.symlink(f'{out}/deeproot', f'{TMP}/linkroot')
        with patch((CFG.paths, CFG.serve.RUN_ROOT_KEY['deep'], f'{TMP}/linkroot')):
            try:
                scratch_root()
                why_link = 'passed'
            except AssertionError as e:
                why_link = str(e)
        os.remove(f'{TMP}/linkroot')
        listed = os.listdir(f'{out}/deeproot')
    finally:
        versions._deep_root = real_deep_root
        shutil.rmtree(out, ignore_errors=True)
    check('M1: the deep served-run root outside TMP: the test refuses before any write (no check run, nothing written '
          'in TMP or the outside root); a root under TMP linked out of it refuses',
          why.startswith('the deep served-run root ') and 'is not under the test scratch' in why and same
          and why_link.startswith(f'the deep served-run root {TMP}/linkroot (real path ') and listed == [],
          (why, same, why_link, listed))
    # review of #278, NIT 3: the per-test guard itself refuses a root outside TMP, and under pytest the autouse fixture
    # _each ran it for this test (a missing _each, or one that skips the guard, fails here - asserted, since a check
    # failure surfaces under pytest only through _each)
    keep = versions._deep_root
    versions._deep_root = lambda: f'{TMP}_outside/deeproot'
    try:
        each_test_guard('probe')
        why_each = 'ran'
    except AssertionError as e:
        why_each = str(e)
    finally:
        versions._deep_root = keep
    check('NIT 3: each_test_guard (run by the autouse fixture _each) refuses a deep served-run root outside TMP',
          'is not under the test scratch' in why_each and 'probe' not in EACH, why_each)
    if os.environ.get('PYTEST_CURRENT_TEST'):
        assert EACH[-1:] == ['test_scratch_root_guard'], \
            f'the autouse fixture _each did not run each_test_guard for this test (EACH ends {EACH[-3:]})'


def main():
    restore = make_world()
    try:
        test_work()
        test_clone_content()
        test_snapshot()
        test_convert()
        test_pins()
        test_place()
        test_place_retires()
        test_g30()
        test_g6c()
        test_deep()
        test_switch_to()
        test_killed_switch()
        test_labels_on_their_rows()
        test_slot_held()
        test_cli_injected()
        test_aliases()
        test_root_entries()
        test_scratch_root_guard()
    finally:
        restore()
    print(f'{N[0] - len(FAILS)} of {N[0]} checks passed')
    return 1 if FAILS else 0


if __name__ == '__main__':
    sys.exit(main())
