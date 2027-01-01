#!/usr/bin/env python3
"""Data-free tests of DECISION-20261218-PERHOUR-PAGES-HARDLINK-STAGING-PLACE-BY-INDEX-SUPERSESSION in the pages of a
night (`pages --tier sublst --epochs <item>`: lib/pages/tier_sublst.py, lib/pages/night.py,
lib/catalog/incremental_sublst.py, lib/serve/versions.py):
  FIX A, hard-link staging: a night's page runs and staged views lie under pages_sublst.NIGHT_OUT (the stage root; the
    run records stay under --out); a carried file that would be a copy REFUSES (night._link carry='link', in
    link_blocks and link_masters), the hour refused at prep when no hard link can be made (link_probe); the content
    test of the carried files (inode, size, modification time); the staging space gate counts only the unlinked bytes,
    on the stage root's file system; the stage root's write guard (NIGHT_OUT opened by 'pages:sublst:epoch' only);
  F1, place by index: every hour of the index is made and placed - the views the pass wrote, those it carried and the
    hours it views as their all-nights directory (prepared from that directory) - unless its served version already
    records the entry's root and state digest (catalog_view in page_blocks.json, written by the build), which is
    skipped;
  F2, supersession: index_superseded; a superseded index ends the step no-input ("superseded by grouping <sha1>")
    before the next hour and places nothing more; at the pointer switch the check is made again under the items' lock
    (night_lock_read; versions.publish switch_guard), so a stale view is never placed last - concurrent items A and B:
    A superseded ends no-input after B's regroup, B places A's carried hours, B's regroup during A's switch (or while
    holding the lock A waits on) switches nothing of A's; a grouping being replaced is read again under the lock;
  THE RECOVERY FORM `pages --tier sublst --epochs newest`: the newest index at the present grouping.
  REVIEW OF #284: S1, one lease per page run whatever --out (lease_root: the stage root's real path; the night's wait
    pages_sublst.NIGHT_LEASE_WAIT_S); S2, an hour whose served version records a view of a NEWER index (index_order,
    newest_night's order: written later, the tie by the greater path) is not placed over - at its pre-check and under
    the items' lock at the switch - in both orders and at a tie, the step going on with its next hour; S3, every
    carried file has the size and modification time the sealed manifest of its version records, at the end of the
    build and again before the place (a write in place after the link REFUSES); a dry run probes no link.
  DELTA REVIEW OF #284: N1, prep records the Masters it carried (they reach S3) and a carry from a version not sealed,
    or sealed under another id, fails S3; N2, the F1 skip and the S2 check made again once the lease is held (a waiter
    does not remake an hour its holder placed); N3, a night's lease wait is at least the items' lock wait plus one
    hour's worst (lease_wait REFUSES a configuration with less); N4, the build resolves the earlier run's version once
    (the plan and the links from one version, whatever the pointer does in between); N5, the lease outlives the
    holder's children (a holder killed alone: the next waits until its last child exits); N6, a dry run reports an
    hour skipped for a newer index's view with the reason its prep unit would end with.
  REVIEW OF THE FOLLOW-UP: NIT 1, the supersession check made again under the lease does not wait for the items' lock
    (a grouping run in progress: the hour goes on, the check under the lock at its switch decides); NIT 2, a regroup
    while the waiter waits ends its step no-input under the lease; NIT 3, night_lease_gate at the start of the run
    (before any unit or write, also when every hour would be skipped; the dry run names it); NIT 4, the P9 text names
    a child of the holder; NIT 5, prep resolves the hour's carry source and the build carries from the same version.
The prep, input, build and index stages are stand-ins in the run-level tests (the place stage, its versions, its seal
and its switch are the real ones); the build's record is tested on its own. Every write goes into temporary directories
(TMPDIR). Run:  python tests/test_pages_night_index.py, or pytest.
"""
import argparse
import contextlib
import errno
import fcntl
import hashlib
import json
import os
import re
import shutil
import sys
import tempfile
import threading
import time
import types

os.environ.setdefault('NUMPY_MADVISE_HUGEPAGE', '0')
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from exopipe.phase3 import cli as CLI                     # noqa: E402
from exopipe.phase3.config import CFG, ALLOW_KEY_ENV      # noqa: E402
from exopipe.phase3.core import placement                 # noqa: E402
from exopipe.phase3.core.record import NoInput, Refusal   # noqa: E402
from exopipe.phase3.lib.catalog import grouping_stage as GS, incremental_sublst as IS   # noqa: E402
from exopipe.phase3.lib.pages import common, night as NV, tier_sublst as TS   # noqa: E402
from exopipe.phase3.lib.serve import versions             # noqa: E402

A_ITEM, B_ITEM, C_ITEM = ('07h', '2026-12-10'), ('08h', '2026-12-11'), ('09h', '2026-12-12')


# ---- stand-ins ------------------------------------------------------------------------------------------------------
@contextlib.contextmanager
def patched(*triples):
    """Set (object, attribute, value) for the block; restore every one after."""
    saved = [(o, a, a in vars(o), getattr(o, a, None)) for o, a, _v in triples]
    try:
        for o, a, v in triples:
            setattr(o, a, v)
        yield
    finally:
        for o, a, had, v in reversed(saved):
            if had:
                setattr(o, a, v)
            elif a in vars(o):
                delattr(o, a)


@contextlib.contextmanager
def keyed(key, roots, prod_roots):
    """The run's allowance key ``key`` opening ``roots``, with ``prod_roots`` as the production roots."""
    p, saved_env = CFG.paths, os.environ.get(ALLOW_KEY_ENV)
    saved = (p.PRODUCTION_ROOTS, p.PRODUCTION_WRITES_ALLOWED, CFG.allow_key)
    assert p.PRODUCTION_WRITES is False
    try:
        p.PRODUCTION_ROOTS = tuple(prod_roots)
        p.PRODUCTION_WRITES_ALLOWED = {key: tuple(roots)} if key else {}
        CLI._set_allow_key(CFG, key)
        yield
    finally:
        p.PRODUCTION_ROOTS, p.PRODUCTION_WRITES_ALLOWED, CFG.allow_key = saved
        if saved_env is None:
            os.environ.pop(ALLOW_KEY_ENV, None)
        else:
            os.environ[ALLOW_KEY_ENV] = saved_env


class _U:
    def __init__(self, name='', **kw):
        self.name, self.meta, self.notes, self.outputs, self.checks = name, dict(kw), [], [], []
        self.status, self.reason = None, ''

    def note(self, t):
        self.notes.append(t)

    def add_output(self, path, cls, test=True, **ctx):
        self.outputs.append((path, cls))

    def add_input(self, *a, **k):
        pass

    def check(self, name, ok, **kw):
        self.checks.append((name, bool(ok), kw))

    def failed_tests(self):
        return [dict(name=n, passed=False) for n, ok, _kw in self.checks if not ok]


class _Run:
    """core.record's unit outcomes: a refusal or a no-input closes the unit with that status, swallowed; else done."""

    def __init__(self, out):
        self.out_root, self.units = out, []

    @contextlib.contextmanager
    def unit(self, name, **kw):
        u = _U(name, **kw)
        self.units.append(u)
        try:
            yield u
        except Refusal as e:
            u.status, u.reason = 'refused', str(e)
            return
        except NoInput as e:
            u.status, u.reason = 'no-input', str(e)
            return
        u.status = 'done'

    def by(self, name):
        return [u for u in self.units if u.name == name]


def parse(argv):
    """`exopipe3 pages` arguments, parsed as cli.main parses them."""
    import exopipe.phase3.steps.pages as mod
    sp = argparse.ArgumentParser(prog='exopipe3 pages')
    mod.add_arguments(sp)
    CLI._common(sp, mod)
    return sp.parse_args(argv)


def put(path, text):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w') as f:
        f.write(text)


def frozen_tree(root):
    """A frozen code tree (FROZEN.ok + a MANIFEST.sha256 that verifies) with the two roots."""
    for d in ('exopipe_ops', 'clv15'):
        os.makedirs(os.path.join(root, d), exist_ok=True)
    put(os.path.join(root, 'exopipe_ops', 'sublst_pages_prep.py'), 'x = 1\n')
    put(os.path.join(root, 'FROZEN.ok'), 'ok\n')
    put(os.path.join(root, 'MANIFEST.sha256'),
        f'{hashlib.sha256(b"x = 1" + bytes([10])).hexdigest()}  exopipe_ops/sublst_pages_prep.py\n')
    return root


def catalog(d):
    """An all-nights catalog directory as frozen_entry checks it (source_catalogs_noveto_<K> with their grouping
    record, prep's required files, the localizations)."""
    from exopipe.phase3.lib.catalog.wraps import builder_grouping as BG
    S = CFG.pages_sublst
    for g in ('noveto_I_sb', 'noveto_V_sb', 'noveto_V_wb'):
        put(os.path.join(d, f'source_catalogs_{g}', BG.PROVENANCE), '{}\n')
    for f in tuple(S.REQUIRED_FILES) + tuple(S.NIGHT_ALL_NIGHTS_FILES) + ('localizations_noveto/localizations.csv',):
        put(os.path.join(d, f), 'a,b\n1,2\n')
    return d


# ---- the world: a grouping, night passes and their indexes, the served runs -----------------------------------------
class World:
    """A transients root TR (the served runs Run_SLST<hh>B, the night directories, NIGHT_OUT), a grouping directory G
    with its items' lock, an out root for the run records, a frozen code tree."""

    def __init__(self, tag):
        self.W = os.path.realpath(tempfile.mkdtemp(prefix=f'pages_night_index_{tag}_'))
        self.TR, self.G, self.OUT = (os.path.join(self.W, x) for x in ('tr', 'grouping_sublst', 'out'))
        for d in (self.TR, self.G, self.OUT):
            os.makedirs(d)
        put(os.path.join(self.G, IS.NIGHT_LOCK), 'item 07h_2026-12-10 holds the lock\n')
        self.tree = frozen_tree(os.path.join(self.W, 'frz'))
        self.n = 0
        self.regroup('g1')

    def regroup(self, tag, record=True):
        """A grouping run: both tables replaced; its done record written (``record`` False: a run still writing)."""
        self.n += 1
        tables = {}
        for S in ('I', 'V'):
            t = os.path.join(self.G, f'grouping_{S}', GS.DETECTIONS)
            put(t + '.tmp', f'grouping {tag} {S}\n')
            os.replace(t + '.tmp', t)
            tables[S] = dict(path=t, sha1=GS.table_digest(t))
        if record:
            self.record(tag, tables)
        return tables

    def record(self, tag, tables):
        put(os.path.join(self.G, '_records', 'catalog', f'group_{tag}.json'),
            json.dumps(dict(status='done', finished=f'2026-12-18T00:00:{self.n:02d}Z',
                            meta=dict(stage=GS.STAGE, stokes=['I', 'V'], tables=tables))))

    def present(self):
        return {S: dict(path=t, sha1=sha) for S in ('I', 'V') for t, sha in [GS.recorded_table(self.G, S)]}

    def night_dir(self, item):
        S = CFG.pages_sublst
        return S.NIGHT_DIR.format(transients_root=self.TR, lst=item[0], arm=S.ARM, night=item[1])

    def index(self, item, hours, written, tables=None):
        """The night pass's index hour_views.json: ``hours`` {LST: (kind, root, state digest, written here)}."""
        nd = self.night_dir(item)
        out = {}
        for L, (kind, root, digest, here) in hours.items():
            out[L] = dict(kind=kind, root=root, state_digest=digest, written_here=here, nights=[item[1]],
                          all_nights=root if kind == 'all-nights' else catalog(os.path.join(self.W, 'cats', L)),
                          keys={'noveto_V_sb': dict(kind='delta' if kind == 'view' else 'all-nights',
                                                    record_sha1=f'rec-{L}-{digest}')})
            if kind == 'view':
                put(os.path.join(root, 'hour_view.json'), '{}')
        put(os.path.join(nd, CFG.pages_sublst.NIGHT_INDEX),
            json.dumps(dict(version=1, lst=item[0], night=item[1], written=written, hours=out, not_viewed=[],
                            tables=tables or self.present())))
        return nd

    def view(self, item, L):
        return os.path.join(self.night_dir(item), 'views', L)

    def allnights(self, L):
        return catalog(os.path.join(self.W, 'cats', L))

    def served(self, L):
        """(vid, catalog_view) of the version Run_SLST<L>B serves, or None."""
        U = os.path.join(self.TR, f'Run_SLST{L[:2]}B')
        v = versions.served(U)
        if v is None:
            return None
        return v.vid, (NV.read_record(v.run) or {}).get('catalog_view') or {}

    def ctx(self):
        """The config this world stands in for (restored after)."""
        return patched((CFG.paths, 'TRANSIENTS_ROOT', self.TR), (CFG.pages_sublst, 'NIGHT_OUT',
                                                                 '{transients_root}/_sublst_pages_night'),
                       (CFG.pages_sublst, 'CODE_TREE', self.tree), (CFG.catalog_grouping, 'SUBLST_DIR', self.G),
                       (CFG.site, 'REVIEW_HOST', None), (CFG.catalog_sublst, 'NIGHT_LOCK_WAIT_S', 5))

    def args(self, item=None, *extra):
        ep = 'newest' if item is None else f'{item[0]}_{item[1]}'
        return parse(['--tier', 'sublst', '--epochs', ep, '--out', self.OUT, '--sublst-place-target', self.TR + '/']
                     + list(extra))

    def close(self):
        shutil.rmtree(self.W, ignore_errors=True)


@contextlib.contextmanager
def stages(hooks=None, seal_hooks=None):
    """The prep, input, build and index stages as stand-ins (prep writes the page run with its record and catalog view,
    as the build writes them); the place stage is the real one, its seal's page-run test a stand-in. ``hooks``
    {(item, LST): f()} run after that hour's place; ``seal_hooks`` {(item, LST): f()} run inside its seal (after the
    hour's pre-check, before its pointer switch)."""
    hooks, seal_hooks = dict(hooks or {}), dict(seal_hooks or {})
    real_place = TS.stage_place

    def prep(c, run, done, lst):
        P = TS.P_of(c, lst)
        c.carried[lst] = []                                 # as stage_prep: nothing carried by the stand-in
        with run.unit(f'{lst}:prep', tier='sublst', stage='prep', lst=lst) as u:
            u.meta['catalog_view'] = TS.catalog_view_record(c, lst)
            u.meta['catalog_read'] = TS.catalog_read(c, lst)
            shutil.rmtree(P, ignore_errors=True)
            placement.make_dirs(P)
            put(os.path.join(P, 'candidates', 'V', 'x', f'page_{c.item[0]}_{lst}.txt'), f'{c.item} {lst}')
            NV.write_record(P, dict(version=NV.VERSION, complete=True, lst=lst,
                                    catalog_view=TS.catalog_view_record(c, lst)))
        TS.settle(done, f'{lst}:prep', u)

    def mark(*names):
        def f(c, run, done, lst, K=None):
            for n in names:
                done[n.format(lst=lst, K=K)] = 'done'
        return f

    def place(c, run, done, lst):
        c._seal_hook = seal_hooks.pop((c.item, lst), None)
        real_place(c, run, done, lst)
        hooks.pop((c.item, lst), lambda: None)()

    def page_run_check(run, cat_dir):
        cs = [c_ for c_ in CTX if getattr(c_, '_seal_hook', None)]
        for c_ in cs:
            h, c_._seal_hook = c_._seal_hook, None
            h()
        return True, f'stand-in page-run test on {run}'

    with patched((TS, 'stage_prep', prep), (TS, 'stage_input', mark('{lst}:input')),
                 (TS, 'stage_build', mark('{lst}:build')), (TS, 'stage_index', mark('{lst}:index:{K}')),
                 (TS, 'stage_place', place), (TS, 'page_run_check', page_run_check),
                 (TS, '_page_run_output', lambda *a: None)):
        yield


CTX = []                                    # the contexts of the runs in flight (their seal hooks)


def run_item(w, item=None, *extra):
    """`pages --tier sublst --epochs <item>` (None: newest) in world ``w``: (outcome, the run's units, the context)."""
    args = w.args(item, *extra)
    run = _Run(w.OUT)
    real_context = TS.context
    seen = []

    def context(a, r):
        c = real_context(a, r)
        seen.append(c)
        CTX.append(c)
        return c
    try:
        with keyed(None, (), ()), patched((TS, 'context', context)):
            TS.run(args, run)
        out = 'done'
    except NoInput as e:
        out = f'no-input: {e}'
    except Refusal as e:
        out = f'refused: {e}'
    finally:
        CTX[:] = [c for c in CTX if c not in seen]
    return out, run, (seen[0] if seen else None)


def placed(run):
    return sorted(u.meta['lst'] for u in run.units if u.meta.get('stage') == 'place' and u.status == 'done')


# =====================================================================================================================
# FIX A
# =====================================================================================================================
def test_stage_root_is_night_out_in_a_night_only():
    """A night's page run P and staged view lie under pages_sublst.NIGHT_OUT ({transients_root} filled); outside a
    night under the out root. The run records stay under --out (the lease)."""
    w = World('root')
    try:
        with w.ctx():
            assert CFG.pages_sublst.NIGHT_OUT == '{transients_root}/_sublst_pages_night'
            R = os.path.join(w.TR, '_sublst_pages_night')
            c = types.SimpleNamespace(night_dir=w.night_dir(A_ITEM), out=w.OUT)
            assert TS.night_root(c) == R == TS.stage_root(c)
            assert TS.P_of(c, '07h') == os.path.join(R, 'Run_SLST07B')
            assert TS.staged_view(c, '07h') == os.path.join(R, '_night', '07h', 'catalog')
            c2 = types.SimpleNamespace(night_dir=None, out=w.OUT)
            assert TS.stage_root(c2) == w.OUT and TS.P_of(c2, '07h') == os.path.join(w.OUT, 'Run_SLST07B')
            assert common.Lease(w.OUT, TS.P_of(c, '07h')).path == os.path.join(w.OUT, '_records', 'pages',
                                                                               'Run_SLST07B.lease')
    finally:
        w.close()


def test_link_carry_refuses_a_copy():
    """night._link with carry 'link': a hard link where one can be made; where only a copy could be made - attributes
    other than placement gives the new name, or the link fails (EXDEV) - REFUSES, nothing written at the new name;
    carry 'any' copies there. link_blocks and link_masters pass the carry on. An unknown carry REFUSES."""
    W = tempfile.mkdtemp(prefix='pages_night_index_link_')
    try:
        a, b = os.path.join(W, 'old', 'x.png'), os.path.join(W, 'new', 'x.png')
        put(a, 'img')
        os.makedirs(os.path.dirname(b))
        want = placement.target_attrs(b)
        os.chmod(a, want['mode'])
        assert NV._link(a, b, 'link') == 'linked' and os.stat(a).st_ino == os.stat(b).st_ino
        os.remove(b)
        os.chmod(a, 0o600)
        try:
            NV._link(a, b, 'link')
            raise AssertionError('a copy was made')
        except NV.NightRefusal as e:
            assert 'would be COPIED' in str(e) and 'mode 0o600' in str(e) and str(e).endswith('REFUSING'), e
        assert not os.path.lexists(b)
        assert NV._link(a, b) == 'copied' and os.stat(a).st_ino != os.stat(b).st_ino
        os.remove(b)
        os.chmod(a, want['mode'])
        real = os.link

        def xdev(x, y):
            raise OSError(errno.EXDEV, 'Invalid cross-device link')
        with patched((os, 'link', xdev)):
            try:
                NV._link(a, b, 'link')
                raise AssertionError('a copy was made across file systems')
            except NV.NightRefusal as e:
                assert 'the hard link failed (EXDEV' in str(e), e
            assert not os.path.lexists(b)
            assert NV._link(a, b, 'any') == 'copied'
        assert os.link is real
        try:
            NV._link(a, b + '2', 'copy')
            raise AssertionError('an unknown carry')
        except NV.NightRefusal as e:
            assert 'is not one of' in str(e), e
        # link_blocks passes the carry on (the earlier run's image of another mode: refused, not copied)
        base, run = os.path.join(W, 'base'), os.path.join(W, 'run')
        put(os.path.join(base, 'candidates', 'V', 'A', 'rank00001.png'), 'p')
        os.chmod(os.path.join(base, 'candidates', 'V', 'A', 'rank00001.png'), 0o600)
        os.makedirs(run)
        pl = dict(link=[(0, 'candidates/V/A/rank00001.png')], blocks=[(1, 0, 'candidates/V/A/rank00002.png')])
        try:
            NV.link_blocks(base, run, pl, 'link')
            raise AssertionError('link_blocks copied')
        except NV.NightRefusal as e:
            assert 'would be COPIED' in str(e), e
        got = NV.link_blocks(base, run, pl)
        assert {k: got[k] for k in ('linked', 'copied')} == dict(linked=0, copied=1), got
        assert got['pairs'] == [(os.path.join(base, 'candidates/V/A/rank00001.png'),
                                 os.path.join(run, 'candidates/V/A/rank00002.png'))], got
        # link_masters passes the carry on (a window Master of another mode: refused, not copied)
        rel = 'loo_masters/07h_2026-12-10/18MHz/I/loo_master_w0.fits'
        put(os.path.join(base, rel), 'm')
        os.chmod(os.path.join(base, rel), 0o600)
        fk = NV.frame_key('07h', '2026-12-10', '0', '18MHz')
        with patched((NV, 'run_vouches', lambda b, i: ''), (NV, 'masters_in', lambda *a: ['same inputs']),
                     (NV, 'read_record', lambda b: dict(frames={fk: dict(masters_in=['same inputs'])}))):
            try:
                NV.link_masters(base, run, {}, '/sub', 'link')
                raise AssertionError('link_masters copied')
            except NV.NightRefusal as e:
                assert 'would be COPIED' in str(e) and rel in str(e), e
            assert not os.path.lexists(os.path.join(run, rel))
            lm = NV.link_masters(base, run, {}, '/sub')
            assert {k: lm[k] for k in ('carried', 'linked', 'copied')} == dict(carried=1, linked=0, copied=1), lm
    finally:
        shutil.rmtree(W, ignore_errors=True)


def test_carried_test_and_link_probe():
    """carried_test: with carry 'link' every carried file has the earlier run's inode, size and modification time (a
    copy with its times fails); with 'any' size and time. link_probe: '' when a file of the earlier run can be
    hard-linked into the new run (the probe link removed), else the reason; '' when the earlier run holds no record."""
    W = tempfile.mkdtemp(prefix='pages_night_index_probe_')
    try:
        a, b, c = (os.path.join(W, x) for x in ('a.fits', 'b.fits', 'c.fits'))
        put(a, 'master')
        os.link(a, b)
        shutil.copy2(a, c)
        assert NV.carried_test([(a, b)], 'link')[0] and NV.carried_test([(a, c)])[0]
        ok, detail, n = NV.carried_test([(a, b), (a, c)], 'link')
        assert not ok and n == 2 and '1 of 2 carried file(s) have the earlier run\'s inode, size and modification' \
            in detail and c in detail, detail
        os.utime(c, ns=(1, 1))
        assert not NV.carried_test([(a, c)])[0]
        assert NV.carried_test([], 'link') == (True, '0 of 0 carried file(s) have the earlier run\'s inode, size and '
                                                     'modification time', 0)
        base, run = os.path.join(W, 'base'), os.path.join(W, 'run')
        os.makedirs(run)
        assert NV.link_probe(base, run) == ''                       # no record: nothing is carried from it
        put(os.path.join(base, NV.RECORD), '{}')
        assert NV.link_probe(base, run) == '' and os.listdir(run) == []

        def xdev(x, y):
            raise OSError(errno.EXDEV, 'Invalid cross-device link')
        with patched((os, 'link', xdev)):
            why = NV.link_probe(base, run)
        assert 'cannot be hard-linked into' in why and 'EXDEV' in why and 'every carried file would be a copy' in why
        assert os.listdir(run) == []
    finally:
        shutil.rmtree(W, ignore_errors=True)


def test_prep_refuses_when_no_hard_link_can_be_made():
    """Prep of a night's hour with an earlier page run: when no file of it can be hard-linked into the page run (another
    file system, another mount), the hour REFUSES before the prep script runs; else its leave-one-out window Masters
    are carried with carry 'link' and their content test recorded (carried.links). Its catalog view is in the unit's
    meta. The hour here is one the index views as its all-nights directory (prepared from it: F1)."""
    from exopipe.phase3.lib.catalog import conform_inputs as CI
    w = World('prep')
    try:
        with w.ctx():
            FL = w.allnights('08h')
            w.index(A_ITEM, {'08h': ('all-nights', FL, 's8', False)}, '2026-12-18T01:00:00Z')
            B = os.path.join(w.TR, 'Run_SLST08B')                    # the earlier page run (the served run)
            put(os.path.join(B, NV.RECORD), json.dumps(dict(version=NV.VERSION, complete=True)))
            seen = []

            def fake_lrun(u, script, a, env=None, cwd=None, log=None, **kw):
                seen.append(dict(env or {}))
                return types.SimpleNamespace(ok=True, reason='stub')
            with patched((CI, 'check', lambda *a: (True, 'stub')), (TS.mirror, 'gate', lambda *a: []),
                         (common, 'lrun', fake_lrun)), keyed(None, (), ()):
                c = TS.context(w.args(A_ITEM), _Run(w.OUT))
                assert c.lsts == ['08h'] and c.frozen['08h']['catalog'] == FL and not c.frozen['08h']['problems']
                TS.night_root_gate(c)

                def xdev(x, y):
                    raise OSError(errno.EXDEV, 'Invalid cross-device link')
                run = _Run(w.OUT)
                with patched((os, 'link', xdev)):
                    TS.stage_prep(c, run, {}, '08h')
                u = run.units[-1]
                assert u.status == 'refused' and 'carry by hard link only' in u.reason and 'EXDEV' in u.reason, u.reason
                assert not seen
                run, done = _Run(w.OUT), {}
                TS.stage_prep(c, run, done, '08h')
                u = run.units[-1]
                assert u.status == 'done' and done == {'08h:prep': 'done'}, (u.status, u.reason)
                assert u.meta['loo_masters_carried']['carry'] == 'link', u.meta
                assert ('carried.links', True) in [(n, ok) for n, ok, _k in u.checks], u.checks
                assert u.meta['catalog_view']['kind'] == 'all-nights' and u.meta['catalog_view']['root'] == FL
                assert seen[-1]['EXOPIPE3_PAGES_CATALOG'] == FL and TS.catalog_read(c, '08h') == FL
                assert os.path.isdir(os.path.join(w.TR, '_sublst_pages_night', 'Run_SLST08B'))
    finally:
        w.close()


def test_staging_space_counts_only_unlinked_bytes():
    """In the pages of a night the staging space gate subtracts, from the served version's size, the bytes of its files
    under loo_masters/ and candidates/ by its manifest (carried as hard links), when that version is the earlier page
    run and vouches for this code; the free bytes asked on the stage root's file system (NIGHT_OUT). Outside a night,
    or when the earlier run does not vouch, nothing is subtracted."""
    w = World('space')
    try:
        with w.ctx():
            idn = dict(code='c1', samples={'x': 1}, search_root='/s')
            P0 = os.path.join(w.W, 'p0', 'Run_SLST06B')
            put(os.path.join(P0, 'loo_masters', '06h_2026-12-01', 'sb1', 'V', 'loo_master_w0.fits'), 'm' * 1000)
            put(os.path.join(P0, 'candidates', 'V', 'A', 'rank00001.png'), 'p' * 500)
            put(os.path.join(P0, 'source_catalogs', 'x.csv'), 's' * 200)
            NV.write_record(P0, dict(version=NV.VERSION, complete=True, **idn))
            U = os.path.join(w.TR, 'Run_SLST06B')
            with patched((TS, 'page_run_check', lambda r, cat: (True, 'stand-in'))):
                TS.place_version(_U(), P0, U, 'a served version', '/nonexistent')
            n = versions.served(U).record()['n_bytes']
            asked = []
            S = CFG.pages_sublst
            c = types.SimpleNamespace(night_dir=w.night_dir(A_ITEM), out=w.OUT, place_target=w.TR + '/',
                                      base_runs=w.TR, ident=idn)
            with keyed(None, (), (w.TR,)), patched((TS, 'free_bytes', lambda p: (asked.append(p) or 10 ** 15, p))):
                sp = TS.staging_space(c, os.path.join(TS.stage_root(c), 'Run_SLST06B'))
                assert asked[-1] == os.path.join(w.TR, '_sublst_pages_night') == sp['path'], asked
                assert sp['base'] == n and sp['linked'] == 1500, sp
                assert sp['need'] == n - 1500 + S.STAGING_MIN_FREE_BYTES, sp
                assert 'less 1500 bytes carried as hard links' in sp['how'], sp
                c.ident = dict(idn, code='c2')                       # the earlier run does not vouch: all counted
                sp = TS.staging_space(c, os.path.join(TS.stage_root(c), 'Run_SLST06B'))
                assert sp['linked'] == 0 and 'another code' in sp['linked_how'], sp
                c2 = types.SimpleNamespace(night_dir=None, out=w.OUT, place_target=w.TR + '/', base_runs=w.TR,
                                           ident=idn)
                sp = TS.staging_space(c2, os.path.join(w.OUT, 'Run_SLST06B'))
                assert sp['linked'] == 0 and sp['need'] == n + S.STAGING_MIN_FREE_BYTES and asked[-1] == w.OUT, sp
    finally:
        w.close()


def test_night_root_write_guard():
    """The stage root is written only when it lies outside the production roots or the run's key opens it: the per-hour
    key 'pages:sublst:epoch' (config: NIGHT_OUT entered with it) - nothing written otherwise; made by the directory
    rule."""
    w = World('guard')
    try:
        with w.ctx():
            c = types.SimpleNamespace(night_dir=w.night_dir(A_ITEM), out=w.OUT)
            R = TS.night_root(c)
            with keyed('pages:sublst:epoch', (os.path.join(w.TR, 'Run_SLST07B'),), (w.TR,)):
                try:
                    TS.night_root_gate(c)
                    raise AssertionError('no refusal')
                except Refusal as e:
                    assert str(e).startswith('P17 pages of a night: pages_sublst.NIGHT_OUT') and 'nothing written' \
                        in str(e), e
                assert not os.path.exists(R)
            with keyed('pages:sublst:epoch', (R,), (w.TR,)):
                TS.night_root_gate(c)
            assert os.path.isdir(R)
        tra = '/data07/gh/phase3/transients'
        assert CFG.paths.PRODUCTION_WRITES_ALLOWED['pages:sublst:epoch'][-1] == f'{tra}/_sublst_pages_night'
        assert f'{tra}/_sublst_pages_night' not in CFG.paths.PRODUCTION_WRITES_ALLOWED['pages:sublst:replace']
    finally:
        w.close()


# =====================================================================================================================
# F1
# =====================================================================================================================
def test_place_by_index_every_hour_and_skip_at_state():
    """Without --lsts every hour of the index is made and placed: a view the pass wrote (06h), a view it carried from an
    earlier pass (07h, written_here False) and an hour it views as its all-nights directory (08h: prepared from that
    directory). Each placed version records the entry's root and state digest; a second run skips every hour (its prep
    unit no-input, nothing placed); an entry at another state, or at the same state under another root, or a served
    version without the record (placed before F1) is placed again. night_view: None for the all-nights hour, REFUSES
    for an unknown kind or an hour the pass did not view."""
    w = World('f1')
    try:
        with w.ctx(), stages():
            FL = w.allnights('08h')
            earlier = w.view(('06h', '2026-12-09'), '07h')
            hours = {'06h': ('view', w.view(A_ITEM, '06h'), 's6', True), '07h': ('view', earlier, 's7', False),
                     '08h': ('all-nights', FL, 's8', False)}
            w.index(A_ITEM, hours, '2026-12-18T01:00:00Z')
            out, run, c = run_item(w, A_ITEM)
            assert out == 'done' and placed(run) == ['06h', '07h', '08h'], (out, [(u.name, u.status, u.reason)
                                                                                  for u in run.units])
            assert c.lsts == ['06h', '07h', '08h'] and set(c.frozen) == {'08h'} and c.frozen['08h']['catalog'] == FL
            assert TS.night_view(c, '08h') is None and TS.night_view(c, '06h')['root'] == hours['06h'][1]
            assert run.by('08h:prep')[0].meta['catalog_read'] == FL
            for L, (kind, root, dg, here) in hours.items():
                cv = w.served(L)[1]
                assert (cv['kind'], cv['root'], cv['state_digest'], cv['written_here']) == (kind, root, dg, here), cv
                assert cv['index'] == os.path.join(w.night_dir(A_ITEM), 'hour_views.json')
                assert cv['tables'] == {S: t['sha1'] for S, t in w.present().items()}
            vids = {L: w.served(L)[0] for L in hours}
            out, run, c = run_item(w, A_ITEM)
            assert out == 'done' and placed(run) == [] and {w.served(L)[0] for L in hours} == set(vids.values())
            assert all(u.status == 'no-input' and 'already placed at the index entry\'s root and state' in u.reason
                       for u in run.units) and len(run.units) == 3, [(u.name, u.status) for u in run.units]
            # another state (06h), the same state under another root (07h), a version without the record (08h)
            hours2 = dict(hours, **{'06h': ('view', hours['06h'][1], 's6b', True),
                                    '07h': ('view', w.view(A_ITEM, '07h'), 's7', True)})
            w.index(A_ITEM, hours2, '2026-12-18T02:00:00Z')
            U8 = os.path.join(w.TR, 'Run_SLST08B')
            P8 = os.path.join(w.W, 'legacy', 'Run_SLST08B')
            put(os.path.join(P8, 'x.txt'), 'a version placed before F1')
            with patched((TS, 'page_run_check', lambda r, cat: (True, 'stand-in'))):
                TS.place_version(_U(), P8, U8, 'before F1', '/nonexistent')
            assert w.served('08h')[1] == {}
            ok, why = TS.placed_at_state(c, '08h', TS.P_of(c, '08h'))
            assert not ok and 'records no catalog view (placed before F1)' in why, why
            out, run, c = run_item(w, A_ITEM)
            assert out == 'done' and placed(run) == ['06h', '07h', '08h'], [(u.name, u.status) for u in run.units]
            assert w.served('06h')[1]['state_digest'] == 's6b' and w.served('07h')[1]['root'] == w.view(A_ITEM, '07h')
            # night_view refusals
            c.views['06h'] = dict(c.views['06h'], kind='other')
            for L in ('06h', '05h'):
                try:
                    TS.night_view(c, L)
                    raise AssertionError(L)
                except Refusal as e:
                    assert ('neither view nor all-nights' if L == '06h' else 'did not view 05h') in str(e), e
    finally:
        w.close()


def test_an_hour_with_another_tie_table_is_placed_again():
    """The reference tie is measured again without a new catalog state: a served version at the entry's root and state
    is not current when its tie_members.csv differs from the one a page run made now would carry - the all-nights build's
    (08h) or the view's own (06h); also when only one of the two exists. Equal tables, or none on both sides: current."""
    w = World('tie')
    try:
        with w.ctx(), stages():
            FL, V6 = w.allnights('08h'), w.view(A_ITEM, '06h')
            w.index(A_ITEM, {'06h': ('view', V6, 's6', True), '08h': ('all-nights', FL, 's8', False)},
                    '2026-12-18T01:00:00Z')
            out, run, c = run_item(w, A_ITEM)
            assert out == 'done' and placed(run) == ['06h', '08h'], out
            T8 = os.path.join(w.W, 'tie', 'tie_members.csv')
            c.frozen['08h'] = dict(c.frozen['08h'], tie=T8)
            for L, now in (('06h', os.path.join(V6, 'tie_members.csv')), ('08h', T8)):
                P = TS.P_of(c, L)
                old = os.path.join(os.path.realpath(TS.target_run(c, P)), 'tie_members.csv')
                at = lambda: TS.placed_at_state(c, L, P)        # noqa: E731,B023
                assert not os.path.exists(old) and TS.tie_now(c, L, c.views[L]) == '' and at()[0], at()
                put(now, 'cand_id,tie\n1,a\n')
                assert TS.tie_now(c, L, c.views[L]) == now
                assert not at()[0] and 'another reference-tie table' in at()[1], at()       # served without, now with
                put(old, 'cand_id,tie\n1,b\n')                                               # the same size, other values
                assert not at()[0] and TS.hour_skip(c, L, P) is None, at()
                put(old, 'cand_id,tie\n1,a\n')
                assert at()[0] and TS.hour_skip(c, L, P)[0] == 'placed', at()
                os.remove(now)
                assert not at()[0] and '(none)' in at()[1], at()                            # served with, now without
    finally:
        w.close()


def test_build_writes_the_catalog_view_into_the_record():
    """The build's record page_blocks.json carries the catalog view of the night's hour (catalog_view_record: the index
    and its tables, the entry's kind, root, state digest, written here), and so does the placed version; outside a
    night it carries none. The carried counts separate hard links from copies."""
    w = World('build')
    try:
        with w.ctx():
            w.index(A_ITEM, {'06h': ('view', w.view(A_ITEM, '06h'), 's6', True)}, '2026-12-18T01:00:00Z')
            K = 'V_sb'
            pl = dict(link=[], render=[], blocks=[], whole='', why={}, selection='sel', rows=[])
            with patched((TS, 'gate_code', lambda c, u: None), (TS.mirror, 'gate', lambda *a: []),
                         (TS, 'has_sel', lambda P, K_: K_ == K), (common, 'legacy_script', lambda *a: 'script'),
                         (TS, 'code_env', lambda c: {}), (NV, 'run_frames', lambda *a: {}),
                         (NV, 'plan', lambda *a: pl), (NV, 'reduced', lambda *a: (None, [])),
                         (NV, 'rename', lambda *a: (0, [])),
                         (NV, 'test', lambda P, sets, frames, dropped=(): (True, 'ok', {
                             k: dict(images=0, without_image=0, same_frame_duplicates_dropped=0) for k in sets})),
                         (common, 'server_png_re', lambda roots: re.compile('x^')),
                         (TS, 'ident', lambda c: dict(code='c', samples={}, search_root='s'))), keyed(None, (), ()):
                c = TS.context(w.args(A_ITEM), _Run(w.OUT))
                P = TS.P_of(c, '06h')
                os.makedirs(P)
                run = _Run(w.OUT)
                c.carried['06h'] = []                               # as prep leaves it
                TS.stage_build(c, run, {'06h:input': 'done'}, '06h')
                assert run.units[-1].status == 'done', run.units[-1].reason
                assert ('carried.manifest', True) in [(n, ok) for n, ok, _k in run.units[-1].checks]
                rec = NV.read_record(P)
                assert rec['catalog_view'] == TS.catalog_view_record(c, '06h') and rec['catalog_view']['state_digest'] \
                    == 's6' and rec['sets'][K]['carried_linked'] == 0 and rec['sets'][K]['carried_as_copies'] == 0
                c.night_dir = None
                TS.stage_build(c, _Run(w.OUT), {'06h:input': 'done'}, '06h')
                assert 'catalog_view' not in NV.read_record(TS.P_of(c, '06h'))
    finally:
        w.close()


# =====================================================================================================================
# F2
# =====================================================================================================================
def test_index_superseded():
    """index_superseded: not superseded while the index's tables are the grouping's (path and sha1); superseded, with
    the present table's sha1 (I first), when a later grouping run replaced them or names another path; REFUSES when the
    index names no tables, or the grouping cannot be read (a table changed since its record: a run replacing it)."""
    w = World('sup')
    try:
        with w.ctx():
            t1 = w.present()
            r = IS.index_superseded(t1, w.G)
            assert not r['superseded'] and r['sha1'] == '', r
            t2 = w.regroup('g2')
            r = IS.index_superseded(t1, w.G)
            assert r['superseded'] and r['sha1'] == t2['I']['sha1'] and 'I: index' in r['detail'], r
            assert not IS.index_superseded(t2, w.G)['superseded']
            moved = dict(t2, V=dict(t2['V'], path=t2['V']['path'] + '.elsewhere'))
            r = IS.index_superseded(moved, w.G)
            assert r['superseded'] and r['sha1'] == t2['V']['sha1'], r
            for bad in ({}, None):
                try:
                    IS.index_superseded(bad, w.G)
                    raise AssertionError('no tables')
                except GS.StageRefusal as e:
                    assert 'names no grouping tables' in str(e), e
            w.regroup('g3', record=False)
            try:
                IS.index_superseded(t2, w.G)
                raise AssertionError('a table being replaced was read')
            except GS.StageRefusal as e:
                assert 'changed since its grouping run recorded it' in str(e), e
            assert TS.index_grouping_dir(t2) == w.G
            try:
                TS.index_grouping_dir(dict(t2, V=dict(path='/x/grouping_V/detections.csv')))
                raise AssertionError('two grouping directories')
            except Refusal as e:
                assert 'in 2 directories' in str(e), e
    finally:
        w.close()


def hold_lock(w, seconds, then=None):
    """A thread that holds the items' lock (as an item that groups again does) for ``seconds``, runs ``then`` and
    releases it; returns (thread, the event set once it holds the lock)."""
    got = threading.Event()

    def body():
        fd = os.open(os.path.join(w.G, IS.NIGHT_LOCK), os.O_RDWR)
        fcntl.flock(fd, fcntl.LOCK_EX)
        got.set()
        time.sleep(seconds)
        if then:
            then()
        fcntl.flock(fd, fcntl.LOCK_UN)
        os.close(fd)
    t = threading.Thread(target=body, daemon=True)
    t.start()
    assert got.wait(10)
    return t, got


def test_superseded_item_ends_no_input_and_b_places_its_carried_hours():
    """Concurrent items A and B. A's pages place 06h; then B groups again. A's next hour finds the index superseded
    before its prep: the step ends NO-INPUT "superseded by grouping <B's sha1>", placing nothing more (07h, 08h not
    placed by A). B's pages place by B's index: 06h carried at A's root and state is skipped (A placed it), A's carried
    07h and the all-nights 08h are placed by B, with B's own 09h."""
    w = World('ab')
    try:
        with w.ctx():
            FL = w.allnights('08h')
            hA = {'06h': ('view', w.view(A_ITEM, '06h'), 's6', True),
                  '07h': ('view', w.view(A_ITEM, '07h'), 's7', True),
                  '08h': ('all-nights', FL, 's8', False)}
            w.index(A_ITEM, hA, '2026-12-18T01:00:00Z')
            b = {}

            def b_regroups():
                b['tables'] = w.regroup('gB')
                w.index(B_ITEM, dict({L: (k, r, d, False) for L, (k, r, d, _h) in hA.items()},
                                     **{'09h': ('view', w.view(B_ITEM, '09h'), 's9', True)}), '2026-12-18T02:00:00Z')
            with stages(hooks={(A_ITEM, '06h'): b_regroups}):
                out, run, c = run_item(w, A_ITEM)
                assert out.startswith('no-input: ') and f'superseded by grouping {b["tables"]["I"]["sha1"]}' in out \
                    and 'this step placed 06h before; nothing more is placed (07h, 08h not placed by it)' in out, out
                assert placed(run) == ['06h'] and not any(u.meta.get('lst') in ('07h', '08h') for u in run.units)
                assert w.served('07h') is None and w.served('08h') is None
                v6 = w.served('06h')[0]
                out, run, c = run_item(w, B_ITEM)
                assert out == 'done' and placed(run) == ['07h', '08h', '09h'], (out, [(u.name, u.status, u.reason[:80])
                                                                                      for u in run.units])
                assert run.by('06h:prep')[0].status == 'no-input' and w.served('06h')[0] == v6
                for L in ('07h', '08h', '09h'):
                    assert w.served(L)[1]['index'] == os.path.join(w.night_dir(B_ITEM), 'hour_views.json'), L
                    assert w.served(L)[1]['tables']['I'] == b['tables']['I']['sha1']
                assert w.served('07h')[1]['root'] == w.view(A_ITEM, '07h') and not w.served('07h')[1]['written_here']
    finally:
        w.close()


def test_regroup_at_the_switch_switches_nothing():
    """A stale view is never placed last: A passes 07h's pre-check; B groups again while A seals 07h (before the
    switch). A's switch guard compares again under the items' lock and switches nothing (the version discarded, the
    pointer unchanged); the place unit and the step end no-input. B then places 07h: the served version is B's."""
    w = World('switch')
    try:
        with w.ctx():
            hA = {'06h': ('view', w.view(A_ITEM, '06h'), 's6', True),
                  '07h': ('view', w.view(A_ITEM, '07h'), 's7', True)}
            w.index(A_ITEM, hA, '2026-12-18T01:00:00Z')
            b = {}

            def b_regroups():
                b['tables'] = w.regroup('gB')
                w.index(B_ITEM, {'07h': ('view', w.view(B_ITEM, '07h'), 's7b', True)}, '2026-12-18T02:00:00Z')
            with stages(seal_hooks={(A_ITEM, '07h'): b_regroups}):
                out, run, c = run_item(w, A_ITEM)
                pu = run.by('07h:place')[0]
                assert out.startswith('no-input: ') and 'superseded by grouping' in out and placed(run) == ['06h'], out
                assert pu.status == 'no-input' and 'not switched (the version is discarded)' in pu.reason, pu.reason
                sg = pu.meta['switch_guard']
                assert sg['superseded'].startswith(f'superseded by grouping {b["tables"]["I"]["sha1"]}') \
                    and sg['held_s'] < 5 and sg['lock'] == os.path.join(w.G, IS.NIGHT_LOCK), sg
                U7 = os.path.join(w.TR, 'Run_SLST07B')
                assert w.served('07h') is None and not os.path.lexists(U7)
                vs = U7 + '.versions'                           # the discarded version gone (its retire log kept)
                left = [d for d in os.listdir(vs) if os.path.isdir(os.path.join(vs, d)) and not d.startswith('.')]
                assert not left, os.listdir(vs)
                out, run, c = run_item(w, B_ITEM)
                assert out == 'done' and placed(run) == ['07h'] and w.served('07h')[1]['root'] == w.view(B_ITEM, '07h')
    finally:
        w.close()


def test_switch_waits_for_the_lock_and_refuses_after_its_wait():
    """The switch guard waits for the items' lock: B holds it while it groups again; A's switch waits, then finds the
    index superseded and switches nothing (the seconds waited recorded). A lock held past catalog_sublst.
    NIGHT_LOCK_WAIT_S REFUSES the place, nothing switched, the holder line named. Without a lock holder the guard holds
    it for the switch alone."""
    w = World('wait')
    try:
        with w.ctx():
            hA = {'06h': ('view', w.view(A_ITEM, '06h'), 's6', True),
                  '07h': ('view', w.view(A_ITEM, '07h'), 's7', True)}
            w.index(A_ITEM, hA, '2026-12-18T01:00:00Z')
            th = []
            with stages(seal_hooks={(A_ITEM, '07h'): lambda: th.append(hold_lock(w, 1.5, lambda: w.regroup('gB')))}):
                out, run, c = run_item(w, A_ITEM)
            th[0][0].join(10)
            sg = run.by('07h:place')[0].meta['switch_guard']
            assert out.startswith('no-input: ') and sg['waited_s'] >= 1.0 and sg['superseded'], (out, sg)
            assert placed(run) == ['06h'] and w.served('07h') is None
            sg6 = run.by('06h:place')[0].meta['switch_guard']
            assert sg6['superseded'] is None and sg6['waited_s'] < 1.0 and sg6['held_s'] < 5, sg6
            w.index(A_ITEM, hA, '2026-12-18T03:00:00Z', tables=w.present())          # A again, at the present grouping
            with patched((CFG.catalog_sublst, 'NIGHT_LOCK_WAIT_S', 0.5)):
                with stages(seal_hooks={(A_ITEM, '07h'): lambda: th.append(hold_lock(w, 3.0))}):
                    out, run, c = run_item(w, A_ITEM)
            th[-1][0].join(10)
            pu = run.by('07h:place')[0]
            assert out == 'done' and pu.status == 'refused' and 'is still held after 0 s' in pu.reason \
                and 'item 07h_2026-12-10 holds the lock' in pu.reason, (out, pu.status, pu.reason)
            assert w.served('07h') is None
    finally:
        w.close()


def test_precheck_reads_a_grouping_being_replaced_under_the_lock():
    """Before an hour, a grouping whose tables are being replaced (changed since their record) is read again under the
    items' lock: once the grouping run recorded them and released the lock the index is found superseded; read under
    the lock and still changed, the step REFUSES."""
    w = World('mid')
    try:
        with w.ctx():
            w.index(A_ITEM, {'06h': ('view', w.view(A_ITEM, '06h'), 's6', True)}, '2026-12-18T01:00:00Z')
            c = TS.context(w.args(A_ITEM), _Run(w.OUT))
            assert TS.supersession(c, 'test') is None
            t2 = w.regroup('g2', record=False)
            hold_lock(w, 1.0, lambda: w.record('g2', t2))
            why = TS.supersession(c, 'test')
            assert why.startswith(f'superseded by grouping {t2["I"]["sha1"]}') and c.superseded == why, why
            c.superseded = None
            w.regroup('g3', record=False)
            try:
                TS.supersession(c, 'test')
                raise AssertionError('no refusal')
            except Refusal as e:
                assert 'changed since its grouping run recorded it' in str(e), e
    finally:
        w.close()


def test_publish_switch_guard():
    """versions.publish enters ``switch_guard`` around the switch alone, after the seal: a guard that raises switches
    nothing (the pointer and the served version unchanged)."""
    W = os.path.realpath(tempfile.mkdtemp(prefix='pages_night_index_pub_'))
    try:
        U = os.path.join(W, 'Run_SLST06B')
        for i, boom in ((1, False), (2, True)):
            P = os.path.join(W, f'p{i}', 'Run_SLST06B')
            put(os.path.join(P, 'x.txt'), str(i))
            v = versions.begin(U, note='t')
            shutil.copytree(P, v.run, dirs_exist_ok=True) if sys.version_info >= (3, 8) else None
            entered = []

            @contextlib.contextmanager
            def guard():
                entered.append(os.path.isfile(v.path('VERSION.json')))
                if boom:
                    raise RuntimeError('superseded')
                yield
            try:
                versions.publish(U, v, note='t', switch_guard=guard)
                assert not boom
            except RuntimeError:
                assert boom
            assert entered == [True], entered
        assert open(os.path.join(U, 'x.txt')).read() == '1'
    finally:
        shutil.rmtree(W, ignore_errors=True)


# =====================================================================================================================
# THE RECOVERY FORM
# =====================================================================================================================
def test_recovery_form_places_the_newest_index_at_the_present_grouping():
    """`pages --tier sublst --epochs newest`: the night pass whose index is at the present grouping and was written last
    (A's index at an older grouping is passed over; of two at the present one the later); its hours placed by index.
    NO-INPUT when no index is at the present grouping; REFUSES with --lsts or --sublst-night-dir."""
    w = World('newest')
    try:
        with w.ctx(), stages():
            w.index(A_ITEM, {'06h': ('view', w.view(A_ITEM, '06h'), 's6', True)}, '2026-12-18T03:00:00Z')
            w.regroup('gB')
            w.index(B_ITEM, {'07h': ('view', w.view(B_ITEM, '07h'), 's7', True)}, '2026-12-18T01:00:00Z')
            w.index(C_ITEM, {'08h': ('view', w.view(C_ITEM, '08h'), 's8', True)}, '2026-12-18T02:00:00Z')
            nd, item, info = TS.newest_night()
            assert item == C_ITEM and nd == w.night_dir(C_ITEM) and info['candidates'] == 3, info
            assert sorted(info['at_present']) == sorted(os.path.join(w.night_dir(i), 'hour_views.json')
                                                        for i in (B_ITEM, C_ITEM)), info
            out, run, c = run_item(w, None)
            assert out == 'done' and placed(run) == ['08h'] and c.item == C_ITEM and c.recovery['index'] == \
                os.path.join(w.night_dir(C_ITEM), 'hour_views.json') and c.base_runs == w.TR, (out, c.item)
            w.regroup('gD')
            out, run, c = run_item(w, None)
            assert out.startswith('no-input: --epochs newest: none of the 3 night pass index(es)'), out
            for extra in (['--lsts', '08h'], ['--sublst-night-dir', w.night_dir(C_ITEM)]):
                out, run, c = run_item(w, None, *extra)
                assert out.startswith('refused: P18 --epochs newest: the pages of the newest night pass, alone'), out
    finally:
        w.close()


# =====================================================================================================================
# THE REVIEW OF #284: S1 (one lease per page run), S2 (a newer index's view is not placed over), S3 (the carried
# files against the sealed manifest), the dry run
# =====================================================================================================================
def test_one_lease_per_page_run_whatever_the_out_root():
    """S1: two runs of one item with different --out compute the same page run P under NIGHT_OUT and take the same
    lease (lease_root: the stage root's real path, also through a link to the transients root): while one holds it the
    other waits pages_sublst.NIGHT_LEASE_WAIT_S and REFUSES (P9), nothing placed; a holder that lets go within the wait
    lets it run. Outside a night the lease stays under the out root and waits pages.LEASE_WAIT_S."""
    w = World('lease')
    try:
        with w.ctx(), stages():
            w.index(A_ITEM, {'06h': ('view', w.view(A_ITEM, '06h'), 's6', True)}, '2026-12-18T01:00:00Z')
            other = os.path.join(w.W, 'out2')
            with keyed(None, (), ()):
                c1, c2 = TS.context(w.args(A_ITEM), _Run(w.OUT)), TS.context(w.args(A_ITEM), _Run(other))
                assert c1.out != c2.out and TS.P_of(c1, '06h') == TS.P_of(c2, '06h')
                assert TS.lease_root(c1) == TS.lease_root(c2) == os.path.join(w.TR, '_sublst_pages_night')
                assert TS.lease_wait(c1) == CFG.pages_sublst.NIGHT_LEASE_WAIT_S
                link = os.path.join(w.W, 'tr_link')
                os.symlink(w.TR, link)
                P1, R1 = TS.P_of(c1, '06h'), TS.lease_root(c1)
                with patched((CFG.paths, 'TRANSIENTS_ROOT', link)):
                    c3 = TS.context(w.args(A_ITEM), _Run(other))
                    assert TS.P_of(c3, '06h') != P1 and TS.lease_root(c3) == R1
                n = TS.context(parse(['--tier', 'sublst', '--lsts', '06h', '--out', other]), _Run(other))
                assert TS.lease_root(n) == os.path.realpath(other) and TS.lease_wait(n) == CFG.pages.LEASE_WAIT_S
            P = TS.P_of(c1, '06h')
            with patched((CFG.pages_sublst, 'NIGHT_LEASE_WAIT_S', 1), (CFG.pages_sublst, 'NIGHT_HOUR_WORST_S', 0),
                         (CFG.catalog_sublst, 'NIGHT_LOCK_WAIT_S', 0)):
                with common.Lease(TS.lease_root(c1), P, 0):           # item A's step holds the hour
                    run = _Run(other)
                    try:
                        with keyed(None, (), ()):
                            TS.run(w.args(A_ITEM, '--out', other), run)
                        raise AssertionError('two writers of one page run')
                    except Refusal as e:
                        assert str(e).startswith('P9: another exopipe3 pages job, or a child it started (fuser ') \
                            and f'holds the lease of {P} (' in str(e), e
                assert w.served('06h') is None and not run.units
            with patched((CFG.pages_sublst, 'NIGHT_LEASE_WAIT_S', 20), (CFG.pages_sublst, 'NIGHT_HOUR_WORST_S', 0),
                         (CFG.catalog_sublst, 'NIGHT_LOCK_WAIT_S', 0)):
                lease = common.Lease(TS.lease_root(c1), P, 0).__enter__()
                t = threading.Timer(1.0, lambda: lease.__exit__(None, None, None))
                t.start()
                t0 = time.time()
                run = _Run(other)
                with keyed(None, (), ()):
                    TS.run(w.args(A_ITEM, '--out', other), run)
                t.join(5)
                assert time.time() - t0 >= 0.9 and placed(run) == ['06h'], [(u.name, u.status) for u in run.units]
    finally:
        w.close()


def place_other(w, L, item, written, root):
    """A version of Run_SLST<L>B as another item's pages place it (its record's catalog view: the index of ``item``,
    written ``written``, the view ``root``)."""
    P = os.path.join(w.W, 'other', f'Run_SLST{L[:2]}B')
    shutil.rmtree(P, ignore_errors=True)
    put(os.path.join(P, 'x.txt'), f'{item} {L}')
    NV.write_record(P, dict(version=NV.VERSION, complete=True, lst=L, catalog_view=dict(
        index=os.path.join(w.night_dir(item), 'hour_views.json'), index_written=written, root=root, state_digest='sX')))
    with patched((TS, 'page_run_check', lambda r, cat: (True, 'stand-in'))):
        TS.place_version(_U(), P, os.path.join(w.TR, f'Run_SLST{L[:2]}B'), f'{item} places {L}', '/nonexistent')


D_ITEM = ('23h', '2026-12-10')                 # a second item of A's night: its index at the same grouping tables


def test_a_newer_indexs_view_is_never_placed_over():
    """S2: the 07h and 23h passes of one night at the same grouping tables (both current: supersession passes both)
    differ on hour 06h. The newer index (newest_night's order, index_order: written later, the tie by the greater path)
    wins in both orders: run after the newer, the older pass's hour ends no-input at its pre-check ("newer night pass
    index"), its other hours placed; run before it, the older's view is placed and the newer places over it. At a tie
    of written times the greater path (23h's) is the newer. The placed record names the index, its time and its sha1."""
    for tA, tD, newer in (('2026-12-18T01:00:00Z', '2026-12-18T02:00:00Z', 'D'),     # D written later
                          ('2026-12-18T04:00:00Z', '2026-12-18T03:00:00Z', 'A'),     # A written later
                          ('2026-12-18T05:00:00Z', '2026-12-18T05:00:00Z', 'D')):    # a tie: D's path is the greater
        for newer_first in (False, True):
            w = World('order')
            try:
                with w.ctx(), stages():
                    rA, rD = w.view(A_ITEM, '06h'), w.view(D_ITEM, '06h')
                    w.index(A_ITEM, {'06h': ('view', rA, 'sA', True), '07h': ('view', w.view(A_ITEM, '07h'), 's7',
                                                                              True)}, tA)
                    w.index(D_ITEM, {'06h': ('view', rD, 'sD', True)}, tD)
                    new_it, old_it = (D_ITEM, A_ITEM) if newer == 'D' else (A_ITEM, D_ITEM)
                    order = (new_it, old_it) if newer_first else (old_it, new_it)
                    runs = {}
                    for it in order:
                        out, run, c = run_item(w, it)
                        assert out == 'done', out
                        runs[it] = run
                    case = (tA, tD, newer, newer_first)
                    assert '06h' in placed(runs[new_it]), (case, [(u.name, u.status, u.reason)
                                                                  for u in runs[new_it].units])
                    ro = runs[old_it]
                    if newer_first:
                        pu = ro.by('06h:prep')[0]
                        assert pu.status == 'no-input' and 'newer night pass index' in pu.reason \
                            and pu.meta['hour_superseded'] and not ro.by('06h:place'), (case, pu.status, pu.reason)
                        assert '06h' not in placed(ro), case
                    else:
                        assert '06h' in placed(ro), (case, [(u.name, u.status, u.reason) for u in ro.units])
                    if old_it == A_ITEM or not newer_first:
                        assert '07h' in placed(runs[A_ITEM]), case
                    cv = w.served('06h')[1]
                    assert cv['index'] == os.path.join(w.night_dir(new_it), 'hour_views.json') and cv['root'] == \
                        (rD if newer == 'D' else rA) and cv['index_written'] == (tD if newer == 'D' else tA), (case, cv)
                    with open(cv['index'], 'rb') as f:
                        assert cv['index_sha1'] == hashlib.sha1(f.read()).hexdigest()
                    if newer == 'D' and newer_first:
                        # the SAME index (path and time: rewritten within its second) at another state of the hour
                        # is not newer than itself: placed over
                        w.index(D_ITEM, {'06h': ('view', rD, 'sD2', True)}, tD)
                        out, run, c = run_item(w, D_ITEM)
                        assert out == 'done' and placed(run) == ['06h'] and w.served('06h')[1]['state_digest'] == \
                            'sD2', (out, [(u.name, u.status, u.reason) for u in run.units])
            finally:
                w.close()


def test_a_newer_view_placed_during_the_seal_switches_nothing():
    """S2 at the pointer switch: A passes 06h's pre-check; while A seals 06h another item places 06h from a NEWER index
    (at the same grouping tables). Under the items' lock A's switch guard finds the served version newer: nothing
    switched (A's version discarded), the place unit no-input, and the step goes on: A's 07h is placed, the step done.
    An OLDER index's version placed during the seal is placed over."""
    w = World('newer')
    try:
        with w.ctx():
            hA = {'06h': ('view', w.view(A_ITEM, '06h'), 's6', True),
                  '07h': ('view', w.view(A_ITEM, '07h'), 's7', True)}
            w.index(A_ITEM, hA, '2026-12-18T02:00:00Z')
            rD = w.view(D_ITEM, '06h')
            with stages(seal_hooks={(A_ITEM, '06h'): lambda: place_other(w, '06h', D_ITEM, '2026-12-18T03:00:00Z',
                                                                         rD)}):
                out, run, c = run_item(w, A_ITEM)
            pu = run.by('06h:place')[0]
            assert out == 'done' and placed(run) == ['07h'], (out, [(u.name, u.status, u.reason) for u in run.units])
            assert pu.status == 'no-input' and 'newer night pass index' in pu.reason and 'not switched' in pu.reason, \
                pu.reason
            sg = pu.meta['switch_guard']
            assert sg['superseded'] is None and sg['hour_superseded'] and sg['held_s'] < 5, sg
            assert w.served('06h')[1]['root'] == rD and c.superseded is None
            with stages(seal_hooks={(A_ITEM, '06h'): lambda: place_other(w, '06h', D_ITEM, '2026-12-18T01:00:00Z',
                                                                         rD)}):
                w.index(A_ITEM, dict(hA, **{'06h': ('view', w.view(A_ITEM, '06h'), 's6b', True)}),
                        '2026-12-18T04:00:00Z')
                out, run, c = run_item(w, A_ITEM)
            assert out == 'done' and placed(run) == ['06h'] and w.served('06h')[1]['root'] == w.view(A_ITEM, '06h')
    finally:
        w.close()


def served_base(w, L, files, mode):
    """A sealed served version of Run_SLST<L>B holding ``files`` {rel: text} of ``mode`` (the mode placement gives a
    new file in the page run, so a hard link can be made). Returns (U, its Version)."""
    P0 = os.path.join(w.W, 'base', f'Run_SLST{L[:2]}B')
    for rel, text in files.items():
        put(os.path.join(P0, rel), text)
        os.chmod(os.path.join(P0, rel), mode)
    NV.write_record(P0, dict(version=NV.VERSION, complete=True, lst=L))
    U = os.path.join(w.TR, f'Run_SLST{L[:2]}B')
    with patched((TS, 'page_run_check', lambda r, cat: (True, 'stand-in'))):
        TS.place_version(_U(), P0, U, 'the earlier page run', '/nonexistent')
    return U, versions.served(U)


def test_carried_files_against_the_sealed_manifest():
    """S3: a carried file is a hard link of the served version's file, so the inode test (night.carried_test) passes a
    write in place; carried_manifest_test compares every carried file (c.carried, from the version it was carried
    from: carry_source) with the size and modification time (ns) that version's sealed MANIFEST.tsv records: an append
    in place, a size changed with its time kept, a time changed with its size kept, a path not in the manifest, a carry
    from a run that is no sealed version and an hour whose carried files this invocation does not know all fail; the
    gate (carried.manifest) REFUSES in a night and checks nothing outside one."""
    w = World('manifest')
    try:
        with w.ctx(), keyed(None, (), ()):
            w.index(A_ITEM, {'06h': ('view', w.view(A_ITEM, '06h'), 's6', True)}, '2026-12-18T01:00:00Z')
            c = TS.context(w.args(A_ITEM), _Run(w.OUT))
            P = TS.P_of(c, '06h')
            placement.make_dirs(P)
            rm, rb = 'loo_masters/07h_2026-12-10/18MHz/I/loo_master_w0.fits', 'candidates/V/A/rank00001.png'
            mode = placement.target_attrs(os.path.join(P, 'x'))['mode']
            U, v = served_base(w, '06h', {rm: 'master', rb: 'png'}, mode)
            bv, brun = TS.carry_source(U)
            assert bv.vid == v.vid and brun == v.run and TS.carry_source(P) == (None, P)
            c.carried['06h'] = []
            pairs = []
            for rel in (rm, rb):
                placement.make_dirs(os.path.dirname(os.path.join(P, rel)))
                assert NV._link(os.path.join(brun, rel), os.path.join(P, rel), 'link') == 'linked'
                pairs.append((os.path.join(brun, rel), os.path.join(P, rel)))
            TS.record_carried(c, '06h', bv, brun, pairs)
            ok, detail, n = TS.carried_manifest_test(c, '06h')
            assert ok and n == 2 and detail.startswith('2 of 2 carried file(s) have the size and modification'), detail
            b = os.path.join(P, rm)
            st0 = os.stat(b)
            with open(b, 'ab') as f:                                  # a write in place after the link
                f.write(b'+')
            assert NV.carried_test(pairs, 'link')[0]                  # the inode test cannot see it
            ok, detail, n = TS.carried_manifest_test(c, '06h')
            assert not ok and 'written in place since its seal' in detail and rm in detail, detail
            u = _U()
            try:
                TS.gate_carried_manifest(c, u, '06h', 'build')
                raise AssertionError('an append in place passed')
            except Refusal as e:
                assert str(e).startswith('P18 carried files of 06h (build): 1 of 2') and 'nothing placed' in str(e), e
            assert ('carried.manifest', False) in [(x, ok_) for x, ok_, _k in u.checks]
            os.utime(b, ns=(st0.st_atime_ns, st0.st_mtime_ns))       # the size changed, the time kept
            assert not TS.carried_manifest_test(c, '06h')[0]
            os.truncate(b, st0.st_size)
            os.utime(b, ns=(st0.st_atime_ns, st0.st_mtime_ns))
            assert TS.carried_manifest_test(c, '06h')[0]
            os.utime(b, ns=(st0.st_atime_ns, st0.st_mtime_ns + 1000))  # the time changed, the size kept
            assert not TS.carried_manifest_test(c, '06h')[0]
            os.utime(b, ns=(st0.st_atime_ns, st0.st_mtime_ns))
            saved = list(c.carried['06h'])
            c.carried['06h'].append((bv, brun, 'candidates/V/A/rank99999.png', os.path.join(P, rb)))
            ok, detail, _n = TS.carried_manifest_test(c, '06h')
            assert not ok and 'is not in the manifest of version' in detail, detail
            c.carried['06h'] = saved + [(None, w.W, rb, os.path.join(P, rb))]
            ok, detail, _n = TS.carried_manifest_test(c, '06h')
            assert not ok and 'is not a sealed version' in detail, detail
            c.carried['06h'] = saved
            del c.carried['06h']
            ok, detail, _n = TS.carried_manifest_test(c, '06h')
            assert not ok and 'not known to this invocation' in detail, detail
            c.night_dir = None
            u = _U()
            TS.gate_carried_manifest(c, u, '06h', 'place')
            assert not u.checks
    finally:
        w.close()


def test_a_carried_file_written_in_place_refuses_the_build_and_the_place():
    """S3 on the real stages: the build carries a block from the served version (carry_source, a hard link) and
    records it; an append in place to it before the build ends REFUSES the build (carried.manifest at its end); a page
    run whose carried Master was appended in place after its build REFUSES the place before any version is begun,
    the served version unchanged."""
    w = World('s3stages')
    try:
        with w.ctx():
            w.index(A_ITEM, {'06h': ('view', w.view(A_ITEM, '06h'), 's6', True)}, '2026-12-18T01:00:00Z')
            K = 'V_sb'
            with keyed(None, (), ()):
                c = TS.context(w.args(A_ITEM), _Run(w.OUT))
            P = TS.P_of(c, '06h')
            placement.make_dirs(P)
            rb = 'candidates/V/A/rank00001.png'
            U, v = served_base(w, '06h', {rb: 'png'}, placement.target_attrs(os.path.join(P, 'x'))['mode'])
            pl = dict(link=[(0, rb)], render=[], blocks=[(1, 0, 'candidates/V/A/rank00002.png')], whole='', why={},
                      selection='sel', rows=[])
            appended = []

            def test_and_append(P_, sets, frames, dropped=()):
                if appended:
                    with open(os.path.join(P_, 'candidates/V/A/rank00002.png'), 'ab') as f:
                        f.write(b'+')
                return True, 'ok', {k: dict(images=1, without_image=0, same_frame_duplicates_dropped=0) for k in sets}
            with patched((TS, 'gate_code', lambda c_, u: None), (TS.mirror, 'gate', lambda *a: []),
                         (TS, 'has_sel', lambda P_, K_: K_ == K), (common, 'legacy_script', lambda *a: 'script'),
                         (TS, 'code_env', lambda c_: {}), (NV, 'run_frames', lambda *a: {}),
                         (NV, 'plan', lambda *a: pl), (NV, 'reduced', lambda *a: (None, [])),
                         (NV, 'rename', lambda *a: (0, [])), (NV, 'test', test_and_append),
                         (common, 'server_png_re', lambda roots: re.compile('x^')),
                         (TS, 'ident', lambda c_: dict(code='c', samples={}, search_root='s'))), keyed(None, (), ()):
                c.carried['06h'] = []
                run = _Run(w.OUT)
                TS.stage_build(c, run, {'06h:input': 'done'}, '06h')
                u = run.units[-1]
                assert u.status == 'done' and ('carried.manifest', True) in [(x, ok) for x, ok, _k in u.checks], \
                    (u.status, u.reason)
                assert [r[2:] for r in c.carried['06h']] == [(rb, os.path.join(P, 'candidates/V/A/rank00002.png'))]
                assert c.carried['06h'][0][0].vid == v.vid and c.carried['06h'][0][1] == v.run   # its own directory
                shutil.rmtree(P)
                placement.make_dirs(P)
                c.carried['06h'] = []
                appended.append(1)
                run = _Run(w.OUT)
                TS.stage_build(c, run, {'06h:input': 'done'}, '06h')
                u = run.units[-1]
                assert u.status == 'refused' and u.reason.startswith('P18 carried files of 06h (build)') \
                    and 'written in place since its seal' in u.reason, (u.status, u.reason)
            # the place: the hour's page run carries a Master appended in place after its build
            shutil.rmtree(P)
            placement.make_dirs(P)
            rm = 'loo_masters/07h_2026-12-10/18MHz/I/loo_master_w0.fits'
            U, v = served_base(w, '06h', {rm: 'master'}, placement.target_attrs(os.path.join(P, 'x'))['mode'])
            bv, brun = TS.carry_source(U)
            placement.make_dirs(os.path.dirname(os.path.join(P, rm)))
            NV._link(os.path.join(brun, rm), os.path.join(P, rm), 'link')
            NV.write_record(P, dict(version=NV.VERSION, complete=True, lst='06h',
                                    catalog_view=TS.catalog_view_record(c, '06h')))
            c.carried['06h'] = []
            TS.record_carried(c, '06h', bv, brun, [(os.path.join(brun, rm), os.path.join(P, rm))])
            with open(os.path.join(P, rm), 'ab') as f:
                f.write(b'+')
            run = _Run(w.OUT)
            with stages(), keyed(None, (), ()):
                TS.stage_place(c, run, {}, '06h')
            u = run.units[-1]
            assert u.status == 'refused' and u.reason.startswith('P18 carried files of 06h (place)'), u.reason
            assert w.served('06h')[0] == v.vid
            vs = U + '.versions'
            assert sorted(d for d in os.listdir(vs) if not d.startswith('.') and os.path.isdir(os.path.join(vs, d))) \
                == sorted(x.vid for x in versions.all_versions(U))
            assert not [x for x in versions.all_versions(U) if (x.record() or {}).get('state') != 'sealed']
    finally:
        w.close()


def test_a_dry_run_probes_no_link():
    """A dry run writes nothing: the hard link from the earlier page run into the page run is not probed (night.
    link_probe not called, the page run's directory unchanged); the dry run says it is untested (prep probes it)."""
    import io
    w = World('dry')
    try:
        with w.ctx(), keyed(None, (), ()):
            w.index(A_ITEM, {'06h': ('view', w.view(A_ITEM, '06h'), 's6', True)}, '2026-12-18T01:00:00Z')
            c = TS.context(w.args(A_ITEM), _Run(w.OUT))
            P = TS.P_of(c, '06h')
            placement.make_dirs(P)
            served_base(w, '06h', {'x.txt': 'x'}, 0o644)
            calls = []
            buf = io.StringIO()
            with patched((NV, 'run_vouches', lambda b, i: ''), (NV, 'link_probe', lambda *a: calls.append(a) or ''),
                         (TS, 'ident', lambda c_: dict(code='c', samples={}, search_root='s'))), \
                    contextlib.redirect_stdout(buf):
                TS.dry_run(c, _Run(w.OUT))
            assert not calls and os.listdir(P) == [], (calls, os.listdir(P))
            assert f'hard links from it into {P}: untested in a dry run' in buf.getvalue(), buf.getvalue()[-2000:]
    finally:
        w.close()


def test_a_nights_dry_run_counts_masters_from_its_view():
    """The review of #286: in the pages of a night the dry run's staging space counts the window Masters prep makes
    (masters_prep_makes) from the hour's catalog view root - the catalog prep stages - not from the index's all-nights
    catalog directory nor the hour's catalog under paths.SUBLST_ROOT (each holding other members here)."""
    import io
    w = World('drym')
    try:
        L, night = '06h', '2026-12-01'
        V, A = w.view(A_ITEM, L), w.allnights(L)
        R = os.path.join(w.W, 'sublst')

        def members(cat, keys):                                   # a surviving source's members of the hour
            d = os.path.join(cat, 'source_catalogs_noveto_V_sb')
            put(os.path.join(d, 'a_source_members.csv'), 'source_id,cand_id,det_date,band\n' + ''.join(
                f's1,c_{L}_{i},{night}T{k},{b}\n' for i, (k, b) in enumerate(keys)))
            put(os.path.join(d, 'a_sources_survivors.csv'), 'source_id,n\ns1,1\n')
        with w.ctx(), patched((CFG.paths, 'SUBLST_ROOT', R)):
            w.index(A_ITEM, {L: ('view', V, 's6', True)}, '2026-12-18T01:00:00Z')
            members(V, [(1, '41MHz')])
            members(A, [(1, '41MHz'), (2, '41MHz'), (3, '41MHz')])
            members(CFG.pages_sublst.CATALOG_DIR.format(root=R, lst=L, arm=CFG.pages_sublst.ARM),
                    [(4, '41MHz'), (5, '41MHz')])
            with keyed(None, (), ()):
                served_base(w, L, {'x.txt': 'x'}, 0o644)
            buf, real_sp, seen = io.StringIO(), TS.staging_space, []

            def spy_sp(c_, P_, cat=None, lst=None):
                seen.append((cat, lst))
                return real_sp(c_, P_, cat, lst)
            with keyed(None, (), (w.TR,)), patched(
                    (NV, 'run_vouches', lambda b, i: ''), (TS, 'staging_space', spy_sp),
                    (TS, 'ident', lambda c_: dict(code='c', samples={}, search_root='s'))), \
                    contextlib.redirect_stdout(buf):
                TS.dry_run(TS.context(w.args(A_ITEM), _Run(w.OUT)), _Run(w.OUT))
            txt = buf.getvalue()
            assert seen == [(V, L)], seen
            assert 'plus 2 window Masters written anew' in txt and f'(2 Masters of {V} (' in txt, txt[-3000:]
    finally:
        w.close()


# =====================================================================================================================
# DELTA REVIEW OF #284 (N1-N6)
# =====================================================================================================================
def test_prep_records_the_masters_it_carried():
    """N1: prep records the leave-one-out window Masters it carried (record_carried: the version the earlier run names,
    its directory, the path), so a Master written in place after prep's link reaches the S3 test and fails it."""
    from exopipe.phase3.lib.catalog import conform_inputs as CI
    w = World('prepcarried')
    try:
        with w.ctx():
            FL = w.allnights('08h')
            w.index(A_ITEM, {'08h': ('all-nights', FL, 's8', False)}, '2026-12-18T01:00:00Z')
            with patched((CI, 'check', lambda *a: (True, 'stub')), (TS.mirror, 'gate', lambda *a: []),
                         (common, 'lrun', lambda *a, **k: types.SimpleNamespace(ok=True, reason='stub'))), \
                    keyed(None, (), ()):
                c = TS.context(w.args(A_ITEM), _Run(w.OUT))
                TS.night_root_gate(c)
                P = TS.P_of(c, '08h')
                placement.make_dirs(P)
                rm = 'loo_masters/08h_2026-12-10/18MHz/I/loo_master_w0.fits'
                rb = 'candidates/V/A/rank00001.png'
                mode = placement.target_attrs(os.path.join(P, 'x'))['mode']
                U, v = served_base(w, '08h', {rm: 'master', rb: 'png1'}, mode)
                c.deferred['08h'] = 'a re-check left to the switch'        # NIT 1: recorded by the hour's prep unit

                def link_masters(base, run, ident, sub_root, carry, threads=1):
                    assert threads == CFG.pages_sublst.FRAME_STAT_THREADS == 8, threads   # frame_stat_gate's
                    a, b = os.path.join(base, rm), os.path.join(run, rm)
                    placement.make_dirs(os.path.dirname(b))
                    kind = NV._link(a, b, carry)
                    return dict(carried=1, linked=int(kind == 'linked'), copied=int(kind == 'copied'), not_carried=0,
                                why='', pairs=[(a, b)])
                run = _Run(w.OUT)
                with patched((NV, 'link_masters', link_masters)):
                    TS.stage_prep(c, run, {}, '08h')
                u = run.units[-1]
                assert u.status == 'done', (u.status, u.reason)
                assert u.meta['supersession_deferred'] == 'a re-check left to the switch', u.meta
                b = os.path.join(P, rm)
                assert [(r[0].vid, r[1], r[2], r[3]) for r in c.carried['08h']] == [(v.vid, v.run, rm, b)], c.carried
                assert TS.carried_manifest_test(c, '08h')[0]
                # NIT 5: prep resolved the hour's carry source; another version placed before the build, the build
                # plans and links from prep's version, and every carried row of the hour names it
                base = TS.base_run(c, '08h')
                assert c.carry_src['08h'][0] == base and c.carry_src['08h'][1].vid == v.vid, c.carry_src
                served_base(w, '08h', {rm: 'master2', rb: 'png2'}, mode)
                seen, run = {}, _Run(w.OUT)
                bu = build_with_stand_ins(c, run, '08h', seen)
                assert bu.status == 'done' and seen == dict(plan=v.run, link=v.run), (bu.status, bu.reason, seen)
                assert bu.meta['carry_source'] == dict(base=base, version=v.vid, run=v.run, resolved_by='prep'), \
                    bu.meta['carry_source']
                assert {r[0].vid for r in c.carried['08h']} == {v.vid} and len(c.carried['08h']) == 2, c.carried
                with open(os.path.join(P, 'candidates/V/A/rank00002.png')) as f:
                    assert f.read() == 'png1'
                with open(b, 'ab') as f:                                  # a write in place after prep's link
                    f.write(b'+')
                ok, detail, n = TS.carried_manifest_test(c, '08h')
                assert not ok and '1 do not' in detail and rm in detail \
                    and 'written in place since its seal' in detail, detail
    finally:
        w.close()


def test_a_carry_from_a_version_not_sealed_under_its_id_fails():
    """N1: the S3 test compares only with the manifest of a SEALED version under its own id: a version whose record
    is not sealed, or names another version id, fails it ('is not a sealed version') though its manifest matches."""
    w = World('notsealed')
    try:
        with w.ctx(), keyed(None, (), ()):
            w.index(A_ITEM, {'06h': ('view', w.view(A_ITEM, '06h'), 's6', True)}, '2026-12-18T01:00:00Z')
            c = TS.context(w.args(A_ITEM), _Run(w.OUT))
            P = TS.P_of(c, '06h')
            placement.make_dirs(P)
            rb = 'candidates/V/A/rank00001.png'
            U, v = served_base(w, '06h', {rb: 'png'}, placement.target_attrs(os.path.join(P, 'x'))['mode'])
            bv, brun = TS.carry_source(U)
            placement.make_dirs(os.path.dirname(os.path.join(P, rb)))
            NV._link(os.path.join(brun, rb), os.path.join(P, rb), 'link')
            c.carried['06h'] = []
            TS.record_carried(c, '06h', bv, brun, [(os.path.join(brun, rb), os.path.join(P, rb))])
            assert TS.carried_manifest_test(c, '06h')[0]
            vj = v.path('VERSION.json')
            rec = json.load(open(vj))
            for change in (dict(state='open'), dict(version=rec['version'] + 'x')):
                os.chmod(vj, 0o644)
                with open(vj, 'w') as f:
                    json.dump(dict(rec, **change), f)
                ok, detail, _n = TS.carried_manifest_test(c, '06h')
                assert not ok and 'is not a sealed version' in detail, (change, detail)
            with open(vj, 'w') as f:
                json.dump(rec, f)
            assert TS.carried_manifest_test(c, '06h')[0]
    finally:
        w.close()


def test_the_skip_is_decided_again_under_the_lease():
    """N2: a waiter passes the hour's pre-check while another writer holds its lease; the holder places the hour
    meanwhile - at the waiter's index entry's root and state (F1), or the view of a newer index (S2) - and lets go.
    Once the waiter holds the lease the same checks are made again: its prep unit ends no-input ('under the lease'),
    and no page run is made or placed. NIT 2 of the review of the follow-up: the holder's item grouped again meanwhile
    (the grouping readable) - under the lease the waiter's step ends no-input, superseded, with no unit."""
    for case in ('placed', 'newer', 'regroup'):
        w = World('n2')
        try:
            with w.ctx(), stages():
                rA = w.view(A_ITEM, '06h')
                w.index(A_ITEM, {'06h': ('view', rA, 'sX', True)}, '2026-12-18T01:00:00Z')
                with keyed(None, (), ()):
                    c = TS.context(w.args(A_ITEM), _Run(w.OUT))
                P = TS.P_of(c, '06h')
                with patched((CFG.pages_sublst, 'NIGHT_LEASE_WAIT_S', 20), (CFG.pages_sublst, 'NIGHT_HOUR_WORST_S', 0),
                             (CFG.catalog_sublst, 'NIGHT_LOCK_WAIT_S', 0)):
                    lease = common.Lease(TS.lease_root(c), P, 0).__enter__()

                    def holder_places_and_lets_go():
                        if case == 'placed':
                            place_other(w, '06h', A_ITEM, '2026-12-18T01:00:00Z', rA)
                        elif case == 'newer':
                            place_other(w, '06h', D_ITEM, '2026-12-18T02:00:00Z', w.view(D_ITEM, '06h'))
                        else:
                            w.regroup('gR')
                        lease.__exit__(None, None, None)
                    t = threading.Timer(1.0, holder_places_and_lets_go)
                    t.start()
                    out, run, _c = run_item(w, A_ITEM)
                    t.join(10)
                if case == 'regroup':
                    assert out.startswith('no-input: ') and 'superseded by grouping' in out and not run.units \
                        and not os.path.exists(P), (out, [(u.name, u.status, u.reason) for u in run.units])
                    continue
                pu = run.by('06h:prep')
                assert out == 'done' and len(pu) == 1 and pu[0].status == 'no-input' \
                    and pu[0].meta.get('skip_decided') == 'under the lease', \
                    (case, out, [(u.name, u.status, u.reason, u.meta.get('skip_decided')) for u in run.units])
                assert [u.name for u in run.units] == ['06h:prep'], (case, [u.name for u in run.units])
                want = 'already placed at the index entry' if case == 'placed' else 'skipped: superseded by newer index'
                assert want in pu[0].reason, (case, pu[0].reason)
                assert not os.path.exists(P), case
        finally:
            w.close()


def test_the_recheck_under_the_lease_does_not_wait_for_the_items_lock():
    """NIT 1 of the review of the follow-up of #284: a waiter passes the hour's pre-check; while it waits for the lease
    a grouping run starts replacing its tables (the items' lock held, the tables unreadable without it) and the holder
    lets go. The supersession check made again under the lease does NOT wait for the items' lock (the holder's worst
    case would otherwise exceed the next waiter's lease wait): it returns at once, the hour goes on with the reason kept
    (c.deferred, recorded by the hour's prep unit), and the check under the items' lock at its switch decides - the
    grouping run ends recorded while the hour builds, so the switch waits for the lock, finds the index superseded and
    switches nothing."""
    w = World('nit1')
    try:
        with w.ctx(), stages():
            w.index(A_ITEM, {'06h': ('view', w.view(A_ITEM, '06h'), 's6', True)}, '2026-12-18T01:00:00Z')
            with keyed(None, (), ()):
                c = TS.context(w.args(A_ITEM), _Run(w.OUT))
            P = TS.P_of(c, '06h')
            calls, real, th = [], TS.supersession, []

            def timed(c_, what, *a, **k):
                t0 = time.time()
                try:
                    return real(c_, what, *a, **k)
                finally:
                    calls.append((what, k.get('lock_wait', True), time.time() - t0))
            with patched((CFG.pages_sublst, 'NIGHT_LEASE_WAIT_S', 30), (CFG.pages_sublst, 'NIGHT_HOUR_WORST_S', 0),
                         (CFG.catalog_sublst, 'NIGHT_LOCK_WAIT_S', 20), (TS, 'supersession', timed)):
                lease = common.Lease(TS.lease_root(c), P, 0).__enter__()

                def holder_lets_go_while_a_grouping_runs():
                    t2 = w.regroup('gR', record=False)                       # its tables being replaced
                    th.append(hold_lock(w, 3.0, lambda: w.record('gR', t2)))  # it holds the items' lock meanwhile
                    lease.__exit__(None, None, None)
                t = threading.Timer(1.0, holder_lets_go_while_a_grouping_runs)
                t.start()
                out, run, c2 = run_item(w, A_ITEM)
                t.join(10)
                th[0][0].join(10)
            under = [x for x in calls if x[0].endswith('(under the lease)')]
            assert len(under) == 1 and under[0][1] is False and under[0][2] < 1.0, calls
            assert 'not waited for under the lease' in c2.deferred.get('06h', ''), c2.deferred
            assert [u.name for u in run.units][:1] == ['06h:prep'], [(u.name, u.status) for u in run.units]
            sg = run.by('06h:place')[0].meta['switch_guard']
            assert out.startswith('no-input: ') and sg['waited_s'] >= 1.0 and sg['superseded'], (out, sg)
            assert w.served('06h') is None
    finally:
        w.close()


def test_the_night_lease_wait_exceeds_the_lock_wait_and_an_hour():
    """N3: a holder may wait catalog_sublst.NIGHT_LOCK_WAIT_S for the items' lock at its switch after building its hour
    (at most pages_sublst.NIGHT_HOUR_WORST_S, above the 20 min measured): the night's lease wait is at least their sum
    in the configuration, and night_lease_gate REFUSES (P9) a configuration with less at the start of the run - before
    any unit and any write (the lease root's records), also when every hour would be skipped (NIT 3 of the review of
    the follow-up) - and the dry run names the refusal."""
    S, K = CFG.pages_sublst, CFG.catalog_sublst
    assert S.NIGHT_HOUR_WORST_S >= 20 * 60
    assert S.NIGHT_LEASE_WAIT_S >= K.NIGHT_LOCK_WAIT_S + S.NIGHT_HOUR_WORST_S, (S.NIGHT_LEASE_WAIT_S,
                                                                               K.NIGHT_LOCK_WAIT_S)
    import io
    w = World('n3')
    try:
        with w.ctx(), stages():
            rA = w.view(A_ITEM, '06h')
            w.index(A_ITEM, {'06h': ('view', rA, 'sX', True)}, '2026-12-18T01:00:00Z')
            with keyed(None, (), ()):
                c = TS.context(w.args(A_ITEM), _Run(w.OUT))
            assert TS.lease_wait(c) == S.NIGHT_LEASE_WAIT_S
            TS.night_lease_gate(c)
            recs = os.path.join(os.path.realpath(TS.stage_root(c)), '_records', 'pages')
            with patched((K, 'NIGHT_LOCK_WAIT_S', S.NIGHT_LEASE_WAIT_S - S.NIGHT_HOUR_WORST_S + 1)):
                try:
                    TS.night_lease_gate(c)
                    raise AssertionError('a lease wait below the lock wait plus an hour passed')
                except Refusal as e:
                    assert str(e).startswith('P9 pages of a night: pages_sublst.NIGHT_LEASE_WAIT_S'), e
                for skipped in (False, True):
                    if skipped:
                        place_other(w, '06h', A_ITEM, '2026-12-18T01:00:00Z', rA)     # every hour placed at its state
                    out, run, _c = run_item(w, A_ITEM)
                    assert out.startswith('refused: P9 pages of a night') and not run.units \
                        and not os.path.isdir(recs), (skipped, out, [(u.name, u.status) for u in run.units])
                    assert skipped or w.served('06h') is None
                buf = io.StringIO()
                with keyed(None, (), ()), contextlib.redirect_stdout(buf):
                    rc = TS.dry_run(TS.context(w.args(A_ITEM), _Run(w.OUT)), _Run(w.OUT))
                assert rc == 2 and '  P9 pages of a night: pages_sublst.NIGHT_LEASE_WAIT_S' in buf.getvalue(), \
                    (rc, buf.getvalue()[-1500:])
    finally:
        w.close()


def test_the_frame_stat_threads_are_bounded():
    """pages_sublst.FRAME_STAT_THREADS (the pool that stats the files of the frames, night.stat_all): 8 in the
    configuration; frame_stat_gate REFUSES anything but an integer from 1 to night.STAT_THREADS_MAX at the start of the
    run - before any unit and any write - and the dry run names the refusal."""
    import io
    S = CFG.pages_sublst
    assert S.FRAME_STAT_THREADS == 8 and NV.STAT_THREADS_MAX == 8
    w = World('fst')
    try:
        with w.ctx(), stages():
            rA = w.view(A_ITEM, '06h')
            w.index(A_ITEM, {'06h': ('view', rA, 'sX', True)}, '2026-12-18T01:00:00Z')
            with keyed(None, (), ()):
                c = TS.context(w.args(A_ITEM), _Run(w.OUT))
            assert TS.frame_stat_gate(c) == 8 and TS.frame_stat_gate(c, dry=True) is None
            with patched((S, 'FRAME_STAT_THREADS', 1)):
                assert TS.frame_stat_gate(c) == 1
            recs = os.path.join(os.path.realpath(TS.stage_root(c)), '_records', 'pages')
            for bad in (0, 9, True, 4.0, '8', None):
                with patched((S, 'FRAME_STAT_THREADS', bad)):
                    try:
                        TS.frame_stat_gate(c)
                        raise AssertionError(f'FRAME_STAT_THREADS = {bad!r} passed')
                    except Refusal as e:
                        assert str(e).startswith('pages --tier sublst: pages_sublst.FRAME_STAT_THREADS = '), e
                    assert TS.frame_stat_gate(c, dry=True).startswith('pages --tier sublst: pages_sublst.FRAME_STAT')
            with patched((S, 'FRAME_STAT_THREADS', 9)):
                out, run, _c = run_item(w, A_ITEM)
                assert out.startswith('refused: pages --tier sublst: pages_sublst.FRAME_STAT_THREADS = 9') \
                    and not run.units and not os.path.isdir(recs) and w.served('06h') is None, \
                    (out, [(u.name, u.status) for u in run.units])
                buf = io.StringIO()
                with keyed(None, (), ()), contextlib.redirect_stdout(buf):
                    rc = TS.dry_run(TS.context(w.args(A_ITEM), _Run(w.OUT)), _Run(w.OUT))
                assert rc == 2 and '  pages --tier sublst: pages_sublst.FRAME_STAT_THREADS = 9' in buf.getvalue() \
                    and 'WOULD REFUSE' in buf.getvalue(), (rc, buf.getvalue()[-1500:])
    finally:
        w.close()


def test_the_render_space_gate_refuses_before_the_shards():
    """The follow-up of #284: the build counts the blocks every set renders (night.plan's render) and, under a
    production root, REFUSES (P17 render space) before any shard starts when the stage root's file system has less
    free than those blocks times a block's mean size (no earlier run carried from: pages_sublst.STAGING_BLOCK_EST_BYTES)
    plus the margin (tier_sublst.gate_render_space); exactly enough starts the shards; the figures go into the build
    unit's meta. With no block to render (the review of #286) nothing is written: the gate checks nothing and the
    build goes on with no free byte."""
    S = CFG.pages_sublst
    w = World('rsp')
    try:
        with w.ctx():
            w.index(A_ITEM, {'06h': ('view', w.view(A_ITEM, '06h'), 's6', True)}, '2026-12-18T01:00:00Z')
            K = 'V_sb'
            pl = dict(link=[], render=[0, 2], blocks=[(1, 0, 'a'), (2, 1, 'b'), (3, 2, 'c')], whole='', why={},
                      selection='sel', rows=[])
            shards, free, threads = [], {'n': 0}, []

            def lrun(u, script, a, *r, **k):
                shards.append(list(a))
                return types.SimpleNamespace(ok=True, reason='')

            def run_frames(P_, sets, search_root, sub_root, n):
                threads.append(n)                                   # the build's pool: frame_stat_gate's
                return {}
            with patched((TS, 'gate_code', lambda c, u: None), (TS.mirror, 'gate', lambda *a: []),
                         (TS, 'has_sel', lambda P, K_: K_ == K), (common, 'legacy_script', lambda *a: 'script'),
                         (TS, 'code_env', lambda c: {}), (NV, 'run_frames', run_frames),
                         (NV, 'plan', lambda *a: pl), (NV, 'reduced', lambda *a: ('sel', [])),
                         (NV, 'rename', lambda *a: (0, [])), (common, 'lrun', lrun),
                         (TS, 'free_bytes', lambda p: (free['n'], p)),
                         (NV, 'test', lambda P, sets, frames, dropped=(): (True, 'ok', {
                             k: dict(images=0, without_image=0, same_frame_duplicates_dropped=0) for k in sets})),
                         (common, 'server_png_re', lambda roots: re.compile('x^')),
                         (TS, 'ident', lambda c: dict(code='c', samples={}, search_root='s'))), \
                    keyed(None, (), (w.TR,)):
                c = TS.context(w.args(A_ITEM), _Run(w.OUT))
                P = TS.P_of(c, '06h')
                assert CFG.production_root_of(TS.stage_root(c)), TS.stage_root(c)
                need = 2 * S.STAGING_BLOCK_EST_BYTES + S.STAGING_MIN_FREE_BYTES
                for room in (need - 1, need):
                    os.makedirs(P, exist_ok=True)
                    c.carried['06h'] = []                           # as prep leaves it
                    free['n'], shards[:] = room, []
                    run = _Run(w.OUT)
                    TS.stage_build(c, run, {'06h:input': 'done'}, '06h')
                    u = run.units[-1]
                    assert u.meta['render_space'] == dict(
                        path=TS.stage_root(c), free_bytes=room, need_bytes=need, blocks=2,
                        block_bytes=S.STAGING_BLOCK_EST_BYTES, block='pages_sublst.STAGING_BLOCK_EST_BYTES',
                        margin_bytes=S.STAGING_MIN_FREE_BYTES), u.meta
                    if room < need:
                        assert u.status == 'refused' \
                            and u.reason.startswith(f'P17 render space, 06h: {need - 1} bytes') \
                            and u.reason.endswith('- no block rendered') and not shards, (u.status, u.reason, shards)
                    else:
                        assert u.status == 'done' and shards and all(a[0] == 'sel' for a in shards), (u.reason, shards)
                pl['render'] = []
                c.carried['06h'], free['n'], shards[:] = [], 0, []
                run = _Run(w.OUT)
                TS.stage_build(c, run, {'06h:input': 'done'}, '06h')
                u = run.units[-1]
                assert u.status == 'done' and u.meta['render_space'] == dict(
                    checked=False, why='no block to render: nothing is written'), (u.status, u.reason, u.meta)
                assert threads == [S.FRAME_STAT_THREADS] * 3 == [8, 8, 8], threads
    finally:
        w.close()


def build_with_stand_ins(c, run, lst, seen, during_plan=None):
    """The real stage_build of hour ``lst`` (set V_sb only) with stand-ins for everything but the carry source, the
    plan's base and the links: the plan carries block 0 (candidates/V/A/rank00001.png of the earlier run) as rank00002;
    ``seen`` gets the run directory the plan and the links were given; ``during_plan`` runs while the build plans.
    Returns the build unit."""
    pl = dict(link=[(0, 'candidates/V/A/rank00001.png')], render=[], blocks=[(1, 0, 'candidates/V/A/rank00002.png')],
              whole='', why={}, selection='sel', rows=[])

    def plan(K_, P_, base, idn, frames):
        seen['plan'] = base
        if during_plan:
            during_plan()
        return pl
    real_link_blocks = NV.link_blocks

    def link_blocks(brun, P_, pl_, carry):
        seen['link'] = brun
        return real_link_blocks(brun, P_, pl_, carry)
    with patched((TS, 'gate_code', lambda c_, u: None), (TS.mirror, 'gate', lambda *a: []),
                 (TS, 'has_sel', lambda P_, K_: K_ == 'V_sb'), (common, 'legacy_script', lambda *a: 'script'),
                 (TS, 'code_env', lambda c_: {}), (NV, 'run_frames', lambda *a: {}), (NV, 'plan', plan),
                 (NV, 'reduced', lambda *a: (None, [])), (NV, 'rename', lambda *a: (0, [])),
                 (NV, 'link_blocks', link_blocks),
                 (NV, 'test', lambda P_, sets, frames, dropped=(): (True, 'ok', {
                     k: dict(images=1, without_image=0, same_frame_duplicates_dropped=0) for k in sets})),
                 (common, 'server_png_re', lambda roots: re.compile('x^')),
                 (TS, 'ident', lambda c_: dict(code='c', samples={}, search_root='s'))), keyed(None, (), ()):
        TS.stage_build(c, run, {f'{lst}:input': 'done'}, lst)
    return run.units[-1]


def test_the_build_plans_and_links_from_one_version():
    """N4: the build resolves the version the earlier run names ONCE, before its plan: the pointer switched to another
    version while the build plans, the plan reads the first version's directory, the blocks are linked from it, and
    the carried rows (S3) name it."""
    w = World('n4')
    try:
        with w.ctx():
            w.index(A_ITEM, {'06h': ('view', w.view(A_ITEM, '06h'), 's6', True)}, '2026-12-18T01:00:00Z')
            with keyed(None, (), ()):
                c = TS.context(w.args(A_ITEM), _Run(w.OUT))
            P = TS.P_of(c, '06h')
            placement.make_dirs(P)
            rb = 'candidates/V/A/rank00001.png'
            mode = placement.target_attrs(os.path.join(P, 'x'))['mode']
            U, v1 = served_base(w, '06h', {rb: 'png1'}, mode)
            seen = {}
            c.carried['06h'] = []
            run = _Run(w.OUT)
            u = build_with_stand_ins(c, run, '06h', seen,
                                     lambda: served_base(w, '06h', {rb: 'png2'}, mode))  # another version meanwhile
            assert u.meta['carry_source']['resolved_by'] == 'build', u.meta['carry_source']
            v2 = versions.served(U)
            assert v2.vid != v1.vid
            assert u.status == 'done' and seen == dict(plan=v1.run, link=v1.run), (u.status, u.reason, seen, v1.run)
            assert [(r[0].vid, r[1]) for r in c.carried['06h']] == [(v1.vid, v1.run)], c.carried['06h']
            assert u.meta['page_blocks']['base_version'] == v1.vid
            with open(os.path.join(P, 'candidates/V/A/rank00002.png')) as f:
                assert f.read() == 'png1'
    finally:
        w.close()


HOLDER = r"""
import os, sys, types
sys.path.insert(0, sys.argv[1])
from exopipe.phase3.config import CFG
CFG.site.PYTHON = dict(CFG.site.PYTHON, default=sys.executable)
from exopipe.phase3.lib.pages import common
root, P, child, flag, children = sys.argv[2:7]
with common.Lease(root, P, 0, children=children != '0'):
    try:
        common.lrun(types.SimpleNamespace(meta={}), child, [flag, children], cwd=os.path.dirname(child),
                    log=os.path.join(os.path.dirname(child), 'child.log'))
    except Exception as e:                                     # the lease's exit is what is tested
        print(repr(e), file=sys.stderr)
"""
CHILD = r"""
import os, sys, time
flag = sys.argv[1]
if sys.argv[2] == 'fork' and os.fork():                    # the child exits at once; its own child (a worker) goes on
    os._exit(0)
with open(flag + '.started', 'w') as f:
    f.write(str(os.getpid()))
t0 = time.time()
while not os.path.exists(flag + '.go') and time.time() - t0 < 120:
    time.sleep(0.05)
"""


def test_the_lease_outlives_the_holders_children():
    """N5: a night's lease (children=True) outlives every child the holder starts through lrun: the holder killed
    alone (SIGKILL to its pid), its child still running keeps the lease - the next holder cannot take it - until the
    child exits; so does a worker the child forked and left running, after the holder's normal exit (the holder does
    not unlock). A lease without children=True (the other tiers' leases) is free once its holder is gone."""
    import signal
    import subprocess
    W = tempfile.mkdtemp(prefix='exopipe3_n5_')
    try:
        holder, child = os.path.join(W, 'holder.py'), os.path.join(W, 'child.py')
        put(holder, HOLDER)
        put(child, CHILD)
        repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        root, P = os.path.join(W, 'root'), os.path.join(W, 'Run_SLST06B')
        for children in ('1', '0', 'fork'):
            flag = os.path.join(W, f'flag{children}')
            h = subprocess.Popen([sys.executable, holder, repo, root, P, child, flag, children],
                                 stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
            t0 = time.time()
            while not os.path.exists(flag + '.started'):
                assert h.poll() is None, h.stderr.read().decode()[-2000:]
                assert time.time() - t0 < 60, 'the child did not start'
                time.sleep(0.05)
            time.sleep(0.2)
            if children != 'fork':
                os.kill(h.pid, signal.SIGKILL)                     # the holder alone
            h.wait(60)
            h.stderr.close()
            free = True
            try:
                with common.Lease(root, P, 0):
                    pass
            except Refusal as e:
                free = False
                assert str(e).startswith('P9: another exopipe3 pages job, or a child it started (fuser '), e
            assert free == (children == '0'), (children, free, h.returncode)
            put(flag + '.go', '')
            t0 = time.time()
            while True:                                            # the child exits: the lease is free
                try:
                    with common.Lease(root, P, 0):
                        break
                except Refusal:
                    assert time.time() - t0 < 30, 'the lease stayed taken after the child exited'
                    time.sleep(0.1)
    finally:
        shutil.rmtree(W, ignore_errors=True)


def test_a_nights_hour_holds_its_lease_for_its_children():
    """N5: the pages of a night take each hour's lease with children=True: while the hour's stages run, its
    descriptor is among those every lrun child inherits (common.LEASE_FDS), and none is left after the step."""
    w = World('n5run')
    try:
        with w.ctx(), stages():
            w.index(A_ITEM, {'06h': ('view', w.view(A_ITEM, '06h'), 's6', True)}, '2026-12-18T01:00:00Z')
            seen = []

            def stage_input(c, run, done, lst):
                seen.append([os.readlink(f'/proc/self/fd/{fd}') for fd in common.LEASE_FDS])
                done[f'{lst}:input'] = 'done'
            with patched((TS, 'stage_input', stage_input)):
                out, run, c = run_item(w, A_ITEM)
            assert out == 'done' and placed(run) == ['06h'], out
            assert seen == [[os.path.join(os.path.realpath(TS.lease_root(c)), '_records', 'pages',
                                          'Run_SLST06B.lease')]], seen
            assert common.LEASE_FDS == []
    finally:
        w.close()


def test_a_dry_run_reports_an_hour_skipped_for_a_newer_index():
    """N6: the dry run decides the hour as the real run does (hour_skip): an hour whose served version records a newer
    index's view is reported skipped (NO-INPUT) with the reason the real run's prep unit then ends with."""
    import io
    w = World('n6')
    try:
        with w.ctx(), stages():
            w.index(A_ITEM, {'06h': ('view', w.view(A_ITEM, '06h'), 's6', True)}, '2026-12-18T01:00:00Z')
            place_other(w, '06h', D_ITEM, '2026-12-18T02:00:00Z', w.view(D_ITEM, '06h'))
            buf = io.StringIO()
            with keyed(None, (), ()), contextlib.redirect_stdout(buf):
                c = TS.context(w.args(A_ITEM), _Run(w.OUT))
                TS.dry_run(c, _Run(w.OUT))
            out, run, _c = run_item(w, A_ITEM)
            pu = run.by('06h:prep')[0]
            assert pu.status == 'no-input' and pu.reason.startswith('skipped: superseded by newer index'), pu.reason
            assert f'  06h: SKIPPED (NO-INPUT, as its prep unit would end): {pu.reason}' in buf.getvalue(), \
                buf.getvalue()[-2000:]
    finally:
        w.close()


def test_the_placed_run_carries_its_floor_record():
    """Option (a) of FINDING-20261222-TENMIN-CHAIN-DOES-NOT-RECORD-FLOOR-ELEVATION-FUNCTION (lib/catalog/floor_record.py):
    the place stage writes <P>/_records/floor.json before the placement, so the placed version carries it (the seal's
    equals_page_run holds it): 06h, a view of the night pass - derived from the view root's record and the chain records
    of its all-nights directory and its night; 07h, a view whose night's records (formula) disagree with the all-nights
    directory's - 'unrecorded' with the reason, the hour still placed; 08h, an hour the index views as its all-nights
    directory - derived from that directory's chain records. The served version's record is the one the reader reads."""
    from exopipe.phase3.lib.catalog import delta_build as DB
    from exopipe.phase3.lib.catalog import floor_record as FR
    from exopipe.phase3.lib.catalog import tier_sublst as TSL
    head = 'cand_id,lst,band,stokes,snr\n'

    def chain(d, L, rows, fn=None):           # the 10-minute chain's own floor stage writer over the directory d
        put(os.path.join(d, 'master_catalog.csv'), head + ''.join(rows))
        ctx = types.SimpleNamespace(U=d, unit=f'{L}_B', recdir=os.path.join(d, '_records', 'catalog', f'{L}_B'), run=None)
        for s in TSL.FLOOR_STAGES:
            TSL.Stage(ctx, s, TSL.DryUnit()).keep_stage_copy()
            if fn:
                sj = os.path.join(ctx.recdir, f'stage_{s}', 'stage.json')
                json.dump(dict(json.load(open(sj)), elev_function=fn), open(sj, 'w'))
        return d
    w = World('floor')
    try:
        with w.ctx(), stages():
            FL = w.allnights('08h')
            hours = {'06h': ('view', w.view(A_ITEM, '06h'), 's6', True), '07h': ('view', w.view(A_ITEM, '07h'), 's7', True),
                     '08h': ('all-nights', FL, 's8', False)}
            w.index(A_ITEM, hours, '2026-12-18T01:00:00Z')
            chain(FL, '08h', ['c001,08h,Red,V,7.5\n'])
            src = {}
            for L in ('06h', '07h'):
                A, N, V = w.allnights(L), os.path.join(w.W, 'nights', L), hours[L][1]
                chain(A, L, [f'c001,{L},Red,V,7.5\n'])
                chain(N, L, [f'c101,{L},Red,V,6.6\n', f'c100,{L},Blue,I,7.7\n'], fn='formula' if L == '07h' else None)
                DB.merge(os.path.join(A, 'master_catalog.csv'), [os.path.join(N, 'master_catalog.csv')],
                         os.path.join(V, 'master_catalog.csv'), 'detection table')
                put(os.path.join(V, DB.ROOT_RECORD), json.dumps(dict(version=1, complete=True, lst=L, all_nights=A,
                                                                     nights=[N])))
                src[L] = (A, N)
            stand_in = TS.stage_prep

            def prep(c, run, done, lst):          # the stand-in prep, and the catalog prep reads copied into the run
                stand_in(c, run, done, lst)
                v = TS.night_view(c, lst)
                shutil.copy2(os.path.join(v['root'] if v else TS.catalog_read(c, lst), 'master_catalog.csv'),
                             os.path.join(TS.P_of(c, lst), 'master_catalog.csv'))
            with patched((TS, 'stage_prep', prep)):
                out, run, c = run_item(w, A_ITEM)
            assert out == 'done' and placed(run) == ['06h', '07h', '08h'], (out, [(u.name, u.status, u.reason)
                                                                                  for u in run.units])
            recs = {}
            for L in hours:
                v = versions.served(os.path.join(w.TR, f'Run_SLST{L[:2]}B'))
                fj = os.path.join(v.run, FR.FLOOR_JSON)
                r = recs[L] = json.load(open(fj))
                assert (r['kind'], r['lst'], r['master_catalog_sha256']) == \
                    ('per-lst', L, FR.sha256_file(os.path.join(v.run, 'master_catalog.csv'))), r
                mu = run.by(f'{L}:place')[0].meta['floor_record']
                assert (mu['elev_function'], mu['source']) == (r['elev_function'], r['source']), (mu, r)
                assert FR.read_served(v.run, L)[:2] == ((r['elev_epoch'], r['elev_function']) if r['reason'] is None
                                                        else (None, None)), (L, FR.read_served(v.run, L))
            r6, r7, r8 = (recs[L] for L in ('06h', '07h', '08h'))
            assert (r6['elev_epoch'], r6['elev_function'], r6['reason'], r6['source'], r6['source_kind']) == \
                ('frame-mid', 'exact-altaz', None, hours['06h'][1], 'night-view'), r6
            A6, N6 = src['06h']
            assert [e['path'] for e in r6['derived_from']] == [os.path.join(hours['06h'][1], DB.ROOT_RECORD)] + [
                os.path.join(x, '_records', 'catalog', '06h_B', s, f) for x in (A6, N6)
                for s in ('stage_tier-rules', 'stage_fitpos') for f in ('master_catalog.csv', 'stage.json')], \
                r6['derived_from']
            assert (r7['elev_epoch'], r7['elev_function'], r7['source_kind']) == ('unrecorded', 'unrecorded', 'night-view') \
                and r7['reason'] == ("the floor records of the view's inputs disagree: " + src['07h'][0]
                                     + " records 'frame-mid', 'exact-altaz'; " + src['07h'][1]
                                     + " records 'frame-mid', 'formula'"), r7
            assert (r8['elev_epoch'], r8['elev_function'], r8['reason'], r8['source'], r8['source_kind']) == \
                ('frame-mid', 'exact-altaz', None, FL, 'catalog-directory'), r8
    finally:
        w.close()


def main():
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith('test_') and callable(f)]
    bad = []
    for n, f in tests:
        try:
            f()
            print(f'PASS  {n}')
        except Exception as e:                                     # noqa: BLE001 - reported
            import traceback
            traceback.print_exc()
            bad.append(n)
            print(f'FAIL  {n}: {type(e).__name__}: {str(e)[:300]}')
    print(f'{len(tests) - len(bad)} of {len(tests)} tests passed')
    return 1 if bad else 0


if __name__ == '__main__':
    sys.exit(main())
