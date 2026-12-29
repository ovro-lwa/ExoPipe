#!/usr/bin/env python3
"""The 10-minute switch's promotion (lib/search/sublst_switch.py; docs/specs/tenmin_switch.md step P) in a sandbox: every
production, research and quarantine root is a scratch directory (the configuration patched), two LSTs (19h, whose
catalogue directories carry no LST suffix, and 23h, with the self-contained and set-aside nights) and one band.

  end to end      promote-plan, promote and promote-audit: the cells quarantined and promoted, the served run's link, the
                  catalogue directories' links and the night links re-pointed or replaced by verified copies (one copy,
                  hard links for the next nights), 12-09 set aside, the per-hour records moved and the research records
                  copied with their times, the census after the moves clean, every content test passed
  the audit       a changed byte, an entry more or less, a re-pointed link of a promoted cell; an audit of another promotion.json
  between         a change in a tree between the full check and its move: not moved
  after the plan  a changed file of a production cell refuses before the first change; new times alone are read again
  listings        one listing with the stat per tree and run, one fingerprint per input, the listing by name complete
  resume          a promotion stopped after the first cell's quarantine finishes on a second run, one manifest row per move
  every write     a promotion stopped before, in or after any one write of a manifest: the second run leaves every moved
                  entry, re-pointed link, copied night link and quarantined record with exactly one row, and the audit passes
  aside           a night to set aside that is at neither place refuses
  read back       a night copy without its manifest row is accepted on a resumed run only when it holds its source's entries
                  and bytes
  completeness    O3 by the cells' own ledgers: each of its refusals (not done, respelled published.dir, size rule, floor,
                  a changed input, a night pass's table outside the allowed LST, an added window on another night, an
                  unexplained window, exclusions changed); the allowed 23h night pass passes
  refusals        no STOP file, an unclassified link, a link into a research cell, an absolute link in a research cell, a
                  live cell lease, a legacy writer process, --out, a changed tree, a changed plan file, a grouped night set
                  aside, too little free space, another arm, a unit selection, another stage listed with it
  no catalog      a cell without a master_catalog.csv passes only as a zero result its own ledgers prove (each reason why
                  not), in the plan's completeness and in the promotion's content test
  key             cli._backfill_key: the exact form only
  after           a per-hour unit of a switched cell after the promotion: no own record and no image row of the night, so
                  perhour_stand_refusal is never reached (the night's re-search goes on to the later gates)

Synthetic files only. Run standalone:  python tests/test_search_sublst_switch.py"""
import contextlib
import csv
import errno
import glob
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import types

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

from exopipe.phase3.config import CFG                            # noqa: E402
from exopipe.phase3.core import record                            # noqa: E402
from exopipe.phase3.core.record import Refusal                    # noqa: E402
from exopipe.phase3.lib.search import sublst_switch as SW        # noqa: E402

BAND = '27MHz'
WRITER = f'sublst_switch_test_writer_{os.getpid()}'       # of this run: another run on the node is no writer here
PROD_CENSUS_ROOTS = CFG.search_sublst.SWITCH_CENSUS_ROOTS
LSTS = ('19h', '23h')
FINISHED = '2026-12-19T04:01:36Z'
WINDOWS = {'19h': ['2025-05-02T00', '2025-05-02T01', '2025-05-03T00', '2025-05-03T01'],
           '23h': ['2026-12-01T00', '2026-12-01T01', '2026-12-09T00', '2026-12-10T00']}
ADDED = {'23h': ['2026-12-08T00', '2026-12-08T01']}     # the night pass of 12-20 added 12-08 to the tree after the search
NIGHTS23 = ('2026-12-08', '2026-12-09', '2026-12-10')


def PRODUCT(S):
    """The md5 of the present size product of Stokes ``S`` at the nine LSTs."""
    from exopipe.phase3.lib.search import size_rule as SZ
    return SZ.product('10min', S)[1]


def _scratch(name):
    r = os.environ.get('EXOPIPE3_TEST_SCRATCH') or tempfile.gettempdir()
    d = os.path.join(r, f'test_search_sublst_switch_{name}')
    shutil.rmtree(d, ignore_errors=True)
    os.makedirs(d)
    return d


def _w(p, text='x'):
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p, 'w') as f:
        f.write(text)
    return p


def _fits(p, v=0.0):
    import numpy as np
    from astropy.io import fits
    os.makedirs(os.path.dirname(p), exist_ok=True)
    fits.PrimaryHDU(np.full((2, 2), v, 'f4')).writeto(p, overwrite=True)
    return p


def _wcsv(p, cols, rows):
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(cols)
        w.writerows(rows)
    return p


ZERO_CELL = f'23h_{BAND}_V'                  # the unit whose searches kept no detection


def _ledgers(rd, S, wins, n_final=0, rows=2, final=0, images=None):
    """The two ledgers of a search's run directory: the image list (one row per window) and the detection ledger
    (``rows`` detections per window; the last window's last one with ``final``)."""
    _wcsv(os.path.join(rd, 'v_deep_images.csv'), ['lst', 'stokes', 'date', 'n_final', 'n_raw_floor'],
          images if images is not None else [['x', S, w, n_final, 2] for w in wins])
    led = [['x', S, w, 'reject_local_snr', 0] for w in wins for _ in range(rows)]
    if led:
        led[-1][-1] = final
    _wcsv(os.path.join(rd, 'v_deep_ledger.csv'), ['lst', 'stokes', 'date', 'veto_reason', 'final'], led)


class World:
    """The sandbox roots and the configuration patched onto them."""

    def __init__(self, name):
        self.d = _scratch(name)
        self.lus = os.path.join(self.d, 'lustre', 'phase3', 'sublst')            # paths.SUBLST_ROOT
        self.res = os.path.join(self.d, 'lustre', 'research')                    # SWITCH_RESEARCH_ROOT
        self.tr = os.path.join(self.d, 'data07', 'transients')                   # paths.TRANSIENTS_ROOT
        self.fp = os.path.join(self.d, 'fast', 'phase3')                         # /fast/gh/main/phase3
        self.cat = os.path.join(self.fp, 'sublst_catalogs')                      # catalog_sublst.CAT_ROOT
        self.stop = os.path.join(self.d, 'ops', 'STOP')
        self.leases = os.path.join(self.d, 'leases')
        self.go, self.jobs = os.path.join(self.d, 'ops', 'GO_PROMOTE'), os.path.join(self.d, 'jobs')
        self.ddec = _w(os.path.join(self.d, 'ops', 'data_decisions.csv'), 'lst,scope,date\n')
        s = CFG.search_sublst
        self.items = [
            (CFG.paths, 'SUBLST_ROOT', self.lus), (CFG.paths, 'TRANSIENTS_ROOT', self.tr),
            (CFG.paths, 'DATA_DECISIONS', self.ddec),
            (CFG.paths, 'PRODUCTION_ROOTS', tuple(CFG.paths.PRODUCTION_ROOTS) + (os.path.join(self.d, 'lustre', 'phase3'),
                                                                                 self.tr, self.fp)),
            (CFG.paths, 'PRODUCTION_WRITES_ALLOWED', dict(CFG.paths.PRODUCTION_WRITES_ALLOWED or {})),
            (CFG.catalog_sublst, 'CAT_ROOT', self.cat),
            (s, 'SWITCH_RESEARCH_ROOT', self.res), (s, 'SWITCH_LSTS', LSTS), (s, 'BANDS', (BAND,)),
            (s, 'SWITCH_CAT_QUARANTINE', os.path.join(self.fp, '_quarantine')), (s, 'SWITCH_STOP_FILE', self.stop),
            (s, 'SWITCH_ADDED_NIGHTS', {'23h': ('2026-12-08',)}),
            (s, 'SWITCH_SELF_CONTAIN', {'23h': NIGHTS23}), (s, 'SWITCH_NIGHTS_ASIDE', {'23h': ('2026-12-09',)}),
            (s, 'SWITCH_CENSUS_ROOTS', ('{transients_root}', '{cat_parent}')),
            (s, 'SWITCH_LINK_FATES', ('{transients_root}/Run_SLST*', '{transients_root}/sublst_nights',
                                      '{cat_parent}/sublst_pages')),
            (s, 'SWITCH_LEGACY_WRITERS', (f'{WRITER}_*.sh',)),
            (s, 'SWITCH_MIN_FREE_TB', 0.0), (s, 'SWITCH_READERS', 2), (s, 'LEASE_ROOT', self.leases),
            (s, 'LEASE_HEARTBEAT_S', 1), (CFG, 'allow_key', None), (CFG.runner, 'JOBS_ROOT', self.jobs),
            (s, 'SWITCH_GO_FILE', self.go), (s, 'SWITCH_GO_POLL_S', 0.02), (s, 'SWITCH_GO_MAX_H', 24), (s, 'SWITCH_GO_SAY_S', 1800),
            # a valid go file follows each run's READY line, unless a test gives its own (_promote)
            (SW, 'say', lambda line: line.startswith('READY: ') and _go(self, _run_id(line)))]
        self.saved = []

    def __enter__(self):
        for o, k, v in self.items:
            self.saved.append((o, k, getattr(o, k)))
            setattr(o, k, v)
        from exopipe.phase3.core import exclusions
        self.saved.append((exclusions, 'for_tier', exclusions.for_tier))
        exclusions.for_tier = lambda tier, **k: types.SimpleNamespace(
            excluded_constituents=lambda lst, band, nights: [n for n in nights if n in self.excluded])
        self.excluded = set()
        return self

    def __exit__(self, *a):
        for o, k, v in reversed(self.saved):
            setattr(o, k, v)

    # ---- the files ----------------------------------------------------------------------------------------------------
    def tree(self, L):
        return os.path.join(self.lus, 'tenmin_root_x2', f'{L}_{BAND}')

    def build(self):
        """Production cells, research cells and records, the trees, catalogue directories, a served run, night
        directories, the per-hour records and the page tree's link."""
        lay = SW.layout()
        for L in LSTS:
            t = self.tree(L)
            for k in WINDOWS[L]:
                for S in ('I', 'V'):
                    _fits(os.path.join(t, 'subtracted', f'{k}_{S}_sub_{BAND}.fits'))
            _wcsv(os.path.join(t, 'frames.csv'), ['key', 'n'], [[k, 1] for k in WINDOWS[L]])
            _fits(os.path.join(t, 'bin_masters', f'PB_bin2_{BAND}.fits'))
        for c in SW.cells():
            L, S = c.split('_')[0], c.split('_')[-1]
            label = f'SLST{L[:2]}B'
            # production cell: a few files, an absolute link to itself, a relative link inside
            p = os.path.join(lay['P'], c)
            _w(os.path.join(p, f'{L}_{BAND}.log'), 'old log')
            _w(os.path.join(p, 'v110_out', 'cut.png'), f'old cutout {c}')
            _w(os.path.join(p, 'v110_out', 'profile.csv'), f'old profile {c}')
            os.symlink('v110_out/cut.png', os.path.join(p, 'cur.png'))
            if c == f'19h_{BAND}_I':        # a relative link out of the cell into another cell: made absolute, re-pointed
                os.symlink(f'../19h_{BAND}_V/v110_out/profile.csv', os.path.join(p, 'up.csv'))
            # research cell: ledgers, size rule, log; one window refused, one by the log's provenance refusal
            r = os.path.join(lay['R'], c)
            rd = os.path.join(r, 'transients', f'Run_{label}')
            _w(os.path.join(rd, 'size_rule.json'), json.dumps({'rule': 'envelope', 'md5': PRODUCT(S)}))
            wins = WINDOWS[L]
            # the production cell searched the same windows; 23h Stokes V kept no detection in either search: no catalog file
            for d in (rd, os.path.join(p, 'transients', f'Run_{label}')):
                kept = int(c != ZERO_CELL)
                _ledgers(d, S, wins[:2], n_final=kept, final=kept)
                if kept:
                    _w(os.path.join(d, 'master_catalog.csv'), f'cand_id\n{c}_1\n')
            _wcsv(os.path.join(rd, 'refusals', f'{L}_{BAND}_excluded.csv'), ['a', 'b', 'date'], [['x', 'y', wins[2]]])
            _w(os.path.join(r, f'{L}_{BAND}.log'), f"... ('{wins[3]}', 'not a constituent of the window masters') ...\n")
            _w(os.path.join(r, 'v110_out', 'cut.png'), f'new cutout {c}')
            _w(os.path.join(r, 'v110_out', 'profile.csv'), f'new profile {c}')
            os.symlink('v110_out/cut.png', os.path.join(r, 'cur.png'))
            self.record(c)
        # added windows of 23h 12-08 after the search (the night pass): files, frames.csv and PB_bin2 rewritten later
        t = self.tree('23h')
        for k in ADDED['23h']:
            for S in ('I', 'V'):
                _fits(os.path.join(t, 'subtracted', f'{k}_{S}_sub_{BAND}.fits'))
        _wcsv(os.path.join(t, 'frames.csv'), ['key', 'n'], [[k, 1] for k in sorted(WINDOWS['23h'] + ADDED['23h'])])
        _fits(os.path.join(t, 'bin_masters', f'PB_bin2_{BAND}.fits'), 1.0)
        later = time.time() + 5
        for p in (os.path.join(t, 'frames.csv'), os.path.join(t, 'bin_masters', f'PB_bin2_{BAND}.fits')):
            os.utime(p, (later, later))
        # catalogue directories (19h without suffix), each with a link into a production cell
        for n in SW.cat_names('B'):
            L = '19h' if n.endswith('_B') and n.count('_') == 1 else n.split('_')[1]
            _w(os.path.join(self.cat, n, 'master_catalog.csv'), f'{n}\n')
            os.symlink(os.path.join(lay['P'], f'{L}_{BAND}_V', 'v110_out'), os.path.join(self.cat, n, 'v110_link'))
        # the served run's v110_products link, a page tree's link into a catalogue directory
        for L in LSTS:
            os.makedirs(os.path.join(self.tr, f'Run_SLST{L[:2]}B', 'v110_products'))
            os.symlink(os.path.join(lay['P'], f'{L}_{BAND}_V', 'v110_out'),
                       os.path.join(self.tr, f'Run_SLST{L[:2]}B', 'v110_products', f'{L}_{BAND}'))
        os.makedirs(os.path.join(self.fp, 'sublst_pages', 'p'))
        os.symlink(os.path.join(self.cat, 'catalog_B', 'master_catalog.csv'),
                   os.path.join(self.fp, 'sublst_pages', 'p', 'cat.csv'))
        # night directories of 23h: a directory link and a file link into production cells; the same targets each night
        for n in NIGHTS23:
            nd = SW.night_dir('23h', n)
            os.makedirs(os.path.join(nd, 'v110_products'))
            os.symlink(os.path.join(lay['P'], f'23h_{BAND}_V', 'v110_out'), os.path.join(nd, 'v110_products', f'23h_{BAND}'))
            os.symlink(os.path.join(lay['P'], f'23h_{BAND}_I', f'23h_{BAND}.log'), os.path.join(nd, 'search.log'))
            _w(os.path.join(nd, 'own.csv'), n)
        # another night of 19h links into its production cell: re-pointed
        nd = SW.night_dir('19h', '2026-12-15')
        os.makedirs(nd)
        os.symlink(os.path.join(lay['P'], f'19h_{BAND}_I', 'v110_out'), os.path.join(nd, 'v110_19h'))
        # per-hour production records of the switched cells (moved) and of another LST (kept)
        for c in SW.cells():
            _w(os.path.join(lay['PREC'], f'sublst-B_{c}_2026-12-09.json'), json.dumps({'status': 'done', 'cell': c}))
        _w(os.path.join(lay['PREC'], f'sublst-B_00h_{BAND}_I_2026-12-09.json'), '{}')
        return lay

    def record(self, c, **over):
        from exopipe.phase3.core.record import fingerprint
        lay = SW.layout()
        L, S = c.split('_')[0], c.split('_')[-1]
        t = self.tree(L)
        ins = {p: fingerprint(p) for p in sorted(os.path.join(dp, f) for dp, _d, fs in os.walk(t) for f in fs)}
        ins[self.ddec] = fingerprint(self.ddec)
        ins['/nonexistent/code/deep_search.py'] = {'size': 1, 'mtime_ns': 1}
        rec = dict(status='done', finished=FINISHED, unit=f'sublst-B_{c}', inputs=ins,
                   meta=dict(label=f'SLST{L[:2]}B', tree=t, excluded_nights=[],
                             published=dict(dir=os.path.join(lay['R'], c), files=3),
                             engine=dict(env=dict(EXOPIPE3_SIZE_RULE='envelope', P3_TENMIN_MIN_ELEVATION='25.0'))))
        for k, v in over.items():
            if k == 'meta':
                rec['meta'].update(v)
            else:
                rec[k] = v
        _w(os.path.join(lay['RREC'], f'sublst-B_{c}.json'), json.dumps(rec))

    def allow(self):
        """The promotion's key entered for the sandbox roots, held by the run."""
        CFG.paths.PRODUCTION_WRITES_ALLOWED[SW.ALLOW_KEY] = (self.lus, self.tr, self.fp)
        CFG.allow_key = SW.ALLOW_KEY


def _args(stage, plan=None, **k):
    a = dict(stages=stage, promote_plan=plan, sublst_arm=None, cells=None, lsts=None, scopes=None, exclude_cells=None,
             stokes=None, epochs=None)
    a.update(k)
    return types.SimpleNamespace(**a)


def _run(stage, out, plan=None, **k):
    """One stage through tier_sublst.run (the step's dispatch); returns (run, unit)."""
    from exopipe.phase3.lib.search import tier_sublst as TS
    run = record.Run('search', ['exopipe3', 'search', '--tier', 'sublst', '--stages', stage], out, CFG)
    TS.run(_args(stage, plan, **k), run)
    return run, (run.units[-1] if run.units else None)


def _refused(fn, *words):
    try:
        fn()
    except Refusal as e:
        assert all(w in str(e) for w in words), (words, str(e))
        return str(e)
    raise AssertionError(f'no refusal ({words})')


def _unit_refused(stage, out, plan, *words, **k):
    run, u = _run(stage, out, plan, **k)
    assert u is not None and u.status == 'refused', (u and u.status, u and u.reason)
    assert all(w in u.reason for w in words), (words, u.reason)
    return u.reason


def _plan(W, name='plan'):
    out = os.path.join(W.d, 'scratch', name)
    run, u = _run(SW.STAGE_PLAN, out)
    assert u.status == 'done', (u.status, u.reason)
    assert all(t['passed'] for t in u.tests) and u.tests, u.tests
    return out


def _summary(W, name='counts/summary.json', faults=(), asks=(), unmatched=()):
    return _w(os.path.join(W.d, name), json.dumps(dict(faults=list(faults), asks=list(asks),
                                                       record=dict(unmatched_approvals=list(unmatched)))))


def _go(W, run, counts=None, at=None):
    """A go file as the runbook writes it: under another name first, then renamed."""
    p = _w(W.go + '.new', json.dumps(dict(run=run, counts=counts or _summary(W))))
    if at:
        os.utime(p, (at, at))
    os.replace(p, W.go)


def _run_id(line):
    return json.loads(line[line.index('{"run"'):].rsplit('}', 1)[0] + '}')['run']


def _promote(W, plan, lines=None, on=None):
    """The promotion; ``on(line)`` is called for every line of its wait (without it: World's own, a valid go file)."""
    W.allow()
    _w(W.stop, 'stop')

    own = SW.say

    def said(line):
        if lines is not None:
            lines.append(line)
        (on or own)(line)
    with _patch((SW, 'say', said)):
        return _run(SW.STAGE_APPLY, W.lus, plan)


def test_end_to_end():
    with World('e2e') as W:
        lay = W.build()
        plan = _plan(W)
        p = json.load(open(os.path.join(plan, SW.PLAN)))
        assert p['cells'] == 4 and p['census'].get('copy') == 6 and p['census'].get('repoint'), p['census']
        assert p['copy_bytes'] > 0
        inode_before = os.stat(os.path.join(lay['R'], f'19h_{BAND}_I', 'v110_out', 'cut.png')).st_ino
        run, u = _promote(W, plan)
        assert u.status == 'done', (u.status, u.reason)
        names = {t['name'] for t in u.tests}
        assert 'switch_promotion.switch_promoted' in names and all(t['passed'] for t in u.tests), u.tests
        Q = lay['QRUN']
        for c in SW.cells():
            assert open(os.path.join(lay['P'], c, 'v110_out', 'profile.csv')).read() == f'new profile {c}'
            assert open(os.path.join(lay['Q'], c, 'v110_out', 'profile.csv')).read() == f'old profile {c}'
            assert not os.path.exists(os.path.join(lay['R'], c))
        # a rename, never a copy: the promoted file is the research file's inode
        assert os.stat(os.path.join(lay['P'], f'19h_{BAND}_I', 'v110_out', 'cut.png')).st_ino == inode_before
        up = os.path.join(lay['Q'], f'19h_{BAND}_I', 'up.csv')
        assert os.readlink(up) == os.path.join(lay['Q'], f'19h_{BAND}_V', 'v110_out', 'profile.csv'), os.readlink(up)
        assert open(up).read() == f'old profile 19h_{BAND}_V'
        # the served run's link now names the quarantined cell; the old target is in the manifest
        s19 = os.path.join(W.tr, 'Run_SLST19B', 'v110_products', f'19h_{BAND}')
        assert os.readlink(s19) == os.path.join(lay['Q'], f'19h_{BAND}_V', 'v110_out'), os.readlink(s19)
        links = list(csv.DictReader(open(os.path.join(Q, 'manifest_links.csv'))))
        row = [r for r in links if r['link'] == s19]
        assert row and row[0]['stored_before'] == os.path.join(lay['P'], f'19h_{BAND}_V', 'v110_out'), row
        # the other 19h night's link re-pointed too
        assert os.readlink(os.path.join(SW.night_dir('19h', '2026-12-15'), 'v110_19h')).startswith(lay['Q'])
        # the catalogue generation moved by name (19h: catalog_B, collect_B, state_B), its links re-pointed
        for n in ('catalog_B', 'collect_B', 'state_B', 'catalog_23h_B', 'collect_23h_B', 'state_23h_B'):
            assert not os.path.exists(os.path.join(W.cat, n)) and os.path.isdir(os.path.join(lay['CATQ'], n)), n
            assert os.readlink(os.path.join(lay['CATQ'], n, 'v110_link')).startswith(lay['Q']), n
        assert os.readlink(os.path.join(W.fp, 'sublst_pages', 'p', 'cat.csv')) == \
            os.path.join(lay['CATQ'], 'catalog_B', 'master_catalog.csv')
        # nights: 12-08 and 12-10 self-contained (12-10's files hard links to 12-08's copies), 12-09 copied then set aside
        n08, n10 = SW.night_dir('23h', '2026-12-08'), SW.night_dir('23h', '2026-12-10')
        for nd in (n08, n10):
            d = os.path.join(nd, 'v110_products', f'23h_{BAND}')
            assert not os.path.islink(d) and open(os.path.join(d, 'profile.csv')).read() == f'old profile 23h_{BAND}_V'
            assert not os.path.islink(os.path.join(nd, 'search.log'))
        assert not os.path.exists(SW.night_dir('23h', '2026-12-09'))
        aside = os.path.join(W.tr, 'sublst_nights', '_superseded', '23h_B', f'2026-12-09.{lay["run"]}')
        assert os.path.isfile(os.path.join(aside, 'own.csv')) and not os.path.islink(os.path.join(aside, 'search.log'))
        # one copy, hard links for the other two nights (12-09 is self-contained before it is set aside)
        st = [os.stat(os.path.join(nd, 'v110_products', f'23h_{BAND}', 'profile.csv')) for nd in (n08, aside, n10)]
        assert len({x.st_ino for x in st}) == 1 and st[0].st_nlink == 3, [(x.st_ino, x.st_nlink) for x in st]
        copies = list(csv.DictReader(open(os.path.join(Q, 'manifest_nightcopy.csv'))))
        assert len(copies) == 6 and {r['how'] for r in copies} >= {'copied', 'hard-linked'}, copies
        # records: the per-hour records moved, the research records copied with their times, published.dir kept
        recs = list(csv.DictReader(open(os.path.join(Q, 'manifest_records.csv'))))
        assert sum(r['reason'].startswith('quarantined') for r in recs) == 4
        assert sum(r['reason'].startswith('copied') for r in recs) == 4
        assert os.path.exists(os.path.join(lay['PREC'], f'sublst-B_00h_{BAND}_I_2026-12-09.json'))
        for c in SW.cells():
            assert not os.path.exists(os.path.join(lay['PREC'], f'sublst-B_{c}_2026-12-09.json'))
            src, dst = os.path.join(lay['RREC'], f'sublst-B_{c}.json'), os.path.join(lay['PREC'], f'sublst-B_{c}.json')
            assert open(src).read() == open(dst).read() and os.stat(src).st_mtime_ns == os.stat(dst).st_mtime_ns
            assert json.load(open(dst))['meta']['published']['dir'] == os.path.join(lay['R'], c)
        # the promotion says plainly that it read no moved file again
        pj = os.path.join(Q, SW.SUMMARY)
        summ = json.load(open(pj))
        assert summ['reread'] == 'owed by promote-audit' and not os.path.exists(os.path.join(Q, 'reread.csv')), summ
        tests = [json.loads(x) for x in open(os.path.join(Q, SW.TESTS))]
        assert tests and all(t['passed'] for t in tests)
        assert 'NOT read again: owed by promote-audit' in tests[-1]['detail'], tests[-1]
        # a promoted cell without its catalog passes the promotion's content test only as a zero result by its own ledgers
        from exopipe.phase3.lib.search import tests_sublst as TL
        assert TL.switch_promoted(pj, cells=4)[0] is True and not os.path.exists(os.path.join(
            lay['P'], ZERO_CELL, 'transients', 'Run_SLST23B', 'master_catalog.csv'))
        mc = os.path.join(lay['P'], f'19h_{BAND}_V', 'transients', 'Run_SLST19B', 'master_catalog.csv')
        os.rename(mc, mc + '.gone')
        ok, _n, why = TL.switch_promoted(pj, cells=4)
        assert ok is False and f'19h_{BAND}_V: no master_catalog.csv, not a zero result' in why, why
        os.rename(mc + '.gone', mc)
        assert TL.switch_promoted(pj, cells=4)[0] is True
        # the audit reads the promoted cells and the quarantine back, and names the promotion it read
        run, ua = _run(SW.STAGE_AUDIT, os.path.join(W.d, 'scratch', 'audit'))
        assert ua.status == 'done' and all(t['passed'] for t in ua.tests), (ua.status, ua.reason, ua.tests)
        aj = json.load(open(os.path.join(W.d, 'scratch', 'audit', SW.AUDIT)))
        assert aj['promotion_sha256'] == SW.sha256_file(pj) and aj['promoted_cells'] == 4 and aj['n_bad'] == 0, aj
        rr = SW.read_csv(os.path.join(W.d, 'scratch', 'audit', 'reread.csv'))
        assert sorted(r['side'] for r in rr) == ['promoted'] * 4 + ['quarantined'] * 10 and all(r['mismatches'] == '0' for r in rr)
        man = SW.read_csv(os.path.join(Q, 'manifest_cells.csv')) + SW.read_csv(os.path.join(Q, 'manifest_catalog.csv'))
        assert aj['files'] == sum(r['how'] in ('read', 'carried') for r in man) == sum(int(r['files']) for r in rr) > 0, aj
        # a changed quarantined file fails the audit
        _w(os.path.join(lay['Q'], f'19h_{BAND}_I', 'v110_out', 'profile.csv'), 'changed')
        run, ub = _run(SW.STAGE_AUDIT, os.path.join(W.d, 'scratch', 'audit2'))
        assert any(not t['passed'] for t in ub.tests), ub.tests
        # a second promotion over a finished one changes nothing and passes
        run, u2 = _run(SW.STAGE_APPLY, W.lus, plan)
        assert u2.status == 'done', (u2.status, u2.reason)
        assert len(list(csv.DictReader(open(os.path.join(Q, 'manifest_cells.csv'))))) == len(
            [r for r in csv.DictReader(open(os.path.join(Q, 'manifest_cells.csv')))])


def _audit(W, name):
    run, u = _run(SW.STAGE_AUDIT, os.path.join(W.d, 'scratch', name))
    return u, ' '.join(t['detail'] for t in u.tests if not t['passed'])


def test_the_audit_catches_a_change_in_a_promoted_cell():
    """A promoted file with one changed byte (same size, its times set back), a file or link more, a file less, a link
    re-pointed: each fails the audit. An audit of another promotion.json fails its content test; a changed manifest refuses."""
    with World('audit_promoted') as W:
        lay = W.build()
        run, u = _promote(W, _plan(W))
        assert u.status == 'done', (u.status, u.reason)
        c = os.path.join(lay['P'], f'23h_{BAND}_I')
        f, ln = os.path.join(c, 'v110_out', 'profile.csv'), os.path.join(c, 'cur.png')
        st, old = os.stat(f), open(f).read()
        with open(f, 'r+') as h:
            h.write('N')
        os.utime(f, ns=(st.st_atime_ns, st.st_mtime_ns))
        assert os.stat(f).st_size == st.st_size and os.stat(f).st_mtime_ns == st.st_mtime_ns
        u, why = _audit(W, 'a1')
        assert f'{f}: md5' in why and u.tests, (u.status, why)
        _w(f, old)
        u, why = _audit(W, 'a2')
        assert u.status == 'done' and not why, (u.status, why)
        more = _w(os.path.join(c, 'more.csv'))
        u, why = _audit(W, 'a3')
        assert f'{more}: promoted without a manifest row' in why, why
        os.unlink(more)
        os.rename(f, f + '.gone')
        u, why = _audit(W, 'a4')
        assert f'{f}: missing' in why, why
        os.rename(f + '.gone', f)
        os.unlink(ln)
        os.symlink('v110_out/profile.csv', ln)
        u, why = _audit(W, 'a5')
        assert f'{ln}: a link to v110_out/profile.csv, recorded v110_out/cut.png' in why, why
        os.unlink(ln)
        os.symlink('v110_out/cut.png', ln)
        u, why = _audit(W, 'a6')
        assert u.status == 'done' and not why, (u.status, why)
        # the audit is of one promotion.json: when that changes, its content test fails
        from exopipe.phase3.lib.search import tests_sublst as TL
        aj, pj = os.path.join(W.d, 'scratch', 'a6', SW.AUDIT), os.path.join(lay['QRUN'], SW.SUMMARY)
        assert TL.switch_read_back(aj)[0] is True
        keep = open(pj).read()
        _w(pj, keep + ' ')
        ok, _n, why = TL.switch_read_back(aj)
        assert ok is False and 'not the promotion this audit read' in why, why
        _w(pj, keep)
        with open(os.path.join(lay['QRUN'], 'manifest_cells.csv'), 'a') as h:
            h.write('x\n')
        run, u = _run(SW.STAGE_AUDIT, os.path.join(W.d, 'scratch', 'a7'))
        assert u.status == 'refused' and 'manifest_cells.csv' in u.reason, (u.status, u.reason)


def _changed_before_the_move(W, plan, what, change):
    """A promotion in which ``change()`` runs right before the first _move_tree-to-be of ``what`` (after the full check, before the
    names are listed again); returns its unit."""
    real, hit = SW._rows_at_move, []

    def f(root, *a, **k):
        if root == what and not hit:
            hit.append(root)
            change()
        return real(root, *a, **k)
    SW._rows_at_move = f
    try:
        run, u = _promote(W, plan)
    finally:
        SW._rows_at_move = real
    assert hit, what
    return u


def test_a_change_between_the_full_check_and_the_move():
    """A file added, removed, a link re-pointed or a file turned into a link in a tree between the full check and its move: the
    tree is not moved; with the change undone, the next run finishes."""
    lay = None

    def add(p):
        return (lambda: _w(os.path.join(p, 'added.csv'))), (lambda: os.unlink(os.path.join(p, 'added.csv')))

    def gone(p):
        f = os.path.join(p, 'v110_out', 'profile.csv')
        return (lambda: os.rename(f, os.path.join(W.d, 'kept'))), (lambda: os.rename(os.path.join(W.d, 'kept'), f))

    def link(p, tgt):
        def put(t):
            os.unlink(os.path.join(p, 'cur.png'))
            os.symlink(t, os.path.join(p, 'cur.png'))
        return (lambda: put(tgt)), (lambda: put('v110_out/cut.png'))

    def kind(p):
        f = os.path.join(p, 'v110_out', 'profile.csv')

        def turn():
            os.rename(f, os.path.join(W.d, 'kept'))
            os.symlink('cut.png', f)
        return turn, (lambda: os.replace(os.path.join(W.d, 'kept'), f))
    cases = [('R', f'19h_{BAND}_I', add, 'added.csv: new since the plan'),
             ('P', f'23h_{BAND}_V', add, 'added.csv: new since the plan'),
             ('R', f'23h_{BAND}_I', gone, 'profile.csv: gone since the plan'),
             ('P', f'19h_{BAND}_V', lambda p: link(p, 'v110_out/profile.csv'), "cur.png: target 'v110_out/profile.csv'"),
             ('R', f'19h_{BAND}_V', lambda p: link(p, '/elsewhere'), "cur.png: target '/elsewhere'"),
             ('P', f'19h_{BAND}_I', kind, "profile.csv: kind 'link'")]
    for k, (side, c, make, text) in enumerate(cases):
        with World(f'between_{k}') as W:
            lay = W.build()
            root = os.path.join(lay[side], c)
            do, undo = make(root)
            plan = _plan(W)
            u = _changed_before_the_move(W, plan, root, do)
            assert u.status == 'refused' and 'changed between this run\'s full check and its move' in u.reason and text in u.reason, \
                (k, u.status, u.reason)
            assert os.path.isdir(root) and SW.cell_states(lay)[0][c] == {'P': 'initial', 'R': 'quarantined'}[side], (k, root)
            assert not os.path.exists(os.path.join(lay['QRUN'], SW.SUMMARY))
            undo()
            _resumed(W, lay)
            u, why = _audit(W, 'audit')
            assert u.status == 'done' and not why, (k, why)


def test_a_file_changed_after_the_plan():
    """A file of a production cell with other bytes, the same size and a new time refuses before the first change; with the old
    bytes and a new time it is read again and the promotion goes on, its row marked 'read'."""
    with World('changed_after') as W:
        lay = W.build()
        plan = _plan(W)
        f = os.path.join(lay['P'], f'23h_{BAND}_I', 'v110_out', 'profile.csv')
        old = open(f).read()
        _w(f, 'X' + old[1:])
        run, u = _promote(W, plan)
        assert u.status == 'refused' and 'profile.csv: md5' in u.reason, (u.status, u.reason)
        assert sorted(SW.cell_states(lay)[0].values()) == ['initial'] * 4 and os.path.isdir(os.path.join(W.cat, 'catalog_B'))
        assert os.path.islink(os.path.join(SW.night_dir('23h', '2026-12-08'), 'search.log'))
        _w(f, old)
        _resumed(W, lay)
        how = {r['path_before']: r['how'] for r in SW.read_csv(os.path.join(lay['QRUN'], 'manifest_cells.csv'))}
        assert how[f] == 'read' and sum(v == 'read' for v in how.values()) == 1, [k for k, v in how.items() if v == 'read']


ITEM = '20261229T054456Z_epoch_09h_2026-11-14'


def _job(W, status, chain='epoch', job=ITEM):
    item = job.split('_', 2)[2]
    _w(os.path.join(W.jobs, job, 'job.json'), json.dumps(dict(chain=chain)))
    _w(os.path.join(W.jobs, job, 'items.txt'), item + '\n')
    _w(os.path.join(W.jobs, job, 'items', f'{item}.json'), json.dumps(dict(status=status)))


def _untouched(W, lay):
    assert sorted(SW.cell_states(lay)[0].values()) == ['initial'] * 4 and os.path.isdir(os.path.join(W.cat, 'catalog_B'))
    assert not os.path.exists(lay['QRUN']), os.listdir(lay['QRUN'])
    assert os.path.islink(os.path.join(SW.night_dir('23h', '2026-12-08'), 'search.log'))


def test_the_wait_for_the_go_file():
    """The wait ends only by a valid go file: each file that does not count, and each thing missing when it comes, is refused in
    words with nothing changed; the valid file that follows lets the same run go on."""
    now = time.time
    cases = [
        ('foreign', lambda W, r: _go(W, 'search_20261229T000000Z_other_1'), "names the run 'search_20261229T000000Z_other_1'"),
        ('older', lambda W, r: _go(W, r, at=now() - 60), 'an older go does not count'),
        ('late', lambda W, r: _go(W, r, at=now() + 25 * 3600), 'more than 24 h after the full check ended'),
        ('no_json', lambda W, r: _w(W.go, r), 'cannot be read as {"run": ..., "counts": ...}'),
        ('no_counts', lambda W, r: _w(W.go, json.dumps(dict(run=r))), "KeyError: 'counts'"),
        ('relative', lambda W, r: _go(W, r, 'summary.json'), 'no absolute path'),
        ('faults', lambda W, r: _go(W, r, _summary(W, 'bad/summary.json', faults=['x'])), 'gate did not pass'),
        ('asks', lambda W, r: _go(W, r, _summary(W, 'bad/summary.json', asks=['x'])), '1 page rows labeled real'),
        ('unmatched', lambda W, r: _go(W, r, _summary(W, 'bad/summary.json', unmatched=['x'])), '1 approvals that match nothing'),
        ('no_summary', lambda W, r: _go(W, r, os.path.join(W.d, 'none.json')), 'cannot be read as one (FileNotFoundError'),
        ('empty_summary', lambda W, r: _go(W, r, _w(os.path.join(W.d, 'e.json'), '{}')), "cannot be read as one (KeyError: 'faults')"),
        ('stop', lambda W, r: (os.unlink(W.stop), _go(W, r)), 'STOP file'),
        ('item', lambda W, r: (_job(W, 'running'), _go(W, r)), f"1 per-hour item(s) have not ended: ['{ITEM}: running']"),
        ('queued', lambda W, r: (_job(W, 'queued'), _go(W, r)), f'{ITEM}: queued'),
        ('no_items', lambda W, r: (os.unlink(os.path.join(W.jobs, ITEM, 'items.txt')), _go(W, r)), f'{ITEM}: unreadable'),
        ('space', lambda W, r: (setattr(CFG.search_sublst, 'SWITCH_MIN_FREE_TB', 1e6), _go(W, r)), 'would leave less than 1000000.0 TB'),
    ]
    with World('go') as W:
        lay = W.build()
        plan = _plan(W)
        tb = CFG.search_sublst.SWITCH_MIN_FREE_TB
        # jobs that do not count: an ended item, a held one, one of another chain
        _job(W, 'done', job='20261228T115238Z_epoch_05h_2026-11-15')
        _job(W, 'queued', job='20261227T115238Z_epoch_06h_2026-11-15')
        _w(os.path.join(W.jobs, '20261227T115238Z_epoch_06h_2026-11-15', 'HOLD'), '')
        _job(W, 'running', chain='search', job='20261217T211638Z_tenmin_research')
        rid, todo, seen = [], list(cases), []

        def on(line):
            if line.startswith('READY: '):
                rid.append(_run_id(line))
            elif line.startswith('GO REFUSED: '):
                name, _do, text = cases[len(seen)]
                assert text in line and 'Nothing is changed; the run still waits, for a NEW go file' in line, (name, line)
                seen.append(name)
                _untouched(W, lay)
                _w(W.stop, 'stop')
                CFG.search_sublst.SWITCH_MIN_FREE_TB = tb
                _job(W, 'done')
            elif line.startswith('GO: '):
                assert not todo and len(seen) == len(cases), (line, seen)
                return
            else:
                raise AssertionError(line)
            if todo:
                todo.pop(0)[1](W, rid[0])
            else:
                _go(W, rid[0])
        lines = []
        run, u = _promote(W, plan, lines, on)
        assert u.status == 'done' and seen == [c[0] for c in cases] and rid == [run.run_id], (u.status, u.reason, seen)
        assert 'tree(s) still to move' in lines[0] and 'Nothing is changed yet' in lines[0], lines[0]
        s = json.load(open(os.path.join(lay['QRUN'], SW.SUMMARY)))
        assert s['go']['run'] == run.run_id and s['go']['counts_sha256'] == SW.sha256_file(s['go']['counts']), s['go']
    # no go file at all: one line now and then, a refusal at the end, nothing changed, the leases and locks given back
    with World('go_never') as W:
        lay = W.build()
        plan = _plan(W)
        CFG.search_sublst.SWITCH_GO_MAX_H, CFG.search_sublst.SWITCH_GO_SAY_S = 1.5 / 3600, 0.4
        lines = []
        run, u = _promote(W, plan, lines, lambda line: None)
        assert u.status == 'refused' and 'no valid go file' in u.reason and 'nothing was changed' in u.reason, u.reason
        assert 2 <= sum(x.startswith('WAITING: ') for x in lines) <= 4 and len(lines) <= 5, lines
        _untouched(W, lay)
        assert not glob.glob(os.path.join(W.leases, '*', 'holders', '*.json'))


def test_the_locks_are_free_during_the_wait():
    """The heavy-stage lock and the items' lock are free while the run waits, held from the go file to the end; a go that comes
    while one is held is refused, the other given back; the leases are held all the time, and a lost one ends the run."""
    import fcntl

    def free(p):
        with open(p, 'a') as f:
            try:
                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
                return True
            except BlockingIOError:
                return False
    from exopipe.phase3.lib.catalog import grouping_stage as GS
    from exopipe.phase3.lib.catalog import incremental_sublst as IS
    with World('go_locks') as W:
        lay = W.build()
        heavy = _w(os.path.join(W.fp, 'sublst_heavy.lock'), '')
        items = _w(os.path.join(GS.sublst_dir(), IS.NIGHT_LOCK), '')
        plan = _plan(W)
        rid, held, at = [], [], []

        def on(line):
            at.append((line.split(':')[0], free(heavy), free(items), len(glob.glob(os.path.join(W.leases, '*', 'holders', '*.json')))))
            if line.startswith('READY: '):
                rid.append(_run_id(line))
                held.append(open(items, 'a'))
                fcntl.flock(held[0], fcntl.LOCK_EX)
            elif held:
                held.pop().close()
            _go(W, rid[0])
        with _patch((GS, 'recorded_inputs', lambda d, S: (None, []))):        # a grouping directory with the lock file alone
            run, u = _promote(W, plan, None, on)
        assert u.status == 'done', (u.status, u.reason)
        n = len(SW.cells()) * 2
        assert at == [('READY', True, True, n), ('GO REFUSED', True, False, n), ('GO', False, False, n)], at
        assert free(heavy) and free(items)
    with World('go_lease') as W:
        lay = W.build()
        plan = _plan(W)

        def on(line):
            if line.startswith('READY: '):
                os.unlink(sorted(glob.glob(os.path.join(W.leases, '*', 'holders', '*.json')))[0])
                _go(W, _run_id(line))
        run, u = _promote(W, plan, None, on)
        assert u.status == 'refused' and '1 cell lease(s) of this run are gone' in u.reason, u.reason
        _untouched(W, lay)


def test_a_change_during_the_wait():
    """A file added to a cell, a link into a cell from outside the known trees, and an input of the search written during the wait
    refuse after the go, before the first change; a night directory that a per-hour item adds with links into a cell is in the
    census that the promotion works on."""
    def cell(W, lay):
        _w(os.path.join(lay['R'], f'19h_{BAND}_I', 'added.csv'))

    def link(W, lay):
        os.symlink(os.path.join(lay['P'], f'19h_{BAND}_V', 'v110_out'), os.path.join(W.tr, 'stray'))

    def source(W, lay):
        rec = json.load(open(sorted(glob.glob(os.path.join(lay['RREC'], '*19h*_I.json')))[0]))
        p = [x for x in SW._judged_inputs(rec) if os.path.isfile(x)][0]
        with open(p, 'ab') as f:
            f.write(b'x')
    for do, text in ((cell, 'added.csv: new since the plan'), (link, 'link(s) of the census have no fate'),
                     (source, 'is not complete by its own ledgers')):
        with World(f'go_{do.__name__}') as W:
            lay = W.build()
            plan = _plan(W)
            run, u = _promote(W, plan, None, lambda x: (do(W, lay), _go(W, _run_id(x))) if x.startswith('READY: ') else None)
            assert u.status == 'refused' and text in u.reason, (do.__name__, u.status, u.reason)
            _untouched(W, lay)
    with World('go_night') as W:
        lay = W.build()
        plan = _plan(W)
        nd = SW.night_dir('19h', '2026-12-28')
        new = os.path.join(nd, 'v110_products', f'19h_{BAND}')

        def night(x):
            if x.startswith('READY: '):
                os.makedirs(os.path.dirname(new))
                os.symlink(os.path.join(lay['P'], f'19h_{BAND}_V', 'v110_out'), new)
                _go(W, _run_id(x))
        run, u = _promote(W, plan, None, night)
        assert u.status == 'done', (u.status, u.reason)
        assert os.readlink(new) == os.path.join(lay['Q'], f'19h_{BAND}_V', 'v110_out'), os.readlink(new)


def test_listings():
    """One full check with the stat per tree and run; the census and the check at the move ask for names only; each recorded input is
    fingerprinted once per run; manifest_links.csv is read three times (twice at the start, once after the moves), not per tree."""
    with World('listings') as W:
        lay = W.build()
        plan = _plan(W)
        stat, reads, prints, read = [], [], [], []
        walk, rd, fp, md5 = SW.walk, SW.read_csv, record.fingerprint, SW.md5_file
        aside = [os.path.join(o, x[0]) for o, _n in SW.aside_dirs(lay) for x in walk(o) if x[1] == 'file']

        def w(root, stat_=True, **k):
            st = k.get('stat', stat_)
            if st:
                stat.append(root)
            return walk(root, stat=st)

        def f(p, *a, **k):
            prints.append(p)
            return fp(p, *a, **k)
        with _patch((SW, 'walk', w), (SW, 'read_csv', lambda p: reads.append(os.path.basename(p)) or rd(p)),
                    (record, 'fingerprint', f), (SW, 'md5_file', lambda p: read.append(p) or md5(p))):
            run, u = _promote(W, plan)
        assert u.status == 'done', (u.status, u.reason)
        want = [os.path.join(lay[k], c) for k in ('P', 'R') for c in SW.cells()] + [o for o, _n in SW.cat_dirs(lay)]
        night = [o for o, _n in SW.aside_dirs(lay)]
        assert sorted(stat) == sorted(want + night * 2), (sorted(stat), want)         # a night set aside: read before the go, listed after
        n_read = [sum(p == f for p in read) for f in aside]
        assert aside and set(n_read) == {1}, n_read
        assert reads.count('manifest_links.csv') <= 3, reads
        ins = [p for p in prints if '/tenmin_root_x2/' in p]
        assert len(ins) == len(set(ins)) > 0, (len(ins), len(set(ins)))
        # the listing by name finds what the full listing finds, with any number of threads
        for n in (1, 6):
            a = [(r, x[0], x[3]) for r in (W.fp, W.tr, lay['Q']) for x in walk(r) if x[1] == 'link']
            assert SW.links_under([W.fp, W.tr, lay['Q']], n) == a and a, n
        assert [x[:2] + x[3:] for x in walk(W.tr)] == [x[:2] + x[3:] for x in walk(W.tr, stat=False)]
        assert all(x[2] is None for x in walk(W.tr, stat=False))
    # the first failure of parallel work is raised and what has not started is not started
    ran = []

    def one(k):
        ran.append(k)
        if k == 0:
            raise Refusal('the first')
        time.sleep(0.02)
    _refused(lambda: SW.in_parallel(one, range(200), 2), 'the first')
    assert len(ran) < 50, len(ran)
    assert SW.in_parallel(lambda k: k * k, range(50), 6) == [k * k for k in range(50)]
    # a root reached through a link is no root inside another
    with World('within') as W:
        os.makedirs(os.path.join(W.d, 'a', 'x', 'y'))
        os.symlink(os.path.join(W.d, 'a', 'x'), os.path.join(W.d, 'a', 'ln'))
        a = os.path.join(W.d, 'a')
        assert SW._within(os.path.join(a, 'x', 'y'), a) and not SW._within(os.path.join(a, 'ln', 'y'), a) and not SW._within(a, a)


def _stopped(W, what, nth):
    """A promotion stopped (KeyboardInterrupt) at the ``nth`` _move_tree of ``what``, before that move."""
    real = SW._move_tree
    calls = []

    def stop(old, new, w, *a, **k):
        if w == what:
            calls.append(old)
            if len(calls) == nth:
                raise KeyboardInterrupt('stopped')
        return real(old, new, w, *a, **k)
    SW._move_tree = stop
    try:
        try:
            _promote(W, _plan(W))
            raise AssertionError('not stopped')
        except KeyboardInterrupt:
            pass
    finally:
        SW._move_tree = real


def _resumed(W, lay):
    run, u = _run(SW.STAGE_APPLY, W.lus, os.path.join(W.d, 'scratch', 'plan'))
    assert u.status == 'done', (u.status, u.reason)
    assert all(t['passed'] for t in u.tests) and u.tests, u.tests
    man = list(csv.DictReader(open(os.path.join(lay['QRUN'], 'manifest_cells.csv'))))
    per = {}
    for r in man:
        k = (r['reason'].split(':')[0], r['path_before'])
        per[k] = per.get(k, 0) + 1
    assert set(per.values()) == {1}, 'one manifest row per moved entry'
    assert {r['cell'] for r in man} == set(SW.cells())
    up = os.path.join(lay['Q'], f'19h_{BAND}_I', 'up.csv')
    assert os.readlink(up) == os.path.join(lay['Q'], f'19h_{BAND}_V', 'v110_out', 'profile.csv'), os.readlink(up)
    for c in SW.cells():
        assert open(os.path.join(lay['P'], c, 'v110_out', 'profile.csv')).read() == f'new profile {c}'


def test_resume():
    # stopped in step D between a cell's quarantine and its research cell's promotion: the catalogue directories are in
    # the quarantine with links into production cells not yet moved (the first census holds them at their old place)
    with World('resume') as W:
        lay = W.build()
        _stopped(W, 'the research cell', 2)
        st, bad = SW.cell_states(lay)
        assert not bad and sorted(st.values()) == ['initial', 'initial', 'promoted', 'quarantined'], st
        _resumed(W, lay)
    # stopped after the first cell's escaping relative link was made absolute, before the cell moved: the pre-check
    # compares that link by the target it had in the plan
    with World('resume2') as W:
        lay = W.build()
        _stopped(W, 'the production cell', 1)
        assert os.path.isabs(os.readlink(os.path.join(lay['P'], f'19h_{BAND}_I', 'up.csv')))
        assert sorted(SW.cell_states(lay)[0].values()) == ['initial'] * 4
        _resumed(W, lay)


def _stopped_at_write(W, plan, name, nth, how):
    """A promotion stopped at the ``nth`` write of the manifest ``name``: 'before' it, 'after' it, or in it ('cut': its last
    line without its end). False when the promotion ends before that write."""
    real, calls = SW.write_csv, []

    def stop(path, *a, **k):
        if os.path.basename(path) != name:
            return real(path, *a, **k)
        calls.append(path)
        if len(calls) < nth:
            return real(path, *a, **k)
        if how != 'before':
            real(path, *a, **k)
        if how == 'cut':
            os.truncate(path, os.path.getsize(path) - 7)
        raise KeyboardInterrupt('stopped')
    SW.write_csv = stop
    try:
        run, u = _promote(W, plan)
        assert u.status == 'done', (name, nth, u.status, u.reason)
        return False
    except KeyboardInterrupt:
        return True
    finally:
        SW.write_csv = real


def test_resume_at_every_manifest_write():
    """A promotion stopped before, in or after any one write of its manifests: the second run finishes it, every moved
    entry, re-pointed link, copied night link and quarantined record has exactly one row, and the audit reads the quarantine
    back."""
    n = {}
    for name in SW.APPENDED + ('completeness.csv', 'census_before.csv'):
        for what in ((name, k, h) for k in range(1, 100) for h in ('before', 'after', 'cut')):
            nth, how = what[1:]
            if how == 'cut' and name not in SW.APPENDED:        # written whole, through a temporary name
                continue
            with World('write_{}_{}_{}'.format(name[:-4], nth, how)) as W:
                lay = W.build()
                # a link into the night set aside; one from the later cell of a pair into the earlier (up.csv: the reverse)
                os.symlink(os.path.join(SW.night_dir('23h', '2026-12-09'), 'own.csv'),
                           os.path.join(W.fp, 'sublst_pages', 'p', 'n09.csv'))
                os.symlink(f'../19h_{BAND}_I/v110_out/profile.csv', os.path.join(lay['P'], f'19h_{BAND}_V', 'down.csv'))
                plan = _plan(W)
                stopped = _stopped_at_write(W, plan, name, nth, how)
                if stopped:
                    n[name] = n.get(name, 0) + 1
                    run, u = _run(SW.STAGE_APPLY, W.lus, plan)
                    assert u.status == 'done' and all(t['passed'] for t in u.tests), (what, u.status, u.reason, u.tests)
                _all_recorded(W, lay, plan, what)
            if not stopped:
                break
    assert len(n) == 8 and min(n.values()) >= 2, n
    assert (n['manifest_cells.csv'], n['manifest_nightcopy.csv'], n['manifest_records.csv']) == (3 * 8, 3 * 6, 3 * 8), n


def _stopped_at_link_change(W, plan, nth, when):
    """A promotion stopped 'before' or 'after' the ``nth`` rename that puts a link in its place (_repoint's os.replace and the
    two os.rename of a directory's copy), as a kill leaves it. The two names of that rename, or None when it ends before."""
    real, hit, n = {k: getattr(os, k) for k in ('replace', 'rename')}, [], [0]

    def wrap(name):
        def f(a, b, *x, **k):
            if not ('.switch.' in str(a) or str(a).endswith('.switch_copy') or str(b).endswith('.switch_link')):
                return real[name](a, b, *x, **k)
            n[0] += 1
            if n[0] == nth and when == 'after':
                real[name](a, b, *x, **k)
            if n[0] == nth:
                hit.append((str(a), str(b)))
                raise KeyboardInterrupt('stopped')
            return real[name](a, b, *x, **k)
        return f
    for k in real:
        setattr(os, k, wrap(k))
    try:
        run, u = _promote(W, plan)
        assert u.status == 'done', (nth, u.status, u.reason)
        return None
    except KeyboardInterrupt:
        return hit[0]
    finally:
        for k, v in real.items():
            setattr(os, k, v)


def test_resume_inside_every_link_change():
    """A promotion stopped inside any one link change: the next run finishes it and no temporary name is left; only a copy
    under .switch_copy asks for a look by hand, and the run after that finishes. A link of the same form that no manifest row
    records is not removed: it refuses."""
    seen = {'done': 0, 'by hand': 0}
    for what in ((k, h) for k in range(1, 100) for h in ('before', 'after')):
        with World('linkchange_{}_{}'.format(*what)) as W:
            lay = W.build()
            os.symlink(os.path.join(SW.night_dir('23h', '2026-12-09'), 'own.csv'),
                       os.path.join(W.fp, 'sublst_pages', 'p', 'n09.csv'))
            os.symlink(f'../19h_{BAND}_I/v110_out/profile.csv', os.path.join(lay['P'], f'19h_{BAND}_V', 'down.csv'))
            plan = _plan(W)
            at = _stopped_at_link_change(W, plan, *what)
            if at is None:
                break
            run, u = _run(SW.STAGE_APPLY, W.lus, plan)
            if u.status != 'done':
                assert '.switch_copy exists: an interrupted copy' in u.reason and '.switch.' not in at[0], (what, at, u.reason)
                os.rename(re.search(r'(/\S+\.switch_copy) exists', u.reason).group(1), os.path.join(W.d, 'half'))
                run, u = _run(SW.STAGE_APPLY, W.lus, plan)
                seen['by hand'] += 1
            assert u.status == 'done' and all(t['passed'] for t in u.tests), (what, at, u.status, u.reason)
            seen['done'] += 1
            left = [os.path.join(d, r[0]) for d in (lay['P'], lay['Q'], lay['NIGHTS'], W.fp, W.tr) for r in SW.walk(d)
                    if re.search(r'\.switch(\.[0-9]+\.tmp|_link|_copy)$', r[0])]
            assert not left, (what, at, left)
            _all_recorded(W, lay, plan, what)
    assert seen['done'] >= 30 and seen['by hand'] >= 6, seen
    with World('linkchange_foreign') as W:
        lay = W.build()
        plan = _plan(W)
        _stopped(W, 'the production cell', 1)
        p = os.path.join(lay['P'], f'19h_{BAND}_I', '.up.csv.switch.1.tmp')
        os.symlink('/elsewhere', p)
        run, u = _run(SW.STAGE_APPLY, W.lus, os.path.join(W.d, 'scratch', 'plan'))
        assert u.status == 'refused' and 'new since the plan' in u.reason and os.path.islink(p), (u.status, u.reason)


def test_a_night_copy_without_its_row_is_read_back():
    """A night copy that took its link's place in a run stopped before its row: a second run refuses it unless it holds the
    entries and bytes of its source; with the change undone, it finishes."""
    cases = (
        ('bytes of a file', 1, 'search.log', lambda p: _w(p, 'changed'), 'the before-manifest'),
        ('file gone', 1, 'search.log', os.unlink, 'is gone and no copy stands in its place'),
        ('bytes in a directory', 2, 'v110_products', lambda p: _w(os.path.join(p, f'23h_{BAND}', 'profile.csv'), 'changed'),
         'the before-manifest'),
        ('another entry', 2, 'v110_products', lambda p: _w(os.path.join(p, f'23h_{BAND}', 'more.csv')),
         'does not hold the entries of'),
        ('an entry less', 2, 'v110_products', lambda p: os.unlink(os.path.join(p, f'23h_{BAND}', 'profile.csv')),
         'does not hold the entries of'))
    for k, (what, nth, name, change, text) in enumerate(cases):
        with World(f'read_back_{k}') as W:
            lay = W.build()
            plan = _plan(W)
            assert _stopped_at_write(W, plan, 'manifest_nightcopy.csv', nth, 'before'), what
            p = os.path.join(SW.night_dir('23h', '2026-12-08'), name)
            assert os.path.exists(p) and not os.path.islink(p if nth == 1 else os.path.join(p, f'23h_{BAND}')), what
            keep = os.path.join(W.d, 'keep')
            (shutil.copytree if os.path.isdir(p) else shutil.copy2)(p, keep)
            change(p)
            run, u = _run(SW.STAGE_APPLY, W.lus, plan)
            assert u.status == 'refused' and text in u.reason, (what, u.status, u.reason)
            assert os.path.isdir(os.path.join(lay['P'], f'19h_{BAND}_I')) and not os.path.exists(lay['CATQ']), what
            if os.path.lexists(p):
                os.rename(p, os.path.join(W.d, 'changed'))
            os.rename(keep, p)
            run, u = _run(SW.STAGE_APPLY, W.lus, plan)
            assert u.status == 'done', (what, u.status, u.reason)
            how = [r['how'] for r in SW.read_csv(os.path.join(lay['QRUN'], 'manifest_nightcopy.csv'))]
            assert len(how) == 6 and how[nth - 1] == 'read back' and how.count('read back') == 1, (what, how)
    # stopped inside a copy: refused until the half copy is moved aside, the link unchanged
    from exopipe.phase3.core import placement
    with World('half_copy') as W:
        W.build()
        plan, real = _plan(W), placement.copy_verified

        def stop(*a, **k):
            raise KeyboardInterrupt('stopped')
        placement.copy_verified = stop
        try:
            _promote(W, plan)
            raise AssertionError('not stopped')
        except KeyboardInterrupt:
            pass
        finally:
            placement.copy_verified = real
        nd = SW.night_dir('23h', '2026-12-08')
        _w(os.path.join(nd, '.search.log.switch_copy'), 'half')
        run, u = _run(SW.STAGE_APPLY, W.lus, plan)
        assert u.status == 'refused' and 'an interrupted copy' in u.reason, (u.status, u.reason)
        assert os.path.islink(os.path.join(nd, 'search.log'))
        os.rename(os.path.join(nd, '.search.log.switch_copy'), os.path.join(W.d, 'half'))
        run, u = _run(SW.STAGE_APPLY, W.lus, plan)
        assert u.status == 'done', (u.status, u.reason)


def test_a_night_to_set_aside_at_neither_place_refuses():
    with World('aside_gone') as W:
        lay = W.build()
        plan = _plan(W)
        assert _stopped_at_write(W, plan, 'manifest_nights_aside.csv', 1, 'before')
        (o, new), = SW.aside_dirs(lay)
        assert os.path.isdir(new) and not os.path.lexists(o)
        os.rename(new, new + '.gone')
        run, u = _run(SW.STAGE_APPLY, W.lus, plan)
        assert u.status == 'refused' and f'{o} to set aside is absent and not at {new}' in u.reason, (u.status, u.reason)
        assert os.path.isdir(os.path.join(lay['P'], f'19h_{BAND}_I')) and not os.path.exists(lay['CATQ'])
        os.rename(new + '.gone', new)
        run, u = _run(SW.STAGE_APPLY, W.lus, plan)
        assert u.status == 'done', (u.status, u.reason)


def _all_recorded(W, lay, plan, what):
    Q = lay['QRUN']
    assert not [m for m in SW.MANIFESTS if not os.path.exists(os.path.join(Q, m))], what
    copies = SW.read_csv(os.path.join(Q, 'manifest_nightcopy.csv'))
    assert len(copies) == len({r['link'] for r in copies}) == 6, (what, copies)
    want = [os.path.join(r['root'], r['rel']) for m in ('before_P.csv', 'before_R.csv', 'before_cat.csv')
            for r in SW.read_csv(os.path.join(plan, m))]
    have = [r['path_before'] for m in ('manifest_cells.csv', 'manifest_catalog.csv') for r in SW.read_csv(os.path.join(Q, m))]
    assert len(want) == len(set(want)) and sorted(want) == sorted(have), (what, len(want), len(have))
    assert len(SW.read_csv(os.path.join(Q, 'manifest_nights_aside.csv'))) == 1, what
    links = SW.read_csv(os.path.join(Q, 'manifest_links.csv'))
    census = [r for r in SW.read_csv(os.path.join(Q, 'census_before.csv')) if 'repoint' in r['fate']]
    assert sorted((r['into'], r['resolved_before']) for r in links if r['fate'] != 'absolutize') == \
        sorted((r['into'], r['resolved']) for r in census), (what, len(links), len(census))
    assert sum(r['fate'] == 'absolutize' for r in links) == 1, what       # up.csv; down.csv's target moved first
    for ln, text in ((os.path.join(W.fp, 'sublst_pages', 'p', 'n09.csv'), '2026-12-09'),
                     (os.path.join(lay['Q'], f'19h_{BAND}_V', 'down.csv'), f'old profile 19h_{BAND}_I'),
                     (os.path.join(lay['Q'], f'19h_{BAND}_I', 'up.csv'), f'old profile 19h_{BAND}_V')):
        assert open(ln).read() == text, (what, ln, os.readlink(ln))
    recs = SW.read_csv(os.path.join(Q, 'manifest_records.csv'))
    assert sorted(r['reason'].split(':')[0] for r in recs) == ['copied'] * 4 + ['quarantined'] * 4, what
    run, u = _run(SW.STAGE_AUDIT, os.path.join(W.d, 'scratch', 'audit'))
    assert u.status == 'done' and all(t['passed'] for t in u.tests), (what, u.status, u.reason, u.tests)
    # an entry of the quarantine without a manifest row fails the audit
    _w(os.path.join(lay['CATQ'], 'catalog_B', 'later.txt'))
    run, u = _run(SW.STAGE_AUDIT, os.path.join(W.d, 'scratch', 'audit2'))
    assert any(not t['passed'] and 'without a manifest row' in str(t) for t in u.tests), (what, u.tests)


def test_completeness():
    with World('complete') as W:
        lay = W.build()
        c19, c23 = f'19h_{BAND}_I', f'23h_{BAND}_V'

        def one(c):
            rec = json.load(open(os.path.join(lay['RREC'], f'sublst-B_{c}.json')))
            return SW.research_complete(c, rec, os.path.join(lay['R'], c), os.path.join(lay['R'], c),
                                        production_cell=os.path.join(lay['P'], c))

        ok, row = one(c23)
        assert ok and row['night_pass'] == 2 and row['added_nights'] == '2026-12-08', row
        ok, row = one(c19)
        assert ok and row['in_ledger'] == 2 and row['refused'] == 1 and row['by_log'] == 1, row

        def bad(c, words, **over):
            W.record(c, **over)
            ok, row = one(c)
            assert not ok and words in row['why'], (words, row['why'])
            W.record(c)
        bad(c19, 'not done', status='refused')
        bad(c19, 'not the research cell', meta=dict(published=dict(dir=os.path.join(lay['P'], c19))))
        bad(c19, 'not the envelope rule', meta=dict(engine=dict(env=dict(EXOPIPE3_SIZE_RULE='frames',
                                                                         P3_TENMIN_MIN_ELEVATION='25.0'))))
        bad(c19, 'elevation floor', meta=dict(engine=dict(env=dict(EXOPIPE3_SIZE_RULE='envelope',
                                                                   P3_TENMIN_MIN_ELEVATION='20.0'))))
        bad(c19, 'the record holds no input window', inputs={})
        # an unexplained window: the log's provenance line gone
        _w(os.path.join(lay['R'], c19, f'19h_{BAND}.log'), 'nothing\n')
        ok, row = one(c19)
        assert not ok and 'neither in the image ledger' in row['why'], row
        _w(os.path.join(lay['R'], c19, f'19h_{BAND}.log'), f"('{WINDOWS['19h'][3]}', 'not a constituent')\n")
        # a stray ledger window
        p = os.path.join(lay['R'], c19, 'transients', 'Run_SLST19B', 'v_deep_images.csv')
        with open(p, 'a') as f:
            f.write('x,I,2025-06-01T00,0,2\n')
        ok, row = one(c19)
        assert not ok and 'no recorded input' in row['why'], row
        _ledgers(os.path.dirname(p), 'I', WINDOWS['19h'][:2])
        # the size rule file
        _w(os.path.join(lay['R'], c19, 'transients', 'Run_SLST19B', 'size_rule.json'), json.dumps({'rule': 'frames'}))
        ok, row = one(c19)
        assert not ok and "size rule 'frames'" in row['why'], row
        # a cell searched under another product than its Stokes's present one: Stokes I's, for a V cell as searched on 12-17
        cv = c19[:-1] + 'V'
        assert c19.endswith('_I') and one(cv)[0], one(cv)
        for c, md5 in ((cv, PRODUCT('I')), (c19, PRODUCT('V')), (cv, None)):
            _w(os.path.join(lay['R'], c, 'transients', 'Run_SLST19B', 'size_rule.json'), json.dumps({'rule': 'envelope', 'md5': md5}))
            ok, row = one(c)
            assert not ok and 'search the cell again' in row['why'] and f'Stokes {c[-1]} is {PRODUCT(c[-1])}' in row['why'], row
            _w(os.path.join(lay['R'], c, 'transients', 'Run_SLST19B', 'size_rule.json'),
               json.dumps({'rule': 'envelope', 'md5': PRODUCT(c[-1])}))
        assert one(cv)[0] and one(c19)[0]
        # exclusion changed since the search
        W.excluded = {'2025-05-02'}
        ok, row = one(c19)
        assert not ok and 'data_decisions excludes now' in row['why'], row
        W.excluded = set()
        # a changed input at 19h (a night pass's table, but not at an allowed LST)
        fr = os.path.join(W.tree('19h'), 'frames.csv')
        _wcsv(fr, ['key', 'n'], [[k, 2] for k in WINDOWS['19h']])
        later = time.time() + 5
        os.utime(fr, (later, later))
        ok, row = one(c19)
        assert not ok and 'recorded input(s) differ now' in row['why'], row
        # an added window on a night not allowed (19h)
        W.record(c19)
        _fits(os.path.join(W.tree('19h'), 'subtracted', f'2025-07-01T00_I_sub_{BAND}.fits'))
        ok, row = one(c19)
        assert not ok and 'windows added to the tree after the search' in row['why'], row
        # 23h: frames.csv rewritten after the search without one of the record's windows
        fr = os.path.join(W.tree('23h'), 'frames.csv')
        _wcsv(fr, ['key', 'n'], [[k, 1] for k in sorted(WINDOWS['23h'][1:] + ADDED['23h'])])
        os.utime(fr, (later, later))
        ok, row = one(c23)
        assert not ok and 'no longer listed' in row['why'], row
        # 23h: frames.csv rewritten with a window of a night not allowed
        _wcsv(fr, ['key', 'n'], [[k, 1] for k in sorted(WINDOWS['23h'] + ADDED['23h'] + ['2026-12-11T00'])])
        os.utime(fr, (later, later))
        ok, row = one(c23)
        assert not ok and 'nights not allowed' in row['why'], row
        # 23h: a night pass's table rewritten BEFORE the search finished is a changed input
        _wcsv(fr, ['key', 'n'], [[k, 1] for k in sorted(WINDOWS['23h'] + ADDED['23h'])])
        os.utime(fr, (1e9, 1e9))
        ok, row = one(c23)
        assert not ok and 'recorded input(s) differ now' in row['why'], row
        # the plan refuses an incomplete research search, naming O3
        os.utime(fr, (later, later))
        W.record(c19, status='refused')
        _unit_refused(SW.STAGE_PLAN, os.path.join(W.d, 'scratch', 'p_incomplete'), None, 'not complete by its own ledgers',
                      'O3')


def test_what_vanishes_during_the_census():
    """2026-12-29: a deep search beside the promotion cleared its attempt directory between the listing of its parent and its own.
    What vanishes so outside the moved trees (a directory, one replaced by a file, a link) is left out and counted in the notes, in
    each of the three censuses; inside a moved tree, a census root itself, or any other error stops the run, nothing moved."""
    scan, readlink = os.scandir, os.readlink
    for what, place, passes in (('dir', 'out', True), ('file', 'out', True), ('link', 'out', True), ('dir', 'cell', False),
                                ('link', 'cell', False), ('root', 'out', False), ('denied', 'out', False), ('stale', 'out', False),
                                ('denied link', 'out', False)):
        with World('vanish_' + what.replace(' ', '_') + place) as W:
            lay = W.build()
            plan = _plan(W)
            cell = os.path.join(lay['R'], SW.cells()[0])
            up = cell if place == 'cell' else os.path.join(W.fp, 'p3s5_staging', 'attempts')
            d = os.path.join(up, 'vanishing')
            os.makedirs(up, exist_ok=True)
            hits, link = [], what.endswith('link')

            def sc(path='.'):
                if what == 'root' and path == W.tr and not hits:
                    hits.append(path)
                    raise FileNotFoundError(path)
                if what != 'root' and path == up and not os.path.lexists(d) and not (hits and place == 'cell'):
                    os.symlink('/nowhere', d) if link else os.makedirs(d)
                if path == d:
                    hits.append(path)
                    if what in ('denied', 'stale'):
                        raise OSError(errno.EACCES if what == 'denied' else errno.ESTALE, what, path)
                    shutil.rmtree(d)
                    if what == 'file':
                        open(d, 'w').close()
                return scan(path)

            def rl(path, *a, **k):
                if path == d:
                    hits.append(path)
                    if what == 'denied link':
                        raise PermissionError(errno.EACCES, what, path)
                    os.unlink(path)
                return readlink(path, *a, **k)
            with _patch((os, 'scandir', sc), (os, 'readlink', rl)):
                try:
                    u, err = _promote(W, plan)[1], None
                except OSError as e:
                    u, err = None, e
            assert hits, (what, place)
            if what == 'file':
                assert os.path.isfile(d)
            if passes:
                assert err is None and u.status == 'done', (what, err, u and u.reason)
                notes = [str(n) for n in u.notes if 'vanished while it was read' in str(n)]
                assert len(notes) == (1 if what == 'file' else 3) and all('; 1 dir' in n and d in n for n in notes), (what, u.notes)
            else:
                assert err is not None or u.status != 'done', (what, place)
                assert 'denied' not in what or isinstance(err, PermissionError) or 'denied' in u.reason, (what, err, u and u.reason)
                assert os.path.isdir(cell) and not os.path.exists(os.path.join(lay['Q'], SW.cells()[0])), what
                assert not os.path.exists(os.path.join(lay['QRUN'], 'manifest_cells.csv')), what


def test_sealed_page_versions_in_the_census():
    """2026-12-29: 760 kept page versions of about 2,700 directories each. Of a sealed version that is not served the census
    reads the links its manifest names, each on the disk, and the directories that change after a seal; it finds what the full
    listing finds. The served version, an unsealed one and one whose manifest is not its record's are listed whole."""
    from exopipe.phase3.lib.serve import versions
    with World('sealed') as W, _patch((versions, '_guard', lambda path, what: None)):
        lay = W.build()
        cell = os.path.join(lay['P'], SW.cells()[0])
        inner = os.path.join(cell, next(x[0] for x in SW.walk(cell) if x[1] == 'file'))
        U = os.path.join(W.tr, 'Run_SLST02B')
        assert not os.path.lexists(U)
        vs = []
        for n in range(4):
            v = versions.begin(U)
            for d in ('candidates/a/b', 'page_index', 'judgements_I'):
                os.makedirs(os.path.join(v.run, d))
            _w(os.path.join(v.run, 'candidates/a/cut.png'), 'x')
            os.symlink(cell, os.path.join(v.run, 'top'))
            os.symlink(inner, os.path.join(v.run, 'candidates/a/b/deep'))
            if n != 2:
                versions.seal(v)
            if n == 3:
                versions.switch(U, v)
            vs.append(v)
        os.symlink(cell, os.path.join(vs[0].run, 'page_index/later'))       # made after the seal, in a directory that changes then
        os.unlink(os.path.join(vs[0].run, 'candidates/a/b/deep'))            # re-pointed after the seal: its target is the disk's
        os.symlink('/elsewhere', os.path.join(vs[0].run, 'candidates/a/b/deep'))
        with open(vs[1].path('MANIFEST.tsv')) as f:
            text = f.read()
        _w(vs[1].path('MANIFEST.tsv'), text.replace('l\ttop\t', 'l\ttoq\t'))      # one byte
        full, opened, seen, scan = SW.links_under([W.tr], 2), [], {}, os.scandir
        with _patch((os, 'scandir', lambda p='.': opened.append(p) or scan(p))):
            some = SW.links_under([W.tr], 2, gone=[], versions=seen)
        assert some == full and seen == {v.run: n == 0 for n, v in enumerate(vs)}, (seen, [x for x in full if x not in some])
        assert sum('Run_SLST02B.versions' in x[1] for x in full) == 9 and ('/elsewhere' in [x[2] for x in some])
        assert [n for n, v in enumerate(vs) if v.run + '/candidates' in opened] == [1, 2, 3], opened
        # production's roots, the 10-minute trees: every row that the whole transients root gives, each link once
        rows = SW.census(lay, workers=2, versions={})
        assert PROD_CENSUS_ROOTS[-2:] == ('{sublst_root}/compare_*', '{sublst_root}/forced_*'), PROD_CENSUS_ROOTS
        with _patch((CFG.search_sublst, 'SWITCH_CENSUS_ROOTS', PROD_CENSUS_ROOTS[:-2])):
            roots = SW.census_roots(lay)
            assert U not in roots and U + '.versions' in roots and W.tr not in roots, roots
            assert SW.census(lay, workers=2, versions={}) == rows and len({r['link'] for r in rows}) == len(rows) > 6
        run, u = _promote(W, _plan(W))
        assert u.status == 'done', (u.status, u.reason)
        notes = [n for n in u.notes if '; page versions: 1 by their manifests, 3 listed in full' in str(n)]
        assert len(notes) == 3, u.notes
        assert {r['link'] for r in SW.read_csv(os.path.join(lay['QRUN'], 'manifest_links.csv'))} >= {
            os.path.join(v.run, 'top') for v in vs}
        # the known gap: a link added after the seal where nothing changes then; one that is gone is counted
        os.symlink('/new', os.path.join(vs[0].run, 'candidates/a/added'))
        os.unlink(os.path.join(vs[0].run, 'candidates/a/b/deep'))
        gone = []
        some = SW.links_under([W.tr], 2, gone=gone, versions={})
        assert [x[2] for x in SW.links_under([W.tr], 2) if x not in some] == ['/new'], 'the known gap is another'
        assert gone == [os.path.join(vs[0].run, 'candidates/a/b/deep')], gone


def test_production_census_roots():
    """Production's roots under the transients root, the 10-minute trees: a link in one of them is found, a tree of another tier is
    named as not listed, a pattern that matches nothing, or only links, refuses."""
    with World('census_roots') as W, _patch((CFG.search_sublst, 'SWITCH_CENSUS_ROOTS', PROD_CENSUS_ROOTS[:-2])):
        lay = W.build()
        cell = os.path.join(lay['P'], SW.cells()[0])
        other = os.path.join(W.tr, 'Run_P3S3', 'candidates', 'x', 'planted')
        for d in ('Run_SLST07B.versions/v/x', 'deep_omission_sublst_x'):
            os.makedirs(os.path.join(W.tr, d), exist_ok=True)
        assert not SW.census_not_listed(lay), SW.census_not_listed(lay)
        rows = SW.census(lay, workers=2)
        planted = [os.path.join(W.tr, d, 'planted') for d in ('Run_SLSTB.prev_x/candidates/I/c', 'deep_omission_sublst_x/a/b')]
        for p in planted + [other]:
            os.makedirs(os.path.dirname(p))
            os.symlink(cell, p)
        now = SW.census(lay, workers=2)
        assert sorted(r['link'] for r in now if r not in rows) == sorted(planted) and len(now) == len(rows) + 2
        assert SW.census_not_listed(lay) == [os.path.join(W.tr, 'Run_P3S3')]
        os.unlink(planted[1])                                   # no tree of SWITCH_LINK_FATES here: it would refuse the plan
        run, u = _promote(W, _plan(W))
        assert u.status == 'done', (u.status, u.reason)
        said = f'; NOT listed under {W.tr}: 1 tree(s) of other tiers: Run_P3S3'
        assert sum(said in str(n) for n in u.notes) == 3, u.notes
        assert [r['tree'] for r in SW.read_csv(os.path.join(lay['QRUN'], 'census_not_listed.csv'))] == [os.path.join(W.tr, 'Run_P3S3')]
        with open(os.path.join(lay['QRUN'], SW.SUMMARY)) as f:
            assert 'census_not_listed.csv' in json.load(f)['files']
        os.symlink('/nowhere', os.path.join(W.tr, 'only_a_link'))
        for pat in ('{transients_root}/no_such_*', '{transients_root}/only_a_*'):
            with _patch((CFG.search_sublst, 'SWITCH_CENSUS_ROOTS', PROD_CENSUS_ROOTS[:-2] + (pat,))):
                try:
                    SW.census(lay, workers=2)
                except Refusal as e:
                    assert 'does not exist on' in str(e), e
                else:
                    raise AssertionError(f'{pat}: no refusal')


def test_no_catalog():
    """A unit without a master_catalog.csv is 'searched, 0 kept' only when its own ledgers prove it."""
    with World('nocat') as W:
        lay = W.build()
        c, wins = ZERO_CELL, WINDOWS['23h'][:2]
        rd, pd = (os.path.join(lay[k], c, 'transients', 'Run_SLST23B') for k in ('R', 'P'))
        rec = json.load(open(os.path.join(lay['RREC'], f'sublst-B_{c}.json')))

        def one(cell=c):
            r = rec if cell == c else json.load(open(os.path.join(lay['RREC'], f'sublst-B_{cell}.json')))
            return SW.research_complete(cell, r, os.path.join(lay['R'], cell), os.path.join(lay['R'], cell),
                                        production_cell=os.path.join(lay['P'], cell))
        assert not os.path.exists(os.path.join(rd, 'master_catalog.csv'))
        ok, row = one()
        assert ok and row['catalog'] == SW.CATALOG_ZERO, row
        ok, row = one(f'19h_{BAND}_I')
        assert ok and row['catalog'] == SW.CATALOG_PRESENT, row
        assert SW.zero_note(SW.completeness(lay, SW.cell_states(lay)[0])).endswith(f'1 unit(s) searched with no detection '
                                                                                 f'kept (no catalog file): {c}')

        # the plan's content test: a unit whose completeness row names neither a catalog nor a zero result, whatever else
        # the plan says (its sha256 of the table is the changed table's)
        from exopipe.phase3.lib.search import tests_sublst as TL
        pj = os.path.join(_plan(W), SW.PLAN)
        assert TL.switch_plan_complete(pj, cells=4)[0] is True
        p = json.load(open(pj))
        comp = p['files']['completeness.csv']
        rows = list(csv.DictReader(open(comp['path'])))
        for r in rows:
            r['catalog'] = '' if r['cell'] == c else r['catalog']
        _wcsv(comp['path'], list(rows[0]), [list(r.values()) for r in rows])
        comp['sha256'] = TL._sha256(comp['path'])
        _w(pj, json.dumps(p))
        ok, _n, why = TL.switch_plan_complete(pj, cells=4)
        assert not ok and why == f"completeness: 1 unit(s) neither with a catalog nor a zero result, e.g. {[c]}", why

        def no(words):
            ok, row = one()
            assert not ok and row['catalog'] == SW.CATALOG_MISSING and words in row['why'], (words, row)
            _ledgers(rd, 'V', wins)
            _ledgers(pd, 'V', wins)
            assert one()[0]
        # the image list: a window that kept a detection; an empty number; no window; a window twice; no n_final column
        _ledgers(rd, 'V', wins, n_final=1)
        no('n_final other than 0')
        _ledgers(rd, 'V', wins, n_final='')
        no('n_final other than 0')
        _ledgers(rd, 'V', wins, images=[])
        no('the image list has no window')
        _ledgers(rd, 'V', wins, images=[['x', 'V', w, 0, 2] for w in wins + wins[:1]])
        no('listed more than once')
        _wcsv(os.path.join(rd, 'v_deep_images.csv'), ['stokes', 'date', 'n_raw_floor'], [['V', w, 2] for w in wins])
        no("has no column ['n_final']")
        # another set of windows than the production cell's, in either direction (the counts equal in the third case)
        _ledgers(pd, 'V', wins + ['2025-05-09T00'])
        no("only in the production cell ['2025-05-09T00']")
        _ledgers(pd, 'V', wins[:1])
        no(f"only here ['{wins[1]}']")
        _ledgers(pd, 'V', wins[:1] + ['2025-05-09T00'])
        no("only in the production cell ['2025-05-09T00']")
        # ... unless data_decisions excludes that night
        _ledgers(pd, 'V', wins + ['2025-05-09T00'])
        W.excluded = {'2025-05-09'}
        ok, row = one()
        assert ok and row['catalog'] == SW.CATALOG_ZERO, row
        W.excluded = set()
        _ledgers(pd, 'V', wins)
        # the detection ledger: a kept detection; cut short; a window more; gone
        _ledgers(rd, 'V', wins, final=1)
        no('final other than 0')
        _ledgers(rd, 'V', wins, rows=1)
        no('does not hold the image list')
        _ledgers(rd, 'V', wins + ['2025-05-09T00'], images=[['x', 'V', w, 0, 2] for w in wins])
        no("1 window(s) not in the list")
        os.unlink(os.path.join(rd, 'v_deep_ledger.csv'))
        no('a ledger cannot be read')
        # no production cell to compare with
        os.unlink(os.path.join(pd, 'v_deep_images.csv'))
        no('a ledger cannot be read')
        # the plan refuses a cell with no catalog that is no zero result
        os.unlink(os.path.join(lay['R'], f'19h_{BAND}_V', 'transients', 'Run_SLST19B', 'master_catalog.csv'))
        _ledgers(os.path.join(lay['R'], f'19h_{BAND}_V', 'transients', 'Run_SLST19B'), 'V', WINDOWS['19h'][:2], final=1)
        _unit_refused(SW.STAGE_PLAN, os.path.join(W.d, 'scratch', 'p_nocat'), None, 'not complete by its own ledgers',
                      f'19h_{BAND}_V', 'no master_catalog.csv')


def test_refusals():
    with World('refuse') as W:
        lay = W.build()
        sc = os.path.join(W.d, 'scratch')
        # the plan's --out: never under a production root or the research root
        _unit_refused_or_raised(lambda: _run(SW.STAGE_PLAN, os.path.join(W.tr, 'plan')), 'under the production root')
        _unit_refused_or_raised(lambda: _run(SW.STAGE_PLAN, os.path.join(W.res, 'plan')), 'never under a production root or the research root')
        # an unclassified link (outside every tree of SWITCH_LINK_FATES) and a link into a research cell
        bad = os.path.join(W.fp, 'other', 'x')
        os.makedirs(os.path.dirname(bad))
        os.symlink(os.path.join(lay['P'], f'19h_{BAND}_I', 'v110_out'), bad)
        r = _unit_refused(SW.STAGE_PLAN, os.path.join(sc, 'p1'), None, 'have no fate', bad)
        assert os.path.exists(os.path.join(sc, 'p1', 'census.csv')), 'the census is written before the refusal'
        os.unlink(bad)
        os.symlink(os.path.join(lay['R'], f'19h_{BAND}_I', 'v110_out'), bad)
        _unit_refused(SW.STAGE_PLAN, os.path.join(sc, 'p2'), None, 'into a research cell from outside')
        os.unlink(bad)
        ab = os.path.join(lay['R'], f'19h_{BAND}_I', 'abs.png')
        os.symlink(os.path.join(lay['R'], f'19h_{BAND}_I', 'v110_out', 'cut.png'), ab)
        _unit_refused(SW.STAGE_PLAN, os.path.join(sc, 'p3'), None, 'absolute or leaves the cell')
        os.unlink(ab)
        # a census root that does not exist
        with _patch((CFG.search_sublst, 'SWITCH_CENSUS_ROOTS', ('{transients_root}/nothing_here',))):
            _unit_refused(SW.STAGE_PLAN, os.path.join(sc, 'p4'), None, 'does not exist on')
        plan = _plan(W, 'p_ok')
        # promote: --out must be SUBLST_ROOT itself; the key must open the roots; --promote-plan needed
        W.allow()
        _unit_refused_or_raised(lambda: _run(SW.STAGE_APPLY, os.path.join(W.d, 'scratch', 'x'), plan),
                                'is not paths.SUBLST_ROOT')
        _unit_refused_or_raised(lambda: _run(SW.STAGE_APPLY, W.lus, None), 'needs --promote-plan')
        CFG.allow_key = None
        _unit_refused_or_raised(lambda: _run(SW.STAGE_APPLY, W.lus, plan), 'paths.PRODUCTION_WRITES')
        W.allow()
        # no STOP file
        _unit_refused(SW.STAGE_APPLY, W.lus, plan, 'STOP file')
        _w(W.stop, 'stop')
        # a legacy writer running on this node
        script = _w(os.path.join(W.d, f'{WRITER}_1.sh'), 'sleep 30\n')
        pr = subprocess.Popen(['bash', script])
        try:
            time.sleep(0.3)
            _unit_refused(SW.STAGE_APPLY, W.lus, plan, 'legacy writer')
        finally:
            pr.kill()
            pr.wait()
        # a live holder of a cell lease
        from exopipe.phase3.lib.search import tier_sublst as TS
        key = __import__('hashlib').md5(os.path.realpath(os.path.join(lay['P'], f'23h_{BAND}_V')).encode()).hexdigest()[:10]
        L = TS.Lease(W.leases, f'search_sublst-cell-23h_{BAND}_V-{key}', 'node-memory', info={'unit': 'a search'})
        assert L.try_acquire()[0]
        try:
            _unit_refused(SW.STAGE_APPLY, W.lus, plan, 'has a live holder', 'O4')
        finally:
            L.release()
        assert not any(os.listdir(os.path.join(W.leases, n, 'holders')) for n in os.listdir(W.leases)
                       if os.path.isdir(os.path.join(W.leases, n, 'holders'))), 'every lease released'
        # a changed plan file
        bp = os.path.join(plan, 'before_P.csv')
        keep = open(bp).read()
        _w(bp, keep + '\n')
        _unit_refused_or_raised(lambda: _run(SW.STAGE_APPLY, W.lus, plan), 'changed since the plan')
        _w(bp, keep)
        # too little space
        with _patch((CFG.search_sublst, 'SWITCH_MIN_FREE_TB', 1e9)):
            _unit_refused(SW.STAGE_APPLY, W.lus, plan, 'SWITCH_MIN_FREE_TB')
        # a tree changed since the plan (nothing moved: the cell is checked before its move)
        _w(os.path.join(lay['P'], f'19h_{BAND}_I', 'v110_out', 'new.png'), 'new')
        _unit_refused(SW.STAGE_APPLY, W.lus, plan, 'differs from its before-manifest', 'make the plan again')
        os.unlink(os.path.join(lay['P'], f'19h_{BAND}_I', 'v110_out', 'new.png'))
        # ... and refused before the first change: nothing copied, set aside or moved
        assert os.path.islink(os.path.join(SW.night_dir('23h', '2026-12-08'), 'search.log'))
        assert os.path.isdir(SW.night_dir('23h', '2026-12-09')) and os.path.isdir(os.path.join(W.cat, 'catalog_B'))
        assert sorted(SW.cell_states(lay)[0].values()) == ['initial'] * 4
        # the night to set aside is listed by the present grouping
        from exopipe.phase3.lib.catalog import grouping_stage as GS
        os.makedirs(GS.sublst_dir(), exist_ok=True)
        with _patch((GS, 'recorded_inputs', lambda d, S: ({}, [('23h', SW.night_dir('23h', '2026-12-09'))]))):
            _unit_refused(SW.STAGE_APPLY, W.lus, plan, 'input of the present grouping record')
        # the dispatch: another arm, a unit selection, another stage with it, --promote-plan on a search
        _unit_refused_or_raised(lambda: _run(SW.STAGE_PLAN, os.path.join(sc, 'p5'), sublst_arm='A'), 'search_sublst.ARM')
        _unit_refused_or_raised(lambda: _run(SW.STAGE_PLAN, os.path.join(sc, 'p6'), cells='19h_27MHz'), 'takes none of')
        _unit_refused_or_raised(lambda: _run('promote-plan,detect', os.path.join(sc, 'p7')), 'runs alone')
        _unit_refused_or_raised(lambda: _run('detect', os.path.join(sc, 'p8'), plan), 'is an argument of')


def _unit_refused_or_raised(fn, *words):
    try:
        run, u = fn()
    except Refusal as e:
        assert all(w in str(e) for w in words), (words, str(e))
        return
    assert u is not None and u.status == 'refused' and all(w in u.reason for w in words), (u and u.status,
                                                                                         u and u.reason, words)


@contextlib.contextmanager
def _patch(*items):
    saved = [(o, k, getattr(o, k)) for o, k, _v in items]
    for o, k, v in items:
        setattr(o, k, v)
    try:
        yield
    finally:
        for o, k, v in reversed(saved):
            setattr(o, k, v)


def test_key_form():
    """cli._backfill_key gives 'search:sublst:promote' to the exact form only (with --promote-plan and --out free)."""
    import argparse
    import importlib
    from exopipe.phase3 import cli
    mod = importlib.import_module('exopipe.phase3.steps.search')
    sp = argparse.ArgumentParser(prog='exopipe3 search')
    mod.add_arguments(sp)
    cli._common(sp, mod)
    assert cli.PERHOUR_BACKFILLS['search:sublst:promote'] == ('search', ('--tier', 'sublst', '--stages', 'promote'))
    assert cli.BACKFILL_KEY_FREE_ARGS['search:sublst:promote'] == ('promote_plan',)
    assert set(cli.BACKFILL_FIXED_ARGS['search:sublst:promote']) == {'cells', 'lsts', 'scopes', 'exclude_cells', 'stokes'}
    p, sw = CFG.paths, CFG.search_sublst                                  # entered 2026-12-29: the five roots, no OPS file
    assert p.PRODUCTION_WRITES_ALLOWED[SW.ALLOW_KEY] == (
        p.SUBLST_ROOT, CFG.catalog_sublst.CAT_ROOT, os.path.join(sw.SWITCH_CAT_QUARANTINE, sw.SWITCH_RUN), p.TRANSIENTS_ROOT,
        '/fast/gh/main/phase3/sublst_pages') and SW.ALLOW_KEY not in p.PRODUCTION_WRITES_ALLOWED_OPS_FILES

    def key(argv):
        args = sp.parse_args(argv)
        args.step_argv = []
        return cli._backfill_key('search', sp, args)
    base = ['--tier', 'sublst', '--stages', 'promote']
    assert key(base + ['--promote-plan', '/x', '--out', '/y']) == 'search:sublst:promote'
    assert key(base) == 'search:sublst:promote'
    for extra in (['--cells', '19h_27MHz'], ['--lsts', '19h'], ['--stokes', 'I'], ['--scopes', '27MHz'],
                  ['--exclude-cells', '19h_27MHz'], ['--sublst-arm', 'A']):
        assert key(base + extra) is None, extra
    assert key(['--tier', 'sublst', '--stages', 'promote,detect']) is None
    assert key(['--tier', 'sublst', '--stages', 'promote-plan']) is None
    assert key(['--tier', 'sublst', '--stages', 'promote-audit']) is None
    assert key(['--tier', 'sublst', '--promote-plan', '/x']) != 'search:sublst:promote'


def test_a_switched_cell_is_not_stood_after_the_promotion():
    """After the promotion the per-hour records of the switched cells are in the quarantine and the promoted image ledger
    holds no row of the re-searched nights; a per-hour unit of such a night then never reaches perhour_stand_refusal (it
    needs the unit's own record) nor epoch.not_yet_searched (it needs the night's rows): it goes on to the later gates."""
    with World('after') as W:
        lay = W.build()
        _promote(W, _plan(W))
        for c in SW.cells():
            led = os.path.join(lay['P'], c, 'transients', f'Run_SLST{c[:2]}B', 'v_deep_images.csv')
            dates = {r['date'][:10] for r in csv.DictReader(open(led))}
            assert '2026-12-09' not in dates and '2026-12-11' not in dates, dates
            assert not [f for f in os.listdir(lay['PREC']) if f.startswith(f'sublst-B_{c}_')]
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import test_search_sublst_perhour_rerun as H
    s = H.TS.cfg().search_sublst
    for S in ('I', 'V'):
        root = H._scratch()
        tables = []                             # the sandbox's own null-trial tables and their md5: production's are on the
        for k in ('V110_NULL_TRIALS', 'V110_PA_NULL'):                                                  # search nodes only
            p = H._touch(os.path.join(root, '_v110', f'{k}.csv'), f'{k} of the sandbox')
            tables += [(s, k, p), (s, k + '_MD5', SW.md5_file(p)[0])]
        try:
            with H._patched(*tables):
                plan, _u, _l = H._preflight(root, S, ledger_dates=[], rec=None)
                assert plan.get('refuse') == 'LATER-GATES', plan.get('refuse')
                plan, _u, _l = H._preflight(root, S, ledger_dates=H.WINDOWS[:1], rec=None)    # rows there, no record
                assert 'are already in the published attempt' in (plan.get('refuse') or ''), plan.get('refuse')
        finally:
            shutil.rmtree(root, ignore_errors=True)


def main():
    bad = 0
    for name, fn in sorted(globals().items()):
        if name.startswith('test_') and callable(fn):
            try:
                fn()
                print('PASS', name, flush=True)
            except (Exception, SystemExit) as e:
                import traceback
                bad += 1
                print('FAIL', name, type(e).__name__, str(e)[:400], flush=True)
                traceback.print_exc()
    print('FAILED' if bad else 'ALL PASS', bad)
    return 1 if bad else 0


if __name__ == '__main__':
    sys.exit(main())
