#!/usr/bin/env python3
"""Data-free tests of the periodic audit pass of the 10-minute catalog, `exopipe3 catalog --tier sublst --audit <id>`
(lib/catalog/audit_sublst.py), of its content tests (lib/catalog/tests_audit.py) and of the page note "Verdict changed at audit
<date>" (lib/serve/audit_note.py).

THE WORLD of most tests: three LST hours with an all-nights catalog each, and three nights appended in this order: 07h of
2025-01-10, 08h of 2025-01-10, 07h of 2025-01-11. The groupings are made by the production grouping stage; the deep-omission
tables, the locks, the replay, the comparison, the commit and the completion test are the production ones. Two parts that need
images are stand-ins: the judging of a night (judge(): the tables a night pass writes, with the 25-degree floor either as it was,
on a nominal elevation, or as it is, on the exact one) and the builds and views (views(): one source per identity). Positions are
chosen so that the exact elevations at the windows' mid-times are the ones SOURCES names.

Run: python tests/test_catalog_audit_sublst.py [test names]   (exit 0 = all passed, 1 = a failure, 2 = imports missing)
"""
import collections
import contextlib
import copy
import csv
import glob
import hashlib
import io
import json
import os
import shutil
import sys
import tempfile
import time
import types

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
os.environ.setdefault('NUMPY_MADVISE_HUGEPAGE', '0')

_IMPORT_ERROR = None
try:
    import numpy as np
    from exopipe.phase3 import cli
    from exopipe.phase3.config import CFG
    from exopipe.phase3.core import astrometry, exclusions, record, validate
    from exopipe.phase3.lib.catalog import audit_sublst as A
    from exopipe.phase3.lib.catalog import deep_omission as DO
    from exopipe.phase3.lib.catalog import delta_build as DB
    from exopipe.phase3.lib.catalog import grouping as G
    from exopipe.phase3.lib.catalog import grouping_inputs as GI
    from exopipe.phase3.lib.catalog import grouping_stage as GS
    from exopipe.phase3.lib.catalog import incremental_sublst as IS
    from exopipe.phase3.lib.catalog import tier_sublst as TS
    from exopipe.phase3.lib.catalog.wraps import builder_grouping as BG
    from exopipe.phase3.lib.search import size_rule
except Exception as e:  # noqa: BLE001
    _IMPORT_ERROR = e
    if __name__ != '__main__':
        raise

H1, H2, H3 = '07h', '08h', '09h'
D0, D1, D2 = '2025-01-03', '2025-01-10', '2025-01-11'       # D0: the night of the all-nights catalogs
RULING = 'R-GREGG-20261219-ELEVATION-EXACT-ON-SERVED-AND-DOC-UPDATE-APPROVED'
NO_RULE = 'R-GREGG-20261112-PER-HOUR-STEPS-SIX-RULINGS'     # a ruling that approves no removal
COLS = ['cand_id', 'lst', 'date', 'band', 'stokes', 'ra', 'dec', 'snr', 'pos_kind', 'pos_stat_maj_arcsec', 'window_elevation_deg',
        'refusal_reason']
OM_COLS = ['lst', 'band', 'night', 'stokes', 'verdict', 'reason']
IMG_COLS = ['lst', 'scope', 'stokes', 'date', 'n_ident5']   # a search's image ledger: one line per window searched
BANDS = ('Red', 'Green', 'Blue')
W = 3                                                       # the window index of every detection
TMP = None

# name: (RA offset from the meridian of 07h of D1 in deg, exact elevation there in deg, band, Stokes, S/N, [(LST, night)], what the
# old floor's nominal elevation adds). The old floor kept `low` and `pair` and removed `high`; the exact one does the reverse.
SOURCES = collections.OrderedDict([
    ('sky', (0.0, 40.0, 'Red', 'I', 9.0, [(H1, D0), (H1, D1), (H2, D1), (H1, D2)], 0)),
    ('pol', (2.0, 45.0, 'Red', 'V', 8.0, [(H1, D0), (H1, D1), (H1, D2)], 0)),
    ('low', (-1.0, 24.9, 'Red', 'I', 7.0, [(H1, D1)], +0.2)),
    ('pair', (1.0, 24.8, 'Green', 'V', 7.5, [(H1, D0), (H1, D1)], +0.4)),
    ('high', (-2.0, 25.1, 'Red', 'I', 6.5, [(H1, D1)], -0.2)),
    ('set', (3.0, 10.0, 'Red', 'I', 6.0, [(H1, D1), (H1, D2)], 0)),
    ('omitted', (4.0, 55.0, 'Blue', 'I', 6.2, [(H1, D1)], 0)),
    ('ruled', (5.0, 60.0, 'Green', 'I', 6.3, [(H1, D1)], 0)),
    ('late', (6.0, 50.0, 'Green', 'I', 7.2, [(H1, D2)], 0)),
    ('next', (15.0, 48.0, 'Red', 'V', 7.1, [(H2, D0), (H2, D1), (H2, D2)], 0)),
    ('far', (30.0, 47.0, 'Red', 'I', 7.3, [(H3, D0)], 0)),
    ('farv', (31.0, 52.0, 'Red', 'V', 7.4, [(H3, D0)], 0)),
])


class Patch:
    """Set attributes for the duration of a with-block."""

    def __init__(self, *triples):
        self.triples, self.old = triples, []

    def __enter__(self):
        for obj, name, val in self.triples:
            self.old.append((obj, name, getattr(obj, name)))
            setattr(obj, name, val)
        return self

    def __exit__(self, *a):
        for obj, name, val in reversed(self.old):
            setattr(obj, name, val)


def tmp(name):
    global TMP
    if TMP is None:
        TMP = tempfile.mkdtemp(prefix='catalog_audit_sublst_')
    d = os.path.join(TMP, name)
    shutil.rmtree(d, ignore_errors=True)
    os.makedirs(d)
    return d


def wcsv(path, hdr, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(hdr)
        w.writerows([r[k] for k in hdr] if isinstance(r, dict) else r for r in rows)
    return path


def rcsv(path):
    with open(path, newline='') as f:
        return list(csv.DictReader(f))


def jload(path):
    with open(path) as f:
        return json.load(f)


def jdump(path, d):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w') as f:
        json.dump(d, f)


def raises(exc, fn, *a, **k):
    try:
        fn(*a, **k)
    except exc as e:
        return str(e)
    raise AssertionError(f'{getattr(fn, "__name__", fn)} did not raise {exc.__name__}')


# ---- the sky ----
def window(_ops, lst, night, _band, _S, k):
    """A window's times: a 10-minute window at the UTC when ``lst`` is on the meridian of the site in January 2025."""
    from astropy.time import Time
    t0 = Time(f'{night}T08:05:00', scale='utc').unix + 3600 * (int(lst[:2]) - 7) + 600 * (k - W)
    return tuple(Time(t0 + s, format='unix', scale='utc').isot for s in (0, 600)) + ('window.fits',)


def mid(lst, night):
    return A._mid_unix(window('', lst, night, '', '', W))


_POS = {}


def position(name):
    """(RA, Dec) in deg of a source: its exact elevation in the 07h window of D1 is the one SOURCES names."""
    if not _POS:
        t = mid(H1, D1)
        ra = np.linspace(0, 359, 360)
        ra0 = float(ra[np.argmax(astrometry.elevation_exact_deg(ra, np.zeros(360), np.full(360, t)))])
        for k, (off, el, *_r) in SOURCES.items():
            lo, hi = -52.0, 30.0
            for _ in range(45):
                m = (lo + hi) / 2
                e = float(astrometry.elevation_exact_deg([ra0 + off], [m], np.array([t]))[0])
                lo, hi = (m, hi) if e < el else (lo, m)
            _POS[k] = (round(ra0 + off, 6), round((lo + hi) / 2, 6))
    return _POS[name]


def elevation(name, lst, night):
    ra, dec = position(name)
    return float(astrometry.elevation_exact_deg([ra], [dec], np.array([mid(lst, night)]))[0])


def cid(name, lst, night):
    _o, _e, band, S, *_r = SOURCES[name]
    return f'{S}1_{lst}_{night}T{W:02d}_{band}_{list(SOURCES).index(name):04d}'


def row(name, lst, night):
    _o, _e, band, S, snr, *_r = SOURCES[name]
    ra, dec = position(name)
    i = int(night[-2:])                                     # a few arcsec between nights: two measurements are never identical
    return dict(cand_id=cid(name, lst, night), lst=lst, date=f'{night}T{W:02d}', band=band, stokes=S, ra=f'{ra + 1e-4 * (i % 5):.6f}',
                dec=f'{dec:.6f}', snr=f'{snr + 0.01 * i:.3f}', pos_kind='template', pos_stat_maj_arcsec='120.0',
                window_elevation_deg='', refusal_reason='')


def tables(d, rows):
    wcsv(os.path.join(d, 'master_catalog.csv'), COLS, rows)
    wcsv(os.path.join(d, 'pertie', 'pertie_detections.csv'), ['cand_id', 'lst', 'night', 'band', 'stokes', 'sys_arcmin', 'beam_arcmin'],
         [[r['cand_id'], r['lst'], r['date'], r['band'], r['stokes'], '1.5', '15.0'] for r in rows])


# ---- the stand-ins ----
def search(lst, band, S):
    """The published search directory of a cell."""
    c = CFG.catalog_sublst
    return os.path.join(c.SEARCH_DIR.format(root='', arm='B'), f'{lst}_{band}_{S}', 'transients', 'Run_' + c.LABEL.format(hh=lst[:2], arm='B'))


def searched(lst, night, bands=BANDS, stokes='IV', windows=(W,)):
    """The searches of a night ran: a line per window in the image ledger of each search."""
    for b in bands:
        for S in stokes:
            p = os.path.join(search(lst, b, S), 'v_deep_images.csv')
            old = [tuple(r[k] for k in IMG_COLS) for r in (rcsv(p) if os.path.exists(p) else [])]
            wcsv(p, IMG_COLS, sorted(set(old) | {(lst, b, S, f'{night}T{k:02d}', '1') for k in windows}))


def night_views(out, lst, night, rows):
    """night_view.build's records of a night: each search's catalog and image ledger, cut to the night."""
    for b in BANDS:
        for S in 'IV':
            src = search(lst, b, S)
            d = os.path.join(out, '_side', 'night_view', *src.split(os.sep)[-3:])
            wcsv(os.path.join(d, 'master_catalog.csv'), COLS, [r for r in rows if (r['band'], r['stokes']) == (b, S)])
            p = os.path.join(src, 'v_deep_images.csv')
            wcsv(os.path.join(d, 'v_deep_images.csv'), IMG_COLS, [r for r in (rcsv(p) if os.path.exists(p) else []) if r['date'][:10] == night])


EXCLUDED = 'excluded epoch (data_decisions at publish time; CLAUDE.md S2)'     # the conformance step's reason, as it writes it
SEARCHED_AGAIN = False


def judge(out, lst, night, exact, only=None):
    """The files of a judged night the audit reads: its tables of kept and removed detections, the merge's copy of what the
    searches gave, the floor's stage records and the merge record. ``exact``: the floor on the exact elevation, else on the nominal
    one. ``only``: {source: 'tier' or 'floor'} the current code removes besides, by that rule. A band excluded since its search
    leaves in the conformance step (catalog/excluded_since.py), or, SEARCHED_AGAIN, its searches do not hold the night."""
    out_ = lambda r: Policy().is_excluded(lst, r['band'], night)                                                 # noqa: E731
    every = [(n, row(n, lst, night)) for n, s in SOURCES.items() if (lst, night) in s[5]]
    every = [(n, r) for n, r in every if not (SEARCHED_AGAIN and out_(r))]
    kept, floor, ruled = [], [], []
    for n, r in [x for x in every if not out_(x[1])]:
        el = elevation(n, lst, night) + (0 if exact else SOURCES[n][6])
        rule = 'tier' if n == 'ruled' else (only or {}).get(n) if exact else None
        if rule == 'tier':
            ruled.append(dict(r, refusal_reason='a rule of the tier'))
        elif rule == 'floor' or el < CFG.catalog_sublst.ELEV_FLOOR_DEG:
            floor.append(dict(r, window_elevation_deg=f'{el:.4f}'))
        else:
            kept.append(r)
    jdump(os.path.join(out, IS.GATE_RECORD), dict(lst=lst, night=night))
    tables(out, kept)
    wcsv(os.path.join(out, 'master_catalog_elevation_floor.csv'), COLS, floor)
    wcsv(os.path.join(out, 'master_catalog_refused.csv'), COLS, ruled)
    wcsv(os.path.join(out, 'master_catalog_removed.csv'), COLS + ['removal_reason'],
         [dict(r, removal_reason=EXCLUDED) for _n, r in every if out_(r)])
    night_views(out, lst, night, [r for _n, r in every])
    rd = os.path.join(out, '_records', 'catalog', f'{lst}_B')
    wcsv(os.path.join(rd, 'stage_merge', 'master_catalog.csv'), COLS, [r for _n, r in every])
    if exact:
        for s in TS.FLOOR_STAGES:
            jdump(os.path.join(rd, f'stage_{s}', 'stage.json'), dict(elev_epoch=TS.FLOOR_ELEV_EPOCH, elev_function=TS.FLOOR_ELEV_FUNCTION))
    jdump(record.record_path(out, 'catalog', f'{lst}_B.merge'), dict(unit=f'{lst}_B.merge', status='done', meta=dict(size_rule=rule_of('10min', lst))))


class Unit:
    """What a function asks of its unit, without a record: a refusal is an AssertionError here."""

    def note(self, *_a, **_k):
        pass

    def refuse(self, why):
        raise AssertionError(f'refused: {why}')


def rule_of(_cadence, _lst=None, _stokes='IV'):
    return dict(rule='production', md5='', version='')


def verdicts(parent, lst, night, out):
    """deep_omission.append_night's products for a night: the parent table and the night's rows (Blue Stokes I omitted)."""
    P = BG.Omission(parent['path'], parent['sha256'], parent['cells_sha256'])
    p = os.path.join(out, 'deep_omission.csv')
    os.makedirs(out, exist_ok=True)
    add = f'{lst},Blue,{night},I,OMIT,the deep search refused the cell\n'.encode()
    with open(p, 'wb') as f:
        f.write(P.data + add)
    n = {k: int(v or 0) for k, v in P.detections.items()}
    n.update({(lst, b, night, S): 1 for b in ('Red', 'Green', 'Blue') for S in 'IV'})
    BG.write_cells(p, n)
    T = BG.Omission(p).ref()
    jdump(os.path.join(out, DO.APPEND_RECORD), dict(lst=lst, night=night, status='appended', parent=P.ref(), table=T, appended_rows=1))
    return T


def item(run, lst, night, gdir, exact, only=None):
    """The per-hour item up to its grouping: the stand-in's judging, then the production omission check and grouping."""
    out = run.out_root
    if not os.path.exists(os.path.join(out, 'master_catalog.csv')):
        judge(out, lst, night, exact, only)
    runs, nights = GS.recorded_inputs(gdir, 'I')
    parent = GS.recorded_omission_ref(gdir, 'I')
    T = verdicts(parent, lst, night, os.path.join(out, DO.APPEND_DIR))
    st = dict(lst=lst, night=night, grouping_dir=gdir, hours={L: os.path.realpath(D) for L, D in runs.items()},
              nights_before=[(L, os.path.realpath(D)) for L, D in nights], frozen_from=runs[lst], builds=())
    with run.unit(f'{lst}_B.group', stage='group') as u:
        IS._group(run, u, st, out, parent, T)
    assert u.status == 'done', u.reason


SOURCE_ID = lambda identity, _cand_id: f'J{identity}'      # noqa: E731  (None: the build leaves the detection out)
VIEW_BAND = lambda r: r['band']                            # noqa: E731  the band of the view a detection is put into


def views(run, args, unit, stages):
    """incremental_sublst._night_pass for the builds and views: per hour one catalog of each key with one source per identity
    (SOURCE_ID), and the index of them, in the run's directory."""
    out, gdir = run.out_root, args.sublst_grouping
    runs, nights = GS.recorded_inputs(gdir, 'I')
    tab, det = {}, []
    for S in 'IV':
        _r, _n, (p, sha) = GS.recorded_inputs(gdir, S, with_table=True)
        tab[S] = dict(path=p, sha1=sha)
        det += list(GS.read_detections(p).values())
    hours = {}
    for L in runs:
        if not any(x == L for x, _d in nights):
            hours[L] = dict(kind='all-nights', root=runs[L], all_nights=runs[L], keys={})
            continue
        root, digest = os.path.join(out, 'views', L), hashlib.sha1((L + tab['I']['sha1'] + tab['V']['sha1']).encode()).hexdigest()
        shutil.rmtree(root, ignore_errors=True)
        jdump(os.path.join(root, DB.ROOT_RECORD), dict(complete=True, state_digest=digest))
        by = collections.defaultdict(list)
        for r in det:
            if r['lst'] == L:
                by[r['stokes'], VIEW_BAND(r)].append(r)
        for (S, band), rr in by.items():
            d = os.path.join(root, DB.CAT.format(tag=CFG.catalog_sublst.SERVED_BUILD, key=f'{S}_sb'))
            mem = [(SOURCE_ID(r['identity_id'], r['cand_id']), r['cand_id']) for r in rr]
            ids = sorted({i for i, _c in mem if i})
            wcsv(os.path.join(d, f'{band}_sources_survivors.csv'), ['source_id', 'group_identity_id'], [[i, i[1:]] for i in ids])
            # as the build leaves them: the master list holds sources that do not survive, the 7-8 sigma table others, and the
            # member table the detections of all of them
            wcsv(os.path.join(d, f'{band}_sources_master.csv'), ['source_id'], [[i] for i in ids + ['Jlisted']])
            wcsv(os.path.join(d, f'{band}_sources_removed_gate78.csv'), ['source_id'], [['Jremoved']])
            wcsv(os.path.join(d, band + DB.MEMBERS), ['source_id', 'cand_id'],
                 [x for x in mem if x[0]] + [['Jlisted', f'{S}5_{band}'], ['Jremoved', f'{S}7_{band}']])
        hours[L] = dict(kind='view', root=root, all_nights=runs[L], state_digest=digest, keys={})
    record.atomic_write_json(os.path.join(out, DB.INDEX),    # whole or not at all, as the view stage writes it
                             dict(night=args.sublst_night, written=record.utcnow(), tables=tab, hours=hours))
    return {s: types.SimpleNamespace(status='done', reason='') for s in stages.split(',')}


class Stop(BaseException):
    """The process ends here (no unit record can catch it)."""


class Clock:
    """One second per reading, from 2025-02-01 on: superseded folders are named by the second, and runs take none here."""
    t = 1738368000

    @classmethod
    def iso(cls, form='%Y-%m-%dT%H:%M:%SZ'):
        cls.t += 1
        return time.strftime(form, time.gmtime(cls.t))

    @classmethod
    def name(cls):
        return cls.iso('%Y%m%dT%H%M%SZ')


class Policy:
    """exclusions.for_tier('sublst') on a list written here, read by the real reader (core.exclusions.PerNight): nights of
    WHOLE [(LST, night)] excluded, cells of CELLS [(LST, band, night)]."""
    WHOLE, CELLS = (), ()

    def __new__(cls):
        rows = [(L, b, n) for L, n in cls.WHOLE for b in BANDS] + list(cls.CELLS)
        p = wcsv(os.path.join(tmp('policy'), 'data_decisions.csv'), ['lst', 'subband', 'date', 'verdict', 'reason'],
                 [(L, b, n, 'exclude', 'a test') for L, b, n in rows])
        return exclusions.PerNight(p, gpu_cells=(), fresh=True)


NOTHING = types.SimpleNamespace(is_whole_night_excluded=lambda *_a: False, is_excluded=lambda *_a: False)


class World:
    """The served state of the three nights, judged with the old floor, under a directory of its own; with-block: the
    configuration and the stand-ins in place."""

    def __init__(self, name, nights=((H1, D1), (H2, D1), (H1, D2)), only=None):
        self.root, self.order = tmp(name), list(nights)
        self.nights, self.g = os.path.join(self.root, 'sublst_nights'), os.path.join(self.root, 'grouping_sublst')
        self.only, self.judged = only, []
        c = CFG.catalog_sublst
        self.patch = Patch(
            (c, 'NIGHT_DIR', self.nights + '/{lst}_{arm}/{night}'), (CFG.catalog_grouping, 'SUBLST_DIR', self.g),
            (c, 'SEARCH_DIR', self.root + '/search_{arm}'), (c, 'STACK_ROOT', self.root + '/stacks/{lst}'), (c, 'NIGHT_LOCK_WAIT_S', 0),
            (CFG.runner, 'JOBS_ROOT', self.root + '/jobs'),
            # the policy a long process holds is an old one (nothing excluded): only a fresh read gives today's exclusions
            (exclusions, 'for_tier', lambda tier, fresh=False, path=None: Policy() if fresh else NOTHING), (size_rule, 'configured_record', rule_of),
            (GI, 'common_frame', lambda det, tier, pertie=None: (det['ra'], det['dec'], np.zeros(len(det['ra'])), np.zeros(len(det['ra'])), 'test')),
            (record, 'time', types.SimpleNamespace(**{**vars(time), 'strftime': lambda f, _t=None: Clock.iso(f)})),
            (GS, '_utc', Clock.name),
            (TS, 'window_times', window), (TS, 'legacy_root', lambda n: '/nowhere'), (IS, 'run', self.item_run), (IS, '_night_pass', views))

    def __enter__(self):
        self.patch.__enter__()
        TS._WINDOW_TIMES.clear()
        os.makedirs(CFG.runner.JOBS_ROOT, exist_ok=True)
        if not os.path.isdir(self.g):
            self.serve()
        return self

    def __exit__(self, *a):
        TS._WINDOW_TIMES.clear()
        self.patch.__exit__(*a)

    def item_run(self, args, run, epochs, until=None):
        """incremental_sublst.run as the audit calls it: one night, into an empty directory or its own earlier attempt."""
        assert until == IS.STAGE_GROUP and len(epochs) == 1 and args.audit is None and args.incremental, vars(args)
        lst, night = epochs[0].split('_')
        self.judged.append(epochs[0])
        item(run, lst, night, args.sublst_grouping, True, self.only)

    def all_nights(self, L):
        return os.path.join(self.root, 'all_nights', L)

    def dir(self, L, n):
        return os.path.join(self.nights, f'{L}_B', n)

    def run(self, out):
        return record.Run('catalog', ['test'], out, CFG, dry_run=False)

    def serve(self):
        """The all-nights grouping (a new state), then every night as its item appended it, the last with the views."""
        om = os.path.join(self.root, 'omission', 'deep_omission.csv')
        wcsv(om, OM_COLS, [[L, 'Red', D0, 'I', 'KEEP', 'all nights'] for L in (H1, H2, H3)])
        BG.write_cells(om, {(L, b, D0, S): 1 for L in (H1, H2, H3) for b in ('Red', 'Green') for S in 'IV'})
        for L in (H1, H2, H3):
            tables(self.all_nights(L), [row(n, L, D0) for n, s in SOURCES.items() if (L, D0) in s[5]])
        real = GS.run
        with Patch((GS, 'run', lambda a, r: (setattr(a, 'group_new_state', True), real(a, r)))):
            IS.grouping_run(self.run(self.g), Unit(), self.g, {L: self.all_nights(L) for L in (H1, H2, H3)}, [], BG.Omission(om).ref(),
                            mode='batch')
        for L, n in self.order:
            self.append(L, n)

    def append(self, L, n):
        """An item of today: a night joins the served grouping, then the views of every hour."""
        run = self.run(self.dir(L, n))
        searched(L, n)
        with IS.lst_lock(self.g, L, 0, 'an item'), IS.night_lock(self.g, 0, 'an item'):
            item(run, L, n, self.g, False)
        views(run, types.SimpleNamespace(sublst_grouping=self.g, sublst_night=n), f'{L}_B', 'build,buildv,view')

    def det(self, g=None):
        out = {}
        for S in 'IV':
            out.update(GS.read_detections(GS.recorded_table(g or self.g, S)[0]))
        return out

    def state(self):
        """Every file under the served grouping and the night directories (not the audits'), with its sha256."""
        out = {}
        for r in (self.g, self.nights):
            for f in A.tree_files(r):
                if not f['file'].startswith((A.AUDIT_DIR + '/', '.')):
                    out[os.path.join(r, f['file'])] = f['sha256'] or f['link_target']
        return out

    def audit(self, *argv, name='a1', ruling=RULING, reason='the exact 25-degree floor'):
        """(exit code, everything printed) of `exopipe3 catalog --tier sublst --audit <name> ...`."""
        o = io.StringIO()
        with contextlib.redirect_stdout(o), contextlib.redirect_stderr(o):
            try:
                code = cli.main(['catalog', '--tier', 'sublst', '--cores', 'none', '--audit', name, '--audit-ruling', ruling,
                                 '--audit-reason', reason, *argv])
            except Stop as e:                               # the process ended there
                code = f'{e}'
        return code, o.getvalue()

    def out(self, name='a1'):
        return os.path.join(self.nights, A.AUDIT_DIR, name)

    def unit(self, unit, name='a1'):
        return record.load_record(self.out(name), 'catalog', unit) or {}


NIGHT = ('--audit-nights', f'{H1}_{D1}')


def test_the_world_is_what_its_text_says():
    """The stand-in's sky: every source's exact elevation in its window is the one named, by the floor's calculation and by the
    separate one; the served state is the old floor's."""
    for n, s in SOURCES.items():
        if (H1, D1) in s[5]:
            assert abs(elevation(n, H1, D1) - s[1]) < 1e-3, (n, elevation(n, H1, D1))
            ra, dec = position(n)
            assert abs(float(A.elevation_separate_deg([ra], [dec], mid(H1, D1))[0]) - s[1]) < A.ELEV_TOL_DEG, n
    with World('world') as w:
        det = w.det()
        for n in ('sky', 'pol', 'low', 'pair'):
            assert cid(n, H1, D1) in det, n
        for n in ('high', 'set', 'omitted', 'ruled'):
            assert cid(n, H1, D1) not in det, n
        assert det[cid('sky', H1, D0)]['identity_id'] == det[cid('sky', H1, D1)]['identity_id'] == det[cid('sky', H2, D1)]['identity_id']


def test_an_audit_end_to_end():
    """Two nights judged again and one carried: what changes in the grouping, the night directories, the record; and that nothing
    else does. Then the same command again, the completion test alone, and an item of the next night."""
    with World('whole') as w:
        # a real night directory holds links to its own absolute path (its _side folder)
        table = os.path.join(w.dir(H1, D1), 'master_catalog.csv')
        for n in (D1, D2):
            os.symlink(table, os.path.join(w.dir(H1, n), 'by_path'))
        os.symlink('master_catalog.csv', os.path.join(w.dir(H1, D1), 'by_name'))
        first_table = open(table, 'rb').read()
        det0, st0 = w.det(), w.state()
        code, text = w.audit(*NIGHT)
        assert code == 0 and '07h_2025-01-11 (added' in text and '1 later night(s) of other LSTs carried' in text, text
        assert w.judged == [f'{H1}_{D1}', f'{H1}_{D2}'], w.judged
        det = w.det()
        low, pair, high = (cid(n, H1, D1) for n in ('low', 'pair', 'high'))
        assert set(det0) - set(det) == {low, pair} and set(det) - set(det0) == {high}, set(det0) ^ set(det)
        # names already served are kept, a new one is numbered after the last, an empty one is retired and stays recorded
        for c in set(det) & set(det0):
            assert det[c]['identity_id'] == det0[c]['identity_id'], c
        number = lambda i: int(''.join(x for x in i if x.isdigit()))     # noqa: E731
        assert number(det[high]['identity_id']) > max(number(r['identity_id']) for r in det0.values() if r['stokes'] == 'I')
        from exopipe.phase3.lib.catalog import grouping as G
        ids = G.GroupingState.load(w.g, '10min', 'I').ids
        assert ids[det0[low]['identity_id']]['status'] == 'retired' and ids[det[high]['identity_id']]['status'] == 'live'
        # the record: one row per changed verdict, with the rule, the ruling, the reason and the date of the plan
        rows = {x['cand_id']: x for x in rcsv(os.path.join(w.g, A.CHANGES))}
        assert set(rows) == {low, pair, high}, rows
        assert [(rows[c]['before'], rows[c]['after'], rows[c]['before_rule'], rows[c]['after_rule']) for c in (low, pair, high)] == [
            ('kept', 'removed', '', 'elevation')] * 2 + [('removed', 'kept', 'elevation', '')], rows
        for c, el in ((low, 24.9), (pair, 24.8), (high, 25.1)):
            x = rows[c]
            assert abs(float(x['exact_elevation_deg']) - el) < 1e-3 and (x['audit'], x['ruling'], x['audit_date'], x['reason']) == (
                'a1', RULING, '2025-02-01', 'the exact 25-degree floor'), x
        assert (rows[pair]['identity_before'], rows[high]['identity_after']) == (det0[pair]['identity_id'], det[high]['identity_id'])
        c = jload(glob.glob(os.path.join(w.out(), 'staged', '*', A.COMPARE))[0])
        # `low` was the only detection of its source: the source is gone; `pair` keeps the all-nights detection
        assert (c['detections']['removed'], c['detections']['added'], c['refused'], len(c['sources_removed'])) == (2, 1, [], 1), c
        assert c['sources_removed'][0]['identity'] == det0[low]['identity_id'], c['sources_removed']
        assert any(f'kept, without 1 of its 2 members ({pair}: no longer in the catalog)' in x for x in c['notes']), c['notes']
        # the old directories: aside, whole; links at their paths; the carried night untouched
        for n in (D1, D2):
            old = os.path.join(w.nights, A.SUPERSEDED, f'{H1}_B', f'{n}.a1')
            assert os.path.realpath(w.dir(H1, n)) == os.path.join(w.out(), f'{H1}_B', n) and os.path.isdir(old)
            was = {k[len(w.dir(H1, n)) + 1:]: v for k, v in st0.items() if k.startswith(w.dir(H1, n) + '/')}
            assert was and was == {f['file']: f['sha256'] or f['link_target'] for f in A.tree_files(old)}, n
        now = w.state()
        assert {k: v for k, v in st0.items() if k.startswith(w.dir(H2, D1))} == {k: v for k, v in now.items() if k.startswith(w.dir(H2, D1))}
        man = rcsv(os.path.join(w.out(), A.MANIFEST))
        assert len(man) == sum(k.startswith((w.dir(H1, D1) + '/', w.dir(H1, D2) + '/')) for k in st0), len(man)
        # such a link now leads to the audited night: the manifest names the old file it was made to
        links = {(x['night'], x['file']): x for x in man if x['kind'] == 'link'}
        kept = os.path.join(w.nights, A.SUPERSEDED, f'{H1}_B', f'{D1}.a1', 'master_catalog.csv')
        assert {k: (x['link_target'], x['link_target_after']) for k, x in links.items() if k[1].startswith('by_')} == {
            (D1, 'by_path'): (table, kept), (D2, 'by_path'): (table, kept), (D1, 'by_name'): ('master_catalog.csv', '')}, links
        assert open(kept, 'rb').read() == first_table != open(table, 'rb').read()
        assert not any(x['link_target_after'] for x in man if x['kind'] != 'link')
        v = jload(os.path.join(w.out(), A.VERIFY))
        assert [t['name'] for t in v['tests']] == [f'elevation.{H1}_{D1}', f'elevation.{H1}_{D2}', 'commit', 'manifest', 'changes',
                                                   'exclusions', 'grouping', 'views']
        assert all(t['passed'] for t in v['tests'])
        # again: nothing is judged, nothing is written
        code, text = w.audit(*NIGHT)
        assert code == 0 and 'committed already' in text and w.state() == now and len(w.judged) == 2, text
        # the next night's item goes on from the audited grouping, and the completion test still holds
        w.append(H2, D2)
        code, text = w.audit('--stages', 'verify')
        assert code == 0 and text.count(': pass:') == 8, text
        assert cid('next', H2, D2) in w.det() and len(w.judged) == 2


def test_a_night_without_a_detection_is_audited():
    """A night whose searches found nothing is judged, grouped, committed
    and passes the completion test (its merge table exists and is empty)."""
    D3 = '2025-01-12'
    with World('empty', nights=((H1, D1), (H1, D3))) as w:
        code, text = w.audit(*NIGHT)
        assert code == 0 and w.judged == [f'{H1}_{D1}', f'{H1}_{D3}'], text
        t = {x['name']: x for x in jload(os.path.join(w.out(), A.VERIFY))['tests']}
        assert t[f'elevation.{H1}_{D3}']['passed'] and t[f'elevation.{H1}_{D3}']['value'] == 0, t


def test_a_carried_night_whose_verdicts_changed_is_refused():
    """The deep-omission table the served night of 08h appended is not the recorded one any more: the replay refuses the night and
    names it; nothing served changes."""
    with World('carried') as w:
        with open(os.path.join(w.dir(H2, D1), DO.APPEND_DIR, 'deep_omission.csv'), 'a') as f:
            f.write(f'{H2},Blue,{D1},V,OMIT,added by hand\n')
        st0 = w.state()
        code, text = w.audit(*NIGHT)
        u = w.unit(f'audit.replay.{H2}_{D1}')
        assert code == 2 and u['status'] == 'refused' and f'night {D1} of {H2} carried to another table' in u['reason'], (code, u, text)
        assert w.state() == st0 and w.unit('audit.regroup') == {}, text


def test_a_rehearsal_serves_nothing_and_is_continued():
    with World('rehearse') as w:
        st0 = w.state()
        code, text = w.audit(*NIGHT, '--until', 'compare')
        assert code == 0 and w.state() == st0 and len(w.judged) == 2, text
        assert not os.path.exists(os.path.join(w.nights, A.SUPERSEDED))
        code, text = w.audit(*NIGHT, '--dry-run')
        assert code == 0 and '2 night(s) judged again' in text and w.state() == st0, text
        assert 'not committed' in w.audit('--stages', 'verify')[1]
        code, text = w.audit(*NIGHT, reason='another reason')
        assert code == 2 and 'planned already' in text and w.state() == st0, text
        w.append(H2, D2)                                    # a night another item appended after the rehearsal: carried too
        code, text = w.audit(*NIGHT)
        assert code == 0 and len(w.judged) == 2, text
        assert cid('next', H2, D2) in w.det() and cid('low', H1, D1) not in w.det()
        assert os.path.isfile(os.path.join(w.out(), 'carried', f'{H2}_B', D2, IS.GROUP_RECORD))


def test_a_night_appended_just_before_the_locks():
    """An item that ends between the comparison and the commit's locks: the commit sees other tables than were compared, and
    prepares again with that night before it switches anything."""
    with World('late') as w:
        real, n = A._Audit.manifest, []

        def manifest(self, audited):
            if not n:
                n.append(1)
                w.append(H2, D2)
            return real(self, audited)
        with Patch((A._Audit, 'manifest', manifest)):
            code, text = w.audit(*NIGHT)
        assert code == 0 and cid('next', H2, D2) in w.det() and len(w.judged) == 2, text
        assert len(glob.glob(os.path.join(w.out(), 'staged', '*', A.COMPARE))) == 2


def test_the_gate_refuses_what_the_ruling_does_not_approve():
    """A removal by another rule, one by the floor of a detection above it, any removal under a ruling that approves none: refused
    by name, nothing served is written; one-by-one approvals (config) pass, and one that names nothing removed is refused."""
    low, pair, pol1, pol2 = cid('low', H1, D1), cid('pair', H1, D1), cid('pol', H1, D1), cid('pol', H1, D2)
    c = CFG.catalog_sublst
    with World('gate', only=dict(pol='tier')) as w:
        st0 = w.state()
        code, text = w.audit(*NIGHT)
        assert code == 2 and 'SERVED-REMOVALS GATE: 2 change(s)' in text and pol1 in text and pol2 in text and w.state() == st0, text
        assert low not in text and 'removed by tier_rule' in text, text
        with Patch((c, 'AUDIT_APPROVED_REMOVALS', (('another', pol1, 'R-X'), ('a1', pol2, 'R-X')))):
            code, text = w.audit(*NIGHT)
            assert code == 2 and 'GATE: 1 change(s)' in text and pol1 in text and w.state() == st0, text
        with Patch((c, 'AUDIT_APPROVED_REMOVALS', (('a1', pol1, 'R-X'), ('a1', pol2, 'R-X'), ('a1', 'V1_none', 'R-X')))):
            code, text = w.audit(*NIGHT)
            assert code == 2 and 'names V1_none, which this audit does not remove' in text and w.state() == st0, text
        with Patch((c, 'AUDIT_APPROVED_REMOVALS', (('a1', pol1, 'R-X'), ('a1', pol2, 'R-X')))):
            code, text = w.audit(*NIGHT)
            assert code == 0 and pol1 not in w.det() and len(w.judged) == 2, text
    with World('gate_floor', only=dict(sky='floor')) as w:
        st0 = w.state()
        code, text = w.audit(*NIGHT)
        assert code == 2 and 'its exact elevation is 40.0' in text and w.state() == st0, text
    with World('gate_none') as w:
        st0 = w.state()
        code, text = w.audit(*NIGHT, ruling=NO_RULE)
        assert code == 2 and low in text and pair in text and 'the ruling approves no rule' in text and w.state() == st0, text


@contextlib.contextmanager
def built_as(**k):
    """The builds of the with-block put detections into other sources (SOURCE_ID) or bands (VIEW_BAND)."""
    was = {n: globals()[n] for n in k}
    globals().update(k)
    try:
        yield
    finally:
        globals().update(was)


def test_the_gate_refuses_a_kept_detection_its_source_loses():
    """A detection that is kept but in another source, or in no source, of the new views, while its old source stays: refused by
    name (no rule removed it); a detection a rule removed only leaves a note."""
    two = cid('sky', H1, D2)
    with World('loses') as w:
        st0, sky = w.state(), w.det()[two]['identity_id']
        for to, says in (('x', f'loses {two}: kept, but in source J{sky}x now'), (None, f'{two} is kept but in no source of')):
            with built_as(SOURCE_ID=lambda i, c: f'J{i}' if c != two else to and f'J{i}{to}'):
                code, text = w.audit(*NIGHT, name=f'a{to}')
            assert code == 2 and says in text and w.state() == st0, (says, text)
            c = jload(glob.glob(os.path.join(w.out(f'a{to}'), 'staged', '*', A.COMPARE))[0])
            assert len(c['refused']) == 1 and any(f'({cid("pair", H1, D1)}: no longer in the catalog)' in x for x in c['notes']), c
            assert not any(sky == s['identity'] for s in c['sources_removed'] + c['sources_merged']) and not c['sources_renamed'], c
        with Patch((CFG.catalog_sublst, 'AUDIT_APPROVED_REMOVALS', (('aNone', two, 'R-X'),))), \
                built_as(SOURCE_ID=lambda i, c: f'J{i}' if c != two else None):
            code, text = w.audit(*NIGHT, name='aNone')
            assert code == 0 and len(w.judged) == 4, text
        c = jload(jload(os.path.join(w.out('aNone'), A.COMMIT))['staged'] + '/' + A.COMPARE)     # its source stays: not a removed one
        assert not any(sky == s['identity'] for s in c['sources_removed']) and c['named_removals'] == [two], c


def test_a_source_split_under_other_names():
    """A source whose kept detections are in two sources of other names now: refused with the detection that is not in the larger
    one, and served, under the larger one's name, when that detection or the source is approved by name."""
    two = cid('sky', H1, D2)
    with World('split') as w:
        st0, sky = w.state(), w.det()[two]['identity_id']
        key = f'{H1} noveto_I_sb/Red:J{sky}'
        for name, k in (('none', None), ('row', two), ('source', key)):
            with Patch((CFG.catalog_sublst, 'AUDIT_APPROVED_REMOVALS', ((name, k, 'R-X'),) if k else ())), \
                    built_as(SOURCE_ID=lambda i, c: ('J' if i != sky else 'R2' if c == two else 'R1') + i):
                code, text = w.audit('--until', 'compare', *NIGHT, name=name)
            c = jload(glob.glob(os.path.join(w.out(name), 'staged', '*', A.COMPARE))[0])
            assert (code, len(c['refused'])) == ((0, 0) if k else (2, 1)), (name, text, c['refused'])
            assert k or f'source {key} ({sky}) loses {two}: kept, but in source R2{sky} now' in text, text
            rows = [(x['lst'], x['before'], x['after']) for x in rcsv(c['changes_csv']['path']) if x['change'] == 'source name']
            assert rows == [(L, f'J{sky}', f'R1{sky}') for L in (H1, H2)] and c['sources_renamed'] == 2, (name, rows)
        # the smaller part keeps the name: that source is the served one, and the larger part is what it loses
        parts = sorted(k for k, r in w.det().items() if r['identity_id'] == sky and r['lst'] == H1 and k != two)
        assert len(parts) > 1, parts
        with built_as(SOURCE_ID=lambda i, c: ('R1' if c in parts else 'J') + i):
            code, text = w.audit('--until', 'compare', *NIGHT, name='kept_name')
        c = jload(glob.glob(os.path.join(w.out('kept_name'), 'staged', '*', A.COMPARE))[0])
        assert code == 2 and c['refused'] == [f'source {key} ({sky}) loses {k}: kept, but in source R1{sky} now' for k in parts], (text, c)
        assert c['sources_renamed'] == 0 and w.state() == st0, c


def test_the_gate_compares_a_source_within_its_band():
    """A source whose detections all lie in the views of another band now is not a merged one: refused."""
    sky = [cid('sky', H1, n) for n in (D0, D1, D2)]
    with World('bands') as w:
        st0 = w.state()
        with built_as(VIEW_BAND=lambda r: 'Green' if r['cand_id'] in sky else r['band']):
            code, text = w.audit(*NIGHT)
        assert code == 2 and all(f'{c} is kept but in no source of this catalog and band' in text for c in sky), text
        assert w.state() == st0


def test_a_renamed_source_is_in_the_list_of_changes():
    """A source served under another name is in the served verdict_changes.csv with both names, and the page of the source says
    so; its row is no verdict."""
    from exopipe.phase3.lib.serve import audit_note, label_identity, stokes_banner
    with World('named') as w:
        sky = w.det()[cid('sky', H1, D1)]['identity_id']
        with built_as(SOURCE_ID=lambda i, c: ('R' if i == sky else 'J') + i):
            code, text = w.audit(*NIGHT)
        assert code == 0 and '3 verdict(s) changed, 2 source(s) served under another name' in text, text
        rows = [x for x in rcsv(os.path.join(w.g, A.CHANGES)) if x['change'] == 'source name']
        assert [(x['lst'], x['band'], x['stokes'], x['before'], x['after'], x['identity_before'], x['audit']) for x in rows] == [
            (L, 'Red', 'I', f'J{sky}', f'R{sky}', sky, 'a1') for L in (H1, H2)], rows
        assert sum(x['change'] == 'verdict' for x in rcsv(os.path.join(w.g, A.CHANGES))) == 3
        page = types.SimpleNamespace(entry=None)
        with Patch((stokes_banner, 'run_dir', lambda entry: w.g), (label_identity, 'merge_map', lambda p: {})):
            h = audit_note.html_for(page, f'R{sky}', [sky])
        assert 'Source name changed at audit 2025-02-01</b>' in h and f'source J{sky} is named R{sky} now' in h and 'detection' not in h, h
        p = os.path.join(w.g, A.CHANGES)                     # its detections are in a source of another identity now: that page says so
        wcsv(p, A.CHANGE_COLS, [dict(x, identity_after='GTI-9') if x['change'] == 'source name' else x for x in rcsv(p)])
        page = types.SimpleNamespace(entry=None)
        with Patch((stokes_banner, 'run_dir', lambda entry: w.g), (label_identity, 'merge_map', lambda p: {})):
            assert f'source J{sky} is named R{sky} now' in audit_note.html_for(page, f'R{sky}', ['GTI-9'])


def test_the_gate_compares_the_sources():
    """A source whose detections are all kept but that the new builds hold no more is refused; one whose detections are in another
    source now is listed as merged and passes; a detection of a night that was not judged again may not change."""
    global SOURCE_ID
    was = SOURCE_ID
    try:
        with World('sources') as w:
            det, st0 = w.det(), w.state()
            sky, late = det[cid('sky', H1, D1)]['identity_id'], cid('late', H1, D2)
            SOURCE_ID = lambda i, c: None if c == late else was(i, c)      # noqa: E731
            code, text = w.audit(*NIGHT)
            assert code == 2 and f'{late} is kept but in no source' in text and w.state() == st0, text
        two = cid('sky', H1, D2)
        SOURCE_ID = lambda i, c: was(i, c) + ('b' if c == two else '')      # noqa: E731  (served: a source of its own)
        with World('merged') as w:
            SOURCE_ID = was                                                  # audited: with the others of its identity
            code, text = w.audit(*NIGHT)
            c = jload(glob.glob(os.path.join(w.out(), 'staged', '*', A.COMPARE))[0])
            assert code == 0 and not c['refused'], (text, c)
            assert c['sources_merged'] == [dict(key=f'{H1} noveto_I_sb/Red:J{sky}', identity=sky, served=[f'J{sky}', f'J{sky}b'])], c
            assert [(x['before'], x['after']) for x in rcsv(c['changes_csv']['path']) if x['change'] == 'source name'] == [
                (f'J{sky}b', f'J{sky}')] and c['sources_renamed'] == 1, c
        with World('renamed') as w:                                         # a served source under another name: passes, by name
            SOURCE_ID = lambda i, c: ('R' if i == sky else 'J') + i   # noqa: E731
            code, text = w.audit(*NIGHT)
            c = jload(glob.glob(os.path.join(w.out(), 'staged', '*', A.COMPARE))[0])
            names = sorted(x for x in c['notes'] if ' served as ' in x)
            assert code == 0 and names == [f'{L} noveto_I_sb/Red:J{sky}: served as R{sky} now' for L in (H1, H2)], (names, c)
            assert c['sources_renamed'] == 2 and not c['refused'] and not c['sources_merged'], c
    finally:
        SOURCE_ID = was
    with World('outside') as w:
        p = os.path.join(w.dir(H2, D1), 'master_catalog.csv')
        wcsv(p, COLS, [x for x in rcsv(p) if x['cand_id'] != cid('next', H2, D1)])
        st0 = w.state()
        code, text = w.audit(*NIGHT)
        assert code == 2 and 'although its night was not judged again' in text and w.state() == st0, text
    with World('foreign') as w:                             # a served view that shows a detection its grouping does not hold
        p = glob.glob(os.path.join(w.dir(H1, D2), 'views', H1, DB.CAT.format(tag='noveto', key='I_sb'), 'Red' + DB.MEMBERS))[0]
        with open(p, 'a') as f:
            f.write(f'{rcsv(p)[0]["source_id"]},I1_foreign\n')
        st0 = w.state()
        code, text = w.audit(*NIGHT)
        assert code == 2 and '1 detection(s) that their grouping does not hold: I1_foreign' in text and w.state() == st0, text
    with World('foreign_new') as w:                         # the same in a view that the audit made
        real, st0 = A._Audit.views, w.state()

        def views_(self, st):
            done = real(self, st)
            p = os.path.join(st['carrier']['new'], 'views', H1, DB.CAT.format(tag='noveto', key='I_sb'), 'Red' + DB.MEMBERS)
            with open(p, 'a') as f:
                f.write(f'{rcsv(p)[0]["source_id"]},I1_foreign\n')
            return done
        with Patch((A._Audit, 'views', views_)):
            code, text = w.audit(*NIGHT)
        assert code == 2 and 'the audited views show 1 detection(s) that their grouping does not hold: I1_foreign' in text, text
        assert w.state() == st0
    with World('views_gone') as w:                          # the served views taken away during the audit: nothing to compare with
        real, ix = A._Audit.views, os.path.join(w.dir(H1, D2), DB.INDEX)

        def views_(self, st):
            os.rename(ix, ix + '.away')
            return real(self, st)
        st0 = w.state()
        with Patch((A._Audit, 'views', views_)):
            code, text = w.audit(*NIGHT)
        assert code == 2 and 'the last grouped item must finish its views' in w.unit('audit.compare')['reason'], text
        os.rename(ix + '.away', ix)
        assert w.state() == st0 and w.audit(*NIGHT)[0] == 0


def refused(w, *argv, says, **k):
    """An audit refused before anything of it was made: nothing served changed, no plan, no night judged."""
    st0 = w.state()
    code, text = w.audit(*argv, **k)
    assert code == 2 and says in text, (code, text)
    assert w.state() == st0 and not w.judged and not os.path.exists(os.path.join(w.out(), A.PLAN)), text
    return text


def test_refusals_at_the_plan():
    with World('plan') as w:
        refused(w, says='in ONE way')
        refused(w, *NIGHT, '--lsts', H1, says='in ONE way')
        refused(w, '--audit-nights', f'{H3}_{D1}', says=f'does not hold {H3}_{D1}')
        refused(w, '--audit-nights', 'yesterday', says='--audit-nights')
        refused(w, '--lsts', f'{H1},{H3}', says=f'no per-hour night of {H3}')
        refused(w, *NIGHT, ruling='R-UNKNOWN', says='not in catalog_sublst.AUDIT_RULINGS')
        refused(w, *NIGHT, reason='  ', says='say why')
        refused(w, *NIGHT, '--epochs', f'{H1}_{D1}', says='not its arguments')
        refused(w, *NIGHT, '--stages', 'commit', says='runs its stages in order')
        refused(w, *NIGHT, '--from', 'views', says='not its arguments: from_stage')
        code, text = w.audit(*NIGHT, name='../x')
        assert code == 2 and 'letters, digits' in text, text
        o = io.StringIO()
        with contextlib.redirect_stdout(o), contextlib.redirect_stderr(o):
            code = cli.main(['catalog', '--tier', 'sublst', '--cores', 'none', *NIGHT])
        assert code == 2 and '--audit-nights without --audit <id>' in o.getvalue(), o.getvalue()
        with Patch((CFG.catalog_sublst, 'AUDIT_RULINGS', {RULING: 'fitpos'})):
            refused(w, *NIGHT, says='has no separate calculation')
        # exclusion is absolute: a night excluded since is refused by name, also one the closure rule would add
        with Patch((Policy, 'WHOLE', ((H1, D2),))):
            refused(w, *NIGHT, says=f'excluded by data_decisions.csv since they were grouped: {H1}_{D2}')
            refused(w, '--audit-nights', f'{H1}_{D2}', says=f'{H1}_{D2}')
            # also a night of another hour, which the audit would carry into the grouping
            refused(w, '--audit-nights', f'{H2}_{D1}', says=f'nor carried into the audited grouping')
        # an item of the hour runs (its lock, shared); an item of another hour does not matter to the plan
        with IS.lst_lock(w.g, H1, 0, 'item 07h_2025-01-12'):
            refused(w, *NIGHT, says='an item of 07h is running')
        with IS.lst_lock(w.g, H2, 0, 'item 08h_2025-01-12'):
            assert w.audit(*NIGHT, '--dry-run')[0] == 0
        # the grouping run the replay starts from was cleaned away
        old = sorted(glob.glob(os.path.join(w.g, 'grouping_V.superseded_*')))      # the first is the all-nights run's
        os.rename(old[1], w.root + '/away')
        refused(w, *NIGHT, says='Its superseded folder must be put back')
        os.rename(w.root + '/away', old[1])
        p = GS.state_path(os.path.join(w.g, 'grouping_V.superseded_*', 'state_previous'), '10min', 'V')
        p = sorted(glob.glob(p))[0]
        os.rename(p, p + '.away')
        refused(w, *NIGHT, says='the grouping state before 07h 2025-01-10 is missing')
        os.rename(p + '.away', p)
        # a new all-nights catalog of an hour since the night was grouped
        d = os.path.join(w.dir(H1, D1), IS.GROUP_RECORD)
        doc = jload(d)
        jdump(d, dict(doc, hours=dict(doc['hours'], **{H3: '/elsewhere'})))
        refused(w, *NIGHT, says='the all-nights directories changed since')
        jdump(d, doc)
        assert w.audit(*NIGHT, '--dry-run')[0] == 0
        # the views of the last grouped item are not finished
        os.rename(w.dir(H1, D2) + '/' + DB.INDEX, w.dir(H1, D2) + '/x')
        refused(w, *NIGHT, says='has not finished its views')


def all_nights_again(w, change):
    """What the 10-minute switch does: the all-nights directory of H3 made again at its path, each row through ``change``, and
    one tier-wide regrouping of the hours and the nights appended so far, with its views."""
    rows = [row(n, H3, D0) for n, s in SOURCES.items() if (H3, D0) in s[5]]
    tables(w.all_nights(H3), [change(r) for r in rows])
    om = BG.Omission(os.path.join(w.dir(H1, D2), 'deep_omission', 'deep_omission.csv')).ref()
    IS.grouping_run(w.run(w.g), Unit(), w.g, {L: w.all_nights(L) for L in (H1, H2, H3)}, [[L, w.dir(L, n)] for L, n in w.order], om,
                    mode='regroup')
    views(w.run(w.dir(H1, D2)), types.SimpleNamespace(sublst_grouping=w.g, sublst_night=D2), f'{H1}_B', 'build,buildv,view')


def test_an_all_nights_pass_made_again_at_its_path_is_refused():
    """An hour's all-nights directory that a new search replaced AT THE SAME PATH and a tier-wide regrouping took in: the state a
    night grouped before it was appended to belongs to detections that are gone, or measured otherwise. The plan names the hour
    and counts them; so does an audit planned and rehearsed before it, at its commit. A regrouping of the same detections, and a
    night grouped after the new pass, can be audited."""
    with World('switched') as w:
        all_nights_again(w, dict)
        assert w.audit(*NIGHT, '--until', 'compare')[0] == 0
        all_nights_again(w, lambda r: dict(r, cand_id=r['cand_id'] + '9') if r['stokes'] == 'I' else dict(r, snr='7.777'))
        differ = f'and of the served one differ (LST, Stokes, detections: {H3} I (2), {H3} V (1))'
        st0 = w.state()
        code, text = w.audit(*NIGHT)
        assert code == 2 and f'3 detection(s) of the grouping before {H1} {D1} {differ}' in text and w.state() == st0, (code, text)
        w.judged[:] = []
        code, text = w.audit(*NIGHT, name='a2')
        assert code == 2 and f'3 detection(s) of the grouping before {H1} {D1} {differ}' in text and w.state() == st0, (code, text)
        assert not w.judged and not os.path.exists(os.path.join(w.out('a2'), A.PLAN)), text
        w.append(H2, D2)
        assert w.audit('--audit-nights', f'{H2}_{D2}', '--dry-run', name='a3')[0] == 0


def test_an_excluded_carried_night_or_band_is_refused_by_name():
    """What the audit would carry into the grouping without judging it - another hour's night, a band of it, a band of an
    all-nights pass - and data_decisions.csv excludes now: refused at the plan, by name."""
    with World('carried_out') as w:
        with Patch((Policy, 'WHOLE', ((H2, D1),))):
            refused(w, *NIGHT, says=f'excluded by data_decisions.csv since they were grouped: {H2}_{D1}')
        with Patch((Policy, 'CELLS', ((H2, 'Red', D1),))):
            refused(w, *NIGHT, says=f'excludes now (LST, night, band, detections): {H2} {D1} Red (2)')
        with Patch((Policy, 'CELLS', ((H3, 'Red', D0),))):
            refused(w, *NIGHT, says=f'{H3} {D0} Red (2)')
        with Patch((Policy, 'CELLS', ((H2, 'Blue', D1),))):      # no detection of the grouping lies on it
            assert w.audit(*NIGHT, '--dry-run')[0] == 0


def test_a_band_excluded_since_leaves_when_its_night_is_judged_again():
    """A band excluded after its night was grouped: the plan accepts the audit that names the night, the judging drops the band
    (in the conformance step, or because it was searched again without the night), the gate names each served detection that
    goes and why; approved one by one, the completion test finds no excluded cell."""
    from exopipe.phase3.lib.catalog import tests_per_instant as PI
    assert PI._const('removal_rules', 'EXCLUDED') == EXCLUDED, 'the conformance step writes another reason'
    d = tmp('rules')
    wcsv(os.path.join(d, 'master_catalog_removed.csv'), ['cand_id', 'removal_reason'], [('a', EXCLUDED), ('b', 'duplicate')])
    got = {c: v['rule'] for c, v in A.night_verdicts(d, H1, {}, None).items()}
    assert got == {'a': 'excluded', 'b': 'conformance'}, got
    gone, low = [cid(n, H1, D1) for n in ('sky', 'pol')], cid('low', H1, D1)
    for again, why in ((False, EXCLUDED), (True, 'data_decisions.csv excludes its band of the night')):
        with World(f'band_out_{again}') as w, Patch((Policy, 'CELLS', ((H1, 'Red', D1),))), built_as(SEARCHED_AGAIN=again):
            st0 = w.state()
            code, text = w.audit(*NIGHT)
            c = jload(glob.glob(os.path.join(w.out(), 'staged', '*', A.COMPARE))[0])
            assert code == 2 and all(any(x.startswith(f'{i}: removed by excluded ({why})') for x in c['refused']) for i in gone), \
                (again, text, c['refused'])
            assert w.state() == st0
            with Patch((CFG.catalog_sublst, 'AUDIT_APPROVED_REMOVALS', tuple(('a1', c, 'R-X') for c in gone + [low]))):
                code, text = w.audit(*NIGHT)
            assert code == 0 and not {low, *gone} & set(w.det()) and 'verify exclusions: pass' in text, (again, text)


def test_an_hour_searched_under_another_size_rule_is_refused():
    """The night pass refuses an hour whose searches ran under another size rule than the configured one, and the view step the view
    of ANY such hour of the grouping, which another hour's new night can make it make again: the plan says so before a night is
    replayed, names every such hour and the way out."""
    with World('size') as w:
        for L in (H1, H2):
            wcsv(os.path.join(search(L, 'Red', 'I'), 'v_deep_ledger.csv'), ['key', 'value'], [])
        want = lambda c, L=None, S='IV': dict(rule='envelope', md5='e184ac13f6eb', version='size-rule-3') if L == H2 else rule_of(c)   # noqa: E731
        with Patch((size_rule, 'configured_record', want)):
            for argv in (('--lsts', f'{H1},{H2}'), ('--audit-nights', f'{H2}_{D1}')):
                refused(w, *argv, says=f'{H2} cannot be judged again yet')
            text = refused(w, '--lsts', H1, says=f'the view of {H2} cannot be made again')
            assert f'{H2} cannot be judged' not in text and f'the {H2} 10-minute searches, Stokes I, were searched' in text, text
        with Patch((size_rule, 'configured_record', lambda c, L=None, S='IV': want(c, H2, S))):
            text = refused(w, '--lsts', H1, says=f'the view of {H2} cannot be made again')
            assert f'{H1} cannot be judged again yet' in text, text
        assert w.audit('--lsts', H1, '--dry-run')[0] == 0


def test_each_stokes_has_its_own_size_limits():
    """Stokes V judged by a limits file of its own (search_sublst.SIZE_ENVELOPE_V), at an hour under the 'envelope' rule: an hour
    whose Stokes V was searched with the common file is refused, one searched with each Stokes' own is judged; a night whose merge
    recorded the common file is selected by --audit-differing for its Stokes V alone, one that recorded both files is not."""
    real, s = size_rule.configured_record, CFG.search_sublst
    with World('stokes_limits') as w, Patch(
            (size_rule, 'configured_record', real), (s, 'SIZE_RULE_BY_LST', dict(s.SIZE_RULE_BY_LST, **{H1: 'production', H2: 'envelope'})),
            (s, 'SIZE_ENVELOPE_V', 'exopipe/common/size_limits_v_sublst.json'), (s, 'SIZE_ENVELOPE_V_MD5', 'cc050e30e44a4d568a41195813f030ab')):
        own = {S: size_rule.configured_record('10min', H2, S) for S in 'IV'}
        assert own['I']['md5'] == s.SIZE_ENVELOPE_MD5 != own['V']['md5'] == s.SIZE_ENVELOPE_V_MD5
        run = {S: search(H2, 'Red', S) for S in 'IV'}

        def ran(**rule):
            for S, r in rule.items():
                wcsv(os.path.join(run[S], 'v_deep_ledger.csv'), ['key', 'value'], [])
                jdump(os.path.join(run[S], size_rule.RUN_RECORD), r)
        ran(I=own['I'], V=own['I'])
        text = refused(w, '--audit-nights', f'{H2}_{D1}', says=f'{H2} cannot be judged again yet')
        assert f'the {H2} 10-minute searches, Stokes V, were searched under the size rule' in text, text
        ran(V=own['V'])
        code, text = w.audit('--audit-nights', f'{H2}_{D1}', '--dry-run')
        assert code == 0, text

        def differ(rule):
            p = record.record_path(w.dir(H2, D1), 'catalog', f'{H2}_B.merge')
            jdump(p, dict(jload(p), meta=dict(size_rule=rule)))
            return [x for x in A.rules_differ(w.dir(H2, D1), H2, 'B') if x.startswith('size rule')]
        x, = differ(own['I'])
        assert x.startswith('size rule, Stokes V: recorded envelope') and own['I']['md5'][:12] in x and own['V']['md5'][:12] in x, x
        assert differ(size_rule.one_rule_of('10min', list(run.items()), lst=H2)) == []


def test_an_hour_without_a_lock_file_needs_the_operators_word():
    """No lock file: no item of this code ran for the hour, one of an older commit would run unseen. Refused, unless the operator
    says the feeder is stopped, which the plan and the commit then record; what was said for a rehearsal does not count for the
    commit."""
    with World('no_lock') as w:
        p = os.path.join(w.g, IS.LST_LOCK.format(lst=H1))
        os.rename(p, p + '.away')
        refused(w, *NIGHT, says='Stop the feeder')
        assert w.audit('--audit-nights', f'{H2}_{D1}', '--dry-run')[0] == 0      # only the audited hours' matter
        code, text = w.audit(*NIGHT, '--audit-feeder-stopped')
        assert code == 0 and 'the operator says the feeder is stopped' in text, text
        assert [jload(os.path.join(w.out(), n))['feeder_stopped'] for n in (A.PLAN, A.COMMIT)] == [True, True]
    with World('no_lock2') as w:
        os.remove(os.path.join(w.g, IS.LST_LOCK.format(lst=H1)))
        assert w.audit(*NIGHT, '--until', 'compare', '--audit-feeder-stopped')[0] == 0
        st0 = w.state()
        code, text = w.audit(*NIGHT)
        assert code == 2 and 'Stop the feeder' in text and w.state() == st0, text
        assert w.audit(*NIGHT, '--audit-feeder-stopped')[0] == 0


def test_a_running_item_of_an_audited_hour_is_refused():
    """The runner's record of a running item of an audited hour (older code takes no lock of the hour): refused at the plan and
    again under the commit's locks; items of other hours, other tiers, or ended ones do not matter."""
    def record_(job, name, status, step='catalog --tier sublst --incremental'):
        d = os.path.join(CFG.runner.JOBS_ROOT, job)
        jdump(os.path.join(d, 'job.json'), dict(chain='c', chain_steps=[step]))
        jdump(os.path.join(d, 'items', name + '.json'), dict(status=status, host='n1', pid=7, started='2025-01-12T00:00:00Z'))
        return os.path.join(d, 'items', name + '.json')
    with World('running') as w:
        for a in (('tenmin', f'{H2}_{D2}', 'running'), ('tenmin', f'{H1}_{D2}', 'done'), ('deep', f'{H1}_Red', 'running', 'catalog --tier deep'),
                  ('_code', f'{H1}_{D2}', 'running')):
            record_(*a)
        assert w.audit(*NIGHT, '--dry-run')[0] == 0
        p = record_('tenmin', f'{H1}_2025-01-12', 'running')
        refused(w, *NIGHT, says=f'job tenmin, item {H1}_2025-01-12: n1 pid 7')
        with open(p, 'w') as f:
            f.write('{')
        refused(w, *NIGHT, says='whether an item of the audited hours runs is unknown')
        os.remove(p)
        p = record_('deep', f'{H1}_2025-01-12', 'running', 'catalog --tier deep')
        job = os.path.join(CFG.runner.JOBS_ROOT, 'deep', 'job.json')
        assert w.audit(*NIGHT, '--dry-run')[0] == 0
        os.rename(job, job + '.away')                       # nothing says which tier the job is of
        refused(w, *NIGHT, says=f'job deep, item {H1}_')
        os.rename(job + '.away', job)
        os.remove(p)
        assert w.audit(*NIGHT, '--until', 'compare')[0] == 0
        st0, p = w.state(), record_('tenmin', f'{H1}_2025-01-12', 'running')
        code, text = w.audit(*NIGHT)
        assert code == 2 and f'item {H1}_2025-01-12: n1 pid 7' in text and w.state() == st0, text
        os.remove(p)
        assert w.audit(*NIGHT)[0] == 0


def stacks(w, lst, night, band, S, *windows):
    for k in windows:
        wcsv(os.path.join(w.root, 'stacks', lst, f'{lst}_{night}', band, S, f'sublst_x_w{k:02d}.fits'), ['x'], [])


def test_a_partly_run_search_is_named():
    """A search that ran on some windows of the night and not on others is a missing one; a window the search refused is not."""
    with World('partly') as w:
        stacks(w, H1, D1, 'Green', 'I', W, W + 1)
        stacks(w, H1, D1, 'Red', 'V', W, W + 1)
        with open(wcsv(os.path.join(search(H1, 'Red', 'V'), 'refusals', 'Red_excluded.csv'), [], []), 'w') as f:
            f.write(f'{H1},{D1}T{W + 1:02d},Red,V,the image is empty\n')
        refused(w, *NIGHT, says=f'{H1}_{D1}: Green I (1 of 2 windows never searched)')
        refused(w, *NIGHT, says='1 search(es) of 1 night(s) never ran')


def test_accepted_missing_searches_are_recorded():
    """The searches a night was judged without, once accepted: in the plan, in the night's own directory, in the commit and in the
    record of the completion test."""
    name = 'Green I (1 of 2 windows never searched)'
    with World('accepted') as w:
        stacks(w, H1, D2, 'Green', 'I', W, W + 1)
        code, text = w.audit(*NIGHT, '--audit-accept-missing-searches')
        assert code == 0, text
        n1, n2 = (jload(os.path.join(w.dir(H1, n), 'audited_night.json')) for n in (D1, D2))
        assert (n1['missing_searches'], n2['missing_searches'], n2['audit'], n2['ruling']) == ([], [name], 'a1', RULING), (n1, n2)
        assert [x['missing_searches'] for x in jload(os.path.join(w.out(), A.COMMIT))['nights']] == [[], [name]]
        assert jload(os.path.join(w.out(), A.VERIFY))['missing_searches'] == {f'{H1}_{D1}': [], f'{H1}_{D2}': [name]}
        assert f'judged without a search: {H1}_{D2}: {name}' in text, text


def test_a_search_missing_after_the_plan_is_refused():
    """A stack made after the plan, and a night appended after the rehearsal, whose searches are missing: refused by name, unless
    the command accepts them."""
    D3 = '2025-01-12'
    with World('stack_since') as w:
        assert w.audit(*NIGHT, '--until', 'plan')[0] == 0
        stacks(w, H1, D1, 'Blue', 'V', W + 1)
        code, text = w.audit(*NIGHT)
        assert code == 2 and f'{H1}_{D1}: 1 search(es) never ran' in w.unit(f'audit.replay.{H1}_{D1}')['reason'] and not w.judged, text
    with World('night_since') as w:
        assert w.audit(*NIGHT, '--until', 'compare')[0] == 0
        w.append(H1, D3)
        stacks(w, H1, D3, 'Blue', 'V', W + 1)
        st0 = w.state()
        code, text = w.audit(*NIGHT)
        assert code == 2 and 'Blue V' in w.unit(f'audit.replay.{H1}_{D3}')['reason'] and w.state() == st0, text
        assert w.judged == [f'{H1}_{D1}', f'{H1}_{D2}'], w.judged
        code, text = w.audit(*NIGHT, '--audit-accept-missing-searches')
        assert code == 0 and w.judged[2:] == [f'{H1}_{D3}'], text
        assert jload(os.path.join(w.out(), A.COMMIT))['nights'][2]['missing_searches'] == ['Blue V']


def test_a_night_searched_after_its_judgement_is_selected():
    """--audit-differing: also a night of the current rules whose searches ran, or ran again, after it was judged."""
    with World('searched_since') as w:
        assert w.audit('--audit-differing')[0] == 0
        code, text = w.audit('--audit-differing', '--dry-run', name='a2')
        assert code == 2 and 'nothing to audit' in text, text
        searched(H2, D1, bands=('Green',), stokes='V', windows=(W + 1,))
        code, text = w.audit('--audit-differing', '--dry-run', name='a2')
        assert code == 0 and f'{H2}_{D1}; searches that ran after the night was judged: Green V' in text and '1 night(s) judged' in text, text


def test_a_night_excluded_after_the_plan_is_not_judged():
    """The exclusions are read again for every night that is judged, from the file and not from an earlier reading of it."""
    with World('out_judge') as w:
        assert w.audit(*NIGHT, '--until', 'plan')[0] == 0
        with Patch((Policy, 'WHOLE', ((H1, D1),))):
            code, text = w.audit(*NIGHT)
        assert code == 2 and f'since they were grouped: {H1}_{D1}' in w.unit(f'audit.replay.{H1}_{D1}')['reason'] and not w.judged, text


def test_exclusions_go_by_the_night_of_a_window_date():
    """What the commit asks of a grouping's rows is the rule of the 10-minute dates (core.exclusions.night_of): a row dated by
    its window is excluded with its night, and one whose date names no night refuses."""
    det = lambda *nights: {str(i): dict(lst=H1, band='Red', night=n) for i, n in enumerate(nights)}               # noqa: E731
    for k, v in (('WHOLE', ((H1, D1),)), ('CELLS', ((H1, 'Red', D1),))):
        with Patch((Policy, k, v), (exclusions, 'for_tier', lambda tier, fresh=False, path=None: Policy())):
            got = A.excluded_cells(A.excluded_now(), det(D1, D1 + 'T02', D1 + 'T02', D2, D2 + 'T02'))
            assert got == {(H1, D1, 'Red'): 1, (H1, D1 + 'T02', 'Red'): 2}, got
            for rows, says in ((det(D1 + 'T02'), f'{H1} {D1}T02 Red (1)'), (det('20250110'), 'an exclusion was asked for the date')):
                try:
                    A._Audit.excluded_rows(rows, 'the audited grouping')
                except record.Refusal as e:
                    assert says in str(e), e
                else:
                    raise AssertionError(f'{rows} passed')


def test_what_is_excluded_after_the_rehearsal_is_not_served():
    """A night or a band excluded after the comparison - one that was judged again, one that was carried, one of an all-nights
    pass - is refused by the commit, by name; nothing served changes. Without it the same command commits. One excluded after the
    views is refused by the comparison already."""
    with World('out_commit') as w:
        assert w.audit(*NIGHT, '--until', 'views')[0] == 0
        with Patch((Policy, 'CELLS', ((H2, 'Red', D1),))):
            code, text = w.audit(*NIGHT, '--until', 'compare')
        assert code == 2 and f'{H2} {D1} Red (2)' in w.unit('audit.compare')['reason'], text
        assert w.audit(*NIGHT, '--until', 'compare')[0] == 0
        st0 = w.state()
        for k, v, says in (('WHOLE', ((H1, D2),), f'grouped: {H1}_{D2}'), ('WHOLE', ((H2, D1),), f'grouped: {H2}_{D1}'),
                           ('CELLS', ((H1, 'Red', D1),), f'{H1} {D1} Red (3)'), ('CELLS', ((H2, 'Red', D1),), f'{H2} {D1} Red (2)'),
                           ('CELLS', ((H3, 'Red', D0),), f'{H3} {D0} Red (2)')):
            with Patch((Policy, k, v)):
                code, text = w.audit(*NIGHT)
            assert code == 2 and says in text and w.state() == st0, (k, v, code, text)
        assert w.audit(*NIGHT)[0] == 0


def test_an_exclusion_made_before_the_locks_is_seen():
    """data_decisions.csv changed after the comparison of the same command: read again under the locks."""
    for k, v, says in (('WHOLE', ((H1, D1),), f'grouped: {H1}_{D1}'), ('CELLS', ((H2, 'Red', D1),), f'{H2} {D1} Red (2)')):
        with World('out_locks') as w, Patch((Policy, k, ())):
            real, st0 = A._Audit.manifest, w.state()

            def manifest(self, audited):
                setattr(Policy, k, v)
                return real(self, audited)
            with Patch((A._Audit, 'manifest', manifest)):
                code, text = w.audit(*NIGHT)
            assert code == 2 and says in w.unit('audit.commit')['reason'] and w.state() == st0, text


def test_missing_searches_are_named_and_excluded_bands_noted():
    """A window stack exists and the search's image ledger has no row of the night: named, refused unless accepted, and in the
    plan. No stack, no search to miss."""
    with World('searches') as w:
        c = CFG.catalog_sublst
        run = 'Run_' + c.LABEL.format(hh=H1[:2], arm='B')
        for n in (D1, D2):
            wcsv(os.path.join(w.root, 'stacks', H1, f'{H1}_{n}', 'Green', 'I', 'sublst_x_w03.fits'), ['x'], [])
        os.makedirs(os.path.join(w.root, 'stacks', H1, f'{H1}_{D1}', 'Blue', 'V'))
        wcsv(os.path.join(w.root, 'search_B', f'{H1}_Green_I', 'transients', run, 'v_deep_images.csv'), ['date'], [[f'{D1}T03']])
        refused(w, *NIGHT, says=f'1 search(es) of 1 night(s) never ran although a window stack exists')
        refused(w, *NIGHT, says=f'{H1}_{D2}: Green I')
        with Patch((Policy, 'CELLS', ((H1, 'Blue', D1),))):
            code, text = w.audit(*NIGHT, '--audit-accept-missing-searches', '--until', 'plan')
        assert code == 0 and 'searches that never ran: Green I' in text and f'{H1}_{D1}; excluded bands: Blue' in text, text
        p = jload(os.path.join(w.out(), A.PLAN))
        assert (p['missing_searches'], p['excluded_bands']) == ({f'{H1}_{D2}': ['Green I']}, {f'{H1}_{D1}': ['Blue']}), p


def test_every_night_judged_under_other_rules():
    """--audit-differing: the nights whose records name another floor or size rule; none after the audit; one whose size rule
    is not the configured one."""
    with World('differing') as w:
        code, text = w.audit('--audit-differing')
        assert code == 0 and w.judged == [f'{H1}_{D1}', f'{H2}_{D1}', f'{H1}_{D2}'], text
        assert 'no recorded elevation, current frame-mid/exact-altaz' in text, text
        w.judged.clear()
        code, text = w.audit('--audit-differing', name='a2')
        assert code == 2 and 'nothing to audit' in text, text
        with Patch((size_rule, 'configured_record',
                    lambda c, L=None, S='IV': dict(rule='envelope', md5='m', version='v') if L == H2 else rule_of(c))):
            code, text = w.audit('--audit-differing', '--dry-run', name='a2')
            assert code == 0 and f'{H2}_{D1}; size rule, Stokes I: recorded production' in text and '1 night(s) judged again' in text, text
            assert f'{H1}_' not in text, text


def test_a_second_audit():
    """An audit of audited nights: the replay starts from the records of the first; the link moves, the first audit's directory
    stays where it is; the record of verdicts holds both audits."""
    high = cid('high', H1, D1)
    with World('second') as w:
        assert w.audit(*NIGHT)[0] == 0
        first = os.path.realpath(w.dir(H1, D1))
        files = A.tree_files(first)
        w.only = dict(high='tier')
        with Patch((CFG.catalog_sublst, 'AUDIT_APPROVED_REMOVALS', (('a2', high, 'R-X'),))):
            code, text = w.audit(*NIGHT, name='a2', reason='another rule')
        assert code == 0 and high not in w.det(), text
        old = os.path.join(w.nights, A.SUPERSEDED, f'{H1}_B', f'{D1}.a2')
        assert os.path.islink(old) and os.path.realpath(old) == first and A.tree_files(first) == files
        assert os.path.realpath(w.dir(H1, D1)) == os.path.join(w.out('a2'), f'{H1}_B', D1)
        got = [(x['audit'], x['before'], x['after']) for x in rcsv(os.path.join(w.g, A.CHANGES)) if x['cand_id'] == high]
        assert got == [('a1', 'removed', 'kept'), ('a2', 'kept', 'removed')], got
        man = [x for x in rcsv(os.path.join(w.out('a2'), A.MANIFEST)) if x['kind'] == 'link' and not x['file']]
        assert {x['link_target'] for x in man} == {first, os.path.realpath(old[:-len(f'{D1}.a2')] + f'{D2}.a2')}, man
        # a third audit that begins at the night both carried: its state of before is the one the second audit's replay left
        code, text = w.audit('--audit-nights', f'{H2}_{D1}', name='a3', reason='a night carried twice')
        assert code == 0 and text.count(': pass:') == 7, text
        base = {S: jload(os.path.join(w.out('a3'), 'plan.json'))['base']['states'][S]['path'] for S in 'IV'}
        assert all(p.startswith(w.out('a2') + '/replay/') for p in base.values()), base


def test_an_interrupted_commit_rolls_forward():
    """The commit stopped at each of its steps: the served grouping holds the old nights or the audited ones, never a mixture, and
    the same command finishes it with the same result as an uninterrupted one."""
    def after(fn, n=1):
        k = []

        def f(src, dst, **kw):                              # the n-th link at an old night directory's path
            k.extend([1] * (os.path.dirname(dst) == os.path.dirname(w.dir(H1, D1))))
            if len(k) < n:
                return fn(src, dst, **kw)
            raise Stop(f'stopped at {fn.__name__}')
        return f
    real_group, real_views, real_link, real_write = IS.grouping_run, A._Audit.make_views, os.symlink, record.atomic_write_json

    def group(run, u, gdir, *a, **k):
        got = real_group(run, u, gdir, *a, **k)
        if gdir == w.g:
            raise Stop('stopped after the grouping run')
        return got

    def make_views(self, u, st, gdir, *a):
        if gdir == w.g:
            raise Stop('stopped before the views')
        return real_views(self, u, st, gdir, *a)

    def write(p, d, **k):
        if os.path.basename(p) == stop:
            raise Stop(f'stopped at {p}')
        return real_write(p, d, **k)
    want = None
    for name, patch, stop in [('none', (os, 'symlink', real_link), ''), ('intent', (record, 'atomic_write_json', write), A.INTENT),
                              ('grouping', (IS, 'grouping_run', group), ''), ('views', (A._Audit, 'make_views', make_views), ''),
                              ('link1', (os, 'symlink', after(real_link)), ''), ('link2', (os, 'symlink', after(real_link, 2)), ''),
                              ('commit', (record, 'atomic_write_json', write), A.COMMIT), ('record', (record, 'atomic_write_json', write), 'a1.json')]:
        with World('stop_' + name) as w:
            st0 = w.state()
            with Patch(patch):
                code, text = w.audit(*NIGHT)
            assert (code == 0) == (name == 'none') and (name == 'none' or str(code).startswith('stopped')), (name, code, text)
            held = [D for _L, D in GS.recorded_inputs(w.g, 'I')[1]]
            new = [os.path.join(w.out(), f'{H1}_B', n) for n in (D1, D2)]
            assert [x for x in held if x.startswith(w.out())] == ([] if name == 'intent' else new), (name, held)
            if name == 'intent':
                assert w.state() == st0
            if name != 'none':
                code, text = w.audit(*NIGHT)
                assert code == 0 and text.count(': pass:') == 8, (name, text)
            assert len(w.judged) == 2, (name, w.judged)
            got = ({c: x['identity_id'] for c, x in w.det().items()},
                   [[x[k] for k in A.CHANGE_COLS] for x in rcsv(os.path.join(w.g, A.CHANGES))],
                   sorted((x['lst'], x['night'], x['file'] and x['kind']) for x in rcsv(os.path.join(w.out(), A.MANIFEST))
                          if '_records' not in x['file']))
            want = want or got
            assert got == want, name


def grouping_renames(w, k, exc, on=False):
    """os.rename and os.replace that raise ``exc`` instead of the k-th move of an entry into the served grouping itself (states,
    tables, links, records of both Stokes), and ``on``: of every later one. The tables of the audit's own come after the switch."""
    n = []

    def wrap(real):
        def f(src, dst, **kw):
            if os.path.dirname(os.path.abspath(dst)) == w.g and not os.path.basename(dst).startswith('.') and os.path.basename(dst) != A.CHANGES:
                n.append(dst)
                if len(n) == k or on and len(n) > k:
                    raise exc
            return real(src, dst, **kw)
        return f
    return Patch((os, 'rename', wrap(os.rename)), (os, 'replace', wrap(os.replace)))


def test_a_commit_cut_off_inside_the_grouping_replacement():
    """The process ends at each move of the grouping's replacement in turn: no item groups on what it left, another audit is
    refused, `--until compare` of the same command puts the served grouping back as it was, and the command then commits."""
    with World('cut') as w:
        assert w.audit(*NIGHT, '--until', 'compare')[0] == 0
        st0, k, stuck = w.state(), 0, []

        def dies(*_a, **_k):
            raise Stop('cut off')
        with Patch((IS, 'grouping_run', dies)):              # nothing is replaced yet: only the marker stops an item
            assert w.audit(*NIGHT)[0] == 'cut off'
        msg = raises(AssertionError, w.append, H3, D1)
        assert 'the audit a1 was cut off while it replaced the grouping' in msg, msg
        code, text = w.audit(*NIGHT, '--until', 'compare')
        now = w.state()
        assert code == 0 and not {p for p in {*st0, *now} if p.startswith(w.g) and st0.get(p) != now.get(p)}, text
        u = w.unit('audit.restore')
        assert u['status'] == 'done' and len(u['outputs']) == 2 and 'the served grouping is put back from' in json.dumps(u['notes']), u
        st0 = now                                            # with the night directory of the item that was refused
        while True:
            k += 1
            with grouping_renames(w, k, Stop('cut off')):
                code, text = w.audit(*NIGHT)
            if code == 0:
                break
            assert code == 'cut off', (k, text)
            if k == 3:
                code, text = w.audit(*NIGHT, name='other')
                assert code == 2 and 'the audit a1 was cut off' in text, text
            code, text = w.audit(*NIGHT, '--until', 'compare')
            if code != 0 or w.state() != st0:
                stuck.append((k, text[-600:]))
                break
        assert k > 6 and not stuck, (k, stuck)
        assert len(w.judged) == 2 and ': pass:' in text and cid('low', H1, D1) not in w.det()
    with World('cut2') as w:                                # two audits were rehearsed, one was cut off
        assert w.audit(*NIGHT, '--until', 'compare')[0] == w.audit(*NIGHT, '--until', 'compare', name='other')[0] == 0
        with grouping_renames(w, 4, Stop('cut off')):
            assert w.audit(*NIGHT)[0] == 'cut off'
        st0 = w.state()
        code, text = w.audit(*NIGHT, name='other')
        assert code == 2 and 'the audit a1 was cut off' in text and w.state() == st0, text
        d = os.path.join(CFG.runner.JOBS_ROOT, 'tenmin')    # an item of the hour began since
        jdump(os.path.join(d, 'job.json'), dict(chain='c', chain_steps=['catalog --tier sublst --incremental']))
        p = os.path.join(d, 'items', f'{H1}_2025-01-12.json')
        jdump(p, dict(status='running', host='n1', pid=7, started='2025-01-12T00:00:00Z'))
        code, text = w.audit(*NIGHT)
        assert code == 2 and f'item {H1}_2025-01-12: n1 pid 7' in text and w.state() == st0, text
        os.remove(p)
        assert w.audit(*NIGHT)[0] == 0


def test_a_commit_that_fails_inside_the_grouping_replacement():
    """A move that fails (a full quota), each one in turn, is undone at once; when the undoing fails too, by the next command; both
    then commit."""
    import errno
    full = OSError(errno.EDQUOT, 'Disk quota exceeded')

    def fails(w, k, on=False):
        with grouping_renames(w, k, full, on):
            try:
                code, text = w.audit(*NIGHT)
            except OSError as e:
                code, text = 1, str(e)
        assert code == 0 or 'quota' in json.dumps(w.unit('audit.commit')), (k, code, text)
        return code != 0 and text
    with World('full') as w:
        assert w.audit(*NIGHT, '--until', 'compare')[0] == 0
        st0 = w.state()
        for k in (2, 5):
            text = fails(w, k, on=True)
            assert text and 'NOT put back' in json.dumps(w.unit('audit.commit')) and w.state() != st0, (k, text)
            code, text = w.audit(*NIGHT, '--until', 'compare')
            assert code == 0 and w.state() == st0, (k, text)
        k = 1
        while fails(w, k):
            assert w.state() == st0 and not os.path.exists(os.path.join(w.g, '.audit_switch.json')), k
            k += 1
        assert k > 6 and cid('low', H1, D1) not in w.det(), k


def test_the_copy_made_before_the_switch():
    """The copy of the served grouping: refused before anything is replaced when the disk has no room for it twice; one that was
    altered is not put back, and the marker stays; whole again, it is. A rehearsal that would put it back writes the served
    grouping, so it needs the leave to write there as a commit does."""
    with World('copy') as w:
        assert w.audit(*NIGHT, '--until', 'compare')[0] == 0
        st0 = w.state()
        with Patch((shutil, 'disk_usage', lambda p: types.SimpleNamespace(free=1000))):
            code, text = w.audit(*NIGHT)
        assert code == 2 and 'the copy of the served grouping made before it is replaced needs' in text and w.state() == st0, text
        real = A.copy_entries
        with Patch((A, 'copy_entries', lambda src, dst, names: real(src, dst, [n for n in names if n != 'grouping_V']))):
            code, text = w.audit(*NIGHT)
        assert code == 2 and 'is not the served grouping: grouping_V/' in text and w.state() == st0, text
        with grouping_renames(w, 4, Stop('cut off')):
            assert w.audit(*NIGHT)[0] == 'cut off'
        m, st1 = jload(os.path.join(w.g, GS.AUDIT_SWITCH)), w.state()
        with Patch((A._mods()[0], 'grouping_write_refusal', lambda p, cfg: 'no leave to write there.')):
            code, text = w.audit(*NIGHT, '--until', 'compare')
        assert code == 2 and f'has to put {w.g} back first: no leave to write there.' in text and w.state() == st1, text
        p = os.path.join(m['copy'], 'grouping_I', GS.DETECTIONS)
        b = open(p, 'rb').read()
        with open(p, 'ab') as f:
            f.write(b'x')
        code, text = w.audit(*NIGHT)
        assert code == 2 and 'grouping_I/detections.csv is different' in text and os.path.exists(os.path.join(w.g, GS.AUDIT_SWITCH)), text
        with open(p, 'wb') as f:
            f.write(b)
        os.rename(m['copy'], m['copy'] + '.away')
        code, text = w.audit(*NIGHT)
        assert code == 2 and 'cannot be put back from' in text and 'is missing' in text, text
        os.rename(m['copy'] + '.away', m['copy'])
        b = open(m['list'], 'rb').read()
        with open(m['list'], 'ab') as f:                    # the same rows, another file than the marker names
            f.write(b'\r\n')
        code, text = w.audit(*NIGHT)
        assert code == 2 and f'{m["list"]} changed' in text and os.path.exists(os.path.join(w.g, GS.AUDIT_SWITCH)), text
        with open(m['list'], 'wb') as f:
            f.write(b)
        assert w.audit(*NIGHT)[0] == 0 and not os.path.exists(os.path.join(w.g, GS.AUDIT_SWITCH))


def test_the_manifest_is_made_again_under_the_locks():
    """A file of an old night directory that changed between the first manifest and the locks: the manifest names what was moved."""
    with World('manifest2') as w:
        real, n, p = A._Audit.manifest, [], os.path.join(w.dir(H1, D1), 'master_catalog_refused.csv')

        def manifest(self, audited):
            out = real(self, audited)
            if not n:
                n.append(1)
                with open(p, 'a') as f:
                    f.write('x')
            return out
        with Patch((A._Audit, 'manifest', manifest)):
            code, text = w.audit(*NIGHT)
        assert code == 0 and 'verify manifest: pass' in text, text
        x, = [x for x in rcsv(os.path.join(w.out(), A.MANIFEST)) if (x['night'], x['file']) == (D1, 'master_catalog_refused.csv')]
        assert x['sha256'] == A._sha256(os.path.join(x['directory_after'], x['file'])), x


def test_an_old_night_directory_that_is_gone():
    """An old night directory that vanished during the commit and does not stand aside either: refused by name, no link is made."""
    with World('gone') as w:
        real = A._Audit.make_views

        def make_views(self, u, st, gdir, *a):
            if gdir == w.g:
                os.rename(w.dir(H1, D1), os.path.join(w.root, 'away'))
            return real(self, u, st, gdir, *a)
        with Patch((A._Audit, 'make_views', make_views)):
            code, text = w.audit(*NIGHT)
        assert code == 2 and 'the old night directory is gone' in text and not os.path.lexists(w.dir(H1, D1)), text
        os.rename(os.path.join(w.root, 'away'), w.dir(H1, D1))
        assert w.audit(*NIGHT)[0] == 0


def test_the_commit_serves_the_compared_table_only():
    """The grouping run in the served directory gives another table than the one compared: refused by name, the served grouping
    put back as it was, and nothing else of the served state touched; the same command refuses again. So does a commit that goes on
    after it was cut off behind the switch and finds another table than the compared one although no night was appended."""
    with World('other_table') as w:
        real = A._Audit.compare

        def compare(self, st):                              # the compared grouping is another one than the commit's run gives
            ok = real(self, st)
            st['tables']['V'] = dict(st['tables']['V'], sha1='0' * 40)
            return ok
        st0 = w.state()
        with Patch((A._Audit, 'compare', compare)):
            code, text = w.audit(*NIGHT)
        assert code == 2 and 'the served Stokes V would not be the one compared' in text and w.state() == st0, text
        with Patch((A._Audit, 'compare', compare)):
            code, text = w.audit(*NIGHT)
        assert code == 2 and 'the served Stokes V would not be the one compared' in text and w.state() == st0, text
        assert not os.path.exists(os.path.join(w.g, GS.AUDIT_SWITCH)) and len(glob.glob(os.path.join(w.g, '.audit_broken_a1_*'))) == 2

        def views(self, u, st, gdir, *a):
            if gdir == w.g:
                raise Stop('stopped before the views')
            return made(self, u, st, gdir, *a)
        made = A._Audit.make_views
        with Patch((A._Audit, 'make_views', views)):
            assert w.audit(*NIGHT)[0] == 'stopped before the views'
        p, st0 = os.path.join(w.out(), A.INTENT), w.state()
        st = jload(p)
        jdump(p, dict(st, tables=dict(st['tables'], V=dict(st['tables']['V'], sha1='0' * 40))))
        code, text = w.audit(*NIGHT)
        assert code == 2 and 'the served Stokes V table is not the one compared, although no night' in text and w.state() == st0, text
        jdump(p, st)
        assert w.audit(*NIGHT)[0] == 0


def test_a_night_appended_after_an_interrupted_commit():
    """The commit stopped after the grouping run and another item appended its night: the commit goes on behind it."""
    with World('stop_append') as w:
        real = A._Audit.make_views

        def make_views(self, u, st, gdir, *a):
            if gdir == w.g:
                raise Stop('stopped before the views')
            return real(self, u, st, gdir, *a)
        with Patch((A._Audit, 'make_views', make_views)):
            assert w.audit(*NIGHT)[0] != 0
        w.append(H2, D2)
        code, text = w.audit(*NIGHT)
        assert code == 0 and text.count(': pass:') == 8 and cid('next', H2, D2) in w.det(), text


def test_the_commit_and_the_items_exclude_each_other():
    """While the audit commits no item of an audited hour starts and no item groups; while one runs the commit refuses."""
    with World('locks') as w:
        real, seen = A._Audit.commit, []

        def commit(self, st):
            for fn, a in ((IS.lst_lock, (w.g, H1, 0, 'an item')), (IS.night_lock, (w.g, 0, 'an item'))):
                seen.append(raises(GS.StageRefusal, lambda: fn(*a).__enter__()))
            with IS.lst_lock(w.g, H2, 0, 'an item'):       # another hour's item may be judging its night
                return real(self, st)
        with Patch((A._Audit, 'commit', commit)):
            assert w.audit(*NIGHT)[0] == 0 and len(seen) == 2
    with World('locks2') as w:
        st0, real = w.state(), A._Audit.manifest
        with contextlib.ExitStack() as held:

            def manifest(self, audited):                    # an item of 07h starts after the plan
                held.enter_context(IS.lst_lock(w.g, H1, 0, 'item 07h_2025-01-12'))
                return real(self, audited)
            with Patch((A._Audit, 'manifest', manifest)):
                code, text = w.audit(*NIGHT)
            assert code == 2 and w.state() == st0, text


def test_the_completion_test_fails_on_wrong_content():
    """Each part of the completion test on a committed audit: whole, then with one file altered."""
    with World('verify') as w:
        assert w.audit(*NIGHT)[0] == 0
        new, old = (os.path.join(w.out(), f'{H1}_B', D1), os.path.join(w.nights, A.SUPERSEDED, f'{H1}_B', f'{D1}.a1'))
        view = os.path.join(w.out(), f'{H1}_B', D2, 'views', H1, DB.CAT.format(tag='noveto', key='I_sb'), 'Red' + DB.MEMBERS)

        def failed():
            code, text = w.audit('--stages', 'verify')
            bad = [t['name'] for t in jload(os.path.join(w.out(), A.VERIFY))['tests'] if not t['passed']]
            assert (code == 0) == (not bad), text
            return bad, text

        def altered(path, edit):
            keep, b = path + '.keep', open(path, 'rb').read() if os.path.exists(path) else None
            edit(path)
            got = failed()
            os.remove(path) if b is None else open(path, 'wb').write(b)
            assert not os.path.exists(keep)
            return got
        master, floor = os.path.join(new, 'master_catalog.csv'), os.path.join(new, 'master_catalog_elevation_floor.csv')
        el = f'elevation.{H1}_{D1}'
        assert failed()[0] == []
        rows = {n: x for p in (master, floor) for x in rcsv(p) for n in SOURCES if x['cand_id'] == cid(n, H1, D1)}
        bad, text = altered(floor, lambda p: wcsv(p, COLS, [x for x in rcsv(p) if x['cand_id'] != cid('low', H1, D1)]))
        assert bad == [el] and 'has no verdict' in text, (bad, text)
        bad, text = altered(floor, lambda p: wcsv(p, COLS, [dict(rows['sky'], cand_id=x['cand_id']) if x['cand_id'] == cid('low', H1, D1)
                                                           else x for x in rcsv(p)]))
        assert bad == [el] and 'removed at 40.0' in text, (bad, text)
        bad, text = altered(master, lambda p: wcsv(p, COLS, [dict(x, dec=rows['low']['dec']) if x['cand_id'] == cid('high', H1, D1) else x
                                                            for x in rcsv(p)]))
        assert bad == [el] and 'kept at 24.' in text, (bad, text)
        bad, text = altered(master, lambda p: wcsv(p, COLS, [x for x in rcsv(p) if x['cand_id'] != cid('high', H1, D1)]))
        assert 'grouping' in bad and 'kept in the night' in text, (bad, text)
        merged = os.path.join(new, '_records', 'catalog', f'{H1}_B', 'stage_merge', 'master_catalog.csv')
        bad, text = altered(merged, os.remove)               # what the searches gave: without it nothing says every row is judged
        assert bad == [el] and 'stage_merge/master_catalog.csv is missing' in text, (bad, text)
        bad, text = altered(os.path.join(old, 'master_catalog.csv'), lambda p: open(p, 'a').write('x'))
        assert bad == ['manifest'] and 'changed' in text, (bad, text)
        bad, text = altered(os.path.join(old, 'extra'), lambda p: open(p, 'w').write('x'))
        assert bad == ['manifest'] and 'extra: not in the manifest' in text, (bad, text)
        bad, text = altered(os.path.join(old, 'master_catalog.csv'), os.remove)
        assert bad == ['manifest'] and 'missing' in text, (bad, text)
        bad, text = altered(os.path.join(w.out(), A.MANIFEST), lambda p: wcsv(p, A.MANIFEST_COLS, rcsv(p)[1:]))
        assert bad == ['manifest'] and 'changed since the commit' in text, (bad, text)
        bad, text = altered(view, lambda p: open(p, 'a').write(f'{rcsv(p)[0]["source_id"]},{cid("low", H1, D1)}\n'))
        assert bad == ['views'] and 'is not in the grouping' in text, (bad, text)
        plan = os.path.join(w.out(), A.PLAN)                 # a night the grouping held at the plan and lost since
        bad, text = altered(plan, lambda p: jdump(p, {**jload(p), 'sequence': jload(p)['sequence'] + [[H2, D2, '/n']]}))
        assert bad == ['grouping'] and f'{H2} {D2}, grouped at the plan, is not grouped' in text, (bad, text)
        with Patch((TS, 'window_times', lambda *a: None)):
            TS._WINDOW_TIMES.clear()
            bad, text = failed()
            assert bad == [el, f'elevation.{H1}_{D2}'] and 'no window image' in text, (bad, text)
        assert failed()[0] == []


def test_the_completion_test_reads_every_served_part():
    """The commit's record, the paths of the nights, the served list of changes, the views, the merge tables, the exclusions: one
    wrong at a time fails the test that is named, and only a whole audit passes."""
    with World('verify2') as w:
        assert w.audit(*NIGHT)[0] == 0
        new = os.path.join(w.out(), f'{H1}_B', D1)
        old = os.path.join(w.nights, A.SUPERSEDED, f'{H1}_B', f'{D1}.a1')
        com, served = os.path.join(w.out(), A.COMMIT), os.path.join(w.g, A.AUDITS, 'a1.json')
        carrier = os.path.join(w.out(), f'{H1}_B', D2)
        view = os.path.join(carrier, 'views', H1, DB.CAT.format(tag='noveto', key='I_sb'), 'Red')
        merged = os.path.join(new, '_records', 'catalog', f'{H1}_B', 'stage_merge', 'master_catalog.csv')
        el, changes, wrong = f'elevation.{H1}_{D1}', os.path.join(w.g, A.CHANGES), []

        def failed(want, what, says=''):
            code, text = w.audit('--stages', 'verify')
            bad = [t['name'] for t in jload(os.path.join(w.out(), A.VERIFY))['tests'] if not t['passed']]
            if (want is None and (code, bad) != (0, [])) or (want and (code == 0 or want not in bad or says not in text)):
                wrong.append((what, want, code, bad, text[-500:] if want in bad else ''))

        def altered(want, what, edit, *paths, says=''):
            was = {p: open(p, 'rb').read() for p in paths}
            for p in paths:
                edit(p)
            failed(want, what, says)
            for p, b in was.items():
                with open(p, 'wb') as f:
                    f.write(b)
        failed(None, 'a whole audit')
        one = lambda p: jdump(p, {**jload(p), 'nights': jload(p)['nights'][:1]})                                 # noqa: E731
        altered('commit', 'the commit names one of two nights', one, com, served)
        altered('commit', 'the served copy of the commit is another one', one, served)
        altered('commit', "no record in the audited night's directory", os.remove, os.path.join(new, 'audited_night.json'))
        for what, to in (('the path of a night is missing', None), ('the path of a night leads to the old directory', old)):
            os.remove(w.dir(H1, D1))
            if to:
                os.symlink(to, w.dir(H1, D1))
            failed('commit', what)
            if to:
                os.remove(w.dir(H1, D1))
            os.symlink(new, w.dir(H1, D1))
        os.rename(old, old + '.away')
        failed('commit', 'an old directory is gone', f'its old directory {old}')
        failed('manifest', 'the files of an old directory are gone', 'missing')
        os.rename(old + '.away', old)
        altered('changes', 'no served list of changes', os.remove, changes, says=f'{changes} is missing')
        both = lambda p: wcsv(p, A.CHANGE_COLS, rcsv(p)[1:])                                                     # noqa: E731
        altered('changes', 'the compared list of changes is altered too', both, changes, os.path.join(jload(com)['staged'], A.CHANGES),
                says='is not the table compared')
        altered('changes', 'the served list of changes lacks a row', lambda p: wcsv(p, A.CHANGE_COLS, rcsv(p)[1:]), changes)
        altered('views', 'a view without its sources', os.remove, view + '_sources_survivors.csv')
        altered('views', 'a view without its members', os.remove, view + DB.MEMBERS)
        altered('views', 'a view with neither', os.remove, view + '_sources_survivors.csv', view + DB.MEMBERS)
        altered('views', 'a view that lacks a surviving source', lambda p: wcsv(p, list(rcsv(p)[0]), rcsv(p)[1:]),
                view + '_sources_survivors.csv', says='no longer holds the')
        altered('views', 'no index of the views', os.remove, os.path.join(carrier, DB.INDEX), says='no views under the served tables')
        altered('views', 'the commit names no view', lambda p: jdump(p, {**jload(p), 'view_digests': {}}), com, served,
                says='the commit does not name the view of every hour compared')

        def later(p):                                       # a later item has made the view of the hour again, without its members
            if p in (com, served):
                x = jload(p)
                x['view_digests'][H1]['root'] = '/an/earlier/view'
                return jdump(p, x)
            edit(p)
        for x in (DB.MEMBERS, '_sources_survivors.csv', '_sources_master.csv'):
            edit = os.remove
            altered('views', f'a later view without {x}', later, com, served, view + x, says=f'WRONG: {H1}: I_sb/Red: no Red{x}')
        for x, row, says in ((DB.MEMBERS, -2, 'Jlisted has no member'), (DB.MEMBERS, -1, 'Jremoved has no member'),
                             ('_sources_removed_gate78.csv', 0, 'member rows of Jremoved, no such'),
                             ('_sources_master.csv', -1, 'member rows of Jlisted, no such'),
                             ('_sources_master.csv', 0, 'survives and is not in the master list')):
            edit = lambda p: wcsv(p, list(rcsv(p)[0]), [r for i, r in enumerate(rcsv(p)) if i != row % len(rcsv(p))])  # noqa: E731,B023
            altered('views', f'a later view, {x} without its row {row}', later, com, served, view + x, says=says)
        stacks(w, H1, D1, 'Green', 'I', W + 1)
        failed('commit', 'a window that no search of the night names', f'{H1}_{D1}: judged without Green I')
        os.remove(os.path.join(w.root, 'stacks', H1, f'{H1}_{D1}', 'Green', 'I', f'sublst_x_w{W + 1:02d}.fits'))
        runs = glob.glob(A.search_run(H1, '*', '[IV]', 'B', CFG, new))
        for p in runs:
            os.rename(p, p + '.away')
        failed(el, 'the searches of the night are gone', f'{new} holds no search of the night')
        for p in runs:
            os.rename(p + '.away', p)
        altered(el, 'an empty merge table', lambda p: wcsv(p, COLS, []), merged, says='of the searches is not in the merged table')
        more = lambda p: wcsv(p, COLS, rcsv(p) + [dict(rcsv(p)[0], cand_id=f'I1_{H1}_{D1}T03_Red_0099')])         # noqa: E731
        altered('grouping', 'a kept detection the grouping lacks', more, os.path.join(new, 'master_catalog.csv'), says='kept in the night')
        real, twin = A._Audit.read, os.path.join(w.root, 'twin', D1)
        os.makedirs(os.path.dirname(twin))
        os.symlink(new, twin)                               # the same tables under another path

        def read(self, gdir):
            g = real(self, gdir)
            return dict(g, nights=[[L, twin if D == new else D] for L, D in g['nights']])
        with Patch((A._Audit, 'read', read)):
            failed('grouping', 'the night is grouped from another directory', f'is grouped from {twin}')
        for k, v, says in (('WHOLE', ((H2, D1),), f'{H2} {D1} (the whole night)'), ('CELLS', ((H1, 'Red', D1),), f'{H1} {D1} Red: '),
                           ('CELLS', ((H3, 'Red', D0),), f'{H3} {D0} Red: ')):
            with Patch((Policy, k, v)):
                failed('exclusions', f'{v} excluded since', 'WRONG, excluded now: ' + says)
        failed(None, 'whole again')
        assert not wrong, '\n' + '\n'.join(map(repr, wrong))


def test_the_separate_elevation():
    """The completion test's own calculation against the floor's over the sky: within its stated tolerance; and different code."""
    rng = np.random.RandomState(1)
    ra, dec = rng.uniform(0, 360, 400), np.degrees(np.arcsin(rng.uniform(-1, 1, 400)))
    for n in (D0, D1, D2):
        t = mid(H1, n)
        d = A.elevation_separate_deg(ra, dec, t) - astrometry.elevation_exact_deg(ra, dec, np.full(400, t))
        assert 0 < np.max(np.abs(d)) < A.ELEV_TOL_DEG, np.max(np.abs(d))


def test_the_manifest_reads_changed_files_again():
    d = tmp('manifest')
    for n, x in (('a', 'one'), ('b/c', 'two'), ('b/d', 'three')):
        os.makedirs(os.path.dirname(os.path.join(d, n)), exist_ok=True)
        with open(os.path.join(d, n), 'w') as f:
            f.write(x)
    os.symlink('b', os.path.join(d, 'l'))
    first = A.tree_files(d)
    assert [(f['file'], f['kind'], f['link_target']) for f in first] == [('a', 'file', ''), ('l', 'link', 'b'), ('b/c', 'file', ''),
                                                                      ('b/d', 'file', '')], first
    assert first[2]['sha256'] == hashlib.sha256(b'two').hexdigest()
    known = {f['file']: {k: str(v) for k, v in f.items()} for f in first}
    with open(os.path.join(d, 'b', 'c'), 'w') as f:                  # the same size, a later time
        f.write('TWO')
    os.utime(os.path.join(d, 'b', 'c'), ns=(1, first[2]['mtime_ns'] + 1))
    read = []
    real = A._sha256
    with Patch((A, '_sha256', lambda p: (read.append(os.path.relpath(p, d)), real(p))[1])):
        again = A.tree_files(d, known)
    assert read == ['b/c'] and again[2]['sha256'] == hashlib.sha256(b'TWO').hexdigest(), read
    assert [f['sha256'] for f in again if f['file'] != 'b/c'] == [f['sha256'] for f in first if f['file'] != 'b/c']


def test_the_content_tests_of_the_records():
    """Each record passes its content test as the audit wrote it and fails with one claim altered."""
    with World('content') as w:
        assert w.audit(*NIGHT)[0] == 0
        o, st = w.out(), glob.glob(os.path.join(w.out(), 'staged', '*'))[0]

        def ok(cls, p):
            r = validate.run(cls, p)
            assert len(r) == 1
            return r[0]['passed'], r[0]['detail']

        def no(cls, p, says, **claims):
            q = p + '.x'
            jdump(q, {k: (f(jload(p)[k]) if callable(f) else f) for k, f in {**{k: v for k, v in jload(p).items()}, **claims}.items()})
            good, detail = ok(cls, q)
            os.remove(q)
            assert not good and says in detail, (cls, says, good, detail)
        plan, replay, comp, com, ver = (os.path.join(o, A.PLAN), os.path.join(o, A.REPLAY), os.path.join(st, A.COMPARE),
                                        os.path.join(o, A.COMMIT), os.path.join(o, A.VERIFY))
        for cls, p in (('audit_plan', plan), ('audit_replay', replay), ('audit_compare', comp), ('audit_commit', com), ('audit_verify', ver),
                       ('audit_manifest', os.path.join(o, A.MANIFEST)), ('verdict_changes', os.path.join(w.g, A.CHANGES))):
            assert ok(cls, p)[0], ok(cls, p)
        no('audit_plan', plan, 'no reason', reason='')
        no('audit_plan', plan, 'judged again', nights=lambda x: x[:1])
        no('audit_plan', plan, 'the first audited one is number 1', base=lambda x: dict(x, nights=1))
        no('audit_plan', plan, 'were not accepted', missing_searches={f'{H1}_{D1}': ['Red I']})
        no('audit_plan', plan, 'nights not judged', missing_searches={f'{H2}_{D1}': ['Red I']}, missing_searches_accepted=True)
        no('audit_replay', replay, 'in order', nights=lambda x: x[::-1])
        no('audit_replay', replay, 'other tables', tables=lambda x: dict(x, I=x['V']))
        no('audit_replay', replay, 'no /', nights=lambda x: [dict(y, records='/nowhere') for y in x])
        no('audit_compare', comp, 'refused', refused=['x'])
        no('audit_compare', comp, 'by the groupings', detections=lambda x: dict(x, removed=3))
        no('audit_compare', comp, 'table changed', tables=lambda x: dict(x, I=dict(x['I'], sha1='0')))
        no('audit_compare', comp, 'changed', changes_csv=lambda x: dict(x, sha256='0'))
        no('audit_commit', com, 'is missing', nights=lambda x: [dict(y, superseded='/nowhere') for y in x])
        no('audit_commit', com, 'is not', nights=lambda x: [dict(y, dir='/nowhere') for y in x])
        no('audit_commit', com, 'it names 1 night(s), 2 were judged again', nights=lambda x: x[:1])
        no('audit_compare', comp, '0 source name(s) changed by the rows, 1 by the views', sources_renamed=1)
        for k in ('commit', 'changes', 'exclusions'):
            no('audit_verify', ver, f'no {k} test', tests=lambda x: [t for t in x if t['name'] != k])
        no('audit_commit', com, 'not the one named', manifest=lambda x: dict(x, sha256='0'))
        no('audit_verify', ver, 'no views test', tests=lambda x: x[:-1])
        no('audit_verify', ver, 'wrong', tests=lambda x: x[:-1] + [dict(x[-1], passed=False, detail='wrong')])
        for cls, p, cols, says, edit in (
                ('audit_manifest', os.path.join(o, A.MANIFEST), A.MANIFEST_COLS, 'different', lambda x: x + x[:1]),
                ('audit_manifest', os.path.join(o, A.MANIFEST), A.MANIFEST_COLS, 'incomplete', lambda x: [dict(x[0], sha256='')] + x[1:]),
                ('verdict_changes', os.path.join(w.g, A.CHANGES), A.CHANGE_COLS, 'two rows', lambda x: x + x[:1]),
                ('verdict_changes', os.path.join(w.g, A.CHANGES), A.CHANGE_COLS, 'without a change', lambda x: [dict(x[0], audit_date='')] + x[1:]),
                ('verdict_changes', os.path.join(w.g, A.CHANGES), A.CHANGE_COLS[:-1], 'columns', lambda x: x)):
            q = wcsv(p + '.x', cols, edit(rcsv(p)))
            good, detail = ok(cls, q)
            os.remove(q)
            assert not good and says in detail, (cls, says, detail)


def test_the_note_on_the_pages():
    """copy_table puts the table beside the pages of a build; html_for says "Verdict changed at audit <date>" for the identity a
    removed detection left or a readmitted one joined, escapes what it writes, and says nothing elsewhere."""
    from exopipe.phase3.lib.serve import audit_note, label_identity, stokes_banner
    with World('note') as w:
        det0 = w.det()
        run = os.path.join(w.root, 'served', 'Run_SLST07B')
        os.makedirs(run)
        page = types.SimpleNamespace(entry=None)
        out = []
        u = types.SimpleNamespace(add_output=lambda p, cls, **k: out.append((p, cls)))
        assert audit_note.copy_table(w.g, run, u) is None and not out
        merged = {}
        with Patch((stokes_banner, 'run_dir', lambda entry: run), (label_identity, 'merge_map', lambda p: merged)):
            pair, sky = det0[cid('pair', H1, D1)]['identity_id'], det0[cid('sky', H1, D1)]['identity_id']
            assert audit_note.html_for(page, 'S1', [pair]) == ''
            assert w.audit(*NIGHT, reason='the <exact> floor')[0] == 0
            assert audit_note.html_for(page, 'S1', [pair]) == ''     # served by the build that copies the table, not before
            assert audit_note.copy_table(w.g, run, u) == os.path.join(run, A.CHANGES) and out == [(os.path.join(run, A.CHANGES), 'verdict_changes')]
            h = audit_note.html_for(page, 'S1', [pair])
            assert 'Verdict changed at audit 2025-02-01</b>' in h and f'{H1} {D1} Green Stokes V' in h and 'exact elevation 24.80 deg' in h, h
            assert 'the &lt;exact&gt; floor' in h and '<exact>' not in h and RULING in h and 'removed (elevation' in h, h
            h = audit_note.html_for(page, 'S2', [w.det()[cid('high', H1, D1)]['identity_id']])
            assert 'readmitted (it had been removed: elevation' in h, h
            assert audit_note.html_for(page, 'S3', [sky]) == '' and audit_note.html_for(page, 'S4', []) == ''
        merged[pair] = sky                                   # an identity merged into another since: its successor's page
        page = types.SimpleNamespace(entry=None)
        with Patch((stokes_banner, 'run_dir', lambda entry: run), (label_identity, 'merge_map', lambda p: merged)):
            assert 'Verdict changed' in audit_note.html_for(page, 'S3', [sky])


def test_the_grouping_takes_a_partition_and_keeps_the_served_ids():
    """grouping.group_catalog(mode='audit'): the partition is the one handed over, the IDs are the served state's (the group
    holding most of an identity keeps its number; a piece split off gets a new one, never used before); a partition of other
    detections, or of the same ones measured differently, is refused."""
    d, nights = tmp('partition'), [f'2025-01-{k:02d}' for k in range(1, 6)]
    with Patch((GI, 'common_frame', lambda det, tier, pertie=None: (det['ra'], det['dec'], np.zeros(len(det['ra'])),
                                                                    np.zeros(len(det['ra'])), 'test'))):
        tables(d, [row(n, H1, x) for n in ('sky', 'high', 'set') for x in nights])
        det = GS.load_det('10min', 'I', os.path.join(d, 'master_catalog.csv'), os.path.join(d, 'pertie', 'pertie_detections.csv'))
    served = G.group_catalog(det, '10min', 'I', run_label='served', mode='batch').state
    sid = {n: {served.assign[cid(n, H1, x)][0] for x in nights} for n in ('sky', 'high', 'set')}
    assert [len(v) for v in sid.values()] == [1, 1, 1] and len(set.union(*sid.values())) == 3, sid
    sid = {n: next(iter(v)) for n, v in sid.items()}
    cut = copy.deepcopy(served)                              # the replay's: `sky` in pieces of 3 and 2 nights, `high` with `set`

    def regroup(c, i, m):
        cut.assign[c] = (i, m) + tuple(cut.assign[c][2:])
    new = [cut.issue(lv, 'replay') for lv in G.LEVELS]
    for x in nights[3:]:
        regroup(cid('sky', H1, x), *new)
    for x in nights:
        regroup(cid('high', H1, x), *cut.assign[cid('set', H1, x)][:2])
    if cut.approved is not None:                             # with the same-window step: each identity its own approved-level group
        cut.approved = {c: G._seq_of(a[0]) for c, a in cut.assign.items()}
    if cut.same_window is not None:                          # with the last step: the same groups before it
        cut.same_window = dict(cut.approved)
    before = copy.deepcopy(served.__dict__)
    r = G.group_catalog(det, '10min', 'I', state=served, run_label='audit', mode='audit', partition=cut)
    assert served.__dict__ == before                         # the state handed over is not changed
    got = r.state.assign
    piece = {got[cid('sky', H1, x)][0] for x in nights[3:]}
    keep = min(sid['high'], sid['set'], key=G._seq_of)
    assert {got[cid('sky', H1, x)][0] for x in nights[:3]} == {sid['sky']}, got
    assert len(piece) == 1 and not piece & set(before['ids']) and r.state.ids[next(iter(piece))]['created'] == 'audit', piece
    assert {got[cid(n, H1, x)][0] for n in ('high', 'set') for x in nights} == {keep}, (keep, got)
    gone = ({sid['high'], sid['set']} - {keep}).pop()
    assert (r.state.ids[gone]['status'], r.state.ids[gone]['into']) == ('merged', keep)
    what = {(e['event'], e.get('id')) for e in r.events if e.get('level') == 'identity' and e['event'] != 'move'}
    assert what == {('split', sid['sky']), ('merge', keep)}, what
    assert r.summary['mode'] == 'audit' and r.summary['n_det'] == 15
    says = lambda msg, **k: (lambda m: m if msg in m else (_ for _ in ()).throw(AssertionError(m)))(    # noqa: E731
        raises(G.GroupingRefused, G.group_catalog, det, '10min', k.pop('stokes', 'I'), **{**dict(state=k.pop('state', served),
                                                                                                mode='audit'), **k}))
    says('none is given')
    says("only 'audit' takes one", mode='regroup', partition=cut)
    says('given for 10min V', stokes='V', state=None, partition=cut)
    less = copy.deepcopy(cut)
    a = less.assign.pop(cid('sky', H1, nights[0]))
    m = says('not one of these detections', partition=less)
    assert '1 detection(s) it does not hold' in m and '0 it holds' in m, m
    less.assign['another'] = a
    assert '1 it holds that are not grouped' in says('not one of these detections', partition=less)
    other = copy.deepcopy(cut)
    a = other.assign[cid('sky', H1, nights[0])]
    other.assign[cid('sky', H1, nights[0])] = a[:2] + (tuple(a[2][:-1]) + ('99.9',),) + tuple(a[3:])
    says('measured differently', partition=other)


def test_the_verdicts_of_a_night_are_carried():
    """deep_omission.carry_night: the rows a night appended to its decision table are appended, byte for byte, to another table
    with the night's cells; a table that rates the night already takes nothing; anything but that night's own rows is refused."""
    d = tmp('carry')
    om = wcsv(os.path.join(d, 'omission', 'deep_omission.csv'), OM_COLS, [[H1, 'Red', D0, 'I', 'KEEP', 'all nights']])
    BG.write_cells(om, {(L, b, D0, S): 1 for L in (H1, H2) for b in ('Red', 'Green') for S in 'IV'})
    P0 = BG.Omission(om).ref()
    T1 = verdicts(P0, H1, D1, os.path.join(d, 'n1'))         # served: 07h D1, then 08h D1
    verdicts(T1, H2, D1, os.path.join(d, 'n2'))
    rec2 = os.path.join(d, 'n2', DO.APPEND_RECORD)
    R1 = verdicts(P0, H1, D1, os.path.join(d, 'r1'))         # the replay's 07h D1: the table its successor is carried to
    with open(R1['path'], 'a') as f:                         # ... with one verdict more than the served one's
        f.write(f'{H1},Red,{D1},V,OMIT,only in the replay\n')
    n = {k: int(v or 0) for k, v in BG.Omission(T1['path']).detections.items()}
    BG.write_cells(R1['path'], n)
    R1 = BG.Omission(R1['path']).ref()
    s = DO.carry_night(R1, H2, D1, rec2, os.path.join(d, 'r2'))
    got = open(s['table']['path'], 'rb').read()
    assert got == open(R1['path'], 'rb').read() + f'{H2},Blue,{D1},I,OMIT,the deep search refused the cell\n'.encode(), got
    V, Q = BG.Omission(s['table']['path']), BG.Omission(R1['path'])
    assert V.cells - Q.cells == {(H2, b, D1, S) for b in ('Red', 'Green', 'Blue') for S in 'IV'} and not Q.cells - V.cells
    assert (s['status'], s['appended_rows'], s['appended_cells']) == ('carried', 1, 6) and jload(os.path.join(d, 'r2', DO.APPEND_RECORD))['status'] == 'carried'
    again = DO.carry_night(R1, H2, D1, os.path.join(d, 'r2', DO.APPEND_RECORD), os.path.join(d, 'r3'))    # a carried night, carried
    assert again['status'] == 'carried' and open(again['table']['path'], 'rb').read() == got
    c = DO.carry_night(s['table'], H2, D1, rec2, os.path.join(d, 'r4'))
    assert (c['status'], c['appended_rows'], c['table']) == ('covered', 0, s['table']) and not os.path.exists(os.path.join(d, 'r4'))

    def no(says, record_=rec2, lst=H2, night=D1):
        m = raises(record.Refusal, DO.carry_night, R1, lst, night, record_, os.path.join(d, 'no'))
        assert says in m and not os.path.exists(os.path.join(d, 'no', DO.APPEND_RECORD)), m
    no('cannot be read', record_=os.path.join(d, 'none.json'))
    no(f'not the ones appended for {D1} of {H3}', lst=H3)
    j = jload(rec2)
    for k, over, says in (('status', dict(status='refused'), 'records refused verdicts'),
                          ('rows', dict(appended_rows=2), 'are not the ones'),
                          ('parent', dict(parent=P0), 'are not the ones')):
        jdump(os.path.join(d, k + '.json'), {**j, **over})
        no(says, record_=os.path.join(d, k + '.json'))
    with open(j['table']['path'], 'a') as f:                 # the recorded table changed since
        f.write(f'{H2},Blue,{D1},V,OMIT,added by hand\n')
    no('carried to another table')


def test_items_share_the_lock_of_an_hour_and_the_audit_does_not():
    """incremental_sublst.lst_lock: two items of an hour run side by side; the audit's exclusive lock waits for both, and an item
    waits for the audit; another hour's lock is another file."""
    g = tmp('hour_lock')
    held = lambda lst=H1, **k: IS.lst_lock(g, lst, 0, 'the test', **k)                      # noqa: E731

    def busy(**k):
        try:
            with held(**k):
                return False
        except GS.StageRefusal as e:
            assert f'the nights of {H1}' in str(e), e
            return True
    with held(), held():
        assert busy(shared=False) and not busy() and not busy(lst=H2, shared=False)
    with held(shared=False):
        assert busy() and busy(shared=False)
    assert not busy(shared=False)


def test_an_index_names_no_directory_outside_the_grouping():
    """delta_build.read_indexes(inside=True): a view root or a delta directory an index lists outside the night directories of the
    grouping (one the audit replaced) is not offered for reuse; an all-nights directory always is."""
    d = tmp('indexes')
    a, old = os.path.join(d, 'a'), os.path.join(d, 'old')
    keys = dict(x=dict(kind='delta', dir=a + '/delta/x'), y=dict(kind='delta', dir=old + '/delta/y'), z=dict(kind='all-nights', dir=d + '/F/z'))
    jdump(os.path.join(a, DB.INDEX), dict(written='2025-01-01', hours={H1: dict(kind='view', root=old + '/views/07h', keys=keys),
                                                                       H2: dict(kind='view', root=a + '/views/08h', keys={}),
                                                                       H3: dict(kind='all-nights', root=d + '/F', keys={})}))
    os.makedirs(old)
    plain, inside = (DB.read_indexes([a], inside=x)[0][1]['hours'] for x in (False, True))
    assert plain == jload(os.path.join(a, DB.INDEX))['hours']
    assert {L: e['root'] for L, e in inside.items()} == {H1: None, H2: a + '/views/08h', H3: d + '/F'}, inside
    assert {k: e['dir'] for k, e in inside[H1]['keys'].items()} == dict(x=a + '/delta/x', y=None, z=d + '/F/z'), inside
    os.symlink(a, os.path.join(d, 'link'))                   # the served path of an audited night is a link: its real path counts
    assert DB.read_indexes([os.path.join(d, 'link')], inside=True)[0][1]['hours'][H2]['root'] == a + '/views/08h'


def test_the_production_writes_key():
    """The audit's own form has its key, planned and not entered; with an argument of another pass, or another grouping, none."""
    key = lambda **k: cli._audit_key('catalog', types.SimpleNamespace(**{**base, **k}))     # noqa: E731
    import argparse
    from exopipe.phase3.steps import catalog
    q = argparse.ArgumentParser()
    catalog.add_arguments(q)
    base = {**vars(q.parse_args([])), 'tier': 'sublst', 'audit': 'a1', 'audit_nights': [f'{H1}_{D1}']}
    assert key() == 'catalog:sublst:audit' == A.ALLOW_KEY and 'catalog:sublst:audit' not in CFG.paths.PRODUCTION_WRITES_ALLOWED
    assert key(audit=None) is None and key(sublst_grouping='/x') is None and key(incremental=True) is None and key(tier='deep') is None
    assert cli._audit_key('search', types.SimpleNamespace(**base)) is None


# ---------------------------------------------------------------------------------------------------------------------
def main(argv):
    if _IMPORT_ERROR is not None:
        print(f'imports missing: {_IMPORT_ERROR!r}')
        return 2
    names = argv or [n for n in globals() if n.startswith('test_')]
    failed = 0
    try:
        for n in names:
            try:
                globals()[n]()
                print(f'PASS {n}')
            except Exception as e:  # noqa: BLE001
                import traceback
                failed += 1
                print(f'FAIL {n}: {type(e).__name__}: {e}')
                traceback.print_exc()
    finally:
        if TMP:
            shutil.rmtree(TMP, ignore_errors=True)
    print(f'{len(names) - failed} of {len(names)} passed')
    return 1 if failed else 0


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
