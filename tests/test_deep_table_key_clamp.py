#!/usr/bin/env python3
"""The deep tier's bright-source table BAND KEY clamp (clv15 fix_ledger DECISION-20261222-DEEP-BRIGHT-SOURCE-TABLE-BAND-KEY-
CLAMPED-LIKE-TENMIN; the 10-minute tier's rule: tests/test_conform_table_key_clamp.py).

The deep floor is the exact elevation at the frame mid-time; the bright-source tables' band (25-35, 35-50, 50-90 deg) is chosen
by the formula elevation at the same time. A row at exact elevation 25.0 deg or above can have a formula elevation just below
25 deg: no band holds it, and the all-elevation table, which has other radii, judged it. removal_rules.deep_table_key gives it
the lowest band down to catalog_conform.DEEP_TABLE_CLAMP_MIN_DEG and refuses below.

  key       the function: which rows it clamps, where it refuses, and what it leaves as it is (rows the floor removes, NaN,
            'mid-hour' and 'formula')
  bound     the lowest formula elevation of any position at exact elevation 25.0 deg, 2024-2036 (ERFA), is above the limit;
            the ERFA elevation is the pipeline's exact one
  table     parent_curve_table.removals / table_inputs: band_elev chooses the band and the note's prefix; the pulsar test keeps
            the row's own elevation; without band_elev as before
  engine    deep_search.run_deep_cell's own Stokes I loop and Stokes V gate and loop, cut from the source (the harness of
            tests/test_search_rowline_count.py): the table call gets the formula elevation and the clamped key; below the limit
            the engine refuses
  check     conform_check.check on the synthetic attempt of tests/test_conform_check.py: a row at risk is judged by the 25-35
            deg table (its recorded table veto is confirmed, a final that table removes is found); below the limit it refuses
  adopt     adopt.pulsar_decisions: the same key under 'exact-altaz', none under 'formula'; a refusal is the reconstruction's
            'table' refusal
Data-free. Run: python tests/test_deep_table_key_clamp.py
"""
import contextlib
import io
import os
import sys
import types

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, REPO)
sys.path.insert(0, HERE)
os.environ.setdefault('NUMPY_MADVISE_HUGEPAGE', '0')

import numpy as np                                                       # noqa: E402

from exopipe.phase3.config import CFG                                    # noqa: E402
from exopipe.phase3.lib.search import parent_curve_table as PCT          # noqa: E402
from exopipe.phase3.lib.search import removal_rules as RR                # noqa: E402

CC_ = CFG.catalog_conform
FM, EX = 'frame-mid', 'exact-altaz'
N, FAILS = [0], []


def check(name, ok, detail=''):
    N[0] += 1
    print(('PASS  ' if ok else 'FAIL  ') + name + ('' if ok else f'\n      {str(detail)[:900]}'), flush=True)
    if not ok:
        FAILS.append(name)


def refusal(fn, *a, exc=RR.TableKeyRefused, **k):
    """The words fn(*a, **k) refuses with, or '' when it does not raise ``exc``."""
    try:
        fn(*a, **k)
    except exc as e:
        return str(e) or repr(e)
    return ''


class patched:
    """Attributes of an object set for a with block."""
    def __init__(self, obj, **kw):
        self.obj, self.kw = obj, kw

    def __enter__(self):
        self.old = {k: getattr(self.obj, k) for k in self.kw}
        for k, v in self.kw.items():
            setattr(self.obj, k, v)

    def __exit__(self, *a):
        for k, v in self.old.items():
            setattr(self.obj, k, v)


def test_key():
    key = RR.deep_table_key
    lim = CC_.DEEP_TABLE_CLAMP_MIN_DEG
    check('config: the limit is 24.4 deg, below the floor (25 deg); a protected key, with its ruling; the floor exact at the '
          'frame mid-time', lim == 24.4 and CC_.DEEP_ELEV_FLOOR_DEG == 25.0 and 'DEEP_TABLE_CLAMP_MIN_DEG' in CC_.PROTECTED_KEYS
          and CC_.RULED['DEEP_TABLE_CLAMP_MIN_DEG'] == 'DECISION-20261222-DEEP-BRIGHT-SOURCE-TABLE-BAND-KEY-CLAMPED-LIKE-TENMIN'
          and (CC_.DEEP_ELEV_EPOCH, CC_.DEEP_ELEV_FUNCTION) == (FM, EX), (lim, CC_.PROTECTED_KEYS))
    k = key(24.8, 25.1)
    check('key: a kept row (exact 25.1 deg) at formula 24.8 deg takes 25.0, the lowest band\'s edge, by the config\'s epoch and '
          'function; a float for a float', k == 25.0 and isinstance(k, float), k)
    el = np.array([24.8, lim, 25.0, 25.3, 34.9, 60.0, np.nan, 24.8, 10.0, 24.999])
    fl = np.array([25.1, 25.0, 25.2, 25.0, 35.1, 60.1, 25.1, 24.999, 9.9, 25.0])
    el0 = el.copy()
    got = key(el, fl, FM, EX)
    want = np.array([25.0, 25.0, 25.0, 25.3, 34.9, 60.0, np.nan, 24.8, 10.0, 25.0])
    check('key, arrays: only the rows the floor keeps below 25 deg change, the one at the limit among them; a row above, one '
          'without an elevation and one the floor removes (24.999 and 9.9 deg exact) stay; the input is not written',
          np.array_equal(got, want, equal_nan=True) and np.array_equal(el, el0, equal_nan=True), got)
    check('key: no row, no work', key([], [], FM, EX).shape == (0,))
    why = refusal(key, [24.8, 24.39, 24.1, 60.0, 20.0], [25.1, 25.0, 25.0, 60.0, 19.0], FM, EX)
    check('key: below the limit a kept row refuses, naming how many, the lowest, the limit and its config key; the row the floor '
          'removes is not counted; the words make the engine\'s error a refusal (search.REFUSAL_MARKERS)',
          why.startswith('2 row(s)') and '24.100' in why and '24.4 deg' in why and 'DEEP_TABLE_CLAMP_MIN_DEG' in why
          and any(m in why for m in CFG.search.REFUSAL_MARKERS), why)
    for ep, fn in (('mid-hour', 'formula'), ('mid-hour', EX), (FM, 'formula')):
        check(f'key: under {ep!r} + {fn!r} nothing changes and nothing refuses',
              list(key([24.8, 20.0, 40.0], [25.1, 25.1, 40.0], ep, fn)) == [24.8, 20.0, 40.0] and key(20.0, 25.1, ep, fn) == 20.0)
    with patched(CC_, DEEP_ELEV_FUNCTION='formula'):
        check('key: without a function given the configured one decides', key(24.8, 25.1) == 24.8)
    with patched(CC_, DEEP_ELEV_EPOCH='mid-hour'):
        check('key: without an epoch given the configured one decides', key(24.8, 25.1) == 24.8)
    check('key: an unknown epoch or function, or arrays of two lengths, raise ValueError',
          'one of' in refusal(key, 24.8, 25.1, 'mid-frame', EX, exc=ValueError)
          and 'one of' in refusal(key, 24.8, 25.1, FM, 'refracted', exc=ValueError)
          and 'floor elevations' in refusal(key, [24.8, 25.0], [25.1], FM, EX, exc=ValueError))
    with patched(CC_, DEEP_ELEV_FLOOR_DEG=24.9):
        why = refusal(key, 24.92, 24.95, FM, EX)
        check('key: a lowest band edge other than the floor refuses when a row needs the clamp, and only then',
              'is not the floor' in why and 'REFUSING' in why and key(25.3, 25.2, FM, EX) == 25.3, why)
    with patched(PCT, ELEV_BANDS=[(20.0, 35.0), (35.0, 90.0)]):
        check('key: the edge is the lowest band\'s (bands from 20 deg: 24.8 is inside, nothing to clamp)',
              key(24.8, 25.1, FM, EX) == 24.8)


def test_bound():
    """The limit against the largest difference of the two elevations (the config comment's numbers)."""
    import erfa
    from astropy.time import Time
    from exopipe.phase3.core import astrometry as A
    g = A._ovro_loc().geodetic
    lon, lat, h = np.radians(g.lon.deg), np.radians(g.lat.deg), g.height.value
    az = np.radians(np.arange(0.0, 360.0, 6.0))

    def exact(ra, de, t):                       # ICRS -> observed: UT1 = UTC, no polar motion, no refraction
        return 90.0 - np.degrees(erfa.atco13(np.radians(ra), np.radians(de), 0, 0, 0, 0, t.jd1, t.jd2, 0.0, lon, lat, h, 0, 0, 0,
                                             0, 0, 0.5)[1])

    def at(lst, el):                            # the J2000 position with the formula elevation el at azimuth az
        e, p = np.radians(el), np.radians(CFG.catalog.SITE_LAT_DEG['conform_mid_el'])
        sd = np.sin(e) * np.sin(p) + np.cos(e) * np.cos(p) * np.cos(az)
        H = np.arctan2(-np.sin(az) * np.cos(e), (np.sin(e) - np.sin(p) * sd) / np.cos(p))
        return (lst - np.degrees(H)) % 360.0, np.degrees(np.arcsin(sd))

    low, worst_id = {}, 0.0
    for yr in (2024, 2026, 2030, 2036):
        for day in ('02-25', '05-26', '08-25', '11-25'):
            for hr in range(0, 24, 3):
                t = Time(f'{yr}-{day}T{hr:02d}:00:00', scale='utc')
                lst = (np.degrees(erfa.gst06a(t.jd1, t.jd2, t.tt.jd1, t.tt.jd2)) + CFG.catalog.SITE_LON_DEG) % 360.0
                el = np.full(len(az), 25.0)
                for _ in range(4):              # the formula elevation at which the exact one is 25.0 deg
                    ra, de = at(lst, el)
                    el = el - (exact(ra, de, t) - 25.0)
                ra, de = at(lst, el)
                assert np.abs(exact(ra, de, t) - 25.0).max() < 1e-6
                low[yr] = min(low.get(yr, 99.0), float(el.min()))
                if yr <= 2026 and hr == 0:      # the difference by the functions the engine and the check use, same positions
                    x = A.elevation_exact_deg(ra, de, t)
                    for i in range(0, len(az), 6):
                        f = RR.deep_band_elevation('05h', ra[i], de[i], FM, (t.isot, t.isot))
                        worst_id = max(worst_id, abs((x[i] - f) - (25.0 - el[i])))
    check('bound: the lowest formula elevation at exact 25.0 deg falls from 24.66 deg (2024) to 24.50 deg (2036), at least '
          '0.09 deg above the limit', all(low[y] > CC_.DEEP_TABLE_CLAMP_MIN_DEG + 0.09 for y in low)
          and abs(low[2024] - 24.658) < 0.01 and abs(low[2026] - 24.629) < 0.01 and abs(low[2036] - 24.499) < 0.01
          and low[2024] > low[2026] > low[2030] > low[2036], low)
    check('bound: the difference of the pipeline\'s own exact and formula elevations is the one bounded (within 0.0002 deg)',
          0 < worst_id < 2e-4,
          worst_id)


# one bright parent (S = 500 at 1 Jy noise) and candidates 0.9 beams from it: the 25-35 deg table (radius 1.0 beam) cuts them,
# the all-elevation one (0.5) and the 35-50 deg one (0.6) do not
TABS = {'deep_I_X': 0.5, 'deep_I_X_el25-35': 1.0, 'deep_I_X_el35-50': 0.6}


def _tables():
    return {k: dict(table=[[100.0, 1e6, r]], metric='sky') for k, r in TABS.items()}


def test_table():
    beam, par = 0.2, np.array([[150.0, 30.0, 500.0]])
    ra, dec = np.full(4, 150.0), np.full(4, 30.0 + 0.9 * beam)
    own, band = [24.8, 25.3, 24.8, 40.0], [25.0, 25.3, 24.8, 40.0]
    real, sysm = PCT.tables, PCT._sys_arcmin
    seen = []
    pt = (PCT.cKDTree(PCT._uv(np.array([150.0]), np.array([30.0]))), ['J1000+3000'])
    try:
        PCT.tables = _tables
        with patched(os, environ=dict(os.environ, P3_TABLE_ELEV='1', P3_TABLE_XM_EXEMPT='0')), \
                patched(PCT, _psr_targets=lambda: (None, None)):
            a = PCT.removals('I', 'X', par, 1.0, beam, ra, dec, elev=own)
            b = PCT.removals('I', 'X', par, 1.0, beam, ra, dec, elev=own, band_elev=band)
            ti = [x['table_key'] for x in PCT.table_inputs('I', 'X', par, 1.0, beam, ra, dec, elev=own)]
            tb = [x['table_key'] for x in PCT.table_inputs('I', 'X', par, 1.0, beam, ra, dec, elev=own, band_elev=band)]
        with patched(os, environ=dict(os.environ, P3_TABLE_ELEV='1', P3_TABLE_XM_EXEMPT='0')), \
                patched(PCT, _psr_targets=lambda: pt, _psr_uv=lambda: PCT._uv(np.array([150.0]), np.array([30.0])),
                        _sys_arcmin=lambda b_, el: (seen.append(el), 5.0)[1]):
            c = PCT.removals('I', 'X', par, 1.0, beam, ra, dec, elev=own, band_elev=band)
    finally:
        PCT.tables, PCT._sys_arcmin = real, sysm
    check('table: without band_elev the row\'s own elevation chooses (24.8 deg: the all-elevation table, not cut)',
          list(a[0]) == [False, True, False, False] and ti == ['deep_I_X', 'deep_I_X_el25-35', 'deep_I_X', 'deep_I_X_el35-50'],
          (a, ti))
    check('table: band_elev chooses the band - the row keyed at 25.0 is cut by the 25-35 deg table, its note says so; the row '
          'keyed at its own 24.8 deg is not', list(b[0]) == [True, True, False, False] and b[1][0].startswith('[el25-35] table: '
                                                                                                             'parent S=500')
          and b[1][0] == b[1][1] and b[1][2] == '', b)
    check('table: the gate ledger\'s inputs (table_inputs) name the same table', tb == ['deep_I_X_el25-35', 'deep_I_X_el25-35',
                                                                                    'deep_I_X', 'deep_I_X_el35-50'], tb)
    check('table: the pulsar test\'s systematic is taken at the row\'s own elevation, not the key', seen == [24.8, 25.3]
          and list(c[0]) == [False] * 4 and 'table-exempt: ATNF pulsar J1000+3000' in c[1][0], (seen, c))


def test_engine():
    import test_search_rowline_count as R
    src = R._src()
    calls = []

    class Eng(R._RR):
        """The floor exact at 25.2 deg and the formula at ``FORMULA`` for every detection; the real key function."""
        FORMULA = 24.8
        TRACK = LOW = set()

        @staticmethod
        def frame_elevation(lst, ra, dec, hdr, epoch=None, function=None):
            assert (epoch, function) == (FM, EX)
            return 25.2, 'the frame mid-time'

        @staticmethod
        def frame_band_elevation(lst, ra, dec, hdr, epoch=None):
            return Eng.FORMULA

        @staticmethod
        def deep_table_key(band_el, floor_el, epoch=None, function=None):
            assert (band_el, floor_el, epoch, function) == (Eng.FORMULA, 25.2, FM, EX), (band_el, floor_el, epoch, function)
            return RR.deep_table_key(band_el, floor_el, epoch=epoch, function=function)

    def table(cands, stokes, band, *a, **k):
        calls.append((stokes, len(cands), k.get('elev'), k.get('band_elev')))
        return np.zeros(len(cands), bool), [''] * len(cands)

    n = sum(len(v) for v in R.EPOCHS.values())
    with patched(R, _RR=Eng, _table=table):
        for st in 'IV':
            for f, key in ((24.8, 25.0), (30.0, 30.0)):
                Eng.FORMULA, calls[:] = f, []
                R.run_engine(src, st, 'deep', True)
                e, k = [x for c in calls for x in c[2]], [x for c in calls for x in c[3] or ()]
                check(f'engine, Stokes {st}: detections kept at exact 25.2 deg with formula {f} deg are judged with elev {f} and '
                      f'the band key {key}', len(e) >= n - 5 and set(e) == {f} and k == [key] * len(e)
                      and {c[0] for c in calls} == {st}, calls[:3])
            Eng.FORMULA = 24.0
            why = refusal(R.run_engine, src, st, 'deep', True)
            check(f'engine, Stokes {st}: a formula elevation of 24.0 deg refuses the cell', '24.000' in why and 'REFUSING' in why, why)
            Eng.FORMULA, calls[:] = 24.8, []
            R.run_engine(src, st, 'deep', False)
            check(f'engine, Stokes {st}: without the B-02 rules (production\'s) the mid-hour elevation chooses, no key is given',
                  calls and all(c[3] is None and 45.0 in np.atleast_1d(c[2]) for c in calls), calls[:3])


class Banded:
    """The table of the check's synthetic run: the 25-35 deg table removes the rows at ``pix`` positions, the all-elevation
    table keeps them; every call's elevations are kept."""
    def __init__(self, inner, pos):
        self.inner, self.pos, self.seen = inner, pos, []

    def removals(self, st, b, parents, noise, beam, ra, dec, elev=None, phase_centre=None, band_elev=None):
        cut, notes = self.inner.removals(st, b, parents, noise, beam, ra, dec, elev=elev, phase_centre=phase_centre,
                                         band_elev=band_elev)
        for j, p in enumerate(zip(ra, dec)):
            if tuple(p) in self.pos:
                key = (elev if band_elev is None else band_elev)[j]
                self.seen.append((float(elev[j]), float(key)))
                cut[j] = 25.0 <= key < 35.0
                notes[j] = '[el25-35] table: synthetic cut' if cut[j] else ''
        return cut, notes


def test_check():
    import test_conform_check as K
    CC = K.CC
    T0, base = K.T, os.environ.get('EXOPIPE3_TEST_SCRATCH') or '/tmp'
    K.T = os.path.join(base, f'exopipe3_tests_deep_key_clamp_{os.getpid()}')
    keep, multi = (CC._deps, CC.cell_base), CFG.catalog_grouping.MULTIPLES_TABLES
    CFG.catalog_grouping.MULTIPLES_TABLES = ()      # the singles' tables alone: every call of the table is a row's own band
    try:
        def at_risk(run):
            """(night, x, y): a free pixel at exact elevation >= 25 deg and formula elevation < 25 deg."""
            for k, d in enumerate(K.NIGHTS):
                h = K.frame_header(d, k)
                for y in range(4, K.N0 - 4):
                    for x in range(4, K.N0 - 4):
                        p = run.sky(x, y)
                        if not np.isfinite(p[0]) or any(abs(x - a) < 4 and abs(y - b) < 4 for a, b in run.used()):
                            continue
                        f = RR.frame_band_elevation(K.LST, *p, h)
                        if 24.5 < f < 25.0 and RR.frame_elevation(K.LST, *p, h)[0] >= 25.0 \
                                and not RR.jupiter_track_hit(*p, K.SC, run.track):
                            return d, x, y, f
            raise AssertionError('no pixel at risk')

        def words(direction, rule, px):          # the words of the last run's finding of the detection at ``px``
            return [r['words'] for r in go.rows if (r['direction'], r['rule'], r['pix_x'], r['pix_y'])
                    == (direction, rule, str(px[0]), str(px[1]))]

        def names(w, f):                         # one finding, whose words name the clamp and the remedy
            return len(w) == 1 and w[0].endswith('search --tier deep --rebase-adopted)') and 'deep_table_key' in w[0] \
                and f'formula elevation {f:.2f} deg, below the lowest band, judged by the band at 25 deg' in w[0]

        def go(run, pos, **cfg):
            said, box, err = [], {}, io.StringIO()
            K.stage_record(run)
            d0 = K.deps(run)

            def deps():
                D = d0()
                box['t'] = D['PCT'] = Banded(D['PCT'], pos)
                return D
            CC._deps, CC.cell_base = deps, (lambda cell, roots_csv=None: run.base)
            with patched(CC_, **cfg), patched(RR, solar_quarantine=lambda path: {}):      # the audit file is on Lustre
                try:
                    with contextlib.redirect_stderr(err), contextlib.redirect_stdout(err):
                        CC.check(run.U, run.man, K.LABEL, merged=run.merged, out=lambda *a, **k: said.append(' '.join(map(str, a))))
                    go.rows = CC._rows(os.path.join(run.U, CC.JUDGE_AGAIN_REPORT))
                    return True, set(), said, box['t'].seen
                except SystemExit as e:
                    rep = os.path.join(run.U, CC.CHECK_REPORT)
                    rows = CC._rows(rep) if os.path.exists(rep) else []
                    go.rows = rows
                    return False, {(r['direction'], r['rule']) for r in rows}, said + [f'{err.getvalue()} {e}'], box['t'].seen

        run = K.fresh('veto')
        d, x, y, f = at_risk(run)
        row = run.att['V'].led(d, x, y, veto='table')
        run.write()
        ok, found, said, seen = go(run, {run.sky(x, y)})
        line = [s for s in said if 'judged by that band' in s]
        check(f'check: a detection of {d} at formula {f:.3f} deg (exact above 25) that the search removed by the 25-35 deg table is '
              'confirmed: the check judges it by that table, with its own elevation for the rest, and prints how many it clamped',
              ok and [(round(a, 6), b) for a, b in seen] == [(round(f, 6), 25.0)] and len(line) == 1
              and line[0].startswith('conform check: 1 ledger row(s)'), (ok, found, said[-2:], seen))
        ok, found, said, seen = go(run, {run.sky(x, y)}, DEEP_TABLE_CLAMP_MIN_DEG=24.99)
        check('check: below the limit the check refuses, naming the cell, the Stokes and the attempt',
              not ok and not found and f'{K.CELL} V {os.path.basename(run.att["V"].A)}: 1 row(s)' in said[-1]
              and 'DEEP_TABLE_CLAMP_MIN_DEG' in said[-1], said[-1:])
        row.update(veto_reason='', final=1)     # the all-elevation table kept it: the record of a search without the clamp
        run.write()
        ok, found, said, seen = go(run, {run.sky(x, y)})
        check('check: the same detection kept by the search (as the all-elevation table judged it) is found: the table removes it',
              not ok and found == {('a', 'table')}, (ok, found, said[-1:]))
        first = words('a', 'table', (x, y))
        ax, ay = run.pixels(d, 26, 34, 1, avoid=run.used())[0]       # a detection of the same night in the band itself
        other = run.att['V'].led(d, ax, ay, final=1)
        run.write()
        go(run, {run.sky(x, y), run.sky(ax, ay)})
        plain = words('a', 'table', (ax, ay))
        check('check: that finding names the clamp (the formula elevation, the band used) and the remedy (--rebase-adopted); the '
              'finding of a detection at a formula elevation inside the band does not', names(first, f)
              and names(words('a', 'table', (x, y)), f) and len(plain) == 1 and 'rebase' not in plain[0], (first, plain))
        row.update(veto_reason='table', final=0)        # both removed as the search's table; today's table keeps both
        other.update(veto_reason='table', final=0)
        run.write()
        ok, found, said, seen = go(run, set())
        back, plain = words('b', 'table', (x, y)), words('b', 'table', (ax, ay))
        check('check: a table removal today\'s table does not make names them too, for the clamped row alone', not ok
              and found == {('b', 'table')} and names(back, f) and len(plain) == 1 and 'rebase' not in plain[0], (back, plain))
        row.update(veto_reason='row-line')              # another rule's findings of the clamped row: no table band in them
        run.att['V'].ledger.remove(other)
        run.write()
        go(run, set())
        back = words('b', 'row-line', (x, y))
        row.update(veto_reason='', final=1)
        line = [(a, y) for a in range(4, K.N0 - 4, 3) if abs(a - x) > 2 and (a, y) not in run.used()
                and np.isfinite(run.sky(a, y)[0])][:CFG.search_detect.ROWLINE_MIN]
        for a, b in line:
            run.att['V'].led(d, a, b, veto='row-line')
        run.write()
        go(run, set())
        on = words('a', 'row-line', (x, y))
        check('check: a row-line finding of the clamped row, in either direction, has no word of the clamp',
              len(back) == 1 and len(on) == 1 and 'rebase' not in back[0] + on[0], (back, on))
        run = K.fresh('adopted_night')
        d, x, y, f = at_risk(run)
        run.att['V'].led(d, x, y, final=1)
        run.write()
        K.appended_adopted(run, 'V', K.NIGHTS)
        ok, found, said, seen = go(run, {run.sky(x, y)})
        jd = [r for r in go.rows if r['rule'] == 'table']
        check('check: on an adopted night the check removes the row itself, so its record names no remedy', ok and len(jd) == 1
              and jd[0]['date'] == d and 'synthetic cut' in jd[0]['words'] and not any(
                  'rebase' in jd[0][k] or 'clamp' in jd[0][k] for k in ('words', 'removal_reason')), (ok, found, jd, said[-1:]))
        run = K.fresh('none')
        run.write()
        ok, found, said, seen = go(run, set())
        check('check: without a row at risk it passes and prints no clamp line', ok and not any('judged by that band' in s for s in said),
              (ok, found, said[-1:]))
    finally:
        import shutil
        CC._deps, CC.cell_base = keep
        CFG.catalog_grouping.MULTIPLES_TABLES = multi
        shutil.rmtree(K.T, ignore_errors=True)
        K.T = T0


def test_adopt():
    from exopipe.phase3.lib.catalog import conform_check as CC
    from exopipe.phase3.lib.search import adopt as AD
    rows = [dict(stokes='V', lst='05h', scope='23MHz', date='2025-01-17', pix_x=str(x), pix_y='7', final='1') for x in (1, 2, 3)]
    formula, floor = {1: 24.8, 2: 30.0, 3: 24.7}, {1: 25.1, 2: 30.2, 3: 24.9}
    calls = []

    class P:
        @staticmethod
        def removals(st, b, parents, noise, beam, ra, dec, elev=None, phase_centre=None, band_elev=None):
            calls.append((list(ra), list(elev), None if band_elev is None else list(band_elev)))
            return np.ones(len(ra), bool), ['[el25-35] table: near ATNF pulsar J1' for _ in ra]
    G = types.SimpleNamespace(parents=lambda l, b: np.zeros((0, 3)), phase_centre=lambda l, b: (0.0, 0.0))
    fr = types.SimpleNamespace(get=lambda *k: dict(bmaj=0.2))
    fake = dict(sky=lambda f, r: (float(r['pix_x']), 7.0), band_elevation=lambda l, ra, de, f, ep: formula[int(ra)],
                elevation=lambda l, ra, de, f, ep, function=None: ((floor if function == EX else formula)[int(ra)], 'mid'))

    def go(function):
        calls[:] = []
        return AD.pulsar_decisions(rows, fr, {'2025-01-17': 0.01}, '05h', '23MHz', 'V', G, P, FM, None, function=function)
    with patched(CC, **fake), patched(RR, names_pulsar=lambda n: 'pulsar' in n):
        out, pre = go(EX)
        check('adopt: under the exact floor a kept final at formula 24.8 deg is judged by the 25-35 deg table (key 25.0) with its '
              'own elevation; the one below the floor is prefiltered', calls == [([1.0, 2.0], [24.8, 30.0], [25.0, 30.0])]
              and [x[6] for x in out] == [1, 2] and [x[1] for x in pre] == [3], (calls, out, pre))
        out, pre = go('formula')
        check('adopt: under the formula (every overlay written so far) both low finals are prefiltered and no key is moved',
              calls == [([2.0], [30.0], [30.0])] and [x[1] for x in pre] == [1, 3], (calls, pre))
        with patched(CC_, DEEP_ELEV_FUNCTION='formula'):
            go(EX)
        check('adopt: the function handed in decides, not the configured one', calls[0][2] == [25.0, 30.0], calls)
        with patched(CC_, DEEP_TABLE_CLAMP_MIN_DEG=24.9):
            why = refusal(go, EX)
        check('adopt: below the limit it refuses', '24.800' in why, why)


def main():
    for t in (test_key, test_bound, test_table, test_engine, test_check, test_adopt):
        t()
    print(f'\n{N[0] - len(FAILS)}/{N[0]} checks passed')
    return 1 if FAILS else 0


def test_all():
    """Under pytest: every check of this file."""
    del FAILS[:]
    assert main() == 0, FAILS


if __name__ == '__main__':
    sys.exit(main())
