#!/usr/bin/env python3
"""STANDING TEST - the below-floor list of the 10-minute deep-omission table (deep_omission_floor.csv; Gregg 2026-12-19,
R-GREGG-20261219-ELEVATION-EXACT-ON-SERVED-AND-DOC-UPDATE-APPROVED: the exact elevation holds for served rows in every tier).
A catalog directory the 10-minute switch takes in without rebuilding it can hold detections below 25 deg; the omit stage lists
them beside its table and every reader of the table drops them. No production data is read.

  1. the window's mid-time is computed once per window, a window with an unreadable time is NaN and listed;
  2. the maker (deep_omission.floor_list): a row goes when its position OR its peak is below the limit, never at it; the
     directory's own frame_times.csv first, the stack header else; it refuses what it cannot judge, and a row below the floor in
     a directory that was rebuilt or is the finished cumulative;
  3. the check before the regroup (deep_omission.floor_refusal): the directories, their tables' sha256 and the limit;
  4. the reader (wraps/builder_grouping.Omission): a listed detection is dropped with its own outcome; without a list the
     coverage record is byte for byte the former one; a list missing, changed, not named, or naming a row it may not REFUSES; a
     later table must carry the same list;
  5. the builder's input and its per-detection record;
  6. the serve build (serve/sublst_build): the list copied into the build, no table of it names a listed detection, and the floor
     judged again on every row of the finished build;
  7. the content test of the list;
  8. a night of a later hour, and one the audit pass carries, take the list on unchanged; the audit names such a removal "elevation";
  9. the same list holds the detections of the windows outside the Sun limits (Gregg 2026-12-27; one partly outside stays, 2026-12-30):
     in the maker, the reader, the content test, the check of the build and the audit.

Usage: python tests/test_tenmin_below_floor.py [test names]
"""
import csv
import hashlib
import json
import os
import shutil
import sys
import tempfile
import types

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
T = tempfile.mkdtemp(prefix='exopipe3_below_floor_')

NIGHT = '2025-01-02'
# the windows 04h 2025-01-02 T02 (05:26 to 05:36 UTC, LST 4.4 h) and T03; at OVRO a source at RA 66 deg is on the meridian then, at
# elevation 90 - 37.24 + Dec: Dec -20 deg is at 32.8 deg, Dec -28 deg at 24.8 deg, Dec -27 deg at 25.7 deg
TIMES = {2: (f'{NIGHT}T05:26:00', f'{NIGHT}T05:36:00'), 3: (f'{NIGHT}T05:36:00', f'{NIGHT}T05:46:00'),
         # the evening of the same date: the Sun sets through -18 deg at about 02:21 UTC, within T07; RA 7 / 18 deg is on the meridian
         6: (f'{NIGHT}T01:30:00', f'{NIGHT}T01:40:00'), 7: (f'{NIGHT}T02:15:00', f'{NIGHT}T02:25:00')}
MC = ['cand_id', 'lst', 'date', 'band', 'stokes', 'ra', 'dec', 'peak_ra', 'peak_dec', 'snr']
FT = ['stokes', 'lst', 'band', 'date', 'date_obs', 'date_end']


def fresh(name):
    d = os.path.join(T, name)
    os.makedirs(d)
    return d


def write_csv(p, cols, rows):
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(cols), restval='')
        w.writeheader()
        w.writerows(rows)
    return p


def read_csv(p):
    with open(p, newline='') as f:
        return list(csv.DictReader(f))


def sha(p):
    with open(p, 'rb') as f:
        return hashlib.sha256(f.read()).hexdigest()


def raises(exc, fn, *a, **k):
    try:
        fn(*a, **k)
    except exc as e:
        return str(e)
    raise AssertionError(f'{getattr(fn, "__name__", fn)} did not raise {exc}')


class patch:
    def __init__(self, *items):
        self.items, self.saved = items, []

    def __enter__(self):
        for o, k, v in self.items:
            self.saved.append((o, k, getattr(o, k)))
            setattr(o, k, v)

    def __exit__(self, *a):
        for o, k, v in reversed(self.saved):
            setattr(o, k, v)


def mods():
    from exopipe.phase3.config import CFG
    from exopipe.phase3.core.record import Refusal
    from exopipe.phase3.lib.catalog import deep_omission as DO
    from exopipe.phase3.lib.catalog import tier_sublst as TS
    from exopipe.phase3.lib.catalog.wraps import builder_grouping as BG
    return CFG, Refusal, DO, TS, BG


def det(n, dec=-20.0, peak=None, ra=66.0, k=2, lst='04h', stokes='I', band='41MHz', **more):
    """One detection of the window T<k>: fitted position (ra, dec), peak position (ra, ``peak``; the same without it)."""
    return dict(dict(cand_id=f'{stokes}1_{lst}_{NIGHT}T{k:02d}_{band}_{n:04d}', lst=lst, date=f'{NIGHT}T{k:02d}', band=band,
                     stokes=stokes, ra=ra, dec=dec, peak_ra=ra, peak_dec=dec if peak is None else peak, snr='9.0'), **more)


def catalog(D, rows, times=True):
    """A catalog directory: master_catalog.csv and, with ``times``, frame_times.csv of its windows."""
    write_csv(f'{D}/master_catalog.csv', MC, rows)
    if times:
        w = sorted({(r['stokes'], r['lst'], r['band'], r['date']) for r in rows})
        write_csv(f'{D}/frame_times.csv', FT, [dict(zip(FT, x + TIMES[int(x[3][-2:])])) for x in w])
    return D


def exact(r, a='ra', b='dec'):
    from exopipe.phase3.core import astrometry as A
    t = A.frame_mid_utc(*TIMES[int(r['date'][-2:])]).unix
    return float(A.elevation_exact_deg([float(r[a])], [float(r[b])], [t])[0])


def test_window_times_once():
    """window_exact_elevations: one mid-time per window and call, the same value for its rows; an unreadable time or none: NaN
    and listed, for every row of the window."""
    import numpy as np
    from exopipe.phase3.core import astrometry as A
    CFG, _R, _DO, TS, _BG = mods()
    n, real = [], A.frame_mid_utc
    rows = [('04h', f'{NIGHT}T0{k}', '41MHz', 'I', 66.0, d) for k, d in ((2, -20.0), (3, -20.0), (2, -28.0), (2, -20.0),
                                                                       (4, -20.0), (4, -21.0), (5, -20.0))]
    times = lambda L, night, b, S, k: {4: ('2025-01-02T05:46:00', 'x'), 5: None}.get(k, TIMES.get(k))      # noqa: E731
    with patch((A, 'frame_mid_utc', lambda a, b: n.append((a, b)) or real(a, b))):
        el, miss = TS.window_exact_elevations(None, rows, times)
    assert sorted(n) == sorted([TIMES[2], TIMES[3], ('2025-01-02T05:46:00', 'x')]), n
    assert miss == [4, 5, 6] and np.isnan(el[4:]).all(), (miss, el)
    want = [exact(dict(ra=r[4], dec=r[5], date=r[1])) for r in rows[:4]]
    assert list(el[:4]) == want and el[0] == el[3] != el[1] and el[2] < 25 < el[0], (el, want)


def test_floor_list():
    CFG, Refusal, DO, TS, BG = mods()
    d = fresh('maker')
    limit = float(CFG.catalog_sublst.ELEV_FLOOR_DEG)
    both, fit, peak, ok = det(1, -28.0), det(2, -28.0, -20.0), det(3, -20.0, -28.0), det(4)
    other = det(5, -28.0, k=3, lst='05h', stokes='V')
    A_ = catalog(f'{d}/a', [ok, peak, both, fit])
    N_ = catalog(f'{d}/night', [other], times=False)
    asked = []
    data, rec = DO.floor_list([('05h', N_, 'night'), ('04h', A_, 'taken in')],
                              times=lambda *k: asked.append(k) or TIMES[k[4]] + ('/x/stack.fits',))     # as tier_sublst.window_times
    # the night directory has no frame_times.csv: its window's stack header is asked for, and only that one
    assert asked == [('05h', NIGHT, '41MHz', 'V', 3)], asked
    p = f'{d}/list.csv'
    with open(p, 'wb') as f:
        f.write(data)
    rows = read_csv(p)
    assert [r['cand_id'] for r in rows] == sorted(x['cand_id'] for x in (both, fit, peak, other)) and list(rows[0]) == \
        list(BG.FLOOR_COLS), rows
    by = {r['cand_id']: r for r in rows}
    for x, D in ((both, A_), (fit, A_), (peak, A_), (other, N_)):
        r = by[x['cand_id']]
        assert abs(float(r['elevation_deg']) - exact(x)) < 1e-8 and abs(
            float(r['elevation_peak_deg']) - exact(x, 'peak_ra', 'peak_dec')) < 1e-8, r
        assert (r['date_obs'], r['date_end']) == TIMES[int(x['date'][-2:])] and r['directory'] == D and \
            float(r['floor_deg']) == limit and all(r[c] == str(x[c]) for c in ('lst', 'date', 'band', 'stokes', 'ra', 'peak_dec')), r
    assert rec == dict(limit_deg=limit, sun_limits=[-12.0, -18.0, 'admit'], rows=4, directories=[
        dict(lst='05h', directory=N_, kind='night', rows=1, below=1, twilight=0, master_catalog=sha(f'{N_}/master_catalog.csv'),
             frame_times=None),
        dict(lst='04h', directory=A_, kind='taken in', rows=4, below=3, twilight=0, master_catalog=sha(f'{A_}/master_catalog.csv'),
             frame_times=sha(f'{A_}/frame_times.csv'))]), rec
    # the limit itself is not below it; the next number above is
    e = exact(fit)
    with patch((CFG.catalog_sublst, 'ELEV_FLOOR_DEG', e)):
        assert DO.floor_list([('04h', catalog(f'{d}/at', [fit]), 'taken in')])[1]['rows'] == 0
    with patch((CFG.catalog_sublst, 'ELEV_FLOOR_DEG', e + 1e-6)):
        assert DO.floor_list([('04h', f'{d}/at', 'taken in')])[1]['rows'] == 1
    # nothing below: a list with its header only
    data, rec = DO.floor_list([('04h', catalog(f'{d}/clean', [ok]), 'rebuilt'), ('x', catalog(f'{d}/build', [ok]), 'build')])
    assert data.decode() == ','.join(BG.FLOOR_COLS) + '\r\n' and rec['rows'] == 0, data
    # a directory that must hold none refuses, by name, whichever position is below
    for kind, word in (('rebuilt', 'the rebuild\'s own floor removes them'), ('build', 'nothing below the elevation floor is served')):
        for x in (fit, peak):
            m = raises(Refusal, DO.floor_list, [('04h', catalog(f'{d}/{kind}_{x["cand_id"][-1]}', [ok, x]), kind)])
            assert m.startswith('G19') and word in m and x['cand_id'] in m and ok['cand_id'] not in m and '1 row(s)' in m, m
    # what cannot be judged refuses, never "above"
    no = lambda *k: None                                                                              # noqa: E731
    for name, rows_, kw, word in (
            ('notime', [ok], dict(times=no), 'no window time or no elevation for 1 row(s)'),
            ('nanpos', [ok, det(6, 'nan')], {}, 'no window time or no elevation for 1 row(s)'),
            ('nanpeak', [ok, det(7, peak='')], {}, 'no window time or no elevation for 1 row(s)'),
            ('badkey', [ok, dict(det(8), date=NIGHT)], {}, 'no window time or no elevation for 1 row(s)')):
        D = f'{d}/{name}'
        write_csv(f'{D}/master_catalog.csv', MC, rows_)
        if not kw:
            write_csv(f'{D}/frame_times.csv', FT, [dict(zip(FT, ('I', '04h', '41MHz', f'{NIGHT}T02') + TIMES[2]))])
        m = raises(Refusal, DO.floor_list, [('04h', D, 'taken in')], **kw)
        assert m.startswith('G19') and word in m and rows_[-1]['cand_id'] in m, (name, m)
    write_csv(f'{d}/nocol/master_catalog.csv', [c for c in MC if c != 'peak_dec'], [{k: v for k, v in ok.items() if k != 'peak_dec'}])
    assert "has no column ['peak_dec']" in raises(Refusal, DO.floor_list, [('04h', f'{d}/nocol', 'taken in')])
    os.makedirs(f'{d}/empty')
    assert 'master_catalog.csv' in raises(Refusal, DO.floor_list, [('04h', f'{d}/empty', 'taken in')])


def test_windows_outside_the_sun_limits():
    """A window that lies outside the Sun limits as a whole: its detections are listed, at any elevation; one partly outside stays, and
    one within them. The finished build may hold none; a rebuilt LST may (it was built before the limits), and none below the floor."""
    from exopipe.common import sun_limits
    from exopipe.phase3.core import validate
    from exopipe.phase3.lib.serve import sublst_build as SB
    CFG, Refusal, DO, _TS, BG = mods()
    d = fresh('sun')
    ok, dark, both, part = det(1), det(2, k=6, ra=7.0), det(3, -28.0, k=6, ra=7.0), det(4, k=7, ra=18.0)
    assert min(map(exact, (ok, dark, part))) > 30 and exact(both) < 25
    w = sun_limits.refusals(*zip(*(TIMES[k] for k in (2, 6, 7))), 'refuse')
    assert w[0] == '' and [sun_limits.rule(x) for x in w[1:]] == [sun_limits.RULE, sun_limits.RULE_PART], w
    A_ = catalog(f'{d}/a', [part, dark, ok, both])
    for kind in ('taken in', 'night'):
        data, rec = DO.floor_list([('04h', A_, kind)])
        p = f'{d}/list.csv'
        with open(p, 'wb') as f:
            f.write(data)
        got = {r['cand_id']: r for r in read_csv(p)}
        assert set(got) == {dark['cand_id'], both['cand_id']} and {r['sun'] for r in got.values()} == {w[1]}, got
        assert [(r['below'], r['twilight'], r['rows']) for r in rec['directories']] == [(1, 1, 4)] and rec['rows'] == 2, rec
        assert abs(float(got[dark['cand_id']]['elevation_deg']) - exact(dark)) < 1e-8
    om = BG.Omission(table(f'{d}/t', data=data, cover=[('04h', '41MHz', NIGHT, 'I')]))
    assert [om.outcome(x['cand_id'], 'I') for x in (dark, both)] == [BG.SUN_OUTCOME, BG.FLOOR_OUTCOME] and \
        [om.omitted(x['cand_id'], 'I') for x in (ok, part)] == [None, None]
    # by the kind of directory
    assert DO.floor_list([('04h', catalog(f'{d}/rebuilt', [ok, dark, part]), 'rebuilt')])[1]['directories'][0]['twilight'] == 1
    assert both['cand_id'] in raises(Refusal, DO.floor_list, [('04h', A_, 'rebuilt')])
    B = catalog(f'{d}/build', [ok, dark, part])
    m = raises(Refusal, DO.floor_list, [('x', B, 'build')])
    assert m.startswith('G19') and 'holds 1 row(s) outside the Sun limits' in m and f'{dark["cand_id"]} ({w[1]})' in m and \
        'nothing found outside the Sun limits is served' in m, m
    shutil.copy(om.floor_path, f'{B}/{SB.FLOOR_COPY}')
    assert 'outside the Sun limits' in raises(Refusal, SB.elevation_floor_check, B, Unit())
    catalog(B, [ok, part])
    u = Unit()
    assert SB.elevation_floor_check(B, u)['rows'] == 0 and 'none in a window outside the Sun limits' in u.notes[-1], u.notes
    # judged again: by the content test, and before the regroup at other limits
    res = list(validate.run('omission_floor', om.floor_path, tier='sublst'))
    assert res and all(r['passed'] for r in res) and '1 detection(s) below 25 deg and 1 outside the Sun limits' in json.dumps(res), res
    for name, old, new in (('a window within the limits', TIMES[6], TIMES[2]), ('other words', ('Sun -', ''), ('Sun -1', ''))):
        t = data.decode().replace(old[0], new[0])
        t = t.replace(old[1], new[1]) if old[1] else t
        assert t != data.decode(), name
        res = list(validate.run('omission_floor', BG.floor_path(table(f'{d}/{name.replace(" ", "_")}', data=t.encode())), tier='sublst'))
        assert res and not any(r['passed'] for r in res) and dark['cand_id'] in json.dumps(res), (name, res)
    ask = lambda: DO.floor_refusal(dict(floor=dict(rec, sha256='x')), {}, [('04h', A_)])                   # noqa: E731
    assert ask() is None
    with patch((CFG.catalog_conform, 'SUN_PARTLY_OUTSIDE', 'refuse')):
        assert 'was judged by the Sun limits' in ask()
        assert DO.floor_list([('04h', A_, 'taken in')])[1]['directories'][0]['twilight'] == 2
    assert 'was judged by the Sun limits None' in DO.floor_refusal(
        dict(floor={k: v for k, v in dict(rec, sha256='x').items() if k != 'sun_limits'}), {}, [('04h', A_)])


def test_floor_refusal():
    CFG, _R, DO, _TS, _BG = mods()
    d = fresh('refusal')
    a, b, n = (catalog(f'{d}/{x}', [det(1, -28.0, lst=L)]) for x, L in (('a', '04h'), ('b', '05h'), ('n', '04h')))
    rec = dict(DO.floor_list([('04h', a, 'taken in'), ('05h', b, 'taken in'), ('04h', n, 'night')])[1], sha256='x')
    ld, nd = {'04h': a, '05h': b}, [('04h', n)]
    ask = lambda r=rec, l=ld, k=nd: DO.floor_refusal(dict(floor=r), l, k)                                 # noqa: E731
    assert ask() is None
    assert 'made no below-floor list' in DO.floor_refusal({}, ld, nd) and 'made no below-floor list' in ask(dict(rec, sha256=''))
    with patch((CFG.catalog_sublst, 'ELEV_FLOOR_DEG', 25.5)):
        assert 'judged at 25.0 deg, the floor is 25.5 deg' in ask()
    # one directory more, one less, another one of the same LST
    assert f'05h={b} (not grouped)' in ask(l={'04h': a}) and f'04h={d}/z (not judged)' in ask(k=nd + [('04h', f'{d}/z')])
    m = ask(l={'04h': a, '05h': f'{d}/z'})
    assert f'05h={b} (not grouped)' in m and f'05h={d}/z (not judged)' in m, m
    # a table changed, removed, or written since the list was made
    for D in (a, b, n):
        for f_ in ('master_catalog.csv', 'frame_times.csv'):
            os.rename(f'{D}/{f_}', f'{D}/x')
            assert f'{D}/{f_} changed since' in ask() and 'None now' in ask(), ask()
            shutil.copy(f'{D}/x', f'{D}/{f_}')
            assert ask() is None
            with open(f'{D}/{f_}', 'a') as f:
                f.write('\n')
            assert f'{D}/{f_} changed since' in ask(), ask()
            os.replace(f'{D}/x', f'{D}/{f_}')
            assert ask() is None
    c = catalog(f'{d}/c', [det(1)], times=False)
    r2 = dict(DO.floor_list([('04h', c, 'taken in')], times=lambda *k: TIMES[k[4]])[1], sha256='x')
    assert DO.floor_refusal(dict(floor=r2), {'04h': c}, []) is None
    catalog(c, [det(1)])
    assert f'{c}/frame_times.csv changed since' in DO.floor_refusal(dict(floor=r2), {'04h': c}, [])


OC = ('lst', 'band', 'night', 'stokes', 'gates', 'verdict', 'reason')


def table(d, listed=(), omit=(), cover=(), data=None, name='deep_omission.csv'):
    """A decision table of 04h with its coverage record; ``listed``: detections of its below-floor list (None: no list)."""
    _C, _R, _DO, _TS, BG = mods()
    os.makedirs(d, exist_ok=True)
    p = write_csv(f'{d}/{name}', OC, [dict(lst='04h', band='41MHz', night=NIGHT, stokes='V', gates='beam', verdict='KEEP', reason='t')]
                  + [dict(lst=k[0], band=k[1], night=k[2], stokes=k[3], gates='beam', verdict='OMIT', reason='t') for k in omit])
    if data is None and listed is not None:
        q = write_csv(f'{d}/tmp_list', BG.FLOOR_COLS, [low_row(r) for r in listed])
        with open(q, 'rb') as f:
            data = f.read()
    cells = {('04h', '41MHz', NIGHT, 'I'): 3, ('04h', '41MHz', NIGHT, 'V'): 1}
    cells.update({k: 1 for k in cover})
    BG.write_cells(p, cells, floor=data)
    return p


DARK = 'twilight: Sun -9.6 to -8.0 deg, the whole image above the limits of -12 deg rising and -18 deg setting (Gregg 2026-12-27)'


def listed_bytes(d, rows):
    with open(write_csv(f'{d}/rows', _bg().FLOOR_COLS, rows), 'rb') as f:
        return f.read()


def _bg():
    return mods()[4]


def low_row(r, el=24.5, peak=24.6, **more):
    return dict({c: r[c] for c in ('cand_id', 'lst', 'date', 'band', 'stokes', 'ra', 'dec', 'peak_ra', 'peak_dec')},
                elevation_deg=el, elevation_peak_deg=peak, floor_deg='25.0', date_obs='a', date_end='b', directory='D', **more)


def test_reader():
    _C, _R, _DO, _TS, BG = mods()
    d = fresh('reader')
    a, b, c = det(1), det(2), det(3, stokes='V')
    om = BG.Omission(table(f'{d}/t', [a, c]))
    assert set(om.floor) == {a['cand_id'], c['cand_id']} and om.floor_sha256 == sha(om.floor_path) == \
        hashlib.sha256(om.floor_data).hexdigest() and om.floor_path == f'{d}/t/deep_omission_floor.csv'
    cov = read_csv(om.cells_path)
    assert len(cov) == 2 and {r['floor_sha256'] for r in cov} == {om.floor_sha256} and om.files() == [
        om.path, om.cells_path, om.floor_path], cov
    # a listed detection is dropped with its cell, every other of the cell is kept
    I = ('04h', '41MHz', NIGHT, 'I')
    assert om.omitted(a['cand_id']) == I and om.omitted(b['cand_id']) is None and om.omitted(c['cand_id'], 'V') == I[:3] + ('V',)
    kept, gone = om.split([a, b, c])
    assert [r['cand_id'] for r in kept] == [b['cand_id']] and len(gone) == 2
    assert om.outcome(a['cand_id'], 'I') == BG.FLOOR_OUTCOME != BG.OMIT_OUTCOME
    s = om.summary(gone)
    assert s['floor_sha256'] == om.floor_sha256 and s['below_floor'] == 2 and s['dropped'] == 2 and s['omit_keys'] == 0, s
    assert BG.Omission(om.path, om.sha256, om.cells_sha256).floor == om.floor                       # as recorded, from the parse
    # listed for the Sun alone, for its elevation, for both
    x = BG.Omission(table(f'{d}/sun', data=listed_bytes(d, [low_row(a, 30.0, 31.0, sun=DARK), low_row(b, sun=DARK), low_row(c)])))
    assert [x.outcome(r['cand_id'], r['stokes']) for r in (a, b, c)] == [BG.SUN_OUTCOME, BG.FLOOR_OUTCOME, BG.FLOOR_OUTCOME] and \
        BG.SUN_OUTCOME != BG.FLOOR_OUTCOME and x.split([a, b, c])[0] == []
    # a detection both listed and in an OMIT cell: the OMIT cell's outcome
    o2 = BG.Omission(table(f'{d}/both', [a, c], omit=[I]))
    assert o2.outcome(a['cand_id'], 'I') == o2.outcome(b['cand_id'], 'I') == BG.OMIT_OUTCOME and \
        o2.outcome(c['cand_id'], 'V') == BG.FLOOR_OUTCOME and o2.omitted(b['cand_id']) == I
    # no list: the coverage record of before, byte for byte, no new key in the summary
    n = BG.Omission(table(f'{d}/none', None))
    with open(n.cells_path, newline='') as f:
        assert f.read() == ('lst,band,night,stokes,verdict,detections,table_sha256\r\n'
                            f'04h,41MHz,{NIGHT},I,,3,{n.sha256}\r\n04h,41MHz,{NIGHT},V,KEEP,1,{n.sha256}\r\n')
    assert (n.floor, n.floor_sha256, n.floor_data) == ({}, '', None) and n.files() == [n.path, n.cells_path] and \
        not {'floor_sha256', 'below_floor'} & set(n.summary()) and not os.path.exists(n.floor_path)
    # an empty list is a list
    e = BG.Omission(table(f'{d}/empty', []))
    assert e.floor == {} and e.floor_sha256 and e.files()[2:] == [e.floor_path] and e.summary()['below_floor'] == 0
    # the list missing, changed, put beside a table that names none, or of another table
    p = table(f'{d}/x', [a])
    q = BG.floor_path(p)
    with open(q, 'rb') as f:
        data = f.read()
    for name, fn, word in (('missing', lambda: os.remove(q), 'does not exist'),
                           ('changed', lambda: open(q, 'wb').write(data.replace(b'24.5', b'24.4')), 'has sha256'),
                           ('of another table', lambda: shutil.copy(om.floor_path, q), 'has sha256')):
        fn()
        m = raises(BG.Refused, BG.Omission, p)
        assert word in m and 'missing, changed or another table' in m and 'REFUSING' in m, (name, m)
    with open(q, 'wb') as f:
        f.write(data)
    assert set(BG.Omission(p).floor) == {a['cand_id']}
    shutil.copy(q, n.floor_path)
    assert 'names none as the below-floor list' in raises(BG.Refused, BG.Omission, n.path)
    os.remove(n.floor_path)
    assert BG.Omission(n.path).floor == {}
    # a coverage record whose rows name two lists
    cp = BG.cells_path(p)
    with open(cp, newline='') as f:
        t = f.read()
    sha_ = BG.Omission(p).floor_sha256
    with open(cp, 'w', newline='') as f:
        f.write(t.replace(sha_, '', 1))
    assert ' and none as the below-floor list' in raises(BG.Refused, BG.Omission, p)
    # rows a list may not hold
    far = det(9, band='50MHz')
    for name, rows, word in (
            ('twice', [low_row(a), low_row(a)], 'twice'),
            ('at the limit', [low_row(a, 25.0, 25.0)], 'not below its limit'),
            ('above', [low_row(b), low_row(a, 25.1, 26)], a['cand_id'] + ' not below its limit'),
            ('no number', [low_row(a, 'nan', 'nan')], 'not below its limit'),
            ('other words of the Sun', [low_row(a, 30.0, 30.0, sun='daytime')], 'not below its limit, nor outside the Sun limits'),
            ('an empty elevation', [low_row(a, '', 24.0)], 'not below its limit'),
            ('an uncovered cell', [low_row(far)], 'in no cell of the coverage record'),
            ('another LST', [dict(low_row(a), lst='05h')], 'in no cell of the coverage record'),
            ('another band', [dict(low_row(a), band='50MHz')], 'in no cell of the coverage record'),
            ('no name', [dict(low_row(a), cand_id='x')], 'in no cell of the coverage record')):
        with open(write_csv(f'{d}/rows', BG.FLOOR_COLS, rows), 'rb') as f:
            p = table(f'{d}/{name.replace(" ", "_")}', data=f.read())
        m = raises(BG.Refused, BG.Omission, p)
        assert word in m and 'cannot be used' in m and m.startswith('1 row(s)'), (name, m)
    # one of the two elevations below the limit is enough
    for name, el in (('fitted', (24.9, 30.0)), ('peak', (30.0, 24.9))):
        with open(write_csv(f'{d}/rows', BG.FLOOR_COLS, [low_row(a, *el)]), 'rb') as f:
            assert set(BG.Omission(table(f'{d}/one_{name}', data=f.read())).floor) == {a['cand_id']}
    p = table(f'{d}/cols', data=b'cand_id,lst\r\n')
    assert 'has the columns cand_id, lst, not' in raises(BG.Refused, BG.Omission, p)
    p = table(f'{d}/bytes', data=b'\xff\xfe\x00')
    assert 'unreadable' in raises(BG.Refused, BG.Omission, p)


def test_the_list_stays():
    """extends: a table grown from the recorded one carries its list; none, or another, is refused - in both directions."""
    _C, _R, _DO, _TS, BG = mods()
    d = fresh('extends')
    a, c = det(1), det(3, stokes='V')
    with open(BG.floor_path(table(f'{d}/old', [a])), 'rb') as f:
        data = f.read()
    old = BG.Omission(f'{d}/old/deep_omission.csv')
    N2 = '2025-01-05'

    def grown(name, floor):
        p = f'{d}/{name}/deep_omission.csv'
        os.makedirs(os.path.dirname(p))
        with open(p, 'wb') as f:
            f.write(old.data + f'04h,41MHz,{N2},I,beam,KEEP,t\r\n'.encode())
        BG.write_cells(p, {('04h', '41MHz', NIGHT, 'I'): 3, ('04h', '41MHz', NIGHT, 'V'): 1, ('04h', '41MHz', N2, 'I'): 2},
                       floor=floor)
        return BG.Omission(p)
    assert grown('same', data).extends(old.ref()) == ''
    with open(BG.floor_path(table(f'{d}/other', [a, c])), 'rb') as f:
        other = f.read()
    for name, floor in (('none', None), ('another', other), ('emptied', data.split(b'\r\n')[0] + b'\r\n')):
        m = grown(name, floor).extends(old.ref())
        assert 'a listed detection would come back, or another one leave' in m, (name, m)
    bare = BG.Omission(table(f'{d}/bare', None))
    assert 'recorded table' in BG.Omission(f'{d}/same/deep_omission.csv').extends(bare.ref()) and \
        'below-floor list' in BG.Omission(f'{d}/same/deep_omission.csv').extends(bare.ref())


def test_builder_input():
    """omission_input leaves the listed detections out of the builder's input; the per-detection record names why each left; a
    key whose every detection is listed builds nothing."""
    _C, _R, _DO, _TS, BG = mods()
    d = fresh('builder')
    a, b, c = det(1), det(2), det(3, stokes='V')
    om = BG.Omission(table(f'{d}/t', [a], omit=[('04h', '41MHz', NIGHT, 'V')]))
    sel = write_csv(f'{d}/selected.csv', MC, [a, b, c])
    p, gone = BG.omission_input(sel, f'{d}/out', om)
    assert p != sel and [r['cand_id'] for r in read_csv(p)] == [b['cand_id']] and [r['cand_id'] for r in gone] == [
        a['cand_id'], c['cand_id']], gone
    part = write_csv(f'{d}/part.csv', BG.DETREC_COLS, [dict(cand_id=b['cand_id'], builder_outcome='survivor')])
    assert BG.omission_outcomes(part, gone, f'{d}/out', om) == 2
    assert [(r['cand_id'], r['builder_outcome']) for r in read_csv(part)] == [
        (b['cand_id'], 'survivor'), (a['cand_id'], BG.FLOOR_OUTCOME), (c['cand_id'], BG.OMIT_OUTCOME)], read_csv(part)
    sel = write_csv(f'{d}/only.csv', MC, [a])
    assert 'or in its below-floor list: nothing to build' in raises(BG.Refused, BG.omission_input, sel, f'{d}/out2', om)
    assert BG.omission_only_part(f'{d}/only_part.csv', [a, c], 'out2', om) == 2
    assert [r['builder_outcome'] for r in read_csv(f'{d}/only_part.csv')] == [BG.FLOOR_OUTCOME, BG.OMIT_OUTCOME]


class Unit:
    def __init__(self):
        self.meta, self.notes = {}, []

    def note(self, s):
        self.notes.append(s)

    def refuse(self, s):
        from exopipe.phase3.core.record import Refusal
        raise Refusal(s)


def test_serve_checks():
    """After the merge: the list in the build is the grouping's, and no table of the build names a listed detection. At the end
    of the build: every row judged again at its window's mid-time; without a list neither check says anything."""
    CFG, Refusal, _DO, _TS, BG = mods()
    from exopipe.phase3.lib.catalog.wraps import sublst_rejudge_per_lst as RJ
    from exopipe.phase3.lib.serve import sublst_build as SB
    from exopipe.phase3.lib.serve import tenmin_removals as TR
    assert SB.FLOOR_COPY == RJ.FLOOR_COPY == TR.BELOW_FLOOR == 'deep_omission' + BG.FLOOR_SUFFIX
    assert SB.DETECTION_IDS == RJ.ID_COLS
    d = fresh('serve')
    a, b = det(1, -28.0), det(2)
    om, none = BG.Omission(table(f'{d}/t', [a])), BG.Omission(table(f'{d}/none', None))
    B = f'{d}/B'

    def build(o=om, rows=(b,), copy=True):
        if not os.path.isdir(B):
            os.makedirs(B)
        for f_ in os.listdir(B):
            if os.path.isfile(f'{B}/{f_}'):
                os.remove(f'{B}/{f_}')
        with open(f'{B}/deep_omission_summary.txt', 'w') as f:
            f.write(f'decision table: {o.path}; 1 decisions\n')
        shutil.copy(o.path, f'{B}/deep_omission.csv')
        if copy and o.floor_sha256:
            shutil.copy(o.floor_path, f'{B}/{SB.FLOOR_COPY}')
        catalog(B, list(rows))
        write_csv(f'{B}/source_catalogs_I_sb/41MHz_source_members.csv', ['source_id', 'cand_id'],
                  [dict(source_id='J', cand_id=r['cand_id']) for r in rows])
        write_csv(f'{B}/deep_omission_dropped.csv', MC, [a])         # the drop's own record names them
        return Unit()
    u = build()
    SB.check_merge_omission(B, om, u)
    assert u.meta['merge_omission']['floor_list'] == dict(path=om.floor_path, sha256=om.floor_sha256, copy=f'{B}/{SB.FLOOR_COPY}',
                                                          rows=1) and 'none in a table of the build' in u.notes[-1], u.meta
    rec = SB.elevation_floor_check(B, u)
    assert rec['rows'] == 0 and u.meta['elevation_floor'] == dict(limit_deg=25.0, rows=1, below=0) and \
        '1 rows judged' in u.notes[-1], (rec, u.meta)
    # a table that names a listed detection, whichever table and column
    for rel, col in (('master_catalog.csv', 'cand_id'), ('pertie_detections.csv', 'cand_id'), ('selected_V_wb.csv', 'cand_id'),
                     ('source_catalogs/tenmin_selection_I.csv', 'member_cand_id'),
                     ('source_catalogs_V_wb/Red_sources_survivors.csv', 'best_cand_id')):
        build()
        write_csv(f'{B}/{rel}', ['x', col], [{'x': '1', col: b['cand_id']}, {'x': '2', col: a['cand_id']}])
        m = raises(Refusal, SB.check_merge_omission, B, om, Unit())
        assert m.startswith('G6c') and f'{rel} 1 ({a["cand_id"]})' in m, (rel, m)
        assert SB.listed_left(B, {b['cand_id']})[rel] == [b['cand_id']]
        os.remove(f'{B}/{rel}')
    # the copy: missing, or other bytes; the grouping's list gone or changed since
    build(copy=False)
    assert f'{B}/{SB.FLOOR_COPY} is missing' in raises(Refusal, SB.check_merge_omission, B, om, Unit())
    build()
    with open(f'{B}/{SB.FLOOR_COPY}', 'ab') as f:
        f.write(b'\r\n')
    assert f'the below-floor list {B}/{SB.FLOOR_COPY} has sha256' in raises(Refusal, SB.check_merge_omission, B, om, Unit())
    build()
    os.rename(om.floor_path, f'{d}/kept')
    try:
        assert f'{om.floor_path} is missing' in raises(Refusal, SB.check_merge_omission, B, om, Unit())
        shutil.copy(BG.floor_path(table(f'{d}/other', [b])), om.floor_path)
        assert f'the below-floor list {om.floor_path} has sha256' in raises(Refusal, SB.check_merge_omission, B, om, Unit())
    finally:
        os.replace(f'{d}/kept', om.floor_path)
    # no list: no copy expected, one there refuses; the end-of-build check does not judge the build (a row below stays)
    u = build(none, rows=(a, b))
    SB.check_merge_omission(B, none, u)
    assert 'floor_list' not in u.meta['merge_omission'] and SB.elevation_floor_check(B, u) is None and \
        'elevation_floor' not in u.meta, u.meta
    shutil.copy(om.floor_path, f'{B}/{SB.FLOOR_COPY}')
    assert 'exists though the grouping\'s table' in raises(Refusal, SB.check_merge_omission, B, none, Unit())
    # the end of the build: a row below the floor at either position that no list names (a night's, a later rebuild's), a row
    # without a time, a member that is no row of master_catalog.csv
    for low in (det(5, -28.0, -20.0), det(6, -20.0, -28.0)):
        u = build(rows=(b, low))
        SB.check_merge_omission(B, om, u)
        m = raises(Refusal, SB.elevation_floor_check, B, u)
        assert 'nothing below the elevation floor is served' in m and low['cand_id'] in m and 'elevation_floor' not in u.meta, m
    build(rows=(b, det(7, k=3)))
    write_csv(f'{B}/frame_times.csv', FT, [r for r in read_csv(f'{B}/frame_times.csv') if r['date'].endswith('02')])
    from exopipe.phase3.lib.catalog import tests_sublst as TSL
    with patch((_TS, 'window_times', lambda *k: None), (TSL, '_legacy', lambda name: None)):     # no production code root on GitHub
        assert 'no window time or no elevation for 1 row(s)' in raises(Refusal, SB.elevation_floor_check, B, Unit())
    build()
    write_csv(f'{B}/source_catalogs_I_sb/41MHz_source_members.csv', ['source_id', 'cand_id'], [dict(cand_id=c['cand_id']) for c in
                                                                                             (b, det(8))])
    m = raises(Refusal, SB.elevation_floor_check, B, Unit())
    assert m.startswith('G34 1 member detection(s) of source_catalogs_I_sb/41MHz_source_members.csv') and det(8)['cand_id'] in m, m


def test_serve_wiring():
    """The build calls: the grouping's table and its files are inputs; the merge gets the list; the check on the finished build is
    the last call of the views unit."""
    import inspect
    from exopipe.phase3.lib.serve import sublst_build as SB
    src = inspect.getsource(SB.views_stage)
    body = [x.strip() for x in src[src.index('tess_coverage(u, plan, B, log)'):].splitlines()]
    assert body[1].startswith('elevation_floor_check(B, u)'), body[:3]
    src = inspect.getsource(SB.build_stage)
    assert src.index('check_merge_omission(B, om, u)') > src.index('merge_call(plan.lsts, table, floor=om)'), 'order'
    assert 'for p in om.files():' in inspect.getsource(SB.grouping_omission_table)
    assert src.index('record_nights_left_out(B, u)') > src.index('check_merge_omission(B, om, u)'), 'order'


def test_nights_left_out():
    """The build and the removals gate name the nights that the switch left out of the grouping, with their detections, as absent;
    a build that holds a row of one refuses."""
    _C, Refusal, _DO, _TS, _BG = mods()
    from exopipe.phase3.lib.catalog import grouping_stage as GS
    from exopipe.phase3.lib.serve import sublst_build as SB
    from exopipe.phase3.lib.serve import tenmin_removals as TR
    d = fresh('left_out')
    N1, N2 = f'{d}/23h_B/2026-12-08', f'{d}/23h_B/2026-12-10'
    row = lambda c, L, n: dict(cand_id=c, lst=L, date=n + 'T01', band='82MHz', stokes='V')                    # noqa: E731
    cols = ['cand_id', 'lst', 'date', 'band', 'stokes']
    mine = [row(f'V1_23h_2026-12-08T01_82MHz_000{k}', '23h', '2026-12-08') for k in (2, 1)]
    B = f'{d}/build'
    for x, rows in ((N1, mine), (N2, []), (B, [row('a', '23h', '2025-12-08'), row('b', '22h', '2026-12-08')])):
        os.makedirs(x)
        write_csv(f'{x}/master_catalog.csv', cols, rows)
    with patch((GS, 'nights_left_out', lambda g: [])):
        assert SB.record_nights_left_out(B, Unit(), 'g') == 0 and not os.path.exists(f'{B}/nights_left_out.csv')
        assert TR.describe_left_out(B, {}) == []
    with patch((GS, 'nights_left_out', lambda g: [('23h', N1), ('23h', N2)])):
        u, ins = Unit(), []
        u.add_input = ins.append
        assert SB.record_nights_left_out(B, u, 'g') == 3 and ins == [f'{x}/master_catalog.csv' for x in (N1, N2)], ins
        got = [(r['lst'], r['night'], r['cand_id']) for r in read_csv(f'{B}/nights_left_out.csv')]
        ids = [mine[1]['cand_id'], mine[0]['cand_id']]
        assert got == [('23h', '2026-12-08', c) for c in ids] + [('23h', '2026-12-10', '')], got
        lines = TR.describe_left_out(B, {ids[1]: 1})
        assert len(lines) == 2 and all(x.startswith('absent: the night 23h 2026-12-') for x in lines) and \
            f'2 detection(s) ({", ".join(ids)}), 1 served now' in lines[0] and '0 detection(s) (none), 0 served now' in lines[1], lines
        write_csv(f'{B}/master_catalog.csv', cols, [row('c', '23h', '2026-12-10')])
        m = raises(Refusal, SB.record_nights_left_out, B, Unit(), 'g')
        assert m.startswith('G35 1 detection(s) of the build') and '23h 2026-12-08, 23h 2026-12-10): c' in m, m


def test_content():
    """The product class 'omission_floor': every listed row computed again from its own positions and times."""
    CFG, _R, DO, _TS, BG = mods()
    from exopipe.phase3.core import validate
    d = fresh('content')
    a, b = det(1, -28.0), det(2, -20.0, -28.0)
    data, _rec = DO.floor_list([('04h', catalog(f'{d}/cat', [a, b, det(3)]), 'taken in')])
    run = lambda p: list(validate.run('omission_floor', p, tier='sublst'))                                # noqa: E731
    q = BG.floor_path(table(f'{d}/t', data=data))
    res = run(q)
    assert res and all(r['passed'] for r in res) and any('2 detection(s) below 25 deg' in json.dumps(r) for r in res), res
    e = run(BG.floor_path(table(f'{d}/empty', data=data.split(b'\r\n')[0] + b'\r\n')))
    assert e and all(r['passed'] for r in e), e
    t = data.decode()
    row = [r for r in t.splitlines() if a['cand_id'] in r][0]
    el = row.split(',')[9]
    for name, new in (('another elevation', t.replace(el, f'{float(el) - 0.001:.9f}')),
                      ('another position', t.replace(row, row.replace(',-28.0,', ',-28.5,', 1))),
                      ('another peak', t.replace(row, ','.join(row.split(',')[:8] + ['-28.5'] + row.split(',')[9:]))),
                      ('another time', t.replace(row, row.replace('T05:26:00', 'T05:20:00')))):
        assert new != t, name
        res = run(BG.floor_path(table(f'{d}/{name.replace(" ", "_")}', data=new.encode())))
        assert res and not any(r['passed'] for r in res) and a['cand_id'] in json.dumps(res), (name, res)
    with patch((CFG.catalog_sublst, 'ELEV_FLOOR_DEG', 24.0)):
        assert not any(r['passed'] for r in run(q))
    with open(q, 'ab') as f:
        f.write(b'\r\n')
    assert not any(r['passed'] for r in run(q))


def test_present_dirs():
    """What the switch's re-rate judges: every LST's catalog directory (a re-rated one by its --omit-lst-dir) and the present
    grouping's night directories, in its order; a present grouping that cannot be read refuses."""
    CFG, Refusal, DO, TS, _BG = mods()
    from exopipe.phase3.core import cells
    from exopipe.phase3.lib.catalog import grouping_stage as GS
    nights = [['05h', '/n/05h_b'], ['04h', '/n/04h_a'], ['04h', '/n/04h_b']]
    pres = ('p', 'x', dict(meta=dict(input_nights=nights)))
    with patch((GS, 'regroup_present', lambda d: pres), (TS, 'lst_catalog_dir', lambda L, arm: f'/cat/{L}_{arm}')):
        ld, nd = DO.present_group_dirs({'19h': '/re/19h'})
    assert list(ld) == list(cells.LSTS) and len(ld) == 24 and ld.pop('19h') == '/re/19h' and all(
        D == f'/cat/{L}_{CFG.catalog_sublst.ARM}' for L, D in ld.items()), ld
    assert nd == [tuple(x) for x in nights], nd

    # the nights the switch leaves out of the grouping are not judged: by name, the ones left out before stay named
    more = [['23h', '/n/23h_B/2026-12-10'], ['22h', '/n/22h_B/2026-12-10'], ['23h', '/n/23h_B/2026-12-08']]
    pres = ('p', 'x', dict(meta=dict(input_nights=nights + more, nights_left_out=[['01h', '/n/01h_B/2026-01-01']])))
    assert CFG.search_sublst.SWITCH_NIGHTS_LEFT_OUT == {'23h': ('2026-12-08', '2026-12-10')}
    with patch((GS, 'regroup_present', lambda d: pres), (TS, 'lst_catalog_dir', lambda L, arm: f'/cat/{L}_{arm}')):
        assert DO.present_group_dirs({})[1] == [tuple(x) for x in nights + more[1:2]]
    assert GS.switch_nights(pres[2])[1] == [('01h', '/n/01h_B/2026-01-01'), ('23h', '/n/23h_B/2026-12-08'),
                                            ('23h', '/n/23h_B/2026-12-10')]

    def none(d):
        raise GS.StageRefusal('no record')
    with patch((GS, 'regroup_present', none)):
        assert 'night directories of the present 10-minute grouping: no record' in raises(Refusal, DO.present_group_dirs, {})
    for got, want in (('', False), ('ab', True)):
        with patch((GS, 'present_floor_list', lambda d, S, got=got: got)):
            assert DO.present_has_floor() is want


def test_a_night_carries_the_list():
    """The per-hour item's omit unit names the list among its inputs and its outputs; the audit pass's carry_night writes it beside
    the table it carries a night to; the audit's verdict of a listed detection is "removed by elevation"."""
    _C, Refusal, DO, _TS, BG = mods()
    from exopipe.phase3.lib.catalog import audit_sublst as AU
    from exopipe.phase3.lib.catalog import grouping_stage as GS
    from exopipe.phase3.lib.catalog import incremental_sublst as IS
    d = fresh('night')
    a, b, c = det(1), det(2), det(3, stokes='V')
    N2, V = '2025-01-05', ('04h', '41MHz', NIGHT, 'V')

    def appended(par, out, floor):
        """What append_night leaves for the night N2: the parent's bytes, one row, the night's cell, the record."""
        os.makedirs(out)
        p = f'{out}/deep_omission.csv'
        with open(p, 'wb') as f:
            f.write(par.data + f'04h,41MHz,{N2},I,beam,OMIT,t\r\n'.encode())
        BG.write_cells(p, {**{k: BG._ndet(n) for k, n in par.detections.items()}, ('04h', '41MHz', N2, 'I'): 2}, floor=floor)
        s = dict(lst='04h', night=N2, status='appended', table=BG.Omission(p).ref(), parent=par.ref(), appended_rows=1,
                 appended_cells=1, verdicts='1 OMIT')
        with open(f'{out}/{DO.APPEND_RECORD}', 'w') as f:
            json.dump(s, f)
        return s
    for name, listed in (('with', [a, c]), ('without', None)):
        par = BG.Omission(table(f'{d}/{name}', listed, omit=[V]))
        ins, outs = [], []
        u = Unit()
        u.add_input, u.add_output = ins.append, lambda p, cls, **k: outs.append((cls, p, k))
        with patch((GS, 'grouping_omission', lambda g, *k: par), (GS, 'recorded_inputs', lambda g, S: ({}, [])),
                   (DO, 'append_night', lambda *k, **kw: appended(par, k[4], par.floor_data))):
            _p, t = IS._rate_night(u, dict(grouping_dir='g', lst='04h', night=N2, omission=par.ref(), frozen_from='f'), f'{d}/n_{name}')
        q = f'{d}/n_{name}/{DO.APPEND_DIR}/deep_omission_floor.csv'
        assert ins == par.files() and [x[1:] for x in outs if x[0] == 'omission_floor'] == (
            [(q, dict(tier='sublst', decisions=t['path']))] if listed else []), (ins, outs)
        assert [x[0] for x in outs if x[0] != 'omission_floor'] == ['omission_decisions', 'omission_cells', 'omission_append'], outs
        # carried to another table (the replay's, with another verdict of an earlier night), which has the list too
        p2 = f'{d}/replay_{name}/deep_omission.csv'
        os.makedirs(os.path.dirname(p2))
        with open(p2, 'wb') as f:
            f.write(par.data + b'04h,41MHz,2025-01-03,I,beam,KEEP,t\r\n')
        BG.write_cells(p2, {k: BG._ndet(n) for k, n in par.detections.items()}, floor=par.floor_data)
        s = DO.carry_night(BG.Omission(p2).ref(), '04h', N2, f'{d}/n_{name}/{DO.APPEND_DIR}/{DO.APPEND_RECORD}', f'{d}/carried_{name}')
        T2 = BG.Omission(s['table']['path'])
        assert s['status'] == 'carried' and T2.floor_data == par.floor_data and T2.rated_cells('04h', N2), s
        # the audit's verdicts: a listed detection, one kept, one in an OMIT cell (listed too), one nothing explains
        D = catalog(f'{d}/cat_{name}', [a, b, c, det(4)])
        v = AU.night_verdicts(D, '04h', {b['cand_id']: b}, par)
        assert [v[x['cand_id']]['rule'] for x in (a, b, c, det(4))] == [
            'elevation' if listed else 'unexplained', '', 'deep_omission', 'unexplained'], v
        if listed:
            assert v[a['cand_id']]['verdict'] == 'removed' and v[a['cand_id']]['row']['cand_id'] == a['cand_id'] and \
                v[a['cand_id']]['reason'] == 'elevation 24.5 deg, at its peak 24.6 deg (below-floor list)', v[a['cand_id']]
            q = BG.Omission(table(f'{d}/sun_{name}', data=listed_bytes(d, [low_row(a, 30.0, 30.0, sun=DARK)])))
            v = AU.night_verdicts(D, '04h', {b['cand_id']: b}, q)[a['cand_id']]
            assert (v['verdict'], v['rule'], v['reason']) == ('removed', 'conformance', DARK), v


def main():
    tests = [v for k, v in globals().items() if k.startswith('test_') and isinstance(v, types.FunctionType)]
    tests = [t for t in tests if not sys.argv[1:] or t.__name__ in sys.argv[1:]]
    fails = []
    for t in tests:
        try:
            t()
            print(f'PASS {t.__name__}')
        except Exception:
            import traceback
            traceback.print_exc()
            fails.append(t.__name__)
    print(f'{len(tests) - len(fails)} of {len(tests)} passed' + (f'; failed: {fails}' if fails else ''))
    if not fails:
        shutil.rmtree(T, ignore_errors=True)
    return 1 if fails or not tests else 0


if __name__ == '__main__':
    sys.exit(main())
