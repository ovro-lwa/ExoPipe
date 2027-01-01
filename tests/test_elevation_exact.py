#!/usr/bin/env python3
"""Tests of the exact elevation (R-GREGG-20261219-ELEVATION-EXACT-ON-SERVED-AND-DOC-UPDATE-APPROVED; the design
/fast/gh/claude_tmp/elev_fix_20261219/DESIGN.md sections 2 and 8): data-free, plain checks, runnable with python in a few
seconds (the clv15 parity check runs where /lustre/gh/main/clv15 is readable, else it is skipped and says so).

    NUMPY_MADVISE_HUGEPAGE=0 /opt/devel/pipeline/envs/py38_orca_nkosogor/bin/python3 tests/test_elevation_exact.py

T1 the function (core/astrometry.elevation_exact_deg): a fixed table to 1e-6 deg (astropy AltAz at
   common/pipeline_config.OVRO_LOC, pressure 0, the pinned IERS-A table common/iers_config.IERS_TABLE_FILE: UT1-UTC
   and polar motion); one frame per distinct instant equals an array obstime; NaN for a non-finite position or time; the
   table set for the call only (the process-wide table and auto_download untouched, a later apparent sidereal time of a
   current date still works); read once per process; no warning on any call; a time outside the table (after its last
   prediction, at exactly its last row - astropy falls back there -, before its first row) refuses, naming the time and the
   table, and one second before its last row computes without a warning; a table file whose sha256 is not the pin
   refuses; parity with clv15 phase3_snapshot_astro.elevation_exact_deg (the snapshot tier's) on 1e4 rows under the same
   table.
T2 the times: a deep frame at its (DATE-OBS + DATE-END) / 2 (frame_mid_utc; refuses a missing or reversed pair); a
   snapshot 10-s row at its record's instant_mid_unix, never the file-name ts (a row 900 s from it); a 1-min row at its
   block ts + 30 s, never its first member's instant (31 s before ts); the deep floor at the frame mid-time, never the
   mid-hour LST.
T3 the split: the deep floor on the exact elevation (catalog_conform.DEEP_ELEV_FUNCTION 'exact-altaz'), the table band key
   on the formula at the same time (removal_rules.deep_band_elevation): a position the formula puts below 25 deg and the
   exact elevation above passes the floor; one either side of 35 deg keeps its formula band.
T4 the lint: every function computing the formula itself is classified (FORMULA_DEFS, a ratchet); every call of a
   function that can return the formula - the definitions, production's in place, and every wrapper, transitively - is at
   a listed site (file, function) with a one-line reason (a recorded input: the band key, the harvest cut; bins of a fit,
   not a floor; the legacy 'formula' function and 'mid-hour' epoch; display and vendored code; content tests); the
   latitude literals are the listed ones, a ratchet - a new one fails, one removed updates the list.
T5 (the elevation floor as a cause at the served-removals gate) is tests/test_served_removals.py test_each_cause.
"""
import ast
import io
import os
import re
import subprocess
import sys
import tokenize
import warnings

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
os.environ.setdefault('NUMPY_MADVISE_HUGEPAGE', '0')

import numpy as np                                               # noqa: E402

warnings.simplefilter('ignore')                                  # imports' notes (T1 records the exact elevation's own warnings)
from exopipe.phase3.core import astrometry as A                  # noqa: E402

FAILS, N = [], [0]
CLV15 = '/lustre/gh/main/clv15/phase3_snapshot_astro.py'


def check(what, ok, detail=''):
    N[0] += 1
    print(('PASS ' if ok else 'FAIL ') + what + ('' if ok else f'  {str(detail)[:800]}'))
    if not ok:
        FAILS.append(what)


# (RA deg, Dec deg, UTC) -> the exact elevation (deg), computed 2026-12-19 with astropy 5.2.2 (py38) and 6.1.7 (py310) at
# OVRO_LOC, pressure 0, the pinned IERS-A table (identical to 1e-7 deg); astropy 4.1 gives them to 5e-8 deg. Under the
# bundled IERS-B table (no UT1-UTC, the mean pole) they differ by up to 2.1e-4 deg
TABLE = [(10.0, 20.0, '2025-01-03T05:00:00', 43.9562011), (200.0, 50.0, '2024-12-20T12:34:56', 58.7024492),
         (83.63, 22.01, '2025-05-01T03:10:00', 32.9877231), (299.87, 40.73, '2025-08-09T07:00:00', 84.9279157),
         (350.85, 58.81, '2025-10-14T02:00:00', 48.1389169), (187.7, 12.39, '2026-01-12T05:30:00', -9.4486100)]


def test_t1_function():
    from astropy.time import Time
    from astropy.coordinates import SkyCoord, AltAz
    from astropy.utils import iers
    import astropy.units as u
    from exopipe.common.pipeline_config import OVRO_LOC
    t = Time([x[2] for x in TABLE], scale='utc')
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        el = A.elevation_exact_deg([x[0] for x in TABLE], [x[1] for x in TABLE], t)
        A.elevation_exact_deg([x[0] for x in TABLE], [x[1] for x in TABLE], t)
    check('T1 no warning on a first or a repeated call (no IERS-range note, no download, no ERFA "dubious year")',
          not caught, [f'{w.category.__name__}: {str(w.message)[:100]}' for w in caught])
    tab, path, (lo, hi) = A.iers_table()
    import hashlib
    from exopipe.common import iers_config as IC
    check('T1 the table is the pinned file, read once per process (one cached load, the same object every call)',
          len(A._IERS) == 1 and A.iers_table()[0] is tab and path.endswith(IC.IERS_TABLE_FILE)
          and hashlib.sha256(open(path, 'rb').read()).hexdigest() == IC.IERS_TABLE_SHA256
          and (Time(lo, format='mjd').iso[:10], Time(hi, format='mjd').iso[:10]) == ('1973-01-02', '2027-12-10'),
          (len(A._IERS), path, Time(lo, format='mjd').iso, Time(hi, format='mjd').iso))
    want = np.array([x[3] for x in TABLE])
    check('T1 the fixed table to 1e-6 deg (a pressure above 0 moves 25 deg by 0.035 deg; the latitude 37.2398 by up to '
          '2.3e-5 deg)', np.allclose(el, want, rtol=0, atol=1e-6), np.abs(el - want).max())
    check('T1 unix seconds and an astropy Time give the same values',
          np.array_equal(el, A.elevation_exact_deg([x[0] for x in TABLE], [x[1] for x in TABLE], t.unix)))
    rng = np.random.default_rng(7)
    ra, dec = rng.uniform(0, 360, 300), rng.uniform(-30, 90, 300)
    tu = 1735700000.0 + 600.0 * rng.integers(0, 12, 300)
    got = A.elevation_exact_deg(ra, dec, tu)
    with iers.earth_orientation_table.set(tab):
        ref = SkyCoord(ra=ra * u.deg, dec=dec * u.deg, frame='icrs').transform_to(
            AltAz(obstime=Time(tu, format='unix', scale='utc'), location=OVRO_LOC, pressure=0 * u.hPa)).alt.deg
    with iers.earth_orientation_table.set(iers.IERS_B.open()):
        refb = SkyCoord(ra=ra * u.deg, dec=dec * u.deg, frame='icrs').transform_to(
            AltAz(obstime=Time(tu, format='unix', scale='utc'), location=OVRO_LOC, pressure=0 * u.hPa)).alt.deg
    check('T1 the call uses the pinned table, not the bundled IERS-B (300 rows of 2025-01-01: they differ by > 1e-5 deg, '
          'up to 4e-4 deg)', 1e-5 < np.abs(got - refb).max() < 4e-4, np.abs(got - refb).max())
    check('T1 one frame per distinct instant equals an array obstime (300 rows, 12 instants) to 1e-9 deg',
          np.allclose(got, ref, rtol=0, atol=1e-9), np.abs(got - ref).max())
    bad = A.elevation_exact_deg([10.0, np.nan, 10.0, 10.0], [20.0, 20.0, np.inf, 20.0],
                                [1735700000.0, 1735700000.0, 1735700000.0, np.nan])
    check('T1 NaN where a position or the time is not finite, the finite row computed',
          np.isfinite(bad[0]) and np.isnan(bad[1:]).all(), bad)
    check('T1 a single position and time: an array of one', A.elevation_exact_deg(10.0, 20.0, 1735700000.0).shape == (1,))
    for what, when in (('after the table\'s last prediction (2027-12-10)', '2027-12-11T00:00:00'),
                       ('at exactly the table\'s last row (2027-12-10T00:00, where astropy falls back to the mean pole)',
                        '2027-12-10T00:00:00'),
                       ('before its first row (1973-01-02)', '1972-06-01T00:00:00')):
        try:
            A.elevation_exact_deg([10.0, 11.0], [20.0, 21.0], [1735700000.0, Time(when, scale='utc').unix])
            why = None
        except A.IERSCoverageError as e:
            why = str(e)
        check(f'T1 a time {what} REFUSES, naming the time and the table', why and when in why
              and path in why and 'REFUSING' in why, why)
    t_last = Time('2027-12-09T23:59:59', scale='utc').unix          # (the string's parse warns of ERFA's "dubious year")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        last = A.elevation_exact_deg(10.0, 20.0, t_last)
    check('T1 one second before the table\'s last row computes (finite) with no warning (no fallback: astropy\'s IERS status '
          'there is a prediction, not beyond the table)', np.isfinite(last).all() and not caught,
          (last, [str(w.message)[:100] for w in caught]))
    lo = A.iers_table()[2][0]
    t_first = (lo - 40587.0) * 86400.0                             # the first covered row's instant, unix s (UTC days)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        first = A.elevation_exact_deg(10.0, 20.0, t_first)
    try:
        A.elevation_exact_deg(10.0, 20.0, t_first - 1.0)
        before = None
    except A.IERSCoverageError as e:
        before = str(e)
    check(f'T1 at exactly the table\'s first covered row (MJD {lo:.0f}) it computes (finite) with no warning; one second '
          f'before it REFUSES (the lower bound is inclusive, the upper one exclusive)',
          np.isfinite(first).all() and not caught and bool(before) and 'REFUSING' in before,
          (first, [str(w.message)[:100] for w in caught], before))
    saved, A._IERS[:] = list(A._IERS), []
    pin = IC.IERS_TABLE_SHA256
    try:
        IC.IERS_TABLE_SHA256 = '0' * 64
        A._IERS_CONFIG[:] = [IC]
        try:
            A.elevation_exact_deg(10.0, 20.0, 1735700000.0)
            why = None
        except ValueError as e:
            why = str(e)
    finally:
        IC.IERS_TABLE_SHA256 = pin
        A._IERS[:] = saved
    check('T1 a table file whose sha256 is not iers_config.IERS_TABLE_SHA256 REFUSES', why and 'sha256' in why
          and 'REFUSING' in why, why)
    auto, default = iers.conf.auto_download, iers.earth_orientation_table.get()
    A.elevation_exact_deg(10.0, 20.0, 1735700000.0)
    try:
        st = Time('2026-06-01T00:00:00', scale='utc').sidereal_time('apparent', longitude=-118.28 * u.deg).deg
        ok_st = bool(np.isfinite(st))
    except Exception as e:      # IERSRangeError: the process-wide table moved to IERS-B
        ok_st = repr(e)
    check('T1 the pinned table is set for the call only: the process-wide table and iers.conf.auto_download untouched, '
          'and a later apparent sidereal time of a current date computes (removal_rules.frame_mid_lst_deg)',
          iers.conf.auto_download == auto and iers.earth_orientation_table.get() is default and ok_st is True,
          (iers.conf.auto_download, auto, ok_st))
    if not os.path.isfile(CLV15):
        print(f'SKIP T1 parity with clv15: {CLV15} not readable here')
        return
    import importlib.util
    spec = importlib.util.spec_from_file_location('clv15_snapshot_astro', CLV15)
    m = importlib.util.module_from_spec(spec)
    sys.path.insert(0, os.path.dirname(CLV15))
    try:
        spec.loader.exec_module(m)
    finally:
        sys.path.remove(os.path.dirname(CLV15))
    ra, dec = rng.uniform(0, 360, 10000), rng.uniform(-30, 90, 10000)
    tu = 1735700000.0 + 10.0 * rng.integers(0, 100, 10000)
    with iers.earth_orientation_table.set(tab):
        theirs = m.elevation_exact_deg(ra, dec, tu)
    ours = A.elevation_exact_deg(ra, dec, tu)
    check('T1 parity with clv15 phase3_snapshot_astro.elevation_exact_deg (the snapshot tier\'s) on 1e4 rows, 100 instants, '
          'under the pinned table: equal to 1e-6 deg', np.allclose(ours, theirs, rtol=0, atol=1e-6),
          np.abs(ours - theirs).max())


def test_t2_times():
    from astropy.time import Time
    from exopipe.phase3.lib.search import removal_rules as RR
    mid = A.frame_mid_utc('2025-01-03T05:00:00', '2025-01-03T06:00:00')
    check('T2 deep: the frame mid-time is (DATE-OBS + DATE-END) / 2', abs(mid.unix - Time('2025-01-03T05:30:00').unix) < 1e-6,
          mid.isot)
    for what, pair in (('a missing DATE-END', ('2025-01-03T05:00:00', '')), ('a reversed pair', ('2025-01-03T06:00:00',
                                                                                                  '2025-01-03T05:00:00'))):
        try:
            A.frame_mid_utc(*pair)
            ok = False
        except ValueError:
            ok = True
        check(f'T2 deep: {what} refuses (never a nominal LST)', ok)
    ts = 1735880400.0                       # a minute start
    check('T2 snapshot 10-s: the record\'s instant_mid_unix, never the file-name ts (a row 900 s from it)',
          A.snapshot_time_unix('10s', ts + 900.0, ts) == ts + 900.0)
    check('T2 snapshot 1-min: the block ts + 30 s, never its first member\'s instant (31 s before ts)',
          A.snapshot_time_unix('1min', ts - 31.0, ts) == ts + 30.0)
    tiers = np.array(['10s', '1min', '10s'])
    check('T2 snapshot arrays: per row by tier', list(A.snapshot_times_unix(tiers, np.array([ts + 900.0, ts - 31.0, ts]),
                                                                            np.array([ts, ts, ts]))) == [ts + 900.0, ts + 30.0, ts])
    for what, args in (('an unknown tier', ('30s', ts, ts)), ('a 10-s row without its instant', ('10s', None, ts)),
                       ('a 1-min row without its ts', ('1min', ts, None)), ('a non-finite time', ('10s', float('nan'), ts))):
        try:
            A.snapshot_time_unix(*args)
            ok = False
        except ValueError:
            ok = True
        check(f'T2 snapshot: {what} refuses', ok)
    ra, dec, ft = 337.0458174937502, 53.86702193440409, ('2025-01-17T04:37:00', '2025-01-17T05:37:00.000')
    el, words = RR.deep_elevation('05h', ra, dec, epoch='frame-mid', frame_time=ft, function='exact-altaz')
    at_mid = float(A.elevation_exact_deg(ra, dec, A.frame_mid_utc(*ft))[0])
    at_obs = float(A.elevation_exact_deg(ra, dec, Time(ft[0], scale='utc'))[0])
    check('T2 deep floor: the exact elevation at the frame mid-time (not at DATE-OBS, not at the mid-hour LST)',
          el == at_mid and abs(el - at_obs) > 0.5 and abs(el - RR.mid_hour_elevation('05h', ra, dec)) > 0.5
          and words == 'at the frame mid-time', (el, at_mid, at_obs, RR.mid_hour_elevation('05h', ra, dec), words))
    try:
        RR.deep_elevation('05h', ra, dec, epoch='frame-mid', frame_time=None, function='exact-altaz')
        ok = False
    except (ValueError, TypeError) as e:
        ok = True
    check('T2 deep floor: a frame without its times refuses', ok)


def test_t3_split():
    from exopipe.phase3.config import CFG
    from exopipe.phase3.lib.search import removal_rules as RR
    cc = CFG.catalog_conform
    check('T3 the config: the deep floor on the exact elevation at the frame mid-time',
          (cc.DEEP_ELEV_FUNCTION, cc.DEEP_ELEV_EPOCH, cc.DEEP_ELEV_FLOOR_DEG) == ('exact-altaz', 'frame-mid', 25.0),
          (cc.DEEP_ELEV_FUNCTION, cc.DEEP_ELEV_EPOCH, cc.DEEP_ELEV_FLOOR_DEG))
    # positions found 2026-12-19 by a search over one-hour frames of January 2025 (margins >= 0.06 deg either side)
    cases = [('formula below 25, exact above: the floor passes, the band key is the formula\'s', 25.0, 337.0458174937502,
              53.86702193440409, ('2025-01-17T04:37:00', '2025-01-17T05:37:00.000'), 'below', 'above'),
             ('exact below 25, formula above: the floor removes', 25.0, 227.16339993972792, 35.70933014679157,
              ('2025-01-18T09:05:00', '2025-01-18T10:05:00.000'), 'above', 'below'),
             ('formula below 35, exact above: band el25-35 kept', 35.0, 319.7276736691678, 21.907720172630825,
              ('2025-01-22T00:44:00', '2025-01-22T01:44:00.000'), 'below', 'above'),
             ('exact below 35, formula above: band el35-50 kept', 35.0, 33.8496264235227, 54.54189437148523,
              ('2025-01-22T20:10:00', '2025-01-22T21:10:00.000'), 'above', 'below')]
    for what, edge, ra, dec, ft, fside, xside in cases:
        floor = RR.deep_elevation('05h', ra, dec, frame_time=ft)[0]              # the config's function and epoch
        band = RR.deep_band_elevation('05h', ra, dec, frame_time=ft)
        formula = RR.deep_elevation('05h', ra, dec, frame_time=ft, function='formula')[0]
        side = lambda v: 'below' if v < edge else 'above'                       # noqa: E731
        check(f'T3 {what}', side(band) == fside and side(floor) == xside and band == formula
              and abs(floor - band) > 0.1, (floor, band, formula))
    # the array form (conform_check.floor_elevations: the conformance check and the adopt prefilter) gives the same floor
    arr = RR.deep_elevations('05h', [c[2] for c in cases], [c[3] for c in cases], [c[4] for c in cases])
    one = [RR.deep_elevation('05h', c[2], c[3], frame_time=c[4])[0] for c in cases]
    frm = RR.deep_elevations('05h', [c[2] for c in cases], [c[3] for c in cases], [c[4] for c in cases], function='formula')
    check('T3 deep_elevations (arrays) is the exact floor, row for row deep_elevation\'s; under function=\'formula\' the formula',
          np.allclose(arr, one, rtol=0, atol=1e-9) and np.all(np.abs(arr - frm) > 0.1)
          and np.allclose(frm, [RR.deep_band_elevation('05h', c[2], c[3], frame_time=c[4]) for c in cases], rtol=0, atol=1e-9),
          (arr, one, frm))
    a = RR.frame_band_elevation('05h', 337.0458174937502, 53.86702193440409,
                                {'DATE-OBS': '2025-01-17T04:37:00', 'DATE-END': '2025-01-17T05:37:00.000'})
    check('T3 the frame band key (header times) is the formula\'s', a < 25.0, a)
    # the engine handoff: the search step hands the engine child the floor's function (deep_step.engine_env); the child reads
    # it (engine_elev_function: unset, empty or an unknown value REFUSES - never a silent fallback, the review of
    # 2026-12-19); the engine judges both Stokes' floors with it and keys both table bands on the formula
    # (deep_search.run_deep_cell)
    from exopipe.phase3.lib.search import deep_step as DST
    from exopipe.phase3.core import legacy
    interp = legacy.interpreter
    legacy.interpreter = lambda name: f'/x/python_{name}'      # the site file's interpreters (none in CI)
    try:
        env = DST.engine_env('/x/coadd', '/x/att', '/x/flow', 'TEST', '/x/arch', '/x/tmp', stokes='V')
    finally:
        legacy.interpreter = interp
    old = os.environ.pop(RR.ELEV_FUNCTION_ENV, None)
    got = []
    try:
        for v in (None, '', 'exact-altaz', 'formula', 'refracted'):
            os.environ.pop(RR.ELEV_FUNCTION_ENV, None)
            if v is not None:
                os.environ[RR.ELEV_FUNCTION_ENV] = v
            try:
                got.append(RR.engine_elev_function())
            except RuntimeError as e:
                got.append('refused' if 'REFUSING' in str(e) and RR.ELEV_FUNCTION_ENV in str(e) else repr(e))
    finally:
        os.environ.pop(RR.ELEV_FUNCTION_ENV, None)
        if old is not None:
            os.environ[RR.ELEV_FUNCTION_ENV] = old
    check('T3 the step hands the engine the floor\'s function (engine_env); the engine reads it; unset or empty REFUSES '
          '(no fallback to the formula), an unknown value refuses', env.get(RR.ELEV_FUNCTION_ENV) == cc.DEEP_ELEV_FUNCTION
          == 'exact-altaz' and got == ['refused', 'refused', 'exact-altaz', 'formula', 'refused'],
          (env.get(RR.ELEV_FUNCTION_ENV), got))
    esrc = open(os.path.join(REPO, 'exopipe', 'phase3', 'lib', 'search', 'deep_search.py')).read()
    counts = (esrc.count('_efn = _RR.engine_elev_function()'), esrc.count("_RR.frame_elevation(lst, *c['_b02_pos'], "),
              esrc.count("_fhV[d], epoch=_eep, function=_efn)"), esrc.count("_fhI[d_], epoch=_eep, function=_efn)"),
              esrc.count("c['_b02_el'] = _RR.frame_band_elevation(lst, *c['_b02_pos'], _fhV[d], epoch=_eep)"),
              esrc.count("c['_b02_el'] = _RR.frame_band_elevation(lst, *c['_b02_pos'], _fhI[d_], epoch=_eep)"),
              esrc.count("c['_b02_el'] = "))
    check('T3 the engine judges the V and I floors with the step\'s function and keys both table bands on the formula',
          counts == (1, 2, 1, 1, 1, 1, 2), counts)
    # the deep chain's conform stage records the floor's function and epoch in its stage.json, which the conformant_catalog
    # content test reads (lib/catalog/tests.conformance_record; its reading is tested in tests/test_conform_check.py
    # test_conformant_floor_at_the_recorded_function): the configured ones in check mode, production's in remove mode
    want = {'elev_function': "c.catalog_conform.DEEP_ELEV_FUNCTION if mode == 'check' else 'formula'",
            'elev_epoch': "c.catalog_conform.DEEP_ELEV_EPOCH if mode == 'check' else 'mid-hour'"}
    src = open(os.path.join(REPO, 'exopipe', 'phase3', 'lib', 'catalog', 'deep_chain.py')).read()
    got = [{k.arg: ast.dump(k.value) for k in n.keywords if k.arg in want} for n in ast.walk(ast.parse(src))
           if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == 'write_stage_json'
           and any(k.arg in want for k in n.keywords)]
    check("T3 the deep chain's conform stage records catalog_conform.DEEP_ELEV_FUNCTION / DEEP_ELEV_EPOCH in check mode "
          "(stage.json, read by the conformant_catalog content test)",
          got == [{k: ast.dump(ast.parse(v, mode='eval').body) for k, v in want.items()}], got)


# T4: the formula elevation (the spherical formula at an LST; core/astrometry.elevation_formula_deg and its kin) is called
# only at the listed sites, each with a one-line reason (the review of 2026-12-19: every call of a function that can return
# the formula, wrappers included). FORMULA_DEFS classifies every function that computes asin / acos of sines and cosines
# itself (a ratchet: an unlisted one fails): 'formula' returns a formula elevation (its callers must be listed), 'inline'
# uses one for its own purpose and returns none, 'other' is not an elevation (a separation, a projection, a beam's zenith
# angle). FORMULA_NAMES_EXTRA are formula functions the detector cannot see (production code in place; the formula's LST).
# FORMULA_SITES: (file, enclosing function, callee) -> (calls, returns the formula, reason); a site marked as returning
# the formula makes its function a formula function too, whose callers must be listed in turn (transitive). Names match by
# name alone, whatever the module: a same-named call elsewhere must be listed as well (conservative).
FORMULA_DEFS = {
    ('exopipe/phase3/core/astrometry.py', 'elevation_formula_deg'): ('formula', 'the legacy formula (band keys, fit bins)'),
    ('exopipe/phase3/lib/calibrate/cuts.py', 'elev_mid_hour'): ('formula', 'the table band key at the mid-hour LST'),
    ('exopipe/phase3/lib/calibrate/cuts.py', 'elev_window'): ('formula', 'the 10-minute table band key at the window LST'),
    ('exopipe/phase3/lib/catalog/audit_sublst.py', 'elevation_separate_deg'): ('formula', 'not the formula: the exact '
                                                                 'elevation a second way (CIRS, Earth rotation angle), for '
                                                                 'the audit\'s completion test; its callers stay listed'),
    ('exopipe/phase3/lib/catalog/grouping.py', 'elevation_pa'): ('formula', 'the grouping covariance\'s elevation and angle'),
    ('exopipe/phase3/lib/catalog/tests.py', '_mid_el'): ('formula', 'a remove-mode stage re-judged at production\'s formula'),
    ('exopipe/phase3/lib/masters/shflux.py', 'elevation_deg'): ('formula', 'which calibrators are high enough to scale a Master'),
    ('exopipe/phase3/lib/notify/sources.py', 'elevation_deg'): ('formula', 'the hour email\'s elevation filter of a forced '
                                                                 'event without a floor elevation (mid-hour)'),
    ('exopipe/phase3/lib/photometry/tests.py', '_elevation'): ('formula', 'the deep photometry engine\'s formula, re-run'),
    ('exopipe/phase3/lib/photometry/tests_fluxscale.py', '_elevation'): ('formula', 'the cutout writer\'s formula, re-run'),
    ('exopipe/phase3/lib/search/deep_search.py', '_mid_hour_elev'): ('formula', 'the engine\'s table band key'),
    ('exopipe/phase3/lib/search/removal_rules.py', '_elevation'): ('formula', 'removal_rules\' formula (band key, mid-hour)'),
    ('exopipe/phase3/lib/search/removal_rules.py', 'derivation_elevation'): ('formula', 'the table derivation\'s 20-deg cut'),
    ('exopipe/phase3/lib/search/size_rule.py', 'elevation'): ('formula', 'the size rule\'s domain, as it was derived'),
    ('exopipe/phase3/lib/snapshot_engine/phase3_snapshot_cutouts.py', '_elevation'): ('formula', 'the cutouts\' in-view cut'),
    ('exopipe/phase3/lib/snapshot_engine/phase3_snapshot_search.py', 'elevation_masks'): ('formula', 'the snapshot search '
                                                                                         'domain mask (vendored engine)'),
    ('exopipe/phase3/lib/snapshot_engine/phase3_snapshot_search.py', 'attach_positions'): ('inline', 'bins of a fit, not a '
                                                                                           'floor: the error model column'),
    ('exopipe/phase3/lib/snapshot_engine/phase3_snapshot_inject.py', 'make_manifest'): ('inline', 'injections drawn within a '
                                                                                        'zenith angle (a test sample)'),
    ('exopipe/phase3/lib/snapshot_engine/phase3_snapshot_inject.py', 'make_manifest_snr'): ('inline', 'injections drawn '
                                                                                            'within a zenith angle'),
    ('exopipe/phase1/sky_prior.py', 'pixel_sky'): ('other', 'the RA / Dec of an image pixel'),
    ('exopipe/phase3/core/astrometry.py', 'sep_arcmin'): ('other', 'an angular separation'),
    ('exopipe/phase3/lib/catalog/grouping.py', '_sep_arcsec'): ('other', 'an angular separation'),
    ('exopipe/phase3/lib/catalog/grouping.py', 'radec'): ('other', 'a tangent-plane offset to RA / Dec'),
    ('exopipe/phase3/lib/catalog/tests_per_instant.py', '_sep_deg'): ('other', 'an angular separation'),
    ('exopipe/phase3/lib/catalog/tests_snapshot.py', 'run_checks._sep'): ('other', 'an angular separation'),
    ('exopipe/phase3/lib/forced/tests_snapshot.py', 'sep_arcmin'): ('other', 'an angular separation'),
    ('exopipe/phase3/lib/forced/wide_jobs.py', 'tan_pos'): ('other', 'a tangent-plane position'),
    ('exopipe/phase3/lib/hybrid/recon.py', 'prior_scale'): ('other', 'discs around peeled sources (separations)'),
    ('exopipe/phase3/lib/masters/pb_apply.py', 'residual_gain'): ('other', 'the zenith angle of a zenith-centered image pixel'),
    ('exopipe/phase3/lib/mosaic/content.py', 'Tile.aperture'): ('other', 'an aperture radius (separations)'),
    ('exopipe/phase3/lib/mosaic/coadd_jysr.py', 'weight_map'): ('other', 'separations from the places without weight'),
    ('exopipe/phase3/lib/photometry/tests.py', '_sep_arcmin'): ('other', 'an angular separation'),
    ('exopipe/phase3/lib/photometry/tests.py', '_t8'): ('other', 'separations from the bright sources'),
    ('exopipe/phase3/lib/search/removal_rules.py', 'pulsar_consistency'): ('other', 'separations from a pulsar'),
    ('exopipe/phase3/lib/search/size_rule.py', 'ateam_sep'): ('other', 'an angular separation'),
    ('exopipe/phase3/lib/snapshot_engine/phase3_snapshot_cutouts.py', '_sep_arcmin'): ('other', 'an angular separation'),
    ('exopipe/phase3/lib/snapshot_engine/phase3_snapshot_inject.py', '_sepd'): ('other', 'an angular separation'),
    ('exopipe/phase3/phase3_sb_assemble.py', '_sep_amin'): ('other', 'an angular separation')}
FORMULA_NAMES_EXTRA = {
    'window_elevation': 'exopipe_ops gate_inputs.window_elevation: the nominal window LST and the formula (production)',
    'elev': 'exopipe_ops source localization LOC.elev: the formula (production, in place)',
    'frame_mid_lst_deg': 'removal_rules: the formula\'s LST at a frame mid-time (its input, not an elevation)'}
_FIT = 'bins of a fit, not a floor'
_BAND = 'the table band key: the parent-curve tables were derived at the formula'
FORMULA_SITES = {
    ('exopipe/phase3/lib/catalog/audit_sublst.py', '_Audit.verify', 'elevation_separate_deg'): (1, False, 'the audit\'s '
        'completion test: the floor\'s verdicts judged by a second calculation; it removes nothing'),
    ('exopipe/phase3/core/fitting.py', 'detection_position', 'elevation_formula_deg'): (1, False, _FIT + ' (astrometric '
                                                                                        'error model)'),
    ('exopipe/phase3/core/fitting.py', 'radio_position', 'elevation_formula_deg'): (1, False, _FIT + ' (astrometric error '
                                                                                    'model)'),
    ('exopipe/phase3/lib/catalog/grouping.py', 'covariance', 'elevation_pa'): (1, False, _FIT + ' (grouping covariance)'),
    ('exopipe/phase3/lib/catalog/grouping_inputs.py', '_finish', 'elevation_pa'): (1, False, _FIT + ' (the covariance\'s '
                                                                                   'el / q inputs)'),
    ('exopipe/phase3/lib/catalog/wraps/source_localization.py', 'fitted_detections.detections', 'elev'): (
        1, False, _FIT + ' (the localization error model)'),
    ('exopipe/phase3/lib/search/removal_rules.py', '_model_error', 'elev'): (1, False, _FIT + ' (the error model)'),
    ('exopipe/phase3/lib/calibrate/bright_parent.py', 'in_search_kept', 'elev_mid_hour'): (1, False, 'a tally by table band'),
    ('exopipe/phase3/lib/calibrate/cuts.py', 'compare', 'elev_mid_hour'): (1, False, 'the dry-run diff\'s band label'),
    ('exopipe/phase3/lib/calibrate/cuts.py', 'compare', 'elev_window'): (1, False, 'the dry-run diff\'s band label'),
    ('exopipe/phase3/lib/calibrate/cuts.py', 'cuts', 'elev_mid_hour'): (1, False, _BAND),
    ('exopipe/phase3/lib/calibrate/cuts.py', 'cuts', 'elev_window'): (1, False, _BAND),
    ('exopipe/phase3/lib/calibrate/cuts.py', 'band_key_at_risk', 'elev_window'): (1, False, _BAND + ' (the rows the 10-minute '
                                                                                  'band-key clamp would key, counted where '
                                                                                  'it does not run: a refusal)'),
    ('exopipe/phase3/lib/search/adopt.py', 'table_verdict_misses', 'mid_hour_elevations'): (2, False, _BAND),
    ('exopipe/phase3/lib/search/adopt.py', 'pulsar_decisions', 'band_elevation'): (1, False, _BAND),
    ('exopipe/phase3/lib/search/adopt.py', 'pulsar_decisions', 'elevation'): (1, False, 'the floor, under '
                                                                              'catalog_conform.DEEP_ELEV_FUNCTION'),
    ('exopipe/phase3/lib/search/deep_search.py', 'run_deep_cell', '_mid_hour_elev'): (2, False, _BAND + ' (mid-hour)'),
    ('exopipe/phase3/lib/search/deep_search.py', 'run_deep_cell', 'frame_band_elevation'): (2, False, _BAND),
    ('exopipe/phase3/lib/search/deep_search.py', 'run_deep_cell', 'frame_elevation'): (2, False, 'the floor, under the '
                                                                                       'step\'s EXOPIPE3_DEEP_ELEV_FUNCTION'),
    ('exopipe/phase3/lib/search/removal_rules.py', 'table_cuts', 'mid_hour_elevations'): (1, False, _BAND + ' (mid-hour)'),
    ('exopipe/phase3/lib/search/removal_rules.py', 'table_noise_rms', 'derivation_elevation'): (
        1, False, 'the table derivation\'s 20-deg harvest cut (a recorded input)'),
    ('exopipe/phase3/lib/search/removal_rules.py', 'conform', 'deep_elevation'): (1, False, 'the floor, under '
                                                                                  'catalog_conform.DEEP_ELEV_FUNCTION'),
    ('exopipe/phase3/lib/search/removal_rules.py', 'deep_elevation', '_elevation'): (1, True, 'its \'formula\' function'),
    ('exopipe/phase3/lib/search/removal_rules.py', 'deep_elevation', 'frame_mid_lst_deg'): (1, True, 'the formula\'s LST'),
    ('exopipe/phase3/lib/search/removal_rules.py', 'deep_elevation', 'mid_hour_elevation'): (1, True, 'its \'mid-hour\' '
                                                                                             'epoch (production\'s)'),
    ('exopipe/phase3/lib/search/removal_rules.py', 'deep_elevations', '_elevation'): (2, True, 'its \'formula\' function '
                                                                                      'and \'mid-hour\' epoch'),
    ('exopipe/phase3/lib/search/removal_rules.py', 'deep_elevations', 'frame_mid_lst_deg'): (1, True, 'the formula\'s LST'),
    ('exopipe/phase3/lib/search/removal_rules.py', 'deep_band_elevation', 'deep_elevation'): (1, True, _BAND),
    ('exopipe/phase3/lib/search/removal_rules.py', 'frame_band_elevation', 'deep_band_elevation'): (1, True, _BAND),
    ('exopipe/phase3/lib/search/removal_rules.py', 'frame_elevation', 'deep_elevation'): (1, True, 'the floor under the '
                                                                                         'handed function'),
    ('exopipe/phase3/lib/search/removal_rules.py', 'mid_hour_elevation', '_elevation'): (1, True, _BAND + ' (mid-hour)'),
    ('exopipe/phase3/lib/search/removal_rules.py', 'mid_hour_elevations', '_elevation'): (1, True, _BAND + ' (mid-hour)'),
    ('exopipe/phase3/lib/catalog/conform_check.py', 'elevation', 'deep_elevation'): (1, True, 'the floor under the '
                                                                                     'configured function'),
    ('exopipe/phase3/lib/catalog/conform_check.py', 'floor_elevations', 'deep_elevations'): (1, True, 'the floor under the '
                                                                                             'configured function'),
    ('exopipe/phase3/lib/catalog/conform_check.py', 'band_elevation', 'deep_band_elevation'): (1, True, _BAND),
    ('exopipe/phase3/lib/catalog/conform_check.py', 'check', 'floor_elevations'): (1, False, 'the floor, under '
                                                                                   'catalog_conform.DEEP_ELEV_FUNCTION'),
    ('exopipe/phase3/lib/catalog/conform_check.py', 'check', 'band_elevation'): (1, False, _BAND),
    ('exopipe/phase3/lib/catalog/tests.py', 'conformance_record', '_mid_el'): (1, False, 'content test: a remove-mode stage '
                                                                              'at production\'s recorded formula'),
    ('exopipe/phase3/lib/catalog/tests.py', 'conformance_record', 'deep_elevation'): (1, False, 'content test: a stage at '
                                                                                      'its recorded function'),
    ('exopipe/phase3/lib/search/tests.py', 'reproduces_the_archived_attempt', 'deep_elevation'): (
        1, False, 'content test: an archived attempt at its recorded function'),
    ('exopipe/phase3/lib/search/size_rule.py', 'in_domain', 'elevation'): (1, False, 'the size rule\'s domain (a recorded '
                                                                           'input of its derivation)'),
    ('exopipe/phase3/lib/snapshot_engine/phase3_snapshot_search.py', '_search_one_stokes', 'elevation_masks'): (
        1, False, 'the snapshot search domain (vendored engine; the floor is judged exact downstream)'),
    ('exopipe/phase3/lib/snapshot_engine/phase3_snapshot_search.py', 'run_minute_tier_only', 'elevation_masks'): (
        1, False, 'the snapshot search domain (vendored engine; the floor is judged exact downstream)'),
    ('exopipe/phase3/lib/snapshot_engine/phase3_snapshot_cutouts.py', 'write_cutouts', '_elevation'): (
        2, False, 'the cutouts\' in-view cut (vendored writer; display, not a floor)'),
    ('exopipe/phase3/lib/photometry/cutouts_probe.py', 'inview_mode', '_elevation'): (1, False, 'the cutouts\' in-view cut, '
                                                                                      'probed (display)'),
    ('exopipe/phase3/lib/photometry/tests.py', '_t8', '_elevation'): (
        2, False, 'content test: the targets and controls the deep photometry engine\'s own floor expects (production in '
                  'place, deep_forced_phot.py elev)'),
    ('exopipe/phase3/lib/photometry/tests_fluxscale.py', 'expected_targets', '_elevation'): (
        2, False, 'content test: the cutouts the writer\'s in-view cut expects'),
    ('exopipe/phase3/lib/masters/shflux.py', 'measure', 'elevation_deg'): (1, False, 'the Master flux scale\'s calibrator '
                                                                           'choice (above 50 deg; not a catalog floor)'),
    ('exopipe/phase3/lib/notify/sources.py', 'targets', 'elevation_deg'): (1, False, 'the hour email\'s elevation filter '
                                                                           'of a forced event without an exact elevation '
                                                                           'at the floor\'s time (10-s: no instant in the '
                                                                           'event lists; no frame or window time): '
                                                                           'mid-hour, as before'),
    ('exopipe/phase3/lib/notify/sources.py', 'floor_elevations', 'deep_elevations'): (
        1, True, 'the hour email\'s elevation: the deep floor\'s value, under catalog_conform.DEEP_ELEV_FUNCTION'),
    ('exopipe/phase3/lib/notify/sources.py', 'floor_elevations', 'deep_elevation'): (
        1, False, 'only its refusal without the frame\'s times, which names the missing input (the value is not used)'),
    ('exopipe/phase3/lib/notify/sources.py', 'set_floor_elevations', 'floor_elevations'): (
        1, False, 'the hour email\'s Elevation column: the floor\'s value (the one the filter judged)'),
    ('exopipe/phase3/lib/notify/sources.py', 'collect', 'floor_elevations'): (
        1, False, 'the hour email\'s elevation filter of the transient list: the floor\'s value'),
    ('exopipe/phase3/lib/notify/sources.py', 'targets', 'floor_elevations'): (
        1, False, 'the hour email\'s elevation filter of a deep or 10-minute forced event: the floor\'s value')}
# the latitude literals (37.2...) in code and strings, per file - a ratchet: a new one fails; one removed updates this list.
# The site's location is common/pipeline_config.OVRO_LOC; the rest are mirrors of production, recorded-input latitudes
# (37.2398 of the table derivations), the frames' reference declination 37.2158 (not a latitude), vendored code, or
# legacy seed modules - a parity-run follow-up moves the site latitudes (the design, section 1).
LATITUDE_LITERALS = {
    'exopipe/common/pipeline_config.py': 1, 'exopipe/phase2/extractor_pb_75.py': 1,
    'exopipe/phase3/config/steps/calibrate.py': 1, 'exopipe/phase3/config/steps/catalog.py': 11,
    'exopipe/phase3/config/steps/followup.py': 1, 'exopipe/phase3/config/steps/forced.py': 2,
    'exopipe/phase3/config/steps/jupiter.py': 1, 'exopipe/phase3/config/steps/mosaic.py': 1,
    'exopipe/phase3/config/steps/notify.py': 1, 'exopipe/phase3/config/steps/pages.py': 1,
    'exopipe/phase3/config/steps/photometry.py': 4, 'exopipe/phase3/config/steps/search.py': 1,
    'exopipe/phase3/core/fitting.py': 2, 'exopipe/phase3/lib/calibrate/cuts.py': 2,
    'exopipe/phase3/lib/catalog/deep_binding.py': 1, 'exopipe/phase3/lib/catalog/xcat.py': 1,
    'exopipe/phase3/lib/masters/coadd.py': 1, 'exopipe/phase3/lib/masters/shflux.py': 2,
    'exopipe/phase3/lib/mosaic/coadd_jysr.py': 1, 'exopipe/phase3/lib/photometry/cutout.py': 1,
    'exopipe/phase3/lib/photometry/flux_check_cutout.py': 1, 'exopipe/phase3/lib/photometry/solar_system_cutout.py': 1,
    'exopipe/phase3/lib/search/candidates.py': 1, 'exopipe/phase3/lib/search/deep_search.py': 1,
    'exopipe/phase3/lib/search/search_i.py': 1, 'exopipe/phase3/lib/search/search_v.py': 1,
    'exopipe/phase3/lib/search/size_rule.py': 1, 'exopipe/phase3/lib/snapshot_engine/phase3_snapshot_cutouts.py': 2,
    'exopipe/phase3/lib/snapshot_engine/phase3_snapshot_search.py': 2, 'exopipe/phase3/mosaic_flux_vs_zd.py': 2,
    'exopipe/phase3/phase3_gate_analysis.py': 1, 'exopipe/phase3/phase3_hwj_lightcurves.py': 1,
    'exopipe/phase3/phase3_hwj_phot.py': 1, 'exopipe/phase3/phase3_hwj_snap.py': 1}
LAT = re.compile(r'37\.2\d+')


def _sources():
    files = subprocess.run(['git', 'ls-files', 'exopipe/*.py'], cwd=REPO, stdout=subprocess.PIPE,
                           universal_newlines=True, check=True).stdout.split()
    for f in files:
        with open(os.path.join(REPO, f)) as fh:
            yield f, fh.read()


INVERSE = {'asin', 'arcsin', 'acos', 'arccos'}


def _name(f):
    return f.id if isinstance(f, ast.Name) else f.attr if isinstance(f, ast.Attribute) else None


def _scan(src):
    """({qualname: names it calls}, [(qualname, name, 'call' | 'ref')]) of one source. A def or class is its own scope (a
    lambda belongs to its enclosing one); a 'ref' is an attribute, or a name the file defines or imports as a function,
    loaded and not called (a function handed on)."""
    tree, scope = ast.parse(src), {}
    def assign(node, q):
        for ch in ast.iter_child_nodes(node):
            cq = (q + '.' if q != '<module>' else '') + ch.name if isinstance(
                ch, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) else q
            scope[id(ch)] = cq
            assign(ch, cq)
    assign(tree, '<module>')
    callee = {id(n.func) for n in ast.walk(tree) if isinstance(n, ast.Call)}
    local = {n.name for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))} | {
        a.asname or a.name for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) for a in n.names}
    own, uses = {}, []
    for n in ast.walk(tree):
        q = scope.get(id(n), '<module>')
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)):
            own.setdefault(q, set())
        elif isinstance(n, ast.Call):
            own.setdefault(q, set()).add(_name(n.func))
            uses.append((q, _name(n.func), 'call'))
        elif (isinstance(n, ast.Attribute) or isinstance(n, ast.Name) and n.id in local) and isinstance(n.ctx, ast.Load) \
                and id(n) not in callee:      # a bare name only where the file defines or imports a function of that name
            uses.append((q, _name(n), 'ref'))
    return own, uses


def inline_formulas(sources):
    """{(file, function): inverse functions} of every function computing asin / acos of sines and cosines itself."""
    out = {}
    for f, src in sources:
        for q, calls in _scan(src)[0].items():
            if calls & INVERSE and 'sin' in calls and 'cos' in calls:
                out[(f, q)] = sorted(calls & INVERSE)
    return out


def formula_sites(sources):
    """{(file, function, callee or ref:callee): uses} of every call of / reference to a formula-returning function: the
    FORMULA_DEFS of kind 'formula', the FORMULA_NAMES_EXTRA, and - transitively - each function a listed site marks
    as returning the formula (FORMULA_SITES[...][1] True). Names match by name alone, whatever the module (conservative)."""
    scans = [(f, _scan(s)[1]) for f, s in sources]
    names = {k[1].split('.')[-1] for k, v in FORMULA_DEFS.items() if v[0] == 'formula'} | set(FORMULA_NAMES_EXTRA)
    while True:
        out = {}
        for f, uses in scans:
            for q, n, how in uses:
                if n in names:
                    k = (f, q, n if how == 'call' else 'ref:' + n)
                    out[k] = out.get(k, 0) + 1
        more = {k[1].split('.')[-1] for k in out if FORMULA_SITES.get(k, (0, False))[1]} - names
        if not more:
            return out, names
        names |= more


def latitude_literals():
    """{file: count} of the 37.2... literals in number and string tokens of exopipe/ (comments not counted)."""
    out = {}
    for f, src in _sources():
        n = sum(len(LAT.findall(t.string)) for t in tokenize.generate_tokens(io.StringIO(src).readline)
                if t.type in (tokenize.NUMBER, tokenize.STRING))
        if n:
            out[f] = n
    return out


def test_t4_lint():
    srcs = list(_sources())
    found = inline_formulas(srcs)
    extra = sorted(k for k in found if k not in FORMULA_DEFS)
    gone = sorted(k for k in FORMULA_DEFS if k not in found)
    check('T4 every function computing asin / acos of sines and cosines is classified (formula / inline / other, a reason '
          'each; a ratchet)', not extra and not gone, dict(unlisted=extra, listed_not_found=gone))
    sites, names = formula_sites(srcs)
    extra = {k: v for k, v in sites.items() if FORMULA_SITES.get(k, (None,))[0] != v}
    gone = {k: v[0] for k, v in FORMULA_SITES.items() if sites.get(k) != v[0]}
    check('T4 a formula elevation (and every function that can return one, transitively) is called only at the listed '
          'sites, as often as listed', not extra and not gone, dict(new_or_changed=extra, listed_not_found=gone))
    blank = [k for k, v in list(FORMULA_SITES.items()) + list(FORMULA_DEFS.items()) + list(FORMULA_NAMES_EXTRA.items())
             if not (v if isinstance(v, str) else v[-1]).strip() or '\n' in (v if isinstance(v, str) else v[-1])
             or not isinstance(v, str) and len(v) == 2 and v[0] not in ('formula', 'inline', 'other')]
    check('T4 every listed site and definition carries a one-line reason (and a known kind)', not blank, blank)
    lat = latitude_literals()
    extra = {k: v for k, v in lat.items() if LATITUDE_LITERALS.get(k) != v}
    gone = {k: v for k, v in LATITUDE_LITERALS.items() if lat.get(k) != v}
    check('T4 the latitude literals are the listed ones (a ratchet: a new one fails; one removed updates the list)',
          not extra and not gone, dict(new_or_changed=extra, listed_not_found=gone))
    floors = {'exopipe/phase3/lib/catalog/conform_check.py', 'exopipe/phase3/lib/catalog/tier_sublst.py',
              'exopipe/phase3/lib/serve/snapshot_view.py', 'exopipe/phase3/lib/catalog/rejudge.py',
              'exopipe/phase3/lib/catalog/deep_omission.py', 'exopipe/phase3/lib/frames/deep_engine.py'}
    prim = {k[1].split('.')[-1] for k, v in FORMULA_DEFS.items() if v[0] == 'formula'} | set(FORMULA_NAMES_EXTRA)
    direct = sorted(k for k in sites if k[0] in floors and k[2].replace('ref:', '') in prim)
    check('T4 no floor module calls a formula function itself (conform_check, tier_sublst, the snapshot view, rejudge, '
          'deep_omission, the deep engine): only removal_rules\' functions under the configured one', not direct, direct)


def main():
    for t in (test_t1_function, test_t2_times, test_t3_split, test_t4_lint):
        try:
            t()
        except Exception as e:                   # a test that raised is a failure, named
            import traceback
            traceback.print_exc()
            check(f'{t.__name__} raised {e!r}', False)
    print(f'{N[0] - len(FAILS)} of {N[0]} checks passed')
    return 1 if FAILS else 0


if __name__ == '__main__':
    sys.exit(main())
