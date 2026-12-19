#!/usr/bin/env python3
"""Tests of the exact elevation (R-GREGG-20261219-ELEVATION-EXACT-ON-SERVED-AND-DOC-UPDATE-APPROVED; the design
/fast/gh/claude_tmp/elev_fix_20261219/DESIGN.md sections 2 and 8): data-free, plain checks, runnable with python in a few
seconds (the clv15 parity check runs where /lustre/gh/main/clv15 is readable, else it is skipped and says so).

    NUMPY_MADVISE_HUGEPAGE=0 /opt/devel/pipeline/envs/py38_orca_nkosogor/bin/python3 tests/test_elevation_exact.py

T1 the function (core/astrometry.elevation_exact_deg): a fixed table to 1e-6 deg (astropy AltAz at
   common/pipeline_config.OVRO_LOC, pressure 0, the bundled IERS-B table); one frame per distinct instant equals an
   array obstime; NaN for a non-finite position or time; the IERS table set for the call only (the process-wide
   auto_download untouched, a later apparent sidereal time of a current date still works); parity with clv15
   phase3_snapshot_astro.elevation_exact_deg (the snapshot tier's) on 1e4 rows under the same table.
T2 the times: a deep frame at its (DATE-OBS + DATE-END) / 2 (frame_mid_utc; refuses a missing or reversed pair); a
   snapshot 10-s row at its record's instant_mid_unix, never the file-name ts (a row 900 s from it); a 1-min row at its
   block ts + 30 s, never its first member's instant (31 s before ts); the deep floor at the frame mid-time, never the
   mid-hour LST.
T3 the split: the deep floor on the exact elevation (catalog_conform.DEEP_ELEV_FUNCTION 'exact-altaz'), the table band key
   on the formula at the same time (removal_rules.deep_band_elevation): a position the formula puts below 25 deg and the
   exact elevation above passes the floor; one either side of 35 deg keeps its formula band.
T4 the lint: the formula functions are called only at the listed sites (a recorded input: the band key, the harvest cut;
   the legacy 'formula' function of an older overlay; display and vendored code); the latitude literals are the listed
   ones, a ratchet - a new one fails, one removed updates the list.
T5 (the served-removals gate's reason check) is tests/test_served_removals.py test_reason_checked.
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

warnings.simplefilter('ignore')                                  # astropy's IERS-range notes (UT1-UTC taken as 0 past the table)
from exopipe.phase3.core import astrometry as A                  # noqa: E402

FAILS, N = [], [0]
CLV15 = '/lustre/gh/main/clv15/phase3_snapshot_astro.py'


def check(what, ok, detail=''):
    N[0] += 1
    print(('PASS ' if ok else 'FAIL ') + what + ('' if ok else f'  {str(detail)[:800]}'))
    if not ok:
        FAILS.append(what)


# (RA deg, Dec deg, UTC) -> the exact elevation (deg), computed 2026-12-19 with astropy 5.2.2 (py38) at OVRO_LOC, pressure 0,
# IERS-B; astropy 4.1 gives the same values to 1e-7 deg
TABLE = [(10.0, 20.0, '2025-01-03T05:00:00', 43.9563353), (200.0, 50.0, '2024-12-20T12:34:56', 58.7023444),
         (83.63, 22.01, '2025-05-01T03:10:00', 32.9878028), (299.87, 40.73, '2025-08-09T07:00:00', 84.9280487),
         (350.85, 58.81, '2025-10-14T02:00:00', 48.1387441), (187.7, 12.39, '2026-01-12T05:30:00', -9.4488169)]


def test_t1_function():
    from astropy.time import Time
    from astropy.coordinates import SkyCoord, AltAz
    from astropy.utils import iers
    import astropy.units as u
    from exopipe.common.pipeline_config import OVRO_LOC
    t = Time([x[2] for x in TABLE], scale='utc')
    el = A.elevation_exact_deg([x[0] for x in TABLE], [x[1] for x in TABLE], t)
    want = np.array([x[3] for x in TABLE])
    check('T1 the fixed table to 1e-6 deg (a pressure above 0 moves 25 deg by 0.035 deg; the latitude 37.2398 by up to '
          '2.3e-5 deg)', np.allclose(el, want, rtol=0, atol=1e-6), np.abs(el - want).max())
    check('T1 unix seconds and an astropy Time give the same values',
          np.array_equal(el, A.elevation_exact_deg([x[0] for x in TABLE], [x[1] for x in TABLE], t.unix)))
    rng = np.random.default_rng(7)
    ra, dec = rng.uniform(0, 360, 300), rng.uniform(-30, 90, 300)
    tu = 1735700000.0 + 600.0 * rng.integers(0, 12, 300)
    got = A.elevation_exact_deg(ra, dec, tu)
    with iers.earth_orientation_table.set(iers.IERS_B.open()):
        ref = SkyCoord(ra=ra * u.deg, dec=dec * u.deg, frame='icrs').transform_to(
            AltAz(obstime=Time(tu, format='unix', scale='utc'), location=OVRO_LOC, pressure=0 * u.hPa)).alt.deg
    check('T1 one frame per distinct instant equals an array obstime (300 rows, 12 instants) to 1e-9 deg',
          np.allclose(got, ref, rtol=0, atol=1e-9), np.abs(got - ref).max())
    bad = A.elevation_exact_deg([10.0, np.nan, 10.0, 10.0], [20.0, 20.0, np.inf, 20.0],
                                [1735700000.0, 1735700000.0, 1735700000.0, np.nan])
    check('T1 NaN where a position or the time is not finite, the finite row computed',
          np.isfinite(bad[0]) and np.isnan(bad[1:]).all(), bad)
    check('T1 a single position and time: an array of one', A.elevation_exact_deg(10.0, 20.0, 1735700000.0).shape == (1,))
    auto = iers.conf.auto_download
    A.elevation_exact_deg(10.0, 20.0, 1735700000.0)
    try:
        st = Time('2026-06-01T00:00:00', scale='utc').sidereal_time('apparent', longitude=-118.28 * u.deg).deg
        ok_st = bool(np.isfinite(st))
    except Exception as e:      # IERSRangeError: the process-wide table moved to IERS-B
        ok_st = repr(e)
    check('T1 the IERS-B table is set for the call only: iers.conf.auto_download untouched and a later apparent sidereal '
          'time of a current date computes (removal_rules.frame_mid_lst_deg)', iers.conf.auto_download == auto
          and ok_st is True, (iers.conf.auto_download, auto, ok_st))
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
    with iers.earth_orientation_table.set(iers.IERS_B.open()):
        theirs = m.elevation_exact_deg(ra, dec, tu)
    ours = A.elevation_exact_deg(ra, dec, tu)
    check('T1 parity with clv15 phase3_snapshot_astro.elevation_exact_deg (the snapshot tier\'s) on 1e4 rows, 100 instants, '
          'under one IERS table: equal to 1e-6 deg', np.allclose(ours, theirs, rtol=0, atol=1e-6),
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
    # it (engine_elev_function: absent = 'formula', an older step's engine; an unknown value refuses); the engine judges both
    # Stokes' floors with it and keys both table bands on the formula (deep_search.run_deep_cell)
    from exopipe.phase3.lib.search import deep_step as DST
    from exopipe.phase3.core import legacy
    interp = legacy.interpreter
    legacy.interpreter = lambda name: f'/x/python_{name}'      # the site file's interpreters (none in CI)
    try:
        env = DST.engine_env('/x/coadd', '/x/att', '/x/flow', 'TEST', '/x/arch', '/x/tmp')
    finally:
        legacy.interpreter = interp
    old = os.environ.pop(RR.ELEV_FUNCTION_ENV, None)
    try:
        got = [RR.engine_elev_function()]
        os.environ[RR.ELEV_FUNCTION_ENV] = 'exact-altaz'
        got.append(RR.engine_elev_function())
        os.environ[RR.ELEV_FUNCTION_ENV] = 'refracted'
        try:
            got.append(RR.engine_elev_function())
        except RuntimeError as e:
            got.append('refused' if 'REFUSING' in str(e) else repr(e))
    finally:
        os.environ.pop(RR.ELEV_FUNCTION_ENV, None)
        if old is not None:
            os.environ[RR.ELEV_FUNCTION_ENV] = old
    check('T3 the step hands the engine the floor\'s function (engine_env); the engine reads it, absent = the formula, an '
          'unknown value refuses', env.get(RR.ELEV_FUNCTION_ENV) == cc.DEEP_ELEV_FUNCTION == 'exact-altaz'
          and got == ['formula', 'exact-altaz', 'refused'], (env.get(RR.ELEV_FUNCTION_ENV), got))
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


# T4: the sites allowed to call a formula elevation: (file, enclosing function, callee) -> calls. Each is a recorded input
# or legacy convention, display code, or vendored production code (the exact-elevation design 2026-12-19, section 1).
FORMULA_CALLEES = {'elevation_formula_deg', '_mid_hour_elev', 'mid_hour_elevation', 'mid_hour_elevations',
                   'frame_mid_lst_deg', '_elevation'}
FORMULA_SITES = {
    # the astrometry systematic bins (the error model's elevation; a follow-up moves them to the frame mid-time)
    ('exopipe/phase3/core/fitting.py', 'detection_position', 'elevation_formula_deg'): 1,
    ('exopipe/phase3/core/fitting.py', 'radio_position', 'elevation_formula_deg'): 1,
    # display and probe code of the cutouts (not a floor)
    ('exopipe/phase3/lib/photometry/cutouts_probe.py', 'inview_mode', '_elevation'): 1,
    ('exopipe/phase3/lib/photometry/tests_fluxscale.py', 'expected_targets', '_elevation'): 2,
    ('exopipe/phase3/lib/snapshot_engine/phase3_snapshot_cutouts.py', 'write_cutouts', '_elevation'): 2,
    # the table band key (the deep tables were derived at the mid-hour formula; production's decisions re-tested)
    ('exopipe/phase3/lib/search/adopt.py', 'table_verdict_misses', 'mid_hour_elevations'): 2,
    ('exopipe/phase3/lib/search/deep_search.py', 'run_deep_cell', '_mid_hour_elev'): 2,
    ('exopipe/phase3/lib/search/removal_rules.py', 'table_cuts', 'mid_hour_elevations'): 1,
    # removal_rules' conventions: the 'formula' function (an overlay prefiltered before 2026-12-19; the band key at the
    # floor's time) and the 'mid-hour' epoch (production's)
    ('exopipe/phase3/lib/search/removal_rules.py', 'deep_elevation', '_elevation'): 1,
    ('exopipe/phase3/lib/search/removal_rules.py', 'deep_elevation', 'frame_mid_lst_deg'): 1,
    ('exopipe/phase3/lib/search/removal_rules.py', 'deep_elevation', 'mid_hour_elevation'): 1,
    ('exopipe/phase3/lib/search/removal_rules.py', 'deep_elevations', '_elevation'): 2,
    ('exopipe/phase3/lib/search/removal_rules.py', 'deep_elevations', 'frame_mid_lst_deg'): 1,
    ('exopipe/phase3/lib/search/removal_rules.py', 'mid_hour_elevation', '_elevation'): 1,
    ('exopipe/phase3/lib/search/removal_rules.py', 'mid_hour_elevations', '_elevation'): 1}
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


def formula_sites():
    """{(file, enclosing function, callee): calls} of every call of a FORMULA_CALLEES name in exopipe/."""
    out = {}
    for f, src in _sources():
        def visit(node, scope):
            for ch in ast.iter_child_nodes(node):
                sc = scope + [ch.name] if isinstance(ch, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) else scope
                if isinstance(ch, ast.Call):
                    fn = ch.func
                    name = fn.id if isinstance(fn, ast.Name) else fn.attr if isinstance(fn, ast.Attribute) else None
                    if name in FORMULA_CALLEES:
                        k = (f, '.'.join(sc) or '<module>', name)
                        out[k] = out.get(k, 0) + 1
                visit(ch, sc)
        visit(ast.parse(src), [])
    return out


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
    got = formula_sites()
    extra = {k: v for k, v in got.items() if FORMULA_SITES.get(k) != v}
    gone = {k: v for k, v in FORMULA_SITES.items() if got.get(k) != v}
    check('T4 a formula elevation is called only at the listed sites (no floor calls one)', not extra and not gone,
          dict(new_or_changed=extra, listed_not_found=gone))
    lat = latitude_literals()
    extra = {k: v for k, v in lat.items() if LATITUDE_LITERALS.get(k) != v}
    gone = {k: v for k, v in LATITUDE_LITERALS.items() if lat.get(k) != v}
    check('T4 the latitude literals are the listed ones (a ratchet: a new one fails; one removed updates the list)',
          not extra and not gone, dict(new_or_changed=extra, listed_not_found=gone))
    floors = {'exopipe/phase3/lib/catalog/conform_check.py', 'exopipe/phase3/lib/catalog/tier_sublst.py',
              'exopipe/phase3/lib/serve/snapshot_view.py', 'exopipe/phase3/lib/catalog/rejudge.py',
              'exopipe/phase3/lib/catalog/deep_omission.py', 'exopipe/phase3/lib/frames/deep_engine.py'}
    check('T4 no floor module calls a formula elevation directly (conform_check, tier_sublst, the snapshot view, rejudge, '
          'deep_omission, the deep engine)', not [k for k in got if k[0] in floors], [k for k in got if k[0] in floors])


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
