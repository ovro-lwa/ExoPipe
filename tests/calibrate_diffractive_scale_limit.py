"""Test of the lower limit on the diffractive scale (exopipe/phase1/diffractive_scale.py, _lower_limit; Gregg 2026-12-25: "nights
that were judged impossible to measure were in fact lower limits").

WHAT IS TESTED.  The limit says: with a confidence of LIMIT_CONFIDENCE the ionosphere's D(1 km) is at most the bound, and the
diffractive scale at least the limit.  Screens of known scale are put through _lower_limit with two kinds of noise:
(1) synthetic: von Karman screens and noise of the censored calibration (its synthetic_subbands: noise that differs by
subband, antenna and distance from the core and is partly correlated in time), with all antennas in use and with the inner ones
alone (within INNER_RADIUS_M, as in the hours whose outer antennas were off the air, where 1 km is not measured);
(2) of real hours (--reduced, folders of reduced products): the hour's own phases minus the TEC its joint fit gives, for the source
the step would take its limit from, with that hour's antennas, snapshots, gaps and faulty subbands, and a screen added.
The fit takes the dispersive part of the noise (about a tenth of its variance) out of those residuals, so they are a little too
quiet, which makes the bound tighter and the test harder.

TWO TRUE VALUES.  (a) THE HOUR'S OWN: D(1 km) of the noise-free phases of that hour, and the r_diff of the step's power-law fit to
their curve.  This is what a perfect measurement of the hour would have given.  (b) THE SCREEN'S EXPECTED D(1 km), which one
hour samples with its six 10-minute blocks: the jackknife in the limit is for this one.

Run (about 40 core-minutes for the synthetic part, 60 for 125 real hours):
    python tests/calibrate_diffractive_scale_limit.py --realizations 30 --workers 14 --raw /fast/.../every_hour.jsonl \\
        --reduced /fast/.../reduced/* --out tests/fixtures/diffractive_scale_limit_calibration.json
diffractive_scale.LIMIT_CALIBRATION names the result file with its sha256; tests/test_diffractive_scale.py checks both."""
import argparse
import glob
import hashlib
import json
import math
import os
import shutil
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'tests'))

import calibrate_diffractive_scale_censored as C             # noqa: E402  (the synthetic hour)
import calibrate_diffractive_scale_jackknife as J            # noqa: E402  (its layout)
import test_diffractive_scale as T                           # noqa: E402  (the screen generator)
from exopipe.phase1 import diffractive_scale as ds           # noqa: E402

INNER_RADIUS_M = 350.0                                       # the inner antennas: longest usable bin about 0.6 km
D1KM_RAD2 = (0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 2.0)   # of the screen, at 60 MHz: 32 km to 0.7 km at slope 2
CONDITIONS = [dict(noise=k, top_floor_rad2=f, antennas=a, D1km_rad2=d) for k in C.OUTER_VARIANCE for f in C.TOP_FLOORS_RAD2
              for a in ('all', 'inner') for d in D1KM_RAD2]
REAL_D1KM_RAD2 = D1KM_RAD2[:6]


def _limit(phases, sub, per, r, block, m2, el, used):
    """_lower_limit for phases (subband, antenna, snapshot; NaN where invalid): wrapped, each antenna's hour mean taken off
    as analyze_source does."""
    z = np.where(np.isfinite(phases), np.exp(1j * np.nan_to_num(phases)), 0)
    mean = z.sum(axis=2, keepdims=True)
    dphi = np.where(np.isfinite(phases) & (abs(mean) > 0), np.angle(z * np.conj(mean)), np.nan)
    return ds._lower_limit(sub, per, dphi, r, block, m2, el, used)


def _own(tec_mtecu, use, r):
    """The hour's own noise-free values: D(1 km) (rad^2 at 60 MHz) and the r_diff (m) of the step's fit to the curve."""
    bins = ds._source_curve_D60(tec_mtecu, np.ones(tec_mtecu.shape, bool), use, r)
    fit = ds.fit_power_law([b['r_med'] for b in bins], [b['D'] for b in bins])
    return ds.interp_at(bins)[0], fit.get('r_diff_m', float('nan'))


def _row(x, own, expected, r_own, **what):
    return dict(what, limit_m=x.get('r_diff_60MHz_lower_m'), bound=x.get('D1km_60MHz_vertical_upper_rad2'), subband=x['subband'],
                read_at_m=x.get('read_at_m'), subbands=len(x['subbands']), D_own=own, D_expected=expected, r_own_m=r_own)


def synthetic(job):
    ic, i = job
    c, L = CONDITIONS[ic], J.layout()
    sub, tec, _, solved = C.synthetic_subbands(c['D1km_rad2'], c['top_floor_rad2'], C.OUTER_VARIANCE[c['noise']],
                                               C.SCREENS[i % len(C.SCREENS)], np.random.default_rng([20261225, ic, i]))
    own, r_own = _own(tec[:, solved], L['use'], L['r'])
    enu = L['enu']
    ctr = np.median(enu[L['use']], axis=0)
    keep = np.hypot(*(enu - ctr)[:, :2].T) < (INNER_RADIUS_M if c['antennas'] == 'inner' else np.inf)
    ph = np.array([np.where((abs(s['Z']) > 0) & keep[:, None], np.angle(s['Z']), np.nan) for s in sub])
    x = _limit(ph, sub, [{}] * len(sub), L['r'], L['block'], 1.0, np.full(len(solved), 90.0), solved)
    return [_row(x, own, c['D1km_rad2'], r_own, kind='synthetic', ic=ic, i=i)]


class _Enough(Exception):
    pass


def _real_source(paths):
    """What analyze_source hands to _lower_limit, for the source the step takes the hour's limit from; None without one."""
    got, orig = [], (ds.analyze_source, ds._lower_limit, ds.combine_sources)

    def source(name, sub, grid, block, enu, third, *a):
        def spy(*args):
            got.append(dict(source=name, args=args, enu=enu, grid=grid, limit_above_40MHz=orig[1](*args)))
            raise _Enough
        ds._lower_limit = spy
        try:
            return orig[0](name, sub, grid, block, enu, third)
        except _Enough:
            return {'source': name, 'reasons': []}

    def stop(*a, **k):
        raise _Enough
    ds.analyze_source, ds.combine_sources = source, stop
    try:
        red = [ds.read_reduced(p) for p in paths]
        ds.analyze_hour(red, excl=ds.exclusion_status(red[0]['lst'], red[0]['date'], [x['band'] for x in red]))
    except (_Enough, ds.DiffScaleRefusal):
        pass
    finally:
        ds.analyze_source, ds._lower_limit, ds.combine_sources = orig
    best = ds._hour_limit(got)
    return next(g for g in got if g['source'] == best['source']) if best else None


def real(job):
    paths, n = job
    ds.no_hugepage_madvise()
    g = _real_source(paths)
    if g is None:
        return []
    sub, per, dphi, r, block, m2, el, used = g['args']
    idx = [i for i, s in enumerate(sub) if s['present'] and s['freq_min_hz'] >= ds.SECOND_FIT_ABOVE_HZ
           and s['solved_fraction'] >= ds.MIN_SOLVED_FRACTION]
    if len(idx) < 3:
        return []
    tf = ds.tec_fit(dphi[idx], np.isfinite(dphi[idx]).astype(float), *([sub[i][k] for i in idx] for k in ('x1', 'xn', 'x3')),
                    np.zeros_like(block), False)
    noise = tf['residual']
    sub, per = [sub[i] for i in idx], [per[i] for i in idx]
    use, t, enu = ds._antennas_in_use(np.isfinite(tf['dT'])), g['grid'], g['enu']
    everywhere = np.isfinite(enu).all(axis=1)
    name = os.path.basename(paths[0])
    rows = []
    for ic, d in enumerate(REAL_D1KM_RAD2):
        for i in range(n):
            rng = np.random.default_rng([20261225, int(hashlib.sha256(name.encode()).hexdigest()[:8], 16), ic, i])
            modes = T.screen_modes(r_diff60_m=J.R_DIFF60_M, dir_deg=float(rng.uniform(0, 360)), seed=int(rng.integers(1 << 30)),
                                   **C.SCREENS[int(rng.integers(len(C.SCREENS)))])
            E = T.expected_D(enu, t[used], modes)
            scale = d * m2 / ds.interp_at(ds.binned(E, np.full(E.shape, 1000.0), r, everywhere))[0]     # d is of the vertical
            tec = T.screen_tec(enu, t, modes) * math.sqrt(scale)
            tec -= tec[use].mean(axis=0)
            own, r_own = _own(tec[:, used] / ds.TEC_SCALE / math.sqrt(m2), everywhere, r)
            ph = np.array([noise[k] - ds.K_RAD_HZ_PER_TECU * tec * s['x1'] for k, s in enumerate(sub)])
            rows.append(_row(_limit(ph, sub, per, r, block, m2, el, used), own, d, r_own, kind='real', ic=ic, i=i, hour=name,
                             source=g['source'], real_bound=g['limit_above_40MHz']['D1km_60MHz_vertical_upper_rad2']))
    return rows


def _holds(rows):
    """Of a set of hours: the share with a limit, how often it holds against each true value, and how tight it is."""
    x = [r for r in rows if r['limit_m']]
    out = {'hours': len(rows), 'with_a_limit': len(x)}
    if x:
        a = {k: np.array([r[k] for r in x], float) for k in ('limit_m', 'bound', 'D_own', 'D_expected', 'r_own_m')}
        fit = np.isfinite(a['r_own_m'])
        out.update(holds_D1km_of_the_hour=float(np.mean(a['D_own'] <= a['bound'])),
                   holds_D1km_of_the_screen=float(np.mean(a['D_expected'] <= a['bound'])),
                   holds_r_diff_of_the_hour=float(np.mean(a['r_own_m'][fit] >= a['limit_m'][fit])),
                   r_diff_over_limit_percentiles_5_50_95=[float(v) for v in np.percentile((a['r_own_m'] / a['limit_m'])[fit], (5, 50, 95))])
    return out


def summarize(rows):
    syn, real_ = [r for r in rows if r['kind'] == 'synthetic'], [r for r in rows if r['kind'] == 'real']

    def by(rs, key):
        return {str(k): _holds([r for r in rs if key(r) == k]) for k in sorted({key(r) for r in rs}, key=str)}
    out = {'synthetic_noise': _holds(syn), 'synthetic_noise_by_D1km': by(syn, lambda r: CONDITIONS[r['ic']]['D1km_rad2']),
           'synthetic_noise_by_antennas': by(syn, lambda r: CONDITIONS[r['ic']]['antennas']),
           'synthetic_noise_by_top_floor': by(syn, lambda r: CONDITIONS[r['ic']]['top_floor_rad2'])}
    if real_:
        out.update(noise_of_real_hours=_holds(real_), noise_of_real_hours_by_D1km=by(real_, lambda r: r['D_expected']),
                   noise_of_real_hours_read_at_1km=by(real_, lambda r: r['read_at_m'] == ds.D_AT_M),
                   real_hours=len({r['hour'] for r in real_}))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--realizations', type=int, default=30, help='synthetic hours per condition')
    ap.add_argument('--real-realizations', type=int, default=3, help='screens per real hour and D(1 km)')
    ap.add_argument('--reduced', nargs='*', default=(), help='folders of reduced products of real hours')
    ap.add_argument('--workers', type=int, default=1)
    ap.add_argument('--out', required=True)
    ap.add_argument('--raw', help="every hour's values, one JSON line each (scratch)")
    ap.add_argument('--from-raw', help='summarize the lines of an earlier --raw file instead of computing hours')
    ap.add_argument('--raw-commit', help='the commit whose code computed those lines (recorded in the result)')
    a = ap.parse_args()
    from concurrent.futures import ProcessPoolExecutor
    ds.no_hugepage_madvise()
    J.layout()
    t0, rows, hours = time.time(), [], {}
    for p in (p for d in a.reduced for p in sorted(glob.glob(os.path.join(d, 'diffscaleReduced_*.npz')))):
        hours.setdefault((os.path.dirname(p), os.path.basename(p).split('LST')[1][:3]), []).append(p)
    if a.from_raw:
        with open(a.from_raw) as f:
            rows = [json.loads(x) for x in f]
    try:
        with ProcessPoolExecutor(max_workers=1 if a.from_raw else a.workers) as ex:
            jobs = [ex.map(real, [(p, a.real_realizations) for p in hours.values()], chunksize=1),
                    ex.map(synthetic, [(ic, i) for i in range(a.realizations) for ic in range(len(CONDITIONS))], chunksize=8)
                    ] if not a.from_raw else []
            for part in jobs:
                for m, new in enumerate(part):
                    rows += json.loads(json.dumps(new, default=float))
                    if m % 100 == 99:
                        print(f'{m + 1} jobs, {len(rows)} hours, {time.time() - t0:.0f} s', flush=True)
    finally:
        shutil.rmtree(T._SCRATCH, ignore_errors=True)
    if a.raw:
        with open(a.raw, 'w') as f:
            f.writelines(json.dumps(r) + '\n' for r in rows)
    result = {'calibration': f'diffractive-scale lower limit, synthetic von Karman screens, {time.strftime("%Y-%m-%d", time.gmtime())}',
              'created_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), 'script': 'tests/' + os.path.basename(__file__),
              'code_commit': J._git_head(), 'hours_computed_by_commit': a.raw_commit if a.from_raw else J._git_head(), 'step_version': ds.STEP_VERSION, 'confidence': ds.LIMIT_CONFIDENCE,
              'grid': {'D1km_60MHz_rad2': D1KM_RAD2, 'top_floor_60MHz_rad2': C.TOP_FLOORS_RAD2, 'noise': C.OUTER_VARIANCE,
                       'inner_radius_m': INNER_RADIUS_M, 'screens': C.SCREENS, 'realizations': a.realizations,
                       'real_realizations': a.real_realizations}, 'results': summarize(rows)}
    text = json.dumps(result, indent=1, default=float) + '\n'
    with open(a.out, 'w') as f:
        f.write(text)
    print(json.dumps(result['results'], indent=1))
    print(f'result {a.out} sha256 {hashlib.sha256(text.encode()).hexdigest()}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
