"""Calibration of the widening factor of the hourly D(1 km) jackknife error (exopipe/phase1/diffractive_scale.py,
JACKKNIFE_WIDENING_D1KM; Gregg 2026-12-08, ledger R-GREGG-20261208-DIFFRACTIVE-DEFAULTS-NU3-OFF-HOURLY-TERMS-WIDENED-JK-6H:
"Widened jackknife" - the hourly D(1 km) carries the 10-minute-block jackknife times a FIXED factor calibrated on synthetic
screens, with the calibration shown and the formal error beside it).

WHY A FACTOR.  The delete-one jackknife over an hour's six 10-minute blocks assumes the blocks are independent.  They are
not: the slow part of a screen (scales larger than the distance it drifts in 10 minutes, 60-120 km) is common to
neighboring blocks, and six blocks give the error estimate itself only five degrees of freedom.  The raw jackknife
therefore covers the true value less often than 68% (0.50-0.67 in the review ensemble of 2026-12-08).

WHAT IS CALIBRATED.  For each synthetic hour, z = ln(D_hat / D_true) / (sigma_jackknife / D_hat), with
  D_hat             the step's D(1 km, 60 MHz) of the hour: ds._joint_values on the TEC series, exactly the step's binning,
                    interpolation and 10-minute-block jackknife (the jackknife is taken in ln D);
  sigma_jackknife   its raw jackknife error;
  D_true            the expectation of D_hat's per-pair values for this screen (tests/test_diffractive_scale.py expected_D:
                    the ensemble over the random phases of the screen's modes, after each antenna's hour mean is
                    subtracted) plus the noise floor, binned and interpolated the same way.
The widening factor of a set of hours is the 68.27th percentile of |z|: the number the raw jackknife must be multiplied
by for D_hat +/- factor x sigma_jackknife to cover D_true in 68.27% of them.  The constant is that percentile over all
conditions pooled (each condition has the same number of hours), rounded to two decimals.

THE ENSEMBLE (the conditions asked for: outer scales 100-10,000 km, 100-200 m/s, noise floors like the real hours).
von Karman screens (tests/test_diffractive_scale.py screen_modes: random Fourier modes, frozen flow) at the 352 real
antenna positions with a real hour's 45 flagged antennas, 358 snapshots 10.031 s apart in six 10-minute blocks, 3% of the
snapshots unsolved; every combination of
  slope beta          BETAS            1.67 (Kolmogorov) and 1.89 (the mean of Mevius et al. 2016);
  outer scale         OUTER_SCALES_M   100, 300, 1,000, 3,000 and 10,000 km;
  drift speed         SPEEDS_MPS       100, 150 and 200 m/s, toward a random direction;
  noise floor         FLOOR_FRACTIONS  0.05%, 0.7% and 9% of D(1 km): white noise per antenna and snapshot.  The two real
                                       hours of 2024-12-22 have fitted floors of 0.04% and 0.7% (terms held once per hour)
                                       and 0.7% and 9.3% (terms per 10-minute block).
The amplitude of the screen does not enter: z is a ratio.  Hours the measurement gate refuses are counted and left out
(they carry no error).

HOW MUCH THE FACTOR NEEDED CHANGES WITH THE CONDITIONS is part of the result (a change of more than about +/-0.1 is to be
reported, not hidden): the same percentile for one value of a condition at a time (factor_by), for each slope with each
outer scale (factor_by_beta_and_outer_scale), and for every single condition (conditions), whose scatter is compared with
the scatter that hours drawn from the pooled distribution would give (factor_by_condition_scatter: with 160 hours a single
condition's factor is uncertain by about 0.1 from sampling alone).

THE SHORTCUT AND ITS CHECK.  The hours are made at the level of the TEC series (the screen's TEC at the antennas plus white
noise), not as peel-solution Jones matrices: 2.5 s per hour instead of a minute, which is what lets 160 hours per condition
run.  --full-chain N makes N hours of each FULL_CHAIN_CONDITIONS entry as Jones matrices through the whole step
(reduce_gains, the joint fit across eight subbands) and compares, hour by hour, the same screen at the TEC level: D_hat and
the raw jackknife must agree for the shortcut to stand (the result file records the ratios).

Run (about 2 core-hours for 160 hours per condition; 4 minutes on 26 cores):
    python tests/calibrate_diffractive_scale_jackknife.py --realizations 160 --workers 28 --full-chain 16 \\
        --out tests/fixtures/diffractive_scale_jackknife_calibration.json [--raw /fast/.../every_hour.json]
The result file is the calibration's identity: diffractive_scale.JACKKNIFE_CALIBRATION names it with its sha256, and
tests/test_diffractive_scale.py checks that the constant, the file and the checksum agree.
"""
import argparse
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'tests'))

import test_diffractive_scale as T                           # noqa: E402  (the screen generator and the hour's layout)
from exopipe.phase1 import diffractive_scale as ds           # noqa: E402

CALIBRATION_ID = 'diffractive-scale D(1 km) jackknife widening, synthetic von Karman screens, 2026-12-08'
BETAS = (1.67, 1.89)
OUTER_SCALES_M = (100.0e3, 300.0e3, 1000.0e3, 3000.0e3, 10000.0e3)
SPEEDS_MPS = (100.0, 150.0, 200.0)
FLOOR_FRACTIONS = (0.0005, 0.007, 0.09)
R_DIFF60_M = 20.0e3              # the screens' r_diff at 60 MHz; z does not depend on it
UNSOLVED_FRACTION = 0.03
COVERAGE = 0.6827                # the 1-sigma coverage the factor is set for
CONDITIONS = [dict(beta=b, L0_m=L, speed_mps=v, floor_fraction=f)
              for b in BETAS for L in OUTER_SCALES_M for v in SPEEDS_MPS for f in FLOOR_FRACTIONS]
# The full-chain check (Jones matrices through reduce_gains and the joint fit): a middle and an extreme condition.  The gain
# noise 0.02 per Jones element and channel is the tests' realistic level (a floor of a few percent of D(1 km)).
FULL_CHAIN_CONDITIONS = [dict(beta=1.89, L0_m=1000.0e3, speed_mps=150.0, noise=0.02),
                         dict(beta=1.67, L0_m=10000.0e3, speed_mps=100.0, noise=0.02)]
CONV = (ds.K_RAD_HZ_PER_TECU * ds.TEC_SCALE / ds.REFERENCE_FREQ_HZ) ** 2          # milli-TECU^2 -> rad^2 at 60 MHz

_LAYOUT = {}


def layout():
    """The synthetic hour's fixed part: positions, antennas in use, snapshot times and their 10-minute blocks."""
    if not _LAYOUT:
        _, enu = T.positions()
        use = np.ones(enu.shape[0], bool)
        use[T.FLAGGED_REAL] = False
        t = T.times_mjd_s()
        block, _, _ = ds.block_index(t, T.LST, T.DATE)
        r, _ = ds.pair_geometry(enu)
        _LAYOUT.update(enu=enu, use=use, t=t, block=block, r=r)
    return _LAYOUT


def tec_level(modes, solved, floor_fraction, rng):
    """One hour at the level of the TEC series.  modes: the screen (T.screen_modes); solved (T,) bool; floor_fraction: the
    white-noise floor N as a fraction of the expected D(1 km) (signal plus floor), or None for no noise.  Returns the
    step's values (ds._joint_values) and the expected values of the same screen."""
    L = layout()
    enu, use, t, block, r = L['enu'], L['use'], L['t'], L['block'], L['r']
    A = enu.shape[0]
    n = int(solved.sum())
    E = T.expected_D(enu, t[solved], modes)                                  # per pair, rad^2 at 60 MHz, hour mean subtracted
    big = np.full(E.shape, 1000.0)
    s1 = ds.interp_at(ds.binned(E, big, r, use))[0]
    floor = 0.0 if not floor_fraction else floor_fraction / (1.0 - floor_fraction) * s1
    sigma = math.sqrt(floor / 2.0 / CONV)                                    # milli-TECU per antenna and snapshot
    off = ~np.eye(A, dtype=bool)
    bins_true = ds.binned(E + floor * (1.0 - 1.0 / n) * off, big, r, use)
    fit_true = ds.fit_power_law([b['r_med'] for b in bins_true], [b['D'] for b in bins_true])
    x = T.screen_tec(enu, t, modes) / ds.TEC_SCALE
    if sigma > 0:
        x = x + sigma * rng.standard_normal(x.shape)
    vT = np.broadcast_to(solved[None, :], x.shape) & use[:, None]
    jv = ds._joint_values(np.where(vT, x, np.nan), vT, use, r, block, 1.0, 'calibration hour')
    out = {'D_true': ds.interp_at(bins_true)[0], 'beta_true': fit_true.get('beta'), 'r_true': fit_true.get('r_diff_m'),
           'fitted': 'fit' in jv, 'gate': list(jv.get('reasons', []))}
    if 'fit' in jv:
        out.update(D=jv['D1km_60MHz_slant_rad2'], D_jk=jv['D1km_60MHz_slant_err_jackknife_rad2'],
                   D_formal=jv['D1km_60MHz_slant_err_formal_rad2'], beta=jv['beta'], beta_jk=jv['beta_err_jackknife'],
                   beta_formal=jv['beta_err_formal'], r=jv['r_diff_60MHz_slant_m'],
                   r_jk=jv['r_diff_60MHz_vertical_err_jackknife_m'], floor_fraction=jv['noise_floor_fraction_of_D1km'])
    return out


def _z(o):
    """The normalized errors of one hour (None when the hour has no measurement)."""
    if not o.get('fitted') or o['gate']:
        return None
    return {'zD': math.log(o['D'] / o['D_true']) / (o['D_jk'] / o['D']),
            'zD_formal': math.log(o['D'] / o['D_true']) / (o['D_formal'] / o['D']),
            'z_beta': (o['beta'] - o['beta_true']) / o['beta_jk'],
            'z_r': math.log(o['r'] / o['r_true']) / (o['r_jk'] / o['r']),
            'lnD': math.log(o['D'] / o['D_true']), 'rel_jk': o['D_jk'] / o['D'], 'floor_fraction': o['floor_fraction']}


def _one(args):
    ic, i = args
    c = CONDITIONS[ic]
    rng = np.random.default_rng([20261208, ic, i])
    modes = T.screen_modes(beta=c['beta'], r_diff60_m=R_DIFF60_M, speed_mps=c['speed_mps'],
                           dir_deg=float(rng.uniform(0, 360)), seed=int(rng.integers(1 << 30)), L0_m=c['L0_m'])
    solved = np.ones(T.N_SNAP, bool)
    solved[rng.choice(T.N_SNAP, int(UNSOLVED_FRACTION * T.N_SNAP), replace=False)] = False
    o = tec_level(modes, solved, c['floor_fraction'], rng)
    return dict(ic=ic, i=i, gate=o['gate'], fitted=o['fitted'], z=_z(o))


def _one_full(args):
    """One hour through the whole step (Jones matrices, reduce_gains, the joint fit) and the same screen, with the same
    unsolved snapshots and the floor the step fitted, at the TEC level."""
    k, i = args
    c = FULL_CHAIN_CONDITIONS[k]
    rng = np.random.default_rng([20261209, k, i])
    sc = dict(beta=c['beta'], r_diff60_m=R_DIFF60_M, speed_mps=c['speed_mps'], dir_deg=float(rng.uniform(0, 360)),
              seed=int(rng.integers(1 << 30)), L0_m=c['L0_m'])
    h = T.Hour(T.BANDS_LOW, [dict(name='S', screen=sc)], seed=int(rng.integers(1 << 30)), noise=c['noise'])
    s = T._src(h.record(), 'S')
    out = dict(k=k, i=i, admitted=bool(s.get('admitted')), reasons=s.get('reasons'))
    if not s.get('admitted'):
        return out
    solved = np.ones(T.N_SNAP, bool)
    solved[h.unsolved['S']] = False
    o = tec_level(h.modes['S'], solved, s['noise_floor_fraction_of_D1km'], rng)
    rel_r = s['r_diff_60MHz_vertical_err_jackknife_m'] / s['r_diff_60MHz_vertical_m']      # the same relative error, slant
    full = dict(o, D=s['D1km_60MHz_slant_rad2'], D_jk=s['D1km_60MHz_slant_err_jackknife_rad2'],
                D_formal=s['D1km_60MHz_slant_err_formal_rad2'], beta=s['beta'], beta_jk=s['beta_err_jackknife'],
                r=s['r_diff_60MHz_slant_m'], r_jk=s['r_diff_60MHz_slant_m'] * rel_r,
                floor_fraction=s['noise_floor_fraction_of_D1km'], fitted=True, gate=[])
    out.update(z_full=_z(full), z_tec=_z(o), D_ratio=full['D'] / o['D'] if o.get('fitted') else None,
               jk_ratio=(full['D_jk'] / full['D']) / (o['D_jk'] / o['D']) if o.get('fitted') else None)
    return out


def _factor(z):
    z = np.abs(np.asarray(z, float))
    return float(np.percentile(z, 100 * COVERAGE)) if len(z) else float('nan')


def _summary(rows, key='zD'):
    z = [r['z'][key] for r in rows if r['z'] is not None]
    return {'hours': len(rows), 'measured': len(z), 'factor': _factor(z),
            'coverage_raw': float(np.mean(np.abs(z) <= 1.0)) if z else float('nan')}


def _git_head():
    try:
        return subprocess.run(['git', '-C', ROOT, 'rev-parse', 'HEAD'], capture_output=True, text=True, check=True).stdout.strip()
    except Exception as e:                                   # noqa: BLE001 (outside a checkout the commit is unknown)
        return f'unknown ({e.__class__.__name__})'


def calibrate(n, workers, out_path, raw_path=None, n_full=0):
    from concurrent.futures import ProcessPoolExecutor
    layout()
    t0 = time.time()
    jobs = [(ic, i) for ic in range(len(CONDITIONS)) for i in range(n)]
    with ProcessPoolExecutor(max_workers=workers) as ex:
        rows = list(ex.map(_one, jobs, chunksize=4))
        full = list(ex.map(_one_full, [(k, i) for k in range(len(FULL_CHAIN_CONDITIONS)) for i in range(n_full)],
                           chunksize=1)) if n_full else []
    if raw_path:
        with open(raw_path, 'w') as f:
            json.dump({'hours': rows, 'full_chain': full}, f, default=float)
    by = {ic: [r for r in rows if r['ic'] == ic] for ic in range(len(CONDITIONS))}
    cond = []
    for ic, c in enumerate(CONDITIONS):
        rr = by[ic]
        zz = [r['z'] for r in rr if r['z'] is not None]
        e = dict(c, **_summary(rr))
        e.update(mean_ln_D_over_true=float(np.mean([z['lnD'] for z in zz])) if zz else float('nan'),
                 median_raw_jackknife_relative=float(np.median([z['rel_jk'] for z in zz])) if zz else float('nan'),
                 median_fitted_floor_fraction=float(np.median([z['floor_fraction'] for z in zz])) if zz else float('nan'),
                 factor_beta=_summary(rr, 'z_beta')['factor'], factor_r_diff=_summary(rr, 'z_r')['factor'],
                 factor_formal=_summary(rr, 'zD_formal')['factor'])
        cond.append(e)
    pooled = _summary(rows)
    factor = round(pooled['factor'], 2)
    zall = np.array([r['z']['zD'] for r in rows if r['z'] is not None])

    def marginal(name):
        return {repr(v): _summary([r for r in rows if CONDITIONS[r['ic']][name] == v])
                for v in sorted({c[name] for c in CONDITIONS})}

    two_way = {f'beta {b!r}, outer scale {L / 1e3:.0f} km':
               _summary([r for r in rows if CONDITIONS[r['ic']]['beta'] == b and CONDITIONS[r['ic']]['L0_m'] == L])
               for b in BETAS for L in OUTER_SCALES_M}

    for ic, e in enumerate(cond):
        z = np.array([r['z']['zD'] for r in by[ic] if r['z'] is not None])
        e['coverage_with_factor'] = float(np.mean(np.abs(z) <= factor)) if len(z) else float('nan')
    fc = []
    for k, c in enumerate(FULL_CHAIN_CONDITIONS):
        rr = [x for x in full if x['k'] == k]
        ok = [x for x in rr if x.get('z_full') and x.get('z_tec')]
        if not rr:
            continue
        fc.append(dict(c, hours=len(rr), admitted=sum(x['admitted'] for x in rr), compared=len(ok),
                       D_full_over_tec_median=float(np.median([x['D_ratio'] for x in ok])) if ok else None,
                       D_full_over_tec_range=[float(np.min([x['D_ratio'] for x in ok])), float(np.max([x['D_ratio'] for x in ok]))] if ok else None,
                       jackknife_full_over_tec_median=float(np.median([x['jk_ratio'] for x in ok])) if ok else None,
                       jackknife_full_over_tec_16_84=[float(np.percentile([x['jk_ratio'] for x in ok], 16)),
                                                      float(np.percentile([x['jk_ratio'] for x in ok], 84))] if ok else None,
                       factor_full=_factor([x['z_full']['zD'] for x in ok]), factor_tec=_factor([x['z_tec']['zD'] for x in ok]),
                       coverage_full_with_factor=float(np.mean(np.abs([x['z_full']['zD'] for x in ok]) <= factor)) if ok else None))
    result = {
        'calibration': CALIBRATION_ID, 'created_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'script': 'tests/calibrate_diffractive_scale_jackknife.py', 'code_commit': _git_head(),
        'step_version': ds.STEP_VERSION, 'quantity': 'D(1 km, 60 MHz) of one hour; raw error: delete-one jackknife over the '
        "hour's six 10-minute blocks, in ln D", 'definition': 'factor = the 68.27th percentile of |ln(D_hat / D_true)| / '
        '(sigma_jackknife / D_hat) over the synthetic hours; D_true = the expectation of the hour-mean-subtracted structure '
        'function of the screen (over the random phases of its modes) plus the noise floor, binned and interpolated as the '
        'step does',
        'coverage_target': COVERAGE, 'hours_per_condition': n, 'conditions_count': len(CONDITIONS),
        'grid': {'beta': list(BETAS), 'outer_scale_m': list(OUTER_SCALES_M), 'speed_mps': list(SPEEDS_MPS),
                 'floor_fraction_of_D1km': list(FLOOR_FRACTIONS), 'r_diff_60MHz_m': R_DIFF60_M,
                 'unsolved_fraction': UNSOLVED_FRACTION, 'antennas': int(layout()['use'].sum()), 'snapshots': T.N_SNAP,
                 'snapshot_spacing_s': T.SPACING_S, 'ten_minute_blocks': int(layout()['block'].max()) + 1},
        'factor': factor, 'factor_unrounded': pooled['factor'], 'hours': pooled['hours'], 'hours_measured': pooled['measured'],
        'coverage_raw_jackknife': pooled['coverage_raw'], 'coverage_with_factor': float(np.mean(np.abs(zall) <= factor)),
        'factor_bootstrap_68': _bootstrap(zall),
        'factor_by_condition_min_max': [min(e['factor'] for e in cond), max(e['factor'] for e in cond)],
        'factor_by_condition_scatter': _scatter([e['factor'] for e in cond], zall, n, len(CONDITIONS)),
        'coverage_with_factor_by_condition_min_max': [min(e['coverage_with_factor'] for e in cond),
                                                      max(e['coverage_with_factor'] for e in cond)],
        'factor_by': {k: marginal(k) for k in ('beta', 'L0_m', 'speed_mps', 'floor_fraction')},
        'factor_by_beta_and_outer_scale': two_way,
        'coverage_with_factor_by_beta_and_outer_scale': {
            f'beta {b!r}, outer scale {L / 1e3:.0f} km': float(np.mean(np.abs(
                [r['z']['zD'] for r in rows if r['z'] is not None and CONDITIONS[r['ic']]['beta'] == b
                 and CONDITIONS[r['ic']]['L0_m'] == L]) <= factor)) for b in BETAS for L in OUTER_SCALES_M},
        'other_errors_not_widened': {
            'note': 'the same percentile for errors the factor is NOT applied to, for information',
            'D1km_formal': _summary(rows, 'zD_formal')['factor'], 'beta_jackknife': _summary(rows, 'z_beta')['factor'],
            'r_diff_jackknife': _summary(rows, 'z_r')['factor']},
        'full_chain_check': fc, 'conditions': cond,
        'wall_s': round(time.time() - t0),
    }
    text = json.dumps(result, indent=1, default=float) + '\n'
    with open(out_path, 'w') as f:
        f.write(text)
    print(f'{pooled["hours"]} hours ({pooled["measured"]} measured) in {time.time() - t0:.0f} s')
    print(f'factor {factor} (unrounded {pooled["factor"]:.4f}; bootstrap 16-84% {result["factor_bootstrap_68"]}); coverage of the '
          f'raw jackknife {pooled["coverage_raw"]:.3f}, with the factor {result["coverage_with_factor"]:.3f}')
    print(f'factor by condition: {result["factor_by_condition_min_max"]}; coverage with the factor by condition: '
          f'{result["coverage_with_factor_by_condition_min_max"]}')
    print(f'  scatter of the single conditions: {json.dumps(result["factor_by_condition_scatter"])}')
    for k, m in result['factor_by'].items():
        print(f'  by {k}: ' + ', '.join(f'{v}: {s["factor"]:.3f}' for v, s in m.items()))
    print('  by slope and outer scale: ' + ', '.join(f'{k}: {s["factor"]:.3f}' for k, s in two_way.items()))
    print('  not widened (for information): ' + json.dumps(result['other_errors_not_widened']))
    for e in fc:
        print('  full chain: ' + json.dumps(e))
    print(f'result {out_path} sha256 {hashlib.sha256(text.encode()).hexdigest()}')
    return result


def _scatter(factors, z, n_per, n_cond, n=300):
    """The scatter of the single conditions' factors against what sampling alone gives: n_cond sets of n_per hours drawn
    from the pooled |z| (every condition alike), n times.  excess_sd is what remains of the observed standard deviation
    after the sampling part is taken off in quadrature: how much the factor needed really changes between conditions."""
    rng = np.random.default_rng(2)
    z = np.abs(np.asarray(z, float))
    f = np.percentile(z[rng.integers(0, len(z), (n, n_cond, n_per))], 100 * COVERAGE, axis=2)
    sd, sd0 = float(np.std(factors)), float(f.std())
    return {'sd': sd, 'sd_if_sampling_alone': sd0, 'excess_sd': math.sqrt(max(sd * sd - sd0 * sd0, 0.0)),
            'min_max_if_sampling_alone_median': [float(np.median(f.min(axis=1))), float(np.median(f.max(axis=1)))]}


def _bootstrap(z, n=400):
    rng = np.random.default_rng(1)
    z = np.abs(np.asarray(z, float))
    f = [np.percentile(z[rng.integers(0, len(z), len(z))], 100 * COVERAGE) for _ in range(n)]
    return [float(np.percentile(f, 16)), float(np.percentile(f, 84))]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--realizations', type=int, default=160, help='synthetic hours per condition')
    ap.add_argument('--workers', type=int, default=1)
    ap.add_argument('--full-chain', type=int, default=0, help='hours per full-chain condition (Jones matrices through the step)')
    ap.add_argument('--out', required=True, help='the result JSON (tests/fixtures/diffractive_scale_jackknife_calibration.json)')
    ap.add_argument('--raw', help='every hour\'s values (scratch; not part of the repository)')
    a = ap.parse_args()
    ds.no_hugepage_madvise()
    try:
        calibrate(a.realizations, a.workers, a.out, a.raw, a.full_chain)
    finally:
        shutil.rmtree(T._SCRATCH, ignore_errors=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
