"""Calibration of the widening factors of the hourly jackknife errors (exopipe/phase1/diffractive_scale.py,
JACKKNIFE_WIDENING_D1KM, _BETA, _RDIFF_60MHZ, _RDIFF_150MHZ; Gregg 2026-12-08, ledger
R-GREGG-20261208-DIFFRACTIVE-DEFAULTS-NU3-OFF-HOURLY-TERMS-WIDENED-JK-6H: "Widened jackknife" - the 10-minute-block
jackknife times a FIXED factor calibrated on synthetic screens, with the calibration shown and the formal error beside it).

WHY A FACTOR.  The delete-one jackknife over an hour's six 10-minute blocks assumes the blocks are independent.  They are
not: the slow part of a screen (scales larger than the distance it drifts in 10 minutes, 60-120 km) is common to
neighboring blocks, and six blocks give the error estimate itself only five degrees of freedom.  The raw jackknife
therefore covers the true value less often than 68% (0.50-0.67 in the review ensemble of 2026-12-08).

WHAT IS CALIBRATED.  Four quantities of one hour, each with its own factor (QUANTITIES): D(1 km, 60 MHz), the fitted slope
beta, and r_diff at 60 and at 150 MHz.  For each synthetic hour and quantity, z = (estimate - true) / sigma_jackknife,
taken in the logarithm for D and r_diff (as the step takes their jackknife), with
  estimate          the step's value of the hour: ds._joint_values on the TEC series, exactly the step's binning,
                    interpolation, fit and 10-minute-block jackknife;
  sigma_jackknife   its raw jackknife error.  Each delete-one value is the step's value of the remaining snapshots
                    (ds._delete_block, ds.JACKKNIFE_RULE).  The source of these hours stands at the zenith: the slant
                    factor is 1 for the hour and for every delete-one sample, so what the slant factors of the
                    delete-one samples add to the jackknife of a vertical value is NOT in the factors (the whole-step
                    hours below have a source that climbs from 55 to 62 deg);
  true              for D: the expectation of the estimate's per-pair values for this screen (tests/
                    test_diffractive_scale.py expected_D: the ensemble over the random phases of the screen's modes, after
                    each antenna's hour mean is subtracted) plus the noise floor, binned and interpolated the same way;
                    for beta and r_diff: the step's fit of that expected curve.
The widening factor of a set of hours is the 68.27th percentile of |z|: the number the raw jackknife must be multiplied
by for estimate +/- factor x sigma_jackknife to cover the true value in 68.27% of them.  Each constant is that percentile
over all conditions pooled (each condition has the same number of hours), rounded to two decimals.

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

HOW MUCH THE FACTOR NEEDED CHANGES WITH THE CONDITIONS is part of the result, for every quantity (a change of more than
about +/-0.1 is to be reported, not hidden): the same percentile, and the coverage of the raw and of the widened error, for
one value of a condition at a time (by), for each slope with each outer scale (by_beta_and_outer_scale), and for every
single condition (conditions), whose scatter is compared with the scatter that hours drawn from the pooled distribution
would give (by_condition_scatter: with 160 hours a single condition's factor is uncertain by about 0.1 from sampling
alone).

WHAT THE FACTORS DO NOT COVER (against_noise_free_fit).  The true beta and r_diff above are the step's fit of the expected
curve WITH the hour's noise floor.  The fit weighs the separations where the screen exceeds the floor, and the expected curve
is not a pure power law (the outer scale and the subtraction of the hour mean bend it), so a higher floor moves the fitted
beta down, and r_diff, which is extrapolated with beta, with it.  That shift is a property of the fitted model, not of the
jackknife, and no factor on the jackknife describes it.  The result therefore also gives, for beta and r_diff, the same
hours against the fit of the expected curve WITHOUT the floor (what a noise-free measurement of the same screen would
give): the median error and the coverage of the raw and of the widened error, pooled, by floor and by slope and outer scale.
D(1 km) is interpolated from the binned curve, floor included, and has no such second true value.

THE SHORTCUT, AND THE WHOLE STEP (whole_step_check).  The hours are made at the level of the TEC series (the screen's TEC at
the antennas plus white noise), not as peel-solution Jones matrices: 2.5 s per hour instead of a minute, which is what lets
160 hours per condition run.  --full-chain N makes N hours of each WHOLE_STEP_CONDITIONS entry as Jones matrices through
the whole step (reduce_gains, the joint fit across eight subbands) and compares, hour by hour, the same screen at the TEC
level with the floor the step fitted.  The whole step's errors here are the jackknife errors of its SLANT values (D(1 km)
as recorded; r_diff from the recorded delete-one values, each taken back to the slant with its own slant factor): the
true values are of the slant, and the statistics of these test screens do not follow the slant factor.  The step's
headline errors are of the VERTICAL values, whose delete-one values are each over the slant factor of their remaining
snapshots; the source of these hours climbs from 55 to 62 deg, and the result gives the ratio of the vertical to the
slant jackknife there (vertical_over_slant_jackknife: what the delete-one slant factors add for such a screen).  The
result gives, per quantity and condition, the whole step's error and the coverage of its raw and widened error against
both true values, the factor that 68.27% would need there, and the same at the TEC level.

Run (about 3 core-hours for 160 hours per condition and 100 whole-step hours per condition; about 7 minutes on 28 cores):
    python tests/calibrate_diffractive_scale_jackknife.py --realizations 160 --workers 28 --full-chain 100 \\
        --out tests/fixtures/diffractive_scale_jackknife_calibration.json [--raw /fast/.../every_hour.json]
The result file is the calibration's identity: diffractive_scale.JACKKNIFE_CALIBRATION names it with its sha256, and
tests/test_diffractive_scale.py checks that the constants, the file and the checksum agree.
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

CALIBRATION_ID = ds.JACKKNIFE_CALIBRATION['id']
# the quantities with a factor (the keys of ds.JACKKNIFE_WIDENING) and their normalized error in _z
QUANTITIES = {'D1km_60MHz': 'zD', 'beta': 'z_beta', 'r_diff_60MHz': 'z_r', 'r_diff_150MHz': 'z_r150'}
# the fitted quantities against the NOISE-FREE fit (the normalized error and the error itself in _z): see the docstring
NOISE_FREE = {'beta': ('z_beta_free', 'd_beta_free'), 'r_diff_60MHz': ('z_r_free', 'ln_r_free'),
              'r_diff_150MHz': ('z_r150_free', 'ln_r150_free')}
NOISE_FREE_WHAT = ('the same hours against the fit of the expected curve WITHOUT the noise floor (what a noise-free '
                   'measurement of the screen would give over the fitted separations): error_median is estimate - that '
                   'value (in ln for r_diff); the coverage is of the raw and of the widened jackknife error against it')
BETAS = (1.67, 1.89)
OUTER_SCALES_M = (100.0e3, 300.0e3, 1000.0e3, 3000.0e3, 10000.0e3)
SPEEDS_MPS = (100.0, 150.0, 200.0)
FLOOR_FRACTIONS = (0.0005, 0.007, 0.09)
R_DIFF60_M = 20.0e3              # the screens' r_diff at 60 MHz; z does not depend on it
UNSOLVED_FRACTION = 0.03
COVERAGE = 0.6827                # the 1-sigma coverage the factor is set for
CONDITIONS = [dict(beta=b, L0_m=L, speed_mps=v, floor_fraction=f)
              for b in BETAS for L in OUTER_SCALES_M for v in SPEEDS_MPS for f in FLOOR_FRACTIONS]
# The whole-step check (Jones matrices through reduce_gains and the joint fit).  A bias of the whole step depends on the
# screen's strength and on the instrument, which the calibrated z does not, so the conditions vary those: a middle and an
# extreme screen at r_diff(60 MHz) 20 km (D(1 km, 60 MHz) 0.0035 rad^2, a quiet hour) and 4 km (0.073 rad^2), with the
# tests' realistic instrument (gain noise 0.02 per Jones element and channel; each antenna's delay drifting by 0.02 ns
# rms over the hour, tests' DELAY_DRIFT_NS); and the quiet middle screen with the validation ensemble's instrument
# (tests' ENSEMBLE_NOISE 0.035 and ENSEMBLE_DELAY_DRIFT_NS 0.1 ns, five times the realistic drift: a stress case), each
# of the two on its own and both together.
_MIDDLE = dict(beta=1.89, L0_m=1000.0e3, speed_mps=150.0)
_EXTREME = dict(beta=1.67, L0_m=10000.0e3, speed_mps=100.0)
WHOLE_STEP_CONDITIONS = [dict(_MIDDLE, r_diff60_m=20.0e3, noise=0.02, delay_drift_ns=0.02),
                         dict(_EXTREME, r_diff60_m=20.0e3, noise=0.02, delay_drift_ns=0.02),
                         dict(_MIDDLE, r_diff60_m=4.0e3, noise=0.02, delay_drift_ns=0.02),
                         dict(_EXTREME, r_diff60_m=4.0e3, noise=0.02, delay_drift_ns=0.02),
                         dict(_MIDDLE, r_diff60_m=20.0e3, noise=0.035, delay_drift_ns=0.02),
                         dict(_MIDDLE, r_diff60_m=20.0e3, noise=0.02, delay_drift_ns=0.1),
                         dict(_MIDDLE, r_diff60_m=20.0e3, noise=0.035, delay_drift_ns=0.1)]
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
    bins_free = ds.binned(E, big, r, use)                                    # the expected curve without a floor
    fit_free = ds.fit_power_law([b['r_med'] for b in bins_free], [b['D'] for b in bins_free])
    s1 = ds.interp_at(bins_free)[0]
    floor = 0.0 if not floor_fraction else floor_fraction / (1.0 - floor_fraction) * s1
    sigma = math.sqrt(floor / 2.0 / CONV)                                    # milli-TECU per antenna and snapshot
    off = ~np.eye(A, dtype=bool)
    bins_true = ds.binned(E + floor * (1.0 - 1.0 / n) * off, big, r, use)
    fit_true = ds.fit_power_law([b['r_med'] for b in bins_true], [b['D'] for b in bins_true])
    x = T.screen_tec(enu, t, modes) / ds.TEC_SCALE
    if sigma > 0:
        x = x + sigma * rng.standard_normal(x.shape)
    vT = np.broadcast_to(solved[None, :], x.shape) & use[:, None]
    xx = np.where(vT, x, np.nan)
    # a source at the zenith: the slant factor is exactly 1 for the hour and for every delete-one sample
    jv = ds._joint_values(xx, vT, use, r, block, 1.0, 'calibration hour',
                          ds._delete_block(xx, vT, r, block, np.full(len(t), 90.0), solved))
    out = {'D_true': ds.interp_at(bins_true)[0], 'beta_true': fit_true.get('beta'), 'r_true': fit_true.get('r_diff_m'),
           'r150_true': ds.rdiff_at(fit_true, ds.COMPARISON_FREQ_HZ)[0] if fit_true.get('ok') else None,
           # the same fit of the expected curve WITHOUT the floor: what a noise-free measurement of the screen would give
           'beta_free': fit_free.get('beta'), 'r_free': fit_free.get('r_diff_m'),
           'r150_free': ds.rdiff_at(fit_free, ds.COMPARISON_FREQ_HZ)[0] if fit_free.get('ok') else None,
           'fitted': 'fit' in jv, 'gate': list(jv.get('reasons', []))}
    if 'fit' in jv:                                # the slant factor is 1 here: vertical and slant are the same values
        out.update(D=jv['D1km_60MHz_slant_rad2'], D_jk=jv['D1km_60MHz_slant_err_jackknife_rad2'],
                   D_formal=jv['D1km_60MHz_slant_err_formal_rad2'], beta=jv['beta'], beta_jk=jv['beta_err_jackknife'],
                   beta_formal=jv['beta_err_formal'], r=jv['r_diff_60MHz_slant_m'],
                   r_jk=jv['r_diff_60MHz_vertical_err_jackknife_m'], r150=jv['r_diff_150MHz_slant_m'],
                   r150_jk=jv['r_diff_150MHz_vertical_err_jackknife_m'], floor_fraction=jv['noise_floor_fraction_of_D1km'])
    return out


def _z(o):
    """The normalized errors of one hour (None when the hour has no measurement)."""
    if not o.get('fitted') or o['gate']:
        return None
    return {'zD': math.log(o['D'] / o['D_true']) / (o['D_jk'] / o['D']),
            'zD_formal': math.log(o['D'] / o['D_true']) / (o['D_formal'] / o['D']),
            'z_beta': (o['beta'] - o['beta_true']) / o['beta_jk'],
            'z_r': math.log(o['r'] / o['r_true']) / (o['r_jk'] / o['r']),
            'z_r150': math.log(o['r150'] / o['r150_true']) / (o['r150_jk'] / o['r150']),
            # the errors themselves (the whole-step check's bias and scatter)
            'lnD': math.log(o['D'] / o['D_true']), 'rel_jk': o['D_jk'] / o['D'], 'floor_fraction': o['floor_fraction'],
            'd_beta': o['beta'] - o['beta_true'], 'beta_jk': o['beta_jk'], 'ln_r': math.log(o['r'] / o['r_true']),
            'rel_r_jk': o['r_jk'] / o['r'], 'ln_r150': math.log(o['r150'] / o['r150_true']), 'rel_r150_jk': o['r150_jk'] / o['r150'],
            # against the noise-free fit (NOISE_FREE)
            'd_beta_free': o['beta'] - o['beta_free'], 'z_beta_free': (o['beta'] - o['beta_free']) / o['beta_jk'],
            'ln_r_free': math.log(o['r'] / o['r_free']), 'z_r_free': math.log(o['r'] / o['r_free']) / (o['r_jk'] / o['r']),
            'ln_r150_free': math.log(o['r150'] / o['r150_free']),
            'z_r150_free': math.log(o['r150'] / o['r150_free']) / (o['r150_jk'] / o['r150']),
            'beta_true_minus_free': o['beta_true'] - o['beta_free']}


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
    c = WHOLE_STEP_CONDITIONS[k]
    rng = np.random.default_rng([20261209, k, i])
    sc = dict(beta=c['beta'], r_diff60_m=c['r_diff60_m'], speed_mps=c['speed_mps'], dir_deg=float(rng.uniform(0, 360)),
              seed=int(rng.integers(1 << 30)), L0_m=c['L0_m'])
    h = T.Hour(T.BANDS_LOW, [dict(name='S', screen=sc)], seed=int(rng.integers(1 << 30)), noise=c['noise'],
               delay_drift_rms_ns=c['delay_drift_ns'])
    s = T._src(h.record(), 'S')
    out = dict(k=k, i=i, admitted=bool(s.get('admitted')), reasons=s.get('reasons'))
    if not s.get('admitted'):
        return out
    solved = np.ones(T.N_SNAP, bool)
    solved[h.unsolved['S']] = False
    o = tec_level(h.modes['S'], solved, s['noise_floor_fraction_of_D1km'], rng)
    # the true values are of the slant, so the errors are the jackknife errors of the slant values: D(1 km) as recorded,
    # r_diff from the recorded delete-one values, each taken back to the slant with its own slant factor (rdiff_at: the
    # vertical r_diff is the slant one times the slant factor to the power 1/beta).  The headline errors of the step are
    # of the vertical values, each delete-one value over the slant factor of ITS remaining snapshots (the source climbs
    # from 55 to 62 deg in these hours); their ratio to the slant errors is kept beside (vertical_over_slant)
    one = [s['jackknife_delete_one'][k] for k in sorted(s['jackknife_delete_one'])]

    def slant(q):
        return ds._ln_jackknife([x[q] * x['slant_factor_sq_mean'] ** (-1.0 / x['beta']) for x in one])
    rel_D = s['D1km_60MHz_slant_err_jackknife_rad2'] / s['D1km_60MHz_slant_rad2']
    rel_r, rel_r150 = slant('r_diff_60MHz_vertical_m'), slant('r_diff_150MHz_vertical_m')
    out['vertical_over_slant'] = {
        'D1km_60MHz': s['D1km_60MHz_vertical_err_jackknife_rad2'] / s['D1km_60MHz_vertical_rad2'] / rel_D,
        'r_diff_60MHz': s['r_diff_60MHz_vertical_err_jackknife_m'] / s['r_diff_60MHz_vertical_m'] / rel_r,
        'r_diff_150MHz': s['r_diff_150MHz_vertical_err_jackknife_m'] / s['r_diff_150MHz_vertical_m'] / rel_r150}
    full = dict(o, D=s['D1km_60MHz_slant_rad2'], D_jk=s['D1km_60MHz_slant_rad2'] * rel_D,
                D_formal=s['D1km_60MHz_slant_err_formal_rad2'], beta=s['beta'], beta_jk=s['beta_err_jackknife'],
                r=s['r_diff_60MHz_slant_m'], r_jk=s['r_diff_60MHz_slant_m'] * rel_r,
                r150=s['r_diff_150MHz_slant_m'], r150_jk=s['r_diff_150MHz_slant_m'] * rel_r150,
                floor_fraction=s['noise_floor_fraction_of_D1km'], fitted=True, gate=[])
    out.update(z_full=_z(full), z_tec=_z(o), D_ratio=full['D'] / o['D'] if o.get('fitted') else None,
               jk_ratio=(full['D_jk'] / full['D']) / (o['D_jk'] / o['D']) if o.get('fitted') else None,
               beta_full_minus_tec=full['beta'] - o['beta'] if o.get('fitted') else None)
    return out


def _factor(z):
    z = np.abs(np.asarray(z, float))
    return float(np.percentile(z, 100 * COVERAGE)) if len(z) else float('nan')


def _summary(rows, key='zD', factor=None):
    """Of a set of hours: the factor needed, the coverage of the raw jackknife and, given the constant, of the widened one."""
    z = [r['z'][key] for r in rows if r['z'] is not None]
    out = {'hours': len(rows), 'measured': len(z), 'factor': _factor(z),
           'coverage_raw': float(np.mean(np.abs(z) <= 1.0)) if z else float('nan')}
    if factor is not None:
        out['coverage_with_factor'] = float(np.mean(np.abs(z) <= factor)) if z else float('nan')
    return out


def _against(zz, zkey, ekey, factor):
    """Of the hours' normalized errors zz against another true value: the median error and the coverage."""
    z = np.array([x[zkey] for x in zz], float)
    if not len(z):
        return {'hours_measured': 0}
    return {'hours_measured': len(z), 'error_median': float(np.median([x[ekey] for x in zz])),
            'coverage_raw': float(np.mean(np.abs(z) <= 1.0)), 'coverage_with_factor': float(np.mean(np.abs(z) <= factor)),
            'factor_needed': _factor(z)}


def _git_head():
    try:
        return subprocess.run(['git', '-C', ROOT, 'rev-parse', 'HEAD'], capture_output=True, text=True, check=True).stdout.strip()
    except Exception as e:                                   # noqa: BLE001 (outside a checkout the commit is unknown)
        return f'unknown ({e.__class__.__name__})'


def _quantity(rows, by, name, n):
    """Everything the result gives for one quantity: the constant and how much the factor needed changes."""
    key = QUANTITIES[name]
    pooled = _summary(rows, key)
    factor = round(pooled['factor'], 2)
    zall = np.array([r['z'][key] for r in rows if r['z'] is not None])
    cond = [_summary(by[ic], key, factor) for ic in range(len(CONDITIONS))]

    def marginal(k):
        return {repr(v): _summary([r for r in rows if CONDITIONS[r['ic']][k] == v], key, factor)
                for v in sorted({c[k] for c in CONDITIONS})}

    two_way = {f'beta {b!r}, outer scale {L / 1e3:.0f} km':
               _summary([r for r in rows if CONDITIONS[r['ic']]['beta'] == b and CONDITIONS[r['ic']]['L0_m'] == L], key, factor)
               for b in BETAS for L in OUTER_SCALES_M}
    out = {'factor': factor, 'factor_unrounded': pooled['factor'], 'hours': pooled['hours'], 'hours_measured': pooled['measured'],
           'coverage_raw_jackknife': pooled['coverage_raw'], 'coverage_with_factor': float(np.mean(np.abs(zall) <= factor)),
           'factor_bootstrap_68': _bootstrap(zall),
           'by_condition_factor_min_max': [min(e['factor'] for e in cond), max(e['factor'] for e in cond)],
           'by_condition_coverage_with_factor_min_max': [min(e['coverage_with_factor'] for e in cond),
                                                         max(e['coverage_with_factor'] for e in cond)],
           'by_condition_scatter': _scatter([e['factor'] for e in cond], zall, n, len(CONDITIONS)),
           'by': {k: marginal(k) for k in ('beta', 'L0_m', 'speed_mps', 'floor_fraction')},
           'by_beta_and_outer_scale': two_way, 'by_condition': cond}
    if name in NOISE_FREE:
        zk, ek = NOISE_FREE[name]

        def free(sel):
            return _against([r['z'] for r in rows if r['z'] is not None and sel(CONDITIONS[r['ic']])], zk, ek, factor)
        out['against_noise_free_fit'] = {
            'what': NOISE_FREE_WHAT, 'pooled': free(lambda c: True),
            'by_floor_fraction': {repr(f): free(lambda c, f=f: c['floor_fraction'] == f) for f in FLOOR_FRACTIONS},
            'by_beta_and_outer_scale': {f'beta {b!r}, outer scale {L / 1e3:.0f} km':
                                        free(lambda c, b=b, L=L: c['beta'] == b and c['L0_m'] == L)
                                        for b in BETAS for L in OUTER_SCALES_M}}
    return out


# the whole-step check's error and raw jackknife of each quantity in _z's output (ln for D and r_diff)
_ERRORS = {'D1km_60MHz': ('lnD', 'rel_jk'), 'beta': ('d_beta', 'beta_jk'), 'r_diff_60MHz': ('ln_r', 'rel_r_jk'),
           'r_diff_150MHz': ('ln_r150', 'rel_r150_jk')}


def _whole_step(full, factors):
    """Per whole-step condition and quantity: the whole step against the true value (bias, scatter, the coverage of its raw
    and widened jackknife, the factor 68.27% would need there) and against the same screen at the TEC level."""
    out = []
    for k, c in enumerate(WHOLE_STEP_CONDITIONS):
        rr = [x for x in full if x['k'] == k]
        ok = [x for x in rr if x.get('z_full') and x.get('z_tec')]
        if not rr:
            continue
        e = dict(c, hours=len(rr), admitted=sum(x['admitted'] for x in rr), compared=len(ok))
        if ok:
            dr, jr = [x['D_ratio'] for x in ok], [x['jk_ratio'] for x in ok]
            bd = [x['beta_full_minus_tec'] for x in ok]
            e.update(D_full_over_tec_median=float(np.median(dr)), D_full_over_tec_range=[float(np.min(dr)), float(np.max(dr))],
                     jackknife_full_over_tec_median=float(np.median(jr)),
                     jackknife_full_over_tec_16_84=[float(np.percentile(jr, 16)), float(np.percentile(jr, 84))],
                     beta_full_minus_tec_median=float(np.median(bd)),
                     beta_full_minus_tec_16_84=[float(np.percentile(bd, 16)), float(np.percentile(bd, 84))])
            # the step's vertical jackknife (delete-one slant factors) over its slant jackknife: median and 16-84%
            e['vertical_over_slant_jackknife'] = {
                q: [float(np.percentile([x['vertical_over_slant'][q] for x in ok], p)) for p in (50, 16, 84)]
                for q in ('D1km_60MHz', 'r_diff_60MHz', 'r_diff_150MHz')}
            q = {}
            for name, key in QUANTITIES.items():
                ek, jk = _ERRORS[name]
                zf = np.array([x['z_full'][key] for x in ok])
                zt = np.array([x['z_tec'][key] for x in ok])
                err = np.array([x['z_full'][ek] for x in ok])
                q[name] = {'error': 'estimate - true' if name == 'beta' else 'ln(estimate / true)',
                           'whole_step_error_median': float(np.median(err)), 'whole_step_error_sd': float(np.std(err)),
                           'whole_step_raw_jackknife_median': float(np.median([x['z_full'][jk] for x in ok])),
                           'tec_level_error_median': float(np.median([x['z_tec'][ek] for x in ok])),
                           'whole_step_coverage_raw': float(np.mean(np.abs(zf) <= 1.0)),
                           'whole_step_coverage_with_factor': float(np.mean(np.abs(zf) <= factors[name])),
                           'whole_step_factor_needed': _factor(zf),
                           'tec_level_coverage_with_factor': float(np.mean(np.abs(zt) <= factors[name])),
                           'tec_level_factor_needed': _factor(zt)}
                if name in NOISE_FREE:
                    q[name]['whole_step_against_noise_free_fit'] = _against([x['z_full'] for x in ok], *NOISE_FREE[name],
                                                                            factors[name])
            e['quantities'] = q
        out.append(e)
    return out


def calibrate(n, workers, out_path, raw_path=None, n_full=0):
    from concurrent.futures import ProcessPoolExecutor
    layout()
    t0 = time.time()
    jobs = [(ic, i) for ic in range(len(CONDITIONS)) for i in range(n)]
    with ProcessPoolExecutor(max_workers=workers) as ex:
        rows = list(ex.map(_one, jobs, chunksize=4))
        full = list(ex.map(_one_full, [(k, i) for k in range(len(WHOLE_STEP_CONDITIONS)) for i in range(n_full)],
                           chunksize=1)) if n_full else []
    if raw_path:
        with open(raw_path, 'w') as f:
            json.dump({'hours': rows, 'whole_step': full}, f, default=float)
    by = {ic: [r for r in rows if r['ic'] == ic] for ic in range(len(CONDITIONS))}
    quantities = {name: _quantity(rows, by, name, n) for name in QUANTITIES}
    factors = {name: q['factor'] for name, q in quantities.items()}
    cond = []
    for ic, c in enumerate(CONDITIONS):
        zz = [r['z'] for r in by[ic] if r['z'] is not None]
        e = dict(c, hours=len(by[ic]), measured=len(zz))
        e.update(mean_ln_D_over_true=float(np.mean([z['lnD'] for z in zz])) if zz else float('nan'),
                 median_raw_jackknife_relative=float(np.median([z['rel_jk'] for z in zz])) if zz else float('nan'),
                 median_fitted_floor_fraction=float(np.median([z['floor_fraction'] for z in zz])) if zz else float('nan'),
                 mean_beta_minus_true=float(np.mean([z['d_beta'] for z in zz])) if zz else float('nan'),
                 mean_beta_true_minus_noise_free=float(np.mean([z['beta_true_minus_free'] for z in zz])) if zz else float('nan'),
                 median_raw_jackknife_beta=float(np.median([z['beta_jk'] for z in zz])) if zz else float('nan'))
        cond.append(e)
    result = {
        'calibration': CALIBRATION_ID, 'created_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'script': 'tests/calibrate_diffractive_scale_jackknife.py', 'code_commit': _git_head(),
        'step_version': ds.STEP_VERSION,
        'quantities_calibrated': 'of one hour: D(1 km, 60 MHz), the fitted slope beta, r_diff at 60 MHz and at 150 MHz; raw '
        "error: the delete-one jackknife over the hour's six 10-minute blocks (in ln for D and r_diff)",
        'definition': 'factor = the 68.27th percentile of |estimate - true| / sigma_jackknife over the synthetic hours (in '
        'ln for D and r_diff); true D = the expectation of the hour-mean-subtracted structure function of the screen (over '
        "the random phases of its modes) plus the noise floor, binned and interpolated as the step does; true beta and "
        "r_diff = the step's fit of that expected curve",
        'level': 'the TEC series (the screen at the antennas plus white noise), the source at the zenith: the slant factor '
        'is 1 for the hour and for every delete-one sample',
        'delete_one_values': ds.JACKKNIFE_RULE,
        'not_covered': "the true beta and r_diff are the step's fit of the expected curve WITH the hour's noise floor.  The "
        'fit weighs the separations where the screen exceeds the floor, and the expected curve is not a pure power law (the '
        'outer scale and the subtraction of the hour mean bend it), so a higher floor moves the fitted beta down, and r_diff, '
        'which is extrapolated with beta, with it.  The factors do not cover that shift: quantities.<name>.'
        'against_noise_free_fit gives the coverage against the fit without the floor, and whole_step_check the same through '
        'the reduction and the joint fit',
        'coverage_target': COVERAGE, 'hours_per_condition': n, 'conditions_count': len(CONDITIONS),
        'grid': {'beta': list(BETAS), 'outer_scale_m': list(OUTER_SCALES_M), 'speed_mps': list(SPEEDS_MPS),
                 'floor_fraction_of_D1km': list(FLOOR_FRACTIONS), 'r_diff_60MHz_m': R_DIFF60_M,
                 'unsolved_fraction': UNSOLVED_FRACTION, 'antennas': int(layout()['use'].sum()), 'snapshots': T.N_SNAP,
                 'snapshot_spacing_s': T.SPACING_S, 'ten_minute_blocks': int(layout()['block'].max()) + 1},
        'factors': factors, 'quantities': quantities,
        'D1km_formal_error_factor_needed': _summary(rows, 'zD_formal')['factor'],
        'whole_step_check': _whole_step(full, factors), 'conditions': cond,
        'wall_s': round(time.time() - t0),
    }
    text = json.dumps(result, indent=1, default=float) + '\n'
    with open(out_path, 'w') as f:
        f.write(text)
    print(f'{len(rows)} hours in {time.time() - t0:.0f} s')
    for name, q in quantities.items():
        print(f'{name}: factor {q["factor"]} (unrounded {q["factor_unrounded"]:.4f}; bootstrap 16-84% '
              f'{q["factor_bootstrap_68"][0]:.3f}-{q["factor_bootstrap_68"][1]:.3f}; {q["hours_measured"]} hours); coverage of '
              f'the raw jackknife {q["coverage_raw_jackknife"]:.3f}, with the factor {q["coverage_with_factor"]:.3f}')
        for k, m in q['by'].items():
            print(f'    by {k}: ' + ', '.join(f'{v}: {e["factor"]:.3f} ({e["coverage_with_factor"]:.3f})' for v, e in m.items()))
        print('    by slope and outer scale, factor needed (coverage with the constant): '
              + ', '.join(f'{k}: {e["factor"]:.3f} ({e["coverage_with_factor"]:.3f})' for k, e in q['by_beta_and_outer_scale'].items()))
        print(f'    single conditions: factor {q["by_condition_factor_min_max"]}, coverage with the constant '
              f'{q["by_condition_coverage_with_factor_min_max"]}; scatter {json.dumps(q["by_condition_scatter"])}')
        if 'against_noise_free_fit' in q:
            a = q['against_noise_free_fit']

            def show(e):
                return (f'error median {e["error_median"]:+.4f}, coverage raw {e["coverage_raw"]:.3f}, with the factor '
                        f'{e["coverage_with_factor"]:.3f}, factor needed {e["factor_needed"]:.2f}')
            print('    against the noise-free fit: pooled ' + show(a['pooled']))
            for part in ('by_floor_fraction', 'by_beta_and_outer_scale'):
                for k, e in a[part].items():
                    print(f'        {k}: ' + show(e))
    print(f'formal error of D(1 km): factor needed {result["D1km_formal_error_factor_needed"]:.2f}')
    for e in result['whole_step_check']:
        head = {k: v for k, v in e.items() if k != 'quantities'}
        print('  whole step: ' + json.dumps(head))
        for name, q in (e.get('quantities') or {}).items():
            print(f'      {name}: ' + json.dumps(q))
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
    ap.add_argument('--full-chain', type=int, default=0, help='hours per whole-step condition (Jones matrices through the step)')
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
