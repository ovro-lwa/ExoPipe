"""Calibration of the refit of censored hours (exopipe/phase1/diffractive_scale.py, _censored_fit, CENSORED_MIN_SUBBANDS; Gregg
2026-12-22, ledger R-GREGG-20261222-ELEVEN-ANSWERS-SWITCH-ROWS-SIZE-RULE-AUDIT-PASS-DEEP-REMOVALS-SNAPSHOT-SERVE-PEEL-
MEASUREMENTS; design PEEL_QA_IN_V2 3.3: "The minimum number of subbands for such a refit, and whether leaving out subbands by
their own measured value shifts D(1 km), are set on the synthetic screens of the tool's calibration").

WHY.  In a quiet hour D(1 km) lies below the noise floor in the highest subbands.  The fit above 40 MHz is then repeated with
the subbands that lie above it.  They are chosen by their own measured value, which favors subbands whose noise happens to
lift D(1 km), and fewer subbands carry more noise into the fitted TEC.

WHAT IS CALIBRATED.  Each synthetic hour is one source at the zenith: a von Karman screen, a drifting delay per antenna, and
phase noise that differs by subband, antenna and distance from the core, as phasors per subband - what the reduction hands
to the fit.  It runs through the step's own analyze_source, which does the noise-floor test, the choice of subbands, the
joint fit, the binning, the power-law fit, the jackknife and the gate.  The screen's D(1 km) runs from 3 times the floor of the
highest subband to 0.3% of it (RATIOS), so that from none to nearly all of the ten subbands lie below their floor.
Every hour is also fitted with its 3, 4, ... 10 lowest subbands whatever the noise-floor test said, which separates what the
choice of subbands does from what their number does.

TWO TRUE VALUES.  (1) The screen plus this fit's own noise: what the quoted D(1 km), beta and r_diff mean everywhere in this step
(D(1 km) includes the noise at 1 km, in the jackknife's calibration too).  The criterion for the fewest subbands is set
against this one.  (2) The screen alone: what one wants to know of the ionosphere.  D(1 km) lies above it by the noise; D(1 km)
minus the fitted floor, stored beside it, is compared with it as well.

THE CRITERION (BIAS_LIMIT, COVERAGE_LIMIT, HOURS_LIMIT; written down before the first result).  The fewest subbands is the
smallest n such that for n and every larger number the refits the step reports have, for D(1 km), beta and r_diff(60 MHz), a median error
below a quarter of the median quoted error and a coverage of the quoted (widened) error no more than 0.05 below that of
the hours admitted with all ten subbands, from at least 50 hours.
A SECOND FORM, 2026-12-22 12:51 UTC, after a look at the first 2,019 of the 3,720 hours: as written, the criterion compares 42
measured values with their limits and takes no account of how well 50-240 hours measure them (a coverage to 0.03-0.07, about
the size of the limit itself), so with nothing wrong at all some of them fail by chance.  In a second form a limit
counts as exceeded when the value exceeds it by more than its own standard error (_exceeds).  The result file gives both answers
and every number they rest on.  THE STEP USES THE FIRST FORM (minimum_subbands): all 3,720 hours give 7 with it and 4 with the
second (minimum_with_standard_errors), and a form written after half of the hours had been seen is not a reason to report
refits from fewer subbands.

THE ALPHA TEST.  The first look at these screens (564 hours) showed that the alpha test of the other two fits (-2 +/- 0.5) refuses
97% of the refits of purely dispersive screens, all but the 3- and 4-subband ones on the steep side; the step then kept only
the shallow side for the refit.  by_number_of_subbands gives alpha's range and how often each side is passed, and noise_at_1km gives
the cause: the noise at 1 km against the floor fitted from the short baselines.

BY NOISE PATTERN (by_noise_pattern; review 2026-12-22).  Against the screen alone the two spreads of the noise over the antennas give
different answers: D(1 km) is high by a few percent where the core antennas are the noisier ones, by half where every antenna
has the same noise.  They are therefore given apart, each beside three medians that a real refit has too.

Run (about 25 core-hours; 60 hours per condition are two rounds of the 30 kinds of screens):
    python tests/calibrate_diffractive_scale_censored.py --realizations 60 --workers 10 --raw /fast/.../every_hour.jsonl \\
        --out tests/fixtures/diffractive_scale_censored_calibration.json
The result file is the calibration's identity: diffractive_scale.CENSORED_CALIBRATION names it with its sha256, and
tests/test_diffractive_scale.py checks that the constants, the file and the checksum agree."""
import argparse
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

import calibrate_diffractive_scale_jackknife as J            # noqa: E402  (the hour's layout and the screens' grid)
import test_diffractive_scale as T                           # noqa: E402  (the screen generator)
from exopipe.common import config as cfg                  # noqa: E402
from exopipe.phase1 import diffractive_scale as ds           # noqa: E402

BANDS = [b for b in cfg.SUBBAND_FREQ_HZ if T.band_channels(b).min() >= ds.SECOND_FIT_ABOVE_HZ]           # the headline fit's
# The noise, after the real hours of 14 nights (the fitted floors of 446 source-hours with ten subbands, and the phase residuals
# of 12 joint fits antenna by antenna):
# the floor of each subband over the 82 MHz floor, both scaled to 60 MHz by (nu / 60 MHz)^2 (the median real shape)
FLOOR_SHAPE = dict(zip(BANDS, (0.04, 0.035, 0.04, 0.07, 0.15, 0.14, 0.22, 0.4, 0.7, 1.0)))
FLOOR_SCATTER_LN = 0.3           # how much one hour's floors scatter about that shape, subband by subband (in ln)
ANTENNA_SCATTER_LN = 0.5         # how much the antennas' noise variances scatter (in ln)
CORE_RADIUS_M = 150.0            # the core; the real antennas outside it have 1/4 to 1/2 of the core's residual variance
OUTER_VARIANCE = {'core noisier': 0.35, 'uniform': 1.0}      # the variance outside the core over the core's: real, and ideal
CORRELATED_SHARE = 0.5           # the share of the noise variance that is correlated in time (real: 0.2-0.9 at one snapshot) ...
CORRELATION_SNAPSHOTS = 10.0     # ... and its correlation time (real residuals are uncorrelated after about 60 snapshots)
FEWEST = 3                       # the joint fit has a TEC, a delay and a constant per antenna: fewer than 3 subbands cannot hold them
TOP_FLOORS_RAD2 = (0.015, 0.3, 2.5)      # the 82 MHz floor at 60 MHz: a clean, a typical and a noisy real hour
# the screen's D(1 km, 60 MHz) over the 82 MHz floor: from no subband below the floor to nearly all of them
RATIOS = (3.0, 1.0, 0.5, 0.25, 0.12, 0.06, 0.04, 0.03, 0.02, 0.015, 0.007, 0.003)
D1KM_MAX_RAD2 = 0.32             # stronger screens than this make no censored hour and wrap the phases of the noisy ones
CONDITIONS = [dict(noise=k, top_floor_rad2=f, ratio=q, D1km_rad2=q * f) for k in OUTER_VARIANCE for f in TOP_FLOORS_RAD2
              for q in RATIOS if q * f <= D1KM_MAX_RAD2]
# the criterion for the fewest subbands (summarize), fixed before any result was seen; its second form, with the standard errors, is reported beside it (see above)
BIAS_LIMIT, COVERAGE_LIMIT, HOURS_LIMIT = 0.25, 0.05, 50
QUANTITIES = {'D1km_60MHz': 'D1km_60MHz', 'beta': 'beta', 'r_diff_60MHz': 'r_diff_60MHz'}      # the keys of ds.JACKKNIFE_WIDENING
SCREENS = [dict(beta=b, L0_m=L, speed_mps=v) for b in J.BETAS for L in J.OUTER_SCALES_M for v in J.SPEEDS_MPS]


DEFINITION = (
    "ln(estimate / true) for D(1 km, 60 MHz) and r_diff at 60 MHz, estimate - true for beta; estimate: the step's value; true, "
    "'against_screen_plus_noise': the step's binning and power-law fit of the screen's expected structure function plus the "
    "structure function of this fit's own noise (its dT series minus the screen's); true, 'against_screen_alone': the same "
    "without the noise.  Bias: the median (and the mean) of the errors; coverage: the share of hours whose error is at most the "
    "raw, or the widened, jackknife; quoted error: the widened jackknife")
AMENDED = (
    'written 2026-12-22 12:51 UTC, after a look at the first 2,019 of 3,720 hours: a limit counts as exceeded when the value exceeds it by '
    'more than its standard error (coverage: that of the difference from the reference); in the first form, which sets the '
    'minimum of the step, the standard errors do not enter')
NOT_COVERED = (
    'one source at the zenith (slant factor 1) with the antennas and the snapshots of one real hour; a combined value of '
    'several refitted sources; r_diff at 150 MHz (extrapolated with the same beta); phase that is not dispersive; an excess at '
    'short baselines in the 41-50 MHz subbands (the low-band excess of the real hours, where it reaches above 40 MHz)')


def synthetic_subbands(D1km, top_floor, outer_variance, screen, rng):
    """One synthetic hour of one source at the zenith, as analyze_source takes its subbands: a von Karman screen whose expected
    D(1 km, 60 MHz) is D1km (rad^2), a delay per antenna that drifts through the hour, and phase noise whose variance
    depends on the subband, the antenna and the distance from the core and is partly correlated in time.  The noise reaches
    the phasor as the reduction gives it: in its phase and in its length.  Returns the subbands, the screen's TEC series
    (milli-TECU), its expected structure function per pair (rad^2 at 60 MHz) and the solved snapshots."""
    L = J.layout()
    enu, use, t, block, r = L['enu'], L['use'], L['t'], L['block'], L['r']
    A, n = len(enu), len(t)
    solved = np.ones(n, bool)
    solved[rng.choice(n, int(J.UNSOLVED_FRACTION * n), replace=False)] = False
    modes = T.screen_modes(r_diff60_m=J.R_DIFF60_M, dir_deg=float(rng.uniform(0, 360)), seed=int(rng.integers(1 << 30)), **screen)
    E = T.expected_D(enu, t[solved], modes)
    big = np.full(E.shape, 1000.0)
    scale = D1km / ds.interp_at(ds.binned(E, big, r, use))[0]
    E = E * scale
    tec = T.screen_tec(enu, t, modes) * math.sqrt(scale)                     # TECU
    # the reduction measures every phase against the array's mean (its reference), which takes off what all antennas have in
    # common: several radians for these screens, and phases that wrap if it is left in
    tec -= tec[use].mean(axis=0)
    ctr = np.median(enu[use], axis=0)
    ring = np.where(np.hypot(enu[:, 0] - ctr[0], enu[:, 1] - ctr[1]) < CORE_RADIUS_M, 1.0, outer_variance)
    per_ant = ring * np.exp(ANTENNA_SCATTER_LN * rng.standard_normal(A) - ANTENNA_SCATTER_LN ** 2 / 2)
    drift = rng.normal(0.0, T.DELAY_DRIFT_NS, A)[:, None] * ((np.arange(n) - (n - 1) / 2) / n)[None, :]
    rho = math.exp(-1.0 / CORRELATION_SNAPSHOTS)
    sub = []
    for b in BANDS:
        nu, x1, x3 = ds.frequency_terms(T.band_channels(b), np.ones(T.CH_PER_BAND))
        floor = top_floor * FLOOR_SHAPE[b] * math.exp(FLOOR_SCATTER_LN * rng.standard_normal()) * (ds.REFERENCE_FREQ_HZ / nu) ** 2
        var = floor / 2.0 * per_ant                                          # rad^2 per antenna and snapshot
        ou = np.empty((A, n))
        w = rng.standard_normal((A, n))
        ou[:, 0] = w[:, 0]
        for i in range(1, n):
            ou[:, i] = rho * ou[:, i - 1] + math.sqrt(1 - rho ** 2) * w[:, i]
        noise = math.sqrt(1 - CORRELATED_SHARE) * rng.standard_normal((A, n)) + math.sqrt(CORRELATED_SHARE) * ou
        ph = -ds.K_RAD_HZ_PER_TECU * tec * x1 + 2 * np.pi * nu * 1e-9 * drift + np.sqrt(var)[:, None] * noise
        Z = np.exp(-1.5 * var)[:, None] * np.exp(1j * ph)
        Z[~use] = 0
        Z[:, ~solved] = 0
        sub.append(dict(band=b, present=True, freq_min_hz=float(T.band_channels(b).min()), Z=Z, solved=solved,
                        elevation=np.full(n, 90.0), solved_fraction=float(solved.mean()), converged_fraction=float(solved.mean()),
                        xy_var=np.zeros(A), nu=float(nu), xn=float(nu), x1=float(x1), x3=float(x3)))
    return sub, tec / ds.TEC_SCALE, E, solved


def _captured(name):
    """Replace ds.<name> by itself plus a record of its last call; returns (the record, a function that puts it back)."""
    orig, last = getattr(ds, name), {}

    def spy(*a, **kw):
        last['args'] = a
        last['value'] = orig(*a, **kw)
        return last['value']
    setattr(ds, name, spy)
    return last, lambda: setattr(ds, name, orig)


def one(job):
    """One synthetic hour (condition ic, realization i): what the step reports, and the joint fit with every number of the
    lowest subbands beside its truth.  The truth of a fit is the step's own binning, interpolation and power-law fit of the
    screen's expected D(r) plus the noise this fit has: the D(r) of its dT series minus the screen's."""
    ic, i = job
    c = CONDITIONS[ic]
    rng = np.random.default_rng([20261222, ic, i])
    ds.CENSORED_MIN_SUBBANDS = FEWEST                                        # every number of subbands is tried here
    sub, x_true, E, solved = synthetic_subbands(c['D1km_rad2'], c['top_floor_rad2'], OUTER_VARIANCE[c['noise']],
                                                SCREENS[i % len(SCREENS)], rng)
    L = J.layout()
    r, use = L['r'], L['use']
    big = np.full(E.shape, 1000.0)
    last, back = _captured('_censored_fit')
    try:
        rec = ds.analyze_source('S', sub, L['t'], L['block'], L['enu'], False)
    finally:
        back()
    a40, cen = rec['above_40MHz'], rec['censored_above_40MHz']
    _, per, _, dphi, wgt, iblock, _, block, m2, el, used_t = last['args']
    x_true = x_true - x_true[:, solved].mean(axis=1, keepdims=True)
    fit_free = ds.fit_power_law(*_rD(ds.binned(E, big, r, use)))
    out = dict(ic=ic, i=i, a40_admitted=a40['admitted'], a40_reasons=a40['reasons'], a40_alpha=a40['alpha'],
               case=cen['case'], n=len(cen['subbands']), admitted=cen['admitted'], reasons=cen['reasons'], alpha=cen.get('alpha'),
               D1km_by_subband=[p.get('D1km_rad2') for p in per], floor_by_subband=[p.get('floor_rad2') for p in per],
               freq_hz=[p['freq_mean_hz'] for p in per], D_screen=c['D1km_rad2'], beta_screen=fit_free.get('beta'),
               r60_screen=fit_free.get('r_diff_m'), fits={})
    for k in range(FEWEST, len(BANDS) + 1):
        e = {'reasons': []}
        last, back = _captured('tec_fit')
        try:
            ds._joint_above(e, list(range(k)), 'calibration', sub, dphi, wgt, iblock, r, block, m2, el, used_t)
        finally:
            back()
        dT = last['value']['dT']
        Dn, _ = ds.pair_D(np.nan_to_num(dT - x_true), np.isfinite(dT) & use[:, None])
        total = ds.binned(E + Dn * J.CONV, big, r, use)                      # the expected screen plus this fit's own noise
        ft = ds.fit_power_law(*_rD(total))
        out['fits'][k] = dict(
            D=e.get('D1km_60MHz_vertical_rad2'), D_jk=e.get('D1km_60MHz_vertical_err_jackknife_rad2'),
            floor=e.get('noise_floor_60MHz_rad2'), beta=e.get('beta'), beta_jk=e.get('beta_err_jackknife'),
            r60=e.get('r_diff_60MHz_vertical_m'), r60_jk=e.get('r_diff_60MHz_vertical_err_jackknife_m'), gate=e['reasons'],
            D_true=ds.interp_at(total)[0], noise_at_1km=ds.interp_at(ds.binned(Dn * J.CONV, big, r, use))[0],
            beta_true=ft.get('beta'), r60_true=ft.get('r_diff_m'))
    return out


def _rD(bins):
    """The two lists fit_power_law takes, from the bins of ds.binned."""
    return [b['r_med'] for b in bins], [b['D'] for b in bins]


def _errors(row, k):
    """The errors of one hour's fit with its k lowest subbands: {quantity: (the error against the screen plus this fit's own
    noise, the error against the screen alone, the raw jackknife)}, in ln for D(1 km) and r_diff; None without a value."""
    f = row['fits'][str(k)]
    if f['gate'] or not f['beta_true'] or not f['D']:
        return None
    ln = math.log
    return {'D1km_60MHz': (ln(f['D'] / f['D_true']), ln(f['D'] / row['D_screen']), f['D_jk'] / f['D']),
            'beta': (f['beta'] - f['beta_true'], f['beta'] - row['beta_screen'], f['beta_jk']),
            'r_diff_60MHz': (ln(f['r60'] / f['r60_true']), ln(f['r60'] / row['r60_screen']), f['r60_jk'] / f['r60']),
            # D(1 km) minus the fitted floor (both stored in every record), against the screen alone
            'D1km_minus_floor': (ln((f['D'] - f['floor']) / row['D_screen']),) * 2 + (f['D_jk'] / (f['D'] - f['floor']),)
            if f['D'] > f['floor'] else None,
            'noise_fraction': f['noise_at_1km'] / f['D_true']}


def _stat(pairs):
    """Bias, scatter, quoted error and coverage of a set of fits [(row, k)] per quantity."""
    e = [x for x in (_errors(r, k) for r, k in pairs) if x is not None]
    out = {'hours': len(pairs), 'with_a_value': len(e)}
    if not e:
        return out
    out['noise_share_of_D1km_median'] = float(np.median([x['noise_fraction'] for x in e]))
    out['screen_between_D1km_minus_floor_and_D1km'] = float(np.mean([
        x['D1km_60MHz'][1] >= 0 and (x['D1km_minus_floor'] is None or x['D1km_minus_floor'][1] <= 0) for x in e]))
    for q, w in list(QUANTITIES.items()) + [('D1km_minus_floor', 'D1km_60MHz')]:
        x = np.array([y[q] for y in e if y[q] is not None], float)
        if not len(x):
            continue
        fac = ds.JACKKNIFE_WIDENING[w]
        quoted = float(np.median(fac * x[:, 2]))
        s = {'quoted_error_median': quoted}
        for j, name in ((0, 'against_screen_plus_noise'), (1, 'against_screen_alone')):
            if q == 'D1km_minus_floor' and j == 0:
                continue
            s[name] = {'bias_median': float(np.median(x[:, j])), 'bias_mean': float(np.mean(x[:, j])),
                       # the standard error of a median, from the scatter (exact for a normal distribution)
                       'bias_standard_error': float(math.sqrt(math.pi / 2) * np.subtract(*np.percentile(x[:, j], (84, 16))) / 2
                                                    / math.sqrt(len(x))),
                       'bias_over_quoted_error': float(np.median(x[:, j]) / quoted),
                       'scatter_16_84': [float(np.percentile(x[:, j], p)) for p in (16, 84)],
                       'coverage_raw': float(np.mean(np.abs(x[:, j]) <= x[:, 2])),
                       'coverage_widened': float(np.mean(np.abs(x[:, j]) <= fac * x[:, 2]))}
        out[q] = s
    return out


def _selection(rows, picked):
    """What choosing the subbands by their own values does: the mean over the picked hours of ln(D(1 km)/truth) minus the mean
    of the same condition's hours, picked or not, fitted with the same number of subbands; with its standard error."""
    d = []
    for r, k in picked:
        e = _errors(r, k)
        same = [_errors(x, k) for x in rows if x['ic'] == r['ic']]
        same = [x['D1km_60MHz'][0] for x in same if x is not None]
        if e is not None and len(same) > 1:
            d.append(e['D1km_60MHz'][0] - float(np.mean(same)))
    return {'hours': len(d), 'mean_shift_ln_D1km': float(np.mean(d)) if d else float('nan'),
            'standard_error': float(np.std(d, ddof=1) / math.sqrt(len(d))) if len(d) > 1 else float('nan')}


def _exceeds(s, ref, standard_errors):
    """The limits a set of refits exceeds, by more than so many of the tested value's standard errors: ['beta: coverage', ...]."""
    out = [] if s['with_a_value'] >= HOURS_LIMIT else ['hours']
    for q in QUANTITIES if s['with_a_value'] else ():
        v, w = s[q]['against_screen_plus_noise'], ref[q]['against_screen_plus_noise']
        if abs(v['bias_median']) - standard_errors * v['bias_standard_error'] >= BIAS_LIMIT * s[q]['quoted_error_median']:
            out.append(q + ': bias')
        a, b = v['coverage_widened'], w['coverage_widened']
        error = math.sqrt(a * (1 - a) / s['with_a_value'] + b * (1 - b) / ref['with_a_value'])
        if b - a - standard_errors * error > COVERAGE_LIMIT:
            out.append(q + ': coverage')
    return out


def _fewest(exceeded, full):
    """The smallest number of subbands from which on no limit is exceeded; None when even one subband less than all fails."""
    least = full
    while least - 1 in exceeded and not exceeded[least - 1]:
        least -= 1
    return least if least < full else None


def _outcomes(rows):
    """How the hours of a set end, in fractions."""
    n = len(rows)
    kinds = {'fit above 40 MHz admitted': [r for r in rows if r['a40_admitted']],
             'refit reported': [r for r in rows if r['admitted']],
             'refit refused by the alpha test or the gate': [r for r in rows if r['case'] == ds.CENSORED and not r['admitted']],
             'data problem': [r for r in rows if r['case'] == ds.DATA_PROBLEM],
             'refused for another reason (the alpha test alone, the gate)': [r for r in rows if r['case'] == ds.OTHER_REASON]}
    return dict({'hours': n}, **{k: len(v) / n if n else float('nan') for k, v in kinds.items()})


def _noise_at_1km(rows, kind):
    """The fitted floor comes from the short baselines, D(1 km) from the long ones.  The noise the ten-subband fits really have at
    1 km over the floor they fit (hours in which it is a tenth of D(1 km) or more), and what the alpha test would say if each
    subband's floor were multiplied by that number: a measurement for a later decision, applied nowhere."""
    rows = [r for r in rows if CONDITIONS[r['ic']]['noise'] == kind]
    fits = [r['fits'][str(len(BANDS))] for r in rows]
    x = [f['noise_at_1km'] / f['floor'] for f in fits if f['floor'] and f['noise_at_1km'] > 0.1 * f['D_true']]
    if not x:
        return {'fits': 0}
    ratio = float(np.median(x))
    cens = [r for r in rows if r['case'] == ds.CENSORED]

    def alpha(r):
        e = np.array(r['D1km_by_subband'], float)[:r['n']] - ratio * np.array(r['floor_by_subband'], float)[:r['n']]
        return float(np.polyfit(np.log(r['freq_hz'][:r['n']]), np.log(e), 1)[0]) if np.all(e > 0) else float('nan')
    ok = [abs(alpha(r) - ds.ALPHA_EXPECTED) <= ds.ALPHA_TOLERANCE for r in cens]
    return {'fits': len(x), 'noise_over_fitted_floor_median': ratio,
            'noise_over_fitted_floor_16_84': [float(np.percentile(x, p)) for p in (16, 84)],
            'censored_hours': len(cens), 'alpha_median': float(np.median([r['alpha'] for r in cens])) if cens else float('nan'),
            'two_sided_alpha_test_passed': float(np.mean([abs(r['alpha'] - ds.ALPHA_EXPECTED) <= ds.ALPHA_TOLERANCE
                                                          for r in cens])) if cens else float('nan'),
            'two_sided_alpha_test_passed_with_that_noise': float(np.mean(ok)) if ok else float('nan')}


def _by_noise_pattern(rows, least):
    """The refits the step reports (from ``least`` subbands on) apart for each spread of the noise over the antennas
    (OUTER_VARIANCE), and within it for each level of the highest subband's floor: against the screen alone the two spreads give
    very different answers, and an average over both describes neither.  With three medians that a real refit has too, which
    say how far these figures can stand for real hours (diffractive_scale.CENSORED_CALIBRATION_FOUND quotes the real ones)."""
    out = {}
    for kind in OUTER_VARIANCE:
        mine = [r for r in rows if CONDITIONS[r['ic']]['noise'] == kind]
        refits = [(r, r['n']) for r in mine if r['case'] == ds.CENSORED and r['admitted'] and r['n'] >= least]
        if not refits:
            continue
        of_joint = []
        for r, k in refits:                          # ln(median over the subbands of their own D(1 km) at 60 MHz / the joint fit's)
            own = np.array(r['D1km_by_subband'][:k], float) * (np.array(r['freq_hz'][:k]) / ds.REFERENCE_FREQ_HZ) ** 2
            of_joint.append(float(np.median(np.log(own)) - math.log(r['fits'][str(k)]['D'])))
        out[kind] = {
            'refits': _stat(refits),
            'refits_by_top_floor_60MHz_rad2': {f'{v:g}': _stat([(r, k) for r, k in refits if CONDITIONS[r['ic']]['top_floor_rad2'] == v])
                                               for v in TOP_FLOORS_RAD2},
            'all_ten_subbands': _stat([(r, len(BANDS)) for r in mine if r['a40_admitted']]),
            'to_compare_with_real_refits': {
                'ln_median_subband_D1km_over_joint_D1km': float(np.median(of_joint)),
                'floor_over_D1km': float(np.median([r['fits'][str(k)]['floor'] / r['fits'][str(k)]['D'] for r, k in refits])),
                'raw_jackknife_error_over_D1km': float(np.median([_errors(r, k)['D1km_60MHz'][2] for r, k in refits]))}}
    return out


def summarize(rows):
    """The result: per number of subbands kept, the refits the step reports, the same before the alpha test and the gate, and
    every hour fitted with that many; the criterion's answer; and how the hours end, by kind of noise and ratio."""
    ks = range(FEWEST, len(BANDS) + 1)
    full = len(BANDS)
    picked = {k: [(r, k) for r in rows if r['case'] == ds.CENSORED and r['n'] == k] for k in ks if k < full}
    good = {k: [(r, k) for r, _ in v if r['admitted']] for k, v in picked.items()}
    ref = _stat([(r, full) for r in rows if r['a40_admitted']])
    by_k, written, amended = {}, {}, {}
    for k in good:
        s = _stat(good[k])
        a = np.array([r['alpha'] for r, _ in picked[k]], float)
        alpha = {'hours': len(a)}
        if len(a):
            alpha.update(percentiles_5_50_95=[float(np.percentile(a, p)) for p in (5, 50, 95)],
                         slower_than_the_test_allows=float(np.mean(a > ds.ALPHA_EXPECTED + ds.ALPHA_TOLERANCE)),
                         faster_than_the_test_allows=float(np.mean(a < ds.ALPHA_EXPECTED - ds.ALPHA_TOLERANCE)))
        by_k[str(k)] = {'alpha': alpha, 'reported': s, 'before_the_alpha_test': _stat(picked[k]),
                        'selection_effect': _selection(rows, good[k]),
                        'every_hour_fitted_with_this_many': _stat([(r, k) for r in rows])}
        written[k], amended[k] = _exceeds(s, ref, 0.0), _exceeds(s, ref, 1.0)
    outcomes = {}
    for kind in OUTER_VARIANCE:
        for q in RATIOS:
            v = [r for r in rows if CONDITIONS[r['ic']]['noise'] == kind and CONDITIONS[r['ic']]['ratio'] == q]
            if v:
                outcomes[f'{kind}, D(1 km) = {q:g} x the highest floor'] = _outcomes(v)
    return dict(reference=ref, by_number_of_subbands=by_k, outcomes=outcomes,
                by_noise_pattern=_by_noise_pattern(rows, _fewest(written, full) or full),
                limits_exceeded_as_first_written={str(k): v for k, v in written.items()},
                limits_exceeded_with_standard_errors={str(k): v for k, v in amended.items()},
                minimum_as_first_written=_fewest(written, full), minimum_with_standard_errors=_fewest(amended, full), noise_at_1km={k: _noise_at_1km(rows, k) for k in OUTER_VARIANCE})


def calibrate(n, workers, out_path, raw_path=None, from_raw=(), raw_commit=None):
    """n synthetic hours per condition (or the rows of earlier runs, from_raw, computed by the code of raw_commit), summarized
    into the result file."""
    ds.no_hugepage_madvise()
    J.layout()
    t0 = time.time()
    rows = []
    if from_raw:
        for p in from_raw:
            with open(p) as f:
                rows += [json.loads(x) for x in f if x.endswith('}\n')]
    else:
        from concurrent.futures import ProcessPoolExecutor
        jobs = [(ic, i) for i in range(n) for ic in range(len(CONDITIONS))]
        with ProcessPoolExecutor(max_workers=workers) as ex:
            f = open(raw_path, 'w') if raw_path else None
            for m, o in enumerate(ex.map(one, jobs, chunksize=2)):
                rows.append(json.loads(json.dumps(o, default=float)))
                if f:
                    f.write(json.dumps(o, default=float) + '\n')
                if m % 100 == 99:
                    print(f'{m + 1} of {len(jobs)} hours, {time.time() - t0:.0f} s', flush=True)
            if f:
                f.close()
    seen = {(r['ic'], r['i']) for r in rows}
    if len(seen) != len(rows):
        raise SystemExit(f'{len(rows) - len(seen)} synthetic hours occur twice in the input')
    s = summarize(rows)
    result = {
        'calibration': f'diffractive-scale refit of censored hours, synthetic von Karman screens, {time.strftime("%Y-%m-%d", time.gmtime())}',
        'created_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), 'script': 'tests/' + os.path.basename(__file__),
        'code_commit': J._git_head(), 'hours_computed_by_commit': raw_commit if from_raw else J._git_head(), 'step_version': ds.STEP_VERSION, 'definition': DEFINITION, 'not_covered': NOT_COVERED,
        'criterion': {'bias_over_quoted_error_below': BIAS_LIMIT, 'coverage_below_the_reference_by_at_most': COVERAGE_LIMIT,
                      'hours_with_a_value_at_least': HOURS_LIMIT, 'second_form': AMENDED},
        'minimum_subbands': s['minimum_as_first_written'], 'minimum_with_standard_errors': s['minimum_with_standard_errors'],
        'grid': {'noise': {k: {'variance_outside_the_core': v} for k, v in OUTER_VARIANCE.items()}, 'core_radius_m': CORE_RADIUS_M,
                 'top_floor_60MHz_rad2': TOP_FLOORS_RAD2, 'D1km_over_top_floor': RATIOS, 'D1km_max_rad2': D1KM_MAX_RAD2,
                 'floor_over_top_floor_by_subband': FLOOR_SHAPE, 'floor_scatter_ln': FLOOR_SCATTER_LN,
                 'antenna_scatter_ln': ANTENNA_SCATTER_LN, 'correlated_share_of_the_noise': CORRELATED_SHARE,
                 'correlation_snapshots': CORRELATION_SNAPSHOTS, 'screens': SCREENS, 'unsolved_fraction': J.UNSOLVED_FRACTION,
                 'conditions': len(CONDITIONS), 'hours': len(rows)},
        'results': s}
    text = json.dumps(result, indent=1, default=float) + '\n'
    with open(out_path, 'w') as f:
        f.write(text)
    show(s)
    print(f'result {out_path} sha256 {hashlib.sha256(text.encode()).hexdigest()}')
    return result


def show(s):
    """The summary in lines: per set of fits the bias (in ln for D(1 km) and r_diff), the median quoted error and the coverage."""
    def line(name, e):
        if not e['with_a_value']:
            return f'{name}: no value in {e["hours"]} hours'
        t = f'{name}: {e["with_a_value"]} of {e["hours"]} hours with a value, noise share of D(1 km) {e["noise_share_of_D1km_median"]:.0%}'
        for q in list(QUANTITIES) + ['D1km_minus_floor']:
            for a in ('against_screen_plus_noise', 'against_screen_alone'):
                if a in e[q]:
                    v = e[q][a]
                    t += (f'\n      {q} {a.replace("_", " ")}: bias {v["bias_median"]:+.3f} = {v["bias_over_quoted_error"]:+.2f} of the '
                          f'quoted error {e[q]["quoted_error_median"]:.3f}, coverage raw {v["coverage_raw"]:.2f}, '
                          f'quoted {v["coverage_widened"]:.2f}')
        return t
    print(line('fit above 40 MHz admitted with all ten subbands', s['reference']))
    for k, v in s['by_number_of_subbands'].items():
        print(f'--- {k} subbands: limits exceeded as first written: {s["limits_exceeded_as_first_written"][k]}; with standard errors: {s["limits_exceeded_with_standard_errors"][k]}')
        print('  alpha: ' + json.dumps(v['alpha']))
        print('  ' + line('refits reported', v['reported']))
        print('  ' + line('every hour, fitted with this many', v['every_hour_fitted_with_this_many']))
        e = v['selection_effect']
        print(f'  picking the subbands by their own values shifts ln D(1 km) by {e["mean_shift_ln_D1km"]:+.3f} +/- {e["standard_error"]:.3f} '
              f'({e["hours"]} hours)')
    for k, v in s['by_noise_pattern'].items():
        print(f'--- {k}: medians to compare with real refits: ' + json.dumps(v['to_compare_with_real_refits']))
        print('  ' + line('refits reported', v['refits']))
        for f, e in v['refits_by_top_floor_60MHz_rad2'].items():
            print('  ' + line(f'refits reported, highest floor {f} rad^2 at 60 MHz', e))
        print('  ' + line('fit with all ten subbands', v['all_ten_subbands']))
    for k, v in s['outcomes'].items():
        print(f'{k}: ' + ', '.join(f'{a} {b:.2f}' if a != 'hours' else f'{b} hours' for a, b in v.items()))
    for k, v in s['noise_at_1km'].items():
        print(f'noise at 1 km over the fitted floor, {k}: ' + json.dumps(v))
    print('fewest subbands by the criterion as first written:', s['minimum_as_first_written'], '; with standard errors:', s['minimum_with_standard_errors'])


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--realizations', type=int, default=60, help='synthetic hours per condition')
    ap.add_argument('--workers', type=int, default=1)
    ap.add_argument('--out', required=True, help='the result JSON (tests/fixtures/diffractive_scale_censored_calibration.json)')
    ap.add_argument('--raw', help='every hour\'s values, one JSON line each (scratch; not part of the repository)')
    ap.add_argument('--from-raw', nargs='+', default=(), help='summarize the lines of earlier --raw files instead of computing hours')
    ap.add_argument('--raw-commit', help='the commit whose code computed those lines (recorded in the result)')
    a = ap.parse_args()
    try:
        calibrate(a.realizations, a.workers, a.out, a.raw, a.from_raw, a.raw_commit)
    finally:
        shutil.rmtree(T._SCRATCH, ignore_errors=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
