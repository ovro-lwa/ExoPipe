"""Each antenna's response relative to the core median, along the tracks of the bright sources, from the sky peel solutions
(design plan/designs/PEEL_QA_IN_V2_DESIGN_20261217.md section 4; Gregg 2026-12-22: "Measure beam tracks as each antenna's
amplitude relative to the core median, compared between sources, hours and nights.").  A measurement: it removes nothing and
gates nothing.

    python -m exopipe.phase1.beam_response reduce  <band>_<date>_<LST>_sky.npz [...]       --out DIR [--positions FILE]
    python -m exopipe.phase1.beam_response combine <reduced .npz or a folder of them> [...] --out DIR [--decisions CSV]

WHAT IS MEASURED.  The peel solves, toward each bright source and in every 10 s snapshot, one 2 x 2 gain matrix per antenna
and channel.  Its model holds the source alone, so the size of a gain is the antenna's own response toward the source, times
the error of the antenna's bandpass table (the same toward every source) and one factor per snapshot common to all antennas
(the source's flux error, scintillation, the solver's free overall terms).  The ratio to the median of the core antennas
removes the common factor; a difference within one night removes the antenna's own gain error.
TWO LIMITS, set by Gregg.  Nothing here is compared with a model of an antenna's reception pattern.  And no product calls
the result a reception pattern: sky emission missing from the peel model changes the gains too, and a separate test has to
tell the two apart first.  The products say "antenna response relative to the core median".

reduce, one band-hour -> one small file (method of the pilot of 2026-12-09, phase3/refactor_analysis/beam_assess_20261209):
- feed amplitudes: X = sqrt(|xx|^2 + |xy|^2), Y = sqrt(|yx|^2 + |yy|^2), the norms of the matrix rows.  The peel's sources are
  unpolarized, so the matrices are known only up to a unitary matrix common to all antennas; a row norm does not depend on it.
- an antenna without a solution holds exactly the identity matrix: it is missing (NaN), never 1.0.
- the median over the valid channels of the subband and of each of four blocks of 12 channels, at least half of them valid;
- per snapshot the natural log of the ratio to the median of the core antennas: those within CORE_RADIUS_M of the median
  antenna position that hold a solution in at least MIN_ANTENNA_FRACTION of the hour's snapshots (both lists are stored);
- medians in ten 6-minute bins of the LST hour, so that a bin holds the same azimuth and elevation on every night, with the
  scatter, the snapshots used, the solver's solved / accepted / converged fractions and the core median itself;
- the hour median per antenna and feed with two errors.  The formal error takes the scatter between channels and independent
  snapshots.  The second takes the measured scatter in time and its correlation: for a median of n snapshots the variance is
  (pi/2) s^2 / n times 1 + 2 sum_k (1 - k/n) c_k, with c_k the correlation of the SIGN of the residual at lag k (the signs
  decide a median's error), and more where the response drifts through the hour (median_error_with_trend).  On synthetic
  noise (tests/test_beam_response.py) it covers the truth for 0.67 of the antennas without correlation, 0.64 for a memory of
  10 snapshots and 0.60 for 33: noise that lasts a good part of an hour cannot be measured inside it, so where nights are
  combined the scatter between them is the error to use.
- neither error holds the uncertainty of the core median itself, which is common to all antennas of an hour.  Every product
  defines its errors in the entry 'errors' of its provenance (ERRORS).

combine, the reduced files of any nights -> one npz, one summary table, one plot.  A night is one UTC date.  Rows of four
kinds, each with a value per feed and antenna, the number of nights in it, and two errors: error_nights, the half-width of the
68.3 % interval of the mean from the scatter between nights (Student t, so that it holds for 2 or 3 nights; missing for one
night), and error_within, from the errors inside the nights alone, which is too small:
- response:           the response in 5 deg elevation bins, rising and setting apart.  It holds the antenna's gain error.
- elevation_change:   the response in an elevation bin minus that in the source's reference bin, in the same night.
- source_difference:  one source minus another, medians of the same LST hour.
- hour_difference:    the hour median of a source minus that of the hour before it, in the same night.
Each difference is taken in one night and set to a core median of zero, before nights are averaged.  WHICH NIGHTS ENTER A
VALUE is in COMBINATION_RULE, written into every product.  Nights that data_decisions.csv excludes are listed with their
status and enter no value.
A NIGHT AT ANOTHER LEVEL.  The ratio to the core median hides what happens to all antennas together, such as front ends that are
switched off.  So each row gives, per feed and night, the core median amplitude itself (core_level) and names the nights where
it is more than a factor CORE_LEVEL_FACTOR off the median of the other nights (nights_off_level).  This only marks: the nights
stay in the values.
The names of the three products carry the subbands, the LST hours and a digest of the inputs, so that other inputs never replace
them.  They are placed together, the npz last: where it exists, the set is complete.

Inputs that fail a content check are refused (exit code 3, a message, nothing written of them), and so is an output folder that
cannot be written; reading, content checks, antenna positions and placement are those of exopipe.phase1.diffractive_scale.
"""
import argparse
import collections
import glob
import io
import itertools
import json
import os
import sys
import warnings

import numpy as np

from exopipe.phase1 import diffractive_scale as ds

STEP_VERSION = 'beam_response 1.0 (2026-12-22)'
REDUCED_SCHEMA = 1
COMBINED_SCHEMA = 1
REFUSED_EXIT_CODE = ds.REFUSED_EXIT_CODE

# the pilot's choices (REPORT.md section 4.1 of beam_assess_20261209)
CORE_RADIUS_M = 150.0                # core antennas: within this distance of the median antenna position (240 of 352)
OUTER_RADIUS_M = 300.0               # outer antennas of the summary table: at or beyond this distance (99 of 352)
MIN_ELEVATION_DEG = 10.0             # snapshots with the source below this are not used
MIN_CHANNEL_FRACTION = 0.5           # an amplitude needs this fraction of its channels valid (24 of 48, 6 of 12)
MIN_ANTENNA_FRACTION = 0.9           # an antenna enters an hour with a solution in this fraction of the used snapshots
MIN_HOUR_SNAPSHOTS = 60              # a source needs this many used snapshots in the hour (10 minutes)
MIN_CORE_ANTENNAS = 30
# choices of this module
N_BINS = 10                          # 6-minute bins of the LST hour
MIN_BIN_SNAPSHOTS = 18               # a bin's median needs half of its 36 snapshots
N_CHANNEL_BLOCKS = 4                 # 12 channels of 95.7 kHz, 1.15 MHz each
CORRELATION_FLOOR = 0.02             # the correlation in time is summed up to the lag where its mean over antennas falls below
CORRELATION_PASSES = 2               # restore_correlation
ELEVATION_STEP_DEG = 5.0
MAX_ELEVATION_MISMATCH_DEG = 0.3     # the file's elevation against the one computed from SOURCES, to find a wrong source or time.
#   The peel measures elevation from the snapshots' phase center, which lies 0.19 deg from the zenith (the Earth's radius in
#   place of the vertical), so up to 0.21 deg is normal; the products give the elevation above the true horizon.
MIN_GROUP_ANTENNAS = 10              # the summary table gives no scatter over fewer antennas
CORE_LEVEL_FACTOR = 1.5              # a night whose core median amplitude is further off the other nights' is marked
SETTINGS = ('CORE_RADIUS_M', 'OUTER_RADIUS_M', 'MIN_ELEVATION_DEG', 'MIN_CHANNEL_FRACTION', 'MIN_ANTENNA_FRACTION',
            'MIN_HOUR_SNAPSHOTS', 'MIN_CORE_ANTENNAS', 'N_BINS', 'MIN_BIN_SNAPSHOTS', 'N_CHANNEL_BLOCKS',
            'CORRELATION_FLOOR', 'CORRELATION_PASSES', 'ELEVATION_STEP_DEG', 'MAX_ELEVATION_MISMATCH_DEG', 'MIN_GROUP_ANTENNAS')

FEEDS = ('X', 'Y')
MEDIAN_ERROR = np.sqrt(np.pi / 2.0)  # the error of a median over that of a mean, for normal noise
MAD_TO_SIGMA = 1.4826

# J2000 positions (deg) of the peel's sky model sources_7src_tauA.json, Cyg A and Cas A flux-weighted over their components.
# Azimuth and elevation come from them; reduce compares the elevation with the peel file's own.
SOURCES = {'Cyg A': (299.87192, 40.73456), 'Cas A': (350.83458, 58.83750), 'Tau A': (83.63308, 22.01450),
           'Vir A': (187.70592, 12.39111), 'Her A': (252.79750, 4.98889), 'Hya A': (139.52355, -12.09555),
           'Per B': (69.26823, 29.67051)}

TARGETS = {'reduced': 'antrespReduced', 'combined': 'antrespCombined', 'summary': 'antrespSummary', 'plot': 'antrespPlot'}
NAME_FIELDS = {'target': 'the product; combined products add the subbands and LST hours in use (first to last, x their number) '
                         'and the first 8 digits of input_digest',
               'scope': 'the subband of a reduced band-hour; Full for the combined products (all subbands of the inputs)',
               'stokes': 'I is the value the grammar requires: the X and Y feeds are kept apart inside',
               'cadence': 'snap for the reduced band-hour; deep for the combined products',
               'taper': 'NoTaper: no taper applied', 'robust': 'Robust+0.0 is a value the grammar requires: no imaging',
               'N': 'combined products: the number of nights that enter them'}
QUANTITY = ('antenna response relative to the core median: natural log of the feed amplitude over the median of the core '
            'antennas (0.01 is 1.0 %, -0.35 is -30 %)')

COMBINATION_RULE = {
    'bandpass table':
        'An error of the table multiplies an antenna\'s gains toward every source and in every hour that used the table, so it '
        'cancels in a difference taken within one night: elevation_change, source_difference and hour_difference average '
        'nights with different tables.  An hour_difference or elevation_change is formed only between data that used the same '
        'table.  It does not cancel in a single response: rows of kind response average only nights with the same table.  '
        'The XY-phase table needs no rule: it holds phases, and the feed amplitudes contain none.',
    'peel settings and sky model (and the RFI model)':
        'A change of these can alter each source\'s gains by its own amount and with the hour, so no difference is sure to '
        'cancel it: nights with different peel settings or sky models are never averaged.  Each set of settings is a '
        'settings_group with its own rows.  Two things do not count as a change: save_solutions, which only says what is '
        'written to disk, and an option that is off in one night and not named in another (an earlier version of the peel).',
    'core median':
        'Each difference is set to a median of zero over the core antennas that hold it, because the median of a sum is not the '
        'sum of medians: without this the gain errors would leave a constant common to all antennas.'}
KINDS = {
    'response': 'response in an elevation bin; holds the antenna\'s direction-independent gain error',
    'elevation_change': 'response in an elevation bin minus that in the reference elevation bin of the source, same night',
    'source_difference': 'hour median of source minus that of source_2, same LST hour and night',
    'hour_difference': 'hour median in LST hour lst minus that in the hour before it, lst_2, same source and night',
    'hour_response': 'hour medians of one source (summary table only): nights are compared, not averaged'}

# what each error is, written into the products.  The shares are those tests/test_beam_response.py measures; 68 % is expected of a
# one-sigma error.
_CORE_MEDIAN_ERROR = ('all errors are in natural log, and none holds the uncertainty of the core median, which is common to all '
                      'antennas of an hour')
ERRORS = {
    'reduced': {
        'hour_error': 'one-sigma error of hour_response from the measured scatter in time and its correlation.  In synthetic '
                      'noise it covers the truth for 67 % of the antennas without correlation in time, 64 % with a memory of 10 '
                      'snapshots and 60 % with 33',
        'response_error': 'the same for one 6-minute bin of the subband: 65 to 66 % in the same three cases',
        'hour_error_formal': 'NOT the uncertainty of hour_response: only the scatter between the channels of a snapshot, as if all '
                             'channels and snapshots were independent.  It covers the truth for only 35 %, 16 % and 10 % of the '
                             'antennas in the same three cases.  Use hour_error',
        'note': _CORE_MEDIAN_ERROR},
    'combined': {
        'error_nights': 'half-width of the 68.3 % interval of the mean over nights: the standard deviation between the nights over '
                        'the square root of their number, times the Student t factor for that number (1.84 for 2 nights, 1.32 '
                        'for 3).  Missing (NaN) for one night.  This is the error to use',
        'error_within': 'the errors inside the nights (hour_error, or response_error) in quadrature, over the number of nights.  '
                        'Too small, because it knows nothing of a change from night to night: where a synthetic response changes by '
                        '0.5 % from night to night it covers the truth for 44 % of the antennas, error_nights for 66 %',
        'error_nights_median, error_within_median': 'the medians of the two over the antennas of the group',
        'repeatability_expected_from_errors_within': 'the median over antennas of the error of the difference between two nights, '
                                                     'from the errors inside the nights: too small for the same reason',
        'note': _CORE_MEDIAN_ERROR}}


def _refuse(msg):
    raise ds.DiffScaleRefusal(msg)


def _code():
    return dict(ds._code_version(), step_version=STEP_VERSION)


def _settings():
    return {n: globals()[n] for n in SETTINGS}


def _span(names, unit):
    """Of a set of names: '55MHz' for one name, '18to82MHzx15' for the first to the last of 15."""
    v = sorted(n[:-len(unit)] for n in names)
    return v[0] + unit if len(v) == 1 else f'{v[0]}to{v[-1]}{unit}x{len(v)}'


def product_name(kind, scope='Full', lst=None, epoch=None, ext='.npz', dates=None, inputs=None):
    """The product's name from products.build_name (NAME_FIELDS says what the fields mean here), checked by a round trip
    through products.parse_name.  Combined products carry their first and last night, the number of nights and ``inputs``: the
    subbands, the LST hours and the digest of the inputs."""
    from exopipe.common import products
    kw = dict(scope=scope, stokes='I', cadence='snap' if kind == 'reduced' else 'deep', taper='NoTaper', robust=0.0,
              target='-'.join([TARGETS[kind]] + list(inputs or ())), ext=ext)
    if dates:
        kw.update(lst='allsky', date_start=min(dates), date_end=max(dates), n_epochs=len(set(dates)))
    else:
        kw.update(lst=lst, epoch=epoch)
    name = products.build_name(**kw)
    if products.build_name(**dict(products.parse_name(name[:-len(ext)] + '.fits'), ext=ext)) != name:
        _refuse(f'product name {name} does not round-trip through products.parse_name')
    return name


# =================================================================================================================================
# reduce
# =================================================================================================================================
def _median_last(x):
    """Median over the last axis, NaN = missing (numpy's nanmedian loops in Python over rows with NaN)."""
    s = np.sort(x, axis=-1)                                  # NaN sorts last
    n = np.isfinite(x).sum(axis=-1)
    lo = np.take_along_axis(s, np.maximum((n - 1) // 2, 0)[..., None], -1)[..., 0]
    hi = np.take_along_axis(s, np.minimum(n // 2, x.shape[-1] - 1)[..., None], -1)[..., 0]
    return np.where(n > 0, 0.5 * (lo + hi), np.nan)


def _mad(x):
    """1.4826 x the median absolute deviation over the last axis: the standard deviation for normal noise."""
    return MAD_TO_SIGMA * _median_last(np.abs(x - _median_last(x)[..., None]))


def feed_amplitudes(g):
    """(feed, antenna, snapshot, channel) amplitudes of one source's gains (Jones, antenna, channel, snapshot): the row norms of
    the 2 x 2 matrices; NaN where a value is not finite or the matrix is exactly the identity (no solution)."""
    ok = np.isfinite(g).all(axis=0) & ~((g[0] == 1) & (g[1] == 0) & (g[2] == 0) & (g[3] == 1))
    p = g.real ** 2 + g.imag ** 2
    amp = np.sqrt(np.stack([p[0] + p[1], p[2] + p[3]]))
    amp[:, ~ok | (amp <= 0).any(axis=0)] = np.nan
    return np.moveaxis(amp, 2, 3)


def _channel_median(amp):
    """Median over the channels where at least MIN_CHANNEL_FRACTION of them are valid."""
    m = _median_last(amp)
    m[np.isfinite(amp).sum(axis=-1) < MIN_CHANNEL_FRACTION * amp.shape[-1]] = np.nan
    return m


def sign_correlation(res, step, max_lag):
    """(antenna, lag 1..max_lag) correlation of the sign of the residuals ``res`` (antenna, snapshot; NaN = missing), at whole
    lags of the snapshot spacing; ``step``: each snapshot's place on that grid."""
    n = int(step.max()) + 1
    s = np.zeros((res.shape[0], n))
    s[:, step] = np.nan_to_num(np.sign(res))
    c = np.zeros((res.shape[0], max_lag))
    for k in range(1, min(max_lag, n - 1) + 1):
        both = s[:, k:] * s[:, :-k]
        c[:, k - 1] = both.sum(axis=1) / np.maximum((both != 0).sum(axis=1), 1)
    return c


def _variance_factor(c, n):
    """1 + 2 sum_k (1 - k/n) c_k per antenna, at least 1: the variance of a median of n correlated snapshots over that of n
    independent ones."""
    k = np.arange(1, c.shape[-1] + 1)
    return np.maximum(1.0 + 2.0 * (c * np.maximum(1.0 - k / n, 0.0)).sum(axis=-1), 1.0)


def restore_correlation(c, n):
    """The correlations ``c`` (antenna, lag) up to the lag where their mean over the antennas falls below CORRELATION_FLOOR, and
    the share of the noise variance that the straight line took out.  Removing a line from n correlated snapshots takes out about
    2 F / n of the variance (F: the sum in _variance_factor) and lowers every correlation by as much, so both are put back; F
    grows with them, so this is repeated CORRELATION_PASSES times (to convergence it would run away for a memory of the noise
    that is a good part of the hour)."""
    mean, lost = c.mean(axis=0), 0.0
    for i in range(CORRELATION_PASSES + 1):
        full = mean * (1.0 - lost) + lost
        low = np.flatnonzero(full < CORRELATION_FLOOR)
        lags = int(low[0]) if len(low) else len(full)
        if i < CORRELATION_PASSES:
            lost = min(2.0 * float(_variance_factor(full[:lags], n)) / n, 0.5)
    return c[:, :lags] * (1.0 - lost) + lost, lost


def median_error_with_trend(scatter, offset, step, c):
    """The error of the median of snapshots that follow a line in time.  ``offset`` (antenna, snapshot; NaN = missing): the line
    minus its value at the median, over ``scatter``.  Where the line is far from the median, a snapshot's sign is certain and it
    says little about the median: snapshot i weighs w_i = exp(-offset_i^2 / 2).  Without a line this is
    1.2533 scatter sqrt(_variance_factor / n)."""
    from scipy.special import ndtr
    ok = np.isfinite(offset)
    a = np.where(ok, offset, 0.0)
    w = np.zeros((len(a), int(step.max()) + 1))
    w[:, step] = np.where(ok, np.exp(-a ** 2 / 2.0), 0.0)
    single = 2.0 * np.pi * np.where(ok, ndtr(a) * ndtr(-a), 0.0).sum(axis=1)
    pairs = np.pi * sum(c[:, k - 1] * (w[:, k:] * w[:, :-k]).sum(axis=1) for k in range(1, c.shape[1] + 1))
    with np.errstate(invalid='ignore', divide='ignore'):
        return scatter * np.sqrt(np.maximum(single + pairs, single)) / w.sum(axis=1)


def time_statistics(rho, t):
    """Of the relative response ``rho`` (antenna, snapshot) at times ``t`` (s): the median, the snapshots used, the scatter about
    a straight line in time, and the errors of the median of the hour and of n snapshots of a bin, both with the correlation
    in time (module docstring)."""
    ok = np.isfinite(rho)
    n = ok.sum(axis=1)
    x = (t - t.mean()) / 3600.0
    w = np.where(ok, 1.0, 0.0) / np.maximum(n, 1)[:, None]
    r = np.where(ok, rho, 0.0)
    xm = (w * x).sum(axis=1)[:, None]
    dx = np.where(ok, x - xm, 0.0)
    slope = (dx * r).sum(axis=1) / np.maximum((dx ** 2).sum(axis=1), 1e-30)
    res = rho - (w * r).sum(axis=1)[:, None] - slope[:, None] * (x - xm)
    res = res - _median_last(res)[:, None]
    scatter = _mad(res)
    step = np.rint((t - t[0]) / np.median(np.diff(t))).astype(int)
    use = n > 0
    c, lost = np.zeros((len(rho), 0)), 0.0
    if use.any():
        found, lost = restore_correlation(sign_correlation(res[use], step, len(t) // 2), float(np.median(n[use])))
        c = np.zeros((len(rho), found.shape[1]))
        c[use] = found
    full = scatter / np.sqrt(1.0 - lost)
    median = _median_last(rho)
    with np.errstate(invalid='ignore', divide='ignore'):
        offset = (rho - res - median[:, None]) / full[:, None]
    hour = median_error_with_trend(full, offset, step, c)

    def of_bin(nb):                                          # nb: (antenna, bin) snapshots per bin; the line is flat over a bin
        out = np.full(nb.shape, np.nan)
        for j in range(nb.shape[1]):
            m = use & (nb[:, j] > 0)
            out[m, j] = MEDIAN_ERROR * full[m] * np.sqrt(_variance_factor(c[m], nb[m, j][:, None]) / nb[m, j])
        return out
    return {'median': median, 'n': n, 'scatter': scatter, 'error': hour, 'of_bin': of_bin}


def lst_bins(t_mjd_s, lst, date, where):
    """The 6-minute bin (0-9) of the LST hour of each snapshot, and the times of the bin centers (MJD s).  Snapshots just outside
    the hour go to its first or last bin."""
    from exopipe.common import exclusions
    unix = np.asarray(t_mjd_s) - ds.MJD_UNIX_OFFSET_S
    hour = exclusions.SIDEREAL_HOUR_UTC_S
    start = min(exclusions.lst_hour_starts(lst, date), key=lambda s: abs(s + hour / 2 - np.median(unix)))
    if not 0 <= np.median(unix) - start <= hour:
        _refuse(f'{where}: the snapshots (median {ds._mjds_to_iso(np.median(t_mjd_s))}) are not in LST {lst} of {date}')
    return (np.clip(np.floor((unix - start) / (hour / N_BINS)).astype(int), 0, N_BINS - 1),
            start + ds.MJD_UNIX_OFFSET_S + (np.arange(N_BINS) + 0.5) * hour / N_BINS)


def azimuth_elevation(name, t_mjd_s):
    """Azimuth (east of north) and elevation (deg) of a source of SOURCES at the given times, with the observatory position and the
    pinned Earth-orientation table of core.astrometry (nothing is downloaded)."""
    import astropy.units as u
    from astropy.coordinates import AltAz, SkyCoord
    from astropy.time import Time
    from astropy.utils import iers
    from exopipe.common.pipeline_config import OVRO_LOC
    from exopipe.phase3.core import astrometry
    ra, dec = SOURCES[name]
    with iers.earth_orientation_table.set(astrometry.iers_table()[0]), iers.conf.set_temp('auto_download', False), \
            warnings.catch_warnings():
        warnings.filterwarnings('ignore', message='.*dubious year')      # as astrometry.elevation_exact_deg
        c = SkyCoord(ra * u.deg, dec * u.deg).transform_to(
            AltAz(obstime=Time(np.asarray(t_mjd_s) / 86400.0, format='mjd', scale='utc'), location=OVRO_LOC, pressure=0 * u.hPa))
    return c.az.deg, c.alt.deg


def measure(pf, enu):
    """The measurement of one opened peel file (diffractive_scale.read_peel_file) with the antennas' east/north/up positions:
    the arrays of the reduced product, and why a source has no values."""
    t, names = pf['times_mjd_seconds'], pf['source_names']
    S, _, A, C, T = pf['gains'].shape
    if C % N_CHANNEL_BLOCKS:
        _refuse(f'{pf["path"]}: {C} channels do not divide into {N_CHANNEL_BLOCKS} blocks')
    parts = [slice(None)] + [slice(i * C // N_CHANNEL_BLOCKS, (i + 1) * C // N_CHANNEL_BLOCKS) for i in range(N_CHANNEL_BLOCKS)]
    radius = np.hypot(*(enu[:, :2] - np.median(enu[:, :2], axis=0)).T)
    core = radius < CORE_RADIUS_M
    ib, t_bin = lst_bins(t, pf['lst'], pf['date'], pf['path'])

    def empty(*shape):
        return np.full(shape, np.nan, np.float32)
    P = len(parts)
    out = {'response': empty(S, 2, P, A, N_BINS), 'response_scatter': empty(S, 2, P, A, N_BINS),
           'response_error': empty(S, 2, A, N_BINS), 'n_snapshots': np.zeros((S, 2, P, A, N_BINS), np.uint8),
           'core_median_amplitude': empty(S, 2, P, N_BINS), 'core_median_scatter_ln': empty(S, 2, P, N_BINS),
           'solved_fraction': empty(S, N_BINS), 'accepted_fraction': empty(S, N_BINS), 'converged_fraction': empty(S, N_BINS),
           'n_used': np.zeros((S, N_BINS), np.int16), 'elevation_deg': empty(S, N_BINS), 'azimuth_deg': empty(S, N_BINS),
           'hour_response': empty(S, 2, A), 'hour_scatter': empty(S, 2, A), 'hour_error_formal': empty(S, 2, A),
           'hour_error': empty(S, 2, A), 'hour_n_snapshots': np.zeros((S, 2, A), np.int16),
           'hour_elevation_deg': empty(S), 'core_used': np.zeros((S, 2, A), bool)}
    reasons, mismatch = {}, 0.0
    for s, name in enumerate(names):
        if name not in SOURCES:
            reasons[name] = 'this step has no coordinates for it (SOURCES)'
            continue
        el = azimuth_elevation(name, t)[1]
        out['azimuth_deg'][s], out['elevation_deg'][s] = azimuth_elevation(name, t_bin)
        in_file = np.isfinite(pf['elevation_deg'][s])
        if in_file.any():
            mismatch = max(mismatch, np.abs(pf['elevation_deg'][s] - el)[in_file].max())
        if mismatch > MAX_ELEVATION_MISMATCH_DEG:
            _refuse(f'{pf["path"]}: {name} is {mismatch:.2f} deg from the elevation its coordinates and the snapshot times give')
        use = pf['solved'][s] & pf['accepted'][s] & (el >= MIN_ELEVATION_DEG)
        for b in np.unique(ib):
            i = ib == b
            for k, flag in (('solved_fraction', 'solved'), ('accepted_fraction', 'accepted'), ('converged_fraction', 'converged')):
                out[k][s, b] = pf[flag][s, i].mean()
            out['n_used'][s, b] = use[i].sum()
        if use.sum() < MIN_HOUR_SNAPSHOTS:
            reasons[name] = (f'solved, accepted and above {MIN_ELEVATION_DEG:g} deg in {int(use.sum())} snapshots, fewer than '
                             f'{MIN_HOUR_SNAPSHOTS}')
            continue
        out['hour_elevation_deg'][s] = np.median(el[use])
        amp_all = feed_amplitudes(pf['gains'][s][..., use])
        tu, bu = t[use], ib[use]
        for f in range(2):
            lnA = np.log(_channel_median(amp_all[f]))
            present = np.isfinite(lnA).mean(axis=1) >= MIN_ANTENNA_FRACTION
            ref = core & present
            if ref.sum() < MIN_CORE_ANTENNAS:
                reasons[name] = f'{int(ref.sum())} core antennas with a solution, fewer than {MIN_CORE_ANTENNAS}'
                continue
            out['core_used'][s, f] = ref
            for p, part in enumerate(parts):
                lnP = lnA if p == 0 else np.log(_channel_median(amp_all[f][..., part]))
                lnM = _median_last(lnP[ref].T)
                rho = np.where(present[:, None], lnP - lnM, np.nan)
                for b in range(N_BINS):
                    x = rho[:, bu == b]
                    if x.shape[1] < MIN_BIN_SNAPSHOTS:
                        continue
                    n = np.isfinite(x).sum(axis=1)
                    enough = n >= MIN_BIN_SNAPSHOTS
                    out['n_snapshots'][s, f, p, :, b] = n
                    out['response'][s, f, p, enough, b] = _median_last(x[enough])
                    out['response_scatter'][s, f, p, enough, b] = _mad(x[enough])
                    out['core_median_amplitude'][s, f, p, b] = np.exp(_median_last(lnM[bu == b]))
                    out['core_median_scatter_ln'][s, f, p, b] = _mad(lnM[bu == b])
                if p == 0:
                    st = time_statistics(rho, tu)
                    nch = np.isfinite(amp_all[f]).sum(axis=-1)
                    with np.errstate(invalid='ignore', divide='ignore'):
                        one = MEDIAN_ERROR * _mad(amp_all[f]) / np.exp(lnA) / np.sqrt(nch)     # one snapshot's error
                    out['hour_response'][s, f] = st['median']
                    out['hour_scatter'][s, f] = st['scatter']
                    out['hour_n_snapshots'][s, f] = st['n']
                    out['hour_error'][s, f] = st['error']
                    out['hour_error_formal'][s, f] = np.where(
                        present, MEDIAN_ERROR * _median_last(one) / np.sqrt(np.maximum(st['n'], 1)), np.nan)
                    e = st['of_bin'](out['n_snapshots'][s, f, 0].astype(int))
                    out['response_error'][s, f] = np.where(np.isfinite(out['response'][s, f, 0]), e, np.nan)
    freqs = pf['frequencies_hz']
    out.update(channel_part_freq_hz=np.array([[freqs[p].min(), freqs[p].mean(), freqs[p].max()] for p in parts]),
               core_antennas=core, radius_m=radius, positions_enu_m=enu)
    return out, reasons, mismatch


def _sha_or_none(path):
    try:
        return ds._sha256(ds._read_bytes(path)) if path else None
    except OSError:
        return None


def comparability(meta):
    """What must be the same for two nights to be averaged (COMBINATION_RULE): the names the peel metadata gives, and the sha256
    of the two model files as they are now (the metadata records only their paths)."""
    return {'calibration': {'bandpass_table': meta.get('bp_table'), 'xy_table': meta.get('xy_table')},
            'settings': {'sky_model': meta.get('sky_model'), 'sky_model_sha256': _sha_or_none(meta.get('sky_model')),
                         'rfi_model': meta.get('rfi_model'), 'rfi_model_sha256': _sha_or_none(meta.get('rfi_model')),
                         'peel': meta.get('peel')}}


def reduce_opened(pf, out_dir, positions_file=None, positions_cache=None):
    """Reduce an already opened peel file (diffractive_scale.read_peel_file), so that a caller that also measures the diffractive
    scale reads each file once.  Nothing is written: returns (destination in out_dir, the product's npz bytes, summary)."""
    for k in ('bp_table', 'peel', 'sky_model'):
        if not pf['meta'].get(k):
            _refuse(f'{pf["path"]}: metadata_json names no {k}: the night could not be compared with another')
    key = positions_file or pf['meta']['bp_table']
    cache = {} if positions_cache is None else positions_cache
    if key not in cache:
        cache[key] = ds.resolve_positions(pf['meta'], positions_file)
    enu, pos_prov = ds.antenna_enu(cache[key], pf['antenna_indices'], pf['path'])
    out, reasons, mismatch = measure(pf, enu)
    t = pf['times_mjd_seconds']
    name = product_name('reduced', pf['band'], lst=pf['lst'], epoch=ds._epoch_token(t[0] - np.median(np.diff(t)) / 2.0))
    prov = {'product': 'antenna response relative to the core median, reduced band-hour', 'schema': REDUCED_SCHEMA,
            'quantity': QUANTITY, 'created_utc': ds._utcnow(), 'code': _code(), 'settings': _settings(), 'name_fields': NAME_FIELDS,
            'axes': {'response, response_scatter, n_snapshots': 'source, feed (X, Y), channel part (0: the subband, 1-4: its '
                                                               'blocks of channels), antenna, 6-minute bin',
                     'response_error': 'source, feed, antenna, bin (the subband; with the correlation in time)',
                     'core_median_amplitude, core_median_scatter_ln': 'source, feed, channel part, bin',
                     'azimuth_deg (east of north), elevation_deg': 'source, bin: at the center of the bin',
                     'solved_fraction, accepted_fraction, converged_fraction': 'source, bin: of all snapshots in the bin',
                     'hour_*, core_used': 'source, feed, antenna'},
            'errors': ERRORS['reduced'],
            'input': {k: pf[k] for k in ('path', 'sha256', 'size_bytes', 'band', 'date', 'lst')},
            'comparability': comparability(pf['meta']), 'peel_metadata': pf['meta'], 'antenna_positions': pos_prov,
            'sources_without_values': reasons, 'largest_elevation_mismatch_deg': round(float(mismatch), 4),
            'time_convention': 'the name carries the first snapshot (MS TIME, a midpoint) minus half the spacing'}
    arrays = dict(out, source_names=np.array(pf['source_names']), antenna_indices=pf['antenna_indices'], band=np.array(pf['band']),
                  date=np.array(pf['date']), lst=np.array(pf['lst']), time_range_mjd_seconds=np.array([t[0], t[-1]]),
                  provenance_json=np.array(json.dumps(prov, default=str)))
    dst = os.path.join(out_dir, name)
    raw = ds._npz_bytes(arrays, dst)
    return dst, raw, {'output': dst, 'input': pf['path'], 'bytes': len(raw), 'sources_without_values': reasons}


def reduce_file(path, out_dir, positions_file=None, positions_cache=None):
    """reduce_opened for a file on disk."""
    return reduce_opened(ds.read_peel_file(path), out_dir, positions_file, positions_cache)


# =================================================================================================================================
# combine
# =================================================================================================================================
REDUCED_KEYS = ('response', 'response_error', 'n_snapshots', 'core_median_amplitude', 'elevation_deg', 'azimuth_deg',
                'hour_response', 'hour_error', 'hour_elevation_deg', 'core_antennas', 'radius_m', 'antenna_indices', 'source_names',
                'band', 'date', 'lst', 'time_range_mjd_seconds', 'provenance_json')


def read_reduced(path):
    """The arrays combine needs from one reduced product, after its content checks."""
    raw = ds._read_bytes(path)
    try:
        with np.load(io.BytesIO(raw), allow_pickle=False) as z:
            d = {k: z[k] for k in REDUCED_KEYS}
        prov = json.loads(str(d.pop('provenance_json')))
    except Exception as e:
        _refuse(f'{path}: not a reduced product of this step ({e.__class__.__name__}: {e})')
    if prov.get('schema') != REDUCED_SCHEMA:
        _refuse(f'{path}: reduced schema {prov.get("schema")!r}, expected {REDUCED_SCHEMA}')
    S, A = len(d['source_names']), len(d['antenna_indices'])
    for k, shape in (('response', (S, 2, 1 + N_CHANNEL_BLOCKS, A, N_BINS)), ('response_error', (S, 2, A, N_BINS)),
                     ('hour_response', (S, 2, A)), ('hour_error', (S, 2, A)), ('core_antennas', (A,)),
                     ('core_median_amplitude', (S, 2, 1 + N_CHANNEL_BLOCKS, N_BINS))):
        if d[k].shape != shape:
            _refuse(f'{path}: {k} shape {d[k].shape}, expected {shape}')
    for k in ('response', 'n_snapshots', 'core_median_amplitude'):
        d[k] = d[k][:, :, 0].astype(float)                   # the subband
    d.update({k: str(d[k]) for k in ('band', 'date', 'lst')}, path=os.path.abspath(path), sha256=ds._sha256(raw),
             source_names=[str(x) for x in d['source_names']], comparability=prov['comparability'], prov_settings=prov['settings'])
    return d


def _canonical(o):
    return json.dumps(o, sort_keys=True, default=str)


def settings_key(comp):
    """Peel settings and models as one string: a model file counts by its content where that is known, else by its path (the same
    file is kept under several gsi folders).  save_solutions only says which solutions are written to disk.  An option that is off
    (0, false, empty) counts as absent: files of an earlier peel version do not name the options added since."""
    s = comp['settings']
    peel = {k: v for k, v in s['peel'].items() if v and k != 'save_solutions'}
    return _canonical({'sky_model': s['sky_model_sha256'] or s['sky_model'], 'rfi_model': s['rfi_model_sha256'] or s['rfi_model'],
                       'peel': peel})


# values and errors (feed, antenna), mean elevation and azimuth, and the core median amplitude (feed, 1; 2 in a difference)
Value = collections.namedtuple('Value', 'x e el az level')


def _difference(a, b, core):
    """a - b, set to a median of zero over the core antennas (COMBINATION_RULE, 'core median')."""
    d = a.x - b.x
    d = d - _median_last(d[:, core])[:, None]
    return Value(d, np.hypot(a.e, b.e), a.el, a.az, np.concatenate([a.level, b.level], axis=1))


def elevation_cells(d, s):
    """{(side, lower edge of the elevation bin): Value} of source s in one band-hour, its 6-minute bins averaged by the number of
    snapshots; the second part is their weight."""
    out = {}
    el = d['elevation_deg'][s]
    side = np.where(d['azimuth_deg'][s] < 180.0, 'rising', 'setting')          # east of the meridian a source rises
    lo = np.floor(el / ELEVATION_STEP_DEG) * ELEVATION_STEP_DEG
    with_value = np.isfinite(d['response'][s]).any(axis=(0, 1))
    for key in sorted({(side[b], float(lo[b])) for b in np.flatnonzero(with_value)}):
        b = np.flatnonzero(with_value & (side == key[0]) & (lo == key[1]))
        out[key] = [(d['response'][s][..., j], d['response_error'][s][..., j], d['n_snapshots'][s][..., j], el[j],
                     d['azimuth_deg'][s][j], d['core_median_amplitude'][s][:, j]) for j in b]
    return out


def _weighted(items):
    """One Value from the 6-minute bins of one night that fall in one elevation bin."""
    x, e, n = (np.array([i[k] for i in items]) for k in range(3))
    n = np.where(np.isfinite(x), n, 0.0)
    tot = n.sum(axis=0)
    with np.errstate(invalid='ignore', divide='ignore'):
        v = (np.nan_to_num(x) * n).sum(axis=0) / tot
        err = np.sqrt(((np.nan_to_num(e) * n) ** 2).sum(axis=0)) / tot
    az = np.radians([i[4] for i in items])
    az = float(np.degrees(np.arctan2(np.sin(az).mean(), np.cos(az).mean())) % 360.0)
    return Value(v, err, float(np.mean([i[3] for i in items])), az, _level(np.stack([i[5] for i in items], axis=-1)))


def _level(bins):
    """The core median amplitude (feed, 1) of an hour or an elevation bin: the median over its 6-minute bins."""
    return _median_last(bins)[:, None]


def core_level_marks(by_night, others=()):
    """Per feed, the core median amplitude of each night of a row (a difference has two: first / second) and the nights where one
    is more than a factor CORE_LEVEL_FACTOR off the median of the other nights'.  ``others``: the values of further nights that
    stand in other rows.  One night alone has nothing to be compared with, and the row says so.  Two nights that differ are both
    marked, because either may be the odd one, and among three nights one far off can mark the others too: core_level then shows
    which night it is."""
    nights = sorted(by_night)
    out = []
    for f in range(len(FEEDS)):
        x = np.array([v.level[f] for v in [by_night[n] for n in nights] + list(others)])
        text = ' '.join('/'.join(f'{v:.3g}' for v in row) for row in x[:len(nights)])
        if np.isfinite(x).all(axis=1).sum() < 2:
            out.append({'core_level': text, 'nights_off_level': 'not compared'})
            continue
        with np.errstate(invalid='ignore', divide='ignore'):
            r = np.array([x[i] / _median_last(np.delete(x, i, axis=0).T) for i in range(len(nights))])
        off = ((r > CORE_LEVEL_FACTOR) | (r < 1 / CORE_LEVEL_FACTOR)).any(axis=1)
        out.append({'core_level': text, 'nights_off_level': ' '.join(n for n, o in zip(nights, off) if o)})
    return out


def average_nights(values):
    """The mean over nights per feed and antenna, the number of nights, the half-width of the mean's 68.3 % interval from the
    scatter between the nights (Student t) and the error from the errors within the nights."""
    from scipy.stats import t as student
    x = np.array([v.x for v in values])
    e = np.array([v.e for v in values])
    ok = np.isfinite(x)
    n = ok.sum(axis=0)
    with np.errstate(invalid='ignore', divide='ignore'):
        mean = np.where(ok, x, 0.0).sum(axis=0) / n
        sd = np.sqrt((np.where(ok, x - mean, 0.0) ** 2).sum(axis=0) / (n - 1))
        within = np.sqrt((np.where(ok, e, 0.0) ** 2).sum(axis=0)) / n
    factor = np.array([np.nan, np.nan] + [student.ppf(0.841345, k - 1) / np.sqrt(k) for k in range(2, len(values) + 1)])
    return {'value': mean, 'error_nights': np.where(n >= 2, sd * factor[n], np.nan), 'error_within': within, 'n_nights': n}


def _group_statistics(by_night, average, group):
    """Of one row's nights and one group of antennas: the scatter between antennas, and between two nights the scatter over
    antennas of their difference (median over the pairs of nights) with what the errors within the nights lead one to expect.
    The largest pair is named too.  That does not single out a bad night: some pair is always the largest.  Nights at another
    level are found by core_level_marks."""
    rows = []
    for f, feed in enumerate(FEEDS):
        pairs = []
        for (na, a), (nb, b) in itertools.combinations(by_night.items(), 2):
            d = (a.x - b.x)[f, group]
            if np.isfinite(d).sum() >= MIN_GROUP_ANTENNAS:
                pairs.append((float(_mad(d)), float(_median_last(np.hypot(a.e, b.e)[f, group])), f'{na} {nb}'))
        x = average['value'][f, group]
        few = np.isfinite(x).sum() < MIN_GROUP_ANTENNAS
        rows.append({'feed': feed, 'n_antennas': int(np.isfinite(x).sum()), 'antenna_scatter': None if few else float(_mad(x)),
                     'error_nights_median': float(_median_last(average['error_nights'][f, group])),
                     'error_within_median': float(_median_last(average['error_within'][f, group])),
                     'n_night_pairs': len(pairs),
                     'repeatability': float(np.median([p[0] for p in pairs])) if pairs else None,
                     'repeatability_expected_from_errors_within': float(np.median([p[1] for p in pairs])) if pairs else None,
                     'repeatability_largest': max(pairs)[0] if pairs else None, 'nights_of_largest': max(pairs)[2] if pairs else None})
    return rows


INDEX = ('settings_group', 'bandpass_table', 'band', 'source', 'source_2', 'lst', 'lst_2', 'side', 'elevation_lo_deg',
         'elevation_hi_deg', 'elevation_deg', 'elevation_2_deg', 'azimuth_deg', 'nights')
SUMMARY_COLUMNS = ['kind'] + list(INDEX) + ['n_nights', 'antennas', 'feed', 'n_antennas', 'antenna_scatter', 'error_nights_median',
                                            'error_within_median', 'n_night_pairs', 'repeatability',
                                            'repeatability_expected_from_errors_within', 'repeatability_largest', 'nights_of_largest',
                                            'core_level', 'nights_off_level']


def _hour_values(d):
    return {n: Value(d['hour_response'][s].astype(float), d['hour_error'][s].astype(float), float(d['hour_elevation_deg'][s]),
                     np.nan, _level(d['core_median_amplitude'][s]))
            for s, n in enumerate(d['source_names']) if np.isfinite(d['hour_response'][s]).any()}


def collect(data, groups):
    """{(kind, index values): {night: Value}} of the band-hours in use: every single response and every difference, each taken in
    one night.  The index values are in the order of INDEX's first ten names.  Second result: the pairs of hours that gave no
    difference because the hours used different tables."""
    out = collections.defaultdict(dict)
    cells = collections.defaultdict(lambda: collections.defaultdict(list))
    skipped, by_night = [], collections.defaultdict(dict)
    for d in data:
        core, night = d['core_antennas'], d['date']
        g, table = groups[settings_key(d['comparability'])], d['comparability']['calibration']['bandpass_table']
        hv = _hour_values(d)
        for n, v in hv.items():
            out['hour_response', (g, '', d['band'], n, '', d['lst'], '', '', None, None)][night] = v
        for a, b in itertools.combinations(sorted(hv), 2):
            v = _difference(hv[a], hv[b], core)
            out['source_difference', (g, '', d['band'], a, b, d['lst'], '', '', None, None)][night] = v._replace(az=hv[b].el)
        for s, n in enumerate(d['source_names']):
            for cell, items in elevation_cells(d, s).items():
                cells[g, table, night, d['band'], n][cell] += items
        by_night[g, night, d['band']][d['lst']] = (d, hv, table)
    for (g, night, band), hours in by_night.items():
        for lst, (d, hv, table) in hours.items():
            before = hours.get(f'{(int(lst[:2]) - 1) % 24:02d}h')
            if before is None or not 0 < d['time_range_mjd_seconds'][0] - before[0]['time_range_mjd_seconds'][0] < 2 * 3600:
                continue
            if before[2] != table:
                skipped.append(f'{band} {night} LST {before[0]["lst"]} and {lst}: different bandpass tables')
                continue
            for n in set(hv) & set(before[1]):
                v = _difference(hv[n], before[1][n], d['core_antennas'])
                out['hour_difference', (g, '', band, n, '', lst, before[0]['lst'], '', None, None)][night] = \
                    v._replace(az=before[1][n].el)
    core = data[0]['core_antennas']
    cells = {k: {c: _weighted(i) for c, i in v.items()} for k, v in cells.items()}
    # the reference elevation bin of a source, one for all subbands: held by the most band-nights, then the highest
    count = collections.defaultdict(collections.Counter)
    for (g, _, _, _, n), c in cells.items():
        count[g, n].update(c.keys())
    reference = {k: max(c, key=lambda cell: (c[cell], cell[1], cell[0])) for k, c in count.items()}
    for (g, table, night, band, n), c in cells.items():
        ref = reference[g, n]
        for (side, lo), v in c.items():
            tail = (side, lo, lo + ELEVATION_STEP_DEG)
            out['response', (g, table, band, n, '', '', '') + tail][night] = v
            if ref in c and (side, lo) != ref:               # never twice in a night: two hours share at most one elevation bin
                out['elevation_change', (g, '', band, n, '', '', '') + tail][night] = _difference(v, c[ref], core)
    return out, skipped, reference


def combine(paths, out_dir, decisions=None):
    """Combine reduced band-hours; returns ({destination: bytes} of the three products, summary).  Nothing is written.  Refuses
    the whole set when a file fails its checks, holds a band-hour twice, or when no band-hour is in use."""
    data = [read_reduced(p) for p in paths]
    seen = {}
    for d in data:
        k = (d['date'], d['lst'], d['band'])
        if k in seen:
            _refuse(f'two reduced files hold {k[2]} of LST {k[1]} {k[0]}: {seen[k]} and {d["path"]}; give one')
        seen[k] = d['path']
        if not np.array_equal(d['antenna_indices'], data[0]['antenna_indices']):
            _refuse(f'{d["path"]}: other antennas than {data[0]["path"]}')
        if d['prov_settings'] != data[0]['prov_settings']:
            _refuse(f'{d["path"]}: reduced with other settings of this step than {data[0]["path"]}')
    cells = {(d['lst'], d['date']) for d in data}
    status = {c: ds.exclusion_status(c[0], c[1], sorted({d['band'] for d in data if (d['lst'], d['date']) == c}), decisions)
              for c in cells}
    for d in data:
        d['excluded'] = d['band'] in status[d['lst'], d['date']]['excluded_subbands']
    use = sorted((d for d in data if not d['excluded']), key=lambda d: (d['date'], d['time_range_mjd_seconds'][0], d['band']))
    if not use:
        _refuse(f'all {len(data)} band-hours are excluded (data_decisions.csv): nothing to combine')
    # the group numbers follow the dates: group 1 holds the first night
    groups = {k: i + 1 for i, k in enumerate(dict.fromkeys(settings_key(d['comparability']) for d in use))}
    found, skipped, reference = collect(use, groups)
    arrays, rows = {}, []
    core = use[0]['core_antennas']
    outer = use[0]['radius_m'] >= OUTER_RADIUS_M
    for kind in KINDS:
        keys = sorted((k[1] for k in found if k[0] == kind), key=lambda k: tuple(str(x) if x is None else x for x in k))
        out, index, marks = [], [], []
        same = collections.defaultdict(list)                 # rows that differ in the bandpass table alone (kind 'response')
        for key in keys:
            same[key[:1] + key[2:]].append(found[kind, key])
        for key in keys:
            by_night = found[kind, key]
            values = list(by_night.values())
            nights = sorted(by_night)
            avg = average_nights(values)
            second = float(np.mean([v.az for v in values])) if kind in ('source_difference', 'hour_difference') else None
            azimuth = None if second is not None or kind == 'hour_response' else float(values[0].az)
            row = dict(zip(INDEX, key + (float(np.mean([v.el for v in values])), second, azimuth, ' '.join(nights))))
            index.append(row)
            out.append(avg)
            marks.append(core_level_marks(by_night, [v for other in same[key[:1] + key[2:]] for night, v in other.items()
                                                     if night not in by_night]))
            for label, group in (('core', core), ('outer', outer)):
                for r, mark in zip(_group_statistics(by_night, avg, group), marks[-1]):          # one per feed
                    if kind == 'hour_response':              # compared between nights, never averaged
                        r.update(antenna_scatter=None, error_nights_median=None, error_within_median=None)
                    rows.append(dict(row, kind=kind, n_nights=len(nights), antennas=label, **r, **mark))
        if kind == 'hour_response' or not out:
            continue
        for c in INDEX:
            column = [r[c] for r in index]
            text = any(isinstance(x, str) for x in column)
            arrays[f'{kind}__{c}'] = np.array(column) if text else np.array([np.nan if x is None else x for x in column], float)
        for q in ('value', 'error_nights', 'error_within'):
            arrays[f'{kind}__{q}'] = np.array([o[q] for o in out], np.float32)
        arrays[f'{kind}__n_nights'] = np.array([o['n_nights'] for o in out], np.int16)
        for q in ('core_level', 'nights_off_level'):
            arrays[f'{kind}__{q}'] = np.array([[m[q] for m in row] for row in marks])
    dates = sorted({d['date'] for d in use})
    digest = ds._sha256(_canonical(sorted([d['sha256'], d['excluded']] for d in data)).encode())
    prov = {'product': 'antenna response relative to the core median, combined over nights', 'schema': COMBINED_SCHEMA,
            'quantity': QUANTITY, 'kinds': KINDS, 'combination_rule': COMBINATION_RULE, 'created_utc': ds._utcnow(), 'code': _code(),
            'settings': dict(use[0]['prov_settings'], CORE_LEVEL_FACTOR=CORE_LEVEL_FACTOR), 'name_fields': NAME_FIELDS,
            'axes': '<kind>__value, error_nights, error_within, n_nights: row, feed (X, Y), antenna; core_level, nights_off_level: '
                    'row, feed; the other <kind>__ arrays name each row; the values are of the whole subband',
            'errors': ERRORS['combined'],
            'columns': {'elevation_deg': 'mean elevation of the (first) source or hour', 'elevation_2_deg': 'the same of source_2 or lst_2',
                        'nights': 'the nights in the row; n_nights counts them per feed and antenna',
                        'antenna_scatter, repeatability': '1.4826 x median absolute deviation over the core (within 150 m of the '
                                                          'median position) or outer (from 300 m) antennas; repeatability is that of '
                                                          'the difference between two nights, median over the pairs of nights; '
                                                          'repeatability_largest that of the pair nights_of_largest (some pair is '
                                                          'always the largest: it does not single out a bad night)',
                        'core_level': 'the core median amplitude (not a ratio) of each night, in the order of nights: the median '
                                      'over the 6-minute bins of the hour or elevation bin.  A difference has two, first / second',
                        'nights_off_level': f'the nights where a core_level is more than a factor {CORE_LEVEL_FACTOR:g} off the '
                                            'median of the other nights\'.  Marked only: they stay in the values.  A row of kind '
                                            'response holds the nights of one bandpass table, and is compared with those of the '
                                            'other tables too.  Of two nights that differ both are named; among three, one far off '
                                            'can name the others too; not compared: there is no other night'},
            'nights': dates, 'nights_excluded': [f'{d["date"]} {d["lst"]} {d["band"]}' for d in data if d['excluded']],
            'exclusion_status': {f'{c[1]} {c[0]}': status[c] for c in sorted(cells)},
            'settings_groups': {str(i): {'settings': next(d['comparability']['settings'] for d in use
                                                          if settings_key(d['comparability']) == k),
                                         'nights': sorted({d['date'] for d in use if settings_key(d['comparability']) == k})}
                                for k, i in groups.items()},
            'reference_elevation_bins': {f'settings_group {g}, {n}': f'{lo:g}-{lo + ELEVATION_STEP_DEG:g} deg, {side}'
                                         for (g, n), (side, lo) in sorted(reference.items())},
            'hour_pairs_without_difference': skipped,
            'input_digest': digest,
            'input_digest_is': 'sha256 of the sorted list of the inputs\' sha256, each with its exclusion',
            'inputs': [{'path': d['path'], 'sha256': d['sha256'], 'night': d['date'], 'lst': d['lst'], 'band': d['band'],
                        'excluded': d['excluded'], 'bandpass_table': d['comparability']['calibration']['bandpass_table'],
                        'xy_table': d['comparability']['calibration']['xy_table']} for d in data]}
    arrays.update(antenna_indices=use[0]['antenna_indices'], core_antennas=core, radius_m=use[0]['radius_m'], feeds=np.array(FEEDS),
                  provenance_json=np.array(json.dumps(ds._clean(prov), default=str)))
    label = (_span({d['band'] for d in use}, 'MHz'), _span({d['lst'] for d in use}, 'h'), digest[:8])
    dst = {k: os.path.join(out_dir, product_name(k, ext=e, dates=dates, inputs=label))
           for k, e in (('combined', '.npz'), ('summary', '.csv'), ('plot', '.png'))}
    short = {k: v for k, v in prov.items() if k not in ('inputs', 'exclusion_status', 'axes')}
    short['full_provenance'] = os.path.basename(dst['combined'])
    files = {dst['summary']: ds._csv_text(SUMMARY_COLUMNS, rows, ds._clean(short)).encode(),
             dst['plot']: plot_response(arrays, prov),
             dst['combined']: ds._npz_bytes(arrays, dst['combined'])}         # renamed in this order: the npz last
    return files, {'products': list(files), 'nights': dates, 'band_hours_used': len(use), 'band_hours_excluded': len(data) - len(use),
                   'settings_groups': len(groups), 'input_digest': digest}


# =================================================================================================================================
# plot
# =================================================================================================================================
def plot_response(arrays, prov):
    """PNG bytes: response against elevation for three antennas, one column per source and one row per feed, in the subband
    nearest 55 MHz.  Drawn from the elevation_change rows, so nights with different bandpass tables enter together and every
    curve is zero at the reference elevation bin."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    k = 'elevation_change__'
    fig_kw = dict(facecolor='#fcfcfb')
    buf = io.BytesIO()
    if k + 'value' not in arrays:
        fig = plt.figure(figsize=(7, 2), **fig_kw)
        fig.text(0.5, 0.5, 'No source was seen in two elevation bins of one night.', ha='center', color=ds._INK)
        fig.savefig(buf, format='png', dpi=110, facecolor=fig.get_facecolor())
        plt.close(fig)
        return buf.getvalue()
    group = max(prov['settings_groups'], key=lambda g: (len(prov['settings_groups'][g]['nights']), -int(g)))
    in_group = arrays[k + 'settings_group'] == int(group)
    band = min(set(arrays[k + 'band'][in_group]), key=lambda b: abs(int(b[:2]) - 55))
    here = in_group & (arrays[k + 'band'] == band)
    sources = [s for s in SOURCES if s in set(arrays[k + 'source'][here])][:5]        # the brightest first
    value, n = arrays[k + 'value'], arrays[k + 'n_nights']
    err = np.where(np.isfinite(arrays[k + 'error_nights']), arrays[k + 'error_nights'], arrays[k + 'error_within'])
    # antennas with the most values; of these the 10th, 50th and 90th percentile of the mean response change
    filled = np.isfinite(value[here]).sum(axis=(0, 1))
    full = np.flatnonzero(filled == filled.max())
    order = full[np.argsort(np.nanmean(value[here][..., full], axis=(0, 1)))]
    show = list(dict.fromkeys(order[int(round(q * (len(order) - 1)))] for q in (0.1, 0.5, 0.9)))
    fig, axes = plt.subplots(2, len(sources), figsize=(1.0 + 3.4 * len(sources), 6.4), squeeze=False, sharey='col', **fig_kw)
    for j, src in enumerate(sources):
        ref = prov['reference_elevation_bins'][f'settings_group {group}, {src}']
        for f in range(2):
            ax = axes[f, j]
            ax.set_facecolor('#fcfcfb')
            ax.grid(True, color='#e4e3df', linewidth=0.6)
            ax.tick_params(colors=ds._MUTED, labelsize=8)
            ax.axhline(0, color=ds._MUTED, lw=0.8)
            for c, a in enumerate(show):
                for side, style in (('rising', dict(ls='-', mfc=ds._SERIES[c])), ('setting', dict(ls='--', mfc='#fcfcfb'))):
                    i = np.flatnonzero(here & (arrays[k + 'source'] == src) & (arrays[k + 'side'] == side))
                    x, y = arrays[k + 'elevation_deg'][i], 100 * np.expm1(value[i, f, a])  # percent from the natural log
                    e = (100 + y) * err[i, f, a]
                    if ref.endswith(side):                   # the reference bin itself: zero by definition, without an error
                        x, y, e = np.append(x, float(ref.split('-')[0]) + ELEVATION_STEP_DEG / 2), np.append(y, 0.0), np.append(e, 0.0)
                    o = np.argsort(x)
                    if len(o):
                        ax.errorbar(x[o], y[o], yerr=e[o], marker='o', ms=4.5, lw=1.3, elinewidth=1, color=ds._SERIES[c], **style)
            if f == 0:
                ax.set_title(f'{src}\nzero at {ref}', fontsize=9, color=ds._INK, loc='left')
            else:
                ax.set_xlabel('Elevation of the source (deg)', fontsize=9, color=ds._MUTED)
        axes[0, j].tick_params(labelbottom=True)
    for f in range(2):
        axes[f, 0].set_ylabel(f'{FEEDS[f]} feed: change of response (%)', fontsize=9, color=ds._MUTED)
    marks = [plt.Line2D([], [], color=ds._SERIES[c], marker='o', ms=4.5, lw=1.3,
                        label=f'antenna index {arrays["antenna_indices"][a]}, {arrays["radius_m"][a]:.0f} m from the array center')
             for c, a in enumerate(show)]
    marks += [plt.Line2D([], [], color=ds._MUTED, marker='o', ms=4.5, lw=1.3, ls=ls, mfc=mfc, label=lab)
              for ls, mfc, lab in (('-', ds._MUTED, 'source rising'), ('--', '#fcfcfb', 'source setting'))]
    fig.legend(handles=marks, loc='lower center', ncol=len(marks), fontsize=8, frameon=False)
    nights = sorted(set(' '.join(arrays[k + 'nights'][here]).split()))
    off = sorted(set(' '.join(arrays[k + 'nights_off_level'][here].ravel()).split()) & set(nights))
    fig.suptitle(f'Antenna response relative to the core median, against elevation: {band}, {len(nights)} night'
                 f'{"s" if len(nights) > 1 else ""} ({nights[0]} to {nights[-1]}), up to {int(n[here].max())} per point\n'
                 'Error bars: 68 % interval from the scatter between nights, or the error within the night where there is one night'
                 + (f'\nCore median amplitude more than a factor {CORE_LEVEL_FACTOR:g} off the other nights in part of the data: '
                    f'{", ".join(off)}' if off else ''),
                 fontsize=9.5, color=ds._INK, x=0.01, ha='left')
    fig.tight_layout(rect=(0, 0.045, 1, 0.99))
    fig.savefig(buf, format='png', dpi=110, facecolor=fig.get_facecolor())
    plt.close(fig)
    return buf.getvalue()


# =================================================================================================================================
# commands
# =================================================================================================================================
def _reduced_files(inputs):
    out = []
    for x in inputs:
        out += sorted(glob.glob(os.path.join(x, TARGETS['reduced'] + '_*.npz'))) if os.path.isdir(x) else [x]
    if not out:
        _refuse(f'no {TARGETS["reduced"]}_*.npz in {" ".join(inputs)}')
    return out


def _place(files, out_dir):
    """diffractive_scale.place_together: every file is written first, then all are renamed in the order given.  A folder that cannot
    be made or written is a refusal."""
    from exopipe.phase3.core import placement
    try:
        ds.place_together(files)
    except (OSError, placement.PlacementRefusal) as e:
        _refuse(f'the products cannot be written to {out_dir}: {e}')


def main(argv=None):
    ds.no_hugepage_madvise()
    ap = argparse.ArgumentParser(prog='python -m exopipe.phase1.beam_response',
                                 description='Each antenna\'s response relative to the core median, along the tracks of the bright '
                                             'sources, from the sky peel solutions.')
    sp = ap.add_subparsers(dest='cmd', required=True)
    p = sp.add_parser('reduce', help='reduce band-hours of peel solutions, each to one small file')
    p.add_argument('inputs', nargs='+', help='sky peel-solution files <band>_<date>_<LST>_sky.npz')
    p.add_argument('--positions', help='antenna positions CSV, as in diffractive_scale (default: the ANTENNA subtable of the '
                                       'bandpass table the peel metadata names)')
    c = sp.add_parser('combine', help='combine reduced files over nights: values per antenna, summary table, plot')
    c.add_argument('inputs', nargs='+', help='reduced files, or folders that hold them')
    c.add_argument('--decisions', help='data_decisions.csv for the exclusions (default: the pipeline\'s)')
    for q in (p, c):
        q.add_argument('--out', required=True, help='output folder')
    a = ap.parse_args(argv)
    try:
        if a.cmd == 'combine':
            files, summary = combine(_reduced_files(a.inputs), a.out, a.decisions)
            _place(files, a.out)
            print(json.dumps(summary))
            return 0
        files, summaries, refused, cache = {}, [], [], {}
        for x in a.inputs:                                   # all in memory first; the good ones are placed together
            try:
                dst, raw, summary = reduce_file(x, a.out, a.positions, cache)
            except ds.DiffScaleRefusal as e:
                refused.append(ds._refused_entry(x, e))
                continue
            if dst in files:
                _refuse(f'two inputs reduce to the same product {dst}')
            files[dst] = raw
            summaries.append(summary)
        if files:
            _place(files, a.out)
        for s in summaries:
            print(json.dumps(s))
        for e in refused:
            print(json.dumps({'refused': e['input'], 'band': e['band'], 'reason': e['reason']}))
            print(f'REFUSED: {e["input"]} (nothing of it written): {e["reason"]}', file=sys.stderr)
        return REFUSED_EXIT_CODE if refused else 0
    except ds.DiffScaleRefusal as e:
        print(f'REFUSED: {e}', file=sys.stderr)
        return REFUSED_EXIT_CODE


if __name__ == '__main__':
    sys.exit(main())
