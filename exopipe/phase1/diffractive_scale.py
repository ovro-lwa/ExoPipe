"""Ionospheric diffractive scale per hour from the sky peel solutions (design plan/designs/DIFFRACTIVE_SCALE_STEP_DESIGN_20261208.md,
approved by Gregg 2026-12-08, ledger R-GREGG-20261208-DIFFRACTIVE-SCALE-DECISIONS-PROCEED).  A measurement, not a filter: it removes
nothing.  It is a standalone command-line tool that the pipeline also calls (Gregg, decision 3: "a standalone script that can be
used by the pipeline but also be used by other users at the command line by pointing it at the peeling solutions"):

    python -m exopipe.phase1.diffractive_scale reduce <band>_<date>_<LST>_sky.npz [...] --out DIR [--positions FILE]
    python -m exopipe.phase1.diffractive_scale fit    <reduced .npz of one hour> [...]  --out DIR [--decisions CSV | --no-exclusions]
    python -m exopipe.phase1.diffractive_scale run    <folder> [...]                     --out DIR [--positions FILE] [...]
    python -m exopipe.phase1.diffractive_scale refit  <folder of reduced products> [...] --out DIR [...]

INPUT.  A sky peel-solution file of one band-hour, schema 2 (gsi stages/peel_solutions.py): gains complex64 with axes (source, Jones
xx/xy/yx/yy, antenna, channel, snapshot), per source and snapshot the elevation and the solved / accepted / converged flags, the
channel frequencies, the snapshot times (MS TIME, MJD seconds) and metadata_json (bandpass table, peel settings).  A flagged
antenna carries exactly the identity matrix; an unpeeled source carries NaN gains and solved False.  Antenna positions come from
the ANTENNA subtable of the bandpass table that metadata_json names (casacore, read only) or from a plain positions file
(--positions; columns index,x_m,y_m,z_m in ITRF meters, or index,east_m,north_m,up_m in a local horizontal frame).

STEP 1, reduce (one band-hour file -> its reduced product, design 4.1).  Per source, channel and snapshot every unflagged antenna's
Jones matrix G_a is normalized (Frobenius norm 1) and compared with a reference R, the array mean after each antenna is turned
by its own hour phase: R = sum_b conj(z_b) G_b, with z the principal eigenvector of the antenna x antenna hour coherence matrix
Q_ab = sum over snapshots and Jones elements of G_a conj(G_b) (POWER_ITERATIONS power iterations from the column of the antenna
with the most valid entries).  The antenna's phasor tr(G_a R^H) is invariant to the solver's free overall phase and to a common
unitary transformation, and it combines both polarizations.  It is normalized, turned by its own hour mean in each channel, and
averaged over the subband's channels; the modulus of that average is the channel coherence (0-1, missing channels count as
zero), the weight of the joint fit.  CHANGE FROM THE DESIGN TEXT, reported to Gregg: the design's reference is the plain array
mean Jones matrix; that mean depends on each antenna's constant phase (the calibration-hour term), so the constant would cancel
only approximately after the channel average.  With the hour-phase-turned reference and the per-channel hour mean, a constant
per-antenna phase in any channel cancels exactly (to rounding; tests/test_diffractive_scale.py).  XX and YY are reduced the same
way as a check only: per antenna the variance of the hour-mean-subtracted XX - YY phase is kept.

STEP 2, fit (the reduced products of one hour -> the hour record, design 4.2-4.6).  Per source and subband each antenna's hour
circular mean is subtracted (the calibration hour cancels).  Admission (design 4.5): solved in at least MIN_SOLVED_FRACTION of
the snapshots in every subband, and dispersive - in every subband on its own, D at 1 km minus that subband's fitted floor is
positive and these values fall as nu^alpha with |alpha - ALPHA_EXPECTED| <= ALPHA_TOLERANCE.  The joint fit across subbands
(design 4.3) maximizes a von Mises likelihood per antenna: delta_phi(nu_b, t) = -K dT(t) <1/nu>_b + 2 pi <nu>_b dtau_k + dc_k
[+ e3(t) (60 MHz)^3 <1/nu^3>_b, only with --third-order], with dT per snapshot (in milli-TECU), the
instrumental delay dtau and constant dc held ONCE PER HOUR per antenna, starting each snapshot from the better of a grid search
in dT and the previous snapshot's solution, then a joint Gauss-Newton refinement per antenna.  CHANGE FROM THE DESIGN TEXT
(design 4.3 holds dtau_k and dc_k per 10-minute block k, Phase 2's slots of the LST hour), after review 2026-12-08: on two real
hours the per-block terms made steps in dT at every block boundary (4-25 times the steps inside a block) that the raw phases do
not have and that are not common to the sources; with the terms held once per hour the steps fall to the level inside the
blocks.  --block-instrument-terms keeps the design's per-block terms, and each record says which was used (instrument_terms).
CHANGE FROM THE DESIGN TEXT (design 4.3 has the nu^-3 term enter whenever the lowest subband is below 40 MHz), after
review 2026-12-08: the term is OFF by default (on two real hours it was 0.21-0.23 rad rms at 60 MHz, against a physical 1-10%
of the first-order term at 20 MHz, and raised the fitted floor 11-14 fold); --third-order fits it for study, per antenna and
snapshot where that antenna has THIRD_ORDER_MIN_SUBBANDS valid subbands, one below THIRD_ORDER_BELOW_HZ.  Each record says
whether the term was used.  The structure function of dT (pairwise mean squared difference over common snapshots, after
each antenna's hour mean) is converted to phase at REFERENCE_FREQ_HZ, binned logarithmically from BIN_MIN_M to BIN_MAX_M (bin
medians) and fitted with D(r) = (r / r_diff)^beta + N (log space, Mevius et al. 2016 Eq. 6).  QUALITY FIGURE (Gregg, decision 1
changed: "I want the fitted slope, i.e., a measurement across the band including any deviations from a power-law"): r_diff at
60 MHz and 150 MHz from the FITTED beta with formal and jackknife errors, the measured D(1 km, 60 MHz) beside it (interpolated between bins, never
extrapolated), and the binned measured D(r) per source and per subband with the fit residuals; r_diff with beta fixed at
FIXED_BETA is a secondary column.  The fitted beta depends on the noise floor N and on the baselines the fit used, so each
fit records its baseline range (fit_r_min_m, fit_r_max_m), N and N / D(1 km); D(1 km) - N is given beside D(1 km).  Slant values map to vertical with a single layer at LAYER_HEIGHT_M.  The combined value of
the hour is the geometric mean over admitted sources of the vertical curves (each direction weighted equally); the hour's
r_diff and beta are fitted to that combined curve.  Uncertainties: formal, from the FULL covariance of the fitted parameters
(for D(1 km), the fitted curve's relative error at 1 km; a bin's own error is median_error, an order-statistic error of its
median), and a delete-one jackknife over the hour's 10-minute blocks.  MEASUREMENT GATE (measurement_gate, review
2026-12-08; objective conditions, no threshold): a source, and the hour's combined fit, is 'no measurement' with the reason
when a fitted parameter sits at a bound of the fit, a jackknife error is undefined or zero, or a headline value is not
finite; the floor fraction N / D(1 km) is a column without a threshold.  SECOND FIT (review 2026-12-08): the same joint fit
over the subbands at or above SECOND_FIT_ABOVE_HZ only, in its own columns (suffix _above40MHz) with its own gate; the
primary value stays the fit over all subbands.  DIAGNOSTIC: D(1 km) with each antenna's 10-minute-block mean subtracted
instead of its hour mean.  Anisotropy: elliptical contours (q, psi).  The
geomagnetic field angle is left EMPTY with the reason FIELD_ANGLE_REASON (no IGRF model is installed; none is vendored).

Excluded hours are computed like any other and carry their exclusion status (design section 1; products of excluded nights are
allowed, Gregg 2026-10-20).  Inputs that fail a content check are REFUSED (DiffScaleRefusal, exit code 3, a message and no
traceback, also for casacore and JSON errors): nothing is written for that band-hour or hour.  'run' reduces an hour's band-hours
in memory and places them with the hour's products after the fit (placement.atomic_many); 'refit' fits every hour found in
folders of reduced products (no peel solutions needed) and writes the same hour products and night tables; 'reduce'
places its good files together and lists the refused ones (exit code 3).  A REFUSED BAND-HOUR (a failed content check in its
reduction) is left out of its hour, which is fitted from the remaining subbands; the hour record and the night table list it
with its input path and reason (refused_subbands), nothing of it is written, and the exit code is 3.  The hour itself is
refused, with nothing of it written by that run, when its fit refuses or no band-hour survives; an earlier record of a refused
hour stays, and the night table reports the refusal and its reason beside that record's values.  Products are named by
exopipe.common.products.build_name (target prefixes diffscale...); every npz and
CSV product carries its provenance (input checksums, code version, peel settings, bandpass table, antenna-position source).
No statistical test beyond the design's is applied (Gregg's sign-off rule)."""
import argparse
import csv
import glob
import hashlib
import io
import json
import math
import os
import re
import sys
import textwrap
import time
import warnings

import numpy as np

STEP_VERSION = "diffractive_scale 1.1 (2026-12-08)"
# The reduction's code is unchanged since 1.0, so its products keep 1.0 and the 1.0 settings: the backlog's reduced products
# (made at 1.0) and any made now are the same product (review 2026-12-08: reduce_in_memory's output must not change).
REDUCE_STEP_VERSION = "diffractive_scale 1.0 (2026-12-08)"
# Where the joint fit holds each antenna's instrumental delay and constant (review 2026-12-08: once per hour by default)
INSTRUMENT_TERMS = {False: 'once per hour', True: 'per 10-minute block'}
REDUCED_SCHEMA = 1
RECORD_SCHEMA = 2                    # 2: third-order option, covariance errors, measurement gate, second fit above 40 MHz
REFUSED_EXIT_CODE = 3

# ---- the design's values (approved 2026-12-08); tests/test_ruled_config.py pins them ------------------------------------------
K_RAD_HZ_PER_TECU = 8.448e9          # dispersive phase constant: phase = -K TEC / nu (rad, TECU, Hz); 8067 deg per TECU at 60 MHz
REFERENCE_FREQ_HZ = 60.0e6           # the reference frequency of D and r_diff (design 4.6)
COMPARISON_FREQ_HZ = 150.0e6         # r_diff also quoted here, for comparison with Mevius et al. 2016 (design 4.6)
FIXED_BETA = 1.89                    # the secondary r_diff column's slope (Mevius et al. 2016 Sec. 5.1; design 4.6)
LAYER_HEIGHT_M = 300.0e3             # single thin layer for the slant-to-vertical mapping (design 4.4)
MIN_SOLVED_FRACTION = 0.9            # a source enters when solved in >= 90% of the hour's snapshots, in every subband (design 4.5)
ALPHA_EXPECTED = -2.0                # D(1 km) minus floor must fall as nu^alpha, |alpha - (-2)| <= 0.5 (design 4.5)
ALPHA_TOLERANCE = 0.5
THIRD_ORDER_BELOW_HZ = 40.0e6        # the nu^-3 term, when requested, needs a subband below 40 MHz (design 4.3; see tec_fit)
BIN_MIN_M = 10.0                     # logarithmic bins of baseline length, 10 m to 2.4 km (design 4.4)
BIN_MAX_M = 2400.0
D_AT_M = 1000.0                      # D is quoted at 1 km (design 4.4)
_DESIGN = ('R-GREGG-20261208-DIFFRACTIVE-SCALE-DECISIONS-PROCEED',)
RULED = {'diffractive_scale.' + k: _DESIGN for k in (
    'K_RAD_HZ_PER_TECU', 'REFERENCE_FREQ_HZ', 'COMPARISON_FREQ_HZ', 'FIXED_BETA', 'LAYER_HEIGHT_M', 'MIN_SOLVED_FRACTION',
    'ALPHA_EXPECTED', 'ALPHA_TOLERANCE', 'THIRD_ORDER_BELOW_HZ', 'BIN_MIN_M', 'BIN_MAX_M', 'D_AT_M')}

# ---- implementation settings (not science thresholds; recorded in every product) ------------------------------------------------
EARTH_RADIUS_M = 6371.0e3
N_LOG_BINS = 20                      # bins between BIN_MIN_M and BIN_MAX_M (a factor 1.32 per bin)
N_ANGLE_BINS = 8                     # position-angle bins over 0-180 deg for the anisotropy fit
MIN_PAIRS_PER_BIN = 10               # a bin with fewer antenna pairs is not used
MIN_ANTENNA_FRACTION = 0.5           # an antenna enters a structure function when valid in >= half of the source's snapshots
POWER_ITERATIONS = 4                 # power iterations of the reference's hour coherence eigenvector
TIME_MATCH_TOLERANCE_S = 2.0         # snapshots of different subbands closer than this are the same snapshot (10.031 s apart)
TEC_GRID_HALF_RANGE_MTECU = 30.0     # grid search of the start values: dT in [-30, 30] milli-TECU ...
TEC_GRID_STEP_MTECU = 0.5            # ... in steps of 0.5 milli-TECU (0.2 rad at 20 MHz)
NEWTON_ITERATIONS = 25               # joint Gauss-Newton iterations per antenna and block
CURVATURE_FLOOR = 0.1                # cos(residual) floor in the von Mises curvature (keeps the Newton matrix positive)
DELAY_SCALE_NS = 1.0e-9              # the fit works in ns for the delay and milli-TECU for dT (conditioning)
TEC_SCALE = 1.0e-3                   # 1 milli-TECU in TECU
THIRD_ORDER_MIN_SUBBANDS = 4         # with the nu^-3 term: an antenna's valid subbands in a snapshot (2 per-snapshot terms + 2)
SECOND_FIT_ABOVE_HZ = 40.0e6         # the second joint fit: only subbands with every channel at or above this (review 2026-12-08)
FIELD_ANGLE_REASON = ('no geomagnetic field model: IGRF is not installed in the pipeline environments and no coefficients are '
                      'vendored; the projected field angle is left empty')

PEEL_NAME_RE = re.compile(r'^(?P<band>\d{2}MHz)_(?P<date>\d{4}-\d{2}-\d{2})_(?P<lst>\d{2}h)_(?P<stage>[a-z]+)\.npz$')
REQUIRED_KEYS = ('gains', 'elevation_deg', 'solved', 'accepted', 'converged', 'niters', 'source_indices', 'source_names',
                 'antenna_indices', 'frequencies_hz', 'times_mjd_seconds', 'jones_order', 'metadata_json')
JONES_ORDER = ['xx', 'xy', 'yx', 'yy']
GAIN_AXES = ['source', 'jones', 'antenna', 'frequency', 'time']
MJD_UNIX_OFFSET_S = 40587.0 * 86400.0
TARGETS = {'reduced': 'diffscaleReduced', 'record': 'diffscale', 'sources': 'diffscaleSources', 'dr': 'diffscaleDr',
           'plot': 'diffscalePlot', 'night': 'diffscaleNight'}
# What the products.build_name fields mean in these names (product_name); recorded in each hour record
NAME_FIELDS = {'scope': 'the subband of a reduced band-hour; Full for the hour products (all subbands combined)',
               'stokes': 'I: both polarizations used (the whole Jones matrix)',
               'cadence': 'snap for the reduced band-hour (one phasor per snapshot); deep for the hour products (one hour)',
               'taper': 'NoTaper: no taper applied',
               'robust': 'Robust+0.0 is a placeholder the grammar requires: no imaging weights are involved'}


class DiffScaleRefusal(RuntimeError):
    """A content check failed: nothing is written for the band-hour or hour concerned."""


def _refuse(msg):
    raise DiffScaleRefusal(msg)


def _settings(fit=False):
    """Every value the products depend on, recorded in each product (fit=True: the fit's products, with the settings added
    at 1.1; the reduced product records the 1.0 list)."""
    names = [k.split('.', 1)[1] for k in RULED] + [
        'EARTH_RADIUS_M', 'N_LOG_BINS', 'N_ANGLE_BINS', 'MIN_PAIRS_PER_BIN', 'MIN_ANTENNA_FRACTION', 'POWER_ITERATIONS',
        'TIME_MATCH_TOLERANCE_S', 'TEC_GRID_HALF_RANGE_MTECU', 'TEC_GRID_STEP_MTECU', 'NEWTON_ITERATIONS', 'CURVATURE_FLOOR']
    if fit:
        names += ['THIRD_ORDER_MIN_SUBBANDS', 'SECOND_FIT_ABOVE_HZ']
    g = globals()
    return {n: g[n] for n in names}


def _code_version(fit=False):
    try:
        from exopipe.common import config as cfg
        tag = cfg.PIPELINE_GITTAG
    except Exception as e:                                  # pragma: no cover - the package always has it
        tag = f'unknown ({e.__class__.__name__})'
    return {'step_version': STEP_VERSION if fit else REDUCE_STEP_VERSION, 'pipeline_gittag': tag}


def _utcnow():
    return time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())


def _mjds_to_iso(t):
    return time.strftime('%Y-%m-%dT%H:%M:%S', time.gmtime(float(t) - MJD_UNIX_OFFSET_S)) + ('%.3f' % (float(t) % 1.0))[1:] + 'Z'


def _epoch_token(t_mjd_s):
    return time.strftime('%Y%m%dT%H%M%S', time.gmtime(math.floor(float(t_mjd_s) - MJD_UNIX_OFFSET_S)))


# =================================================================================================================================
# names
# =================================================================================================================================
def product_name(kind, scope, lst=None, epoch=None, ext='.npz', date=None, n_hours=None):
    """The product's name from products.build_name (the Phase 3 grammar, which is shared with production and has no form for a
    non-image product).  The fields are chosen to say what this product is:
      target  the product kind (TARGETS: diffscaleReduced, diffscale, diffscaleSources, diffscaleDr, diffscalePlot,
              diffscaleNight);
      scope   the subband of a reduced band-hour; Full for the hour's products, which combine the subbands;
      stokes  I: the reduction uses both polarizations (the whole Jones matrix), not one;
      cadence snap for the reduced band-hour (one phasor per snapshot); deep for the hour's products (one value per hour,
              the grammar's one-hour cadence);
      taper   NoTaper: no taper is applied;
      robust  the grammar requires a value and has no "not applicable" form; Robust+0.0 is that required placeholder (the
              peel solutions involve no imaging weights).  Extending the grammar would change the name rules production
              shares, so the placeholder is documented here and in the record ('name_fields').
    The night table uses the 'allsky' token (all LST hours of a night) with its date and the number of hours.  The name must
    round-trip through parse_name (checked here)."""
    from exopipe.common import products
    common = dict(stokes='I', cadence='snap' if kind == 'reduced' else 'deep', taper='NoTaper', robust=0.0,
                  target=TARGETS[kind], ext=ext)
    if kind == 'night':
        d = str(date).replace('-', '')
        name = products.build_name(scope='Full', lst='allsky', date_start=d, date_end=d, n_epochs=int(n_hours), **common)
    else:
        name = products.build_name(scope=scope, lst=lst, epoch=epoch, **common)
    parsed = products.parse_name(name[:-len(ext)] + '.fits')
    if products.build_name(**dict(parsed, ext=ext)) != name:
        _refuse(f'product name {name} does not round-trip through products.parse_name')
    return name


# =================================================================================================================================
# input: one sky peel-solution file
# =================================================================================================================================
def _sha256(b):
    return hashlib.sha256(b).hexdigest()


def _read_bytes(path):
    """The file's bytes in ordinary reads (never a memory map, R-GREGG-20261117-NO-MMAP-OF-LUSTRE-FILES-READ-OR-WRITE)."""
    with open(path, 'rb') as f:
        return f.read()


def check_subband_frequencies(band, freqs, where):
    """Channel frequencies come from the file; every one must lie inside the band's cfg.SUBBAND_FREQ_HZ edges."""
    from exopipe.common import config as cfg
    if band not in cfg.SUBBAND_FREQ_HZ:
        _refuse(f'{where}: band {band!r} is not a subband of cfg.SUBBAND_FREQ_HZ')
    lo, hi = cfg.SUBBAND_FREQ_HZ[band]['lo'], cfg.SUBBAND_FREQ_HZ[band]['hi']
    f = np.asarray(freqs, dtype=float)
    if f.ndim != 1 or f.size < 1 or not np.all(np.isfinite(f)):
        _refuse(f'{where}: channel frequencies are not a finite 1-D list')
    if f.size > 1 and not np.all(np.diff(f) > 0):
        _refuse(f'{where}: channel frequencies are not strictly increasing')
    if f.min() < lo or f.max() > hi:
        _refuse(f'{where}: channels {f.min() / 1e6:.4f}-{f.max() / 1e6:.4f} MHz lie outside the {band} edges '
                f'{lo / 1e6:.4f}-{hi / 1e6:.4f} MHz (cfg.SUBBAND_FREQ_HZ)')
    return lo, hi


def read_peel_file(path):
    """One sky peel-solution file (schema 2), with its sha256, after the content checks.  Refuses (DiffScaleRefusal) on any
    failed check."""
    base = os.path.basename(path)
    m = PEEL_NAME_RE.match(base)
    if not m:
        _refuse(f'{path}: not a peel-solution file name <band>_<date>_<LST>_<pass>.npz')
    if m.group('stage') != 'sky':
        _refuse(f'{path}: pass {m.group("stage")!r}; only the sky pass is read (the RFI pass is excluded by design)')
    if not re.match(r'^\d{2}h$', m.group('lst')) or int(m.group('lst')[:2]) > 23:
        _refuse(f'{path}: LST {m.group("lst")!r} is not an hour 00h-23h')
    try:
        raw = _read_bytes(path)
    except OSError as e:
        _refuse(f'{path}: unreadable ({e})')
    sha, size = _sha256(raw), len(raw)
    try:
        with np.load(io.BytesIO(raw), allow_pickle=False) as z:
            missing = [k for k in REQUIRED_KEYS if k not in z.files]
            if missing:
                _refuse(f'{path}: missing arrays {missing}')
            d = {k: z[k] for k in REQUIRED_KEYS}
    except DiffScaleRefusal:
        raise
    except Exception as e:
        _refuse(f'{path}: not a readable npz ({e.__class__.__name__}: {e})')
    del raw
    try:
        meta = json.loads(str(d['metadata_json']))
    except Exception as e:
        _refuse(f'{path}: metadata_json is not JSON ({e})')
    if meta.get('schema_version') != 2:
        _refuse(f'{path}: schema_version {meta.get("schema_version")!r}, expected 2')
    if meta.get('stage') != 'sky':
        _refuse(f'{path}: metadata stage {meta.get("stage")!r}, expected sky')
    if meta.get('band') != m.group('band') or meta.get('date') != m.group('date'):
        _refuse(f'{path}: name says {m.group("band")} {m.group("date")}, metadata says {meta.get("band")} {meta.get("date")}')
    if list(meta.get('gain_axes', GAIN_AXES)) != GAIN_AXES:
        _refuse(f'{path}: gain_axes {meta.get("gain_axes")}, expected {GAIN_AXES}')
    g = d['gains']
    if g.ndim != 5 or g.dtype != np.complex64:
        _refuse(f'{path}: gains {g.dtype} {g.shape}, expected complex64 (source, jones, antenna, channel, time)')
    S, J, A, C, T = g.shape
    if J != 4 or [str(x) for x in d['jones_order']] != JONES_ORDER:
        _refuse(f'{path}: Jones axis {J} {list(d["jones_order"])}, expected {JONES_ORDER}')
    if S < 1 or A < 3 or C < 1 or T < 2:
        _refuse(f'{path}: gains shape {g.shape} too small (sources >= 1, antennas >= 3, channels >= 1, snapshots >= 2)')
    for k in ('elevation_deg', 'solved', 'accepted', 'converged', 'niters'):
        if d[k].shape != (S, T):
            _refuse(f'{path}: {k} shape {d[k].shape}, expected {(S, T)}')
    for k in ('source_indices', 'source_names'):
        if d[k].shape != (S,):
            _refuse(f'{path}: {k} shape {d[k].shape}, expected {(S,)}')
    names = [str(x) for x in d['source_names']]
    if len(set(names)) != S:
        _refuse(f'{path}: duplicate source names {names}')
    ai = d['antenna_indices']
    if ai.shape != (A,) or ai.dtype.kind not in 'iu' or np.any(ai < 0) or len(np.unique(ai)) != A:
        _refuse(f'{path}: antenna_indices must be {A} distinct non-negative integers')
    t = np.asarray(d['times_mjd_seconds'], dtype=float)
    if t.shape != (T,) or not np.all(np.isfinite(t)) or not np.all(np.diff(t) > 0):
        _refuse(f'{path}: times_mjd_seconds must be {T} finite, strictly increasing values')
    if 'n_ms' in meta and int(meta['n_ms']) != T:
        _refuse(f'{path}: metadata n_ms {meta["n_ms"]} but {T} snapshots')
    if d['solved'].dtype != bool or d['converged'].dtype != bool or d['accepted'].dtype != bool:
        _refuse(f'{path}: solved/accepted/converged must be boolean')
    if d['frequencies_hz'].shape != (C,):
        _refuse(f'{path}: {d["frequencies_hz"].shape} channel frequencies for {C} gain channels')
    check_subband_frequencies(m.group('band'), d['frequencies_hz'], path)
    el = np.asarray(d['elevation_deg'], dtype=float)
    if np.any(d['solved'] & ~(np.isfinite(el) & (el >= -1.0) & (el <= 90.0))):
        _refuse(f'{path}: a solved snapshot has no elevation in -1..90 deg')
    for s in range(S):                                       # a solved snapshot carries finite gains (unpeeled ones are NaN)
        bad = d['solved'][s] & ~np.isfinite(g[s]).all(axis=(0, 1, 2))
        if bad.any():
            _refuse(f'{path}: source {names[s]} has non-finite gains in {int(bad.sum())} snapshots marked solved')
    return dict(path=os.path.abspath(path), sha256=sha, size_bytes=size, band=m.group('band'), date=m.group('date'),
                lst=m.group('lst'), meta=meta, gains=g, elevation_deg=np.asarray(d['elevation_deg'], dtype=float),
                solved=d['solved'], accepted=d['accepted'], converged=d['converged'], niters=d['niters'],
                source_indices=d['source_indices'], source_names=names, antenna_indices=ai,
                frequencies_hz=np.asarray(d['frequencies_hz'], dtype=float), times_mjd_seconds=t)


# =================================================================================================================================
# antenna positions
# =================================================================================================================================
def itrf_to_enu(xyz):
    """ITRF (ECEF, m) -> local east, north, up (m) about the array centroid (WGS84 geodetic latitude)."""
    xyz = np.asarray(xyz, dtype=float)
    c = xyz.mean(axis=0)
    a, f = 6378137.0, 1.0 / 298.257223563
    e2 = f * (2 - f)
    lon = math.atan2(c[1], c[0])
    p = math.hypot(c[0], c[1])
    lat = math.atan2(c[2], p * (1 - e2))
    for _ in range(6):
        n = a / math.sqrt(1 - e2 * math.sin(lat) ** 2)
        lat = math.atan2(c[2] + e2 * n * math.sin(lat), p)
    d = xyz - c
    sl, cl, sp, cp = math.sin(lon), math.cos(lon), math.sin(lat), math.cos(lat)
    e = -sl * d[:, 0] + cl * d[:, 1]
    nn = -sp * cl * d[:, 0] - sp * sl * d[:, 1] + cp * d[:, 2]
    u = cp * cl * d[:, 0] + cp * sl * d[:, 1] + sp * d[:, 2]
    return np.stack([e, nn, u], axis=1), {'lat_deg': math.degrees(lat), 'lon_deg': math.degrees(lon)}


def positions_from_bandpass_table(bp_table):
    """{index: (x, y, z)} ITRF meters from the bandpass table's ANTENNA subtable (casacore, read only; casacore reads tables, it
    maps them only when its tsm option says so).  Refuses when casacore is not importable or the subtable is unusable."""
    try:
        from casacore.tables import table
    except ImportError:
        _refuse('casacore is not importable here: give the antenna positions with --positions FILE')
    sub = os.path.join(str(bp_table), 'ANTENNA')
    if not os.path.isdir(sub):
        _refuse(f'bandpass table ANTENNA subtable not found: {sub} (give --positions FILE)')
    try:
        t = table(sub, ack=False, readonly=True)
    except Exception as e:                                  # casacore raises RuntimeError on an unreadable table
        _refuse(f'{sub}: casacore cannot open the ANTENNA subtable ({e.__class__.__name__}: {e}); give --positions FILE')
    try:
        pos = np.asarray(t.getcol('POSITION'), dtype=float)
        kw = t.getcolkeywords('POSITION')
        flag = np.asarray(t.getcol('FLAG_ROW'), dtype=bool) if 'FLAG_ROW' in t.colnames() else None
    except Exception as e:
        _refuse(f'{sub}: casacore cannot read POSITION ({e.__class__.__name__}: {e}); give --positions FILE')
    finally:
        t.close()
    ref = (kw.get('MEASINFO') or {}).get('Ref', '')
    units = kw.get('QuantumUnits') or []
    if str(ref).upper() not in ('ITRF',) or any(str(u) != 'm' for u in units):
        _refuse(f'{sub}: POSITION is {ref} {units}, expected ITRF in m')
    if pos.ndim != 2 or pos.shape[1] != 3:
        _refuse(f'{sub}: POSITION shape {pos.shape}')
    return {'xyz': {i: tuple(pos[i]) for i in range(pos.shape[0])}, 'frame': 'itrf', 'source': f'casacore:{sub}',
            'n_rows': int(pos.shape[0]), 'flag_row': None if flag is None else int(flag.sum())}


def positions_from_file(path):
    """{index: (x, y, z)} from a plain CSV: header index,x_m,y_m,z_m (ITRF) or index,east_m,north_m,up_m (local); '#' lines are
    comments.  Refuses on duplicates, non-finite values or an unknown header."""
    try:
        lines = [ln for ln in open(path, encoding='utf-8').read().splitlines() if ln.strip() and not ln.lstrip().startswith('#')]
    except OSError as e:
        _refuse(f'positions file {path}: unreadable ({e})')
    if not lines:
        _refuse(f'positions file {path}: empty')
    rows = list(csv.reader(lines))
    head = [h.strip().lower() for h in rows[0]]
    if head == ['index', 'x_m', 'y_m', 'z_m']:
        frame = 'itrf'
    elif head == ['index', 'east_m', 'north_m', 'up_m']:
        frame = 'enu'
    else:
        _refuse(f'positions file {path}: header {rows[0]}, expected index,x_m,y_m,z_m or index,east_m,north_m,up_m')
    out = {}
    for r in rows[1:]:
        try:
            i, x, y, z = int(r[0]), float(r[1]), float(r[2]), float(r[3])
        except (ValueError, IndexError):
            _refuse(f'positions file {path}: bad row {r}')
        if i in out:
            _refuse(f'positions file {path}: antenna index {i} given twice')
        if not all(np.isfinite([x, y, z])):
            _refuse(f'positions file {path}: antenna {i} has a non-finite position')
        out[i] = (x, y, z)
    return {'xyz': out, 'frame': frame, 'source': f'file:{os.path.abspath(path)}', 'n_rows': len(out), 'flag_row': None}


def antenna_enu(positions, antenna_indices, where):
    """(A, 3) east/north/up positions (m) of the file's antennas, plus provenance; refuses when an index has no position."""
    xyz = positions['xyz']
    miss = [int(i) for i in antenna_indices if int(i) not in xyz]
    if miss:
        _refuse(f'{where}: antenna indices {miss[:10]}{"..." if len(miss) > 10 else ""} not in the positions '
                f'({positions["source"]}, {positions["n_rows"]} rows)')
    p = np.array([xyz[int(i)] for i in antenna_indices], dtype=float)
    if not np.all(np.isfinite(p)):
        _refuse(f'{where}: non-finite antenna positions')
    if positions['frame'] == 'itrf':
        if np.any(np.linalg.norm(p, axis=1) < 6.0e6):
            _refuse(f'{where}: ITRF positions are not near the Earth surface ({positions["source"]})')
        enu, ref = itrf_to_enu(p)
    else:
        enu, ref = p - p.mean(axis=0), {'lat_deg': None, 'lon_deg': None}
    span = np.ptp(enu[:, :2], axis=0)
    if np.max(span) <= 0:
        _refuse(f'{where}: all antennas at one position')
    prov = {'source': positions['source'], 'frame': positions['frame'], 'n_rows': positions['n_rows'],
            'flag_row_count': positions['flag_row'], 'reference_point': ref,
            'positions_sha256': _sha256(np.ascontiguousarray(p).tobytes())}
    return enu, prov


# =================================================================================================================================
# step 1: reduction of one band-hour
# =================================================================================================================================
def reduce_gains(gains, solved, n_power=POWER_ITERATIONS):
    """gains (S, 4, A, C, T) complex, solved (S, T) bool -> the reduced arrays (module docstring, step 1):
    phasor (S, A, T) complex64, the channel-averaged phasor turned by its hour mean in each channel (modulus = coherence, 0
    where nothing is valid); n_valid (S, A, T) uint8, the valid channels; xy_var (S, A) float32, the variance (rad^2) of the
    hour-mean-subtracted XX - YY phase; xy_n (S, A) int32, its snapshot count; chan_weight (S, C) float64, the valid
    (antenna, snapshot) count per channel; ref_antenna (S, C) int32, the start antenna of the power iteration."""
    S, J, A, C, T = gains.shape
    out = dict(phasor=np.zeros((S, A, T), np.complex64), n_valid=np.zeros((S, A, T), np.uint8),
               xy_var=np.full((S, A), np.nan, np.float32), xy_n=np.zeros((S, A), np.int32),
               chan_weight=np.zeros((S, C), float), ref_antenna=np.full((S, C), -1, np.int32))
    for s in range(S):
        sol = np.asarray(solved[s], bool)
        if not sol.any():
            continue
        # (channel, antenna, Jones, snapshot), complex128: one pass over the source's gains
        M = np.ascontiguousarray(gains[s].transpose(2, 1, 0, 3), dtype=np.complex128)
        with np.errstate(invalid='ignore'):
            valid = (np.isfinite(M).all(axis=2) & ~((M[:, :, 0] == 1) & (M[:, :, 1] == 0) & (M[:, :, 2] == 0)
                                                    & (M[:, :, 3] == 1)) & sol[None, None, :])       # (C, A, T)
        Mt = M.transpose(0, 1, 3, 2)                                                  # a view (C, A, T, J)
        Mt[~valid] = 0
        fl = M.view(np.float64)                                                       # (C, A, J, 2T): re, im interleaved
        nrm2 = np.einsum('cajt,cajt->cat', fl, fl).reshape(C, A, T, 2).sum(axis=3)    # Frobenius norm squared
        valid &= nrm2 > 0
        if not valid.any():
            continue
        M *= np.divide(1.0, np.sqrt(nrm2), out=np.zeros_like(nrm2), where=valid)[:, :, None, :]
        del nrm2, fl, Mt
        Mf = M.reshape(C, A, J * T)                                                   # Mf[c, a, j*T + t] = G_j,a(c, t)
        cnt = valid.sum(axis=2)                                                       # (C, A)
        ref = np.argmax(cnt, axis=1)                                                  # covariant start: same flags, same antenna
        out['ref_antenna'][s] = ref
        z = np.zeros((C, A), np.complex128)
        z[np.arange(C), ref] = 1.0
        for _ in range(n_power):
            y = np.matmul(z.conj()[:, None, :], Mf)[:, 0, :].conj()                  # M^H z
            z = np.matmul(Mf, y[:, :, None])[:, :, 0]                                 # M M^H z
            nz = np.linalg.norm(z, axis=1, keepdims=True)
            z = z / np.where(nz > 0, nz, 1.0)
        y = np.matmul(z.conj()[:, None, :], Mf)[:, 0, :].conj().reshape(C, J, T)    # = conj(R), R = sum_b conj(z_b) G_b
        res = {}
        for key, pk in (('all', np.einsum('cajt,cjt->cat', M, y)), ('xx', M[:, :, 0, :] * y[:, None, 0, :]),
                        ('yy', M[:, :, 3, :] * y[:, None, 3, :])):                    # tr(G_a R^H) and its XX, YY terms
            ak = np.abs(pk)
            vk = valid & (ak > 0)
            u = np.divide(pk, ak, out=np.zeros_like(pk), where=vk)
            mm = u.sum(axis=2)                                                        # per (channel, antenna) hour mean
            am = np.abs(mm)
            vk &= (am > 0)[:, :, None]
            u *= np.divide(mm.conj(), am, out=np.zeros_like(mm), where=am > 0)[:, :, None]
            u[~vk] = 0
            res[key] = (u.sum(axis=0) / C, vk)
        del M, Mf
        P, vk = res['all']
        out['phasor'][s] = P.astype(np.complex64)
        out['n_valid'][s] = np.minimum(vk.sum(axis=0), 255).astype(np.uint8)
        out['chan_weight'][s] = vk.sum(axis=(1, 2))
        pxx, pyy = res['xx'][0], res['yy'][0]
        dxy = pxx * np.conj(pyy)
        ok = (np.abs(pxx) > 0) & (np.abs(pyy) > 0)
        for a in range(A):
            sel = ok[a]
            if sel.sum() >= 2:
                dm = dxy[a, sel]
                ph = np.angle(dm * np.conj(dm.sum() / abs(dm.sum()))) if abs(dm.sum()) > 0 else np.angle(dm)
                out['xy_var'][s, a] = float(np.mean(ph ** 2))
                out['xy_n'][s, a] = int(sel.sum())
    return out


def frequency_terms(freqs, chan_weight):
    """Per source: the channel-weighted <nu> (Hz), <1/nu> (1/Hz) and <1/nu^3> (1/Hz^3) of the channel-averaged phasor."""
    f = np.asarray(freqs, float)
    w = np.asarray(chan_weight, float)
    tot = w.sum(axis=-1)
    with np.errstate(invalid='ignore', divide='ignore'):
        mean = (w * f).sum(axis=-1) / tot
        inv1 = (w / f).sum(axis=-1) / tot
        inv3 = (w / f ** 3).sum(axis=-1) / tot
    return mean, inv1, inv3


def resolve_positions(pf_meta, positions_file=None):
    """The positions an input uses: --positions FILE when given, else the ANTENNA subtable of its bandpass table."""
    if positions_file:
        return positions_from_file(positions_file)
    bp = pf_meta.get('bp_table')
    if not bp:
        _refuse('metadata_json names no bp_table: give --positions FILE')
    return positions_from_bandpass_table(bp)


def _npz_bytes(arrays, name):
    """The compressed npz of ``arrays`` as bytes, re-read and compared with the arrays before it is used."""
    buf = io.BytesIO()
    np.savez_compressed(buf, **arrays)
    raw = buf.getvalue()
    with np.load(io.BytesIO(raw), allow_pickle=False) as z:
        if sorted(z.files) != sorted(arrays):
            _refuse(f'{name}: re-read keys differ')
        for k, v in arrays.items():
            if not np.array_equal(z[k], np.asarray(v), equal_nan=(np.asarray(v).dtype.kind in 'fc')):
                _refuse(f'{name}: re-read array {k} differs from what was written')
    return raw


def _write_bytes_into(tmp, raw, dst):
    """Write ``raw`` to the temporary file ``tmp`` (inside a placement block) and compare the re-read bytes."""
    with open(tmp, 'wb') as f:
        f.write(raw)
    if _read_bytes(tmp) != raw:
        _refuse(f'{dst}: re-read differs from what was written')


def place_together(files):
    """Place {destination: bytes} together (placement.atomic_many): every file written and re-read first, then renamed; a
    refusal places none of them."""
    from exopipe.phase3.core import placement
    for d in files:
        os.makedirs(os.path.dirname(d) or '.', exist_ok=True)
    with placement.atomic_many(list(files)) as tmps:
        for d, raw in files.items():
            _write_bytes_into(tmps[d], raw, d)
    return list(files)


def reduce_file(path, out_dir, positions_file=None, positions_cache=None):
    """Reduce one sky peel-solution file into out_dir.  Returns (output path, summary).  Refuses (writes nothing) on any failed
    content check."""
    dst, raw, summary = reduce_in_memory(path, out_dir, positions_file, positions_cache)
    place_together({dst: raw})
    return dst, summary


def _reduce_worker(path, out_dir, positions_file):
    return reduce_in_memory(path, out_dir, positions_file)


def reduce_in_memory(path, out_dir, positions_file=None, positions_cache=None):
    """Reduce one sky peel-solution file; nothing is written.  Returns (destination path in out_dir, the product's npz bytes,
    summary).  Refuses on any failed content check."""
    t0 = time.time()
    pf = read_peel_file(path)
    t_read = time.time() - t0
    key = positions_file or pf['meta'].get('bp_table')
    if positions_cache is not None and key in positions_cache:
        positions = positions_cache[key]
    else:
        positions = resolve_positions(pf['meta'], positions_file)
        if positions_cache is not None:
            positions_cache[key] = positions
    enu, pos_prov = antenna_enu(positions, pf['antenna_indices'], path)
    red = reduce_gains(pf['gains'], pf['solved'])
    fmean, inv1, inv3 = frequency_terms(pf['frequencies_hz'], red['chan_weight'])
    t = pf['times_mjd_seconds']
    dt = float(np.median(np.diff(t)))
    epoch = _epoch_token(t[0] - dt / 2.0)
    name = product_name('reduced', pf['band'], lst=pf['lst'], epoch=epoch, ext='.npz')
    prov = {'product': 'diffractive-scale reduced band-hour', 'schema': REDUCED_SCHEMA, 'created_utc': _utcnow(),
            'code': _code_version(), 'settings': _settings(),
            'input': {'path': pf['path'], 'sha256': pf['sha256'], 'size_bytes': pf['size_bytes'], 'band': pf['band'],
                      'date': pf['date'], 'lst': pf['lst']},
            'peel_metadata': pf['meta'], 'bandpass_table': pf['meta'].get('bp_table'), 'xy_table': pf['meta'].get('xy_table'),
            'peel_settings': pf['meta'].get('peel'), 'antenna_positions': pos_prov,
            'time_convention': 'times_mjd_seconds are the MS TIME of each snapshot (the integration midpoint by the '
                               'MeasurementSet convention); the name carries the first snapshot minus half the spacing'}
    arrays = dict(phasor=red['phasor'], n_valid=red['n_valid'], xy_var=red['xy_var'], xy_n=red['xy_n'],
                  chan_weight=red['chan_weight'], ref_antenna=red['ref_antenna'], freq_mean_hz=fmean, inv_freq_mean=inv1,
                  inv_freq3_mean=inv3, frequencies_hz=pf['frequencies_hz'], n_channels=np.int64(len(pf['frequencies_hz'])),
                  times_mjd_seconds=t, elevation_deg=pf['elevation_deg'], solved=pf['solved'], accepted=pf['accepted'],
                  converged=pf['converged'], niters=pf['niters'].astype(np.int16), source_names=np.array(pf['source_names']),
                  source_indices=pf['source_indices'], antenna_indices=pf['antenna_indices'], positions_enu_m=enu,
                  band=np.array(pf['band']), date=np.array(pf['date']), lst=np.array(pf['lst']),
                  provenance_json=np.array(json.dumps(prov, default=str)))
    dst = os.path.join(out_dir, name)
    raw = _npz_bytes(arrays, dst)
    summary = {'output': dst, 'input': pf['path'], 'band': pf['band'], 'date': pf['date'], 'lst': pf['lst'],
               'sources': pf['source_names'], 'snapshots': int(len(t)), 'read_s': round(t_read, 2),
               'total_s': round(time.time() - t0, 2)}
    return dst, raw, summary


# =================================================================================================================================
# step 2: the hour
# =================================================================================================================================
def read_reduced(path, raw=None):
    """One reduced product, with its sha256 and content checks.  ``raw``: the product's bytes when it is not yet on disk
    (``run`` places the reduced products with the hour's products, after the fit)."""
    if raw is None:
        raw = _read_bytes(path)
    sha = _sha256(raw)
    try:
        with np.load(io.BytesIO(raw), allow_pickle=False) as z:
            d = {k: z[k] for k in z.files}
    except Exception as e:
        _refuse(f'{path}: not a readable npz ({e})')
    need = ('phasor', 'n_valid', 'xy_var', 'xy_n', 'chan_weight', 'freq_mean_hz', 'inv_freq_mean', 'inv_freq3_mean',
            'frequencies_hz', 'times_mjd_seconds', 'elevation_deg', 'solved', 'converged', 'source_names', 'antenna_indices',
            'positions_enu_m', 'band', 'date', 'lst', 'provenance_json')
    miss = [k for k in need if k not in d]
    if miss:
        _refuse(f'{path}: not a diffractive-scale reduced product (missing {miss})')
    try:
        prov = json.loads(str(d['provenance_json']))
    except ValueError as e:
        _refuse(f'{path}: provenance_json is not JSON ({e})')
    if not isinstance(prov, dict) or prov.get('schema') != REDUCED_SCHEMA:
        _refuse(f'{path}: reduced schema {prov.get("schema") if isinstance(prov, dict) else prov!r}, expected {REDUCED_SCHEMA}')
    S, A, T = d['phasor'].shape
    for k, shp in (('n_valid', (S, A, T)), ('elevation_deg', (S, T)), ('solved', (S, T)), ('converged', (S, T)),
                   ('xy_var', (S, A)), ('source_names', (S,)), ('antenna_indices', (A,)), ('positions_enu_m', (A, 3)),
                   ('times_mjd_seconds', (T,)), ('freq_mean_hz', (S,))):
        if d[k].shape != shp:
            _refuse(f'{path}: {k} shape {d[k].shape}, expected {shp}')
    band = str(d['band'])
    check_subband_frequencies(band, d['frequencies_hz'], path)
    return dict(path=os.path.abspath(path), sha256=sha, band=band, date=str(d['date']), lst=str(d['lst']), prov=prov,
                arrays=d, names=[str(x) for x in d['source_names']])


def time_grid(time_lists):
    """Common snapshot grid of the subbands: times closer than TIME_MATCH_TOLERANCE_S are one snapshot.  Returns (grid times,
    [index into the grid for each list]); refuses when two snapshots of one subband fall on one grid point."""
    allt = np.sort(np.concatenate(time_lists))
    groups = [[allt[0]]]
    for x in allt[1:]:
        if x - groups[-1][-1] <= TIME_MATCH_TOLERANCE_S:
            groups[-1].append(x)
        else:
            groups.append([x])
    grid = np.array([np.mean(g) for g in groups])
    idx = []
    for tl in time_lists:
        k = np.clip(np.searchsorted(grid, tl), 0, len(grid) - 1)
        km = np.clip(k - 1, 0, len(grid) - 1)
        k = np.where(np.abs(grid[km] - tl) < np.abs(grid[k] - tl), km, k)
        if np.any(np.abs(grid[k] - tl) > TIME_MATCH_TOLERANCE_S) or len(np.unique(k)) != len(k):
            _refuse('snapshot times of a subband do not map one-to-one onto the hour grid')
        idx.append(k)
    return grid, idx


def block_index(grid_mjd_s, lst, date):
    """Phase 2's 10-minute slot (0-5) of each snapshot (exclusions.interval_slots); a snapshot outside every slot of the hour goes
    to the nearest slot.  Returns (block per snapshot, number outside, slot provenance)."""
    from exopipe.common import exclusions
    unix = np.asarray(grid_mjd_s) - MJD_UNIX_OFFSET_S
    slots = exclusions.interval_slots(lst, date)
    if not slots:
        _refuse(f'no 10-minute slots for LST {lst} on {date}')
    # the hour start nearest the data
    starts = sorted({s[1] - (s[0] - 1) * exclusions.SLOT_S for s in slots})
    t0 = min(starts, key=lambda s: abs(s + 3 * exclusions.SLOT_S - np.median(unix)))
    k = np.floor((unix - t0) / exclusions.SLOT_S).astype(int)
    outside = int(np.sum((k < 0) | (k >= exclusions.LST_HOUR_SLOTS)))
    k = np.clip(k, 0, exclusions.LST_HOUR_SLOTS - 1)
    return k, outside, {'lst_hour_start_utc': time.strftime('%Y-%m-%dT%H:%M:%S', time.gmtime(t0)) + 'Z',
                        'slot_s': exclusions.SLOT_S, 'snapshots_outside_hour': outside}


def slant_factor_sq(elevation_deg):
    """M^2 = 1 / cos^2(chi'), sin(chi') = R_E cos(el) / (R_E + h): slant over vertical, squared, for a layer at LAYER_HEIGHT_M."""
    el = np.radians(np.asarray(elevation_deg, float))
    s = EARTH_RADIUS_M * np.cos(el) / (EARTH_RADIUS_M + LAYER_HEIGHT_M)
    return 1.0 / (1.0 - s ** 2)


def _wrap(x):
    return (x + np.pi) % (2 * np.pi) - np.pi


# ---- structure functions ---------------------------------------------------------------------------------------------------------
def pair_D(x, m):
    """x (A, T) values, m (A, T) bool.  Each antenna's mean over its valid snapshots is subtracted; returns D (A, A), the mean
    squared difference over the pair's common valid snapshots, and N (A, A), their number."""
    mf = m.astype(float)
    n = mf.sum(axis=1)
    xm = np.where(m, x, 0.0)
    mu = np.divide(xm.sum(axis=1), n, out=np.zeros_like(n), where=n > 0)
    xc = np.where(m, x - mu[:, None], 0.0)
    s2 = (xc ** 2) @ mf.T
    X = xc @ xc.T
    N = mf @ mf.T
    with np.errstate(invalid='ignore', divide='ignore'):
        D = (s2 + s2.T - 2 * X) / N
    return D, N


def pair_geometry(enu):
    d = enu[:, None, :2] - enu[None, :, :2]
    r = np.hypot(d[..., 0], d[..., 1])
    th = np.mod(np.arctan2(d[..., 0], d[..., 1]), np.pi)            # position angle east of north, 0-180 deg
    return r, th


def bin_edges():
    return np.logspace(np.log10(BIN_MIN_M), np.log10(BIN_MAX_M), N_LOG_BINS + 1)


def median_error(x):
    """The standard error of a sample median without a distributional assumption: half the distance between the sample
    quantiles at 0.5 -/+ 0.5 / sqrt(n), the order statistics n/2 -/+ sqrt(n)/2 that bound the median's binomial (sign-test)
    68% interval.  A bin's pair values are skewed and heavy-tailed (one antenna's bad solutions put values 1000 times the
    median into it), so 1.2533 std / sqrt(n), the normal-theory error of a median, overstated it up to 1000-fold (review
    2026-12-08)."""
    x = np.asarray(x, float)
    n = len(x)
    if n < 2:
        return float('nan')
    h = 0.5 / math.sqrt(n)
    lo, hi = np.quantile(x, [0.5 - h, 0.5 + h])
    return float(0.5 * (hi - lo))


def binned(D, N, r, use, th=None, angle_bins=False):
    """Bin the pairs (i < j, both antennas in use, N >= 2, BIN_MIN_M <= r < BIN_MAX_M) by length (and position angle).  Returns
    a list of bins: dict(r_lo, r_hi, r_med, n_pairs, D (median), D_err (median_error), [th_lo, th_hi, th_med])."""
    iu = np.triu_indices(D.shape[0], 1)
    sel = use[iu[0]] & use[iu[1]] & (N[iu] >= 2) & np.isfinite(D[iu]) & (r[iu] >= BIN_MIN_M) & (r[iu] < BIN_MAX_M)
    dv, rv = D[iu][sel], r[iu][sel]
    tv = th[iu][sel] if th is not None else None
    edges = bin_edges()
    out = []
    ib = np.clip(np.searchsorted(edges, rv, side='right') - 1, 0, N_LOG_BINS - 1)
    if angle_bins:
        ia = np.clip((tv / (np.pi / N_ANGLE_BINS)).astype(int), 0, N_ANGLE_BINS - 1)
    for k in range(N_LOG_BINS):
        for a in (range(N_ANGLE_BINS) if angle_bins else [None]):
            s = ib == k if a is None else (ib == k) & (ia == a)
            n = int(s.sum())
            if n < MIN_PAIRS_PER_BIN:
                continue
            x = dv[s]
            b = dict(r_lo=float(edges[k]), r_hi=float(edges[k + 1]), r_med=float(np.median(rv[s])), n_pairs=n,
                     D=float(np.median(x)), D_err=median_error(x))
            if a is not None:
                b.update(th_lo=float(a * 180.0 / N_ANGLE_BINS), th_hi=float((a + 1) * 180.0 / N_ANGLE_BINS),
                         th_med=float(np.degrees(np.median(tv[s]))))
            out.append(b)
    return out


def interp_at(bins, r0=D_AT_M):
    """D at r0 by log-log interpolation between the two bins around it (never extrapolated); (D, formal error) or (nan, nan)."""
    b = sorted([x for x in bins if x['D'] > 0 and np.isfinite(x['D'])], key=lambda x: x['r_med'])
    for lo, hi in zip(b[:-1], b[1:]):
        if lo['r_med'] <= r0 <= hi['r_med']:
            f = (math.log(r0) - math.log(lo['r_med'])) / (math.log(hi['r_med']) - math.log(lo['r_med']))
            val = math.exp((1 - f) * math.log(lo['D']) + f * math.log(hi['D']))
            rel = math.hypot((1 - f) * lo['D_err'] / lo['D'], f * hi['D_err'] / hi['D'])
            return val, val * rel
    return float('nan'), float('nan')


def fit_power_law(r, D, beta_fixed=None, th=None):
    """Least squares in log space of D = (r g(th) / r_diff)^beta + N; g = 1 (isotropic) unless th is given, then
    g = sqrt(cos^2(th - psi) / q + q sin^2(th - psi)) (psi: direction of least phase change).  Returns a dict with the values,
    the formal covariance of (ln r_diff, beta, ln N[, ln q, psi]) scaled by the residual variance, and the residuals."""
    from scipy.optimize import least_squares
    r, D = np.asarray(r, float), np.asarray(D, float)
    ok = np.isfinite(r) & np.isfinite(D) & (D > 0) & (r > 0)
    aniso = th is not None
    npar = (2 if beta_fixed is not None else 3) + (2 if aniso else 0)
    if ok.sum() < npar + 2:
        return {'ok': False, 'reason': f'{int(ok.sum())} usable bins, fewer than {npar + 2}'}
    lr, lD = np.log(r[ok]), np.log(D[ok])
    tt = np.asarray(th, float)[ok] if aniso else None

    def unpack(p):
        lrd = p[0]
        beta = beta_fixed if beta_fixed is not None else p[1]
        lN = p[1] if beta_fixed is not None else p[2]
        lq, psi = (p[-2], p[-1]) if aniso else (0.0, 0.0)
        return lrd, beta, lN, lq, psi

    def model(p):
        lrd, beta, lN, lq, psi = unpack(p)
        lg = 0.0
        if aniso:
            q = math.exp(lq)
            lg = 0.5 * np.log(np.cos(tt - psi) ** 2 / q + q * np.sin(tt - psi) ** 2)
        return np.logaddexp(beta * (lr + lg - lrd), lN)

    lo_b = [math.log(1.0)] + ([] if beta_fixed is not None else [0.05]) + [math.log(1e-12)] + ([0.0, -10.0] if aniso else [])
    hi_b = [math.log(1e9)] + ([] if beta_fixed is not None else [4.0]) + [math.log(1e3)] + ([math.log(50.0), 10.0] if aniso else [])
    N0 = max(float(np.min(D[ok])) * 0.5, 1e-12)
    best = None
    for b0 in ([beta_fixed] if beta_fixed is not None else [1.0, 1.6, 2.0]):
        for psi0 in (np.radians(np.arange(0, 180, 30)) if aniso else [None]):
            top = np.argmax(lr)
            excess = max(math.exp(lD[top]) - N0, math.exp(lD[top]) * 0.5)
            lrd0 = float(np.clip(lr[top] - math.log(excess) / b0, lo_b[0] + 1e-6, hi_b[0] - 1e-6))
            p0 = [lrd0] + ([] if beta_fixed is not None else [b0]) + [math.log(N0)] + ([math.log(2.0), psi0] if aniso else [])
            try:
                res = least_squares(lambda p: model(p) - lD, p0, bounds=(lo_b, hi_b), method='trf', x_scale='jac',
                                    max_nfev=2000)
            except Exception as e:                      # pragma: no cover
                continue
            if best is None or res.cost < best.cost:
                best = res
    if best is None:
        return {'ok': False, 'reason': 'the fit did not run'}
    n, p = len(lD), len(best.x)
    names = (['ln_r_diff'] + ([] if beta_fixed is not None else ['beta']) + ['ln_noise_floor']
             + (['ln_q', 'psi_rad'] if aniso else []))
    resid = best.fun
    s2 = float(np.sum(resid ** 2) / max(n - p, 1))
    try:
        cov = np.linalg.inv(best.jac.T @ best.jac) * s2
    except np.linalg.LinAlgError:
        cov = np.full((p, p), np.nan)
    if not (np.all(np.isfinite(cov)) and np.all(np.diag(cov) >= 0)):
        cov = np.full((p, p), np.nan)                   # a failed covariance gives NaN errors, never 0 (review 2026-12-08)
    sd = np.sqrt(np.diag(cov))
    lrd, beta, lN, lq, psi = unpack(best.x)
    shown = {'ln_r_diff': ('r_diff', math.exp, ' m'), 'beta': ('beta', float, ''),
             'ln_noise_floor': ('noise floor', math.exp, ' rad^2'), 'ln_q': ('q', math.exp, ''),
             'psi_rad': ('psi', float, ' rad')}
    at_bound, gated = [], []
    for i in range(p):
        for side, b in (('lower', lo_b[i]), ('upper', hi_b[i])):
            if abs(best.x[i] - b) < 1e-6:
                lab, f, unit = shown[names[i]]
                at_bound.append(f'{lab} {f(best.x[i]):.4g}{unit} at its {side} bound')
                # The floor at its lower bound is a floor of zero, inside the model's range (N >= 0): the bound exists only
                # because the fit works in ln N, and no fitted value depends on it.  Every other bound is a limit of the fit
                # that the headline values would follow, so the measurement gate refuses those (measurement_gate).
                if not (names[i] == 'ln_noise_floor' and side == 'lower'):
                    gated.append(at_bound[-1])
    free = beta_fixed is None
    out = {'ok': bool(best.success), 'reason': '' if best.success else best.message, 'r_diff_m': math.exp(lrd),
           'ln_r_diff_err': float(sd[0]), 'beta': float(beta), 'beta_err': float(sd[1]) if free else float('nan'),
           'noise_floor': math.exp(lN), 'cov_ln_r_beta': float(cov[0, 1]) if free else float('nan'),
           'parameter_names': names, 'cov': cov.tolist(),
           'rms_log_residual': float(math.sqrt(np.mean(resid ** 2))), 'n_bins': int(n),
           'r_fit_min_m': float(np.min(r[ok])), 'r_fit_max_m': float(np.max(r[ok])),
           'parameters_at_bound': at_bound, 'bounds_gated': gated, 'residual_log': [float(x) for x in resid], 'r_used': [float(x) for x in r[ok]]}
    if aniso:
        out['q'] = math.exp(lq)
        out['q_err'] = out['q'] * float(sd[-2])
        out['psi_deg'] = float(np.degrees(psi) % 180.0)
        out['psi_err_deg'] = float(np.degrees(sd[-1]))
    return out


def _propagate(fit, grad):
    """The formal error of a function of the fitted parameters from their FULL covariance (review 2026-12-08: ln r_diff and
    beta correlate at -0.97 to -0.99 on real hours, so errors propagated one parameter at a time overstate the error at 1 km
    six-fold).  grad: {parameter name: derivative}; parameters not named have derivative 0.  NaN when the covariance failed."""
    names = fit.get('parameter_names') or []
    C = np.asarray(fit.get('cov', []), float)
    if not names or C.shape != (len(names), len(names)) or not np.all(np.isfinite(C)):
        return float('nan')
    g = np.array([float(grad.get(n_, 0.0)) for n_ in names])
    v = float(g @ C @ g)
    return math.sqrt(v) if v >= 0 else float('nan')


def fit_D_at(fit, r0=D_AT_M):
    """The fitted curve (r0 / r_diff)^beta + N at r0 and its formal error (full covariance); isotropic fits only."""
    P = (r0 / fit['r_diff_m']) ** fit['beta']
    N = fit['noise_floor']
    err = _propagate(fit, {'ln_r_diff': -fit['beta'] * P, 'beta': math.log(r0 / fit['r_diff_m']) * P, 'ln_noise_floor': N})
    return P + N, err


def rdiff_at(fit, freq_hz, m2=1.0):
    """r_diff at freq_hz (m) and its relative formal error (full covariance) from a 60 MHz fit, optionally vertical (divide D
    by m2): r_diff scales as nu^(2/beta) and as m2^(1/beta)."""
    if not fit.get('ok') and 'r_diff_m' not in fit:
        return float('nan'), float('nan')
    beta, lr = fit['beta'], math.log(fit['r_diff_m'])
    c = (2.0 * math.log(freq_hz / REFERENCE_FREQ_HZ) + math.log(m2))
    val = math.exp(lr + c / beta)
    return val, _propagate(fit, {'ln_r_diff': 1.0, 'beta': -c / beta ** 2})


# ---- the joint fit across subbands -----------------------------------------------------------------------------------------------
def _snapshot_objective(ph, w, c1, dT):
    """sum_b w cos(ph_b - c1_b dT) for each antenna (ph, w: (B, A); dT: (A,))."""
    return np.sum(w * np.cos(ph - c1[:, None] * dT[None, :]), axis=0)


def tec_fit(dphi, w, x1, xn, x3, block, third, low=None):
    """The joint fit (module docstring).  dphi (B, A, T) hour-mean-subtracted phases (rad), w (B, A, T) weights (0 = invalid),
    x1, xn, x3 (B,) the subbands' <1/nu>, <nu>, <1/nu^3>, block (T,) 10-minute block of each snapshot, third: fit the nu^-3
    term (the --third-order option), low (B,) bool: the subbands with a channel below THIRD_ORDER_BELOW_HZ.  The nu^-3 term
    is fitted PER ANTENNA AND SNAPSHOT, where that antenna has at least THIRD_ORDER_MIN_SUBBANDS valid subbands, one of them
    low (review 2026-12-08: an antenna valid only at 64-82 MHz had dT and e3 nearly degenerate and fitted 14.8 rad rms);
    elsewhere dT is fitted with the per-block delay and constant alone.  An antenna-snapshot needs 3 valid subbands.
    Returns dict(dT (A, T) milli-TECU, NaN where not determined; e3 (A, T) rad at 60 MHz, NaN where the term is not fitted;
    dtau_ns, dc (A, n_blocks); residual (B, A, T) rad; valid (A, T); third (A, T) where the nu^-3 term was fitted)."""
    B, A, T = dphi.shape
    c1 = -K_RAD_HZ_PER_TECU * TEC_SCALE * np.asarray(x1, float)          # rad per milli-TECU
    cn = 2 * np.pi * np.asarray(xn, float) * DELAY_SCALE_NS              # rad per ns
    c3 = REFERENCE_FREQ_HZ ** 3 * np.asarray(x3, float) if third else np.zeros(B)
    low = np.ones(B, bool) if low is None else np.asarray(low, bool)
    w = np.where(np.isfinite(dphi) & (w > 0), w, 0.0)
    ph = np.where(w > 0, dphi, 0.0)
    nval = (w > 0).sum(axis=0)
    use3 = (bool(third) & (nval >= THIRD_ORDER_MIN_SUBBANDS) & (w[low] > 0).any(axis=0)) if low.any() else np.zeros((A, T), bool)
    valid = nval >= 3
    w = w * valid[None]
    # -- start values: per snapshot the better of the grid's best dT and the previous snapshot's dT, then 1-D Newton
    grid = np.arange(-TEC_GRID_HALF_RANGE_MTECU, TEC_GRID_HALF_RANGE_MTECU + TEC_GRID_STEP_MTECU / 2, TEC_GRID_STEP_MTECU)
    dT = np.zeros((A, T))
    prev = np.zeros(A)
    cg = c1[:, None] * grid[None, :]                                    # (B, G)
    for t in range(T):
        wt, pt = w[:, :, t], ph[:, :, t]
        if not wt.any():
            continue
        L = np.einsum('ba,bag->ag', wt, np.cos(pt[:, :, None] - cg[:, None, :]))
        gbest = grid[np.argmax(L, axis=1)]
        use_prev = _snapshot_objective(pt, wt, c1, prev) > _snapshot_objective(pt, wt, c1, gbest)
        x = np.where(use_prev, prev, gbest)
        for _ in range(6):
            r = pt - c1[:, None] * x[None, :]
            g1 = np.sum(wt * np.sin(r) * c1[:, None], axis=0)
            h1 = np.sum(wt * np.maximum(np.cos(r), CURVATURE_FLOOR) * c1[:, None] ** 2, axis=0)
            x = x + np.divide(g1, h1, out=np.zeros(A), where=h1 > 0)
        dT[:, t] = np.where(valid[:, t], x, 0.0)
        prev = np.where(valid[:, t], x, prev)
    # -- joint Gauss-Newton per antenna and block (Schur complement over the per-snapshot parameters)
    nb = int(block.max()) + 1 if T else 0
    e3 = np.zeros((A, T))
    dtau = np.zeros((A, nb))
    dc = np.zeros((A, nb))
    onehot = np.zeros((T, nb))
    onehot[np.arange(T), block] = 1.0

    def objective(dT_, e3_, dtau_, dc_):
        m = (c1[:, None, None] * dT_[None] + c3[:, None, None] * e3_[None] + cn[:, None, None] * dtau_[:, block][None]
             + dc_[:, block][None])
        f = np.sum(w * np.cos(ph - m), axis=0)                          # (A, T)
        return f @ onehot                                               # per (antenna, block)

    J1, J3 = c1[:, None, None], c3[:, None, None] * use3[None]         # the nu^-3 term only where use3
    Jn = cn[:, None, None]
    for _ in range(NEWTON_ITERATIONS):
        m = c1[:, None, None] * dT[None] + c3[:, None, None] * e3[None] + Jn * dtau[:, block][None] + dc[:, block][None]
        r = ph - m
        ws = w * np.sin(r)
        wc = w * np.maximum(np.cos(r), CURVATURE_FLOOR)
        # per snapshot: H_tt (p x p), g_t (p), coupling H_tf (p x 2)
        h11 = np.sum(wc * J1 ** 2, axis=0)
        g1 = np.sum(ws * J1, axis=0)
        h1n = np.sum(wc * J1 * Jn, axis=0)
        h1c = np.sum(wc * J1, axis=0)
        if third:
            h33 = np.sum(wc * J3 ** 2, axis=0)
            h13 = np.sum(wc * J1 * J3, axis=0)
            g3 = np.sum(ws * J3, axis=0)
            h3n = np.sum(wc * J3 * Jn, axis=0)
            h3c = np.sum(wc * J3, axis=0)
            det = h11 * h33 - h13 ** 2
            two = use3 & (det > 0)
            det = np.where(two, det, np.inf)
            inv1 = np.divide(1.0, h11, out=np.zeros_like(h11), where=h11 > 0)
            # where the term is not fitted (J3 = 0 there) the 2 x 2 inverse reduces to the dT-only one
            i11, i33, i13 = np.where(two, h33 / det, inv1), np.where(two, h11 / det, 0.0), np.where(two, -h13 / det, 0.0)
            # H_ft H_tt^-1 H_tf and H_ft H_tt^-1 g_t, summed over the block's snapshots
            a_n = i11 * h1n + i13 * h3n
            a_c = i11 * h1c + i13 * h3c
            b_n = i13 * h1n + i33 * h3n
            b_c = i13 * h1c + i33 * h3c
            s_nn = h1n * a_n + h3n * b_n
            s_nc = h1n * a_c + h3n * b_c
            s_cc = h1c * a_c + h3c * b_c
            u1 = i11 * g1 + i13 * g3
            u3 = i13 * g1 + i33 * g3
            t_n = h1n * u1 + h3n * u3
            t_c = h1c * u1 + h3c * u3
        else:
            inv = np.divide(1.0, h11, out=np.zeros_like(h11), where=h11 > 0)
            s_nn, s_nc, s_cc = h1n ** 2 * inv, h1n * h1c * inv, h1c ** 2 * inv
            t_n, t_c = h1n * g1 * inv, h1c * g1 * inv
        Hnn = np.sum(wc * Jn ** 2, axis=0) @ onehot - s_nn @ onehot
        Hnc = np.sum(wc * Jn, axis=0) @ onehot - s_nc @ onehot
        Hcc = np.sum(wc, axis=0) @ onehot - s_cc @ onehot
        gn = np.sum(ws * Jn, axis=0) @ onehot - t_n @ onehot
        gc = np.sum(ws, axis=0) @ onehot - t_c @ onehot
        dd = Hnn * Hcc - Hnc ** 2
        okb = dd > 1e-12 * np.maximum(Hnn * Hcc, 1e-300)
        dd = np.where(okb, dd, np.inf)
        d_tau = (Hcc * gn - Hnc * gc) / dd
        d_c = (Hnn * gc - Hnc * gn) / dd
        dtn, dcn = d_tau[:, block], d_c[:, block]
        rhs1 = g1 - h1n * dtn - h1c * dcn
        if third:
            rhs3 = g3 - h3n * dtn - h3c * dcn
            d_T = i11 * rhs1 + i13 * rhs3
            d_3 = i13 * rhs1 + i33 * rhs3
        else:
            d_T = np.divide(rhs1, h11, out=np.zeros_like(h11), where=h11 > 0)
            d_3 = np.zeros_like(d_T)
        f0 = objective(dT, e3, dtau, dc)
        step = np.ones((A, nb))
        accepted = np.zeros((A, nb), bool)
        for _h in range(5):
            sb = step[:, block]
            cand = (dT + sb * d_T, e3 + sb * d_3, dtau + step * d_tau, dc + step * d_c)
            f1 = objective(*cand)
            better = (f1 >= f0 - 1e-12) & ~accepted
            bb = better[:, block]
            dT, e3 = np.where(bb, cand[0], dT), np.where(bb, cand[1], e3)
            dtau, dc = np.where(better, cand[2], dtau), np.where(better, cand[3], dc)
            accepted |= better
            step = np.where(accepted, step, step * 0.5)
            if accepted.all():
                break
        if np.nanmax(np.abs(np.where(accepted[:, block], d_T, 0.0))) < 1e-7:
            break
    m = c1[:, None, None] * dT[None] + J3 * e3[None] + Jn * dtau[:, block][None] + dc[:, block][None]
    resid = np.where(w > 0, _wrap(ph - m), np.nan)
    return dict(dT=np.where(valid, dT, np.nan), e3=np.where(valid & use3, e3, np.nan), dtau_ns=dtau, dc=dc, residual=resid,
                valid=valid, third=valid & use3)


# ---- one source in one hour ------------------------------------------------------------------------------------------------------
def _curve(bins, fit=None, scale=1.0):
    rows = []
    for i, b in enumerate(bins):
        row = dict(b)
        row['D'] *= scale
        row['D_err'] *= scale
        if fit is not None and fit.get('ok') is not None and 'r_diff_m' in fit:
            fitted = ((b['r_med'] / fit['r_diff_m']) ** fit['beta'] + fit['noise_floor'])
            row['D_fit'] = fitted * scale
            row['residual_log'] = math.log(b['D'] / fitted) if b['D'] > 0 else float('nan')
        rows.append(row)
    return rows


def _jackknife(values):
    """Delete-one jackknife standard error; undefined (NaN) with fewer than two values or when a leave-one-out value is not
    finite (a failed leave-one-out fit makes the jackknife undefined, review 2026-12-08)."""
    v = np.asarray(list(values), float)
    n = len(v)
    if n < 2 or not np.all(np.isfinite(v)):
        return float('nan')
    return float(math.sqrt((n - 1) / n * np.sum((v - v.mean()) ** 2)))


def _ln_jackknife(values):
    v = np.asarray(list(values), float)
    if not np.all(np.isfinite(v) & (v > 0)):
        return float('nan')
    return _jackknife(np.log(v))


def _source_curve_D60(dT, valid, use_ant, r, th=None, angle_bins=False):
    D, N = pair_D(dT, valid & use_ant[:, None])
    conv = (K_RAD_HZ_PER_TECU * TEC_SCALE / REFERENCE_FREQ_HZ) ** 2      # milli-TECU^2 -> rad^2 at 60 MHz
    return binned(D * conv, N, r, use_ant, th=th, angle_bins=angle_bins)


def analyze_source(name, sub, grid, block, enu, third, block_terms=False):
    """One source over the hour's subbands (block_terms: the delay and constant per 10-minute block, the design's version;
    default once per hour).  sub: list (by frequency) of dict(band, nu, x1, xn, x3, Z (A, Tg) complex phasor on
    the grid or None, solved (Tg) bool, solved_fraction, converged_fraction, elevation (Tg), xy_var (A,), present)."""
    A = enu.shape[0]
    r, th = pair_geometry(enu)
    rec = {'source': name, 'admitted': False, 'reasons': []}
    solved_fr = {s['band']: s['solved_fraction'] for s in sub}
    rec['solved_fraction_by_subband'] = solved_fr
    rec['converged_fraction_by_subband'] = {s['band']: s['converged_fraction'] for s in sub}
    rec['solved_fraction_min'] = float(min(solved_fr.values())) if solved_fr else 0.0
    # recorded, not used for admission (review 2026-12-08)
    rec['converged_fraction_min'] = float(min(rec['converged_fraction_by_subband'].values())) if sub else 0.0
    el = np.full(len(grid), np.nan)
    if any(s['present'] for s in sub):
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)          # snapshots where no subband has the source
            el = np.nanmean(np.array([s['elevation'] for s in sub if s['present']]), axis=0)
    used_t = np.zeros(len(grid), bool)
    for s in sub:
        if s['present']:
            used_t |= s['solved']
    rec['snapshots_used'] = int(used_t.sum())
    if not used_t.any():
        rec['reasons'].append('never solved in this hour')
        return rec
    elu = el[used_t]
    rec['elevation_deg'] = {'min': float(np.nanmin(elu)), 'max': float(np.nanmax(elu)), 'mean': float(np.nanmean(elu))}
    m2 = float(np.nanmean(slant_factor_sq(elu)))
    rec['slant_factor_sq_mean'] = m2
    low = [b for b, f in solved_fr.items() if f < MIN_SOLVED_FRACTION]
    if low:
        rec['reasons'].append(f'solved in fewer than {MIN_SOLVED_FRACTION:.0%} of the snapshots in {", ".join(low)}')
    # hour-mean subtraction per subband and antenna
    B = len(sub)
    Tg = len(grid)
    dphi = np.full((B, A, Tg), np.nan)
    wgt = np.zeros((B, A, Tg))
    for i, s in enumerate(sub):
        if not s['present']:
            continue
        Z = np.where(s['solved'][None, :], s['Z'], 0)
        mm = Z.sum(axis=1)
        am = np.abs(mm)
        ok = (np.abs(Z) > 0) & (am > 0)[:, None]
        dphi[i] = np.where(ok, np.angle(Z * np.conj(mm / np.where(am > 0, am, 1.0))[:, None]), np.nan)
        wgt[i] = np.where(ok, np.abs(Z), 0.0)
    # per-subband structure functions (admission; the per-subband curves are kept)
    per = []
    for i, s in enumerate(sub):
        e = {'band': s['band'], 'freq_mean_hz': s['nu']}
        if not s['present']:
            e['reason'] = 'source not in this subband file'
            per.append(e)
            continue
        m = np.isfinite(dphi[i])
        nsol = max(int(s['solved'].sum()), 1)
        use = m.sum(axis=1) >= MIN_ANTENNA_FRACTION * nsol
        D, N = pair_D(np.nan_to_num(dphi[i]), m & use[:, None])
        bins = binned(D, N, r, use)
        fit = fit_power_law([b['r_med'] for b in bins], [b['D'] for b in bins])
        d1, d1e = interp_at(bins)
        xy = s['xy_var'][use]
        xy = xy[np.isfinite(xy)]
        e.update(antennas_used=int(use.sum()), D1km_rad2=d1, D1km_err_rad2=d1e,
                 D1km_scaled_60MHz_rad2=d1 * (s['nu'] / REFERENCE_FREQ_HZ) ** 2,
                 floor_rad2=fit.get('noise_floor', float('nan')), fit_ok=bool(fit.get('ok')), fit_reason=fit.get('reason', ''),
                 beta=fit.get('beta', float('nan')), r_diff_m=fit.get('r_diff_m', float('nan')),
                 fit_r_min_m=fit.get('r_fit_min_m', float('nan')), fit_r_max_m=fit.get('r_fit_max_m', float('nan')),
                 xy_phase_var_median_rad2=float(np.median(xy)) if xy.size else float('nan'),
                 xy_implied_floor_rad2=float(np.median(xy)) / 2.0 if xy.size else float('nan'),
                 excess_rad2=(d1 - fit['noise_floor']) if fit.get('ok') and np.isfinite(d1) else float('nan'),
                 curve=_curve(bins, fit if fit.get('ok') else None))
        per.append(e)
    rec['subbands'] = per
    # dispersive admission (design 4.5)
    ex = [(e['freq_mean_hz'], e.get('excess_rad2', float('nan'))) for e in per]
    bad = [e['band'] for e in per if not (np.isfinite(e.get('excess_rad2', float('nan'))) and e['excess_rad2'] > 0)]
    alpha = float('nan')
    if bad:
        rec['reasons'].append('D(1 km) minus the floor is not positive (or not measured) in ' + ', '.join(bad))
    elif len(ex) >= 2:
        lx = np.log([x[0] for x in ex])
        ly = np.log([x[1] for x in ex])
        alpha = float(np.polyfit(lx, ly, 1)[0])
        if abs(alpha - ALPHA_EXPECTED) > ALPHA_TOLERANCE:
            rec['reasons'].append(f'not dispersive: excess falls as nu^{alpha:.2f}, outside {ALPHA_EXPECTED:+.1f} '
                                  f'+/- {ALPHA_TOLERANCE}')
    else:
        rec['reasons'].append('fewer than two subbands for the frequency dependence')
    rec['alpha'] = alpha
    # joint fit across subbands (all present subbands: the primary value)
    admission = list(rec['reasons'])                    # the reasons before the joint fits (solved fraction, dispersive)
    present = [i for i, s in enumerate(sub) if s['present']]
    rec['third_order_term'] = False
    if len(present) < 3:
        rec['reasons'].append(f'{len(present)} subbands: too few for the joint fit')
        return rec
    iblock = block if block_terms else np.zeros_like(block)    # the blocks of the delay and constant (one for the hour)
    tf = tec_fit(dphi[present], wgt[present], [sub[i]['x1'] for i in present], [sub[i]['xn'] for i in present],
                 [sub[i]['x3'] for i in present], iblock, third, [sub[i]['freq_min_hz'] < THIRD_ORDER_BELOW_HZ for i in present])
    vT = np.isfinite(tf['dT'])
    use = vT.sum(axis=1) >= MIN_ANTENNA_FRACTION * max(int((vT.any(axis=0)).sum()), 1)
    rec['antennas_used'] = int(use.sum())
    used3 = tf['third'] & use[:, None]
    rec['third_order_term'] = bool(used3.any())
    rec['tec_fit'] = {'instrument_terms': INSTRUMENT_TERMS[bool(block_terms)],
                      'third_order_term': bool(used3.any()), 'third_order_requested': bool(third),
                      'third_order_antennas': int(used3.any(axis=1).sum()),
                      'third_order_fraction_of_antenna_snapshots': float(used3.sum() / max(int((vT & use[:, None]).sum()), 1)),
                      'snapshots_with_dT': int(vT.any(axis=0).sum()),
                      'residual_rms_rad_by_subband': {sub[i]['band']: float(np.sqrt(np.nanmean(tf['residual'][k] ** 2)))
                                                      for k, i in enumerate(present)},
                      'residual_fraction_above_half_pi': float(np.nanmean(np.abs(tf['residual']) > np.pi / 2)),
                      'dT_rms_mtecu': float(np.sqrt(np.nanmean(np.where(use[:, None], tf['dT'], np.nan) ** 2))),
                      'e3_rms_rad_60MHz': (float(np.sqrt(np.nanmean(np.where(used3, tf['e3'], np.nan) ** 2)))
                                           if used3.any() else None)}
    jv = _joint_values(tf['dT'], vT, use, r, block, m2, 'joint fit, all subbands')
    if 'fit' not in jv:
        rec['reasons'].extend(jv['reasons'])
        rec['curve_60MHz'] = jv['curve_60MHz']
        return rec
    fit, bins, blocks = jv.pop('fit'), jv.pop('bins'), jv.pop('blocks')
    rec['reasons'].extend(jv.pop('reasons'))
    rec.update(jv)
    # the second joint fit, subbands at or above SECOND_FIT_ABOVE_HZ only, without the nu^-3 term (review 2026-12-08: on two
    # real hours the two fits differed 1.5-6 fold in r_diff); the primary value stays the fit over all subbands
    hi = [i for i in present if sub[i]['freq_min_hz'] >= SECOND_FIT_ABOVE_HZ]
    a40 = {'subbands': [sub[i]['band'] for i in hi], 'reasons': list(admission)}
    if len(hi) < 3:
        a40['reasons'].append(f'{len(hi)} subbands at or above {SECOND_FIT_ABOVE_HZ / 1e6:.0f} MHz: too few for the joint fit')
    else:
        if hi == present and not rec['third_order_term']:           # the same fit
            jv2 = _joint_values(tf['dT'], vT, use, r, block, m2, 'joint fit, subbands above 40 MHz')
        else:
            tf2 = tec_fit(dphi[hi], wgt[hi], [sub[i]['x1'] for i in hi], [sub[i]['xn'] for i in hi],
                          [sub[i]['x3'] for i in hi], iblock, False)
            vT2 = np.isfinite(tf2['dT'])
            use2 = vT2.sum(axis=1) >= MIN_ANTENNA_FRACTION * max(int((vT2.any(axis=0)).sum()), 1)
            jv2 = _joint_values(tf2['dT'], vT2, use2, r, block, m2, 'joint fit, subbands above 40 MHz')
            a40['antennas_used'] = int(use2.sum())
        a40['reasons'].extend(jv2.pop('reasons'))
        for k in ('fit', 'bins', 'blocks'):
            jv2.pop(k, None)
        a40.update(jv2)
    a40['admitted'] = not a40['reasons']
    rec['above_40MHz'] = a40
    # secondary fits: beta fixed at FIXED_BETA, and elliptical contours
    fitb = fit_power_law([b['r_med'] for b in bins], [b['D'] for b in bins], beta_fixed=FIXED_BETA)
    bins2 = _source_curve_D60(np.nan_to_num(tf['dT']), vT, use, r, th=th, angle_bins=True)
    fita = fit_power_law([b['r_med'] for b in bins2], [b['D'] for b in bins2], th=[math.radians(b['th_med']) for b in bins2])
    rb60, _ = rdiff_at(fitb, REFERENCE_FREQ_HZ) if fitb.get('ok') else (float('nan'), None)
    rb60v, _ = rdiff_at(fitb, REFERENCE_FREQ_HZ, m2) if fitb.get('ok') else (float('nan'), None)
    rb150v, _ = rdiff_at(fitb, COMPARISON_FREQ_HZ, m2) if fitb.get('ok') else (float('nan'), None)
    # the anisotropy jackknife and the 10-minute values
    conv = (K_RAD_HZ_PER_TECU * TEC_SCALE / REFERENCE_FREQ_HZ) ** 2
    x = np.where(vT, np.nan_to_num(tf['dT']), 0.0)
    mu = np.divide(x.sum(axis=1), vT.sum(axis=1), out=np.zeros(A), where=vT.sum(axis=1) > 0)
    jq, jpsi, ten = [], [], []
    for k in blocks:
        keep = block != k
        if fita.get('ok'):
            bk2 = _source_curve_D60(np.nan_to_num(tf['dT']), vT & keep[None], use, r, th=th, angle_bins=True)
            fk2 = fit_power_law([b['r_med'] for b in bk2], [b['D'] for b in bk2], th=[math.radians(b['th_med']) for b in bk2])
            jq.append(fk2.get('q', float('nan')))
            jpsi.append(fk2.get('psi_deg', float('nan')))
        # the block's own value: D over the block's snapshots, hour mean subtracted
        sel = block == k
        xb = (x - mu[:, None])[:, sel]
        mb = (vT & use[:, None])[:, sel]
        Db, Nb = _pair_D_nocenter(xb, mb)
        dk = interp_at(binned(Db * conv, Nb, r, use))[0]
        m2k = float(np.nanmean(slant_factor_sq(el[sel & used_t]))) if np.any(sel & used_t) else float('nan')
        ten.append({'block': int(k) + 1, 'snapshots': int(sel.sum()), 'D1km_60MHz_slant_rad2': dk,
                    'D1km_60MHz_vertical_rad2': dk / m2k if np.isfinite(m2k) else float('nan')})
    psi_jk = float('nan')
    if jpsi and fita.get('ok'):
        psi_jk = _jackknife([((p - fita['psi_deg'] + 90.0) % 180.0) - 90.0 for p in jpsi])
    # diagnostic (review 2026-12-08): D(1 km) with each antenna's 10-minute-block mean subtracted instead of its hour mean
    mv = vT & use[:, None]
    xk = np.zeros_like(x)
    for k in blocks:
        sel = block == k
        nk = mv[:, sel].sum(axis=1)
        mk = np.divide(np.where(mv[:, sel], x[:, sel], 0.0).sum(axis=1), nk, out=np.zeros(A), where=nk > 0)
        xk[:, sel] = x[:, sel] - mk[:, None]
    Dk, Nk = _pair_D_nocenter(xk, mv)
    d_bm = interp_at(binned(Dk * conv, Nk, r, use))[0]
    # non-dispersive diagnostic: the 10-minute instrumental phase at 60 MHz (only with the per-block terms)
    if block_terms:
        phi_inst = 2 * np.pi * tf['dtau_ns'] * DELAY_SCALE_NS * REFERENCE_FREQ_HZ + tf['dc']
        present_blocks = np.zeros(tf['dc'].shape[1], bool)
        present_blocks[blocks] = True
        Di, Ni = pair_D(phi_inst, np.broadcast_to(present_blocks[None, :], phi_inst.shape) & use[:, None])
        nd_bins = binned(Di, Ni, r, use)
        nd = {'nondispersive_D1km_60MHz_rad2': interp_at(nd_bins)[0], 'nondispersive_curve': _curve(nd_bins)}
    else:
        nd = {'nondispersive_D1km_60MHz_rad2': None, 'nondispersive_curve': [],
              'nondispersive_reason': 'the delay and constant are held once per hour (--block-instrument-terms holds them per '
                                      '10-minute block and gives this diagnostic)'}
    rec.update({
        'admitted': not rec['reasons'],
        'r_diff_60MHz_fixed_beta_slant_m': rb60, 'r_diff_60MHz_fixed_beta_vertical_m': rb60v,
        'r_diff_150MHz_fixed_beta_vertical_m': rb150v,
        'D1km_60MHz_slant_blockmean_subtracted_rad2': d_bm,
        'D1km_60MHz_vertical_blockmean_subtracted_rad2': d_bm / m2,
        'anisotropy': ({'q': fita['q'], 'q_err_formal': fita['q_err'], 'q_err_jackknife': _jackknife(jq),
                        'psi_deg': fita['psi_deg'], 'psi_err_formal_deg': fita['psi_err_deg'], 'psi_err_jackknife_deg': psi_jk,
                        'beta': fita['beta'], 'r_diff_60MHz_slant_m': fita['r_diff_m'], 'n_bins': fita['n_bins'],
                        'parameters_at_bound': fita['parameters_at_bound']}
                       if fita.get('ok') else {'reason': fita.get('reason', 'fit failed')}),
        'field_angle_deg': None, 'field_angle_reason': FIELD_ANGLE_REASON,
        'tenmin': ten, 'curve_60MHz_angle_bins': _curve(bins2, None),
    })
    rec.update(nd)
    return rec


def _finite(v):
    return v is not None and isinstance(v, (int, float, np.integer, np.floating)) and bool(np.isfinite(v))


def measurement_gate(label, fit, values, jackknife_keys):
    """The conditions under which a fit gives NO MEASUREMENT (review 2026-12-08; objective conditions, no numeric threshold):
    a fitted parameter at a bound of the fit (except the floor at its lower bound, a floor of zero: fit_power_law), a
    jackknife error that is undefined or zero, or a headline value that is not finite.  values: {name: value} of the headline values and their errors; jackknife_keys: the names among them that are
    jackknife errors.  Returns the reasons (empty: measured)."""
    out = []
    if fit.get('bounds_gated'):
        out.append(f'{label}: fitted {"; ".join(fit["bounds_gated"])}')
    jk = [k for k in jackknife_keys if not (_finite(values.get(k)) and values[k] > 0)]
    if jk:
        out.append(f'{label}: jackknife error undefined or zero ({", ".join(jk)})')
    bad = [k for k, v in values.items() if k not in jackknife_keys and not _finite(v)]
    if bad:
        out.append(f'{label}: not finite ({", ".join(bad)})')
    return out


def _joint_values(dT, vT, use, r, block, m2, label):
    """The headline values of one joint fit: the binned D(r) at 60 MHz (slant) of the fitted dT, its fit, D(1 km) with the
    formal error from the fit's full covariance (the fitted curve's relative error at 1 km) and the jackknife over the
    10-minute blocks, beta, r_diff at 60 and 150 MHz (slant and vertical), the floor; and the gate's reasons."""
    x = np.nan_to_num(dT)
    bins = _source_curve_D60(x, vT, use, r)
    fit = fit_power_law([b['r_med'] for b in bins], [b['D'] for b in bins])
    if not fit.get('ok'):
        return {'reasons': [f'{label}: structure-function fit failed: {fit.get("reason")}'], 'curve_60MHz': _curve(bins)}
    d1 = interp_at(bins)[0]
    dfit, dfit_err = fit_D_at(fit)
    rel_f = dfit_err / dfit if dfit > 0 else float('nan')
    r60, r60e = rdiff_at(fit, REFERENCE_FREQ_HZ)
    r150, r150e = rdiff_at(fit, COMPARISON_FREQ_HZ)
    r60v, r60ve = rdiff_at(fit, REFERENCE_FREQ_HZ, m2)
    r150v, r150ve = rdiff_at(fit, COMPARISON_FREQ_HZ, m2)
    jk = {'D1km': [], 'beta': [], 'r60': [], 'r150': [], 'curves': {}}
    blocks = sorted(set(block[vT.any(axis=0)].tolist()))
    for k in blocks:
        keep = block != k
        bk = _source_curve_D60(x, vT & keep[None], use, r)
        jk['curves'][k] = bk
        fk = fit_power_law([b['r_med'] for b in bk], [b['D'] for b in bk])
        jk['D1km'].append(interp_at(bk)[0])
        jk['beta'].append(fk['beta'] if fk.get('ok') else float('nan'))
        jk['r60'].append(rdiff_at(fk, REFERENCE_FREQ_HZ, m2)[0] if fk.get('ok') else float('nan'))
        jk['r150'].append(rdiff_at(fk, COMPARISON_FREQ_HZ, m2)[0] if fk.get('ok') else float('nan'))
    ljd = _ln_jackknife(jk['D1km'])
    fl = fit['noise_floor']
    out = {
        'D1km_60MHz_slant_rad2': d1, 'D1km_60MHz_slant_err_formal_rad2': d1 * rel_f,
        'D1km_60MHz_slant_err_jackknife_rad2': d1 * ljd,
        'D1km_60MHz_vertical_rad2': d1 / m2, 'D1km_60MHz_vertical_err_formal_rad2': d1 / m2 * rel_f,
        'D1km_60MHz_vertical_err_jackknife_rad2': d1 / m2 * ljd,
        'D1km_60MHz_slant_fitted_curve_rad2': dfit,
        'beta': fit['beta'], 'beta_err_formal': fit['beta_err'], 'beta_err_jackknife': _jackknife(jk['beta']),
        'r_diff_60MHz_slant_m': r60, 'r_diff_60MHz_slant_err_formal_m': r60 * r60e,
        'r_diff_150MHz_slant_m': r150, 'r_diff_150MHz_slant_err_formal_m': r150 * r150e,
        'r_diff_60MHz_vertical_m': r60v, 'r_diff_60MHz_vertical_err_formal_m': r60v * r60ve,
        'r_diff_60MHz_vertical_err_jackknife_m': r60v * _ln_jackknife(jk['r60']),
        'r_diff_150MHz_vertical_m': r150v, 'r_diff_150MHz_vertical_err_formal_m': r150v * r150ve,
        'r_diff_150MHz_vertical_err_jackknife_m': r150v * _ln_jackknife(jk['r150']),
        'noise_floor_60MHz_rad2': fl, 'fit_rms_log_residual': fit['rms_log_residual'],
        'fit_parameters_at_bound': fit['parameters_at_bound'],
        # the fitted beta depends on the floor and on the baselines the fit used (review 2026-12-08): both recorded
        'fit_r_min_m': fit['r_fit_min_m'], 'fit_r_max_m': fit['r_fit_max_m'], 'fit_n_bins': fit['n_bins'],
        'noise_floor_fraction_of_D1km': fl / d1 if np.isfinite(d1) and d1 > 0 else float('nan'),
        'D1km_60MHz_slant_minus_floor_rad2': d1 - fl, 'D1km_60MHz_vertical_minus_floor_rad2': (d1 - fl) / m2,
        'curve_60MHz': _curve(bins, fit),
        'jackknife_curves_60MHz': {int(k) + 1: [{x_: b[x_] for x_ in ('r_lo', 'r_hi', 'r_med', 'n_pairs', 'D', 'D_err')}
                                                for b in v] for k, v in jk['curves'].items()},
    }
    head = ['D1km_60MHz_vertical_rad2', 'D1km_60MHz_vertical_err_formal_rad2', 'D1km_60MHz_vertical_err_jackknife_rad2',
            'beta', 'beta_err_formal', 'beta_err_jackknife', 'r_diff_60MHz_vertical_m', 'r_diff_60MHz_vertical_err_formal_m',
            'r_diff_60MHz_vertical_err_jackknife_m', 'r_diff_150MHz_vertical_m', 'r_diff_150MHz_vertical_err_formal_m',
            'r_diff_150MHz_vertical_err_jackknife_m', 'noise_floor_60MHz_rad2']
    out['reasons'] = measurement_gate(label, fit, {k: out[k] for k in head}, [k for k in head if 'jackknife' in k])
    out.update(fit=fit, bins=bins, blocks=blocks)
    return out


def _pair_D_nocenter(x, m):
    mf = m.astype(float)
    xc = np.where(m, x, 0.0)
    s2 = (xc ** 2) @ mf.T
    X = xc @ xc.T
    N = mf @ mf.T
    with np.errstate(invalid='ignore', divide='ignore'):
        return (s2 + s2.T - 2 * X) / N, N


def combine_sources(srcs, label='combined fit, all subbands', secondary=False):
    """The hour's combined value over admitted sources: geometric mean of the vertical curves (bins present for every source),
    fitted; D(1 km) as the geometric mean of the sources' values; jackknife over the blocks the same way.  The combined fit
    passes measurement_gate or the hour is 'no measurement' ('reasons').  secondary: the second fit's values only (no
    10-minute values, anisotropy or fixed-beta fit)."""
    ok = [s for s in srcs if s.get('admitted') and _finite(s.get('D1km_60MHz_vertical_rad2'))]
    out = {'n_sources': len(ok), 'sources': [s['source'] for s in ok], 'reasons': []}
    if not ok:
        out['reasons'].append('no admitted source')
        return out

    def comb_curve(curves, m2s):
        keyed = [{round(b['r_lo'], 6): b for b in c} for c in curves]
        common = sorted(set.intersection(*[set(k) for k in keyed]))
        rows = []
        for k in common:
            ds = [kd[k]['D'] / m2 for kd, m2 in zip(keyed, m2s)]
            if min(ds) <= 0:
                continue
            rmed = math.exp(np.mean([math.log(kd[k]['r_med']) for kd in keyed]))
            rel = math.sqrt(sum((kd[k]['D_err'] / kd[k]['D']) ** 2 for kd in keyed)) / len(keyed)
            dg = math.exp(np.mean(np.log(ds)))
            rows.append(dict(r_lo=keyed[0][k]['r_lo'], r_hi=keyed[0][k]['r_hi'], r_med=rmed, n_pairs=min(kd[k]['n_pairs'] for kd in keyed),
                             D=dg, D_err=dg * rel))
        return rows

    m2s = [s['slant_factor_sq_mean'] for s in ok]
    curve = comb_curve([s['curve_60MHz'] for s in ok], m2s)
    fit = fit_power_law([b['r_med'] for b in curve], [b['D'] for b in curve])
    d = [s['D1km_60MHz_vertical_rad2'] for s in ok]
    dcomb = math.exp(np.mean(np.log(d)))
    rel_f = math.sqrt(sum((s['D1km_60MHz_vertical_err_formal_rad2'] / s['D1km_60MHz_vertical_rad2']) ** 2 for s in ok)) / len(ok)
    blocks = sorted(set.intersection(*[set(s['jackknife_curves_60MHz']) for s in ok]))
    jd, jb, jr60, jr150 = [], [], [], []
    for k in blocks:
        ck = comb_curve([s['jackknife_curves_60MHz'][k] for s in ok], m2s)
        fk = fit_power_law([b['r_med'] for b in ck], [b['D'] for b in ck]) if ck else {'ok': False}
        jd.append(interp_at(ck)[0] if ck else float('nan'))
        jb.append(fk['beta'] if fk.get('ok') else float('nan'))
        jr60.append(rdiff_at(fk, REFERENCE_FREQ_HZ)[0] if fk.get('ok') else float('nan'))
        jr150.append(rdiff_at(fk, COMPARISON_FREQ_HZ)[0] if fk.get('ok') else float('nan'))
    dmf = [s.get('D1km_60MHz_vertical_minus_floor_rad2', float('nan')) for s in ok]
    dmf_comb = (math.exp(np.mean(np.log(dmf))) if all(np.isfinite(x) and x > 0 for x in dmf) else float('nan'))
    out.update({'D1km_60MHz_vertical_rad2': dcomb, 'D1km_60MHz_vertical_minus_floor_rad2': dmf_comb,
                'D1km_60MHz_vertical_err_formal_rad2': dcomb * rel_f,
                'D1km_60MHz_vertical_err_jackknife_rad2': dcomb * _ln_jackknife(jd),
                'curve_60MHz_vertical': _curve(curve, fit if fit.get('ok') else None)})
    if fit.get('ok'):
        r60, r60e = rdiff_at(fit, REFERENCE_FREQ_HZ)
        r150, r150e = rdiff_at(fit, COMPARISON_FREQ_HZ)
        out.update({'beta': fit['beta'], 'beta_err_formal': fit['beta_err'], 'beta_err_jackknife': _jackknife(jb),
                    'r_diff_60MHz_m': r60, 'r_diff_60MHz_err_formal_m': r60 * r60e,
                    'r_diff_60MHz_err_jackknife_m': r60 * _ln_jackknife(jr60),
                    'r_diff_150MHz_m': r150, 'r_diff_150MHz_err_formal_m': r150 * r150e,
                    'r_diff_150MHz_err_jackknife_m': r150 * _ln_jackknife(jr150),
                    'noise_floor_60MHz_vertical_rad2': fit['noise_floor'], 'fit_rms_log_residual': fit['rms_log_residual'],
                    'fit_parameters_at_bound': fit['parameters_at_bound'], 'fit_r_min_m': fit['r_fit_min_m'],
                    'fit_r_max_m': fit['r_fit_max_m'], 'fit_n_bins': fit['n_bins'],
                    'noise_floor_fraction_of_D1km': fit['noise_floor'] / dcomb if dcomb > 0 else float('nan')})
    else:
        out['fit_reason'] = fit.get('reason')
        out['reasons'].append(f'{label}: fit failed: {fit.get("reason")}')
    head = ['D1km_60MHz_vertical_rad2', 'D1km_60MHz_vertical_err_formal_rad2', 'D1km_60MHz_vertical_err_jackknife_rad2',
            'beta', 'beta_err_formal', 'beta_err_jackknife', 'r_diff_60MHz_m', 'r_diff_60MHz_err_formal_m',
            'r_diff_60MHz_err_jackknife_m', 'r_diff_150MHz_m', 'r_diff_150MHz_err_formal_m', 'r_diff_150MHz_err_jackknife_m',
            'noise_floor_60MHz_vertical_rad2']
    out['reasons'] += measurement_gate(label, fit if fit.get('ok') else {}, {k: out.get(k) for k in head},
                                       [k for k in head if 'jackknife' in k])
    if secondary:
        return out
    big = max(ok, key=lambda s: s['D1km_60MHz_vertical_rad2'])
    out['D1km_60MHz_vertical_largest'] = {'source': big['source'], 'value_rad2': big['D1km_60MHz_vertical_rad2']}
    bm = [s.get('D1km_60MHz_vertical_blockmean_subtracted_rad2', float('nan')) for s in ok]
    out['D1km_60MHz_vertical_blockmean_subtracted_rad2'] = (math.exp(np.mean(np.log(bm))) if all(_finite(x) and x > 0 for x in bm)
                                                            else float('nan'))
    fitb = fit_power_law([b['r_med'] for b in curve], [b['D'] for b in curve], beta_fixed=FIXED_BETA)
    if fitb.get('ok'):
        out['r_diff_60MHz_fixed_beta_m'] = rdiff_at(fitb, REFERENCE_FREQ_HZ)[0]
        out['r_diff_150MHz_fixed_beta_m'] = rdiff_at(fitb, COMPARISON_FREQ_HZ)[0]
    ten = []
    for k in range(1, 7):
        v = [t['D1km_60MHz_vertical_rad2'] for s in ok for t in s['tenmin'] if t['block'] == k and np.isfinite(t['D1km_60MHz_vertical_rad2'])
             and t['D1km_60MHz_vertical_rad2'] > 0]
        ten.append(math.exp(np.mean(np.log(v))) if len(v) == len(ok) else float('nan'))
    out['tenmin_D1km_60MHz_vertical_rad2'] = ten
    out['anisotropy_by_source'] = {s['source']: s.get('anisotropy') for s in ok}
    return out


def exclusion_status(lst, date, bands, decisions=None, skip=False):
    """Each subband's and the hour's (Full) exclusion status under data_decisions.csv (core.exclusions, default scope)."""
    if skip:
        return {'checked': False, 'reason': '--no-exclusions given'}
    from exopipe.phase3.core import exclusions as ex
    try:
        e = ex.Exclusions(path=decisions) if decisions else ex.Exclusions()
    except Exception as err:
        _refuse(f'exclusion list unreadable ({err}); give --decisions CSV, or --no-exclusions outside the pipeline')
    return {'checked': True, 'fingerprint': e.fingerprint(), 'excluded_subbands': [b for b in bands if e.is_excluded(lst, b, date)],
            'hour_excluded_full': bool(e.is_excluded(lst, 'Full', date)),
            'note': 'a measurement, not a co-add or a search: excluded hours are computed and marked (design section 1)'}


def analyze_hour(reduced, enu=None, pos_prov=None, excl=None, third_order=False, block_instrument_terms=False,
                 refused_subbands=None):
    """The hour record from its reduced products (one per subband).  third_order: fit the nu^-3 term (the --third-order
    option, for study; off by default after review 2026-12-08: on two real hours the fitted term was 0.21-0.23 rad rms at
    60 MHz and raised the floor 11-14 fold; tec_fit says where it enters).  block_instrument_terms: the delay and constant per
    10-minute block (the design's version; default once per hour).  refused_subbands: the band-hours left out after a refused
    reduction ({band, input, reason}), recorded."""
    if not reduced:
        _refuse('no reduced products for the hour')
    dates = {r['date'] for r in reduced}
    lsts = {r['lst'] for r in reduced}
    if len(dates) != 1 or len(lsts) != 1:
        _refuse(f'reduced products of more than one hour: dates {sorted(dates)}, LSTs {sorted(lsts)}')
    bands = [r['band'] for r in reduced]
    if len(set(bands)) != len(bands):
        _refuse(f'a subband given twice: {bands}')
    date, lst = dates.pop(), lsts.pop()
    ai0 = reduced[0]['arrays']['antenna_indices']
    for r in reduced[1:]:
        if not np.array_equal(r['arrays']['antenna_indices'], ai0):
            _refuse(f'{r["path"]}: antenna indices differ from {reduced[0]["path"]}')
    if enu is None:
        enu = reduced[0]['arrays']['positions_enu_m']
        for r in reduced[1:]:
            if np.max(np.abs(r['arrays']['positions_enu_m'] - enu)) > 1e-3:
                _refuse(f'{r["path"]}: antenna positions differ from {reduced[0]["path"]} by more than 1 mm (give --positions)')
        pos_prov = reduced[0]['prov'].get('antenna_positions')
    elif enu.shape != (len(ai0), 3):
        _refuse(f'positions for {enu.shape[0]} antennas, the products have {len(ai0)}')
    reduced = sorted(reduced, key=lambda r: float(np.nanmean(r['arrays']['frequencies_hz'])))
    grid, idx = time_grid([r['arrays']['times_mjd_seconds'] for r in reduced])
    block, outside, slot_prov = block_index(grid, lst, date)
    third = bool(third_order)
    names = []
    for r in reduced:
        for n in r['names']:
            if n not in names:
                names.append(n)
    A = len(ai0)
    sources = []
    for name in names:
        sub = []
        for r, ix in zip(reduced, idx):
            a = r['arrays']
            e = {'band': r['band'], 'present': name in r['names'], 'freq_min_hz': float(np.min(a['frequencies_hz']))}
            T = len(a['times_mjd_seconds'])
            if e['present']:
                s = r['names'].index(name)
                Z = np.zeros((A, len(grid)), complex)
                Z[:, ix] = a['phasor'][s]
                sol = np.zeros(len(grid), bool)
                sol[ix] = a['solved'][s]
                elv = np.full(len(grid), np.nan)
                elv[ix] = a['elevation_deg'][s]
                e.update(Z=Z, solved=sol, elevation=elv, solved_fraction=float(a['solved'][s].sum()) / T,
                         converged_fraction=float(a['converged'][s].sum()) / T, xy_var=a['xy_var'][s].astype(float),
                         nu=float(a['freq_mean_hz'][s]), x1=float(a['inv_freq_mean'][s]), xn=float(a['freq_mean_hz'][s]),
                         x3=float(a['inv_freq3_mean'][s]))
                if not np.isfinite(e['nu']):
                    e['present'] = False
            if not e['present']:
                e.update(solved_fraction=0.0, converged_fraction=0.0, solved=np.zeros(len(grid), bool),
                         nu=float(np.mean(a['frequencies_hz'])))
            sub.append(e)
        sources.append(analyze_source(name, sub, grid, block, enu, third, bool(block_instrument_terms)))
    comb = combine_sources(sources)
    a40 = [dict(s['above_40MHz'], source=s['source'], slant_factor_sq_mean=s['slant_factor_sq_mean']) for s in sources
           if 'above_40MHz' in s]
    comb40 = combine_sources(a40, 'combined fit, subbands above 40 MHz', secondary=True)
    comb40['status'] = 'measured' if comb40['n_sources'] and not comb40['reasons'] else 'no measurement'
    if comb40['status'] != 'measured':
        comb40['no_measurement_reasons'] = {s['source']: (s.get('above_40MHz') or s)['reasons'] or ['not admitted']
                                            for s in sources}
        if comb40['n_sources']:
            comb40['no_measurement_reasons']['combined'] = comb40['reasons']
    dt = float(np.median(np.diff(grid))) if len(grid) > 1 else 10.031
    rec = {'record': 'ionospheric diffractive scale, one hour', 'schema': RECORD_SCHEMA, 'created_utc': _utcnow(),
           'code': _code_version(fit=True), 'settings': _settings(fit=True), 'name_fields': NAME_FIELDS, 'date': date, 'lst': lst,
           'utc_start': _mjds_to_iso(grid[0] - dt / 2), 'utc_end': _mjds_to_iso(grid[-1] + dt / 2), 'n_snapshots': int(len(grid)),
           'ten_minute_slots': slot_prov, 'instrument_terms': INSTRUMENT_TERMS[bool(block_instrument_terms)],
           'refused_subbands': list(refused_subbands or []), 'third_order_requested': third,
           'third_order_term': any(s.get('third_order_term') for s in sources),
           'subbands': [{'band': r['band'], 'freq_min_hz': float(np.min(r['arrays']['frequencies_hz'])),
                         'freq_max_hz': float(np.max(r['arrays']['frequencies_hz'])), 'n_channels': int(len(r['arrays']['frequencies_hz'])),
                         'n_snapshots': int(len(r['arrays']['times_mjd_seconds'])), 'reduced_file': r['path'],
                         'reduced_sha256': r['sha256'], 'input_file': r['prov']['input']['path'],
                         'input_sha256': r['prov']['input']['sha256'], 'bandpass_table': r['prov'].get('bandpass_table')}
                        for r in reduced],
           'peel_settings': reduced[0]['prov'].get('peel_settings'), 'antenna_positions': pos_prov,
           'exclusion': excl or {'checked': False, 'reason': 'not requested'},
           'field_angle_reason': FIELD_ANGLE_REASON}
    from exopipe.common import config as cfg
    rec['subbands_missing'] = [b for b in cfg.ALL_SUBBANDS if b not in bands]
    rec['combined'] = comb
    rec['combined_above_40MHz'] = comb40
    rec['sources'] = sources
    if comb['n_sources'] and not comb['reasons']:
        rec['status'] = 'measured'
    else:
        rec['status'] = 'no measurement'
        rec['no_measurement_reasons'] = {s['source']: s['reasons'] or ['not admitted'] for s in sources}
        if comb['n_sources']:                     # admitted sources, but the combined fit failed the gate
            rec['no_measurement_reasons']['combined'] = comb['reasons']
    return rec


# ---- writing an hour -------------------------------------------------------------------------------------------------------------
SOURCE_COLUMNS = ['date', 'lst', 'source', 'admitted', 'reasons', 'elevation_min_deg', 'elevation_max_deg', 'slant_factor_sq_mean',
                  'solved_fraction_min', 'converged_fraction_min', 'antennas_used', 'snapshots_used', 'alpha',
                  'D1km_60MHz_slant_rad2', 'D1km_60MHz_slant_err_formal_rad2', 'D1km_60MHz_slant_err_jackknife_rad2',
                  'D1km_60MHz_vertical_rad2', 'D1km_60MHz_slant_minus_floor_rad2', 'D1km_60MHz_vertical_minus_floor_rad2',
                  'beta', 'beta_err_formal', 'beta_err_jackknife', 'r_diff_60MHz_slant_m',
                  'r_diff_60MHz_vertical_m', 'r_diff_60MHz_vertical_err_formal_m', 'r_diff_60MHz_vertical_err_jackknife_m',
                  'r_diff_150MHz_vertical_m', 'r_diff_150MHz_vertical_err_formal_m', 'r_diff_60MHz_fixed_beta_vertical_m',
                  'noise_floor_60MHz_rad2', 'noise_floor_fraction_of_D1km', 'fit_r_min_m', 'fit_r_max_m', 'fit_n_bins', 'q',
                  'psi_deg', 'field_angle_deg', 'nondispersive_D1km_60MHz_rad2', 'D1km_60MHz_slant_blockmean_subtracted_rad2',
                  'r_diff_150MHz_vertical_err_jackknife_m', 'third_order_term']


def _a40(k):
    """The column name of a second-fit (subbands above 40 MHz) value: the suffix goes before the unit."""
    for unit in ('_rad2', '_m'):
        if k.endswith(unit):
            return k[:-len(unit)] + '_above40MHz' + unit
    return k + '_above40MHz'


A40_SOURCE_KEYS = ['admitted', 'reasons', 'D1km_60MHz_slant_rad2', 'D1km_60MHz_slant_err_formal_rad2',
                   'D1km_60MHz_slant_err_jackknife_rad2', 'beta', 'beta_err_formal', 'beta_err_jackknife',
                   'r_diff_60MHz_vertical_m', 'r_diff_60MHz_vertical_err_jackknife_m', 'r_diff_150MHz_vertical_m',
                   'r_diff_150MHz_vertical_err_jackknife_m',
                   'noise_floor_60MHz_rad2', 'noise_floor_fraction_of_D1km']
A40_NIGHT_KEYS = ['D1km_60MHz_vertical_rad2', 'D1km_60MHz_vertical_err_formal_rad2', 'D1km_60MHz_vertical_err_jackknife_rad2',
                  'beta', 'beta_err_formal', 'beta_err_jackknife', 'r_diff_60MHz_m', 'r_diff_60MHz_err_jackknife_m',
                  'r_diff_150MHz_m', 'r_diff_150MHz_err_jackknife_m', 'noise_floor_60MHz_vertical_rad2',
                  'noise_floor_fraction_of_D1km']
SOURCE_COLUMNS += [_a40(k) for k in A40_SOURCE_KEYS]
DR_COLUMNS = ['date', 'lst', 'source', 'curve', 'freq_mean_hz', 'r_lo_m', 'r_hi_m', 'r_med_m', 'n_pairs', 'D_rad2', 'D_err_rad2',
              'D_fit_rad2', 'residual_log']
NIGHT_COLUMNS = ['date', 'lst', 'status', 'utc_start', 'utc_end', 'n_subbands', 'n_sources_admitted', 'sources_admitted',
                 'D1km_60MHz_vertical_rad2', 'D1km_60MHz_vertical_err_formal_rad2', 'D1km_60MHz_vertical_err_jackknife_rad2',
                 'D1km_60MHz_vertical_minus_floor_rad2', 'r_diff_60MHz_m', 'r_diff_60MHz_err_formal_m',
                 'r_diff_60MHz_err_jackknife_m', 'r_diff_150MHz_m', 'r_diff_150MHz_err_formal_m', 'r_diff_150MHz_err_jackknife_m',
                 'beta', 'beta_err_formal', 'beta_err_jackknife', 'r_diff_60MHz_fixed_beta_m', 'noise_floor_60MHz_vertical_rad2',
                 'noise_floor_fraction_of_D1km', 'fit_r_min_m', 'fit_r_max_m', 'D1km_60MHz_vertical_blockmean_subtracted_rad2',
                 'third_order_term', 'instrument_terms', 'refused_subbands', 'status_above40MHz'] + [
                     _a40(k) for k in A40_NIGHT_KEYS] + [
                 'reasons_above40MHz', 'hour_excluded_full', 'excluded_subbands', 'record', 'refusal', 'reasons']


def _fmt(v):
    if v is None:
        return ''
    if isinstance(v, (bool, np.bool_)):
        return 'true' if v else 'false'
    if isinstance(v, (float, np.floating)):
        return '' if not np.isfinite(v) else repr(float(v))
    if isinstance(v, (list, tuple)):
        return '; '.join(str(x) for x in v)
    return str(v)


def _csv_text(columns, rows, provenance):
    buf = io.StringIO()
    buf.write('# provenance: ' + json.dumps(provenance, default=str) + '\n')
    w = csv.writer(buf, lineterminator='\n')
    w.writerow(columns)
    for r in rows:
        w.writerow([_fmt(r.get(c)) for c in columns])
    return buf.getvalue()


def _json_default(o):
    if isinstance(o, (np.floating,)):
        return float(o) if np.isfinite(o) else None
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


def _clean(o):
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, (float, np.floating)):
        return float(o) if np.isfinite(o) else None
    return o


def source_rows(rec):
    rows = []
    for s in rec['sources']:
        an = s.get('anisotropy') or {}
        row = {k: s.get(k) for k in SOURCE_COLUMNS}
        row.update(date=rec['date'], lst=rec['lst'], reasons=s['reasons'],
                   elevation_min_deg=(s.get('elevation_deg') or {}).get('min'),
                   elevation_max_deg=(s.get('elevation_deg') or {}).get('max'),
                   q=an.get('q'), psi_deg=an.get('psi_deg'))
        a40 = s.get('above_40MHz') or {}
        row.update({_a40(k): a40.get(k) for k in A40_SOURCE_KEYS})
        rows.append(row)
    return rows


def dr_rows(rec):
    rows = []
    for s in rec['sources']:
        for b in s.get('curve_60MHz', []):
            rows.append(dict(date=rec['date'], lst=rec['lst'], source=s['source'], curve='joint_dTEC_60MHz_slant',
                             freq_mean_hz=REFERENCE_FREQ_HZ, r_lo_m=b['r_lo'], r_hi_m=b['r_hi'], r_med_m=b['r_med'],
                             n_pairs=b['n_pairs'], D_rad2=b['D'], D_err_rad2=b['D_err'], D_fit_rad2=b.get('D_fit'),
                             residual_log=b.get('residual_log')))
        for e in s.get('subbands', []):
            for b in e.get('curve', []):
                rows.append(dict(date=rec['date'], lst=rec['lst'], source=s['source'], curve=f'subband_{e["band"]}',
                                 freq_mean_hz=e['freq_mean_hz'], r_lo_m=b['r_lo'], r_hi_m=b['r_hi'], r_med_m=b['r_med'],
                                 n_pairs=b['n_pairs'], D_rad2=b['D'], D_err_rad2=b['D_err'], D_fit_rad2=b.get('D_fit'),
                                 residual_log=b.get('residual_log')))
    for b in rec['combined'].get('curve_60MHz_vertical', []):
        rows.append(dict(date=rec['date'], lst=rec['lst'], source='combined', curve='combined_60MHz_vertical',
                         freq_mean_hz=REFERENCE_FREQ_HZ, r_lo_m=b['r_lo'], r_hi_m=b['r_hi'], r_med_m=b['r_med'],
                         n_pairs=b['n_pairs'], D_rad2=b['D'], D_err_rad2=b['D_err'], D_fit_rad2=b.get('D_fit'),
                         residual_log=b.get('residual_log')))
    return rows


def night_row(rec, record_name):
    c = rec.get('combined', {})
    ex = rec.get('exclusion', {})
    measured = rec.get('status') == 'measured'
    reasons = '' if measured else json.dumps(rec.get('no_measurement_reasons', {}))
    c40 = rec.get('combined_above_40MHz') or {}
    m40 = c40.get('status') == 'measured'
    row = dict(date=rec['date'], lst=rec['lst'], status=rec['status'], utc_start=rec['utc_start'], utc_end=rec['utc_end'],
               n_subbands=len(rec['subbands']), n_sources_admitted=c.get('n_sources', 0), sources_admitted=c.get('sources', []),
               hour_excluded_full=ex.get('hour_excluded_full') if ex.get('checked') else None,
               excluded_subbands=ex.get('excluded_subbands') if ex.get('checked') else None, record=record_name,
               reasons=reasons, third_order_term=rec.get('third_order_term'), instrument_terms=rec.get('instrument_terms'),
               refused_subbands=json.dumps(rec.get('refused_subbands') or []), status_above40MHz=c40.get('status'),
               reasons_above40MHz='' if m40 else json.dumps(c40.get('no_measurement_reasons', {})))
    if measured:                                   # a 'no measurement' hour has reasons, never a value
        row.update({k: c.get(k) for k in NIGHT_COLUMNS if k in c and k != 'reasons'})
    if m40:
        row.update({_a40(k): c40.get(k) for k in A40_NIGHT_KEYS})
    return row


def _provenance_short(rec):
    return {'product': 'diffractive scale', 'code': rec['code'], 'created_utc': rec['created_utc'], 'date': rec['date'],
            'lst': rec['lst'], 'inputs': [{'band': s['band'], 'input_file': s['input_file'], 'input_sha256': s['input_sha256'],
                                           'reduced_sha256': s['reduced_sha256'], 'bandpass_table': s['bandpass_table']}
                                          for s in rec['subbands']],
            'peel_settings': rec['peel_settings'], 'antenna_positions': rec['antenna_positions'], 'settings': rec['settings'],
            'exclusion': rec['exclusion']}


def write_hour(rec, out_dir, plot=True, extra=None):
    """The hour's products (record JSON, per-source CSV, D(r) CSV, plot PNG), placed together (placement.atomic_many) with
    ``extra`` ({path: bytes}, the reduced band-hours of a ``run``)."""
    extra = extra or {}
    from exopipe.phase3.core import placement
    epoch = rec['utc_start'].replace('-', '').replace(':', '')[:15]
    names = {k: product_name(k, 'Full', lst=rec['lst'], epoch=epoch, ext=e)
             for k, e in (('record', '.json'), ('sources', '.csv'), ('dr', '.csv'), ('plot', '.png'))}
    if not plot:
        names.pop('plot')
    os.makedirs(out_dir, exist_ok=True)
    dsts = {k: os.path.join(out_dir, n) for k, n in names.items()}
    rec['products'] = {k: os.path.basename(v) for k, v in dsts.items()}
    prov = _provenance_short(rec)
    texts = {'record': json.dumps(_clean(rec), indent=1, default=_json_default, allow_nan=False) + '\n',
             'sources': _csv_text(SOURCE_COLUMNS, source_rows(rec), prov),
             'dr': _csv_text(DR_COLUMNS, dr_rows(rec), prov)}
    for d in extra:
        os.makedirs(os.path.dirname(d) or '.', exist_ok=True)
    with placement.atomic_many(list(extra) + list(dsts.values())) as tmps:
        for d, raw in extra.items():
            _write_bytes_into(tmps[d], raw, d)
        for k in ('record', 'sources', 'dr'):
            with open(tmps[dsts[k]], 'w', encoding='utf-8') as f:
                f.write(texts[k])
            with open(tmps[dsts[k]], encoding='utf-8') as f:
                if f.read() != texts[k]:
                    _refuse(f'{dsts[k]}: re-read differs from what was written')
        if plot:
            plot_hour(rec, tmps[dsts['plot']])
            if os.path.getsize(tmps[dsts['plot']]) < 1000:
                _refuse(f'{dsts["plot"]}: the plot was not written')
    return dsts


# ---- the diagnostic plot ---------------------------------------------------------------------------------------------------------
_SERIES = ['#2a78d6', '#eb6834', '#1baf7a']           # categorical slots 1-3 (measured, fit, floor)
_SEQ = ['#86b6ef', '#5598e7', '#2a78d6', '#1c5cab', '#104281', '#0d366b']   # sequential blue (steps 250-700), low -> high frequency
_INK, _MUTED = '#0b0b0b', '#52514e'


def plot_hour(rec, path):
    """Color diagnostic, one row per source: (a) D(r) at 60 MHz (slant) from the joint fit with the fitted power law and floor;
    (b) each subband's own D(r), scaled by (nu/60 MHz)^2, colored by frequency; (c) D / r^beta against position angle for
    baselines of 0.6-2.4 km with the fitted psi (the field direction is not drawn: FIELD_ANGLE_REASON)."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    srcs = rec['sources']
    n = max(len(srcs), 1)
    fig, axes = plt.subplots(n, 3, figsize=(15, 3.6 * n + 0.8), squeeze=False)
    fig.patch.set_facecolor('#fcfcfb')
    title = (f'Diffractive scale, LST {rec["lst"]} {rec["date"]} ({rec["utc_start"][:16]} to {rec["utc_end"][11:16]} UTC): '
             f'{rec["status"]}')
    c = rec.get('combined', {})
    if c.get('n_sources'):
        title += (f'; combined vertical D(1 km, 60 MHz) = {c["D1km_60MHz_vertical_rad2"]:.2e} rad$^2$, '
                  f'r$_{{diff}}$(60 MHz) = {c.get("r_diff_60MHz_m", float("nan")) / 1e3:.1f} km, beta = {c.get("beta", float("nan")):.2f}')
    fig.suptitle(title, fontsize=11, color=_INK)
    for row, s in enumerate(srcs):
        ax0, ax1, ax2 = axes[row]
        for ax in (ax0, ax1, ax2):
            ax.set_facecolor('#fcfcfb')
            ax.grid(True, which='both', color='#e4e3df', linewidth=0.6)
            ax.tick_params(colors=_MUTED, labelsize=8)
        status = 'admitted' if s.get('admitted') else 'not admitted: ' + '; '.join(s.get('reasons', []))
        status = textwrap.shorten(status, 230, placeholder=' ...')
        status = '\n'.join(textwrap.wrap(status, 66))         # stays within the left panel's width
        cv = s.get('curve_60MHz', [])
        if cv:
            r = np.array([b['r_med'] for b in cv])
            d = np.array([b['D'] for b in cv])
            e = np.array([b['D_err'] for b in cv])
            ax0.errorbar(r, d, yerr=e, fmt='o', ms=4, color=_SERIES[0], elinewidth=1, label='measured (bin median)')
            if s.get('beta') is not None and 'r_diff_60MHz_slant_m' in s:
                rr = np.logspace(np.log10(BIN_MIN_M), np.log10(BIN_MAX_M), 100)
                ax0.plot(rr, (rr / s['r_diff_60MHz_slant_m']) ** s['beta'] + s['noise_floor_60MHz_rad2'], color=_SERIES[1],
                         lw=2, label=f'fit: beta {s["beta"]:.2f}, r_diff {s["r_diff_60MHz_slant_m"] / 1e3:.1f} km (slant)')
                ax0.axhline(s['noise_floor_60MHz_rad2'], color=_SERIES[2], lw=1.5, ls='--', label='fitted floor N')
            ax0.set_xscale('log')
            ax0.set_yscale('log')
            ax0.legend(fontsize=7, loc='upper left')
        else:
            ax0.text(0.5, 0.5, 'no joint fit across subbands', ha='center', va='center', fontsize=9, color=_MUTED,
                     transform=ax0.transAxes)
            ax0.set_xticks([])
            ax0.set_yticks([])
        ax0.set_xlabel('baseline length (m)', fontsize=8, color=_MUTED)
        ax0.set_ylabel('D at 60 MHz, slant (rad$^2$)', fontsize=8, color=_MUTED)
        ax0.set_title(f'{s["source"]}: {status}', fontsize=8.5, color=_INK, loc='left')
        per = [e for e in s.get('subbands', []) if e.get('curve')]
        for i, e in enumerate(per):
            col = _SEQ[min(int(i * len(_SEQ) / max(len(per), 1)), len(_SEQ) - 1)]
            rr = [b['r_med'] for b in e['curve']]
            dd = [b['D'] * (e['freq_mean_hz'] / REFERENCE_FREQ_HZ) ** 2 for b in e['curve']]
            ax1.plot(rr, dd, '-', color=col, lw=1.5, label=e['band'] if (i == 0 or i == len(per) - 1) else None)
        if per:
            ax1.set_xscale('log')
            ax1.set_yscale('log')
            ax1.legend(fontsize=7, title='subband (light = low)', title_fontsize=7, loc='upper left')
        else:
            ax1.text(0.5, 0.5, 'no subband curves', ha='center', va='center', fontsize=9, color=_MUTED, transform=ax1.transAxes)
        ax1.set_xlabel('baseline length (m)', fontsize=8, color=_MUTED)
        ax1.set_ylabel('subband D x (nu / 60 MHz)$^2$ (rad$^2$)', fontsize=8, color=_MUTED)
        ab = [b for b in s.get('curve_60MHz_angle_bins', []) if 600 <= b['r_med'] <= 2400]
        if ab and s.get('beta'):
            th = np.array([b['th_med'] for b in ab])
            v = np.array([b['D'] / b['r_med'] ** s['beta'] for b in ab])
            ax2.plot(th, v / np.median(v), 'o', ms=4, color=_SERIES[0], label='bins 0.6-2.4 km')
            an = s.get('anisotropy') or {}
            if 'psi_deg' in an:
                ax2.axvline(an['psi_deg'], color=_SERIES[1], lw=2, label=f'psi {an["psi_deg"]:.0f} deg, q {an["q"]:.1f}')
            ax2.set_yscale('log')
            ax2.legend(fontsize=7, loc='upper left')
        else:
            ax2.text(0.5, 0.5, 'no anisotropy fit', ha='center', va='center', fontsize=9, color=_MUTED, transform=ax2.transAxes)
            ax2.set_yticks([])
        ax2.set_xlim(0, 180)
        ax2.set_title('field direction not drawn: no IGRF model', fontsize=8, color=_MUTED, loc='right')
        ax2.set_xlabel('baseline position angle (deg east of north)', fontsize=8, color=_MUTED)
        ax2.set_ylabel('D / r^beta, relative to median', fontsize=8, color=_MUTED)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(path, format='png', dpi=90, facecolor=fig.get_facecolor())
    plt.close(fig)


# =================================================================================================================================
# commands
# =================================================================================================================================
def fit_hour(paths, out_dir, positions_file=None, decisions=None, no_exclusions=False, plot=True, reduced_bytes=None,
             third_order=False, block_instrument_terms=False, refused_subbands=None):
    """Fit one hour from its reduced band-hours.  ``reduced_bytes`` ({path: bytes}): reduced products not yet on disk; they are
    placed together with the hour's products, so a refusal anywhere leaves nothing of this hour from this run."""
    reduced_bytes = reduced_bytes or {}
    reduced = [read_reduced(p, reduced_bytes.get(p)) for p in paths]
    enu = pos_prov = None
    if positions_file:
        pos = positions_from_file(positions_file)
        enu, pos_prov = antenna_enu(pos, reduced[0]['arrays']['antenna_indices'], positions_file)
    bands = [r['band'] for r in reduced]
    excl = exclusion_status(reduced[0]['lst'], reduced[0]['date'], bands, decisions, no_exclusions)
    rec = analyze_hour(reduced, enu, pos_prov, excl, third_order=third_order, block_instrument_terms=block_instrument_terms,
                       refused_subbands=refused_subbands)
    dsts = write_hour(rec, out_dir, plot=plot, extra=reduced_bytes)
    return rec, dsts


def find_peel_files(folders):
    """Sky peel-solution files in each folder, in <folder>/peeling_solutions/ and in <folder>/<band>/peeling_solutions/ (no
    deeper search: no recursive walks on Lustre)."""
    out = []
    for f in folders:
        pats = [os.path.join(f, '*_sky.npz'), os.path.join(f, 'peeling_solutions', '*_sky.npz'),
                os.path.join(f, '*', 'peeling_solutions', '*_sky.npz')]
        for p in pats:
            out.extend(glob.glob(p))
    out = sorted(set(os.path.abspath(p) for p in out))
    return [p for p in out if PEEL_NAME_RE.match(os.path.basename(p))]


def _refused_entry(path, err):
    """A band-hour left out after a refused reduction: its band (from the file name, when it has the peel-file form), input
    path and reason."""
    m = PEEL_NAME_RE.match(os.path.basename(path))
    return {'band': m.group('band') if m else None, 'input': os.path.abspath(path), 'reason': str(err)}


def run(folders, out_dir, positions_file=None, decisions=None, no_exclusions=False, workers=1, plot=True, log=print,
        third_order=False, block_instrument_terms=False):
    """Every hour found in the folders: reduce each band-hour, fit each hour, write one table per night.  A band-hour whose
    reduction is refused is left out of its hour, which is fitted from the remaining subbands; the record and the night table
    list it (refused_subbands) and nothing of it is written (review 2026-12-08: one bad file lost an hour's 11 good subbands).
    An hour's reduced products and hour products are placed together after its fit, so a refused fit, or an hour with no
    band-hour left, refuses the hour with nothing of it written by this run; an earlier run's record of the hour stays, and the
    night table reports the refusal with its reason beside that record's values.  Returns the number of refusals (hours and
    band-hours)."""
    files = find_peel_files(folders)
    if not files:
        _refuse(f'no <band>_<date>_<LST>_sky.npz files in {folders}')
    for f in files:
        if os.path.realpath(os.path.dirname(f)) == os.path.realpath(out_dir):
            _refuse(f'--out {out_dir} is an input folder: give a separate output directory')
    hours = {}
    for f in files:
        m = PEEL_NAME_RE.match(os.path.basename(f))
        hours.setdefault((m.group('date'), m.group('lst')), []).append(f)
    red_dir = os.path.join(out_dir, 'reduced')
    rows_by_night = {}
    refused = 0
    for (date, lst), fl in sorted(hours.items()):
        t0 = time.time()
        bad = []
        try:
            bands = [PEEL_NAME_RE.match(os.path.basename(x)).group('band') for x in fl]
            if len(set(bands)) != len(bands):
                _refuse(f'LST {lst} {date}: a subband appears in more than one folder ({sorted(bands)})')
            # every band-hour is reduced in memory; a refused band-hour is left out (listed, nothing of it written); the
            # reduced products are placed with the hour's products at the end, so a refused fit leaves nothing of the hour
            # from this run (an earlier run's record stays)
            results = []
            if workers > 1:
                from concurrent.futures import ProcessPoolExecutor
                with ProcessPoolExecutor(max_workers=min(workers, 6)) as ex:
                    futs = [(x, ex.submit(_reduce_worker, x, red_dir, positions_file)) for x in fl]
                    for x, fu in futs:
                        try:
                            results.append(fu.result())
                        except DiffScaleRefusal as e:
                            bad.append(_refused_entry(x, e))
            else:
                cache = {}
                for x in fl:
                    try:
                        results.append(reduce_in_memory(x, red_dir, positions_file, cache))
                    except DiffScaleRefusal as e:
                        bad.append(_refused_entry(x, e))
            for _, _, summ in results:
                log(f'reduced {summ["band"]} {date} {lst}: {summ["snapshots"]} snapshots, {summ["total_s"]} s')
            for e in bad:
                refused += 1
                log(f'REFUSED band-hour {e["band"]} {date} {lst} (left out of the hour; nothing of it written): {e["reason"]}')
            if not results:
                _refuse(f'LST {lst} {date}: no band-hour survived its content checks: '
                        + '; '.join(f'{e["band"]}: {e["reason"]}' for e in bad))
            reduced_bytes = {p: raw for p, raw, _ in results}
            rec, dsts = fit_hour(list(reduced_bytes), out_dir, positions_file, decisions, no_exclusions, plot, reduced_bytes,
                                 third_order, block_instrument_terms, bad)
            row = night_row(rec, os.path.basename(dsts['record']))
            log(f'hour {lst} {date}: {rec["status"]} ({time.time() - t0:.0f} s)')
        except DiffScaleRefusal as e:
            refused += 1
            row = dict(date=date, lst=lst, status='refused', refusal=str(e), reasons=str(e), refused_subbands=json.dumps(bad))
            log(f'REFUSED hour {lst} {date} (nothing of it written by this run): {e}')
        rows_by_night.setdefault(date, []).append(row)
    for date, rows in rows_by_night.items():
        write_night_table(out_dir, date, rows, folders, log)
    return refused


def find_reduced_files(folders):
    """Reduced band-hour products (diffscaleReduced_*.npz) in each folder and in <folder>/reduced/ (no deeper search)."""
    out = []
    for f in folders:
        for p in (os.path.join(f, TARGETS['reduced'] + '_*.npz'), os.path.join(f, 'reduced', TARGETS['reduced'] + '_*.npz')):
            out.extend(glob.glob(p))
    return sorted(set(os.path.abspath(p) for p in out))


def refit(folders, out_dir, positions_file=None, decisions=None, no_exclusions=False, plot=True, log=print, third_order=False,
          block_instrument_terms=False):
    """Fit and tabulate every hour from folders of reduced products, without the peel solutions (review 2026-12-08: under
    Gregg's decision 2 most nights keep only the reduced product).  Hours are grouped by the date and LST stored in each
    product; each hour is fitted and written as by 'run' (the reduced products are read, never rewritten), and one table per
    night is written.  A refused hour writes nothing of it; an earlier record stays and the night table reports the refusal.
    Returns the number of refused hours."""
    files = find_reduced_files(folders)
    if not files:
        _refuse(f'no {TARGETS["reduced"]}_*.npz files in {folders} or their reduced/ folders')
    for f in files:
        if os.path.realpath(os.path.dirname(f)) == os.path.realpath(out_dir):
            _refuse(f'--out {out_dir} holds the reduced inputs: give a separate output directory (or their parent)')
    hours = {}
    for f in files:
        try:
            with open(f, 'rb') as fh:                 # an ordinary read (no memory map on Lustre); only two scalars are parsed
                with np.load(io.BytesIO(fh.read()), allow_pickle=False) as z:
                    key = (str(z['date']), str(z['lst']))
        except Exception as e:                         # any failure to read a product refuses the command
            _refuse(f'{f}: not a readable reduced product ({e}); nothing was written')
        hours.setdefault(key, []).append(f)
    rows_by_night = {}
    refused = 0
    for (date, lst), fl in sorted(hours.items()):
        t0 = time.time()
        try:
            rec, dsts = fit_hour(fl, out_dir, positions_file, decisions, no_exclusions, plot, None, third_order,
                                 block_instrument_terms)
            row = night_row(rec, os.path.basename(dsts['record']))
            log(f'hour {lst} {date}: {rec["status"]} from {len(fl)} reduced subbands ({time.time() - t0:.0f} s)')
        except DiffScaleRefusal as e:
            refused += 1
            row = dict(date=date, lst=lst, status='refused', refusal=str(e), reasons=str(e))
            log(f'REFUSED hour {lst} {date} (nothing of it written by this run): {e}')
        rows_by_night.setdefault(date, []).append(row)
    for date, rows in rows_by_night.items():
        write_night_table(out_dir, date, rows, folders, log)
    return refused


def write_night_table(out_dir, date, run_rows, folders, log=print):
    """One table per night: a row for every hour record of that date in out_dir (this run's and earlier runs'), with this
    run's refusals.  A refused hour with an earlier record keeps that record's row and values (the record file stays), with
    the refusal and its reason in the 'refusal' column; a refused hour with no record has a row of status 'refused'.  Rows
    are in time order (UTC start), so the hour-to-hour behavior of the values reads down the table; a refused hour has no UTC span and follows
    the timed rows in LST order.  The table's name carries its number of hours, so a table of the same night with another
    count is superseded: it is removed after the new one is placed (it is this tool's own summary, rebuilt from the
    records)."""
    from exopipe.phase3.core import placement
    rows = {}
    for path in sorted(glob.glob(os.path.join(out_dir, TARGETS['record'] + '_Full_*.json'))):
        try:
            with open(path, encoding='utf-8') as f:
                rec = json.load(f)
        except (OSError, ValueError) as e:
            _refuse(f'hour record {path} unreadable ({e})')
        if rec.get('date') == date and rec.get('schema') == RECORD_SCHEMA:
            rows[rec['lst']] = night_row(rec, os.path.basename(path))
    for r in run_rows:
        if r['status'] == 'refused':
            old = rows.get(r['lst'])
            if old is not None:                   # the earlier record stays; its row carries this run's refusal
                why = r.get('refusal') or r.get('reasons')
                r = dict(old, refusal=f'this run refused the hour; the earlier record {old["record"]} stands: {why}')
            rows[r['lst']] = r
    ordered = sorted(rows.values(), key=lambda r: (not r.get('utc_start'), r.get('utc_start') or '', r['lst']))
    name = product_name('night', None, date=date, n_hours=len(ordered), ext='.csv')
    prov = {'product': 'diffractive scale, night table', 'code': _code_version(fit=True), 'created_utc': _utcnow(),
            'folders': [os.path.abspath(f) for f in folders], 'settings': _settings(fit=True)}
    text = _csv_text(NIGHT_COLUMNS, ordered, prov)
    dst = os.path.join(out_dir, name)
    with placement.atomic(dst, tag='diffscale') as tmp:
        with open(tmp, 'w', encoding='utf-8') as f:
            f.write(text)
    stem = name.split('_allsky_')[0] + '_allsky_' + date.replace('-', '') + '-' + date.replace('-', '') + '_N'
    for old in glob.glob(os.path.join(out_dir, stem + '*.csv')):
        if os.path.basename(old) != name:
            os.remove(old)
            log(f'night table {os.path.basename(old)} superseded by {name}: removed')
    log(f'night table {dst} ({len(ordered)} hours)')
    return dst


def no_hugepage_madvise():
    """numpy's huge-page madvise stalls in the kernel on these nodes (review 2026-12-08: reducing 5 sources took 25.9 s with
    it and 6.0 s without; the same as NUMPY_MADVISE_HUGEPAGE=0).  Turned off for this process when this numpy has the switch
    (numpy >= 1.20); returns whether it did."""
    f = getattr(getattr(getattr(np, 'core', None), 'multiarray', None), '_set_madvise_hugepage', None)
    if f is None:
        return False
    f(False)
    return True


def main(argv=None):
    no_hugepage_madvise()
    ap = argparse.ArgumentParser(prog='python -m exopipe.phase1.diffractive_scale',
                                 description='Ionospheric phase structure function and diffractive scale per hour from sky peel '
                                             'solutions (<band>_<date>_<LST>_sky.npz, schema 2).')
    sp = ap.add_subparsers(dest='cmd', required=True)
    for name, hlp in (('reduce', 'reduce band-hour peel-solution files'), ('fit', 'fit one hour from its reduced files'),
                      ('run', 'reduce and fit every hour in folders of peel solutions'),
                      ('refit', 'fit and tabulate every hour in folders of reduced products (no peel solutions needed)')):
        p = sp.add_parser(name, help=hlp)
        p.add_argument('inputs', nargs='+', help={'reduce': 'sky peel-solution files', 'fit': 'reduced .npz files of one hour',
                                                  'run': 'folders holding peel solutions',
                                                  'refit': 'folders holding diffscaleReduced_*.npz (or a reduced/ folder of '
                                                           'them)'}[name])
        p.add_argument('--out', required=True, help='output directory (never an input folder)')
        p.add_argument('--positions', help='antenna positions CSV (index,x_m,y_m,z_m ITRF or index,east_m,north_m,up_m), '
                                           'e.g. tests/fixtures/ovro_lwa_352_antenna_positions_itrf.csv in this repository '
                                           '(the 352 antennas in ITRF); default: the ANTENNA subtable of the bandpass table '
                                           'named in the peel metadata')
        if name in ('fit', 'run', 'refit'):
            p.add_argument('--decisions', help='data_decisions.csv for the exclusion status (default: the pipeline\'s)')
            p.add_argument('--no-exclusions', action='store_true', help='record no exclusion status (outside the pipeline)')
            p.add_argument('--no-plot', action='store_true', help='skip the PNG diagnostic')
            p.add_argument('--third-order', action='store_true',
                           help='fit the nu^-3 term (for study; off by default): per antenna and snapshot, where the antenna '
                                f'has {THIRD_ORDER_MIN_SUBBANDS} or more valid subbands, one of them below '
                                f'{THIRD_ORDER_BELOW_HZ / 1e6:.0f} MHz')
            p.add_argument('--block-instrument-terms', action='store_true',
                           help="hold each antenna's instrumental delay and constant per 10-minute block (the design's "
                                'version; default: once per hour)')
        if name == 'run':
            p.add_argument('--workers', type=int, default=1, help='parallel band-hour reductions (at most 6 on Lustre)')
    a = ap.parse_args(argv)
    try:
        if a.cmd == 'reduce':   # all inputs reduced in memory first; the good ones placed together, the refused ones listed
            cache = {}
            res, bad = [], []
            for x in a.inputs:
                try:
                    res.append(reduce_in_memory(x, a.out, a.positions, cache))
                except DiffScaleRefusal as e:
                    bad.append(_refused_entry(x, e))
            files = {}
            for d, raw, _ in res:
                if d in files:
                    _refuse(f'two inputs reduce to the same product {d}')
                files[d] = raw
            if files:
                place_together(files)
            for _, _, summ in res:
                print(json.dumps(summ))
            for e in bad:
                print(json.dumps({'refused': e['input'], 'band': e['band'], 'reason': e['reason']}))
                print(f'REFUSED: {e["input"]} (nothing of it written): {e["reason"]}', file=sys.stderr)
            return REFUSED_EXIT_CODE if bad else 0
        if a.cmd == 'fit':
            rec, dsts = fit_hour(a.inputs, a.out, a.positions, a.decisions, a.no_exclusions, not a.no_plot,
                                 third_order=a.third_order, block_instrument_terms=a.block_instrument_terms)
            c = rec['combined']
            print(json.dumps({'status': rec['status'], 'products': dsts, 'n_sources': c.get('n_sources'),
                              'D1km_60MHz_vertical_rad2': c.get('D1km_60MHz_vertical_rad2'),
                              'r_diff_60MHz_m': c.get('r_diff_60MHz_m'), 'beta': c.get('beta')}, default=_json_default))
            return 0
        if a.cmd == 'refit':
            n = refit(a.inputs, a.out, a.positions, a.decisions, a.no_exclusions, not a.no_plot, third_order=a.third_order,
                      block_instrument_terms=a.block_instrument_terms)
            return REFUSED_EXIT_CODE if n else 0
        n = run(a.inputs, a.out, a.positions, a.decisions, a.no_exclusions, a.workers, not a.no_plot, third_order=a.third_order,
                block_instrument_terms=a.block_instrument_terms)
        return REFUSED_EXIT_CODE if n else 0
    except DiffScaleRefusal as e:
        print(f'REFUSED: {e}', file=sys.stderr)
        return REFUSED_EXIT_CODE


if __name__ == '__main__':
    sys.exit(main())
