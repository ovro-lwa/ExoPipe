"""Part of process_subband's science imaging (step 6): the hour Stokes V product without each baseline's own-hour mean (peel-port item 9), kept
free of heavy imports so that it is tested without casacore, casatasks or PyBDSF (tests/test_hour_v_item9.py).

For every baseline, channel and cross-hand correlation (XY and YX), the plain unweighted mean of the unflagged, finite
samples over the hour's integrations is subtracted from every sample of that baseline, channel and correlation.  A flagged
or non-finite sample enters neither the mean's sum nor its count.  An entry with fewer such samples than max(2, MIN_FRAC x
the hour's integrations) gets no subtraction.

The mean is taken in the frame of the 10-second sets, where a signal fixed to the ground is the same number in every set
(the peel study's frame).  Each archived set is phased to the zenith of its own time, with each baseline's UVW fixed to the
ground, but the image stage re-phases the concatenated hour to one sky position with chgcentre before AOFlagger, and
chgcentre multiplies row r, channel k by exp(-s 2 pi i (w_new - w_old) nu_k / c) (s = +1 or -1, chgcentre's
convention, measured on every run).  The step therefore multiplies each sample by p = exp(s 2 pi i w nu_k / c), with w the row's present (post-
chgcentre) w and nu_k the channel's SPECTRAL_WINDOW frequency, takes the mean M of these products, and subtracts M conj(p).
When w_old is constant per baseline, its factor is common to all rows of a baseline and cancels, so the result is the
study's subtraction made before chgcentre, re-phased.  That condition is checked: right before chgcentre the image stage
measures each baseline's spread of w over the hour (record_input_frame, kept as the MS keyword FRAME_KEYWORD) and refuses the
hour there, so that the subband fails before chgcentre, when a spread exceeds W_SPREAD_TOL_M, a w is not finite, or the MS
has no record of its own (a resumed MS without one); the step checks the same record again before it writes anything.  No
chgcentre build is pinned (Gregg 2026-11-30, on a pin to one binary: "When that software os updated in the future it will
break the pipeline"): s is measured on every run.  Right before chgcentre, record_input_frame keeps a probe of PROBE_ROWS
cross-correlation rows (their w, and their values in the first and last channels, all four correlations) as the MS keyword
PROBE_KEYWORD; right after it, measure_chgcentre_sign reads the same rows again and finds the s for which every probe sample
with a nonzero, finite value equals the probe's value times exp(-s 2 pi i (w_new - w_old) nu / c), to SIGN_TOL relative.
It refuses the hour there, so that the subband fails, when neither sign fits (chgcentre did something other than that
rotation) or both do (no probe sample moved enough to tell); the record holds the measurement, and the step uses its s.
The record also names the chgcentre that ran (the first on PATH) and its sha256, as provenance only.

The result goes into a separate column, COLUMN, which only the hour V step images (pol V, category deep): image() writes it
just before that step's wsclean run and removes it right after (also when the step or the run fails), so the MS carries the
extra column (as large as its source column) only during that one run; the step refuses unless the MS's file system has
FREE_FACTOR x the column's value bytes plus WSCLEAN_OUTPUT_BYTES free (that refusal fails the subband too: free space is
transient, and a --resume_ms run retries it).  The step's record goes to the run's QA folder as JSON
(hour_v_own_mean_<subband>.json) and is image()'s return value, for the image header's provenance; none of it stays in the MS.  XX and YY are copied
unchanged, so Stokes I is unchanged; the flags are untouched.  The snapshot and 10-minute steps read the unmodified column:
an own-hour mean cannot be subtracted from data of another time resolution (Gregg 2026-11-29).  The estimator is the peel
study's (scripts/hour_mean_subtract.py --cross-only, its lines 79 and 133-137), so v2, the GPU pipeline and the study compute
the same number.  clv15 production keeps today's hour V product until the cutover."""
import hashlib
import json
import os
import shutil
import time

import numpy as np

from exopipe.common.exclusions import SubbandRefusal     # a refusal here refuses the subband (process_subband records it)
from exopipe.phase1 import image_grid

# the gates' names in a refused subband's record (exclusions.SubbandRefusal.step)
FRAME_STEP, SIGN_STEP, MEAN_STEP = ("hour V input-frame check", "chgcentre sign measurement", "hour V own-hour mean step")

# The step's v2-only rules are kept here, not in exopipe/common/pipeline_config.py: the dewarp content-test child imports
# production's pipeline_config.py, and gate G-D0b (lib/dewarp/steps_common.CHILD_MODULES) requires it to equal the branch
# text byte for byte.
# Off until v2 subtracts a destriated Stokes V Master (Gregg 2026-11-30, on the own-hour V subtraction: "it changes howe we
# do Stokes V Master subtraction (we need to subtract the destriated master)"; the condition, recommended by the peel chat and
# approved by Gregg the same day, is the Refactor chat's to meet).  On, the hour V step images COLUMN.
HOUR_V_OWN_MEAN_SUBTRACT = False
MIN_FRAC = 0.5                      # an entry needs at least max(2, MIN_FRAC x integrations) unflagged samples
# Values set by a ruling of Gregg's, 'hour_v_step.NAME' -> its ledger IDs (/lustre/gh/main/clv15/fix_ledger.csv): item 9
# approved on 2026-11-27, and his decision of the same day to subtract the own hour in Stokes V; the switch off until the
# destriated V Master exists, 2026-11-30.  A ruled value changes only with a new ruling: tests/test_ruled_config.py pins the
# values.
_ITEM9 = ('PEEL-CHANGES-APPROVED-GREGG-20261127', 'PEEL-DECISIONS-GREGG-20261127')
_V_MASTER = _ITEM9 + ('PEEL-DECISIONS-7-GREGG-20261130', 'PEEL-DECISIONS-8-GREGG-20261130')
RULED = {'hour_v_step.HOUR_V_OWN_MEAN_SUBTRACT': _V_MASTER, 'hour_v_step.MIN_FRAC': _ITEM9}

STEP_VERSION = "hour_v_own_mean 1.4 (2026-11-30)"   # 1.1: the mean in the sets' frame, the input-frame gate; 1.2: the
                                                    # gate checks the rows and the chgcentre; free space 1.25 x + outputs;
                                                    # 1.3: the record counts the entries left unsubtracted that have samples;
                                                    # 1.4: chgcentre's sign measured on every run, no pinned binary
COLUMN = "V_OWN_HOUR_MEAN_SUB_DATA"
CHUNK_ROWS = 100000
XY_YX = slice(1, 3)                 # correlation order XX, XY, YX, YY (checked in run_step)
C_M_S = 299792458.0                 # m/s
# chgcentre's sign s, in its rotation exp(-s 2 pi i (w_new - w_old) nu / c), is measured on every run (measure_chgcentre_sign).
# The binary built 2024-03-22 gave s = +1 with a largest relative residual of 5.96e-8 over 118 million samples of real sets,
# concatenated, field-fixed and re-phased as the image stage does it (peel chat, scripts/item9_chgcentre_identity_20261129.py,
# 2026-11-29); a wrong sign leaves residuals near 2 where a sample moved by a quarter turn.
PROBE_KEYWORD = "HOUR_V_CHGCENTRE_PROBE"
PROBE_VERSION = "hour_v_chgcentre_probe 1.0 (2026-11-30)"
PROBE_ROWS = 128                    # cross-correlation rows, evenly spaced over the MS's rows (so over its times)
SIGN_TOL = 1e-4                     # largest relative residual |V_new - V_old q| / |V_old| of a probe sample that fits
FRAME_KEYWORD = "HOUR_V_INPUT_FRAME"
FRAME_VERSION = "hour_v_input_frame 1.2 (2026-11-30)"   # 1.1: the record names the chgcentre; 1.2: no pin, the sign measured
W_SPREAD_TOL_M = 1e-3               # m: the largest spread of a baseline's w over the hour, before chgcentre, that the step
                                    # accepts; at 87 MHz, 1 mm of w is a phase error of 1.8e-3 rad (2.7e-4 rad at 13 MHz)
# Free space while COLUMN exists.  The stored column takes more than its values (1.157 x in the node test of 2026-11-29: 18.31
# GB stored for 15.83 GB of values), so the step needs FREE_FACTOR x the column's value bytes, plus what the hour V step's
# wsclean run adds to the MS's file system: WSClean 3.4 reorders only in channel imaging mode, which V-Taper-Deep is not, so
# that is its outputs, two 4096 x 4096 FITS files (image and horizon mask), 67,115,520 bytes each.  WSCLEAN_OUTPUT_BYTES is
# their measured size: the peak growth of the run's folder, sampled every 0.5 s during V-Taper-Deep on 10 archived 50 MHz
# sets of 2024-12-28 (lwacalim07, 2026-11-29; the dry run of PR #201's test 3, which measures it again on full hours).
# On the subbands' own grids (image_grid, at most 3122 x 3122) the two files are smaller, 77,990,400 bytes at 82 MHz in the
# archive, so the value asks for up to 0.12 GB more than the run needs.
FREE_FACTOR = 1.25
WSCLEAN_OUTPUT_BYTES = 134238208
_statvfs = os.statvfs               # (tests replace it)


def selected(step):
    """True for the hour Stokes V imaging step only (pol V, category deep)."""
    return step['pol'] == 'V' and step['category'] == 'deep'


def imaging_args(step, subband):
    """The wsclean arguments of an IMAGING_STEPS entry on the subband's image grid (image_grid.grid_args): the hour V step
    reads COLUMN when the step is on; every other step keeps its other arguments (and so wsclean's default column)."""
    args = image_grid.grid_args(step['args'], subband)
    if not (HOUR_V_OWN_MEAN_SUBTRACT and selected(step)):
        return args
    if '-data-column' in args:
        raise ValueError(f"{step['suffix']}: its arguments already name a data column")
    return args + ['-data-column', COLUMN]


def source_column(colnames):
    """The column wsclean images by default, which the subtraction starts from: CORRECTED_DATA when present, else DATA."""
    return "CORRECTED_DATA" if "CORRECTED_DATA" in colnames else "DATA"


def _sum_by(idx, vals, nb):
    """vals summed over the rows that share a baseline number idx (0..nb-1)."""
    order = np.argsort(idx, kind="stable")
    si = idx[order]
    starts = np.flatnonzero(np.r_[True, si[1:] != si[:-1]])
    out = np.zeros((nb,) + vals.shape[1:], vals.dtype)
    out[si[starts]] = np.add.reduceat(vals[order], starts, axis=0)
    return out


def _baselines(t):
    """(keys, idx): the sorted baseline keys ANTENNA1 x 100000 + ANTENNA2 of the MS table t, and each row's baseline number."""
    a1, a2 = np.asarray(t.getcol("ANTENNA1")), np.asarray(t.getcol("ANTENNA2"))
    keys, idx = np.unique(a1.astype(np.int64) * 100000 + a2, return_inverse=True)
    return keys, idx.ravel()


def frame_phase(w, nu, sign):
    """p = exp(s 2 pi i w nu / c) for the rows' w (m), the channels' nu (Hz) and chgcentre's measured sign s: (rows,
    channels) complex128, the argument in float64 (w after chgcentre reaches the full baseline length, hundreds of turns)."""
    if sign not in (1, -1):
        raise ValueError(f"chgcentre sign {sign!r}, not +1 or -1")
    arg = (sign * 2.0 * np.pi / C_M_S) * np.asarray(w, np.float64)[:, None] * np.asarray(nu, np.float64)[None, :]
    return np.exp(1j * arg)


def frame_check(t):
    """The input-frame measurement on the MS table t (UVW read only, in chunks): each cross-correlation baseline's spread
    (max - min, m) of w over all rows, and the rows whose w is not finite.  Returns the record that FRAME_KEYWORD holds."""
    keys, idx = _baselines(t)
    nb = keys.size
    lo, hi = np.full(nb, np.inf), np.full(nb, -np.inf)
    nonfinite = 0
    for start in range(0, t.nrows(), CHUNK_ROWS):
        m = min(CHUNK_ROWS, t.nrows() - start)
        w = np.asarray(t.getcol("UVW", startrow=start, nrow=m), np.float64)[:, 2]
        fin = np.isfinite(w)
        nonfinite += int((~fin).sum())
        np.minimum.at(lo, idx[start:start + m][fin], w[fin])
        np.maximum.at(hi, idx[start:start + m][fin], w[fin])
    cross = keys // 100000 != keys % 100000
    sp = np.where(cross & (hi >= lo), hi - lo, 0.0)
    over = np.flatnonzero(sp > W_SPREAD_TOL_M)
    over = over[np.argsort(-sp[over], kind="stable")]

    def pair(b):
        return [int(keys[b] // 100000), int(keys[b] % 100000)]
    ci = np.flatnonzero(cross)
    big = int(ci[np.argmax(sp[ci])]) if ci.size else None    # cross baselines only; no baseline named when no w moves
    return {"version": FRAME_VERSION, "tolerance_m": W_SPREAD_TOL_M, "rows": int(t.nrows()), "baselines": int(cross.sum()),
            "max_spread_m": None if big is None else float(sp[big]),
            "max_spread_baseline": pair(big) if big is not None and sp[big] > 0 else None,
            "baselines_over": int(over.size), "over": [pair(b) + [float(sp[b])] for b in over[:20]],
            "nonfinite_w_rows": nonfinite, "passed": bool(cross.any() and over.size == 0 and nonfinite == 0),
            "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}


def _frame_text(rec):
    m, b = rec.get("max_spread_m"), rec.get("max_spread_baseline")
    on = "" if b is None else f" on baseline {b}"
    return (f"max spread of w {'none' if m is None else format(m, '.3g')} m{on}, "
            f"{rec.get('baselines_over')} of {rec.get('baselines')} baselines over {rec.get('tolerance_m')} m, "
            f"{rec.get('nonfinite_w_rows')} rows with a non-finite w")


def chgcentre_provenance():
    """The chgcentre the image stage runs (the first on PATH) and its sha256, for the record only: {"path", "sha256"}, both
    None when there is none on PATH."""
    path = shutil.which("chgcentre")
    if path is None:
        return {"path": None, "sha256": None}
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return {"path": os.path.realpath(path), "sha256": h.hexdigest()}


def take_probe(t, nu):
    """The probe kept before chgcentre (PROBE_KEYWORD): PROBE_ROWS cross-correlation rows of the MS table t, evenly spaced
    over its rows, with their w (m) and their values of the step's source column in the first and last channels (nu, Hz),
    all four correlations, as JSON-ready lists."""
    a1, a2 = np.asarray(t.getcol("ANTENNA1")), np.asarray(t.getcol("ANTENNA2"))
    cross = np.flatnonzero(a1 != a2)
    if not cross.size:
        raise ValueError("no cross-correlation rows to keep as the chgcentre probe")
    rows = np.unique(cross[np.linspace(0, cross.size - 1, min(PROBE_ROWS, cross.size)).round().astype(int)])
    col, chans = source_column(t.colnames()), [0, int(nu.size) - 1]
    d = np.stack([np.asarray(t.getcol(col, startrow=int(r), nrow=1))[0][chans] for r in rows])
    w = [float(np.asarray(t.getcol("UVW", startrow=int(r), nrow=1))[0, 2]) for r in rows]
    return {"version": PROBE_VERSION, "column": col, "rows": [int(r) for r in rows], "w_m": w, "channels": chans,
            "freq_hz": [float(nu[c]) for c in chans], "shape": list(d.shape), "re": d.real.ravel().tolist(),
            "im": d.imag.ravel().tolist()}


def sign_residuals(probe, d_new, w_new):
    """({+1: r, -1: r}, samples): for each sign s, the largest relative residual |V_new - V_old exp(-s 2 pi i (w_new - w_old)
    nu / c)| / |V_old| over the probe's samples with a nonzero, finite V_old and a finite V_new (None when there are none),
    and the number of those samples.  d_new: the probe rows' values now, as the probe holds them; w_new: their w now (m)."""
    old = (np.asarray(probe["re"], np.float64) + 1j * np.asarray(probe["im"], np.float64)).reshape(probe["shape"])
    new = np.asarray(d_new, np.complex128).reshape(old.shape)
    dw = np.asarray(w_new, np.float64) - np.asarray(probe["w_m"], np.float64)
    nu = np.asarray(probe["freq_hz"], np.float64)
    ok = np.isfinite(old) & (old != 0) & np.isfinite(new)
    out = {}
    for s in (1, -1):
        q = np.exp(-1j * (s * 2.0 * np.pi / C_M_S) * dw[:, None] * nu[None, :])[:, :, None]
        with np.errstate(invalid="ignore", divide="ignore"):
            r = np.abs(new - old * q) / np.abs(old)
        out[s] = float(r[ok].max()) if ok.any() else None
    return out, int(ok.sum())


def measure_chgcentre_sign(table, concat_ms, subband, logger):
    """The image stage's call right after chgcentre, when HOUR_V_OWN_MEAN_SUBTRACT is on: reads the probe's rows again
    (PROBE_KEYWORD, kept right before chgcentre by record_input_frame), finds chgcentre's sign (sign_residuals: the s whose
    largest relative residual is below SIGN_TOL) and writes the measurement into the FRAME_KEYWORD record as
    "chgcentre_sign".  The hour is refused (SubbandRefusal, a RuntimeError, naming the subband, step SIGN_STEP, after the
    measurement is written) when neither sign fits, both do, no probe sample has a nonzero, finite value, or the MS has no
    probe or record; any other error raises it too.  Returns the
    measurement (None when the step is off).  On a resumed MS, which chgcentre re-phases again, the probe of its
    concatenation is compared with the rows as they are now: two rotations of this form are one."""
    if not HOUR_V_OWN_MEAN_SUBTRACT:
        return None
    try:
        with table(concat_ms, ack=False, readonly=False) as t:
            kw = t.keywordnames()
            if PROBE_KEYWORD not in kw or FRAME_KEYWORD not in kw:
                raise ValueError(f"the MS has no {PROBE_KEYWORD} probe or {FRAME_KEYWORD} record (a resumed MS made before "
                                 "the sign was measured): re-run from the concatenation")
            probe, rec = json.loads(t.getkeyword(PROBE_KEYWORD)), json.loads(t.getkeyword(FRAME_KEYWORD))
            col, chans = probe["column"], probe["channels"]
            if source_column(t.colnames()) != col:
                raise ValueError(f"the probe holds {col}, and the step now reads {source_column(t.colnames())}")
            d_new = np.stack([np.asarray(t.getcol(col, startrow=r, nrow=1))[0][chans] for r in probe["rows"]])
            w_new = [float(np.asarray(t.getcol("UVW", startrow=r, nrow=1))[0, 2]) for r in probe["rows"]]
            res, n = sign_residuals(probe, d_new, w_new)
            fit = [s for s in (1, -1) if res[s] is not None and res[s] < SIGN_TOL]
            meas = {"sign": fit[0] if len(fit) == 1 else None, "max_rel_residual": {"+1": res[1], "-1": res[-1]},
                    "samples": n, "tolerance": SIGN_TOL, "probe_rows": len(probe["rows"]),
                    "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
            rec["chgcentre_sign"] = meas
            t.putkeyword(FRAME_KEYWORD, json.dumps(rec))
    except Exception as e:
        raise SubbandRefusal(f"{subband}: the chgcentre sign measurement failed: {e}", step=SIGN_STEP) from e
    text = (f"largest relative residual {meas['max_rel_residual']['+1']} for s = +1, {meas['max_rel_residual']['-1']} for "
            f"s = -1, over {meas['samples']} probe samples (tolerance {SIGN_TOL})")
    if meas["sign"] is None:
        why = ("no probe sample has a nonzero, finite value before and after chgcentre" if not meas["samples"] else
               "both signs fit: no probe sample moved enough to tell chgcentre's sign" if len(fit) == 2 else
               "neither sign fits: chgcentre did something other than the rotation exp(-s 2 pi i (w_new - w_old) nu / c)")
        logger.error(f"{subband}: the chgcentre sign measurement refuses the hour: {why}; {text}")
        raise SubbandRefusal(f"{subband}: the chgcentre sign measurement refused the hour: {why}; {text}", step=SIGN_STEP)
    logger.info(f"{subband}: chgcentre's sign measured: s = {meas['sign']:+d}; {text}")
    return meas


def _frame_problem(rec, nrows, need_sign=True):
    """Why the FRAME_KEYWORD record rec (None: the MS has none) of an MS of nrows rows does not let the step take its mean
    in the sets' frame; None when it does.  need_sign: the record must hold chgcentre's measured sign (False right before
    chgcentre, when it cannot yet)."""
    if rec is None:
        return (f"no {FRAME_KEYWORD} record of the input-frame check (a resumed MS without one, or one made before the check "
                "existed), so the frame of its sets is unknown: re-run from the concatenation")
    if rec.get("rows") != nrows:
        return (f"the {FRAME_KEYWORD} record is of {rec.get('rows')} rows and the MS has {nrows}: not this MS's record; re-run "
                "from the concatenation")
    m = rec.get("max_spread_m")
    if not (rec.get("baselines") and m is not None and m <= W_SPREAD_TOL_M and rec.get("nonfinite_w_rows") == 0):
        return (f"the sets' w is not fixed per baseline over the hour before chgcentre ({_frame_text(rec)}; tolerance "
                f"{W_SPREAD_TOL_M} m), so the mean cannot be taken in their frame")
    if need_sign and (rec.get("chgcentre_sign") or {}).get("sign") not in (1, -1):
        return ("the record holds no measured chgcentre sign (the measurement right after chgcentre did not run or refused "
                "the hour)")
    return None


def record_input_frame(table, concat_ms, resumed, subband, logger):
    """The image stage's call right before chgcentre, when HOUR_V_OWN_MEAN_SUBTRACT is on.  On a new concatenation,
    frame_check's record, with the chgcentre that re-phases the hour next (chgcentre_provenance), is written as the MS
    keyword FRAME_KEYWORD (JSON), and the probe for chgcentre's sign (take_probe) as PROBE_KEYWORD.  A resumed MS
    (--resume_ms) is not measured, since chgcentre may already have re-phased it: it keeps the record and probe of its own
    concatenation.  The hour is refused here, before chgcentre, when its record does not let the step take its mean in the
    sets' frame (_frame_problem without the sign: no record, another MS's rows, a w that moves by more than W_SPREAD_TOL_M
    or is not finite).  That is an input-data anomaly, so the subband fails here, as at
    the refusals of items 3 and 8; a new concatenation keeps its record as the evidence.  Returns the record (None when the
    step is off); a refusal or any other error raises SubbandRefusal (a RuntimeError; step FRAME_STEP) naming the subband."""
    if not HOUR_V_OWN_MEAN_SUBTRACT:
        return None
    try:
        with table(concat_ms, ack=False, readonly=bool(resumed)) as t:
            if resumed:
                rec = json.loads(t.getkeyword(FRAME_KEYWORD)) if FRAME_KEYWORD in t.keywordnames() else None
            else:
                with table(concat_ms + "/SPECTRAL_WINDOW", ack=False) as sw:
                    nu = np.asarray(sw.getcol("CHAN_FREQ"), np.float64)
                if nu.shape[0] != 1:
                    raise ValueError(f"{nu.shape[0]} spectral windows: the step needs one")
                rec = dict(frame_check(t), chgcentre=chgcentre_provenance())
                t.putkeyword(PROBE_KEYWORD, json.dumps(take_probe(t, nu[0])))
                t.putkeyword(FRAME_KEYWORD, json.dumps(rec))
            problem = _frame_problem(rec, t.nrows(), need_sign=False)
    except Exception as e:
        raise SubbandRefusal(f"{subband}: the hour V input-frame check failed: {e}", step=FRAME_STEP) from e
    if problem:
        logger.error(f"{subband}: the hour V input frame refuses the hour: {problem}")
        raise SubbandRefusal(f"{subband}: the hour V input-frame check refused the hour: {problem}", step=FRAME_STEP)
    logger.info(f"{subband}: hour V input frame{' (the concatenation record, kept)' if resumed else ''}: {_frame_text(rec)}; "
                f"chgcentre {rec['chgcentre']['path']}")
    return rec


def _frame_gate(t):
    """The step's refusal (ValueError) unless the MS's FRAME_KEYWORD record lets it take its mean in the sets' frame
    (_frame_problem; the image stage has refused such an hour before chgcentre already); returns the record."""
    rec = json.loads(t.getkeyword(FRAME_KEYWORD)) if FRAME_KEYWORD in t.keywordnames() else None
    problem = _frame_problem(rec, t.nrows())
    if problem:
        raise ValueError(problem)
    return rec


def _free_space_check(concat_ms, t, col):
    """The step's refusal (ValueError) unless the MS's file system has FREE_FACTOR x COLUMN's value bytes plus
    WSCLEAN_OUTPUT_BYTES free (statvfs); returns (free, needed) bytes."""
    row = np.asarray(t.getcol(col, startrow=0, nrow=1))
    size = t.nrows() * row[0].nbytes
    need = int(FREE_FACTOR * size) + WSCLEAN_OUTPUT_BYTES
    st = _statvfs(concat_ms)
    free = st.f_bavail * st.f_frsize
    if free < need:
        raise ValueError(f"{free / 1e9:.1f} GB free on the MS's file system, {need / 1e9:.1f} GB needed ({FREE_FACTOR} x the "
                         f"column's {size / 1e9:.1f} GB of values, plus {WSCLEAN_OUTPUT_BYTES / 1e9:.2f} GB for the hour V "
                         "imaging's outputs)")
    return int(free), need


def own_hour_mean(t, col, nu, sign):
    """Pass 1 over the MS table t: (mean, idx, integrations, entries subtracted, entries, entries left unsubtracted that
    have samples).  mean[b, chan, corr] is complex64: the mean of the unflagged, finite samples times frame_phase (the sets'
    frame), zero in XX and YY and where an entry has too few such samples; idx is each row's baseline number; nu holds the
    channels' frequencies (Hz), sign chgcentre's measured sign.  The last count is of the entries with at least one
    unflagged, finite sample but fewer than
    the threshold: their samples stay as they are."""
    keys, idx = _baselines(t)
    used = len(np.unique(t.getcol("TIME")))
    nb = keys.size
    s = n = None
    for start in range(0, t.nrows(), CHUNK_ROWS):
        m = min(CHUNK_ROWS, t.nrows() - start)
        d = np.asarray(t.getcol(col, startrow=start, nrow=m))[..., XY_YX]
        ok = ~np.asarray(t.getcol("FLAG", startrow=start, nrow=m))[..., XY_YX] & np.isfinite(d)
        p = frame_phase(np.asarray(t.getcol("UVW", startrow=start, nrow=m))[:, 2], nu, sign)[:, :, None]
        if s is None:
            s = np.zeros((nb,) + d.shape[1:], np.complex128)
            n = np.zeros((nb,) + d.shape[1:], np.int64)
        with np.errstate(invalid="ignore"):
            s += _sum_by(idx[start:start + m], np.where(ok, d * p, 0), nb)
        n += _sum_by(idx[start:start + m], ok.astype(np.int64), nb)
    good = n >= max(2, MIN_FRAC * used)
    mean = np.zeros((nb, s.shape[1], 4), np.complex64)
    mean[..., XY_YX] = np.where(good, s / np.maximum(n, 1), 0).astype(np.complex64)
    return mean, idx, used, int(good.sum()), int(good.size), int(((n > 0) & ~good).sum())


def subtract(t, col, mean, idx, add_column, nu, sign):
    """Pass 2: COLUMN = col with XY and YX minus mean conj(frame_phase) of the row's baseline, row by row; XX and YY are
    copied, so bitwise unchanged.  add_column(t, col, COLUMN) creates COLUMN like col when it is missing."""
    if COLUMN not in t.colnames():
        add_column(t, col, COLUMN)
    for start in range(0, t.nrows(), CHUNK_ROWS):
        m = min(CHUNK_ROWS, t.nrows() - start)
        d = np.asarray(t.getcol(col, startrow=start, nrow=m))
        pc = np.conj(frame_phase(np.asarray(t.getcol("UVW", startrow=start, nrow=m))[:, 2], nu, sign))[:, :, None]
        out = d.copy()
        out[..., XY_YX] = (d[..., XY_YX] - mean[idx[start:start + m]][..., XY_YX] * pc).astype(d.dtype)
        t.putcol(COLUMN, out, startrow=start, nrow=m)


def casacore_add_column(t, src, name):
    """add_column for a casacore table: name gets src's description and a storage manager of its own like src's."""
    from casacore.tables import makecoldesc    # here, so that importing this module needs no casacore
    dm = t.getdminfo(src)
    dm["NAME"] = f"{name}_DM"
    t.addcols(makecoldesc(name, t.getcoldesc(src)), dm)


def casacore_remove_column(t, name):
    """remove_column for a casacore table: the column goes, and its storage manager's file with it."""
    t.removecols(name)


def drop_column(table, concat_ms, remove_column, subband, logger, when="after the hour V imaging"):
    """Remove COLUMN from the MS when it is there, and return whether it was.  A failure raises RuntimeError."""
    try:
        with table(concat_ms, ack=False, readonly=False) as t:
            had = COLUMN in t.colnames()
            if had:
                remove_column(t, COLUMN)
    except Exception as e:
        raise RuntimeError(f"{subband}: {COLUMN} could not be removed {when}: {e}") from e
    if had:
        logger.info(f"{subband}: {COLUMN} removed {when}")
    return had


def image(step, run_image, table, concat_ms, add_column, remove_column, subband, logger, qa_dir):
    """Run one IMAGING_STEPS entry's wsclean, run_image(); returns the hour V step's record (a dict), else None.  For the
    hour V step with HOUR_V_OWN_MEAN_SUBTRACT on, COLUMN is written first (run_step) and removed right after the run, also
    when the step or the run fails (that error is the one raised); after the run the record is written to
    <qa_dir>/hour_v_own_mean_<subband>.json.  A COLUMN already in the MS was left by a run stopped between writing and
    removing it (out of memory, scancel, node loss): it is removed first, with a warning."""
    if not (HOUR_V_OWN_MEAN_SUBTRACT and selected(step)):
        run_image()
        return None
    if drop_column(table, concat_ms, remove_column, subband, logger, when="before the hour V step"):
        logger.warning(f"{subband}: {COLUMN} was left in the MS by an earlier run that stopped between writing and removing"
                       " it; removed before the step writes it afresh")
    try:
        rec = run_step(True, table, concat_ms, add_column, subband, logger)
        run_image()
    except BaseException:
        try:
            drop_column(table, concat_ms, remove_column, subband, logger)
        except Exception as e:                 # noqa: BLE001 (the step's or the imaging's error is the one raised)
            logger.error(str(e))
        raise
    drop_column(table, concat_ms, remove_column, subband, logger)
    rec = dict(rec, image=step['suffix'])
    path = os.path.join(qa_dir, f"hour_v_own_mean_{subband}.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(rec, f, indent=1)
    logger.info(f"{subband}: the hour V step's record written to {path}")
    return rec


def run_step(run, table, concat_ms, add_column, subband, logger):
    """Write COLUMN when run (HOUR_V_OWN_MEAN_SUBTRACT) and return the step's record (a dict; None when not run).  table
    opens an MS (casacore's, or a test stand-in).  It refuses, before writing anything, unless the correlations are XX, XY,
    YX, YY, the MS has one spectral window, its FRAME_KEYWORD record lets the mean be taken in the sets' frame (_frame_gate:
    the MS's own rows, every baseline's w fixed, chgcentre's sign measured), and its file system has room for the column and the
    imaging's outputs (_free_space_check).  A refusal or any other error raises SubbandRefusal (a RuntimeError; step
    MEAN_STEP) naming the subband: the hour V
    step is never imaged from a column the step did not finish."""
    if not run:
        return None
    try:
        with table(concat_ms, ack=False, readonly=False) as t:
            with table(concat_ms + "/POLARIZATION", ack=False) as p:
                corr = [int(c) for c in np.asarray(p.getcol("CORR_TYPE"))[0]]
            if corr != [9, 10, 11, 12]:
                raise ValueError(f"correlations {corr}, not XX, XY, YX, YY (9, 10, 11, 12)")
            with table(concat_ms + "/SPECTRAL_WINDOW", ack=False) as sw:
                nu = np.asarray(sw.getcol("CHAN_FREQ"), np.float64)
            ddid = sorted(int(x) for x in np.unique(np.asarray(t.getcol("DATA_DESC_ID"))))
            if nu.shape[0] != 1 or ddid != [0]:
                raise ValueError(f"{nu.shape[0]} spectral windows (DATA_DESC_ID {ddid}): the step needs one")
            nu = nu[0]
            frame = _frame_gate(t)
            sign = frame["chgcentre_sign"]["sign"]
            col = source_column(t.colnames())
            free, need = _free_space_check(concat_ms, t, col) if COLUMN not in t.colnames() else (None, None)
            mean, idx, used, nsub, nent, nlow = own_hour_mean(t, col, nu, sign)
            subtract(t, col, mean, idx, add_column, nu, sign)
        rec = {"step_version": STEP_VERSION, "column": COLUMN, "source_column": col, "min_frac": MIN_FRAC,
               "integrations": used, "entries_subtracted": nsub, "entries": nent, "entries_unsubtracted_with_samples": nlow,
               "entries_are": "baseline x channel x (XY, YX)", "chgcentre_sign": sign,
               "freq_hz": [float(nu[0]), float(nu[-1]), int(nu.size)], "input_frame": frame, "free_bytes": free,
               "needed_bytes": need, "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
        logger.info(f"{subband}: hour V own-hour mean subtracted into {COLUMN} in the sets' frame ({col}; {used} integrations; "
                    f"{nsub} of {nent} entries; {nlow} with too few unflagged samples left as they are; input frame:"
                    f" {_frame_text(frame)})")
    except Exception as e:
        raise SubbandRefusal(f"{subband}: the hour V own-hour mean step failed: {e}", step=MEAN_STEP) from e
    return rec
