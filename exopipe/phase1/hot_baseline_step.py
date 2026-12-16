"""Step 5 of process_subband, hot-baseline removal (peel-port item 3), kept free of heavy imports so that it is tested
without casacore, casatasks or PyBDSF (tests/test_hot_baselines_item3.py).  A failed step fails the subband (a gap): it is
never imaged without the step it was asked for (Gregg 2026-11-27).  clv15 production keeps its old behavior (log and go on)
until the cutover.

The rule (Gregg 2026-11-29, ledger PEEL-DECISIONS-6-GREGG-20261129, from the cross-hand study of 55 hour records on five
nights, ledger PEEL-HOT-XYYX-MULTINIGHT-20261129-RESULT):
- both tests, the amplitude against baseline length (each correlation) and the heat map of (XY + YX)/2, and their flags
  start at MIN_BASELINE_WAVELENGTHS: a shorter baseline is not tested, so no test lists it;
- each test's threshold follows the baseline length: the median and the median absolute deviation (MAD) of the
  LOCAL_WINDOW baselines nearest in length; the heat map lists a baseline more than LOCAL_SIGMA x MAD_TO_SD x MAD above
  that median, the amplitude test one more than HOT_BASELINE_PARAMS['uv_sigma'] x MAD_TO_SD x MAD above it;
- the wavelength is c over the mean of the MS's CHAN_FREQ (the subband's center), which must lie within one channel width
  (cfg.CHANNEL_BW_HZ) of cfg.SUBBAND_FREQ_HZ[subband]['center'] (band labels are nominal);
- an antenna is bad when more than (antennas - 1) x HOT_BASELINE_PARAMS['bad_antenna_threshold'] of its baselines are
  listed by the tests;
- the baselines of known_bad_baselines.json (beside this module) are flagged in every subband at any length; being on the
  list does not count toward an antenna's verdict.  The same list, through load_known_bad and known_bad_rows, is flagged
  before the peel too, on each staged set (known_bad_flag, process_subband's setup stage; Gregg 2026-12-15 and 2026-12-16).
HOT_BASELINE_PARAMS' uv_cut_lambda, uv_window_size and heatmap_sigma belong to production's step (clv15); this step does not
read them."""
import collections
import hashlib
import json
import os
import re

from exopipe.common import pipeline_config as config
from exopipe.common.exclusions import SubbandRefusal     # a failed step refuses the subband (process_subband records it)

STEP = "hot-baseline step"                                 # the gate's name in a refused subband's record

# The step's v2-only rule is kept here, not in exopipe/common/pipeline_config.py: the dewarp content-test child
# imports production's pipeline_config.py, and gate G-D0b (lib/dewarp/steps_common.CHILD_MODULES) requires it to
# equal the branch text byte for byte.
MIN_BASELINE_WAVELENGTHS = 8.5   # the tests and their flags start at this length, in wavelengths at the subband's center
LOCAL_WINDOW = 100               # the length-local thresholds' window: the 100 baselines nearest in length
LOCAL_SIGMA = 5.0                # the heat map lists a baseline more than 5 x MAD_TO_SD x MAD above the local median
MAD_TO_SD = 1.4826               # a normal distribution's standard deviation over its median absolute deviation
# Values set by a ruling of Gregg's, 'hot_baseline_step.NAME' -> its ledger ID (/lustre/gh/main/clv15/fix_ledger.csv).
# A ruled value changes only with a new ruling: tests/test_ruled_config.py pins the values and the known-bad list.
RULED = {'hot_baseline_step.MIN_BASELINE_WAVELENGTHS': 'PEEL-DECISIONS-6-GREGG-20261129',
         'hot_baseline_step.LOCAL_WINDOW': 'PEEL-DECISIONS-6-GREGG-20261129',
         'hot_baseline_step.LOCAL_SIGMA': 'PEEL-DECISIONS-6-GREGG-20261129'}
# The known-bad baselines, found beside this module whatever the install root (its ruling is the file's "ruling").
KNOWN_BAD_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "known_bad_baselines.json")

KnownBadEntry = collections.namedtuple("KnownBadEntry", "number_a number_b name_a name_b reason evidence")
KnownBadList = collections.namedtuple("KnownBadList", "path sha256 list_version ruling date entries")
_ANTENNA_NAME = re.compile(r"LWA-?(\d+)")


def antenna_number(name):
    """The antenna number of an antenna name: "LWA128" and "LWA014" (the MS ANTENNA NAME form) or "LWA-128" (the form of
    the records and the array's spreadsheet).  The one place where the step's tests and flags read antenna names, for
    the known-bad list and for the MS alike; a name of another form is refused.  (The plots label antennas with
    hot_baseline_worker.extract_ant_number, which decides nothing.)"""
    m = _ANTENNA_NAME.fullmatch(str(name).strip())
    if m is None:
        raise ValueError(f"antenna name {name!r} is not of the form LWA<number> or LWA-<number>")
    return int(m.group(1))


def load_known_bad(path=KNOWN_BAD_PATH):
    """The known-bad baselines of the file at path, as a KnownBadList (with the sha256 of the file's bytes).  Refused: a
    missing top-level field (list_version, ruling, date, baselines), an entry without two antennas, a reason and an
    evidence, a name of another form (antenna_number), a pair of one antenna with itself, and a pair listed twice (in
    either order or name form)."""
    with open(path, "rb") as f:
        raw = f.read()
    d = json.loads(raw.decode("utf-8"))
    missing = [k for k in ("list_version", "ruling", "date", "baselines") if k not in d]
    if missing:
        raise ValueError(f"{path}: no {', '.join(missing)}")
    entries, seen = [], {}
    for i, e in enumerate(d["baselines"]):
        ants = e.get("antennas") if isinstance(e, dict) else None
        if not (isinstance(ants, list) and len(ants) == 2 and e.get("reason") and e.get("evidence")):
            raise ValueError(f"{path}: entry {i} needs two antennas, a reason and an evidence: {e!r}")
        na, nb = antenna_number(ants[0]), antenna_number(ants[1])
        if na == nb:
            raise ValueError(f"{path}: entry {i} pairs antenna {ants[0]} with itself")
        key = (min(na, nb), max(na, nb))
        if key in seen:
            raise ValueError(f"{path}: entry {i} ({ants[0]} & {ants[1]}) repeats entry {seen[key]}")
        seen[key] = i
        entries.append(KnownBadEntry(na, nb, str(ants[0]), str(ants[1]), str(e["reason"]), str(e["evidence"])))
    return KnownBadList(os.path.abspath(path), hashlib.sha256(raw).hexdigest(), d["list_version"], d["ruling"], d["date"],
                        tuple(entries))


def known_bad_rows(known_bad, ms_names):
    """The known-bad baselines as MS antenna rows: {(row_a, row_b): entry} with row_a < row_b, each list name matched to
    the MS's ANTENNA NAME through its antenna number (antenna_number, for both).  Refused: a list antenna the MS does not
    have, and an MS whose names repeat an antenna number or are of another form."""
    rows = {}
    for r, n in enumerate(ms_names):
        k = antenna_number(n)
        if k in rows:
            raise ValueError(f"the MS's ANTENNA table names antenna number {k} twice ({ms_names[rows[k]]!r} and {n!r})")
        rows[k] = r
    out = {}
    for e in known_bad.entries:
        absent = [nm for num, nm in ((e.number_a, e.name_a), (e.number_b, e.name_b)) if num not in rows]
        if absent:
            raise ValueError(f"known-bad baseline {e.name_a} & {e.name_b} ({known_bad.path}): the MS has no antenna"
                             f" {' or '.join(absent)}")
        ra, rb = rows[e.number_a], rows[e.number_b]
        out[(min(ra, rb), max(ra, rb))] = e
    return out


def step_args(concat_ms, subband):
    """The worker's arguments: the ruled values above, the known-bad list (load_known_bad), the subband's center frequency
    and the tolerance of the MS's frequency check (cfg.SUBBAND_FREQ_HZ, cfg.CHANNEL_BW_HZ), and HOT_BASELINE_PARAMS'
    uv_sigma, bad_antenna_threshold, apply_flags, run_uv_analysis and run_heatmap_analysis; none defaulted here.  Refused:
    a subband that is not one of cfg.SUBBAND_FREQ_HZ; run_heatmap_analysis False (the worker always runs the heat-map
    test, so the value would change nothing; turning the test off would change which flags are written, which needs a
    ruling); and run_uv_analysis False, which would drop the amplitude test: the ruling has both tests run, and the
    heat map alone lists other baselines."""
    from exopipe.common import phase2_config as cfg     # exact frequencies; imported here so that this module stays light
    P = config.HOT_BASELINE_PARAMS
    if not P['run_heatmap_analysis']:
        raise ValueError("HOT_BASELINE_PARAMS['run_heatmap_analysis'] is False, but this worker always runs the heat-map"
                         " test, so the value would change nothing; set it True")
    if not P['run_uv_analysis']:
        raise ValueError("HOT_BASELINE_PARAMS['run_uv_analysis'] is False, which would drop the amplitude test: the"
                         " ruling has both tests run (PEEL-DECISIONS-6-GREGG-20261129), and turning one off changes"
                         " which flags are written, which needs a ruling; set it True")
    if subband not in cfg.SUBBAND_FREQ_HZ:
        raise ValueError(f"subband {subband!r} is not one of cfg.SUBBAND_FREQ_HZ: no center frequency to check the MS's"
                         " against")
    label, center, tol, known = subband, float(cfg.SUBBAND_FREQ_HZ[subband]['center']), float(cfg.CHANNEL_BW_HZ), \
        load_known_bad()

    class HotArgs:
        ms = concat_ms
        col = "CORRECTED_DATA"
        subband = label
        subband_center_hz = center
        freq_tol_hz = tol
        min_baseline_wavelengths = MIN_BASELINE_WAVELENGTHS
        local_window = LOCAL_WINDOW
        sigma = LOCAL_SIGMA
        uv_sigma = P['uv_sigma']
        threshold = P['bad_antenna_threshold']
        apply_antenna_flags = P['apply_flags']
        apply_baseline_flags = P['apply_flags']
        run_uv = P['run_uv_analysis']
        run_heatmap = P['run_heatmap_analysis']
        known_bad = known
    return HotArgs


def run_step(run_hot, worker, concat_ms, qa_dir, subband, logger, import_error=None):
    """Run the worker on concat_ms with its outputs in qa_dir when run_hot; returns whether it ran.  worker is the
    hot_baseline_worker module, or None when it could not be imported (import_error: that ImportError): refused when the
    step is on, raised from the import error so the refusal record's kind is "error" with its traceback.  Any error of the
    worker raises SubbandRefusal (step STEP; a RuntimeError) naming the subband; the working directory is restored either
    way."""
    if not run_hot:
        return False
    if worker is None:
        cause = import_error or ImportError("exopipe.phase1.hot_baseline_worker could not be imported")
        raise SubbandRefusal(f"{subband}: hot_baselines is on but the hot-baseline worker could not be imported",
                             step=STEP) from cause
    concat_ms = os.path.abspath(concat_ms)       # before the chdir: a relative --resume_ms names it from the work dir
    cwd = os.getcwd()
    os.chdir(qa_dir)
    try:
        worker.run_diagnostics(step_args(concat_ms, subband), logger)
    except Exception as e:
        raise SubbandRefusal(f"{subband}: the hot-baseline step failed: {e}", step=STEP) from e
    finally:
        os.chdir(cwd)
    return True
