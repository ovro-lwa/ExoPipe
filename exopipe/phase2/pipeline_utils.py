"""
pipeline_utils.py — Shared utilities for the OVRO-LWA pipeline.

MERGED: Old stable base + new run_casa_task subprocess wrapper.
FIXES: utils.calculate_spwmap → calculate_spwmap (NameError fix),
       restored _with_scrcols cleanup in auto-heal.
"""
import os
from astropy.io import fits as _fits_nommap   # noqa: E402
_fits_nommap.conf.use_memmap = False   # never memory-map a Lustre file, also when run by path (R-GREGG-20261117-NO-MMAP-OF-LUSTRE-FILES-READ-OR-WRITE)
import sys
import shutil
import logging
import subprocess
import glob
import re
import json
import argparse
import time
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from datetime import datetime, timedelta
import casacore.tables as pt
from casatasks import casalog, concat, flagdata
from astropy.time import Time
from astropy.io import fits
from astropy import units as u
from astropy.stats import mad_std
import bdsf
import traceback
from exopipe._safe_copy import checked_copy, checked_untar
from exopipe.common.image_names import of_kind
from exopipe.common.exclusions import SubbandRefusal     # a Phase 1 gate's refusal (the refusal record, PR #157's rule)


def get_logger(name):
    return logging.getLogger(name)


def redirect_casa_log(work_dir):
    """Redirect all CASA logs to a logs/ subdirectory to prevent pollution."""
    log_dir = os.path.join(work_dir, 'logs')
    os.makedirs(log_dir, exist_ok=True)
    log_path = os.path.join(log_dir, 'casa_pipeline.log')
    try:
        casalog.setlogfile(log_path)
        # Also set env var to catch any subprocess CASA instances
        os.environ['CASALOGFILE'] = log_path
    except Exception as e:
        print(f"Failed to redirect CASA log: {e}")


# --- CASA SUBPROCESS WRAPPER (NEW — kept from Gemini rewrite) ---
def run_casa_task(work_dir, task_code, logger):
    """Execute a CASA task in a subprocess for crash isolation."""
    timestamp = int(time.time())
    log_dir = os.path.join(work_dir, 'logs')
    os.makedirs(log_dir, exist_ok=True)
    task_script = os.path.join(work_dir, f"casa_task_{timestamp}.py")
    log_path = os.path.join(log_dir, 'casa_pipeline.log')

    full_code = f"""
__casatask__ = True
import sys
import os
from casatasks import casalog
casalog.setlogfile('{log_path}')
try:
{task_code}
except Exception as e:
    print(f"INTERNAL_CASA_ERROR: {{e}}", file=sys.stderr)
    import traceback
    traceback.print_exc(file=sys.stderr)
    sys.exit(1)
"""
    try:
        with open(task_script, "w") as f:
            f.write(full_code)
        result = subprocess.run([sys.executable, task_script], capture_output=True, text=True)
        if result.returncode != 0:
            logger.error(f"CASA Subprocess Failure (Exit {result.returncode})")
            logger.error(f"Captured Traceback:\n{result.stderr.strip()}")
            return False
        return True
    except Exception as e:
        logger.error(f"Failed to launch CASA subprocess: {e}")
        return False
    finally:
        if os.path.exists(task_script):
            os.remove(task_script)


# --- SPW MAPPING ---
def calculate_spwmap(ms_path, caltable_path, logger=None):
    if logger is None: logger = get_logger('Utils.SPWMap')
    try:
        with pt.table(os.path.join(ms_path, 'SPECTRAL_WINDOW'), ack=False) as t:
            ms_freqs = [t.getcell('CHAN_FREQ', i) for i in range(t.nrows())]
        with pt.table(os.path.join(caltable_path, 'SPECTRAL_WINDOW'), ack=False) as t:
            cal_freqs = [t.getcell('CHAN_FREQ', i) for i in range(t.nrows())]
        spwmap = []
        for ms_f in ms_freqs:
            ms_min, ms_max = np.min(ms_f), np.max(ms_f)
            best_match, best_overlap = -1, 0.0
            for cal_spw_idx, cal_f in enumerate(cal_freqs):
                cal_min, cal_max = np.min(cal_f), np.max(cal_f)
                overlap_min, overlap_max = max(ms_min, cal_min), min(ms_max, cal_max)
                if overlap_max > overlap_min:
                    overlap_bw = overlap_max - overlap_min
                    if overlap_bw > best_overlap:
                        best_overlap, best_match = overlap_bw, cal_spw_idx
            if best_match == -1:
                ms_center = np.mean(ms_f)
                diffs = [np.abs(np.mean(cf) - ms_center) for cf in cal_freqs]
                best_match = np.argmin(diffs)
            spwmap.append(int(best_match))
        return spwmap
    except Exception as e:
        logger.error(f"Error calculating SPW map: {e}")
        return None


# --- CALIBRATION ---
def apply_calibration(ms_path, bp_table, xy_table, logger):
    # No channel is flagged by its frequency here. Until 2026-12-23 every channel at or above 85 MHz was, which took 20 of the
    # 48 channels of the 82 MHz subband (82.34-86.84 MHz). Gregg 2026-12-23: "The reason the 82 MHz subband has no data for
    # 40% of the subband is simply because it is flagged in the pipeline because it is noisy. That step should be disabled"
    # (ledger RULING-20261223-GREGG-DISABLE-85-100MHZ-FLAG-82MHZ-SUBBAND).
    # FIX: direct call (was broken as utils.calculate_spwmap in Gemini version)
    bp_map = calculate_spwmap(ms_path, bp_table, logger)
    xy_map = calculate_spwmap(ms_path, xy_table, logger)

    if bp_map is None or xy_map is None:
        logger.error("Failed to map SPWs. Skipping calibration application.")
        return False

    python_code = f"""
import sys
from casatasks import clearcal, applycal
try:
    clearcal(vis='{ms_path}', addmodel=False)
    applycal(vis='{ms_path}', gaintable=['{bp_table}', '{xy_table}'], spwmap=[{bp_map}, {xy_map}], flagbackup=False, calwt=False)
except Exception as e:
    print(f"CASA Error: {{e}}")
    sys.exit(1)
"""
    try:
        result = subprocess.run([sys.executable, "-c", python_code], capture_output=True, text=True)
        if result.returncode != 0:
            logger.error(f"Calibration subprocess failed: {result.stderr}")
            return False
        return True
    except Exception as e:
        logger.error(f"Subprocess launch failed: {e}")
        return False


# --- AUTO-HEAL CONCATENATION ---
# Auto-heal prunes an input set only on a corrupt-input read error (2026-11-29). Production's logs show the parser also pruning
# on errors that are not a corrupt input set ("There does not appear to be enough free disk space", FiledesIO::write errors,
# wcslib errors) and so dropping an innocent set, the last one named before the error: 9 sets in each of 21 production hours.
CONCAT_ERROR_PATTERNS = ("FilebufIO::readBlock", "BucketCache", "RuntimeError", "SEVERE")     # a line naming an error
CORRUPT_INPUT_SIGNATURES = ("FilebufIO::readBlock", "BucketCache")                           # e.g. BucketCache::getBucket


class ConcatRefused(SubbandRefusal):
    """A concat attempt failed on an error that is not a corrupt input set auto-heal may prune: the subband is refused.
    .attempt is the attempt's index, .error_lines its CASA log's error lines."""
    step = "concatenation"

    def __init__(self, message, attempt, error_lines):
        SubbandRefusal.__init__(self, message)
        self.attempt = attempt
        self.error_lines = error_lines


def find_culprit_generalized(log_path, logger, candidates=(), output_ms=None):
    """(culprit, error_lines) for one failed concat attempt's CASA log.

    error_lines: the log's lines naming an error (CONCAT_ERROR_PATTERNS), stripped, in log order. culprit, the input set to
    prune, is given only when there is at least one error line, EVERY error line carries a corrupt-input read signature
    (CORRUPT_INPUT_SIGNATURES), no error line names a file of output_ms, and the set is one of candidates: the candidate whose
    path an error line contains, else the last set named in a 'concatenating <set> into' line before the first error line.
    Otherwise culprit is None, and the caller refuses the subband."""
    if not os.path.exists(log_path):
        return None, []
    ms_pattern = re.compile(r"concatenating (.*\.ms) into")
    try:
        with open(log_path, 'r') as f:
            lines = f.readlines()
    except Exception as e:
        logger.error(f"Log parsing failed: {e}")
        return None, []
    idx = [i for i, ln in enumerate(lines) if any(p in ln for p in CONCAT_ERROR_PATTERNS)]
    error_lines = [lines[i].strip() for i in idx]
    if not idx or not all(any(s in ln for s in CORRUPT_INPUT_SIGNATURES) for ln in error_lines):
        return None, error_lines
    if output_ms and any(output_ms.rstrip('/') + '/' in ln for ln in error_lines):
        return None, error_lines
    for c in candidates:
        if any(c.rstrip('/') + '/' in ln or ln.endswith(c) for ln in error_lines):
            return c, error_lines
    for j in range(idx[0], -1, -1):
        match = ms_pattern.search(lines[j])
        if match:
            name = match.group(1).strip()
            return (name if name in candidates else None), error_lines
    return None, error_lines


def concatenate_with_auto_heal(ms_files, work_dir, subband, logger, pruned=None):
    """The concat of ms_files, or None when no attempt (of 10) succeeded. A failed attempt prunes its culprit set only on a
    corrupt-input read error (find_culprit_generalized) and tries again; on any other error ConcatRefused is raised. Each
    prune is appended to the list `pruned` when given: {'name', 'attempt', 'error'} (the first error line)."""
    output_ms = os.path.join(work_dir, f"{subband}_concat.ms")
    os.environ['CASA_USE_NO_LOCKING'] = '1'
    current_list = sorted(list(ms_files))
    attempt, max_retries, success = 0, 10, False

    while attempt < max_retries and not success:
        attempt_log = os.path.join(work_dir, f"concat_attempt_{attempt}.log")
        if os.path.lexists(attempt_log):       # casalog.setlogfile appends to an existing file: a re-run in this work
            os.remove(attempt_log)             # directory must not parse an earlier run's error lines as this attempt's
        casalog.setlogfile(attempt_log)
        logger.info(f"Concat Attempt {attempt}: Merging {len(current_list)} files...")
        try:
            if os.path.exists(output_ms): shutil.rmtree(output_ms)
            concat(vis=current_list, concatvis=output_ms, timesort=True)
            logger.info(f"SUCCESS: Created {os.path.basename(output_ms)}")
            success = True
        except Exception as exc:
            logger.warning(f"Merge failed (Attempt {attempt}). Analyzing log for culprit...")
            bad_ms, error_lines = find_culprit_generalized(attempt_log, logger, current_list, output_ms)
            error_line = error_lines[0] if error_lines else f"no error line in {os.path.basename(attempt_log)}; {exc!r}"
            if bad_ms:
                logger.error(f"--> AUTO-HEAL: Pruning corrupt file: {os.path.basename(bad_ms)} ({error_line})")
                current_list.remove(bad_ms)
                if pruned is not None:
                    pruned.append({'name': os.path.basename(bad_ms), 'attempt': attempt, 'error': error_line})
                # Clean up scratch column dirs (restored from old version)
                for suffix in ["", "_with_scrcols"]:
                    path = bad_ms + suffix
                    if os.path.exists(path) and suffix != "":
                        shutil.rmtree(path)
            else:
                logger.error(f"Concat REFUSED (attempt {attempt}): not a corrupt-input error naming an input set: "
                             f"{error_line}")
                raise ConcatRefused(f"concat of {subband} refused at attempt {attempt}: {error_line}", attempt,
                                    error_lines or [error_line])
        attempt += 1
    return output_ms if success else None


# --- FIELD ID FIX ---
def fix_field_id(ms_path, logger):
    logger.info(f"Applying Field ID Fix (Set to 0) on {os.path.basename(ms_path)}...")
    try:
        with pt.table(ms_path, readonly=False, ack=False) as t:
            if 'FIELD_ID' in t.colnames():
                t.putcol('FIELD_ID', np.zeros(t.nrows(), dtype=np.int32))
        return True
    except Exception as e:
        logger.error(f"Failed to fix FIELD_ID: {e}")
        return False


# --- FLAGGING & QA ---
class MncLookupFailed(SubbandRefusal):
    """The MNC bad-antenna lookup for a set failed: its time could not be read, the helper is missing, exited with an
    error, or printed no valid record, or the flag write failed. The caller refuses the subband."""
    step = "bad-antenna lookup"


MNC_RECORD_KEYS = ('requested_mjd', 'data_timestamp_mjd', 'bad_correlator_numbers')
MNC_PYTHON_KEY = 'mnc'         # site PYTHON key of the helper's interpreter: one with mnc and lwa_antpos that reaches the store
MNC_HELPER_TIMEOUT_S = 600     # the helper takes ~5 s; an antenna-health store that accepts but never answers would hang setup


def mjd_from_ms_time(seconds):
    """A measurement set's TIME and TIME_RANGE values are MJD in seconds (UTC); the MJD in days is seconds / 86400."""
    return float(seconds) / 86400.0


def mnc_python():
    """The MNC helper's interpreter, PYTHON['mnc'] of the site file (EXOPIPE3_SITE). Raises MncLookupFailed when the site
    file cannot be loaded, does not name it, or names a program that is not on this host; there is no default."""
    try:
        from exopipe.phase3.config import CFG     # here, not at the top: Phase 3's configuration is needed for this only
        python = CFG.site.PYTHON.get(MNC_PYTHON_KEY)
    except Exception as e:
        raise MncLookupFailed(f"the site file (EXOPIPE3_SITE={os.environ.get('EXOPIPE3_SITE')}) could not be read for the "
                              f"MNC helper's interpreter: {type(e).__name__}: {e}") from e
    if not python:
        raise MncLookupFailed(f"no interpreter for the MNC helper: PYTHON[{MNC_PYTHON_KEY!r}] is not set in the site file "
                              f"(EXOPIPE3_SITE={os.environ.get('EXOPIPE3_SITE')})")
    if not (os.path.isfile(python) and os.access(python, os.X_OK)):
        raise MncLookupFailed(f"the MNC helper's interpreter {python} (site PYTHON[{MNC_PYTHON_KEY!r}]) is not an executable "
                              "file on this host")
    return python


def lookup_bad_antennas(obs_mjd, name, logger):
    """The antennas that the MNC antenna-health record nearest obs_mjd (MJD, days) marks bad: the record that
    run_antenna_flagging returns, without touching a set. name (a set or an LST hour) goes into the record and the messages.
    Raises MncLookupFailed as described there. Used by run_antenna_flagging (per set) and phase1/night_plan.py (per hour)."""
    # Repo tools/ location (R-GC9, Gregg 2026-08-13): missing callee = hard
    # refusal, never a silent skip.
    _repo_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    helper_script = os.path.join(_repo_root, "tools", "get_bad_antennas_mnc.py")
    if not os.path.exists(helper_script):
        raise MncLookupFailed(
            f"get_bad_antennas_mnc.py not found at {helper_script} — "
            "MNC bad-antenna query REFUSED (R-GC9)")

    cmd = [mnc_python(), helper_script, repr(obs_mjd)]
    try:
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=MNC_HELPER_TIMEOUT_S)
    except Exception as e:
        raise MncLookupFailed(f"{name}: the MNC helper could not be run: {type(e).__name__}: {e}") from e
    if res.returncode != 0:
        tail = " | ".join((res.stderr or "").strip().splitlines()[-3:])
        raise MncLookupFailed(f"{name}: the MNC helper exited with status {res.returncode} for MJD {obs_mjd:.6f}: "
                              f"{tail or 'no error output'}")
    data = None
    for line in reversed((res.stdout or "").strip().splitlines()):
        try:
            d = json.loads(line)
        except Exception:
            continue
        if isinstance(d, dict):
            data = d
            break
    try:
        if data is None or any(k not in data for k in MNC_RECORD_KEYS):
            raise ValueError(f"no JSON record with {', '.join(MNC_RECORD_KEYS)}")
        matched_mjd = data['data_timestamp_mjd']
        if isinstance(matched_mjd, bool) or not isinstance(matched_mjd, (int, float)) or not np.isfinite(matched_mjd):
            raise ValueError(f"data_timestamp_mjd {matched_mjd!r} is not a finite number")
        matched_mjd = float(matched_mjd)
        bad = data['bad_correlator_numbers']
        if not isinstance(bad, list):
            raise ValueError(f"bad_correlator_numbers is {type(bad).__name__}, not a list")
        if any(type(x) is not int for x in bad):           # never coerced: "3", 3.7 and true are refused
            raise ValueError(f"bad_correlator_numbers holds a value that is not an integer: {bad!r}")
        bad = sorted(set(bad))
    except Exception as e:
        raise MncLookupFailed(f"{name}: the MNC helper printed no valid record ({e}); its output ended: "
                              f"{(res.stdout or '').strip()[-300:]!r}") from e
    rec = dict(ms=name, requested_mjd=obs_mjd, matched_health_mjd=matched_mjd, gap_days=matched_mjd - obs_mjd,
               bad_correlator_numbers=bad)
    logger.info(f"MNC antenna health for {name}: requested MJD {obs_mjd:.6f}, matched record MJD {matched_mjd:.6f} "
                f"(gap {rec['gap_days']:+.4f} d), bad correlators: {bad}")
    return rec


def run_antenna_flagging(ms_path, context, script_dir, logger):
    """Flag the antennas that the MNC antenna-health record nearest the set's start time marks bad.

    Returns the lookup record: the set, the requested MJD (the set's start, OBSERVATION TIME_RANGE converted from MJD
    seconds), the matched health-record MJD, their gap in days (matched minus requested), and the bad correlator
    numbers. Raises MncLookupFailed, naming the cause, when the set's start time cannot be read, when the helper or its
    interpreter (mnc_python) is missing, when the helper cannot be run, runs past MNC_HELPER_TIMEOUT_S, exits with an error
    (it does when an antenna name cannot be mapped to a correlator) or prints no valid JSON record (a matched MJD that is not a
    finite number, a correlator that is not an integer), or when the flag write fails. An empty bad-antenna list is a success
    only when it comes from a valid record."""
    name = os.path.basename(os.path.normpath(ms_path))
    try:
        with pt.table(os.path.join(ms_path, 'OBSERVATION'), ack=False) as t:
            time_range = t.getcol('TIME_RANGE')[0]
        obs_mjd = mjd_from_ms_time(time_range[0])
    except Exception as e:
        raise MncLookupFailed(f"{name}: the set's start time (OBSERVATION TIME_RANGE) could not be read: "
                              f"{type(e).__name__}: {e}") from e

    rec = lookup_bad_antennas(obs_mjd, name, logger)
    bad = rec['bad_correlator_numbers']
    if bad:
        bad_ant_str = ",".join(map(str, bad))
        logger.warning(f"!!! FLAGGING BAD ANTENNAS: {bad_ant_str} !!!")
        try:
            flagdata(vis=ms_path, mode='manual', antenna=bad_ant_str, flagbackup=False)
        except Exception as e:
            raise MncLookupFailed(f"{name}: flagging the bad antennas {bad_ant_str} failed: "
                                  f"{type(e).__name__}: {e}") from e
    return rec


def analyze_snapshot_quality(image_list, logger):
    """Analyze Stokes V snapshot images for QA. Returns bad scan indices and stats.

    Each snapshot image corresponds to one scan in the MS (1:1 mapping).
    The index in the sorted image list == the scan index.
    """
    stats = []
    for idx, img_path in enumerate(image_list):
        try:
            with fits.open(img_path) as hdul:
                data = hdul[0].data.squeeze()
                h, w = data.shape
                cw, ch = w // 2, h // 2
                box_r = 512
                center_region = data[ch-box_r:ch+box_r, cw-box_r:cw+box_r]
                rms = np.nanstd(center_region)
                peak = np.nanmax(np.abs(data))
                stats.append({'idx': idx, 'rms': rms, 'peak': peak, 'file': os.path.basename(img_path)})
        except Exception: continue

    if not stats: return [], []
    rmses = np.array([s['rms'] for s in stats])
    med_rms = np.nanmedian(rmses)
    std_rms = mad_std(rmses, ignore_nan=True)
    high_rms_thresh = med_rms + (3.0 * std_rms)
    low_rms_thresh = 0.5 * med_rms

    bad_indices = []
    for s in stats:
        if s['rms'] > high_rms_thresh: bad_indices.append(s['idx'])
        elif s['rms'] < low_rms_thresh: bad_indices.append(s['idx'])
    logger.info(f"QA: Flagged {len(bad_indices)}/{len(stats)} integrations. Median RMS: {med_rms:.4f}")
    return bad_indices, stats


def plot_snapshot_diagnostics(stats, bad_indices, work_dir, subband):
    if not stats: return
    rmses = [s['rms'] for s in stats]; indices = [s['idx'] for s in stats]
    plt.figure(figsize=(10, 6))
    plt.plot(indices, rmses, 'b.-', label='RMS (Stokes V)')
    if bad_indices:
        bad_rmses = [stats[i]['rms'] for i in range(len(stats)) if stats[i]['idx'] in bad_indices]
        bad_idxs = [stats[i]['idx'] for i in range(len(stats)) if stats[i]['idx'] in bad_indices]
        plt.plot(bad_idxs, bad_rmses, 'rx', markersize=10, label='Flagged')
    plt.xlabel("Scan Index"); plt.ylabel("Image RMS (Jy/beam)")
    plt.title(f"Snapshot Quality: {subband}"); plt.legend(); plt.grid(True, alpha=0.3)
    plt.savefig(os.path.join(work_dir, "QA", f"snapshot_rms_vs_time_{subband}.png"))
    plt.close()


def flag_bad_integrations(ms_path, bad_indices, n_total, logger):
    """Flag bad scans using SCAN_NUMBER.

    Each snapshot index maps 1:1 to a scan in the MS. We read the unique
    scan numbers, map bad_indices to scan numbers, and flag by scan.
    This is cleaner and more reliable than time-range flagging.
    """
    if not bad_indices:
        return
    try:
        with pt.table(ms_path, ack=False) as t:
            scans = t.getcol("SCAN_NUMBER")
            unique_scans = sorted(set(scans))

        # Map snapshot indices to scan numbers
        bad_scans = []
        for idx in sorted(bad_indices):
            if idx < len(unique_scans):
                bad_scans.append(unique_scans[idx])
            else:
                logger.warning(f"Snapshot index {idx} exceeds scan count ({len(unique_scans)})")

        if not bad_scans:
            logger.warning("No valid scan numbers found for flagging.")
            return

        scan_str = ",".join(str(s) for s in bad_scans)
        logger.info(f"Applying QA flags on {len(bad_scans)} scans: {scan_str}")
        flagdata(vis=ms_path, mode='manual', scan=scan_str, flagbackup=False)
    except Exception as e:
        logger.error(f"Failed to apply QA flags: {e}")


# --- IMAGE UTILITIES ---
def find_deep_image(run_dir, freq_mhz, pol='I'):
    pat_root = os.path.join(run_dir, f"{int(freq_mhz)}MHz", pol, "deep", "*Taper*pbcorr.fits")
    pat_local = os.path.join(run_dir, pol, "deep", "*Taper*pbcorr.fits")
    candidates = of_kind(glob.glob(pat_root) + glob.glob(pat_local))
    if not candidates:
        pat_root_raw = os.path.join(run_dir, f"{int(freq_mhz)}MHz", pol, "deep", "*Taper*image.fits")
        pat_local_raw = os.path.join(run_dir, pol, "deep", "*Taper*image.fits")
        candidates = glob.glob(pat_root_raw) + glob.glob(pat_local_raw)
    candidates = of_kind(candidates)
    if candidates:
        return sorted(candidates)[0]
    return None


def extract_sources_to_df(filename, logger=None, thresh_pix=10.0):
    if logger is None: logger = get_logger("Utils.Extractor")
    try:
        logger.info(f"Extracting sources from {os.path.basename(filename)} (thresh_pix={thresh_pix:.0f})...")
        img = bdsf.process_image(filename, thresh_pix=thresh_pix, thresh_isl=5.0,
                                 adaptive_rms_box=True, quiet=True)
        sources_raw = []
        for s in img.sources:
            if not np.isnan(s.posn_sky_max[0]):
                sources_raw.append({
                    'ra': s.posn_sky_max[0], 'dec': s.posn_sky_max[1],
                    'flux_peak_I_app': s.peak_flux_max,
                    'maj': getattr(s, 'maj_axis', 0.0),
                    'min': getattr(s, 'min_axis', 0.0)
                })
        if not sources_raw:
            logger.warning(f"No sources found in {filename}")
            return pd.DataFrame()
        return pd.DataFrame(sources_raw)
    except Exception as e:
        logger.error(f"BDSF extraction failed for {filename}: {e}")
        return pd.DataFrame()


def interval_midpoints(times_s, interval_s, n_intervals):
    """MIDPOINT (MJD seconds) of each WSClean -intervals-out interval.  WSClean splits the N unique timesteps by index -
    interval i = timesteps [i*N//n, (i+1)*N//n) - and at OVRO-LWA the MS TIME is the integration START (validate_fits_headers
    TIMEFIX v2, re-checked 2026-10-03 against the raw 10-s visibility files), so the midpoint is (start of the interval's first
    integration + end of its last) / 2.  Returns [(first_timestep_time, midpoint)] per interval."""
    T = np.unique(np.asarray(times_s, dtype=float)); N = len(T); n = max(1, int(n_intervals))
    out = []
    for i in range(n):
        k0, k1 = (i * N) // n, ((i + 1) * N) // n
        if k1 <= k0:
            raise RuntimeError("interval %d of %d holds no timestep (%d timesteps)" % (i, n, N))
        out.append((T[k0], 0.5 * (T[k0] + T[k1 - 1] + interval_s)))
    return out


def add_timestamps_to_images(target_dir, prefix, ms_path, n_intervals, logger):
    """Rename the interval outputs of one WSClean run (-tNNNN, or the single image) with each interval's MIDPOINT time
    (the Phase-1 filename convention: filename timestamps are interval midpoints).

    FIX 2026-10-03 (Gregg: "Fix it at all stages of the pipeline"; ledger FINDING-PHASE1-SNAPSHOT-FILENAME-TIMES-WRONG).  The
    midpoint used to be t_min + (i + 1/2) x (t_max - t_min) / n - an even division of the MS TIME span, which spans n-1
    integrations (drift through the hour) and ignores missing integrations (a different drift per subband): the same
    10-s integration was named 12:41:47 / 12:41:51 / 12:42:03 at 36 / 27 / 32 MHz (19h 2025-05-03), and names were off by
    up to 26 s.  Now the MS's own integration times (interval_midpoints), and every interval image is CHECKED against its own
    DATE-OBS (WSClean writes the interval's first timestep): a mismatch above 1 s REFUSES (raises) instead of naming an
    image with the wrong time."""
    with pt.table(ms_path, ack=False) as t:
        times = t.getcol("TIME")
        dt = float(np.median(t.getcol("INTERVAL")))
    files = glob.glob(os.path.join(target_dir, f"{prefix}*-*.fits"))
    if not files:
        return False
    mids = interval_midpoints(times, dt, n_intervals)
    for i, (t_first, t_mid) in enumerate(mids):
        ts_str = Time(t_mid / 86400.0, format='mjd', scale='utc').datetime.strftime("%Y%m%d_%H%M%S")
        old_suffix = f"-t{i:04d}" if n_intervals > 1 else ""
        if n_intervals > 1:
            mine = [f for f in files if old_suffix in os.path.basename(f)]
        else:
            mine = [f for f in files if f"-{ts_str}" not in os.path.basename(f)]
        if not mine:
            continue
        ref = next((f for f in mine if f.endswith("-image.fits")), mine[0])
        d_obs = fits.getheader(ref).get("DATE-OBS")
        if d_obs:
            d_s = Time(d_obs, format='isot', scale='utc').mjd * 86400.0
            if abs(d_s - t_first) > 1.0:
                raise RuntimeError(f"interval {i}: {os.path.basename(ref)} DATE-OBS {d_obs} differs from the MS interval start "
                                   f"{Time(t_first / 86400.0, format='mjd').isot} by {d_s - t_first:+.1f} s - names not written")
        for f_path in mine:
            f_name = os.path.basename(f_path)
            if n_intervals > 1:
                new_name = f_name.replace(old_suffix, f"-{ts_str}")
            else:
                base, ext = os.path.splitext(f_name)
                new_name = f"{base}-{ts_str}{ext}"
            shutil.move(f_path, os.path.join(target_dir, new_name))
    return True


# --- FILE UTILITIES ---
def valid_datetime(s):
    try: return datetime.strptime(s.replace('T', ':').split('.')[0], '%Y-%m-%d:%H:%M:%S')
    except ValueError: raise argparse.ArgumentTypeError(f"Not a valid datetime: '{s}'")


def find_archive_files_for_subband(start_dt, end_dt, subband, logger, input_dir=None):
    file_list = []
    # A set is a directory X.ms or a tar of one, X.ms.tar (the 2026-11-27 listing: 49,486 tars in 138 hour folders of
    # 2025-01-08 and 2025-05-07). Anchored at the end: a partial tar (X.ms.tar.tmp.<pid>) is not a set.
    filename_pattern = re.compile(r'(\d{8})_(\d{6})_' + re.escape(subband) + r'(?:|_averaged)\.ms(?:\.tar)?$')
    if input_dir:
        search_pattern = os.path.join(input_dir, f'*{subband}*.ms')
        for f_path in glob.glob(search_pattern):
            match = filename_pattern.search(os.path.basename(f_path))
            if match:
                date_str_file, time_str_file = match.groups()
                try:
                    file_start_dt = datetime.strptime(date_str_file + time_str_file, '%Y%m%d%H%M%S')
                    if start_dt <= (file_start_dt + timedelta(seconds=5)) < end_dt:
                        file_list.append(f_path)
                except ValueError: pass
    else:
        from exopipe.common.phase_roots import raw_root
        base_dir = raw_root()             # the launcher's raw root (EXOPIPE_RAW_ROOT), else the averaged sets
        current_hour = start_dt.replace(minute=0, second=0, microsecond=0)
        end_buffer = end_dt + timedelta(hours=1)
        while current_hour <= end_buffer:
            date_str = current_hour.strftime('%Y-%m-%d')
            hour_str = current_hour.strftime('%H')
            target_dir = os.path.join(base_dir, subband, date_str, hour_str)
            if os.path.isdir(target_dir):
                for f in os.listdir(target_dir):
                    match = filename_pattern.search(f)
                    if match:
                        date_str_file, time_str_file = match.groups()
                        try:
                            file_start_dt = datetime.strptime(date_str_file + time_str_file, '%Y%m%d%H%M%S')
                            if start_dt <= (file_start_dt + timedelta(seconds=5)) < end_dt:
                                file_list.append(os.path.join(target_dir, f))
                        except ValueError: pass
            current_hour += timedelta(hours=1)
    # One entry per set: a set archived both as X.ms and as X.ms.tar (46,645 such pairs in the 2026-11-27 listing; the pair
    # compared held the same 104 files with the same sizes) is staged from the directory, as before.
    have = set(file_list)
    pairs = [f for f in file_list if f.endswith('.tar') and f[:-4] in have]
    if pairs:
        logger.info(f"{len(pairs)} sets are archived both as a directory and as a tar: staged from the directory")
    return sorted(set(file_list) - set(pairs))


def copy_and_prepare_files(file_list, dest_dir, subband, logger, attempts=None):
    """Stage every archived set of file_list into dest_dir with checked copies (exopipe/_safe_copy.py): a directory set by
    checked_copy, a tar set (X.ms.tar) by checked_untar into X.ms. Returns the staged paths, in file_list's order.

    A set that cannot be copied whole after its attempts REFUSES the subband: the error is raised (the process exits non-zero,
    so the hour is a visible gap; gates refuse, they do not warn), after the sets this call staged are removed. No set is
    dropped with a log line. `attempts` (a dict), when given, receives {staged name: attempts} for every set that needed
    more than one."""
    copied = []
    try:
        for f in file_list:
            name = os.path.basename(f)
            dest = os.path.join(dest_dir, name[:-4] if name.endswith('.tar') else name)
            if os.path.exists(dest): shutil.rmtree(dest)
            rec = checked_untar(f, dest) if name.endswith('.tar') else checked_copy(f, dest)
            copied.append(dest)
            if rec['attempts'] > 1:
                logger.warning(f"Staging {name}: {rec['attempts']} attempts ({'; '.join(rec['failed_attempts'])})")
                if attempts is not None:
                    attempts[os.path.basename(dest)] = rec['attempts']
    except BaseException as e:
        logger.error(f"Staging REFUSED for {subband} ({len(copied)} of {len(file_list)} sets staged, now removed): {e}")
        for d in copied:
            shutil.rmtree(d, ignore_errors=True)
        raise
    return copied


def staging_record_path(work_dir, subband):
    return os.path.join(work_dir, "QA", f"staging_record_{subband}.json")


def update_staging_record(work_dir, subband, fields, fresh=False):
    """Merge `fields` into the subband's staging record, QA/staging_record_<subband>.json (the sets found in the archive,
    staged, removed at calibration, pruned by the concat auto-heal, in the final concat), written atomically: <path>.part,
    then os.replace. fresh=True: a new record of `fields` only (the setup stage starts the run's record; nothing of an
    earlier run's is kept). Returns the record."""
    path = staging_record_path(work_dir, subband)
    record = {}
    if os.path.exists(path) and not fresh:
        with open(path) as f:
            record = json.load(f)
    record.update(fields)
    record['subband'] = subband
    os.makedirs(os.path.dirname(path), exist_ok=True)
    part = path + ".part"
    with open(part, "w") as f:
        json.dump(record, f, indent=1, sort_keys=True)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(part, path)
    return record
