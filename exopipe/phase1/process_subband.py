#!/usr/bin/env python3
"""
process_subband.py  OVRO-LWA Pipeline Worker
Handles all three stages of per-subband processing:
  SETUP ? PEEL ? IMAGE (+ Science + Archive)
--skip_science (the driver's front end): no Science; Phase 1 ends after imaging, its quality gates, the movies and the archive.

All compute-heavy work happens on NVMe (/fast/gh/main/).
Only final archiving copies results to Lustre.

MERGED: Old stable base + new improvements (run_casa_task, etc.)
"""
import argparse
import os
import sys
import socket
import shutil
import time
import logging
import glob
import subprocess
import pickle
import traceback
import json
import numpy as np
from datetime import datetime
from astropy.time import Time
from astropy.io import fits
from astropy.wcs import WCS

from exopipe.common import pipeline_config as config
from exopipe.common import exclusions   # the refusal record (REFUSED.json) of a refused subband; light imports
from exopipe.phase2 import pipeline_utils as utils
from exopipe.phase1 import antenna_check   # the hour's bad antennas: the health record and our own check (light imports; tested in CI)
from exopipe.phase1 import aoflagger_step   # step 3's AOFlagger strategy (light imports; tested in CI)
from exopipe.phase1 import hot_baseline_step   # step 5 (light imports; tested in CI)
from exopipe.phase1 import hour_v_step   # the hour V step's column, peel-port item 9 (light imports; tested in CI)
from exopipe.phase1 import image_grid   # each subband's image size and pixel scale (light imports; tested in CI)
from exopipe.phase1 import line_channel_flag   # listed line channels flagged before the peel (light imports; tested in CI)
from exopipe.common.image_names import of_kind
from exopipe.phase1 import known_bad_flag   # the known-bad baselines flagged before the peel (light imports; tested in CI)
from exopipe._safe_copy import checked_copy
from casacore.tables import table

# --- OPTIONAL HEAVY IMPORTS (guarded) ---
try:
    from exopipe.phase1 import hot_baseline_worker
    HOT_BASELINE_IMPORT_ERROR = None
except ImportError as _e:
    hot_baseline_worker = None
    HOT_BASELINE_IMPORT_ERROR = _e      # the refusal is recorded as kind "error" with this traceback (hot_baseline_step)

try:
    from exopipe.phase2.extractor_pb_75 import (
        generate_warp_screens,
        apply_warp,
        load_catalog as load_ref_catalog
    )
except ImportError:
    generate_warp_screens = None
    apply_warp = None
    load_ref_catalog = None

try:
    from exopipe.phase3.lib.photometry import cutout
except ImportError:
    cutout = None

try:
    from exopipe.phase3.lib.photometry import solar_system_cutout
except ImportError:
    solar_system_cutout = None

try:
    import transient_search as trans_tools
except ImportError:
    trans_tools = None

try:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import matplotlib.animation as animation
except ImportError:
    animation = None

os.environ['OPENBLAS_NUM_THREADS'] = '1'

try:
    from exopipe.phase2.pb_correct import apply_pb_correction, BeamCorrectionRefused, FrequencyRefused
except ImportError:
    apply_pb_correction = BeamCorrectionRefused = FrequencyRefused = None

# --- LOGGING ---
# Use logger name = SLURM node for easy identification in logs
sys.stdout.reconfigure(line_buffering=True)
logging.basicConfig(
    format='%(asctime)s - [%(name)s] - %(levelname)s - %(message)s',
    level=logging.INFO,
    stream=sys.stdout
)
logger = logging.getLogger(os.environ.get('SLURMD_NODENAME', socket.gethostname()))

NVME_WORK_ROOT = "/fast/gh/main"   # the setup stage's work directories: <root>/<lst>/<date>/<run label>/<subband>


# =============================================================================
# HELPERS
# =============================================================================

def save_state(work_dir, args):
    """Persist argparse Namespace to disk so later stages can recover it."""
    try:
        with open(os.path.join(work_dir, "pipeline_args.pkl"), "wb") as f:
            pickle.dump(args, f)
    except Exception as e:
        logger.warning(f"Failed to save state: {e}")


def load_state(work_dir):
    """Load persisted argparse Namespace from a previous stage."""
    try:
        with open(os.path.join(work_dir, "pipeline_args.pkl"), "rb") as f:
            return pickle.load(f)
    except Exception:
        return None


def run_subprocess(cmd, description):
    """Wrapper that logs and raises on failure."""
    logger.info(f"START: {description}")
    try:
        subprocess.run(cmd, check=True)
        logger.info(f"DONE: {description}")
    except subprocess.CalledProcessError as e:
        logger.error(f"FAILED: {description} (Exit Code: {e.returncode})")
        raise


def stage_and_calibrate(archive_files, work_dir, subband, bp_table, xy_table, antennas):
    """Check the pinned line list and the known-bad baseline list (a missing or changed line list, or a known-bad list
    the loader refuses, REFUSES the subband before anything is staged), stage the archived sets (checked copies: a set that
    cannot be copied whole REFUSES the subband, the error is raised), flag exact zeros, flag the listed line channels (an
    off-grid channel axis REFUSES the subband, line_channel_flag), flag the known-bad baselines (a listed antenna the set
    does not name REFUSES the subband, known_bad_flag), flag the hour's bad antennas (antennas, antenna_check.hour_antennas'
    record; flags that cannot be written REFUSE the subband), apply the calibration (a set that fails it is removed, as before), and write the
    subband's staging record (QA/staging_record_<subband>.json): the sets found, staged (copy attempts where more than 1),
    each set's zero, line and known-bad flags, the bad antennas and where they come from, removed at each step, or the refusal. The record is
    started anew (an earlier run's fields are not kept). Returns the calibrated sets."""
    found = [os.path.basename(f) for f in archive_files]
    # The line list first: a missing or changed list refuses the subband before an hour of sets is read from Lustre
    try:
        raw_lines, list_path, list_sha = line_channel_flag.load_list()
    except exclusions.SubbandRefusal as e:
        logger.critical(f"Line-channel list refused subband {subband} (nothing staged): {e}")
        utils.update_staging_record(work_dir, subband, {'found': found, 'line_flag_refused': str(e),
                                                        'setup_utc': datetime.utcnow().isoformat(timespec='seconds')},
                                    fresh=True)
        raise
    # The known-bad baseline list next, for the same reason: a list the hot-baseline step's loader refuses (unreadable, a
    # missing field, a malformed entry or name, an antenna paired with itself, a pair listed twice) refuses the subband
    try:
        known_bad = known_bad_flag.load_list()
    except exclusions.SubbandRefusal as e:
        logger.critical(f"Known-bad baseline list refused subband {subband} (nothing staged): {e}")
        utils.update_staging_record(work_dir, subband, {'found': found, 'known_bad_flag_refused': str(e),
                                                        'setup_utc': datetime.utcnow().isoformat(timespec='seconds')},
                                    fresh=True)
        raise
    attempts = {}
    try:
        ms_files = utils.copy_and_prepare_files(archive_files, work_dir, subband, logger, attempts=attempts)
    except BaseException as e:
        utils.update_staging_record(work_dir, subband, {'found': found, 'staging_refused': str(e),
                                                        'setup_utc': datetime.utcnow().isoformat(timespec='seconds')},
                                    fresh=True)
        raise

    # Exactly-zero visibilities flagged first, on each staged set (Gregg 2026-11-30, the zero flag as Phase 1's first
    # flagging step: "Approved."): lost data arrive as unflagged exact zeros, and the PEEL stage solves on each set before the
    # image stage concatenates them, so each set is flagged here, before the bad-antenna flags, the calibration and the peel.
    # FLAG becomes the old flags OR (DATA == 0); DATA is not changed.  A set whose zero flag fails is removed, as a set that
    # fails calibration is.  The image stage flags exact zeros again on the concatenation (aoflagger_step.run_step).
    zero_flags, removed_zero = {}, []
    staged = list(ms_files)
    ms_files = []
    for ms in staged:
        try:
            z, k = aoflagger_step.flag_exact_zeros(table, ms)
        except Exception as e:
            logger.warning(f"Zero flag failed for {os.path.basename(ms)} ({e})  removing.")
            shutil.rmtree(ms)
            removed_zero.append({'name': os.path.basename(ms), 'error': str(e)})
            continue
        zero_flags[os.path.basename(ms)] = {'zero_visibilities': int(z), 'newly_flagged': int(k)}
        ms_files.append(ms)

    # Line channels flagged next, on each set (Gregg 2026-12-09: "all multiples of 4 MHz and any other repeat offenders";
    # 2026-12-11: "For new data, flag on 24 kHz data; for archival data, flag the coarse channels."): every channel holding a
    # raw channel of the pinned list (line_channel_flag), before the bad-antenna flags, the calibration and the peel.  A
    # set whose channel axis is off the raw channel grid REFUSES the subband (its staged sets still on disk are removed, the
    # record says why); a set whose FLAG write fails is removed, as at the zero flag.
    line_flags, removed_line, kept = {'list': line_channel_flag.list_record(list_path, list_sha)}, [], []
    try:
        for ms in ms_files:
            try:
                rec = line_channel_flag.flag_line_channels(table, ms, raw_lines)
            except exclusions.SubbandRefusal:
                raise
            except Exception as e:
                logger.warning(f"Line-channel flag failed for {os.path.basename(ms)} ({e})  removing.")
                shutil.rmtree(ms)
                removed_line.append({'name': os.path.basename(ms), 'error': str(e)})
                continue
            line_flags[os.path.basename(ms)] = rec
            kept.append(ms)
    except exclusions.SubbandRefusal as e:
        gone = {r['name'] for r in removed_line}
        on_disk = [m for m in ms_files if os.path.basename(m) not in gone]
        logger.critical(f"Line-channel flag refused subband {subband} ({len(on_disk)} staged sets removed): {e}")
        for m in on_disk:
            shutil.rmtree(m, ignore_errors=True)
        utils.update_staging_record(work_dir, subband, {
            'found': found, 'staged': [os.path.basename(m) for m in staged], 'copy_attempts_above_1': attempts,
            'zero_flags': zero_flags, 'removed_at_zero_flag': removed_zero, 'line_flags': line_flags,
            'removed_at_line_flag': removed_line, 'line_flag_refused': str(e),
            'removed_at_refusal': [os.path.basename(m) for m in on_disk],
            'setup_utc': datetime.utcnow().isoformat(timespec='seconds')}, fresh=True)
        raise
    ms_files = kept

    # Known-bad baselines flagged next, on each set (Gregg 2026-12-15, R-GREGG-20261215-PEEL-SHELTER-AC-LENNOX-PAIRS-ON-
    # KNOWN-BAD-LIST-FLAGGED-EARLY-LWA128-LWA160-EXEMPLAR: "Those baselines should be on a bad baseline list that gets flagged
    # early in the pipeline."; 2026-12-16, R-GREGG-20261216-PEEL-FLAG-TIER1-AC-HOT-BASELINES-AND-ADJACENT-ARX-LINES-KNOWN-BAD-
    # LIST-V2: "Flag the tier 1 hot baselines and the adjacent ARX lines. It's good practice."): every row of a pair of the
    # hot-baseline step's known-bad list (known_bad_flag), all channels and all four correlations, at any length, before the
    # bad-antenna flags, the calibration and the peel; the hot-baseline step flags the same list again after the peel.  A
    # listed antenna the set does not name REFUSES the subband (its staged sets still on disk are removed, the record says
    # why); a set whose FLAG write fails is removed, as at the zero and line flags.
    known_bad_flags, removed_known_bad, kept = {'list': known_bad_flag.list_record(known_bad)}, [], []
    try:
        for ms in ms_files:
            try:
                rec = known_bad_flag.flag_known_bad(table, ms, known_bad)
            except exclusions.SubbandRefusal:
                raise
            except Exception as e:
                logger.warning(f"Known-bad baseline flag failed for {os.path.basename(ms)} ({e})  removing.")
                shutil.rmtree(ms)
                removed_known_bad.append({'name': os.path.basename(ms), 'error': str(e)})
                continue
            known_bad_flags[os.path.basename(ms)] = rec
            kept.append(ms)
    except exclusions.SubbandRefusal as e:
        gone = {r['name'] for r in removed_known_bad}
        on_disk = [m for m in ms_files if os.path.basename(m) not in gone]
        logger.critical(f"Known-bad baseline flag refused subband {subband} ({len(on_disk)} staged sets removed): {e}")
        for m in on_disk:
            shutil.rmtree(m, ignore_errors=True)
        utils.update_staging_record(work_dir, subband, {
            'found': found, 'staged': [os.path.basename(m) for m in staged], 'copy_attempts_above_1': attempts,
            'zero_flags': zero_flags, 'removed_at_zero_flag': removed_zero, 'line_flags': line_flags,
            'removed_at_line_flag': removed_line, 'known_bad_flags': known_bad_flags,
            'removed_at_known_bad_flag': removed_known_bad, 'known_bad_flag_refused': str(e),
            'removed_at_refusal': [os.path.basename(m) for m in on_disk],
            'setup_utc': datetime.utcnow().isoformat(timespec='seconds')}, fresh=True)
        raise
    ms_files = kept

    # Flag the hour's bad antennas; a set where that fails REFUSES the subband (its bad antennas would go in unseen).
    for ms in ms_files:
        try:
            utils.run_antenna_flagging(ms, antennas['bad_correlator_numbers'], logger)
        except utils.MncLookupFailed as e:
            logger.critical(f"Bad antennas not flagged, subband {subband} refused ({len(ms_files)} staged sets removed): {e}")
            for m in ms_files:             # the refused subband's staged sets are removed, as a staging refusal's are
                shutil.rmtree(m, ignore_errors=True)
            utils.update_staging_record(work_dir, subband, {
                'found': found, 'staged': [os.path.basename(m) for m in staged], 'copy_attempts_above_1': attempts,
                'zero_flags': zero_flags, 'removed_at_zero_flag': removed_zero, 'line_flags': line_flags,
                'removed_at_line_flag': removed_line, 'known_bad_flags': known_bad_flags,
                'removed_at_known_bad_flag': removed_known_bad, 'bad_antennas': antennas, 'antenna_flag_refused': str(e),
                'removed_at_refusal': [os.path.basename(m) for m in ms_files],
                'setup_utc': datetime.utcnow().isoformat(timespec='seconds')}, fresh=True)
            raise

    # Apply bandpass + XY-phase calibration
    valid_ms_files, removed = [], []
    for ms in ms_files:
        if utils.apply_calibration(ms, bp_table, xy_table, logger):
            valid_ms_files.append(ms)
        else:
            logger.warning(f"Calibration failed for {os.path.basename(ms)}  removing.")
            shutil.rmtree(ms)
            removed.append(os.path.basename(ms))

    utils.update_staging_record(work_dir, subband, {
        'found': found, 'staged': [os.path.basename(m) for m in staged], 'copy_attempts_above_1': attempts,
        'zero_flags': zero_flags, 'removed_at_zero_flag': removed_zero, 'line_flags': line_flags,
        'removed_at_line_flag': removed_line, 'known_bad_flags': known_bad_flags,
        'removed_at_known_bad_flag': removed_known_bad, 'bad_antennas': antennas, 'removed_at_calibration': removed,
        'setup_utc': datetime.utcnow().isoformat(timespec='seconds')}, fresh=True)
    return valid_ms_files


def concat_and_record(ms_files, work_dir, subband):
    """concatenate_with_auto_heal, then the staging record gets the sets pruned by the auto-heal (name, attempt, error line)
    and the sets in the final concat, or the refusal. Raises when the concat is refused or no attempt succeeded."""
    pruned = []
    utc = datetime.utcnow().isoformat(timespec='seconds')
    try:
        concat_ms = utils.concatenate_with_auto_heal(ms_files, work_dir, subband, logger, pruned=pruned)
    except utils.ConcatRefused as e:
        utils.update_staging_record(work_dir, subband, {
            'pruned_by_concat_auto_heal': pruned, 'final_concat': None, 'concat_utc': utc,
            'concat_refused': {'attempt': e.attempt, 'error_lines': e.error_lines}})
        raise
    gone = set(p['name'] for p in pruned)
    final = [os.path.basename(m) for m in sorted(ms_files) if os.path.basename(m) not in gone] if concat_ms else None
    utils.update_staging_record(work_dir, subband, {'pruned_by_concat_auto_heal': pruned, 'final_concat': final,
                                                    'concat_utc': utc, 'concat_refused': None})   # an earlier refusal cleared
    if concat_ms is None:
        raise exclusions.SubbandRefusal(f"Concatenation failed irrecoverably for {subband}: no attempt succeeded after"
                                        " the auto-heal's pruning.", step="concatenation")
    return concat_ms


def _archive_tree(src, dest):
    """Checked copy of a product tree to the archive, dest replaced (as shutil.copytree after an rmtree). Raises when no
    complete copy is made in its attempts; the partial copy is removed."""
    if os.path.exists(dest):
        shutil.rmtree(dest)
    rec = checked_copy(src, dest)
    if rec['attempts'] > 1:
        logger.warning(f"Archive copy of {src}: {rec['attempts']} attempts ({'; '.join(rec['failed_attempts'])})")


def _archive_file(src, dest_dir):
    """Checked copy of a product file into dest_dir (as shutil.copy: the mode, not the times). Raises as _archive_tree."""
    rec = checked_copy(src, os.path.join(dest_dir, os.path.basename(src)), times=False)
    if rec['attempts'] > 1:
        logger.warning(f"Archive copy of {src}: {rec['attempts']} attempts ({'; '.join(rec['failed_attempts'])})")


def _obs_date(start_time):
    """The observation date (YYYY-MM-DD) of a --start_time: the archive's date directory, or "unknown"."""
    try:
        date_str = start_time.replace('T', ':').split('.')[0]
        return datetime.strptime(date_str, '%Y-%m-%d:%H:%M:%S').strftime('%Y-%m-%d')
    except Exception:
        return "unknown"


def refuse_subband(step, reason, subband, work_dir, lst_label, obs_date, run_label, stage, exc=None):
    """Every refusal of a subband by Phase 1 ends here (the refusal-record rule of closed PR #157, ported 2026-11-30): the
    record exclusions.REFUSAL_RECORD (REFUSED.json: the step, the reason, the UTC time from the clock, the run label, where
    and by which job) is written into the subband's work directory and its archive directory
    LUSTRE_ARCHIVE_DIR/<lst>/<date>/<run label>/<subband> (where the archive step puts the subband's products), and the stage
    exits with exclusions.REFUSED_EXIT_CODE.  Downstream (Phase 2's collector, the night's science aggregation) a subband
    whose REFUSED.json is newer than all of its images is left out with this reason (exclusions.phase1_refusal): images there
    are an earlier attempt's.  The work directory's staging record, when there is one, goes into the record too.  A directory
    the record cannot be written into is logged; the refusal stands either way, and the subband is still never used: its
    attempt (exclusions.ATTEMPT_RECORD) never completes, so both stackers leave it out (exclusions.phase1_incomplete_attempt).
    The record's 'kind' is 'gate' for a gate's decision and 'error' for an unexpected exception exc (its traceback in
    'traceback'; exclusions.refusal_kind): both exit with REFUSED_EXIT_CODE and block use.  A record it overwrites (a
    science-only rerun refusing an hour refused before) stays in 'previous' (its step, host, job id, time and reason)."""
    run_label = run_label or "Unknown_Run"
    archive_dir = os.path.join(config.LUSTRE_ARCHIVE_DIR, str(lst_label), obs_date, run_label, str(subband))
    staging = None
    if work_dir:
        try:
            with open(os.path.join(work_dir, "QA", f"staging_record_{subband}.json")) as fh:
                staging = json.load(fh)
        except FileNotFoundError:
            pass
        except Exception as e:
            staging = f"unreadable ({type(e).__name__}: {e})"
    kind, tb = exclusions.refusal_kind(exc)
    dirs = [d for d in (work_dir, archive_dir) if d]
    record = {'status': 'refused', 'subband': subband, 'stage': stage, 'step': step, 'kind': kind, 'reason': reason,
              'time_utc': datetime.utcnow().isoformat(timespec='seconds') + 'Z', 'run_label': run_label,
              'lst': lst_label, 'obs_date': obs_date, 'work_dir': work_dir, 'archive_dir': archive_dir,
              'host': socket.gethostname(), 'slurm_job_id': os.environ.get('SLURM_JOB_ID'),
              'exit_code': exclusions.REFUSED_EXIT_CODE, 'staging_record': staging,
              'consequence': 'the subband is not imaged; an image in archive_dir older than this record is an earlier'
                             ' attempt\'s and is not used (Phase 2 collector, Phase 1 science aggregation)',
              'previous': exclusions.previous_refusal(dirs)}
    if tb:
        record['traceback'] = tb
    logger.critical(f"SUBBAND REFUSED ({kind}): {subband} at the {step} ({stage} stage): {reason}")
    written, failed = exclusions.write_refusal_record(dirs, record)
    for path in written.values():
        logger.critical(f"Refusal recorded: {path}")
    for d, err in failed.items():
        logger.critical(f"Refusal record NOT written in {d}: {err}")
    sys.exit(exclusions.REFUSED_EXIT_CODE)


def begin_attempt(subband, lst_label, obs_date, run_label, stage):
    """A new attempt of the subband starts (exclusions.ATTEMPT_RECORD, review round 1 of PR #208): its record (attempt id,
    run label, stage, Slurm job id, host, UTC time from the clock) is written in the archive subband directory
    LUSTRE_ARCHIVE_DIR/<lst>/<date>/<run label>/<subband> before any work. Until the archive step writes COMPLETED_RECORD
    with the same id (complete_attempt), both stackers leave the subband out, so an earlier attempt's images there are
    never taken as this one's. A record that cannot be written stops the stage (exit 1) before any work. Returns the id."""
    archive_dir = os.path.join(config.LUSTRE_ARCHIVE_DIR, str(lst_label), obs_date, run_label or "Unknown_Run",
                               str(subband))
    record = {'attempt_id': exclusions.new_attempt_id(), 'subband': subband, 'stage': stage, 'run_label': run_label,
              'lst': lst_label, 'obs_date': obs_date, 'host': socket.gethostname(),
              'slurm_job_id': os.environ.get('SLURM_JOB_ID'),
              'time_utc': datetime.utcnow().isoformat(timespec='seconds') + 'Z'}
    written, failed = exclusions.write_refusal_record([archive_dir], record, name=exclusions.ATTEMPT_RECORD)
    if failed:
        logger.critical(f"Attempt record NOT written in {archive_dir}: {failed[archive_dir]} -- the attempt does not start")
        sys.exit(1)
    logger.info(f"Attempt {record['attempt_id']} of {subband} started ({stage} stage): {written[archive_dir]}")
    return record['attempt_id']


def complete_attempt(archive_dir, attempt_id):
    """The attempt attempt_id passed every gate and its products are archived: exclusions.COMPLETED_RECORD (the same id,
    the job, host and UTC time) in archive_dir. An error raises (the stage fails; the subband stays out)."""
    record = {'attempt_id': attempt_id, 'host': socket.gethostname(), 'slurm_job_id': os.environ.get('SLURM_JOB_ID'),
              'time_utc': datetime.utcnow().isoformat(timespec='seconds') + 'Z'}
    written, failed = exclusions.write_refusal_record([archive_dir], record, name=exclusions.COMPLETED_RECORD)
    if failed:
        raise IOError(f"completion record not written in {archive_dir}: {failed[archive_dir]}")
    logger.info(f"Attempt {attempt_id} completed: {written[archive_dir]}")


def _image_stage_labels(args, org_args, science_out_dir=None):
    """(subband, LST label, observation date, archive run label) of the image stage, as its archive step uses them: the
    science label (the parent of --science_out_dir) for a science-only rerun that names one, else the run label."""
    subband = org_args.subband if org_args else args.subband
    lst_label = org_args.lst_label if org_args else args.lst_label
    obs_date = _obs_date(org_args.start_time if org_args else args.start_time)
    run_label = args.run_label if args.run_label else (org_args.run_label if org_args else "Unknown_Run")
    if getattr(args, 'resume_science', False) and getattr(args, 'science_out_dir', None) and science_out_dir:
        # science_out_dir = /fast/gh/main/{lst}/{date}/{science_label}/{subband}
        run_label = os.path.basename(os.path.dirname(science_out_dir))
    return subband, lst_label, obs_date, run_label


# =============================================================================
# HELPER: MOVIE GENERATION (runs on NVMe)
# =============================================================================

def generate_local_movies(work_dir, freq_str, snap_source_dir=None):
    """Generate raw + filtered MP4 movies from pilot snapshots.
    
    Args:
        work_dir: Output directory for movies
        freq_str: Frequency label (e.g., '55MHz')
        snap_source_dir: Directory containing snapshots/ (defaults to work_dir)
    """
    if animation is None:
        logger.warning("matplotlib.animation not available  skipping movie generation.")
        return

    logger.info("Generating Movies (Local NVMe)...")
    movie_dir = os.path.join(work_dir, "Movies")
    os.makedirs(movie_dir, exist_ok=True)
    source = snap_source_dir or work_dir
    snap_dir = os.path.join(source, "snapshots")

    for pol in ['I', 'V']:
        files = sorted(glob.glob(os.path.join(snap_dir, f"*{pol}-image*.fits")))
        if len(files) < 10:
            continue

        frames = []
        for f in files[:150]:
            try:
                frames.append(fits.getdata(f).squeeze())
            except Exception:
                pass

        if not frames:
            continue

        try:
            cube = np.array(frames)
            mid = len(cube) // 2

            # 1. Raw Movie (both I and V)  grayscale
            if pol == 'V':
                rms = np.nanstd(cube[mid])
                vmin, vmax = -5 * rms, 5 * rms
            else:
                vmin, vmax = np.nanpercentile(cube[mid], [1, 99.5])

            fig = plt.figure(figsize=(8, 8))
            ax = fig.add_axes([0, 0, 1, 1])
            ax.axis('off')
            ims = [[plt.imshow(fr, animated=True, origin='lower', cmap='gray',
                               vmin=vmin, vmax=vmax)] for fr in cube]
            ani = animation.ArtistAnimation(fig, ims, interval=100, blit=True)
            ani.save(os.path.join(movie_dir, f"{freq_str}_{pol}_Raw.mp4"),
                     writer='ffmpeg', dpi=150)
            plt.close(fig)

            # 2. Filtered Movie (Stokes I only  median subtraction)
            if pol == 'I':
                med = np.median(cube, axis=0)
                diff = cube - med
                rms = np.std(diff)
                fig = plt.figure(figsize=(8, 8))
                ax = fig.add_axes([0, 0, 1, 1])
                ax.axis('off')
                ims = [[plt.imshow(fr, animated=True, origin='lower', cmap='gray',
                                   vmin=-3 * rms, vmax=5 * rms)] for fr in diff]
                ani = animation.ArtistAnimation(fig, ims, interval=100, blit=True)
                ani.save(os.path.join(movie_dir, f"{freq_str}_{pol}_Filtered.mp4"),
                         writer='ffmpeg', dpi=150)
                plt.close(fig)

        except Exception as e:
            logger.error(f"Movie gen failed for {pol}: {e}")


# =============================================================================
# STAGE 1: SETUP (NVMe)
# =============================================================================

def run_stage_setup(args, submit=True):
    """
    Stage 1: Copy raw data to NVMe, flag, calibrate, then submit Peel + Image.
    All work happens on /fast/ (NVMe).
    submit=False (run_stage_hour): nothing is submitted; returns the work directory once the state and the peel list are
    written.
    """
    logger.info(f"--- STAGE 1: SETUP ({args.subband} | {args.run_label}) ---")

    # Skip 13 MHz subband (known to be unusable)
    if "13MHz" in args.subband or "13mhz" in args.subband.lower():
        logger.warning("13 MHz subband detected. Skipping.")
        sys.exit(0)

    # Parse observation date
    obs_date_str = _obs_date(args.start_time)

    # a new attempt of the subband starts (exclusions.ATTEMPT_RECORD in the archive directory) before anything of this
    # attempt can fail (the work directory's removal included), so any failure leaves ATTEMPT != COMPLETED; its id goes to
    # the image stage in the saved state, whose archive step completes it
    args.attempt_id = begin_attempt(args.subband, args.lst_label, obs_date_str, args.run_label, "setup")

    # Create work directory on NVMe (removed first: an earlier attempt's REFUSED.json goes with it; the archive directory's
    # stays until this attempt reaches its archive step, so the earlier attempt's images stay out until then)
    work_dir = f"{NVME_WORK_ROOT}/{args.lst_label}/{obs_date_str}/{args.run_label}/{args.subband}"
    if os.path.exists(work_dir):
        shutil.rmtree(work_dir)
    os.makedirs(work_dir, exist_ok=True)
    os.makedirs(os.path.join(work_dir, "QA"), exist_ok=True)
    os.chdir(work_dir)
    utils.redirect_casa_log(work_dir)

    def refuse(step, reason, exc=None):
        refuse_subband(step, reason, args.subband, work_dir, args.lst_label, obs_date_str, args.run_label, "setup", exc)

    # 1. Find & copy archive files to NVMe
    archive_files = utils.find_archive_files_for_subband(
        utils.valid_datetime(args.start_time),
        utils.valid_datetime(args.end_time),
        args.subband, logger,
        input_dir=getattr(args, 'input_dir', None)
    )
    if not archive_files:
        refuse("input data", f"no archived data sets found for {args.subband} between {args.start_time} and"
                             f" {args.end_time}")

    # 2.-3. The hour's bad antennas (no usable health record, too few sets to check, an array that sees nothing: SubbandRefusal),
    # stage (checked copies; a set that cannot be copied REFUSES the subband), flag, calibrate; staging record.
    # stage_and_calibrate raises only to refuse: antennas that could not be flagged (utils.MncLookupFailed), a line-channel
    # flag refusal (line_channel_flag: list missing or changed, channel axis off the raw grid; a SubbandRefusal), a known-bad
    # baseline flag refusal (known_bad_flag: list refused by its loader, a listed antenna the set does not name; a
    # SubbandRefusal) or a set that could not be staged (the copy's error)
    script_dir = os.path.dirname(os.path.abspath(__file__))
    try:
        antennas = antenna_check.hour_antennas(utils.valid_datetime(args.start_time), utils.valid_datetime(args.end_time),
                                               f"{args.lst_label} {obs_date_str}", logger,
                                               input_dir=getattr(args, 'input_dir', None), scratch=work_dir)
        valid_ms_files = stage_and_calibrate(archive_files, work_dir, args.subband, args.bp_table, args.xy_table, antennas)
    except exclusions.SubbandRefusal as e:
        refuse(e.step, str(e), e)
    except Exception as e:
        refuse("staging", f"{type(e).__name__}: {e}", e)

    if not valid_ms_files:
        refuse("calibration", f"none of the {len(archive_files)} archived sets found survived the exact-zero flag, the"
                              " line-channel flag, the known-bad baseline flag and the calibration (each set's outcome is"
                              " in the record's staging_record)")

    # 4. Save state & peel list
    save_state(work_dir, args)
    with open("peel_list.txt", "w") as f:
        for ms in valid_ms_files:
            f.write(f"{ms}\n")
    if not submit:
        return work_dir

    # 5. Submit Peel stage as Slurm array job (same node)
    current_node = os.environ.get('SLURMD_NODENAME', 'localhost')
    log_dir = os.path.join(
        config.LUSTRE_ARCHIVE_DIR, args.lst_label, obs_date_str,
        args.run_label, args.subband, "logs"
    )
    os.makedirs(log_dir, exist_ok=True)
    peel_log = os.path.join(log_dir, "Peel_%a.log")

    cmd_peel = [
        'sbatch',
        f'--job-name=Peel_{args.subband}',
        '--partition=general',
        f'--nodelist={current_node}',
        f'--array=0-{len(valid_ms_files) - 1}%4',
        '--cpus-per-task=8', '--mem=90G',
        f'--output={peel_log}', f'--error={peel_log}',
        f'--chdir={script_dir}',
        '--wrap',
        (
            f"source ~/.bashrc && conda activate {config.REQUIRED_CONDA_ENV} && "
            f"export PYTHONPATH={script_dir}:$PYTHONPATH && "
            f"python -u {os.path.abspath(__file__)} --mode peel --work_dir {work_dir}"
        )
    ]
    res = subprocess.run(cmd_peel, capture_output=True, text=True)
    if res.returncode != 0:
        logger.error(f"Peel array job submission failed: {res.stderr}")
        sys.exit(1)

    peel_job_id = res.stdout.strip().split()[-1]
    logger.info(f"Peel array job submitted: {peel_job_id}")

    # 6. Submit Image stage with dependency on peel completion
    img_log = os.path.join(log_dir, "Image.log")

    img_cpus, img_mem, _ = config.get_image_resources(args.subband)
    logger.info(f"Image resources for {args.subband} on {current_node}: {img_cpus} CPUs, {img_mem}G mem")

    cmd_img = [
        'sbatch',
        f'--job-name=Image_{args.subband}',
        '--partition=general',
        f'--nodelist={current_node}',
        f'--cpus-per-task={img_cpus}', f'--mem={img_mem}G',
        f'--dependency=afterok:{peel_job_id}',
        # a failed Peel task makes the dependency unsatisfiable: Slurm then cancels the Image job instead of leaving it
        # pending forever, so the night's afterany aggregation runs, with this subband missing (its attempt never completes)
        '--kill-on-invalid-dep=yes',
        f'--output={img_log}', f'--error={img_log}',
        '--wrap',
        (
            f"source ~/.bashrc && conda activate {config.REQUIRED_CONDA_ENV} && "
            f"export PYTHONPATH={script_dir}:$PYTHONPATH && "
            f"python -u {os.path.abspath(__file__)} --mode image --work_dir {work_dir}"
        )
    ]
    res_img = subprocess.run(cmd_img, capture_output=True, text=True)
    if res_img.returncode != 0:
        logger.error(f"Image job submission failed: {res_img.stderr}")
        sys.exit(1)

    image_job_id = res_img.stdout.strip().split()[-1]
    logger.info(f"Image job queued ({image_job_id}) with dependency on Peel {peel_job_id}.")

    # Write Image job ID to shared dependency file so Science_Agg can wait on it
    dep_file = os.path.join(
        config.LUSTRE_ARCHIVE_DIR, args.lst_label,
        obs_date_str, args.run_label, ".image_job_ids"
    )
    try:
        os.makedirs(os.path.dirname(dep_file), exist_ok=True)
        with open(dep_file, "a") as f:
            f.write(f"{image_job_id}\n")
        logger.info(f"Registered Image job {image_job_id} in {dep_file}")
    except Exception as e:
        logger.warning(f"Could not write dependency file: {e}")


# =============================================================================
# STAGE 2: PEEL (NVMe)
# =============================================================================

def run_stage_peel(args):
    """
    Stage 2: Subtract bright sources (sky + RFI) from individual MS files.
    Runs as a Slurm array job  each task handles one MS file on NVMe.
    TTCal requires its own conda environment (Julia-based).
    """
    try:
        org_args = load_state(args.work_dir)
        os.chdir(args.work_dir)
        utils.redirect_casa_log(args.work_dir)

        if 'args' not in config.PEELING_PARAMS:
            logger.error("FATAL: 'args' key missing in PEELING_PARAMS! Check pipeline_config.py.")
            sys.exit(1)

        task_id = int(os.environ.get('SLURM_ARRAY_TASK_ID', 0))
        with open("peel_list.txt", "r") as f:
            files = f.read().splitlines()

        if task_id >= len(files):
            logger.warning(f"Task ID {task_id} exceeds file list ({len(files)}). Exiting.")
            sys.exit(0)

        ms = files[task_id]
        logger.info(f"--- STAGE 2: PEEL (Task {task_id})  {os.path.basename(ms)} ---")

        peel_env = os.environ.copy()
        peel_env["OMP_NUM_THREADS"] = "8"

        if org_args and org_args.peel_sky:
            cmd = (
                f"source ~/.bashrc && conda activate {config.PEELING_PARAMS['sky_env']} && "
                f"ttcal.jl zest {ms} {config.PEELING_PARAMS['sky_model']} "
                f"{config.PEELING_PARAMS['args']}"
            )
            logger.info(f"START: Peel Sky Sources")
            subprocess.run(cmd, shell=True, check=True, executable='/bin/bash', env=peel_env)
            logger.info(f"DONE: Peel Sky Sources")

        if org_args and org_args.peel_rfi:
            rfi_env = dict(peel_env)
            # production's (ORCA orca/tasks/subband_tasks.py:590-593): PEELING_PARAMS['rfi_ld_library_path'] first on
            # LD_LIBRARY_PATH of the ttcal_dev peel (/opt/lib: a consistent casacore 7 set; since 2026-09-05 the linker
            # cache prefers an ABI-incompatible /opt/carta-casacore). Set by front.PHASE1_SETTINGS (phase_roots); v2's
            # pipeline_config (pinned to its production text) has no such key, so a run without it is unchanged.
            ld = config.PEELING_PARAMS.get('rfi_ld_library_path')
            if ld:
                rfi_env["LD_LIBRARY_PATH"] = ":".join(p for p in (ld, rfi_env.get("LD_LIBRARY_PATH")) if p)
            cmd = (
                f"source ~/.bashrc && conda activate {config.PEELING_PARAMS['rfi_env']} && "
                f"ttcal.jl zest {ms} {config.PEELING_PARAMS['rfi_model']} "
                f"{config.PEELING_PARAMS['args']}"
            )
            logger.info(f"START: Peel RFI Sources")
            subprocess.run(cmd, shell=True, check=True, executable='/bin/bash', env=rfi_env)
            logger.info(f"DONE: Peel RFI Sources")

    except Exception as e:
        logger.error(f"Peel crashed on task {os.environ.get('SLURM_ARRAY_TASK_ID', '?')}: {e}")
        traceback.print_exc()
        sys.exit(1)


# =============================================================================
# STAGE 3: IMAGE + SCIENCE + ARCHIVE
# =============================================================================

def run_stage_image(args):
    """
    Stage 3: Concatenate, QA, image, dewarp, science analysis, and archive.
    All compute on NVMe (/fast/). Final archive to Lustre at the very end.
    """
    logger.info(f"--- STAGE 3 START --- Node: {socket.gethostname()}")

    org_args, science_out_dir = None, None
    try:
        # --- RESOLVE WORK DIRECTORY ---
        if not args.work_dir and getattr(args, 'resume_ms', None):
            args.work_dir = os.path.dirname(args.resume_ms)
        if not args.work_dir:
            raise ValueError("No work_dir provided and no --resume_ms to infer from.")

        org_args = load_state(args.work_dir)
        os.chdir(args.work_dir)
        utils.redirect_casa_log(args.work_dir)

        # --- 1. CREATE DIRECTORY STRUCTURE (NVMe) ---
        subdirs = ["I/deep", "V/deep", "I/10min", "V/10min", "snapshots", "QA"]
        for d in subdirs:
            os.makedirs(os.path.join(args.work_dir, d), exist_ok=True)
        logger.info(f"Created directory structure: {subdirs}")

        concat_ms = None
        skip_to_science = getattr(args, 'resume_science', False)
        skip_science = getattr(args, 'skip_science', False) or getattr(org_args, 'skip_science', False)
        if skip_science and skip_to_science:
            raise ValueError("--resume_science runs only the science steps and --skip_science leaves them out: give one")
        subband_val = org_args.subband if org_args else args.subband
        # the attempt this stage belongs to (exclusions.ATTEMPT_RECORD): the setup stage's (its id in the saved state), or a
        # new one for a resumed MS, a science-only rerun, or a saved state from before attempt tracking, begun before any
        # check of this stage (the science-only refusal check included), so any failure leaves ATTEMPT != COMPLETED; the
        # archive step completes it (complete_attempt)
        attempt_id = getattr(org_args, 'attempt_id', None)
        if skip_to_science or getattr(args, 'resume_ms', None) or not attempt_id:
            attempt_id = begin_attempt(*_image_stage_labels(args, org_args, getattr(args, 'science_out_dir', None)), "image")
        # peel-port item 8: the AOFlagger strategy and binary are checked before any work (the per-snapshot sets are
        # deleted after the concatenation)
        if not skip_to_science:
            # a new attempt: an earlier attempt's REFUSED.json in this work directory goes (it would otherwise be archived
            # as a loose file); the archive directory's goes at the archive step, once this attempt has passed every gate
            gone = exclusions.remove_refusal_record(args.work_dir)
            if gone:
                logger.info(f"An earlier attempt's refusal record removed: {gone}")
            aoflagger_step.check()

        if skip_to_science:
            # Skip concat, AOFlagger, wsclean, PB correction  go straight to science
            # Requires that images already exist in work_dir from a prior run
            # Science outputs go to a separate directory (read from work_dir, write to science_out_dir)
            science_out_dir = getattr(args, 'science_out_dir', None)
            if science_out_dir:
                os.makedirs(science_out_dir, exist_ok=True)
                for d in ['detections', 'samples', 'Movies', 'Dewarp_Diagnostics',
                           'QA', 'logs']:
                    os.makedirs(os.path.join(science_out_dir, d), exist_ok=True)
                logger.info(f"RESUME_SCIENCE: Reading images from {args.work_dir}")
                logger.info(f"RESUME_SCIENCE: Writing science outputs to {science_out_dir}")
            else:
                science_out_dir = args.work_dir
                logger.warning("RESUME_SCIENCE: No --science_out_dir specified, "
                               "writing to source work_dir (not recommended)")
            # a refused subband's images are never used: the work directory's REFUSED.json newer than all of its images
            # (an image-stage refusal leaves at most the images made before it) refuses the science-only rerun too
            why = exclusions.phase1_refusal(args.work_dir)
            if why:
                raise exclusions.SubbandRefusal(why, step="science-only rerun")
            # Find the concat MS for timestamp lookups (used by movies etc.)
            concat_candidates = glob.glob(os.path.join(args.work_dir, "*_concat.ms"))
            concat_ms = concat_candidates[0] if concat_candidates else None

        # --- 2. CONCATENATE / RESUME ---
        elif getattr(args, 'resume_ms', None):
            science_out_dir = args.work_dir
            if not os.path.exists(args.resume_ms):
                raise FileNotFoundError(f"Resume MS missing: {args.resume_ms}")
            concat_ms = args.resume_ms
            logger.info(f"Resuming from existing MS: {concat_ms}")
        else:
            science_out_dir = args.work_dir
            peel_list_file = os.path.join(args.work_dir, "peel_list.txt")
            if not os.path.exists(peel_list_file):
                raise FileNotFoundError("peel_list.txt not found. Setup may have failed.")
            with open(peel_list_file, "r") as f:
                ms_files = f.read().splitlines()

            subband_for_concat = org_args.subband if org_args else args.subband
            concat_ms = concat_and_record(ms_files, args.work_dir, subband_for_concat)

            # Clean up intermediate MS files (NVMe space is precious)
            if not (org_args and org_args.skip_cleanup):
                for ms in ms_files:
                    if os.path.exists(ms):
                        shutil.rmtree(ms)

        # --- 3. PRE-PROCESSING through 6. IMAGING + PB CORRECTION ---
        if not skip_to_science:
            logger.info("Applying Field ID Fix (Force to 0)...")
            utils.fix_field_id(concat_ms, logger)

            lst_label = org_args.lst_label if org_args else args.lst_label
            hour_int = int(lst_label.replace('h', ''))

            # peel-port item 9: the hour V step takes its mean in the sets' own frame, which needs each baseline's w fixed
            # over the hour; measured here, before chgcentre re-phases the hour, and kept as the MS's HOUR_V_INPUT_FRAME
            # record, with a probe of rows for chgcentre's sign (a resumed MS is not measured: it keeps its concatenation's
            # record and probe).  An hour whose record does not allow that (no record, a w that moves) is refused here: the
            # subband fails before chgcentre
            hour_v_step.record_input_frame(table, concat_ms, bool(getattr(args, 'resume_ms', None)), subband_val, logger)
            run_subprocess(
                ['chgcentre', concat_ms, f"{hour_int:02d}h30m00s", "37d12m57.057s"],
                "Phase Center Change"
            )
            # peel-port item 9: chgcentre's sign, measured from the probe's rows read again (no chgcentre build is pinned);
            # an hour where neither sign or both fit is refused here
            hour_v_step.measure_chgcentre_sign(table, concat_ms, subband_val, logger)
            # exactly-zero visibilities flagged, then AOFlagger; the MS's AOFLAGGER_FLAGS record decides a resumed run:
            # same strategy, binary and zero flagging, not rerun; else refused
            aoflagger_step.run_step(table, concat_ms, bool(getattr(args, 'resume_ms', None)), run_subprocess, logger)
            # its provenance (Gregg 2026-11-30, decision e): the record's cards go into every FITS file wsclean writes from
            # this hour (stamped after each run, before the PB-corrected and dewarped copies and the stacks, which copy the
            # header), and the record into the subband's QA record
            aof_record = aoflagger_step.held_record(table, concat_ms)
            aof_cards = aoflagger_step.header_cards(aof_record)
            utils.update_staging_record(args.work_dir, subband_val, {'aoflagger_flags': aoflagger_step.qa_fields(aof_record)})

            # --- 4. PILOT SNAPSHOT QA ---
            try:
                t = table(concat_ms, ack=False)
                times = t.getcol("TIME")
                n_ints = len(np.unique(times))
                t.close()
            except Exception:
                n_ints = 100

            subband_val = org_args.subband if org_args else args.subband
            pilot_name = f"{subband_val}-{config.SNAPSHOT_PARAMS['suffix']}"
            pilot_path = os.path.join(args.work_dir, "snapshots", pilot_name)

            # Use node-aware thread limit for wsclean
            _, _, wsclean_j_pilot = config.get_image_resources(subband_val)

            cmd_pilot = (
                [os.environ.get('WSCLEAN_BIN', 'wsclean')]
                + ['-j', str(wsclean_j_pilot)]
                + image_grid.grid_args(config.SNAPSHOT_PARAMS['args'], subband_val)
                + ['-name', pilot_path, '-intervals-out', str(n_ints), concat_ms]
            )
            run_subprocess(cmd_pilot, "Pilot Snapshot Imaging")

            utils.add_timestamps_to_images(
                os.path.join(args.work_dir, "snapshots"),
                pilot_name, concat_ms, n_ints, logger
            )
            n_stamped = aoflagger_step.stamp(
                glob.glob(os.path.join(args.work_dir, "snapshots", f"{pilot_name}-*.fits")), aof_cards)
            logger.info(f"AOFlagger provenance cards written into {n_stamped} pilot snapshot files")

            # QA: Flag bad integrations based on Stokes V RMS
            pilot_v = sorted(glob.glob(
                os.path.join(args.work_dir, "snapshots", f"{pilot_name}*-V-image.fits")
            ))
            bad_idx, stats = utils.analyze_snapshot_quality(pilot_v, logger)
            utils.plot_snapshot_diagnostics(stats, bad_idx, args.work_dir, subband_val)

            if bad_idx:
                utils.flag_bad_integrations(concat_ms, bad_idx, n_ints, logger)

            # --- 4b. JUPITER CHECK OF THE FLAGGED INTEGRATIONS (Gregg 2026-10-07, ruling on question 12) ---
            # Record only: the flag above is decided and applied before this runs and is never changed by it.  Writes
            # QA/jupiter_flag_qa_<subband>.csv; never raises (jupiter_flag_qa); opt-out EXOPIPE_JUPITER_FLAG_QA=0.
            if bad_idx:
                try:
                    from exopipe.phase1 import jupiter_flag_qa
                    with table(concat_ms, ack=False) as _t:
                        _scans = sorted(set(_t.getcol("SCAN_NUMBER")))
                    jupiter_flag_qa.record_flagged(
                        pilot_v, stats, bad_idx, qa_dir=os.path.join(args.work_dir, "QA"), subband=subband_val,
                        location=config.OVRO_LOC, scans=_scans, logger=logger,
                        cell=dict(lst=lst_label, run=org_args.run_label if org_args else args.run_label,
                                  date=str((org_args.start_time if org_args else args.start_time) or "")[:10]))
                except Exception as e:
                    logger.error(f"Jupiter check of flagged integrations not run (flag unaffected): {e}")

            # --- 5. HOT BASELINE REMOVAL ---
            run_hot = org_args.hot_baselines if org_args else getattr(args, 'hot_baselines', False)
            # a failed step fails the subband (a gap): it is never imaged without the step it was asked for (peel port
            # item 3, Gregg 2026-11-27); clv15 production keeps its old behavior (log and go on) until the cutover
            hot_baseline_step.run_step(run_hot, hot_baseline_worker, concat_ms, os.path.join(args.work_dir, "QA"),
                                       subband_val, logger, import_error=HOT_BASELINE_IMPORT_ERROR)

            # --- 6. SCIENCE IMAGING (wsclean) ---
            logger.info(f"Starting Science Imaging for {subband_val}...")

            # Limit wsclean threads on shared nodes
            _, _, wsclean_j = config.get_image_resources(subband_val)
            logger.info(f"wsclean thread limit: -j {wsclean_j}")

            for step in config.IMAGING_STEPS:
                target_dir = os.path.join(args.work_dir, step['pol'], step['category'])
                os.makedirs(target_dir, exist_ok=True)
                base = f"{subband_val}-{step['suffix']}"
                full_path = os.path.join(target_dir, base)

                cmd = (
                    [os.environ.get('WSCLEAN_BIN', 'wsclean')]
                    + ['-j', str(wsclean_j)]
                    + hour_v_step.imaging_args(step, subband_val)
                    + ['-name', full_path]
                )

                # Handle interval output
                n_out = 1
                if '-intervals-out' in step['args']:
                    n_out = int(step['args'][step['args'].index('-intervals-out') + 1])
                elif step.get('per_integration'):
                    cmd += ['-intervals-out', str(n_ints)]
                    n_out = n_ints

                cmd.append(concat_ms)
                # peel-port item 9: the hour V step images the hour without each baseline's own-hour mean (XY and YX);
                # its column is written just before its wsclean run and removed right after; a failed or refused step
                # fails the subband (never imaged without it); its record goes to QA/hour_v_own_mean_<subband>.json
                hour_v_step.image(step, lambda: run_subprocess(cmd, f"Imaging {step['suffix']}"), table, concat_ms,
                                  hour_v_step.casacore_add_column, hour_v_step.casacore_remove_column, subband_val, logger,
                                  os.path.join(args.work_dir, "QA"))

                # Add timestamps to interval outputs
                utils.add_timestamps_to_images(target_dir, base, concat_ms, n_out, logger)
                n_stamped = aoflagger_step.stamp(glob.glob(os.path.join(target_dir, f"{base}-*.fits")), aof_cards)
                logger.info(f"AOFlagger provenance cards written into {n_stamped} files of {base}")

                # Apply Primary Beam Correction, at the middle time that add_timestamps_to_images wrote into the name
                if apply_pb_correction and not skip_science:
                    logger.info(f"PB Correcting {base}...")
                    for img in glob.glob(os.path.join(target_dir, f"{base}*image*.fits")):
                        if "pbcorr" in img:
                            continue
                        try:
                            apply_pb_correction(img)
                        except (FrequencyRefused, BeamCorrectionRefused) as e:
                            # a gate's decision (record kind 'gate'): an image whose header names no usable frequency, or
                            # whose name holds no middle time, refuses the subband; the beam is never evaluated at an
                            # assumed frequency (2026-12-10) or at the start of the image (Gregg 2026-12-27)
                            raise exclusions.SubbandRefusal(str(e), step="primary beam correction") from None
                        except Exception:
                            traceback.print_exc()

        # =================================================================
        # SCIENCE PHASE (all on NVMe); --skip_science: none of A, B, B2, C
        # =================================================================
        try:
            freq_mhz = float(subband_val.replace('MHz', ''))
        except Exception:
            freq_mhz = 50.0

        # --- A. Ionospheric Dewarping (VLSSr cross-match) ---
        logger.info("--- Science A: Ionospheric Dewarping (VLSSr) ---")
        if skip_science:
            logger.info("--skip_science: no beam-corrected copies, dewarping, cutouts or transient search in Phase 1")
        elif generate_warp_screens is not None and load_ref_catalog is not None:
            vlssr = load_ref_catalog(config.VLSSR_CATALOG, "VLSSr")
            # Dewarp both PB-corrected (for cutouts/photometry) and
            # non-PB-corrected (for transient search) images
            files_to_warp = glob.glob(os.path.join(args.work_dir, "*", "*", "*pbcorr.fits"))
            # Exclude already-dewarped files
            files_to_warp = [f for f in files_to_warp if "_dewarped" not in f]
            # Also find raw image files (not pbcorr) for transient search
            raw_images = glob.glob(os.path.join(args.work_dir, "*", "*", "*image*.fits"))
            raw_images = [f for f in raw_images if "pbcorr" not in f and "_dewarped" not in f]
            files_to_warp.extend(raw_images)
            calc_img = utils.find_deep_image(args.work_dir, freq_mhz, 'I')

            sx, sy = None, None

            if calc_img and vlssr:
                df = utils.extract_sources_to_df(calc_img, logger)
                with fits.open(calc_img) as h:
                    wcs = WCS(h[0].header).celestial
                    shape = h[0].data.squeeze().shape

                # generate_warp_screens creates a 'Dewarp_Diagnostics/' subdirectory
                # relative to cwd and writes diagnostic plots there.  Chdir to
                # science_out_dir so the output lands at
                # science_out_dir/Dewarp_Diagnostics/ (single level, not nested).
                prev_cwd = os.getcwd()
                os.chdir(science_out_dir)
                try:
                    sx, sy, _, _ = generate_warp_screens(
                        df, vlssr, wcs, shape, freq_mhz, 74.0,
                        5.0 / 60.0, 5.0, base_name=f"{subband_val}_warp"
                    )
                except Exception as e:
                    logger.warning(f"Warp screen generation failed: {e}")
                    sx, sy = None, None
                finally:
                    os.chdir(prev_cwd)
            else:
                logger.warning("No deep I image or VLSSr catalog for this subband.")

            if sx is not None:
                n_warped = 0
                for f in files_to_warp:
                    # Write dewarped files to science_out_dir, mirroring subdir structure
                    rel_path = os.path.relpath(f, args.work_dir)
                    out = os.path.join(science_out_dir,
                                       rel_path.replace('.fits', '_dewarped.fits'))
                    os.makedirs(os.path.dirname(out), exist_ok=True)
                    if os.path.exists(out):
                        continue
                    try:
                        with fits.open(f) as hf:
                            if hf[0].data.squeeze().shape == sx.shape:
                                fits.writeto(
                                    out,
                                    apply_warp(hf[0].data.squeeze(), sx, sy),
                                    hf[0].header, overwrite=True
                                )
                                n_warped += 1
                    except Exception:
                        pass
                logger.info(f"  Dewarped {n_warped} images for {subband_val}")

                # Save warp statistics for cross-frequency diagnostic
                try:
                    import json as json_mod
                    # Compute shift magnitude at each pixel
                    shift_mag = np.sqrt(sx**2 + sy**2)
                    # Pixel scale in arcmin (from WCS)
                    try:
                        pix_scale_deg = abs(wcs.wcs.cdelt[0]) if hasattr(wcs.wcs, 'cdelt') else abs(wcs.pixel_scale_matrix[0, 0])
                    except Exception:
                        pix_scale_deg = 1.0 / 120.0  # fallback ~0.5 arcmin
                    pix_scale_arcmin = pix_scale_deg * 60.0

                    # Sample the inner quarter (avoid edges/horizon)
                    ny, nx = sx.shape
                    q = 4  # inner quarter
                    sy1, sy2 = ny // q, ny - ny // q
                    sx1, sx2 = nx // q, nx - nx // q
                    inner_sx = sx[sy1:sy2, sx1:sx2]
                    inner_sy = sy[sy1:sy2, sx1:sx2]
                    inner_mag = shift_mag[sy1:sy2, sx1:sx2]
                    # Mask zeros (unwarped/masked pixels)
                    valid = inner_mag > 0
                    if np.any(valid):
                        stats = {
                            'freq_mhz': freq_mhz,
                            'median_dx_pix': float(np.median(inner_sx[valid])),
                            'median_dy_pix': float(np.median(inner_sy[valid])),
                            'median_shift_pix': float(np.median(inner_mag[valid])),
                            'std_shift_pix': float(np.std(inner_mag[valid])),
                            'max_shift_pix': float(np.max(inner_mag[valid])),
                            'median_shift_arcmin': float(np.median(inner_mag[valid]) * pix_scale_arcmin),
                            'std_shift_arcmin': float(np.std(inner_mag[valid]) * pix_scale_arcmin),
                            'max_shift_arcmin': float(np.max(inner_mag[valid]) * pix_scale_arcmin),
                            'pix_scale_arcmin': float(pix_scale_arcmin),
                            'n_valid_pixels': int(np.sum(valid)),
                        }
                        diag_dir = os.path.join(science_out_dir, "Dewarp_Diagnostics")
                        os.makedirs(diag_dir, exist_ok=True)
                        stats_path = os.path.join(diag_dir, f"warp_stats_{subband_val}.json")
                        with open(stats_path, 'w') as jf:
                            json_mod.dump(stats, jf, indent=2)
                        logger.info(f"  Warp stats: median shift = {stats['median_shift_arcmin']:.2f} arcmin "
                                    f"(max {stats['max_shift_arcmin']:.2f} arcmin)")
                except Exception as e:
                    logger.warning(f"  Failed to save warp stats: {e}")
            else:
                logger.warning(f"  Dewarping failed for {subband_val}  "
                               f"images will be included undewarped in wideband stacking.")
        else:
            logger.warning("Warp modules not available  skipping dewarping.")

        # --- B. Target Photometry ---
        logger.info("--- Science B: Target Photometry ---")
        # Prefer current CLI --targets (allows override on resume) over pickled org_args
        target_files = getattr(args, 'targets', None) or (org_args.targets if org_args else None)

        if skip_science:
            pass
        elif cutout is None:
            logger.warning("cutout module not available  skipping target photometry. "
                           "Check that cutout.py is on PYTHONPATH.")
        elif not target_files:
            logger.info("No target files specified  skipping target photometry.")
        else:
            local_samples = os.path.join(science_out_dir, "samples")
            local_detects = os.path.join(science_out_dir, "detections")
            os.makedirs(local_samples, exist_ok=True)
            os.makedirs(local_detects, exist_ok=True)
            for t_file in target_files:
                if not os.path.exists(t_file):
                    logger.warning(f"Target file not found: {t_file}")
                    continue
                logger.info(f"Processing target file: {t_file}")
                try:
                    s_name = os.path.splitext(os.path.basename(t_file))[0]
                    targets = cutout.load_targets(t_file)
                    logger.info(f"  Loaded {len(targets)} targets from {os.path.basename(t_file)}")
                    for nm, crd, det_stokes, confusing_sources in targets:
                        try:
                            conf_str = f" [{len(confusing_sources)} confusing src(s)]" if confusing_sources else ""
                            logger.info(f"  Cutout: {nm} @ ({crd.ra.deg:.3f}, {crd.dec.deg:.3f}) "
                                        f"det={det_stokes}{conf_str}")
                            cutout.process_target(
                                science_out_dir, nm, crd, s_name,
                                local_samples, local_detects,
                                fallback_dir=args.work_dir,
                                detection_stokes=det_stokes,
                                confusing_sources=confusing_sources
                            )
                        except Exception as e:
                            logger.error(f"  Target '{nm}' failed: {e}")
                except Exception as e:
                    logger.error(f"Failed to process target file {t_file}: {e}")
                    traceback.print_exc()

        # --- B2. Solar System Body Photometry ---
        logger.info("--- Science B2: Solar System Photometry ---")
        if skip_science:
            pass
        elif solar_system_cutout is not None:
            local_samples = os.path.join(science_out_dir, "samples")
            local_detects = os.path.join(science_out_dir, "detections")
            os.makedirs(local_samples, exist_ok=True)
            os.makedirs(local_detects, exist_ok=True)
            try:
                solar_system_cutout.process_solar_system(
                    science_out_dir, local_samples, local_detects,
                    fallback_dir=args.work_dir, logger=logger
                )
            except Exception as e:
                logger.error(f"Solar system photometry failed: {e}")
                traceback.print_exc()
        else:
            logger.warning("solar_system_cutout not available  skipping solar system photometry.")

        # --- C. Transient Search ---
        logger.info("--- Science C: Transient Search ---")
        catalog = getattr(args, 'catalog', None) or (org_args.catalog if org_args else None)
        if skip_science:
            pass
        elif trans_tools and catalog:
            # Use TAPERED, DEWARPED, NOT PB-CORRECTED images for transient search
            # Fallback: if dewarped non-pbcorr don't exist, use raw (non-dewarped, non-pbcorr)
            def find_transient_images(pol, category, suffix_filter=None):
                """Find tapered, dewarped, non-pbcorr images. Optionally filter by suffix."""
                # Prefer dewarped in science_out_dir (that's where dewarping writes)
                pat = os.path.join(science_out_dir, pol, category, "*Taper*_dewarped.fits")
                imgs = [f for f in of_kind(glob.glob(pat))
                        if "pbcorr" not in f and "_dewarped_dewarped" not in f]
                if not imgs:
                    # Also check work_dir for dewarped files from prior runs
                    pat = os.path.join(args.work_dir, pol, category, "*Taper*_dewarped.fits")
                    imgs = [f for f in of_kind(glob.glob(pat))
                            if "pbcorr" not in f and "_dewarped_dewarped" not in f]
                if not imgs:
                    # Fallback: raw (non-dewarped, non-pbcorr) from work_dir
                    pat = os.path.join(args.work_dir, pol, category, "*Taper*image*.fits")
                    imgs = [f for f in of_kind(glob.glob(pat)) if "pbcorr" not in f and "dewarped" not in f]
                    if imgs:
                        logger.warning(f"No dewarped non-pbcorr images for {pol}/{category}  "
                                       f"falling back to {len(imgs)} raw images")
                        img_type = "raw"
                    else:
                        return [], "none"
                else:
                    img_type = "dewarped"

                # Apply suffix filter if specified (e.g., match robust weighting)
                if suffix_filter:
                    filtered = [f for f in imgs
                                if suffix_filter in os.path.basename(f)]
                    if filtered:
                        imgs = filtered
                    else:
                        logger.warning(f"No images matching suffix '{suffix_filter}' in {pol}/{category}, "
                                       f"using all {len(imgs)} available")
                return imgs, img_type

            # Output directory for transient search cutouts and debug FITS
            local_transient_detections = os.path.join(science_out_dir, "detections")
            os.makedirs(local_transient_detections, exist_ok=True)

            # --- Find the deep Stokes I image (for V masking and I reference) ---
            # The 10min I snapshots use Robust-0 (suffix 'I-Taper-10min'),
            # so the deep reference must also use Robust-0 to avoid subtraction artifacts.
            ref_i_imgs, ref_i_type = find_transient_images("I", "deep", suffix_filter="Robust-0-")
            # The filter "Robust-0-" matches "Robust-0-image" but not "Robust-0.75-image"
            ref_i_path = ref_i_imgs[0] if ref_i_imgs else None

            if ref_i_path:
                logger.info(f"Deep I reference ({ref_i_type}): {os.path.basename(ref_i_path)}")
            else:
                logger.warning("No deep I image found for masking or subtraction.")

            # --- Stokes V: NO subtraction, search each image directly ---
            # Pass the deep I image for bright source masking (NOT the V image!)
            logger.info("Running Stokes V Blind Search (no subtraction)...")
            v_deep, v_deep_type = find_transient_images("V", "deep")
            v_10min, v_10min_type = find_transient_images("V", "10min")
            v_all = v_deep + v_10min
            v_detections = []
            for v_img in v_all:
                try:
                    # ref=None (no subtraction), ref_i=deep I image (for masking + cutout I panel)
                    result = trans_tools.run_test(None, v_img, ref_i_path, catalog,
                                                  output_dir=local_transient_detections)
                    if result:
                        v_detections.extend(result if isinstance(result, list) else [result])
                except Exception as e:
                    logger.error(f"V transient search failed on {os.path.basename(v_img)}: {e}")

            # --- Stokes I: subtract deep from each 10min snapshot ---
            # Both must use the same robust weighting (Robust-0)
            logger.info("Running Stokes I Subtraction Search...")
            i_snaps, i_snap_type = find_transient_images("I", "10min")
            i_detections = []

            if ref_i_path:
                logger.info(f"Using {ref_i_type} reference: {os.path.basename(ref_i_path)}")
                logger.info(f"Searching {len(i_snaps)} {i_snap_type} 10min snapshots")
                for i_img in i_snaps:
                    try:
                        result = trans_tools.run_test(ref_i_path, i_img, ref_i_path, catalog,
                                                      output_dir=local_transient_detections)
                        if result:
                            i_detections.extend(result if isinstance(result, list) else [result])
                    except Exception as e:
                        logger.error(f"I transient search failed on {os.path.basename(i_img)}: {e}")
            else:
                logger.warning("No deep I Robust-0 image found  skipping I subtraction search.")

            # Quality gate: flag if too many candidates (likely bad data)
            total_det = len(v_detections) + len(i_detections)
            if total_det > 10:
                logger.warning(
                    f"QUALITY FLAG: {total_det} transient candidates found  "
                    f"expected very few. Data quality may be poor. "
                    f"Only top 10 by SNR will have cutouts."
                )
            logger.info(f"Transient candidates: {len(v_detections)} Stokes V, {len(i_detections)} Stokes I")

        else:
            if not trans_tools:
                logger.warning("transient_search not available  skipping transient search.")
            elif not catalog:
                logger.info("No catalog specified  skipping transient search.")

        # --- D. Movies ---
        # Snapshots live in original work_dir; movies go to science_out_dir
        generate_local_movies(science_out_dir, subband_val,
                              snap_source_dir=args.work_dir)

        # =================================================================
        # 7. ARCHIVE TO LUSTRE (only step that touches Lustre)
        # =================================================================
        # Determine archive label: use science_out_dir label if resume_science (_image_stage_labels; a refusal's record
        # goes to the same directory)
        _, lst_label_val, obs_date, archive_label = _image_stage_labels(args, org_args, science_out_dir)

        archive_base = os.path.join(
            config.LUSTRE_ARCHIVE_DIR, lst_label_val, obs_date,
            archive_label, subband_val
        )
        os.makedirs(archive_base, exist_ok=True)
        if not skip_to_science:
            # this attempt passed every gate: an earlier attempt's refusal record here goes before its products arrive
            gone = exclusions.remove_refusal_record(archive_base)
            if gone:
                logger.info(f"An earlier attempt's refusal record removed from the archive: {gone}")

        logger.info(f"Archiving results to Lustre: {archive_base}")

        # Archive from science_out_dir (which is the same as work_dir for normal runs)
        archive_source = science_out_dir
        # Every copy below is checked (_archive_tree, _archive_file). One that is not complete after its attempts is removed and
        # raises: the stage exits non-zero before "PIPELINE COMPLETE" and the NVMe cleanup, so a partly archived subband is
        # never reported done (the trees copied before it stay, each complete).

        # Structured copy  preserves directory layout for run-local products
        for top_level in ['I', 'V', 'snapshots', 'QA', 'Movies',
                          'Dewarp_Diagnostics', 'samples', 'detections']:
            src = os.path.join(archive_source, top_level)
            dest = os.path.join(archive_base, top_level)
            if os.path.exists(src):
                _archive_tree(src, dest)

        # Copy loose files (logs, debug FITS, etc.); never a refusal record (a refusal writes its own into the archive: a
        # copy would carry a fresh time and judge this attempt's images an earlier attempt's)
        for f in glob.glob(os.path.join(archive_source, "*")):
            if os.path.isfile(f) and os.path.basename(f) != exclusions.REFUSAL_RECORD:
                _archive_file(f, archive_base)

        # 7b. Copy the Jupiter-caused flagged integrations' ARCHIVED pilot I/V images (sha256-verified copies, never moves) to
        # the Jovian directory for Jovian processing (Gregg 2026-10-07, ruling on question 12); never raises (jupiter_flag_qa).
        try:
            from exopipe.phase1 import jupiter_flag_qa
            jupiter_flag_qa.copy_from_archive(archive_base, lst_label_val, obs_date, archive_label, subband_val,
                                              logger=logger)
        except Exception as e:
            logger.error(f"Jupiter-flagged copies not made (archive unaffected): {e}")

        # --- Centralized samples archive ---
        # /lustre/gh/main/samples/{sample_name}/{target_name}/{subband}/
        samples_src = os.path.join(archive_source, "samples")
        if os.path.exists(samples_src):
            lustre_samples_root = os.path.join(config.LUSTRE_ARCHIVE_DIR, "samples")
            for sample_dir in glob.glob(os.path.join(samples_src, "*")):
                if not os.path.isdir(sample_dir):
                    continue
                sample_name = os.path.basename(sample_dir)
                for target_dir in glob.glob(os.path.join(sample_dir, "*")):
                    if not os.path.isdir(target_dir):
                        # Loose file (e.g. photometry CSV) at sample level
                        dest_dir = os.path.join(lustre_samples_root, sample_name, subband_val)
                        os.makedirs(dest_dir, exist_ok=True)
                        _archive_file(target_dir, dest_dir)
                        continue
                    target_name = os.path.basename(target_dir)
                    dest_dir = os.path.join(
                        lustre_samples_root, sample_name, target_name, subband_val)
                    os.makedirs(dest_dir, exist_ok=True)
                    for f in glob.glob(os.path.join(target_dir, "*")):
                        if os.path.isfile(f):
                            _archive_file(f, dest_dir)
                        elif os.path.isdir(f):
                            _archive_tree(f, os.path.join(dest_dir, os.path.basename(f)))
            logger.info(f"Samples archived to {lustre_samples_root}")

        # --- Centralized detections archive ---
        # Transients: /lustre/gh/main/detections/transients/{I,V}/{RA_hour}/{J-name}/{subband}/
        # SolarSystem: /lustre/gh/main/detections/SolarSystem/{Body}/{subband}/
        # Target detections: /lustre/gh/main/detections/{sample_name}/{target_name}/{subband}/
        detections_src = os.path.join(archive_source, "detections")
        if os.path.exists(detections_src):
            lustre_det_root = os.path.join(config.LUSTRE_ARCHIVE_DIR, "detections")

            # Transients
            for stokes in ['I', 'V']:
                trans_src = os.path.join(detections_src, "transients", stokes)
                if not os.path.exists(trans_src):
                    continue
                for jdir in glob.glob(os.path.join(trans_src, "*")):
                    if not os.path.isdir(jdir):
                        continue
                    jname = os.path.basename(jdir)
                    # Extract RA hour from J-name: J0553+31 -> "05"
                    ra_hour = jname[1:3] if len(jname) >= 3 else "00"
                    dest_dir = os.path.join(
                        lustre_det_root, "transients", stokes,
                        ra_hour, jname, subband_val)
                    os.makedirs(dest_dir, exist_ok=True)
                    for f in glob.glob(os.path.join(jdir, "*")):
                        if os.path.isfile(f):
                            _archive_file(f, dest_dir)

            # Transient debug files
            debug_src = os.path.join(detections_src, "transients", "debug")
            if os.path.exists(debug_src):
                dest_dir = os.path.join(
                    lustre_det_root, "transients", "debug", subband_val)
                os.makedirs(dest_dir, exist_ok=True)
                for f in glob.glob(os.path.join(debug_src, "*")):
                    if os.path.isfile(f):
                        _archive_file(f, dest_dir)

            # Solar System
            ss_src = os.path.join(detections_src, "SolarSystem")
            if os.path.exists(ss_src):
                for body_dir in glob.glob(os.path.join(ss_src, "*")):
                    if not os.path.isdir(body_dir):
                        continue
                    body = os.path.basename(body_dir)
                    dest_dir = os.path.join(
                        lustre_det_root, "SolarSystem", body, subband_val)
                    os.makedirs(dest_dir, exist_ok=True)
                    for f in glob.glob(os.path.join(body_dir, "*")):
                        if os.path.isfile(f):
                            _archive_file(f, dest_dir)

            # Target-based detections (sample_name/target_name subdirs)
            for item in glob.glob(os.path.join(detections_src, "*")):
                bn = os.path.basename(item)
                if bn in ('transients', 'SolarSystem', 'debug'):
                    continue
                if os.path.isdir(item):
                    # This is a sample_name or target_name directory
                    for target_dir in glob.glob(os.path.join(item, "*")):
                        if os.path.isdir(target_dir):
                            target_name = os.path.basename(target_dir)
                            dest_dir = os.path.join(
                                lustre_det_root, bn, target_name, subband_val)
                            os.makedirs(dest_dir, exist_ok=True)
                            for f in glob.glob(os.path.join(target_dir, "*")):
                                if os.path.isfile(f):
                                    _archive_file(f, dest_dir)

            logger.info(f"Detections archived to {lustre_det_root}")

        # every gate passed and every product is archived: the attempt is complete (the stackers use the subband again)
        complete_attempt(archive_base, attempt_id)

        # Clean up NVMe
        if not (org_args and org_args.skip_cleanup):
            if concat_ms and os.path.exists(concat_ms):
                shutil.rmtree(concat_ms)

        logger.info("--- PIPELINE COMPLETE ---")

    except exclusions.SubbandRefusal as e:
        # a gate refused the subband (AOFlagger check or record, concatenation, hour V frame or sign or mean, hot-baseline
        # step, science-only rerun of a refused hour): recorded in the work and archive directories, exit REFUSED_EXIT_CODE
        traceback.print_exc()
        subband, lst_label, obs_date, run_label = _image_stage_labels(args, org_args, science_out_dir)
        refuse_subband(e.step, str(e), subband, args.work_dir, lst_label, obs_date, run_label, "image", e)
    except Exception as e:
        logger.critical(f"Pipeline Failed: {e}")
        traceback.print_exc()
        sys.exit(1)


# =============================================================================
# ONE JOB PER SUBBAND-HOUR (the per-hour driver's front end)
# =============================================================================

PEEL_CONCURRENCY = 4   # sets peeled at once by one subband: the Peel array's '%4' (run_stage_setup's sbatch --array=0-N%4)


def hour_utc_range(lst_label, date_str):
    """(start, end) of LST hour lst_label ('14h') dated date_str (YYYY-MM-DD), as 'YYYY-MM-DD:HH:MM:SS.sss' UTC strings, by
    pipeline_controller's own rule: LSTScheduler.parse_range('<hh>h-<hh+1>h', date_str), then generate_jobs, which must give
    exactly one segment, labelled lst_label and starting on date_str (else ValueError)."""
    from exopipe.phase1.pipeline_controller import LSTScheduler
    hh = int(str(lst_label).rstrip('h'))
    sch = LSTScheduler()
    t0, t1 = sch.parse_range(f"{hh:02d}h-{hh + 1:02d}h", date_str)
    jobs = sch.generate_jobs(t0, t1)
    got = [(j['lst_label'], j['start'].isot, j['end'].isot) for j in jobs]
    if len(jobs) != 1 or jobs[0]['lst_label'] != lst_label or _obs_date(jobs[0]['start'].isot) != date_str:
        raise ValueError(f"LST hour {lst_label} of {date_str}: pipeline_controller's segmentation gives {got}, not one "
                         f"segment {lst_label} starting on {date_str}")
    return jobs[0]['start'].isot.replace('T', ':'), jobs[0]['end'].isot.replace('T', ':')


def run_stage_hour(args):
    """--mode hour: the three stages of one subband-hour in THIS job, for a launcher that runs a subband as one Slurm job (the
    per-hour driver's front end, exopipe/phase3/core/front.py); nothing is submitted. Setup as run_stage_setup (without its
    two sbatch calls); then the Peel of every staged set, PEEL_CONCURRENCY at a time, each a `--mode peel` process as its
    array task (SLURM_ARRAY_TASK_ID; log logs/Peel_<i>.log) - none when neither --peel_sky nor --peel_rfi is given, since
    such a task does nothing; then, only when every peel ended 0 (the Image job's afterok), `--mode image` (logs/Image.log).
    The hour is --lst_label and --hour_date (hour_utc_range: pipeline_controller's rule) unless --start_time and --end_time
    are given. Exit: the image stage's (0 complete: its archive step wrote COMPLETED.json; exclusions.REFUSED_EXIT_CODE
    refused: REFUSED.json written), setup's (a refusal; 0 for the skipped 13 MHz), or 1 (a failed peel, a bad hour). Any
    exit but 0 removes this node's /fast work directory of the subband-hour (remove_hour_work_dir): a failed attempt leaves
    nothing on the node (the archive directory on Lustre keeps its records and logs)."""
    if not (args.start_time and args.end_time):
        if not (args.lst_label and getattr(args, 'hour_date', None)):
            logger.error("--mode hour needs --lst_label and --hour_date (or --start_time and --end_time)")
            sys.exit(1)
        try:
            args.start_time, args.end_time = hour_utc_range(args.lst_label, args.hour_date)
        except ValueError as e:
            logger.error(str(e))
            sys.exit(1)
    logger.info(f"--- HOUR MODE ({args.subband} | {args.lst_label} | {args.start_time} to {args.end_time} | "
                f"{args.run_label}) ---")
    try:
        work_dir = run_stage_setup(args, submit=False)
    except SystemExit as e:
        if e.code not in (0, None):
            remove_hour_work_dir(args)
        raise
    log_dir = os.path.join(config.LUSTRE_ARCHIVE_DIR, args.lst_label, _obs_date(args.start_time), args.run_label,
                           args.subband, "logs")
    os.makedirs(log_dir, exist_ok=True)
    script = os.path.abspath(__file__)
    env = dict(os.environ)
    env["PYTHONPATH"] = os.path.dirname(script) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")

    def start(mode, log, task=None):
        e = dict(env)
        if task is not None:
            e["SLURM_ARRAY_TASK_ID"] = str(task)
        out = open(log, "a")
        p = subprocess.Popen([sys.executable, "-u", script, "--mode", mode, "--work_dir", work_dir], stdout=out,
                             stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, env=e, cwd=os.path.dirname(script))
        return p, out

    with open(os.path.join(work_dir, "peel_list.txt")) as f:
        n_sets = len(f.read().splitlines())
    if args.peel_sky or args.peel_rfi:
        todo, running, failed = list(range(n_sets)), {}, []
        logger.info(f"Peel: {n_sets} sets, {PEEL_CONCURRENCY} at a time (logs {log_dir}/Peel_<i>.log)")
        while todo or running:
            while todo and len(running) < PEEL_CONCURRENCY:
                i = todo.pop(0)
                running[i] = start("peel", os.path.join(log_dir, f"Peel_{i}.log"), i)
            for i, (p, out) in list(running.items()):
                rc = p.poll()
                if rc is not None:
                    out.close()
                    del running[i]
                    if rc != 0:
                        failed.append((i, rc))
            if running:
                time.sleep(2)
        if failed:
            logger.error(f"Peel failed for {len(failed)} of {n_sets} sets (task, exit): {failed[:20]}; no image (the "
                         f"Image job's afterok); this attempt does not complete")
            remove_hour_work_dir(args)
            sys.exit(1)
    else:
        logger.info(f"Peel: neither --peel_sky nor --peel_rfi; the {n_sets} sets are not peeled")
    p, out = start("image", os.path.join(log_dir, "Image.log"))
    rc = p.wait()
    out.close()
    logger.info(f"Image stage ended with exit {rc} (log {log_dir}/Image.log)")
    if rc != 0:
        remove_hour_work_dir(args)
    sys.exit(rc)


def remove_hour_work_dir(args):
    """--mode hour, an attempt that did not complete: remove this node's work directory of the subband-hour
    (<NVME_WORK_ROOT>/<lst>/<date>/<run label>/<subband>, as run_stage_setup names it), and only that. Returns the path
    removed, or None (none there, or a path that is not of that form: nothing is removed)."""
    if not (args.lst_label and args.start_time and args.run_label and args.subband):
        return None
    work_dir = os.path.join(NVME_WORK_ROOT, args.lst_label, _obs_date(args.start_time), args.run_label, args.subband)
    root = os.path.realpath(NVME_WORK_ROOT)
    real = os.path.realpath(work_dir)
    if not real.startswith(root.rstrip("/") + "/") or len(os.path.relpath(real, root).split(os.sep)) != 4:
        logger.error(f"not removing {work_dir}: not a work directory <{NVME_WORK_ROOT}>/<lst>/<date>/<run>/<subband>")
        return None
    if not os.path.isdir(real):
        return None
    try:
        shutil.rmtree(real)
    except OSError as e:
        logger.error(f"the work directory {real} of this failed attempt could not be removed: {e}")
        return None
    logger.info(f"Removed this node's work directory of the failed attempt: {real}")
    return real


# =============================================================================
# MAIN
# =============================================================================

if __name__ == "__main__":
    from exopipe.common import phase_roots
    phase_roots.apply()   # the driver front end's roots and Phase 1 settings (EXOPIPE_*); unset: no change
    parser = argparse.ArgumentParser(description="OVRO-LWA Per-Subband Pipeline Worker")

    parser.add_argument("--mode", default="setup", choices=["setup", "peel", "image", "hour"])
    parser.add_argument("--hour_date", help="--mode hour: the UTC date of the LST hour --lst_label (YYYY-MM-DD)")
    parser.add_argument("--work_dir")
    parser.add_argument("--subband")
    parser.add_argument("--start_time")
    parser.add_argument("--end_time")
    parser.add_argument("--bp_table")
    parser.add_argument("--xy_table")
    parser.add_argument("--leakage")
    parser.add_argument("--input_dir")
    parser.add_argument("--run_label")
    parser.add_argument("--lst_label", default="14h")
    parser.add_argument("--peel_sky", action="store_true")
    parser.add_argument("--peel_rfi", action="store_true")
    parser.add_argument("--hot_baselines", action="store_true")
    parser.add_argument("--override_range", action="store_true")
    parser.add_argument("--skip-cleanup", action="store_true", dest="skip_cleanup")
    parser.add_argument("--resume_ms")
    parser.add_argument("--resume_science", action="store_true",
                        help="Skip to science phases (dewarping, cutouts, transients). "
                             "Requires images to already exist in work_dir.")
    parser.add_argument("--science_out_dir",
                        help="Separate output directory for science products (used with --resume_science). "
                             "If not specified, outputs go to work_dir.")
    parser.add_argument("--skip_science", action="store_true",
                        help="Phase 1 ends after imaging, its quality gates, the movies and the archive: no beam-corrected "
                             "copies, dewarping, cutouts or transient search (Phases 2 and 3 have their own).")
    parser.add_argument("--targets", nargs='+')
    parser.add_argument("--catalog")

    args = parser.parse_args()

    # Normalize time strings
    if args.start_time:
        args.start_time = args.start_time.replace('T', ':')
    if args.end_time:
        args.end_time = args.end_time.replace('T', ':')

    # Dispatch
    if args.mode == "setup":
        run_stage_setup(args)
    elif args.mode == "peel":
        run_stage_peel(args)
    elif args.mode == "image":
        run_stage_image(args)
    elif args.mode == "hour":
        run_stage_hour(args)
