#!/usr/bin/env python3
"""
post_process_science.py  Phase 2 Science Aggregation

Runs AFTER all per-subband workers complete. Operates on Lustre.
Steps:
  0. Refused subbands: the night record QA/refused_subbands.csv names every subband Phase 1 refused (its REFUSED.json newer
     than all of its images), and QA/missing_subbands.csv every wideband member it left with no image and no refusal
     record (a crash, or a job that never ran); no refused subband is used below. A wideband band, and Full, is formed
     only from every one of its members (Gregg 2026-10-23: "If a subband is missing the wideband does not get created"):
     each product not formed is named in QA/wideband_not_formed.csv. The one exception is 18 MHz (Gregg 2026-10-17): Red
     and Full form without it, each such product named in QA/wideband_carveout.csv
  1. Flux check (calibrator validation)
  2. Wideband stacking (inverse-variance weighted co-adds)
  3. Wideband transient search
  4. Gather detections from all subbands
  5. Email report

MERGED: New version as base (wideband stacking, thermal noise, SMTP auth).
"""
import argparse
import csv
import os
import sys
import glob
import logging
import pandas as pd
import smtplib
import shutil
import json
import numpy as np
from astropy.io import fits
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from email.mime.base import MIMEBase
from email import encoders
from exopipe.phase3.lib.photometry import flux_check_cutout
from exopipe.common import exclusions as phase1_exclusions   # the refusal record (REFUSED.json); light imports

try:
    import transient_search as trans_tools
except ImportError:
    trans_tools = None

try:
    from exopipe.phase3.lib.photometry import solar_system_cutout
except ImportError:
    solar_system_cutout = None

try:
    from exopipe.phase3.lib.photometry import cutout
except ImportError:
    cutout = None

logging.basicConfig(level=logging.INFO, format='%(asctime)s - [SCIENCE] - %(message)s')
logger = logging.getLogger()

# --- CONFIGURATION ---
EMAIL_RECIPIENT = "gh@astro.caltech.edu"
OUTPUT_CAT_DIR = "/lustre/gh/main/catalogs/"
SECRETS_FILE = os.path.expanduser("~/pipeline_cred.json")

EMAIL_REPORT_LINES = []
# --defer_email (the per-hour driver's front end always passes it): send_email_report sends NOTHING and writes the report it
# would have sent to QA/DEFERRED_EMAIL_FILE, for the one email at the end of Phase 3 (R-GREGG-20261112-ONE-EMAIL-AT-END-OF-
# PHASE3: "No  I want one email at the end of Phase 3 that is close to identical to the current one in what is included, just
# with the transient and forced photometry highlights added.")
DEFER_EMAIL = False
DEFERRED_EMAIL_FILE = "wideband_email_deferred.json"
ATTACHMENT_FILES = []
REFUSED_SUBBANDS = {}      # {subband: reason}: the night's refused subbands (record_refused_subbands), named in the email
MISSING_SUBBANDS = {}      # {subband: reason}: the wideband members with no image and no refusal record (record_missing_subbands)
WIDEBAND_NOT_FORMED = []   # (band, product, reason): the wideband products not formed (run_wideband_stacking), in the email
STACK_FAILED = "the stack failed: images on different pixel grids, or one that could not be read (see the log)"
WIDEBAND_CARVEOUT = []     # (band, product, exclusions.CARVEOUT_REASON): products formed without 18 MHz, in the email
TENMIN_SLOTS = []          # the slot record: each 10-minute image's slot or why none, and its interval length
                           # (exclusions.TENMIN_SLOT_FIELDS), QA/tenmin_slots.csv

# the wideband bands, (lowest, highest) subband frequency in MHz, highest excluded
WIDEBAND_BANDS = {'Red': (18, 41), 'Green': (41, 64), 'Blue': (64, 85)}


# --- REFUSED SUBBANDS (the refusal-record rule of closed PR #157, ported 2026-11-30) ---
def refused_subbands(run_dir):
    """{subband: reason} for the run's subband directories Phase 1 refused: REFUSED.json newer than all of its images, so
    any image there is an earlier attempt's (exclusions.phase1_refusal)."""
    dirs = {os.path.basename(d): d for d in glob.glob(os.path.join(run_dir, "*MHz")) if os.path.isdir(d)}
    return phase1_exclusions.phase1_refused_subbands(dirs)


def bands_not_formed(subbands):
    """The wideband bands not formed for subbands that are not present (refused or missing): each one's band, and Full with
    any (exclusions.wideband_bands_not_formed; Gregg 2026-10-23: "If a subband is missing the wideband does not get
    created"; never a restack with a subset). A subband in no band (13 MHz) blocks none, nor does 18 MHz alone (the
    carve-out, Gregg 2026-10-17: Red forms from the other 4 members, Full from the other 14)."""
    return phase1_exclusions.wideband_bands_not_formed(subbands)


def missing_subbands(run_dir, refused):
    """{subband: reason} for the wideband members (exclusions.wideband_members('Full')) that are not refused and are not
    present: their latest attempt (ATTEMPT.json) did not complete (exclusions.INCOMPLETE_REASON: a peel task failed so the
    image job never ran, an out-of-memory kill, an scancel, or a refusal whose record could not be written; any image there
    is an earlier attempt's and is not used), or they have no image in run_dir (exclusions.MISSING_REASON: no directory, or
    none in exclusions.SUBBAND_IMAGE_DIRS, and no refusal record). A directory from before attempt tracking (no ATTEMPT.json)
    is present when it has an image, as before. Each blocks its band and Full as a refused member does."""
    out = {}
    for sb in phase1_exclusions.wideband_members('Full'):
        if sb in refused:
            continue
        d = os.path.join(run_dir, sb)
        why = phase1_exclusions.phase1_incomplete_attempt(d)
        if why or not phase1_exclusions.phase1_has_images(d):
            out[sb] = why or phase1_exclusions.MISSING_REASON
    return out


def _sb_order(sb):
    return float(sb.replace('MHz', '')) if sb.replace('MHz', '').isdigit() else 1e9


def _write_subband_record(run_dir, name, subbands, what):
    """QA/<name>: CSV (subband, reason, bands_not_formed), the header always (an empty record says there is none), written
    atomically; each subband logged. Returns its path."""
    qa_dir = os.path.join(run_dir, "QA")
    os.makedirs(qa_dir, exist_ok=True)
    path = os.path.join(qa_dir, name)
    with open(path + ".part", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["subband", "reason", "bands_not_formed"])
        for sb in sorted(subbands, key=_sb_order):
            w.writerow([sb, subbands[sb], ";".join(sorted(bands_not_formed({sb: subbands[sb]})))])
            logger.warning(f"{what} subband {sb}: {subbands[sb]} -- not used (flux check, wideband stack, detections)")
    os.replace(path + ".part", path)
    logger.info(f"{what.capitalize()} subbands: {len(subbands)} ({', '.join(sorted(subbands, key=_sb_order)) or 'none'}); "
                f"recorded in {path}")
    return path


def _drop_refused(paths, run_dir, refused):
    """paths without those under a refused subband's directory (run_dir/<subband>/...)."""
    return [p for p in paths if os.path.relpath(p, run_dir).split(os.sep)[0] not in refused]


def record_refused_subbands(run_dir):
    """The night record of refused subbands, QA/refused_subbands.csv (subband, reason, bands_not_formed; the header always,
    so an empty record says that none was refused), each one logged and kept in REFUSED_SUBBANDS for the email report.
    Returns {subband: reason}."""
    refused = refused_subbands(run_dir)
    REFUSED_SUBBANDS.clear()
    REFUSED_SUBBANDS.update(refused)
    _write_subband_record(run_dir, "refused_subbands.csv", refused, "refused")
    return refused


def record_missing_subbands(run_dir, refused):
    """The night record of the wideband members Phase 1 left with no image and no refusal record, QA/missing_subbands.csv
    (subband, reason exclusions.MISSING_REASON, bands_not_formed; the header always), each one logged and kept in
    MISSING_SUBBANDS for the email report. Returns {subband: reason}."""
    missing = missing_subbands(run_dir, refused)
    MISSING_SUBBANDS.clear()
    MISSING_SUBBANDS.update(missing)
    _write_subband_record(run_dir, "missing_subbands.csv", missing, "missing")
    return missing


def stop_if_every_subband_refused(run_dir, refused):
    """When Phase 1 refused every wideband member subband of the run that has a directory (the 15 of
    exclusions.wideband_members('Full'); the archive band directories 18_41MHz, 41_64MHz, 64_85MHz and 18_85MHz are not
    subbands) there is nothing to aggregate: logged, every band named not formed in QA/wideband_not_formed.csv (with the
    earlier aggregation's quarantined products, record_superseded_not_formed), the email names them, and the job exits with
    REFUSED_EXIT_CODE (the night record is written first, by record_refused_subbands)."""
    members = [sb for sb in phase1_exclusions.wideband_members('Full') if os.path.isdir(os.path.join(run_dir, sb))]
    if refused and members and all(sb in refused for sb in members):
        logger.critical(f"Every subband of {run_dir} ({len(members)} of the wideband members) was refused by Phase 1: "
                        f"nothing to aggregate")
        WIDEBAND_NOT_FORMED.clear()
        WIDEBAND_NOT_FORMED.extend((b, 'every product', 'every member subband with a directory was refused by Phase 1')
                                   for b in list(WIDEBAND_BANDS) + ['Full'])
        record_superseded_not_formed(run_dir)
        send_email_report(run_dir)
        sys.exit(phase1_exclusions.REFUSED_EXIT_CODE)


# --- AN EARLIER AGGREGATION'S PRODUCTS ARE SUPERSEDED, NEVER REUSED (review rounds 1-2 of PR #208) ---
# the archive band directory of each band (run-local, beside the subband directories)
ARCHIVE_BANDS = {'Red': '18_41MHz', 'Green': '41_64MHz', 'Blue': '64_85MHz', 'Full': '18_85MHz'}
SUPERSEDED_ARCHIVE = []    # manifest rows (dicts, with 'band' and 'manifest') of the earlier archive band-directory files
SUPERSEDED_RUN = []        # manifest rows of the earlier aggregation's Wideband/ and detections/wideband
QUARANTINE_RUN = []        # [this aggregation's quarantine Run], once anything was moved into it
# this run's earlier copies in the shared trees, listed in the quarantine Run when the earlier Wideband/ is superseded
# (before any later step), read by the not-formed record (review round 3)
SHARED_CANDIDATES = 'shared_candidates.csv'
SHARED_CANDIDATE_FIELDS = ('band', 'shared_path', 'earlier_product', 'exists', 'size_bytes', 'mtime_utc', 'sha256',
                           'earlier_sha256', 'same_as_earlier')


def _lustre_archive_dir():
    try:
        from exopipe.common.pipeline_config import LUSTRE_ARCHIVE_DIR
    except ImportError:
        LUSTRE_ARCHIVE_DIR = "/lustre/gh/main"
    return LUSTRE_ARCHIVE_DIR


def quarantine_run_dir(run_dir, stamp):
    """The quarantine Run of an aggregation of run_dir (<LUSTRE_ARCHIVE_DIR>/<lst>/<date>/<run label>): its sibling
    <lst>/<date>/Quarantine_superseded_<stamp>_<run label>/ (no Run_* discovery matches it; the run label in the name keeps
    two runs of one cell aggregated in the same second apart: review round 4). The run's files go under <run label>/ at
    their paths relative to run_dir; the sha256 manifest (exclusions.SUPERSEDED_MANIFEST) and the list of this run's
    earlier copies in the shared trees (SHARED_CANDIDATES; never moved) are at its top level. The standing rule:
    "Superseded archive files go to a quarantine Run with a checksum manifest"."""
    run_label = os.path.basename(os.path.normpath(run_dir))
    return os.path.join(os.path.dirname(os.path.normpath(run_dir)), f"Quarantine_superseded_{stamp}_{run_label}")


def _utc_stamp():
    """The UTC time of an aggregation's supersede, e.g. 20261201T021500Z (the quarantine Run's name)."""
    from datetime import datetime
    return datetime.utcnow().strftime('%Y%m%dT%H%M%SZ')


def supersede_earlier_aggregation(run_dir):
    """At the start of each aggregation, an earlier aggregation's products are moved into this aggregation's quarantine Run
    (quarantine_run_dir), never reused and never deleted: run_dir/Wideband (read by the photometry, the transient search,
    the archive step and gather_detections), run_dir/detections/wideband (the wideband transient search's output) and every
    entry of each archive band directory run_dir/<ARCHIVE_BANDS>, each at its path relative to run_dir under
    <quarantine Run>/<run label>/, with a sha256 manifest row per file (exclusions.supersede). Nothing reads the quarantine
    Run. Right after the earlier Wideband/ is moved, this run's earlier copies of its products in the shared trees are
    listed in <quarantine Run>/SHARED_CANDIDATES (write_shared_candidates; never moved), before any later step, so a crash
    after this leaves the list whole. A product this aggregation does not form again is named in QA/wideband_not_formed.csv
    with its quarantined path, and so is each listed shared copy not written again (record_superseded_not_formed). Returns
    the archive band-directory manifest rows."""
    stamp = _utc_stamp()
    reason = f"superseded at the start of the science aggregation of {stamp}: an earlier aggregation's product is never reused"
    SUPERSEDED_ARCHIVE.clear()
    SUPERSEDED_RUN.clear()
    QUARANTINE_RUN.clear()
    qrun = quarantine_run_dir(run_dir, stamp)
    run_q = os.path.join(qrun, os.path.basename(os.path.normpath(run_dir)))
    manifest = os.path.join(qrun, phase1_exclusions.SUPERSEDED_MANIFEST)
    for src in (os.path.join(run_dir, "Wideband"), os.path.join(run_dir, "detections", "wideband")):
        if os.path.lexists(src):
            SUPERSEDED_RUN.extend(phase1_exclusions.supersede([src], run_q, reason, root=run_dir, manifest=manifest))
            logger.warning(f"An earlier aggregation's {src} moved to the quarantine Run {qrun} (never read)")
    if any(os.path.lexists(os.path.join(run_q, r)) for r in ("Wideband", os.path.join("detections", "wideband"))):
        write_shared_candidates(qrun, run_q)
    for band, freq_label in ARCHIVE_BANDS.items():
        band_dir = os.path.join(run_dir, freq_label)
        if not os.path.isdir(band_dir):
            continue
        rows = phase1_exclusions.supersede([os.path.join(band_dir, e) for e in sorted(os.listdir(band_dir))], run_q, reason,
                                           root=run_dir, manifest=manifest)
        for r in rows:
            r['band'], r['manifest'] = band, manifest
        SUPERSEDED_ARCHIVE.extend(rows)
        if rows:
            logger.warning(f"An earlier aggregation's {len(rows)} archived {band} file(s) moved to the quarantine Run {qrun} "
                           f"(sha256 manifest {manifest})")
    if os.path.isdir(qrun):
        QUARANTINE_RUN.append(qrun)
    return SUPERSEDED_ARCHIVE


def write_shared_candidates(qrun, run_q):
    """List this run's earlier copies in the shared trees <LUSTRE_ARCHIVE_DIR>/samples and .../detections, at supersede
    time, into <qrun>/SHARED_CANDIDATES (written whole, then renamed into place). Their exact paths come from the archive
    step's own naming (central_copies) applied to the earlier aggregation's Wideband/ and detections/wideband in the
    quarantine Run (run_q); the shared trees are never globbed or walked: each path is only stat'ed (lstat) and, when it is a
    regular file, read for its sha256. Nothing in the shared trees is moved: one night often has several run labels writing
    byte-identical products to the same shared names, so even an equal sha256 does not show that the file there is this
    run's. A row per path: band, shared_path, earlier_product (its quarantined source), exists, size_bytes, mtime_utc,
    sha256 (a symbolic link: 'symlink:' and its target), earlier_sha256 (the source's, from the manifest), same_as_earlier.
    Returns the rows."""
    import csv
    import stat
    from datetime import datetime
    sha_of = {r['moved_to']: r['sha256'] for r in SUPERSEDED_RUN}
    earlier = {}                     # shared path -> (the earlier source the archive step copied there last, band)
    for src, dest, band in central_copies(os.path.join(run_q, "Wideband"), os.path.join(run_q, "detections", "wideband"),
                                          _lustre_archive_dir()):
        earlier[dest] = (src, band)
    rows = []
    for dest, (src, band) in sorted(earlier.items()):
        try:
            st = os.lstat(dest)
        except FileNotFoundError:
            st = None
        if st is None:
            sha = ''
        elif stat.S_ISLNK(st.st_mode):
            sha = 'symlink:' + os.readlink(dest)
        else:
            sha = phase1_exclusions.file_sha256(dest) if stat.S_ISREG(st.st_mode) else ''
        want = sha_of.get(src, '')
        rows.append({'band': band, 'shared_path': dest, 'earlier_product': src, 'exists': 'yes' if st else 'no',
                     'size_bytes': st.st_size if st else '',
                     'mtime_utc': datetime.utcfromtimestamp(st.st_mtime).isoformat(timespec='seconds') + 'Z' if st else '',
                     'sha256': sha, 'earlier_sha256': want,
                     'same_as_earlier': ('yes' if sha and sha == want else 'no') if st else ''})
    path = os.path.join(qrun, SHARED_CANDIDATES)
    tmp = f"{path}.tmp.{os.getpid()}"
    with open(tmp, 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=SHARED_CANDIDATE_FIELDS)
        w.writeheader()
        w.writerows(rows)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)
    logger.warning(f"{len(rows)} shared cop{'y' if len(rows) == 1 else 'ies'} of the earlier aggregation's products listed "
                   f"in {path} (never moved)")
    return rows


def shared_copy_rows(run_dir):
    """The not-formed rows of this run's earlier copies in the shared trees that this aggregation did not write again: read
    from the quarantine Run's SHARED_CANDIDATES (written at supersede time), never moved. Each names the path and, as found
    at supersede time, whether it existed, its size, mtime and sha256, and whether that sha256 equals this run's earlier
    product's. A candidate for removal, which is Gregg's decision."""
    import csv
    if not QUARANTINE_RUN:
        return []
    path = os.path.join(QUARANTINE_RUN[0], SHARED_CANDIDATES)
    if not os.path.exists(path):
        return []
    written = {dest for _, dest, _ in central_copies(os.path.join(run_dir, "Wideband"),
                                                      os.path.join(run_dir, "detections", "wideband"),
                                                      _lustre_archive_dir())}
    rows = []
    with open(path, newline='') as fh:
        for c in csv.DictReader(fh):
            if c['shared_path'] in written:
                continue
            seen = (f"exists {c['exists']}" + (f", size {c['size_bytes']} bytes, mtime {c['mtime_utc']}, sha256 "
                                               f"{c['sha256'] or '-'}" if c['exists'] == 'yes' else ""))
            same = {'yes': 'the same as', 'no': 'differs from'}.get(c['same_as_earlier'], 'not compared with')
            row = (c['band'], c['shared_path'],
                   f"shared copy not written again by this aggregation: left in place, a candidate for removal (Gregg's "
                   f"decision). At the supersede ({path}): {seen}; {same} this run's earlier product "
                   f"{c['earlier_product']} (sha256 {c['earlier_sha256'] or '-'})")
            logger.warning(f"--- Wideband {row[0]} shared copy {row[1]}: {row[2]} ---")
            rows.append(row)
    return rows


def record_superseded_not_formed(run_dir):
    """Every quarantined archived product (a top-level Wideband_<band>_*.fits of an archive band directory) that this
    aggregation did not form again becomes a row of WIDEBAND_NOT_FORMED (band, the product's archived path, its quarantined
    path and the quarantine Run's manifest); so do this run's earlier copies in the shared trees not written again, listed
    at supersede time and never moved (shared_copy_rows); QA/wideband_not_formed.csv is written again. Returns the rows
    added."""
    added = []
    for r in SUPERSEDED_ARCHIVE:
        name = os.path.basename(r['path'])
        if (os.path.dirname(r['path']) != os.path.join(run_dir, ARCHIVE_BANDS[r['band']])
                or not name.startswith(f"Wideband_{r['band']}_") or not name.endswith(".fits")
                or os.path.exists(r['path'])):
            continue
        row = (r['band'], r['path'], f"not formed by this aggregation; the earlier aggregation's archived product was "
                                     f"quarantined to {r['moved_to']} (sha256 {r['sha256']} in {r['manifest']})")
        logger.warning(f"--- Wideband {row[0]} {name}: {row[2]} ---")
        added.append(row)
    added.extend(shared_copy_rows(run_dir))
    WIDEBAND_NOT_FORMED.extend(added)
    phase1_exclusions.write_wideband_not_formed(os.path.join(run_dir, "QA", "wideband_not_formed.csv"),
                                                WIDEBAND_NOT_FORMED)
    return added


# --- HELPER: NOISE ANALYSIS ---
def get_inner_rms(fits_path):
    """Calculates RMS from the inner 50% (area=25%) of the image."""
    try:
        with fits.open(fits_path) as hdul:
            data = hdul[0].data.squeeze()
            h, w = data.shape
            ch, cw = h // 2, w // 2
            rh, rw = h // 4, w // 4
            region = data[ch - rh:ch + rh, cw - rw:cw + rw]
            return np.nanstd(region)
    except Exception as e:
        logger.warning(f"Failed to calc RMS for {os.path.basename(fits_path)}: {e}")
        return np.nan


# --- STEP 1: WIDEBAND STACKING ---

def _weighted_center_freq_hz(freqs_mhz, weights):
    """Return inverse-variance weighted center frequency in Hz."""
    total_w = sum(weights)
    if total_w <= 0:
        return None
    return sum(f * w for f, w in zip(freqs_mhz, weights)) / total_w * 1e6


def _stack_images(img_list, weights, out_path, history_str, center_freq_hz=None):
    """Inverse-variance weighted co-add of FITS images. Returns True on success. Images of different pixel sizes are not
    stacked (logged, False): the three bands are on three grids (phase1/image_grid), and leaving out the images unlike the
    first gave a 'Full' of Red alone under a header that names every member. Phase 2 regrids and forms Full.

    Parameters
    ----------
    img_list : list of str
        Paths to FITS images to co-add.
    weights : list of float
        Inverse-variance weights (1/rms^2) for each image.
    out_path : str
        Output FITS path.
    history_str : str or list of str
        HISTORY card(s) to add.
    center_freq_hz : float, optional
        Weighted center frequency in Hz.  Written to CRVAL3 (frequency axis)
        so the header reflects the true co-add center rather than inheriting
        the value from whichever image is read first.
    """
    if not img_list:
        return False
    try:
        data_sum = None
        weight_sum = 0.0
        ref_header = None

        for img, w in zip(img_list, weights):
            with fits.open(img) as hdul:
                data = hdul[0].data.squeeze()
                if data_sum is None:
                    data_sum = np.zeros_like(data, dtype=np.float64)
                    ref_header = hdul[0].header.copy()
                if data.shape != data_sum.shape:
                    raise ValueError(f"{os.path.basename(img)} is {data.shape}, {os.path.basename(img_list[0])} is"
                                     f" {data_sum.shape}: images on different grids are not stacked")
                data_sum += (data * w)
                weight_sum += w

        if weight_sum > 0:
            final_data = data_sum / weight_sum
            ref_header['BTYPE'] = 'Intensity'
            for line in ([history_str] if isinstance(history_str, str) else history_str):
                ref_header['HISTORY'] = line

            # Ensure the output data is 2D but retains frequency metadata.
            # astropy.io.fits will set NAXIS=2 for 2D data, potentially
            # stripping higher-axis WCS keywords.  We force a minimal
            # frequency axis (NAXIS3=1) so the frequency information
            # survives, and reshape the data to (1, ny, nx).
            if center_freq_hz is not None:
                # Write to a 3D cube with NAXIS3=1 so CRVAL3 is preserved
                final_data = final_data[np.newaxis, :, :]  # (1, ny, nx)
                ref_header['NAXIS'] = 3
                ref_header['NAXIS3'] = 1
                ref_header['CTYPE3'] = 'FREQ'
                ref_header['CRVAL3'] = center_freq_hz
                ref_header['CDELT3'] = 1.0
                ref_header['CRPIX3'] = 1.0
                ref_header['CUNIT3'] = 'Hz'
                # Remove axis 4 if present (Stokes)
                for key in list(ref_header.keys()):
                    if key.endswith('4') and key[:5] in (
                            'NAXIS', 'CTYPE', 'CRPIX', 'CRVAL', 'CDELT', 'CUNIT', 'CROTA'):
                        del ref_header[key]
            else:
                # Pure 2D output  strip axes 3 and 4
                for ax in [3, 4]:
                    for key in list(ref_header.keys()):
                        if key.endswith(str(ax)) and key[:5] in (
                                'NAXIS', 'CTYPE', 'CRPIX', 'CRVAL', 'CDELT', 'CUNIT', 'CROTA'):
                            del ref_header[key]

            os.makedirs(os.path.dirname(out_path), exist_ok=True)
            fits.writeto(out_path, final_data.astype(np.float32),
                         ref_header, overwrite=True)
            return True
    except Exception as e:
        logger.error(f"Stack failed for {out_path}: {e}")
    return False


def _make_3color_png(red_path, green_path, blue_path, out_png, title="",
                     red_freq=29.5, green_freq=52.5, blue_freq=74.5,
                     spectral_index=-0.7, horizon_mask_deg=5.0):
    """Generate a 3-color PNG from Red/Green/Blue FITS images.
    
    Applies a spectral index correction so that a source with the given
    spectral index appears white. Also masks pixels below the horizon.
    
    Args:
        red/green/blue_path: Paths to FITS images for each color channel.
        out_png: Output PNG path.
        title: Title string for the image.
        red/green/blue_freq: Central frequency of each band in MHz.
        spectral_index: Spectral index for "white" normalization (default -0.7).
        horizon_mask_deg: Mask pixels below this elevation (degrees). Set to 0 to disable.
    """
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt

        channels = []
        wcs_ref = None
        for fpath in [red_path, green_path, blue_path]:
            if fpath and os.path.exists(fpath):
                with fits.open(fpath) as hdul:
                    channels.append(hdul[0].data.squeeze().astype(np.float64))
                    if wcs_ref is None:
                        try:
                            wcs_ref = WCS(hdul[0].header).celestial
                        except Exception:
                            pass
            else:
                channels.append(None)

        # Need at least 2 channels
        valid = [c for c in channels if c is not None]
        if len(valid) < 2:
            logger.warning(f"3-color PNG needs =2 bands, got {len(valid)}  skipping {out_png}")
            return

        ref_shape = valid[0].shape
        for i in range(3):
            if channels[i] is None:
                channels[i] = np.zeros(ref_shape, dtype=np.float64)
            elif channels[i].shape != ref_shape:
                logger.warning(f"Shape mismatch in 3-color: {channels[i].shape} vs {ref_shape}")
                channels[i] = np.zeros(ref_shape, dtype=np.float64)

        # Spectral index correction: scale each channel so a source with
        # the given spectral index (default -0.7) appears white.
        # Normalize to the geometric mean frequency.
        freqs = np.array([red_freq, green_freq, blue_freq])
        ref_freq = np.exp(np.mean(np.log(freqs)))  # geometric mean
        scale_factors = (freqs / ref_freq) ** spectral_index
        for i in range(3):
            channels[i] = channels[i] * scale_factors[i]

        # Horizon mask: compute elevation for each pixel, mask below threshold
        if horizon_mask_deg > 0 and wcs_ref is not None:
            try:
                ny, nx = ref_shape
                # Sample a grid (every 16th pixel for speed)
                step = 16
                yy, xx = np.mgrid[0:ny:step, 0:nx:step]
                sky = wcs_ref.pixel_to_world(xx.ravel(), yy.ravel())
                # Elevation = 90 - zenith angle; for an all-sky image centered at zenith,
                # use the angular distance from the image center as a proxy
                from astropy.coordinates import AltAz
                from astropy.time import Time
                # Use a simple geometric mask: distance from image center
                cx, cy = nx // 2, ny // 2
                center_sky = wcs_ref.pixel_to_world(cx, cy)
                seps = center_sky.separation(sky).deg.reshape(yy.shape)
                # At zenith, elevation = 90 - zenith_angle
                # Horizon is at ~90 deg from zenith
                el_grid = 90.0 - seps
                # Interpolate to full resolution
                from scipy.ndimage import zoom
                el_full = zoom(el_grid, (ny / el_grid.shape[0], nx / el_grid.shape[1]),
                               order=1)
                # Ensure correct shape after zoom
                el_full = el_full[:ny, :nx]
                horizon_mask = el_full < horizon_mask_deg
                for i in range(3):
                    channels[i][horizon_mask] = 0.0
            except Exception as e:
                logger.warning(f"Horizon mask failed: {e}")

        # Normalize each channel: clip at [0.5th, 99.8th] percentile, scale 0-1
        normed = []
        for ch in channels:
            nonzero = ch[ch != 0]
            if len(nonzero) > 0:
                vmin, vmax = np.nanpercentile(nonzero, [0.5, 99.8])
            else:
                vmin, vmax = 0, 1
            if vmax <= vmin:
                vmax = vmin + 1
            clipped = np.clip(ch, vmin, vmax)
            normed.append((clipped - vmin) / (vmax - vmin))

        rgb = np.stack(normed, axis=-1)

        fig = plt.figure(figsize=(10, 10))
        ax = fig.add_axes([0.02, 0.02, 0.96, 0.96])
        ax.imshow(rgb, origin='lower', interpolation='nearest')
        ax.axis('off')
        if title:
            ax.set_title(title, fontsize=14, color='white',
                         bbox=dict(facecolor='black', alpha=0.7))
        plt.savefig(out_png, dpi=150, bbox_inches='tight', facecolor='black')
        plt.close()
        logger.info(f"  Saved 3-color PNG: {os.path.basename(out_png)}")
    except Exception as e:
        logger.error(f"3-color PNG failed: {e}")


def _generate_dewarp_summary(run_dir, qa_dir, refused=None):
    """Read per-subband warp_stats JSON files and produce a cross-frequency diagnostic plot.

    Generates:
      QA/dewarp_vs_frequency.png    3-panel plot:
        Top:    Median ionospheric shift (arcmin) vs frequency with ??² model fit
        Middle: Median dx/dy components (arcmin) vs frequency
        Bottom: Residual from ??² fit (arcmin) vs frequency, flagging outliers
      QA/dewarp_summary.csv         tabulated stats per subband
    """
    import json as json_mod

    # Collect warp stats from all subbands (a refused subband's are an earlier attempt's: left out)
    if refused is None:
        refused = refused_subbands(run_dir)
    stats_files = _drop_refused(sorted(glob.glob(os.path.join(run_dir, "*MHz", "Dewarp_Diagnostics", "warp_stats_*.json"))),
                                run_dir, refused)
    if not stats_files:
        logger.info("No warp stats files found  skipping dewarp summary.")
        return

    records = []
    for sf in stats_files:
        try:
            with open(sf) as f:
                records.append(json_mod.load(f))
        except Exception:
            pass

    if len(records) < 3:
        logger.info(f"Only {len(records)} warp stats files  need at least 3 for diagnostic.")
        return

    records.sort(key=lambda r: r['freq_mhz'])
    freqs = np.array([r['freq_mhz'] for r in records])
    median_shift = np.array([r['median_shift_arcmin'] for r in records])
    std_shift = np.array([r['std_shift_arcmin'] for r in records])
    max_shift = np.array([r['max_shift_arcmin'] for r in records])
    median_dx = np.array([r['median_dx_pix'] * r['pix_scale_arcmin'] for r in records])
    median_dy = np.array([r['median_dy_pix'] * r['pix_scale_arcmin'] for r in records])

    # Save summary CSV
    os.makedirs(qa_dir, exist_ok=True)
    csv_path = os.path.join(qa_dir, "dewarp_summary.csv")
    try:
        import csv as csv_mod
        with open(csv_path, 'w', newline='') as f:
            writer = csv_mod.writer(f)
            writer.writerow(['freq_mhz', 'median_shift_arcmin', 'std_shift_arcmin',
                             'max_shift_arcmin', 'median_dx_arcmin', 'median_dy_arcmin'])
            for r in records:
                writer.writerow([
                    r['freq_mhz'],
                    f"{r['median_shift_arcmin']:.4f}",
                    f"{r['std_shift_arcmin']:.4f}",
                    f"{r['max_shift_arcmin']:.4f}",
                    f"{r['median_dx_pix'] * r['pix_scale_arcmin']:.4f}",
                    f"{r['median_dy_pix'] * r['pix_scale_arcmin']:.4f}",
                ])
        logger.info(f"Saved dewarp summary CSV: {csv_path}")
    except Exception as e:
        logger.warning(f"Failed to write dewarp summary CSV: {e}")

    # Fit ??² model: shift = A * ??²
    # Using log-space linear fit: log(shift) = log(A) - 2*log(?)
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt

        valid = median_shift > 0
        if np.sum(valid) < 3:
            logger.info("Not enough valid warp measurements for diagnostic plot.")
            return

        log_freq = np.log10(freqs[valid])
        log_shift = np.log10(median_shift[valid])

        # Fit: log(shift) = a + b * log(freq), expect b  -2
        coeffs = np.polyfit(log_freq, log_shift, 1)
        fitted_slope = coeffs[0]
        fitted_A = 10**coeffs[1]

        # Model curve
        freq_model = np.linspace(freqs.min() * 0.9, freqs.max() * 1.1, 100)
        shift_model = fitted_A * freq_model**fitted_slope

        # Residuals from fit
        shift_predicted = fitted_A * freqs**fitted_slope
        residuals = median_shift - shift_predicted

        # Flag outliers: > 3× median absolute residual
        med_resid = np.median(np.abs(residuals[valid]))
        outlier_thresh = 3.0 * med_resid if med_resid > 0 else 0.5
        outliers = np.abs(residuals) > outlier_thresh

        # --- Plot ---
        fig, axes = plt.subplots(3, 1, figsize=(10, 10), sharex=True,
                                 gridspec_kw={'height_ratios': [3, 2, 2]})

        # Panel 1: Median shift vs frequency with model
        ax = axes[0]
        ax.errorbar(freqs, median_shift, yerr=std_shift, fmt='o', color='#2196F3',
                     markersize=6, capsize=3, label='Median shift')
        ax.plot(freq_model, shift_model, '--', color='#FF5722', linewidth=1.5,
                label=f'Fit: A·?^{{{fitted_slope:.2f}}}')
        # Also show pure ??² for comparison
        A_ref = median_shift[valid][len(median_shift[valid])//2] * freqs[valid][len(freqs[valid])//2]**2
        ax.plot(freq_model, A_ref * freq_model**-2, ':', color='gray', alpha=0.5,
                label='Pure ??² reference')
        if np.any(outliers):
            ax.scatter(freqs[outliers], median_shift[outliers], s=120, facecolors='none',
                       edgecolors='red', linewidths=2, zorder=5, label='Outlier')
        ax.set_ylabel('Median Shift (arcmin)', fontsize=11)
        ax.set_title('Ionospheric Dewarping: Shift vs Frequency', fontsize=13)
        ax.legend(fontsize=9, loc='upper right')
        ax.grid(True, alpha=0.3)
        ax.set_yscale('log')

        # Panel 2: dx/dy components
        ax = axes[1]
        ax.plot(freqs, median_dx, 's-', color='#4CAF50', markersize=5, label='Median ?x (RA)')
        ax.plot(freqs, median_dy, 'D-', color='#9C27B0', markersize=5, label='Median ?y (Dec)')
        ax.axhline(0, color='gray', linewidth=0.5, linestyle='-')
        ax.set_ylabel('Shift Component (arcmin)', fontsize=11)
        ax.legend(fontsize=9, loc='upper right')
        ax.grid(True, alpha=0.3)

        # Panel 3: Residuals from fit
        ax = axes[2]
        colors = ['red' if o else '#2196F3' for o in outliers]
        ax.bar(freqs, residuals, width=2.5, color=colors, alpha=0.7)
        ax.axhline(0, color='black', linewidth=0.5)
        ax.axhline(outlier_thresh, color='red', linewidth=0.8, linestyle='--', alpha=0.5)
        ax.axhline(-outlier_thresh, color='red', linewidth=0.8, linestyle='--', alpha=0.5)
        ax.set_xlabel('Frequency (MHz)', fontsize=11)
        ax.set_ylabel('Residual (arcmin)', fontsize=11)
        ax.set_title(f'Residual from fit (slope={fitted_slope:.2f}, expect  -2.0)', fontsize=11)
        ax.grid(True, alpha=0.3)

        plt.tight_layout()
        png_path = os.path.join(qa_dir, "dewarp_vs_frequency.png")
        plt.savefig(png_path, dpi=120)
        plt.close()
        ATTACHMENT_FILES.append(png_path)
        logger.info(f"Saved dewarp diagnostic plot: {png_path}")
        if np.any(outliers):
            outlier_freqs = freqs[outliers]
            logger.warning(f"  Dewarp outliers at: {', '.join(f'{f:.0f} MHz' for f in outlier_freqs)}")

    except Exception as e:
        logger.warning(f"Dewarp summary plot failed: {e}")


def run_wideband_stacking(run_dir, catalog_path, refused=None, missing=None):
    logger.info("Starting Wideband Co-addition...")

    bands = dict(WIDEBAND_BANDS)
    # a band, and Full, is formed only from EVERY one of its members (exclusions.wideband_members; Gregg 2026-10-23: "If a
    # subband is missing the wideband does not get created"), each with its inverse-variance weight and the product's image:
    # a refused member (never read), a missing one (no image, no refusal record) or one without the image blocks it. Each
    # product not formed is logged and named in QA/wideband_not_formed.csv. The one exception is 18 MHz (exclusions.
    # WIDEBAND_OPTIONAL, Gregg 2026-10-17): without it (refused, missing, no weight, no image of the product or interval) Red
    # forms from the other 4 members and Full from the other 14, no 18 MHz data in them; each such product is logged, named
    # in QA/wideband_carveout.csv and carries the HISTORY card exclusions.CARVEOUT_HISTORY
    if refused is None:
        refused = refused_subbands(run_dir)
    if missing is None:
        missing = missing_subbands(run_dir, refused)
    WIDEBAND_NOT_FORMED.clear()
    WIDEBAND_CARVEOUT.clear()
    TENMIN_SLOTS.clear()
    not_formed_csv = os.path.join(run_dir, "QA", "wideband_not_formed.csv")
    slots_csv = os.path.join(run_dir, "QA", "tenmin_slots.csv")
    # the run's LST hour and UTC date (<lst>/<date>/<run label>): its 10-minute images are matched to the hour's canonical
    # slots (exclusions.slots_of_paths), so t<k> is the same window of the LST hour on every night, in I, V and every band
    run_lst, run_date = phase1_exclusions.run_cell(run_dir)
    carveout_csv = os.path.join(run_dir, "QA", "wideband_carveout.csv")

    def not_formed(band, product, why):
        logger.warning(f"--- Wideband {band} {product} NOT FORMED: {why} ---")
        WIDEBAND_NOT_FORMED.append((band, product, why))

    def carved(band, product):
        logger.warning(f"--- Wideband {band} {product}: {phase1_exclusions.CARVEOUT_REASON} ---")
        WIDEBAND_CARVEOUT.append((band, product, phase1_exclusions.CARVEOUT_REASON))

    def history_of(history, left_out):
        return [history, phase1_exclusions.CARVEOUT_HISTORY] if left_out else history

    def band_label(band, f_min, f_max, have, left_out):
        """The HISTORY band label: the band and its span; for a product formed without 18 MHz (the carve-out) the span of
        the members stacked, e.g. 'Red without 18 MHz (23-41 MHz)', 'Full without 18 MHz (23-82 MHz)'."""
        if not left_out:
            return f"{band} ({f_min}-{f_max} MHz)"
        lo = min(int(sb.replace('MHz', '')) for sb in have)
        return f"{band} without {' '.join(sb.replace('MHz', ' MHz') for sb in left_out)} ({lo}-{f_max} MHz)"

    def gaps_reason(gaps, weighted_need="no valid V deep image for its inverse-variance weight"):
        return "member(s) not present: " + "; ".join(
            f"{sb} " + ("refused by Phase 1" if sb in refused else missing.get(sb) or weighted_need) for sb in gaps)

    def no_stack(why):
        for b in list(bands) + ['Full']:
            not_formed(b, 'every product', why)
        phase1_exclusions.write_wideband_not_formed(not_formed_csv, WIDEBAND_NOT_FORMED)
        phase1_exclusions.write_wideband_not_formed(carveout_csv, WIDEBAND_CARVEOUT)
        phase1_exclusions.write_tenmin_slots(slots_csv, TENMIN_SLOTS)

    wb_dir = os.path.join(run_dir, "Wideband")
    os.makedirs(wb_dir, exist_ok=True)

    # ----------------------------------------------------------------
    # 1. Noise Analysis & Weighting (from Stokes V deep images)
    # ----------------------------------------------------------------
    noise_data = []

    # Discover all subband directories
    sb_dirs = sorted(glob.glob(os.path.join(run_dir, "*MHz")))
    if not sb_dirs:
        logger.warning("No subband directories found  cannot stack.")
        no_stack("no subband directory in the run")
        return

    logger.info(f"Measuring noise across {len(sb_dirs)} sub-bands...")
    for sb_dir in sb_dirs:
        try:
            freq_str = os.path.basename(sb_dir).replace('MHz', '')
            freq = float(freq_str)
        except (ValueError, IndexError):
            continue
        if os.path.basename(sb_dir) in refused:
            logger.warning(f"  {freq_str}MHz: refused by Phase 1 -- excluding from stacking ({refused[os.path.basename(sb_dir)]})")
            continue
        if os.path.basename(sb_dir) in missing:
            # its latest attempt did not complete: any image there is an earlier attempt's (exclusions.INCOMPLETE_REASON)
            logger.warning(f"  {freq_str}MHz: not present -- excluding from stacking ({missing[os.path.basename(sb_dir)]})")
            continue

        # Try to find a V deep image in priority order
        v_img = None
        for pattern in [
            os.path.join(sb_dir, "V", "deep", "*Taper*_dewarped.fits"),
            os.path.join(sb_dir, "V", "deep", "*Taper*image*.fits"),
        ]:
            hits = [f for f in glob.glob(pattern)
                    if "pbcorr" not in f and "_dewarped_dewarped" not in f]
            if hits:
                v_img = hits[0]
                break

        if v_img is None:
            logger.warning(f"  {freq_str}MHz: No V deep image found  excluding from stacking")
            continue

        rms = get_inner_rms(v_img)
        if np.isfinite(rms) and rms > 0:
            noise_data.append({'freq': freq, 'rms': rms, 'weight': 1.0 / (rms ** 2)})
            logger.info(f"  {freq_str}MHz: RMS = {rms*1000:.2f} mJy/beam")
        else:
            logger.warning(f"  {freq_str}MHz: Invalid RMS ({rms})  excluding")

    if not noise_data:
        logger.warning("No valid noise measurements  aborting stacking.")
        no_stack("no subband with a valid V deep noise measurement")
        return

    df_noise = pd.DataFrame(noise_data)
    weighted = {f"{int(f)}MHz" for f in df_noise['freq']}     # the subbands with an inverse-variance weight

    def members_of(df, band):
        members = phase1_exclusions.wideband_members(band)
        return df[[f"{int(f)}MHz" in members for f in df['freq']]]

    def center_hz(sbs):
        """The inverse-variance weighted center of the subbands sbs (a product formed without 18 MHz)."""
        rows = df_noise[[f"{int(f)}MHz" in set(sbs) for f in df_noise['freq']]]
        return _weighted_center_freq_hz(rows['freq'].tolist(), rows['weight'].tolist())
    noise_csv = os.path.join(wb_dir, "thermal_noise.csv")
    df_noise.to_csv(noise_csv, index=False)
    logger.info(f"Saved thermal noise profile to {noise_csv}")

    # Copy to QA and generate diagnostic plot
    qa_dir = os.path.join(run_dir, "QA")
    os.makedirs(qa_dir, exist_ok=True)
    qa_noise_csv = os.path.join(qa_dir, "thermal_noise.csv")
    shutil.copy2(noise_csv, qa_noise_csv)

    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(8, 4))
        ax.semilogy(df_noise['freq'], df_noise['rms'] * 1000, 'o-', color='#2196F3',
                     markersize=6, linewidth=1.5)
        ax.set_xlabel('Frequency (MHz)', fontsize=12)
        ax.set_ylabel('RMS Noise (mJy/beam)', fontsize=12)
        ax.set_title('Thermal Noise vs Frequency', fontsize=13)
        ax.grid(True, alpha=0.3)
        ax.set_xlim(15, 85)
        noise_png = os.path.join(qa_dir, "thermal_noise_vs_freq.png")
        plt.tight_layout()
        plt.savefig(noise_png, dpi=120)
        plt.close()
        ATTACHMENT_FILES.append(noise_png)
        logger.info(f"Saved thermal noise plot to {noise_png}")
    except Exception as e:
        logger.warning(f"Thermal noise plot failed: {e}")

    # Generate dewarping cross-frequency diagnostic
    _generate_dewarp_summary(run_dir, qa_dir, refused)

    # ----------------------------------------------------------------
    # 2. Define stacking targets
    # ----------------------------------------------------------------
    # A) Transient search images: Tapered, Dewarped, NO PB correction, Briggs 0
    #    - Stokes I deep + 10min, Stokes V deep + 10min
    #    suffix_kw is used for filename matching; robust_label is used for output naming/lookup
    transient_targets = [
        # (pol, category, taper_kw, suffix_kw, file_ext, is_raw, robust_label)
        ('I', 'deep',  'Taper', 'Robust-0-',  '_dewarped.fits', False, 'Robust-0'),
        ('I', '10min', 'Taper', '10min',       '_dewarped.fits', False, 'Robust-0'),
        ('V', 'deep',  'Taper', 'Deep',        '_dewarped.fits', False, 'Robust-0'),
        ('V', '10min', 'Taper', '10min',       '_dewarped.fits', False, 'Robust-0'),
    ]

    # B) Science images: dewarped, NOT PB-corrected
    #    - NoTaper Stokes I deep: Briggs 0 and Briggs -0.75
    #    - Taper Stokes I deep: Briggs -0.75 (for 3-color)
    science_targets = [
        # (pol, category, taper_kw, suffix_kw, file_ext, is_raw, robust_label)
        ('I', 'deep', 'NoTaper', 'Robust-0-',    '_dewarped.fits', False, 'Robust-0'),
        ('I', 'deep', 'NoTaper', 'Robust-0.75-',  '_dewarped.fits', False, 'Robust-0.75'),
        ('I', 'deep', 'Taper',   'Robust-0.75-',  '_dewarped.fits', False, 'Robust-0.75'),
    ]

    # ----------------------------------------------------------------
    # 3. Stack per band
    # ----------------------------------------------------------------
    # Track produced files for transient search and 3-color PNGs
    wideband_files = {}  # key: (band, pol, cat, taper_label) -> path

    for b_name, (f_min, f_max) in bands.items():
        gaps = phase1_exclusions.wideband_gaps(b_name, weighted)
        if gaps:
            not_formed(b_name, 'every product', gaps_reason(gaps))
            continue
        subset = members_of(df_noise, b_name)
        band_sbs = [f"{int(f)}MHz" for f in subset['freq']]      # every required member; 18 MHz when it has a weight

        logger.info(f"--- Stacking Wideband {b_name} ({f_min}-{f_max} MHz, {len(subset)} sub-bands) ---")

        # Compute inverse-variance weighted center frequency for this band
        band_center_hz = _weighted_center_freq_hz(
            subset['freq'].tolist(), subset['weight'].tolist())

        # A) Transient search products
        for pol, cat, taper_kw, suffix_kw, file_ext, is_raw, robust_label in transient_targets:
            img_list = []
            weights = []
            lacking = []      # members without this product's image: the product is not formed

            for _, row in subset.iterrows():
                freq_dir = os.path.join(run_dir, f"{int(row['freq'])}MHz", pol, cat)
                if not os.path.isdir(freq_dir):
                    lacking.append(f"{int(row['freq'])}MHz")
                    continue

                # Find matching files  prefer dewarped, fall back to raw
                candidates = glob.glob(os.path.join(freq_dir, f"*{suffix_kw}*{file_ext}"))
                # For dewarped transient images: exclude pbcorr
                if not is_raw:
                    candidates = [f for f in candidates
                                  if "pbcorr" not in os.path.basename(f)
                                  and "_dewarped_dewarped" not in os.path.basename(f)]
                    # Fallback: if no dewarped images, use raw (non-dewarped, non-pbcorr)
                    if not candidates:
                        raw_candidates = glob.glob(os.path.join(freq_dir, f"*{suffix_kw}*image*.fits"))
                        candidates = [f for f in raw_candidates
                                      if "pbcorr" not in os.path.basename(f)
                                      and "dewarped" not in os.path.basename(f)]
                else:
                    # For raw: exclude pbcorr and dewarped
                    candidates = [f for f in candidates
                                  if "pbcorr" not in os.path.basename(f)
                                  and "dewarped" not in os.path.basename(f)]
                # Taper filter
                if taper_kw == 'NoTaper':
                    candidates = [f for f in candidates if 'NoTaper' in os.path.basename(f)]
                else:
                    candidates = [f for f in candidates if 'NoTaper' not in os.path.basename(f)]

                # Robust filter: "Robust-0-" must not match "Robust-0.75"
                if suffix_kw == 'Robust-0-':
                    candidates = [f for f in candidates
                                  if 'Robust-0.75' not in os.path.basename(f)]

                if candidates:
                    # For 10min: add ALL interval images (not just the first)
                    if cat == '10min':
                        for c in sorted(candidates):
                            img_list.append(c)
                            weights.append(row['weight'])
                    else:
                        img_list.append(candidates[0])
                        weights.append(row['weight'])
                else:
                    lacking.append(f"{int(row['freq'])}MHz")

            taper_str = "Taper" if taper_kw != 'NoTaper' else "NoTaper"
            robust_str = robust_label
            have = [sb for sb in band_sbs if sb not in lacking]
            gaps = phase1_exclusions.wideband_gaps(b_name, have)
            if gaps:
                not_formed(b_name, f"{pol} {cat} {taper_str} {robust_str}", f"no image from member(s) {' '.join(gaps)}")
                continue
            left_out = phase1_exclusions.wideband_left_out(b_name, have)
            if not img_list:
                continue

            if cat == '10min':
                # The 10-minute images are matched by TIME to the canonical slots of the run's LST hour (exclusions.
                # slots_of_paths: slot k of six equal windows from LST hh:00 on the run's date; an image belongs to it
                # when the interval midpoint in its name is inside window k), never by their position in each member's
                # list: t<k> is slot k, the same window on every night, in I, V and every band, whichever members are
                # present; a slot this band cannot form leaves t<k> unused here and renumbers nothing. A slot is stacked
                # only from an image of every required member in it, 18 MHz excepted (the carve-out); two images of one
                # member in one slot are both refused (a slot collision, which leaves the member without that slot), and
                # an image in no slot is recorded (its mid-time and why). Every image's slot, or why none, and its interval
                # length go to the slot record (QA/tenmin_slots.csv)
                w_of = dict(zip(img_list, weights))
                sb_of = {f: os.path.relpath(f, run_dir).split(os.sep)[0] for f in img_list}
                by_k, centers, outside = phase1_exclusions.slots_of_paths(img_list, run_lst, run_date, sb_of.get)
                product = f"{pol} {cat} {taper_str} {robust_str}"
                TENMIN_SLOTS.extend(phase1_exclusions.slot_record_rows(b_name, product, by_k, outside, sb_of.get))
                for f, why in outside:
                    not_formed(b_name, f, f"{product}: in no 10-minute slot, not stacked: {why}")
                for k in sorted(by_k):
                    int_imgs = by_k[k]
                    int_key = f"t{k:04d}"
                    when = phase1_exclusions.utc_label(centers[k])
                    int_members = [sb_of[f] for f in int_imgs]       # one image per member (slots_of_paths)
                    gaps = phase1_exclusions.wideband_gaps(b_name, int_members)
                    if gaps:
                        not_formed(b_name, f"{product} {int_key}",
                                   f"no interval {int_key} ({when}) image from member(s) {' '.join(gaps)}")
                        continue
                    int_left_out = phase1_exclusions.wideband_left_out(b_name, int_members)
                    out_name = f"Wideband_{b_name}_{pol}_{cat}_{taper_str}_{robust_str}_{int_key}.fits"
                    out_path = os.path.join(wb_dir, out_name)
                    history = (f"Wideband Stack: {band_label(b_name, f_min, f_max, int_members, int_left_out)}, "
                               f"{pol} {cat} {taper_str} {robust_str} {int_key} (slot {k} of LST {run_lst} on "
                               f"{run_date}, centered {when})")
                    if _stack_images(int_imgs, [w_of[f] for f in int_imgs], out_path,
                                     history_of(history, int_left_out),
                                     center_freq_hz=(center_hz(int_members) if int_left_out else band_center_hz)):
                        logger.info(f"  Stacked: {out_name} ({len(int_imgs)} images)")
                        wideband_files[(b_name, pol, cat, taper_str, robust_str, int_key)] = out_path
                        if int_left_out:
                            carved(b_name, f"{product} {int_key}")
                    else:
                        not_formed(b_name, f"{product} {int_key}", STACK_FAILED)
            else:
                out_name = f"Wideband_{b_name}_{pol}_{cat}_{taper_str}_{robust_str}.fits"
                out_path = os.path.join(wb_dir, out_name)
                history = (f"Wideband Stack: {band_label(b_name, f_min, f_max, have, left_out)}, "
                           f"{pol} {cat} {taper_str} {robust_str}")
                if _stack_images(img_list, weights, out_path, history_of(history, left_out),
                                 center_freq_hz=center_hz(have) if left_out else band_center_hz):
                    logger.info(f"  Stacked: {out_name} ({len(img_list)} images)")
                    wideband_files[(b_name, pol, cat, taper_str, robust_str)] = out_path
                    if left_out:
                        carved(b_name, f"{pol} {cat} {taper_str} {robust_str}")
                else:
                    not_formed(b_name, f"{pol} {cat} {taper_str} {robust_str}", STACK_FAILED)

        # B) Science products (dewarped, not PB-corrected)
        for pol, cat, taper_kw, suffix_kw, file_ext, is_raw, robust_label in science_targets:
            img_list = []
            weights = []
            lacking = []      # members without this product's image: the product is not formed

            for _, row in subset.iterrows():
                freq_dir = os.path.join(run_dir, f"{int(row['freq'])}MHz", pol, cat)
                if not os.path.isdir(freq_dir):
                    lacking.append(f"{int(row['freq'])}MHz")
                    continue

                candidates = glob.glob(os.path.join(freq_dir, f"*{suffix_kw}*{file_ext}"))
                # Exclude pbcorr and double-dewarped
                candidates = [f for f in candidates
                              if "pbcorr" not in os.path.basename(f)
                              and "_dewarped_dewarped" not in os.path.basename(f)]
                # Fallback: if no dewarped images, use raw (non-dewarped, non-pbcorr)
                if not candidates:
                    raw_candidates = glob.glob(os.path.join(freq_dir, f"*{suffix_kw}*image*.fits"))
                    candidates = [f for f in raw_candidates
                                  if "pbcorr" not in os.path.basename(f)
                                  and "dewarped" not in os.path.basename(f)]
                # Taper filter
                if taper_kw == 'NoTaper':
                    candidates = [f for f in candidates if 'NoTaper' in os.path.basename(f)]
                else:
                    candidates = [f for f in candidates if 'NoTaper' not in os.path.basename(f)]

                if suffix_kw == 'Robust-0-':
                    candidates = [f for f in candidates
                                  if 'Robust-0.75' not in os.path.basename(f)]
                elif suffix_kw == 'Robust-0.75-':
                    candidates = [f for f in candidates
                                  if 'Robust-0.75' in os.path.basename(f)]

                if candidates:
                    img_list.append(candidates[0])
                    weights.append(row['weight'])
                else:
                    lacking.append(f"{int(row['freq'])}MHz")

            taper_str = "Taper" if taper_kw != 'NoTaper' else "NoTaper"
            robust_str = robust_label
            have = [sb for sb in band_sbs if sb not in lacking]
            gaps = phase1_exclusions.wideband_gaps(b_name, have)
            if gaps:
                not_formed(b_name, f"{pol} {cat} {taper_str} {robust_str}", f"no image from member(s) {' '.join(gaps)}")
                continue
            left_out = phase1_exclusions.wideband_left_out(b_name, have)
            if not img_list:
                continue
            out_name = f"Wideband_{b_name}_{pol}_{cat}_{taper_str}_{robust_str}.fits"
            out_path = os.path.join(wb_dir, out_name)

            history = (f"Wideband Stack: {band_label(b_name, f_min, f_max, have, left_out)}, "
                       f"{pol} {cat} {taper_str} {robust_str}")
            if _stack_images(img_list, weights, out_path, history_of(history, left_out),
                             center_freq_hz=center_hz(have) if left_out else band_center_hz):
                logger.info(f"  Stacked: {out_name} ({len(img_list)} images)")
                wideband_files[(b_name, pol, cat, taper_str, robust_str)] = out_path
                if left_out:
                    carved(b_name, f"{pol} {cat} {taper_str} {robust_str}")
            else:
                not_formed(b_name, f"{pol} {cat} {taper_str} {robust_str}", STACK_FAILED)

    # ----------------------------------------------------------------
    # 3b. Full-band co-adds (all subbands, inverse-variance weighted)
    # ----------------------------------------------------------------
    # Products requested:
    #   V  Robust 0,      Taper,   dewarped  (deep)
    #   I  Robust 0,      Taper,   dewarped  (deep)
    #   I  Robust -0.75,  Taper,   dewarped  (deep)
    #   I  Robust 0,      NoTaper, dewarped  (deep)
    #   I  Robust -0.75,  NoTaper, dewarped  (deep)
    fullband_targets = [
        # (pol, taper_kw, suffix_kw,       file_ext,          robust_label)
        ('V', 'Taper',   'Robust-0-',      '_dewarped.fits',  'Robust-0'),
        ('I', 'Taper',   'Robust-0-',      '_dewarped.fits',  'Robust-0'),
        ('I', 'Taper',   'Robust-0.75-',   '_dewarped.fits',  'Robust-0.75'),
        ('I', 'NoTaper', 'Robust-0-',      '_dewarped.fits',  'Robust-0'),
        ('I', 'NoTaper', 'Robust-0.75-',   '_dewarped.fits',  'Robust-0.75'),
    ]

    # Full: every member of the three bands (exclusions.wideband_members('Full')), never a subset; 18 MHz excepted (the
    # carve-out: Full forms from the other 14)
    full_gaps = phase1_exclusions.wideband_gaps('Full', weighted)
    if full_gaps:
        not_formed('Full', 'every product', gaps_reason(full_gaps))
        fullband_targets = []
    else:
        df_full = members_of(df_noise, 'Full')
        full_sbs = [f"{int(f)}MHz" for f in df_full['freq']]     # every required member; 18 MHz when it has a weight
        full_center_hz = _weighted_center_freq_hz(
            df_full['freq'].tolist(), df_full['weight'].tolist())
        full_f_min = int(df_full['freq'].min())
        full_f_max = int(df_full['freq'].max())
        logger.info(f"--- Stacking Full-band ({full_f_min}-{full_f_max} MHz, "
                    f"{len(df_full)} sub-bands, center {full_center_hz/1e6:.1f} MHz) ---")

    for pol, taper_kw, suffix_kw, file_ext, robust_label in fullband_targets:
        img_list = []
        weights = []
        lacking = []      # members without this product's image: the product is not formed

        for _, row in df_full.iterrows():
            freq_dir = os.path.join(run_dir, f"{int(row['freq'])}MHz", pol, "deep")
            if not os.path.isdir(freq_dir):
                lacking.append(f"{int(row['freq'])}MHz")
                continue

            candidates = glob.glob(os.path.join(freq_dir, f"*{suffix_kw}*{file_ext}"))
            candidates = [f for f in candidates
                          if "pbcorr" not in os.path.basename(f)
                          and "_dewarped_dewarped" not in os.path.basename(f)]
            # Fallback to non-dewarped
            if not candidates:
                raw_candidates = glob.glob(os.path.join(freq_dir, f"*{suffix_kw}*image*.fits"))
                candidates = [f for f in raw_candidates
                              if "pbcorr" not in os.path.basename(f)
                              and "dewarped" not in os.path.basename(f)]
            # Taper filter
            if taper_kw == 'NoTaper':
                candidates = [f for f in candidates if 'NoTaper' in os.path.basename(f)]
            else:
                candidates = [f for f in candidates if 'NoTaper' not in os.path.basename(f)]
            # Robust filter
            if suffix_kw == 'Robust-0-':
                candidates = [f for f in candidates
                              if 'Robust-0.75' not in os.path.basename(f)]
            elif suffix_kw == 'Robust-0.75-':
                candidates = [f for f in candidates
                              if 'Robust-0.75' in os.path.basename(f)]

            if candidates:
                img_list.append(candidates[0])
                weights.append(row['weight'])
            else:
                lacking.append(f"{int(row['freq'])}MHz")

        taper_str = "Taper" if taper_kw != 'NoTaper' else "NoTaper"
        have = [sb for sb in full_sbs if sb not in lacking]
        gaps = phase1_exclusions.wideband_gaps('Full', have)
        if gaps:
            not_formed('Full', f"{pol} deep {taper_str} {robust_label}", f"no image from member(s) {' '.join(gaps)}")
            continue
        left_out = phase1_exclusions.wideband_left_out('Full', have)
        if not img_list:
            continue
        out_name = f"Wideband_Full_{pol}_deep_{taper_str}_{robust_label}.fits"
        out_path = os.path.join(wb_dir, out_name)
        history = (f"Wideband Stack: {band_label('Full', full_f_min, full_f_max, have, left_out)}, "
                   f"{pol} deep {taper_str} {robust_label}")
        if _stack_images(img_list, weights, out_path, history_of(history, left_out),
                         center_freq_hz=center_hz(have) if left_out else full_center_hz):
            logger.info(f"  Stacked: {out_name} ({len(img_list)} images)")
            wideband_files[('Full', pol, 'deep', taper_str, robust_label)] = out_path
            if left_out:
                carved('Full', f"{pol} deep {taper_str} {robust_label}")
        else:
            not_formed('Full', f"{pol} deep {taper_str} {robust_label}", STACK_FAILED)

    phase1_exclusions.write_wideband_not_formed(not_formed_csv, WIDEBAND_NOT_FORMED)
    phase1_exclusions.write_wideband_not_formed(carveout_csv, WIDEBAND_CARVEOUT)
    phase1_exclusions.write_tenmin_slots(slots_csv, TENMIN_SLOTS)
    logger.info(f"Wideband products not formed: {len(WIDEBAND_NOT_FORMED)}; recorded in {not_formed_csv}. Formed without "
                f"18 MHz (carve-out): {len(WIDEBAND_CARVEOUT)}; recorded in {carveout_csv}. 10-minute slots of "
                f"{len(TENMIN_SLOTS)} image(s) recorded in {slots_csv}")

    # ----------------------------------------------------------------
    # 4. 3-Color PNGs for dewarped science images
    # ----------------------------------------------------------------
    logger.info("Generating 3-color PNGs...")

    # A) Taper Robust -0.75 (dewarped, not pbcorr)
    r_taper = wideband_files.get(('Red',   'I', 'deep', 'Taper', 'Robust-0.75'))
    g_taper = wideband_files.get(('Green', 'I', 'deep', 'Taper', 'Robust-0.75'))
    b_taper = wideband_files.get(('Blue',  'I', 'deep', 'Taper', 'Robust-0.75'))

    if any(p is not None for p in [r_taper, g_taper, b_taper]):
        png_path = os.path.join(wb_dir, "Wideband_I_deep_Taper_Robust-0.75_3color.png")
        _make_3color_png(r_taper, g_taper, b_taper, png_path,
                         title="Wideband Stokes I \u2014 Taper Robust-0.75")

    # B) NoTaper mixed robust weighting:
    #    Red (18-41 MHz): Robust -0.75 (higher resolution where beam is largest)
    #    Green (41-64 MHz): Robust 0
    #    Blue (64-85 MHz): Robust 0
    r_mixed = wideband_files.get(('Red',   'I', 'deep', 'NoTaper', 'Robust-0.75'))
    g_mixed = wideband_files.get(('Green', 'I', 'deep', 'NoTaper', 'Robust-0'))
    b_mixed = wideband_files.get(('Blue',  'I', 'deep', 'NoTaper', 'Robust-0'))

    if any(p is not None for p in [r_mixed, g_mixed, b_mixed]):
        png_path = os.path.join(wb_dir, "Wideband_I_deep_NoTaper_mixed_3color.png")
        _make_3color_png(r_mixed, g_mixed, b_mixed, png_path,
                         title="Wideband Stokes I \u2014 Red:Robust-0.75 Green/Blue:Robust-0")

    # C) Uniform robust weighting versions
    for robust_str in ['Robust-0', 'Robust-0.75']:
        r_path = wideband_files.get(('Red',   'I', 'deep', 'NoTaper', robust_str))
        g_path = wideband_files.get(('Green', 'I', 'deep', 'NoTaper', robust_str))
        b_path = wideband_files.get(('Blue',  'I', 'deep', 'NoTaper', robust_str))

        if any(p is not None for p in [r_path, g_path, b_path]):
            png_name = f"Wideband_I_deep_NoTaper_{robust_str}_3color.png"
            png_path = os.path.join(wb_dir, png_name)
            _make_3color_png(r_path, g_path, b_path, png_path,
                             title=f"Wideband Stokes I \u2014 NoTaper {robust_str}")

    # ----------------------------------------------------------------
    # 5. Wideband Transient Search
    # ----------------------------------------------------------------
    if trans_tools and catalog_path:
        det_dir = os.path.join(run_dir, "detections", "wideband")
        os.makedirs(det_dir, exist_ok=True)

        for b_name in bands:
            # --- Stokes V: no subtraction, search deep + 10min ---
            # Use wideband I deep (Taper, Briggs 0) for bright-source masking
            wb_i_deep = wideband_files.get((b_name, 'I', 'deep', 'Taper', 'Robust-0'))

            # V deep
            wb_v_deep = wideband_files.get((b_name, 'V', 'deep', 'Taper', 'Robust-0'))
            if wb_v_deep:
                logger.info(f"  Transient search: Wideband {b_name} V deep...")
                try:
                    results = trans_tools.run_test(
                        None, wb_v_deep, wb_i_deep, catalog_path,
                        output_dir=det_dir, mode='V'
                    )
                    logger.info(f"    -> {len(results)} candidate(s)")
                    for r in results:
                        logger.info(f"      {r['match_info']}: SNR={r['snr']:.1f} "
                                    f"Flux={r['flux']:.3f} Jy El={r['el']:.1f}")
                except Exception as e:
                    logger.error(f"  Wideband V transient search failed ({b_name} deep): {e}")

            # V 10min  search each interval individually
            v_10min_keys = [k for k in wideband_files
                           if len(k) >= 6 and k[0] == b_name and k[1] == 'V'
                           and k[2] == '10min']
            for k in sorted(v_10min_keys):
                wb_v_10 = wideband_files[k]
                int_tag = k[5] if len(k) > 5 else ''
                logger.info(f"  Transient search: Wideband {b_name} V 10min {int_tag}...")
                try:
                    results = trans_tools.run_test(
                        None, wb_v_10, wb_i_deep, catalog_path,
                        output_dir=det_dir, mode='V'
                    )
                    logger.info(f"    -> {len(results)} candidate(s)")
                    for r in results:
                        logger.info(f"      {r['match_info']}: SNR={r['snr']:.1f} "
                                    f"Flux={r['flux']:.3f} Jy El={r['el']:.1f}")
                except Exception as e:
                    logger.error(f"  Wideband V transient search failed ({b_name} 10min {int_tag}): {e}")

            # --- Stokes I: subtract deep from each 10min interval ---
            wb_i_deep_ref = wideband_files.get((b_name, 'I', 'deep', 'Taper', 'Robust-0'))
            i_10min_keys = [k for k in wideband_files
                           if len(k) >= 6 and k[0] == b_name and k[1] == 'I'
                           and k[2] == '10min']
            for k in sorted(i_10min_keys):
                wb_i_10 = wideband_files[k]
                int_tag = k[5] if len(k) > 5 else ''
                if wb_i_deep_ref:
                    logger.info(f"  Transient search: Wideband {b_name} I (10min - deep) {int_tag}...")
                    try:
                        results = trans_tools.run_test(
                            wb_i_deep_ref, wb_i_10, wb_i_deep_ref, catalog_path,
                            output_dir=det_dir, mode='I'
                        )
                        logger.info(f"    -> {len(results)} candidate(s)")
                        for r in results:
                            logger.info(f"      {r['match_info']}: SNR={r['snr']:.1f} "
                                        f"Flux={r['flux']:.3f} Jy El={r['el']:.1f}")
                    except Exception as e:
                        logger.error(f"  Wideband I transient search failed ({b_name} {int_tag}): {e}")
    else:
        if not trans_tools:
            logger.warning("transient_search module not available  skipping wideband transient search.")
        if not catalog_path:
            logger.info("No catalog specified  skipping wideband transient search.")


# --- STEP 2: FLUX CHECK ---
def run_flux_check(run_dir, refused=None):
    logger.info("Running Flux Check (Lustre)...")
    if refused is None:
        refused = refused_subbands(run_dir)
    try:
        flux_check_cutout.run_flux_check(run_dir, exclude_subbands=refused)
        qa_dir = os.path.join(run_dir, "QA")
        # Only attach the diagnostic PNG, not the CSV
        diag_png = os.path.join(qa_dir, "flux_check_diagnostic.png")
        if os.path.exists(diag_png):
            ATTACHMENT_FILES.append(diag_png)
    except Exception as e:
        logger.error(f"Flux check failed: {e}")


# --- STEP 2b: WIDEBAND TARGET PHOTOMETRY ---
def run_wideband_target_photometry(run_dir, target_files):
    """Run target photometry on wideband stacked images.

    For each wideband band (Red/Green/Blue/Full), create a temporary directory
    structure that cutout.find_all_images() expects (I/deep/, V/deep/, I/10min/,
    V/10min/) using symlinks to the actual wideband FITS files, then call
    cutout.process_target() for each target.
    """
    if cutout is None:
        logger.warning("cutout module not available  skipping wideband target photometry.")
        return
    if not target_files:
        logger.info("No target files specified  skipping wideband target photometry.")
        return

    logger.info("--- Wideband Target Photometry ---")
    wb_dir = os.path.join(run_dir, "Wideband")
    if not os.path.isdir(wb_dir):
        logger.warning("No Wideband directory found  skipping wideband target photometry.")
        return

    # Band definitions: name -> freq label for archiving
    band_defs = {
        'Red': '18_41MHz',
        'Green': '41_64MHz',
        'Blue': '64_85MHz',
        'Full': '18_85MHz',
    }

    import tempfile

    for band_name, freq_label in band_defs.items():
        # Find wideband images for this band
        # Deep I: prefer Taper Robust-0.75, fall back to Robust-0
        i_deep_075 = os.path.join(wb_dir, f"Wideband_{band_name}_I_deep_Taper_Robust-0.75.fits")
        i_deep_0 = os.path.join(wb_dir, f"Wideband_{band_name}_I_deep_Taper_Robust-0.fits")
        i_deep = i_deep_075 if os.path.exists(i_deep_075) else (
            i_deep_0 if os.path.exists(i_deep_0) else None)

        v_deep = os.path.join(wb_dir, f"Wideband_{band_name}_V_deep_Taper_Robust-0.fits")
        if not os.path.exists(v_deep):
            v_deep = None

        if i_deep is None or v_deep is None:
            logger.info(f"  Skipping {band_name}: missing deep I or V image")
            continue

        logger.info(f"  Processing {band_name} ({freq_label}):")
        logger.info(f"    I deep: {os.path.basename(i_deep)}")
        logger.info(f"    V deep: {os.path.basename(v_deep)}")

        # Create temporary directory structure for cutout.find_all_images()
        tmp_dir = os.path.join(wb_dir, f"_tmp_{band_name}")
        for subdir in ['I/deep', 'V/deep', 'I/10min', 'V/10min']:
            os.makedirs(os.path.join(tmp_dir, subdir), exist_ok=True)

        # Symlink deep images with filenames that exactly match cutout's patterns.
        # cutout._find_best_image searches for:
        #   I deep: *I-Deep-Taper-Robust-0.75* or *I-Deep-Taper-Robust-0*
        #   V deep: *V-Taper-Deep*
        # The new "raw" fallback also catches *pattern*.fits without pbcorr/dewarped.
        robust_tag = "Robust-0.75" if "Robust-0.75" in os.path.basename(i_deep) else "Robust-0"
        i_link_name = f"Wideband_{band_name}_I-Deep-Taper-{robust_tag}.fits"
        v_link_name = f"Wideband_{band_name}_V-Taper-Deep-{robust_tag}.fits"

        i_link = os.path.join(tmp_dir, "I", "deep", i_link_name)
        v_link = os.path.join(tmp_dir, "V", "deep", v_link_name)
        for link, target in [(i_link, i_deep), (v_link, v_deep)]:
            if os.path.islink(link) or os.path.exists(link):
                os.remove(link)
            os.symlink(os.path.abspath(target), link)

        # Symlink 10min interval images if they exist
        # cutout looks for *10min* in I/10min/ and V/10min/
        for stokes in ['I', 'V']:
            pat = os.path.join(wb_dir,
                               f"Wideband_{band_name}_{stokes}_10min_Taper_Robust-0_t*.fits")
            for snap in sorted(glob.glob(pat)):
                # Keep original name  it contains "10min" which is enough
                link = os.path.join(tmp_dir, stokes, "10min", os.path.basename(snap))
                if os.path.islink(link) or os.path.exists(link):
                    os.remove(link)
                os.symlink(os.path.abspath(snap), link)

        # Output directories
        wb_samples = os.path.join(run_dir, "Wideband", "samples")
        wb_detects = os.path.join(run_dir, "Wideband", "detections")
        os.makedirs(wb_samples, exist_ok=True)
        os.makedirs(wb_detects, exist_ok=True)

        # Process each target file
        for t_file in target_files:
            if not os.path.exists(t_file):
                logger.warning(f"    Target file not found: {t_file}")
                continue
            try:
                s_name = os.path.splitext(os.path.basename(t_file))[0]
                targets = cutout.load_targets(t_file)
                logger.info(f"    {s_name}: {len(targets)} targets")
                for nm, crd, det_stokes, confusing_sources in targets:
                    try:
                        cutout.process_target(
                            tmp_dir, nm, crd, s_name,
                            wb_samples, wb_detects,
                            detection_stokes=det_stokes,
                            confusing_sources=confusing_sources
                        )
                    except Exception as e:
                        logger.error(f"    Target '{nm}' failed for {band_name}: {e}")
            except Exception as e:
                logger.error(f"    Failed to process {t_file} for {band_name}: {e}")

        # Clean up temp dir
        try:
            shutil.rmtree(tmp_dir)
        except Exception:
            pass

    logger.info("Wideband target photometry complete.")


# --- STEP 2c: ARCHIVE WIDEBAND PRODUCTS ---
def archive_wideband_products(run_dir):
    """Archive wideband samples, detections, and transients to both:

    1. Run-local: run_dir/{band_freq}/samples/ and run_dir/{band_freq}/detections/
       Parallel to per-subband dirs like run_dir/55MHz/
    2. Centralized: /lustre/gh/main/samples/ and /lustre/gh/main/detections/
       With {band_freq} replacing the subband tag.
    """
    LUSTRE_ARCHIVE_DIR = _lustre_archive_dir()

    logger.info("--- Archiving Wideband Products ---")
    wb_dir = os.path.join(run_dir, "Wideband")
    if not os.path.isdir(wb_dir):
        logger.warning("No Wideband directory  skipping archive.")
        return

    band_defs = {
        'Red': '18_41MHz',
        'Green': '41_64MHz',
        'Blue': '64_85MHz',
        'Full': '18_85MHz',
    }

    # --- Run-local archive ---
    # Create run_dir/{band_freq}/ directories parallel to subband dirs
    for band_name, freq_label in band_defs.items():
        band_dir = os.path.join(run_dir, freq_label)
        os.makedirs(band_dir, exist_ok=True)

        # Copy wideband FITS images for this band
        for f in glob.glob(os.path.join(wb_dir, f"Wideband_{band_name}_*.fits")):
            dest = os.path.join(band_dir, os.path.basename(f))
            if not os.path.exists(dest):
                shutil.copy2(f, dest)

    # Copy samples and detections to run-local band dirs
    wb_samples = os.path.join(wb_dir, "samples")
    wb_detects = os.path.join(wb_dir, "detections")

    if os.path.isdir(wb_samples):
        for sample_dir in glob.glob(os.path.join(wb_samples, "*")):
            if not os.path.isdir(sample_dir):
                continue
            sample_name = os.path.basename(sample_dir)
            for target_dir in glob.glob(os.path.join(sample_dir, "*")):
                if not os.path.isdir(target_dir):
                    continue
                target_name = os.path.basename(target_dir)
                for band_name, freq_label in band_defs.items():
                    band_target_dir = os.path.join(
                        run_dir, freq_label, "samples", sample_name, target_name)
                    # Check if any files match this band
                    band_files = []
                    for root, dirs, files in os.walk(target_dir):
                        for fn in files:
                            if band_name in fn:
                                band_files.append(os.path.join(root, fn))
                    if band_files:
                        os.makedirs(band_target_dir, exist_ok=True)
                        for f in band_files:
                            shutil.copy2(f, band_target_dir)
                    # Also copy photometry CSV (it spans all bands)
                    for csv_f in glob.glob(os.path.join(target_dir, "*.csv")):
                        os.makedirs(band_target_dir, exist_ok=True)
                        shutil.copy2(csv_f, band_target_dir)

    # Copy transient detections to run-local band dirs
    # Walk the wideband detections dir (from transient search)
    det_wb = os.path.join(run_dir, "detections", "wideband")
    for det_source in [wb_detects, det_wb]:
        if not os.path.isdir(det_source):
            continue
        for stokes in ['I', 'V']:
            trans_src = os.path.join(det_source, "transients", stokes)
            if not os.path.isdir(trans_src):
                continue
            for jdir in glob.glob(os.path.join(trans_src, "*")):
                if not os.path.isdir(jdir):
                    continue
                jname = os.path.basename(jdir)
                for band_name, freq_label in band_defs.items():
                    band_files = [f for f in os.listdir(jdir) if band_name in f]
                    if band_files:
                        dest = os.path.join(
                            run_dir, freq_label, "detections",
                            "transients", stokes, jname)
                        os.makedirs(dest, exist_ok=True)
                        for f in band_files:
                            shutil.copy2(os.path.join(jdir, f), dest)

        # Transient candidate CSVs
        for csv_f in glob.glob(os.path.join(det_source, "transients", "candidates_*.csv")):
            bn = os.path.basename(csv_f)
            for band_name, freq_label in band_defs.items():
                if band_name in bn:
                    dest_dir = os.path.join(
                        run_dir, freq_label, "detections", "transients")
                    os.makedirs(dest_dir, exist_ok=True)
                    shutil.copy2(csv_f, dest_dir)

        # Debug maps
        debug_src = os.path.join(det_source, "transients", "debug")
        if os.path.isdir(debug_src):
            for f in glob.glob(os.path.join(debug_src, "*")):
                bn = os.path.basename(f)
                for band_name, freq_label in band_defs.items():
                    if band_name in bn:
                        dest_dir = os.path.join(
                            run_dir, freq_label, "detections",
                            "transients", "debug")
                        os.makedirs(dest_dir, exist_ok=True)
                        shutil.copy2(f, dest_dir)

    logger.info("  Run-local wideband archive complete.")

    # --- Centralized archive (central_copies: the one naming of these copies, also used to find them again) ---
    for src, dest, _ in central_copies(wb_dir, det_wb, LUSTRE_ARCHIVE_DIR):
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        shutil.copy2(src, dest)
    lustre_samples_root = os.path.join(LUSTRE_ARCHIVE_DIR, "samples")
    lustre_det_root = os.path.join(LUSTRE_ARCHIVE_DIR, "detections")
    logger.info(f"  Centralized samples archived to {lustre_samples_root}")
    logger.info(f"  Centralized detections archived to {lustre_det_root}")


def central_copies(wb_dir, det_wb, archive_root):
    """The archive step's copies into the shared trees <archive_root>/samples and <archive_root>/detections, as [(source
    file, shared path, band)] in copy order, from an aggregation's Wideband/ (wb_dir: its samples/ and detections/) and
    detections/wideband (det_wb: its transient search). The one naming of those copies: the archive step copies by it, and
    an earlier aggregation's copies are listed by it (write_shared_candidates). Reads only the aggregation's own trees.
      samples:    <root>/samples/{sample}/{target}/{band folder}/{file}  (a file with the band's name, or a CSV), and
                  <root>/samples/{sample}/{band folder}/{file}  (a loose file at the sample level, every band folder)
      transients: <root>/detections/transients/{I,V}/{RA hour}/{J-name}/{band folder}/{file}  (a file with the band's name)
      targets:    <root>/detections/{sample}/{target}/{band folder}/{file}  (a file with the band's name, or a CSV)"""
    samples_root = os.path.join(archive_root, "samples")
    det_root = os.path.join(archive_root, "detections")
    wb_samples = os.path.join(wb_dir, "samples")
    wb_detects = os.path.join(wb_dir, "detections")
    out = []
    # Samples: /lustre/gh/main/samples/{sample}/{target}/{band_freq}/
    if os.path.isdir(wb_samples):
        for sample_dir in glob.glob(os.path.join(wb_samples, "*")):
            if not os.path.isdir(sample_dir):
                continue
            sample_name = os.path.basename(sample_dir)
            for target_dir in glob.glob(os.path.join(sample_dir, "*")):
                if not os.path.isdir(target_dir):
                    # Loose file at sample level
                    for band_name, freq_label in ARCHIVE_BANDS.items():
                        out.append((target_dir, os.path.join(samples_root, sample_name, freq_label,
                                                             os.path.basename(target_dir)), band_name))
                    continue
                target_name = os.path.basename(target_dir)
                for band_name, freq_label in ARCHIVE_BANDS.items():
                    dest_dir = os.path.join(samples_root, sample_name, target_name, freq_label)
                    for root, dirs, files in os.walk(target_dir):
                        for fn in files:
                            if band_name in fn or fn.endswith('.csv'):
                                out.append((os.path.join(root, fn), os.path.join(dest_dir, fn), band_name))

    # Detections: /lustre/gh/main/detections/transients/{I,V}/{RA_hour}/{J-name}/{band_freq}/
    for det_source in [wb_detects, det_wb]:
        if not os.path.isdir(det_source):
            continue
        for stokes in ['I', 'V']:
            trans_src = os.path.join(det_source, "transients", stokes)
            if not os.path.isdir(trans_src):
                continue
            for jdir in glob.glob(os.path.join(trans_src, "*")):
                if not os.path.isdir(jdir):
                    continue
                jname = os.path.basename(jdir)
                ra_hour = jname[1:3] if len(jname) >= 3 else "00"
                for band_name, freq_label in ARCHIVE_BANDS.items():
                    for f in [f for f in os.listdir(jdir) if band_name in f]:
                        out.append((os.path.join(jdir, f),
                                    os.path.join(det_root, "transients", stokes, ra_hour, jname, freq_label, f), band_name))

    # Target-based detections (sample_name/target_name from cutout detection copies)
    if os.path.isdir(wb_detects):
        for item in glob.glob(os.path.join(wb_detects, "*")):
            bn = os.path.basename(item)
            if bn in ('transients', 'SolarSystem', 'debug', 'wideband'):
                continue
            if os.path.isdir(item):
                for target_dir in glob.glob(os.path.join(item, "*")):
                    if not os.path.isdir(target_dir):
                        continue
                    target_name = os.path.basename(target_dir)
                    for band_name, freq_label in ARCHIVE_BANDS.items():
                        dest_dir = os.path.join(det_root, bn, target_name, freq_label)
                        for fn in os.listdir(target_dir):
                            if band_name in fn or fn.endswith('.csv'):
                                out.append((os.path.join(target_dir, fn), os.path.join(dest_dir, fn), band_name))
    return out


# --- STEP 3b: ARCHIVE PER-SUBBAND PRODUCTS TO RUN-LOCAL ---
# (Per-subband workers already archive to centralized. This adds samples/detections
#  to the run-local directory which was previously missing.)
def archive_subband_to_runlocal(run_dir):
    """Copy per-subband samples/ and detections/ from NVMe output into the
    run-local Lustre directory.  This is called from post_process_science
    because by this point all subband workers have completed and their
    products exist on Lustre in the centralized paths.

    The per-subband workers already write to:
      run_dir/{subband}/samples/  and run_dir/{subband}/detections/
    during their archive step (Step D in process_subband.py).
    If those dirs are missing, we can reconstruct from the centralized archive.
    """
    # Per-subband workers now copy samples/detections to run_dir/{subband}/
    # in their own archive step.  Nothing more to do here  this function
    # exists as a placeholder in case we discover gaps.
    pass


# --- STEP 4: GATHER DETECTIONS ---
def gather_detections(run_dir, refused=None):
    logger.info("Gathering Detections from nodes...")
    # a refused subband's detections are an earlier attempt's: left out (record_refused_subbands)
    if refused is None:
        refused = refused_subbands(run_dir)

    all_detection_rows = []  # For unified CSV output

    # --- A) Target photometry detections (per-subband + wideband) ---
    det_glob = os.path.join(run_dir, "*MHz", "detections", "*_photometry.csv")
    csvs = _drop_refused(glob.glob(det_glob), run_dir, refused)
    # Also check wideband samples and detections (multiple levels deep)
    csvs.extend(glob.glob(os.path.join(run_dir, "Wideband", "*_photometry.csv")))
    csvs.extend(glob.glob(os.path.join(
        run_dir, "Wideband", "samples", "*", "*", "*_photometry.csv")))
    csvs.extend(glob.glob(os.path.join(
        run_dir, "Wideband", "detections", "*", "*", "*_photometry.csv")))

    for csv_path in csvs:
        try:
            df = pd.read_csv(csv_path)
            if 'Detection' in df.columns and df['Detection'].any():
                det_rows = df[df['Detection'] == True]
                for _, row in det_rows.iterrows():
                    tgt = row.get('Target', 'Unknown')
                    freq = row.get('Freq_MHz', 0)
                    flux = row.get('I_Src_Jy', row.get('I_Flux_Jy', 0))
                    ra = row.get('RA_deg', 0)
                    dec = row.get('Dec_deg', 0)
                    snr = row.get('SNR', row.get('I_SNR', 0))
                    sample = os.path.splitext(os.path.basename(csv_path))[0].replace('_photometry', '')
                    EMAIL_REPORT_LINES.append(
                        f"DETECTED: {tgt} @ {freq}MHz ({flux:.3f} Jy, SNR={snr:.1f})")
                    all_detection_rows.append({
                        'type': sample, 'name': tgt,
                        'ra_deg': ra, 'dec_deg': dec,
                        'ra_hms': '', 'dec_dms': '',
                        'el_deg': '', 'flux_jy': flux,
                        'snr': snr, 'stokes': 'I',
                        'image': f"{freq}MHz"
                    })

                    # Try to find corresponding diagnostic PNG
                    base_csv = os.path.basename(csv_path)
                    png_name = base_csv.replace("_photometry.csv",
                                                f"_{row.get('Date', 'unk')}_Diagnostic.png")
                    png_path = os.path.join(os.path.dirname(csv_path), png_name)
                    if not os.path.exists(png_path):
                        png_path = csv_path.replace(".csv", ".png")
                    if os.path.exists(png_path):
                        ATTACHMENT_FILES.append(png_path)
        except Exception:
            pass

    # --- B) Transient detections (from candidate CSVs written by transient_search) ---
    # Collect all candidate CSVs from subbands and wideband
    trans_csvs = _drop_refused(sorted(glob.glob(os.path.join(
        run_dir, "*MHz", "detections", "transients", "candidates_*.csv"))), run_dir, refused)
    trans_csvs.extend(sorted(glob.glob(os.path.join(
        run_dir, "detections", "wideband", "transients", "candidates_*.csv"))))
    trans_csvs.extend(sorted(glob.glob(os.path.join(
        run_dir, "detections", "transients", "candidates_*.csv"))))

    # Group by image for structured reporting
    image_detections = {}  # image_name -> list of detection rows
    for csv_path in trans_csvs:
        try:
            df = pd.read_csv(csv_path)
            for _, row in df.iterrows():
                img = row.get('image', os.path.basename(csv_path))
                if img not in image_detections:
                    image_detections[img] = []
                image_detections[img].append(row.to_dict())
                all_detection_rows.append(row.to_dict())
        except Exception as e:
            logger.warning(f"Failed to read transient CSV {csv_path}: {e}")

    # Build structured report lines
    if image_detections:
        EMAIL_REPORT_LINES.append("")  # spacer
        EMAIL_REPORT_LINES.append("=== TRANSIENT SEARCH RESULTS ===")
        for img_name, dets in sorted(image_detections.items()):
            EMAIL_REPORT_LINES.append("")
            EMAIL_REPORT_LINES.append("-" * 124)
            EMAIL_REPORT_LINES.append(f"Image: {img_name} ({len(dets)} candidate(s))")
            EMAIL_REPORT_LINES.append(
                f"  {'Type':<35} {'Name':<15} {'RA (deg)':>9} {'Dec (deg)':>9} "
                f"{'RA (hms)':>14} {'Dec (dms)':>14} {'El':>5} {'Flux':>9} {'SNR':>6}")
            for d in dets:
                EMAIL_REPORT_LINES.append(
                    f"  {str(d.get('type','')):<35} {str(d.get('name','')):<15} "
                    f"{str(d.get('ra_deg','')):>9} {str(d.get('dec_deg','')):>9} "
                    f"{str(d.get('ra_hms','')):>14} {str(d.get('dec_dms','')):>14} "
                    f"{str(d.get('el_deg','')):>5} "
                    f"{str(d.get('flux_jy','')) + ' Jy':>9} {str(d.get('snr','')):>6}")

            # Attach first PNG from each transient candidate directory
            for d in dets[:3]:
                stk = d.get('stokes', 'V')
                # Look for cutout PNGs in the transient subdirectories
                for search_base in [
                    os.path.join(run_dir, "*MHz", "detections", "transients", stk, "*", "*.png"),
                    os.path.join(run_dir, "detections", "wideband", "transients", stk, "*", "*.png"),
                ]:
                    pngs = _drop_refused(sorted(glob.glob(search_base)), run_dir, refused)
                    for png in pngs:
                        if png not in ATTACHMENT_FILES and len(ATTACHMENT_FILES) < 20:
                            ATTACHMENT_FILES.append(png)
                            break
                    if len(ATTACHMENT_FILES) >= 20:
                        break

    # --- C) Solar system detections ---
    ss_dirs = _drop_refused(glob.glob(os.path.join(run_dir, "*MHz", "detections", "SolarSystem", "*")), run_dir, refused)
    ss_dirs.extend(glob.glob(os.path.join(run_dir, "detections", "SolarSystem", "*")))
    for ss_dir in ss_dirs:
        if os.path.isdir(ss_dir):
            body_name = os.path.basename(ss_dir)
            n_files = len(os.listdir(ss_dir))
            if n_files > 0:
                EMAIL_REPORT_LINES.append(f"SOLAR SYSTEM: {body_name} detected ({n_files} files)")

    # --- D) Write unified detection CSV ---
    if all_detection_rows:
        unified_csv = os.path.join(run_dir, "all_detections.csv")
        fieldnames = ['type', 'name', 'ra_deg', 'dec_deg', 'ra_hms', 'dec_dms',
                      'el_deg', 'flux_jy', 'snr', 'stokes', 'image']
        try:
            import csv as csv_mod
            with open(unified_csv, 'w', newline='') as f:
                writer = csv_mod.DictWriter(f, fieldnames=fieldnames, extrasaction='ignore')
                writer.writeheader()
                writer.writerows(all_detection_rows)
            logger.info(f"Wrote {len(all_detection_rows)} detections to {unified_csv}")
            ATTACHMENT_FILES.append(unified_csv)
        except Exception as e:
            logger.error(f"Failed to write unified detection CSV: {e}")


# --- STEP 4: EMAIL REPORT ---
def send_email_report(run_dir):
    # Try authenticated SMTP first, fall back to localhost
    creds = None
    if os.path.exists(SECRETS_FILE):
        try:
            with open(SECRETS_FILE) as f:
                creds = json.load(f)
        except Exception as e:
            logger.error(f"Failed to read secrets file: {e}")

    msg = MIMEMultipart()
    msg['From'] = creds['email'] if creds else "pipeline@astro.caltech.edu"
    msg['To'] = EMAIL_RECIPIENT
    msg['Subject'] = f"OVRO-LWA Results: {os.path.basename(run_dir)}"

    body = "<h3>Pipeline Run Completed</h3>"
    body += f"<p>Run Directory: {run_dir}</p>"

    # Add Thermal Noise Summary if available
    noise_csv = os.path.join(run_dir, "Wideband", "thermal_noise.csv")
    if os.path.exists(noise_csv):
        try:
            df = pd.read_csv(noise_csv)
            body += "<h4>Thermal Noise Profile</h4><ul>"
            body += f"<li>Median RMS: {df['rms'].median() * 1000:.1f} mJy</li>"
            body += f"<li>Min RMS: {df['rms'].min() * 1000:.1f} mJy "
            body += f"(@ {df.loc[df['rms'].idxmin()]['freq']:.0f} MHz)</li>"
            body += "</ul>"

            # Generate thermal noise vs frequency plot
            try:
                fig, ax = plt.subplots(figsize=(8, 4))
                ax.semilogy(df['freq'], df['rms'] * 1000, 'o-', color='#2196F3',
                            markersize=6, linewidth=1.5)
                ax.set_xlabel('Frequency (MHz)', fontsize=12)
                ax.set_ylabel('RMS Noise (mJy/beam)', fontsize=12)
                ax.set_title('Thermal Noise vs Frequency', fontsize=13)
                ax.grid(True, alpha=0.3)
                ax.set_xlim(15, 85)
                noise_png = os.path.join(run_dir, "Wideband", "thermal_noise.png")
                plt.tight_layout()
                plt.savefig(noise_png, dpi=120)
                plt.close()
                ATTACHMENT_FILES.append(noise_png)
            except Exception as e:
                logger.warning(f"Thermal noise plot failed: {e}")
        except Exception:
            pass

    if REFUSED_SUBBANDS:
        body += (f"<h4>Subbands refused by Phase 1 ({len(REFUSED_SUBBANDS)}; not used; QA/refused_subbands.csv)</h4><ul>"
                 + "".join(f"<li>{sb}: {REFUSED_SUBBANDS[sb]}</li>" for sb in sorted(REFUSED_SUBBANDS)) + "</ul>")
    if MISSING_SUBBANDS:
        body += (f"<h4>Subbands missing ({len(MISSING_SUBBANDS)}; no images and no refusal record; QA/missing_subbands.csv)"
                 "</h4><ul>" + "".join(f"<li>{sb}: blocks "
                                       f"{' '.join(sorted(bands_not_formed({sb: None}))) or 'no band alone'}</li>"
                                       for sb in sorted(MISSING_SUBBANDS, key=_sb_order)) + "</ul>")
    if WIDEBAND_NOT_FORMED:
        body += (f"<h4>Wideband products not formed ({len(WIDEBAND_NOT_FORMED)}; QA/wideband_not_formed.csv)</h4><ul>"
                 + "".join(f"<li>{b} {p}: {w}</li>" for b, p, w in WIDEBAND_NOT_FORMED) + "</ul>")
    if WIDEBAND_CARVEOUT:
        body += (f"<h4>Wideband products formed without 18 MHz ({len(WIDEBAND_CARVEOUT)}; carve-out, Gregg 2026-10-17; "
                 "QA/wideband_carveout.csv)</h4><ul>" + "".join(f"<li>{b} {p}</li>" for b, p, _ in WIDEBAND_CARVEOUT)
                 + "</ul>")

    body += "<h4>Detections</h4>"
    if EMAIL_REPORT_LINES:
        body += "<ul>" + "".join([f"<li>{l}</li>" for l in EMAIL_REPORT_LINES]) + "</ul>"
    else:
        body += "<p>No significant detections found.</p>"

    # Collect attachments with size limit
    total_size = 0
    final_atts = []
    unique_atts = list(set(ATTACHMENT_FILES))

    for f in unique_atts:
        if os.path.exists(f):
            s = os.path.getsize(f)
            if total_size + s < 24 * 1024 * 1024:
                total_size += s
                final_atts.append(f)

    if DEFER_EMAIL:
        write_deferred_email(run_dir, msg['Subject'], body, final_atts)
        return

    msg.attach(MIMEText(body, 'html'))

    for f in final_atts:
        with open(f, "rb") as att:
            part = MIMEBase("application", "octet-stream")
            part.set_payload(att.read())
        encoders.encode_base64(part)
        part.add_header("Content-Disposition", f"attachment; filename={os.path.basename(f)}")
        msg.attach(part)

    try:
        if creds:
            s = smtplib.SMTP(creds['server'], creds['port'])
            s.starttls()
            s.login(creds['email'], creds['password'])
        else:
            s = smtplib.SMTP('localhost')
        s.send_message(msg)
        s.quit()
        logger.info(f"Email sent successfully to {EMAIL_RECIPIENT}.")
    except Exception as e:
        logger.error(f"Email failed: {e}")


def write_deferred_email(run_dir, subject, body, attachments):
    """--defer_email: the report send_email_report would send (subject, HTML body, the attachment paths it would attach,
    recipient) as QA/DEFERRED_EMAIL_FILE, written atomically; nothing is sent. Returns its path."""
    path = os.path.join(run_dir, "QA", DEFERRED_EMAIL_FILE)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path + ".part", "w") as fh:
        json.dump({"subject": subject, "html": body, "attachments": list(attachments), "recipient": EMAIL_RECIPIENT,
                   "run_dir": run_dir, "written_utc": _utc_stamp(), "pid": os.getpid()}, fh, indent=1)
    os.replace(path + ".part", path)
    logger.info(f"Email deferred to the end of Phase 3 (--defer_email; nothing sent): {path}")
    return path


if __name__ == "__main__":
    from exopipe.common import phase_roots
    phase_roots.apply()   # the driver front end's roots and Phase 1 settings (EXOPIPE_*); unset: no change
    parser = argparse.ArgumentParser(description="OVRO-LWA Phase 2 Science Aggregation")
    parser.add_argument("--run_dir", required=True)
    parser.add_argument("--targets", nargs='+')
    parser.add_argument("--catalog")
    parser.add_argument("--defer_email", action="store_true",
                        help="send no email: write the report to QA/" + DEFERRED_EMAIL_FILE + " for the one email at the end "
                             "of Phase 3 (R-GREGG-20261112-ONE-EMAIL-AT-END-OF-PHASE3)")
    args = parser.parse_args()
    DEFER_EMAIL = args.defer_email

    os.makedirs(OUTPUT_CAT_DIR, exist_ok=True)

    # Set up persistent file logging (in addition to stdout ? Slurm log)
    log_file = os.path.join(args.run_dir, "post_process_science.log")
    try:
        fh = logging.FileHandler(log_file)
        fh.setFormatter(logging.Formatter('%(asctime)s - [SCIENCE] - %(levelname)s - %(message)s'))
        logger.addHandler(fh)
        logger.info(f"Logging to {log_file}")
    except Exception as e:
        logger.warning(f"Could not set up file logging: {e}")

    logger.info(f"Run directory: {args.run_dir}")
    logger.info(f"Targets: {args.targets}")
    logger.info(f"Catalog: {args.catalog}")

    # 0. An earlier aggregation's products are moved aside first: never reused, never deleted (the archived ones
    # quarantined with a sha256 manifest). Refused subbands: the night record names each; none is used below. When every
    # subband was refused there is nothing to aggregate: the record and the email name them, and the job exits non-zero.
    # Missing subbands (no image, or a latest attempt that did not complete): named too; an earlier attempt's images and
    # detections there are not used either
    supersede_earlier_aggregation(args.run_dir)
    refused = record_refused_subbands(args.run_dir)
    stop_if_every_subband_refused(args.run_dir, refused)
    missing = record_missing_subbands(args.run_dir, refused)
    not_used = {**refused, **missing}

    # 1. Standard Flux Check
    run_flux_check(args.run_dir, not_used)

    # 2. Wideband Stacking & Transient Search
    run_wideband_stacking(args.run_dir, args.catalog, refused, missing)

    # 3. Wideband Solar System Photometry
    if solar_system_cutout is not None:
        try:
            solar_system_cutout.process_wideband_solar_system(args.run_dir, logger=logger)
        except Exception as e:
            logger.error(f"Wideband solar system photometry failed: {e}")
    else:
        logger.warning("solar_system_cutout not available  skipping wideband solar system.")

    # 3b. Wideband Target Photometry
    run_wideband_target_photometry(args.run_dir, args.targets)

    # 4. Archive wideband products to run-local and centralized paths; an earlier aggregation's archived product this one
    # did not form again is named in QA/wideband_not_formed.csv with its quarantined path
    archive_wideband_products(args.run_dir)
    record_superseded_not_formed(args.run_dir)

    # 5. Gather & Report
    gather_detections(args.run_dir, not_used)
    send_email_report(args.run_dir)
