"""Aggregator for the exopipe.common.exclusions capability (refactor step 3) — re-exports constituent modules."""
from exopipe.common.phase3_exclude import *  # noqa


# ---- 2026-09-05 (Gregg: 'the policy is to not form a wideband product with an excluded
# subband. Maintain that policy.' + dirty-level gate approved with R-REEXCLUDE-81-DIRTY-
# CORRUPT-APPROVED): the Phase-2 entry points for per-night subband exclusion.
def excluded_subbands_for_night(lst, date, subbands):
    """Subset of `subbands` (e.g. '73MHz') that data_decisions excludes for (lst, date).
    Delegates to the single data_decisions reader (coadd_full_pipeline.load_exclusions /
    is_excluded) so Phase 2 can never disagree with Phase 3."""
    from exopipe.phase3.lib.masters.coadd import load_exclusions, is_excluded
    excl = load_exclusions()
    return {sb for sb in subbands if is_excluded(lst, sb, date, excl)}


DIRTY_RMS_GATE_FACTOR = 5.0   # Gregg 2026-09-05: dirty rms > 5x the healthy baseline = corrupt


def dirty_rms_baseline():
    """{(lst, subband): healthy dirty rms in mJy} from exopipe/common/dirty_rms_baseline.csv
    (seeded 2026-09-05 from the 2026-08-30 audit's HEALTHY-BASELINE rows; 11h/12h/23h)."""
    import csv, os
    p = os.path.join(os.path.dirname(__file__), 'dirty_rms_baseline.csv')
    out = {}
    if os.path.exists(p):
        for r in csv.DictReader(open(p)):
            out[(r['lst'], r['subband'])] = float(r['healthy_dirty_rms_mjy'])
    return out


def dirty_central_rms_mjy(fits_path):
    """Central-quarter, 3-sigma-clipped rms of an image in mJy (the audit's statistic)."""
    import numpy as np
    from astropy.io import fits
    d = np.squeeze(fits.getdata(fits_path)).astype(float)
    n = d.shape[0]
    c = d[n // 4:3 * n // 4, n // 4:3 * n // 4]
    c = c[np.isfinite(c)]
    if c.size == 0:
        return float('nan')
    for _ in range(3):
        m, s = np.median(c), np.std(c)
        c = c[np.abs(c - m) < 3 * s]
    return float(np.std(c)) * 1e3


def dirty_gated_subbands(lst, subband_dirs, factor=DIRTY_RMS_GATE_FACTOR):
    """{subband: (rms_mjy, baseline_mjy)} for subbands whose Taper Robust-0.75 Stokes I
    DIRTY image has central rms > factor x the (lst, subband) healthy baseline.
    subband_dirs = {subband: phase1_subband_dir}. Subbands without a baseline entry or
    without an archived dirty image are NOT gated (logged by the caller)."""
    import glob
    base = dirty_rms_baseline()
    out = {}
    for sb, d in subband_dirs.items():
        b = base.get((lst, sb))
        if not b:
            continue
        g = [p for p in glob.glob(f'{d}/I/deep/{sb}-I-Deep-Taper-Robust-0.75-dirty-*.fits')
             if 'pbcorr' not in p]
        if not g:
            continue
        rms = dirty_central_rms_mjy(g[0])
        if rms == rms and rms > factor * b:
            out[sb] = (rms, b)
    return out


# ---- 2026-11-30: a subband (band-hour) that Phase 1 refused is never used beside its refusal: the refusal-record rule of
# closed PR #157 (branch rf/v2-hotbl-flag, 20247c2), ported to v2 (FINDING-20261130-V2-NO-SUBBAND-REFUSAL-RECORD-PHASE2-
# USES-EARLIER-ATTEMPT). A Phase 1 gate raises SubbandRefusal; process_subband.refuse_subband writes REFUSAL_RECORD
# in the subband's work and archive directories and the stage exits with REFUSED_EXIT_CODE. Images in the archive directory
# older than that record are from an earlier attempt: Phase 2's collector and Phase 1's science aggregation leave the
# subband out, with its reason (phase1_refusal).
REFUSAL_RECORD = 'REFUSED.json'
REFUSED_EXIT_CODE = 3
SUBBAND_IMAGE_DIRS = ('I/deep', 'V/deep', 'I/10min', 'V/10min')


class SubbandRefusal(RuntimeError):
    """A Phase 1 gate refused the subband: it is not imaged. str() is the reason; .step names the gate (a subclass sets it
    as a class attribute, or the raise passes step=). process_subband records every one (refuse_subband) and exits
    with REFUSED_EXIT_CODE; any other error stays a failure (exit 1, no record). A RuntimeError, so a caller that catches
    RuntimeError still catches it."""
    step = 'a Phase 1 gate'

    def __init__(self, reason, step=None):
        RuntimeError.__init__(self, reason)
        if step is not None:
            self.step = step


def write_refusal_record(dirs, record, name=None):
    """Write record (a dict) as REFUSAL_RECORD (or name: ATTEMPT_RECORD, COMPLETED_RECORD) in each directory of dirs, made
    when missing; each write is atomic (<path>.part, then os.replace), so a reader never sees half a record. Returns
    ({dir: path written}, {dir: error}): a directory that cannot be written is reported, never raised, so the caller's
    refusal stands either way."""
    import json, os
    written, failed = {}, {}
    for d in dirs:
        try:
            os.makedirs(d, exist_ok=True)
            path = os.path.join(d, name or REFUSAL_RECORD)
            with open(path + '.part', 'w') as fh:
                json.dump(record, fh, indent=1, sort_keys=True)
                fh.write('\n')
            os.replace(path + '.part', path)
            written[d] = path
        except Exception as e:
            failed[d] = f'{type(e).__name__}: {e}'
    return written, failed


def refusal_kind(exc=None):
    """('gate', None) for a gate's decision: no exception, or a SubbandRefusal raised on its own; ('error', traceback text)
    for an unexpected exception that refused the subband: any other exception, or a SubbandRefusal raised from one (its
    __cause__, e.g. "the hot-baseline step failed: ..."). Both refuse alike (REFUSED_EXIT_CODE; the subband is never used);
    the record's 'kind' tells them apart."""
    if exc is None or (isinstance(exc, SubbandRefusal) and exc.__cause__ is None):
        return 'gate', None
    import traceback
    return 'error', ''.join(traceback.format_exception(type(exc), exc, exc.__traceback__))


PREVIOUS_FIELDS = ('status', 'stage', 'step', 'kind', 'reason', 'time_utc', 'run_label', 'host', 'slurm_job_id')


def previous_refusal(dirs):
    """The refusal record a new one in dirs overwrites (the first of dirs holding a readable REFUSAL_RECORD), as its
    PREVIOUS_FIELDS and its own 'previous', or None: a science-only rerun's refusal keeps the original refusal's step, host
    and job id."""
    import json, os
    for d in dirs:
        try:
            with open(os.path.join(d, REFUSAL_RECORD)) as fh:
                rec = json.load(fh)
        except Exception:
            continue
        out = {k: rec.get(k) for k in PREVIOUS_FIELDS}
        if rec.get('previous'):
            out['previous'] = rec['previous']
        return out
    return None


def remove_refusal_record(d):
    """Remove directory d's REFUSAL_RECORD; returns its path when there was one, else None (an error removing it raises)."""
    import os
    path = os.path.join(d, REFUSAL_RECORD)
    if not os.path.lexists(path):
        return None
    os.remove(path)
    return path


def phase1_refusal(sb_dir):
    """Why a Phase 1 subband directory must not be used, or None: it holds REFUSAL_RECORD and no image (a FITS file in
    SUBBAND_IMAGE_DIRS) newer than that record, so any image there is from an earlier attempt. The reason names the gate,
    its reason and the record's UTC time; it has no comma or line break (it goes into CSV records)."""
    import glob, json, os
    rec_path = os.path.join(sb_dir, REFUSAL_RECORD)
    if not os.path.exists(rec_path):
        return None
    t_rec = os.path.getmtime(rec_path)
    imgs = [f for d in SUBBAND_IMAGE_DIRS for f in glob.glob(os.path.join(sb_dir, d, '*.fits'))]
    if any(os.path.getmtime(f) > t_rec for f in imgs):
        return None
    try:
        with open(rec_path) as fh:
            rec = json.load(fh)
        what = (f"{rec.get('step', 'unknown step')}: {rec.get('reason', 'no reason recorded')}; "
                f"recorded {rec.get('time_utc', 'at an unrecorded time')}")
    except Exception as e:
        what = f'its record is unreadable ({type(e).__name__})'
    tail = (f'{REFUSAL_RECORD} is newer than all {len(imgs)} of its images (an earlier attempt\'s)' if imgs
            else 'it has no image')
    out = f'Phase 1 refused it ({what}); {tail}'
    return ' '.join(out.replace(',', ';').split())


def phase1_refused_subbands(subband_dirs):
    """{subband: reason} for the subbands in {subband: Phase 1 directory} that phase1_refusal rejects."""
    out = {}
    for sb, d in subband_dirs.items():
        r = phase1_refusal(d)
        if r:
            out[sb] = r
    return out


# ---- 2026-12-01: attempt tracking (review round 1 of PR #208). A Phase 1 run of a subband that fails WITHOUT a refusal (a peel
# task fails so the image job never runs, an out-of-memory kill, an scancel) writes no REFUSED.json, so the archive
# directory's images of an EARLIER attempt would be taken as this one's. Each attempt writes ATTEMPT_RECORD in the archive
# subband directory when it starts (process_subband: the setup stage, or an image stage that starts one: a resumed MS, a
# science-only rerun), and the archive step writes COMPLETED_RECORD with the same attempt id once every gate passed and
# every product is archived. A directory whose ATTEMPT_RECORD names an attempt COMPLETED_RECORD does not is not used by
# either stacker (phase1_incomplete_attempt): missing, with INCOMPLETE_REASON. This also covers a refusal whose REFUSED.json
# could not be written: its attempt never completes, so the subband is never used. A directory from before attempt
# tracking has neither file and is judged by its images and refusal record as before.
ATTEMPT_RECORD = 'ATTEMPT.json'
COMPLETED_RECORD = 'COMPLETED.json'
INCOMPLETE_REASON = "missing: latest attempt {attempt} did not complete; earlier attempt's images not used"


def new_attempt_id():
    """A new attempt id: the UTC time from the clock and 8 random hex digits (unique across nodes and reruns)."""
    import uuid
    from datetime import datetime
    return datetime.utcnow().strftime('%Y%m%dT%H%M%SZ') + '-' + uuid.uuid4().hex[:8]


def phase1_incomplete_attempt(sb_dir):
    """Why the Phase 1 subband directory sb_dir must not be used although it may hold images, or None: its latest attempt
    (ATTEMPT_RECORD) has no COMPLETED_RECORD with the same attempt id, so any image there is an earlier attempt's (or a
    part of this one's). None when sb_dir has no ATTEMPT_RECORD (a directory from before attempt tracking: judged by its
    images as before) and when phase1_refusal refuses it (reported as refused). No comma in the reason (CSV records)."""
    import json, os
    path = os.path.join(sb_dir, ATTEMPT_RECORD)
    if not os.path.exists(path) or phase1_refusal(sb_dir):
        return None
    try:
        with open(path) as fh:
            attempt = json.load(fh)['attempt_id']
    except Exception as e:
        return f"missing: its attempt record is unreadable ({type(e).__name__}); earlier attempt's images not used"
    try:
        with open(os.path.join(sb_dir, COMPLETED_RECORD)) as fh:
            done = json.load(fh).get('attempt_id')
    except Exception:
        done = None
    return None if done == attempt else INCOMPLETE_REASON.format(attempt=attempt)


def phase1_incomplete_attempts(subband_dirs):
    """{subband: reason} for the subbands in {subband: Phase 1 directory} that phase1_incomplete_attempt rejects."""
    out = {}
    for sb, d in subband_dirs.items():
        r = phase1_incomplete_attempt(d)
        if r:
            out[sb] = r
    return out


# ---- 2026-12-01: 10-minute intervals are matched across subbands (and across bands, for Full) by TIME, never by their
# position in each subband's list (review round 1 of PR #208): a member without its first interval would otherwise shift
# every later one into the wrong interval. The interval of an image is the UTC time in its name (YYYYMMDD_HHMMSS, the
# Phase 1 file-name convention: the interval midpoint, pipeline_utils.add_timestamps_to_images); the distinct times are
# clustered in time order, a new interval where the gap to the previous time exceeds INTERVAL_CLUSTER_GAP_S (Phase 2's
# clustering, 60 s: the same interval's midpoints differ by seconds across subbands, intervals by ~10 minutes).
INTERVAL_CLUSTER_GAP_S = 60.0


def interval_time_s(path):
    """The UTC time (s since 1970) in the file name of path (YYYYMMDD_HHMMSS), or None when it has none."""
    import calendar, os, re, time
    m = re.search(r'\d{8}_\d{6}', os.path.basename(path))
    if not m:
        return None
    try:
        return float(calendar.timegm(time.strptime(m.group(0), '%Y%m%d_%H%M%S')))
    except ValueError:
        return None


def cluster_times(times, gap_s=INTERVAL_CLUSTER_GAP_S):
    """The distinct values of times (s) in clusters, in time order: a new cluster where the gap to the previous value
    exceeds gap_s. Returns ([cluster's first time, ...], {time: cluster index})."""
    clusters = []
    for t in sorted(set(times)):
        if clusters and t - clusters[-1][-1] <= gap_s:
            clusters[-1].append(t)
        else:
            clusters.append([t])
    return [c[0] for c in clusters], {t: i for i, c in enumerate(clusters) for t in c}


def interval_time_clusters(paths, gap_s=INTERVAL_CLUSTER_GAP_S):
    """The 10-minute interval images paths grouped by time (interval_time_s, cluster_times): ([(cluster's first time,
    [paths in it]), ...] in time order, [paths without a time in the name])."""
    tagged = [(interval_time_s(p), p) for p in paths]
    starts, index = cluster_times([t for t, _ in tagged if t is not None], gap_s)
    groups = [[] for _ in starts]
    for t, p in tagged:
        if t is not None:
            groups[index[t]].append(p)
    return list(zip(starts, groups)), [p for t, p in tagged if t is None]


def run_interval_index(paths, gap_s=INTERVAL_CLUSTER_GAP_S):
    """The run's 10-minute intervals, derived once from every admitted member's I and V 10-minute images together (paths):
    (starts, {time: k}), k counted from 0 in time order (cluster_times). Interval tag t<k+1> then means the same time
    interval in I, V, every band and Full (the photometry pairs a band's I and V 10-minute images by that tag); an interval
    a band cannot form leaves its tag unused in that band and never renumbers the others."""
    return cluster_times([t for t in (interval_time_s(p) for p in paths) if t is not None], gap_s)


def group_by_interval(paths, index):
    """paths grouped by their interval k in the run's index (run_interval_index's {time: k}): ({k: [paths]}, [paths
    without a time in the name, or with a time the index does not hold])."""
    groups, untimed = {}, []
    for p in paths:
        t = interval_time_s(p)
        if t is None or t not in index:
            untimed.append(p)
        else:
            groups.setdefault(index[t], []).append(p)
    return groups, untimed


def utc_label(t):
    """t (s since 1970) as an ISO UTC time, e.g. 2024-12-22T08:05:00Z."""
    from datetime import datetime
    return datetime.utcfromtimestamp(t).strftime('%Y-%m-%dT%H:%M:%SZ')


# ---- 2026-12-01: products of an earlier aggregation are superseded, never reused and never deleted (review rounds 1-2 of
# PR #208): moved into a quarantine directory (outside every glob, never read), with a sha256 manifest of every file moved
# (supersede). Archive files go to a quarantine Run beside the run (the standing rule: "Superseded archive files go to a
# quarantine Run with a checksum manifest"); Phase 2's node-local work-directory files to a directory beside them.
SUPERSEDED_MANIFEST = 'MANIFEST_superseded_sha256.csv'
SUPERSEDED_FIELDS = ('path', 'moved_to', 'size_bytes', 'sha256', 'reason', 'time_utc')


def file_sha256(path):
    """The sha256 of the file at path, from ordinary reads (never a memory map)."""
    import hashlib
    h = hashlib.sha256()
    with open(path, 'rb') as fh:                  # ordinary reads, never a memory map
        for block in iter(lambda: fh.read(1 << 22), b''):
            h.update(block)
    return h.hexdigest()


_sha256 = file_sha256


def supersede(paths, quarantine_dir, reason, root=None, manifest=None):
    """Move each of paths (files or directories; a missing one is skipped) into quarantine_dir: at its path relative to
    root when root is given (the layout kept; a path outside root raises), else at its basename; a name already there
    raises. A row per file moved is appended to manifest (default quarantine_dir/SUPERSEDED_MANIFEST): path, moved_to,
    size_bytes, sha256 (ordinary reads; a symbolic link: 'symlink:' and its target), reason, time_utc; its header once. A
    quarantine with a checksum manifest, never a delete. Returns the rows, as dicts."""
    import csv, os
    from datetime import datetime
    rows = []
    stamp = datetime.utcnow().isoformat(timespec='seconds') + 'Z'
    for src in paths:
        if not os.path.lexists(src):
            continue
        rel = os.path.relpath(src, root) if root else os.path.basename(os.path.normpath(src))
        if rel == os.curdir or rel.split(os.sep)[0] == os.pardir:
            raise ValueError(f'{src} is not under {root}: not superseded')
        dest = os.path.join(quarantine_dir, rel)
        if os.path.lexists(dest):
            raise FileExistsError(f'{dest} exists: {src} not superseded')
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        os.rename(src, dest)
        files = ([(src, dest)] if not os.path.isdir(dest) or os.path.islink(dest) else
                 [(os.path.join(src, os.path.relpath(os.path.join(r, f), dest)), os.path.join(r, f))
                  for r, _, fs in os.walk(dest) for f in sorted(fs)])
        for orig, moved in files:
            link = os.path.islink(moved)
            rows.append({'path': orig, 'moved_to': moved,
                         'size_bytes': os.lstat(moved).st_size if link else os.path.getsize(moved),
                         'sha256': 'symlink:' + os.readlink(moved) if link else _sha256(moved),
                         'reason': reason, 'time_utc': stamp})
    if rows:
        manifest = manifest or os.path.join(quarantine_dir, SUPERSEDED_MANIFEST)
        os.makedirs(os.path.dirname(manifest), exist_ok=True)
        new = not os.path.exists(manifest)
        with open(manifest, 'a', newline='') as fh:
            w = csv.DictWriter(fh, fieldnames=SUPERSEDED_FIELDS)
            if new:
                w.writeheader()
            w.writerows(rows)
    return rows


# ---- 2026-11-30: a wideband band, and Full, is formed only from EVERY one of its member subbands, never from a subset, in
# any stacker (Phase 1's science aggregation, Phase 2's wideband formation). Gregg 2026-10-23: "If a subband is missing the
# wideband does not get created" (and 2026-07-09: a wideband product is formed only when all of its constituent subbands
# exist). A member that was refused (phase1_refusal), is missing (no image and no refusal record: a crash, or a job that
# never ran) or lacks an image a product stacks blocks that product of its band, and of Full. The one exception is 18 MHz
# (WIDEBAND_OPTIONAL, below; Gregg 2026-10-17).
MISSING_REASON = 'missing: no images and no refusal record'
WIDEBAND_NOT_FORMED_FIELDS = ('band', 'product', 'reason')


def wideband_members(band):
    """The member subbands of band, in frequency order: 'Red', 'Green', 'Blue' from phase2_config.SUBBAND_BANDS; 'Full'
    all three bands' members."""
    from exopipe.common.phase2_config import SUBBAND_BANDS
    if band == 'Full':
        return tuple(sb for b in ('Red', 'Green', 'Blue') for sb in SUBBAND_BANDS[b])
    return tuple(SUBBAND_BANDS[band])


def wideband_gaps(band, present):
    """The REQUIRED members of band not in present (subband labels), in frequency order: the band is formed only when there
    is none. An optional member (WIDEBAND_OPTIONAL: 18 MHz, the carve-out below) is never a gap; the band forms without it
    (wideband_left_out)."""
    present = set(present)
    return [sb for sb in wideband_members(band) if sb not in present and sb not in WIDEBAND_OPTIONAL]


# ---- 2026-12-01: the 18 MHz carve-out, the ONE exception to "every member". Gregg 2026-10-17
# (R-GREGG-20261017-18MHZ-CARVEOUT-MEANS-RED-FROM-4): "What the rule allows is that Red can be built without 18 MHz, i.e.
# using just the 4 other subbands. This is the only allowed case where wideband data can be built without a full 5-subband
# set." Gregg 2026-10-17 (R-GREGG-20261017-FULL-ALLOWED-WITHOUT-18MHZ): "Henceforth, Full can also exist if 18 MHz is
# excluded." Gregg: "18 MHz data fails QA regularly, and we have the rule that Red can still be formed if 18 MHz data are
# missing." 2026-09-06 (R-18MHZ-CARVEOUT-REAFFIRMED): "Red and Fullband was okay with an 18 MHz exclusion, unlike all other
# subband exclusions." An 18 MHz that is refused, missing, or without a product's image or an interval's leaves Red formed
# from the other 4 members and Full from the other 14 (Phase 2: Red-without-18 + Green + Blue); no 18 MHz data enter such a
# product. Every other absent member still blocks its band and Full, and 18 MHz with another Red member absent blocks Red.
# Defined here, not imported: the Phase 3 constants live in exopipe/phase3/config, whose import pulls the Phase 3 config
# machinery (yaml, astropy) into Phase 1 and Phase 2. It must equal exopipe/phase3/config/steps/frames.py
# frames_sublst.WIDEBAND_OPTIONAL, exopipe/phase3/config/shared.py exclusions.SUBBAND_ONLY and
# exopipe/phase3/config/steps/catalog.py catalog_omission.WIDEBAND_EXCEPT (tests/test_wideband_every_member.py asserts all
# three).
WIDEBAND_OPTIONAL = ('18MHz',)
CARVEOUT_REASON = 'formed without 18 MHz (carve-out, Gregg 2026-10-17)'   # the product's row in the night record
CARVEOUT_HISTORY = '18 MHz absent: formed without it (carve-out, Gregg 2026-10-17)'   # the product's HISTORY card


def wideband_left_out(band, present):
    """The optional members of band (WIDEBAND_OPTIONAL) not in present: a product of band formed without them is formed
    under the 18 MHz carve-out (CARVEOUT_REASON in the night record, CARVEOUT_HISTORY in its header)."""
    present = set(present)
    return [sb for sb in wideband_members(band) if sb not in present and sb in WIDEBAND_OPTIONAL]


def wideband_bands_not_formed(absent):
    """The bands not formed when the subbands in absent are absent (refused, excluded or missing): each band with a
    required member among them (wideband_gaps), and Full with any. 18 MHz alone blocks none (the carve-out)."""
    out = {b for b in ('Red', 'Green', 'Blue') if wideband_gaps(b, set(wideband_members(b)) - set(absent))}
    if out:
        out.add('Full')
    return out


def phase1_has_images(sb_dir):
    """True when the Phase 1 subband directory holds an image (a FITS file in SUBBAND_IMAGE_DIRS)."""
    import glob, os
    return any(glob.glob(os.path.join(sb_dir, d, '*.fits')) for d in SUBBAND_IMAGE_DIRS)


def write_wideband_not_formed(path, rows):
    """The record of the wideband products not formed, or of those formed under the 18 MHz carve-out, CSV (band, product,
    reason; rows of (band, product, reason)), written atomically, its header always. Returns path."""
    import csv, os
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path + '.part', 'w', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(WIDEBAND_NOT_FORMED_FIELDS)
        w.writerows(rows)
    os.replace(path + '.part', path)
    return path
