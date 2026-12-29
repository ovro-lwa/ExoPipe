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
    d = np.squeeze(fits.getdata(fits_path, memmap=False)).astype(float)
    n = d.shape[0]
    c = d[n // 4:3 * n // 4, n // 4:3 * n // 4]
    c = c[np.isfinite(c)]
    if c.size == 0:
        return float('nan')
    for _ in range(3):
        m, s = np.median(c), np.std(c)
        c = c[np.abs(c - m) < 3 * s]
    return float(np.std(c)) * 1e3


# Why a subband cannot be tested (no commas: these reach CSV records)
DIRTY_NO_IMAGE = 'no archived dirty image'
DIRTY_NO_RMS = 'the rms of its dirty image is not a number'
DIRTY_NO_BASELINE = 'no healthy value for this LST and subband'


def dirty_gated_subbands(lst, subband_dirs, factor=DIRTY_RMS_GATE_FACTOR, untested=None):
    """{subband: (rms_mjy, baseline_mjy)} for subbands whose Taper Robust-0.75 Stokes I
    DIRTY image has central rms > factor x the (lst, subband) healthy baseline.
    subband_dirs = {subband: phase1_subband_dir}. A subband that cannot be tested is not in
    the result; untested (a dict, when given) receives {subband: why}, one of DIRTY_NO_IMAGE,
    DIRTY_NO_RMS (a blank or constant image) and DIRTY_NO_BASELINE; the caller records it."""
    import glob
    untested = {} if untested is None else untested
    base = dirty_rms_baseline()
    out = {}
    for sb, d in subband_dirs.items():
        g = [p for p in glob.glob(f'{d}/I/deep/{sb}-I-Deep-Taper-Robust-0.75-dirty-*.fits')
             if 'pbcorr' not in p]
        if not g:
            untested[sb] = DIRTY_NO_IMAGE
            continue
        rms = dirty_central_rms_mjy(g[0])
        if rms != rms:
            untested[sb] = DIRTY_NO_RMS
            continue
        b = base.get((lst, sb))
        if not b or b != b:
            untested[sb] = DIRTY_NO_BASELINE
        elif rms > factor * b:
            out[sb] = (rms, b)
    return out


def dirty_untested_refused(sb_dir, why):
    """Is a subband that dirty_gated_subbands could not test (why) refused? Yes for a missing or blank dirty image in a
    directory v2's own Phase 1 made (it holds ATTEMPT_RECORD): every v2 run writes that image, so its absence is a defect
    of the run. No for a directory from before attempt tracking (the archive: used as before, recorded), and no when only
    the healthy value is missing (that would drop the subband on every night)."""
    import os
    return why != DIRTY_NO_BASELINE and os.path.exists(os.path.join(sb_dir, ATTEMPT_RECORD))


# ---- 2026-11-30: a subband (band-hour) that Phase 1 refused is never used beside its refusal: the refusal-record rule of
# closed PR #157 (branch rf/v2-hotbl-flag, 20247c2), ported to v2 (FINDING-20261130-V2-NO-SUBBAND-REFUSAL-RECORD-PHASE2-
# USES-EARLIER-ATTEMPT). A Phase 1 gate raises SubbandRefusal; process_subband.refuse_subband writes REFUSAL_RECORD
# in the subband's work and archive directories and the stage exits with REFUSED_EXIT_CODE. Images in the archive directory
# older than that record are from an earlier attempt: Phase 2's collector and Phase 1's science aggregation leave the
# subband out, with its reason (phase1_refusal).
REFUSAL_RECORD = 'REFUSED.json'
REFUSED_EXIT_CODE = 3
SUBBAND_IMAGE_DIRS = ('I/deep', 'V/deep', 'I/10min', 'V/10min', 'I/diffuse')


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


class RawUnreadable(Exception):
    """The file system gives an error for the raw data. That says nothing about them: the step waits (exit status 75), nothing is
    refused and nothing failed."""

    @staticmethod
    def means(e):
        """Whether the error is of that kind. Not: a file that is not there, or that holds something else than a set."""
        import errno
        return isinstance(e, OSError) and e.errno not in (None, errno.ENOENT, errno.EINVAL)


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


# ---- 2026-12-01: 10-minute intervals are CANONICAL SLOTS of the LST hour (review round 3 of PR #208). The 10-minute co-adds
# match nights by tag (phase3/lib/masters/coadd.py: index = tag - 1), so t<k> must mean the same window of the LST hour on
# every night, never depend on which members are present, and never change when a night is aggregated again. Slot k
# (1..LST_HOUR_SLOTS) of LST hour hh on UTC date D is the k-th of LST_HOUR_SLOTS equal windows of SIDEREAL_HOUR_UTC_S,
# counted from the UTC time at which the local mean sidereal time at the observatory is hh:00 on D (lst_hour_starts;
# Phase 1 dates an LST hour by the UTC date of its start). The time in a 10-minute image's name (YYYYMMDD_HHMMSS) is its
# interval's MIDPOINT (pipeline_utils.add_timestamps_to_images; WSClean's DATE-OBS is the interval's first timestep: e.g.
# 18MHz-I-Taper-10min-20241228_082851-image.fits of 07h 2024-12-28 has DATE-OBS 2024-12-28T08:23:53.3, half an interval
# earlier). An image belongs to slot k when that midpoint is inside window k (review round 4: no tolerance about the
# center, since WSClean splits whatever timesteps an hour has into six intervals, so an hour short by m minutes moves the
# midpoints by up to about m/2 minutes); two or more images of one member in one slot are all refused (a slot collision),
# never one chosen; any image in no slot is recorded with its mid-time and why, never stacked. Each image's slot, and its
# interval length, is in the run's slot record (TENMIN_SLOT_FIELDS); no minimum length is applied (Gregg's to decide).
LST_HOUR_SLOTS = 6
SIDEREAL_HOUR_UTC_S = 3590.17                     # s of UTC in one hour of sidereal time (86164.09 s / 24)
SLOT_S = SIDEREAL_HOUR_UTC_S / LST_HOUR_SLOTS     # 598.36 s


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


def lst_hour_starts(lst, date):
    """The UTC times (s since 1970) at which LST lst ('hh' + 'h') begins on the UTC date date (YYYY-MM-DD): the local mean
    sidereal time at the observatory (pipeline_config.OVRO_LOC) by astropy, as Phase 1's LSTScheduler, which processes the
    first start at or after 00:00 UTC of its --date and dates the cell by its job's start. One UTC date holds that start
    once, or twice (the first in its first ~4 minutes, the second ~23 h 56 min later): both are returned. UT1 is taken as
    UTC (|UT1 - UTC| < 0.9 s by the definition of UTC), so no IERS table and no network is used and every machine gets the
    same slots. Raises ValueError for an LST label or a date that cannot be read."""
    import calendar, re, warnings
    from datetime import datetime
    m = re.match(r'^(\d\d)h$', str(lst))
    if not m or int(m.group(1)) > 23:
        raise ValueError(f"LST label {lst!r} is not an hour (00h..23h)")
    hh = float(m.group(1))
    try:
        d0 = float(calendar.timegm(datetime.strptime(str(date), '%Y-%m-%d').timetuple()))
    except ValueError:
        raise ValueError(f"date {date!r} is not YYYY-MM-DD")
    from astropy.time import Time
    from astropy.utils import iers
    from exopipe.common.pipeline_config import OVRO_LOC

    def lmst(t_s):
        t = Time(t_s, format='unix', scale='utc', location=OVRO_LOC)
        t.delta_ut1_utc = 0.0                               # UT1 taken as UTC: no IERS table
        return float(t.sidereal_time('mean').hour)

    day = 24.0 * SIDEREAL_HOUR_UTC_S
    with iers.conf.set_temp('auto_download', False), warnings.catch_warnings():
        warnings.simplefilter('ignore')                     # astropy's IERS-range and ERFA notes: UT1 is not used
        t = d0 + ((hh - lmst(d0)) % 24.0) * SIDEREAL_HOUR_UTC_S
        for _ in range(3):
            t -= (((lmst(t) - hh + 12.0) % 24.0) - 12.0) * SIDEREAL_HOUR_UTC_S
    if t < d0:
        t += day
    out = []
    while t < d0 + 86400.0:
        out.append(t)
        t += day
    return out


def interval_slots(lst, date):
    """The canonical 10-minute slots of LST hour lst on UTC date date: [(k, start, center, end)], k 1..LST_HOUR_SLOTS, times
    in s since 1970, for each start of the hour on that date (lst_hour_starts). Raises ValueError as lst_hour_starts."""
    return [(k, t0 + (k - 1) * SLOT_S, t0 + (k - 0.5) * SLOT_S, t0 + k * SLOT_S)
            for t0 in lst_hour_starts(lst, date) for k in range(1, LST_HOUR_SLOTS + 1)]


def run_cell(run_dir):
    """(LST label, date) of a run directory .../<lst>/<date>/<run label> (Phase 1's archive and Phase 2's work directory)."""
    import os
    parts = os.path.normpath(run_dir).split(os.sep)
    return (parts[-3] if len(parts) >= 3 else 'unknown'), (parts[-2] if len(parts) >= 2 else 'unknown')


def slot_containing(t, slots):
    """The slot (k, start, center, end) of slots (interval_slots) whose window [start, end) holds t, or None: a time on a
    boundary belongs to the window it starts."""
    for s in slots:
        if s[1] <= t < s[3]:
            return s
    return None


def member_of_name(path):
    """The subband of a 10-minute image from its file name ('41MHz-I-Taper-...' -> '41MHz'), else the whole path."""
    import os, re
    m = re.match(r'(\d+MHz)-', os.path.basename(path))
    return m.group(1) if m else path


def slots_of_paths(paths, lst, date, member_of=None):
    """The 10-minute images paths by canonical slot of LST hour lst on UTC date date (interval_slots): ({k: [paths]},
    {k: slot k's center}, [(path, why)]). An image is admitted to slot k when the interval midpoint in its name is inside
    window k (slot_containing). Every other image is in no slot, and its why begins with the reason: 'no time' (no
    YYYYMMDD_HHMMSS in its name), 'no slots' (the run's LST label or date gives none), 'name time not after DATE-OBS'
    (its name's midpoint is at or before its header's DATE-OBS, the interval's first timestep: inconsistent time metadata,
    refused before any slot and never counted in a collision; a header that cannot be read is not judged here, and the
    slot record shows why), 'outside every window', 'slot collision' (two or more images of one member, member_of(path) (default member_of_name), in one slot: all of them, none
    chosen) or 'both occurrences' (a run is one LST hour: when the date holds the hour twice and the images fall in both,
    none is admitted); then the mid-time."""
    import collections
    member_of = member_of or member_of_name
    try:
        slots, no_slots = interval_slots(lst, date), None
    except ValueError as e:
        slots, no_slots = [], f"the run has no 10-minute slots ({e})"
    outside, placed = [], []
    for p in paths:
        t = interval_time_s(p)
        if t is None:
            outside.append((p, "no time: no interval time (YYYYMMDD_HHMMSS) in its name"))
            continue
        if no_slots:
            outside.append((p, f"no slots: mid-time {utc_label(t)}; {no_slots}"))
            continue
        d_obs, start, _ = date_obs_s(p)
        if start is not None and t <= start:             # a midpoint cannot precede the interval's first timestep
            outside.append((p, f"name time not after DATE-OBS: mid-time {utc_label(t)} is not after DATE-OBS {d_obs} "
                               f"(2 x (name time - DATE-OBS) = {2.0 * (t - start):.1f} s); inconsistent time metadata"))
            continue
        s = slot_containing(t, slots)
        if s is None:
            spans = '; '.join(f"{utc_label(slots[i][1])} to {utc_label(slots[i + LST_HOUR_SLOTS - 1][3])}"
                              for i in range(0, len(slots), LST_HOUR_SLOTS))
            outside.append((p, f"outside every window: mid-time {utc_label(t)} is in no window of LST {lst} on {date} "
                               f"(its six windows span {spans})"))
            continue
        placed.append((p, t, s))
    hours = sorted({slots.index(s) // LST_HOUR_SLOTS for _, _, s in placed})     # the occurrences of the hour admitted to
    if len(hours) > 1:
        both = ', '.join(utc_label(slots[h * LST_HOUR_SLOTS][1]) for h in hours)
        outside.extend((p, f"both occurrences: mid-time {utc_label(t)}; the run's images fall in both occurrences of LST "
                           f"{lst} on {date} (starting {both}); a run is one LST hour") for p, t, _ in placed)
        return {}, {}, outside
    n = collections.Counter((member_of(p), s[0]) for p, _, s in placed)
    by_k, centers = {}, {}
    for p, t, s in placed:
        k = s[0]
        if n[(member_of(p), k)] > 1:
            outside.append((p, f"slot collision: mid-time {utc_label(t)}; {n[(member_of(p), k)]} images of "
                               f"{member_of(p)} in slot {k} of LST {lst} on {date} ({utc_label(s[1])} to "
                               f"{utc_label(s[3])}); none of them is admitted"))
            continue
        by_k.setdefault(k, []).append(p)
        centers[k] = s[2]
    return by_k, centers, outside


# the run's record of every 10-minute image considered for a band's slots (QA/..tenmin_slots.csv): its slot or why none,
# and its interval length (interval_length_s), so that a minimum length can be decided later (Gregg's call)
TENMIN_SLOT_FIELDS = ('band', 'product', 'member', 'image', 'mid_time_utc', 'date_obs_utc', 'interval_s', 'slot', 'tag',
                      'status', 'reason')


def interval_length_s(path):
    """(DATE-OBS, interval length in s, note) of a 10-minute image: WSClean's DATE-OBS is the interval's first timestep
    and the name's time its midpoint, so the length (start of the first integration to end of the last) is 2 x (name time
    - DATE-OBS). Exact to 2 s (the name's time is truncated to the second) for names written since the fix of 2026-10-03;
    earlier names carry the old evenly spaced midpoint, which is off when the hour has gaps (a negative length shows a name
    earlier than its interval's start), so their length is approximate. The header is read with ordinary reads (memmap=False). When
    either time cannot be read: ('', '', the reason)."""
    t = interval_time_s(path)
    if t is None:
        return '', '', 'no interval time in the name'
    d_obs, start, note = date_obs_s(path)
    if start is None:
        return '', '', note
    return d_obs, f"{2.0 * (t - start):.1f}", ''


def date_obs_s(path):
    """(DATE-OBS, its time in s since 1970 as Unix time (no leap seconds, as the name's time), '') of an image's header,
    read with ordinary reads (memmap=False); when it cannot be read: ('', None, the reason)."""
    import warnings
    from astropy.io import fits
    from astropy.time import Time
    try:
        d_obs = fits.getheader(path, memmap=False).get('DATE-OBS')
        if not d_obs:
            return '', None, 'no DATE-OBS in the header'
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')                  # ERFA's 'dubious year' note: unix time has no leap seconds
            return str(d_obs), float(Time(d_obs, format='isot', scale='utc').unix), ''
    except Exception as e:
        return '', None, f'DATE-OBS not read: {type(e).__name__}: {e}'


def slot_record_rows(band, product, by_k, outside, member_of=None):
    """The slot-record rows (TENMIN_SLOT_FIELDS) of one band product's 10-minute images, from slots_of_paths: an admitted
    image with its slot and tag (admitted to the slot; whether the band's slot is formed is in the not-formed record),
    every other one with status 'refused: <reason>' and its why; each with its mid-time and interval length."""
    member_of = member_of or member_of_name
    rows = []
    for k in sorted(by_k):
        for p in by_k[k]:
            rows.append((p, k, 'admitted', ''))
    for p, why in outside:
        rows.append((p, '', 'refused: ' + why.split(':')[0], why))
    out = []
    for p, k, status, why in rows:
        t = interval_time_s(p)
        d_obs, length, note = interval_length_s(p)
        out.append((band, product, member_of(p), p, utc_label(t) if t is not None else '', d_obs, length or f'({note})',
                    k, f"t{k:04d}" if k else '', status, why))
    return out


def write_tenmin_slots(path, rows):
    """The run's slot record (TENMIN_SLOT_FIELDS; rows from slot_record_rows), CSV written atomically, its header always.
    Returns path."""
    import csv, os
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path + '.part', 'w', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(TENMIN_SLOT_FIELDS)
        w.writerows(rows)
    os.replace(path + '.part', path)
    return path


def utc_label(t):
    """t (s since 1970) as an ISO UTC time, e.g. 2024-12-22T08:05:00Z."""
    from datetime import datetime
    return datetime.utcfromtimestamp(t).strftime('%Y-%m-%dT%H:%M:%SZ')


# ---- 2026-12-01: products of an earlier aggregation are superseded, never reused and never deleted (review rounds 1-2 of
# PR #208): moved into a quarantine directory (outside every glob, never read), with a sha256 manifest of every file moved
# (supersede). Archive files go to a quarantine Run beside the run (the standing rule: "Superseded archive files go to a
# quarantine Run with a checksum manifest"); Phase 2's node-local work-directory files to a directory beside them.
SUPERSEDED_MANIFEST = 'MANIFEST_superseded_sha256.csv'
# status: 'moving' (appended before the rename), then 'moved' or 'FAILED: <error>' (after it), so a file is never in
# quarantine without its row (review round 3); kind: 'file', 'symlink' or 'dir' (an empty directory: no size, no sha256;
# review round 4)
SUPERSEDED_FIELDS = ('path', 'moved_to', 'kind', 'size_bytes', 'sha256', 'reason', 'time_utc', 'status')


def file_sha256(path):
    """The sha256 of the file at path, from ordinary reads (never a memory map)."""
    import hashlib
    h = hashlib.sha256()
    with open(path, 'rb') as fh:                  # ordinary reads, never a memory map
        for block in iter(lambda: fh.read(1 << 22), b''):
            h.update(block)
    return h.hexdigest()



def _append_manifest(manifest, rows):
    """rows appended to the manifest csv (its header once), flushed to disk before returning."""
    import csv, os
    os.makedirs(os.path.dirname(manifest) or '.', exist_ok=True)
    new = not os.path.exists(manifest)
    with open(manifest, 'a', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=SUPERSEDED_FIELDS)
        if new:
            w.writeheader()
        w.writerows(rows)
        fh.flush()
        os.fsync(fh.fileno())


def supersede(paths, quarantine_dir, reason, root=None, manifest=None):
    """Move each of paths (files or directories; a missing one is skipped) into quarantine_dir: at its path relative to
    root when root is given (the layout kept; a path outside root raises), else at its basename; a name already there
    raises. Each entry to be moved (a directory's files, symbolic links and empty directories, found before the move) is
    hashed first (sha256 from ordinary reads; a symbolic link: 'symlink:' and its target; an empty directory: kind 'dir',
    no size, no sha256) and its manifest row appended with status 'moving' BEFORE the move (the parent directory made, then
    the rename); after it, the same rows with status 'moved', or 'FAILED: <error>' when either step fails, and the error
    raised. The manifest (default quarantine_dir/SUPERSEDED_MANIFEST) has SUPERSEDED_FIELDS; its header once. A quarantine
    with a checksum manifest, never a delete. Returns the 'moved' rows, as dicts."""
    import os
    from datetime import datetime

    def now():
        return datetime.utcnow().isoformat(timespec='seconds') + 'Z'
    manifest = manifest or os.path.join(quarantine_dir, SUPERSEDED_MANIFEST)
    rows = []
    for src in paths:
        if not os.path.lexists(src):
            continue
        rel = os.path.relpath(src, root) if root else os.path.basename(os.path.normpath(src))
        if rel == os.curdir or rel.split(os.sep)[0] == os.pardir:
            raise ValueError(f'{src} is not under {root}: not superseded')
        dest = os.path.join(quarantine_dir, rel)
        if os.path.lexists(dest):
            raise FileExistsError(f'{dest} exists: {src} not superseded')
        if os.path.isdir(src) and not os.path.islink(src):
            entries = []
            for r, ds, fs in os.walk(src):
                entries += [os.path.join(r, f) for f in sorted(fs + [d for d in ds if os.path.islink(os.path.join(r, d))])]
                if not ds and not fs:
                    entries.append(r)                          # an empty directory: a row of its own
        else:
            entries = [src]
        before = []
        for f in entries:
            if os.path.islink(f):
                kind, size, sha = 'symlink', os.lstat(f).st_size, 'symlink:' + os.readlink(f)
            elif os.path.isdir(f):
                kind, size, sha = 'dir', '', ''
            else:
                kind, size, sha = 'file', os.path.getsize(f), file_sha256(f)
            before.append({'path': f, 'moved_to': os.path.join(dest, os.path.relpath(f, src)) if f != src else dest,
                           'kind': kind, 'size_bytes': size, 'sha256': sha, 'reason': reason, 'time_utc': now(),
                           'status': 'moving'})
        if before:
            _append_manifest(manifest, before)
        try:
            os.makedirs(os.path.dirname(dest), exist_ok=True)
            os.rename(src, dest)
        except OSError as e:
            if before:
                _append_manifest(manifest, [dict(r, time_utc=now(), status=f'FAILED: {e}') for r in before])
            raise
        moved = [dict(r, time_utc=now(), status='moved') for r in before]
        if moved:
            _append_manifest(manifest, moved)
        rows.extend(moved)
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
