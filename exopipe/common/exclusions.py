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


def write_refusal_record(dirs, record):
    """Write record (a dict) as REFUSAL_RECORD in each directory of dirs, made when missing; each write is atomic
    (<path>.part, then os.replace), so a reader never sees half a record. Returns ({dir: path written}, {dir: error}): a
    directory that cannot be written is reported, never raised, so the caller's refusal stands either way."""
    import json, os
    written, failed = {}, {}
    for d in dirs:
        try:
            os.makedirs(d, exist_ok=True)
            path = os.path.join(d, REFUSAL_RECORD)
            with open(path + '.part', 'w') as fh:
                json.dump(record, fh, indent=1, sort_keys=True)
                fh.write('\n')
            os.replace(path + '.part', path)
            written[d] = path
        except Exception as e:
            failed[d] = f'{type(e).__name__}: {e}'
    return written, failed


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
