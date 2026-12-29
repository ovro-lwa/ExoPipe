"""Every removal rule of a deep detection, once - B-02 (a), R-GREGG-20261013-REFACTOR-SHEET-DADMIT-B01-B02-B03-B05-B30-B32;
R-GREGG-20261014-REFACTOR-DECISIONS-LIST-RECOMMENDATIONS items 5-6; plan/wave2/B02_DESIGN.md.

Production applies these rules a second time at publish (exopipe_ops/p3s2_conform.py, the conformance) to the merged rows,
from recorded columns, frame cards and tables. Each rule is a function here, so that the search applies it once and the
conformance check evaluates the same function again. conform() composes them in production's order with production's
inputs: under production's conventions it is p3s2_conform.py (deep tier, main chain) - the same rows removed with the
same words, the same conformant rows, the same printed lines (tests/test_removal_rules.py, on Run_P3S5).

Conventions (catalog_conform): DEEP_ELEV_EPOCH 'mid-hour' (production: LST + 0.5 h) or 'frame-mid' (the frame's own
mid-time, B02_DESIGN question 2); DEEP_ELEV_FUNCTION, the floor's elevation at 'frame-mid': 'exact-altaz' (astropy AltAz,
core/astrometry.elevation_exact_deg; R-GREGG-20261219-ELEVATION-EXACT-ON-SERVED-AND-DOC-UPDATE-APPROVED) or 'formula' (the
spherical formula at the apparent LST: attempts searched before it, and production). The elevation that keys the bright-source
table's band stays on the formula at the same time (deep_band_elevation): the tables were derived with it. A row the exact floor
keeps whose formula elevation is below the lowest band's edge takes the lowest band (deep_table_key). The inputs a rule reads
are passed in; nothing here writes outside the caller's files.
"""
import collections
import csv
import functools
import glob
import math
import os
import re

import numpy as np

from exopipe.common import sun_limits
from exopipe.phase3.config import CFG

ELEV_EPOCHS = ('mid-hour', 'frame-mid')
ELEV_FUNCTIONS = ('formula', 'exact-altaz')        # catalog_conform.DEEP_ELEV_FUNCTION: the floor's elevation at 'frame-mid'
SEARCH_RULES = ('once-in-search', 'production')   # search_detect.REMOVAL_RULES
RECORD_VALUES = SEARCH_RULES + ('adopted',)       # what an attempt's RULES_RECORD may read (attempt_rules): a search's rules, or
                                                  # 'adopted' - a RECORDED value, never a config value (option B,
                                                  # R-GREGG-20261211-DEEP-PERHOUR-OPTION-B-APPROVED: a published production
                                                  # attempt is adopted, not re-searched; its nights are judged again by the
                                                  # catalog, the nights appended to it are searched under 'once-in-search')
RULES_ENV = 'EXOPIPE3_REMOVAL_RULES'              # how the search step hands it to the engine child (deep_step.engine_env)
RULES_VERSION = 'b02-3d'   # what a 'once-in-search' attempt applies: 3a - the daytime gate per frame, the Jupiter-track veto;
                           # 3b - one noise per frame, the elevation floor at the frame's mid-time, the table's derivation inputs;
                           # 3c - the nights data_decisions excludes, recorded (refusals/<cell>_datadecisions_excluded.csv);
                           # 3d - the table's noise is the derivation's statistic (table_noise_rms: the median of |peak / global
                           # S/N| over the harvested ledger rows), not the frame noise (2026-11-27, decision (3))
AUDIT_ENV = 'EXOPIPE3_SOLAR_AUDIT'                # the solar audit the search's daytime gate reads (search_tables.SOLAR_AUDIT)
RULES_RECORD = 'search_rules.json'                # in each attempt directory: the rules it was searched under (deep_step)
ADOPTED_VERSION = 'b02-3d'                        # the one rules version an 'adopted' record is at: the adopt stage reproduces the
                                                  # archived attempt's records under these rules (a later RULES_VERSION cannot
                                                  # re-adopt in place: an overlay is keyed by its archived attempt and written
                                                  # once - a rules-version bump needs a new adoption design or a whole-cell
                                                  # re-search)
ADOPTION_RECORD = 'adoption.json'                 # beside RULES_RECORD in an adopted attempt and in its overlay (read_adoption)
REPRODUCTION_RECORD = 'reproduction.json'         # the adopt stage's comparisons, in the overlay; carried with the attempt
ADOPTION_KEYS = ('archived_attempt', 'archived_sha1', 'overlay', 'overlay_sha1', 'adopted_nights', 'code_commit',
                 'reproduction')                  # adoption.json, exactly these keys (read_adoption)
ADOPTED_RECORDS = ('master_catalog.csv', 'v_deep_ledger.csv', 'v_deep_images.csv', 'search_table_record.csv')   # in the
                                                  # archived attempt's transients/Run_<label>/, with refusals/*.csv: the record
                                                  # files adoption.json checksums (archived_records)
ELEV_EPOCH_ENV = 'EXOPIPE3_DEEP_ELEV_EPOCH'         # the elevation convention the step hands the engine (catalog_conform)
ELEV_FUNCTION_ENV = 'EXOPIPE3_DEEP_ELEV_FUNCTION'   # the floor's elevation function the step hands the engine (catalog_conform)
FRAME_NOISE = 'frame_noise.csv'                   # in the search's run directory (step 3b): each frame's noise, the medians
FRAME_NOISE_COLS = ['lst', 'scope', 'stokes', 'date', 'noise_jy', 'admitted', 'population', 'tblnoise_jy', 'vsanmed_jy',
                    'vsanity_x', 'attempt']       # it was judged by, and the cell's population (an append reads it)
TABLE_PULSAR = 'table_pulsar_decisions.csv'      # in the search's run directory (step 3b): every table decision that
TABLE_PULSAR_COLS = ['lst', 'scope', 'stokes', 'date', 'ra', 'dec', 'pix_x', 'pix_y', 'cut', 'note']   # names a pulsar


def _cc():
    return CFG.catalog_conform


def search_rules(value=None):
    """search_detect.REMOVAL_RULES - ``value`` checked, else as the search step passed it to the engine child
    (EXOPIPE3_REMOVAL_RULES), else (a process no step started) the config. An unknown or empty value REFUSES - a typo never
    selects either (deep_search._eph_mode's reading); a RuntimeError, so the engine child maps it to a refusal."""
    if value is None:
        value = os.environ.get(RULES_ENV)
        if value is None:
            value = CFG.search_detect.REMOVAL_RULES
    if value not in SEARCH_RULES:
        raise RuntimeError(f'search_detect.REMOVAL_RULES = {value!r} is not one of {SEARCH_RULES} - REFUSING')
    return value


def rules_record(rules):
    """The record of a search under ``rules``: {rules, version - RULES_VERSION under 'once-in-search', else None}."""
    rules = search_rules(rules)
    return dict(rules=rules, version=RULES_VERSION if rules == 'once-in-search' else None)


def write_attempt_rules(attempt_dir, rules):
    """Record in an attempt directory the rules it is searched under (the search step, before the engine child starts;
    published with the attempt, deep_step.stage_publish); returns the record (rules_record)."""
    import json
    rec = rules_record(rules)
    with open(os.path.join(attempt_dir, RULES_RECORD), 'w') as fh:
        json.dump(rec, fh)
    return rec


def attempt_rules(attempt_dir):
    """The record ({rules, version}) an attempt directory was searched under: its RULES_RECORD, else {'rules': 'production',
    'version': None} - every attempt without one was searched without the rules (made by a fleet, or by the step before
    B-02 step 3a). Two commits applied the rules without a published record - be86762 (none written) and 872e305 (written
    in the staged attempt only) - and neither made an attempt outside the tests. An unreadable or unknown record REFUSES
    (RuntimeError): its attempt's rules cannot be told. 'adopted' (RECORD_VALUES; option B) is accepted at ADOPTED_VERSION
    only, and only with an ADOPTION_RECORD beside it that read_adoption accepts: an adopted attempt's nights are told apart
    by it (its adopted nights, judged again by the catalog; the others appended under 'once-in-search')."""
    import json
    p = os.path.join(attempt_dir, RULES_RECORD)
    if not os.path.exists(p):
        return dict(rules='production', version=None)
    try:
        rec = json.load(open(p))
    except (OSError, ValueError) as e:
        rec = f'{type(e).__name__}: {e}'
    ok = (isinstance(rec, dict) and set(rec) == {'rules', 'version'} and rec['rules'] in RECORD_VALUES   # 'production' has no
          and (rec['version'] is None if rec['rules'] == 'production' else isinstance(rec['version'], str)))   # version
    if not ok:
        raise RuntimeError(f'{p}: not a search rules record ({str(rec)[:120]}) - REFUSING (the attempt\'s rules cannot be told)')
    if rec['rules'] == 'adopted':
        if rec['version'] != ADOPTED_VERSION:
            raise RuntimeError(f'{p}: adopted at rules version {rec["version"]!r}, an adoption is of the rules {ADOPTED_VERSION} - '
                               f'REFUSING (a rules-version bump needs a new adoption design - an overlay is keyed by its '
                               f'archived attempt and written once, so it is never re-adopted in place - or a whole-cell '
                               f're-search, --fresh)')
        read_adoption(attempt_dir)         # refuses without one beside the record, or with one that is not an adoption record
    return rec


_SHA1 = re.compile(r'^[0-9a-f]{40}$')
_NIGHT = re.compile(r'^\d{4}-\d\d-\d\d(T\d\d)?$')    # the records' date forms (lib/search/tests._DATE): a night, or a night
                                                    # and hour; adopted_dates compares on the date part


def file_sha1(path):
    """The sha1 (hex) of a file's bytes, read in blocks (ordinary reads, never a memory map)."""
    import hashlib
    h = hashlib.sha1()
    with open(path, 'rb') as fh:
        for b in iter(lambda: fh.read(1 << 22), b''):
            h.update(b)
    return h.hexdigest()


def _rel_ok(k):
    """A path relative to its directory, normalized and inside it (no '..', not absolute)."""
    return (isinstance(k, str) and bool(k) and not os.path.isabs(k) and os.path.normpath(k) == k
            and '..' not in k.split(os.sep))


def read_adoption(attempt_dir):
    """The ADOPTION_RECORD of an adopted attempt or of its overlay (option B: written once by the adopt stage, carried unchanged
    into every attempt appended from it), checked - a JSON object with exactly ADOPTION_KEYS:
      archived_attempt  the archived attempt's directory (an absolute path; the archived attempt itself is never written);
      archived_sha1     {path relative to it: sha1} of its record files (archived_records: ADOPTED_RECORDS and refusals/*.csv);
      overlay           the overlay's directory (search_run.ADOPT_ROOT/<archived attempt name>; an absolute path);
      overlay_sha1      {path relative to it: sha1} of every overlay file but this record (RULES_RECORD among them);
      adopted_nights    {Stokes I / V: [nights]} the archived attempt searched under production's rules - its table verdicts
                        recorded, not applied (search_table_record.csv applied 0); at least one night;
      code_commit       the adopt stage's git commit;
      reproduction      the summary of its comparisons (an object; REPRODUCTION_RECORD holds them all).
    REFUSES (RuntimeError) when it is absent, unreadable or not such a record."""
    import json
    p = os.path.join(attempt_dir, ADOPTION_RECORD)
    if not os.path.isfile(p):
        raise RuntimeError(f'{attempt_dir}: no {ADOPTION_RECORD} beside its {RULES_RECORD} - REFUSING (an adopted attempt\'s '
                           f'adopted nights cannot be told without it)')
    try:
        rec = json.load(open(p))
    except (OSError, ValueError) as e:
        raise RuntimeError(f'{p}: unreadable ({type(e).__name__}: {e}) - REFUSING')
    bad = []
    if not isinstance(rec, dict) or set(rec) != set(ADOPTION_KEYS):
        bad.append(f'keys {sorted(rec) if isinstance(rec, dict) else type(rec).__name__} != {sorted(ADOPTION_KEYS)}')
    else:
        for k in ('archived_attempt', 'overlay'):
            if not (isinstance(rec[k], str) and os.path.isabs(rec[k])):
                bad.append(f'{k} {rec[k]!r} is not an absolute path')
        for k in ('archived_sha1', 'overlay_sha1'):
            m = rec[k]
            if not (isinstance(m, dict) and m and all(_rel_ok(x) and isinstance(v, str) and _SHA1.match(v) for x, v in m.items())):
                bad.append(f'{k} is not a non-empty map of relative paths to sha1s')
        if isinstance(rec['overlay_sha1'], dict) and (RULES_RECORD not in rec['overlay_sha1']
                                                      or ADOPTION_RECORD in rec['overlay_sha1']):
            bad.append(f'overlay_sha1 must list {RULES_RECORD} and not {ADOPTION_RECORD}')
        an = rec['adopted_nights']
        if not (isinstance(an, dict) and set(an) <= {'I', 'V'} and any(an.values())
                and all(isinstance(v, list) and len(set(v)) == len(v) and all(isinstance(d, str) and _NIGHT.match(d) for d in v)
                        for v in an.values())):
            bad.append(f'adopted_nights {str(an)[:80]} is not {{I / V: [distinct nights YYYY-MM-DD(THH)]}} with a night')
        if not (isinstance(rec['code_commit'], str) and rec['code_commit']):
            bad.append('no code_commit')
        if not isinstance(rec['reproduction'], dict):
            bad.append('reproduction is not an object')
    if bad:
        raise RuntimeError(f'{p}: not an adoption record ({"; ".join(bad)}) - REFUSING')
    return rec


def adopted_dates(adoption):
    """{Stokes: {date part YYYY-MM-DD of each adopted night}} of an adoption record (read_adoption): the nights compared on
    their date part, as a record row's date is (a night, or a night and hour)."""
    return {st: {d[:10] for d in ds} for st, ds in adoption['adopted_nights'].items()}


def adopted_of(dates, stokes):
    """The adopted nights of ``stokes`` ({date part}) of an adopted attempt's adopted_dates ``dates``. REFUSES
    (RuntimeError) when the adoption adopts no night of that Stokes: every reader tells an adopted attempt's nights
    apart by this set (the catalog's judge-again, the search's content tests), so an empty set would pass every night
    of the attempt as appended - read_adoption asks for a night of some Stokes, not of the attempt's own."""
    got = set(dates.get(stokes) or ())
    if not got:
        raise RuntimeError(f"its adoption.json adopts no night of Stokes {stokes} (adopted_nights holds "
                           f"{sorted(s for s, d in dates.items() if d)}) - an adopted attempt without an adopted night "
                           f"of its Stokes is refused")
    return got


def archived_records(attempt_dir):
    """{path relative to ``attempt_dir``: path} of an attempt's record files that adoption.json checksums (archived_sha1): the
    ADOPTED_RECORDS and refusals/*.csv present in each transients/Run_<label>/."""
    out = {}
    for rd in sorted(glob.glob(os.path.join(attempt_dir, 'transients', 'Run_*'))):
        for p in [os.path.join(rd, n) for n in ADOPTED_RECORDS] + sorted(glob.glob(os.path.join(rd, 'refusals', '*.csv'))):
            if os.path.lexists(p):
                out[os.path.relpath(p, attempt_dir)] = p
    return out


def _sha1_or_error(p):
    try:
        return file_sha1(p)
    except OSError as e:
        return f'unreadable ({type(e).__name__})'


def adoption_mismatches(adoption, attempt_dir):
    """The archived records of ``attempt_dir`` (the archived attempt, or a copy of it) that differ from adoption.json's
    archived_sha1: a record file it does not list, one it lists that is gone, a sha1 that differs. [] = every record as
    adopted."""
    have, want = archived_records(attempt_dir), adoption['archived_sha1']
    out = [f'{k}: not in {ADOPTION_RECORD} (a record file added since the adoption)' for k in sorted(set(have) - set(want))]
    out += [f'{k}: listed in {ADOPTION_RECORD}, absent' for k in sorted(set(want) - set(have))]
    for k in sorted(set(have) & set(want)):
        got = _sha1_or_error(have[k])
        if got != want[k]:
            out.append(f'{k}: sha1 {got} != {want[k]} recorded at the adoption')
    return out


def overlay_files(overlay_dir):
    """[path relative to ``overlay_dir``] of every entry below it that is not a directory (a symbolic link included), sorted."""
    out = []
    for dp, dns, fns in os.walk(overlay_dir):
        out += [os.path.relpath(os.path.join(dp, n), overlay_dir) for n in fns]
        out += [os.path.relpath(os.path.join(dp, n), overlay_dir) for n in dns if os.path.islink(os.path.join(dp, n))]
    return sorted(out)


def overlay_mismatches(adoption, overlay_dir):
    """The files of an overlay that differ from adoption.json's overlay_sha1 (the overlay is written once, never rewritten): a
    file it does not list (ADOPTION_RECORD aside), one it lists that is gone, a symbolic link or not a regular file, a sha1
    that differs. [] = the overlay as adopted."""
    have, want = set(overlay_files(overlay_dir)) - {ADOPTION_RECORD}, adoption['overlay_sha1']
    out = [f'{ADOPTION_RECORD}: a symbolic link'] if os.path.islink(os.path.join(overlay_dir, ADOPTION_RECORD)) else []
    out += [f'{k}: not in {ADOPTION_RECORD}' for k in sorted(have - set(want))]
    out += [f'{k}: listed in {ADOPTION_RECORD}, absent' for k in sorted(set(want) - have)]
    for k in sorted(have & set(want)):
        p = os.path.join(overlay_dir, k)
        if os.path.islink(p) or not os.path.isfile(p):
            out.append(f'{k}: a symbolic link or not a regular file')
            continue
        got = _sha1_or_error(p)
        if got != want[k]:
            out.append(f'{k}: sha1 {got} != {want[k]} recorded at the adoption')
    return out


def f(x):
    """p3s2_conform.f: float, or nan."""
    try:
        return float(x)
    except Exception:
        return np.nan


def band_class(band):
    """p3s2_conform.bclass: a subband's wideband class (Red, Green, Blue); any other name is returned as given."""
    b = band.replace('MHz', '')
    for cls, subs in CFG.catalog.BAND_CLASS.items():
        if f'{b}MHz' in subs:
            return cls
    return band


# ---------------------------------------------------------------------------------------------------------------------
# elevation floor (p3s2_conform.py:_deep_mid_el, :500-504; Gregg 2026-10-06 "3. (c)")
# ---------------------------------------------------------------------------------------------------------------------

def _elevation(lstdeg, ra, dec):
    """Elevation (deg) of (RA, Dec) at local sidereal angle `lstdeg` (scalars or arrays; arrays give an array)."""
    hr = np.radians(lstdeg - ra); dr = np.radians(dec); lat = np.radians(CFG.catalog.SITE_LAT_DEG['conform_mid_el'])
    return np.degrees(np.arcsin(np.sin(dr) * np.sin(lat) + np.cos(dr) * np.cos(lat) * np.cos(hr)))


def mid_hour_elevation(lst, ra, dec):
    """Elevation (deg) at the LST hour's mid-point (LST + 0.5 h) - production's convention, the deep tables' too."""
    return float(_elevation(15.0 * (int(lst.rstrip('h')) + 0.5), ra, dec))


def mid_hour_elevations(lst, ra, dec):
    """mid_hour_elevation over arrays (the elevation that chooses a detection's elevation-band table)."""
    return _elevation(15.0 * (int(lst.rstrip('h')) + 0.5), np.asarray(ra), np.asarray(dec))


@functools.lru_cache(maxsize=8192)
def frame_mid_lst_deg(date_obs, date_end):
    """Apparent local sidereal time (deg) at OVRO at the frame's mid-time (a pure function of the two times: memoized - the
    search and the check ask it once per detection of a frame)."""
    from astropy.time import Time
    import astropy.units as u
    t0, t1 = Time(date_obs), Time(date_end)
    tm = t0 + (t1 - t0) * 0.5
    return float(tm.sidereal_time('apparent', longitude=CFG.catalog.SITE_LON_DEG * u.deg).deg)


@functools.lru_cache(maxsize=8192)
def frame_mid_unix(date_obs, date_end):
    """The frame's mid-time (unix s, utc): core/astrometry.frame_mid_utc of its (DATE-OBS, DATE-END); memoized as
    frame_mid_lst_deg. ValueError when either is missing or the end precedes the start."""
    from exopipe.phase3.core import astrometry as A
    return float(A.frame_mid_utc(date_obs, date_end).unix)


def _function(function):
    function = function or _cc().DEEP_ELEV_FUNCTION
    if function not in ELEV_FUNCTIONS:
        raise ValueError(f'catalog_conform.DEEP_ELEV_FUNCTION {function!r}: one of {ELEV_FUNCTIONS}')
    return function


def deep_elevation(lst, ra, dec, epoch=None, frame_time=None, function=None):
    """(elevation deg, the words naming the time) of the deep FLOOR under catalog_conform.DEEP_ELEV_EPOCH and
    DEEP_ELEV_FUNCTION (or `epoch` / `function`: the engine passes the step's values, engine_elev_epoch and
    engine_elev_function). 'frame-mid' needs the frame's (DATE-OBS, DATE-END); without them it refuses - an elevation it could
    not judge is never a pass. 'frame-mid' + 'exact-altaz': core/astrometry.elevation_exact_deg at the frame's mid-time;
    'frame-mid' + 'formula': the formula at the apparent LST of the mid-time; 'mid-hour' (production's convention, which has
    no instant): the formula at LST + 0.5 h, whatever the function."""
    epoch = epoch or _cc().DEEP_ELEV_EPOCH
    function = _function(function)
    if epoch == 'mid-hour':
        return mid_hour_elevation(lst, ra, dec), 'at mid-hour'
    if epoch == 'frame-mid':
        if not frame_time:
            raise ValueError(f'{lst}: the frame-mid elevation needs the frame\'s DATE-OBS/DATE-END')
        if function == 'exact-altaz':
            from exopipe.phase3.core import astrometry as A
            return float(A.elevation_exact_deg(ra, dec, frame_mid_unix(*frame_time))[0]), 'at the frame mid-time'
        return float(_elevation(frame_mid_lst_deg(*frame_time), ra, dec)), 'at the frame mid-time'
    raise ValueError(f'catalog_conform.DEEP_ELEV_EPOCH {epoch!r}: one of {ELEV_EPOCHS}')


def deep_elevations(lst, ra, dec, frame_times, epoch=None, function=None):
    """deep_elevation's values over arrays (one frame time (DATE-OBS, DATE-END) per position): one exact AltAz evaluation per
    distinct frame (the check judges a whole attempt; one call per row would cost ~3 ms each). numpy array of deg."""
    epoch = epoch or _cc().DEEP_ELEV_EPOCH
    function = _function(function)
    ra, dec = np.asarray(ra, float), np.asarray(dec, float)
    if epoch == 'mid-hour':
        return _elevation(15.0 * (int(lst.rstrip('h')) + 0.5), ra, dec)
    if epoch != 'frame-mid':
        raise ValueError(f'catalog_conform.DEEP_ELEV_EPOCH {epoch!r}: one of {ELEV_EPOCHS}')
    if any(not ft for ft in frame_times):
        raise ValueError(f'{lst}: the frame-mid elevation needs every frame\'s DATE-OBS/DATE-END')
    if function == 'exact-altaz':
        from exopipe.phase3.core import astrometry as A
        return A.elevation_exact_deg(ra, dec, np.array([frame_mid_unix(*ft) for ft in frame_times], float))
    return _elevation(np.array([frame_mid_lst_deg(*ft) for ft in frame_times], float), ra, dec)


def deep_band_elevation(lst, ra, dec, epoch=None, frame_time=None):
    """The elevation that keys the bright-source table's band: the FORMULA at the floor's time (deep_elevation with
    function 'formula'), whatever DEEP_ELEV_FUNCTION is - the band tables were derived and recorded with it (the
    exact-elevation design, 2026-12-19: the floor moves to the exact elevation, the band key does not). deep_table_key gives
    the value the band is chosen with."""
    return deep_elevation(lst, ra, dec, epoch=epoch, frame_time=frame_time, function='formula')[0]


class TableKeyRefused(RuntimeError):
    """deep_table_key found a row the exact floor keeps that no band can judge."""


def deep_table_key(band_el, floor_el, epoch=None, function=None):
    """The elevation (deg) that CHOOSES the bright-source table's band of a detection, from its formula elevation ``band_el``
    (deep_band_elevation) and its floor elevation ``floor_el`` (deep_elevation), scalars or arrays; ``epoch`` / ``function`` as
    deep_elevation's. It is ``band_el``, but for one case (DECISION-20261222-DEEP-BRIGHT-SOURCE-TABLE-BAND-KEY-CLAMPED-LIKE-
    TENMIN): under 'frame-mid' + 'exact-altaz' the floor and the key are two elevations of one instant, and a row the floor
    keeps can have a formula elevation below the lowest band's lower edge. No band holds it, and parent_curve_table would judge
    it by the all-elevation table, which has other radii. Such a row's key is the lowest band's lower edge when its formula
    elevation is at least catalog_conform.DEEP_TABLE_CLAMP_MIN_DEG; below that the two elevations contradict each other:
    TableKeyRefused, as when the lowest edge is not the floor. A row the floor removes is returned as it is (no table judges
    it). Under 'mid-hour' or 'formula' the floor's elevation is the key: ``band_el`` for every row.
    Only the choice of the band uses this value; the pulsar test's systematic keeps the row's own elevation (parent_curve_table
    .removals, band_elev), and the gate ledger's table_key names the table applied."""
    epoch, function, c = epoch or _cc().DEEP_ELEV_EPOCH, _function(function), _cc()
    if epoch not in ELEV_EPOCHS:
        raise ValueError(f'catalog_conform.DEEP_ELEV_EPOCH {epoch!r}: one of {ELEV_EPOCHS}')
    el, fl = np.array(band_el, float), np.asarray(floor_el, float)      # el: a copy
    if el.shape != fl.shape:
        raise ValueError(f'deep_table_key: {el.shape} formula elevations, {fl.shape} floor elevations')
    if epoch == 'frame-mid' and function == 'exact-altaz':
        from exopipe.phase3.lib.search import parent_curve_table as PCT
        edge, floor, lowest = float(PCT.ELEV_BANDS[0][0]), float(c.DEEP_ELEV_FLOOR_DEG), float(c.DEEP_TABLE_CLAMP_MIN_DEG)
        m = ~(fl < floor) & (el < edge)                                 # kept by the floor (elevation_reason), in no band
        if m.any():
            if edge != floor:
                raise TableKeyRefused(f'{int(m.sum())} row(s) the floor keeps are below the lowest band of the bright-source '
                                      f'table, whose edge {edge:g} deg is not the floor {floor:g} deg - REFUSING')
            if (el[m] < lowest).any():
                raise TableKeyRefused(f'{int((el[m] < lowest).sum())} row(s) at an exact elevation of at least {floor:g} deg have '
                                      f'a formula elevation below {lowest:g} deg (lowest {el[m].min():.3f} deg): more than '
                                      f'precession can make (catalog_conform.DEEP_TABLE_CLAMP_MIN_DEG) - REFUSING')
            el[m] = edge
    return float(el) if el.ndim == 0 else el


def engine_elev_function():
    """The floor's elevation function in the engine child: the step's value (ELEV_FUNCTION_ENV), which every launcher sets from
    catalog_conform.DEEP_ELEV_FUNCTION (the search step's deep_step.engine_env, the frames step's deep_engine.child_env, the test
    harnesses). Unset, empty or not one of ELEV_FUNCTIONS REFUSES (RuntimeError): the engine never falls back to a function the
    step did not hand it (the review of 2026-12-19: a launcher without the variable judged the formula silently)."""
    v = os.environ.get(ELEV_FUNCTION_ENV)
    if v not in ELEV_FUNCTIONS:
        raise RuntimeError(f'{ELEV_FUNCTION_ENV} = {v!r} ' + ('(unset: the launcher did not hand the engine the floor\'s '
                                                               'function)' if v is None else f'is not one of {ELEV_FUNCTIONS}')
                           + ' - REFUSING')
    return v


def engine_elev_epoch():
    """The elevation convention in the engine child: the step's value (ELEV_EPOCH_ENV, set by the search and frames steps from
    catalog_conform.DEEP_ELEV_EPOCH), else the config; an unknown value refuses (RuntimeError, as search_rules). Only the
    engine reads the variable - every other caller of deep_elevation takes its own config."""
    v = os.environ.get(ELEV_EPOCH_ENV) or _cc().DEEP_ELEV_EPOCH
    if v not in ELEV_EPOCHS:
        raise RuntimeError(f'{ELEV_EPOCH_ENV} / catalog_conform.DEEP_ELEV_EPOCH = {v!r} is not one of {ELEV_EPOCHS} - REFUSING')
    return v


def elevation_reason(el, words, floor=None):
    floor = _cc().DEEP_ELEV_FLOOR_DEG if floor is None else floor
    if el < floor:
        return f'elevation {el:.1f} deg {words} < the deep floor {floor:g} deg (Gregg 2026-10-06)'
    return ''


# ---------------------------------------------------------------------------------------------------------------------
# daytime gate (p3s2_conform.py:309-358, :505-511; snapshot chat ruling 2026-09-26, Gregg 2026-09-27)
# ---------------------------------------------------------------------------------------------------------------------

def _ovro():
    from astropy.coordinates import EarthLocation
    import astropy.units as u
    return EarthLocation(lat=CFG.catalog.SITE_LAT_DEG['conform'] * u.deg, lon=CFG.catalog.SITE_LON_DEG * u.deg,
                         height=CFG.catalog.SITE_HEIGHT_M['conform'] * u.m)


def solar_quarantine(path):
    """{(lst, date): {subband MHz numbers}} the solar contamination audit QUARANTINEs; refuses without the audit."""
    if not os.path.exists(path):
        raise SystemExit(f'conform: daytime gate has no solar audit {path} - REFUSING')
    q = collections.defaultdict(set)
    for r in csv.DictReader(open(path)):
        if r['verdict'] == 'QUARANTINE':
            q[(r['lst'], r['date'])].add(r['subband'].replace('MHz', ''))
    return q


def quarantined(quar, lst, band, date):
    """A subband frame is flagged when its own subband is quarantined, a wideband frame when any constituent is (the
    is_excluded rule)."""
    q = quar.get((lst, date), set()); b = band.replace('MHz', '')
    if f'{b}MHz' in {s for subs in CFG.catalog.BAND_CLASS.values() for s in subs}:
        return b in q
    return any(band_class(s) == b or b == 'Full' for s in q)


def daytime_verdicts(frame_times, quar):
    """{frame key (stokes, lst, band, date): '' admitted, else the refusal} for every key of `frame_times`
    ({key: (DATE-OBS, DATE-END)}). The Sun's elevation at the frame's start, 1/4, mid, 3/4 and end: above the horizon at
    any sample refuses in every band; twilight (to -12 deg rising, -18 deg setting) refuses in a quarantined band/night, in
    production's words, and since 2026-12-27 in every other band too (Gregg; sun_limits.refusals). A one-hour frame of which
    only a part lies in twilight: catalog_conform.SUN_HOUR_PARTLY_OUTSIDE."""
    from astropy.coordinates import get_sun, AltAz
    from astropy.time import Time
    c = _cc()
    out = {}
    fk = sorted(frame_times)
    if not fk:
        return out
    ovro = _ovro()
    t0 = Time([frame_times[k][0] for k in fk]); t1 = Time([frame_times[k][1] for k in fk])
    fr = np.array(c.DAYTIME_SAMPLES)
    ts = t0[:, None] + (t1 - t0)[:, None] * fr[None, :]
    el = get_sun(ts).transform_to(AltAz(obstime=ts, location=ovro)).alt.deg
    limits = sun_limits.refusals([frame_times[k][0] for k in fk], [frame_times[k][1] for k in fk], c.SUN_HOUR_PARTLY_OUTSIDE)
    for k, e, twilight in zip(fk, el, limits):
        thr = c.TWILIGHT_RISING_DEG if e[-1] > e[0] else c.TWILIGHT_SETTING_DEG
        if e.max() > 0:
            out[k] = f'daytime: Sun {e.min():.1f} to {e.max():.1f} deg over the frame (solar gate 2026-09-26/27)'
        elif e.max() > thr and quarantined(quar, k[1], k[2], k[3]):
            out[k] = f'twilight in a solar-audit QUARANTINE band: Sun to {e.max():.1f} deg (solar gate 2026-09-26/27)'
        else:
            out[k] = twilight
    return out


DAYTIME_UNREADABLE = 'daytime gate: frame DATE-OBS/DATE-END unreadable - cannot be judged, refused'


def daytime_candidate_frames(lst, scope, ebase, dates, resid, skip):
    """{(Stokes, lst, scope, date): Stage-1 product path} - the frames the search's daytime gate judges: each Stokes'
    searched nights (``dates`` with a residual of that Stokes in ``resid[Stokes]`` - not the other nights an admitted
    night's stack needs) that no other gate refused (``skip[Stokes]`` - a frame refused there is not searched anyway)."""
    return {(st, lst, scope, d): f'{ebase}/subtracted/{d}_{st}_sub_{scope}.fits'
            for st in ('I', 'V') for d in dates if d in resid[st] and d not in skip[st]}


def product_times(path):
    """(DATE-OBS, DATE-END) of an epoch's Stage-1 product - the time block its archived search frame carries
    (deep_search._archive_frame_header: DATE-END, else DATE-OBS + DURATION) - or None when it cannot be read."""
    from astropy.io import fits
    from astropy.time import Time, TimeDelta
    try:
        h = fits.getheader(path)
        t0, t1 = h.get('DATE-OBS'), h.get('DATE-END')
        if t1 is None and t0 is not None and h.get('DURATION'):
            t1 = (Time(t0) + TimeDelta(float(h['DURATION']), format='sec')).isot
        if t0 is None or t1 is None:
            return None
        Time(str(t0)); Time(str(t1))
        return str(t0), str(t1)
    except Exception:
        return None


def daytime_frames(frames, quar=None):
    """{(Stokes, date): the refusal} of the frames ({(Stokes, lst, band, date): Stage-1 product path}) the daytime gate refuses:
    the Sun up at any of the frame's five samples, twilight (in any band), or times that cannot be read - the
    conformance's rule (daytime_verdicts), applied by the search to each frame before it is searched (B-02 step 3a). The
    quarantine bands from the solar audit the search step names (EXOPIPE3_SOLAR_AUDIT = search_tables.SOLAR_AUDIT, pinned by
    md5 at the step's gate G2), else - a process no step started - the config's."""
    if quar is None:
        audit = os.environ.get(AUDIT_ENV)
        if audit is None:
            audit = CFG.search_tables.SOLAR_AUDIT
        try:
            quar = solar_quarantine(audit)
        except SystemExit as e:                   # the conformance's words; in the search a refusal of the cell
            raise RuntimeError(str(e))
    times, out = {}, {}
    for k, p in frames.items():
        t = product_times(p)
        if t is None:
            out[(k[0], k[3])] = DAYTIME_UNREADABLE
        else:
            times[k] = t
    for k, why in daytime_verdicts(times, quar).items():
        if why:
            out[(k[0], k[3])] = why
    return out


# ---------------------------------------------------------------------------------------------------------------------
# Jupiter track (p3s2_conform.py:279-307, :512-518; Gregg 2026-09-18)
# ---------------------------------------------------------------------------------------------------------------------

def jupiter_track(lst, weights_path, nights=None, skipped=None):
    """[(RA, Dec, night)] of Jupiter at the cell's mid-hour on every night its master co-adds (deep: in_master 1;
    'all weighted': every row of weights.csv) when Jupiter is above JUPITER_TRACK_MIN_ALT_DEG then. Production's conformance
    leaves out, silently, a night whose position fails and every night when weights.csv is missing; a list given as
    ``skipped`` receives them (the search names them: B-30 site fallbacks.SEARCH_JUPITER_TRACK_FALLBACK)."""
    from astropy.coordinates import get_body, SkyCoord, AltAz
    from astropy.time import Time
    import astropy.units as u
    c = _cc()
    nights = nights or c.JUPITER_TRACK_NIGHTS['deep']
    pts = []
    if not (weights_path and os.path.exists(weights_path)):
        if skipped is not None:
            skipped.append(f'every night (no {weights_path})')
        return pts
    ovro = _ovro()
    lh = int(lst.rstrip('h'))
    for r_ in csv.DictReader(open(weights_path)):
        if nights == 'in_master' and r_.get('in_master') != '1':
            continue
        try:
            t = Time(f"{r_['date']}T00:00:00") + np.arange(0, 24, c.JUPITER_TRACK_STEP_H) * u.hour
            lst_t = t.sidereal_time('apparent', longitude=ovro.lon).hour
            i = int(np.argmin(np.abs(((lst_t - (lh + 0.5) + 12) % 24) - 12))); tm = t[i]
            jb = get_body('jupiter', tm, ovro); j = SkyCoord(jb.ra, jb.dec)
            if j.transform_to(AltAz(obstime=tm, location=ovro)).alt.deg < c.JUPITER_TRACK_MIN_ALT_DEG:
                continue
            pts.append((float(j.ra.deg), float(j.dec.deg), r_['date']))
        except Exception as e:
            if skipped is not None:
                skipped.append(f"{r_.get('date')} ({type(e).__name__}: {e})")
            continue
    return pts


def jupiter_track_radius(band):
    return _cc().JUPITER_TRACK_RADIUS_DEG.get(band_class(band), 0.5)


def jupiter_track_hit(ra, dec, band, pts):
    """The first co-added night whose Jupiter position lies within the band's radius of (ra, dec) (flat-sky separation), or
    None."""
    jr = jupiter_track_radius(band)
    return next((d_ for (jra, jdec, d_) in pts
                 if np.hypot(((jra - ra + 180.0) % 360.0 - 180.0) * np.cos(np.radians(dec)), jdec - dec) < jr), None)


REMOVED_INPUT_COLS = ('jupiter_track_sep_deg', 'jupiter_track_night', 'jupiter_track_radius_deg', 'frame_noise',
                      'cell_median_noise', 'noise_ratio')


def jupiter_track_record(ra, dec, band, pts):
    """The inputs a Jupiter-track removal records (p3s2_conform.py 5d29e25, 2026-10-17: re-filter without re-search):
    {jupiter_track_sep_deg: the flat-sky separation to Jupiter on the night named (min over that night's track points, 4
    places), jupiter_track_night, jupiter_track_radius_deg}; {} when no night hits."""
    hit = jupiter_track_hit(ra, dec, band, pts)
    if not hit:
        return {}
    js = min(np.hypot(((jra - ra + 180.0) % 360.0 - 180.0) * np.cos(np.radians(dec)), jdec - dec) for (jra, jdec, d_) in pts
             if d_ == hit)
    return {'jupiter_track_sep_deg': round(float(js), 4), 'jupiter_track_night': hit,
            'jupiter_track_radius_deg': jupiter_track_radius(band)}


def jupiter_track_reason(ra, dec, band, pts):
    """jupiter_track_hit as the conformance's words ('' when none)."""
    hit = jupiter_track_hit(ra, dec, band, pts)
    if hit:
        return f'jupiter-track: within {jupiter_track_radius(band)} deg of Jupiter on co-added night {hit} (Gregg 2026-09-18)'
    return ''


# ---------------------------------------------------------------------------------------------------------------------
# 3x per-Stokes noise epochs (p3s2_conform.py:125-174, :522-525; Gregg 2026-09-05)
# ---------------------------------------------------------------------------------------------------------------------

def noise_outliers(values, x=None, min_n=None):
    """The dates whose value exceeds x times the median over `values` ({date: value}); none with fewer than min_n."""
    c = _cc()
    x = c.SANITY_X if x is None else x
    min_n = c.SANITY_MIN_NIGHTS if min_n is None else min_n
    if len(values) < min_n:
        return set()
    med = float(np.median(list(values.values())))
    return {d for d, v in values.items() if v > x * med}


def weights_qa3(weights_path):
    """{date: qa3_rms_mjy} of a cell's weights.csv (every row whose value parses)."""
    vals = {}
    for r in csv.DictReader(open(weights_path)):
        try:
            vals[r['date']] = float(r['qa3_rms_mjy'])
        except (TypeError, ValueError, KeyError):
            pass
    return vals


def noise_reason(stokes):
    return f'epoch refused: {stokes} frame noise > {_cc().SANITY_X:.0f}x cell median (Gregg 2026-09-05)'


# ---------------------------------------------------------------------------------------------------------------------
# row-line (p3s2_conform.py:176-190, :526-529; Gregg 2026-09-05) and the backing test (:83-103; 2026-09-05)
# ---------------------------------------------------------------------------------------------------------------------

def rowline_members(points, min_n=None):
    """[(RA, Dec)] of the finals ([(pix_y, RA, Dec)] of one Stokes, cell and epoch) that lie min_n or more on one pixel
    row +/-1."""
    min_n = _cc().ROWLINE_MIN if min_n is None else min_n
    if len(points) < min_n:
        return []
    ys = np.array([p[0] for p in points]); hit = set()
    for y in set(ys.tolist()):
        m = np.where(np.abs(ys - y) <= 1)[0]
        if len(m) >= min_n:
            hit.update(m.tolist())
    return [(points[i][1], points[i][2]) for i in hit]


def rowline_reason(ra, dec, members):
    if members:
        a = np.array(members); dra = (a[:, 0] - ra + 180.0) % 360.0 - 180.0
        if (np.sqrt(dra ** 2 * np.cos(np.radians(dec)) ** 2 + (a[:, 1] - dec) ** 2) < _cc().ROWLINE_MATCH_DEG).any():
            return f'row-line: >= {_cc().ROWLINE_MIN} finals of this epoch on one pixel row (Gregg 2026-09-05)'
    return ''


def backed_rows(rows_by_key, finals_by_key, cap=None):
    """Indices of the catalogue rows ({key: [(index, RA, Dec)]}) matched one-to-one to a final ledger row of their key by
    nearest position within `cap` deg (RA-wrapped) - the merge gate's rule."""
    cap = CFG.catalog_merge.BACKING_CAP_DEG if cap is None else cap
    backed = set()
    for key, crows in rows_by_key.items():
        fl = finals_by_key.get(key, [])
        if not fl:
            continue
        a = np.array(fl); pairs = []
        for i, ra, dec in crows:
            dra = (a[:, 0] - ra + 180.0) % 360.0 - 180.0
            d = np.sqrt(dra ** 2 * np.cos(np.radians(dec)) ** 2 + (a[:, 1] - dec) ** 2)
            for fi in np.where(d < cap)[0]:
                pairs.append((d[fi], i, int(fi)))
        pairs.sort(); uc = set(); uf = set()
        for d, i, fi in pairs:
            if i in uc or fi in uf:
                continue
            uc.add(i); uf.add(fi); backed.add(i)
    return backed


UNBACKED = 'no final gate-ledger verdict (crashed attempt, audit R-08)'
DUPLICATE = 'duplicate (cell executed twice, audit R-07)'
EXCLUDED = 'excluded epoch (data_decisions at publish time; CLAUDE.md S2)'


# ---------------------------------------------------------------------------------------------------------------------
# size and axis ratio above 8 sigma (p3s2_conform.py:536-566; Gregg 2026-09-04/05, D8 2026-10-13)
# ---------------------------------------------------------------------------------------------------------------------

def size_axis(r, bmaj_deg=None, beam_ratio=None, size_step=None, rule='production'):
    """(the row's conformed size/axis columns, the removal words or ''): keeps the search's own size_beams / axis_norm
    (D8); a row without them gets FWHM / its searched frame's BMAJ and axis ratio / the frame beam's BMAJ/BMIN.
    ``rule`` the size / axis rule the row's attempt was searched under (lib/search/size_rule.read_run_record): under
    'envelope' the search's rule at every S/N decided (R-GREGG-20261022-ALL-APPROVED-SIZE-GATE-READMISSION-SUBAGENTS) and the
    fixed size threshold here removes nothing (a size above it is flagged as kept); the fixed AXIS step follows
    catalog_conform.CONFORM_AXIS_UNDER_RULE (size_rule.conform_axis_step): 'replace' (ruled, size_rule.PULSAR_DECISION: the
    rule alone) - flagged as kept; 'second_gate' (production's behavior, the parity file) - it stands, a second gate above 8
    sigma, removing in production's words. The columns are the same either way."""
    c = _cc()
    size_step = c.SIZE_STEP['deep'] if size_step is None else size_step
    if rule not in ('production', 'envelope'):
        raise RuntimeError(f'size_axis: size rule {rule!r} is not production or envelope - REFUSING')
    from exopipe.phase3.lib.search import size_rule as _SZ
    axis_off = not _SZ.conform_axis_step(rule)          # 'envelope' under 'replace' only
    cols = {}
    ratio = f(r.get('size_beams'))
    if np.isnan(ratio):
        ratio = f(r.get('fwhm_maj_arcmin')) / (bmaj_deg * 60.0) if bmaj_deg else float('nan')
    cols['c50_mjy'] = ''
    cols['size_beams'] = '' if np.isnan(ratio) else round(ratio, 2)
    cols['size_flag'] = ''
    if size_step and abs(f(r['snr'])) > c.SIZE_SNR and not np.isnan(ratio):
        if ratio > c.SIZE_REMOVE_BEAMS and rule == 'envelope':
            cols['size_flag'] = f'size > {c.SIZE_REMOVE_BEAMS} beams (kept: point-like at its S/N by the size / axis rule)'
        elif ratio > c.SIZE_REMOVE_BEAMS:
            return cols, (f'gaussfit size {ratio:.2f} beams > {c.SIZE_REMOVE_BEAMS} above {c.SIZE_SNR} sigma '
                          f'(Gregg 2026-09-04)')
        elif ratio > c.SIZE_FLAG_BEAMS:
            cols['size_flag'] = f'size {c.SIZE_FLAG_BEAMS}-{c.SIZE_REMOVE_BEAMS} beams'
    ar = f(r.get('axis_ratio'))
    an = f(r.get('axis_norm'))
    cols['axis_norm'] = round(an, 2) if not np.isnan(an) else ('' if (not beam_ratio or np.isnan(ar)) else round(ar / beam_ratio, 2))
    cols['axis_flag'] = ''
    if cols['axis_norm'] != '' and abs(f(r['snr'])) > c.SIZE_SNR:
        if cols['axis_norm'] > c.AXIS_REMOVE and axis_off:
            cols['axis_flag'] = f'axis > {c.AXIS_REMOVE} x beam (kept: point-like at its S/N by the size / axis rule)'
        elif cols['axis_norm'] > c.AXIS_REMOVE:
            return cols, f'axis ratio {cols["axis_norm"]} x beam > {c.AXIS_REMOVE} above {c.SIZE_SNR} sigma (Gregg 2026-09-05)'
        elif cols['axis_norm'] > c.AXIS_FLAG:
            cols['axis_flag'] = f'axis {c.AXIS_FLAG}-{c.AXIS_REMOVE} x beam'
    return cols, ''


SIZE_LIMIT_OVER = ('size less its error', 'axis ratio')        # what a Stokes V size limit found too large


def size_limit_reason(verdict, value, limit, snr):
    """The removal words of the Stokes V size limits judged on a searched attempt (size_rule.judge_recorded): the verdict
    'gaussfit-size' or 'axis-ratio', the value and its limit in beams, and the fitted S/N the limit was read at."""
    over = SIZE_LIMIT_OVER[0] if verdict == 'gaussfit-size' else SIZE_LIMIT_OVER[1]
    return f'size limit (Stokes V): {over} {value:.3f} x beam > {limit:.3f} at fitted S/N {snr:.2f} (Gregg 2026-12-25)'


# ---------------------------------------------------------------------------------------------------------------------
# bright-source table (p3s2_conform.py:191-276; Gregg 2026-09-05/06, 2026-09-23/24, 2026-10-01, 2026-10-04)
# ---------------------------------------------------------------------------------------------------------------------

def cell_frame_noise(raw):
    """{(lst, band, Stokes): the median over its rows of |peak_jy / global_snr|} - the cell's median frame noise, the
    denominator of S the deep tables were derived with (p3s3_curve_derive.py:10-11)."""
    rms = {}
    for r in raw:
        try:
            rms.setdefault((r['lst'], r['band'], r['stokes']), []).append(abs(f(r['peak_jy'])) / abs(f(r['global_snr'])))
        except Exception:
            pass
    return {k: float(np.nanmedian(v)) for k, v in rms.items()}


def table_cuts(raw, G, PCT, noise, elev_bands=None):
    """{row index: (cut, note)} under the per-band, per-Stokes table of each (cell, Stokes, night): parents from the Robust
    -0.75 master catalogue, S over `noise` ({(lst, band, Stokes): Jy}), distances in the searched epoch frame's beam about
    the master's phase centre, the elevation-band table of each row's mid-hour elevation. G = gate_inputs, PCT =
    parent_curve_table (both refuse, never fall back)."""
    c = _cc()
    elev_bands = c.TABLE_ELEV['deep'] if elev_bands is None else elev_bands
    groups = collections.defaultdict(list)
    for i, r in enumerate(raw):
        groups[(r['lst'], r['band'], r['stokes'], r['date'])].append(i)
    cut = {}
    for gk, idx in groups.items():
        l, b, s = gk[:3]
        ra = np.array([f(raw[i]['ra']) for i in idx]); de = np.array([f(raw[i]['dec']) for i in idx])
        el = mid_hour_elevations(l, ra, de) if elev_bands else None
        cuts, notes = PCT.removals(s, b, G.parents(l, b), noise.get((l, b, s), 0.0), G.deep_target_beam(l, b, gk[3][:10], s),
                                   ra, de, elev=el, phase_centre=G.phase_centre(l, b))
        for i, x, nn in zip(idx, cuts, notes):
            cut[i] = (bool(x), nn)
    return cut


def table_reason(note):
    return f'per-band per-Stokes table: {note} (Gregg 2026-09-05/06)'


# ---------------------------------------------------------------------------------------------------------------------
# B-02 step 3b: what the search's rules read (R-REFACTOR-20261016-B02-CONVENTIONS; B02_DESIGN.md "Step 3b")
# ---------------------------------------------------------------------------------------------------------------------

def _pos(x):
    return x is not None and np.isfinite(float(x)) and float(x) > 0


def card_value(x):
    """x (Jy) as a FITS card gives it back: rounded to 9 decimals, then through astropy's card formatting (which shortens a
    long fixed-notation value: below 1 mJy some 9-decimal values change in their last digits) - so a rule's number and the
    frame's card are the same number."""
    from astropy.io import fits
    if not np.isfinite(float(x)):                # a FITS card cannot hold it (the header writer omits such a card)
        return float(x)
    return float(fits.Card.fromstring(fits.Card('NOISE', round(float(x), 9)).image).value)


def median_noise(values):
    """The median (Jy, as a card gives it back: card_value) of the finite positive values; None without one."""
    v = [float(x) for x in values if _pos(x)]
    return card_value(np.median(v)) if v else None


def derivation_elevation(lst, ra, dec):
    """Elevation (deg) at the LST hour's mid-point exactly as the table derivation computes it (ops/p3s3_curve_derive.py:72-76,
    elevation(): 90 - the zenith angle from (15 x (LST + 0.5) deg, the site latitude of phase3_snapshot_chain.OVRO))."""
    zra, zdec = 15.0 * (int(lst[:-1]) + 0.5), CFG.catalog.SITE_LAT_DEG['snapshot_chain']
    c = (math.sin(math.radians(dec)) * math.sin(math.radians(zdec)) +
         math.cos(math.radians(dec)) * math.cos(math.radians(zdec)) * math.cos(math.radians(ra - zra)))
    return 90.0 - math.degrees(math.acos(max(-1.0, min(1.0, c))))


def table_noise_rms(row, lst):
    """|peak_jy / global_snr| of one gate-ledger row (a dict of ledger columns, values as the CSV holds them) when the bright-
    source table's derivation harvests it, else None - ops/p3s3_curve_derive.py load_harvest (:77-112), the deep singles
    tables' derivations (2026-10-01, 2026-10-06: every row of the published attempts' v_deep_ledger.csv, vetoed or not):
    snr, ra and dec numbers; |snr| >= catalog_conform.DEEP_TABLE_NOISE_SNR_FLOOR (their --floor); ra, dec finite; elevation at
    mid-hour (derivation_elevation) >= DEEP_TABLE_NOISE_ELEV_FLOOR_DEG (gate_inputs.DEEP_ELEV_FLOOR_DEG when they ran);
    global_snr and peak_jy non-zero numbers. Decision (3) of R-REFACTOR-20261016-B02-CONVENTIONS: "The bright-source table is
    applied with the inputs it was derived with". A row whose S/N, peak or global S/N is NaN is harvested as the derivation
    harvests it (NaN is a non-zero number: its ratio is NaN, the cell's median NaN - load_harvest's d['g'] - and the
    derivation leaves the cell out, derive's "not np.isfinite(d['g']) or d['g'] <= 0"); the search refuses such a frame
    (table_noise_usable)."""
    c = _cc()
    try:
        snr = float(row['snr']); ra = float(row['ra']); dec = float(row['dec'])
    except (ValueError, KeyError, TypeError):
        return None
    if abs(snr) < c.DEEP_TABLE_NOISE_SNR_FLOOR or not (np.isfinite(ra) and np.isfinite(dec)):
        return None
    if derivation_elevation(lst, ra, dec) < c.DEEP_TABLE_NOISE_ELEV_FLOOR_DEG:
        return None
    try:
        gs = float(row.get('global_snr') or 0); pk = abs(float(row.get('peak_jy') or 0))
    except (ValueError, TypeError):
        return None
    return pk / abs(gs) if gs and pk else None


def ledger_rms(rows, lst, scope):
    """{Stokes: {night: [table_noise_rms of each harvested row]}} of gate-ledger rows (dicts) of the cell (lst, scope); a row of
    another cell is left out (an attempt's ledger holds its own cell only)."""
    out = {}
    for r in rows:
        if r.get('lst') != lst or r.get('scope') != scope:
            continue
        x = table_noise_rms(r, lst)
        if x is not None:
            out.setdefault(r['stokes'], {}).setdefault(r['date'], []).append(x)
    return out


def median_rms(values):
    """The derivation's median (Jy): float(np.median) of the values (p3s3_curve_derive.py:112), None without one; NaN when a
    value is NaN, as there."""
    return float(np.median(values)) if len(values) else None


def table_noise_usable(x):
    """True when ``x`` (Jy) is a noise the bright-source table can divide by: a positive finite number - the derivation's own
    condition on a cell's median (p3s3_curve_derive.py derive: "not np.isfinite(d['g']) or d['g'] <= 0" leaves the cell
    out). The refactor chat's decision (2) of 2026-11-27: a NaN noise cuts nothing (every comparison with it is false), so the
    engine refuses the frame instead and the frame_noise content test fails such a record."""
    return x is not None and bool(np.isfinite(x)) and x > 0


def table_noise(rms, nights, admitted, cell, base=None):
    """The noise S of the bright-source table divides by, per frame (the table's derivation inputs, decision (3)): {Stokes:
    {'population': [nights], 'n': rows, 'median': Jy or None, 'night': {night: Jy or None}}}.
    rms = ledger_rms of every gate-ledger row the run writes ({Stokes: {night: [Jy]}}); nights = {Stokes: the frames of the
    run}; admitted = {Stokes: the nights every gate before the search admitted to that Stokes' search - an image whose source
    extraction then fails stays in: the population is fixed before any extraction runs}; cell = the cell's own nights (an
    admitted night is not one). The population is the cell's admitted nights, its value the median over their harvested
    rows (the derivation's statistic: the median over detections of |peak / global S/N|) - or, for an append (``base`` =
    base_population of the attempt it appends to), the base's rows. An admitted night outside the population is judged with
    the population's rows plus its own; every other frame carries the population's median. (The V noise rule's median,
    VSANMED, is the gate's own, of the frame noise: the upper middle of the V frame noise of the cell's nights, gate-refused
    frames included - deep_search's sanity gate.)"""
    out = {}
    for st, ns in nights.items():
        adm, by = set(admitted.get(st, ())), rms.get(st, {})
        if base is not None:
            pop_d, pop_v = [], list(base.get(st, []))
        else:
            pop_d = sorted(d for d in adm if d in cell)
            pop_v = [x for d in pop_d for x in by.get(d, ())]
        m = median_rms(pop_v)
        night = {d: (median_rms(pop_v + list(by.get(d, ()))) if (d in adm and d not in pop_d) else m) for d in ns}
        out[st] = {'population': pop_d, 'n': len(pop_v), 'median': m, 'night': night}
    return out


def read_ledger(run_dir):
    """The gate-ledger rows (dicts) of a run directory's v_deep_ledger.csv; [] without one."""
    p = os.path.join(run_dir, 'v_deep_ledger.csv')
    if not os.path.exists(p):
        return []
    with open(p, newline='') as fh:
        return list(csv.DictReader(fh))


def base_population(run_dir):
    """{Stokes: [Jy]} of the attempt an append is copied from: the table_noise_rms of its gate-ledger rows of its population
    nights (its FRAME_NOISE population rows; the rows its own table noise was the median of) - or None when the run has no
    FRAME_NOISE (searched before step 3b: an append onto it refuses - deep_step.base_rules_refusal). A Stokes with population
    nights is a key (its list may be empty)."""
    p = os.path.join(run_dir, FRAME_NOISE)
    if not os.path.exists(p):
        return None
    pop, cells = {}, set()
    with open(p, newline='') as fh:
        for r in csv.DictReader(fh):
            cells.add((r['lst'], r['scope']))
            if r.get('population') == '1':
                pop.setdefault(r['stokes'], set()).add(r['date'])
    if len(cells) > 1:
        raise RuntimeError(f'{p}: rows of {len(cells)} cells - REFUSING')
    by = ledger_rms(read_ledger(run_dir), *cells.pop()) if cells else {}
    return {st: [x for d in sorted(ds) for x in by.get(st, {}).get(d, ())] for st, ds in pop.items()}


def base_vsanmed(run_dir):
    """The V noise rule's median (Jy) the attempt an append is copied from recorded on its population V rows (the cell's), or
    None: no V population row carries one (its V noise rule did not run, or the base has no V frame)."""
    p = os.path.join(run_dir, FRAME_NOISE)
    if not os.path.exists(p):
        return None
    with open(p, newline='') as fh:
        vs = {r['vsanmed_jy'] for r in csv.DictReader(fh) if r['stokes'] == 'V' and r['population'] == '1' and r['vsanmed_jy']}
    if len(vs) > 1:
        raise RuntimeError(f'{p}: {len(vs)} different V noise-rule medians on the population rows - REFUSING')
    return float(vs.pop()) if vs else None


def frame_noise_rows(lst, scope, nights, noise, admitted, tbl, vsanmed, attempt, framed=None, sanity_x=None):
    """FRAME_NOISE rows (FRAME_NOISE_COLS) of the frames of ``nights`` (this run's; with ``framed`` = {Stokes: nights}, only the
    frames the run processed): the frame's noise, whether every gate admitted it to its Stokes' search, whether it is in the
    population, the table's noise it is judged with, the V noise rule's median and its factor (V, when the rule ran)."""
    rows = []
    for st in ('I', 'V'):
        t = tbl.get(st)
        if t is None:
            continue
        for d in nights:
            if d not in noise.get(st, {}) or (framed is not None and d not in framed.get(st, ())):
                continue
            v, tb = noise[st][d], t['night'].get(d)
            vm = st == 'V' and vsanmed is not None
            rows.append([lst, scope, st, d, '' if v is None else repr(float(v)), int(d in admitted.get(st, ())),
                         int(d in t['population']), '' if tb is None else repr(tb), repr(float(vsanmed)) if vm else '',
                         repr(float(sanity_x)) if vm and sanity_x is not None else '', attempt])
    return rows


def frame_noise_summary(path, stokes):
    """The unit record's summary of a FRAME_NOISE for one Stokes: rows, admitted, population (nights), the table's noise its
    population rows carry (Jy; the population's median - table_noise) and the V noise rule's median (V)."""
    with open(path, newline='') as fh:
        R = [r for r in csv.DictReader(fh) if r['stokes'] == stokes]
    pop = [r for r in R if r['population'] == '1']
    tb = sorted({r['tblnoise_jy'] for r in pop if r['tblnoise_jy'] != ''})
    if len(tb) > 1:
        raise RuntimeError(f'{path}: {len(tb)} different table noises on the {stokes} population rows - REFUSING')
    vs = sorted({r['vsanmed_jy'] for r in R if r['vsanmed_jy']})
    return dict(rows=len(R), admitted=sum(r['admitted'] == '1' for r in R), population=len(pop),
                tblnoise_median_jy=float(tb[0]) if tb else None, vsanmed_jy=[float(x) for x in vs])


def frame_elevation(lst, ra, dec, header, epoch=None, function=None):
    """(elevation deg, the words naming its time) of the FLOOR for (ra, dec) under ``epoch`` / ``function`` (else catalog_conform's
    DEEP_ELEV_EPOCH / DEEP_ELEV_FUNCTION), the time from the archived frame's own header (DATE-OBS, DATE-END) - deep_elevation,
    the function the check re-evaluates a row with."""
    return deep_elevation(lst, ra, dec, epoch=epoch, frame_time=(str(header['DATE-OBS']), str(header['DATE-END'])),
                          function=function)


def frame_band_elevation(lst, ra, dec, header, epoch=None):
    """deep_band_elevation of (ra, dec) on the frame whose header gives the time: the formula elevation the table band's key is
    made of (deep_table_key)."""
    return deep_band_elevation(lst, ra, dec, epoch=epoch, frame_time=(str(header['DATE-OBS']), str(header['DATE-END'])))


def names_pulsar(note):
    """True when a table note names an ATNF pulsar (kept as its parent, or cut although one lies within a beam)."""
    return bool(_PSR_NOTE.search(note or ''))


# ---------------------------------------------------------------------------------------------------------------------
# pulsar-source consistency (p3s2_conform.py:359-488; Gregg 2026-09-28) - cross-cell: B-02 makes it one named stage
# ---------------------------------------------------------------------------------------------------------------------

_PSR_NOTE = re.compile(r'ATNF pulsar (.+?) (?:is the parent|within 1 beam NOT exempting)')


def pulsar_positions(path=None):
    """{ATNF common name: (RA, Dec) at the current epoch}."""
    pos = {}
    for r in csv.DictReader(open(path or CFG.catalog.PULSARS_CSV, encoding='utf-8-sig')):
        try:
            pos[(r.get('common_name') or '').strip()] = (float(r['ra_current']), float(r['dec_current']))
        except (KeyError, TypeError, ValueError):
            pass
    return pos


def _unit(ra_, de_):
    return np.array([math.cos(math.radians(de_)) * math.cos(math.radians(ra_)),
                     math.cos(math.radians(de_)) * math.sin(math.radians(ra_)), math.sin(math.radians(de_))])


def _model_error(r, LOC):
    """A row's 1-sigma position error (arcsec): source_localization.detections()'s model-error branch (C.8c, Gregg
    2026-10-14) - the merged rows carry no fitted error."""
    el = LOC.elev(r['lst'], f(r['ra']), f(r['dec']))
    stat = _cc().PULSAR_STAT_COEFF * LOC.beam_as(r['band']) / max(abs(f(r['snr'])), _cc().PULSAR_SNR_FLOOR)
    sc = LOC.SYS_SCALE.get((r['stokes'], LOC.A.band_class(r['band']) if r['band'] != 'Full' else 'Full'), 1.0)
    return math.hypot(stat, LOC.A.sys_arcmin(r['band'], el) * 60.0 * sc)


def pulsar_consistency(raw, cut, day, excluded, G, LOC, psr_pos, groups_out=None, evidence=None):
    """Groups of 2+ detections within 1 beam of a pulsar that a table decision named (kept as 'the pulsar is the parent',
    or cut because a triggering parent is not the pulsar), the daytime gate and the exclusions passed, linked by the
    association criterion (3.034 x quadrature errors) and combined with the served localization's estimator: the pulsar
    inside the combined 99 % radius keeps the group's table cuts; outside, the group's pulsar-exempted detections are cut.
    Changes `cut` in place; returns (kept, removed, [(pulsar, n, sep arcsec, r99 arcsec, grouping)]). ``groups_out`` (a list),
    when given, receives each group's (pulsar, [member row indices], consistent, grouping) in the same order (B-02 step 4's
    record). grouping 'all' = across epochs (may rescue), 'epoch' = within one (LST, night) (alone may remove; a2d37b9).
    ``evidence`` (the per-hour deep night pass, lib/catalog/conform_check.pulsars): other nights' recorded detections near
    pulsars (conform_check.read_evidence: each with its recorded frame beam ``beam_deg``, daytime verdict ``day`` and position
    error ``sig_arcsec``, and the pulsar its table note names, ``note_pulsar``). They join a pulsar's group when the tests above
    admit them - within their recorded beam, their frame not daytime, their cell not excluded NOW (``excluded`` is live) - and
    only for a pulsar with a detection of ``raw`` near it; the pulsars only their notes name are visited too. They receive no
    verdict (ruling (1) of R-GREGG-20261112-PER-HOUR-STEPS-SIX-RULINGS: earlier verdicts stay); in ``groups_out`` an index
    >= len(raw) is evidence row (index - len(raw)). None: the all-nights behavior, unchanged."""
    c = _cc()
    ev = list(evidence or ())
    n0 = len(raw)
    if LOC._SP.active():
        raise RuntimeError('removal_rules.pulsar_consistency: the 10-minute tie (P3_TENMIN_PERTIE) is set - this port is the '
                           'deep tier only (B-02); REFUSING')
    psr_rows = collections.defaultdict(list)
    for i, (_c, nt) in cut.items():
        m = _PSR_NOTE.search(nt or '')
        if m:
            psr_rows[m.group(1).strip()].append(i)
    for e in ev:                                # the pulsars only other nights' table notes name: the all-nights pass visits them
        if e.get('note_pulsar') and e['note_pulsar'] not in psr_rows:
            psr_rows[e['note_pulsar']] = []
    n_keep = n_drop = 0
    log = []
    verdicts = collections.defaultdict(list)    # detection -> [(consistent, pulsar, sep, r99, n, note, grouping)] (2026-10-18)
    RA_ = np.array([f(r['ra']) for r in raw]); DE_ = np.array([f(r['dec']) for r in raw])
    RAWU = np.nan_to_num(np.stack([np.cos(np.radians(DE_)) * np.cos(np.radians(RA_)),
                                   np.cos(np.radians(DE_)) * np.sin(np.radians(RA_)), np.sin(np.radians(DE_))], -1))
    for pn in psr_rows:
        if pn not in psr_pos:
            continue
        pra, pdec = psr_pos[pn]; pu = _unit(pra, pdec)
        near = []
        for i in np.where(RAWU @ pu > math.cos(math.radians(c.PULSAR_PRECUT_DEG)))[0]:
            r = raw[i]; ra_, de_ = f(r['ra']), f(r['dec'])
            sep = math.degrees(math.acos(max(-1.0, min(1.0, float(np.dot(pu, _unit(ra_, de_)))))))
            try:
                bm = G.deep_target_beam(r['lst'], r['band'], r['date'][:10], r['stokes'])
            except Exception:
                continue
            if sep > bm:
                continue
            if excluded(r) or day.get((r['stokes'], r['lst'], r['band'], r['date']), 'x'):
                continue
            near.append(i)
        if ev and near:                         # other nights' recorded detections, by the same tests (recorded beam and day)
            for j, e in enumerate(ev):
                if e['beam_deg'] is None:       # the beam look-up refused the frame in the all-nights pass: never a neighbor
                    continue
                eu = _unit(f(e['ra']), f(e['dec']))
                dot = float(np.dot(pu, eu))
                if not dot > math.cos(math.radians(c.PULSAR_PRECUT_DEG)):
                    continue
                if math.degrees(math.acos(max(-1.0, min(1.0, dot)))) > e['beam_deg']:
                    continue
                if excluded(e) or e['day']:
                    continue
                near.append(n0 + j)
        if len(near) < 2:
            continue

        def _row(i):
            return raw[i] if i < n0 else ev[i - n0]

        def _sig(i):
            if i < n0:
                return _model_error(raw[i], LOC)
            if ev[i - n0]['sig_arcsec'] is None:
                raise RuntimeError(f"removal_rules.pulsar_consistency: the evidence row {ev[i - n0].get('cand_id')} joins the "
                                   f"group of {pn} and holds no recorded position error - REFUSING")
            return ev[i - n0]['sig_arcsec']
        dets = {i: dict(ra=f(_row(i)['ra']), dec=f(_row(i)['dec']), sig=_sig(i),
                        epoch=(_row(i)['lst'], _row(i)['date'][:10]), band=_row(i)['band'], snr=f(_row(i)['snr'])) for i in near}
        # TWO PARTITIONS FROM ONE PAIR TEST (exopipe_ops a2d37b9, amending 8cda7d8; Gregg 2026-10-18: "Vetoing across frequency
        # for a single frame is probably okay, but not across time" forbids REMOVAL across time, not evidence from other nights
        # KEEPING a detection): par_all links any consistent pair (the grouping before 8cda7d8), par_ep only pairs of one epoch
        # (LST, night). RESCUE of a table-cut detection may use either partition's group; REMOVAL of a pulsar-exempted one only
        # its per-epoch group (applied after the loop).
        par_all = {i: i for i in near}
        par_ep = {i: i for i in near}

        def _fd(i, par):
            while par[i] != i:
                par[i] = par[par[i]]; i = par[i]
            return i
        for a_ in near:
            for b_ in near:
                if a_ < b_:
                    da, db = dets[a_], dets[b_]
                    same = da['epoch'] == db['epoch']
                    sep_as = math.hypot((da['ra'] - db['ra']) * math.cos(math.radians(da['dec'])), da['dec'] - db['dec']) * 3600
                    if sep_as < c.PULSAR_ASSOC_K * math.hypot(da['sig'], db['sig']):
                        par_all[_fd(b_, par_all)] = _fd(a_, par_all)
                        if same:
                            par_ep[_fd(b_, par_ep)] = _fd(a_, par_ep)
        parts = []
        for kind, par in (('all', par_all), ('epoch', par_ep)):
            groups = collections.defaultdict(list)
            for i in near:
                groups[_fd(i, par)].append(i)
            parts += [(kind, g) for g in groups.values()]
        for kind, g in parts:
            if len(g) < 2:
                continue
            dl = [dets[i] for i in g]
            cra, cdec, err, _ne = LOC.combine(dl, frame=False)
            chi2 = LOC.consistency(dl, cra, cdec, frame=False)
            if chi2 and chi2 > 1.0:
                err *= math.sqrt(chi2)
            sep = math.hypot((pra - cra) * math.cos(math.radians(cdec)), pdec - cdec) * 3600
            r99 = c.PULSAR_ASSOC_K * err
            for i in g:
                if i not in cut:
                    continue
                _c, nt = cut[i]
                if 'ATNF pulsar' not in (nt or ''):
                    continue
                # DECIDED AGAINST ALL PULSARS TOGETHER (2026-10-18, exopipe_ops 8cda7d8): each pulsar's group verdict is collected
                # and applied after the loop against the table state before this step - consistent with ANY pulsar keeps it,
                # else inconsistent with one removes it (the note names the nearest pulsar)
                verdicts[i].append((sep <= r99, pn, sep, r99, len(g), nt, kind))
            log.append((pn, len(g), round(sep), round(r99), kind))
            if groups_out is not None:
                groups_out.append((pn, sorted(g), sep <= r99, kind))
    for i, vs in verdicts.items():
        _c, nt = cut[i]
        ok = [v for v in vs if v[0]]                      # RESCUE: any group (across-epoch or per-epoch) consistent
        ve = [v for v in vs if v[6] == 'epoch']           # REMOVAL: per-epoch groups only, none consistent
        if ok and _c:
            _, pn_, sep_, r99_, n_, _nt0, _k0 = min(ok, key=lambda v: v[2])
            cut[i] = (False, f'table-exempt: pulsar-consistent multi-detection source - {pn_} {sep_:.0f} arcsec from its '
                             f'combined position, inside the 99% radius {r99_:.0f} arcsec (n={n_}; Gregg 2026-09-28; '
                             f'would remove: {nt})')
            n_keep += 1
        elif ve and not any(v[0] for v in ve) and not _c:
            _, pn_, sep_, r99_, n_, _nt0, _k0 = min(ve, key=lambda v: v[2])
            cut[i] = (True, f'table: multi-detection source inconsistent with {pn_} - {sep_:.0f} arcsec from its combined '
                            f'position, outside the 99% radius {r99_:.0f} arcsec (n={n_}): background (Gregg '
                            f'2026-09-28; was: {nt})')
            n_drop += 1
    return n_keep, n_drop, log, len(psr_rows)


# ---------------------------------------------------------------------------------------------------------------------
# the recorded inputs of a run (p3s2_conform.py's reads, in its order; its three caches in the run dir)
# ---------------------------------------------------------------------------------------------------------------------

_RESID = re.compile(r'(\d{4}-\d\d-\d\d)_[IV]_redo_resid_(\w+)\.fits$')


def ledger_finals(U):
    """(finals {(lst, scope, Stokes, date): [(RA, Dec)]}, row-line points {(Stokes, lst, scope, date): [(pix_y, RA, Dec)]},
    v110 marginal rows {(lst, scope, Stokes, date): [row]}) of the run's gate ledger, exact-duplicate rows collapsed (a
    cell executed twice). Only the rows these use are kept: a final verdict, or a v110 marginal veto."""
    finals = collections.defaultdict(list); rows_by = collections.defaultdict(list); marg = collections.defaultdict(list)
    seen = set()
    for r in csv.DictReader(open(f'{U}/v_deep_ledger.csv')):
        if r['final'] != '1' and r['veto_reason'] != 'v110:marginal':
            continue
        k = tuple(r.values())
        if k in seen:
            continue
        seen.add(k)
        key = (r['lst'], r['scope'], r['stokes'], r['date'])
        if r['final'] == '1':
            finals[key].append((f(r['ra']), f(r['dec'])))
        if r['veto_reason'] == 'v110:marginal':
            marg[key].append(r)
        if r.get('final') == '1':
            try:
                rows_by[(r['stokes'], r['lst'], r['scope'], r['date'])].append((int(float(r['pix_y'])), f(r['ra']), f(r['dec'])))
            except (TypeError, ValueError):
                pass
    return finals, rows_by, marg


def v110_labels(U):
    """{(lst, band, date, RA 2 dp, Dec 2 dp): fp_prediction} of the run's v110 verdict files (a later file wins)."""
    vlab = {}
    for p in glob.glob(f'{U}/v110_products/*/V_top100_fp_gate_p3.csv'):
        for r in csv.DictReader(open(p)):
            try:
                vlab[(r['lst'], r['band'], r['date'], round(f(r['ra']), 2), round(f(r['dec']), 2))] = r.get('fp_prediction', '')
            except Exception:
                pass
    return vlab


def _resid_frames(U, stokes, night=None):
    """[(path, (Stokes, lst, band, date))] of the run's archived search frames of one Stokes; ``night``: of that date alone (a
    night pass links whole attempts, whose other frames are the frozen pass's)."""
    out = []
    for p in glob.glob(f'{U}/{"vresid" if stokes == "V" else "iresid"}/*/{night or ""}*_{stokes}_redo_resid_*.fits'):
        m = _RESID.match(os.path.basename(p))
        if m:
            out.append((p, (stokes, os.path.basename(os.path.dirname(p)).split('_')[0], m.group(2), m.group(1))))
    return out


def frame_beam_ratios(U, night=None):
    """{(Stokes, lst, band, date): BMAJ/BMIN} of the run's search frames (``night``: _resid_frames): frame_beam_ratio.csv, then every frame it lacks
    (the cache is written again, rounded to 4 places, when any was added)."""
    from astropy.io import fits
    brp = f'{U}/frame_beam_ratio.csv'
    BR = {}
    if os.path.exists(brp):
        for r in csv.DictReader(open(brp)):
            BR[(r['stokes'], r['lst'], r['band'], r['date'])] = float(r['ratio'])
    new = []
    for st in ('V', 'I'):
        for p, k in _resid_frames(U, st, night):
            if k in BR:
                continue
            try:
                h = fits.getheader(p); BR[k] = float(h['BMAJ']) / float(h['BMIN']); new.append(k)
            except Exception:
                pass
    if new:
        with open(brp, 'w', newline='') as fh:
            w = csv.writer(fh); w.writerow(['stokes', 'lst', 'band', 'date', 'ratio'])
            for k, v in BR.items():
                w.writerow([*k, round(v, 4)])
    return BR


def frame_bmaj(U, night=None):
    """{(Stokes, lst, band, date): BMAJ deg} of the run's search frames (not the PB-corrected ones; ``night``: _resid_frames): frame_beam_bmaj.csv,
    then every frame it lacks (the cache is replaced, full precision, when any was added)."""
    from astropy.io import fits
    bmp = f'{U}/frame_beam_bmaj.csv'
    BM = {}
    if os.path.exists(bmp):
        for r in csv.DictReader(open(bmp)):
            BM[(r['stokes'], r['lst'], r['band'], r['date'])] = float(r['bmaj_deg'])
    new = []
    for st in ('V', 'I'):
        for p, k in _resid_frames(U, st, night):
            if k[2].startswith('pbcorr') or k in BM:
                continue
            try:
                BM[k] = float(fits.getheader(p)['BMAJ']); new.append(k)
            except Exception:
                pass
    if new:
        with open(bmp + '.part', 'w', newline='') as fh:
            w = csv.writer(fh); w.writerow(['stokes', 'lst', 'band', 'date', 'bmaj_deg'])
            for k, v in BM.items():
                w.writerow([*k, repr(v)])
        os.replace(bmp + '.part', bmp)
    return BM


def _noise_values(values, min_n=None):
    """{date: (value, the cell median)} of a cell with at least min_n values; {} with fewer (the 3x test does not run)."""
    c = _cc()
    min_n = c.SANITY_MIN_NIGHTS if min_n is None else min_n
    if len(values) < min_n:
        return {}
    med = float(np.median(list(values.values())))
    return {d: (v, med) for d, v in values.items()}


def i_noise_values(roots_csv=None):
    """{(lst, band, date): (I flux-alignment QA rms = weights.csv qa3_rms_mjy, its cell's median)} over every cell of the search
    fleet's roots map - the 3x test's inputs, recorded on its removals (p3s2_conform.py 5d29e25, 2026-10-17)."""
    roots = {l.split(',')[0]: l.strip().split(',')[2] for l in open(roots_csv or CFG.catalog.DEEP_ROOTS_CSV) if l.strip()}
    out = {}
    for cell, root in roots.items():
        wp = f'{root}/{cell}/coadd_final/weights.csv'
        if not os.path.exists(wp):
            continue
        l, b = cell.split('_')
        out.update({(l, b, d): vm for d, vm in _noise_values(weights_qa3(wp)).items()})
    return out


def v_noise_values(U):
    """{(lst, band, date): (the archived V search frame's THERMNOI, its cell's median)} over frames with a positive THERMNOI."""
    from astropy.io import fits
    vn = {}
    for p, k in _resid_frames(U, 'V'):
        try:
            vn[k[1:]] = float(fits.getheader(p).get('THERMNOI') or 0)
        except Exception:
            pass
    out = {}
    for (l, b) in {(k[0], k[1]) for k in vn}:
        vals = {k[2]: v for k, v in vn.items() if k[0] == l and k[1] == b and v > 0}
        out.update({(l, b, d): vm for d, vm in _noise_values(vals).items()})
    return out


def noise_epochs(values, x=None):
    """The keys of values ({key: (value, median)}) whose value exceeds x times the median (SANITY_X)."""
    x = _cc().SANITY_X if x is None else x
    return {k for k, (v, med) in values.items() if v > x * med}


def i_noise_epochs(roots_csv=None):
    """{(lst, band, date)} whose I flux-alignment QA rms (weights.csv qa3_rms_mjy) exceeds SANITY_X x its cell's median, over
    every cell of the search fleet's roots map."""
    return noise_epochs(i_noise_values(roots_csv))


def v_noise_epochs(U):
    """{(lst, band, date)} whose archived V search frame's THERMNOI exceeds SANITY_X x its cell's median (frames with a
    positive THERMNOI)."""
    return noise_epochs(v_noise_values(U))


def noise_record(values, key):
    """The inputs a 3x-noise removal records: frame_noise, cell_median_noise, noise_ratio (4 places; '' without a median)."""
    nv, nm = values.get(key, (float('nan'), float('nan')))
    return {'frame_noise': nv, 'cell_median_noise': nm, 'noise_ratio': round(nv / nm, 4) if nm and nm == nm else ''}


def frame_times(U, keys):
    """{(Stokes, lst, band, date): (DATE-OBS, DATE-END)}: frame_times.csv, then the header of every frame of `keys` it
    lacks (the cache is written again, sorted, when any key was missing - found or not)."""
    from astropy.io import fits
    ftp = f'{U}/frame_times.csv'
    FT = {}
    if os.path.exists(ftp):
        for r in csv.DictReader(open(ftp)):
            FT[(r['stokes'], r['lst'], r['band'], r['date'])] = (r['date_obs'], r['date_end'])
    need = sorted(set(keys) - set(FT))
    for (st, l, b, d) in need:
        p = f"{U}/{'vresid' if st == 'V' else 'iresid'}/{l}_{b}/{d}_{st}_redo_resid_{b}.fits"
        try:
            h = fits.getheader(p); FT[(st, l, b, d)] = (str(h['DATE-OBS']), str(h['DATE-END']))
        except Exception:
            pass
    if need:
        with open(ftp, 'w', newline='') as fh:
            w = csv.writer(fh); w.writerow(['stokes', 'lst', 'band', 'date', 'date_obs', 'date_end'])
            for k, v in sorted(FT.items()):
                w.writerow([*k, *v])
    return FT


# ---------------------------------------------------------------------------------------------------------------------
# the conformance of a run, composed in production's order (p3s2_conform.py, deep tier, main chain)
# ---------------------------------------------------------------------------------------------------------------------

def _refuse_other_modes(size_step, axis_step=True):
    """The port is the deep tier's main chain (B-02: deep tier only); the fork's, the 10-minute tier's and the comparison
    modes stay production's script. Each environment switch p3s2_conform.py and parent_curve_table read must be the deep
    main chain's (they are what the chain passes), and a P3_CONFORM_SIZE / P3_CONFORM_AXIS that is set must be the size step
    / axis step asked for (axis: size_rule.conform_axis_step of the merged attempts' rule) - else REFUSING, never another mode
    silently."""
    c = _cc()
    bad = []
    want = {'P3_CONFORM_FORK': ('', '0'), 'P3_CONFORM_TABLE': ('', c.TABLE_MODE['deep']), 'P3_CADENCE': ('', 'deep'),
            'P3_CONFORM_SIZE': ('', '1' if size_step else '0'), 'P3_CONFORM_AXIS': ('', '1' if axis_step else '0'),
            'P3_GATE_TARGET_BEAM': ('', '1') if c.TABLE_TARGET_BEAM else ('0',),
            'P3_TABLE_ELEV': ('', '1') if c.TABLE_ELEV['deep'] else ('0',), 'P3_TABLE_PREFIX': ('', c.TABLE_PREFIX['deep']),
            'P3_TABLE_RECORD_ONLY': ('', '0'), 'P3_TABLE_XM_EXEMPT': ('', '1') if c.TABLE_XM_EXEMPT else ('0',),
            'P3_TABLE_ELEV_BANDS': ('', c.TABLE_ELEV_BANDS), 'P3_TABLE_EXTRA': ('',), 'P3_TENMIN_PERTIE': ('',),
            'P3_DEEP_MIN_ELEVATION': ('', f'{c.DEEP_ELEV_FLOOR_DEG}', f'{c.DEEP_ELEV_FLOOR_DEG:g}')}
    for k, ok in want.items():
        if os.environ.get(k, '') not in ok:
            bad.append(f'{k}={os.environ.get(k)!r}')
    if c.TABLE_MODE['deep'] != 'singles' or not c.TABLE_TARGET_BEAM:
        bad.append(f'catalog_conform.TABLE_MODE[deep]={c.TABLE_MODE["deep"]!r}, TABLE_TARGET_BEAM={c.TABLE_TARGET_BEAM!r}')
    if bad:
        raise SystemExit('conform (removal_rules): not the deep main chain - ' + ', '.join(bad) + ' - REFUSING')


def conform(U, catalog_dir=None, size_step=None, out=print):
    """p3s2_conform.py <U> (deep tier, main chain), from the run's recorded inputs. Writes, as it does: <CD>/
    master_catalog_asrun.csv (the merged rows, untouched), master_catalog.csv (conformant), master_catalog_removed.csv
    (every removed row and its reason), and the run's frame caches. Returns the counts. Refuses where it refuses."""
    import shutil
    import gate_inputs as G
    import p3s2_frames as F
    import source_localization as LOC
    from exopipe.phase3.lib.masters.coadd import load_exclusions, is_excluded
    from exopipe.phase3.lib.search import parent_curve_table as PCT
    c = _cc()
    size_step = c.SIZE_STEP['deep'] if size_step is None else size_step
    from exopipe.phase3.lib.search import size_rule as _SZ          # the size / axis rule of the merged attempts (the merged
    rule = _SZ.ledger_rule(f'{U}/v_deep_ledger.csv')['rule']       # ledger's header; production's when it carries none)
    axis_step = _SZ.conform_axis_step(rule)
    _refuse_other_modes(size_step, axis_step)
    CD = catalog_dir or U
    raw = list(csv.DictReader(open(f'{CD}/master_catalog.csv')))
    if not raw:
        raise SystemExit(f'conform: {CD}/master_catalog.csv has no rows - REFUSING')
    cols = list(raw[0].keys())
    shutil.copy(f'{CD}/master_catalog.csv', f'{CD}/master_catalog_asrun.csv')
    finals, rows_by, marg = ledger_finals(U)
    vlab = v110_labels(U)

    def v110_label(r):
        v = vlab.get((r['lst'], r['band'], r['date'], round(f(r['ra']), 2), round(f(r['dec']), 2)), '')
        return v if v else 'in-chain pass (verdict file not found)'
    groups = collections.defaultdict(list)
    for i, r in enumerate(raw):
        groups[(r['lst'], r['band'], r['stokes'], r['date'])].append((i, f(r['ra']), f(r['dec'])))
    backed = backed_rows(groups, finals)
    BR = frame_beam_ratios(U)
    BMAJ = frame_bmaj(U)
    noise_i, noise_v = i_noise_values(), v_noise_values(U)
    bad_i, bad_v = noise_epochs(noise_i), noise_epochs(noise_v)
    rowline = {}
    for k, pts in rows_by.items():
        m = rowline_members(pts)
        if m:
            rowline[k] = m
    EXCL = load_exclusions()
    noise = cell_frame_noise(raw)
    cut = table_cuts(raw, G, PCT, noise)
    jtrack = {}

    def track(lst, band):
        if (lst, band) not in jtrack:
            root = F.cell_root(lst, band)
            jtrack[(lst, band)] = jupiter_track(lst, f'{root}/{lst}_{band}/coadd_final/weights.csv' if root else None)
        return jtrack[(lst, band)]
    quar = solar_quarantine(CFG.catalog.SOLAR_AUDIT)
    fkeys = {(r['stokes'], r['lst'], r['band'], r['date']) for r in raw}
    FT = frame_times(U, fkeys)
    day = daytime_verdicts({k: FT[k] for k in fkeys if k in FT}, quar)
    n_keep, n_drop, plog, n_psr = pulsar_consistency(raw, cut, day, lambda r: is_excluded(r['lst'], r['band'], r['date'], EXCL),
                                                     G, LOC, pulsar_positions())
    out(f'conform: pulsar-source consistency - {n_psr} pulsars in table decisions; kept {n_keep} table-cut detections of '
        f'pulsar-consistent sources, removed {n_drop} pulsar-exempted detections of inconsistent sources', flush=True)
    for x in plog:
        out(f'conform: pulsar group {x[0]}{" (across epochs)" if x[4] == "all" else ""}: n={x[1]} combined position {x[2]} arcsec '
            f'from the pulsar, 99% radius {x[3]} arcsec '
            f'-> {"consistent" if x[2] <= x[3] else "inconsistent"}', flush=True)
    n = collections.Counter()
    removed, kept, seen = [], [], set()
    for i, r in enumerate(raw):
        key = (r['lst'], r['band'], r['stokes'], r['date'])
        ra, dec = f(r['ra']), f(r['dec'])
        dk = key + (round(ra, 4), round(dec, 4))
        fk = (r['stokes'], r['lst'], r['band'], r['date'])
        why = ''
        if dk in seen:
            why, kind = DUPLICATE, 'dup'
        elif is_excluded(r['lst'], r['band'], r['date'], EXCL):
            why, kind = EXCLUDED, 'excl'
        elif c.DEEP_ELEV_EPOCH != 'frame-mid' or fk in FT:   # frame-mid without the frame's times: the daytime gate refuses it
            why, kind = elevation_reason(*deep_elevation(r['lst'], ra, dec, frame_time=FT.get(fk))), 'elf'
        if not why:
            if fk not in day:
                why, kind = DAYTIME_UNREADABLE, 'dayx'
            elif day[fk]:
                why = day[fk]
                kind = 'day' if why.startswith('daytime') else 'sunl' if sun_limits.rule(why) else 'dayq'
        extra = {}
        if not why:
            pts = track(r['lst'], r['band'])
            why, kind = jupiter_track_reason(ra, dec, r['band'], pts), 'jup'
            if why:                                     # its inputs recorded (5d29e25, 2026-10-17)
                extra = jupiter_track_record(ra, dec, r['band'], pts)
        note = ''
        if not why:
            x, note = cut.get(i, (False, ''))
            if x:
                why, kind = table_reason(note), 'par'
        if why:
            n[kind] += 1; removed.append({**r, 'removal_reason': why, **extra})
            continue
        seen.add(dk)
        extra = {}
        if (r['stokes'] == 'I' and (r['lst'], r['band'], r['date']) in bad_i) or \
                (r['stokes'] == 'V' and (r['lst'], r['band'], r['date']) in bad_v):
            why, kind = noise_reason(r['stokes']), 'san'
            extra = noise_record(noise_i if r['stokes'] == 'I' else noise_v, (r['lst'], r['band'], r['date']))
        else:
            why, kind = rowline_reason(ra, dec, rowline.get(fk)), 'row'
        if not why and i not in backed:
            why, kind = UNBACKED, 'noled'
        if why:
            n[kind] += 1; removed.append({**r, 'removal_reason': why, **extra})
            continue
        r = dict(r)
        r['fp_prediction'] = (r.get('fp_prediction') or (v110_label(r) if r['stokes'] == 'V' else ''))
        r['conform_note'] = note or ''
        cols_, why = size_axis(r, BMAJ.get(fk), BR.get(fk), size_step=size_step, rule=rule)
        r.update(cols_)
        if r['size_flag']:              # counted before the axis step, as production counts it (p3s2_conform.py:633): a
            n['flag'] += 1              # flagged row the axis step then removes is in the printed count
        if why:
            n['size' if why.startswith('gaussfit') else 'axis'] += 1; removed.append({**r, 'removal_reason': why})
            continue
        if r['axis_flag']:              # 'axis > 2.0 x beam (kept: ...)': above the axis step, kept with the step off (the rule)
            n['akept' if r['axis_flag'].startswith('axis > ') else 'aflag'] += 1
        kept.append(r)
    for key, rows in marg.items():
        lst, band, stokes, date = key
        for j, m in enumerate(rows):
            dk = key + (round(f(m['ra']), 4), round(f(m['dec']), 4))
            if dk in seen:
                continue
            seen.add(dk); n['marg'] += 1
            kept.append({'cand_id': f'VM_{lst}_{date}_{band}_{j:04d}', 'lst': lst, 'date': date, 'band': band,
                         'stokes': stokes, 'cadence': 'deep', 'interval': '', 'ra': m['ra'], 'dec': m['dec'],
                         'peak_jy': m['peak_jy'], 'int_jy': '', 'snr': m['snr'], 'axis_ratio': '', 'fwhm_maj_arcmin': '',
                         'c50_mjy': '', 'mstruct': m['mstruct'], 'mstruct_raw': m['mstruct_raw'], 'sstack': m['sstack'],
                         'jupiter_deg': m['jupiter_deg'], 'n_v_epoch': m['n_v_epoch'], 'body': '', 'repeat_group': '',
                         'epoch_qa': '', 'fp_prediction': 'marginal', 'size_beams': '', 'size_flag': '', 'axis_norm': '',
                         'axis_flag': '', 'conform_note': 'v110 marginal RE-ADMITTED from gate ledger (Gregg 2026-09-04: retain + label)'})
    ocols = cols + ['fp_prediction', 'size_beams', 'size_flag', 'axis_norm', 'axis_flag', 'conform_note']
    with open(f'{CD}/master_catalog.csv', 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=ocols, extrasaction='ignore'); w.writeheader(); w.writerows(kept)
    with open(f'{CD}/master_catalog_removed.csv', 'w', newline='') as fh:
        # appended (5d29e25, 2026-10-17, Gregg: re-filter without re-search): the inputs of the Jupiter-track and noise removals
        w = csv.DictWriter(fh, fieldnames=ocols + ['removal_reason'] + list(REMOVED_INPUT_COLS), extrasaction='ignore')
        w.writeheader(); w.writerows(removed)
    if not axis_step:                   # the pending patch's line, word for word (docs/pending_production_patch_p3s2_conform_axis.diff)
        out(f'conform: axis-ratio step OFF ({_SZ.CONFORM_AXIS_ENV}=0: the size / axis rule at every S/N replaces it) - '
            f'{n["akept"]} rows above {c.AXIS_REMOVE} x beam above {c.SIZE_SNR} sigma kept and flagged', flush=True)
    out(f'conform: {len(raw)} raw -> {len(kept)} conformant | removed: {n["excl"]} on excluded epochs, {n["elf"]} below the deep '
        f'elevation floor {c.DEEP_ELEV_FLOOR_DEG:g} deg, {n["day"]} daytime (Sun above the horizon in the frame), {n["dayq"]} '
        f'twilight in a solar-audit quarantine band, ' + (f'{n["sunl"]} twilight in another band, ' if n['sunl'] else '')
        + f'{n["dayx"]} frame times unreadable, {n["jup"]} jupiter-track (Gregg '
        f'2026-09-18), {n["par"]} per-band table (both Stokes), {n["dup"]} duplicates, {n["noled"]} without ledger verdict, '
        f'{n["size"]} gaussfit size >{c.SIZE_REMOVE_BEAMS} beams above {c.SIZE_SNR} sigma | flagged {n["flag"]} at '
        f'{c.SIZE_FLAG_BEAMS}-{c.SIZE_REMOVE_BEAMS} beams | {n["axis"]} axis ratio >{c.AXIS_REMOVE} x beam above {c.SIZE_SNR} '
        f'sigma | flagged {n["aflag"]} at {c.AXIS_FLAG}-{c.AXIS_REMOVE} | {n["san"]} on epochs refused by the 3x per-Stokes '
        f'noise gate | {n["row"]} row-line | {n["marg"]} v110 marginal re-admitted (labelled)')
    if len(kept) == 0:
        raise SystemExit('conform: ZERO rows would be served - REFUSING (gate, not warning)')
    return dict(n, raw=len(raw), kept=len(kept), removed=len(removed))


def main(argv=None):
    """python -m exopipe.phase3.lib.search.removal_rules conform <run dir> [<catalogue dir>] - p3s2_conform.py's call."""
    import sys
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) < 2 or argv[0] != 'conform':
        raise SystemExit('usage: removal_rules conform <run dir> [<catalogue dir>]')
    from exopipe.phase3.core import env
    env.legacy()
    conform(argv[1], argv[2] if len(argv) > 2 else None)


if __name__ == '__main__':
    main()
