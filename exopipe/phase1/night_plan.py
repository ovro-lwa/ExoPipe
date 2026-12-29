#!/usr/bin/env python3
"""The night plan: one plan file per band-hour (one subband in one LST hour), the only input of the GPU engine step.
Design: STEP5B_GPU_PHASE1_DESIGN_20261130.md R2 and R3, approved by Gregg 2026-12-27.

    night_plan.py --date 2026-10-28 --lst 07h [08h ...] --run_label Run_... (--cal_record R.json | --bp_table T.B.flagged)
                  --xy_table X.Xf --out <plan root> [--subbands 41MHz ...] [--unusable 18MHz="reason" ...] [--raw_root R] [--engine standin]

writes <plan root>/<LST>/<date>/<run label>/<subband>.json for each planned band-hour, then night_plan.json beside them: the
status of every subband asked for ('planned' with its plan's sha256, 'gap' = no usable bandpass solutions for that subband,
'refused') with the reason. Nothing is left to the engine's choice: the sets, the averaging, the bad antennas, the calibration
tables with checksums, the flags before the peel, the peel settings, the switches and the versions all come from the plan.

- Sets: those whose START lies in the LST hour (the engine's own rule: it files a batch under the LST hour of its first set's
  start; the CPU route takes the middle, which moves at most one set per hour), without those the Sun limits of production's
  Phase 1 cut. Archived sets keep their real-time flags in a file beside them (<stamp>_<subband>_flagmeta.bin), their own FLAG
  column is empty: one without that file is left out, by name. A new (raw) hour with more than 40 % of its sets missing is
  refused; an archived one is not (rule of 2026-12-26). Sets that the Sun limits cut are not missing.
- Channels: read from the first, middle and last set; 192 (raw) or 48 (archived, averaged by 4), anything else refused.
- Antennas: one lookup per hour, at its middle; refused when it fails or its record is more than 30 h away.
- Stokes V: the antennas turned about the vertical that stay out of it (engine_settings.TURNED_ANTENNAS), copied into the plan:
  each one that was turned, or may have been, at any time in the hour. A list that cannot be read, is empty or contradicts
  itself refuses the hour.
- Tables: --cal_record names the calibration's own record of the night (one JSON file beside its table): the table, its sha256,
  the time it holds for, and the status of every subband. The hour must lie wholly inside that time: a table is never extended,
  since an F-engine restart or a settings load ends it. A record is never overwritten; a later one of the night has a number
  (calibration_table_<night>_2.json). For an hour the newest record counts that begins before the hour's end: after a restart
  the hours before it keep the first table. 'unusable' subbands are gaps; how much of a subband came
  from the template goes into its plan. Without a record (archived nights) --bp_table names the table, and --unusable the subbands
  that its quality check rejects.
  The table's own content is tested here: one spectral window for the subband, finite solutions, not everything flagged, and
  the time convention of its keyword ModelTime ('start' when absent) equal to the engine's.

check_inputs(plan) repeats every checksum and reads the calibration record that counts for the hour and the list of turned antennas
again; the engine step calls it before the engine starts and after it ended.
Exit status: 0 = at least one band-hour planned, 3 (exclusions.REFUSED_EXIT_CODE) = none, 1 = an error (no night_plan.json)."""
import argparse
import datetime
import hashlib
import json
import logging
import os
import re
import shutil
import sys
import tarfile
import tempfile

import numpy as np

if __name__ == '__main__':
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from exopipe.common.exclusions import REFUSED_EXIT_CODE, SubbandRefusal     # noqa: E402
from exopipe.phase1 import aoflagger_step, engine_settings, known_bad_flag, line_channel_flag as lcf   # noqa: E402

PLAN_VERSION = 1
NIGHT_FILE = 'night_plan.json'
STEP = 'night plan'
CAL_RECORD_FORMAT = 1
CAL_USABLE = ('solved', 'partly_filled', 'template')             # a subband's status in the calibration record; else 'unusable'
CAL_LOCK = 'table.lock'          # casacore rewrites it when a table is opened: not part of a table's checksum
logger = logging.getLogger('night_plan')


class NoSolutions(SubbandRefusal):
    """The bandpass table holds nothing usable for the subband: a gap by name, not a refusal of the hour."""
    step = 'bandpass table'


# ---- checksums and files -------------------------------------------------------------------------------------------------
def _file_sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 22), b''):
            h.update(block)
    return h.hexdigest()


def table_sha256(path):
    """One checksum of a CASA table directory: over the relative path, size and sha256 of every file but casacore's lock."""
    if not os.path.isdir(path):
        raise SubbandRefusal(f'calibration table {path} is not a directory', step=STEP)
    h = hashlib.sha256()
    for root, dirs, files in os.walk(path):
        dirs.sort()
        for name in sorted(files):
            if name != CAL_LOCK:
                p = os.path.join(root, name)
                h.update(f'{os.path.relpath(p, path)}\0{os.path.getsize(p)}\0{_file_sha256(p)}\n'.encode())
    return h.hexdigest()


def _write_json(path, record):
    tmp = f'{path}.part'
    with open(tmp, 'w') as f:
        json.dump(record, f, indent=1, sort_keys=True, allow_nan=False)
        f.write('\n')
    os.replace(tmp, path)


# ---- the sets of the hour ------------------------------------------------------------------------------------------------
def set_start(path):
    """UTC start of a set, from its name."""
    m = re.match(r'(\d{8})_(\d{6})_', os.path.basename(path))
    if not m:
        raise SubbandRefusal(f'{path}: no start time in the name', step=STEP)
    return datetime.datetime.strptime(''.join(m.groups()), '%Y%m%d%H%M%S')


def hour_range(lst, date):
    """(start, end) of the LST hour as UTC datetimes, by the CPU route's own rule."""
    from exopipe.phase1.process_subband import hour_utc_range
    return tuple(datetime.datetime.strptime(t, '%Y-%m-%d:%H:%M:%S.%f') for t in hour_utc_range(lst, date))


def hour_files(start, end, subband):
    """Every set of the subband that starts in [start, end), sorted (raw root: phase_roots.raw_root)."""
    from exopipe.phase2.pipeline_utils import find_archive_files_for_subband
    pad = datetime.timedelta(seconds=10)      # the finder judges start + 5 s; the start decides here
    return [f for f in find_archive_files_for_subband(start - pad, end + pad, subband, logger) if start <= set_start(f) < end]


def sun_ok(starts):
    """Per start time, whether production's Phase 1 would take the set (Sun at most -12 deg rising, -18 deg setting)."""
    import astropy.units as u
    from astropy.coordinates import AltAz, get_sun
    from astropy.time import Time
    from exopipe.phase1.pipeline_controller import OVRO_LOC
    t = Time(starts, scale='utc')

    def altitude(when):
        return get_sun(when).transform_to(AltAz(obstime=when, location=OVRO_LOC)).alt.deg
    alt = altitude(t)
    rising = altitude(t + 60 * u.s) > alt
    return alt <= np.where(rising, engine_settings.SUN_MAX_ALT_RISING_DEG, engine_settings.SUN_MAX_ALT_SETTING_DEG)


def flagmeta_path(path):
    """The file with an archived set's real-time flags; None for a name without '_averaged' (no such file belongs to it)."""
    m = re.match(r'(.*)_averaged\.ms(\.tar)?$', path)
    return m and f'{m.group(1)}_flagmeta.bin'


def set_channels(path):
    """(CHAN_FREQ, CHAN_WIDTH) of a set, Hz; of a tar only the SPECTRAL_WINDOW table is unpacked."""
    from casacore.tables import table
    tmp = None
    try:
        if path.endswith('.tar'):
            tmp = tempfile.mkdtemp(prefix='night_plan_')
            with tarfile.open(path) as t:
                members = [m for m in t if m.isfile() and '/SPECTRAL_WINDOW/' in f'/{m.name}' and '..' not in m.name]
                for m in members:
                    with t.extractfile(m) as src, open(os.path.join(tmp, os.path.basename(m.name)), 'wb') as dst:
                        shutil.copyfileobj(src, dst)
            spw = tmp
        else:
            spw = os.path.join(path, 'SPECTRAL_WINDOW')
        with table(spw, ack=False) as s:
            if s.nrows() != 1:
                raise SubbandRefusal(f'{os.path.basename(path)} has {s.nrows()} spectral windows, not 1', step=STEP)
            return np.asarray(s.getcell('CHAN_FREQ', 0), float), np.asarray(s.getcell('CHAN_WIDTH', 0), float)
    except (OSError, RuntimeError, tarfile.TarError) as e:
        if isinstance(e, SubbandRefusal):
            raise
        raise SubbandRefusal(f'{os.path.basename(path)}: its channels could not be read: {type(e).__name__}: {e}', step=STEP) from e
    finally:
        if tmp:
            shutil.rmtree(tmp)


def plan_sets(start, end, subband):
    """The plan's 'sets' part, and the channel axis (CHAN_FREQ, CHAN_WIDTH) of the hour's sets."""
    es = engine_settings
    found = hour_files(start, end, subband)
    if not found:
        raise SubbandRefusal(f'no sets between {start:%Y-%m-%d %H:%M:%S} and {end:%H:%M:%S} UTC', step=STEP)
    dark = sun_ok([set_start(f) for f in found])
    files = [f for f, ok in zip(found, dark) if ok]
    if not files:
        raise SubbandRefusal(f'the Sun is above the Phase 1 limits in all {len(found)} sets', step=STEP)
    expected = int(sun_ok([start + k * (end - start) / es.SETS_PER_HOUR for k in range(es.SETS_PER_HOUR)]).sum())
    axes = {f: set_channels(f) for f in {files[0], files[len(files) // 2], files[-1]}}
    freq, width = axes[files[0]]
    if any(a[0].shape != freq.shape or not np.allclose(a[0], freq, rtol=0, atol=1.0) for a in axes.values()):
        raise SubbandRefusal('the first, middle and last set of the hour have different channels', step=STEP)
    if freq.size not in es.CHANBIN:
        raise SubbandRefusal(f'the sets have {freq.size} channels, not {" or ".join(map(str, es.CHANBIN))}', step=STEP)
    archived = freq.size != max(es.CHANBIN)
    beside = {d: set(os.listdir(d)) for d in {os.path.dirname(f) for f in files}} if archived else {}     # one listing, no stat per set
    no_flags = [f for f in files if archived and os.path.basename(flagmeta_path(f) or 'none') not in beside[os.path.dirname(f)]]
    files = sorted(set(files) - set(no_flags))
    left = (f'{len(files)} of the {expected} sets that the hour has within the Sun limits ({len(found)} found, '
            f'{int((~dark).sum())} cut by the Sun limits)')
    if not files:
        raise SubbandRefusal(f'no archived set has its real-time flags file (flagmeta.bin): {left}', step=STEP)
    if not archived and len(files) < expected * (1 - es.MAX_MISSING_FRACTION):
        raise SubbandRefusal(f'more than {es.MAX_MISSING_FRACTION:.0%} of the sets are missing: {left}', step=STEP)
    return {'files': files, 'count': len(files), 'expected': expected, 'found': len(found),
            'cut_by_sun': int((~dark).sum()), 'without_flagmeta': [os.path.basename(f) for f in no_flags],
            'archived': archived, 'channels': int(freq.size), 'chanbin': es.CHANBIN[freq.size]}, freq, width


# ---- the calibration tables ----------------------------------------------------------------------------------------------
def read_solutions(path):
    """{'model_time', 'windows': [{'freq': Hz per channel, 'flagged': fraction, 'finite': bool, 'dead': antennas}]} of a CASA
    calibration table, one entry per spectral window that has rows."""
    from casacore.tables import table
    with table(path, ack=False) as t:
        out = {'model_time': str(t.getkeywords().get('ModelTime', 'start')), 'windows': []}
        spw, ant = np.asarray(t.getcol('SPECTRAL_WINDOW_ID')), np.asarray(t.getcol('ANTENNA1'))
        gain, flag = np.asarray(t.getcol('CPARAM')), np.asarray(t.getcol('FLAG'))
    with table(os.path.join(path, 'SPECTRAL_WINDOW'), ack=False) as s:
        freqs = {i: np.asarray(s.getcell('CHAN_FREQ', i), float).ravel() for i in sorted(set(spw.tolist()))}
    for i, f in freqs.items():
        sel = spw == i
        fl = flag[sel]
        out['windows'].append({'freq': f, 'flagged': float(fl.mean()), 'finite': bool(np.isfinite(gain[sel][~fl]).all()),
                               'dead': sorted(int(a) for a in ant[sel][fl.reshape(len(fl), -1).all(1)])})
    return out


def open_table(path, what):
    """{'path', 'sha256', and read_solutions' record}; refuses one that is missing, unreadable or of the other convention."""
    path = os.path.abspath(path)
    digest = table_sha256(path)
    try:
        rec = read_solutions(path)
    except Exception as e:
        raise SubbandRefusal(f'{what} table {path} cannot be read: {type(e).__name__}: {e}', step=STEP) from e
    if what == 'bandpass' and rec['model_time'] != engine_settings.TIME_CONVENTION:
        raise SubbandRefusal(f"bandpass table {path} was made with the {rec['model_time']} of each integration as its time, the "
                             f'engine takes the {engine_settings.TIME_CONVENTION}', step=STEP)
    return dict(rec, path=path, sha256=digest)


def night_records(path):
    """The calibration records of the night that path is a record of, the highest number first (the first record has none)."""
    folder, name = os.path.split(os.path.abspath(path))
    stem = re.sub(r'(_\d+)?\.json$', '', name)
    found = [(int(m.group(1) or 1), n) for n in (os.listdir(folder) if os.path.isdir(folder) else [])
             for m in [re.fullmatch(re.escape(stem) + r'(?:_(\d+))?\.json', n)] if m]
    return [os.path.join(folder, n) for _, n in sorted(found, reverse=True)] or [os.path.join(folder, name)]


def _read_record(path):
    """(record, valid_from, valid_to) of one calibration record; without a table the times may be None. Refuses an unreadable one."""
    try:
        with open(path) as f:
            rec = json.load(f)
        if rec['format'] != CAL_RECORD_FORMAT:
            raise ValueError(f"format {rec['format']}, not {CAL_RECORD_FORMAT}")
        first, last = (datetime.datetime.strptime(rec[k], '%Y-%m-%dT%H:%M:%SZ') if rec[k] or rec['table'] else None
                       for k in ('valid_from', 'valid_to'))
        if rec['table']:
            absent = [k for k in ('sha256', 'model_time', 'kind', 'commit') if not rec[k]]
            absent += [k for s in rec['subbands'] for k in ('subband', 'status') if not s[k]]
            if absent:
                raise ValueError(f'nothing given for {absent}')
    except (OSError, ValueError, KeyError, TypeError) as e:
        raise SubbandRefusal(f'calibration record {path} cannot be used: {type(e).__name__}: {e}', step=STEP) from e
    return rec, first, last


def calibration_record(path, start, end):
    """The calibration record that decides for start to end, as {'path', 'sha256', 'record'}: the newest of the night that begins
    before end, so that a restart later in the night leaves the hours before it their table. Refuses one that names no table, or
    whose table does not hold for the whole of start to end."""
    for path in night_records(path):
        rec, first, last = _read_record(path)
        if first is None or first < end:
            break
    if not rec['table']:
        raise SubbandRefusal(f"calibration record {path} names no table: {rec.get('reason')}", step=STEP)
    if start < first or end > last:
        raise SubbandRefusal(f"the bandpass table of {path} holds from {rec['valid_from']} to {rec['valid_to']}, not for the whole of "
                             f'{start:%Y-%m-%dT%H:%M:%SZ} to {end:%Y-%m-%dT%H:%M:%SZ}', step=STEP)
    return {'path': path, 'sha256': _file_sha256(path), 'record': rec}


def open_recorded_table(cal, engine):
    """open_table of the table a calibration record names; refuses another table than the recorded one."""
    rec = cal['record']
    if rec['commit'].endswith('-dirty') and engine != 'standin':
        raise SubbandRefusal(f"calibration record {cal['path']} was made by changed code ({rec['commit']})", step=STEP)
    tab = open_table(rec['table'], 'bandpass')
    for key in ('sha256', 'model_time'):
        if tab[key] != rec[key]:
            raise SubbandRefusal(f"bandpass table {tab['path']} is not the recorded one: {key} {tab[key]}, recorded {rec[key]}", step=STEP)
    return tab


def recorded_subband(cal, subband):
    """The plan's note of where a subband's solutions come from; NoSolutions when the record calls them unusable."""
    rec = cal['record']
    rows = [s for s in rec['subbands'] if s['subband'] == subband]
    if len(rows) != 1 or rows[0]['status'] not in CAL_USABLE + ('unusable',):
        raise SubbandRefusal(f"calibration record {cal['path']} says {[s['status'] for s in rows]} for {subband}", step=STEP)
    if rows[0]['status'] == 'unusable':
        raise NoSolutions(f"calibration record {cal['path']}: {subband} is unusable: {rows[0].get('reason')}")
    return {'record': cal['path'], 'record_sha256': cal['sha256'], 'kind': rec['kind'], 'run': rec.get('run'), 'commit': rec['commit'],
            'status': rows[0]['status'], 'filled_fraction': rows[0].get('filled'), 'reason': rows[0].get('reason') or rec.get('reason')}


def table_for_subband(tab, what, freq):
    """The plan's record of a table for a set's channels (Hz); NoSolutions / SubbandRefusal when it has nothing usable."""
    lo, hi = freq.min(), freq.max()
    hits = [w for w in tab['windows'] if lo < 0.5 * (w['freq'].min() + w['freq'].max()) < hi]
    kind = NoSolutions if what == 'bandpass' else SubbandRefusal
    if len(hits) != 1:
        raise kind(f'{what} table {tab["path"]} has {len(hits)} spectral windows at {lo / 1e6:.1f}-{hi / 1e6:.1f} MHz, not 1')
    w = hits[0]
    if w['flagged'] >= 1.0:
        raise kind(f'{what} table {tab["path"]}: every solution at {lo / 1e6:.1f}-{hi / 1e6:.1f} MHz is flagged')
    if not w['finite']:
        raise kind(f'{what} table {tab["path"]}: an unflagged solution at {lo / 1e6:.1f}-{hi / 1e6:.1f} MHz is not a number')
    return {'path': tab['path'], 'sha256': tab['sha256'], 'model_time': tab['model_time'],
            'flagged_fraction': round(w['flagged'], 4), 'antennas_without_solutions': len(w['dead'])}


# ---- the plan ------------------------------------------------------------------------------------------------------------
def engine_record(engine):
    """What the plan says of the engine; refuses the real one while its versions are not pinned or a peel guard is off."""
    es = engine_settings
    if engine != 'standin' and not (es.GSI_COMMIT and es.TTCALX_COMMIT):
        raise SubbandRefusal('the versions of the GPU engine are not pinned (engine_settings: no sign-off yet)', step=STEP)
    off = [k for k in es.MUST_BE_ON if es.PEEL.get(k) is not True]
    if off:
        raise SubbandRefusal(f'peel setting {", ".join(off)} is not on: the engine must not start', step=STEP)
    digest = _file_sha256(aoflagger_step.STRATEGY_FILE)
    if digest != aoflagger_step.STRATEGY_SHA256:
        raise SubbandRefusal(f'AOFlagger strategy {aoflagger_step.STRATEGY_FILE} has sha256 {digest}, not the ruled one', step=STEP)
    return {'name': engine, 'gsi_commit': es.GSI_COMMIT, 'ttcalx_commit': es.TTCALX_COMMIT, 'peel': dict(es.PEEL),
            'switches': dict(es.SWITCHES), 'time_convention': es.TIME_CONVENTION,
            'aoflagger_strategy': {'path': aoflagger_step.STRATEGY_FILE, 'sha256': digest}}


def antenna_record(start, end, lst, date):
    """The bad antennas of the hour, looked up once at its middle."""
    from exopipe.phase2.pipeline_utils import lookup_bad_antennas
    middle = start + (end - start) / 2
    mjd = (middle - datetime.datetime(1858, 11, 17)).total_seconds() / 86400.0
    rec = lookup_bad_antennas(mjd, f'{lst} {date}', logger)
    if abs(rec['gap_days']) * 24 > engine_settings.MAX_ANTENNA_RECORD_GAP_H:
        raise SubbandRefusal(f"the nearest antenna-health record is {abs(rec['gap_days']) * 24:.1f} h from the hour (limit "
                             f'{engine_settings.MAX_ANTENNA_RECORD_GAP_H:.0f} h)', step=STEP)
    return rec


def turned_antennas(start, end):
    """The antennas that stay out of the hour's Stokes V images: turned from the day after 'last_normal' (at the latest from
    'first_turned', both dates) until 'repaired', a time, since a date alone would readmit the antenna before the work."""
    es, out = engine_settings, []

    def when(text, form='%Y-%m-%d'):
        return datetime.datetime.strptime(text, form)
    if start < when(es.V_WITHOUT_TURNED_FROM):
        return {'correlator_numbers': [], 'reason': f'the hour is before {es.V_WITHOUT_TURNED_FROM}'}
    try:
        with open(es.TURNED_ANTENNAS) as f:
            rows = json.load(f)['antennas']
        if not rows:
            raise ValueError('it names no antenna (a repaired one stays in it)')
        for r in rows:
            since = turned = when(r['first_turned'])
            normal = when(r['last_normal']) if r['last_normal'] else None
            back = when(r['repaired'], '%Y-%m-%dT%H:%M:%SZ') if r['repaired'] else None
            if normal and normal > turned or back and back < turned:
                raise ValueError(f"antenna {r['index']}: its dates are not in the order last_normal, first_turned, repaired")
            if normal:
                since = min(turned, normal + datetime.timedelta(days=1))
            if type(r['index']) is not int or not 0 <= r['index'] < 352:
                raise ValueError(f"antenna number {r['index']!r}")
            if since < end and not (back and back <= start):
                out.append(r)
        numbers = sorted(r['index'] for r in out)
        if len(set(numbers)) != len(numbers):
            raise ValueError(f'an antenna is listed twice: {numbers}')
    except (OSError, ValueError, KeyError, TypeError) as e:
        raise SubbandRefusal(f'list of turned antennas {es.TURNED_ANTENNAS} cannot be used: {type(e).__name__}: {e}', step=STEP) from e
    return {'correlator_numbers': numbers, 'antennas': out, 'list_path': es.TURNED_ANTENNAS, 'list_sha256': _file_sha256(es.TURNED_ANTENNAS)}


def plan_hour(lst, date, run_label, subbands, bp_table, xy_table, out, unusable=None, engine='gsi', cal_record=None):
    """Write the plans of one LST hour; returns night_plan.json's record. Refuses to touch a run that already has one.
    The bandpass table is bp_table, or the one cal_record names."""
    if bool(bp_table) == bool(cal_record):
        raise ValueError('name the bandpass table or the calibration record, one of the two')
    where = os.path.join(out, lst, date, run_label)
    night = os.path.join(where, NIGHT_FILE)
    if os.path.exists(night):
        raise SubbandRefusal(f'{night} exists: a plan is never rewritten, take a new run label', step=STEP)
    unusable = dict(unusable or {})
    stray = sorted(set(unusable) - set(subbands))
    if stray:
        raise ValueError(f'--unusable names {stray}, not among the subbands asked for')
    record = {'plan_version': PLAN_VERSION, 'lst': lst, 'date': date, 'run_label': run_label, 'subbands': {},
              'created_utc': datetime.datetime.utcnow().strftime('%Y-%m-%dT%H:%M:%SZ')}
    os.makedirs(where, exist_ok=True)
    for old in os.listdir(where):                                # plans of an attempt that ended before its night_plan.json
        if re.fullmatch(r'\d+MHz\.json', old):
            os.remove(os.path.join(where, old))
    try:                                                         # what every subband shares: a refusal here refuses all
        start, end = hour_range(lst, date)
        shared = {'engine': engine_record(engine), 'antennas': antenna_record(start, end, lst, date),
                  'stokes_v_without': turned_antennas(start, end)}
        cal = calibration_record(cal_record, start, end) if cal_record else None
        bp = open_recorded_table(cal, engine) if cal else open_table(bp_table, 'bandpass')
        xy = open_table(xy_table, 'XY-phase')
        raw_channels, list_path, list_sha = lcf.load_list()
        known_bad = known_bad_flag.list_record(known_bad_flag.load_list())
    except SubbandRefusal as e:
        record['subbands'] = {sb: {'status': 'refused', 'step': e.step, 'reason': str(e)} for sb in subbands}
        _write_json(night, record)
        return record
    for sb in subbands:
        try:
            if sb in unusable:
                raise NoSolutions(unusable[sb])
            source = {'calibration': recorded_subband(cal, sb)} if cal else {}
            sets, freq, width = plan_sets(start, end, sb)
            mask, held = lcf.channel_mask(freq, width, raw_channels)
            plan = dict(shared, plan_version=PLAN_VERSION, lst=lst, date=date, run_label=run_label, subband=sb,
                        utc_range=[start.isoformat(), end.isoformat()], sets=sets,
                        tables={'bandpass': dict(table_for_subband(bp, 'bandpass', freq), **source),
                                'xy': table_for_subband(xy, 'XY-phase', freq)},
                        flags_before_peel={
                            'line_channels': dict(lcf.list_record(list_path, list_sha), path=list_path,
                                                  set_channels=[int(j) for j in np.flatnonzero(mask)],
                                                  raw_channels=sorted(int(g) % lcf.RAW_CHANNELS_PER_SUBBAND for v in held.values() for g in v)),
                            'known_bad_baselines': known_bad, 'realtime_flags': sets['archived']})
            _write_json(os.path.join(where, f'{sb}.json'), plan)
            record['subbands'][sb] = {'status': 'planned', 'plan': f'{sb}.json', 'sets': sets['count'],
                                      'sha256': _file_sha256(os.path.join(where, f'{sb}.json'))}
        except SubbandRefusal as e:
            record['subbands'][sb] = {'status': 'gap' if isinstance(e, NoSolutions) else 'refused', 'step': e.step, 'reason': str(e)}
    _write_json(night, record)
    return record


def load_plan(night_file, subband):
    """The plan of a planned subband, checked against the sha256 in night_plan.json."""
    with open(night_file) as f:
        row = json.load(f)['subbands'].get(subband) or {}
    if row.get('status') != 'planned':
        raise SubbandRefusal(f"{night_file}: {subband} is not planned ({row.get('status')}: {row.get('reason')})", step=STEP)
    path = os.path.join(os.path.dirname(night_file), row['plan'])
    if _file_sha256(path) != row['sha256']:
        raise SubbandRefusal(f'{path} is not the plan that {os.path.basename(night_file)} names (sha256 differs)', step=STEP)
    with open(path) as f:
        return json.load(f)


def check_inputs(plan):
    """Refuses unless every table and list the plan names still has the plan's checksum, the calibration record that counts for
    the hour still gives this hour and subband the plan's table, and the list of turned antennas still gives the plan's
    antennas (its other changes, a repair of today or a new row, do not concern the hour)."""
    hour = [datetime.datetime.fromisoformat(t) for t in plan['utc_range']]
    lists = (plan['engine']['aoflagger_strategy'], dict(plan['flags_before_peel']['line_channels']),
             plan['flags_before_peel']['known_bad_baselines'])
    named = [(t['path'], t['sha256'], table_sha256) for t in plan['tables'].values()]
    named += [(r.get('path') or r['list_path'], r.get('sha256') or r['list_sha256'], _file_sha256) for r in lists]
    for path, want, digest in named:
        got = digest(path) if os.path.exists(path) else 'no such file'
        if got != want:
            raise SubbandRefusal(f'{path} changed after the plan was written (sha256 {got}, planned {want})', step=STEP)
    bp = plan['tables']['bandpass']
    if bp.get('calibration'):
        cal = calibration_record(bp['calibration']['record'], *hour)
        recorded_subband(cal, plan['subband'])
        if cal['record']['sha256'] != bp['sha256']:
            raise SubbandRefusal(f"{cal['path']} now names another bandpass table, {cal['record']['table']}", step=STEP)
    now, planned = turned_antennas(*hour)['correlator_numbers'], plan['stokes_v_without']['correlator_numbers']
    if now != planned:
        raise SubbandRefusal(f'the list of turned antennas changed after the plan was written: {now or "none"} stay out of the '
                             f"hour's Stokes V, planned {planned or 'none'}", step=STEP)


def main(argv=None):
    from exopipe.common import phase_roots
    from exopipe.common.imaged_subbands import IMAGED_SUBBANDS
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--date', required=True)
    ap.add_argument('--lst', required=True, nargs='+')
    ap.add_argument('--run_label', required=True)
    which = ap.add_mutually_exclusive_group(required=True)
    which.add_argument('--bp_table')
    which.add_argument('--cal_record')
    ap.add_argument('--xy_table', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--subbands', nargs='+', default=list(IMAGED_SUBBANDS))
    ap.add_argument('--unusable', nargs='+', default=[], metavar='SUBBAND=REASON')
    ap.add_argument('--raw_root')
    ap.add_argument('--engine', choices=('gsi', 'standin'), default='gsi')
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s')
    if a.raw_root:
        os.environ[phase_roots.RAW_ROOT_ENV] = a.raw_root
    if any('=' not in u for u in a.unusable):
        ap.error('--unusable takes SUBBAND=REASON')
    unusable = dict(u.split('=', 1) for u in a.unusable)
    planned = 0
    for lst in a.lst:
        try:
            rec = plan_hour(lst, a.date, a.run_label, a.subbands, a.bp_table, a.xy_table, a.out, unusable, a.engine, a.cal_record)
        except SubbandRefusal as e:
            logger.error(f'{lst} {a.date}: REFUSED: {e}')
            continue
        for sb, r in rec['subbands'].items():
            planned += r['status'] == 'planned'
            logger.info(f"{lst} {a.date} {sb}: {r['status']} " + (f"{r['sets']} sets" if r['status'] == 'planned' else f"({r['step']}): {r['reason']}"))
    return 0 if planned else REFUSED_EXIT_CODE


if __name__ == '__main__':
    sys.exit(main())
