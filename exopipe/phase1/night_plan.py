#!/usr/bin/env python3
"""The night plan: one plan file per band-hour (one subband in one LST hour), the only input of the GPU engine step.
Design: STEP5B_GPU_PHASE1_DESIGN_20261130.md R2 and R3, approved by Gregg 2026-12-27.

    night_plan.py --date 2026-10-28 --lst 07h [08h ...] --run_label Run_... --cal_record calibration_table_2026-10-28.json
                  --xy_table X.Xf --out <plan root> [--subbands 41MHz ...] [--raw_root R] [--engine standin]

writes <plan root>/<LST>/<date>/<run label>/<subband>.json for each planned band-hour, then night_plan.json beside them: the
status of every subband asked for ('planned' with its plan's sha256, 'gap' = no usable bandpass solutions for that subband,
'refused') with the reason. Nothing is left to the engine's choice: the sets, the averaging, the bad antennas, the calibration
tables with checksums, the flags before the peel, the peel settings, the switches and the versions all come from the plan.

- Sets: those whose START lies in the LST hour (the engine's own rule: it files a batch under the LST hour of its first set's
  start; the CPU route takes the middle, which moves at most one set per hour), without those the Sun limits of production's
  Phase 1 cut. Archived sets keep their real-time flags in a file beside them (<stamp>_<subband>_flagmeta.bin), their own FLAG
  column is empty: one without that file is left out, by name. A new (raw) hour with more than 40 % of its sets missing is
  refused; an archived one is not (rule of 2026-12-26). Sets that the Sun limits cut are not missing.
- Channels: read from the first, middle and last set; 192 (raw) or 48 (archived, averaged by 4), anything else refused, and so are
  sets whose channels are another subband's than their name says (the correlator's low channel map).
- Antennas: one list per hour, from the antenna-health record and our own check of the hour's sets (antenna_check.py).
- Tables: --cal_record names one of the calibration's own records of the night (JSON files, the same for new and archived nights):
  the table, its sha256, the time it holds for, the status of every subband, and the antennas found turned about the vertical. A night
  runs from 20:00 UTC of the day before its date to 20:00 UTC (record_of_night). It has one record for each part (calibration_table_
  <night>.json, _2, _3 ...): a load of the array's settings, as after an F-engine restart, ends a part. A record is never overwritten;
  of two that begin at the same time the higher number counts. The hour takes the part that holds for most of it; the sets outside
  that part are left out as missing ones, and it must hold for 60 % of the hour, archived or not. 'unusable' subbands are gaps; how
  much of a subband came from the template goes into its plan. The plan takes the very record that --cal_record names, and all
  subbands of an hour keep its table: a newer record of the same part that names another one changes nothing for them. check_inputs
  refuses the plan when the part has ended before the plan's last set since, or its newest record has nothing for the subband.
  A record of format 2 also names the X-Y phase and the leakage table that belong to its bandpass table, and the curve they were
  made from. They are used only with --xy_from record (engine_settings.XY_CURVE_TABLES; the front end asks for what the hour started
  with); else, and when the record names none, --xy_table is the X-Y table and there is no leakage table. A pair that is damaged, of
  another curve than those of engine_settings.XY_CURVES, or that the engine would refuse, refuses the subband: it never falls back on
  the fixed table for single subbands, whose Stokes V would not fit that of the others. The plan's xy_calibration says which, and why; night_plan.json has it for
  the hour, and the front end shows a missing pair with the hour's plan, since that night's Stokes V fits no other night's.
  The table's own content is tested here: one spectral window for the subband, finite solutions, not everything flagged, and
  the time convention of its keyword ModelTime ('start' when absent) equal to the engine's.
- Stokes V: the antennas that the record names as turned stay out of it (turned_antennas). A record of a night in which no run
  measured them refuses the hour.
- Starting map: the files of the sky map from which the imager's recipe starts (sky_prior.py), with checksums; 13 MHz has none.

check_inputs(plan) repeats every checksum and reads the calibration record that counts for the hour again; the engine step calls it
before the engine starts and after it ended.
Exit status: 0 = at least one band-hour planned, 3 (exclusions.REFUSED_EXIT_CODE) = none, 75 (os.EX_TEMPFAIL) = the file system gave an
error for the raw data (no night_plan.json, the error in waiting.json: a wait), 1 = another error (no night_plan.json)."""
import argparse
import contextlib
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

from exopipe.common import phase2_config as cfg, sun_limits                                       # noqa: E402
from exopipe.common.exclusions import RawUnreadable, REFUSED_EXIT_CODE, SubbandRefusal     # noqa: E402
from exopipe.phase1 import antenna_check, aoflagger_step, cross_talk, engine_settings, known_bad_flag, line_channel_flag as lcf, sky_prior   # noqa: E402

PLAN_VERSION = 2                 # 2: xy_calibration
NIGHT_FILE = 'night_plan.json'
WAIT_FILE = 'waiting.json'          # beside where that would be: why the plan could not be made yet
STEP = 'night plan'
CAL_RECORD_FORMATS = (1, 2)                                       # 2: also names an X-Y phase and a leakage table, or neither
XY_KEYS = ('xy_table', 'xy_sha256', 'leakage_table', 'leakage_sha256', 'xy_curve', 'xy_curve_sha256')
UTC = '%Y-%m-%dT%H:%M:%SZ'
CAL_USABLE = ('solved', 'partly_filled', 'template')             # a subband's status in the calibration record; else 'unusable'
CAL_LOCK = 'table.lock'          # casacore rewrites it when a table is opened: not part of a table's checksum
logger = logging.getLogger('night_plan')


class NoSolutions(SubbandRefusal):
    """The bandpass table holds nothing usable for the subband: a gap by name, not a refusal of the hour."""
    step = 'bandpass table'


class NoTableYet(SubbandRefusal):
    """No run of the night has given the calibration what the hour needs; a later one still may."""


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


@contextlib.contextmanager
def reading_raw_data():
    """Turns an error that the file system gives within it into RawUnreadable."""
    try:
        yield
    except OSError as e:
        if not RawUnreadable.means(e):
            raise
        raise RawUnreadable(f'the raw data cannot be read: {e}') from e


def raw_folders(start, end, subbands):
    """Raises RawUnreadable unless the file system answers for the raw data's folders of the hour: the search for the sets takes a folder
    that gives an error for one that is not there."""
    from exopipe.common.phase_roots import raw_root
    root, hours = raw_root(), {t.strftime('%Y-%m-%d/%H') for t in (start, end)}
    try:
        os.listdir(root)
    except OSError as e:                                         # also when it is not there: then the file system is not
        raise RawUnreadable(f'the folder of the raw data cannot be read: {e}') from e
    with reading_raw_data():
        for folder in (os.path.join(root, sb, h) for sb in subbands for h in sorted(hours)):
            with contextlib.suppress(FileNotFoundError):
                os.stat(folder)


def hour_files(start, end, subband):
    """Every set of the subband that starts in [start, end), sorted (raw root: phase_roots.raw_root)."""
    from exopipe.phase2.pipeline_utils import find_archive_files_for_subband
    pad = datetime.timedelta(seconds=10)      # the finder judges start + 5 s; the start decides here
    return [f for f in find_archive_files_for_subband(start - pad, end + pad, subband, logger) if start <= set_start(f) < end]


def sun_ok(starts):
    """Per start time, whether production's Phase 1 would take the set (Sun at most -12 deg rising, -18 deg setting)."""
    from astropy.time import Time
    return ~sun_limits.outside(*sun_limits.sun(Time(starts, scale='utc')))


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
        if isinstance(e, SubbandRefusal) or RawUnreadable.means(e):
            raise
        raise SubbandRefusal(f'{os.path.basename(path)}: its channels could not be read: {type(e).__name__}: {e}', step=STEP) from e
    finally:
        if tmp:
            shutil.rmtree(tmp)


def plan_sets(start, end, subband, held):
    """The plan's 'sets' part, and the channel axis (CHAN_FREQ, CHAN_WIDTH) of the hour's sets. held: the (first, last) time of the
    bandpass table."""
    es = engine_settings
    found = hour_files(start, end, subband)
    if not found:
        raise SubbandRefusal(f'no sets between {start:%Y-%m-%d %H:%M:%S} and {end:%H:%M:%S} UTC', step=STEP)
    dark = sun_ok([set_start(f) for f in found])
    inside = np.array([held[0] <= set_start(f) < held[1] for f in found])
    files = [f for f, ok in zip(found, dark & inside) if ok]
    if not files:
        raise SubbandRefusal(f'the Sun is above the Phase 1 limits in all {len(found)} sets' if not dark.any() else
                             f'the bandpass table holds for none of the {int(dark.sum())} sets within the Sun limits', step=STEP)
    expected = int(sun_ok([start + k * (end - start) / es.SETS_PER_HOUR for k in range(es.SETS_PER_HOUR)]).sum())
    axes = {f: set_channels(f) for f in {files[0], files[len(files) // 2], files[-1]}}
    freq, width = axes[files[0]]
    if any(a[0].shape != freq.shape or not np.allclose(a[0], freq, rtol=0, atol=1.0) for a in axes.values()):
        raise SubbandRefusal('the first, middle and last set of the hour have different channels', step=STEP)
    center = cfg.SUBBAND_FREQ_HZ[subband]['center']              # of its 192 raw channels; the sets of 2023 to 2026 are 12 kHz from it
    if abs(freq.mean() - center) > lcf.RAW_CHANNEL_HZ:
        raise SubbandRefusal(f'the sets named {subband} have channels around {freq.mean() / 1e6:.2f} MHz, not {center / 1e6:.2f} MHz: recorded with '
                             'another channel map', step=STEP)
    if freq.size not in es.CHANBIN:
        raise SubbandRefusal(f'the sets have {freq.size} channels, not {" or ".join(map(str, es.CHANBIN))}', step=STEP)
    archived = freq.size != max(es.CHANBIN)
    beside = {d: set(os.listdir(d)) for d in {os.path.dirname(f) for f in files}} if archived else {}     # one listing, no stat per set
    no_flags = [f for f in files if archived and os.path.basename(flagmeta_path(f) or 'none') not in beside[os.path.dirname(f)]]
    files = sorted(set(files) - set(no_flags))
    left = (f'{len(files)} of the {expected} sets that the hour has within the Sun limits ({len(found)} found, '
            f'{int((~dark).sum())} cut by the Sun limits, {int((dark & ~inside).sum())} outside the time of the bandpass table)')
    if not files:
        raise SubbandRefusal(f'no archived set has its real-time flags file (flagmeta.bin): {left}', step=STEP)
    if not archived and len(files) < expected * (1 - es.MAX_MISSING_FRACTION):
        raise SubbandRefusal(f'more than {es.MAX_MISSING_FRACTION:.0%} of the sets are missing: {left}', step=STEP)
    return {'files': files, 'count': len(files), 'expected': expected, 'found': len(found),
            'cut_by_sun': int((~dark).sum()), 'outside_table': int((dark & ~inside).sum()), 'without_flagmeta': [os.path.basename(f) for f in no_flags],
            'archived': archived, 'channels': int(freq.size), 'chanbin': es.CHANBIN[freq.size]}, freq, width


# ---- the calibration tables ----------------------------------------------------------------------------------------------
# The calibration's own words on the sky model of a bandpass table: separate X and Y beams ('beam'; absent before 2026-12-29: one
# beam for both), calibrators as 'resolved' sources, the baselines used. They go into the plan: nights solved differently differ.
SKY_MODEL_KEYWORDS = ('ModelPolarization', 'ModelShape', 'UVRange')


def read_solutions(path):
    """{'model_time', 'sky_model': its keywords for the model it was solved with, 'windows': [{'freq': Hz per channel, 'flagged': fraction, 'finite': bool, 'dead': antennas,
    'lost': whether an antenna has no solution in one polarization or both, 'alike': whether all antennas have the same solutions and flags,
    'largest': highest amplitude}]} of a CASA calibration table, one entry per spectral window that has rows."""
    from casacore.tables import table
    with table(path, ack=False) as t:
        keys = t.getkeywords()
        out = {'model_time': str(keys.get('ModelTime', 'start')), 'sky_model': {k: str(keys[k]) for k in SKY_MODEL_KEYWORDS if k in keys},
               'windows': []}
        spw, ant = np.asarray(t.getcol('SPECTRAL_WINDOW_ID')), np.asarray(t.getcol('ANTENNA1'))
        gain, flag = np.asarray(t.getcol('CPARAM')), np.asarray(t.getcol('FLAG'))
    with table(os.path.join(path, 'SPECTRAL_WINDOW'), ack=False) as s:
        freqs = {i: np.asarray(s.getcell('CHAN_FREQ', i), float).ravel() for i in sorted(set(spw.tolist()))}
    for i, f in freqs.items():
        sel = spw == i
        fl = flag[sel]                                           # row (antenna), channel, polarization
        used = np.where(fl, 0, gain[sel])
        out['windows'].append({'freq': f, 'flagged': float(fl.mean()), 'finite': bool(np.isfinite(gain[sel][~fl]).all()),
                               'dead': sorted(int(a) for a in ant[sel][fl.reshape(len(fl), -1).all(1)]), 'lost': bool(fl.all(axis=1).any()),
                               'alike': bool((fl == fl[:1]).all() and (used == used[:1]).all()), 'largest': float(np.abs(used).max())})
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


def record_of_night(folder, start):
    """The name of the first calibration record of the night of an hour that begins at start. A night's date is that of its 08:00 UTC,
    12 h either way (the calibration's own rule: local noon to noon), so an hour from 20:00 UTC on belongs to the next date."""
    return os.path.join(folder, f'calibration_table_{start + datetime.timedelta(hours=4):%Y-%m-%d}.json')


def night_records(path):
    """The calibration records of the night that path is a record of, the highest number first (the first record has none)."""
    folder, name = os.path.split(os.path.abspath(path))
    stem = re.sub(r'(_\d+)?\.json$', '', name)
    found = [(int(m.group(1) or 1), n) for n in (os.listdir(folder) if os.path.isdir(folder) else [])
             for m in [re.fullmatch(re.escape(stem) + r'(?:_(\d+))?\.json', n)] if m]
    return [os.path.join(folder, n) for _, n in sorted(found, reverse=True)] or [os.path.join(folder, name)]


def _read_record(path):
    """(record, valid_from, valid_to) of one calibration record. Refuses an unreadable one."""
    try:
        with open(path) as f:
            rec = json.load(f)
        if rec['format'] not in CAL_RECORD_FORMATS:
            raise ValueError(f"format {rec['format']}, not one of {CAL_RECORD_FORMATS}")
        first, last = (datetime.datetime.strptime(rec[k], UTC) for k in ('valid_from', 'valid_to'))
        if rec['table']:
            absent = [k for k in ('sha256', 'model_time', 'kind', 'commit') if not rec[k]]
            absent += [k for s in rec['subbands'] for k in ('subband', 'status') if not s[k]]
            if absent:
                raise ValueError(f'nothing given for {absent}')
    except (OSError, ValueError, KeyError, TypeError) as e:
        raise SubbandRefusal(f'calibration record {path} cannot be used: {type(e).__name__}: {e}', step=STEP) from e
    return rec, first, last


def night_parts(path):
    """The parts of the night that path is a record of, in time order, each {'path', 'record', 'from', 'to'}: its newest record, and the
    time that this holds for, at the latest until the next part begins. A record that cannot be read refuses the night: what it was to
    replace is not known."""
    parts = {}
    for p in night_records(path):
        rec, first, last = _read_record(p)
        parts.setdefault(first, {'path': p, 'record': rec, 'from': first, 'to': last})
    parts = [parts[first] for first in sorted(parts)]
    for part, after in zip(parts, parts[1:]):
        part['to'] = min(part['to'], after['from'])
    return parts


def calibration_record(path, start, end, newest=True):
    """The calibration record that counts for the hour from start to end, {'path', 'sha256', 'record', 'from', 'to'}: that of the part of
    the night that holds for most of it; path itself, for as long as its part lasts, when newest is off. Refuses one that names no
    table, or whose part holds for too little of the hour."""
    parts = night_parts(path)
    if newest:
        cal = max(parts, key=lambda p: min(p['to'], end) - max(p['from'], start))
    else:
        rec, first, last = _read_record(path)
        cal = dict(path=path, record=rec, **{'from': first, 'to': min(last, *(p['to'] for p in parts if p['from'] == first))})
    path, least = cal['path'], 1 - engine_settings.MAX_MISSING_FRACTION
    if min(cal['to'], end) - max(cal['from'], start) < (end - start) * least:
        raise SubbandRefusal(f"the calibration has no record that holds for {least:.0%} of {start:{UTC}} to {end:{UTC}}: {path} holds from "
                             f"{cal['from']:{UTC}} to {cal['to']:{UTC}}", step=STEP)
    if not cal['record']['table']:
        raise NoTableYet(f"calibration record {path} names no table: {cal['record'].get('reason')}", step=STEP)
    return dict(cal, sha256=_file_sha256(path))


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


def xy_choice(cal, use_pair):
    """The X-Y phase and leakage tables that a calibration record gives an hour, as {'curve', ...}: with use_pair the record's
    pair when it names one, else the fixed table. Refuses half a pair, one of another bandpass table and one of another curve than
    those of engine_settings.XY_CURVES."""
    rec = cal['record']
    named = [k for k in XY_KEYS if rec.get(k)]

    def refuse(why):
        raise SubbandRefusal(f"X-Y phase and leakage table of calibration record {cal['path']}: {why}", step=STEP)
    if use_pair and rec['format'] == 2 and set(XY_KEYS) - set(rec):
        refuse(f'the record has no {sorted(set(XY_KEYS) - set(rec))}')
    if not (use_pair and named):
        return {'curve': engine_settings.FIXED_XY, 'reason': 'not switched on' if named else rec.get('xy_reason') or 'the record names none'}
    if len(named) != len(XY_KEYS):
        refuse(f'they belong together; nothing given for {[k for k in XY_KEYS if k not in named]}')
    xy, leakage, uncorrected = rec['xy_table'], rec['leakage_table'], rec.get('leakage_not_corrected')
    if not is_pair(xy, leakage):
        refuse(f'{leakage} is not the leakage table of {xy} (<name>.Df, <name>.Xf)')
    if not os.path.basename(xy).startswith(os.path.basename(rec['table'].rstrip('/')) + '.'):
        refuse(f"{xy} was not made for the bandpass table {rec['table']} (<its name>.<...>.Xf)")
    if rec['xy_curve_sha256'] not in engine_settings.XY_CURVES.get(rec['xy_curve'], ()):
        refuse(f"curve {rec['xy_curve']} with sha256 {rec['xy_curve_sha256']} is not one of {engine_settings.XY_CURVES}")
    if not isinstance(uncorrected, list) or set(uncorrected) - {s['subband'] for s in rec['subbands']}:
        refuse(f'leakage_not_corrected is {uncorrected}, not a list of subbands of the record')
    return dict({k: rec[k] for k in XY_KEYS if k != 'xy_curve'}, curve=rec['xy_curve'], leakage_not_corrected=uncorrected)


def is_pair(xy, leakage):
    return xy.endswith('.Xf') and leakage == xy[:-3] + '.Df'


def check_pair(xy, leakage, freq, corrected):
    """Refuses a subband whose X-Y phase or leakage solutions the engine would refuse (its stages/fastcal.leakage), or whose leakage
    is not zero though the record says that it is not corrected."""
    for what, tab in (('XY-phase', xy), ('leakage', leakage)):
        w = window_at(tab, what, freq)
        step = np.abs(np.diff(w['freq'])).max() if len(w['freq']) > 1 else 0.0
        fault = ('an antenna has no solution in one polarization' if w['lost'] else
                 'it does not reach over the whole subband' if freq.min() < w['freq'].min() - step or freq.max() > w['freq'].max() + step else
                 'the antennas differ' if what == 'leakage' and not w['alike'] else
                 'it is not zero, though the calibration record says that the leakage is not corrected'
                 if what == 'leakage' and not corrected and w['largest'] > 0 else None)
        if fault:
            raise SubbandRefusal(f"{what} table {tab['path']} at {freq.min() / 1e6:.1f}-{freq.max() / 1e6:.1f} MHz: {fault}", step=STEP)


def open_xy_tables(choice, xy_table):
    """{'xy': open_table, 'leakage': open_table}, or the fixed table alone; refuses other tables than the recorded ones."""
    if choice['curve'] == engine_settings.FIXED_XY:
        return {'xy': open_table(xy_table, 'XY-phase')}
    out = {'xy': open_table(choice['xy_table'], 'XY-phase'), 'leakage': open_table(choice['leakage_table'], 'leakage')}
    for k, tab in out.items():
        want = choice[f'{k}_sha256']
        if tab['sha256'] != want:
            raise SubbandRefusal(f"{k} table {tab['path']} is not the recorded one: sha256 {tab['sha256']}, recorded {want}", step=STEP)
    return out


def xy_record(choice, subband):
    """The plan's note of the curve behind a subband's X-Y phase, and whether its leakage is corrected."""
    fixed = choice['curve'] == engine_settings.FIXED_XY
    return {'curve': choice['curve'], 'curve_sha256': choice.get('xy_curve_sha256'), 'reason': choice.get('reason'),
            'leakage_corrected': not fixed and subband not in choice['leakage_not_corrected']}


def recorded_subband(cal, subband):
    """The plan's note of where a subband's solutions come from; NoSolutions when the record calls them unusable."""
    rec = cal['record']
    rows = [s for s in rec['subbands'] if s['subband'] == subband]
    if len(rows) != 1 or rows[0]['status'] not in CAL_USABLE + ('unusable',):
        raise SubbandRefusal(f"calibration record {cal['path']} says {[s['status'] for s in rows]} for {subband}", step=STEP)
    if rows[0]['status'] == 'unusable':
        raise NoSolutions(f"calibration record {cal['path']}: {subband} is unusable: {rows[0].get('reason')}")
    return {'record': cal['path'], 'record_sha256': cal['sha256'], 'holds_from': f"{cal['from']:{UTC}}", 'holds_to': f"{cal['to']:{UTC}}",
            'kind': rec['kind'], 'run': rec.get('run'), 'commit': rec['commit'],
            'status': rows[0]['status'], 'filled_fraction': rows[0].get('filled'), 'reason': rows[0].get('reason') or rec.get('reason')}


def window_at(tab, what, freq):
    """The spectral window of a table for a set's channels (Hz); NoSolutions / SubbandRefusal when it has nothing usable."""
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
    return w


def table_for_subband(tab, what, freq):
    """The plan's record of a table for a set's channels (Hz)."""
    w = window_at(tab, what, freq)
    return {'path': tab['path'], 'sha256': tab['sha256'], 'model_time': tab['model_time'], 'sky_model': tab['sky_model'],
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
    gsi, ttcalx = (None, None) if engine == 'standin' else (es.GSI_COMMIT, es.TTCALX_COMMIT)      # they made none of its images
    return {'name': engine, 'gsi_commit': gsi, 'ttcalx_commit': ttcalx, 'peel': dict(es.PEEL),
            'switches': dict(es.SWITCHES), 'time_convention': es.TIME_CONVENTION,
            'aoflagger_strategy': {'path': aoflagger_step.STRATEGY_FILE, 'sha256': digest}}


def turned_antennas(cal):
    """The plan's note of the antennas that stay out of the hour's Stokes V images: those that the night's own calibration found turned
    about the vertical (Gregg 2026-12-29). The engine cannot make Stokes I alone, so a night in which no run measured them is refused."""
    rec = cal['record']
    rows = rec.get('turned_antennas')
    if rows is None:
        raise NoTableYet(f"calibration record {cal['path']} does not say which antennas are turned: no calibration run measured them", step=STEP)
    try:
        numbers = sorted(r['index'] for r in rows)
        wrong = [n for n in numbers if type(n) is not int or not 0 <= n < 352]
        if wrong or len(set(numbers)) != len(numbers):
            raise ValueError(f'antenna numbers {numbers}')
    except (ValueError, KeyError, TypeError) as e:
        raise SubbandRefusal(f"calibration record {cal['path']}: its turned antennas cannot be used: {type(e).__name__}: {e}", step=STEP) from e
    return {'correlator_numbers': numbers, 'antennas': rows, 'runs': rec.get('turned_from')}


# ---- the sky map that the imager's recipe starts from --------------------------------------------------------------------
def sky_prior_record(subband, freq):
    """The plan's 'sky_prior': the files that sky_prior.py makes the hour's starting map from, with the checksums of the lists beside
    them, and the frequency the imager will ask for; None for a subband without a map, which is imaged without the recipe."""
    es = engine_settings
    if int(subband.replace('MHz', '')) < sky_prior.LOWEST_BAND_MHZ:
        return None
    try:
        paths = sky_prior.input_files(subband, es.SKY_MAPS, es.SKY_MODEL)
        listed = {d: sky_prior.read_sums([os.path.join(d, 'SHA256SUMS')]) for d in (es.SKY_MAPS, es.SKY_MODEL)}
        files = [{'path': p, 'sha256': listed[os.path.dirname(p)][os.path.basename(p)]} for p in paths]
    except (OSError, KeyError, sky_prior.Refused) as e:
        raise SubbandRefusal(f'{subband}: no starting map for the imager: {type(e).__name__}: {e}', step=STEP) from e
    return {'files': files, 'freq_hz': sky_prior.image_frequency(freq[0], freq[-1])}


def plan_hour(lst, date, run_label, subbands, cal_record, xy_table, out, engine='gsi', work_root=None, use_pair=None,
              cross_talk_root=None, cross_talk_without_own='last-passing'):
    """Write the plans of one LST hour; returns night_plan.json's record. Refuses to touch a run that already has one. work_root: a
    folder on the node's own disk, where the antenna check unpacks one set at a time (0.8 GB); None: the system's temporary folder.
    use_pair: whether to take the record's X-Y phase and leakage tables (default: engine_settings.XY_CURVE_TABLES). cross_talk_root: the
    nightly recordings (cross_talk.py), of which each subband's plan names a file (key cross_talk); None: no such key. Raises RawUnreadable,
    with no night_plan.json written, when the file system gives an error for the raw data."""
    use_pair = engine_settings.XY_CURVE_TABLES if use_pair is None else use_pair
    where = os.path.join(out, lst, date, run_label)
    night = os.path.join(where, NIGHT_FILE)
    if os.path.exists(night):
        raise SubbandRefusal(f'{night} exists: a plan is never rewritten, take a new run label', step=STEP)
    record = {'plan_version': PLAN_VERSION, 'lst': lst, 'date': date, 'run_label': run_label, 'subbands': {},
              'created_utc': datetime.datetime.utcnow().strftime(UTC)}
    os.makedirs(where, exist_ok=True)
    if work_root:
        os.makedirs(work_root, exist_ok=True)
    for old in os.listdir(where):                                # plans of an attempt that ended before its night_plan.json
        if re.fullmatch(r'\d+MHz\.json', old):
            os.remove(os.path.join(where, old))
    try:                                                         # what every subband shares: a refusal here refuses all
        start, end = hour_range(lst, date)
        cal = calibration_record(cal_record, start, end, newest=False)
        shared = {'engine': engine_record(engine), 'stokes_v_without': turned_antennas(cal)}
        raw_folders(start, end, subbands)
        with reading_raw_data():
            shared['antennas'] = antenna_check.hour_antennas(start, end, f'{lst} {date}', logger, scratch=work_root)
        bp, choice = open_recorded_table(cal, engine), xy_choice(cal, use_pair)
        xy = open_xy_tables(choice, xy_table)
        record['xy_calibration'] = {'curve': choice['curve'], 'reason': choice.get('reason'),
                                    'switched_on': use_pair}
        raw_channels, list_path, list_sha = lcf.load_list()
        known_bad = known_bad_flag.list_record(known_bad_flag.load_list())
        if cross_talk_root:
            night_of_hour = f'{start + datetime.timedelta(hours=4):%Y-%m-%d}'                  # as record_of_night
            try:
                settings, unknown = cross_talk.settings_of(*(t.replace(tzinfo=datetime.timezone.utc).timestamp() for t in (start, end))), None
            except (OSError, RuntimeError) as e:
                settings, unknown = None, {'path': None, 'own': False, 'reason': f'the analog settings of the hour are not known: {e}'}
    except SubbandRefusal as e:
        record['subbands'] = {sb: {'status': 'refused', 'step': e.step, 'reason': str(e)} for sb in subbands}
        _write_json(night, record)
        return record
    for sb in subbands:
        try:
            source = recorded_subband(cal, sb)
            with reading_raw_data():
                sets, freq, width = plan_sets(start, end, sb, (cal['from'], cal['to']))
            mask, held = lcf.channel_mask(freq, width, raw_channels)
            xy_note = xy_record(choice, sb)
            if 'leakage' in xy:
                check_pair(xy['xy'], xy['leakage'], freq, xy_note['leakage_corrected'])
            plan = dict(shared, plan_version=PLAN_VERSION, lst=lst, date=date, run_label=run_label, subband=sb,
                        utc_range=[start.isoformat(), end.isoformat()], sets=sets,
                        tables={'bandpass': dict(table_for_subband(bp, 'bandpass', freq), calibration=source),
                                **{k: table_for_subband(t, 'XY-phase' if k == 'xy' else k, freq) for k, t in xy.items()}},
                        xy_calibration=xy_note,
                        sky_prior=sky_prior_record(sb, freq),
                        flags_before_peel={
                            'line_channels': dict(lcf.list_record(list_path, list_sha), path=list_path,
                                                  set_channels=[int(j) for j in np.flatnonzero(mask)],
                                                  raw_channels=sorted(int(g) % lcf.RAW_CHANNELS_PER_SUBBAND for v in held.values() for g in v)),
                            'known_bad_baselines': known_bad, 'realtime_flags': sets['archived']})
            if cross_talk_root:
                plan['cross_talk'] = unknown or cross_talk.choose(cross_talk_root, night_of_hour, sb, settings, cross_talk_without_own)
            _write_json(os.path.join(where, f'{sb}.json'), plan)
            record['subbands'][sb] = {'status': 'planned', 'plan': f'{sb}.json', 'sets': sets['count'],
                                      'sha256': _file_sha256(os.path.join(where, f'{sb}.json'))}
            if not plan.get('cross_talk', {'own': True})['own']:                          # shown with the hour (front.py)
                record['subbands'][sb]['cross_talk'] = f"{plan['cross_talk'].get('night') or 'none'} ({plan['cross_talk']['reason'][:200]})"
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
        plan = json.load(f)
    if plan['plan_version'] != PLAN_VERSION:
        raise SubbandRefusal(f"{path} is a plan of version {plan['plan_version']}, this code reads version {PLAN_VERSION}", step=STEP)
    return plan


def check_inputs(plan):
    """Refuses unless the tables, the AOFlagger strategy, the flag lists and the sky maps still have the plan's checksums, and the newest
    calibration record of the plan's part of the night still has a table for all of the plan's sets and the subband. Which tables, and
    which turned antennas, is not compared: the subbands of an hour keep those of the record that the hour started with."""
    lists = (plan['engine']['aoflagger_strategy'], dict(plan['flags_before_peel']['line_channels']),
             plan['flags_before_peel']['known_bad_baselines'])
    named = [(t['path'], t['sha256'], table_sha256) for t in plan['tables'].values()]
    named += [(r.get('path') or r['list_path'], r.get('sha256') or r['list_sha256'], _file_sha256) for r in lists]
    named += [(f['path'], f['sha256'], _file_sha256) for f in (plan['sky_prior'] or {'files': []})['files']]
    if (plan.get('cross_talk') or {}).get('path'):
        named.append((plan['cross_talk']['path'], plan['cross_talk']['sha256'], _file_sha256))
    for path, want, digest in named:
        got = digest(path) if os.path.exists(path) else 'no such file'
        if got != want:
            raise SubbandRefusal(f'{path} changed after the plan was written (sha256 {got}, planned {want})', step=STEP)
    own = plan['tables']['bandpass']['calibration']
    now = next(p for p in night_parts(own['record']) if f"{p['from']:{UTC}}" == own['holds_from'])
    if not now['record']['table']:
        raise SubbandRefusal(f"calibration record {now['path']} names no table any more: {now['record'].get('reason')}", step=STEP)
    if set_start(plan['sets']['files'][-1]) >= now['to']:
        raise SubbandRefusal(f"the bandpass table of the plan holds only until {now['to']:{UTC}} since {now['path']}", step=STEP)
    recorded_subband(dict(now, sha256=None), plan['subband'])


def main(argv=None):
    from exopipe.common import phase_roots
    from exopipe.common.imaged_subbands import IMAGED_SUBBANDS
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--date', required=True)
    ap.add_argument('--lst', required=True, nargs='+')
    ap.add_argument('--run_label', required=True)
    ap.add_argument('--cal_record', required=True)
    ap.add_argument('--xy_table', required=True)
    ap.add_argument('--xy_from', choices=('record', 'fixed'), default='record' if engine_settings.XY_CURVE_TABLES else 'fixed',
                    help="the X-Y phase and leakage tables: the calibration record's, or --xy_table without a leakage table")
    ap.add_argument('--out', required=True)
    ap.add_argument('--subbands', nargs='+', default=list(IMAGED_SUBBANDS))
    ap.add_argument('--raw_root')
    ap.add_argument('--work_root', help="a folder on the node's own disk")
    ap.add_argument('--engine', choices=('gsi', 'standin'), default='gsi')
    ap.add_argument('--cross_talk_root', help='the nightly recordings of the signals passed between antennas (cross_talk.py)')
    ap.add_argument('--cross_talk_without_own', choices=cross_talk.WITHOUT_OWN, default='last-passing',
                    help='what a subband takes whose file of the night did not pass')
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s')
    if a.raw_root:
        os.environ[phase_roots.RAW_ROOT_ENV] = a.raw_root
    planned = waiting = 0
    for lst in a.lst:
        try:
            rec = plan_hour(lst, a.date, a.run_label, a.subbands, a.cal_record, a.xy_table, a.out, a.engine, a.work_root,
                            a.xy_from == 'record', a.cross_talk_root, a.cross_talk_without_own)
        except SubbandRefusal as e:
            logger.error(f'{lst} {a.date}: REFUSED: {e}')
            continue
        except RawUnreadable as e:
            logger.error(f'{lst} {a.date}: WAITS: {e}')
            _write_json(os.path.join(a.out, lst, a.date, a.run_label, WAIT_FILE), {'reason': str(e)})
            waiting += 1
            continue
        xy = rec.get('xy_calibration') or {}
        if xy.get('switched_on') and xy['curve'] == engine_settings.FIXED_XY:
            logger.warning(f"{lst} {a.date}: fixed X-Y table, no leakage correction: {xy['reason']}")
        for sb, r in rec['subbands'].items():
            planned += r['status'] == 'planned'
            logger.info(f"{lst} {a.date} {sb}: {r['status']} " + (f"{r['sets']} sets" if r['status'] == 'planned' else f"({r['step']}): {r['reason']}"))
    return os.EX_TEMPFAIL if waiting else 0 if planned else REFUSED_EXIT_CODE


if __name__ == '__main__':
    sys.exit(main())
