"""Readers of the tables the hour's highlights come from. Every value is read from a table that a search, a catalog,
the forced photometry or the page build wrote, or is given by the served page's own code; a table, column or rule that is
missing becomes a sentence in the block's limits, never a guess.

Untargeted candidates - the served deep and 10-minute review pages, Stokes V and I (config notify.PAGES; Gregg
2026-11-14). The page registry of the two-port server names each page's code, arguments and environment; page_rule.py
builds the page's own object from them. A detection of the hour is LISTED when its candidate is listed on its page and the
detection itself passes
  - the five value filters of config notify (S/N, elevation, count of detections in its epoch image, fitted size, fitted
    axis ratio), with the page's own values - but the elevation's (below);
  - every default filter of its page;
  - the page's bright-source filter at the allowed mean sky loss of config notify;
and its candidate is not credibly matched to a known pulsar. One row per candidate, tier and Stokes: the hour's most
significant passing detection. <run>/master_catalog.csv gives the formal S/N (`global_snr`) where the tier records one.
The elevation is the EXACT elevation at its tier floor's time (as ruled 2026-12-19,
R-GREGG-20261219-ELEVATION-EXACT-ON-SERVED-AND-DOC-UPDATE-APPROVED), at the position that floor judges (floor_elevations):
the listed row's Elevation column (set_floor_elevations) and the elevation filter above (collect) are the same value. It
is computed here under the current config, so it is not always the value the served run was floored on: a run whose
record says its floor applied another elevation, one that predates the record (production's code: the formula), or one
without a record of its floor's method - the limits say so per page (floored_as). The position is the run's
master_catalog.csv row, else its master_catalog_asrun.csv row (a detection the conformance removed, which the page shows
as a filtered row). A detection with neither, or without its frame or window time, is judged on the page's own value,
the formula at the middle of the LST hour, as before; the limits count those.

Targets - the served forced-photometry event lists (config notify.FORCED_RUN: events at or above each sample's detection
threshold, each with its association verdict from the astrometry module), under the same value filters (the elevation:
the exact elevation at the floor's time of a deep, 10-minute or 1-minute event; a 10-second event's integration instant
is not in the event lists the email reads, so it keeps the formula at the middle of the LST hour, said in the limits; an
event without a position is not judged and fails - targets), and the cross-match columns of the catalogs above (xm_best,
offset percentile, chance-coincidence probability).
"""
import csv
import json
import os
import re

_CACHE = {}
_UTC = re.compile(r'_(\d{8})_(\d{6})(?:_|$)')
_WIN = re.compile(r'T(\d\d)(?:_|$)')


def _rows(path, needle=None):
    """DictReader rows of a CSV; with a needle only the lines that contain it are parsed (the tables are large)."""
    with open(path, newline='') as f:
        head = f.readline()
        while head.startswith('#'):
            head = f.readline()
        cols = next(csv.reader([head]))
        lines = (l for l in f if not l.startswith('#') and (needle is None or needle in l))
        for r in csv.reader(lines):
            yield dict(zip(cols, r))


def _f(x):
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if v == v else None


def _registry(CFG):
    with open(CFG.notify.REGISTRY) as f:
        pages = json.load(f)['pages']
    out = {}
    for p in pages:
        a = p.get('argv') or []
        g = lambda k: a[a.index(k) + 1] if k in a and a.index(k) + 1 < len(a) else None   # noqa: E731
        out[p['id']] = {'run': g('--run'), 'cat': g('--catalog-dir'), 'code': p.get('code'), 'entry': p}
    return out


_RULES = {}


def _rule(pid, p, CFG):
    """The page's own rule (page_rule.PageRule: its filter values, default filters, pulsar match and bright-source
    staircase at notify.BRIGHT_SKY_LOSS), built once per process and page."""
    if pid not in _RULES:
        from exopipe.phase3.lib.notify import page_rule
        _RULES[pid] = page_rule.PageRule(p['entry'], CFG.notify.BRIGHT_SKY_LOSS)
    return _RULES[pid]


HONED = ('snr', 'elev', 'nve', 'size', 'axis')       # the five value filters, by the page's own keys


def honed(m, n_max, c):
    """{filter: passes} of one detection's values for the five value filters of config notify (Gregg 2026-11-14). A
    missing value fails its filter, as on the pages. n_max: the count at the page's percentile breakpoint."""
    v = m.get
    return {'snr': v('snr') is not None and v('snr') > c.SNR_MIN,
            'elev': v('elev') is not None and v('elev') > c.ELEVATION_MIN_DEG,
            'nve': v('nve') is not None and n_max is not None and v('nve') <= n_max,
            'size': v('size') is not None and v('size') < c.SIZE_MAX_BEAMS,
            'axis': v('axis') is not None and v('axis') < c.AXIS_RATIO_MAX}


def elevation_deg(lst_hours, ra_deg, dec_deg, lat_deg):
    """Elevation from geometry (the pages' formula), degrees."""
    import math
    ha = math.radians(lst_hours * 15.0 - ra_deg)
    return math.degrees(math.asin(math.sin(math.radians(dec_deg)) * math.sin(math.radians(lat_deg))
                                  + math.cos(math.radians(dec_deg)) * math.cos(math.radians(lat_deg)) * math.cos(ha)))


def _when(cid, det_date, lst):
    """The time of a detection as its tables record it: a UTC stamp in the frame name (10-s, 1-minute), the 10-minute
    window of the hour, or the night and LST hour (deep)."""
    m = _UTC.search(cid)
    if m:
        d, t = m.groups()
        return f'{d[:4]}-{d[4:6]}-{d[6:]} {t[:2]}:{t[2:4]}:{t[4:]}'
    w = _WIN.search(det_date or '') or _WIN.search(cid)
    if w:
        return f'{(det_date or "")[:10]}, 10-minute window {int(w.group(1)) + 1} of 6 of LST {lst}'
    return f'{(det_date or "")[:10]}, LST {lst} hour'


_XM = re.compile(r'^(?P<sample>[^:]+):(?P<name>[^(]+?)\s*(?:\((?P<stats>.*)\))?$')


def _xm(s):
    """(sample prefix, target name, offset percentile, chance-coincidence probability, ambiguous) of a served row's
    cross-match: its own columns where the catalog has them (deep, 10-minute), else the statistics written inside the
    xm_best text (10-s, 1-minute: '... pct 11, E=0.360, p=3.9e-03')."""
    m = _XM.match((s.get('xm_best') or '').strip())
    if not m:
        return None
    pct, pch = _f(s.get('xm_offset_pct')), _f(s.get('xm_p_chance'))
    st = m.group('stats') or ''
    if pct is None:
        q = re.search(r'pct\s+([0-9.]+)', st)
        pct = _f(q.group(1)) if q else None
    if pch is None:
        q = re.search(r'\bp=([0-9.eE+-]+)', st)
        pch = _f(q.group(1)) if q else None
    amb = str(s.get('xm_ambiguous', '')).strip() not in ('', '0', 'False')
    return m.group('sample'), m.group('name').strip(), pct, pch, amb


_FRAME_TIMES = {}        # {(<deep run>/frame_times.csv, mtime, size): {(Stokes, LST, band, night): (DATE-OBS, DATE-END)}}
WINDOW_TIMES = None      # tests: times(lst, night, band, Stokes, k) in place of the window stack images' header read


def _frame_times(run):
    """A deep run's frame_times.csv (the frames' DATE-OBS / DATE-END, the times its floor is judged at; the
    conformant_catalog content test reads the same file), or None without one."""
    p = os.path.join(run, 'frame_times.csv')
    try:
        st = os.stat(p)
    except OSError:
        return None
    key = (p, st.st_mtime, st.st_size)
    if key not in _FRAME_TIMES:
        _FRAME_TIMES[key] = {(r['stokes'], r['lst'], r['band'], r['date']): (r['date_obs'], r['date_end']) for r in _rows(p)}
    return _FRAME_TIMES[key]


def floor_position(tier, r):
    """(RA, Dec) deg at which the tier's elevation floor judged a master_catalog.csv row: deep - the peak pixel's
    (peak_ra, peak_dec) once fitted, else (ra, dec), as the conformance and its content test (lib/catalog/tests.
    conformance_record); 10-minute - (ra, dec), the fitted position the fitted floor judges (tier_sublst.
    elevation_floor_fitted). None in place of a value the row does not have."""
    if tier == 'deep' and _f(r.get('peak_ra')) is not None and _f(r.get('peak_dec')) is not None:
        return _f(r['peak_ra']), _f(r['peak_dec'])
    return _f(r.get('ra')), _f(r.get('dec'))


def floor_elevations(specs, lst):
    """[(elevation deg, None) or (None, why there is none)], one per spec (tier, run, (RA, Dec) deg or None, date, band,
    Stokes): the EXACT elevation at the tier floor's time (as ruled 2026-12-19) at that position - the function the floor
    applies under the current config, at the same time and position. It is not the value a served run was floored on when
    that run's floor applied another elevation, and it may not be when the run has no record of its floor (floored_as says
    which). The one implementation of the email's elevation: its
    Elevation column (set_floor_elevations) and its elevation filter (collect, targets) read it.
      deep       removal_rules.deep_elevations under catalog_conform.DEEP_ELEV_EPOCH / DEEP_ELEV_FUNCTION (exact AltAz at the
                 frame's mid-time; one evaluation per frame), the frame's times from <run>/frame_times.csv (date: the night);
      10-minute  tier_sublst.window_exact_elevations (exact AltAz at the window's mid-time, from its stack image's header;
                 date: <night>T<window>), one call per window: a window whose header cannot be read, or whose time the
                 IERS table does not cover, takes only its own rows' values;
      1-minute   core/astrometry.elevation_exact_deg at the snapshot floor's instant, snapshot_time_unix('1min'): the middle
                 of the block's own UTC minute, its ts + 30 s (date: the block's ts, YYYYMMDD_HHMMSS, a minute start);
      10-s       none: the snapshot floor judges a 10-s row at its integration's mid-instant (instant_mid_unix), which the
                 forced event lists do not carry, and the file-name time differs from it by up to 15 min.
    A spec whose position, time or tier floor is missing has none - never another elevation in its place."""
    import calendar
    import time as _time
    import numpy as np
    from exopipe.phase3.lib.search import removal_rules as RR
    out = [None] * len(specs)
    frames, windows, minutes = {}, {}, {}
    for i, (tier, run, pos, date, band, stokes) in enumerate(specs):
        if pos is None or None in pos:
            out[i] = (None, 'no position: neither the run\'s master_catalog.csv nor its master_catalog_asrun.csv has its RA '
                            'and Dec')
        elif tier == 'deep':
            ft = _frame_times(run) if run else None
            t = ft.get((stokes, lst, band, str(date)[:10])) if ft else None
            frames.setdefault((run, t), []).append(i)
        elif tier == '10-minute':
            windows.setdefault((str(date), band, stokes), []).append(i)
        elif tier == '1-minute':
            try:
                ts = calendar.timegm(_time.strptime(str(date), '%Y%m%d_%H%M%S'))
            except ValueError:
                ts = None
            if ts is None or ts % 60:
                out[i] = (None, f'no 1-minute instant: its ts {date!r} is not a block\'s minute start (YYYYMMDD_HHMMSS)')
            else:
                minutes.setdefault(ts, []).append(i)
        elif tier == '10-s':
            out[i] = (None, 'no 10-second instant: the forced event lists carry the file-name time, not the integration\'s '
                            'mid-instant (instant_mid_unix) the snapshot floor judges at; they differ by up to 15 min')
        else:
            out[i] = (None, f'no elevation floor of tier {tier!r} is known here')
    for (run, t), ii in frames.items():
        try:
            if not t:                               # frame-mid refuses without the frame's times, and says so
                RR.deep_elevation(lst, specs[ii[0]][2][0], specs[ii[0]][2][1], frame_time=t)
            el = np.atleast_1d(RR.deep_elevations(lst, [specs[i][2][0] for i in ii], [specs[i][2][1] for i in ii],
                                                  [t] * len(ii)))
            for i, e in zip(ii, el):
                out[i] = (float(e), None) if np.isfinite(e) else (None, 'no finite floor elevation')
        except Exception as e:                      # noqa: BLE001 - no frame time (frame-mid refuses), a time outside the table
            for i in ii:
                out[i] = (None, f'no floor elevation ({type(e).__name__}: {e}); frame times: '
                                f'{os.path.join(run or "<no deep page run>", "frame_times.csv")}')
    if windows:
        try:
            from exopipe.phase3.core.env import legacy_root
            from exopipe.phase3.lib.catalog import tier_sublst as TS
            ops = legacy_root('exopipe_ops') if WINDOW_TIMES is None else None
        except Exception as e:                      # noqa: BLE001 - said, not guessed
            for ii in windows.values():
                for i in ii:
                    out[i] = (None, f'the window times cannot be read ({type(e).__name__}: {e})')
            windows = {}
        for (date, band, stokes), ii in windows.items():   # one window per call: a failure stays in its window
            try:
                el, _no_time = TS.window_exact_elevations(ops, [(lst, str(specs[i][3]), specs[i][4], specs[i][5],
                                                                 specs[i][2][0], specs[i][2][1]) for i in ii],
                                                          times=WINDOW_TIMES)
                for i, e in zip(ii, el):
                    out[i] = (float(e), None) if np.isfinite(e) else \
                        (None, 'no window time: its window stack image or its DATE-OBS / DATE-END is missing')
            except Exception as e:                  # noqa: BLE001 - said, not guessed
                for i in ii:
                    out[i] = (None, f'the window time of {lst} {date} {band} {stokes} cannot be used '
                                    f'({type(e).__name__}: {e})')
    if minutes:
        from exopipe.phase3.core import astrometry as A
        for ts, ii in minutes.items():              # one instant per call: a time outside the IERS table stays in its minute
            try:
                el = A.elevation_exact_deg([specs[i][2][0] for i in ii], [specs[i][2][1] for i in ii],
                                           A.snapshot_time_unix('1min', None, ts))
                for i, e in zip(ii, el):
                    out[i] = (float(e), None) if np.isfinite(e) else (None, 'no finite exact elevation')
            except Exception as e:                  # noqa: BLE001 - said, not guessed
                for i in ii:
                    out[i] = (None, f'no exact elevation at the 1-minute instant ({type(e).__name__}: {e})')
    return out


# The 10-minute floor judged the formula at the window's nominal LST (gate_inputs.window_elevation) until its exact
# elevation entered the code (commit 019ecce0, 2026-12-19T05:14Z, as ruled 2026-12-19,
# R-GREGG-20261219-ELEVATION-EXACT-ON-SERVED-AND-DOC-UPDATE-APPROVED): a 10-minute catalog written before that day was
# floored by the formula code; a later one without a record may have been floored either way. Only a run with no
# chain records at all is judged by that time (floored_as): the 10-minute chain records its floor since
# FINDING-20261222-TENMIN-CHAIN-DOES-NOT-RECORD-FLOOR-ELEVATION-FUNCTION (tier_sublst.FLOOR_STAGES).
TENMIN_EXACT_SINCE_UTC = '2026-12-19T00:00:00Z'
_FLOORED_OTHER = (', not on the exact elevation at the floor\'s time (as ruled 2026-12-19) that the Elevation column shows '
                  'and the elevation filter judges: a listed elevation is not the value that run was floored on')
_FLOORED_UNKNOWN = (': the Elevation column shows, and the elevation filter judges, the exact elevation at the floor\'s '
                    'time (as ruled 2026-12-19), which may not be the value that run was floored on')


def _fn_words(fn):
    """The words of a recorded floor function."""
    return {'formula': 'the formula', 'exact-altaz': 'the exact elevation (astropy AltAz)'}.get(fn, f'the function {fn!r}')


def _floor_words(epoch, fn):
    """The words of a recorded floor: its function, then its time (a 10-minute frame is its window)."""
    t = {'mid-hour': 'at the middle of the LST hour', 'frame-mid': 'at the frame\'s mid-time'}.get(epoch, f'at {epoch!r}')
    return f'{_fn_words(fn)} {t}'


# The chains' records of their floor (stage.json beside a stage copy of master_catalog.csv, under
# <run>/_records/catalog/<label>/): deep - the conform stage's record (deep_chain write_stage_json), whose catalog the
# conform or the fit-positions stage copied; 10-minute - the records of both stages that apply its floor (tier-rules: at
# the peak positions; fitpos: at the fitted ones; tier_sublst.FLOOR_STAGES, Stage.keep_stage_copy), whose catalog the
# fit-positions stage copied (the last stage to rewrite it). (records, copies, what)
_CHAIN_FLOOR = {'deep': (('stage_conform',), ('stage_conform', 'stage_fitpos'), 'deep-chain conform stage record'),
                '10-minute': (('stage_tier-rules', 'stage_fitpos'), ('stage_fitpos',),
                              '10-minute-chain floor stage record')}


def _same_bytes(a, b):
    """Whether files ``a`` and ``b`` hold the same bytes, read in full by ordinary reads. Not filecmp.cmp: even with
    shallow=False it caches its answer by each file's size and modification time, so a copy rewritten with other bytes of
    the same size and time (shutil.copy2 keeps the source's time) would be answered from the cache."""
    try:
        if os.path.getsize(a) != os.path.getsize(b):
            return False
        with open(a, 'rb') as fa, open(b, 'rb') as fb:
            while True:
                x, y = fa.read(1 << 20), fb.read(1 << 20)
                if x != y:
                    return False
                if not x:
                    return True
    except OSError:
        return False


def chain_floor_record(tier, run):
    """The record of the elevation floor the served run's master_catalog.csv went through, by the chain of ``tier``
    (_CHAIN_FLOOR): (elev_epoch, elev_function, the record's path) or (None, None, why). A label's records belong to the
    served catalog when one of that label's stage copies (deep: stage_conform, stage_fitpos; 10-minute: stage_fitpos) has
    the served file's content (compared byte for byte); every record of a label that belongs must be there (10-minute: the
    floor at the peak positions and the floor at the fitted ones). why is 'predates' when the run has no chain records at
    all; otherwise it says why there is no record: none belongs, one is missing, the ones that belong disagree, or one names
    no elev_epoch / elev_function. The conformance content test reads the deep record the same way (lib/catalog/tests.py
    _stage_info: the stage.json beside the copy it tests)."""
    records, copies, what = _CHAIN_FLOOR[tier]
    base = os.path.join(run, '_records', 'catalog')
    served = os.path.join(run, 'master_catalog.csv')
    if not os.path.isdir(base):
        return None, None, 'predates'
    recs, n = {}, 0
    for label in sorted(os.listdir(base)):
        sjs = [os.path.join(base, label, r, 'stage.json') for r in records]
        if not os.path.isfile(sjs[-1]):
            continue
        n += 1
        cps = [os.path.join(base, label, s, 'master_catalog.csv') for s in copies]
        if not (os.path.isfile(served) and any(os.path.isfile(c) and _same_bytes(c, served) for c in cps)):
            continue
        for sj in sjs:
            if not os.path.isfile(sj):
                return None, None, (f'{sj}, a {what} of the label whose stage copy is its master_catalog.csv, is missing '
                                    f'(that stage\'s floor is not recorded)')
            try:
                with open(sj) as f:
                    st = json.load(f)
            except (OSError, ValueError) as e:
                return None, None, f'{sj} cannot be read ({type(e).__name__})'
            recs[sj] = (st.get('elev_epoch'), st.get('elev_function'))
    if not recs:
        return None, None, (f'none of the {n} {what}s under {base} belongs to its master_catalog.csv: no stage copy has '
                            f'its content' if n else f'{base} holds no {what}')
    if len(set(recs.values())) > 1:
        return None, None, (f'the {what}s that belong to its master_catalog.csv disagree: '
                            + '; '.join(f'{k} records {v[0]!r}, {v[1]!r}' for k, v in sorted(recs.items())))
    sj = sorted(recs)[0]
    epoch, fn = recs[sj]
    if not (epoch and fn):
        return None, None, f'{sj}, the {what} that belongs to it, names no elev_epoch / elev_function'
    return epoch, fn, sj + (f' (and {len(recs) - 1} more alike)' if len(recs) > 1 else '')


def floored_as(tier, run, CFG):
    """None when the served run's elevation floor applied the elevation the email shows (floor_elevations); else the
    words that follow "the served run <run>" in the page's limit: what its floor applied, as its record says, or that it
    has no record. The words state the formula only where a record says so or the code of the time had nothing else.
    The record is the chain's that belongs to the served catalog (chain_floor_record); chain records none of which
    belongs to the catalog, one missing, or records that disagree, are no record.
    deep: the email's elevation is catalog_conform's (DEEP_ELEV_EPOCH, DEEP_ELEV_FUNCTION). A run with no chain records at
    all predates the chain: production's conformance floored it at the middle of the LST hour with the formula (the
    conformance content test's rule for a catalog without a record, lib/catalog/tests.py conformance_record).
    10-minute: the email's elevation is the floor's own (tier_sublst.FLOOR_ELEV_EPOCH, FLOOR_ELEV_FUNCTION). Only a run
    with no chain records at all is judged by the time it was written: a catalog written before the exact 10-minute floor
    entered the code (TENMIN_EXACT_SINCE_UTC) was floored on the formula at the window's nominal LST; a later one has no
    record."""
    import calendar
    import time as _time
    if tier not in _CHAIN_FLOOR:
        return None
    epoch, fn, src = chain_floor_record(tier, run)
    if tier == 'deep':
        cc = CFG.catalog_conform
        want = (cc.DEEP_ELEV_EPOCH, cc.DEEP_ELEV_FUNCTION)
        if src == 'predates':
            return (f'was floored on the formula at the middle of the LST hour (no record of its floor\'s function: no '
                    f'deep-chain records, {os.path.join(run, "_records", "catalog")}: production\'s code)'
                    + _FLOORED_OTHER)
    else:
        try:
            from exopipe.phase3.lib.catalog import tier_sublst as TS
            want = (TS.FLOOR_ELEV_EPOCH, TS.FLOOR_ELEV_FUNCTION)
        except Exception as e:                      # noqa: BLE001 - said, not guessed
            return (f'has no record of the elevation its floor applied that can be read here (the 10-minute floor\'s '
                    f'convention, tier_sublst, cannot be imported: {type(e).__name__}: {e})' + _FLOORED_UNKNOWN)
        if src == 'predates':
            p = os.path.join(run, '_records', 'catalog')
            try:
                t = os.stat(os.path.join(run, 'master_catalog.csv')).st_mtime
            except OSError:
                t = None
            when = _time.strftime('%Y-%m-%d %H:%M UTC', _time.gmtime(t)) if t is not None else None
            if t is not None and t < calendar.timegm(_time.strptime(TENMIN_EXACT_SINCE_UTC, '%Y-%m-%dT%H:%M:%SZ')):
                return (f'was floored on the formula at the window\'s nominal LST (no record of its floor\'s method: no '
                        f'10-minute-chain records, {p}; its master_catalog.csv was written {when}, before the exact '
                        f'10-minute floor entered the code on 2026-12-19: built by the formula code)' + _FLOORED_OTHER)
            return (f'has no record of the elevation its floor applied (no 10-minute-chain records, {p}; its '
                    f'master_catalog.csv was written {when or "at a time that cannot be read"}, not before the exact '
                    f'10-minute floor entered the code on 2026-12-19)' + _FLOORED_UNKNOWN)
    if epoch is None:
        return f'has no record of the elevation its floor applied ({src})' + _FLOORED_UNKNOWN
    if (epoch, fn) == want:
        return None
    return f'was floored on {_floor_words(epoch, fn)} (as its {src} records)' + _FLOORED_OTHER


def _floor_spec(r):
    """floor_elevations' spec of a listed row (sources.collect's, with its '_floor': tier, run, the position its floor
    judges, its date)."""
    tier, run, pos, date = r.get('_floor') or (r.get('tier'), None, None, '')
    return tier, run, pos, date, r.get('band'), r.get('stokes')


def set_floor_elevations(rows, lst):
    """Sets 'elevation_deg' of each listed row to the exact elevation at its tier floor's time (floor_elevations; as ruled
    2026-12-19): the value collect() judged the row's elevation filter on ('_floor_el'), else floor_elevations of its
    '_floor'. A row without
    one keeps None - the column shows no value, never another elevation - and is named in the returned limit sentences."""
    lost = {}
    need = [r for r in rows if '_floor_el' not in r]
    for r, v in zip(need, floor_elevations([_floor_spec(r) for r in need], lst)):
        r['_floor_el'] = v
    for r in rows:
        r['elevation_deg'], why = r['_floor_el']
        if r['elevation_deg'] is None:
            lost.setdefault((r['tier'], r['stokes'], why), []).append(r.get('link_text'))
    return [f'{tier} Stokes {st}: the Elevation column is empty for {len(ids)} listed candidate(s), e.g. {ids[:3]} - {why}'
            for (tier, st, why), ids in lost.items()]


def collect(item, CFG):
    """Everything the block needs for one hour: (transient rows sorted by significance, per-page counts, target rows from
    the catalogs' cross-match, limits, {'images': per page (count at the percentile breakpoint, {epoch image: count}),
    'xm_hidden': cross-matched detections that do not pass})."""
    if item in _CACHE:
        return _CACHE[item]
    lst, date = item.split('_', 1)
    needle = f'{lst}_{date}'
    c = CFG.notify
    limits, per_tier, rows, xm_targets, empty, images, xm_hidden = [], {}, [], [], [], {}, 0
    try:
        reg = _registry(CFG)
    except (OSError, ValueError, KeyError) as e:
        reg = None
        limits.append(f'the page registry {c.REGISTRY} cannot be read ({type(e).__name__}): no untargeted '
                      f'candidate of any tier is listed')
    for (tier, stokes), pid in (c.PAGES.items() if reg is not None else ()):
        name = f'{tier} Stokes {stokes}'
        p = reg.get(pid)
        if not p or not p['run'] or not p.get('code'):
            limits.append(f'{name}: page {pid} is not in the registry - not listed')
            continue
        try:
            rule = _rule(pid, p, CFG)
            hour = rule.hour(lst, date)
        except Exception as e:                      # noqa: BLE001 - a rule that cannot be evaluated is said, not guessed
            limits.append(f'{name}: the rule of page {pid} cannot be evaluated from the page\'s own code '
                          f'({type(e).__name__}: {e}) - not listed; the forced-photometry events of this tier and Stokes '
                          f'fail the epoch-image count filter (no count)')
            continue
        if rule.stokes != stokes:
            limits.append(f'{name}: page {pid} is a Stokes {rule.stokes} page by its own code, not Stokes {stokes} as '
                          f'config notify.PAGES names it - not listed; the forced-photometry events of this tier and Stokes '
                          f'fail the epoch-image count filter (no count)')
            continue
        for w in rule.warnings:
            limits.append(f'{name}, page {pid}: {w}')
        bp = rule.ref.get('nve') or []
        n_max = bp[c.N_EPOCH_MAX_PERCENTILE] if len(bp) == 101 else None
        # the hour's rows of the run's per-detection table: the formal S/N where the tier records one, and the count of
        # each epoch image as the page counts it (Stokes V: the search's recorded n_v_epoch of the image; Stokes I: the
        # table's Stokes I rows of the band and night), for the forced-photometry events of the same images. The table is
        # streamed and only the hour's lines are parsed.
        formal, count, posn = {}, {}, {}           # posn: cand_id -> the position the tier's floor judges
        hour = list(hour)
        mc = os.path.join(p['run'], 'master_catalog.csv')
        if not os.path.exists(mc):
            count = None
            limits.append(f'{name}: page {pid}\'s run has no {mc}: no formal S/N, and the forced-photometry events of '
                          f'this tier and Stokes fail the epoch-image count filter (no count)')
        else:
            for r in _rows(mc, needle):
                if r.get('lst') != lst or r.get('date', '')[:10] != date or r.get('stokes', stokes) != stokes:
                    continue
                if 'global_snr' in r:
                    formal[r['cand_id']] = _f(r.get('global_snr'))
                posn[r['cand_id']] = floor_position(tier, r)
                if stokes == 'V':
                    if _f(r.get('n_v_epoch')) is not None:
                        count[(r.get('band'), r.get('date'))] = _f(r.get('n_v_epoch'))
                else:
                    k = (r.get('band'), r.get('date', '')[:10])
                    count[k] = count.get(k, 0) + 1
        # a served detection the conformance removed (bright-source table; the page shows it as a filtered row) is not in
        # master_catalog.csv: its position is its master_catalog_asrun.csv row's, the one the conformance judged
        # (floor_position: the as-run rows are not fitted, so (ra, dec), as conformance_record judges them)
        lost = {d.get('cand_id') for _sid, _pos, d, _m, _s in hour} - set(posn) - {None}
        ar = os.path.join(p['run'], 'master_catalog_asrun.csv')
        if lost and os.path.exists(ar):
            for r in _rows(ar, needle):
                if r.get('cand_id') in lost and r.get('lst') == lst and r.get('date', '')[:10] == date \
                        and r.get('stokes', stokes) == stokes:
                    posn[r['cand_id']] = floor_position(tier, r)
        images[(tier, stokes)] = (n_max, count)
        cnt = dict.fromkeys(('served',) + HONED + ('elev_page', 'defaults', 'bright_pass', 'bright_no_data', 'pulsar',
                                                   'pass'), 0)
        best, bands, seen = {}, {}, set()            # identity -> best passing detection; its passing bands; served identities
        # the elevation filter judges the exact elevation at the floor's time (floor_elevations), the value the listed row's
        # Elevation column shows; a detection without one is judged on the page's own value (the formula at the middle of
        # the LST hour), counted
        fel = floor_elevations([(tier, p['run'], posn.get(d.get('cand_id')), str(d.get('date') or ''), d.get('band'), stokes)
                                for _sid, _pos, d, _m, _s in hour], lst)
        no_floor = {}
        for (sid, pos, d, m, s), fe in zip(hour, fel):
            snr = _f(d.get('snr'))
            band = d.get('band')
            seen.add(sid)
            cnt['served'] += 1
            if fe[0] is None:
                cnt['elev_page'] += 1
                no_floor[fe[1]] = no_floor.get(fe[1], 0) + 1
            h = honed(m if fe[0] is None else dict(m, elev=fe[0]), n_max, c)
            dflt = rule.passes_defaults(m)
            bright = (sid, pos) not in rule.removed
            psr = bool(c.REMOVE_KNOWN_PULSARS and rule.pulsar(sid))
            for k in HONED:
                cnt[k] += h[k]
            cnt['defaults'] += dflt
            cnt['bright_pass'] += bright
            cnt['bright_no_data'] += (sid, pos) in rule.no_data
            cnt['pulsar'] += psr
            ok = snr is not None and all(h.values()) and dflt and bright and not psr
            url = f'{c.HUB_URL}/p/{pid}/source/{sid}?b={band}'
            when = _when(d.get('cand_id') or '', d.get('date'), lst)
            xm = _xm(s)
            if xm and xm[0] in c.XM_SAMPLES:
                if not ok:
                    xm_hidden += 1
                else:
                    xm_targets.append({
                        'target': xm[1], 'sample': c.SAMPLES[c.XM_SAMPLES[xm[0]]],
                        'found_by': 'untargeted search', 'tier': tier, 'band': band, 'stokes': stokes,
                        'time_utc': when, 'flux_jy': None,
                        'snr_formal': formal.get(d.get('cand_id')), 'snr_local': snr, 'offset_percentile': xm[2],
                        'p_chance': xm[3], 'note': 'AMBIGUOUS association' if xm[4] else '',
                        'link': url, '_abs': abs(snr), '_key': (xm[1], tier, stokes)})
            if not ok:
                continue
            cnt['pass'] += 1
            bands.setdefault(sid, set()).add(band)
            cur = best.get(sid)
            if cur is None or abs(snr) > cur['_abs']:
                cls = ', '.join(x for x in (s.get('promotion') or s.get('source_class') or '',
                                            'multi-integration' if str(s.get('multi_integration', '')).strip() in ('1', 'True')
                                            else '') if x)
                ra, dec = _f(s.get('ra')), _f(s.get('dec'))
                best[sid] = {'tier': tier, 'band': band, 'stokes': stokes, '_abs': abs(snr), 'time_utc': when,
                             'ra_deg': ra if ra is not None else _f(d.get('ra')),
                             'dec_deg': dec if dec is not None else _f(d.get('dec')),
                             'gal_lat_deg': m.get('glat'), 'elevation_deg': None,
                             '_floor': (tier, p['run'], posn.get(d.get('cand_id')), str(d.get('date') or '')),
                             '_floor_el': fe,
                             'snr_formal': formal.get(d.get('cand_id')), 'snr_local': snr, 'cls': cls,
                             'link': url, 'link_text': sid}
        for sid, b in best.items():
            if len(bands[sid]) > 1:
                b['cls'] = (b['cls'] + '; ' if b['cls'] else '') + f'{len(bands[sid])} bands this hour'
        rows += list(best.values())
        if no_floor:
            limits.append(f'{name}: {cnt["elev_page"]} of the {cnt["served"]} served detections of this hour have no exact '
                          f'elevation at the floor\'s time; the elevation filter judges them on the page\'s own value (the '
                          f'formula at the middle of the LST hour): ' + '; '.join(f'{n} - {why}' for why, n in no_floor.items()))
        fa = floored_as(tier, p['run'], CFG) if seen else None
        if fa:
            limits.append(f'{name}: the served run {p["run"]} {fa}')
        if seen:
            per_tier[name] = dict(cnt, candidates=len(seen), listed=len(best), n_max=n_max, bright=rule.bright)
        else:
            empty.append(f'{name} (page {pid})')
    if empty:
        limits.append('no detection of this hour among the candidates listed on: ' + ', '.join(empty) + ' (the hour is not '
                      'in that served run, or nothing was detected)')
    # one row per target, tier and Stokes among the cross-matched untargeted detections that pass: the most significant
    one = {}
    for r in xm_targets:
        if r['_key'] not in one or r['_abs'] > one[r['_key']]['_abs']:
            r['_n'] = one[r['_key']]['_n'] + 1 if r['_key'] in one else 1
            one[r['_key']] = r
        else:
            one[r['_key']]['_n'] += 1
    xm_targets = list(one.values())
    for r in xm_targets:
        if r['_n'] > 1:
            r['note'] = (r['note'] + '; ' if r['note'] else '') + (f'{r["_n"]} detections of this hour cross-matched to this '
                                                                   f'target in this tier and Stokes (the most significant is shown)')
    rows.sort(key=lambda r: -r['_abs'])
    for i, r in enumerate(rows):
        r['rank'] = i + 1
    _CACHE[item] = (rows, per_tier, xm_targets, limits, {'images': images, 'xm_hidden': xm_hidden})
    return _CACHE[item]


def at_least_deep(sel, top_n, fraction):
    """The listed rows of one Stokes: the top_n most significant of `sel` (sorted by significance), changed until at
    least `fraction` of the listed rows are of the deep tier: while they are fewer, the least significant listed row of
    another tier leaves and the next most significant deep row not yet listed, if there is one, enters. With no passing
    deep candidate in the Stokes the rule does not apply: the top_n rows of the other tiers are listed (Gregg 2026-11-14
    "10-minute rows should still appear when no deep one passes.", ledger
    R-GREGG-20261114-SPEEDUP-SIX-ANSWERS-OWN-MEDIAN-TENMIN-ROWS-PATCH-STOKESI-TESTSEND-PR59-PR60-PR68 item 2). The rows keep
    their rank among all passing candidates of the Stokes."""
    chosen = list(sel[:top_n])
    if not any(r['tier'] == 'deep' for r in sel):
        return chosen
    rest = [r for r in sel[top_n:] if r['tier'] == 'deep']
    while chosen and sum(r['tier'] == 'deep' for r in chosen) < fraction * len(chosen):
        del chosen[max(k for k, r in enumerate(chosen) if r['tier'] != 'deep')]
        if rest:
            chosen.append(rest.pop(0))
    return chosen


def transients(item, CFG, top_n):
    """([(Stokes, the listed rows of that Stokes (at_least_deep), number passing in that Stokes)] with Stokes V first (the
    hub's order), number passing in all, per-page counts, limits)."""
    rows, per_tier, _xm_rows, limits, _extra = collect(item, CFG)
    parts = []
    for st in ('V', 'I'):
        sel = [dict(r) for r in rows if r['stokes'] == st]
        for i, r in enumerate(sel):
            r['rank'] = i + 1
        parts.append((st, at_least_deep(sel, top_n, CFG.notify.DEEP_MIN_FRACTION), len(sel)))
    limits = list(limits) + set_floor_elevations([r for _st, chosen, _n in parts for r in chosen], item.split('_', 1)[0])
    return parts, len(rows), per_tier, limits


def targets(item, CFG):
    """(rows, the sentence under the table, limits): the forced-photometry events of the two samples in this hour, then
    the served untargeted candidates of this hour that a catalog's cross-match gives to a target of the two samples."""
    lst, date = item.split('_', 1)
    prefix = f'F_{lst}_{date}'
    limits, rows, n_runs = [], [], 0
    c = CFG.notify
    _rows_t, _pt, xm, _lim, extra = collect(item, CFG)
    try:
        lst_h = float(lst[:2])
    except ValueError:
        lst_h = None
    fcnt = dict.fromkeys(('events',) + HONED + ('elev_formula', 'no_pos', 'pass', 'no_fit', 'no_fit_low_snr', 'no_page',
                                                 'no_image_count', 'no_count_fail'), 0)
    listed_tiers = {t for t, _s in c.PAGES}
    try:
        reg = _registry(CFG)
    except (OSError, ValueError, KeyError):
        reg = {}
    page_of = {os.path.normpath(v['run']): k for k, v in reg.items() if v.get('run')}
    deep_run = {st: (reg.get(c.PAGES.get(('deep', st))) or {}).get('run') for st in ('V', 'I')}   # its frame_times.csv
    for tier, tag in CFG.notify.FORCED_TIERS.items():
        for stokes in ('V', 'I'):
            run = os.path.join(CFG.paths.SNAPSHOT_REVIEW_ROOT, CFG.notify.FORCED_RUN.format(
                stokes=stokes, tier=tag, generation=CFG.photometry.GENERATIONS[CFG.photometry.CADENCE_TIER[tag]]))
            ev = os.path.join(run, 'forced_assoc_events.csv')
            if not os.path.exists(ev):
                limits.append(f'forced photometry, {tier} Stokes {stokes}: no served event list ({ev}) - not listed')
                continue
            n_runs += 1
            hour = [r for r in _rows(ev, prefix) if r.get('cand_id', '').startswith(prefix)
                    and r.get('sample') in CFG.notify.SAMPLES]
            if not hour:
                continue
            ident, fits = {}, {}
            ip, fp = os.path.join(run, 'forced_assoc_identity.csv'), os.path.join(run, 'forced_fits.csv')
            if os.path.exists(ip):
                ident = {r['identity_id']: r for r in _rows(ip)}
            if os.path.exists(fp):
                fits = {r['cand_id']: r for r in _rows(fp, prefix)}
            pid = page_of.get(os.path.normpath(run))
            n_max, count = extra['images'].get((tier, stokes), (None, None))
            # a tier with a listed page (deep, 10-minute) whose page rule or per-detection table could not be read has no
            # count: its events FAIL the count filter (collect() states why in the limits); a tier without a listed page
            # (10-s, 1-minute) has no count by design and its events pass it
            paged = tier in listed_tiers
            pos = [(_f(r.get('ra')) if _f(r.get('ra')) is not None else _f(fits.get(r['cand_id'], {}).get('fit_ra_deg')),
                    _f(r.get('dec')) if _f(r.get('dec')) is not None else _f(fits.get(r['cand_id'], {}).get('fit_dec_deg')))
                   for r in hour]
            # the elevation: the exact elevation at the floor's time at the event's position (floor_elevations: deep - the
            # frame's mid-time, from the frame_times.csv of the same Stokes' deep page run; 10-minute - the window's
            # mid-time; 1-minute - the middle of the block's UTC minute, its ts + 30 s), as the transient list judges; an
            # event without one (10-s events: their integration's instant is not in these lists; no frame or window
            # time) keeps the formula at the middle of the LST hour, said in the limits; one without a position is not
            # judged and fails
            fel = floor_elevations([(tier, deep_run[stokes], ps, r.get('ts') if tier == '1-minute' else
                                     (r.get('cand_id') or '').split('_')[2] if (r.get('cand_id') or '').count('_') >= 2
                                     else '', r.get('band'), stokes) for r, ps in zip(hour, pos)], lst)
            formula = {}
            for r, (ra, dec), fe in zip(hour, pos, fel):
                # THE SAME FILTERS AS THE TRANSIENT LIST (Gregg 2026-11-14: "Apply the following filters to *all* of
                # these"), from the event's own tables: S/N, elevation at the event's position (above), the fitted size
                # and axis ratio of forced_fits.csv, and - for a deep or 10-minute event - the
                # count of its epoch image as the same tier's page counts it. A missing value fails, except the count of
                # an image without a catalog detection and of a tier without a listed page. The bright-source filter and
                # the pulsar match are the pages' and do not exist for a forced event.
                fit = fits.get(r['cand_id'], {})
                if None in (ra, dec):
                    fcnt['no_pos'] += 1                          # not judged: no elevation, it fails the filter
                elif fe[0] is None:
                    fcnt['elev_formula'] += 1
                    formula[fe[1]] = formula.get(fe[1], 0) + 1
                m = {'snr': abs(_f(r.get('snr'))) if _f(r.get('snr')) is not None else None,
                     'elev': fe[0] if fe[0] is not None else
                     elevation_deg(lst_h + 0.5, ra, dec, c.SITE_LAT_DEG) if None not in (ra, dec, lst_h) else None,
                     'size': _f(fit.get('size_beams')), 'axis': _f(fit.get('axis_ratio')), 'nve': None}
                h = honed(m, n_max, c)
                if not paged:
                    h['nve'] = True                              # a tier without a listed page: no count exists
                    fcnt['no_page'] += 1
                elif count is None or n_max is None:
                    h['nve'] = False                             # its page's count could not be read: fails
                    fcnt['no_count_fail'] += 1
                else:
                    night = (r.get('cand_id') or '').split('_')[2] if (r.get('cand_id') or '').count('_') >= 2 else ''
                    n = count.get((r.get('band'), night)) if stokes == 'V' else count.get((r.get('band'), night[:10]), 0)
                    h['nve'] = n is None or n <= n_max
                    fcnt['no_image_count'] += n is None
                fcnt['events'] += 1
                for k in HONED:
                    fcnt[k] += h[k]
                if m['size'] is None or m['axis'] is None:
                    fcnt['no_fit'] += 1
                    fcnt['no_fit_low_snr'] += not h['snr']
                if not all(h.values()):
                    continue
                fcnt['pass'] += 1
                i_ = ident.get(r.get('identity_id'), {})
                label = r.get('identity_label') or i_.get('label') or 'not labelled'
                note = f'association: {label.upper() if label == "ambiguous" else label}'
                if r.get('bg_name'):
                    note += (f' (nearest catalogued background source {r["bg_name"]}, the event\'s offset percentile from '
                             f'it {r.get("pct_bg") or "not recorded"})')
                d, t = (r.get('ts') or '_').split('_')[0], (r.get('ts') or '_').split('_')[-1]
                rows.append({'target': (r.get('target') or '').replace('_', ' '), 'sample': CFG.notify.SAMPLES[r['sample']],
                             'found_by': 'forced photometry', 'tier': tier, 'band': r.get('band'), 'stokes': stokes,
                             'time_utc': f'{d[:4]}-{d[4:6]}-{d[6:]} {t[:2]}:{t[2:4]}:{t[4:]}' if len(d) == 8 and len(t) == 6
                             else r.get('ts'),
                             'flux_jy': _f(fit.get('fit_peak_jyb')), 'snr_formal': _f(r.get('snr')),
                             'snr_local': None, 'offset_percentile': _f(r.get('pct_target')),
                             'p_chance': _f(i_.get('target_pcc')), 'note': note, '_label': label,
                             'link': f'{CFG.notify.HUB_URL}/p/{pid}/source/{r.get("identity_id")}' if pid else None,
                             '_abs': abs(_f(r.get('snr')) or 0.0)})
            if formula:
                limits.append(f'forced photometry, {tier} Stokes {stokes}: {sum(formula.values())} of the {len(hour)} events '
                              f'of this hour have no exact elevation at the floor\'s time; the elevation filter judges them on '
                              f'the formula at the middle of the LST hour: '
                              + '; '.join(f'{n} - {why}' for why, n in formula.items()))
    # one row per target, tier, Stokes and association verdict: the hour's most significant event, with the count.
    # Events the association gives to a catalogued background source, or to no source at the target, are not detections
    # of the target: they are counted in the sentence under the table and stay on the forced pages.
    LISTED = ('target', 'ambiguous', 'no radio position', 'not labelled')
    groups, other = {}, {}
    for r in rows:
        if r['_label'] not in LISTED:
            other[r['_label']] = other.get(r['_label'], 0) + 1
            continue
        k = (r['target'], r['tier'], r['stokes'], r['_label'])
        g = groups.get(k)
        if g is None or r['_abs'] > g['_abs']:
            r['_n'] = (g['_n'] if g else 0) + 1
            groups[k] = r
        else:
            g['_n'] += 1
    n_events = fcnt['events']
    rows = list(groups.values())
    for r in rows:
        if r['_n'] > 1:
            r['note'] += f'; {r["_n"]} events of this target, tier and Stokes this hour (the most significant is shown)'
    order = {k: i for i, k in enumerate(LISTED)}
    rows.sort(key=lambda r: (order[r['_label']], -r['_abs']))
    xm.sort(key=lambda r: -r['_abs'])
    rows += xm
    others = '; '.join(f'{n} given to {"a catalogued " + k if k == "background source" else k}' for k, n in sorted(other.items()))
    passing = (f'{fcnt["pass"]} pass every filter (S/N above {c.SNR_MIN:g}: {fcnt["snr"]}; elevation above '
               f'{c.ELEVATION_MIN_DEG:g} deg: {fcnt["elev"]} (the exact elevation at the floor\'s time, as ruled '
               f'2026-12-19 - deep: the frame\'s mid-time; 10-minute: the window\'s mid-time; 1-minute: the middle of the '
               f'block\'s UTC minute; for {fcnt["elev_formula"]} events without one - 10-second events, whose integration '
               f'instant the event lists do not carry, or no frame or window time; see the limits - the formula at the '
               f'middle of the LST hour; {fcnt["no_pos"]} events have no position: not judged, they fail it); fitted size '
               f'below '
               f'{c.SIZE_MAX_BEAMS:g} beams: {fcnt["size"]}; '
               f'fitted axis ratio below {c.AXIS_RATIO_MAX:g}: {fcnt["axis"]}; count of the epoch image at or below the '
               f'{c.N_EPOCH_MAX_PERCENTILE}th percentile: {fcnt["nve"]}, of which {fcnt["no_page"]} are 10-second or '
               f'1-minute events (no listed page, no count) and {fcnt["no_image_count"]} are of an epoch image without a '
               f'catalog detection, and pass'
               + (f'; {fcnt["no_count_fail"]} deep or 10-minute events fail it because their page\'s count could not be '
                  f'read (see the limits)' if fcnt['no_count_fail'] else '')
               + f'; {fcnt["no_fit"]} events have no fitted size or axis ratio and fail, of which {fcnt["no_fit_low_snr"]} '
               f'have |S/N| at or below {c.SNR_MIN:g} and fail that filter too: the forced fit is a template fit, without '
               f'a size, below 7 sigma)')
    note = (f'{n_events} forced-photometry events of the two samples at or above their sample\'s detection threshold in this '
            f'hour ({n_runs} served event lists read: four tiers, Stokes V and I); {passing}'
            + (f'. Of the passing events the association step gives to no target: {others} (not listed; they are on the '
               f'forced pages)' if other else '')
            + f'. {len(xm)} served untargeted detections of this hour that pass the filters of the transient list are '
            f'cross-matched to a target by their catalog ({extra["xm_hidden"]} more are cross-matched and do not pass). The '
            f'forced S/N is the formal one (flux density over the frame noise); the event lists hold no local-empirical '
            f'S/N per event. Association verdicts are the astrometry module\'s (offset percentile, chance-coincidence '
            f'probability; no radius). The bright-source filter and the pulsar match are the pages\' and are not applied '
            f'to forced events.')
    if not n_events and not xm:
        note = (f'None: no forced-photometry event of the two samples at or above its detection threshold in this hour '
                f'({n_runs} served event lists read: four tiers, Stokes V and I), and no served untargeted detection of this '
                f'hour that passes the filters is cross-matched to a target of the two samples ({extra["xm_hidden"]} are '
                f'cross-matched and do not pass).')
    return rows, note, limits
