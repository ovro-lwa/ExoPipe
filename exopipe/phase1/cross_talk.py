"""The files with which the engine takes the signals that antennas pass to each other, and the receivers' own signal, out of an hour's raw
data. Gregg 2027-01-01, for every subband: "if it is not shown to be detrimental to the data, the subtraction should happen."

Every evening the array records them: the front ends off, then patterns of antennas switched on. The recording is reduced to one file per
subband in <root>/<night>/, and then to record.json, written last, also when a subband or the whole night failed. Of the record this
module reads night, night_settings_file and night_settings_sha256 (the analog settings of the night, which the files hold for), and for
each of its subbands: subband, pass, reason, file, sha256.

An hour waits for the record of its night (waits). A subband without a file of its night that passed takes the newest one of an earlier
night with the same analog settings ('last-passing'), or none ('none'): choose. What was taken, or why nothing, is in the subband's plan.
"""
import glob
import json
import os
import re
import time

WITHOUT_OWN = ('last-passing', 'none')
LOG = '/home/pipeline/opsdata/arxAndF-settings.log'        # one line per load: time, s since 1970, user, settings file, time of the file


def _midnight(night):
    import calendar
    return calendar.timegm(time.strptime(night, '%Y-%m-%d'))


def record(root, night):
    """The night's record, None when there is none yet. RuntimeError: there is one that cannot be used as it is."""
    path = os.path.join(root, night, 'record.json')
    try:
        with open(path) as f:
            rec = json.load(f)
    except FileNotFoundError:
        return None
    except ValueError as e:
        raise RuntimeError(f'{path} cannot be read: {e}') from None
    missing = [k for k in ('night', 'night_settings_file', 'night_settings_sha256', 'subbands') if not rec.get(k)]
    if missing or rec['night'] != night:
        raise RuntimeError(f"{path} {'has no ' + ', '.join(missing) if missing else 'is of the night ' + rec['night']}")
    return rec


def waits(root, night, until_h, now=None):
    """Why the hours of the night must wait for its record, or None: it is there, or it is later than until_h (hours after 00:00 UTC of
    the night), and they go on without it (choose)."""
    if (time.time() if now is None else now) >= _midnight(night) + until_h * 3600:
        return None
    try:
        return None if record(root, night) else f'no cross-talk record of {night} in {root} yet (awaited until {until_h:g} h UTC)'
    except RuntimeError as e:
        return f'{e} (awaited until {until_h:g} h UTC)'


def settings_at(t, log=None):
    """The name of the analog settings file in force at t (s since 1970)."""
    found = None
    with open(log or LOG) as f:
        for line in f:
            cols = line.rstrip('\n').split('\t')
            if len(cols) >= 4 and float(cols[1]) <= t and (found is None or float(cols[1]) >= found[0]):
                found = float(cols[1]), os.path.basename(cols[3])
    if found is None:
        raise RuntimeError(f'{log or LOG} names no settings at {time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(t))}')
    return found[1]


def _passed(rec, root, subband):
    """(the file of a subband that passed, None), or (None, why there is none)."""
    row = next((r for r in rec['subbands'] if r.get('subband') == subband), None)
    if row is None or row.get('pass') is not True:
        return None, f"{rec['night']}: {(row or {}).get('reason') or 'no passing file'}"
    path = os.path.join(root, rec['night'], os.path.basename(row.get('file') or ''))
    if not row.get('file') or not re.fullmatch('[0-9a-f]{64}', row.get('sha256') or '') or not os.path.isfile(path):
        return None, f"{rec['night']}: {path} or its sha256 is missing"
    return {'night': rec['night'], 'path': path, 'sha256': row['sha256'], 'settings_file': os.path.basename(rec['night_settings_file']),
            'settings_sha256': rec['night_settings_sha256']}, None


def choose(root, night, subband, settings, without_own):
    """The entry of the subband's plan: night, path, sha256, settings_file, settings_sha256 and own (is it of the hour's own night?), or
    path None and the reason. settings: the analog settings file in force in the hour (settings_at); files of others are not taken."""
    if without_own not in WITHOUT_OWN:
        raise ValueError(f'without_own is {without_own!r}, not one of {WITHOUT_OWN}')
    nights = sorted((n for n in map(os.path.basename, glob.glob(os.path.join(root, '????-??-??'))) if n <= night), reverse=True)
    why = [] if night in nights else [f'{night}: no recording']
    own = None
    for n in nights:
        if n != night and without_own == 'none':
            break
        try:
            rec = record(root, n)
        except RuntimeError as e:
            why.append(str(e))
            continue
        if rec is None:
            why.append(f'{n}: no record')
            continue
        own = rec if n == night else own
        name = os.path.basename(rec['night_settings_file'])
        if name != settings or own and name == os.path.basename(own['night_settings_file']) and \
                rec['night_settings_sha256'] != own['night_settings_sha256']:
            why.append(f'{n}: made with the analog settings {name} ({rec["night_settings_sha256"][:12]}), the hour has {settings}')
            continue
        row, reason = _passed(rec, root, subband)
        if row:
            return dict(row, own=n == night, reason='; '.join(why) or None)
        why.append(reason)
    return {'path': None, 'own': False, 'reason': '; '.join(why[:5])}
