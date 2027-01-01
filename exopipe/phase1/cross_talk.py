"""The files with which the engine takes the signals that antennas pass to each other, and the receivers' own signal, out of an hour's raw
data. Gregg 2027-01-01, for every subband: "if it is not shown to be detrimental to the data, the subtraction should happen."

Every evening the array records them: the front ends off, then patterns of antennas switched on. The recording is reduced to one file per
subband in <root>/<night>/, and then to record.json, written last, also when a subband or the whole night failed. Of the record this
module reads night, night_settings_file and night_settings_sha256 (the analog settings of the night, which the files hold for), and for
each of its subbands: subband, pass, reason, file, sha256.

An hour waits for the record of its night (waits). A subband without a file of its night that passed takes the newest one of an earlier
night with the same analog settings ('last-passing'), or none ('none'): choose. What was taken, or why nothing, is in the subband's plan.
"""
import calendar
import glob
import hashlib
import json
import os
import time

WITHOUT_OWN = ('last-passing', 'none')
LOG = '/home/pipeline/opsdata/arxAndF-settings.log'        # one line per load: time, s since 1970, user, settings file, time of the file


def _midnight(night):
    return calendar.timegm(time.strptime(night, '%Y-%m-%d'))


def record(root, night):
    """The night's record, None when there is none yet. RuntimeError: there is one that cannot be used as it is. A failed night's names no
    analog settings."""
    path = os.path.join(root, night, 'record.json')
    try:
        with open(path) as f:
            rec = json.load(f)
    except FileNotFoundError:
        return None
    except (OSError, ValueError) as e:
        raise RuntimeError(f'{path} cannot be read: {e}') from None
    if not isinstance(rec, dict) or not isinstance(rec.get('subbands'), list) or not all(isinstance(r, dict) for r in rec['subbands']):
        raise RuntimeError(f'{path} holds no list of subbands')
    if str(rec.get('night')).replace('-', '') != night.replace('-', ''):                       # the writer's form is 20270102
        raise RuntimeError(f'{path} is of the night {rec.get("night")}')
    return rec


def waits(root, night, until_h, now=None):
    """Why the hours of the night must wait for its record, or None: it is there, or it is later than until_h (hours after 00:00 UTC of
    the night), and they go on without it (choose)."""
    if (time.time() if now is None else now) >= _midnight(night) + until_h * 3600:
        return None
    try:
        why = None if record(root, night) else f'none in {os.path.join(root, night)} yet'
    except RuntimeError as e:
        why = str(e)
    return why and f'{why} (awaited until {until_h:g} h UTC)'


def settings_of(start, end, log=None):
    """The name of the analog settings file that was in force for most of [start, end) (s since 1970). Most, not at the start: for about 70
    minutes of every evening the files of the recording itself are loaded, one after the other."""
    loads = []
    with open(log or LOG, errors='replace') as f:
        for line in f:
            cols = line.rstrip('\n').split('\t')
            try:
                loads.append((float(cols[1]), os.path.basename(cols[3])))
            except (IndexError, ValueError):                                                   # not a load
                continue
    loads = sorted((t, n) for t, n in loads if t < end)
    held = {}
    for (t, name), (until, _) in zip(loads, loads[1:] + [(end, None)]):
        held[name] = held.get(name, 0) + max(0, until - max(t, start))
    if not any(held.values()):
        raise RuntimeError(f'{log or LOG} names no settings for {time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(start))}')
    return max(held, key=held.get)


def _passed(rec, root, night, subband):
    """(the file of a subband that passed, None), or (None, why there is none)."""
    row = next((r for r in rec['subbands'] if r.get('subband') == subband), {})
    if row.get('pass') is not True:
        return None, f'{night}: {row.get("reason") or "no passing file"}'
    path = os.path.join(root, night, os.path.basename(str(row.get('file'))))
    try:
        with open(path, 'rb') as f:
            sha = hashlib.sha256(f.read()).hexdigest()
    except OSError as e:
        return None, f'{night}: {e}'
    if sha != row.get('sha256'):
        return None, f'{night}: {path} is not the file of the record (sha256)'
    return {'night': night, 'path': path, 'sha256': sha, 'settings_file': os.path.basename(rec['night_settings_file']),
            'settings_sha256': rec['night_settings_sha256']}, None


def choose(root, night, subband, settings, without_own):
    """The entry of the subband's plan: night, path, sha256, settings_file, settings_sha256 and own (is it of the hour's own night?), or
    path None and the reason. settings: the analog settings file of the hour (settings_of); files of others are not taken."""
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
        if not rec.get('night_settings_file') or not rec.get('night_settings_sha256'):            # a night that failed as a whole
            why.append(next((f'{n}: {r["reason"]}' for r in rec['subbands'] if r.get('reason')), f'{n}: its record names no analog settings'))
            continue
        own = rec if n == night else own
        name = os.path.basename(rec['night_settings_file'])
        if name != settings or own and name == os.path.basename(own['night_settings_file']) and \
                rec['night_settings_sha256'] != own['night_settings_sha256']:
            why.append(f'{n}: made with the analog settings {name} ({rec["night_settings_sha256"][:12]}), the hour has {settings}')
            continue
        row, reason = _passed(rec, root, n, subband)
        if row:
            return dict(row, own=n == night, reason='; '.join(why) or None)
        why.append(reason)
    return {'path': None, 'own': False, 'reason': '; '.join(why[:5])}
