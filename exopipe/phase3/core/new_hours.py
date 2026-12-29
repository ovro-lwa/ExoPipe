"""New hours of `exopipe3 drive`: where the raw data of an hour lie, and the start of every hour that the array has just recorded. The
start is off while front.RAW_FIRST_NIGHT is None.

RAW DATA. The recorders write every set to paths.RAW_BUFFER_ROOT, in a folder per UTC hour, which is deleted as a whole about 24.5 h
after that UTC hour began. An LST hour is read there until 24 h (calibrations.RAW_KEPT_S) after the UTC hour of its first set began,
later in the archive of averaged sets (paths.RAW_ROOT). front.start asks once, at the hour's first start, and the hour keeps the
answer in its spec.

WHICH HOURS (discover, each pass). Every hour <LST>_<date> with date >= front.RAW_FIRST_NIGHT of which at least front.RAW_DARK_SHARE
lies within Phase 1's Sun limits (night_plan.sun_ok), once it is complete: it has ended, and each of its subbands has a set that began
after its end. An hour that is not complete front.RAW_GRACE_S after its end is taken as it is, and the log names the subbands without
such a set; its plan (night_plan.py) refuses those with too few sets. The hour enters as a 'night' hour with source 'raw' and then goes
through the front end as an added hour does. An hour of which the driver has a record is never taken again: not after a restart, nor
when it was refused or has failed (`drive retry` runs it again).

RAW DATA THAT WILL BE GONE (watch, each pass). An hour that has not started, is to be read from the recorders' folder, and could not
be read to its end before the deletion begins is refused with an ALARM line, not started: its GPU jobs and those of the hours under
way, on the places of the GPU pool, take front.ENGINE_JOB_S each. So are the hours of the last LOOK_BACK_D days that the driver never
saw, because it did not run. `drive retry` runs such an hour from the archive, if its averaged sets are there. An hour under way whose
sets are deleted loses the subbands not read yet: the engine step refuses each, and the hour goes on with the others.

ALARMS. Besides these: a new hour that is refused or fails (front.end), and one whose Phase 1 has not ended front.RAW_ALARM_H hours
after the hour's end."""
import math
import os
import re
import time

LOOK_BACK_D = 10
_DARK = {}            # date -> {LST: share of the hour within the Sun limits}, per driver process


def _drv():
    from exopipe.phase3.core import driver
    return driver


def _front():
    from exopipe.phase3.core import front
    return front


def _now():
    return time.time()


def _iso(t):
    return time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime(t))


# ---- raw data ------------------------------------------------------------------------------------------------------------
def gone(epoch):
    """The time (s since 1970) from which the recorders' own sets of the hour are not counted on any more."""
    from exopipe.phase3.core import calibrations
    return _drv().hour_utc_range(epoch)[0] // 3600 * 3600 + calibrations.RAW_KEPT_S


def raw_root(epoch):
    """The folder from which Phase 1 reads the raw data of the hour (module docstring)."""
    p = _drv()._cfg().paths
    return p.RAW_BUFFER_ROOT if _now() < gone(epoch) else p.RAW_ROOT


def recorded_past(subband, t):
    """Has the recorders' folder a set of the subband that began at t (s since 1970) or later?"""
    root, stamp = _drv()._cfg().paths.RAW_BUFFER_ROOT, time.strftime('%Y%m%d_%H%M%S', time.gmtime(t))
    for h in range(int(_now() // 3600), int(t // 3600) - 1, -1):                # the newest folder first
        folder = os.path.join(root, subband, time.strftime('%Y-%m-%d/%H', time.gmtime(h * 3600)))
        if os.path.isdir(folder) and any(n[:15] >= stamp for n in os.listdir(folder) if n.endswith(f'_{subband}.ms.tar')):
            return True
    return False


# ---- which hours ---------------------------------------------------------------------------------------------------------
def refusal():
    """Why `drive loop` and `drive tick` must not start with this configuration (every new hour would be refused), or None."""
    cfg, front = _drv()._cfg(), _front()
    fr, first = cfg.front, cfg.front.RAW_FIRST_NIGHT
    if first is None:
        return None
    if not re.fullmatch(r'\d{4}-\d{2}-\d{2}', str(first)):
        why = 'it is no date YYYY-MM-DD'
    elif not fr.ENABLED or fr.PHASE1_ROUTE != 'gpu':
        why = f'new hours need the front end on GPUs: front.ENABLED is {fr.ENABLED}, front.PHASE1_ROUTE {fr.PHASE1_ROUTE!r}'
    elif not fr.CAL_RECORDS:
        why = 'front.CAL_RECORDS names no folder of calibration records'
    elif not os.path.isdir(cfg.paths.RAW_BUFFER_ROOT):
        why = f'the recorders\' folder paths.RAW_BUFFER_ROOT = {cfg.paths.RAW_BUFFER_ROOT} cannot be read on this node'
    else:
        why = front.gpu_refusal() or front.root_refusal(front.roots()) or not_writable(front.roots())
    return why and f'front.RAW_FIRST_NIGHT = {first!r}: {why}'


def not_writable(roots):
    """Why this user cannot write the results of the front end, or None (its working folder is another node's: not asked here)"""
    from exopipe.phase3.core import space
    for name in ('phase1', 'phase2', 'jupiter'):
        if roots.get(name) and not os.access(space.existing_ancestor(roots[name]), os.W_OK | os.X_OK):
            return f'user {space.run_user()} cannot write in {roots[name]}, the {name} root'
    return None


def dark_share(date):
    """{LST: share of the hour <LST>_<date> within Phase 1's Sun limits}, minute by minute."""
    if date not in _DARK:
        import datetime
        from exopipe.phase1 import night_plan
        from exopipe.phase3.core import cells
        begins = [_drv().hour_utc_range(f'{lst}_{date}')[0] for lst in cells.LSTS]
        ok = night_plan.sun_ok([datetime.datetime.utcfromtimestamp(b + 60 * k) for b in begins for k in range(60)])
        _DARK[date] = {lst: float(ok[60 * i:60 * (i + 1)].mean()) for i, lst in enumerate(cells.LSTS)}
    return _DARK[date]


def subbands():
    return list(_drv()._cfg().front.SUBBANDS or _front().hour_subbands('gpu'))


def discover(ps, hours, known):
    """New hours (module docstring), added to `hours`. An error is printed: the other hours go on, and the next pass looks again."""
    try:
        _discover(ps, hours, known)
    except Exception as e:                          # noqa: BLE001
        ps.out(f'ALARM new hours not looked for: {type(e).__name__}: {e}')


def _discover(ps, hours, known):
    from exopipe.phase3.core import calibrations
    drv, fr, now = _drv(), _drv()._cfg().front, _now()
    if not fr.RAW_FIRST_NIGHT:
        return
    for date in [_iso(now - 86400 * k)[:10] for k in range(LOOK_BACK_D, -1, -1)]:
        if date < fr.RAW_FIRST_NIGHT:
            continue
        for lst, share in dark_share(date).items():
            epoch = f'{lst}_{date}'
            begin, end = drv.hour_utc_range(epoch)
            if epoch in known or share < fr.RAW_DARK_SHARE or now < end + calibrations.DUE_S:
                continue
            silent = [] if now >= gone(epoch) else [sb for sb in subbands() if not recorded_past(sb, end)]
            if silent and now < end + fr.RAW_GRACE_S:
                continue
            h = drv.new_hour(epoch, 'night', 'raw')
            h['raw_until'] = _iso(gone(epoch))
            hours[epoch] = h
            known.add(epoch)
            ps.changed.add(epoch)
            ps.act(f'NEW HOUR {epoch} (night): {_iso(begin)} to {_iso(end)}, {share:.0%} of it within the Sun limits'
                   + (f'; no set after its end after {fr.RAW_GRACE_S:.0f} s: {", ".join(silent)}' if silent else ''))


# ---- raw data that will be gone, and hours that take too long ------------------------------------------------------------
def too_late(ps, hours, h):
    """Why the raw data of an hour that has not started can not be read to the end before their deletion begins, or None."""
    fr, until = _drv()._cfg().front, gone(h['epoch'])
    pool = _front().gpu_pool()
    places = sum(n for host, n in pool if _drv()._usable(ps, host)) or sum(n for _, n in pool) or 1
    ahead, own = _front().open_subbands(hours), len(subbands())
    need = math.ceil((ahead + own) / places) * fr.ENGINE_JOB_S
    if _now() + need <= until:
        return None
    return (f'its raw data in {_drv()._cfg().paths.RAW_BUFFER_ROOT} are deleted from {_iso(until)} on, before Phase 1 could have read them: '
            f'{own} GPU jobs after {ahead} of the hours under way, on {places} places, take about {need / 3600:.1f} h'
            + (f' (it waited: {h["waiting_reason"]})' if h.get('waiting_reason') else ''))


def watch(ps, hours):
    """Refuses the hours whose raw data will be gone, and names the new hours that take too long (module docstring)."""
    front, cfg = _front(), _drv()._cfg()
    for h in list(hours.values()):
        epoch, f = h['epoch'], h.get('front') or {}
        if h['state'] == 'waiting' and not f and not h.get('job') and not h.get('phase1_root') and cfg.front.PHASE1_ROUTE == 'gpu' \
                and (h.get('raw_until') or front.wanted(h) and raw_root(epoch) == cfg.paths.RAW_BUFFER_ROOT):
            why = too_late(ps, hours, h)
            if why:
                h.pop('raw_until', None)            # `drive retry`: from the archive, by the rule of raw_root
                h['front'] = {'outcome': None, 'started': _drv()._now(), 'refused_at_start': True}
                front.end(ps, h, 'refused', f'not started: {why}')
                continue
        late = _drv().hour_utc_range(epoch)[1] + cfg.front.RAW_ALARM_H * 3600
        if h.get('source') == 'raw' and not h.get('late_alarm') and _now() > late and h['state'] in ('waiting', 'front') \
                and f.get('outcome') != 'done' and (not f or front.open_subbands({epoch: h})):
            h['late_alarm'] = _iso(_now())
            ps.changed.add(epoch)
            ps.out(f'ALARM new hour {epoch}: Phase 1 has not ended {cfg.front.RAW_ALARM_H:g} h after the hour; its raw data are deleted '
                   f'from {_iso(gone(epoch))} on ({h.get("waiting_reason") or front.status_text(h).strip() or h["state"]})')
