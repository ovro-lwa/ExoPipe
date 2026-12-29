"""New hours of `exopipe3 drive`: where the raw data of an hour lie, and the start of every hour that the array has just recorded. The
start is off while front.RAW_FIRST_NIGHT is None.

RAW DATA. The recorders write every set to paths.RAW_BUFFER_ROOT, in a folder per UTC hour, which is deleted as a whole 24 h 20 min
after that UTC hour began (seen on 2026-12-29). An LST hour is read there until 24 h (calibrations.RAW_KEPT_S) after the UTC hour of its
first set began, later in the archive of averaged sets (paths.RAW_ROOT). front.start asks once, at the hour's first start, and the hour
keeps the answer in its spec and its record (raw_until).

WHICH HOURS (discover, each pass). Every hour <LST>_<date> with date >= front.RAW_FIRST_NIGHT of which at least front.RAW_DARK_SHARE
lies within Phase 1's Sun limits (night_plan.sun_ok), once it is complete: it has ended, and each of its subbands has a set that began
after its end. An hour that is not complete front.RAW_GRACE_S after its end is taken as it is, and the log names the subbands without
such a set; its plan (night_plan.py) refuses those with too few sets. The hour enters as a 'night' hour with source 'raw' and then goes
through the front end as an added hour does. An hour of which the driver has a record is never taken again: not after a restart, nor
when it was refused or has failed (`drive retry` runs it again). An hour of `drive add` that is read from the recorders' folder waits
until it is complete in the same way (front.start).

RAW DATA THAT WILL BE GONE. The hours that are still to be read from the recorders' folder go first within their tier, in the order in
which their raw data are deleted (driver._order_key). Of such an hour watch asks in each pass whether its subbands not read yet can be
read before the deletion begins: its GPU jobs and those that go before them (the subbands of the hours before it, waiting ones too, and
the jobs of the others that Slurm has already), on the places of the GPU pool, take front.ENGINE_JOB_S each. If they can not, an hour
that has not started is refused with an ALARM line. So are the hours of the last LOOK_BACK_D days that the driver never saw, because it
did not run. `drive retry` runs such an hour from the archive, if its averaged sets are there. An hour under way whose sets are
deleted loses the subbands not read yet: the engine step refuses each, and the hour goes on with the others.

ALARMS. Besides these, once per hour: the subbands of an hour under way that can not all be read in time, or that are not read
LATE_ALARM_S before the deletion begins; and a new hour that is refused or fails (front.end), or ends without some of its subbands
(front.done)."""
import math
import os
import re
import time

LOOK_BACK_D = 10
LATE_ALARM_S = 2 * 3600       # s before the raw data of an hour are deleted: an ALARM line if some of it is still to be read
INCOMPLETE = 'its last sets are not there yet'        # why an hour of `drive add` waits (front.start)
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


def set_raw_root(h):
    """raw_root of an hour whose Phase 1 starts; the hour's record keeps until when it can be read there, if it is the recorders' folder"""
    root = raw_root(h['epoch'])
    h.pop('raw_until', None)
    if root == _drv()._cfg().paths.RAW_BUFFER_ROOT:
        h['raw_until'] = _iso(gone(h['epoch']))
    return root


def unread(h):
    """How many subbands of the hour are still to be read from the recorders' folder"""
    front = _front()
    if h.get('front'):
        return front.not_ended(h) if h.get('raw_until') else 0
    if h['state'] != 'waiting' or h.get('phase1_root') or not front.wanted(h):
        return 0
    return len(subbands()) if h.get('raw_until') or raw_root(h['epoch']) == _drv()._cfg().paths.RAW_BUFFER_ROOT else 0


def recorded_past(subband, t):
    """Has the recorders' folder a set of the subband that began at t (s since 1970) or later?"""
    root, stamp = _drv()._cfg().paths.RAW_BUFFER_ROOT, time.strftime('%Y%m%d_%H%M%S', time.gmtime(t))
    for h in range(int(_now() // 3600), int(t // 3600) - 1, -1):                # the newest folder first
        folder = os.path.join(root, subband, time.strftime('%Y-%m-%d/%H', time.gmtime(h * 3600)))
        if os.path.isdir(folder) and any(n[:15] >= stamp for n in os.listdir(folder) if n.endswith(f'_{subband}.ms.tar')):
            return True
    return False


# ---- which hours ---------------------------------------------------------------------------------------------------------
def away():
    """Why no new hour can be looked for now, or None: the recorders' folder cannot be read. That can pass by itself (driver.EXIT_LATER)."""
    cfg = _drv()._cfg()
    if cfg.front.RAW_FIRST_NIGHT is None or os.path.isdir(cfg.paths.RAW_BUFFER_ROOT):
        return None
    return f'the recorders\' folder paths.RAW_BUFFER_ROOT = {cfg.paths.RAW_BUFFER_ROOT} cannot be read on this node'


def refusal(partition=None):
    """Why `drive loop` and `drive tick` must not start with this configuration (every new hour would be refused), or None. partition:
    that of --partition."""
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
    elif not (partition or (cfg.driver.PARTITIONS or {}).get('night')):
        why = 'driver.PARTITIONS names no Slurm partition for the tier \'night\''
    else:
        why = away() or front.gpu_refusal() or front.root_refusal(front.roots()) or not_writable(front.roots())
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
    fr = _drv()._cfg().front
    return list(fr.SUBBANDS or _front().hour_subbands(fr.PHASE1_ROUTE))


def silent(epoch):
    """The subbands of which the recorders' folder has no set that began after the hour's end; [] once the hour is not read there"""
    return [] if _now() >= gone(epoch) else [sb for sb in subbands() if not recorded_past(sb, _drv().hour_utc_range(epoch)[1])]


def incomplete(epoch):
    """Why the hour can not be taken yet, or None: it has not ended, or not every subband has a set after its end. front.RAW_GRACE_S
    after its end it is taken as it is."""
    from exopipe.phase3.core import calibrations
    now, end = _now(), _drv().hour_utc_range(epoch)[1]
    if now >= end + _drv()._cfg().front.RAW_GRACE_S:
        return None
    lacking = subbands() if now < end + calibrations.DUE_S else silent(epoch)
    return f'{INCOMPLETE}: {", ".join(lacking)}' if lacking else None


def discover(ps, hours, known):
    """New hours (module docstring), added to `hours`. An error is printed: the other hours go on, and the next pass looks again."""
    try:
        _discover(ps, hours, known)
    except Exception as e:                          # noqa: BLE001
        ps.out(f'ALARM new hours not looked for: {type(e).__name__}: {e}')


def _discover(ps, hours, known):
    fr, now = _drv()._cfg().front, _now()
    if not fr.RAW_FIRST_NIGHT:
        return
    if away():                                      # else its hours would look as if they had no sets
        raise OSError(away())
    for date in [_iso(now - 86400 * k)[:10] for k in range(LOOK_BACK_D, -1, -1)]:
        if date < fr.RAW_FIRST_NIGHT:
            continue
        for lst, share in dark_share(date).items():
            epoch = f'{lst}_{date}'
            if epoch in known or share < fr.RAW_DARK_SHARE:
                continue
            try:
                _look_at(ps, hours, epoch, share)
            except Exception as e:                  # noqa: BLE001 - the other hours go on, and the next pass looks at this one again
                ps.out(f'ALARM new hour {epoch} not looked at: {type(e).__name__}: {e}')


def _look_at(ps, hours, epoch, share):
    drv, grace = _drv(), _drv()._cfg().front.RAW_GRACE_S
    if incomplete(epoch):
        return
    lacking = silent(epoch)
    h = drv.new_hour(epoch, 'night', 'raw')
    h['raw_until'] = _iso(gone(epoch))
    hours[epoch] = h
    ps.changed.add(epoch)
    begin, end = drv.hour_utc_range(epoch)
    ps.act(f'NEW HOUR {epoch} (night): {_iso(begin)} to {_iso(end)}, {share:.0%} of it within the Sun limits'
           + (f'; no set after its end after {grace:.0f} s: {", ".join(lacking)}' if lacking else ''))


# ---- raw data that will be gone ------------------------------------------------------------------------------------------
def watch(ps, hours):
    """Refuses the hours that have not started and whose raw data will be gone, and names those under way (module docstring)."""
    drv, front, cfg = _drv(), _front(), _drv()._cfg()
    if not any(unread(h) for h in hours.values()):
        return
    pool = front.gpu_pool()
    places = sum(n for host, n in pool if drv._usable(ps, host)) or sum(n for _, n in pool) or 1
    live = {e: sum(1 for x in h.get('submissions') or [] if x.get('gpu') and x['jobid'] in ps.live) for e, h in hours.items()}
    before, others = 0, sum(live.values())          # GPU jobs of the hours before this one in the order; those of the others in Slurm
    for h in sorted(hours.values(), key=drv._order_key):
        epoch, f, own = h['epoch'], h.get('front') or {}, unread(h)
        others -= live[epoch]
        if own and (front.on_gpu(f) if f else cfg.front.PHASE1_ROUTE == 'gpu'):
            until, ahead = gone(epoch), before + others
            need = math.ceil((ahead + own) / places) * cfg.front.ENGINE_JOB_S
            what = f'{own} GPU jobs after {ahead} of the hours before it, on {places} places, take about {need / 3600:.1f} h'
            if _now() + need > until and not f:
                h.pop('raw_until', None)            # `drive retry`: from the archive, by the rule of raw_root
                h['front'] = {'outcome': None, 'started': drv._now(), 'refused_at_start': True}
                front.end(ps, h, 'refused', f'not started: its raw data in {cfg.paths.RAW_BUFFER_ROOT} are deleted from {_iso(until)} '
                          f'on, before Phase 1 could have read them: {what}'
                          + (f' (it waited: {h["waiting_reason"]})' if h.get('waiting_reason') else ''))
                continue
            if _now() + max(need, LATE_ALARM_S) > until and not h.get('late_alarm'):
                h['late_alarm'] = _iso(_now())
                ps.changed.add(epoch)
                ps.out(f'ALARM hour {epoch}: {own} of its subbands are not read yet, and its raw data are deleted from {_iso(until)} on: '
                       f'{what} ({h.get("waiting_reason") or front.status_text(h).strip()})')
        before += own or front.open_subbands({epoch: h})
