"""The 10-second cubes of an hour, which the Snapshot fleet makes outside v2 and the 10-minute steps of the chain read (gate
G-S02 of lib/masters/tier_sublst.py). `exopipe3 drive` asks the fleet for them and lets the hour wait. Off while
driver.CUBES_LIST is None: nothing is asked for, and the 10-minute stack step refuses an hour without cubes.

ASKING (ask, each pass). An hour that has its Phase 2 run and no cubes yet gets one line "<LST> <date>" at the end of driver.CUBES_LIST, the
hours of one pass in the order of their time. Every worker of the fleet takes the first line without a claim there before it goes on with
its own list. The fleet reads the production archive of Phase 1: an hour that reads other roots (front.chain_forward) is neither asked for
nor waits.

WAITING (hold). The chain is submitted up to the first step that reads the cubes (cube_step). When the steps before it have ended and the
cubes are not there, the hour goes back to 'waiting': it keeps its node, where its scratch is, and holds no booking, no window place and no
license. It goes on in the pass that finds the cubes complete: the fleet writes MANIFEST.txt last, after the md5 test of the copies, and
the last line of that file last.

WITHOUT CUBES. driver.CUBES_ALARM_H after they were asked for, an ALARM line names the hour, once. driver.CUBES_WAIT_H after it,
the chain goes on: its stack step refuses, the hour ends 'refused', and `drive retry` runs the steps that are left when the cubes
are there."""
import os
import time

WAITS = 'its 10-second cubes are not there yet'          # why such an hour waits; the rest of the reason says since when


def _drv():
    from exopipe.phase3.core import driver
    return driver


def _hours_since(text):
    return (time.time() - _drv()._ts(text)) / 3600


def manifest(epoch):
    return os.path.join(_drv()._cfg().paths.SNAPSHOT_CUBES_ROOT, epoch, 'MANIFEST.txt')


def complete(epoch):
    """Are the hour's cubes on Lustre? The last line of their manifest begins with "COMPLETE <epoch> "."""
    try:
        with open(manifest(epoch)) as f:
            lines = f.read().splitlines()
    except OSError:                                              # not made yet, or not readable now: the hour waits
        return False
    return bool(lines) and lines[-1].startswith(f'COMPLETE {epoch} ')


def cube_step(j):
    """The index of the first step of the chain that reads the cubes; None: none does"""
    label = _drv()._runner().step_label
    return next((k for k, argv in enumerate(j['chain_steps']) if label(argv).startswith('frames --tier sublst')), None)


def _concerned(h):
    """Does the fleet make the cubes of this hour, once it has a Phase 2 run?"""
    from exopipe.phase3.core import front
    if not _drv()._cfg().driver.CUBES_LIST or h['state'] not in ('waiting', 'active'):
        return False
    return not front.wanted(h) and not front.chain_forward(h)


def ask(ps, hours):
    """Module docstring: ASKING, and the ALARM line of an hour whose cubes are late."""
    drv, cfg = _drv(), _drv()._cfg().driver
    new = []
    for h in sorted((h for h in hours.values() if _concerned(h)), key=lambda h: drv.hour_utc_range(h['epoch'])[0]):
        c = h.get('cubes')
        if c and (c.get('late') or _hours_since(c['asked']) < cfg.CUBES_ALARM_H) or complete(h['epoch']):
            continue
        if not c:
            new.append(h)
        elif not ps.dry:
            c['late'] = drv._now()
            ps.changed.add(h['epoch'])
            ps.out(f'ALARM {h["epoch"]}: no 10-second cubes {cfg.CUBES_ALARM_H:g} h after they were asked for in {cfg.CUBES_LIST}; '
                   f'its 10-minute steps wait for them until {cfg.CUBES_WAIT_H:g} h, then they refuse the hour')
    if not new:
        return
    lines = [h['epoch'].replace('_', ' ') for h in new]
    ps.act(f'CUBES asked for: {", ".join(lines)} ({cfg.CUBES_LIST})')
    if ps.dry:
        return
    try:
        _append(cfg.CUBES_LIST, lines)
    except OSError as e:
        ps.out(f'ALARM the 10-second cubes of {", ".join(lines)} could not be asked for: {type(e).__name__}: {e}; again in the next pass')
        return
    for h in new:
        h['cubes'] = {'asked': drv._now()}
        drv._note(h, f'10-second cubes asked for in {cfg.CUBES_LIST}')
        drv._persist(ps, h)
        ps.changed.add(h['epoch'])


def _append(path, lines):
    """The lines that the file does not hold yet, at its end, in one write"""
    with open(path, 'a+') as f:
        f.seek(0)
        old = f.read()
        text = ''.join(f'{x}\n' for x in lines if x not in old.splitlines())
        f.write('\n' + text if text and old and not old.endswith('\n') else text)
        f.flush()
        os.fsync(f.fileno())


def missing(h):
    """Why the hour must wait before the first step that reads its cubes, or None: they are there, the fleet does not make them, or
    driver.CUBES_WAIT_H is over"""
    c = h.get('cubes') or {}
    if not _concerned(h) or complete(h['epoch']) or c and _hours_since(c['asked']) >= _drv()._cfg().driver.CUBES_WAIT_H:
        return None
    return f'{WAITS}, asked for {c["asked"]}' if c else WAITS


def end_of(h, j, k0):
    """(k, why): the chain is submitted from step k0 up to, not including, step k; why: what the hour then waits for, None = nothing"""
    k = cube_step(j)
    why = missing(h) if k is not None and k0 <= k else None
    return (k, why) if why else (len(j['chain_steps']), None)


def hold(ps, h, k, why):
    """The steps before step k have ended: the hour waits (module docstring, WAITING)."""
    ps.act(f'HOLD {h["epoch"]} before stage {k + 1}: {why}')
    if ps.dry:
        return
    h.update(state='waiting', booking={}, waiting_reason=why, why_next='the wait for its 10-second cubes has ended')
    _drv()._note(h, f'before stage {k + 1}: {why}')
    _drv()._persist(ps, h)
    ps.changed.add(h['epoch'])


def still(ps, h):
    """Must a waiting hour go on waiting for its cubes? Then it is no candidate of driver.submit_waiting, and its reason says so."""
    why = missing(h) if h.get('job') else None
    if not why:
        return False
    drv = _drv()
    j = drv._runner().load_job(h['job'])
    if drv.open_step(j, drv._runner().item_state(h['job'], h['epoch'])) != cube_step(j):
        return False
    if h.get('waiting_reason') != why:
        h['waiting_reason'] = why
        ps.changed.add(h['epoch'])
    return True
