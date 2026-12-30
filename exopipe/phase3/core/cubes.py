"""The 10-second cubes of an hour, which the Snapshot fleet makes outside v2 and the 10-minute steps of the chain read (gate G-S02 of
lib/masters/tier_sublst.py). `exopipe3 drive` asks the fleet for them and lets the hour wait. Off while driver.CUBES_LIST is None:
nothing is asked for, and the 10-minute stack step refuses an hour without cubes.

ASKING (ask, each pass). An hour whose front end is done (or which entered with its Phase 2 run) and which has no cubes yet gets
one line "<LST> <date>" at the end of driver.CUBES_LIST, the hours of one pass in the order of their time. Every worker of the
fleet takes the first line without a claim there before it goes on with its own list. The fleet reads the production archive of
Phase 1: an hour that reads other roots (front.chain_forward) is neither asked for nor waits. An hour that waits for its LST's new
co-adds (core/new_coadds.py) is asked for in the pass that finds them: the fleet aligns every 10-second image to the co-add and takes
the flux scale from its catalog, so cubes made before would have to be made again.

WAITING (hold). The chain is submitted up to the first step that reads the cubes (cube_step). When the steps before it have ended
and the cubes are not there, the hour goes back to 'waiting': it keeps its node, where its scratch is, and holds no booking, no
window place and no license. It goes on in the pass that finds the cubes complete: the fleet writes MANIFEST.txt last, after the
md5 test of the copies. A repair of the cubes adds lines after its "COMPLETE" (429 of 679 manifests on 2026-12-29). Refused
subbands can run again meanwhile: `drive retry` of an hour that waits here sends them through the front end, and a new chain
follows (driver.retry_hour).

WITHOUT CUBES. driver.CUBES_ALARM_H after the first pass that wanted them, an ALARM line names the hour, once (one line for all the
hours that a pass finds late: the hours of an LST are asked for together when its new co-adds are there). driver.CUBES_WAIT_H
after that pass the chain goes on, whether the list could be written or not: its stack step refuses, the hour ends 'refused', and
`drive retry` runs the steps that are left when the cubes are there."""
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
    """Are the hour's cubes on Lustre? A line of their manifest begins with "COMPLETE <epoch> "."""
    try:
        with open(manifest(epoch)) as f:
            lines = f.read().splitlines()
    except OSError:                                              # not made yet, or not readable now: the hour waits
        return False
    return any(x.startswith(f'COMPLETE {epoch} ') for x in lines)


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
    from exopipe.phase3.core import new_coadds
    drv, cfg = _drv(), _drv()._cfg().driver
    new, late = [], []
    for h in sorted((h for h in hours.values() if _concerned(h) and not new_coadds.still(ps, h)), key=lambda h: drv.hour_utc_range(h['epoch'])[0]):
        c = h.get('cubes') or {}
        if complete(h['epoch']):
            continue
        if not c.get('asked'):
            new.append(h)
        if c and not c.get('late') and _hours_since(c['since']) >= cfg.CUBES_ALARM_H and not ps.dry:
            c['late'] = drv._now()
            ps.changed.add(h['epoch'])
            late.append(h)
    if late:
        asked = ', '.join(sorted({h['cubes'].get('asked') or 'not written' for h in late}))
        ps.out(f'ALARM {", ".join(h["epoch"] for h in late)}: no 10-second cubes {cfg.CUBES_ALARM_H:g} h after they were wanted (in '
               f'{cfg.CUBES_LIST}: {asked}); the 10-minute steps wait for them until {cfg.CUBES_WAIT_H:g} h, then they refuse the hour')
    if not new:
        return
    lines = [h['epoch'].replace('_', ' ') for h in new]
    failed = None
    if not ps.dry:
        try:
            _append(cfg.CUBES_LIST, lines)
        except OSError as e:
            failed = f'the 10-second cubes of {", ".join(lines)} could not be asked for: {type(e).__name__}: {e}; again in the next pass'
    if failed is None:
        ps.act(f'CUBES asked for: {", ".join(lines)} ({cfg.CUBES_LIST})')
    elif any(not h.get('cubes') for h in new):                   # once for an hour, not every pass
        ps.out(f'ALARM {failed}')
    if ps.dry:
        return
    for h in new:
        if failed and h.get('cubes'):
            continue
        h['cubes'] = dict(h.get('cubes') or {'since': drv._now()}, asked=None if failed else drv._now())
        drv._note(h, failed or f'10-second cubes asked for in {cfg.CUBES_LIST}')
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
    if not _concerned(h) or complete(h['epoch']) or c and _hours_since(c['since']) >= _drv()._cfg().driver.CUBES_WAIT_H:
        return None
    return f'{WAITS}, asked for {c["asked"]}' if c.get('asked') else WAITS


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
    k = cube_step(j)
    if k is None or drv.open_step(j, drv._runner().item_state(h['job'], h['epoch'])) != k:
        return False
    if h.get('waiting_reason') != why:
        h['waiting_reason'] = why
        ps.changed.add(h['epoch'])
    return True
