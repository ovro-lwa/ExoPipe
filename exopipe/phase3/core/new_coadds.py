"""The new co-adds that Phase 3 of an hour made by v2's Phase 1 waits for.

Gregg 2026-12-30: the pipeline "will temporarily run through to completion of Phase 2 for 10 - 20 hours in each LST before pausing to
create coadds and then catch up on the remaining Phase 3, after which, processing will be end to end one hour at a time for that LST."
(R-GREGG-20261230-NEW-HOURS-STOP-AFTER-PHASE-2-UNTIL-THE-NEW-COADDS-OF-THEIR-LST)

WAITING (still). An hour whose front end ran on GPUs and is done stays 'waiting' before its chain has a runner job: no node, no booking,
no window place, no license. It is asked for at the Snapshot fleet meanwhile (core/cubes.py), so that its 10-second cubes are there
when it goes on. `drive retry` runs its refused subbands again, as long as their raw data are there (driver.retry_hour). An hour with
another program's Phase 1 images (`drive add --phase1-root`, the CPU route) does not wait: the installed co-adds are of its kind.

READY. <driver.NEW_COADDS_READY>/<LST>.json is written last, by whoever installs the LST's co-adds, after the test of their content:
{"lst": "04h", "cells": {"04h_82MHz": {"version": ..., "files": {path: sha256}}, ...}}. The hours of the LST go on in the pass that finds
it. No file: they wait. A file that is not of this form: they wait, and an ALARM line names it. The driver looks at the form alone: the
co-adds are on another node's disk. driver.NEW_COADDS_READY None: no hour waits (a trial that is to run the chain)."""
import collections
import json
import os

WAITS = 'Phase 3 waits for the new co-adds of LST'       # how the reason begins


def _drv():
    from exopipe.phase3.core import driver
    return driver


def ready_file(lst):
    return os.path.join(_drv()._cfg().driver.NEW_COADDS_READY, f'{lst}.json')


def problem(lst):
    """'' when the LST's new co-adds are installed; else 'none yet', or what is wrong with the file that says so."""
    try:
        with open(ready_file(lst)) as f:
            d = json.load(f)
    except FileNotFoundError:
        return 'none yet'
    except (OSError, ValueError) as e:
        return f'{ready_file(lst)} cannot be read: {type(e).__name__}: {e}'
    cells = d.get('cells') if isinstance(d, dict) else None
    if not isinstance(cells, dict) or not cells or d.get('lst') != lst:
        return f'{ready_file(lst)} does not name the co-adds of {lst}'
    bad = sorted(c for c, v in cells.items() if not (c.startswith(f'{lst}_') and isinstance(v, dict) and v.get('version')
                                                     and isinstance(v.get('files'), dict) and v['files'] and all(v['files'].values())))
    return f'{ready_file(lst)} names no version or files for {", ".join(bad)}' if bad else ''


def _concerned(h):
    """Has v2's Phase 1 made the hour's images, and has its chain not begun?"""
    from exopipe.phase3.core import front
    cfg = _drv()._cfg()
    if not cfg.driver.NEW_COADDS_READY or h['state'] != 'waiting' or h.get('job') or front.wanted(h):
        return False
    if h.get('source') == 'discovered':                     # Phase 2 is there, and no record says who made its Phase 1
        return bool(cfg.front.ENABLED) and cfg.front.PHASE1_ROUTE == 'gpu'
    return front.on_gpu(h.get('front') or {})


def still(ps, h):
    """Must the hour go on waiting for its LST's new co-adds? Then it is no candidate of driver.submit_waiting; its reason says so."""
    if not _concerned(h):
        return False
    lst = h['epoch'].split('_')[0]
    if lst not in ps.new_coadds:                            # one look per LST and pass
        ps.new_coadds[lst] = problem(lst)
    why = ps.new_coadds[lst]
    if not why:
        return False
    reason = f'{WAITS} {lst}: {why}'
    if h.get('waiting_reason') != reason:
        if why != 'none yet':
            ps.out(f'ALARM {h["epoch"]}: {reason}')
        _drv()._note(h, reason)
        h['waiting_reason'] = reason
        ps.changed.add(h['epoch'])
    return True


def status_lines(hours):
    """One line per LST with hours that wait: how many, and their nights"""
    wait = collections.defaultdict(list)
    for h in hours.values():
        if h.get('state') == 'waiting' and (h.get('waiting_reason') or '').startswith(WAITS):
            lst, night = h['epoch'].split('_')
            wait[lst].append(night)
    return [f'{WAITS} {lst}: {len(d)} hour{"s" * (len(d) > 1)}, {min(d)} to {max(d)}' for lst, d in sorted(wait.items())]
