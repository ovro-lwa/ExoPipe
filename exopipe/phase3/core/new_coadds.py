"""The new co-adds that Phase 3 of an hour made by v2's Phase 1 waits for.

Gregg 2026-12-30: the pipeline "will temporarily run through to completion of Phase 2 for 10 - 20 hours in each LST before pausing to
create coadds and then catch up on the remaining Phase 3, after which, processing will be end to end one hour at a time for that LST."
(R-GREGG-20261230-NEW-HOURS-STOP-AFTER-PHASE-2-UNTIL-THE-NEW-COADDS-OF-THEIR-LST)

WAITING (still). An hour whose front end ran on GPUs and is done stays 'waiting' before its chain has a runner job: no node, no booking,
no window place, no license. Its 10-second cubes are made from the new co-adds too: they are asked for when it goes on (core/cubes.py).
`drive retry` runs its refused subbands again, as long as their raw data are there (driver.retry_hour). An hour with another
program's Phase 1 images (`drive add --phase1-root`, the CPU route) does not wait: the installed co-adds are of its kind.

READY. <driver.NEW_COADDS_READY>/<LST>.json is written last, by whoever installs the LST's co-adds, after the test of their content:
{"lst": "04h", "cells": {"04h_82MHz": {"version": ..., "files": {path: sha256}}, ...}, "without": {"04h_18MHz": "why it has none"}}.
Every cell of the LST that Phase 3 has (hybrid.SCOPES: 15 subbands, Red, Green, Blue, Full) is in "cells", or in "without" with the
reason why it gets no new co-add ("without" may be left out when there is none). So one band's co-add does not let the whole LST go on.
The hours of the LST go on in the pass that finds the file. No file: they wait. A file that is not of this form, or no folder: they
wait, and one ALARM line per LST says so. The driver looks at the form alone: the co-adds are on another node's disk.
Further keys are not looked at ("snapshot": the folders of the co-adds and their catalogs for the programs that make the cubes).
driver.NEW_COADDS_READY None: no hour waits (a trial that is to run the chain).

THE REPORT (report). The hour's one email comes at the end of Phase 3, weeks later for such an hour. So its Phase 2 report is made when
the wait begins, by two small jobs of one name, one after the other: `peelqa` (the ionosphere from the hour's peel solutions), then
`notify --before-phase3`, which sends it when notify.SEND_BEFORE_PHASE3 is True and else writes it to <notify.OUT_ROOT>/notify/. It is
made once, and again when refused subbands have run again. A job of it that fails is an ALARM line, once; the hour waits as before."""
import collections
import json
import os
import shlex
import sys

WAITS = 'Phase 3 waits for the new co-adds of LST'       # how the reason begins


def _drv():
    from exopipe.phase3.core import driver
    return driver


def ready_file(lst):
    return os.path.join(_drv()._cfg().driver.NEW_COADDS_READY, f'{lst}.json')


def problem(lst):
    """'' when the LST's new co-adds are installed; else 'none yet', or what is wrong with the file that says so, or with its folder."""
    try:
        with open(ready_file(lst)) as f:
            d = json.load(f)
    except FileNotFoundError:
        folder = os.path.dirname(ready_file(lst))
        return 'none yet' if os.path.isdir(folder) else f'there is no folder {folder} (driver.NEW_COADDS_READY)'
    except (OSError, ValueError) as e:
        return f'{ready_file(lst)} cannot be read: {type(e).__name__}: {e}'
    cells = d.get('cells') if isinstance(d, dict) else None
    if not isinstance(cells, dict) or not cells or d.get('lst') != lst:
        return f'{ready_file(lst)} does not name the co-adds of {lst}'
    bad = sorted(c for c, v in cells.items() if not (c.startswith(f'{lst}_') and isinstance(v, dict) and v.get('version')
                                                     and isinstance(v.get('files'), dict) and v['files'] and all(v['files'].values())))
    if bad:
        return f'{ready_file(lst)} names no version or files for {", ".join(bad)}'
    without = d.get('without', {})
    if not isinstance(without, dict) or not all(isinstance(why, str) and why.strip() for why in without.values()):
        return f'{ready_file(lst)} gives no reason for a cell without a new co-add'
    want = {f'{lst}_{s}' for s in _drv()._cfg().hybrid.SCOPES}
    named = set(cells) | set(without)
    if named != want or set(cells) & set(without):
        lost, more, both = (', '.join(sorted(x)) for x in (want - named, named - want, set(cells) & set(without)))
        return (f'{ready_file(lst)} does not name each cell of {lst} once: ' +
                '; '.join(w for w, x in ((f'missing {lost}', lost), (f'unknown {more}', more), (f'with and without a co-add {both}', both)) if x))
    return ''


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
    first = lst not in ps.new_coadds                        # one look, and at most one ALARM, per LST and pass
    if first:
        ps.new_coadds[lst] = problem(lst)
    why = ps.new_coadds[lst]
    if not why:
        if (h.get('waiting_reason') or '').startswith(WAITS) and not ps.dry:
            h['waiting_reason'] = None
            _drv()._note(h, f'the new co-adds of LST {lst} are installed')
            ps.changed.add(h['epoch'])
        return False
    reason = f'{WAITS} {lst}: {why}'
    if h.get('waiting_reason') != reason:
        if why != 'none yet' and first:
            ps.out(f'ALARM {h["epoch"]}: {reason}')
        _drv()._note(h, reason)
        h['waiting_reason'] = reason
        ps.changed.add(h['epoch'])
    return True


def _waits(h):
    return h.get('state') == 'waiting' and (h.get('waiting_reason') or '').startswith(WAITS)


def _report_steps(ps, h):
    """The commands of the hour's Phase 2 report. An hour of the test trees has no peel measurement: that step reads the production tree."""
    from exopipe.phase3.core import front
    own = front.chain_forward(h)
    steps = [['notify', '--epochs', h['epoch'], '--before-phase3']]
    if not own:
        steps.insert(0, ['peelqa', '--epochs', h['epoch']])
    return [s + _drv().config_forward(ps.step_forward) + own for s in steps]


def report(ps, hours):
    """Module docstring, THE REPORT: after submit_waiting, which says who waits."""
    drv = _drv()
    for h in sorted(hours.values(), key=drv._order_key):
        made = h.get('phase2_report')
        if made and not made.get('failed'):
            bad = [x for x in h.get('submissions') or [] if x['jobid'] in made['jobs'] and x.get('acct')
                   and (x['acct'].get('state'), x['acct'].get('exit')) != ('COMPLETED', '0:0')]
            if bad:
                made['failed'] = True
                ps.changed.add(h['epoch'])
                ps.out(f'ALARM {h["epoch"]}: its Phase 2 report: Slurm job {bad[0]["jobid"]} ended {bad[0]["acct"].get("state")} exit '
                       f'{bad[0]["acct"].get("exit")} (log {made["log"]})')
        elif not made and _waits(h):
            _submit_report(ps, h)


def _submit_report(ps, h):
    from exopipe.phase3.core import slurm
    drv, cfg, r = _drv(), _drv()._cfg(), _drv()._runner()
    epoch, res, part = h['epoch'], cfg.driver.FINALLY_RESOURCES, ps.partition_of(h['tier'])
    node = next((n for n in ps.nodes() if drv._usable(ps, n)), None)
    why = 'no partition' if not part else 'no usable node' if not node else ps.partition_refusal(part)
    if why:
        ps.out(f'{epoch}: its Phase 2 report is not submitted: {why}')
        return
    log = os.path.join(drv.root(), 'reports', f'{epoch}.log')
    kw = dict(name=f'{cfg.driver.JOB_PREFIX}{epoch}.report', partition=part, time_limit=res['time'], mem=res['mem'], cpus=res['cpus'],
              output=log, chdir=r._pkg_root(), nodelist=node, dependency='singleton')
    ps.act(f'REPORT {epoch}: Phase 2, before its wait for the new co-adds')
    jobs = []
    for argv in _report_steps(ps, h):
        cmd = drv.shell_command(r._pkg_root(), os.environ.get('EXOPIPE3_SITE', ''),
                                [sys.executable] + list(cfg.driver.STEP_HEAD) + argv, cpus=res['cpus'])
        if ps.dry:
            ps.out('    ' + ' '.join(map(shlex.quote, slurm.sbatch_argv(cmd, **kw))))
            continue
        os.makedirs(os.path.dirname(log), exist_ok=True)
        try:
            jid = slurm.submit(cmd, **kw)
        except slurm.SlurmError as e:                       # the next pass submits both again; a second measurement is skipped as done
            ps.out(f'  sbatch of the Phase 2 report of {epoch} refused: {e}')
            break
        jobs.append(jid)
        h['submissions'].append({'kind': 'report', 'step': argv[0], 'jobid': jid, 'submitted': drv._now(), 'why': 'the hour waits',
                                 'partition': part, 'node': node, 'acct': None})
    else:
        if not ps.dry:
            h['phase2_report'] = {'jobs': jobs, 'log': log, 'submitted': drv._now()}
            ps.out(f'  {kw["name"]} -> Slurm jobs {", ".join(jobs)}')
    if jobs:
        drv._persist(ps, h)
        ps.changed.add(epoch)


def status_lines(hours):
    """One line per LST with hours that wait: how many, and their nights"""
    wait = collections.defaultdict(list)
    for h in hours.values():
        if _waits(h):
            lst, night = h['epoch'].split('_')
            wait[lst].append(night)
    return [f'{WAITS} {lst}: {len(d)} hour{"s" * (len(d) > 1)}, {min(d)} to {max(d)}' for lst, d in sorted(wait.items())]
