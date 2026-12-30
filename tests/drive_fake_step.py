#!/usr/bin/env python3
"""A stand-in pipeline step for tests/test_drive.py and the driver's cluster content test: no pipeline data, only unit records.

    python drive_fake_step.py NAME --epochs EPOCH --out DIR [--units N] [--sleep S] [--rc K] [--fail-once FLAG]
                              [--fail-always] [--refuse-cell CELL] [--subbands SB[:STATUS],...] [--resume] [--record PATH]
                              [--not-allowed KEY] [--kill-job N] [--ignore-term] [anything else: ignored]

Each unit u of the hour writes DIR/_records/NAME/EPOCH_u<u>.json ('running', then 'done') and appends 'start' and 'done' lines
to DIR/ran.log ("NAME EPOCH u<u> start|done|skip pid"). With --resume a unit whose record is 'done' is skipped ('skip' line), as
the steps' --resume skips finished units (core/record.py). SIGTERM: the unit's record becomes 'interrupted' and the step exits
143 (cli: Terminated). --rc K: exit K after the units (2 refused, 3 no-input); --fail-always: exit 1 (or K) after the units;
--fail-once FLAG: exit 1 (or K) after the first unit unless FLAG exists (it is created), and otherwise 0. --refuse-cell CELL:
after the units, hand the runner an outcome (EXOPIPE3_STEP_OUTCOME_FD, runner.step_outcome's form) in which one more unit,
of CELL, is refused, and exit 2 (a cell refusal). --subbands SB[:STATUS],...: the step hands an outcome (exit unchanged)
whose units name a subband each - one per SB, with STATUS (default done) - after the ones without (the evidence of the
driver's production record, driver.retention_subbands); a cell CELL of --refuse-cell ending _<subband> names that subband.
--not-allowed KEY: before any unit, hand the runner the outcome of a step refused at its --out guard only because the
allowance does not open it to KEY (runner.not_allowed_outcome's form: --out DIR, root its parent) and exit 2.
--kill-job N: in the first N runs of the step, kill the process that started it (the Slurm job's) outright, as a job over
its memory is ended, and end. A step started with refused cells (EXOPIPE3_UPSTREAM_REFUSED) logs
"NAME EPOCH upstream CELL,...". NAME 'fin' is a closing step: it copies the chain record's status, summary and refused cells
(--record, the runner's {record}) to DIR/fin_EPOCH.json; with --kill-job or --sleep it first logs "fin EPOCH started", and
"fin EPOCH done" stands for the sent email; --ignore-term: a SIGTERM comes too late to stop it, it ends as usual.
"""
import argparse
import json
import os
import signal
import sys
import time


def _w(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f'{path}.tmp.{os.getpid()}'
    with open(tmp, 'w') as f:
        json.dump(obj, f)
    os.replace(tmp, path)


def _log(out, text):
    with open(os.path.join(out, 'ran.log'), 'a') as f:
        f.write(f'{text} {os.getpid()}\n')


def main(argv):
    if argv[:1] == ['peelqa'] or '--before-phase3' in argv:    # the Phase 2 report of a waiting hour (core/new_coadds.report)
        return 0
    ap = argparse.ArgumentParser()
    ap.add_argument('name')
    ap.add_argument('--epochs', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--units', type=int, default=2)
    ap.add_argument('--sleep', type=float, default=0.0)
    ap.add_argument('--rc', type=int, default=0)
    ap.add_argument('--fail-once')
    ap.add_argument('--fail-always', action='store_true')
    ap.add_argument('--resume', action='store_true')
    ap.add_argument('--record')
    ap.add_argument('--refuse-cell')
    ap.add_argument('--subbands')
    ap.add_argument('--not-allowed')
    ap.add_argument('--kill-job', type=int, default=0)
    ap.add_argument('--ignore-term', action='store_true')
    a, _ = ap.parse_known_args(argv)
    os.makedirs(a.out, exist_ok=True)
    if a.ignore_term:
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
    if a.kill_job or (a.name == 'fin' and a.sleep):
        _log(a.out, f'{a.name} {a.epochs} started')
        if sum(l.startswith(f'{a.name} {a.epochs} started') for l in open(os.path.join(a.out, 'ran.log'))) <= a.kill_job:
            os.kill(os.getppid(), signal.SIGKILL)
            return 0
    if a.name == 'fin':
        time.sleep(a.sleep)
        rec = json.load(open(a.record))
        _w(os.path.join(a.out, f'fin_{a.epochs}.json'), {'chain_status': rec.get('chain_status'), 'status': rec.get('status'),
                                                          'steps': [s.get('status') for s in rec.get('steps') or []],
                                                          'summary': rec.get('summary'),
                                                          'refused_by_cell': rec.get('refused_by_cell')})
        _log(a.out, f'fin {a.epochs} done')
        return 0
    up = os.environ.get('EXOPIPE3_UPSTREAM_REFUSED')
    if up:
        _log(a.out, f'{a.name} {a.epochs} upstream {",".join(e["cell"] for e in json.loads(up))}')
    if a.not_allowed:
        fd = os.environ.get('EXOPIPE3_STEP_OUTCOME_FD')
        root = os.path.dirname(a.out.rstrip('/'))
        if fd:
            os.write(int(fd), json.dumps({'protocol': 1, 'step': a.name, 'rc': 2, 'unit_exit': None, 'run_id': None,
                                          'run_reason': f'refused: --out {a.out} is under the production root {root}',
                                          'refusals_outside_units': None, 'record': None, 'units': [],
                                          'not_allowed': {'key': a.not_allowed, 'out': a.out, 'root': root}}).encode())
        _log(a.out, f'{a.name} {a.epochs} not-allowed {a.not_allowed}')
        return 2
    cur = {}

    def term(signum, frame):
        if cur:
            _w(cur['path'], {'status': 'interrupted'})
            _log(a.out, f'{cur["tag"]} interrupted')
        sys.exit(143)
    signal.signal(signal.SIGTERM, term)
    once = bool(a.fail_once) and not os.path.exists(a.fail_once)
    for u in range(a.units):
        tag = f'{a.name} {a.epochs} u{u}'
        path = os.path.join(a.out, '_records', a.name, f'{a.epochs}_u{u}.json')
        if a.resume and os.path.exists(path) and json.load(open(path)).get('status') == 'done':
            _log(a.out, f'{tag} skip')
            continue
        cur.update(path=path, tag=tag)
        _w(path, {'status': 'running'})
        _log(a.out, f'{tag} start')
        time.sleep(a.sleep)
        _w(path, {'status': 'done'})
        _log(a.out, f'{tag} done')
        cur.clear()
        if u == 0 and once:
            open(a.fail_once, 'w').close()
            _log(a.out, f'{tag} fail')
            return a.rc or 1
    if a.fail_always:
        return a.rc or 1
    if a.refuse_cell or a.subbands:
        units = [{'unit': f'u{u}', 'status': 'done', 'reason': '', 'cell': a.epochs, 'subband': None, 'upstream': False}
                 for u in range(a.units)]
        for spec in (a.subbands or '').split(','):
            if spec:
                sb, _, st = spec.partition(':')
                units.append({'unit': f'sb {sb}', 'status': st or 'done', 'reason': '', 'cell': f'{a.epochs}_{sb}',
                              'subband': sb, 'upstream': False})
        rc = 2 if a.refuse_cell else (0 if a.fail_once else a.rc)
        if a.refuse_cell:
            tail = a.refuse_cell.rsplit('_', 1)[-1]
            units.append({'unit': f'cell {a.refuse_cell}', 'status': 'refused', 'reason': 'G-T01: test refusal of one cell',
                          'cell': a.refuse_cell, 'subband': tail if tail.endswith('MHz') else None, 'upstream': False})
        fd = os.environ.get('EXOPIPE3_STEP_OUTCOME_FD')
        if fd:
            os.write(int(fd), json.dumps({'protocol': 1, 'step': a.name, 'rc': rc, 'unit_exit': rc, 'run_id': None,
                                          'run_reason': None, 'refusals_outside_units': 0, 'record': None,
                                          'units': units}).encode())
        if a.refuse_cell:
            _log(a.out, f'{a.name} {a.epochs} refused-cell {a.refuse_cell}')
        return rc
    return 0 if a.fail_once else a.rc


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
