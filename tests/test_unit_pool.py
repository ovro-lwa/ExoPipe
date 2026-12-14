#!/usr/bin/env python3
"""STANDING TEST: an interrupted step starts no further unit (core.runner.UnitPool).

On lwacalim07, 2026-12-14, ONE SIGTERM to `exopipe3 search --tier sublst --workers 2` ended the running unit's engine child
(cli._sigterm_interrupts) and raised Terminated in the main thread, but the step then STARTED THE NEXT UNIT, with a new engine
child: the exit of `with ThreadPoolExecutor(...)` waits for every queued item on Python 3.8, whatever the exception. A second
SIGTERM ended the step and left that engine child running.

Checks (each in a fresh interpreter, under the CLI's SIGTERM handler; a unit = a thread that runs a child process, as the
engine units do):
 1. UnitPool: SIGTERM while 2 of 6 units run -> the step ends with Terminated, no third unit starts (neither while the
    handler ends the children nor at the pool's exit), and no unit child is left.
 2. negative control: the same with a plain ThreadPoolExecutor starts further units after the SIGTERM (the defect), so check 1
    tests the pool, not the timing.
 3. both ways a pool's units can be given (submit, map) are tracked: KeyboardInterrupt in the main thread starts no queued unit.

Run standalone: python tests/test_unit_pool.py    Under pytest: pytest tests/test_unit_pool.py
"""
import os
import signal
import subprocess
import sys
import tempfile
import time

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

STEP = r'''
import os, subprocess, sys
sys.path.insert(0, sys.argv[1])
from exopipe.phase3 import cli
from exopipe.phase3.core.runner import UnitPool
from concurrent.futures import ThreadPoolExecutor
out, pool = sys.argv[2], sys.argv[3]
Pool = UnitPool if pool == 'unit' else ThreadPoolExecutor


def unit(i):
    p = subprocess.Popen(['sleep', '4'])
    with open(out, 'a') as f:
        f.write('start %d %d\n' % (i, p.pid))
    p.wait()
    with open(out, 'a') as f:
        f.write('end %d %d\n' % (i, p.returncode))


try:
    with cli._sigterm_interrupts('search'):
        with Pool(max_workers=2) as ex:
            list(ex.map(unit, range(6)))
except BaseException as e:
    with open(out, 'a') as f:
        f.write('exc %s\n' % type(e).__name__)
    raise
'''

MAIN_INTERRUPT = r'''
import sys, threading, time
sys.path.insert(0, sys.argv[1])
from exopipe.phase3.core.runner import UnitPool
started = []
gate = threading.Event()


def unit(i):
    started.append(i)
    gate.wait(5)


for how in ('submit', 'map'):
    started.clear()
    gate.clear()
    try:
        with UnitPool(max_workers=1) as ex:
            if how == 'submit':
                futs = [ex.submit(unit, i) for i in range(5)]
            else:
                it = ex.map(unit, range(5))
            time.sleep(0.3)
            raise KeyboardInterrupt
    except KeyboardInterrupt:
        pass
    finally:
        gate.set()
    print(how, len(started))
'''


def _lines(path):
    with open(path) as f:
        return [ln.split() for ln in f if ln.strip()]


def _run_step(pool):
    """Runs STEP with ``pool``, sends SIGTERM once 2 units have started; returns (lines, rc, seconds after the signal)."""
    with tempfile.TemporaryDirectory() as td:
        prog = os.path.join(td, 'step.py')
        out = os.path.join(td, 'out.txt')
        with open(prog, 'w') as f:
            f.write(STEP)
        open(out, 'w').close()
        p = subprocess.Popen([sys.executable, prog, REPO, out, pool], stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        t_end = time.time() + 60
        while sum(1 for ln in _lines(out) if ln[0] == 'start') < 2:
            assert time.time() < t_end and p.poll() is None, 'the step did not start 2 units'
            time.sleep(0.05)
        t0 = time.time()
        os.kill(p.pid, signal.SIGTERM)
        try:
            p.wait(60)
        except subprocess.TimeoutExpired:
            p.kill()
            p.wait()
            raise AssertionError('the step did not end within 60 s of one SIGTERM')
        dt = time.time() - t0
        lines = _lines(out)
        for ln in lines:                        # no unit child may outlive the step (and none left behind by this test)
            if ln[0] == 'start':
                try:
                    os.kill(int(ln[2]), 0)
                except ProcessLookupError:
                    continue
                os.kill(int(ln[2]), signal.SIGKILL)
                raise AssertionError(f'unit {ln[1]}: its child {ln[2]} outlived the step ({pool} pool)')
        return lines, p.returncode, dt, p.stderr.read().decode()


def test_sigterm_starts_no_further_unit():
    lines, rc, dt, err = _run_step('unit')
    starts = [ln[1] for ln in lines if ln[0] == 'start']
    assert starts and sorted(starts) == ['0', '1'], f'units started: {starts} (only the 2 running at the SIGTERM may)\n{err}'
    assert ['exc', 'Terminated'] in lines, f'the step was not interrupted: {lines}\n{err}'
    assert rc != 0 and dt < 15, f'rc {rc}, ended {dt:.1f} s after the SIGTERM'
    print(f'PASS test_sigterm_starts_no_further_unit (2 units started, Terminated, ended {dt:.1f} s after one SIGTERM)')


def test_negative_control_plain_executor():
    lines, rc, dt, err = _run_step('plain')
    starts = [ln[1] for ln in lines if ln[0] == 'start']
    assert len(starts) > 2, f'a plain ThreadPoolExecutor started no further unit ({starts}): the test does not reach the defect'
    print(f'PASS test_negative_control_plain_executor (a plain executor started {len(starts)} of 6 units after the SIGTERM '
          f'at 2: the defect)')


def test_main_thread_interrupt_submit_and_map():
    with tempfile.TemporaryDirectory() as td:
        prog = os.path.join(td, 'main.py')
        with open(prog, 'w') as f:
            f.write(MAIN_INTERRUPT)
        r = subprocess.run([sys.executable, prog, REPO], capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stderr
    got = dict(ln.split() for ln in r.stdout.split('\n') if ln.strip())
    assert got == {'submit': '1', 'map': '1'}, f'units started after a KeyboardInterrupt with 1 running: {got}'
    print('PASS test_main_thread_interrupt_submit_and_map (submit and map: only the running unit ran)')


if __name__ == '__main__':
    for t in (test_sigterm_starts_no_further_unit, test_negative_control_plain_executor,
              test_main_thread_interrupt_submit_and_map):
        t()
    print('ALL 3 PASSED')
