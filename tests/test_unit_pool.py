#!/usr/bin/env python3
"""STANDING TEST: an interrupted step starts no further unit and no further child (core.runner.UnitPool,
core.runner.refuse_if_interrupted in core.legacy.run).

On lwacalim07, 2026-12-14, ONE SIGTERM to `exopipe3 search --tier sublst --workers 2` ended the running unit's engine child
(cli._sigterm_interrupts), but the step then STARTED THE NEXT UNIT with a new engine child: while the handler ended the
children, before it raised Terminated, the worker thread whose child it had ended took the next queued unit. A second
SIGTERM ended the step and left that engine child running.

Checks (each in a fresh interpreter, under the CLI's SIGTERM handler; a unit = a thread that runs a child process, as the
engine units do):
 1. UnitPool: SIGTERM while 2 of 6 units run their children -> the step ends with Terminated, no third unit starts, and no
    unit child is left.
 2. negative control: the same with a plain ThreadPoolExecutor starts further units after the SIGTERM (the defect), so check 1
    tests the pool, not the timing.
 3. units given by submit and by map: KeyboardInterrupt in the main thread starts no queued unit.
 4. a running unit still BEFORE its child at the SIGTERM (Python work first, then core.legacy.run, as a unit waiting for its
    lease): its child is never launched, the unit ends StepInterrupted (a KeyboardInterrupt: recorded 'interrupted'), and the
    main thread may still start a child after Terminated (the rollbacks may).
 5. the step unit loops use UnitPool (a loop put back on a plain executor fails here, not only in production).

Run standalone: python tests/test_unit_pool.py    Under pytest: pytest tests/test_unit_pool.py
"""
import ast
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

# Units that do Python work before their child (1 s), the child launched through core.legacy.run; the test signals once
# both units are in that work. After Terminated the main thread launches one child itself (allowed: rollbacks may).
PRECHILD = r'''
import os, sys, time
sys.path.insert(0, sys.argv[1])
from exopipe.phase3 import cli
from exopipe.phase3.config import CFG
from exopipe.phase3.core import legacy
from exopipe.phase3.core.runner import UnitPool, StepInterrupted
CFG.site.PYTHON = dict(CFG.site.PYTHON, default=sys.executable)
out, child = sys.argv[2], sys.argv[3]


def say(s):
    with open(out, 'a') as f:
        f.write(s + '\n')


def unit(i):
    say('pre %d' % i)
    time.sleep(1.0)
    try:
        r = legacy.run(child, [out, 'unit%d' % i], refusal_codes=(), refusal_text=())
        say('ran %d %s' % (i, r.rc))
    except StepInterrupted:
        say('interrupted %d' % i)
        raise


try:
    with cli._sigterm_interrupts('search'):
        with UnitPool(max_workers=2) as ex:
            list(ex.map(unit, range(6)))
except BaseException as e:
    say('exc %s' % type(e).__name__)
    r = legacy.run(child, [out, 'main'], refusal_codes=(), refusal_text=())
    say('main child rc %s' % r.rc)
    raise
'''

CHILD = r'''
import sys
with open(sys.argv[1], 'a') as f:
    f.write('child %s\n' % sys.argv[2])
'''

MAIN_INTERRUPT = r'''
import sys, threading, time
sys.path.insert(0, sys.argv[1])
from exopipe.phase3.core.runner import UnitPool
started = []
gate = threading.Event()


def unit(i):
    started.append(i)
    gate.wait(30)


for how in ('submit', 'map'):
    started.clear()
    gate.clear()
    try:
        with UnitPool(max_workers=1) as ex:
            if how == 'submit':
                futs = [ex.submit(unit, i) for i in range(5)]
            else:
                it = ex.map(unit, range(5))
            t_end = time.time() + 30
            while not started and time.time() < t_end:      # the first unit running (a loaded runner may take a while)
                time.sleep(0.01)
            raise KeyboardInterrupt
    except KeyboardInterrupt:
        pass
    finally:
        gate.set()
    print(how, len(started))
'''

# the step unit loops (file -> how many `with UnitPool(` it holds): each one's units start children or engine calls
UNIT_LOOPS = {
    'exopipe/phase3/lib/search/tier_sublst.py': 1, 'exopipe/phase3/lib/search/tier_snapshot.py': 1,
    'exopipe/phase3/lib/frames/tier_sublst.py': 1, 'exopipe/phase3/lib/frames/deep_step.py': 1,
    'exopipe/phase3/lib/masters/tier_sublst.py': 2, 'exopipe/phase3/lib/calibrate/common.py': 1,
    'exopipe/phase3/lib/catalog/incremental.py': 1, 'exopipe/phase3/lib/catalog/tier_snapshot.py': 2,
    'exopipe/phase3/lib/catalog/deep_omission.py': 1, 'exopipe/phase3/lib/catalog/deep_chain.py': 1,
    'exopipe/phase3/lib/photometry/steps_deep.py': 1, 'exopipe/phase3/lib/photometry/steps_snapshot.py': 1,
    'exopipe/phase3/lib/mosaic/steps_common.py': 1, 'exopipe/phase3/lib/curves/workers.py': 1,
    'exopipe/phase3/steps/followup.py': 1, 'exopipe/phase3/lib/jupiter/measure.py': 1,
}


def _lines(path):
    with open(path) as f:
        return [ln.split() for ln in f if ln.strip()]


def _end_sleep(pid):
    """SIGKILL a unit's leftover `sleep` child (pid from the test's own output), after checking it is that program."""
    try:
        with open(f'/proc/{pid}/comm') as f:
            comm = f.read().strip()
    except OSError:
        return False
    if comm != 'sleep':
        return False
    os.kill(pid, signal.SIGKILL)
    return True


def _signal_when(p, out, ready, what):
    t_end = time.time() + 60
    while not ready(_lines(out)):
        assert time.time() < t_end and p.poll() is None, f'the step did not reach {what}'
        time.sleep(0.05)
    t0 = time.time()
    os.kill(p.pid, signal.SIGTERM)
    try:
        p.wait(60)
    except subprocess.TimeoutExpired:
        p.kill()
        p.wait()
        raise AssertionError('the step did not end within 60 s of one SIGTERM')
    return time.time() - t0


def _run_step(pool):
    """Runs STEP with ``pool``, sends SIGTERM once 2 units have started; returns (lines, rc, seconds after the signal)."""
    with tempfile.TemporaryDirectory() as td:
        prog = os.path.join(td, 'step.py')
        out = os.path.join(td, 'out.txt')
        with open(prog, 'w') as f:
            f.write(STEP)
        open(out, 'w').close()
        p = subprocess.Popen([sys.executable, prog, REPO, out, pool], stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        dt = _signal_when(p, out, lambda ls: sum(1 for ln in ls if ln[0] == 'start') >= 2, '2 started units')
        lines = _lines(out)
        for ln in lines:                        # no unit child may outlive the step (and none left behind by this test)
            if ln[0] == 'start' and _end_sleep(int(ln[2])):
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
        r = subprocess.run([sys.executable, prog, REPO], capture_output=True, text=True, timeout=180)
    assert r.returncode == 0, r.stderr
    got = dict(ln.split() for ln in r.stdout.split('\n') if ln.strip())
    assert got == {'submit': '1', 'map': '1'}, f'units started after a KeyboardInterrupt with 1 running: {got}'
    print('PASS test_main_thread_interrupt_submit_and_map (submit and map: only the running unit ran)')


def test_unit_before_its_child_launches_none():
    with tempfile.TemporaryDirectory() as td:
        prog, child, out = os.path.join(td, 'step.py'), os.path.join(td, 'child.py'), os.path.join(td, 'out.txt')
        with open(prog, 'w') as f:
            f.write(PRECHILD)
        with open(child, 'w') as f:
            f.write(CHILD)
        open(out, 'w').close()
        env = dict(os.environ)
        env.pop('EXOPIPE3_SITE', None)
        p = subprocess.Popen([sys.executable, prog, REPO, out, child], stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
                             env=env)
        dt = _signal_when(p, out, lambda ls: sum(1 for ln in ls if ln[0] == 'pre') >= 2, '2 units in their work')
        lines, err = _lines(out), p.stderr.read().decode()
    unit_children = [ln for ln in lines if ln[0] == 'child' and ln[1] != 'main']
    assert not unit_children, f'unit children launched after the SIGTERM: {unit_children}\n{err}'
    assert sorted(ln[1] for ln in lines if ln[0] == 'interrupted') == ['0', '1'], f'{lines}\n{err}'
    assert sorted(ln[1] for ln in lines if ln[0] == 'pre') == ['0', '1'], f'a queued unit started: {lines}'
    assert ['exc', 'Terminated'] in lines and ['child', 'main'] in lines and ['main', 'child', 'rc', '0'] in lines, \
        f'{lines}\n{err}'
    assert p.returncode != 0 and dt < 15, (p.returncode, dt)
    print(f'PASS test_unit_before_its_child_launches_none (2 units in their work at the SIGTERM: no child launched, both '
          f'StepInterrupted; the main thread\'s child after Terminated ran; ended {dt:.1f} s after the signal)')


def test_the_unit_loops_use_unitpool():
    bad = []
    for rel, n in sorted(UNIT_LOOPS.items()):
        src = open(os.path.join(REPO, rel)).read()
        withs = [w for w in ast.walk(ast.parse(src)) if isinstance(w, ast.With)]
        calls = [it.context_expr.func for w in withs for it in w.items if isinstance(it.context_expr, ast.Call)]
        names = [c.id if isinstance(c, ast.Name) else getattr(c, 'attr', '') for c in calls]
        if names.count('UnitPool') != n:
            bad.append(f'{rel}: {names.count("UnitPool")} `with UnitPool(` blocks, expected {n}')
    assert not bad, bad
    print(f'PASS test_the_unit_loops_use_unitpool ({len(UNIT_LOOPS)} modules, {sum(UNIT_LOOPS.values())} unit loops)')


if __name__ == '__main__':
    for t in (test_sigterm_starts_no_further_unit, test_negative_control_plain_executor,
              test_main_thread_interrupt_submit_and_map, test_unit_before_its_child_launches_none,
              test_the_unit_loops_use_unitpool):
        t()
    print('ALL 5 PASSED')
