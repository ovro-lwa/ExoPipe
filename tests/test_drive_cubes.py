#!/usr/bin/env python3
"""Tests of core/cubes.py: `exopipe3 drive` asks the Snapshot fleet for the 10-second cubes of an hour and lets its chain wait for them.
Data-free: the fake Slurm and the fake chain of tests/test_drive.py; the second of three steps reads the cubes.
    TMPDIR=/fast/gh/claude_tmp /opt/devel/pipeline/envs/py38_orca_nkosogor/bin/python3 tests/test_drive_cubes.py
"""
import os
import sys
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_drive import FREE, Scenario  # noqa: E402
from test_drive_front import DATE, E as FRONT_E, Front  # noqa: E402

CHAIN = ['search --tier deep --epochs {item} --out OUT', 'frames --tier sublst --stages stack --epochs {item} --out OUT',
         'catalog --tier sublst --epochs {item} --out OUT']
A, B, C = '05h_2026-01-01', '03h_2026-01-02', '04h_2026-01-02'          # in the order of their time


class Cubes(Scenario):
    """test_drive's Scenario with a list for the fleet and a folder of cubes in the scratch directory"""

    def __init__(self, name, chain=CHAIN, **drv):
        super().__init__(name, chain, **drv)

    def __enter__(self):
        super().__enter__()
        ready(self)
        return self


def ready(S):
    from exopipe.phase3.config import CFG
    S.list, S.cubes = os.path.join(S.d, 'new_hours.txt'), os.path.join(S.d, 'cubes')
    with open(S.cfg, 'a') as f:
        f.write(f'driver.CUBES_LIST = {S.list!r}\npaths.SNAPSHOT_CUBES_ROOT = {S.cubes!r}\n')
    CFG.apply_override_file(S.cfg)


def asked(S):
    return open(S.list).read() if os.path.exists(S.list) else None


def make(S, epoch, last=None):
    """The manifest of the hour's cubes, ending with the line(s) last"""
    os.makedirs(os.path.join(S.cubes, epoch), exist_ok=True)
    with open(os.path.join(S.cubes, epoch, 'MANIFEST.txt'), 'w') as f:
        f.write(f'{epoch}_82MHz_V_flowcube.fits md5=0 copy-OK\n' + (last or f'COMPLETE {epoch} cubes=30 subbands=15') + '\n')


def stages(S, epoch):
    """The chain's stages of the hour that Slurm has or had, and its closing job, in order"""
    names = [j['name'].rsplit('.', 1)[1] for j in S.jobs().values() if j['name'].startswith(f'exo3_{epoch}.')]
    return sorted(n for n in names if n == 'fin' or n[0] == 's' and n[1:].isdigit())


def older(S, epoch, hours):
    """The hour's cubes were wanted so many hours earlier"""
    import time
    from exopipe.phase3.core import driver
    h = driver.load_hours()[epoch]
    h['cubes']['since'] = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime(driver._ts(h['cubes']['since']) - hours * 3600))
    driver._wjson(driver.hour_path(epoch), h)


def test_an_hour_waits_for_its_cubes_and_goes_on():
    with Cubes('cubes_wait', WINDOW_HOURS={'night': 1, 'backlog': 1}, LICENSE_LIMITS={'lustre_heavy': 1}) as S:
        out = S.tick([A])
        assert asked(S) == '05h 2026-01-01\n' and stages(S, A) == ['s0'], (asked(S), stages(S, A))
        assert any(f'SUBMIT {A}' in l and 'stages 1..1 of 3' in l and 'stage 2 later: its 10-second cubes' in l for l in out), out
        node = S.hour(A)['node']
        S.run_ready()
        out = S.tick([B])                                          # one place in the window, one license: the hour that waits holds neither
        h = S.hour(A)
        assert any(l.startswith(f'HOLD {A} before stage 2') for l in out), out
        assert (h['state'], h['booking'], h['node']) == ('waiting', {}, node) and h['waiting_reason'].startswith('its 10-second cubes'), h
        assert S.hour(B)['state'] == 'active' and asked(S) == '05h 2026-01-01\n03h 2026-01-02\n', (S.hour(B), asked(S))
        make(S, A, last='05h_2026-01-01_82MHz_I_flowcube.fits md5=0 copy-OK')
        for _ in range(2):                                         # the manifest has no end yet; nothing is asked for, submitted or said again
            assert S.tick() == [] and stages(S, A) == ['s0'], stages(S, A)
        make(S, A)
        S.tick()
        assert S.hour(A)['waiting_reason'].startswith('window: 1 of 1'), S.hour(A)['waiting_reason']      # B is in the chain
        make(S, B)
        for _ in range(4):
            S.run_ready()
            S.tick()
        for _ in range(4):
            S.run_ready()
            S.tick()
        for e in (A, B):
            h = S.hour(e)
            assert (h['state'], h['outcome'], h['failures']) == ('finished', 'done', {}) and stages(S, e) == ['fin', 's0', 's1', 's2'], h
            assert len({x['node'] for x in h['submissions']}) == 1 and S.count(f'search {e} u0 start') == 1, h
        assert asked(S) == '05h 2026-01-01\n03h 2026-01-02\n'


def test_an_hour_with_cubes_is_not_asked_for():
    with Cubes('cubes_there') as S:
        make(S, A)
        S.tick([A])
        assert asked(S) is None and stages(S, A) == ['s0', 's1', 's2'], stages(S, A)
        make(S, B, last=f'COMPLETE {A} cubes=30')                  # another hour's
        S.tick([B])
        assert asked(S) == '03h 2026-01-02\n' and stages(S, B) == ['s0'], stages(S, B)


def test_repaired_cubes_are_cubes():
    with Cubes('cubes_rescaled') as S:                             # 429 of 679 manifests on 2026-12-29 go on after their COMPLETE
        make(S, A, f'COMPLETE {A} cubes=30 subbands=15\n2026-11-15T04:20:37Z RESCALED {A}_69MHz_V_flowcube.fits md5=a6 FSAPPLD=0.99')
        make(S, B, f'RESCALED {B}_69MHz_V_flowcube.fits\nCOMPLETE {A} cubes=30')          # another hour's name
        S.tick([A, B])
        assert asked(S) == '03h 2026-01-02\n' and stages(S, A) == ['s0', 's1', 's2'] and stages(S, B) == ['s0'], asked(S)


def test_the_last_stage_before_the_wait_ends_by_itself():
    import fake_slurm as FS
    with Cubes('cubes_leaving') as S:
        S.tick([A])
        S.run_ready()
        for state, held in (('RUNNING', False), ('COMPLETED', True)):       # its record says done; squeue lists it a little longer
            with FS.State(S.state) as s:
                j, = [x for x in s['jobs'].values() if x['name'].endswith('.s0')]
                j.update(state=state, pid=None, rc=None if state == 'RUNNING' else 0)
            out = S.tick()
            assert not any('CANCEL' in l for l in out) and any('HOLD' in l for l in out) is held, (state, out)
        assert S.hour(A)['state'] == 'waiting', S.hour(A)


def test_the_real_chain_waits_before_its_stack_step():
    from exopipe.phase3.config import CFG
    from exopipe.phase3.core import cubes, runner
    CFG.reset()
    steps = runner.chain_steps('epoch')
    k = cubes.cube_step({'chain_steps': steps})
    assert 'nonmember-list,stack,nonmember' in str(steps[k]), steps[k]
    assert not any('sublst' in str(s) for s in steps[:k]), steps[:k]


def test_the_cubes_come_while_the_steps_before_run():
    with Cubes('cubes_early') as S:
        S.tick([A])
        make(S, A)
        S.run_ready()
        out = S.tick()
        assert stages(S, A) == ['s0', 's1', 's2'] and not any('HOLD' in l for l in out), out


def test_a_chain_without_the_step_and_a_driver_without_the_list():
    with Cubes('cubes_nostep', chain=[CHAIN[0], CHAIN[2]]) as S:
        S.tick([A])
        assert stages(S, A) == ['s0', 's1'], stages(S, A)
        for _ in range(3):
            S.run_ready()
            S.tick()
        assert S.hour(A)['state'] == 'finished', S.hour(A)
        from exopipe.phase3.core import driver
        driver.request('retry', [A], None)                         # its closing steps alone run again: they need no cubes
        S.tick()
        assert S.hour(A)['state'] != 'waiting', S.hour(A)
    with Scenario('cubes_off', CHAIN) as S:
        S.tick([A])
        assert stages(S, A) == ['s0', 's1', 's2'] and 'cubes' not in S.hour(A), S.hour(A)


def test_the_list():
    with Cubes('cubes_list') as S:
        with open(S.list, 'w') as f:
            f.write('03h 2026-01-02\n01h 2025-12-31')              # B is there; no newline at the end
        S.tick([C, B, A], dry=True)
        assert asked(S).count('\n') == 1
        S.tick([C, B, A])
        assert asked(S) == '03h 2026-01-02\n01h 2025-12-31\n05h 2026-01-01\n04h 2026-01-02\n', asked(S)
        assert all(S.hour(e)['cubes']['asked'] for e in (A, B, C))


def test_a_list_that_cannot_be_written():
    from exopipe.phase3.config import CFG
    from exopipe.phase3.core import cubes
    with Cubes('cubes_err') as S:
        with mock.patch.object(cubes, '_append', side_effect=OSError(28, 'No space left on device')):
            out = S.tick([A])
            assert any(l.startswith('ALARM the 10-second cubes of 05h 2026-01-01 could not be asked for: OSError') for l in out), out
            S.run_ready()
            out = S.tick()                                         # it waits, and the alarm does not come again
            assert S.hour(A)['state'] == 'waiting' and not any('ALARM' in l or 'CUBES asked' in l for l in out), out
            older(S, A, CFG.driver.CUBES_WAIT_H - 0.1)
            assert any(l.startswith(f'ALARM {A}: no 10-second cubes') and 'not written' in l for l in S.tick())
            assert stages(S, A) == ['s0'] and not S.hour(A)['cubes']['asked'], S.hour(A)
            assert str(S.hour(A)).count('could not be asked for') == 1, S.hour(A)          # noted once, not every pass
        S.tick()
        assert asked(S) == '05h 2026-01-01\n' and S.hour(A)['cubes']['asked'], S.hour(A)
        older(S, A, 0.2)
        S.tick()                                                   # CUBES_WAIT_H counts from the first pass that wanted them
        assert stages(S, A) == ['s0', 's1', 's2'], stages(S, A)


def test_cubes_that_do_not_come():
    from exopipe.phase3.config import CFG
    refusing = [CHAIN[0], CHAIN[1] + ' --rc 2', CHAIN[2]]
    with Cubes('cubes_late', chain=refusing) as S:
        S.tick([A])
        S.run_ready()
        S.tick()
        older(S, A, 23.9)
        assert S.tick() == []
        older(S, A, 0.2)
        out = S.tick()
        assert [l for l in out if l.startswith(f'ALARM {A}: no 10-second cubes 24 h after')] and S.hour(A)['state'] == 'waiting', out
        assert not any('ALARM' in l for l in S.tick())             # once
        older(S, A, CFG.driver.CUBES_WAIT_H - 24.2)
        assert S.tick() == []
        older(S, A, 0.2)
        for _ in range(3):                                         # after CUBES_WAIT_H: the step runs and refuses, and the hour ends
            S.tick()
            S.run_ready()
        S.tick()
        h = S.hour(A)
        assert (h['state'], h['outcome']) == ('finished', 'refused') and stages(S, A) == ['fin', 's0', 's1', 's2'], h
        from exopipe.phase3.core import driver
        driver.request('retry', [A], None)
        S.tick()
        assert S.hour(A)['state'] == 'active' and stages(S, A).count('s1') == 2, stages(S, A)


def test_a_retry_before_the_cubes_are_there_waits_without_a_new_job():
    with Cubes('cubes_retry', chain=[CHAIN[0] + ' --fail-once FLAG', CHAIN[1], CHAIN[2]], RETRY=0) as S:
        S.tick([A])
        for _ in range(3):
            S.run_ready()
            S.tick()
        assert (S.hour(A)['state'], S.hour(A)['outcome']) == ('finished', 'failed'), S.hour(A)
        from exopipe.phase3.core import driver
        driver.request('retry', [A], None)
        S.tick()                                                   # its first step runs again: that one needs no cubes
        assert stages(S, A).count('s0') == 2 and 's1' not in stages(S, A), stages(S, A)
        S.run_ready()
        S.tick()
        assert S.hour(A)['state'] == 'waiting' and 's1' not in stages(S, A), S.hour(A)
        assert asked(S) == '05h 2026-01-01\n'


def test_it_waits_for_room_on_its_own_node():
    with Cubes('cubes_room') as S:
        S.tick([A])
        node = S.hour(A)['node']
        S.run_ready()
        S.tick()
        make(S, A)
        FREE[node] = 20e9                                          # less than a booking above the floor
        S.tick([B])
        assert S.hour(A)['waiting_reason'].startswith('space:') and S.hour(B)['state'] == 'active', S.hour(A)
        FREE[node] = 1000e9
        S.tick()
        assert (S.hour(A)['state'], S.hour(A)['node']) == ('active', node) and stages(S, A) == ['s0', 's1', 's2'], S.hour(A)


def test_an_hour_through_the_front_end():
    from exopipe.phase3.core import front
    for other_roots in (True, False):
        S = Front(f'cubes_front{int(other_roots)}')
        S.chain = CHAIN
        with S:
            ready(S)
            with mock.patch.object(front, 'chain_forward', front.chain_forward if other_roots else lambda h: []):
                S.tick([FRONT_E])
                assert asked(S) is None                            # its Phase 2 is still to run
                for _ in range(6):
                    if S.hour(FRONT_E)['front'].get('outcome') == 'done':
                        break
                    S.run_ready()
                    S.tick()
                assert S.hour(FRONT_E)['state'] == 'active', S.hour(FRONT_E)
                if other_roots:                                    # the fleet does not read its images
                    assert asked(S) is None and stages(S, FRONT_E) == ['s0', 's1', 's2'], stages(S, FRONT_E)
                else:
                    assert asked(S) == f'07h {DATE}\n' and stages(S, FRONT_E) == ['s0'], (asked(S), stages(S, FRONT_E))


def test_refused_subbands_run_again_while_the_hour_waits():
    from exopipe.phase3.core import driver, front, runner
    from test_drive_new_hours import BEGIN, E, END, New
    S = New('cubes_lost', plan={'p1.23MHz': ['refuse', 'done']})
    S.chain = CHAIN
    with S, mock.patch.object(front, 'chain_forward', lambda h: []):
        ready(S)
        S.record_sets(BEGIN, END + 120)
        S.now = END + 181
        for _ in range(14):
            S.tick()
            S.run_ready()
        S.tick()
        h = S.hour(E)
        assert h['state'] == 'waiting' and h['waiting_reason'].startswith('its 10-second cubes'), h
        first = h['job']
        driver.request('retry', [E], None)
        out = S.tick()
        assert any('waits without 23MHz: they run again' in l for l in out), out
        assert runner.job_state(first)[0] == 'finished', runner.job_state(first)           # no open item stays behind
        for _ in range(14):
            S.run_ready()
            S.tick()
        h = S.hour(E)
        assert h['state'] == 'waiting' and h['job'] != first and h['waiting_reason'].startswith('its 10-second cubes'), h
        assert front.stage_record(E, 'p1.23MHz')['status'] == 'done' and asked(S).count('\n') == 1, asked(S)
        driver.request('retry', [E], None)
        out = S.tick()
        assert any('nothing to retry' in l for l in out) and S.hour(E)['job'] == h['job'], out


if __name__ == '__main__':
    os.environ.setdefault('TMPDIR', os.environ.get('TMPDIR') or '/tmp')
    for name, fn in sorted((n, f) for n, f in globals().items() if n.startswith('test_') and callable(f)):
        fn()
        print(f'{name}: ok', flush=True)
    print('ALL OK')
