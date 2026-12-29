"""The per-hour driver on the Slurm of today, without partitions, licenses or recorder cores of ExoPipe's own: what it counts and
chooses itself. And what a job finds on its node before it starts: room on the disk, cores. Fake Slurm and fake programs."""
import os
import sys

import pytest

sys.path[:0] = [os.path.dirname(os.path.dirname(os.path.abspath(__file__))), os.path.dirname(os.path.abspath(__file__))]
from exopipe.phase3.core import driver, front, slurm                                               # noqa: E402
from test_drive import FREE, FS, REPO                                                              # noqa: E402
from test_drive_front import DATE, E, Front                                                        # noqa: E402
from test_drive_front_gpu import Gpu                                                               # noqa: E402

E5, E6 = f'05h_{DATE}', f'06h_{DATE}'


def nodes(S, *names):
    with FS.State(S.state) as s:
        s['all_nodes'] = list(names)


def pool(name, *hosts):
    from exopipe.phase3.config import CFG
    CFG.site.NODE_POOLS = dict(CFG.site.NODE_POOLS, **{name: [(host, 1) for host in hosts]})


def test_the_configuration_is_the_one_of_today():
    from exopipe.phase3.config import CFG
    CFG.reset()
    d, fr = CFG.driver, CFG.front
    assert d.LICENSE_LIMITS == {'lustre_heavy': 6}
    asked = {k: (v, driver.slurm_licenses(v)) for k, v in fr.LICENSES.items()}
    assert asked == dict(dict.fromkeys(('plan', 'engine', 'wideband'), ('', None)),
                         **dict.fromkeys(('phase1', 'phase2', 'copyout'), ('lustre_heavy:1', None)))
    assert set(fr.RESOURCES) - set(fr.LICENSES) == {'calibration'} and driver.slurm_licenses(d.LICENSES) is None
    CFG.set('driver.LICENSE_LIMITS', {'lustre_heavy': 0})                        # the prepared slurm.conf
    assert driver.slurm_licenses(d.LICENSES) == 'lustre_heavy:1'
    CFG.reset()


def test_without_partitions_the_driver_submits_nothing():
    """The default. The settings file names them, as SWITCH_ON.md writes it"""
    from exopipe.phase3.config import CFG
    CFG.reset()
    assert CFG.driver.PARTITIONS is None
    with Front('no_partition', PERIODIC=dict(CFG.driver.PERIODIC['tess-orbits'])) as S:
        CFG.set('driver.PARTITIONS', 'None')
        S.tick([E], tier='night')
        assert S.jobs() == {} and S.hour(E)['waiting_reason'].startswith('no Slurm partition for tier night')
    with open(os.path.join(REPO, 'deploy', 'SWITCH_ON.md')) as f:
        line, = [l.strip() for l in f if l.startswith('driver.PARTITIONS = ')]
    CFG.set(*line.split(' = ', 1))
    assert CFG.driver.PARTITIONS == {'night': 'general', 'backlog': 'lowprio'}
    CFG.reset()


def test_license_requests():
    from exopipe.phase3.config import CFG
    CFG.reset()
    assert driver.licenses('a:2, b') == {'a': 2, 'b': 1} and driver.licenses('') == driver.licenses(None) == {}
    assert driver.slurm_licenses('lustre_heavy:1,matlab:2') == 'matlab:2'


def test_the_driver_counts_the_licenses():
    """Phase 1 on CPUs, 2 hours of 3 subbands, 4 licenses: 4 jobs, then others for those that end; sbatch sees no license"""
    with Front('count', LICENSE_LIMITS={'lustre_heavy': 4}, WINDOW_HOURS={'night': 2, 'backlog': 2}) as S:
        S.tick([E, E6])
        assert len(S.jobs()) == 4 and not any(j['opts'].get('licenses') for j in S.jobs().values()), S.jobs()
        assert 'waits: 4 of 4 lustre_heavy licenses are held (driver.LICENSE_LIMITS)' in '\n'.join(S.printed)
        S.tick()
        assert len(S.jobs()) == 4                                                # pending jobs hold theirs
        S.run_ready()
        S.tick()
        assert len(S.names('PENDING')) <= 4 and any(E6 in n for n in S.names('PENDING'))
        S.through(12)
        assert S.hour(E)['state'] == S.hour(E6)['state'] == 'finished', S.printed[-20:]


def test_an_hour_in_its_chain_holds_one_license():
    with Front('chain', LICENSE_LIMITS={'lustre_heavy': 1}, WINDOW_HOURS={'night': 9, 'backlog': 9}, front={'ENABLED': False}) as S:
        S.tick([E, E6])
        assert S.hour(E)['state'] == 'active' and S.hour(E6)['waiting_reason'] == \
            'its Phase 3 chain waits: 1 of 1 lustre_heavy licenses are held (driver.LICENSE_LIMITS)', S.hour(E6)
        assert not any(j['opts'].get('licenses') for j in S.jobs().values())
        S.through(4)
        assert S.hour(E)['state'] == S.hour(E6)['state'] == 'finished'


def test_a_chain_without_room_holds_back_later_chains_but_no_front_end():
    """07h (front end done) waits for room on the disk; 06h starts its front end; 05h, whose front end is done too, waits behind 07h"""
    with Front('behind', WINDOW_HOURS={'night': 9, 'backlog': 9}) as S:
        FREE.update(nodeA=1e9, nodeB=1e9)
        S.tick()
        for e in (E, E5):
            h = driver.new_hour(e, 'backlog', 'added')
            h['front'] = {'outcome': 'done', 'stages': {}, 'subbands': []}
            os.makedirs(os.path.dirname(driver.hour_path(e)), exist_ok=True)
            driver._wjson(driver.hour_path(e), h)
        S.tick([E6])
        assert S.hour(E)['waiting_reason'].startswith('space:') and S.hour(E5)['waiting_reason'].startswith(f'behind {E} (space:')
        assert S.hour(E6)['state'] == 'front', S.hour(E6)


# ---- where the stages without a GPU run ------------------------------------------------------------------------------------
def test_stages_without_a_gpu_run_in_their_own_pool():
    with Gpu('pool', front={'CPU_POOL': 'cpu'}) as S:
        pool('cpu', 'cpuA', 'cpuB')
        nodes(S, 'lent', 'gpuA', 'gpuB', 'cpuA', 'cpuB')
        S.tick([E])
        S.through(8)
        assert S.hour(E)['state'] == 'finished'
        for key in ('plan', 'wb', 'p2'):
            o = S.job_of(key)['opts']
            assert o['exclude'] == 'gpuA,gpuB,lent' and not o.get('nodelist'), o
        for key in ('p1.18MHz', 'p2out'):
            o = S.job_of(key)['opts']
            assert o['nodelist'] and not o.get('exclude'), o


@pytest.mark.parametrize('case', ['no pool', 'no answer', 'every node'])
def test_a_pool_that_cannot_be_read_is_a_wait(case, monkeypatch):
    with Gpu('nopool', front={'CPU_POOL': '' if case == 'every node' else 'cpu'}) as S:
        nodes(S, 'gpuA', 'gpuB')
        if case == 'no answer':
            pool('cpu', 'gpuA')
            monkeypatch.setattr(slurm, 'nodes', lambda: None)
        out = '\n'.join(S.tick([E]))
        assert len(S.jobs()) == (case == 'every node')
        assert {'no pool': "stage plan: waits: the site file names no node (NODE_POOLS['cpu'])",
                'no answer': 'stage plan: waits: sinfo failed', 'every node': 'Slurm job'}[case] in out, out


def test_a_node_that_sent_a_stage_away_is_left_alone():
    """No room for Phase 2 on this node's disk: 'waiting', no failure; the next job goes to another node, and with none left it waits"""
    host = driver._host()
    with Gpu('away', front={'CPU_POOL': 'cpu', 'GPU_PAUSE_S': 600, 'WORK_BYTES': {'engine': 0, 'phase2': 1e18}}) as S:
        pool('cpu', host, 'cpuB')
        nodes(S, host, 'gpuA', 'gpuB', 'cpuB')
        S.tick([E])
        S.through(4)
        rec, h = S.stage('p2'), S.hour(E)
        assert rec['status'] == 'waiting' and rec['reason'].startswith('no room for its files on this node: SPACE-LOCAL: ') \
            and '1000000000.0 GB needed' in rec['reason'], rec
        assert h['front']['failures'] == {} and list(h['front']['waited']) == [host], h['front']
        assert S.job_of('p2')['opts']['exclude'] == ','.join(sorted([host, 'gpuA', 'gpuB']))
        pool('cpu', host)
        n = len(S.jobs())
        S.run_ready()
        assert f'waits: {host} had no room within the last 600 s' in '\n'.join(S.tick()) and len(S.jobs()) == n


# ---- on the node -----------------------------------------------------------------------------------------------------------
def test_room_for_a_stage_s_files(monkeypatch):
    """Need and floor add up; the folder is the engine's or Phase 2's"""
    from exopipe.phase3.config import CFG
    from exopipe.phase3.core import space
    CFG.reset()
    asked, local = [], space.local

    class St:
        f_bavail, f_frsize = 190, 10 ** 9

    def fake(path, floors, need_bytes):
        asked.append(path)
        return local(path, floors, need_bytes=need_bytes, statvfs=lambda p: St)
    monkeypatch.setattr(space, 'local', fake)
    spec = {'roots': {'phase2_work': '/p2work'}}
    assert (CFG.front.WORK_BYTES, CFG.front.WORK_FLOOR_BYTES) == ({'engine': 90e9, 'phase2': 60e9}, 100e9)
    assert front.no_work_room(spec, 'engine') is None and front.no_work_room(spec, 'phase2') is None
    assert front.no_work_room(spec, 'wideband') is None and asked == [CFG.front.ENGINE_WORK_ROOT, '/p2work']
    St.f_bavail = 189
    assert front.no_work_room(spec, 'phase2') is None and '90.0 GB needed' in front.no_work_room(spec, 'engine')


@pytest.mark.parametrize('free, status', [('0-7', 'done'), ('0-6', 'waiting')])
def test_too_few_cores_are_a_wait(free, status, monkeypatch):
    """The recorder holds the others"""
    from exopipe.phase3.config import CFG
    with Gpu('cores', front={'MIN_CORES': {'engine': 8, 'phase2': 1}}) as S:
        S.tick([E])
        S.run_ready()
        S.tick()
        CFG.set('runner.FREE_CORES_CMD', f'echo {free}')
        monkeypatch.setattr(front, 'recorder_busy', lambda: (False, None))
        monkeypatch.setattr(os, 'sched_getaffinity', lambda pid: set(range(12)))
        monkeypatch.setattr(os, 'sched_setaffinity', lambda pid, cpus: None)
        rc, rec = front.run_stage(E, 'p1.18MHz'), S.stage('p1.18MHz')
        assert (rec['status'], rc) == (status, 0 if status == 'done' else 75), rec
        if status == 'waiting':
            assert rec['reason'] == 'the job may use the cores 0-6 (the others are the data recorder\'s) and needs 8 (front.MIN_CORES)'


if __name__ == '__main__':
    sys.exit(pytest.main([__file__, '-q', '-p', 'no:cacheprovider']))
