"""Tests of core/new_coadds.py: an hour made by v2's Phase 1 stops after Phase 2 until its LST has new co-adds (Gregg 2026-12-30). The fake
Slurm and the fake programs of tests/test_drive_front_gpu.py: no GPU, no data."""
import json
import os
import sys

import pytest

sys.path[:0] = [os.path.dirname(os.path.dirname(os.path.abspath(__file__))), os.path.dirname(os.path.abspath(__file__))]
from exopipe.phase3.config import CFG                                                                # noqa: E402
from exopipe.phase3.core import driver, new_coadds                                                   # noqa: E402
from test_drive_front import DATE, E, Front                                                          # noqa: E402
from test_drive_front_gpu import E2, Gpu                                                             # noqa: E402
from test_drive_new_hours import BEGIN, END, New, retry                                              # noqa: E402

NONE = f'{new_coadds.WAITS} 07h: none yet'
GOOD = {'lst': '07h', 'cells': {f'07h_{b}': {'version': 'v1', 'files': {f'{b}/I.fits': 'ab12', f'{b}/V.fits': 'cd34'}} for b in ('18MHz', 'Full')}}


def wait_for(S, folder='ready'):
    """Switch the wait on, with a folder of the scratch directory that does not exist yet"""
    S.ready = os.path.join(S.d, folder)
    with open(S.cfg, 'a') as f:
        f.write(f'driver.NEW_COADDS_READY = {S.ready!r}\n')
    CFG.apply_override_file(S.cfg)
    return S


def say(S, content, lst='07h'):
    os.makedirs(S.ready, exist_ok=True)
    with open(os.path.join(S.ready, f'{lst}.json'), 'w') as f:
        f.write(content if isinstance(content, str) else json.dumps(content))


def chain_jobs(S, epoch):
    return sorted(j['name'].rsplit('.', 1)[1] for j in S.jobs().values() if j['name'].startswith(f'exo3_{epoch}.s') or j['name'] == f'exo3_{epoch}.fin')


def test_the_committed_setting_lets_the_hours_wait():
    from exopipe.phase3.config.steps.drive import driver as committed
    assert committed.NEW_COADDS_READY == '/lustre/gh/main/phase3/new_coadds_ready'


def test_an_hour_waits_after_phase_2_and_goes_on_with_its_co_adds():
    with Gpu('coadds_wait', WINDOW_HOURS={'night': 1, 'backlog': 1}) as S:
        wait_for(S)
        S.tick([E])
        out = S.through(8)
        h = S.hour(E)
        assert any(l.startswith(f'FRONT DONE {E}') for l in out) and not any(l.startswith(f'START {E}') for l in out), out
        assert (h['state'], h['waiting_reason'], h.get('job'), h['booking']) == ('waiting', NONE, None, {}) and not chain_jobs(S, E), h
        assert len([n for n in h['notes'] if NONE in str(n)]) == 1, h['notes']                       # said once, not every pass
        assert f'{new_coadds.WAITS} 07h: 1 hour, {DATE} to {DATE}' in driver.status_lines(), driver.status_lines()
        out = S.tick([E2])                                                                           # it holds no place of the window
        assert any(l.startswith(f'FRONT {E2}') for l in out), out
        say(S, dict(GOOD, lst='08h', cells={'08h_Full': GOOD['cells']['07h_Full']}), '08h')
        S.through(8)
        assert chain_jobs(S, E2) and not chain_jobs(S, E), S.jobs()                                  # each LST by its own file
        say(S, GOOD)
        S.through(8)
        assert chain_jobs(S, E) and S.hour(E).get('job'), S.hour(E)
        assert not any(l.startswith(new_coadds.WAITS) for l in driver.status_lines()), driver.status_lines()


@pytest.mark.parametrize('content, said', [
    ('{"lst": "07h", ', 'cannot be read: JSONDecodeError'), ('[]', 'does not name the co-adds of 07h'),
    (dict(GOOD, lst='08h'), 'does not name the co-adds of 07h'), (dict(GOOD, cells={}), 'does not name the co-adds of 07h'),
    (dict(GOOD, cells=dict(GOOD['cells'], **{'07h_Red': {'version': 'v1', 'files': {}}})), 'names no version or files for 07h_Red'),
    (dict(GOOD, cells=dict(GOOD['cells'], **{'07h_Red': {'version': '', 'files': {'a': 'b'}}})), 'names no version or files for 07h_Red'),
    (dict(GOOD, cells=dict(GOOD['cells'], **{'07h_Red': {'version': 'v1', 'files': {'a': ''}}})), 'names no version or files for 07h_Red'),
    (dict(GOOD, cells={'08h_Full': GOOD['cells']['07h_Full']}), 'names no version or files for 08h_Full'),
], ids=['cut', 'list', 'other', 'empty', 'files', 'version', 'sum', 'cell'])
def test_a_file_of_another_form_does_not_let_them_go(content, said):
    with Gpu('coadds_form') as S:
        say(wait_for(S), content)
        S.tick([E])
        out = S.through(8)
        h = S.hour(E)
        alarms = [l for l in out if l.startswith(f'ALARM {E}: {new_coadds.WAITS} 07h: ')]
        assert len(alarms) == 1 and said in alarms[0] and said in h['waiting_reason'] and not chain_jobs(S, E), (alarms, h['waiting_reason'])


def test_hours_of_the_cpu_route_and_a_trial_do_not_wait():
    for name, make, switch in (('coadds_cpu', Front, wait_for), ('coadds_trial', Gpu, lambda S: S)):
        with make(name) as S:
            switch(S)
            S.tick([E])
            S.through(8)
            assert chain_jobs(S, E), (name, S.hour(E))


def test_a_discovered_hour_waits_when_v2_makes_the_images():
    """Its record may be lost: Phase 2's folder alone does not say who made Phase 1"""
    with Gpu('coadds_found') as S:
        wait_for(S)
        h = driver.new_hour(E, 'night', 'discovered')
        assert new_coadds.still(driver.Pass(out=S.log.append if hasattr(S, 'log') else (lambda s: None)), h) and h['waiting_reason'] == NONE
        CFG.set('front.PHASE1_ROUTE', 'cpu')
        assert not new_coadds.still(driver.Pass(out=lambda s: None), driver.new_hour(E, 'night', 'discovered'))


def test_its_refused_subbands_run_again_while_it_waits():
    with New('coadds_retry', plan={'p1.18MHz': ['refuse', 'done']}) as S:
        wait_for(S)
        S.record_sets(BEGIN, END + 120)
        S.through(9)
        h = S.hour(E)
        assert h['waiting_reason'] == NONE and S.stage('p1.18MHz')['status'] == 'refused', h
        before = len(S.calls('p1.23MHz'))
        out = retry(S)
        S.through(9)
        h = S.hour(E)
        assert S.stage('p1.18MHz')['status'] == 'done' and len(S.calls('p1.23MHz')) == before and len(S.calls('p2')) == 2, (out, h)
        assert h['waiting_reason'] == NONE and not chain_jobs(S, E), h                               # and it waits again


if __name__ == '__main__':
    sys.exit(pytest.main([os.path.abspath(__file__), '-q', '-p', 'no:cacheprovider']))
