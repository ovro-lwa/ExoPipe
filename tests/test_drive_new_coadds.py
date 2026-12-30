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


def good(lst):
    return {'lst': lst, 'cells': {f'{lst}_{b}': {'version': 'v1', 'files': {f'{b}/I.fits': 'ab12', f'{b}/V.fits': 'cd34'}}
                                  for b in CFG.hybrid.SCOPES}}


GOOD = good('07h')
PART = {c: v for c, v in GOOD['cells'].items() if c != '07h_18MHz'}


def wait_for(S, folder='ready', make=True):
    """Switch the wait on, with an empty folder of the scratch directory"""
    S.ready = os.path.join(S.d, folder)
    if make:
        os.makedirs(S.ready, exist_ok=True)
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
        say(S, good('08h'), '08h')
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
    (dict(GOOD, cells=PART), 'does not name each cell of 07h once: missing 07h_18MHz'),
    (dict(GOOD, cells=dict(PART, **{'07h_18Mhz': GOOD['cells']['07h_18MHz']})), 'once: missing 07h_18MHz; unknown 07h_18Mhz'),
    (dict(GOOD, without={'07h_18MHz': 'too few nights'}), 'once: with and without a co-add 07h_18MHz'),
    (dict(GOOD, cells=PART, without={'07h_18MHz': ' '}), 'gives no reason for a cell without a new co-add'),
    (dict(GOOD, cells=PART, without=['07h_18MHz']), 'gives no reason for a cell without a new co-add'),
], ids=['cut', 'list', 'other', 'empty', 'files', 'version', 'sum', 'cell', 'missing', 'typo', 'both', 'no-reason', 'no-reasons'])
def test_a_file_of_another_form_does_not_let_them_go(content, said):
    with Gpu('coadds_form') as S:
        say(wait_for(S), content)
        S.tick([E])
        out = S.through(8)
        h = S.hour(E)
        alarms = [l for l in out if l.startswith(f'ALARM {E}: {new_coadds.WAITS} 07h: ')]
        assert len(alarms) == 1 and said in alarms[0] and said in h['waiting_reason'] and not chain_jobs(S, E), (alarms, h['waiting_reason'])


def test_a_cell_without_a_new_co_add_is_named_with_its_reason():
    with Gpu('coadds_without') as S:
        say(wait_for(S), dict(GOOD, cells=PART, without={'07h_18MHz': 'too few nights'}))
        S.tick([E])
        S.through(8)
        assert chain_jobs(S, E), S.hour(E)


def looked(S, hours, new_pass=True):
    """What one pass says about these waiting hours: (which of them still wait, its lines)"""
    lines = []
    ps = driver.Pass(out=lines.append)
    return [h['epoch'] for h in hours if new_coadds.still(ps, h)], lines


def test_one_alarm_per_lst_and_pass_and_one_for_a_missing_folder():
    with Gpu('coadds_alarms') as S:
        wait_for(S, make=False)
        hours = [driver.new_hour(e, 'night', 'discovered') for e in (E, '07h_2026-01-01', '07h_2026-01-02')]
        wait, lines = looked(S, hours)
        assert len(wait) == 3 and len(lines) == 1 and f'there is no folder {S.ready}' in lines[0] and lines[0].startswith('ALARM '), lines
        assert all(S.ready in h['waiting_reason'] for h in hours)
        assert looked(S, hours) == (wait, [])                                                        # said once, not every pass
        say(S, dict(GOOD, cells=PART))
        wait, lines = looked(S, hours)
        assert len(wait) == 3 and len(lines) == 1 and 'missing 07h_18MHz' in lines[0], lines


def test_the_cubes_are_asked_for_when_the_co_adds_are_there():
    """The fleet aligns every 10-second image to the co-add (Snapshot chat 2026-12-30): cubes asked for before are made for nothing"""
    from exopipe.phase3.core import cubes
    with Gpu('coadds_cubes') as S:
        wait_for(S)
        with open(S.cfg, 'a') as f:
            f.write(f'driver.CUBES_LIST = {os.path.join(S.d, "list.txt")!r}\npaths.SNAPSHOT_CUBES_ROOT = {os.path.join(S.d, "cubes")!r}\n')
        CFG.apply_override_file(S.cfg)
        hours = {e: driver.new_hour(e, 'night', 'discovered') for e in (E, '07h_2026-01-02', E2)}

        def ask():
            lines = []
            cubes.ask(driver.Pass(out=lines.append), hours)
            return [l for l in lines if 'CUBES asked' in l]
        say(S, good('08h'), '08h')
        assert ask() == [f'CUBES asked for: 08h {DATE} ({CFG.driver.CUBES_LIST})'] and not hours[E].get('cubes'), hours[E]
        assert ask() == []
        say(S, GOOD)
        assert ask() == [f'CUBES asked for: 07h 2026-01-02, 07h {DATE} ({CFG.driver.CUBES_LIST})'], hours
        assert open(CFG.driver.CUBES_LIST).read() == f'08h {DATE}\n07h 2026-01-02\n07h {DATE}\n'
        assert hours[E]['cubes']['since'] >= hours[E2]['cubes']['since'] and hours[E]['waiting_reason'] is None, hours[E]


def test_the_late_cubes_of_one_pass_are_one_alarm():
    from exopipe.phase3.core import cubes
    with Gpu('coadds_late') as S:
        CFG.set('driver.CUBES_LIST', os.path.join(S.d, 'list.txt'))
        CFG.set('paths.SNAPSHOT_CUBES_ROOT', os.path.join(S.d, 'cubes'))
        hours = {e: driver.new_hour(e, 'night', 'discovered') for e in (E, '07h_2026-01-02')}
        for h in hours.values():
            h['cubes'] = {'since': '2026-01-01T00:00:00Z', 'asked': '2026-01-01T00:00:00Z'}
        lines = []
        cubes.ask(driver.Pass(out=lines.append), hours)
        assert len(lines) == 1 and lines[0].startswith(f'ALARM 07h_2026-01-02, {E}: no 10-second cubes 24 h after'), lines
        cubes.ask(driver.Pass(out=lines.append), hours)
        assert len(lines) == 1, lines


def reports(S, epoch=E):
    """The commands of the hour's report jobs, in the order of their submission"""
    jobs = [(int(i), j) for i, j in S.jobs().items() if j['name'] == f'exo3_{epoch}.report']
    assert all(j['opts'].get('dependency') == 'singleton' for _, j in jobs), jobs
    return [j['cmd'].split('drive_fake_step.py ')[1] for _, j in sorted(jobs)]


def test_a_waiting_hour_has_its_phase_2_report_once():
    with Gpu('coadds_report') as S:
        wait_for(S)
        S.tick([E])
        S.through(8)
        h = S.hour(E)
        own = f' --set paths.PHASE1_ROOT={S.p1} --set paths.PHASE2_ROOT={S.p2}'
        assert reports(S) == [f'notify --epochs {E} --before-phase3 --config {S.cfg}{own}'], reports(S)   # a test tree: no peel step
        assert h['state'] == 'waiting' and len(h['phase2_report']['jobs']) == 1, h
        assert [x['kind'] for x in h['submissions']].count('report') == 1 and not h['phase2_report'].get('failed'), h['submissions']
        say(S, GOOD)
        S.through(8)
        assert chain_jobs(S, E) and len(reports(S)) == 1, S.jobs()


def test_the_report_of_a_production_hour_measures_the_peel_first():
    with Gpu('coadds_report_peel') as S:
        wait_for(S)
        hours, lines = {E: driver.new_hour(E, 'night', 'discovered')}, []

        def look(dry=False):
            ps = driver.Pass(dry=dry, forward=['--set', 'driver.RETRY=1', '--set', 'notify.TOP_N=3'], out=lines.append)
            assert new_coadds.still(ps, hours[E])
            new_coadds.report(ps, hours)
        look(dry=True)
        assert not reports(S) and not hours[E].get('phase2_report') and sum('--job-name' in l for l in lines) == 2, lines
        look()
        look()
        assert reports(S) == [f'peelqa --epochs {E} --set notify.TOP_N=3', f'notify --epochs {E} --before-phase3 --set notify.TOP_N=3'], reports(S)
        jobs = hours[E]['phase2_report']['jobs']
        assert [x['jobid'] for x in hours[E]['submissions']] == jobs and len(jobs) == 2, hours[E]
        del lines[:]
        hours[E]['submissions'][0]['acct'] = {'state': 'COMPLETED', 'exit': '0:0'}
        hours[E]['submissions'][1]['acct'] = {'state': 'FAILED', 'exit': '1:0'}
        look()
        look()
        assert len(lines) == 1 and lines[0].startswith(f'ALARM {E}: its Phase 2 report: Slurm job {jobs[1]} ended FAILED exit 1:0'), lines
        assert len(reports(S)) == 2 and hours[E]['state'] == 'waiting'


def test_a_refused_submission_of_the_report_is_repeated():
    from exopipe.phase3.core import slurm
    with Gpu('coadds_report_refused') as S:
        wait_for(S)
        hours, lines, real, n = {E: driver.new_hour(E, 'night', 'discovered')}, [], slurm.submit, []

        def second_refused(cmd, **kw):
            n.append(1)
            if len(n) == 2:
                raise slurm.SlurmError('no answer')
            return real(cmd, **kw)
        slurm.submit = second_refused
        try:
            for made in (False, True):
                ps = driver.Pass(out=lines.append)
                assert new_coadds.still(ps, hours[E])
                new_coadds.report(ps, hours)
                assert bool(hours[E].get('phase2_report')) is made, (hours[E], lines)
        finally:
            slurm.submit = real
        assert [r.split()[0] for r in reports(S)] == ['peelqa', 'peelqa', 'notify'] and any('refused: no answer' in l for l in lines), lines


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
        assert len(reports(S)) == 2 and len(h['phase2_report']['jobs']) == 1, reports(S)             # its new Phase 2 run has its own report


if __name__ == '__main__':
    sys.exit(pytest.main([os.path.abspath(__file__), '-q', '-p', 'no:cacheprovider']))
