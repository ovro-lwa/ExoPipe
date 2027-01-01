"""The GPU route of the driver's front end (exopipe/phase3/core/front.py, front.PHASE1_ROUTE 'gpu'), with the fake Slurm and the
fake programs of tests/test_drive_front.py: no GPU, no data. Every Slurm job runs the real `exopipe3 drive front-stage`."""
import json
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_drive import _cli                                                                        # noqa: E402
from test_drive_front import DATE, E, FAKE_PHASE, KINDS, SBS, Front, _arg, _pre                      # noqa: E402

E2 = '08h_2026-01-03'
ONE = {'cpus': 2, 'mem': '1G', 'time': '00:05:00'}


class Gpu(Front):
    """The front end on the GPU route: pool = [(host, jobs at a time)] of the site file, idle = what the recorder test runs"""

    def __init__(self, name, plan=None, pool=(('gpuA', 2), ('gpuB', 1)), cards=None, locks=None, front=None, **drv):
        self.pool, self.cards, self.locks = list(pool), cards, locks
        super().__init__(name, plan, dict({
            'PHASE1_ROUTE': 'gpu', 'PLAN_PROGRAM': (FAKE_PHASE, 'plan'), 'ENGINE_PROGRAM': (FAKE_PHASE, 'engine'),
            'ENGINE_FLAGS': ('--gsi', '/g', '--ttcalx', '/t'), 'ENGINE_WORK_ROOT': '/fast/engine', 'GPU_PAUSE_S': 0,
            'RESOURCES': dict({k: ONE for k in KINDS}, engine=dict(ONE, mem='3G'))}, **(front or {})), **drv)

    def __enter__(self):
        super().__enter__()
        from exopipe.phase3.config import CFG
        self.before = {k: getattr(CFG.site, k, None) or {} for k in ('GPU_PCI_BUS', 'GPU_LOCKS', 'NODE_POOLS')}  # the caller's site file
        CFG.site.NODE_POOLS = {'phase1_gpu': self.pool} if self.pool else {}
        CFG.site.GPU_PCI_BUS = {h: {g: f'00000000:{g}1:00.0' for g in range(n)} for h, n in self.pool} if self.cards is None else self.cards
        CFG.site.GPU_LOCKS = {h: ['/locks/gpu'] for h, _ in self.pool} if self.locks is None else self.locks
        with open(self.allow_file, 'a') as f:
            f.write(f'08h {DATE}\n')
        return self

    def __exit__(self, *exc):
        from exopipe.phase3.config import CFG
        for k, v in self.before.items():
            setattr(CFG.site, k, v)
        super().__exit__(*exc)

    def where(self):
        """{job name: node} of the pending jobs"""
        return {j['name']: j['opts'].get('nodelist') for j in self.jobs().values() if j['state'] == 'PENDING'}


def test_an_hour_from_its_plan_to_its_chain():
    from exopipe.phase3.core import front
    with Gpu('gpu_e2e', plan={'plan': ['partial']}) as S:
        out = S.tick([E])
        assert any(l.startswith(f'FRONT {E}') and 'Phase 1 on GPUs x 3 subbands' in l for l in out), out
        spec = S.spec()
        assert spec['route'] == 'gpu' and spec['phase1']['flags'] == ['--gsi', '/g', '--ttcalx', '/t'], spec
        assert S.where() == {_pre('plan'): None} and S.job_of('plan')['opts'].get('licenses') is None       # alone, on any node
        S.run_ready()
        call, plan = S.calls('plan')[0], S.stage('plan')
        night = os.path.join(front.hour_dir(E), 'plan', '1', '07h', DATE, spec['run_label'], 'night_plan.json')
        assert plan['status'] == 'done' and plan['night'] == night and plan['planned'] == list(SBS[1:]), plan
        assert plan['reason'] == '18MHz refused: the table has no solutions (fake)', plan
        assert [_arg(call, a) for a in ('--lst', '--date', '--run_label', '--cal_record', '--xy_table', '--xy_from', '--work_root')] == [
            '07h', DATE, spec['run_label'], S.record(), S.xy, 'fixed', '/fast/engine'] and call['argv'][-3:] == list(SBS) and call['roots']['raw'] == S.raw, call
        S.tick()                                                                 # then one job per subband, each on a named node
        assert S.where() == {_pre('p1.18MHz'): 'gpuA', _pre('p1.23MHz'): 'gpuB', _pre('p1.27MHz'): 'gpuA'}, S.where()
        o = S.job_of('p1.18MHz')['opts']
        assert (o['mem'], o.get('licenses'), o['partition']) == ('3G', None, 'backp'), o       # the pool is the limit
        S.run_ready()
        call = S.calls('p1.23MHz')[0]
        assert [_arg(call, a) for a in ('--night', '--out', '--work_root', '--gpu_wait_s')] == [
            night, S.p1, '/fast/engine', '600'], call
        assert call['rest'] == ['--gsi', '/g', '--ttcalx', '/t'] and call['casalog'] is None, call
        assert [S.stage(f'p1.{sb}')['status'] for sb in SBS] == ['refused', 'done', 'done']                 # 18 MHz: not planned
        assert not os.path.exists(os.path.join(S.p1, '07h', DATE, spec['run_label'], '23MHz', 'logs'))
        out = S.through(4)
        assert any(l.startswith(f'FRONT DONE {E}') for l in out) and any(l.startswith(f'START {E}') for l in out), out
        assert S.calls('wb')[0]['argv'][:3] == ['wideband', '--run_dir', os.path.join(S.p1, '07h', DATE, spec['run_label'])]
        r = _cli('drive', 'status', '--all', '--cores', 'none', '--config', S.cfg, env={'FAKE_SLURM_STATE': S.state})
        assert 'front done: plan done; Phase 1 2/3 done, 1 refused; wideband done' in r.stdout, r.stdout + r.stderr


def test_a_missing_pair_of_x_y_tables_is_shown_with_the_plan():
    said = 'fixed X-Y table, no leakage correction: no curve for this night'
    fixed = {'curve': 'fixed', 'reason': 'no curve for this night', 'switched_on': True}
    for n, (xy, plan, reason) in enumerate(((fixed, 'done', said), (dict(fixed, switched_on=False), 'done', None),
                                            (dict(fixed, curve='array-frame-2', reason=None), 'done', None),
                                            (fixed, 'partial', '18MHz refused: the table has no solutions (fake); ' + said))):
        with Gpu(f'gpu_xy{n}', plan={'plan': [plan], 'xy': xy}) as S:
            S.tick([E])
            S.run_ready()
            assert (S.stage('plan')['status'], S.stage('plan').get('reason')) == ('done', reason), S.stage('plan')


def test_no_node_gets_more_jobs_than_its_number():
    """Two hours of three subbands on 2 + 1 places: the others wait for a later pass, which is no failure"""
    with Gpu('gpu_full', WINDOW_HOURS={'night': 2, 'backlog': 2}) as S:
        S.tick([E, E2])
        S.run_ready()
        out = S.tick()
        first = S.where()
        assert sorted(first.values()) == ['gpuA', 'gpuA', 'gpuB'], first
        assert any('waits for a GPU node: gpuA has 2 of 2 jobs; gpuB has 1 of 1 jobs' in l for l in out), out
        S.tick()
        assert S.where() == first                                                # nothing more while they are live
        jid = next(j for j, v in S.jobs().items() if v['opts'].get('nodelist') == 'gpuB')
        S.mark(jid, state='RUNNING', started=True)
        S.tick()
        assert S.where() == {k: v for k, v in first.items() if v == 'gpuA'}      # a running job counts too
        S.mark(jid, state='PENDING', started=False)
        for _ in range(3):
            S.run_ready()
            S.tick()
        for e in (E, E2):
            assert [S.stage(f'p1.{sb}', e)['status'] for sb in SBS] == ['done'] * 3
            assert S.hour(e)['front']['failures'] == {}, S.hour(e)['front']


def test_a_node_that_slurm_cannot_use_gets_no_job():
    import fake_slurm as FS
    with Gpu('gpu_down', pool=(('gpuA', 3), ('gpuB', 3))) as S:
        with FS.State(S.state) as s:
            s['nodes'] = {'gpuA': 'drained'}
        S.tick([E])
        S.run_ready()
        S.tick()
        assert set(S.where().values()) == {'gpuB'} and len(S.where()) == 3, S.where()


def test_jobs_pending_on_a_node_that_goes_down_go_to_another():
    """Uncounted, whatever the number of times; a running job is left to Slurm, a dry pass cancels nothing; with no other node the stage waits"""
    import fake_slurm as FS

    def nodes(**states):
        with FS.State(S.state) as s:
            s['nodes'] = states
    with Gpu('gpu_goes_down', pool=(('gpuA', 3), ('gpuB', 3))) as S:
        S.tick([E])
        S.run_ready()
        S.tick()
        first = S.where()
        assert set(first.values()) == {'gpuA', 'gpuB'} and len(first) == 3, first
        S.mark(next(j for j, v in S.jobs().items() if v['name'] == _pre('p1.18MHz')), state='RUNNING', started=True)
        nodes(gpuA='drained')
        out = S.tick(dry=True)
        assert any(l.startswith(f'DRY-RUN CANCEL {E}') for l in out) and len(S.jobs()) == 4 and S.where().get(_pre('p1.27MHz')) == 'gpuA', out
        for down, up in (('gpuA', 'gpuB'), ('gpuB', 'gpuA'), ('gpuA', 'gpuB')):
            nodes(**{down: 'down'})
            out = S.tick() + S.tick()                                            # cancelled; then, once sacct says it never started, submitted
            assert any(f'is pending on {down}, which Slurm reports down' in l for l in out), out
            assert {k: v for k, v in S.where().items() if k != _pre('p1.18MHz')} == {_pre('p1.23MHz'): up, _pre('p1.27MHz'): up}, S.where()
        assert S.job_of('p1.18MHz')['state'] == 'RUNNING' and S.hour(E)['front']['failures'] == {}
        nodes(gpuA='down', gpuB='drained')
        out = S.tick() + S.tick()
        assert S.where() == {} and any('waits for a GPU node: gpuA is down; gpuB is drained' in l for l in out), out


@pytest.mark.parametrize('node_goes_down', [False, True])
def test_a_preempted_job_is_no_failure(node_goes_down):
    """Slurm requeues it under its own number; an error in which the subband then ends is its first. If its node goes down before it runs
    again, the driver takes it to another"""
    import fake_slurm as FS
    import time
    plan = {'p1.18MHz': ['hang', 'hang'] + ['refuse_error'] * (not node_goes_down) + ['done']}
    with Gpu('gpu_preempted', plan, pool=(('gpuA', 1), ('gpuB', 1)), front={'SUBBANDS': SBS[:1]}) as S:
        def preempt():
            n, j = len(S.calls('p1.18MHz')), S.job_of('p1.18MHz')
            p = FS.start(S.state, j['id'])
            t0 = time.time()
            while len(S.calls('p1.18MHz')) == n:
                assert time.time() - t0 < 60 and p.poll() is None
                time.sleep(0.05)
            FS.preempt(S.state, j['id'], p)
            assert S.stage('p1.18MHz')['status'] == 'interrupted', S.stage('p1.18MHz')
            return j
        S.tick([E])
        S.run_ready()
        S.tick()
        first = preempt()
        assert not any('SUBMIT' in l or 'CANCEL' in l for l in S.tick()) and S.job_of('p1.18MHz')['id'] == first['id']
        preempt()
        if node_goes_down:
            with FS.State(S.state) as s:
                s['nodes'] = {'gpuA': 'down'}
            S.tick()
            assert S.where() == {_pre('p1.18MHz'): 'gpuB'} and S.hour(E)['front']['failures'].get('p1.18MHz', 0) == 0, S.hour(E)['front']
        else:
            S.run_ready()
            rec = S.stage('p1.18MHz')
            assert (rec['status'], rec['attempt']) == ('error', 3) and 'attempt 1 of 2' in rec['reason'], rec
            S.tick()
            assert S.hour(E)['front']['failures'] == {'p1.18MHz': 1}
        S.run_ready()
        assert S.stage('p1.18MHz')['status'] == 'done'


def test_a_driver_that_dies_around_a_submission_submits_nothing_twice(monkeypatch):
    """After an sbatch but before the hour is written: the next driver finds the job by its name. Every submission is on disk before the next"""
    from exopipe.phase3.core import driver
    real_submit, real_persist = driver.slurm.submit, driver._persist

    def names():
        return sorted(j['name'] for j in S.jobs().values())
    with Gpu('gpu_dies', pool=(('gpuA', 3),)) as S:
        def persist(ps, h):
            if h['submissions']:
                raise KeyboardInterrupt
            return real_persist(ps, h)
        for epochs, there, then in (([E], [_pre('plan')], [_pre('plan')]),
                                    ((), [_pre('p1.18MHz'), _pre('plan')], [_pre(f'p1.{sb}') for sb in SBS] + [_pre('plan')])):
            with monkeypatch.context() as m:
                m.setattr(driver, '_persist', persist)
                with pytest.raises(KeyboardInterrupt):
                    S.tick(epochs)
            assert names() == there and S.hour(E)['submissions'] == [], names()
            S.tick()
            S.run_ready()
            assert names() == then, names()
        assert [len(S.calls(f'p1.{sb}')) for sb in SBS] == [1, 1, 1] and len(S.calls('plan')) == 1
    with Gpu('gpu_dies_later', pool=(('gpuA', 3),)) as S:
        S.tick([E])
        S.run_ready()

        def submit(cmd, **kw):
            if len(S.jobs()) == 3:
                raise KeyboardInterrupt
            return real_submit(cmd, **kw)
        with monkeypatch.context() as m:
            m.setattr(driver.slurm, 'submit', submit)
            with pytest.raises(KeyboardInterrupt):
                S.tick()
        assert [x['step'] for x in S.hour(E)['submissions']] == ['plan', 'p1.18MHz', 'p1.23MHz']
        S.tick()
        assert names() == [_pre(f'p1.{sb}') for sb in SBS] + [_pre('plan')]


def test_repeated_waits_raise_an_alarm_with_the_engine_s_reason():
    """Every third wait in a row of one stage, with the free memory that the engine step wrote; an end of another kind starts the count again;
    a second look at the same job counts nothing"""
    plan = {'p1.18MHz': ['wait', 'wait_memory', 'wait_memory', 'fail', 'wait', 'wait', 'done']}
    with Gpu('gpu_alarm', plan, pool=(('gpuA', 3),)) as S:
        S.tick([E])
        S.run_ready()                                                            # the plan
        said, reasons = [], []
        for n in range(7):
            S.tick()
            S.run_ready()
            reasons.append(S.stage('p1.18MHz').get('reason') or '')
            for _ in range(2 if n == 0 else 1):                                  # twice: no job is counted twice
                said += [(n + 1, l) for l in S.tick(dry=n == 0) if l.startswith('ALARM')]
            sent = S.hour(E)['front'].get('sent_away', {}).get('p1.18MHz', [])
            assert len(sent) == (0 if n == 0 else [1, 2, 3, 0, 1, 2, 0][n]), (n, sent)
        assert S.stage('p1.18MHz')['status'] == 'done' and 'the job\'s log says which' in reasons[0], reasons
        assert reasons[1].endswith(': a memory bank had less than 4 GiB free: 100.00, 3.90'), reasons
        assert [n for n, _ in said] == [3] and said[0][1].startswith(f'ALARM {E}: p1.18MHz was sent away 3 times in a row, last by gpuA: ') \
            and said[0][1].endswith('100.00, 3.90'), said


@pytest.mark.parametrize('cause', ['no free GPU', 'recorder', 'no answer', 'no cores'])
def test_waiting_is_not_failing(cause):
    """More waits than driver.RETRY allows failures, then the subband runs; its node is left alone in between"""
    busy = cause != 'no free GPU'
    plan = {} if busy else {'p1.18MHz': ['wait'] * 4 + ['done']}
    test = 'sleep 30' if cause == 'no answer' else 'echo night settings, wait; exit 1'
    ask = {'RECORDER_IDLE_CMD': test, 'RECORDER_ASK_S': 1 if cause in ('no answer', 'no cores') else 60}
    with Gpu('gpu_wait', plan, pool=(('gpuA', 3),), front=ask) as S:
        cores = "'echo 0-%d'" % max(os.cpu_count() - 2, 0)                       # a recorder holds cores of this node
        if busy:
            with open(S.cfg, 'a') as f:
                f.write(f"runner.FREE_CORES_CMD = {cores}\n")
        S.tick([E])
        S.run_ready()
        S.tick()
        if cause == 'no cores':                                                  # the list of the free cores does not answer
            with open(S.cfg, 'a') as f:
                f.write("runner.FREE_CORES_CMD = 'sleep 30'\n")
        for n in range(4):
            S.run_ready()
            rec = S.stage('p1.18MHz')
            assert (rec['status'], rec['attempt']) == ('waiting', 0), rec
            assert {'recorder': 'heavy work must wait on this recording node: night settings, wait', 'no free GPU': 'had no free '
                    'GPU or no turn to load raw data'}.get(cause, 'no answer within 1 s from sleep 30') in rec['reason'], rec
            assert not S.calls('p1.23MHz') if busy else S.stage('p1.23MHz')['status'] == 'done'      # nothing was started
            out = S.tick()
            assert S.where()[_pre('p1.18MHz')] == 'gpuA' and any('waited (' in l for l in out), out
        f = S.hour(E)['front']
        assert f['failures'] == {} and list(f['waited']) == ['gpuA'] and f['stages']['p1.18MHz'] == 'waiting', f
        if busy:
            with open(S.cfg, 'a') as f:
                f.write(f"front.RECORDER_IDLE_CMD = 'echo day; exit 0'\nrunner.FREE_CORES_CMD = {cores}\n")
        S.run_ready()
        rec = S.stage('p1.18MHz')
        assert (rec['status'], rec['attempt'], rec['previous_status']) == ('done', 1, 'waiting'), rec


def test_a_plan_that_cannot_read_the_raw_data_waits():
    """More waits than driver.RETRY allows failures, an ALARM after the third, then the plan is made in the same folder and the hour goes on"""
    with Gpu('gpu_unread', {'plan': ['unread'] * 4 + ['done']}, front={'SUBBANDS': SBS[:1]}) as S:
        said = S.tick([E])
        for _ in range(4):
            S.run_ready()
            rec = S.stage('plan')
            assert (rec['status'], rec['attempt'], rec['reason']) == ('waiting', 0, 'the raw data cannot be read (fake)'), rec
            said += S.tick()
        assert [l for l in said if l.startswith('ALARM')] == [l for l in said if 'plan was sent away 3 times in a row' in l] != [], said
        assert S.hour(E)['front']['failures'] == {} and not S.calls('p1.18MHz')
        S.run_ready()
        rec = S.stage('plan')
        assert (rec['status'], rec['attempt'], rec['planned']) == ('done', 1, ['18MHz']) and f'{os.sep}plan{os.sep}1{os.sep}' in rec['night'], rec
        S.tick()
        S.run_ready()
        assert S.stage('p1.18MHz')['status'] == 'done'


def test_a_busy_node_is_left_alone_for_a_while():
    from exopipe.phase3.config import CFG
    with Gpu('gpu_pause', {'p1.18MHz': ['wait', 'done']}, pool=(('gpuA', 1), ('gpuB', 1)),
             front={'GPU_PAUSE_S': 900, 'SUBBANDS': SBS[:2]}) as S:
        S.tick([E])
        S.run_ready()
        S.tick()
        assert S.where() == {_pre('p1.18MHz'): 'gpuA', _pre('p1.23MHz'): 'gpuB'}, S.where()
        S.run_ready()
        out = S.tick()
        assert S.where() == {_pre('p1.18MHz'): 'gpuB'}, (S.where(), out)          # the other node at once
        S.mark(next(j for j, v in S.jobs().items() if v['state'] == 'PENDING'), state='CANCELLED')
        CFG.site.NODE_POOLS = {'phase1_gpu': [('gpuA', 1)]}
        out = S.tick() + S.tick()
        assert S.where() == {} and any('gpuA was busy within the last 900 s' in l for l in out), out
        CFG.set('front.GPU_PAUSE_S', 0)
        S.tick()
        assert S.where() == {_pre('p1.18MHz'): 'gpuA'}, S.where()


def test_a_recorder_test_without_an_answer_is_an_error():
    with Gpu('gpu_noanswer', front={'RECORDER_IDLE_CMD': 'echo broken; exit 127'}) as S:
        with open(S.cfg, 'a') as f:
            f.write("runner.FREE_CORES_CMD = 'echo 0-%d'\n" % max(os.cpu_count() - 2, 0))
        S.tick([E])
        S.run_ready()
        S.tick()
        S.run_ready()
        rec = S.stage('p1.18MHz')
        assert rec['status'] == 'error' and 'ended with status 127: broken' in rec['reason'], rec
        assert S.stage('plan')['status'] == 'done' and not S.calls('p1.18MHz')      # the plan itself is no heavy work


@pytest.mark.parametrize('outcome,words', [
    ('fewer', "names ['23MHz', '27MHz']"), ('hollow', 'names no subband'), ('lie', 'exit 0, but'), ('fail', 'exit 1$')])
def test_a_plan_that_is_none_is_an_error(outcome, words):
    with Gpu('gpu_badplan', {'plan': [outcome, 'done']}) as S:
        S.tick([E])
        S.run_ready()
        rec = S.stage('plan')
        assert rec['status'] == 'error' and words in rec['reason'] + '$', rec
        S.tick()
        assert list(S.where()) == [_pre('plan')], S.where()                          # again, and no subband before it
        S.run_ready()
        assert S.stage('plan')['status'] == 'done' and '/plan/2/' in S.stage('plan')['night'], S.stage('plan')
        assert S.hour(E)['front']['failures'] == {'plan': 1}


def test_no_subband_runs_before_its_plan():
    """A job started by hand, or left from before a retry"""
    with Gpu('gpu_prereq') as S:
        S.tick([E])
        r = _cli('drive', 'front-stage', E, 'p1.18MHz', '--cores', 'none', '--config', S.cfg)
        assert r.returncode == 1 and 'not run: the plan of the hour is not made' in r.stdout, r.stdout + r.stderr
        assert S.calls() == []


TURNED = [{'index': 349, 'turn_deg': 7.6}]                                   # as a calibration record names it


def test_an_hour_waits_for_the_calibration_record_of_its_night():
    """It lets the hours behind it go; then the record's table goes into its spec, not one that somebody named"""
    from exopipe.phase3.core import front
    with Gpu('gpu_no_record') as S:
        os.rename(S.record(), S.cal + '/kept')
        assert front.calibration('07h', DATE) == (None, None, None)
        S.record(night='2026-01-04')                                             # another night's
        out = S.tick([E])
        why = f'no calibration record of its night that counts for it in {S.cal}'
        assert any(l.startswith(f'{E} waits: {why}') for l in out) and S.names() == [] and S.hour(E)['waiting_reason'] == why, out
        assert not any(' waits: ' in l for l in S.tick())                        # said once
        S.record(table=S.xy)
        out = S.tick()
        assert any(l.startswith(f'FRONT {E}') and f'(bandpass {S.xy}, calibration record {S.record(table=S.xy)}), ' in l for l in out), out
        assert S.spec()['phase1']['bp_table'] == S.xy and S.names() == [_pre('plan')]
    evening = f'20h_{DATE}'                                                      # it begins at 20:59 UTC: of the next date's night
    with Gpu('gpu_behind') as S:
        with open(S.allow_file, 'a') as f:
            f.write(f'20h {DATE}\n')
        out = S.tick([E, evening])
        assert any(l.startswith(f'{evening} waits: no calibration record of its night') for l in out), out
        assert any(l.startswith(f'FRONT {E}') for l in out) and S.names() == [_pre('plan')], out        # it did not wait behind the other
        S.record(night='2026-01-04')
        assert any(l.startswith(f'FRONT {evening}') for l in S.tick())


@pytest.mark.parametrize('change,words', [
    (dict(table=None, reason='no run passed'), 'names no table: no run passed'), (dict(valid_to='2026-01-03T05:00:00Z'), 'no record that holds for 60% of'),
    (dict(turned_antennas=None), 'no calibration run measured them'), (dict(format=3), 'cannot be used')])
def test_a_record_that_gives_the_hour_no_table_refuses_it_until_a_later_one_does(change, words):
    with Gpu('gpu_bad_record') as S:
        first = S.record(**change)
        out = S.tick([E])
        assert any(l.startswith(f'FRONT END {E}: refused: front end not started') and words in l for l in out) and S.names() == [], out
        if words == 'cannot be used':                                            # it blocks its night until somebody takes it away
            os.remove(first)
        later = S.record('_2')
        r = _cli('drive', 'retry', '--epochs', E, '--cores', 'none', '--config', S.cfg)
        assert r.returncode == 0, r.stdout + r.stderr
        S.tick()
        assert S.spec()['phase1']['cal_record'] == later and S.names() == [_pre('plan')]


def test_an_hour_waits_for_the_cross_talk_record_of_its_night(tmp_path):
    """Until the hour that is set; the folder goes into the plan's call, and files of another night are named with the plan"""
    from exopipe.phase3.config import CFG
    keys = {'CROSS_TALK_ROOT': str(tmp_path), 'CROSS_TALK_WITHOUT_OWN': 'none', 'CROSS_TALK_UNTIL_H': 1e6}      # the night is long past
    with Gpu('gpu_cross_talk', plan={'plan': ['done'], 'cross_talk': {SBS[1]: '2026-01-01', SBS[2]: 'none'}}, front=keys) as S:
        out = S.tick([E])
        assert any(l.startswith(f'{E} waits: no usable cross-talk record of its night: none in {tmp_path}/{DATE}') for l in out) and S.names() == [], out
        CFG.front.CROSS_TALK_UNTIL_H = 6.0
        S.tick()
        S.run_ready()
        call = S.calls('plan')[0]
        assert [_arg(call, a) for a in ('--cross_talk_root', '--cross_talk_without_own')] == [str(tmp_path), 'none'], call
        assert S.stage('plan')['reason'].endswith(f'cross-talk files not of this night: 2026-01-01 for {SBS[1]}, none for {SBS[2]}')
    evening = f'20h_{DATE}'                                                      # of the next night, whose recording is still to come
    keys['CROSS_TALK_ROOT'] = str(tmp_path / 'two')
    (tmp_path / 'two' / DATE).mkdir(parents=True)
    (tmp_path / 'two' / DATE / 'record.json').write_text(json.dumps({'night': DATE.replace('-', ''), 'subbands': []}))
    with Gpu('gpu_cross_talk_behind', front=keys) as S:
        with open(S.allow_file, 'a') as f:
            f.write(f'20h {DATE}\n')
        S.record(night='2026-01-04')
        out = S.tick([E, evening])
        assert any(l.startswith(f'{evening} waits: no usable cross-talk record of its night') for l in out), out
        assert any(l.startswith(f'FRONT {E}') for l in out) and S.names() == [_pre('plan')], out        # it did not wait behind the other
    with Gpu('gpu_no_cross_talk') as S:
        S.tick([E])
        S.run_ready()
        assert '--cross_talk_root' not in S.calls('plan')[0]['argv']


def test_no_folder_of_records_refuses_every_hour():
    for route in ('gpu', 'cpu'):
        with Gpu(f'gpu_no_folder_{route}', front={'CAL_RECORDS': '', 'PHASE1_ROUTE': route}) as S:
            out = S.tick([E])
            assert any(l.startswith(f'FRONT END {E}: refused') and 'front.CAL_RECORDS names no folder' in l for l in out), out


def test_an_hour_keeps_its_record_once_phase_1_has_made_something():
    """Before that a retry takes the record that counts now"""
    with Gpu('gpu_record_kept', {f'p1.{sb}': ['refuse', 'done'] for sb in SBS}) as S:
        def again():
            r = _cli('drive', 'retry', '--epochs', E, '--cores', 'none', '--config', S.cfg)
            assert r.returncode == 0, r.stdout + r.stderr
            out = S.tick()
            S.run_ready()
            S.tick()
            S.run_ready()
            S.tick()
            return out
        S.tick([E])
        S.run_ready()
        S.tick()
        S.run_ready()
        S.tick()
        assert S.hour(E)['outcome'] == 'refused'                                 # every subband was
        label, second = S.spec()['run_label'], S.record('_2', table=S.xy)
        S.set_plan({'p1.27MHz': ['refuse']})
        out = again()
        assert any('Phase 1 made nothing with the bandpass table' in l for l in out), out
        sp = S.spec()
        assert (sp['phase1']['cal_record'], sp['phase1']['bp_table']) == (second, S.xy) and sp['run_label'] != label
        assert [S.stage(f'p1.{sb}')['status'] for sb in SBS] == ['done', 'done', 'refused'], sp
        S.record('_3')
        S.set_plan({'wb': ['fail']})
        S.through(4)
        out = again()
        assert S.spec() == sp and _arg(S.calls('plan')[-1], '--cal_record') == second, out


def test_a_table_is_not_named_by_hand_on_the_gpu_route():
    with Gpu('gpu_named') as S:
        for action in ('add', 'retry'):
            r = _cli('drive', action, '--epochs', E, '--bp-table', S.bp, '--cores', 'none', '--config', S.cfg)
            assert r.returncode != 0 and 'the calibration record of the night names the table' in r.stderr, r.stdout + r.stderr


def test_nothing_planned_ends_the_hour_and_a_retry_plans_again():
    with Gpu('gpu_refused', {'plan': ['refuse', 'done']}) as S:
        S.record(turned_antennas=TURNED)                                         # the GPU route leaves it out of Stokes V
        S.tick([E])
        S.run_ready()
        out = S.tick()
        why = 'the plan step refused the hour: 18MHz, 23MHz, 27MHz refused: the table has no solutions (fake)'
        assert any(l.startswith(f'FRONT END {E}: refused: {why}') for l in out), out
        assert S.names() == [_pre('plan')], S.names()
        S.tick()
        r = _cli('drive', 'retry', '--epochs', E, '--cores', 'none', '--config', S.cfg)
        assert r.returncode == 0, r.stdout + r.stderr
        S.tick()
        S.run_ready()
        S.tick()
        assert sorted(S.where()) == [_pre(f'p1.{sb}') for sb in SBS], S.where()


def test_a_retry_of_one_subband_plans_the_hour_again():
    """What is done stays; the failed subband takes the new plan"""
    with Gpu('gpu_retry', {'p1.27MHz': ['fail', 'fail', 'done']}) as S:
        S.tick([E])
        for _ in range(3):
            S.run_ready()
            out = S.tick()
        assert any(l.startswith(f'FRONT END {E}: failed: Phase 1 given up: p1.27MHz') for l in out), out
        S.tick()
        r = _cli('drive', 'retry', '--epochs', E, '--cores', 'none', '--config', S.cfg)
        assert r.returncode == 0, r.stdout + r.stderr
        out = S.tick()
        assert any(l.startswith(f'RETRY {E}') and 'plan, p1.27MHz, wb, p2, p2out run again' in l for l in out), out
        assert list(S.where()) == [_pre('plan')], S.where()
        S.run_ready()
        S.tick()
        S.run_ready()
        assert S.stage('p1.27MHz')['status'] == 'done' and len(S.calls('p1.18MHz')) == 1
        nights = [_arg(c, '--night') for c in S.calls('p1.27MHz')]
        assert nights[0] == nights[1] != nights[2] == S.stage('plan')['night'], nights


@pytest.mark.parametrize('change,words', [
    ({'pool': ()}, "names no node for it (NODE_POOLS['phase1_gpu'])"),
    ({'cards': {'gpuA': {0: '00000000:01:00.0', 1: '00000000:21:00.0'}}}, 'names no GPU (GPU_PCI_BUS) of gpuB, in its pool phase1_gpu'),
    ({'cards': {h: {1: '00000000:21:00.0'} for h in ('gpuA', 'gpuB')}}, '2 jobs at a time on gpuA in its pool phase1_gpu, but names 1 GPU(s)'),
    ({'locks': {'gpuA': {0: ['/a'], 1: ['/b']}}}, 'names no lock (GPU_LOCKS) of GPU 0 of gpuB, in its pool phase1_gpu'),
    ({'locks': {'gpuA': {0: ['/a']}, 'gpuB': ['/c']}}, 'names no lock (GPU_LOCKS) of GPU 1 of gpuA, in its pool phase1_gpu'),
    ({'front': {'ENGINE_FLAGS': ()}}, 'front.ENGINE_FLAGS names no engine'),
    ({'front': {'PHASE1_ROUTE': 'tpu'}}, "front.PHASE1_ROUTE = 'tpu' is none of")], ids=['pool', 'cards', 'jobs', 'locks', 'lock', 'engine', 'route'])
def test_refused_at_the_start(change, words):
    with Gpu('gpu_gates', **change) as S:
        out = S.tick([E])
        assert any(l.startswith(f'FRONT END {E}: refused: front end not started') and words in l for l in out), out
        assert S.names() == []


def test_the_cpu_route_makes_no_hour_of_a_night_with_turned_antennas():
    """It cannot leave them out of Stokes V; nor one of which the calibration does not say"""
    for change, words in ((dict(turned_antennas=TURNED), 'cannot leave the turned antennas 349'),
                          (dict(turned_antennas=None), 'no calibration run measured them'), (None, 'no calibration record of its night')):
        with Gpu('gpu_cpu_turned', front={'PHASE1_ROUTE': 'cpu'}) as S:
            os.remove(S.record()) if change is None else S.record(**change)
            out = S.tick([E])
            assert any(l.startswith(f'FRONT END {E}: refused') and words in l for l in out), out
            assert S.names() == []
    with Gpu('gpu_cpu_before', plan={f'p1.{sb}': ['refuse', 'done'] for sb in SBS}, front={'PHASE1_ROUTE': 'cpu'}) as S:
        S.tick([E])
        S.run_ready()
        S.tick()
        assert S.hour(E)['outcome'] == 'refused' and S.spec()['phase1']['cal_record'] is None
        S.record('_2', turned_antennas=TURNED)                                   # found since the hour's first start
        r = _cli('drive', 'retry', '--epochs', E, '--cores', 'none', '--config', S.cfg)
        assert r.returncode == 0, r.stdout + r.stderr
        out, before = S.tick(), len(S.calls('p1.18MHz'))
        assert any('front end not resumed' in l and 'cannot leave the turned antennas 349' in l for l in out), out
        S.run_ready()
        assert len(S.calls('p1.18MHz')) == before == 1
    with Gpu('gpu_cpu_external', front={'PHASE1_ROUTE': 'cpu'}) as S:            # its Phase 1 exists: not refused in the window
        from test_drive_front import _external_run
        ext = os.path.join(S.d, 'orca_p1')
        _external_run(ext, 'Run_20260104_000000')
        r = _cli('drive', 'add', '--epochs', E, '--phase1-root', ext, '--cores', 'none', '--config', S.cfg)
        assert r.returncode == 0, r.stdout + r.stderr
        S.tick()
        assert S.hour(E)['state'] == 'front' and S.names() == [_pre('wb')], (S.hour(E), S.names())


def test_an_hour_waits_for_room_on_the_phase1_disk():
    """Room for one hour: the second waits, uncounted, until the subbands of the first have ended; and the CPU route does not ask"""
    import shutil
    from exopipe.phase3.config import CFG
    with Gpu('gpu_room', {'p1.27MHz': ['fail', 'done']}, WINDOW_HOURS={'night': 2, 'backlog': 2}) as S:
        CFG.set('front.ENGINE_SUBBAND_BYTES', shutil.disk_usage(S.d).free * 0.27)        # three subbands fit, four do not
        out = S.tick([E, E2])
        first, second = (E, E2) if S.hour(E)['state'] == 'front' else (E2, E)
        assert S.names() == [_pre('plan', first)] and S.hour(second)['state'] == 'waiting', (S.names(), out)
        assert 'SPACE-LOCAL' in S.hour(second)['waiting_reason'] and any(l.startswith(f'{second} waits: no room for its Phase 1') for l in out), out
        assert not S.hour(second).get('front')
        S.run_ready()
        S.tick()
        S.run_ready()                                                            # 27 MHz fails: its room is still booked
        S.tick()
        assert S.stage('p1.27MHz', first)['status'] == 'error' and S.hour(second)['state'] == 'waiting'
        S.run_ready()
        S.tick()
        assert S.stage('p1.27MHz', first)['status'] == 'done'
        S.tick()
        assert S.hour(second)['state'] == 'front' and _pre('plan', second) in S.names('PENDING'), S.names()
    with Gpu('gpu_room_cpu', front={'PHASE1_ROUTE': 'cpu', 'ENGINE_SUBBAND_BYTES': 1e18}) as S:
        S.tick([E])
        assert S.hour(E)['state'] == 'front'
    with Gpu('gpu_room_external', front={'ENGINE_SUBBAND_BYTES': 1e18}) as S:                 # its Phase 1 exists: nothing to write
        from test_drive_front import _external_run
        ext = os.path.join(S.d, 'orca_p1')
        _external_run(ext, 'Run_20260104_000000')
        r = _cli('drive', 'add', '--epochs', E, '--phase1-root', ext, '--cores', 'none', '--config', S.cfg)
        assert r.returncode == 0, r.stdout + r.stderr
        S.tick()
        assert S.hour(E)['state'] == 'front' and S.names() == [_pre('wb')], (S.hour(E), S.names())


def test_the_route_is_the_one_of_the_first_start():
    """An hour keeps its route when the setting changes; an hour that enters at the wideband step has none"""
    from exopipe.phase3.config import CFG
    from exopipe.phase3.core import front
    with Gpu('gpu_route') as S:
        S.tick([E])
        CFG.set('front.PHASE1_ROUTE', 'cpu')
        S.run_ready()
        S.tick()
        assert set(S.where().values()) == {'gpuA', 'gpuB'}
        assert front.stage_keys(dict(S.spec(), entry='wideband')) == ['wb', 'p2', 'p2out']
        CFG.set('front.PHASE1_ROUTE', 'gpu')
        h = {'epoch': E2, 'phase1_root': S.p1}
        spec = front.new_spec(h, front.roots(), SBS, 'wideband', 'Run_X', '', False)
        assert spec['route'] == 'cpu' and spec['plan'] is None and spec['phase1'] is None


def test_a_dry_run_shows_the_nodes_and_submits_nothing():
    with Gpu('gpu_dry') as S:
        S.tick([E])
        S.run_ready()
        out = S.tick(dry=True)
        lines = [l for l in out if '--nodelist=' in l]
        assert [l.split('--nodelist=')[1].split()[0] for l in lines] == ['gpuA', 'gpuB', 'gpuA'], out
        assert S.where() == {} and json.load(open(S.state))


if __name__ == '__main__':
    sys.exit(pytest.main([os.path.abspath(__file__), '-q']))
