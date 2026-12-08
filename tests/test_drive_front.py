#!/usr/bin/env python3
"""Tests of the driver's per-hour front end (exopipe/phase3/core/front.py): v2 Phase 1 per subband, the wideband step and
Phase 2 --defer_email as stage jobs before the hour's Phase 3 chain. Data-free: the fake Slurm of tests/test_drive.py
(tests/fake_slurm.py), its fake chain step (tests/drive_fake_step.py), and a fake Phase 1 / wideband / Phase 2
(tests/front_fake_phase.py: records only, outcomes from a plan). Every Slurm job runs the real
`python -m exopipe.phase3 drive front-stage|stage|finally` in its own process.
    TMPDIR=/fast/gh/claude_tmp /opt/devel/pipeline/envs/py38_orca_nkosogor/bin/python3 tests/test_drive_front.py
Checked:
 1. an hour end to end: one job per subband (singleton, no node pinned, the tier's partition, front.RESOURCES), all at once;
    the wideband step after every subband ended; Phase 2 --defer_email after the wideband step; the roots of the one rule
    (front.roots: the test roots in the window; paths.RAW_ROOT) passed to every program, Phase 2 reading Phase 1 where Phase 1
    wrote it; a refused subband recorded (REFUSED.json) and the hour going on; then the hour's Phase 3 chain, reading the
    hour's roots (--set paths.PHASE1_ROOT / PHASE2_ROOT), to its end; a stage job run again does nothing (requeue-safe);
 2. every subband refused: the hour ends 'refused' (no wideband step, no Phase 2, no chain); `drive retry` runs every stage
    again and the hour then reaches its chain;
 3. a stage that fails is resubmitted and its failure counted; an exit 0 without this attempt's records is an error (the
    content decides); after driver.RETRY failures the hour ends 'failed' once no front job is live; `drive retry` reruns only
    the stages not done (and the later ones);
 4. the gates refuse at the first start: no calibration tables (front.BP_TABLE), a test root under a production root (refactor
    window), an unknown subband; nothing is submitted;
 5. one root: discovery reads front.roots()['phase2'] (where the front end's Phase 2 writes), not the production root, in the
    refactor window; a discovered hour's chain reads its roots; a front-end hour is not discovered a second time;
 6. a wideband step refused (exit 3) ends the hour 'refused'; a wideband record not naming the refused subbands is an error;
    a killed stage (a 'running' record with no live job) is counted and resubmitted;
 7. the dry run prints the front end's sbatch lines and writes nothing; front.ENABLED False leaves the driver as before.
"""
import json
import os
import subprocess
import sys
import time

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, 'tests'))
from test_drive import CHAIN3, PY, Scenario, _cli  # noqa: E402

FAKE_PHASE = os.path.join(REPO, 'tests', 'front_fake_phase.py')
E = '07h_2026-01-03'
SBS = ('18MHz', '23MHz', '27MHz')


class Front(Scenario):
    """test_drive's Scenario with the front end enabled: fake programs, three subbands, test roots under the scratch
    directory, calibration tables that exist, and a plan for the fake (FRONT_FAKE_PLAN)."""

    def __init__(self, name, plan=None, front=None, paths=None, **drv):
        super().__init__(name, CHAIN3, **drv)
        self.plan, self.front, self.paths = plan or {}, front or {}, paths or {}

    def __enter__(self):
        super().__enter__()
        from exopipe.phase3.config import CFG
        self.p1 = os.path.join(self.d, 'test_p1')
        self.p2 = os.path.join(self.d, 'test_p2')
        self.raw = os.path.join(self.d, 'raw')
        for t in ('bp.bcal', 'xy.Xf'):
            open(os.path.join(self.d, t), 'w').close()
        fr = dict(ENABLED=True, SUBBANDS=SBS, BP_TABLE=os.path.join(self.d, 'bp.bcal'),
                  XY_TABLE=os.path.join(self.d, 'xy.Xf'), PHASE1_PROGRAM=(FAKE_PHASE, 'phase1'),
                  WIDEBAND_PROGRAM=(FAKE_PHASE, 'wideband'), PHASE2_PROGRAM=(FAKE_PHASE, 'phase2'),
                  PHASE1_FLAGS=('--hot_baselines',),
                  RESOURCES={k: {'cpus': 2, 'mem': '1G', 'time': '00:05:00'} for k in ('phase1', 'wideband', 'phase2')})
        fr.update(self.front)
        pa = dict(PHASE1_TEST_ROOT=self.p1, PHASE2_TEST_ROOT=self.p2, RAW_ROOT=self.raw)
        pa.update(self.paths)
        lines = [f'front.{k} = {v!r}' for k, v in fr.items()] + [f'paths.{k} = {v!r}' for k, v in pa.items()]
        with open(self.cfg, 'a') as f:
            f.write('\n'.join(lines) + '\n')
        CFG.apply_override_file(self.cfg)
        self.plan_path = os.path.join(self.d, 'plan.json')
        self.set_plan(self.plan)
        os.environ['FRONT_FAKE_PLAN'] = self.plan_path
        return self

    def set_plan(self, plan):
        with open(self.plan_path, 'w') as f:
            json.dump(plan, f)

    def calls(self, stage=None):
        p = os.path.join(self.d, 'calls.jsonl')
        out = [json.loads(l) for l in open(p)] if os.path.exists(p) else []
        return [c for c in out if stage is None or c['stage'] == stage]

    def names(self, state=None):
        return sorted(j['name'] for j in self.jobs().values() if state is None or j['state'] == state)

    def stage(self, key, epoch=E):
        from exopipe.phase3.core import front
        return front.stage_record(epoch, key)

    def spec(self, epoch=E):
        from exopipe.phase3.core import front
        return json.load(open(front.spec_path(epoch)))


def _pre(stage, epoch=E):
    return f'exo3_{epoch}.{stage}'


def test_hour_end_to_end_partial_refusal():
    from exopipe.phase3.core import driver, front, runner
    with Front('front_e2e', plan={'p1.23MHz': ['refuse']}, WINDOW_HOURS={'night': 2, 'backlog': 2}) as S:
        out = S.tick([E])
        h = driver.load_hours()[E]
        assert h['state'] == 'front' and h['job'] is None and h['front']['subbands'] == list(SBS), h
        assert any(l.startswith(f'FRONT {E}') for l in out), out
        sp = S.spec()
        assert sp['roots'] == {'phase1': S.p1, 'phase2': S.p2, 'raw': S.raw}, sp['roots']
        assert sp['run_label'].startswith('Run_') and sp['lst'] == '07h' and sp['date'] == '2026-01-03'
        jobs = S.jobs()
        assert sorted(j['name'] for j in jobs.values()) == [_pre(f'p1.{sb}') for sb in SBS], jobs
        for j in jobs.values():
            o = j['opts']
            assert j['singleton'] and j['afterok'] == [] and 'nodelist' not in o, j
            assert o['partition'] == 'backp' and o['cpus-per-task'] == '2' and o['mem'] == '1G' and o['time'] == '00:05:00'
            assert ' drive front-stage ' in j['cmd'] and '--cores none' in j['cmd'] and f'srun --ntasks=1' in j['cmd'], j['cmd']
            assert o['output'] == front.log_path(E, j['name'].split('.', 1)[1]), o
        assert [x['kind'] for x in h['submissions']] == ['front'] * 3
        # the subband jobs: two done, 23 MHz refused (exit 2 of its job)
        res = S.run_ready()
        assert sorted((r[1], r[2]) for r in res) == [(_pre('p1.18MHz'), 'COMPLETED'), (_pre('p1.23MHz'), 'FAILED'),
                                                     (_pre('p1.27MHz'), 'COMPLETED')], res
        r18, r23 = S.stage('p1.18MHz'), S.stage('p1.23MHz')
        assert r18['status'] == 'done' and r18['rc'] == 0 and r18['attempt'] == 1 and r18['slurm_job'], r18
        assert r18['subband_dir'] == os.path.join(S.p1, '07h', '2026-01-03', sp['run_label'], '18MHz'), r18
        assert r23['status'] == 'refused' and r23['rc'] == 3 and 'antenna lookup failed (fake)' in r23['reason'], r23
        c18 = S.calls('p1.18MHz')[0]
        assert c18['roots'] == {'phase1': S.p1, 'phase2': S.p2, 'raw': S.raw}, c18
        a = c18['argv']
        assert a[:1] == ['phase1'] and a[a.index('--subband') + 1] == '18MHz' and a[a.index('--lst_label') + 1] == '07h'
        assert a[a.index('--hour_date') + 1] == '2026-01-03' and a[a.index('--run_label') + 1] == sp['run_label']
        assert a[a.index('--bp_table') + 1] == os.path.join(S.d, 'bp.bcal') and '--hot_baselines' in a, a
        assert c18['casalog'] == os.path.join(r18['subband_dir'], 'logs', 'casa_pipeline_init.log'), c18
        assert c18['pythonpath0'] == os.path.join(REPO, 'tests'), c18      # the program's directory first, as Phase 1's wrap
        # the wideband step, after every subband ended
        out = S.tick()
        assert S.names('PENDING') == [_pre('wb')], S.names()
        S.run_ready()
        wb = S.stage('wb')
        assert wb['status'] == 'done', wb
        assert S.calls('wb')[0]['argv'] == ['wideband', '--run_dir', os.path.join(S.p1, '07h', '2026-01-03',
                                                                                    sp['run_label'])]
        # Phase 2 --defer_email, reading Phase 1 where Phase 1 wrote it
        S.tick()
        assert S.names('PENDING') == [_pre('p2')], S.names()
        S.run_ready()
        p2 = S.stage('p2')
        assert p2['status'] == 'done' and p2['run_dir'].startswith(os.path.join(S.p2, '07h', '2026-01-03', 'Science_')), p2
        c2 = S.calls('p2')[0]
        assert '--defer_email' in c2['argv'] and c2['argv'][c2['argv'].index('--phase1_wait_max') + 1] == '0', c2
        assert json.load(open(os.path.join(p2['run_dir'], 'QA', 'email_deferred.json')))['phase1_runs'] == \
            [os.path.join(S.p1, '07h', '2026-01-03', sp['run_label'])]
        # the front end is done: the hour starts its Phase 3 chain in the same pass, reading the hour's roots
        out = S.tick()
        assert any(l.startswith(f'FRONT DONE {E}') for l in out) and any(l.startswith(f'START {E}') for l in out), out
        h = driver.load_hours()[E]
        assert h['state'] == 'active' and h['front']['outcome'] == 'done' and h['phase2_run'] == p2['run_dir'], h
        assert h['front']['refused'] == {'23MHz': r23['reason']}, h['front']
        j = runner.load_job(h['job'])
        fa = j['forward_argv']
        assert f'paths.PHASE1_ROOT={S.p1}' in fa and f'paths.PHASE2_ROOT={S.p2}' in fa and '--resume' in fa, fa
        assert front.chain_forward(h) == ['--set', f'paths.PHASE1_ROOT={S.p1}', '--set', f'paths.PHASE2_ROOT={S.p2}']
        res = S.run_ready()
        assert [r[2] for r in res] == ['COMPLETED'] * 3, res
        S.tick()
        S.run_ready()
        out = S.tick()
        assert any(l.startswith(f'FINISH {E}: done') for l in out), out
        f = S.hour(E)
        assert f['state'] == 'finished' and len([x for x in f['submissions'] if x['kind'] == 'front']) == 5, f
        assert all(x['acct'] for x in f['submissions']), f['submissions']
        # a front stage job run again does nothing (requeue-safe); `drive status` shows the front end
        n = len(S.calls())
        r = _cli('drive', 'front-stage', E, 'p1.18MHz', '--cores', 'none', '--config', S.cfg)
        assert r.returncode == 0 and 'already done' in r.stdout and len(S.calls()) == n, r.stdout + r.stderr
        r = _cli('drive', 'front-stage', E, 'p1.23MHz', '--cores', 'none', '--config', S.cfg)
        assert r.returncode == 2 and 'already refused' in r.stdout, r.stdout + r.stderr
        r = _cli('drive', 'status', '--all', '--cores', 'none', '--config', S.cfg, env={'FAKE_SLURM_STATE': S.state})
        assert r.returncode == 0 and 'front done: Phase 1 2/3 done, 1 refused; wideband done; Phase 2 done' in r.stdout, \
            r.stdout + r.stderr
    print('  1 an hour end to end (partial refusal, roots, chain): ok')


def test_all_refused_then_retry():
    from exopipe.phase3.core import driver
    plan = {f'p1.{sb}': ['refuse', 'done'] for sb in SBS}
    with Front('front_allref', plan=plan) as S:
        S.tick([E])
        S.run_ready()
        out = S.tick()
        assert any(l.startswith(f'FRONT END {E}: refused: Phase 1 refused every subband (3)') for l in out), out
        assert S.names() == sorted(_pre(f'p1.{sb}') for sb in SBS), S.names()      # no wideband step, no Phase 2
        f = S.hour(E)
        assert f['outcome'] == 'refused' and f['job'] is None and f['state'] in ('accounting', 'finished'), f
        S.tick()
        f = S.hour(E)
        assert f['state'] == 'finished' and E not in driver.load_hours(), f
        assert S.calls('wb') == [] and S.calls('p2') == []
        # drive retry: every stage runs again (the plan now completes them), then the chain
        r = _cli('drive', 'retry', '--epochs', E, '--cores', 'none', '--config', S.cfg)
        assert r.returncode == 0, r.stdout + r.stderr
        out = S.tick()
        assert any(l.startswith(f'RETRY {E}') and 'p1.18MHz, p1.23MHz, p1.27MHz, wb, p2 run again' in l for l in out), out
        assert S.stage('p1.18MHz')['status'] in ('queued', 'running'), S.stage('p1.18MHz')
        h = driver.load_hours()[E]
        assert h['state'] == 'front' and h['outcome'] is None, h
        S.run_ready()
        r18 = S.stage('p1.18MHz')
        assert r18['status'] == 'done' and r18['attempt'] == 2 and r18['previous_status'] == 'refused', r18
        S.tick()
        S.run_ready()
        S.tick()
        S.run_ready()
        out = S.tick()
        assert any(l.startswith(f'START {E}') for l in out), out
        assert driver.load_hours()[E]['state'] == 'active'
    print('  2 every subband refused; drive retry: ok')


def test_fail_resubmit_content_and_retry_limit():
    from exopipe.phase3.core import driver
    plan = {'p1.18MHz': ['fail', 'done'], 'p1.23MHz': ['fail'], 'p1.27MHz': ['hollow', 'done']}
    with Front('front_fail', plan=plan, RETRY=1) as S:
        S.tick([E])
        S.run_ready()
        r27 = S.stage('p1.27MHz')
        assert r27['status'] == 'error' and r27['rc'] == 0 and 'holds no completed attempt' in r27['reason'], r27
        assert S.stage('p1.18MHz')['status'] == 'error' and S.stage('p1.18MHz')['rc'] == 1
        out = S.tick()
        subs = [l for l in out if l.startswith(f'SUBMIT {E} front stage')]
        assert len(subs) == 3 and all('resubmission 1 of 1' in l for l in subs), out
        h = driver.load_hours()[E]
        assert h['front']['failures'] == {'p1.18MHz': 1, 'p1.23MHz': 1, 'p1.27MHz': 1}, h['front']
        S.tick()                                                   # the same attempts are not counted twice
        assert driver.load_hours()[E]['front']['failures'] == {'p1.18MHz': 1, 'p1.23MHz': 1, 'p1.27MHz': 1}
        S.run_ready()
        assert S.stage('p1.18MHz')['status'] == 'done' and S.stage('p1.27MHz')['status'] == 'done'
        out = S.tick()
        assert any(l.startswith(f'FRONT END {E}: failed: Phase 1 given up: p1.23MHz') for l in out), out
        f = S.hour(E)
        assert f['outcome'] == 'failed' and f['front']['given_up'].keys() == {'p1.23MHz'}, f
        assert S.calls('wb') == [], S.calls('wb')
        # drive retry: only the stage not done (and the later ones) runs again
        S.set_plan({'p1.23MHz': ['fail', 'fail', 'done']})
        S.tick()
        r = _cli('drive', 'retry', '--epochs', E, '--cores', 'none', '--config', S.cfg)
        assert r.returncode == 0, r.stdout + r.stderr
        out = S.tick()
        assert any('front stages p1.23MHz, wb, p2 run again' in l for l in out), out
        n18, n27 = len(S.calls('p1.18MHz')), len(S.calls('p1.27MHz'))
        S.run_ready()
        S.tick()
        S.run_ready()
        S.tick()
        S.run_ready()
        out = S.tick()
        assert any(l.startswith(f'FRONT DONE {E}') for l in out), out
        assert (len(S.calls('p1.18MHz')), len(S.calls('p1.27MHz'))) == (n18, n27)
        assert S.stage('p1.23MHz')['attempt'] == 3 and S.stage('p1.23MHz')['status'] == 'done'
    print('  3 resubmission, content test, retry limit, drive retry: ok')


def test_gates_refuse_at_first_start():
    from exopipe.phase3.core import driver
    cases = [('notables', {'BP_TABLE': None}, {}, 'front.BP_TABLE is not set'),
             ('prodroot', {}, {'PHASE1_TEST_ROOT': '/lustre/pipeline/exopipe/phase1/v2test'},
              'the phase1 root /lustre/pipeline/exopipe/phase1/v2test is or overlaps the production root '
              '/lustre/pipeline/exopipe/phase1'),
             ('holds', {}, {'PHASE2_TEST_ROOT': '/lustre/gh/main'}, 'overlaps the production root /lustre/gh/main/phase3'),
             ('badsb', {'SUBBANDS': ('13MHz', '18MHz')}, {}, "front.SUBBANDS: ['13MHz'] not among")]
    for name, fr, pa, want in cases:
        with Front(f'front_gate_{name}', front=fr, paths=pa) as S:
            out = S.tick([E])
            assert any(l.startswith(f'FRONT END {E}: refused: front end not started: ') and want in l for l in out), out
            assert S.jobs() == {} and S.calls() == [], S.jobs()
            f = S.hour(E)
            assert f['state'] == 'finished' and f['outcome'] == 'refused' and f['front']['refused_at_start'], f
            assert not os.path.exists(os.path.join(driver.root(), 'front', E, 'spec.json'))
    print('  4 gates at the first start: ok')


def test_one_root_for_discovery():
    from exopipe.phase3.config import CFG
    from exopipe.phase3.core import driver, front
    with Front('front_disc', FIRST_NIGHT='2026-01-01') as S:
        prod = os.path.join(S.d, 'prod_p2')
        CFG.set('paths.PHASE2_ROOT', prod)
        assert front.roots() == {'phase1': S.p1, 'phase2': S.p2, 'raw': S.raw}, front.roots()

        def run(root, lst, date):
            d = os.path.join(root, lst, date, 'Science_20260104_000000', 'QA')
            os.makedirs(d)
            json.dump({'lst': lst, 'date': date}, open(os.path.join(d, 'email_deferred.json'), 'w'))
        run(S.p2, '08h', '2026-01-03')                 # v2 Phase 2 in the test root: discovered
        run(prod, '09h', '2026-01-03')                 # the production root: not read in the refactor window
        out = S.tick([E])
        hrs = driver.load_hours()
        assert sorted(hrs) == [E, '08h_2026-01-03'], hrs
        d = hrs['08h_2026-01-03']
        assert d['source'] == 'discovered' and 'front' not in d and d['roots'] == {'phase1': S.p1, 'phase2': S.p2}, d
        assert d['state'] == 'active' and hrs[E]['state'] == 'front', hrs
        fa = __import__('exopipe.phase3.core.runner', fromlist=['x']).load_job(d['job'])['forward_argv']
        assert f'paths.PHASE2_ROOT={S.p2}' in fa and f'paths.PHASE1_ROOT={S.p1}' in fa, fa
        # the front-end hour's Phase 2 lands in the same root; it is not discovered a second time
        for _ in range(3):
            S.run_ready()
            S.tick()
        hrs = driver.load_hours()
        assert hrs[E]['source'] == 'tick' and hrs[E]['front']['outcome'] == 'done', hrs[E]
        assert set(hrs) | driver.finished_epochs() == {E, '08h_2026-01-03'}, (hrs, driver.finished_epochs())
        assert driver.phase2_ready('07h', '2026-01-03')[0]
    print('  5 one root: discovery reads the front end\'s Phase 2 root: ok')


def test_wideband_refusal_and_record_and_killed_stage():
    from exopipe.phase3.core import driver, front
    with Front('front_wbref', plan={'wb': ['refuse']}) as S:
        S.tick([E])
        S.run_ready()
        S.tick()
        S.run_ready()
        out = S.tick()
        assert any(l.startswith(f'FRONT END {E}: refused: the wideband step refused the hour') for l in out), out
        assert S.calls('p2') == [] and S.hour(E)['outcome'] == 'refused'
    # a wideband record that does not name the refused subband: an error (the fake's 'done' names it; edit it away)
    with Front('front_wbrec', plan={'p1.23MHz': ['refuse']}) as S:
        S.tick([E])
        S.run_ready()
        sp = S.spec()
        os.remove(os.path.join(S.p1, '07h', '2026-01-03', sp['run_label'], '23MHz', 'REFUSED.json'))
        S.tick()
        S.run_ready()
        wb = S.stage('wb')
        assert wb['status'] == 'error' and "names none refused, the subband stages ['23MHz']" in wb['reason'], wb
    # a killed stage: its record says 'running' and no job of it is live -> counted and resubmitted
    with Front('front_kill', RETRY=2) as S:
        S.tick([E])
        jid = [j['id'] for j in S.jobs().values() if j['name'] == _pre('p1.18MHz')][0]
        from exopipe.phase3.core.record import atomic_write_json
        os.makedirs(front.hour_dir(E), exist_ok=True)
        atomic_write_json(front.stage_path(E, 'p1.18MHz'), {'stage': 'p1.18MHz', 'status': 'running', 'attempt': 1,
                                                            'slurm_job': jid, 'started': '2026-01-03T07:00:00Z'})
        subprocess.run([PY, os.path.join(REPO, 'tests', 'fake_slurm.py'), 'scancel', jid], check=True,
                       env=dict(os.environ, FAKE_SLURM_STATE=S.state))
        out = S.tick()
        assert any(l.startswith(f'SUBMIT {E} front stage p1.18MHz') and 'without recording an end (killed)' in l
                   and 'resubmission 1 of 2' in l for l in out), out
        assert driver.load_hours()[E]['front']['failures'] == {'p1.18MHz': 1}
    print('  6 wideband refusal, wideband record check, killed stage: ok')


def test_dry_run_and_disabled():
    from exopipe.phase3.core import driver
    with Front('front_dry') as S:
        out = S.tick([E], dry=True)
        assert any(l.startswith(f'DRY-RUN FRONT {E}') for l in out), out
        sb = [l for l in out if 'sbatch' in l and f'--job-name={_pre("p1.18MHz")}' in l]
        assert len(sb) == 1 and '--dependency=singleton' in sb[0] and '--nodelist' not in sb[0], out
        assert S.jobs() == {} and not os.path.exists(os.path.join(driver.root(), 'front')), S.jobs()
        assert driver.load_hours() == {}
    with Front('front_off', front={'ENABLED': False}) as S:
        S.tick([E])
        h = driver.load_hours()[E]
        assert h['state'] == 'active' and 'front' not in h and h['job'], h
        assert S.names() == sorted(f'exo3_{E}.s{k}' for k in range(3)), S.names()
    print('  7 dry run; front end disabled: ok')


def main():
    t0 = time.time()
    test_hour_end_to_end_partial_refusal()
    test_all_refused_then_retry()
    test_fail_resubmit_content_and_retry_limit()
    test_gates_refuse_at_first_start()
    test_one_root_for_discovery()
    test_wideband_refusal_and_record_and_killed_stage()
    test_dry_run_and_disabled()
    print(f'test_drive_front: PASS ({time.time() - t0:.0f} s)')


if __name__ == '__main__':
    main()
