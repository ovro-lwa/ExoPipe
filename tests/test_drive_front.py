#!/usr/bin/env python3
"""Tests of the driver's per-hour front end (exopipe/phase3/core/front.py): v2 Phase 1 per subband, the wideband step, Phase 2
--defer_email on /fast and its copy-out as stage jobs before the hour's Phase 3 chain. Data-free: the fake Slurm of
tests/test_drive.py (tests/fake_slurm.py), its fake chain step (tests/drive_fake_step.py), and a fake Phase 1 / wideband /
Phase 2 / calibration check (tests/front_fake_phase.py: records only, outcomes from a plan). Every Slurm job runs the real
`python -m exopipe.phase3 drive front-stage|stage|finally` in its own process.
    TMPDIR=/fast/gh/claude_tmp /opt/devel/pipeline/envs/py38_orca_nkosogor/bin/python3 tests/test_drive_front.py
Checked:
 1. an hour end to end: the night's bandpass table (the date's main calibration, checked); one job per subband (singleton,
    no node pinned, the tier's partition, front.RESOURCES, the lustre_heavy license), all at once; the wideband step
    --defer_email after every subband ended; Phase 2 --defer_email on its /fast work root after the wideband step; the copy-out
    on Phase 2's node, every file checked (size, sha1) and the /fast run removed; the roots of the one rule (front.roots: the
    test roots in the window, the Jupiter copies under the Phase 1 test root; paths.RAW_ROOT) and Phase 1's settings passed to
    every program; a refused subband recorded and the hour going on; then the hour's Phase 3 chain, reading the hour's roots,
    to its end; a stage job run again does nothing (requeue-safe);
 2. every subband refused: the hour ends 'refused' (no wideband step, no Phase 2, no chain); `drive retry` runs every stage
    again and the hour then reaches its chain;
 3. a stage that fails is resubmitted and its failure counted; an exit 0 without this attempt's records is an error (the
    content decides); after driver.RETRY failures the hour ends 'failed' once no front job is live; `drive retry` reruns only
    the stages not done (and the later ones);
 4. the gates refuse at the first start: no good calibration for the date (night_guarded.sh rule), a test root (also the
    Phase 2 work root) on a production root, an unknown subband, a subset of the subbands for a cell not listed as
    allow-incomplete, no XY table, an unknown Phase 1 setting; nothing is submitted;
 5. one root: with the front end enabled, discovery reads front.roots()['phase2'] (where the copy-out writes), not the
    production root; a discovered hour's chain reads its roots; a front-end hour is not discovered a second time;
 6. the wideband step's content: exit 3 with a subband done is an error; its records must name exactly the refused subbands,
    a band not formed only for a refused member, be written by this job; a killed stage (a 'running' record with no live job)
    is counted and resubmitted;
 7. the dry run prints the front end's sbatch lines and writes nothing; front.ENABLED False leaves the driver as before;
 8. `drive add --phase1-root`: an hour enters at the wideband step from an external Phase 1 run (the latest Run_*), whatever
    front.ENABLED says; its refused subbands are read from the run; a missing member fails the wideband step unless the cell
    is listed allow-incomplete; a production Phase 1 root is refused in the refactor window; a refused wideband step ends it;
 9. resubmission by sacct: a job that wrote no record and started (it died at launch) is counted, one that never started is
    resubmitted uncounted, so a job dying at launch is given up after driver.RETRY; a Slurm TIMEOUT is named;
10. a REFUSED.json of kind 'error' is resubmitted up to driver.RETRY; at attempt driver.RETRY + 1 it stands;
11. a copy-out that cannot verify is an error, never done; given up, the hour fails; `drive retry` runs Phase 2 and the
    copy-out again;
12. the night's bandpass rule (front.night_bandpass): wait until the deadline, refuse with no good table, the backup when the
    main is rejected, the decision kept, the reference the last accepted table, a check that does not run refuses;
13. the copy-out program (core/front_copyout.py): a verified copy, a copy with a byte changed (refused, the copy removed, the
    source kept), an existing destination never overwritten, a resumed copy.
"""
import hashlib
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
DATE = '2026-01-03'
SBS = ('18MHz', '23MHz', '27MHz')
KINDS = ('phase1', 'wideband', 'phase2', 'copyout')


class Front(Scenario):
    """test_drive's Scenario with the front end enabled: fake programs, three subbands (the cell listed allow-incomplete
    unless allow=False), test roots under the scratch directory, a calibration state of the date (cal: {role: state}; default
    the main one successful with bp.bcal) checked by the fake, an XY table that exists, and a plan for the fake
    (FRONT_FAKE_PLAN)."""

    def __init__(self, name, plan=None, front=None, paths=None, cal=None, allow=True, **drv):
        super().__init__(name, CHAIN3, **drv)
        self.plan, self.front, self.paths, self.cal, self.allow = plan or {}, front or {}, paths or {}, cal, allow

    def __enter__(self):
        super().__enter__()
        from exopipe.phase3.config import CFG
        self.p1 = os.path.join(self.d, 'test_p1')
        self.p2 = os.path.join(self.d, 'test_p2')
        self.p2w = os.path.join(self.d, 'test_p2work')
        self.raw = os.path.join(self.d, 'raw')
        self.calstate = os.path.join(self.d, 'calstate')
        self.gsi = os.path.join(self.d, 'gsi')
        self.bp, self.bp2, self.ref, self.xy = (os.path.join(self.d, t) for t in ('bp.bcal', 'bp2.bcal', 'ref.bcal', 'xy.Xf'))
        for t in (self.bp, self.bp2, self.ref, self.xy):
            open(t, 'w').close()
        self.allow_file = os.path.join(self.d, 'allow_incomplete_cells.txt')
        with open(self.allow_file, 'w') as f:
            f.write('06h 2026-01-03\n' + ('07h 2026-01-03\n' if self.allow else ''))
        os.makedirs(self.calstate)
        self.write_cal(DATE, **(self.cal if self.cal is not None else {'main': {'status': 'successful',
                                                                                  'bandpass': self.bp}}))
        fr = dict(ENABLED=True, SUBBANDS=SBS, XY_TABLE=self.xy, CAL_WATCH_DIR=self.calstate,
                  CAL_CHECK=(FAKE_PHASE, 'calcheck'), CAL_GSI_HOME=self.gsi, CAL_REFERENCE_TABLE=self.ref,
                  ALLOW_INCOMPLETE_CELLS_FILE=self.allow_file, PHASE2_WORK_TEST_ROOT=self.p2w,
                  PHASE1_PROGRAM=(FAKE_PHASE, 'phase1'), WIDEBAND_PROGRAM=(FAKE_PHASE, 'wideband'),
                  PHASE2_PROGRAM=(FAKE_PHASE, 'phase2'), PHASE1_FLAGS=('--hot_baselines',),
                  RESOURCES={k: {'cpus': 2, 'mem': '1G', 'time': '00:05:00'} for k in KINDS})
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

    def write_cal(self, date, **roles):
        for role, st in roles.items():
            with open(os.path.join(self.calstate, f'{date}_{role}.json'), 'w') as f:
                json.dump(dict(st, role=role), f)

    def set_plan(self, plan):
        with open(self.plan_path, 'w') as f:
            json.dump(plan, f)

    def calls(self, stage=None):
        p = os.path.join(self.d, 'calls.jsonl')
        out = [json.loads(l) for l in open(p)] if os.path.exists(p) else []
        return [c for c in out if (stage is None and c['stage'] != 'cal') or c['stage'] == stage]

    def names(self, state=None):
        return sorted(j['name'] for j in self.jobs().values() if state is None or j['state'] == state)

    def job_of(self, key, epoch=E):
        return [j for j in self.jobs().values() if j['name'] == _pre(key, epoch)][-1]

    def mark(self, jid, **kw):
        sys.path.insert(0, os.path.join(REPO, 'tests'))
        import fake_slurm as FS
        with FS.State(self.state) as s:
            s['jobs'][jid].update(kw)

    def stage(self, key, epoch=E):
        from exopipe.phase3.core import front
        return front.stage_record(epoch, key)

    def spec(self, epoch=E):
        from exopipe.phase3.core import front
        return json.load(open(front.spec_path(epoch)))

    def roots(self):
        return {'phase1': self.p1, 'phase2': self.p2, 'phase2_work': self.p2w,
                'jupiter': os.path.join(self.p1, '_jupiter', 'phase1_flagged'), 'raw': self.raw}

    def through(self, n=6):
        """n rounds of run every ready job, then a pass; the printed lines of the passes."""
        out = []
        for _ in range(n):
            self.run_ready()
            out += self.tick()
        return out


def _pre(stage, epoch=E):
    return f'exo3_{epoch}.{stage}'


def _sha1(path):
    with open(path, 'rb') as f:
        return hashlib.sha1(f.read()).hexdigest()


def test_hour_end_to_end_partial_refusal():
    from exopipe.phase3.config import CFG
    from exopipe.phase3.core import driver, front, runner
    with Front('front_e2e', plan={'p1.23MHz': ['refuse']}, WINDOW_HOURS={'night': 2, 'backlog': 2}) as S:
        out = S.tick([E])
        h = driver.load_hours()[E]
        assert h['state'] == 'front' and h['job'] is None and h['front']['subbands'] == list(SBS), h
        assert any(l.startswith(f'FRONT {E}') and f'bandpass {S.bp}' in l and '(allow-incomplete cell)' in l
                   for l in out), out
        # the night's bandpass table: the date's main calibration, checked against the reference (the fake check)
        assert any(l.startswith(f'BANDPASS {DATE}: main OK {S.bp}') for l in out), out
        cal = S.calls('cal')
        # the state checked: the copy under the driver root every driver node reads (front.CAL_STATE_DIR None)
        assert len(cal) == 1 and cal[0]['argv'][:3] == ['calcheck', os.path.join(front.cal_dir(), 'watch_state',
                                                                                  f'{DATE}_main.json'), S.ref], cal
        assert cal[0]['argv'][4] == os.path.join(S.gsi, 'deploy', 'nightly', 'bp_ramp.py') and cal[0]['gsi_home'] == S.gsi
        dec = json.load(open(os.path.join(front.cal_dir(), f'{DATE}.json')))
        assert dec['table'] == S.bp and dec['role'] == 'main' and dec['reference'] == S.ref and dec['decided'], dec
        sp = S.spec()
        assert sp['roots'] == S.roots(), sp['roots']
        assert sp['run_label'].startswith('Run_') and sp['lst'] == '07h' and sp['date'] == DATE and sp['entry'] == 'phase1'
        assert sp['phase1']['bp_table'] == S.bp and sp['phase1']['xy_table'] == S.xy and sp['allow_incomplete'], sp
        assert sp['phase1']['settings'] == json.loads(json.dumps(CFG.front.PHASE1_SETTINGS)), sp['phase1']
        assert sp['phase2']['flags'][-1] == '--allow_incomplete', sp['phase2']
        jobs = S.jobs()
        assert sorted(j['name'] for j in jobs.values()) == [_pre(f'p1.{sb}') for sb in SBS], jobs
        for j in jobs.values():
            o = j['opts']
            assert j['singleton'] and j['afterok'] == [] and 'nodelist' not in o, j
            assert o['partition'] == 'backp' and o['cpus-per-task'] == '2' and o['mem'] == '1G' and o['time'] == '00:05:00'
            assert o['licenses'] == 'lustre_heavy:1', o
            assert ' drive front-stage ' in j['cmd'] and '--cores none' in j['cmd'] and f'srun --ntasks=1' in j['cmd'], j['cmd']
            assert o['output'] == front.log_path(E, j['name'].split('.', 1)[1]), o
        assert [x['kind'] for x in h['submissions']] == ['front'] * 3
        # the subband jobs: two done, 23 MHz refused (exit 2 of its job)
        res = S.run_ready()
        assert sorted((r[1], r[2]) for r in res) == [(_pre('p1.18MHz'), 'COMPLETED'), (_pre('p1.23MHz'), 'FAILED'),
                                                     (_pre('p1.27MHz'), 'COMPLETED')], res
        r18, r23 = S.stage('p1.18MHz'), S.stage('p1.23MHz')
        assert r18['status'] == 'done' and r18['rc'] == 0 and r18['attempt'] == 1 and r18['slurm_job'], r18
        assert r18['subband_dir'] == os.path.join(S.p1, '07h', DATE, sp['run_label'], '18MHz'), r18
        assert r23['status'] == 'refused' and r23['rc'] == 3 and 'antenna lookup failed (fake gate)' in r23['reason'], r23
        assert r23['refusal_kind'] == 'gate', r23
        c18 = S.calls('p1.18MHz')[0]
        assert c18['roots'] == S.roots(), c18                              # every root, the Jupiter one too
        assert c18['settings'] == sp['phase1']['settings'], c18            # production's models and settings
        a = c18['argv']
        assert a[:1] == ['phase1'] and a[a.index('--subband') + 1] == '18MHz' and a[a.index('--lst_label') + 1] == '07h'
        assert a[a.index('--hour_date') + 1] == DATE and a[a.index('--run_label') + 1] == sp['run_label']
        assert a[a.index('--bp_table') + 1] == S.bp and a[a.index('--xy_table') + 1] == S.xy and '--hot_baselines' in a, a
        assert c18['casalog'] == os.path.join(r18['subband_dir'], 'logs', 'casa_pipeline_init.log'), c18
        assert c18['pythonpath0'] == os.path.join(REPO, 'tests'), c18      # the program's directory first, as Phase 1's wrap
        # the wideband step --defer_email, after every subband ended
        out = S.tick()
        assert S.names('PENDING') == [_pre('wb')], S.names()
        assert S.job_of('wb')['opts'].get('licenses') is None              # not a Lustre-heavy kind (driver.LICENSES '')
        S.run_ready()
        wb = S.stage('wb')
        run = os.path.join(S.p1, '07h', DATE, sp['run_label'])
        assert wb['status'] == 'done' and wb['bands_not_formed'] == ['Full', 'Red'], wb
        assert S.calls('wb')[0]['argv'] == ['wideband', '--run_dir', run, '--defer_email']
        assert os.path.isfile(os.path.join(run, 'QA', 'wideband_email_deferred.json'))
        # Phase 2 --defer_email on its /fast work root, reading Phase 1 where Phase 1 wrote it
        S.tick()
        assert S.names('PENDING') == [_pre('p2')], S.names()
        S.run_ready()
        p2 = S.stage('p2')
        assert p2['status'] == 'done' and p2['run_dir'].startswith(os.path.join(S.p2w, '07h', DATE, 'Science_')), p2
        assert p2['host'] and p2['label'] == os.path.basename(p2['run_dir']), p2
        c2 = S.calls('p2')[0]
        assert '--defer_email' in c2['argv'] and c2['argv'][c2['argv'].index('--phase1_wait_max') + 1] == '0', c2
        assert '--allow_incomplete' in c2['rest'] and c2['roots'] == S.roots(), c2
        assert json.load(open(os.path.join(p2['run_dir'], 'QA', 'email_deferred.json')))['phase1_runs'] == [run]
        src = {os.path.relpath(os.path.join(d, f), p2['run_dir']): _sha1(os.path.join(d, f))
               for d, _, fs in os.walk(p2['run_dir']) for f in fs if not os.path.islink(os.path.join(d, f))}
        assert not os.path.exists(S.p2), 'Phase 2 wrote under the Phase 2 root itself'
        # the copy-out, on Phase 2's node
        S.tick()
        assert S.names('PENDING') == [_pre('p2out')], S.names()
        assert S.job_of('p2out')['opts']['nodelist'] == p2['host'], S.job_of('p2out')
        S.run_ready()
        po = S.stage('p2out')
        dst = os.path.join(S.p2, '07h', DATE, p2['label'])
        assert po['status'] == 'done' and po['run_dir'] == dst and po['source'] == p2['run_dir'], po
        assert not os.path.exists(p2['run_dir']), 'the /fast run was not removed'
        got = {os.path.relpath(os.path.join(d, f), dst): _sha1(os.path.join(d, f))
               for d, _, fs in os.walk(dst) for f in fs if not os.path.islink(os.path.join(d, f))}
        assert got == src and len(src) == 2, (got, src)
        assert os.readlink(os.path.join(dst, 'Red', 'I', 'latest.fits')) == 'fake.fits'
        man = open(front.manifest_path(E)).read().splitlines()
        assert man[0] == 'path,kind,bytes,sha1' and any(l.startswith('Red/I/fake.fits,file,4096,') for l in man), man
        # the front end is done: the hour starts its Phase 3 chain in the same pass, reading the hour's roots
        out = S.tick()
        assert any(l.startswith(f'FRONT DONE {E}') and '(copied out, verified)' in l for l in out) and \
            any(l.startswith(f'START {E}') for l in out), out
        h = driver.load_hours()[E]
        assert h['state'] == 'active' and h['front']['outcome'] == 'done' and h['phase2_run'] == dst, h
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
        assert f['state'] == 'finished' and len([x for x in f['submissions'] if x['kind'] == 'front']) == 6, f
        assert all(x['acct'] for x in f['submissions']), f['submissions']
        # a front stage job run again does nothing (requeue-safe); `drive status` shows the front end
        n = len(S.calls())
        for key in ('p1.18MHz', 'p2out'):
            r = _cli('drive', 'front-stage', E, key, '--cores', 'none', '--config', S.cfg)
            assert r.returncode == 0 and 'already done' in r.stdout and len(S.calls()) == n, r.stdout + r.stderr
        r = _cli('drive', 'front-stage', E, 'p1.23MHz', '--cores', 'none', '--config', S.cfg)
        assert r.returncode == 2 and 'already refused' in r.stdout, r.stdout + r.stderr
        r = _cli('drive', 'status', '--all', '--cores', 'none', '--config', S.cfg, env={'FAKE_SLURM_STATE': S.state})
        assert r.returncode == 0 and ('front done: Phase 1 2/3 done, 1 refused; wideband done; Phase 2 done; copy-out done'
                                      in r.stdout), r.stdout + r.stderr
    print('  1 an hour end to end (bandpass, partial refusal, roots, copy-out, chain): ok')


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
        assert any(l.startswith(f'RETRY {E}') and 'p1.18MHz, p1.23MHz, p1.27MHz, wb, p2, p2out run again' in l
                   for l in out), out
        assert S.stage('p1.18MHz')['status'] in ('queued', 'running'), S.stage('p1.18MHz')
        h = driver.load_hours()[E]
        assert h['state'] == 'front' and h['outcome'] is None, h
        S.run_ready()
        r18 = S.stage('p1.18MHz')
        assert r18['status'] == 'done' and r18['attempt'] == 2 and r18['previous_status'] == 'refused', r18
        out = S.through(4)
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
        assert any('front stages p1.23MHz, wb, p2, p2out run again' in l for l in out), out
        n18, n27 = len(S.calls('p1.18MHz')), len(S.calls('p1.27MHz'))
        out = S.through(4)
        assert any(l.startswith(f'FRONT DONE {E}') for l in out), out
        assert (len(S.calls('p1.18MHz')), len(S.calls('p1.27MHz'))) == (n18, n27)
        assert S.stage('p1.23MHz')['attempt'] == 3 and S.stage('p1.23MHz')['status'] == 'done'
    print('  3 resubmission, content test, retry limit, drive retry: ok')


def test_gates_refuse_at_first_start():
    from exopipe.phase3.config import CFG
    from exopipe.phase3.core import driver, front
    CFG.reset()
    bad_cal = {'main': {'status': 'failed'}, 'backup': {'status': 'successful', 'bandpass': ''}}
    cases = [('nocal', {}, {}, dict(cal=bad_cal), f'the night\'s bandpass table: no good calibration for {DATE} '
                                                   '(night_guarded.sh rule): main: REJECT main status=failed; backup: '
                                                   'REJECT backup status=successful'),
             ('prodroot', {}, {'PHASE1_TEST_ROOT': '/lustre/pipeline/exopipe/phase1/v2test'}, {},
              'the phase1 root /lustre/pipeline/exopipe/phase1/v2test is or overlaps the production root '
              '/lustre/pipeline/exopipe/phase1'),
             ('holds', {}, {'PHASE2_TEST_ROOT': '/lustre/gh/main'}, {},
              'overlaps the production root /lustre/gh/main/phase3'),
             ('prodwork', {'PHASE2_WORK_TEST_ROOT': '/fast/gh/main/phase2/v2test'}, {}, {},
              'the phase2_work root /fast/gh/main/phase2/v2test is or overlaps the production root /fast/gh/main/phase2'),
             ('badsb', {'SUBBANDS': ('13MHz', '18MHz')}, {}, {}, "front.SUBBANDS: ['13MHz'] not among"),
             ('subset', {}, {}, dict(allow=False), 'front.SUBBANDS is 3 of the 15 subbands'),
             ('noxy', {'XY_TABLE': '/nonexistent/xy.Xf'}, {}, {}, 'front.XY_TABLE = /nonexistent/xy.Xf does not exist'),
             ('settings', {'PHASE1_SETTINGS': dict(CFG.front.PHASE1_SETTINGS, LUSTRE_ARCHIVE_DIR='/x')}, {}, {},
              "front.PHASE1_SETTINGS: ['LUSTRE_ARCHIVE_DIR'] are not Phase 1 settings")]
    for name, fr, pa, kw, want in cases:
        with Front(f'front_gate_{name}', front=fr, paths=pa, **kw) as S:
            out = S.tick([E])
            assert any(l.startswith(f'FRONT END {E}: refused: front end not started: ') and want in l for l in out), \
                (name, out)
            assert S.jobs() == {} and S.calls() == [], S.jobs()
            f = S.hour(E)
            assert f['state'] == 'finished' and f['outcome'] == 'refused' and f['front']['refused_at_start'], f
            assert not os.path.exists(os.path.join(driver.root(), 'front', E, 'spec.json'))
            assert (len(S.calls('cal')) == 2) == (name == 'nocal'), S.calls('cal')    # the calibration: the last gate
    # the subset gate reads the allow-incomplete list by whole line
    with Front('front_gate_list', allow=False) as S:
        assert front.allow_incomplete('06h', DATE) == (True, None) and front.allow_incomplete('07h', DATE)[0] is False
        assert front.allow_incomplete('06h', '2026-01-0')[0] is False
    print('  4 gates at the first start: ok')


def test_one_root_for_discovery():
    from exopipe.phase3.config import CFG
    from exopipe.phase3.core import driver, front
    with Front('front_disc', FIRST_NIGHT='2026-01-01') as S:
        prod = os.path.join(S.d, 'prod_p2')
        CFG.set('paths.PHASE2_ROOT', prod)
        assert front.roots() == S.roots(), front.roots()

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
        assert d['source'] == 'discovered' and 'front' not in d and d['roots'] == {'phase2': S.p2}, d   # its Phase 2 root only
        assert d['state'] == 'active' and hrs[E]['state'] == 'front', hrs
        fa = __import__('exopipe.phase3.core.runner', fromlist=['x']).load_job(d['job'])['forward_argv']
        assert f'paths.PHASE2_ROOT={S.p2}' in fa and not any(x.startswith('paths.PHASE1_ROOT=') for x in fa), fa
        # the front-end hour's Phase 2 is copied out to the same root; it is not discovered a second time
        S.through(4)
        hrs = driver.load_hours()
        assert hrs[E]['source'] == 'tick' and hrs[E]['front']['outcome'] == 'done', hrs[E]
        assert set(hrs) | driver.finished_epochs() == {E, '08h_2026-01-03'}, (hrs, driver.finished_epochs())
        assert driver.phase2_ready('07h', DATE, S.p2)[0] and not driver.phase2_ready('07h', DATE)[0]   # the copy-out's root
    print('  5 one root: discovery reads the front end\'s Phase 2 root: ok')


def test_wideband_refusal_and_record_and_killed_stage():
    from exopipe.phase3.core import driver, front
    # exit 3 (every member refused) while subbands are done: an error, not a refusal
    with Front('front_wbref', plan={'wb': ['refuse', 'done']}) as S:
        S.tick([E])
        S.run_ready()
        S.tick()
        S.run_ready()
        wb = S.stage('wb')
        assert wb['status'] == 'error' and wb['rc'] == 3 and ('exit 3 (every member refused) but subband(s) 18MHz, 23MHz, '
                                                              '27MHz are done') in wb['reason'], wb
        out = S.tick()
        assert any(l.startswith(f'SUBMIT {E} front stage wb') and 'resubmission 1 of 1' in l for l in out), out
    # a band named not formed though none of its members was refused; records not written by this job
    for name, outcome, want in (('extra', 'extraband', "QA/wideband_not_formed.csv names ['Green'] not formed"),
                                ('hollow', 'hollow', 'were not written by this job')):
        with Front(f'front_wb{name}', plan={'wb': [outcome]}) as S:
            S.tick([E])
            S.run_ready()
            S.tick()
            S.run_ready()
            wb = S.stage('wb')
            assert wb['status'] == 'error' and want in wb['reason'], wb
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
    print('  6 the wideband step\'s content, killed stage: ok')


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


def _external_run(root, label, refused=(), missing=()):
    """A Phase 1 run as ORCA's (records only): <root>/07h/<DATE>/<label>/<subband>/I/deep/x.fits for each of the 15 subbands,
    a refused one with only REFUSED.json, a missing one with nothing."""
    from exopipe.common import exclusions as ex
    run = os.path.join(root, '07h', DATE, label)
    for sb in ex.wideband_members('Full'):
        d = os.path.join(run, sb)
        if sb in missing:
            continue
        if sb in refused:
            os.makedirs(d)
            json.dump({'step': 'setup', 'reason': 'orca refusal (fake)', 'kind': 'gate'},
                      open(os.path.join(d, ex.REFUSAL_RECORD), 'w'))
        else:
            os.makedirs(os.path.join(d, 'I', 'deep'))
            open(os.path.join(d, 'I', 'deep', 'x.fits'), 'w').close()
    return run


def test_external_phase1_root_enters_at_the_wideband_step():
    from exopipe.phase3.core import driver, front
    with Front('front_ext', front={'ENABLED': False}, allow=False) as S:
        ext = os.path.join(S.d, 'orca_p1')
        _external_run(ext, 'Run_20260103_000000')
        run = _external_run(ext, 'Run_20260104_000000', refused=('23MHz',))          # the latest: used
        r = _cli('drive', 'add', '--epochs', E, '--phase1-root', ext, '--cores', 'none', '--config', S.cfg)
        assert r.returncode == 0, r.stdout + r.stderr
        out = S.tick()
        assert any(l.startswith(f'ADD {E}') and f'enters at the wideband step from the Phase 1 root {ext}' in l
                   for l in out), out
        assert any(l.startswith(f'FRONT {E}') and 'from the wideband step' in l for l in out), out
        sp = S.spec()
        assert sp['entry'] == 'wideband' and sp['phase1'] is None and sp['run_label'] == 'Run_20260104_000000', sp
        assert sp['roots'] == dict(S.roots(), phase1=ext, jupiter=None), sp['roots']
        assert front.stage_keys(sp) == ['wb', 'p2', 'p2out'] and S.calls('cal') == []       # no Phase 1: no bandpass
        assert S.names() == [_pre('wb')], S.names()
        out = S.through(3)
        assert S.calls('wb')[0]['argv'] == ['wideband', '--run_dir', run, '--defer_email'], S.calls('wb')
        assert S.stage('wb')['bands_not_formed'] == ['Full', 'Red'], S.stage('wb')
        assert any(l.startswith(f'FRONT DONE {E}') and 'entered at the wideband step' in l for l in out), out
        h = driver.load_hours()[E]
        assert h['state'] == 'active' and front.chain_forward(h) == ['--set', f'paths.PHASE1_ROOT={ext}', '--set',
                                                                      f'paths.PHASE2_ROOT={S.p2}'], h
        assert driver.load_hours()[E]['phase2_run'].startswith(os.path.join(S.p2, '07h', DATE, 'Science_'))
    # a missing member: the wideband step names it; not listed allow-incomplete: an error
    with Front('front_ext_missing', allow=False, plan={'wb': ['missing']}) as S:
        ext = os.path.join(S.d, 'orca_p1')
        _external_run(ext, 'Run_20260104_000000', missing=('82MHz',))
        _cli('drive', 'add', '--epochs', E, '--phase1-root', ext, '--cores', 'none', '--config', S.cfg)
        S.tick()
        S.run_ready()
        wb = S.stage('wb')
        assert wb['status'] == 'error' and "QA/missing_subbands.csv names ['82MHz'] missing" in wb['reason'], wb
    with Front('front_ext_allowed', plan={'wb': ['missing']}) as S:                      # listed: Blue and Full not formed
        ext = os.path.join(S.d, 'orca_p1')
        _external_run(ext, 'Run_20260104_000000', missing=('82MHz',))
        _cli('drive', 'add', '--epochs', E, '--phase1-root', ext, '--cores', 'none', '--config', S.cfg)
        S.tick()
        S.run_ready()
        assert S.stage('wb')['status'] == 'done' and S.stage('wb')['bands_not_formed'] == ['Blue', 'Full']
        assert '--allow_incomplete' in S.spec()['phase2']['flags']
    # every member refused: the wideband step refuses (exit 3) and the hour ends 'refused'
    with Front('front_ext_allref', plan={'wb': ['refuse']}) as S:
        from exopipe.common import exclusions as ex
        ext = os.path.join(S.d, 'orca_p1')
        _external_run(ext, 'Run_20260104_000000', refused=ex.wideband_members('Full'))
        _cli('drive', 'add', '--epochs', E, '--phase1-root', ext, '--cores', 'none', '--config', S.cfg)
        S.tick()
        out = S.through(1)
        assert any(l.startswith(f'FRONT END {E}: refused: the wideband step refused the hour') for l in out), out
        assert S.calls('p2') == [] and S.hour(E)['outcome'] == 'refused'
    # a production Phase 1 root is refused in the refactor window (the wideband step writes into the Phase 1 run); no run
    for name, root, want in (('prod', '/lustre/pipeline/exopipe/phase1', 'is or overlaps the production root '
                                                                         '/lustre/pipeline/exopipe/phase1'),
                             ('norun', 'EMPTY', 'no Phase 1 run')):
        with Front(f'front_ext_{name}') as S:
            root = os.path.join(S.d, 'empty') if root == 'EMPTY' else root
            _cli('drive', 'add', '--epochs', E, '--phase1-root', root, '--cores', 'none', '--config', S.cfg)
            out = S.tick()
            assert any(l.startswith(f'FRONT END {E}: refused: front end not started: ') and want in l for l in out), out
            assert S.jobs() == {}
            r = _cli('drive', 'retry', '--epochs', E, '--phase1-root', '/x', '--cores', 'none', '--config', S.cfg)
            assert r.returncode != 0 and '--phase1-root is an option of drive add' in (r.stdout + r.stderr), r.stdout
    print('  8 drive add --phase1-root: the wideband entry: ok')


def test_resubmission_by_sacct():
    from exopipe.phase3.core import driver, front
    from exopipe.phase3.core.record import atomic_write_json
    with Front('front_sacct', RETRY=1) as S:
        S.tick([E])
        j18, j23, j27 = (S.job_of(f'p1.{sb}')['id'] for sb in SBS)
        S.mark(j18, state='FAILED', rc=1, started=time.time() - 3, elapsed=3)          # died at launch: no record
        subprocess.run([PY, os.path.join(REPO, 'tests', 'fake_slurm.py'), 'scancel', j23], check=True,
                       env=dict(os.environ, FAKE_SLURM_STATE=S.state))                  # cancelled while pending
        S.mark(j27, state='TIMEOUT', rc=0, started=time.time() - 300, elapsed=300)     # its program ran, then the limit
        atomic_write_json(front.stage_path(E, 'p1.27MHz'), {'stage': 'p1.27MHz', 'status': 'running', 'attempt': 1,
                                                            'slurm_job': j27, 'started': '2026-01-03T07:00:00Z'})
        out = S.tick()
        sub = {k: [l for l in out if l.startswith(f'SUBMIT {E} front stage {k} ')] for k in ('p1.18MHz', 'p1.23MHz',
                                                                                         'p1.27MHz')}
        assert len(sub['p1.18MHz']) == 1 and 'it died at launch' in sub['p1.18MHz'][0] and \
            'resubmission 1 of 1' in sub['p1.18MHz'][0], out
        assert len(sub['p1.23MHz']) == 1 and 'never started' in sub['p1.23MHz'][0] and \
            'resubmission' not in sub['p1.23MHz'][0], out
        assert len(sub['p1.27MHz']) == 1 and 'timed out at its 00:05:00 limit' in sub['p1.27MHz'][0], out
        assert driver.load_hours()[E]['front']['failures'] == {'p1.18MHz': 1, 'p1.27MHz': 1}
        S.tick()                                                   # the same jobs are not counted again
        assert driver.load_hours()[E]['front']['failures'] == {'p1.18MHz': 1, 'p1.27MHz': 1}
        # 18 MHz dies at launch again: given up (no endless resubmission); the others end, then the hour fails
        S.mark(S.job_of('p1.18MHz')['id'], state='FAILED', rc=1, started=time.time() - 3, elapsed=3)
        out = S.through(2)
        assert any(l.startswith(f'FRONT END {E}: failed: Phase 1 given up: p1.18MHz') for l in out), out
        assert len([j for j in S.jobs().values() if j['name'] == _pre('p1.18MHz')]) == 2
        assert front._started({'state': 'CANCELLED by 1', 'nodes': 'None assigned', 'elapsed': '00:00:00'}) is False
        assert front._started({'state': 'unknown (no sacct record)'}) is True
    print('  9 resubmission by sacct (died at launch, never started, TIMEOUT): ok')


def test_kind_error_refusal_is_resubmitted_then_stands():
    from exopipe.phase3.core import driver
    with Front('front_kinderr', plan={'p1.18MHz': ['refuse_error']}, RETRY=1) as S:
        S.tick([E])
        S.run_ready()
        r = S.stage('p1.18MHz')
        assert r['status'] == 'error' and r['refusal_kind'] == 'error' and "attempt 1 of 2" in r['reason'], r
        out = S.tick()
        assert any(l.startswith(f'SUBMIT {E} front stage p1.18MHz') and 'resubmission 1 of 1' in l for l in out), out
        S.run_ready()
        r = S.stage('p1.18MHz')
        assert r['status'] == 'refused' and r['attempt'] == 2 and "standing at attempt 2 of 2" in r['reason'], r
        out = S.through(4)
        assert any(l.startswith(f'FRONT DONE {E}') for l in out), out
        assert driver.load_hours()[E]['front']['refused'].keys() == {'18MHz'}
    print(' 10 a refusal of kind error: resubmitted, then it stands: ok')


def test_copyout_not_verified_is_an_error_then_retry():
    from exopipe.phase3.core import driver
    import shutil
    with Front('front_cpout', RETRY=1) as S:
        S.tick([E])
        S.through(3)
        p2 = S.stage('p2')
        assert p2['status'] == 'done' and S.names('PENDING') == [_pre('p2out')], S.names()
        shutil.rmtree(p2['run_dir'])                               # the /fast run is gone: nothing to copy
        S.run_ready()
        po = S.stage('p2out')
        assert po['status'] == 'error' and po['rc'] == 1 and 'the copy was not verified or not made' in po['reason'], po
        out = S.through(2)
        assert any(l.startswith(f'FRONT END {E}: failed: copyout given up') for l in out), out
        assert not os.path.exists(os.path.join(S.p2, '07h', DATE, p2['label']))
        r = _cli('drive', 'retry', '--epochs', E, '--cores', 'none', '--config', S.cfg)
        assert r.returncode == 0, r.stdout + r.stderr
        out = S.tick()
        assert any('front stages p2, p2out run again' in l for l in out), out
        out = S.through(3)
        assert any(l.startswith(f'FRONT DONE {E}') for l in out), out
        assert driver.load_hours()[E]['phase2_run'] == S.stage('p2out')['run_dir'] != p2['run_dir']
    print(' 11 a copy-out not verified: an error, given up, drive retry: ok')


def test_night_bandpass_rule():
    from exopipe.phase3.config import CFG
    from exopipe.phase3.core import driver, front
    with Front('front_cal', cal={}) as S:
        printed = []
        ps = driver.Pass(dry=False, forward=[], out=printed.append)
        got = front.night_bandpass(ps, '2099-01-01')
        assert got[0] == 'wait' and 'waiting until 16:00 UTC of 2099-01-01' in got[1], got
        got = front.night_bandpass(ps, '2026-01-02')
        assert got[0] == 'refused' and got[1] == ('no good calibration for 2026-01-02 (night_guarded.sh rule): main: no '
                                                  'calibration state by 16:00 UTC; backup: no calibration state by 16:00 '
                                                  'UTC'), got
        S.write_cal('2026-01-04', main={'status': 'failed'}, backup={'status': 'successful', 'bandpass': S.bp2})
        assert front.night_bandpass(ps, '2026-01-04')[:2] == ('ok', S.bp2)
        n = len(S.calls('cal'))
        assert n == 2 and front.night_bandpass(ps, '2026-01-04')[:2] == ('ok', S.bp2) and len(S.calls('cal')) == n
        rec = json.load(open(os.path.join(front.cal_dir(), '2026-01-04.json')))
        assert rec['role'] == 'backup' and rec['roles']['main'].startswith('REJECT') and rec['reference'] == S.ref, rec
        S.write_cal('2026-01-05', main={'status': 'successful', 'bandpass': S.bp})
        assert front.night_bandpass(ps, '2026-01-05')[:2] == ('ok', S.bp)
        assert S.calls('cal')[-1]['argv'][2] == S.bp2, S.calls('cal')[-1]   # the reference: the last accepted table
        S.write_cal('2026-01-06', main={'status': 'successful', 'bandpass': S.bp})
        CFG.set('front.CAL_CHECK', (os.path.join(S.d, 'no_such_check.py'),))
        got = front.night_bandpass(ps, '2026-01-06')
        assert got[0] == 'refused' and 'with no OK/REJECT line' in got[1], got
        assert not front._rjson(os.path.join(front.cal_dir(), '2026-01-06.json'), {}).get('decided')   # not kept
        CFG.set('front.CAL_CHECK', (FAKE_PHASE, 'calcheck'))
        # the watcher's states (front.CAL_WATCH_DIR, its node's /fast) are read from the copy under the driver root
        # (front.CAL_STATE_DIR None = <driver root>/front/calibration/watch_state), which every driver node reads
        assert CFG.front.CAL_STATE_DIR is None and CFG.front.CAL_WATCH_DIR == S.calstate
        shared = os.path.join(driver.root(), 'front', 'calibration', 'watch_state')
        assert front.cal_state_dir() == shared
        for x in ('2026-01-04_main', '2026-01-04_backup', '2026-01-05_main', '2026-01-06_main'):
            assert open(os.path.join(shared, x + '.json'), 'rb').read() == open(os.path.join(S.calstate, x + '.json'),
                                                                                 'rb').read(), x
        assert all(c['argv'][1].startswith(shared + '/') for c in S.calls('cal')), S.calls('cal')
        assert sorted(os.listdir(shared)) == ['2026-01-04_backup.json', '2026-01-04_main.json', '2026-01-05_main.json',
                                              '2026-01-06_main.json'], os.listdir(shared)
        # a dry pass writes no copy; a state being written (not a JSON object with a status) is not copied
        dry = driver.Pass(dry=True, forward=[], out=printed.append)
        S.write_cal('2026-01-07', main={'status': 'successful', 'bandpass': S.bp})
        got = front.night_bandpass(dry, '2026-01-07')
        assert got[0] == 'ok' and not os.path.exists(os.path.join(shared, '2026-01-07_main.json')), got
        with open(os.path.join(S.calstate, '2026-01-08_main.json'), 'w') as f:
            f.write('{"status": "succ')
        assert front._cal_state('2026-01-08', 'main') == os.path.join(shared, '2026-01-08_main.json')
        assert not os.path.exists(os.path.join(shared, '2026-01-08_main.json'))
        # a copy that cannot be written refuses the hour (drive retry checks again); no temporary file is left (root
        # writes into a read-only directory: not tested as root)
        if os.geteuid() != 0:
            os.chmod(shared, 0o555)
            try:
                S.write_cal('2099-01-08', main={'status': 'successful', 'bandpass': S.bp})
                got = front.night_bandpass(ps, '2099-01-08')
                assert got[0] == 'refused' and got[1].startswith(f'the 2099-01-08 main calibration state could not be '
                                                                 f'copied under {shared}: '), got
            finally:
                os.chmod(shared, 0o755)
            assert not [x for x in os.listdir(shared) if x.endswith('.tmp')], os.listdir(shared)
        # a driver node that cannot read the watcher's /fast reads the copy another pass made
        CFG.set('front.CAL_WATCH_DIR', os.path.join(S.d, 'not_this_node'))
        S.write_cal('2099-01-09', main={'status': 'successful', 'bandpass': S.bp2})
        assert front.night_bandpass(ps, '2099-01-09')[0] == 'wait'
        os.rename(os.path.join(S.calstate, '2099-01-09_main.json'), os.path.join(shared, '2099-01-09_main.json'))
        assert front.night_bandpass(ps, '2099-01-09')[:2] == ('ok', S.bp2)
    print(' 12 the night\'s bandpass rule (the watcher\'s states read from the copy under the driver root): ok')


def test_copyout_program():
    import shutil
    from exopipe import _safe_copy
    from exopipe.phase3.core import front_copyout as CO
    base = os.path.join(os.environ.get('TMPDIR') or '/tmp', f'front_copyout_{os.getpid()}')
    shutil.rmtree(base, ignore_errors=True)

    def tree(d):
        os.makedirs(os.path.join(d, 'Red', 'I'))
        os.makedirs(os.path.join(d, 'QA', 'empty_dir'))
        with open(os.path.join(d, 'Red', 'I', 'a.fits'), 'wb') as f:
            f.write(os.urandom(70000))
        open(os.path.join(d, 'QA', 'empty.txt'), 'w').close()
        json.dump({'lst': '07h'}, open(os.path.join(d, 'QA', 'email_deferred.json'), 'w'))
        os.symlink('a.fits', os.path.join(d, 'Red', 'I', 'latest.fits'))
        return {k: v for k, v in CO.entries(d).items()}
    try:
        src, dst, man = (os.path.join(base, x) for x in ('fast/Science_1', 'lustre/07h/d/Science_1', 'm/p2out.csv'))
        want = tree(src)
        a_sha = _sha1(os.path.join(src, 'Red', 'I', 'a.fits'))
        os.makedirs(os.path.join(base, 'lustre/07h/d/.copyout_Science_1/stale'))      # an earlier attempt's leftover
        assert CO.main(['x', src, dst, man]) == 0
        assert CO.entries(dst) == want and not os.path.exists(src) and _sha1(os.path.join(dst, 'Red/I/a.fits')) == a_sha
        assert not os.path.exists(os.path.join(base, 'lustre/07h/d/.copyout_Science_1'))
        rows = open(man).read().splitlines()
        assert len(rows) == 1 + len(want) and f'Red/I/a.fits,file,70000,{a_sha}' in rows, rows
        # resumed: the source gone, the copy in place and equal to the manifest; the manifest's time renewed
        os.utime(man, (0, 0))
        assert CO.main(['x', src, dst, man]) == 0 and os.path.getmtime(man) > 1e9
        with open(os.path.join(dst, 'QA', 'empty.txt'), 'w') as f:
            f.write('x')
        assert CO.main(['x', src, dst, man]) == 1                                       # the copy differs: not done
        # a copy with one byte changed (same size): refused, the copy removed, the source kept
        src2, dst2 = os.path.join(base, 'fast/Science_2'), os.path.join(base, 'lustre/07h/d/Science_2')
        tree(src2)
        real = _safe_copy.checked_copy

        def flip(s, d, **k):
            out = real(s, d, **k)
            if s.endswith('a.fits'):
                with open(d, 'r+b') as f:
                    b = f.read(1)
                    f.seek(0)
                    f.write(bytes([b[0] ^ 1]))
            return out
        _safe_copy.checked_copy = flip
        try:
            assert CO.main(['x', src2, dst2, os.path.join(base, 'm/2.csv')]) == 1
        finally:
            _safe_copy.checked_copy = real
        assert os.path.isdir(src2) and not os.path.exists(dst2) and not os.path.exists(os.path.join(base, 'm/2.csv'))
        assert not os.path.exists(os.path.join(base, 'lustre/07h/d/.copyout_Science_2'))
        # an existing destination that differs is never overwritten
        os.makedirs(dst2)
        open(os.path.join(dst2, 'other'), 'w').close()
        assert CO.main(['x', src2, dst2, os.path.join(base, 'm/2.csv')]) == 1
        assert os.listdir(dst2) == ['other'] and os.path.isdir(src2)
        # an existing destination equal to the source (renamed, then the attempt ended): the source is removed
        shutil.rmtree(dst2)
        shutil.copytree(src2, dst2, symlinks=True)
        assert CO.main(['x', src2, dst2, os.path.join(base, 'm/2.csv')]) == 0 and not os.path.exists(src2)
    finally:
        shutil.rmtree(base, ignore_errors=True)
    print(' 13 the copy-out program: ok')


def main():
    t0 = time.time()
    test_hour_end_to_end_partial_refusal()
    test_all_refused_then_retry()
    test_fail_resubmit_content_and_retry_limit()
    test_gates_refuse_at_first_start()
    test_one_root_for_discovery()
    test_wideband_refusal_and_record_and_killed_stage()
    test_dry_run_and_disabled()
    test_external_phase1_root_enters_at_the_wideband_step()
    test_resubmission_by_sacct()
    test_kind_error_refusal_is_resubmitted_then_stands()
    test_copyout_not_verified_is_an_error_then_retry()
    test_night_bandpass_rule()
    test_copyout_program()
    print(f'test_drive_front: PASS ({time.time() - t0:.0f} s)')


if __name__ == '__main__':
    main()
