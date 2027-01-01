#!/usr/bin/env python3
"""Tests of the per-hour driver (exopipe/phase3/core/driver.py, `exopipe3 drive`). Data-free: a fake Slurm (tests/fake_slurm.py:
sbatch, squeue, sacct, scancel over a JSON state; the test runs the jobs) and a fake step (tests/drive_fake_step.py: unit records
only). The driver runs in this process; every Slurm job runs the real `python -m exopipe.phase3 drive stage|finally` in its own
process, which runs the fake step as the chain's step.
    TMPDIR=/fast/gh/claude_tmp /opt/devel/pipeline/envs/py38_orca_nkosogor/bin/python3 tests/test_drive.py
Checked:
 1. a chain end to end: one runner job record per hour, its stages submitted with afterok + singleton on one node, partition per
    tier, --time/--mem/--requeue on every job; the stage records the steps as the runner does; the closing job runs after the
    chain and gets the record; sacct accounting per submission; the booking released; the job is readable by `run status`;
 2. space booking: each hour on the node with the most room after the other bookings and the floor; an hour that does not fit
    waits, and starts once a booking is released; catch-up windows: newest night first, the rest wait with the reason;
 3. a failed parent: its pending children (DependencyNeverSatisfied) are cancelled by exact id and the chain is resubmitted from
    the failed stage; finished units of the earlier stages and of the failed stage are not redone (--resume);
 4. the retry limit: the hour ends 'failed', the item record says so, and the closing steps still run;
 5. a refused stage ends the hour 'refused' (pending children cancelled, closing steps run); `drive retry` runs it again from
    that stage; a stage with nothing to do (exit 3) lets the chain go on;
 6. REQUEUE: a stage killed mid-way (scancel of its exact job id while its step runs) is recorded interrupted and resubmitted;
    the new job resumes from the unit records without redoing finished units; a stage job run again after its step is done
    does nothing (requeue-safe);
 7. a refused sbatch counts no failure and is retried at the next pass; a failed squeue does nothing in that pass;
 8. discovery: only hours on or after driver.FIRST_NIGHT whose latest Phase 2 run holds driver.PHASE2_READY_FILE naming the hour;
 9. periodic jobs: submitted when due and none live, accounted, an ALARM line when one fails; every_h 0 = not scheduled;
10. one driver at a time (LOCK: a second `drive tick` exits 75, driver.EXIT_LOCK_HELD, not 2); the dry run (CLI) prints
    the sbatch command lines and submits and writes nothing;
11. a retried hour keeps its node (waiting for room there without holding back other hours) and runs its steps again by the
    runner's retry rule: no-input steps included, earlier done steps not (resume_steps, both chain kinds);
12. each hour record is written right after its submissions: a pass that fails later never submits the hour twice;
13. a job pending on a drained or down node (sinfo): cancelled and rebooked on another node when no stage has run; an hour
    whose stages ran there keeps the node and waits for it, holding no window place;
14. the closing job: a refused sbatch is submitted again without counting a failure; a closing job that ended without
    finishing counts one, and after driver.RETRY the hour finishes; one pending on a drained node is rebooked elsewhere;
15. an ended hour moves to finished/ only once sacct lists every submission ('accounting' until then, booking released);
16. discovery back-off: an hour not ready is looked at again after a delay doubling from POLL_S up to the cap;
17. free space is read once per node per pass; the core-list parser and the job environment are the shared ones;
18. per-cell refusals (runner.CELL_REFUSAL_CHAINS): a step that refuses one cell is recorded cells-refused, its job exits 0
    and the chain goes on; the later steps get the refused cell (record.UPSTREAM_ENV); the hour ends cells-refused with
    refused_by_cell and summary, and its closing job runs; every job runs its command as a job step (srun);
19. --kill-on-invalid-dep=yes on every submission with an afterok parent and on no other; with Slurm honoring it (the fake's
    state['kill_invalid_dep']) the child of a failed stage is cancelled by Slurm, and the driver resubmits from that stage;
20. a partition of driver.PARTITIONS (or --partition) that sinfo does not list for the user: the hours of its tier wait with
    the reason (printed once), `drive tick` and `drive loop` refuse (exit 2) naming it, a failed sinfo refuses nothing, and
    the hour starts once it is listed; the production partitions are the prepared Slurm configuration's;
21. the retention record (cutover row 40): off by default (driver.RETENTION_RECORD False, no evidence steps); the hour's
    UTC range (contiguous hours); its subbands BY EVIDENCE (done or skipped-valid units in every evidence step, science
    subbands only, minus refused cells) and none otherwise - fail closed on an item record that is not the hour's outcome,
    a cells-refused record without refused cells, an evidence step missing, not done or without units per subband; the dry
    run prints it; an error leaves the hour 'accounting' with an ALARM line and is tried again after the back-off, then the
    record is in the table; a failed hour: none;
22. a periodic job with 'site_host' runs on that site key's host (not submitted while it is not set), with runner.CHAIN_VARS
    filled into its argv and the driver's --config / --set / --ruling-for appended, and is held by the partition check; the
    TESS refresh accepts them; the production retire entries are scheduled daily (every_h 24: Gregg 2026-12-08);
23. the retention record's bounds: an exception is the hour's error (ALARM, the pass goes on); a record that runs too long
    is timed out; a pass runs at most driver.RETENTION_PASS_MAX records and starts none after RETENTION_PASS_BUDGET_S;
    `drive retention-skip` needs a reason, finishes an hour waiting for its record with 'skipped' (reason, user, the
    previous attempt kept) and leaves other hours alone;
24. a closing step before the last one (the email) in which driver.RETRY closing jobs were killed outright is recorded as an
    error with the reason, and the last one runs; one that ends in time is not given up, and the last one never is;
24b. one email in every order of lost closing jobs (before any step, in the step before the email, in the email), for
    driver.RETRY 0, 1 and 2, and after a SIGTERM in either step; the measurements get RETRY jobs in all and are not repeated
    after a SIGTERM; `drive retry` starts the count again; an email that always kills its job ends the hour, not a loop;
25. a step not yet allowed to write production (runner.NOT_ALLOWED_CHAINS; its outcome from the CLI's --out guard) is
    recorded not-allowed with its key, its job exits 0 and the chain goes on; the hour ends not-allowed with the PARTIAL
    summary, its closing job runs, and it gets no retention record (its raw data are never released).
"""
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import time

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
PY = sys.executable
FAKE = os.path.join(REPO, 'tests', 'fake_slurm.py')
STEP = os.path.join(REPO, 'tests', 'drive_fake_step.py')
sys.path.insert(0, os.path.join(REPO, 'tests'))
import fake_slurm as FS  # noqa: E402

FREE = {}


def raises(exc, fn, *a, **k):
    try:
        fn(*a, **k)
    except exc as e:
        return e
    raise AssertionError(f'{getattr(fn, "__name__", fn)} did not raise {exc.__name__}')


class Scenario:
    """A scratch directory, a fake Slurm state, a config file of the overrides (applied here and forwarded to every job
    process) and the driver's free-space reader replaced by FREE."""

    def __init__(self, name, chain, fin=True, email='', **drv):
        self.name, self.chain, self.fin, self.email, self.drv = name, chain, fin, email, drv

    def closing(self):
        """The chain's closing steps: the ones given (``fin`` a list), then the one that writes fin_<epoch>.json (with the
        options ``email``)."""
        more = [c.replace('OUT', self.out) for c in self.fin] if isinstance(self.fin, list) else []
        return more + ['fin --epochs {item} --record {record} --out ' + self.out + self.email] if self.fin else []

    def __enter__(self):
        from exopipe.phase3.config import CFG
        from exopipe.phase3.core import driver
        base = os.environ.get('TMPDIR') or tempfile.gettempdir()
        self.d = tempfile.mkdtemp(prefix=f'test_drive_{self.name}_', dir=base)
        self.out = os.path.join(self.d, 'out')
        self.jobs_root = os.path.join(self.d, 'jobs')
        self.state = os.path.join(self.d, 'slurm.json')
        os.environ['FAKE_SLURM_STATE'] = self.state
        chain = [c.replace('OUT', self.out).replace('FLAG', os.path.join(self.d, 'flag')) for c in self.chain]
        lines = [f"runner.JOBS_ROOT = {self.jobs_root!r}",
                 "runner.FREE_CORES_CMD = 'echo 0-4095'",
                 f"runner.CHAINS[epoch] = {chain!r}",
                 f"runner.CHAIN_FINALLY[epoch] = {self.closing()!r}",
                 "runner.CHAIN_REQUIRED_ROOTS[epoch] = ()",     # the fake nodes read no root (gate R-ROOTS: its own test)
                 f"driver.STEP_HEAD = {(STEP,)!r}"]
        for k in ('SBATCH', 'SQUEUE', 'SACCT', 'SCANCEL', 'SINFO', 'SRUN'):
            lines.append(f"driver.{k} = {f'{PY} {FAKE} {k.lower()}'!r}")
        drv = dict(PARTITIONS={'night': 'nightp', 'backlog': 'backp'}, NODE_POOL='nodeA,nodeB', SCRATCH_BOOK_BYTES=50e9,
                   SCRATCH_FLOOR_BYTES=10e9, RETRY=1,
                   STEP_RESOURCES={'default': {'cpus': 2, 'mem': '1G', 'time': '00:05:00'}})
        drv.update(self.drv)
        off = {'argv': ('-c', 'pass'), 'every_h': 0, 'tier': 'backlog', 'cpus': 1, 'mem': '1G', 'time': '00:01:00'}
        pers = {'tess-orbits': drv.pop('PERIODIC', off), 'serve-retire-sublst': dict(off, site_host='REVIEW_HOST'),
                'serve-retire-deep': dict(off, site_host='REVIEW_HOST')}
        pers.update(drv.pop('PERIODIC_MORE', {}))
        for name, spec in pers.items():
            lines.append(f"driver.PERIODIC[{name}] = {spec!r}")
        lines.append(f"retention.ROOT = {os.path.join(self.d, 'retention')!r}")   # the production records: scratch
        for k, v in drv.items():
            lines.append(f'driver.{k} = {v!r}')
        self.cfg = os.path.join(self.d, 'drive.cfg')
        with open(self.cfg, 'w') as f:
            f.write('\n'.join(lines) + '\n')
        CFG.reset()
        self.keys = CFG.paths.PRODUCTION_WRITES_ALLOWED           # a test's front end never has its key: it writes to the test folders
        CFG.paths.PRODUCTION_WRITES_ALLOWED = {k: v for k, v in self.keys.items() if k != 'front:epoch'}
        CFG.authorize([], out=self.d)
        CFG.apply_override_file(self.cfg)
        CFG.set('site.SCRATCH_ROOT', dict(CFG.site.SCRATCH_ROOT, nodeA='/scratchA', nodeB='/scratchB'))
        self._free = driver.free_bytes
        driver.free_bytes = lambda host, path: FREE.get(host)
        driver._NOT_READY.clear()
        driver._ALARMED.clear()
        FREE.clear()
        FREE.update(nodeA=1000e9, nodeB=1000e9)
        self.printed = []
        return self

    def __exit__(self, exc, *rest):
        from exopipe.phase3.config import CFG
        from exopipe.phase3.core import driver
        driver.free_bytes = self._free
        CFG.paths.PRODUCTION_WRITES_ALLOWED = self.keys
        CFG.reset()
        if exc is None:
            shutil.rmtree(self.d, ignore_errors=True)
        else:
            print(f'scratch kept: {self.d}')

    def tick(self, epochs=(), tier='backlog', dry=False):
        from exopipe.phase3.core import driver
        ps = driver.Pass(dry=dry, forward=['--config', self.cfg], out=self.printed.append)
        n0 = len(self.printed)
        driver.tick(ps, epochs, tier)
        return self.printed[n0:]

    def run_ready(self):
        return FS.run_ready(self.state)

    def jobs(self):
        return FS.jobs(self.state)

    def hour(self, epoch):
        from exopipe.phase3.core import driver
        return driver.load_hours().get(epoch) or json.load(open(driver.hour_path(epoch, finished=True)))

    def item(self, epoch):
        from exopipe.phase3.core import runner
        return runner.item_state(self.hour(epoch)['job'], epoch)

    def ran(self):
        p = os.path.join(self.out, 'ran.log')
        return [' '.join(l.split()[:-1]) for l in open(p)] if os.path.exists(p) else []

    def count(self, text):
        return sum(1 for l in self.ran() if l == text)


CHAIN3 = ['s1 --epochs {item} --out OUT --units 2', 's2 --epochs {item} --out OUT --units 2',
          's3 --epochs {item} --out OUT --units 2']


# `python -m exopipe.phase3 ...` without the front end's key: with it the front end's roots are the production folders
NO_KEY = ("import sys; from exopipe.phase3.config import CFG; CFG.paths.PRODUCTION_WRITES_ALLOWED.pop('front:epoch', None); "
          "from exopipe.phase3.cli import main; sys.exit(main())")


def _cli(*args, env=None):
    e = dict(os.environ)
    e['PYTHONPATH'] = REPO + (os.pathsep + e['PYTHONPATH'] if e.get('PYTHONPATH') else '')
    e.update(env or {})
    return subprocess.run([PY, '-c', NO_KEY] + list(args), cwd=REPO, env=e, capture_output=True, text=True,
                          timeout=300)


def test_chain_end_to_end_booking_and_window():
    from exopipe.phase3.core import driver
    with Scenario('e2e', CHAIN3, WINDOW_HOURS={'night': 24, 'backlog': 3}) as S:
        # nodeA: 100 GB free, nodeB 80 GB; each hour books 50 GB above a 10 GB floor -> two hours fit, a third waits
        FREE.update(nodeA=100e9, nodeB=80e9)
        S.tick(['03h_2026-01-01', '04h_2026-01-02', '05h_2026-01-03', '06h_2025-12-31'])
        hrs = driver.load_hours()
        assert hrs['05h_2026-01-03']['state'] == 'active' and hrs['05h_2026-01-03']['node'] == 'nodeA', hrs['05h_2026-01-03']
        assert hrs['04h_2026-01-02']['state'] == 'active' and hrs['04h_2026-01-02']['node'] == 'nodeB'
        w = hrs['03h_2026-01-01']
        assert w['state'] == 'waiting' and w['waiting_reason'].startswith('space:') and w['job'] is None, w
        assert hrs['06h_2025-12-31']['waiting_reason'].startswith('behind 03h_2026-01-01'), hrs['06h_2025-12-31']
        assert hrs['05h_2026-01-03']['booking'] == {'nodeA:/scratchA': 50e9}
        jobs = S.jobs()
        assert len(jobs) == 6, jobs
        by = {j['name']: j for j in jobs.values()}
        s = [by[f'exo3_05h_2026-01-03.s{k}'] for k in range(3)]
        assert s[0]['afterok'] == [] and s[0]['singleton'] and s[1]['afterok'] == [s[0]['id']] and s[2]['afterok'] == [s[1]['id']]
        for j in jobs.values():
            o = j['opts']
            assert o['partition'] == 'backp' and o['time'] == '00:05:00' and o['mem'] == '1G' and o['cpus-per-task'] == '2'
            assert '--requeue' in j['flags'] and o['nodelist'] in ('nodeA', 'nodeB') and o['open-mode'] == 'append'
            assert ' drive stage ' in j['cmd'] and '--cores none' in j['cmd']
            assert f'{FAKE} srun --ntasks=1 --nodes=1 --cpus-per-task=2 --export=ALL ' in j['cmd'], j['cmd']   # a job step
        # the runner's job record of the hour
        h = S.hour('05h_2026-01-03')
        from exopipe.phase3.core import runner
        j = runner.load_job(h['job'])
        assert j['chain'] == 'epoch' and len(j['chain_steps']) == 3 and '--resume' in j['forward_argv'], j
        assert j['nodes'] == [['nodeA', 1]]
        assert driver.step_forward(['--set', 'driver.RETRY=3', '--config', 'c', '--set', 'search.X=1', '--set', 'site.A=1']) \
            == ['--config', 'c', '--set', 'search.X=1', '--set', 'site.A=1']
        # run the jobs
        res = S.run_ready()
        assert [r[2] for r in res] == ['COMPLETED'] * 6, res
        it = S.item('05h_2026-01-03')
        assert it['status'] == 'done' and [e['status'] for e in it['steps']] == ['done'] * 3, it
        assert all(e['slurm_job'] and e['host'] and e['cores'] for e in it['steps']), it['steps']
        assert S.count('s2 05h_2026-01-03 u1 done') == 1
        out = S.tick()
        assert any(l.startswith('CLOSE 05h_2026-01-03') for l in out), out
        assert driver.load_hours()['05h_2026-01-03']['state'] == 'closing'
        assert driver.load_hours()['03h_2026-01-01']['state'] == 'waiting'          # bookings held while closing
        res = S.run_ready()
        assert sorted(r[1] for r in res) == ['exo3_04h_2026-01-02.fin', 'exo3_05h_2026-01-03.fin'], res
        fin = json.load(open(os.path.join(S.out, 'fin_05h_2026-01-03.json')))
        assert fin == {'chain_status': 'done', 'status': 'done', 'steps': ['done'] * 3, 'summary': 'COMPLETE (3 steps)',
                       'refused_by_cell': []}, fin
        out = S.tick()
        assert any(l.startswith('FINISH 05h_2026-01-03: done') for l in out), out
        # bookings released: 03h starts on nodeA, 06h on nodeB
        hrs = driver.load_hours()
        assert '05h_2026-01-03' not in hrs and hrs['03h_2026-01-01']['node'] == 'nodeA', hrs
        assert hrs['06h_2025-12-31']['state'] == 'active' and hrs['06h_2025-12-31']['node'] == 'nodeB'
        f = S.hour('05h_2026-01-03')
        assert f['state'] == 'finished' and f['booking'] == {} and f['released'] == {'nodeA:/scratchA': 50e9}
        assert all(s['acct'] and s['acct']['state'] == 'COMPLETED' and s['acct']['maxrss'] == 2048 * 1024
                   and s['acct']['nodes'] == 'nodeA' for s in f['submissions']), f['submissions']
        # `run status` reads the hour's job
        r = _cli('run', 'status', h['job'], '--cores', 'none', '--set', f'runner.JOBS_ROOT={S.jobs_root}')
        assert r.returncode == 0 and '05h_2026-01-03' in r.stdout and 'done' in r.stdout, r.stdout + r.stderr
        # a stage job run again after its step is done does nothing (requeue-safe)
        n = len(S.ran())
        r = _cli('drive', 'stage', h['job'], '05h_2026-01-03', '0', '--cores', 'none', '--config', S.cfg)
        assert r.returncode == 0 and 'already done' in r.stdout and len(S.ran()) == n, r.stdout + r.stderr
        # `drive status`
        r = _cli('drive', 'status', '--all', '--cores', 'none', '--config', S.cfg, env={'FAKE_SLURM_STATE': S.state})
        assert r.returncode == 0 and '05h_2026-01-03' in r.stdout and 'outcome done' in r.stdout, r.stdout + r.stderr
    # catch-up windows: newest night first, per tier; night hours use the night partition
    with Scenario('window', CHAIN3, WINDOW_HOURS={'night': 1, 'backlog': 2}) as S:
        S.tick(['01h_2026-02-01', '01h_2026-02-03', '02h_2026-02-02'])
        S.tick(['09h_2026-02-01', '10h_2026-02-01'], tier='night')
        hrs = driver.load_hours()
        st = {e: (h['state'], h['waiting_reason']) for e, h in hrs.items()}
        assert st['01h_2026-02-03'][0] == 'active' and st['02h_2026-02-02'][0] == 'active', st
        assert st['01h_2026-02-01'] == ('waiting', 'window: 2 of 2 backlog hours in flight'), st
        assert st['10h_2026-02-01'][0] == 'active' and st['09h_2026-02-01'] == ('waiting', 'window: 1 of 1 night hours in flight')
        parts = {j['name'].split('.')[0]: j['opts']['partition'] for j in S.jobs().values()}
        assert parts['exo3_10h_2026-02-01'] == 'nightp' and parts['exo3_01h_2026-02-03'] == 'backp', parts
    print('  1-2 chain end to end, booking, windows: ok')


def test_failed_parent_and_retry_limit():
    from exopipe.phase3.core import driver
    chain = ['s1 --epochs {item} --out OUT --units 2', 's2 --epochs {item} --out OUT --units 2 --fail-once FLAG',
             's3 --epochs {item} --out OUT --units 2']
    with Scenario('failonce', chain) as S:
        S.tick(['07h_2026-03-01'])
        res = S.run_ready()
        assert [(r[1].split('.')[-1], r[2]) for r in res] == [('s0', 'COMPLETED'), ('s1', 'FAILED')], res
        s3 = [j for j in S.jobs().values() if j['name'].endswith('.s2')][0]
        with FS.State(S.state) as st:
            assert FS.reason(st, s3) == 'DependencyNeverSatisfied'
        out = S.tick()
        assert any(l.startswith(f'CANCEL 07h_2026-03-01 Slurm jobs {s3["id"]}') for l in out), out
        assert any(l.startswith('SUBMIT 07h_2026-03-01') and 'stages 2..3' in l and 'resubmission 1 of 1' in l
                   for l in out), out
        assert S.jobs()[s3['id']]['state'] == 'CANCELLED'
        res = S.run_ready()
        assert [r[2] for r in res] == ['COMPLETED', 'COMPLETED'], res
        assert S.count('s1 07h_2026-03-01 u0 start') == 1 and S.count('s1 07h_2026-03-01 u1 start') == 1   # stage 1 not redone
        assert S.count('s2 07h_2026-03-01 u0 start') == 1 and S.count('s2 07h_2026-03-01 u0 skip') == 1    # its done unit skipped
        assert S.count('s2 07h_2026-03-01 u1 done') == 1
        it = S.item('07h_2026-03-01')
        assert it['status'] == 'done' and it['steps'][1]['attempt'] == 2, it
        S.tick()
        S.run_ready()
        S.tick()
        assert S.hour('07h_2026-03-01')['outcome'] == 'done' and S.hour('07h_2026-03-01')['failures'] == {'1': 1}
    chain = ['s1 --epochs {item} --out OUT --units 1', 's2 --epochs {item} --out OUT --units 2 --fail-always',
             's3 --epochs {item} --out OUT --units 1']
    with Scenario('limit', chain, RETRY=1) as S:
        S.tick(['08h_2026-03-02'])
        S.run_ready()
        S.tick()                                            # resubmission 1 of 1
        res = S.run_ready()
        assert [r[2] for r in res] == ['FAILED'], res
        out = S.tick()
        assert any(l.startswith('FAIL 08h_2026-03-02 at stage 2') for l in out), out
        assert any(l.startswith('CLOSE 08h_2026-03-02: chain failed') for l in out), out
        it = S.item('08h_2026-03-02')
        assert it['status'] == 'failed' and 'stage 2 (s2)' in it['failed_reason'], it
        res = S.run_ready()
        assert [r[1] for r in res] == ['exo3_08h_2026-03-02.fin'], res
        assert json.load(open(os.path.join(S.out, 'fin_08h_2026-03-02.json')))['chain_status'] == 'failed'
        S.tick()
        h = S.hour('08h_2026-03-02')
        assert h['state'] == 'finished' and h['outcome'] == 'failed', h
        assert not [j for j in S.jobs().values() if j['state'] == 'PENDING'], 'a job left pending'
    print('  3-4 failed parent resubmitted, retry limit: ok')


def test_refused_retry_and_no_input():
    from exopipe.phase3.core import driver
    chain = ['s1 --epochs {item} --out OUT --units 1', 's2 --epochs {item} --out OUT --units 2 --rc 2 --fail-once FLAG',
             's3 --epochs {item} --out OUT --units 1 --rc 3']
    with Scenario('refused', chain) as S:
        S.tick(['11h_2026-04-01'])
        res = S.run_ready()
        assert [r[3] for r in res] == [0, 2], res                  # drive stage exits 2 for a refused step
        out = S.tick()
        assert any(l.startswith('CLOSE 11h_2026-04-01: chain refused') for l in out), out
        assert any(l.startswith('CANCEL 11h_2026-04-01') for l in out), out
        S.run_ready()
        S.tick()
        h = S.hour('11h_2026-04-01')
        assert h['state'] == 'finished' and h['outcome'] == 'refused' and h['failures'] == {}, h
        # drive retry: from the refused stage, earlier stages and finished units kept
        driver.request('retry', ['11h_2026-04-01'])
        out = S.tick()
        assert any(l.startswith('RETRY 11h_2026-04-01') for l in out) and any('stages 2..3' in l for l in out), out
        S.run_ready()
        S.tick()
        S.run_ready()
        S.tick()
        h = S.hour('11h_2026-04-01')
        assert h['outcome'] == 'done', h
        it = S.item('11h_2026-04-01')
        assert [e['status'] for e in it['steps']] == ['done', 'done', 'no-input'] and it['status'] == 'done', it
        assert S.count('s1 11h_2026-04-01 u0 start') == 1 and S.count('s2 11h_2026-04-01 u0 skip') == 1
        assert json.load(open(os.path.join(S.out, 'fin_11h_2026-04-01.json')))['chain_status'] == 'done'
    print('  5 refused, retry, no-input: ok')


def test_requeue_kill_mid_stage():
    """The requeue test: a stage killed while its step runs resumes from its records without redoing finished units."""
    chain = ['s1 --epochs {item} --out OUT --units 2', 's2 --epochs {item} --out OUT --units 4 --sleep 0.7',
             's3 --epochs {item} --out OUT --units 1']
    with Scenario('requeue', chain, RETRY=2) as S:
        S.tick(['12h_2026-05-01'])
        by = {j['name'].split('.')[-1]: j['id'] for j in S.jobs().values()}
        FS.wait(S.state, by['s0'], FS.start(S.state, by['s0']))
        p = FS.start(S.state, by['s1'])
        rec2 = os.path.join(S.out, '_records', 's2', '12h_2026-05-01_u2.json')     # units 0 and 1 done, unit 2 running
        t0 = time.time()
        while not (os.path.exists(rec2) and json.load(open(rec2))['status'] == 'running'):
            assert time.time() - t0 < 120 and p.poll() is None, 'stage 2 did not reach its second unit'
            time.sleep(0.05)
        r = subprocess.run([PY, FAKE, 'scancel', by['s1']], capture_output=True, text=True)
        assert r.returncode == 0, r.stderr
        rc = FS.wait(S.state, by['s1'], p)
        assert rc != 0 and S.jobs()[by['s1']]['state'] == 'CANCELLED', rc
        it = S.item('12h_2026-05-01')
        assert it['steps'][1]['status'] == 'interrupted' and it['status'] == 'error', it
        assert S.count('s2 12h_2026-05-01 u2 interrupted') == 1, S.ran()
        out = S.tick()
        assert any('stage 2 (s2) ended interrupted; resubmission 1 of 2' in l for l in out), out
        assert S.jobs()[by['s2']]['state'] == 'CANCELLED'       # the old stage 3 job (pending on the killed one)
        res = S.run_ready()
        assert [r[2] for r in res] == ['COMPLETED', 'COMPLETED'], res
        for u in (0, 1):
            assert S.count(f's2 12h_2026-05-01 u{u} start') == 1 and S.count(f's2 12h_2026-05-01 u{u} skip') == 1, S.ran()
        assert S.count('s2 12h_2026-05-01 u2 start') == 2 and S.count('s2 12h_2026-05-01 u2 done') == 1
        assert S.count('s2 12h_2026-05-01 u3 done') == 1 and S.count('s1 12h_2026-05-01 u0 start') == 1
        it = S.item('12h_2026-05-01')
        assert it['status'] == 'done' and it['steps'][1]['attempt'] == 2, it
        S.tick()
        S.run_ready()
        S.tick()
        assert S.hour('12h_2026-05-01')['outcome'] == 'done'
    print('  6 requeue: killed stage resumed from its records: ok')


def test_sbatch_refused_squeue_failed():
    from exopipe.phase3.config import CFG
    from exopipe.phase3.core import driver
    with Scenario('sbatchfail', CHAIN3) as S:
        with FS.State(S.state) as st:
            st['refuse_sbatch'] = True
        out = S.tick(['13h_2026-06-01'])
        assert any('sbatch of 13h_2026-06-01 stage 1 refused' in l for l in out), out
        h = driver.load_hours()['13h_2026-06-01']
        assert h['state'] == 'active' and h['submissions'] == [] and h['failures'] == {}, h
        with FS.State(S.state) as st:
            st['refuse_sbatch'] = False
        out = S.tick()
        assert any('first submission from stage 1' in l for l in out) and len(S.jobs()) == 3, out
        CFG.set('driver.SQUEUE', 'false')
        n = len(S.jobs())
        S.run_ready()                                       # stage jobs end; with squeue failing nothing is acted on
        out = S.tick(['14h_2026-06-01'])
        assert any('squeue failed' in l for l in out) and len(S.jobs()) == n, out
        assert driver.load_hours()['14h_2026-06-01']['state'] == 'waiting'
    print('  7 sbatch refused, squeue failed: ok')


def test_discovery():
    from exopipe.phase3.config import CFG
    from exopipe.phase3.core import driver
    with Scenario('discover', CHAIN3, FIRST_NIGHT='2026-01-01') as S:
        p2 = os.path.join(S.d, 'p2')
        CFG.set('paths.PHASE2_ROOT', p2)

        def run(lst, date, name, rec):
            d = os.path.join(p2, lst, date, name, 'QA')
            os.makedirs(d)
            if rec is not None:
                json.dump(rec, open(os.path.join(d, 'email_deferred.json'), 'w'))
        run('07h', '2026-01-03', 'Science_20260104_000000', {'lst': '07h', 'date': '2026-01-03'})
        run('07h', '2026-01-02', 'Science_20260103_000000', None)                       # Phase 2 not ended
        run('07h', '2025-12-31', 'Science_20260101_000000', {'lst': '07h', 'date': '2025-12-31'})   # before FIRST_NIGHT
        run('08h', '2026-01-03', 'Science_20260104_000000', {'lst': '09h', 'date': '2026-01-03'})   # names another hour
        run('09h', '2026-01-03', 'Science_20260104_000000', {'lst': '09h', 'date': '2026-01-03'})
        run('09h', '2026-01-03', 'Science_20260105_000000', None)                       # the latest run has not ended
        S.tick()
        hrs = driver.load_hours()
        assert sorted(hrs) == ['07h_2026-01-03'] and hrs['07h_2026-01-03']['tier'] == 'night', hrs
        assert {j['opts']['partition'] for j in S.jobs().values()} == {'nightp'}
        S.tick()
        assert sorted(driver.load_hours()) == ['07h_2026-01-03']                         # found once
        # back-off: an hour not ready is looked at again only after its delay (POLL_S 60 s, doubling, capped)
        NR = '07h_2026-01-02'
        assert driver._NOT_READY[NR][1] == 60 and sorted(driver._NOT_READY) == ['07h_2026-01-02', '08h_2026-01-03',
                                                                                 '09h_2026-01-03'], driver._NOT_READY
        looks, orig = [], driver.phase2_ready
        driver.phase2_ready = lambda lst, date: (looks.append(f'{lst}_{date}'), orig(lst, date))[1]
        try:
            S.tick()
            assert looks == [], looks
            driver._NOT_READY[NR] = (0, 60)
            S.tick()
            assert looks == [NR] and driver._NOT_READY[NR][1] == 120, (looks, driver._NOT_READY[NR])
            CFG.set('driver.DISCOVER_BACKOFF_MAX_S', 100)
            driver._NOT_READY[NR] = (0, 120)
            S.tick()
            assert driver._NOT_READY[NR][1] == 100                                       # the cap
            json.dump({'lst': '07h', 'date': '2026-01-02'},
                      open(os.path.join(p2, '07h', '2026-01-02', 'Science_20260103_000000', 'QA', 'email_deferred.json'), 'w'))
            S.tick()
            assert NR not in driver.load_hours()                                         # ready, but not looked at yet
            driver._NOT_READY[NR] = (0, 100)
            S.tick()
            assert NR in driver.load_hours() and NR not in driver._NOT_READY, driver._NOT_READY
        finally:
            driver.phase2_ready = orig
    print('  8, 16 discovery and its back-off: ok')


def test_periodic():
    per = {'argv': ('-c', 'pass'), 'every_h': 24, 'tier': 'backlog', 'cpus': 1, 'mem': '1G', 'time': '00:01:00'}
    with Scenario('periodic', CHAIN3, PERIODIC=per) as S:
        from exopipe.phase3.core import driver
        out = S.tick()
        assert any(l.startswith('PERIODIC tess-orbits: due') for l in out), out
        j = [j for j in S.jobs().values() if j['name'] == 'exo3_periodic.tess-orbits']
        assert len(j) == 1 and j[0]['opts']['partition'] == 'backp' and j[0]['opts']['time'] == '00:01:00', j
        S.tick()
        assert len(S.jobs()) == 1                                # pending: not submitted again
        S.run_ready()
        S.tick()
        st = json.load(open(os.path.join(driver.root(), 'periodic.json')))['tess-orbits']
        assert st['acct']['state'] == 'COMPLETED' and len(S.jobs()) == 1, st          # accounted, not due
        st['submitted'] = '2000-01-01T00:00:00Z'
        driver._wjson(os.path.join(driver.root(), 'periodic.json'), {'tess-orbits': st})
        S.tick()
        assert len(S.jobs()) == 2                                # due again after its period
    per = dict(per, argv=('-c', 'raise SystemExit(5)'))
    with Scenario('periodicfail', CHAIN3, PERIODIC=per) as S:
        S.tick()
        S.run_ready()
        out = S.tick()
        assert any(l.startswith('ALARM periodic tess-orbits') and 'FAILED' in l for l in out), out
    # production config: the TESS refresh daily under the driver; the reader keeps refreshing until the cutover starts the loop
    from exopipe.phase3.config.steps.drive import driver as D
    from exopipe.phase3.config.steps.pages import pages_deep
    assert D.PERIODIC['tess-orbits']['every_h'] == 24 and pages_deep.TESS_REFRESH_IN_READER is True
    print('  9 periodic jobs: ok')


def test_lock_and_dry_run_cli():
    from exopipe.phase3.config import CFG
    from exopipe.phase3.core import driver
    from exopipe.phase3.core.record import Refusal
    with Scenario('lock', CHAIN3) as S:
        lk = driver.Lock()
        e = raises(Refusal, driver.Lock)
        assert isinstance(e, driver.LockHeld) and 'another driver holds' in str(e) and f'pid {os.getpid()}' in str(e), e
        r = _cli('drive', 'tick', '--cores', 'none', '--config', S.cfg, env={'FAKE_SLURM_STATE': S.state})
        assert r.returncode == driver.EXIT_LOCK_HELD == 75 and 'LOCK HELD: drive tick' in r.stderr, (r.returncode, r.stderr)
        assert FS.jobs(S.state) == {}, 'a refused driver submitted'
        lk.release()
        driver.Lock().release()
        # the dry run: a real CLI process, the local host's scratch disk, nothing submitted or written
        host = socket.gethostname().split('.')[0]
        cfg2 = os.path.join(S.d, 'dry.cfg')
        with open(S.cfg) as f:
            text = f.read()
        roots = dict(CFG.site.SCRATCH_ROOT, **{host: S.d})
        with open(cfg2, 'w') as f:
            f.write(text + f"site.SCRATCH_ROOT = {roots!r}\ndriver.SCRATCH_BOOK_BYTES = 1.0\ndriver.SCRATCH_FLOOR_BYTES = 0.0\n")
        jobs_before = os.listdir(S.jobs_root) if os.path.isdir(S.jobs_root) else []
        with FS.State(S.state) as st:
            st['partitions'] = ['nightp', 'backp', 'testp']
        r = _cli('drive', 'tick', '--dry-run', '--epochs', '15h_2026-07-01', '--nodes', host, '--partition', 'testp',
                 '--cores', 'none', '--config', cfg2, env={'FAKE_SLURM_STATE': S.state})
        assert r.returncode == 0, r.stdout + r.stderr
        o = r.stdout
        assert f'DRY-RUN START 15h_2026-07-01 (backlog) on {host}' in o and 'DRY-RUN SUBMIT 15h_2026-07-01' in o, o
        assert o.count('--partition=testp') == 3 and o.count('--dependency=') == 3 and 'step 3: s3 --epochs 15h_2026-07-01' in o, o
        assert FS.jobs(S.state) == {}, 'the dry run submitted'
        now = os.listdir(S.jobs_root) if os.path.isdir(S.jobs_root) else []
        assert now == jobs_before == ['_driver'] and os.listdir(os.path.join(S.jobs_root, '_driver')) == ['LOCK'], now
    print('  10 lock, dry run: ok')


def test_retry_keeps_node_and_reruns_no_input():
    from exopipe.phase3.core import driver
    # the runner's retry rule, both chain kinds (runner._run_item)
    st = lambda *a: {'steps': [{'status': x} for x in a]}       # noqa: E731
    assert driver.resume_steps({'chain_steps': [['s']] * 4}, st('done', 'no-input', 'done', 'error')) == [1, 3]
    assert driver.resume_steps({'chain_steps': [['s']] * 5, 'cell_refusals': True},
                               st('done', 'no-input', 'cells-refused', 'done', 'error')) == [1, 2, 3, 4]
    assert driver.resume_steps({'chain_steps': [['s']] * 4, 'cell_refusals': True}, st('done', 'error')) == [1, 2, 3]
    # a done step after a not-allowed one keeps its products (runner.rerun_steps); after a cells-refused one it runs again
    assert driver.resume_steps({'chain_steps': [['s']] * 5, 'cell_refusals': True, 'not_allowed_goes_on': True},
                               st('done', 'not-allowed', 'done', 'no-input', 'not-allowed')) == [1, 3, 4]
    assert driver.resume_steps({'chain_steps': [['s']] * 5, 'cell_refusals': True, 'not_allowed_goes_on': True},
                               st('not-allowed', 'done', 'cells-refused', 'done', 'done')) == [0, 2, 3, 4]
    assert driver.resume_steps({'chain_steps': [['s']] * 2, 'cell_refusals': True}, st('done', 'done')) == []
    chain = ['s1 --epochs {item} --out OUT --units 1', 's2 --epochs {item} --out OUT --units 1 --rc 3',
             's3 --epochs {item} --out OUT --units 1 --rc 2 --fail-once FLAG']
    E, E2 = '23h_2026-08-10', '22h_2026-08-09'
    with Scenario('retrynode', chain) as S:
        FREE.update(nodeA=200e9, nodeB=100e9)
        S.tick([E])
        S.run_ready()
        S.tick()
        S.run_ready()
        S.tick()
        h = S.hour(E)
        assert h['state'] == 'finished' and h['outcome'] == 'refused' and h['node'] == 'nodeA', h
        # nodeB now has far more room, nodeA too little: the retried hour keeps nodeA and waits; E2 is not held back
        FREE.update(nodeA=20e9, nodeB=1000e9)
        driver.request('retry', [E])
        out = S.tick([E2])
        assert any(l.startswith(f'RETRY {E}') and 'steps 2,3 run again' in l for l in out), out
        hrs = driver.load_hours()
        assert hrs[E]['state'] == 'waiting' and hrs[E]['node'] == 'nodeA' and 'keeps nodeA' in hrs[E]['waiting_reason'], hrs[E]
        assert hrs[E2]['state'] == 'active' and hrs[E2]['node'] == 'nodeB', hrs[E2]
        FREE.update(nodeA=200e9)
        out = S.tick()
        assert any(l.startswith(f'SUBMIT {E} (backlog, node nodeA') and 'stages 2..3' in l and 'retry requested' in l
                   for l in out), out
        assert {j['opts']['nodelist'] for j in S.jobs().values() if j['name'].startswith(f'exo3_{E}.')} == {'nodeA'}
        for _ in range(3):
            S.run_ready()
            S.tick()
        h = S.hour(E)
        assert h['outcome'] == 'done' and h['node'] == 'nodeA', h
        it = S.item(E)
        assert [e['status'] for e in it['steps']] == ['done', 'no-input', 'done'] and it['status'] == 'done', it
        assert S.count(f's1 {E} u0 start') == 1 and S.count(f's1 {E} u0 skip') == 0          # done: not run again
        assert S.count(f's2 {E} u0 start') == 1 and S.count(f's2 {E} u0 skip') == 1          # no-input: run again
    print('  11 retry keeps the node; the runner\'s retry rule: ok')


def test_retry_repins_code():
    """`drive retry --code COMMIT` (FINDING-20261214-V2-CHAIN-RETRY-RERUNS-DONE-STEPS): the request carries the full sha;
    the driver re-pins the hour's runner job to it before its steps run again (runner.repin_code), keeps the earlier pin
    and notes it in the hour."""
    from exopipe.phase3.config import CFG
    from exopipe.phase3.core import driver, runner
    chain = ['s1 --epochs {item} --out OUT --units 1', 's2 --epochs {item} --out OUT --units 1 --rc 2 --fail-once FLAG']
    E = '21h_2026-08-11'
    with Scenario('repin', chain) as S:
        repo = os.path.join(S.d, 'repo')
        os.makedirs(repo)
        open(os.path.join(repo, 'x.txt'), 'w').write('x\n')
        g = lambda *a: subprocess.run(['git', '-C', repo] + list(a), check=True, capture_output=True,  # noqa: E731
                                      text=True).stdout.strip()
        subprocess.run(['git', 'init', '-q', repo], check=True, capture_output=True)
        g('add', '-A')
        g('-c', 'user.name=t', '-c', 'user.email=t@t', 'commit', '-q', '-m', 'one')
        sha = g('rev-parse', 'HEAD')
        CFG.set('runner.CODE_REPO', repo)
        CFG.set('runner.CODE_WORKTREES_ROOT', os.path.join(S.d, '_code'))
        S.tick([E])
        S.run_ready()
        S.tick()
        S.run_ready()
        S.tick()
        h = S.hour(E)
        assert h['state'] == 'finished' and h['outcome'] == 'refused', h
        assert runner.load_job(h['job']).get('code_commit') is None
        p = driver.request('retry', [E], code=sha)
        assert json.load(open(p))['code'] == sha
        out = S.tick()
        assert any(l.startswith(f'RETRY {E}') and f'code {sha[:12]}' in l for l in out), out
        j = runner.load_job(h['job'])
        assert j['code_commit'] == sha and j['code_root'] == os.path.join(S.d, '_code', sha), j
        assert j['code_previous'] == [{'code_commit': None, 'code_root': None, 'until': j['code_previous'][0]['until']}]
        assert any(f'code re-pinned to {sha}' in str(n) for n in driver.load_hours()[E].get('notes') or []), \
            driver.load_hours()[E]
        for root, dirs, files in os.walk(os.path.join(S.d, '_code')):      # the read-only worktree: let the scratch go
            os.chmod(root, 0o755)
    print('  12 drive retry --code re-pins the hour\'s job: ok')


def test_save_each_submission():
    from exopipe.phase3.core import driver
    with Scenario('persist', CHAIN3) as S:
        orig = driver.periodic

        def boom(ps):
            raise RuntimeError('a failure later in the pass')
        driver.periodic = boom
        try:
            raises(RuntimeError, S.tick, ['16h_2026-08-01'])
        finally:
            driver.periodic = orig
        h = driver.load_hours()['16h_2026-08-01']
        assert h['state'] == 'active' and h['job'] and len(h['submissions']) == 3, h
        S.tick()
        assert len(S.jobs()) == 3 and sorted(os.listdir(S.jobs_root)) == sorted(['_driver', h['job']]), S.jobs()
    print('  12 hour saved after each submission: ok')


def test_node_down_rebook():
    from exopipe.phase3.core import driver
    E = '17h_2026-08-02'
    with Scenario('nodedown', CHAIN3) as S:
        FREE.update(nodeA=1000e9, nodeB=500e9)
        S.tick([E])
        old = {j['id'] for j in S.jobs().values()}
        assert driver.load_hours()[E]['node'] == 'nodeA'
        with FS.State(S.state) as st:
            st['nodes'] = {'nodeA': 'drained'}
        out = S.tick()
        assert any(l.startswith(f'CANCEL {E} Slurm jobs') for l in out), out
        assert any(l.startswith(f'REBOOK {E}') and 'drained' in l and 'ReqNodeNotAvail' in l and 'no stage has run' in l
                   for l in out), out
        h = driver.load_hours()[E]
        assert h['state'] == 'active' and h['node'] == 'nodeB' and h['rebooked'][0]['node'] == 'nodeA', h
        assert all(S.jobs()[i]['state'] == 'CANCELLED' for i in old)
        new = {j['name'].split('.')[-1]: j for j in S.jobs().values() if j['id'] not in old}
        assert {j['opts']['nodelist'] for j in new.values()} == {'nodeB'} and len(new) == 3, new
        # stage 1 runs on nodeB; then nodeB goes down: the hour keeps nodeB (its scratch) and waits, holding no window place
        FS.wait(S.state, new['s0']['id'], FS.start(S.state, new['s0']['id']))
        with FS.State(S.state) as st:
            st['nodes'] = {'nodeA': 'drained', 'nodeB': 'down*'}
        out = S.tick(['18h_2026-08-01'])
        assert any(l.startswith(f'REBOOK {E}') and 'down*' in l and 'it waits for that node' in l for l in out), out
        hrs = driver.load_hours()
        assert hrs[E]['state'] == 'waiting' and hrs[E]['node'] == 'nodeB' and 'keeps nodeB' in hrs[E]['waiting_reason'], hrs[E]
        assert 'nodeA: Slurm reports it drained' in hrs['18h_2026-08-01']['waiting_reason'], hrs['18h_2026-08-01']
        assert not [j for j in S.jobs().values() if j['state'] == 'PENDING'], 'a job left pending'
        with FS.State(S.state) as st:
            st['nodes'] = {}
        out = S.tick()
        assert any(l.startswith(f'SUBMIT {E} (backlog, node nodeB') and 'stages 2..3' in l for l in out), out
        for _ in range(3):
            S.run_ready()
            S.tick()
        assert S.hour(E)['outcome'] == 'done' and S.count(f's1 {E} u0 start') == 1
    print('  13 pending on a drained/down node: rebooked or waits for its node: ok')


def test_closing_job_failures():
    from exopipe.phase3.core import driver
    E = '19h_2026-08-03'
    with Scenario('fin', CHAIN3, RETRY=1) as S:
        S.tick([E])
        S.run_ready()
        with FS.State(S.state) as st:
            st['refuse_sbatch'] = True
        out = S.tick()
        assert any(l.startswith(f'CLOSE {E}') for l in out) and any('closing job refused' in l for l in out), out
        for _ in range(3):
            out = S.tick()
            assert any('the closing job is not in Slurm (its sbatch was refused)' in l for l in out), out
        h = driver.load_hours()[E]
        assert h['state'] == 'closing' and h['fin_failures'] == 0, h
        with FS.State(S.state) as st:
            st['refuse_sbatch'] = False
        S.tick()
        # a closing job that ends without finishing its steps (cancelled before it ran) counts one failure
        fin = [j['id'] for j in S.jobs().values() if j['name'].endswith('.fin')]
        assert len(fin) == 1, fin
        subprocess.run([PY, FAKE, 'scancel', fin[0]], check=True)
        out = S.tick()
        assert any(f'closing job {fin[0]} ended without finishing its steps (failure 1' in l for l in out), out
        fin2 = [j['id'] for j in S.jobs().values() if j['name'].endswith('.fin') and j['id'] != fin[0]]
        subprocess.run([PY, FAKE, 'scancel', fin2[0]], check=True)
        out = S.tick()
        assert any(l.startswith(f'FINISH {E}') and 'closing steps unfinished after 2 jobs' in l for l in out), out
    with Scenario('findrain', CHAIN3) as S:
        FREE.update(nodeA=1000e9, nodeB=500e9)
        S.tick([E])
        S.run_ready()
        S.tick()                                             # the closing job, on nodeA
        fin = [j for j in S.jobs().values() if j['name'].endswith('.fin')]
        assert len(fin) == 1 and fin[0]['opts']['nodelist'] == 'nodeA', fin
        with FS.State(S.state) as st:
            st['nodes'] = {'nodeA': 'drained'}
        out = S.tick()
        assert any(l.startswith(f'CANCEL {E} Slurm jobs {fin[0]["id"]}') for l in out), out
        assert any(l.startswith(f'CLOSE {E}') and 'rebooked' in l and 'on nodeB' in l for l in out), out
        fin2 = [j for j in S.jobs().values() if j['name'].endswith('.fin') and j['id'] != fin[0]['id']]
        assert len(fin2) == 1 and fin2[0]['opts']['nodelist'] == 'nodeB', fin2
        S.run_ready()
        S.tick()
        h = S.hour(E)
        assert h['state'] == 'finished' and h['outcome'] == 'done' and h['fin_failures'] == 0, h
    print('  14 closing job: refused sbatch not counted, ended jobs counted, rebooked off a drained node: ok')


def test_closing_step_that_kills_its_job():
    E = '19h_2026-08-04'

    def closing(S, jobs):
        """Run the hour with one closing job per pass; returns its 'finally' entries after each."""
        S.tick([E])
        S.run_ready()
        seen = []
        for _ in range(jobs):
            S.tick()
            S.run_ready()
            seen.append([dict(e) for e in S.item(E)['finally']])
        return seen
    made = 'peel --epochs {item} --out OUT --units 1 --kill-job '
    # two killed jobs (RETRY = 2), then the step is given up and the last closing step still runs
    with Scenario('killfin', CHAIN3, fin=[made + '9'], RETRY=2) as S:
        seen = closing(S, 3)
        assert [[(e['name'], e['status'], e['tries']) for e in s] for s in seen] == [
            [('peel', 'running', 1)], [('peel', 'running', 2)], [('peel', 'error', 2), ('fin', 'done', 1)]], seen
        assert '2 closing jobs of this hour ended without finishing' in seen[-1][0]['reason'] \
            and '2 of them in this step' in seen[-1][0]['reason'], seen[-1]
        assert S.count(f'peel {E} started') == 2 and S.count(f'fin {E} done') == 1, S.ran()
        assert os.path.isfile(os.path.join(S.out, f'fin_{E}.json'))
        out = S.tick()
        assert any(l.startswith(f'FINISH {E}') and 'closing steps ended' in l for l in out), out
    # killed once: the second job runs it to its end
    with Scenario('killonce', CHAIN3, fin=[made + '1'], RETRY=2) as S:
        seen = closing(S, 2)
        assert [(e['name'], e['status'], e['tries']) for e in seen[-1]] == [('peel', 'done', 2), ('fin', 'done', 1)], seen
    # the last closing step is never given up: the hour ends without it only by the closing jobs' own limit
    with Scenario('killlast', CHAIN3, RETRY=1) as S:
        from exopipe.phase3.config import CFG
        CFG.set('runner.CHAIN_FINALLY', {'epoch': [made.replace('OUT', S.out) + '9']})
        seen = closing(S, 2)
        assert [(e['name'], e['status'], e['tries']) for e in seen[-1]] == [('peel', 'running', 2)], seen
        out = S.tick()
        assert any(l.startswith(f'FINISH {E}') and 'closing steps unfinished after 2 jobs' in l for l in out), out
    print('  24 closing step that kills its job: given up after RETRY jobs, the email step still runs: ok')


def _closing_jobs(S, epoch, plan):
    """Run the hour's chain, then one closing job per entry of ``plan``: 'run'; 'lost' (the job dies on its node before it
    runs anything); 'stop NAME' (SIGTERM once step NAME runs). Then two passes more. Returns the number of closing jobs."""
    S.tick([epoch])
    S.run_ready()
    for what in plan:
        S.tick()
        mine = [j['id'] for j in S.jobs().values() if j['name'].endswith('.fin') and j['state'] == 'PENDING']
        assert len(mine) == 1, (plan, what, mine)
        if what == 'run':
            S.run_ready()
        elif what == 'lost':
            with FS.State(S.state) as st:
                st['jobs'][mine[0]].update(state='NODE_FAIL', rc=1)
        else:
            step = what.split()[1]
            began = lambda: sum(l.startswith(f'{step} {epoch} ') and l.endswith((' start', ' started')) for l in S.ran())
            n0, t0 = began(), time.time()
            p = FS.start(S.state, mine[0])
            while began() == n0:
                assert time.time() - t0 < 120 and p.poll() is None, f'{step} did not start'
                time.sleep(0.05)
            subprocess.run([PY, FAKE, 'scancel', mine[0]], check=True)
            FS.wait(S.state, mine[0], p)
    for _ in range(2):
        S.tick()
        S.run_ready()
    return sum(j['name'].endswith('.fin') for j in S.jobs().values())


def test_one_email_whatever_the_closing_jobs_lose():
    from exopipe.phase3.core import driver
    E = '19h_2026-08-05'
    peel, slow = 'peel --epochs {item} --out OUT --units 1', ' --sleep 3'
    cases = [
        # what, RETRY, the measurements' step, the email's options, closing jobs, (status, runs, jobs lost) of the measurements
        ('a job lost before any step, then two killed', 2, peel + ' --kill-job 9', '', ['lost', 'run', 'run'], ('error', 1, 2)),
        ('killed twice, then the email\'s job lost', 2, peel + ' --kill-job 9', '', ['run', 'run', 'lost', 'run'], ('error', 2, 3)),
        ('killed twice, then in the email', 2, peel + ' --kill-job 9', ' --kill-job 1', ['run'] * 4, ('error', 2, 2)),
        ('two jobs lost before any step', 2, peel, '', ['lost', 'lost', 'run'], ('error', 0, 2)),
        ('RETRY 2, killed every time', 2, peel + ' --kill-job 9', '', ['run'] * 3, ('error', 2, 2)),
        ('RETRY 1, killed every time', 1, peel + ' --kill-job 9', '', ['run'] * 2, ('error', 1, 1)),
        ('RETRY 1, killed, then the email\'s job lost', 1, peel + ' --kill-job 9', '', ['run', 'lost', 'run'], ('error', 1, 2)),
        ('RETRY 0, killed every time', 0, peel + ' --kill-job 9', '', ['run'] * 2, ('error', 1, 1)),
        ('RETRY 0, nothing lost', 0, peel, '', ['run'], ('done', 1, 0)),
        ('a job lost, then a good one', 2, peel, '', ['lost', 'run'], ('done', 1, 0)),
        ('SIGTERM in the measurements', 2, peel + slow, '', ['stop peel', 'run'], ('interrupted', 1, 0)),
        ('SIGTERM in the email', 2, peel, slow, ['stop fin', 'run'], ('done', 1, 0)),
        ('SIGTERM in the email, too late', 2, peel, slow + ' --ignore-term', ['stop fin'], ('done', 1, 0)),
    ]
    for what, retry, first, email, plan, (status, runs, lost) in cases:
        with Scenario('oneemail', CHAIN3, fin=[first], email=email, RETRY=retry) as S:
            n = _closing_jobs(S, E, plan)
            fin = S.item(E)['finally']
            assert S.count(f'fin {E} done') == 1, (what, S.count(f'fin {E} done'), fin)
            assert n == len(plan), (what, n)
            assert [e['name'] for e in fin] == ['peel', 'fin'] and [e['status'] for e in fin] == [status, 'done'], (what, fin)
            assert sum(l in (f'peel {E} started', f'peel {E} u0 start') for l in S.ran()) == runs, (what, S.ran())
            assert S.hour(E)['state'] == 'finished', (what, S.hour(E))
            if status == 'error':
                assert f'{lost} closing job' in fin[0]['reason'] and f'{runs} of them in this step' in fin[0]['reason'], fin[0]
            elif status == 'interrupted':
                assert 'SIGTERM' in fin[0]['reason'], fin[0]
    # `drive retry` of such an hour: the count starts again, and the measurements run
    with Scenario('oneretry', CHAIN3, fin=[peel + ' --kill-job 1'], RETRY=1) as S:
        assert _closing_jobs(S, E, ['run', 'run']) == 2 and S.item(E)['finally'][0]['status'] == 'error'
        assert S.item(E)[driver.CLOSING_LOST] == 1, S.item(E)
        driver.request('retry', [E])
        for _ in range(2):
            S.tick()
            S.run_ready()
        assert [e['status'] for e in S.item(E)['finally']] == ['done', 'done'], S.item(E)['finally']
        assert driver.CLOSING_LOST not in S.item(E), S.item(E)
    # the same when the retry runs a refused stage again first
    chain = [CHAIN3[0], 's2 --epochs {item} --out OUT --units 1 --rc 2 --fail-once FLAG']
    with Scenario('stageretry', chain, fin=[peel + ' --kill-job 1'], RETRY=1) as S:
        assert _closing_jobs(S, E, ['run', 'run']) == 2 and S.hour(E)['outcome'] == 'refused', S.hour(E)
        assert S.item(E)[driver.CLOSING_LOST] == 1 and S.item(E)['finally'][0]['status'] == 'error', S.item(E)
        driver.request('retry', [E])
        for _ in range(4):
            S.tick()
            S.run_ready()
        assert S.hour(E)['outcome'] == 'done' and [e['status'] for e in S.item(E)['finally']] == ['done', 'done'], S.item(E)
        assert driver.CLOSING_LOST not in S.item(E), S.item(E)
    # Slurm puts the killed job back in the queue under its own number, so advance never sees it end: the step's tries count
    with Scenario('requeued', CHAIN3, fin=[peel + ' --kill-job 9'], RETRY=2) as S:
        S.tick([E])
        S.run_ready()
        S.tick()
        mine, = [j['id'] for j in S.jobs().values() if j['name'].endswith('.fin')]
        for _ in range(3):
            assert S.count(f'fin {E} done') == 0, S.ran()
            FS.wait(S.state, mine, FS.start(S.state, mine))
            with FS.State(S.state) as st:
                st['jobs'][mine].update(state='PENDING', rc=None)
        fin = S.item(E)['finally']
        assert S.count(f'fin {E} done') == 1 and S.count(f'peel {E} started') == 2, S.ran()
        assert [e['status'] for e in fin] == ['error', 'done'] and driver.CLOSING_LOST not in S.item(E), S.item(E)
        assert '2 closing jobs of this hour' in fin[0]['reason'], fin[0]
    # an email that kills every job of it: RETRY resubmissions of its own, then the hour ends
    for retry, jobs in ((0, 2), (1, 3), (2, 5)):
        with Scenario('noemail', CHAIN3, fin=[peel + ' --kill-job 9'], email=' --kill-job 99', RETRY=retry) as S:
            assert _closing_jobs(S, E, ['run'] * jobs) == jobs, retry
            assert S.hour(E)['state'] == 'finished' and S.hour(E)['fin_failures'] == jobs, S.hour(E)
            assert S.count(f'peel {E} started') == max(1, retry) and S.count(f'fin {E} started') == retry + 1, S.ran()
    print('  24b one email in every order of lost and stopped closing jobs: ok')


def test_accounting_before_finished():
    from exopipe.phase3.core import driver
    E = '20h_2026-08-04'
    with Scenario('acct', CHAIN3) as S:
        S.tick([E])
        S.run_ready()
        S.tick()
        S.run_ready()
        fin = [j['id'] for j in S.jobs().values() if j['name'].endswith('.fin')][0]
        with FS.State(S.state) as st:
            st['sacct_hide'] = [fin]                         # slurmdbd has not recorded the closing job yet
        out = S.tick()
        assert any(l.startswith(f'FINISH {E}: done') for l in out), out
        h = driver.load_hours()[E]
        assert h['state'] == 'accounting' and h['booking'] == {} and not os.path.exists(driver.hour_path(E, True)), h
        assert [x['acct'] is None for x in h['submissions']] == [False, False, False, True], h['submissions']
        with FS.State(S.state) as st:
            st['sacct_hide'] = []
        S.tick()
        assert E not in driver.load_hours()
        f = S.hour(E)
        assert f['state'] == 'finished' and all(x['acct']['state'] == 'COMPLETED' for x in f['submissions']), f
    print('  15 accounted before finished: ok')


def test_free_space_cache_and_shared_helpers():
    from exopipe.phase3.core import driver, runner
    from exopipe.phase3.core.env import cores_text, parse_cores
    assert parse_cores('0-3,8,10-11') == {0, 1, 2, 3, 8, 10, 11} and cores_text({0, 1, 2, 3, 8, 10, 11}) == '0-3,8,10-11'
    assert parse_cores(' 0-1,\n') == {0, 1} and cores_text(set()) == ''
    env = driver._job_env('/pkgroot', '/site.json')
    full = runner._child_env({'pkg_root': '/pkgroot', 'site_file': '/site.json'})
    assert env == {k: v for k, v in full.items() if os.environ.get(k) != v}, env
    assert env['PYTHONPATH'].split(os.pathsep)[0] == '/pkgroot' and env['EXOPIPE3_SITE'] == '/site.json', env
    with Scenario('freecache', CHAIN3) as S:
        calls = []
        driver.free_bytes = lambda host, path: (calls.append(host), FREE.get(host))[1]
        FREE.update(nodeA=20e9, nodeB=20e9)                  # nothing fits: both hours look at both nodes
        driver.request('add', ['21h_2026-08-05'], 'backlog')
        driver.request('add', ['22h_2026-08-05'], 'night')
        S.tick()
        hrs = driver.load_hours()
        assert hrs['21h_2026-08-05']['state'] == hrs['22h_2026-08-05']['state'] == 'waiting', hrs
        assert sorted(calls) == ['nodeA', 'nodeB'], calls    # one read per node per pass
    print('  17 free space once per node per pass; shared helpers: ok')


def test_cells_refused():
    from exopipe.phase3.core import driver
    E = '02h_2026-09-01'
    chain = ['s1 --epochs {item} --out OUT --units 1', 's2 --epochs {item} --out OUT --units 1 --refuse-cell c1',
             's3 --epochs {item} --out OUT --units 1']
    with Scenario('cells', chain, RETENTION_RECORD=True, RETENTION_EVIDENCE_STEPS=('s2',)) as S:
        S.tick([E])
        res = S.run_ready()
        assert [(r[1].split('.')[-1], r[2], r[3]) for r in res] == [('s0', 'COMPLETED', 0), ('s1', 'COMPLETED', 0),
                                                                    ('s2', 'COMPLETED', 0)], res
        assert S.count(f's2 {E} refused-cell c1') == 1 and S.count(f's3 {E} upstream c1') == 1, S.ran()
        it = S.item(E)
        assert [e['status'] for e in it['steps']] == ['done', 'cells-refused', 'done'] and it['status'] == 'cells-refused', it
        assert it['steps'][1]['refused_cells'][0]['cell'] == 'c1' and it['steps'][1]['refused_cells'][0]['code'] == 'G-T01'
        assert [e['cell'] for e in it['refused_by_cell']] == ['c1'] and it['summary'].startswith('COMPLETE with 1 refused cell')
        out = S.tick()
        assert any(l.startswith(f'CLOSE {E}: chain cells-refused') for l in out), out
        S.run_ready()
        fin = json.load(open(os.path.join(S.out, f'fin_{E}.json')))
        assert fin['chain_status'] == 'cells-refused' and fin['refused_by_cell'][0]['cell'] == 'c1', fin
        out = S.tick()
        assert any(l.startswith(f'FINISH {E}: cells-refused') for l in out), out
        assert S.hour(E)['outcome'] == 'cells-refused' and S.hour(E)['failures'] == {}
        rt = S.hour(E)['retention']                         # the item's refused cell names no subband: no record
        assert rt['status'] == 'none' and "refused cell 'c1' names no subband or band" in rt['why'], rt
    print('  18 cells-refused: the chain goes on, the hour ends cells-refused: ok')


def test_not_allowed():
    E = '02h_2026-09-02'
    chain = ['s1 --epochs {item} --out OUT --units 1',
             's2 --epochs {item} --out OUT --units 1 --not-allowed s2:sublst:epoch', 's3 --epochs {item} --out OUT --units 1']
    with Scenario('notallowed', chain, RETENTION_RECORD=True, RETENTION_EVIDENCE_STEPS=('s1',)) as S:
        S.tick([E])
        res = S.run_ready()
        assert [(r[1].split('.')[-1], r[2], r[3]) for r in res] == [('s0', 'COMPLETED', 0), ('s1', 'COMPLETED', 0),
                                                                    ('s2', 'COMPLETED', 0)], res
        assert S.count(f's2 {E} not-allowed s2:sublst:epoch') == 1 and S.count(f's3 {E} u0 done') == 1, S.ran()
        it = S.item(E)
        assert [e['status'] for e in it['steps']] == ['done', 'not-allowed', 'done'] and it['status'] == 'not-allowed', it
        assert it['steps'][1]['not_allowed'] == {'key': 's2:sublst:epoch', 'out': S.out, 'root': os.path.dirname(S.out)}, it
        assert it['summary'].startswith('PARTIAL: 1 of 3 steps not allowed to write production yet (') \
            and it['summary'].endswith(' [s2:sublst:epoch])'), it['summary']        # the label: the fake step's head
        out = S.tick()
        assert any(l.startswith(f'CLOSE {E}: chain not-allowed') for l in out), out
        S.run_ready()
        fin = json.load(open(os.path.join(S.out, f'fin_{E}.json')))
        assert fin['chain_status'] == 'not-allowed' and fin['steps'] == ['done', 'not-allowed', 'done'], fin
        out = S.tick()
        assert any(l.startswith(f'FINISH {E}: not-allowed') for l in out), out
        assert S.hour(E)['outcome'] == 'not-allowed' and S.hour(E)['failures'] == {}
        rt = S.hour(E)['retention']                         # never a release of the hour's raw data
        assert rt['status'] == 'none' and 'ended not-allowed' in rt['why'], rt
    print('  25 not-allowed: the chain goes on, the hour ends not-allowed, no retention record: ok')


def test_kill_on_invalid_dep():
    from exopipe.phase3.core import driver
    E = '07h_2026-03-05'
    chain = ['s1 --epochs {item} --out OUT --units 1', 's2 --epochs {item} --out OUT --units 1 --fail-once FLAG',
             's3 --epochs {item} --out OUT --units 1']
    with Scenario('killinvalid', chain, PERIODIC={'argv': ('-c', 'pass'), 'every_h': 24, 'tier': 'backlog', 'cpus': 1,
                                                  'mem': '1G', 'time': '00:01:00'}) as S:
        with FS.State(S.state) as st:
            st['kill_invalid_dep'] = True                   # the fake honors the flag, as Slurm does
        S.tick([E])
        js = {j['name'].split('.')[-1]: j for j in S.jobs().values()}
        # the flag on every submission with an afterok parent, on none without one (stage 1, the periodic job)
        assert 'kill-on-invalid-dep' not in js['s0']['opts'] and js['s0']['opts']['dependency'] == 'singleton', js['s0']
        assert js['s1']['opts']['kill-on-invalid-dep'] == 'yes' and js['s2']['opts']['kill-on-invalid-dep'] == 'yes', js
        assert 'kill-on-invalid-dep' not in js['tess-orbits']['opts'], js['tess-orbits']
        res = S.run_ready()
        assert [(r[1].split('.')[-1], r[2]) for r in res] == [('s0', 'COMPLETED'), ('s1', 'FAILED'),
                                                              ('tess-orbits', 'COMPLETED')], res
        with FS.State(S.state) as st:
            killed, cancelled = st.get('killed_invalid'), list(st['cancelled'])
        assert killed == [js['s2']['id']] and S.jobs()[js['s2']['id']]['state'] == 'CANCELLED', killed
        out = S.tick()
        # Slurm cancelled the child: the driver cancels nothing, counts the failed stage once and resubmits from it
        assert not any(l.startswith(f'CANCEL {E}') for l in out) and cancelled == [], (out, cancelled)
        assert any(l.startswith(f'SUBMIT {E}') and 'stages 2..3' in l and 'resubmission 1 of 1' in l for l in out), out
        S.run_ready()
        S.tick()
        fin = [j for j in S.jobs().values() if j['name'].endswith('.fin')]
        assert len(fin) == 1 and 'kill-on-invalid-dep' not in fin[0]['opts'], fin
        S.run_ready()
        S.tick()
        h = S.hour(E)
        assert h['state'] == 'finished' and h['outcome'] == 'done' and h['failures'] == {'1': 1}, h
    print('  19 --kill-on-invalid-dep: on afterok submissions only; a child Slurm cancelled is resubmitted: ok')


def test_partitions_refused():
    from exopipe.phase3.config import CFG
    from exopipe.phase3.core import driver
    E = '13h_2026-06-03'
    with Scenario('partitions', CHAIN3) as S:
        with FS.State(S.state) as st:
            st['partitions'] = ['nightp', 'general', 'lowprio']         # the backlog tier's backp is not listed
        out = S.tick([E])
        h = driver.load_hours()[E]
        assert h['state'] == 'waiting' and h['waiting_reason'].startswith('Slurm partition backp not listed by sinfo for user')
        assert 'cutover row 36' in h['waiting_reason'] and 'listed: general, lowprio, nightp' in h['waiting_reason'], h
        assert any(l.startswith(f'{E} waits: Slurm partition backp') for l in out) and S.jobs() == {}, out
        out = S.tick()
        assert not any('waits' in l for l in out), out                  # the same reason is not printed again
        # `drive tick` and `drive loop` refuse before their first pass (exit 2), naming the partition; nothing submitted
        why = driver.partitions_refusal(driver.Pass(forward=['--config', S.cfg]))
        assert why.startswith('Slurm partition backp not listed') and 'nightp,' not in why.split('(listed')[0], why
        for action in ('tick', 'loop'):
            r = _cli('drive', action, '--cores', 'none', '--config', S.cfg, env={'FAKE_SLURM_STATE': S.state})
            assert r.returncode == 2 and f'drive {action}: Slurm partition backp not listed' in r.stdout + r.stderr, \
                (r.returncode, r.stdout[-2000:], r.stderr[-2000:])
        assert S.jobs() == {}
        # --partition names the one partition the pass submits to
        ps = driver.Pass(partition='debug', forward=['--config', S.cfg])
        assert driver.partitions_refusal(ps).startswith('Slurm partition debug not listed'), ps._parts
        # a failed sinfo refuses nothing here (sbatch still refuses an unknown partition)
        sinfo = CFG.driver.SINFO
        CFG.set('driver.SINFO', 'false')
        assert driver.partitions_refusal(driver.Pass(forward=['--config', S.cfg])) is None
        CFG.set('driver.SINFO', sinfo)
        # once sinfo lists it, the hour starts
        with FS.State(S.state) as st:
            st['partitions'] = ['nightp', 'backp']
        assert driver.partitions_refusal(driver.Pass(forward=['--config', S.cfg])) is None
        out = S.tick()
        assert any(l.startswith(f'START {E}') for l in out) and len(S.jobs()) == 3, out
    print('  20 partitions sinfo does not list: the hours wait, `drive tick` / `drive loop` refuse: ok')


def _rt_case(outcome='done', status=None, refused=(), steps=None, labels=('s1', 's2')):
    """A synthetic (runner job, hour, item record) for driver.retention_subbands: steps [(status, unit_subbands)]."""
    steps = steps if steps is not None else [('done', {}), ('done', {})]
    j = {'chain_steps': [[lab, '--epochs', 'E'] for lab in labels]}
    rec = {'status': outcome if status is None else status, 'refused_cells': list(refused),
           'steps': [dict({'status': st}, **({'unit_subbands': us} if us is not None else {})) for st, us in steps]}
    return j, {'epoch': '05h_2026-06-04', 'outcome': outcome}, rec


def test_retention_record():
    from exopipe.phase3.config import CFG
    from exopipe.phase3.core import driver, sidereal
    from exopipe.phase3.lib.retention import table as T
    allsb = tuple(CFG.instrument.ALL_SUBBANDS)
    # the hour's UTC range: the LST hour Phase 1 processes for the date (its first start at or after 00:00 UTC), whole
    # seconds; consecutive hours meet without a gap or an overlap
    D0 = '2026-06-04'
    rng = {h: driver.hour_utc_range(f'{h:02d}h_{D0}') for h in range(24)}
    day0 = T.parse_utc(D0)
    for h, (a, b) in rng.items():
        s0 = min(x for x, _ in sidereal.lst_hour_ranges(D0, h) if x >= day0)
        assert a == int(s0) and b == int(s0 + sidereal.SIDEREAL_HOUR_S) and day0 <= a < day0 + 86400, (h, a, b, s0)
        nxt = rng[(h + 1) % 24]
        assert nxt[0] == b or nxt[0] < a, (h, rng[h], nxt)               # contiguous, except where the date wraps
    # the production default: OFF (Gregg's release rule pending), no evidence steps
    from exopipe.phase3.config.steps.drive import driver as D
    assert D.RETENTION_RECORD is False and D.RETENTION_EVIDENCE_STEPS == () and D.STEP_RESOURCES_MEASURED is None
    allok = {s: {'done': 1} for s in allsb + ('13MHz',)}
    with Scenario('retentionunits', CHAIN3):
        sb = lambda *a, **k: driver.retention_subbands(*_rt_case(*a, **k))    # noqa: E731
        why = sb(steps=[('done', allok), ('done', allok)])
        assert why[0] is None and 'no evidence steps' in why[1], why        # none configured: no record
        CFG.set('driver.RETENTION_EVIDENCE_STEPS', ('s1', 's2'))
        assert sb(steps=[('done', allok), ('done', allok)]) == (allsb, None)    # 13 MHz is not a science subband
        # a subband counts only with done (or skipped-valid) units in EVERY evidence step
        s1 = dict(allok, **{'23MHz': {'done': 1, 'no-input': 1}, '27MHz': {'skipped-valid': 2}, '32MHz': {'planned': 1},
                            '36MHz': {'refused': 1}, '41MHz': {}})
        s2 = {k: v for k, v in allok.items() if k != '46MHz'}
        keep, why = sb(steps=[('done', s1), ('cells-refused', s2)])
        gone = ('23MHz', '32MHz', '36MHz', '41MHz', '46MHz')
        assert keep == tuple(s for s in allsb if s not in gone) and why is None, keep
        # FAIL CLOSED: the item record must be the hour's outcome (a missing record reads 'queued')
        why = sb(status='queued', steps=[('done', allok), ('done', allok)])
        assert why[0] is None and "says 'queued'" in why[1], why
        why = sb('cells-refused', steps=[('done', allok), ('done', allok)])
        assert why[0] is None and 'names no refused cell' in why[1], why
        for outcome in ('failed', 'refused', 'no-input', None):
            assert sb(outcome, steps=[('done', allok), ('done', allok)])[0] is None, outcome
        # an evidence step that is not in the chain, did not end done, or recorded no units per subband: no record
        assert 'not in the chain' in sb(labels=('s1', 's3'), steps=[('done', allok), ('done', allok)])[1]
        assert "ended 'error'" in sb(steps=[('done', allok), ('error', allok)])[1]
        assert 'recorded no units per subband' in sb(steps=[('done', allok), ('done', None)])[1]
        assert 'no science subband' in sb(steps=[('done', {'13MHz': {'done': 1}}), ('done', allok)])[1]
        # cells-refused: minus the refused subbands and bands; a refused cell naming neither: no record
        ok2 = [('done', allok), ('cells-refused', allok)]
        keep, why = sb('cells-refused', steps=ok2,
                       refused=[{'cell': '05h_41MHz'}, {'cell': '05h_Red'}, {'cell': 'x', 'subband': '78MHz'}])
        gone = set(CFG.instrument.SUBBAND_BANDS['Red']) | {'41MHz', '78MHz'}
        assert keep == tuple(s for s in allsb if s not in gone) and why is None, keep
        assert sb('cells-refused', refused=[{'cell': '05h_Full'}], steps=ok2)[0] is None
        why = sb('cells-refused', refused=[{'cell': 'c1'}], steps=ok2)
        assert why[0] is None and "'c1' names no subband" in why[1], why
        # the retry delay doubles per attempt up to its cap
        CFG.set('driver.RETENTION_RETRY_S', 100)
        CFG.set('driver.RETENTION_RETRY_MAX_S', 350)
        assert [driver.retention_retry_delay(n) for n in (1, 2, 3, 4)] == [100, 200, 350, 350]
    E = '13h_2026-06-04'
    a, b = rng[13]
    chain = ['s1 --epochs {item} --out OUT --units 1 --subbands 18MHz,23MHz,27MHz:no-input,13MHz',
             's2 --epochs {item} --out OUT --units 1']
    with Scenario('retention', chain) as S:
        rt = os.path.join(S.d, 'retention')
        # the default (off): the hour finishes with 'off', no record
        E0 = '12h_2026-06-04'
        S.tick([E0])
        for _ in range(2):
            S.run_ready()
            S.tick()
        h = S.hour(E0)
        assert h['state'] == 'finished' and h['retention']['status'] == 'off' and not os.path.exists(rt), h
        assert S.item(E0)['steps'][0]['unit_subbands'] == {'13MHz': {'done': 1}, '18MHz': {'done': 1},
                                                           '23MHz': {'done': 1}, '27MHz': {'no-input': 1}}
        CFG.set('driver.RETENTION_RECORD', True)
        CFG.set('driver.RETENTION_EVIDENCE_STEPS', ('s1',))
        # an error (the retention root is a file): the hour stays 'accounting' with an ALARM line, tried again later
        with open(rt, 'w') as f:
            f.write('not a directory\n')
        S.tick([E])
        S.run_ready()
        S.tick()
        S.run_ready()
        out = S.tick()
        h = driver.load_hours()[E]
        assert h['state'] == 'accounting' and h['retention']['status'] == 'error' and h['retention']['attempts'] == 1, h
        assert any(l.startswith(f'ALARM retention record of {E}') and 'retention-skip' in l for l in out), out
        out = S.tick()
        assert driver.load_hours()[E]['retention']['attempts'] == 1        # not again before driver.RETENTION_RETRY_S
        # the dry run prints the record it would write and writes nothing
        printed = []
        ps = driver.Pass(dry=True, forward=['--config', S.cfg], out=printed.append)
        h0 = dict(driver.load_hours()[E], retention=None)
        assert driver.record_retention(ps, h0) is True and h0['retention'] is None
        want = f'RETENTION {E}: production record {T.iso(a)} .. {T.iso(b)}, 18MHz,23MHz, produced'
        assert any(l.startswith(want) for l in ps.actions), (ps.actions, printed)
        assert any('retention record --start' in l and '--config' in l for l in printed), printed
        os.unlink(rt)
        CFG.set('driver.RETENTION_RETRY_S', 0)
        S.tick()
        h = S.hour(E)
        assert h['state'] == 'finished' and h['retention']['status'] == 'recorded' and h['retention']['attempts'] == 2, h
        recs = T.read_records(rt)          # by evidence: 27 MHz had no input, 13 MHz is not a science subband
        assert len(recs) == 1 and recs[0]['start'] == a and recs[0]['end'] == b, recs
        assert recs[0]['subbands'] == {'18MHz', '23MHz'}, recs
        assert E in recs[0]['source'] and h['job'] in recs[0]['source'] and a <= recs[0]['produced'] <= time.time(), recs
        # an item record that does not match the hour's outcome: no record (fail closed)
        h1 = dict(h, retention=None, epoch=E, outcome='cells-refused')
        ps = driver.Pass(dry=True, forward=['--config', S.cfg], out=printed.append)
        assert driver.record_retention(ps, h1) is True and any('no production record' in l and "says 'done'" in l
                                                               for l in ps.actions), ps.actions
    # a failed hour: no record
    chain = ['s1 --epochs {item} --out OUT --units 1 --fail-always']
    with Scenario('retentionfail', chain, RETRY=0, RETENTION_RECORD=True, RETENTION_EVIDENCE_STEPS=('s1',)) as S:
        E3 = '15h_2026-06-04'
        S.tick([E3])
        for _ in range(3):
            S.run_ready()
            S.tick()
        h = S.hour(E3)
        assert h['state'] == 'finished' and h['outcome'] == 'failed' and h['retention']['status'] == 'none', h
        assert 'ended failed' in h['retention']['why'] and not os.path.exists(os.path.join(S.d, 'retention')), h
    print('  21 retention record: off by default; the hour\'s range; subbands by evidence, fail closed; error retried with '
          'an ALARM; none for a failed hour: ok')


def test_retention_bounds_and_skip():
    from exopipe.phase3.config import CFG
    from exopipe.phase3.core import driver
    fake = ['-c', 'import sys, time; time.sleep(float(sys.argv[1]))', 'SLEEP', '--start', 'S', '--end', 'X',
            '--scopes', '18MHz', '--produced', 'P']
    real = driver.retention_argv
    chain = ['s1 --epochs {item} --out OUT --units 1 --subbands 18MHz', 's2 --epochs {item} --out OUT --units 1']
    with Scenario('retentionbounds', chain, RETENTION_RECORD=True, RETENTION_EVIDENCE_STEPS=('s1',)) as S:
        try:
            # an exception in one hour's record is that hour's error: ALARM, the pass goes on
            def boom(ps, j, h, rec):
                raise RuntimeError('test failure')
            driver.retention_argv = boom
            printed = []
            ps = driver.Pass(forward=['--config', S.cfg], out=printed.append)
            h = {'epoch': '01h_2026-06-04', 'outcome': 'done', 'job': None}
            assert driver.record_retention(ps, h) is False and h['retention']['status'] == 'error', h
            assert h['retention']['attempts'] == 1 and 'RuntimeError: test failure' in h['retention']['output']
            assert any(l.startswith('ALARM retention record of 01h_2026-06-04: RuntimeError') for l in printed), printed
            # the time out, the count and time caps of a pass
            CFG.set('driver.RETENTION_TIMEOUT_S', 1)
            CFG.set('driver.RETENTION_PASS_MAX', 2)
            CFG.set('driver.RETENTION_PASS_BUDGET_S', 30)
            driver.retention_argv = lambda ps, j, h, rec: ([x.replace('SLEEP', h['sleep']) for x in fake], None)
            ps = driver.Pass(forward=['--config', S.cfg], out=printed.append)
            hs = [{'epoch': f'0{i}h_2026-06-04', 'outcome': 'done', 'job': None, 'sleep': s}
                  for i, s in ((2, '5'), (3, '0'), (4, '0'))]
            t0 = time.time()
            res = [driver.record_retention(ps, x) for x in hs]
            assert res == [False, True, False] and time.time() - t0 < 4, res        # 1 s time out; the third waits
            assert hs[0]['retention']['status'] == 'error' and 'TimeoutExpired' in hs[0]['retention']['output'], hs[0]
            assert hs[1]['retention']['status'] == 'recorded' and 'retention' not in hs[2], hs
            assert any(l.startswith('RETENTION 04h_2026-06-04: deferred to the next pass (2 record(s)') for l in printed)
            ps = driver.Pass(forward=['--config', S.cfg], out=printed.append)
            ps.rt_spent = 30.0
            assert driver.record_retention(ps, hs[2]) is False and 'retention' not in hs[2] and ps.rt_runs == 0
        finally:
            driver.retention_argv = real
        # `drive retention-skip`: refused without a reason; applied to an hour waiting for its record, kept in it
        CFG.set('driver.RETENTION_RETRY_S', 3600)
        E = '16h_2026-06-04'
        rt = os.path.join(S.d, 'retention')
        with open(rt, 'w') as f:
            f.write('not a directory\n')
        S.tick([E])
        for _ in range(3):
            S.run_ready()
            S.tick()
        h = S.hour(E)
        assert h['state'] == 'accounting' and h['retention']['status'] == 'error', h
        r = _cli('drive', 'retention-skip', '--epochs', E, '--config', S.cfg)
        assert r.returncode != 0 and 'needs --epochs and --reason' in r.stderr, (r.stdout, r.stderr)
        r = _cli('drive', 'retention-skip', '--epochs', f'{E},17h_2026-06-04', '--reason', 'table repair pending (test)',
                 '--config', S.cfg)
        assert r.returncode == 0 and 'retention-skip: 2 hour(s) requested' in r.stdout, (r.stdout, r.stderr)
        out = S.tick()
        assert any(l.startswith(f'RETENTION-SKIP {E}: no production record; requested by') and 'table repair' in l
                   for l in out), out
        assert any(l.startswith('17h_2026-06-04: not waiting for its production record') for l in out), out
        h = S.hour(E)
        assert h['state'] == 'finished' and h['retention']['status'] == 'skipped', h
        assert h['retention']['why'] == 'table repair pending (test)' and h['retention']['previous']['status'] == 'error', h
        assert open(rt).read() == 'not a directory\n'                       # nothing written to the table
    print('  23 retention record bounds: an exception is the hour\'s error, time out, count and time caps per pass; '
          'retention-skip: ok')


def test_periodic_site_host_and_vars():
    from exopipe.phase3.config import CFG
    from exopipe.phase3.core import driver
    per = {'argv': ('-c', 'import json, sys; open(sys.argv[2], "w").write(json.dumps(sys.argv[1:]))', '{deep_run}',
                    'OUTFILE'),
           'every_h': 24, 'tier': 'backlog', 'site_host': 'REVIEW_HOST', 'cpus': 1, 'mem': '1G', 'time': '00:01:00'}
    had = hasattr(CFG.site, 'REVIEW_HOST')
    with Scenario('periodichost', CHAIN3) as S:
        spec = dict(per, argv=tuple(a.replace('OUTFILE', os.path.join(S.d, 'ran_with')) for a in per['argv']))
        CFG.set('driver.PERIODIC', dict(CFG.driver.PERIODIC, **{'serve-retire-deep': spec}))
        out = S.tick()
        assert any(l == 'periodic serve-retire-deep due but not submitted: site REVIEW_HOST not set (the host this job '
                   'runs on)' for l in out) and S.jobs() == {}, out
        try:
            setattr(CFG.site, 'REVIEW_HOST', 'nodeB')       # the site file's key (ops); the pool's first node is nodeA
            out = S.tick()
            j = [j for j in S.jobs().values() if j['name'] == 'exo3_periodic.serve-retire-deep']
            assert len(j) == 1 and j[0]['opts']['nodelist'] == 'nodeB' and j[0]['opts']['partition'] == 'backp', j
            S.run_ready()
            S.tick()
            ran = json.load(open(os.path.join(S.d, 'ran_with')))
            assert ran == [CFG.runner.CHAIN_VARS['deep_run'], os.path.join(S.d, 'ran_with'), '--config', S.cfg], ran
            # ({deep_run} filled in; the driver's --config forwarded, as to its steps)
            # the partition check holds periodic jobs too
            st = json.load(open(os.path.join(driver.root(), 'periodic.json')))
            st['serve-retire-deep']['submitted'] = '2000-01-01T00:00:00Z'
            driver._wjson(os.path.join(driver.root(), 'periodic.json'), st)
            with FS.State(S.state) as fs:
                fs['partitions'] = ['nightp']
            out = S.tick()
            assert any(l.startswith('periodic serve-retire-deep due but not submitted: Slurm partition backp not listed')
                       for l in out) and len(S.jobs()) == 1, out
        finally:
            if not had:
                delattr(CFG.site, 'REVIEW_HOST')
    # the arguments forwarded: --config / --set / --ruling-for of the steps (the driver's own driver.* --set are not)
    fw = driver.step_forward(['--set', 'driver.POLL_S=5', '--set', 'search.X=1', '--ruling-for', 'search.X=F1', '--config',
                              'c.cfg', '--config=d.cfg', '--resume', '--set=pages.Y=2'])
    assert driver.config_forward(fw) == ['--set', 'search.X=1', '--ruling-for', 'search.X=F1', '--config', 'c.cfg',
                                         '--config=d.cfg', '--set=pages.Y=2'], fw
    # the TESS refresh takes them (its config applied before it runs)
    from exopipe.phase3.lib.pages import tess_orbits
    with Scenario('tessargs', CHAIN3) as S:
        got = {}
        real = tess_orbits.refresh
        try:
            tess_orbits.refresh = lambda table, url, ahead_days: (got.update(table=table, poll=CFG.driver.POLL_S)
                                                                  or {'complete': True})
            rc = tess_orbits.main(['--config', S.cfg, '--set', 'driver.POLL_S=7', '--table', os.path.join(S.d, 't.csv')])
        finally:
            tess_orbits.refresh = real
        assert rc == 0 and got == {'table': os.path.join(S.d, 't.csv'), 'poll': 7}, got
        assert CFG.runner.JOBS_ROOT == S.jobs_root                     # the --config file applied
    # production config: the served-version retention on the review host, applying its own dry run, DAILY (Gregg approved an
    # unattended retire on 2026-12-08; the review server's page backends hold the versions their pages read)
    from exopipe.phase3.config.steps.drive import driver as D
    for name, tier in (('serve-retire-sublst', 'sublst'), ('serve-retire-deep', 'deep')):
        p = D.PERIODIC[name]
        assert p['every_h'] == 24 and p['site_host'] == 'REVIEW_HOST' and p['tier'] == 'backlog', p
        a = list(p['argv'])
        assert a[a.index('--tier') + 1] == tier and a[a.index('--stages') + 1] == 'retire' and '--retire-apply' in a, a
    assert '{deep_run}' in D.PERIODIC['serve-retire-deep']['argv']
    print('  22 periodic jobs on a site host, runner.CHAIN_VARS filled in, the steps\' config forwarded, held by the '
          'partition check; the retire entries daily: ok')


def main():
    t0 = time.time()
    test_chain_end_to_end_booking_and_window()
    test_failed_parent_and_retry_limit()
    test_refused_retry_and_no_input()
    test_requeue_kill_mid_stage()
    test_sbatch_refused_squeue_failed()
    test_discovery()
    test_periodic()
    test_lock_and_dry_run_cli()
    test_retry_keeps_node_and_reruns_no_input()
    test_retry_repins_code()
    test_save_each_submission()
    test_node_down_rebook()
    test_closing_job_failures()
    test_closing_step_that_kills_its_job()
    test_one_email_whatever_the_closing_jobs_lose()
    test_accounting_before_finished()
    test_free_space_cache_and_shared_helpers()
    test_cells_refused()
    test_not_allowed()
    test_kill_on_invalid_dep()
    test_partitions_refused()
    test_retention_record()
    test_periodic_site_host_and_vars()
    test_retention_bounds_and_skip()
    print(f'test_drive: PASS ({time.time() - t0:.0f} s)')


if __name__ == '__main__':
    main()
