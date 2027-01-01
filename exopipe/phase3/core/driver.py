"""The per-hour driver: Slurm jobs for each night-hour's chain, over the runner's stage records (`exopipe3 drive`).

Design: exopipe_ops/refactor_20261012/plan/ORCHESTRATION_DESIGN_20261117.md 5.2-5.3 and plan step 3 (Gregg approved 2026-11-17;
2026-11-24: no Slurm reservations, campaigns are ordinary queued jobs). Slurm places and confines the jobs and orders the tiers
(partitions; preemption by requeue); this module decides WHAT runs, from the records.

THE HOUR. An hour is an epoch item <LST>_<date> of the chain runner.CHAINS[driver.CHAIN] (the per-hour chain 'epoch'). Its stage
records are the runner's own (core/runner.py): ONE runner job per hour, created with `runner.submit(..., start=False)` (job.json,
items.txt, items/<epoch>.json with one entry per chain step, logs/<epoch>.log), so `exopipe3 run status <job>` shows the hour.
The step commands carry --resume (forwarded to every step), so a stage that runs again skips every unit its records show done.

THE JOBS. Each chain step k of an hour is one Slurm job `exopipe3 drive stage <job> <epoch> <k>` named <prefix><epoch>.s<k>,
submitted with --dependency=afterok:<the job of step k-1>,singleton and --kill-on-invalid-dep=yes (Slurm cancels it when its
parent fails, so nothing pends forever while the driver is down) on the hour's node (one node per hour: the chain's steps
share node-local scratch, the runner's rule; an hour that has jobs keeps its node). Each job's command runs as a Slurm job step
(driver.SRUN): a cancelled, preempted or timed-out job then sends SIGTERM to the stage process, which passes it on to the
chain step once (_Term), and the step records 'interrupted'.
`drive stage` (run_stage) is requeue-safe: it does nothing for a step its record shows done, no-input or cells-refused, and
otherwise runs the step (pinned to the job's allowed cores that are not recorder cores) and records it in the item record as
the runner's chain does, cell refusals included (runner.CELL_REFUSAL_CHAINS, the 'epoch' chain: a step's exit 2 whose
refusals all name their cell is recorded 'cells-refused' and the chain goes on; every later step gets the refused cells in
record.UPSTREAM_ENV; the hour then ends 'cells-refused' with refused_cells, refused_by_cell and summary for the email). After
the chain ends (done, no-input, cells-refused, refused or failed) one closing job `drive finally <job> <epoch>` runs the
chain's closing steps (runner.CHAIN_FINALLY: the peel measurements, then the hour's email).

EACH PASS (tick, once a minute under `drive loop`):
  1. requests of `drive add` / `drive retry` (files under requests/; the loop is the only writer of the hour records);
  2. discovery (driver.FIRST_NIGHT set): every hour <LST>_<date>, date >= FIRST_NIGHT, whose latest Phase 2 run (under
     paths.PHASE2_ROOT; with front.ENABLED under the front end's Phase 2 root, front.roots()['phase2']) holds
     driver.PHASE2_READY_FILE (Phase 2's last write in per-hour mode) enters as a 'night' hour (an hour not ready is looked
     at again after a delay doubling up to driver.DISCOVER_BACKOFF_MAX_S); and the hours that the array has just recorded
     (front.RAW_FIRST_NIGHT set; core/new_hours.py). An hour whose record cannot be read is named (ALARM) and left alone;
  3. squeue once (a failed squeue: nothing is done this pass); sacct for the jobs that ended (state, exit, elapsed, peak memory,
     node: recorded per submission, requirement 8 of the design);
  4. each hour in flight, from its record: the first step not done, no-input or cells-refused is the open step. A live job
     of it: wait - unless it is pending on a node Slurm reports down or drained (sinfo): then its jobs are cancelled and the
     hour waits again with the reason recorded (rebooked on any node when none of its stages has run; else it waits for its
     node). None (it ended without finishing - error, killed, timeout, out of memory, node failure - or a parent's job failed
     and left it pending with DependencyNeverSatisfied): cancel the hour's remaining jobs (exact ids) and resubmit the chain;
     a step that had started counts one failure and the steps run again by the runner's retry rule (resume_steps), and after
     driver.RETRY failures the hour ends 'failed'. A refused step ends the hour 'refused' (its pending children are
     cancelled). An ended chain gets its closing job (a refused sbatch is retried, not counted); when that has ended the
     hour's space booking is released, its production record is written to the retention table (record_retention:
     `exopipe3 retention record`, cutover row 40; refused, failed and no-input hours get none), and once that is done and
     sacct has every submission's end it moves to finished/;
  5. waiting hours are submitted in catch-up windows (driver.WINDOW_HOURS per tier, night before backlog; within a tier first those
     read from the recorders' folder, in the order in which it is deleted, then the others, newest night first: _order_key),
     each once sinfo lists its tier's partition for this user (driver.PARTITIONS; else it waits, with the reason) and after
     its space booking: driver.SCRATCH_BOOK_BYTES on the chosen node's scratch disk (and driver.SHARED_BOOK),
     against the disk's real free space minus every other booking minus the floor; an hour that does not fit waits;
     An hour whose 10-second cubes the Snapshot fleet still has to make (driver.CUBES_LIST set; core/cubes.py) is submitted up to its
     10-minute steps, then waits for the cubes without a booking, a window place or a license, and goes on on its own node;
     an hour made by v2's Phase 1 stops after Phase 2 until its LST has its new co-adds (core/new_coadds.py);
  6. periodic jobs (driver.PERIODIC: the daily TESS orbit table refresh and the served-version retention, `serve --stages
     retire --retire-apply`) are submitted when due.
Each hour record is written as soon as a submission, cancellation or runner job is made, not only at the end of the pass.
Every pass with --dry-run prints the actions and the sbatch command lines, submits and cancels nothing and writes nothing.

THE FRONT END (core/front.py; front.ENABLED). An hour added while it is enabled first runs v2 Phase 1 for each subband, the
wideband step, Phase 2 with --defer_email on node-local /fast and the copy-out of its run to the Phase 2 root, each a stage job
with its own record, resubmission and refusal record (state 'front', a window place of its tier); then it waits for its Phase
3 chain as above. Its bandpass table is, on the GPU route (front.PHASE1_ROUTE), the one that the calibration record of its night
names (the hour waits for it); on the CPU route the one `drive add --bp-table` names (none, or one that does not exist: the hour is
refused; `drive retry --bp-table` names another while Phase 1 has made nothing). An hour added with `drive add --phase1-root`
(ORCA's Phase 1 output of a production night) enters at the wideband step. The front end and, when it is enabled, discovery
share one root rule (front.roots: the test roots in the refactor window, the production roots after the cutover); the chain
of such an hour reads its own roots (front.chain_forward).

Not here (design, other items): page-build coalescing (the publish builder: the chain's pages step is the build request);
Slurm configuration (plan step 1, cutover row 36: the partitions driver.PARTITIONS names, CpuSpecList, licenses;
`drive loop` and `drive tick` refuse while sinfo does not list the partitions: partitions_refusal); the service that runs `drive loop`
(deploy/systemd/exopipe3-drive.service, installed by an administrator, or deploy/cron/exopipe3-drive-keep.sh from a crontab).
"""
import datetime
import fcntl
import getpass
import glob
import json
import os
import re
import shlex
import signal
import subprocess
import sys
import tempfile
import time

from exopipe.phase3.core import slurm
from exopipe.phase3.core.record import UPSTREAM_ENV, Refusal
from exopipe.phase3.core.env import cores_text, parse_cores

CELLS_REFUSED = 'cells-refused'           # runner.CELLS_REFUSED: a step (or item) that went on past refused cells
NOT_ALLOWED = 'not-allowed'               # runner.NOT_ALLOWED: a step not yet allowed to write production (the chain goes on)
# a chain step after which the chain goes on: done (exit 0), no-input (exit 3: nothing to do), cells-refused (exit 2 whose
# refusals are all per cell, in a chain of runner.CELL_REFUSAL_CHAINS: the hour's other cells go on) or not-allowed (exit 2
# of the --out guard alone, in a chain of runner.NOT_ALLOWED_CHAINS)
DONE_STEP = ('done', 'no-input', CELLS_REFUSED, NOT_ALLOWED)
# item statuses that end an hour (runner.TERMINAL)
CHAIN_END = ('done', 'no-input', 'refused', 'failed', CELLS_REFUSED, NOT_ALLOWED)
TIERS = ('night', 'backlog')
IN_FLIGHT = ('active', 'closing', 'front')     # 'front': core/front.py, before the chain
# hour states: waiting -> active -> closing (the closing job) -> accounting (every submission's sacct record) -> finished;
# an hour without its 10-second cubes: active -> waiting -> active (core/cubes.py);
# an hour that runs the front end first: waiting -> front -> waiting -> active ..., or front -> accounting (refused, failed)
DEP_NEVER = 'DependencyNeverSatisfied'
STALE_ACCT_S = 86400                       # s: a submission sacct still does not list after this is recorded 'unknown'
_DATE_RE = re.compile(r'^\d{4}-\d{2}-\d{2}$')
_NOT_READY = {}     # epoch -> (time of its next look, delay s): discovery back-off of the hours not ready, per driver process


def _cfg():
    from exopipe.phase3.config import CFG
    return CFG


def _runner():
    from exopipe.phase3.core import runner
    return runner


def _now():
    return time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())


def _ts(text):
    return datetime.datetime.strptime(text, '%Y-%m-%dT%H:%M:%SZ').replace(tzinfo=datetime.timezone.utc).timestamp()


def _wjson(path, obj):
    from exopipe.phase3.core.record import atomic_write_json
    atomic_write_json(path, obj)


def _rjson(path, default=None):
    try:
        with open(path) as f:
            return json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        return default


def _gb(b):
    return f'{b / 1e9:.0f} GB'


def _host():
    from exopipe.phase3.core import env
    return env.host()


# ---------------------------------------------------------------------------------------------------------------------
# state: hours/<epoch>.json (waiting or in flight), finished/<epoch>.json, periodic.json, requests/, alarms.log, LOCK
# ---------------------------------------------------------------------------------------------------------------------

def root():
    cfg = _cfg()
    return cfg.driver.ROOT or os.path.join(cfg.runner.JOBS_ROOT, '_driver')


def hour_path(epoch, finished=False):
    return os.path.join(root(), 'finished' if finished else 'hours', f'{epoch}.json')


def load_hours():
    d = os.path.join(root(), 'hours')
    if not os.path.isdir(d):
        return {}
    out = {}
    for f in sorted(os.listdir(d)):
        if f.endswith('.json'):
            h = _rjson(os.path.join(d, f))
            if h:
                out[h['epoch']] = h
    return out


def unreadable(hours):
    """The hours whose record under hours/ load_hours could not read"""
    d = os.path.join(root(), 'hours')
    return sorted({f[:-5] for f in os.listdir(d) if f.endswith('.json')} - set(hours)) if os.path.isdir(d) else []


def finished_epochs():
    d = os.path.join(root(), 'finished')
    return {f[:-5] for f in os.listdir(d) if f.endswith('.json')} if os.path.isdir(d) else set()


def new_hour(epoch, tier, source):
    from exopipe.phase3.core import cells
    cells.parse_epoch(epoch)
    if tier not in TIERS:
        raise ValueError(f'tier {tier!r} is not one of {TIERS}')
    return {'epoch': epoch, 'tier': tier, 'source': source, 'state': 'waiting', 'added': _now(), 'job': None,
            'node': None, 'booking': {}, 'submissions': [], 'failures': {}, 'fin_failures': 0, 'outcome': None,
            'waiting_reason': None, 'notes': []}


def _note(h, text):
    h.setdefault('notes', []).append(f'{_now()} {text}')
    del h['notes'][:-20]


def _persist(ps, h):
    """Write the hour's record now, not only at the end of the pass: each submission, cancellation and new runner job is on
    disk before anything later in the pass can fail, so the next pass never submits the hour a second time."""
    if not ps.dry and h.get('state') not in (None, 'finished'):
        _wjson(hour_path(h['epoch']), h)


EXIT_LOCK_HELD = 75          # `drive loop` / `drive tick` when another driver holds the LOCK (EX_TEMPFAIL): a wait, not a
#                             refusal that needs a person - the systemd unit restarts on it, and stops on exit 2
EXIT_LATER = 74              # `drive loop` / `drive tick` when they must not start now, but that can pass by itself (EX_IOERR: the
#                             recorders' folder cannot be read, new_hours.away): both launchers try again


class LockHeld(Refusal):
    """Another driver holds the LOCK (steps/drive.py exits EXIT_LOCK_HELD)."""


_ALARMED = {}                # ALARM line -> when it was last written (s since 1970), per driver process


def alarm(text):
    """An ALARM line: appended to <root>/alarms.log and given to driver.ALARM_CMD as its one argument, the same line once in
    driver.ALARM_REPEAT_S. What goes wrong here is printed: it never stops a pass."""
    cfg, now = _cfg().driver, time.time()
    if now - _ALARMED.get(text, 0) < cfg.ALARM_REPEAT_S:
        return
    _ALARMED[text] = now
    try:
        with open(os.path.join(root(), 'alarms.log'), 'a') as f:
            f.write(f'{_now()} {text}\n')
    except OSError as e:
        print(f'{_now()} alarms.log not written: {e}', flush=True)
    if cfg.ALARM_CMD:
        try:
            r = subprocess.run(shlex.split(cfg.ALARM_CMD) + [text], capture_output=True, text=True, timeout=60)
            why = '' if r.returncode == 0 else f'exit {r.returncode}: {(r.stderr or r.stdout).strip()[-300:]}'
        except (OSError, subprocess.TimeoutExpired) as e:
            why = f'{type(e).__name__}: {e}'
        if why:
            print(f'{_now()} driver.ALARM_CMD failed: {why}', flush=True)


class Lock:
    """One driver at a time: an exclusive flock on <root>/LOCK (Lustre is mounted with flock: coherent across nodes), held
    for the process's life (released when it exits, however it exits). The file names the holder. Held elsewhere: LockHeld
    (a Refusal)."""

    def __init__(self):
        os.makedirs(root(), exist_ok=True)
        self.path = os.path.join(root(), 'LOCK')
        self.fd = os.open(self.path, os.O_RDWR | os.O_CREAT, 0o664)
        try:
            fcntl.flock(self.fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            holder = open(self.path).read().strip()
            os.close(self.fd)
            raise LockHeld(f'another driver holds {self.path} ({holder or "holder not written"}); one driver at a time')
        os.ftruncate(self.fd, 0)
        os.write(self.fd, f'host {_host()} pid {os.getpid()} since {_now()}\n'.encode())

    def release(self):
        if self.fd is not None:
            fcntl.flock(self.fd, fcntl.LOCK_UN)
            os.close(self.fd)
            self.fd = None


def request(action, epochs, tier=None, phase1_root=None, reason=None, code=None, bp_table=None):
    """`drive add` / `drive retry` / `drive retention-skip`: a request file the driver applies at its next pass (it is the
    only writer of the hour records). phase1_root (`drive add --phase1-root`): the hours enter the front end at the wideband
    step, from the Phase 1 run under that root (front.start). reason: `drive retention-skip`'s. code (`drive retry --code`):
    the full sha the retried hours' steps run from (runner.repin_code). bp_table (`drive add --bp-table`; `drive retry`
    while the hour's Phase 1 has made nothing): the bandpass table of the hours' Phase 1. Returns its path."""
    d = os.path.join(root(), 'requests')
    p = os.path.join(d, f'{time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())}_{_host()}_{os.getpid()}_{os.urandom(4).hex()}_'
                        f'{action}.json')     # unique: two requests of one process in one second never share a file
    q = {'action': action, 'epochs': list(epochs), 'tier': tier, 'made': _now(), 'by': getpass.getuser()}
    if phase1_root:
        q['phase1_root'] = os.path.abspath(phase1_root)
    if bp_table:
        q['bp_table'] = os.path.abspath(bp_table)
    if reason:
        q['reason'] = reason
    if code:
        q['code'] = code
    _wjson(p, q)
    return p


# ---------------------------------------------------------------------------------------------------------------------
# the stage records (the runner's item record of the hour)
# ---------------------------------------------------------------------------------------------------------------------

def item_path(job, item):
    r = _runner()
    return os.path.join(r.job_dir(job), 'items', f'{r._safe(item)}.json')


def open_step(j, rec):
    """Index of the first chain step whose record is not done or no-input (None: every step is)."""
    steps = rec.get('steps') or []
    for k in range(len(j['chain_steps'])):
        if not (k < len(steps) and steps[k].get('status') in DONE_STEP):
            return k
    return None


def item_outcome(j, rec):
    """The item status once every step is done, no-input, cells-refused or not-allowed (the runner's rule): 'not-allowed'
    when a step was not allowed to write production (never done), else 'cells-refused' when a step refused cells (complete
    with refused cells, never done), 'no-input' when every step had nothing to do, else 'done'."""
    steps = (rec.get('steps') or [])[:len(j['chain_steps'])]
    if any(s.get('status') == NOT_ALLOWED for s in steps):
        return NOT_ALLOWED
    if any(s.get('status') == CELLS_REFUSED for s in steps):
        return CELLS_REFUSED
    return 'no-input' if steps and all(s.get('status') == 'no-input' for s in steps) else 'done'


def close_record(j, rec, status):
    """Set the item's end status with what the runner records beside it (runner._run_item): every cell refusal of the
    item (refused_cells), one entry per refused cell (refused_by_cell, the hour's email reads it) and the one-line
    outcome (summary). The entries of this attempt are those not queued again (a later entry from an earlier attempt was
    set back to queued when the chain was resubmitted)."""
    r = _runner()
    steps_now = [e for e in rec.get('steps') or [] if e.get('status') != 'queued']
    refused = r.refused_cells_of(steps_now)
    rec.update(status=status, refused_cells=refused, refused_by_cell=r.refused_by_cell(refused),
               summary=r.chain_outcome(status, steps_now, len(j['chain_steps'])))
    return rec


def resume_steps(j, rec):
    """The chain steps a retried hour runs again, by the runner's rule (runner.rerun_steps): every step that did not end
    done (no-input and not-allowed included), every step after a step that ended cells-refused, and a done step of
    runner.RETRY_RERUN_DONE (job.json retry_rerun_done) after any step that runs again. Indexes, in order."""
    r = _runner()
    return r.rerun_steps(rec.get('steps') or [], r.step_names(j), j.get('retry_rerun_done') or ())


def requeue(job, item, rec, ks):
    """Set the entries of steps ``ks`` back to 'queued' (their earlier status kept as previous_status); written when one
    changed. The steps then run again (run_stage); --resume still skips their finished units."""
    changed = _runner().mark_rerun(rec.get('steps') or [], ks)
    if changed:
        _write_item(job, item, rec)
    return changed


def stage_cores():
    """(cores text, why): the cores a stage's step runs on - those of this job's allocation (the Slurm cgroup) that no data
    recorder holds (runner.FREE_CORES_CMD). Requirement 1 of the design (the recorders first): until slurm.conf withholds the
    recorder cores (CpuSpecList, plan step 1) an allocation may include them, and the step is kept off them; an allocation
    of recorder cores only, or an unreadable recorder-core list, runs nothing."""
    allowed = os.sched_getaffinity(0)
    try:
        out = subprocess.run(_cfg().runner.FREE_CORES_CMD, shell=True, capture_output=True, text=True, timeout=60)
        free = parse_cores(out.stdout) if out.returncode == 0 else set()
    except (OSError, ValueError, subprocess.TimeoutExpired):
        free = set()
    if not free:
        return None, f'the recorder-free cores of this node could not be read ({_cfg().runner.FREE_CORES_CMD})'
    use = allowed & free
    if not use:
        return None, (f'the job\'s allocation (cores {cores_text(allowed)}) holds only data-recorder cores (free: '
                      f'{cores_text(free)})')
    return cores_text(use), None


class _Term:
    """SIGTERM to the stage process: passed on to the chain step ONCE. Slurm signals only the job step's task - this
    process, run under driver.SRUN - not its children (Slurm 24.05.2 on this cluster, 2026-11-24: a srun task got SIGTERM
    at scancel and at the time limit, jobs 264227 and 264229, while the step it had started ran on to SIGKILL after
    KillWait, 30 s, job 264219; without srun even the batch script's processes got none, job 264102). The step runs in a
    session of its own (start_new_session), so a signal to this process's group never reaches it a second time: a second
    SIGTERM would end it at once, without clean-up (cli._sigterm_interrupts). The step then records 'interrupted' and
    stops; this process records it and exits 143. A step killed without a record stays 'running' with no live job, which
    the driver reads as killed (advance) and resubmits; --resume redoes only the unfinished units."""

    def __init__(self):
        self.got = False
        self.child = None
        self.sent = False

    def forward(self):
        if self.got and self.child is not None and not self.sent:
            self.sent = True
            try:
                os.kill(self.child, signal.SIGTERM)
            except ProcessLookupError:
                pass

    def __call__(self, signum, frame):
        self.got = True
        self.forward()


def _write_item(job, item, rec):
    _wjson(item_path(job, item), rec)


def run_stage(job, item, k):
    """The body of a stage's Slurm job: run chain step ``k`` of ``item`` and record it in the item record, as the runner's
    chain does (one entry per step: status, rc, started, finished, attempt, host, Slurm job). Exit 0 when the step ended done
    or no-input (afterok then releases the next stage), 2 refused, 1 otherwise. Requeue-safe: a step the record shows done
    or no-input is not run again (exit 0), and a step that runs again gets --resume (forwarded at job creation) so its
    finished units are skipped."""
    r = _runner()
    cfg = _cfg()
    j = r.load_job(job)
    if not j.get('chain_steps'):
        print(f'drive stage: job {job} is not a chain job', flush=True)
        return 1
    argvs = r.step_argvs(j, item)
    if not 0 <= k < len(argvs):
        print(f'drive stage: step {k} is outside the chain of {len(argvs)} steps', flush=True)
        return 1
    rec = r.item_state(job, item)
    steps = list(rec.get('steps') or [])
    tag = f'{item} step {k + 1}/{len(argvs)} {argvs[k][0]}'
    if k < len(steps) and steps[k].get('status') in DONE_STEP:
        print(f'===== {_now()} {tag}: already {steps[k]["status"]} (record); nothing to run', flush=True)
        return 0
    for i in range(k):
        if not (i < len(steps) and steps[i].get('status') in DONE_STEP):
            print(f'===== {_now()} {tag}: step {i + 1} is not done in the record; not run', flush=True)
            return 1
    prev = steps[k] if k < len(steps) else {}
    root_ = j.get('code_root') or j['pkg_root']
    entry = {'step': k, 'name': argvs[k][0], 'status': 'running', 'started': _now(), 'host': _host(),
             'attempt': int(prev.get('attempt', 0)) + 1, 'slurm_job': os.environ.get('SLURM_JOB_ID'),
             'slurm_restart': int(os.environ.get('SLURM_RESTART_COUNT') or 0)}
    if j.get('code_commit'):
        entry['code_commit'] = j['code_commit']    # the code this step ran (`drive retry --code` may re-pin the job)
    if k < len(steps):
        steps[k] = entry
    else:
        steps.append(entry)
    rec.update(status='running', host=entry['host'], chain=j.get('chain'), steps=steps, step=k,
               log=os.path.join(r.job_dir(job), 'logs', f'{r._safe(item)}.log'), driver=True)
    rec['attempts'] = int(rec.get('attempts', 0)) + 1
    try:                                           # gate R-ROOTS on the node the stage runs on (a disk not mounted here)
        miss = r.missing_roots(j.get('chain_roots') or [])
    except Exception as e:                         # the check could not run: an error, retried by the driver's rule
        entry.update(status='error', rc=None, finished=_now(), reason=f'R-ROOTS check raised {type(e).__name__}: {e}')
        rec.update(status='error', rc=None, finished=_now())
        _write_item(job, item, rec)
        print(f'===== {_now()} {tag}: not run - {entry["reason"]}', flush=True)
        return 1
    if miss:
        why = (f'R-ROOTS: this host ({_host()}) cannot read root(s) the chain {j.get("chain")} reads: '
               + '; '.join(f'{ref} = {p}: {w}' for ref, p, w in miss))
        entry.update(status='refused', rc=2, finished=_now(), reason=why)
        rec['refusal'] = why
        close_record(j, rec, 'refused')
        rec.update(rc=2, finished=_now())
        _write_item(job, item, rec)
        print(f'===== {_now()} {tag}: REFUSED before the step - {why}', flush=True)
        return 2
    cores, why = stage_cores()
    if cores is None:
        entry.update(status='error', rc=None, finished=_now(), reason=f'placement: {why}')
        rec.update(status='error', rc=None, finished=_now())
        _write_item(job, item, rec)
        print(f'===== {_now()} {tag}: not run - {why}', flush=True)
        return 1
    full = [j['python']] + list(cfg.driver.STEP_HEAD) + argvs[k] + ['--cores', cores]
    entry.update(argv=full, cores=cores)
    rec['argv'] = full
    cellwise = bool(j.get('cell_refusals'))
    env = r._child_env(j, root_)
    env.pop(r.OUTCOME_FD_ENV, None)
    env.pop(UPSTREAM_ENV, None)
    if cellwise:
        # the cells earlier steps of the hour refused: the unit framework refuses them in this step before any work
        # (record.UPSTREAM_ENV, code UPSTREAM-REFUSED) - the runner's chain rule
        upstream = r.upstream_of(r.refused_cells_of(steps[:k]), full)
        if upstream:
            env[UPSTREAM_ENV] = json.dumps(upstream, sort_keys=True)
    print(f'\n===== {_now()} {_host()} slurm job {entry["slurm_job"]} (restart {entry["slurm_restart"]}) attempt '
          f'{entry["attempt"]} {tag}: {" ".join(map(shlex.quote, full))}'
          + (f'  [code {j["code_commit"]}]' if j.get('code_commit') else ''), flush=True)
    term = _Term()
    old = signal.signal(signal.SIGTERM, term)
    ofile = tempfile.TemporaryFile(prefix='exopipe3_step_outcome_')      # the step's outcome (runner.step_outcome)
    try:
        env[r.OUTCOME_FD_ENV] = str(ofile.fileno())
        p = subprocess.Popen(full, stdin=subprocess.DEVNULL, cwd=root_, env=env, pass_fds=(ofile.fileno(),),
                             start_new_session=True)
        term.child = p.pid
        term.forward()                             # a SIGTERM that came while the step was being started
        entry['pid'] = rec['pid'] = p.pid
        _write_item(job, item, rec)
        rc = p.wait()
        outcome = r.read_outcome(ofile)
    finally:
        signal.signal(signal.SIGTERM, old)
        ofile.close()
    s = 'interrupted' if term.got else r.RC_STATUS.get(rc, 'error')
    cells = r.cell_refusals(outcome, rc) if cellwise and not term.got else None
    na = r.not_allowed_of(outcome, rc) if j.get('not_allowed_goes_on') and not term.got else None
    entry.update(status=CELLS_REFUSED if cells is not None else NOT_ALLOWED if na else s, rc=rc, finished=_now())
    if na:
        entry['not_allowed'] = na
        print(f'===== {_now()} {tag}: not allowed to write production: --out {na["out"]} is under the production root '
              f'{na["root"]} and paths.PRODUCTION_WRITES_ALLOWED does not open it to {na["key"]!r}; the chain goes on',
              flush=True)
    if outcome is not None:
        entry['units'] = r.unit_counts(outcome)
        entry['unit_subbands'] = unit_subbands(outcome)      # the evidence of the production record (retention_subbands)
        if r.waiting_of(outcome):
            entry['waiting'] = r.waiting_of(outcome)
    if cells is not None:
        entry['refused_cells'] = cells
        entry['upstream_refused_units'] = sum(1 for u in outcome.get('units') or [] if u.get('upstream'))
        for c in cells:
            print(f'===== {_now()} {tag}: refused cell {c["cell"]}' + (f' {c["subband"]}' if c.get('subband') else '')
                  + f' (unit {c["unit"]}, code {c["code"] or "none named"}): {c["reason"]}', flush=True)
    s = entry['status']
    if s in DONE_STEP:
        if k == len(argvs) - 1:
            close_record(j, rec, item_outcome(j, rec))
        else:
            rec['status'] = 'running'
    elif s == 'refused':
        close_record(j, rec, 'refused')
    else:
        rec['status'] = 'error'
    rec.update(rc=rc, finished=_now())
    _write_item(job, item, rec)
    print(f'===== {_now()} {tag}: {s} (exit {rc}); item {rec["status"]}', flush=True)
    if s in DONE_STEP:
        return 0
    return 2 if s == 'refused' else (143 if s == 'interrupted' else 1)


CLOSING_LOST = 'closing_jobs_lost'      # item record: closing jobs of this closing that ended with steps unfinished (advance)


def closing_step_ended(entry, last):
    """Whether a closing step needs no further closing job. The last one (the email) has ended only when it ran to its own
    end: lost with its job, or stopped by a SIGTERM, it runs again - otherwise the hour would have no email. A step before it
    that a SIGTERM stopped (scancel, the job's time limit) is not repeated: a second job would meet the same limit, and the
    email would wait for it; the email says how to run it by hand (lib/notify/peelqa.py)."""
    s = entry.get('status')
    return s not in (None, 'running') and not (last and s == 'interrupted')


def closing_job_limits(n_steps):
    """(lost jobs after which a closing job goes straight to the last closing step, the email; lost jobs that are submitted
    again). The steps before the email get driver.RETRY closing jobs in all, at least one, and the email then has its own
    driver.RETRY resubmissions: however the jobs before it were lost, it is left at least one closing job of its own."""
    retry = int(_cfg().driver.RETRY)
    early = max(1, retry) if n_steps > 1 else 0
    return early, early + retry


def run_finally(job, item):
    """The body of an hour's closing job: the chain's closing steps (runner.CHAIN_FINALLY), each once, with the item record
    for {record}; their exit codes are recorded under 'finally' and never change the item's status (the runner's rule).
    Requeue-safe: a closing step that has ended (closing_step_ended) is not run again. One count decides when the steps
    before the last one (the email) are given up: the closing jobs lost so far, whichever step they were lost in and also
    before any step (CLOSING_LOST, written by advance before it submits the next job). At closing_job_limits' first number
    the steps before the email are recorded as an error and passed over: they must not cost the hour its email."""
    r = _runner()
    j = r.load_job(job)
    tmpls = j.get('chain_finally') or []
    rec = r.item_state(job, item)
    status = rec.get('status')
    if status not in CHAIN_END:
        print(f'drive finally: item {item} is {status!r}, not ended; no closing step runs', flush=True)
        return 1
    ipath = item_path(job, item)
    rec['chain_status'] = status
    fin = list(rec.get('finally') or [])
    root_ = j.get('code_root') or j['pkg_root']
    head = [j['python']] + list(_cfg().driver.STEP_HEAD)
    early, _ = closing_job_limits(len(tmpls))
    for k, tmpl in enumerate(tmpls):
        last = k == len(tmpls) - 1
        prev = fin[k] if k < len(fin) else {}
        if closing_step_ended(prev, last):
            continue
        tries = int(prev.get('tries') or 0)
        # a job that Slurm itself put back in the queue keeps its job number, so advance never sees it end: the step's own
        # unfinished entries count it
        lost = max(int(rec.get(CLOSING_LOST) or 0), tries)
        if not last and lost >= early:
            entry = dict({'step': k, 'name': tmpl[0], 'tries': tries}, **prev)
            entry.update(status='error', finished=_now(), reason=f'{lost} closing job{"s" if lost != 1 else ""} of this hour '
                         f'ended without finishing (out of memory, or a node failure), {tries} of them in this step')
            fin[k:k + 1] = [entry]
            rec['finally'] = fin
            _write_item(job, item, rec)
            print(f'{_now()} closing step {k + 1}/{len(tmpls)} ({tmpl[0]}) given up: {entry["reason"]}', flush=True)
            continue
        full = head + [a.replace('{item}', item).replace('{record}', ipath) for a in r._subst_vars(tmpl)] \
            + list(j.get('forward_argv') or [])
        entry = {'step': k, 'name': tmpl[0], 'argv': full, 'status': 'running', 'started': _now(), 'host': _host(),
                 'slurm_job': os.environ.get('SLURM_JOB_ID'), 'tries': tries + 1}
        if k < len(fin):
            fin[k] = entry
        else:
            fin.append(entry)
        rec['finally'] = fin
        _write_item(job, item, rec)
        print(f'\n===== {_now()} {_host()} closing step {k + 1}/{len(tmpls)} (chain {status}): '
              f'{" ".join(map(shlex.quote, full))}', flush=True)
        term = _Term()
        old = signal.signal(signal.SIGTERM, term)
        try:
            p = subprocess.Popen(full, stdin=subprocess.DEVNULL, cwd=root_, env=r._child_env(j, root_),
                                 start_new_session=True)
            term.child = p.pid
            term.forward()
            entry['pid'] = p.pid
            _write_item(job, item, rec)
            frc = p.wait()
        finally:
            signal.signal(signal.SIGTERM, old)
        # a step that ended by itself although the SIGTERM had come keeps its own end: an email already sent is not sent again
        stopped = term.got and frc not in r.RC_STATUS
        entry.update(status='interrupted' if stopped else r.RC_STATUS.get(frc, 'error'), rc=frc, finished=_now())
        if stopped:
            entry['reason'] = 'the closing job was stopped in this step (SIGTERM: canceled, or at its time limit)'
        _write_item(job, item, rec)
        if term.got:
            return 143
    rec['finally'] = fin
    _write_item(job, item, rec)
    return 0


# ---------------------------------------------------------------------------------------------------------------------
# Slurm submission of an hour's stages
# ---------------------------------------------------------------------------------------------------------------------

def stage_name(epoch, k):
    return f'{_cfg().driver.JOB_PREFIX}{epoch}.s{k}'


def fin_name(epoch):
    return f'{_cfg().driver.JOB_PREFIX}{epoch}.fin'


def periodic_name(name):
    return f'{_cfg().driver.JOB_PREFIX}periodic.{name}'


def _job_env(pkg_root, site_file):
    """The variables of the runner's step environment (runner._child_env: the package root first on PYTHONPATH,
    EXOPIPE3_SITE, runner.ENV_DEFAULTS) that differ from this process's; the job gets the rest from it (--export=ALL)."""
    env = _runner()._child_env({'pkg_root': pkg_root, 'site_file': site_file})
    return {k: v for k, v in env.items() if os.environ.get(k) != v}


def srun_argv(cpus):
    """The job-step prefix of a job's command (driver.SRUN; [] when ''): one task with every core of the job."""
    head = shlex.split(_cfg().driver.SRUN or '')
    return head + ['--ntasks=1', '--nodes=1', f'--cpus-per-task={int(cpus)}', '--export=ALL'] if head else []


def shell_command(pkg_root, site_file, argv, cpus=None):
    """A job's command line: cd to the package tree, then exec the command with the runner's step environment, as a job
    step (srun_argv) when ``cpus`` is given."""
    env = _job_env(pkg_root, site_file)
    argv = (srun_argv(cpus) if cpus else []) + list(argv)
    return (f'cd {shlex.quote(pkg_root)} && exec env ' + ' '.join(f'{k}={shlex.quote(v)}' for k, v in sorted(env.items()))
            + ' ' + ' '.join(map(shlex.quote, argv)))


def resources(step_name):
    res = _cfg().driver.STEP_RESOURCES
    return dict(res.get(step_name) or res['default'])


def resources_line():
    m = _cfg().driver.STEP_RESOURCES_MEASURED
    return (f'stage resources measured: {m}' if m else 'stage resources NOT MEASURED (driver.STEP_RESOURCES are '
            'placeholders until one hour runs end to end under Slurm: driver.STEP_RESOURCES_MEASURED)')


def _own_setting(option, value):
    """Does a forwarded option set nothing but the driver's own sections, driver.* and front.*? --config FILE: every line of it."""
    lines = [value]
    if option == '--config':
        try:
            with open(value) as f:
                lines = [x for x in (y.split('#', 1)[0].strip() for y in f) if x]
        except OSError:                             # the step itself refuses it
            return False
    return all(x.startswith(('driver.', 'front.')) for x in lines)


def step_forward(forward):
    """The driver's forwarded arguments without the settings of its own sections (_own_setting), which no step of the chain reads. A
    step that holds a production allowance key refuses a run in which any setting names a path, so these must not reach it."""
    out, i = [], 0
    while i < len(forward):
        a = forward[i]
        if a in ('--set', '--ruling-for', '--config') and i + 1 < len(forward):
            if not _own_setting(a, forward[i + 1]):
                out += [a, forward[i + 1]]
            i += 2
            continue
        out.append(a)
        i += 1
    return out


class Pass:
    """One pass of the driver (tick): its options, the live Slurm jobs and the actions taken (printed, and in a dry run the
    only effect)."""

    def __init__(self, dry=False, nodes=None, partition=None, forward=(), code=None, out=None):
        self.dry = dry
        self.nodes_spec = nodes
        self.partition = partition
        self.forward = list(forward or ())          # to the driver's own job processes (drive stage / finally)
        self.step_forward = step_forward(self.forward)   # to the chain's steps
        self.code = code
        self.user = getpass.getuser()
        self.live = {}
        self.hours = {}             # the hours in flight and waiting, as this pass has them (tick)
        self.submitted = set()      # the front end's jobs of this pass (squeue was read before them)
        self.gpu_jobs = None        # {host: live GPU jobs of the front ends}, counted at first need (front.gpu_node)
        self.new_coadds = {}        # LST -> what its new co-adds are missing, '' = installed; one look per pass (new_coadds.still)
        self.actions = []
        self.say = out or (lambda s: print(s, flush=True))
        self.changed = set()
        self._free = {}             # (host, path) -> free bytes, read once per pass (free_bytes runs ssh for another host)
        self._states = {}           # node -> sinfo state, read once per pass (None: sinfo failed)
        self._all = False           # every node sinfo lists, read once per pass (None: sinfo failed)
        self._parts = False         # partitions sinfo lists for this user, read once per pass (None: sinfo failed)
        self.rt_runs, self.rt_spent = 0, 0.0   # `retention record` runs and their seconds in this pass (record_retention)

    def out(self, text):
        """One line of the driver's log; an ALARM line also goes where a person sees it (alarm)."""
        self.say(text)
        if text.startswith('ALARM') and not self.dry:
            alarm(text)

    def free(self, host, path):
        if (host, path) not in self._free:
            self._free[(host, path)] = free_bytes(host, path)
        return self._free[(host, path)]

    def node_state(self, host):
        """The node's sinfo state ('' when sinfo failed or does not list it); one sinfo per pass for the pool's nodes."""
        if host not in self._states:
            ask = [n for n in dict.fromkeys(self.nodes() + [host]) if n not in self._states]
            got = slurm.node_states(ask)
            for n in ask:
                self._states[n] = (got or {}).get(n, '')
        return self._states[host]

    def all_nodes(self):
        if self._all is False:
            self._all = slurm.nodes()
        return self._all

    def act(self, text):
        self.actions.append(text)
        self.out(('DRY-RUN ' if self.dry else '') + text)

    def partition_of(self, tier):
        return self.partition or (_cfg().driver.PARTITIONS or {}).get(tier)

    def partition_refusal(self, part):
        """Why the driver may not submit to partition ``part`` now, or None: sinfo (one per pass) does not list it for this
        user. A failed sinfo refuses nothing (sbatch still refuses an unknown partition)."""
        if self._parts is False:
            self._parts = slurm.partitions()
        if self._parts is None or part in self._parts:
            return None
        return _no_partition([part], self._parts, self.user)

    def nodes(self):
        spec = self.nodes_spec or _cfg().driver.NODE_POOL
        if not spec:
            return []
        return [h for h, _ in _runner().parse_nodes(spec)]

    def hour_jobs(self, epoch):
        """{key: [(job id, state, reason)]} of the hour's live jobs; key = stage index or 'fin'."""
        pre = f'{_cfg().driver.JOB_PREFIX}{epoch}.'
        out = {}
        for jid, v in self.live.items():
            nm = v['name']
            if not nm.startswith(pre):
                continue
            tail = nm[len(pre):]
            key = 'fin' if tail == 'fin' else (int(tail[1:]) if tail[:1] == 's' and tail[1:].isdigit() else None)
            if key is not None:
                out.setdefault(key, []).append((jid, v['state'], v['reason']))
        return out


def _no_partition(missing, listed, user):
    return (f'Slurm partition{"s" if len(missing) > 1 else ""} {", ".join(missing)} not listed by sinfo for user {user} '
            f'(listed: {", ".join(sorted(listed)) or "none"}): the ExoPipe Slurm configuration (cutover row 36) is not applied, '
            f'or this user may not use {"them" if len(missing) > 1 else "it"} (driver.PARTITIONS; --partition)')


def partitions_refusal(ps):
    """At the start of `drive loop` and `drive tick` (steps/drive.py): the refusal text when a partition the driver would
    submit to (driver.PARTITIONS per tier, or --partition) is not listed by sinfo for this user, else None. A tier without a
    partition submits nothing (its hours wait); a failed sinfo refuses nothing here (each pass checks again)."""
    parts = sorted({p for p in (ps.partition_of(t) for t in TIERS) if p})
    missing = [p for p in parts if ps.partition_refusal(p)]
    return _no_partition(missing, ps._parts, ps.user) if missing else None


def licenses(text):
    """{name: number} of a license request ('lustre_heavy:1', as sbatch --licenses)"""
    pairs = [x.strip().partition(':') for x in (text or '').split(',') if x.strip()]
    return {name: int(n or 1) for name, _, n in pairs}


def slurm_licenses(text):
    """The part of a license request that Slurm keeps: without the names that the driver counts itself (driver.LICENSE_LIMITS)"""
    return ','.join(f'{k}:{n}' for k, n in licenses(text).items() if not (_cfg().driver.LICENSE_LIMITS or {}).get(k)) or None


def license_wait(ps, text):
    """Why a job that requests these licenses must wait, or None. Of the names in driver.LICENSE_LIMITS each live job of a front end
    holds what it requested, pending or running, and each hour in its Phase 3 chain one stage's request (driver.LICENSES). So only this
    driver's own jobs count: not those of other programs or users, nor the driver's GPU and calibration jobs, which request none."""
    limits = _cfg().driver.LICENSE_LIMITS or {}
    for name, n in licenses(text).items():
        if limits.get(name):
            held = sum(licenses(x.get('licenses')).get(name, 0) for h in ps.hours.values() for x in h.get('submissions') or []
                       if x['jobid'] in ps.live or x['jobid'] in ps.submitted)
            held += sum(licenses(_cfg().driver.LICENSES).get(name, 0) for h in ps.hours.values() if h['state'] == 'active')
            if held + n > limits[name]:
                return f'{held} of {limits[name]} {name} licenses are held (driver.LICENSE_LIMITS)'
    return None


def _stage_argv(job, epoch, k, forward, jobs_root):
    return ['drive', 'stage', job, epoch, str(k), '--cores', 'none', '--set', f'runner.JOBS_ROOT={jobs_root}'] + list(forward)


def _fin_argv(job, epoch, forward, jobs_root):
    return ['drive', 'finally', job, epoch, '--cores', 'none', '--set', f'runner.JOBS_ROOT={jobs_root}'] + list(forward)


def submit_chain(ps, h, j, k0, why):
    """Submit stages k0 .. end of the hour's chain, each after the one before (afterok) and never beside another job of the
    same stage (singleton), on the hour's node; while the hour's 10-second cubes are missing, only up to the 10-minute steps
    (cubes.end_of). Records each submission in the hour; stops at a refused sbatch (the next pass resubmits from the open step)."""
    from exopipe.phase3.core import cubes
    cfg = _cfg()
    r = _runner()
    epoch = h['epoch']
    part = ps.partition_of(h['tier'])
    job = h['job'] or '<new job>'
    jobs_root = j.get('jobs_root') or r.jobs_root()
    log = os.path.join(jobs_root, job, 'logs', f'{r._safe(epoch)}.log')
    prev = None
    n = len(j['chain_steps'])
    end, waits = cubes.end_of(h, j, k0)
    if end == k0:
        cubes.hold(ps, h, k0, waits)
        return
    ps.act(f'SUBMIT {epoch} ({h["tier"]}, node {h["node"]}, partition {part}) stages {k0 + 1}..{end} of {n}: {why}'
           + (f'; stage {end + 1} later: {waits}' if waits else ''))
    for k in range(k0, end):
        res = resources(j['chain_steps'][k][0])
        dep = ','.join(([f'afterok:{prev}'] if prev else []) + ['singleton'])
        cmd = shell_command(j['pkg_root'], j.get('site_file'),
                            [j['python'], '-m', 'exopipe.phase3'] + _stage_argv(job, epoch, k, ps.forward, jobs_root),
                            cpus=res['cpus'])
        kw = dict(name=stage_name(epoch, k), partition=part, time_limit=res['time'], mem=res['mem'], cpus=res['cpus'],
                  output=log, chdir=j['pkg_root'], nodelist=h['node'], dependency=dep,
                  licenses=slurm_licenses(cfg.driver.LICENSES))
        if ps.dry:
            ps.out('    ' + ' '.join(map(shlex.quote, slurm.sbatch_argv(cmd, **kw))))
            prev = f'<job of stage {k + 1}>'
            continue
        try:
            jid = slurm.submit(cmd, **kw)
        except slurm.SlurmError as e:
            _note(h, f'sbatch of stage {k + 1} refused: {e}')
            ps.out(f'  sbatch of {epoch} stage {k + 1} refused: {e}')
            break
        h['submissions'].append({'kind': 'stage', 'step': k, 'jobid': jid, 'submitted': _now(), 'why': why,
                                 'partition': part, 'node': h['node'], 'acct': None, 'resources': res,
                                 'resources_measured': cfg.driver.STEP_RESOURCES_MEASURED})
        _persist(ps, h)
        ps.out(f'  {stage_name(epoch, k)} -> Slurm job {jid}' + (f' (after {prev})' if prev else ''))
        prev = jid
    _persist(ps, h)
    ps.changed.add(epoch)


def _usable(ps, node):
    """False only when Slurm reports the node unusable (an unknown state counts as usable: no action on it)."""
    state = ps.node_state(node)
    return not state or slurm.node_usable(state)


def submit_finally(ps, h, j, why):
    """Submit the hour's closing job: on the hour's node, or, when Slurm reports that node unusable, on the first usable node
    of the pool (the closing steps read the item record, not the node's scratch)."""
    cfg = _cfg()
    r = _runner()
    epoch = h['epoch']
    node = h['node'] if _usable(ps, h['node']) else next((n for n in ps.nodes() if _usable(ps, n)), h['node'])
    part = ps.partition_of(h['tier'])
    jobs_root = j.get('jobs_root') or r.jobs_root()
    res = cfg.driver.FINALLY_RESOURCES
    cmd = shell_command(j['pkg_root'], j.get('site_file'),
                        [j['python'], '-m', 'exopipe.phase3'] + _fin_argv(h['job'], epoch, ps.forward, jobs_root),
                        cpus=res['cpus'])
    kw = dict(name=fin_name(epoch), partition=part, time_limit=res['time'], mem=res['mem'], cpus=res['cpus'],
              output=os.path.join(jobs_root, h['job'], 'logs', f'{r._safe(epoch)}.log'), chdir=j['pkg_root'],
              nodelist=node, dependency='singleton')
    ps.act(f'CLOSE {epoch}: chain {h["outcome"]}; closing steps {len(j["chain_finally"])} ({why})'
           + (f'; on {node}: Slurm reports {h["node"]} {ps.node_state(h["node"])}' if node != h['node'] else ''))
    if ps.dry:
        ps.out('    ' + ' '.join(map(shlex.quote, slurm.sbatch_argv(cmd, **kw))))
        return
    try:
        jid = slurm.submit(cmd, **kw)
    except slurm.SlurmError as e:
        _note(h, f'sbatch of the closing job refused: {e}')
        ps.out(f'  sbatch of {epoch} closing job refused: {e}')
        _persist(ps, h)
        return
    h['submissions'].append({'kind': 'finally', 'step': None, 'jobid': jid, 'submitted': _now(), 'why': why,
                             'partition': part, 'node': node, 'acct': None})
    _persist(ps, h)
    ps.out(f'  {fin_name(epoch)} -> Slurm job {jid}')
    ps.changed.add(epoch)


def _cancel(ps, h, ids, why):
    ids = sorted(set(ids))
    if not ids:
        return
    ps.act(f'CANCEL {h["epoch"]} Slurm jobs {",".join(ids)}: {why}')
    if ps.dry:
        return
    try:
        slurm.cancel(ids)
    except slurm.SlurmError as e:
        ps.out(f'  scancel failed: {e}')
    for i in ids:
        ps.live.pop(i, None)
    _note(h, f'cancelled {",".join(ids)}: {why}')
    _persist(ps, h)
    ps.changed.add(h['epoch'])


# ---------------------------------------------------------------------------------------------------------------------
# one hour's progress
# ---------------------------------------------------------------------------------------------------------------------

def _end_chain(ps, h, j, rec, outcome, why):
    h['outcome'] = outcome
    ps.changed.add(h['epoch'])
    live = [jid for key, js in ps.hour_jobs(h['epoch']).items() if key != 'fin' for jid, _, _ in js]
    _cancel(ps, h, live, f'the chain ended {outcome}; these stages can no longer run')
    if rec.get('status') != outcome and not ps.dry:
        close_record(j, rec, outcome)           # e.g. every step ended in an earlier pass: the record gets its end
        rec['finished'] = _now()
        _write_item(h['job'], h['epoch'], rec)
    if j.get('chain_finally'):
        h['state'] = 'closing'
        h['closing_from'] = len(h['submissions'])     # closing-job failures count only this closing's submissions
        submit_finally(ps, h, j, why)
    else:
        finish(ps, h, why)


def mark_failed(ps, h, j, rec, k, why):
    """The hour's chain ends 'failed' at step k (the driver's retries are used up): written into the item record (no job of
    the hour is live, so the driver is its only writer now)."""
    ps.act(f'FAIL {h["epoch"]} at stage {k + 1}: {why}')
    if ps.dry:
        return
    close_record(j, rec, 'failed')
    rec['failed_reason'] = f'stage {k + 1} ({j["chain_steps"][k][0]}): {why}'
    rec['finished'] = _now()
    _write_item(h['job'], h['epoch'], rec)


def advance(ps, h):
    """One hour in flight: act on its record and its live jobs (module docstring, pass step 4)."""
    if h['state'] == 'front':
        from exopipe.phase3.core import front
        front.advance(ps, h)
        return
    from exopipe.phase3.core import cubes
    cfg = _cfg()
    r = _runner()
    epoch = h['epoch']
    try:
        j = r.load_job(h['job'])
    except SystemExit as e:
        _note(h, f'runner job record unreadable: {e}')
        ps.out(f'{epoch}: runner job {h["job"]} unreadable ({e}); nothing done')
        return
    rec = r.item_state(h['job'], epoch)
    jobs = ps.hour_jobs(epoch)
    n = len(j['chain_steps'])
    if h['state'] == 'closing':
        fins = jobs.get('fin') or []
        subs = [x for x in h['submissions'][int(h.get('closing_from') or 0):] if x['kind'] == 'finally']
        fnode = subs[-1]['node'] if subs else h['node']
        if fins and all(st == 'PENDING' for _, st, _ in fins) and not _usable(ps, fnode):
            # pending on a node Slurm cannot use: cancelled and submitted again on a usable node (no failure counted)
            _cancel(ps, h, [jid for jid, _, _ in fins], f'the closing job is pending on {fnode}, which Slurm reports '
                                                         f'{ps.node_state(fnode)}')
            if not ps.dry and subs:
                h['fin_counted'] = subs[-1]['jobid']
            submit_finally(ps, h, j, f'rebooked: {fnode} is {ps.node_state(fnode)}')
            return
        if fins:
            return
        fin = rec.get('finally') or []
        nfin = len(j.get('chain_finally') or [])
        if len(fin) >= nfin and all(closing_step_ended(e, i == nfin - 1) for i, e in enumerate(fin[:nfin])):
            finish(ps, h, 'closing steps ended')
            return
        # a failure is a closing JOB of this closing that ended without finishing the steps; a pass whose sbatch refused
        # the closing job (no new submission) submits it again without counting one
        if subs and h.get('fin_counted') != subs[-1]['jobid']:
            f = int(h.get('fin_failures', 0)) + 1
            limit = closing_job_limits(nfin)[1]
            if not ps.dry:
                h['fin_failures'], h['fin_counted'] = f, subs[-1]['jobid']
                rec[CLOSING_LOST] = f            # for the next closing job (run_finally); no job of the hour is live now
                _write_item(h['job'], epoch, rec)
            if f > limit:
                _note(h, f'closing job ended {f} times without finishing its steps')
                finish(ps, h, f'closing steps unfinished after {f} jobs')
                return
            why = (f'resubmit: closing job {subs[-1]["jobid"]} ended without finishing its steps (failure {f}; '
                   f'given up after {limit + 1}: driver.RETRY {cfg.driver.RETRY})')
        else:
            why = 'the closing job is not in Slurm (its sbatch was refused): submitted again'
        submit_finally(ps, h, j, why)
        return
    status = rec.get('status')
    k = open_step(j, rec)
    steps = rec.get('steps') or []
    s = steps[k].get('status') if k is not None and k < len(steps) else None
    if k is None:
        _end_chain(ps, h, j, rec, item_outcome(j, rec), 'every stage done, no-input or cells-refused')
        return
    if status in ('refused', 'failed') or s == 'refused':
        _end_chain(ps, h, j, rec, 'refused' if s == 'refused' or status == 'refused' else 'failed',
                   f'stage {k + 1} ({j["chain_steps"][k][0]}) {s or status}')
        return
    mine = jobs.get(k) or []
    dep_never = [jid for jid, st, why in mine if why == DEP_NEVER]
    if mine and not dep_never:
        _node_unusable(ps, h, j, rec, jobs, k)     # pending on a node Slurm cannot use: cancelled, back to waiting
        return                                     # else the open stage's job is pending or running: wait
    before = [x for key, js in jobs.items() if key != 'fin' for x in js]
    if any(st in ('RUNNING', 'COMPLETING') for _, st, _ in before) and cubes.end_of(h, j, k)[0] == k:
        return                                     # the last stage before the wait for the cubes leaves Slurm by itself
    others = [jid for jid, _, _ in before]
    k0 = k
    if dep_never:
        why = f'stage {k + 1}\'s job waits on a parent job that failed ({DEP_NEVER}) although the record shows the parent done'
    elif s in ('error', 'interrupted', 'running'):
        why = f'stage {k + 1} ({j["chain_steps"][k][0]}) ended {s if s != "running" else "without recording an end (killed)"}'
    elif any(sub['kind'] == 'stage' and sub['step'] == k and not sub.get('superseded') for sub in h['submissions']):
        why = f'stage {k + 1} has no live job and never started (cancelled or lost while pending)'
    else:
        why = f'first submission from stage {k + 1}'
    if h.get('why_next') and not (s in ('error', 'interrupted', 'running') and not dep_never):
        why = f'{h["why_next"]}; {why}'
    if not ps.dry:
        h.pop('why_next', None)
    _cancel(ps, h, others, f'resubmitting from stage {k + 1}')
    if s in ('error', 'interrupted', 'running') and not dep_never:
        # one failure per ended attempt (its start and Slurm job): a pass that could not resubmit (sbatch refused) does not
        # count the same end again
        attempt = f'{steps[k].get("slurm_job")}|{steps[k].get("started")}'
        counted = h.setdefault('counted', {})
        f = int(h['failures'].get(str(k), 0)) + (counted.get(str(k)) != attempt)
        if f > cfg.driver.RETRY:
            mark_failed(ps, h, j, rec, k, f'{why}; {f - 1} resubmissions used (driver.RETRY {cfg.driver.RETRY})')
            if not ps.dry:
                rec = r.item_state(h['job'], epoch)
            _end_chain(ps, h, j, rec, 'failed', why)
            return
        if not ps.dry:
            h['failures'][str(k)] = f
            counted[str(k)] = attempt
        why += f'; resubmission {f} of {cfg.driver.RETRY}'
        # the runner's retry rule (resume_steps): the steps that did not end done run again (no-input included), and in a
        # cell-refusal chain every step from the first that ended neither done nor no-input
        ks = resume_steps(j, rec)
        k0 = ks[0] if ks else k
        if not ps.dry:
            requeue(h['job'], epoch, rec, ks)
        if k0 != k:
            why += f'; the runner\'s retry rule runs again from stage {k0 + 1}'
    submit_chain(ps, h, j, k0, why)


def _node_unusable(ps, h, j, rec, jobs, k):
    """The open stage's job is pending on the hour's node and Slurm reports that node unusable (down, drained, draining,
    not responding, ...; slurm.node_usable): cancel the hour's jobs (exact ids) and put the hour back to waiting with the
    reason recorded. An hour none of whose stages has run is rebooked on any node; one whose stages ran there keeps the node
    (their scratch is on it) and waits for it, holding no window place. True when it acted."""
    mine = jobs.get(k) or []
    node = h.get('node')
    if not node or not mine or any(st != 'PENDING' for _, st, _ in mine):
        return False
    state = ps.node_state(node)
    if not state or slurm.node_usable(state):       # unknown (sinfo failed or does not list it) or usable: wait
        return False
    reasons = ','.join(sorted({why for _, _, why in mine}))
    bound = bool(rec.get('steps'))
    why = (f'stage {k + 1}\'s Slurm job {",".join(jid for jid, _, _ in mine)} is pending ({reasons}) on {node}, which Slurm '
           f'reports {state}')
    ids = [jid for key, js in jobs.items() if key != 'fin' for jid, _, _ in js]
    _cancel(ps, h, ids, why)
    s = (rec.get('steps') or [])[k:k + 1]
    if s and str(s[0].get('slurm_job')) in ids and not ps.dry:   # it had run there and Slurm requeued it (preempted): no failure (advance)
        h.setdefault('counted', {})[str(k)] = f'{s[0].get("slurm_job")}|{s[0].get("started")}'
    ps.act(f'REBOOK {h["epoch"]}: {why}; ' + (f'its stages ran on {node} (scratch): it waits for that node' if bound else
                                              'no stage has run: booked again on any usable node'))
    if ps.dry:
        return True
    h.setdefault('rebooked', []).append({'time': _now(), 'node': node, 'node_state': state, 'pending_reason': reasons,
                                         'kept_node': bound})
    h.update(state='waiting', booking={}, why_next=f'rebooked after {node} became {state}')
    if not bound:
        h['node'] = None
    h['waiting_reason'] = why + (f'; waits for {node} (its stages\' scratch is there)' if bound else '; rebooking')
    _note(h, h['waiting_reason'])
    _persist(ps, h)
    ps.changed.add(h['epoch'])
    return True


def finish(ps, h, why):
    """The hour has ended: its booking is released, and it moves to finished/ once every submission has its sacct record
    (settle); until then it stays in hours/ as 'accounting' (no booking, no window place)."""
    ps.act(f'FINISH {h["epoch"]}: {h.get("outcome")}; booking released ({why})')
    if ps.dry:
        record_retention(ps, h)                    # prints the production record it would write
        return
    h['state'] = 'accounting'
    h['finished'] = _now()
    h['released'] = dict(h.get('booking') or {})
    h['booking'] = {}
    _note(h, f'finished {h.get("outcome")}: {why}')
    ps.changed.add(h['epoch'])
    account(ps, {h['epoch']: h})
    settle(ps, h)


def settle(ps, h):
    """An 'accounting' hour whose every submission has its sacct record (account: an end state, or 'unknown' a day after
    submission) and whose production record is written or not owed (record_retention) moves to finished/. True when it
    moved."""
    if ps.dry or h.get('state') != 'accounting':
        return False
    if not record_retention(ps, h) or any(x.get('acct') is None for x in h.get('submissions') or []):
        _persist(ps, h)
        return False
    h['state'] = 'finished'
    _wjson(hour_path(h['epoch'], finished=True), h)
    try:
        os.unlink(hour_path(h['epoch']))
    except FileNotFoundError:
        pass
    ps.changed.discard(h['epoch'])
    return True


# ---------------------------------------------------------------------------------------------------------------------
# the hour's production record in the retention table (cutover row 40)
# ---------------------------------------------------------------------------------------------------------------------

def hour_utc_range(epoch):
    """(start, end), whole seconds since 1970 UTC, of the hour <LST>_<date> as Phase 1 processes it: the range of LST h that
    starts first at or after 00:00 UTC of the date (core/sidereal.py: a run --range <h>h-<h+1>h --date D), both ends rounded
    down to the second, so the ranges of consecutive hours meet without a gap or an overlap."""
    import calendar
    from exopipe.phase3.core import cells, sidereal
    lst, date = cells.parse_epoch(epoch)
    day0 = calendar.timegm(time.strptime(date, '%Y-%m-%d'))
    start, end = min(r for r in sidereal.lst_hour_ranges(date, lst) if r[0] >= day0)
    return int(start), int(end)


def unit_subbands(outcome):
    """{subband: {unit status: count}} of the units a step's outcome names with a subband (runner.step_outcome: the unit's
    meta), the stage entry's evidence of which subbands of the hour the step processed."""
    by = {}
    for u in (outcome or {}).get('units') or []:
        sb = u.get('subband')
        if isinstance(sb, str) and sb:
            st = str(u.get('status'))
            by.setdefault(sb, {})
            by[sb][st] = by[sb].get(st, 0) + 1
    return {k: dict(sorted(v.items())) for k, v in sorted(by.items())}


UNIT_DONE = ('done', 'skipped-valid')       # a unit that ended with its output (skipped-valid: done by an earlier attempt)


def imaged_only_done(h):
    """The subbands without a search (imaged_subbands.IMAGED_ONLY: 13 MHz) whose raw data went through the pipeline: their Phase 1
    stage of this hour's front end ended done (images in the archive), Phase 2 was copied out and verified, and Phase 2 took
    them: the run holds their hour images in Stokes I and V. Phase 2 can leave a subband out with no more than a line in its
    log (an incomplete Phase 1 attempt); an excluded one is renamed <subband>.excluded and is in excluded_subbands.csv."""
    from exopipe.common import phase2_refusals
    from exopipe.common.imaged_subbands import IMAGED_ONLY
    f, run = h.get('front') or {}, h.get('phase2_run')
    if f.get('outcome') != 'done' or not run or not os.path.isdir(run):
        return ()
    try:
        excluded = phase2_refusals.of_run(run)
    except (phase2_refusals.Unreadable, OSError, KeyError):     # not known what Phase 2 left out: no evidence
        return ()

    def taken(sb):
        return all(any(os.path.isfile(i) and os.path.getsize(i) > 0
                       for i in glob.glob(os.path.join(run, sb, s, 'deep', f'{sb}-{s}-*.fits'))) for s in 'IV')
    return tuple(sb for sb in IMAGED_ONLY
                 if (f.get('stages') or {}).get(f'p1.{sb}') == 'done' and sb not in excluded and taken(sb))


def retention_subbands(j, h, rec):
    """(subbands, None) of the hour whose raw data went through the pipeline BY EVIDENCE, or (None, why there are none).
    Fails closed: no record unless
      - the item record's status is the hour's outcome ('done' or 'cells-refused'; runner.item_state gives
        {'status': 'queued'} for a missing or unreadable record), and a cells-refused record names its refused cells;
      - every step of driver.RETENTION_EVIDENCE_STEPS (runner.step_label of a chain step; none configured: no record) is in
        the chain, ended done or cells-refused in this attempt, and recorded its units per subband (unit_subbands, from the
        step's outcome; a step that handed no outcome has none).
    A subband is recorded when, in every evidence step, it has at least one unit and every unit of it ended done or
    skipped-valid (a no-input, refused or planned unit, or a subband the step did not name, is not recorded), it is a
    science subband (instrument.ALL_SUBBANDS), and no refused cell of the item names it (its subband, its band's members,
    Full: all); a refused cell naming no subband or band gives no record at all. 13 MHz, which no chain step works on, is
    added to a record on the front end's evidence (imaged_only_done)."""
    from exopipe.phase3.core import cells
    cfg = _cfg()
    allsb = tuple(cfg.instrument.ALL_SUBBANDS)
    outcome, status = h.get('outcome'), rec.get('status')
    if outcome not in ('done', CELLS_REFUSED):
        return None, f'the chain ended {outcome}: its raw data did not go through the pipeline'
    if status != outcome:
        return None, f'the item record says {status!r}, the hour ended {outcome!r}: no record without a matching item record'
    refused_cells = rec.get('refused_cells') or []
    if outcome == CELLS_REFUSED and not refused_cells:
        return None, 'the item record is cells-refused but names no refused cell'
    ev = tuple(cfg.driver.RETENTION_EVIDENCE_STEPS or ())
    if not ev:
        return None, ('no evidence steps (driver.RETENTION_EVIDENCE_STEPS is empty: which stage releases the raw data is '
                      'Gregg\'s rule)')
    r = _runner()
    labels = [r.step_label(a) for a in j.get('chain_steps') or []]
    steps = rec.get('steps') or []
    done = None
    for name in ev:
        ks = [k for k, lab in enumerate(labels) if lab == name]
        if not ks:
            return None, f'evidence step {name!r} is not in the chain ({", ".join(labels) or "no steps"})'
        for k in ks:
            e = steps[k] if k < len(steps) else {}
            if e.get('status') not in ('done', CELLS_REFUSED):
                return None, f'evidence step {k + 1} ({name}) ended {e.get("status")!r}'
            us = e.get('unit_subbands')
            if not isinstance(us, dict):
                return None, f'evidence step {k + 1} ({name}) recorded no units per subband (no step outcome)'
            ok = {sb for sb, by in us.items() if by and all(st in UNIT_DONE for st in by)}
            done = ok if done is None else done & ok
    refused = set()
    for c in refused_cells:
        scope = str(c.get('cell') or '').rsplit('_', 1)[-1]
        named = set(cells.band_members(scope)) if (scope in allsb or cells.is_band(scope)) else set()
        named |= {c['subband']} if c.get('subband') in allsb else set()
        if not named:
            return None, f'refused cell {c.get("cell")!r} names no subband or band'
        refused |= named
    keep = tuple(sb for sb in allsb if sb in (done or set()) and sb not in refused)
    return (imaged_only_done(h) + keep, None) if keep else (None, 'no science subband has done units in every evidence step')


def retention_argv(ps, j, h, rec):
    """(argv after the interpreter, None) of the hour's `exopipe3 retention record`, or (None, why there is none)."""
    from exopipe.phase3.lib.retention import table
    sbs, why = retention_subbands(j, h, rec)
    if not sbs:
        return None, why
    start, end = hour_utc_range(h['epoch'])
    return (['-m', 'exopipe.phase3', 'retention', 'record', '--start', table.iso(start), '--end', table.iso(end),
             '--scopes', ','.join(sbs), '--produced', rec.get('finished') or h.get('finished') or _now(),
             '--source', f'exopipe3 drive: epoch chain {h["epoch"]}, runner job {h.get("job")}, ended {h.get("outcome")}',
             '--cores', 'none'] + ps.step_forward), None


def retention_retry_delay(attempts):
    """Seconds after a failed `retention record` (attempt ``attempts``) before the next: driver.RETENTION_RETRY_S doubling
    per attempt, capped at driver.RETENTION_RETRY_MAX_S."""
    d = _cfg().driver
    return min(float(d.RETENTION_RETRY_S) * 2 ** max(int(attempts) - 1, 0), float(d.RETENTION_RETRY_MAX_S))


RETENTION_SETTLED = ('recorded', 'none', 'off', 'skipped')


def record_retention(ps, h):
    """Cutover row 40: the ended hour's production record in the retention table. True when the hour needs nothing more of
    it (kept in the hour as 'retention': recorded, none (nothing to record by evidence: why), off (driver.RETENTION_RECORD
    False), skipped (`drive retention-skip`), or error). Never raises: an exception is this hour's error. An error prints an
    ALARM line and is tried again after retention_retry_delay; a pass runs at most driver.RETENTION_PASS_MAX records and
    starts none after driver.RETENTION_PASS_BUDGET_S seconds of them (the rest wait for the next pass, unchanged)."""
    rt = h.get('retention') or {}
    if rt.get('status') in RETENTION_SETTLED:
        return True
    try:
        return _record_retention(ps, h, rt)
    except Exception as e:                    # noqa: BLE001 - one hour's failure never stops the pass
        ps.out(f'ALARM retention record of {h.get("epoch")}: {type(e).__name__}: {e}')
        if not ps.dry:
            h['retention'] = dict(rt, status='error', rc=None, time=_now(), attempts=int(rt.get('attempts', 0)) + 1,
                                  output=f'{type(e).__name__}: {e}'[-600:])
            ps.changed.add(h.get('epoch'))
        return False


def _record_retention(ps, h, rt):
    cfg = _cfg()
    epoch = h['epoch']
    if not cfg.driver.RETENTION_RECORD:
        why = 'driver.RETENTION_RECORD is False'
        ps.act(f'RETENTION {epoch}: no production record ({why})')
        if not ps.dry:
            h['retention'] = {'status': 'off', 'why': why, 'time': _now()}
            ps.changed.add(epoch)
        return True
    if rt.get('status') == 'error' and time.time() - _ts(rt['time']) < retention_retry_delay(rt.get('attempts', 1)):
        return False
    r = _runner()
    j = r.load_job(h['job']) if h.get('job') else {}
    rec = r.item_state(h['job'], epoch) if h.get('job') else {}
    argv, why = retention_argv(ps, j, h, rec)
    if argv is None:
        ps.act(f'RETENTION {epoch}: no production record ({why})')
        if not ps.dry:
            h['retention'] = {'status': 'none', 'why': why, 'time': _now()}
            _note(h, f'no production record: {why}')
            ps.changed.add(epoch)
        return True
    at = {a: argv[argv.index(a) + 1] for a in ('--start', '--end', '--scopes', '--produced')}
    if ps.rt_runs >= int(cfg.driver.RETENTION_PASS_MAX) or ps.rt_spent >= float(cfg.driver.RETENTION_PASS_BUDGET_S):
        ps.out(f'RETENTION {epoch}: deferred to the next pass ({ps.rt_runs} record(s), {ps.rt_spent:.0f} s in this pass: '
               f'driver.RETENTION_PASS_MAX / RETENTION_PASS_BUDGET_S)')
        return False
    ps.act(f'RETENTION {epoch}: production record {at["--start"]} .. {at["--end"]}, {at["--scopes"]}, produced '
           f'{at["--produced"]}')
    if ps.dry:
        ps.out('    ' + ' '.join(map(shlex.quote, [sys.executable] + argv)))
        return True
    env = r._child_env({'pkg_root': r._pkg_root(), 'site_file': os.environ.get('EXOPIPE3_SITE', '')})
    t0 = time.time()
    ps.rt_runs += 1
    try:
        p = subprocess.run([sys.executable] + argv, cwd=r._pkg_root(), env=env, capture_output=True, text=True,
                           timeout=float(cfg.driver.RETENTION_TIMEOUT_S), stdin=subprocess.DEVNULL)
        rc, tail = p.returncode, ((p.stderr or '') + (p.stdout or '')).strip()[-600:]
    except (OSError, subprocess.TimeoutExpired) as e:
        rc, tail = None, f'{type(e).__name__}: {e}'
    finally:
        ps.rt_spent += time.time() - t0
    n = int(rt.get('attempts', 0)) + 1
    h['retention'] = dict(start=at['--start'], end=at['--end'], subbands=at['--scopes'], produced=at['--produced'],
                          rc=rc, time=_now(), attempts=n, status='recorded' if rc == 0 else 'error',
                          **({} if rc == 0 else {'output': tail}))
    ps.changed.add(epoch)
    if rc != 0:
        ps.out(f'ALARM retention record of {epoch}: exit {rc} (attempt {n}; again after {retention_retry_delay(n):.0f} s, '
               f'or `exopipe3 drive retention-skip --epochs {epoch} --reason TEXT`): {tail[-300:]}')
        return False
    _note(h, f'production record {at["--start"]} .. {at["--end"]} ({at["--scopes"]})')
    return True


def skip_retention(ps, hours, epoch, q):
    """`drive retention-skip`: an 'accounting' hour whose production record is not written (error, or never tried) is
    released without one: 'retention' becomes skipped, with the request's reason, user and time, and the attempt before it
    (kept in the hour's record, which finished/ keeps). Its raw data then have no production record: they never expire."""
    h = hours.get(epoch)
    rt = (h or {}).get('retention') or {}
    if not h or h.get('state') != 'accounting' or rt.get('status') in RETENTION_SETTLED:
        ps.out(f'{epoch}: not waiting for its production record ({(h or {}).get("state") or "not in flight"}'
               f'{", retention " + rt["status"] if rt.get("status") else ""}); retention-skip not applied')
        return
    reason = str(q.get('reason') or '').strip()
    if not reason:
        ps.out(f'{epoch}: retention-skip request without a reason ({q.get("by")}, {q.get("made")}); not applied')
        return
    ps.act(f'RETENTION-SKIP {epoch}: no production record; requested by {q.get("by")} at {q.get("made")}: {reason}')
    if ps.dry:
        return
    h['retention'] = {'status': 'skipped', 'why': reason, 'by': q.get('by'), 'requested': q.get('made'), 'time': _now(),
                      'previous': rt or None}
    _note(h, f'production record skipped by {q.get("by")}: {reason}')
    ps.changed.add(epoch)

# ---------------------------------------------------------------------------------------------------------------------
# space booking and node choice
# ---------------------------------------------------------------------------------------------------------------------

def free_bytes(host, path):
    """Free bytes of the file system holding ``path`` on ``host`` (statvfs here; on another host `stat -f` over ssh, the
    runner's ssh settings). None when it cannot be read."""
    if host in (None, '', 'localhost', _host()):
        try:
            st = os.statvfs(path)
        except OSError:
            return None
        return st.f_bavail * st.f_frsize
    env = dict(os.environ)
    env.update(_cfg().runner.SSH_PREFIX_ENV)
    try:
        r = subprocess.run(['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=20', host,
                            f'stat -f -c "%a %S" {shlex.quote(path)}'], capture_output=True, text=True, timeout=60, env=env)
        a, s = r.stdout.split()
        return int(a) * int(s) if r.returncode == 0 else None
    except (OSError, ValueError, subprocess.TimeoutExpired):
        return None


def booked(hours, key, skip=None):
    return sum(float(b) for h in hours.values() if h['epoch'] != skip and h['state'] in IN_FLIGHT
               for k, b in (h.get('booking') or {}).items() if k == key)


def pinned_node(h):
    """The node an hour must run on, or None: an hour that already has a runner job and a node keeps it (its finished
    stages' scratch is there; a retry or a rebook never moves it)."""
    return h.get('node') if h.get('job') else None


def book(ps, hours, h):
    """(node, booking, None) for the hour, or (None, None, why): the node (the hour's own node when it has one, pinned_node;
    else of ps.nodes()) that Slurm reports usable and whose scratch disk has the most room after the other hours' bookings
    and the floor, if that room holds driver.SCRATCH_BOOK_BYTES; and every driver.SHARED_BOOK path with room for its bytes.
    Free space and node states are read once per pass (Pass.free, Pass.node_state)."""
    cfg = _cfg()
    need, floor = float(cfg.driver.SCRATCH_BOOK_BYTES), float(cfg.driver.SCRATCH_FLOOR_BYTES)
    pin = pinned_node(h)
    nodes = [pin] if pin else ps.nodes()
    if not nodes:
        return None, None, 'no nodes: give --nodes or set driver.NODE_POOL'
    r = _runner()
    roots = [] if pin else r.chain_roots(cfg.driver.CHAIN, ps.step_forward)
    best, why = None, []
    for host in nodes:
        miss = r.missing_roots(roots, host)
        if miss:                                   # gate R-ROOTS: a node that cannot read a root the chain's steps read
            why.append(f'{host}: cannot read ' + ', '.join(f'{ref} = {p} ({w})' for ref, p, w in miss))
            continue
        state = ps.node_state(host)
        if state and not slurm.node_usable(state):
            why.append(f'{host}: Slurm reports it {state}')
            continue
        path = (cfg.site.SCRATCH_ROOT or {}).get(host)
        if not path:
            why.append(f'{host}: no site SCRATCH_ROOT')
            continue
        free = ps.free(host, path)
        if free is None:
            why.append(f'{host}: free space of {path} unreadable')
            continue
        key = f'{host}:{path}'
        room = free - booked(hours, key, h['epoch']) - floor
        if room < need:
            why.append(f'{host}:{path} {_gb(free)} free, {_gb(booked(hours, key, h["epoch"]))} booked, floor {_gb(floor)}, '
                       f'needs {_gb(need)}')
            continue
        if best is None or room > best[0]:
            best = (room, host, key)
    if best is None:
        return None, None, 'space: ' + '; '.join(why) + (f' (the hour keeps {pin}: its stages\' scratch is there)'
                                                         if pin else '')
    booking = {best[2]: need}
    for path, (b, fl) in (cfg.driver.SHARED_BOOK or {}).items():
        free = ps.free(None, path)
        key = f':{path}'
        if free is None or free - booked(hours, key, h['epoch']) - float(fl) < float(b):
            return None, None, (f'space: {path} {_gb(free or 0)} free, {_gb(booked(hours, key, h["epoch"]))} booked, '
                                f'floor {_gb(float(fl))}, needs {_gb(float(b))}')
        booking[key] = float(b)
    return best[1], booking, None


def _order_key(h):
    """The hours in the order in which they are served: night before backlog; then those still to be read from the recorders' folder, in the
    order in which their raw data are deleted; then the others, the newest first (by their begin: the LST labels of one night may pass 23h)."""
    from exopipe.phase3.core import new_hours
    begin = hour_utc_range(h['epoch'])[0]
    return (TIERS.index(h['tier']),) + ((0, begin) if new_hours.unread(h) else (1, -begin))


def start_hour(ps, hours, h):
    """Book space, pick the node, create the hour's runner job (first start only) and submit its chain. False when the hour
    must wait (the reason is recorded). An hour that runs the front end (front.wanted) starts that instead."""
    from exopipe.phase3.core import front
    if front.wanted(h):
        return front.start(ps, hours, h)
    cfg = _cfg()
    r = _runner()
    part = ps.partition_of(h['tier'])
    if not part:
        h['waiting_reason'] = f'no Slurm partition for tier {h["tier"]} (driver.PARTITIONS; --partition)'
        return False
    why = ps.partition_refusal(part)
    if why:
        if h.get('waiting_reason') != why:
            ps.out(f'{h["epoch"]} waits: {why}')
            ps.changed.add(h['epoch'])
        h['waiting_reason'] = why
        return False
    node, booking, why = book(ps, hours, h)
    wait = node and license_wait(ps, cfg.driver.LICENSES)
    if wait:
        node, why = None, f'its Phase 3 chain waits: {wait}'
    if node is None:
        if h.get('waiting_reason') != why:
            ps.out(f'{h["epoch"]} waits: {why}')
            ps.changed.add(h['epoch'])
        h['waiting_reason'] = why
        return False
    h.update(node=node, booking=booking, waiting_reason=None)
    ps.act(f'START {h["epoch"]} ({h["tier"]}) on {node}; booked ' + ', '.join(f'{k} {_gb(b)}' for k, b in booking.items()))
    forward = ps.step_forward + ['--resume'] + front.chain_forward(h)
    if h.get('job'):
        j = r.load_job(h['job'])
    elif ps.dry:
        steps = r.chain_steps(cfg.driver.CHAIN)
        j = {'chain_steps': steps, 'chain_finally': r.chain_finally(cfg.driver.CHAIN), 'pkg_root': r._pkg_root(),
             'python': sys.executable, 'site_file': os.environ.get('EXOPIPE3_SITE', ''), 'jobs_root': r.jobs_root(),
             'forward_argv': forward}
        ps.out(f'    runner job record (new): {r.jobs_root()}/<stamp>_drive_{h["epoch"]}, chain {cfg.driver.CHAIN} '
               f'({len(steps)} steps), forwarded {" ".join(forward)}')
        for k, a in enumerate(r.step_argvs(j, h['epoch'])):
            ps.out(f'      step {k + 1}: {" ".join(map(shlex.quote, a))}')
    else:
        h['job'] = r.submit(f'drive_{h["epoch"]}', [], [h['epoch']], [(node, 1)], chain=cfg.driver.CHAIN, start=False,
                            forward=forward, code=ps.code)
        h['state'] = 'active'
        _persist(ps, h)                            # the runner job is on disk with the hour: never a second one
        j = r.load_job(h['job'])
    h['state'] = 'active'
    hours[h['epoch']] = h
    ps.changed.add(h['epoch'])
    _persist(ps, h)
    if ps.dry and not h.get('job'):
        submit_chain(ps, h, j, 0, 'first submission')
    else:
        advance(ps, h)
    return True


def submit_waiting(ps, hours):
    """Catch-up windows: per tier (night first), the waiting hours in the order of _order_key up to driver.WINDOW_HOURS in flight."""
    from exopipe.phase3.core import cubes, front, new_coadds, new_hours
    cfg = _cfg()
    for tier in TIERS:
        cap = int((cfg.driver.WINDOW_HOURS or {}).get(tier, 0))
        inflight = sum(1 for h in hours.values() if h['tier'] == tier and h['state'] in IN_FLIGHT)
        waiting = sorted((h for h in hours.values() if h['tier'] == tier and h['state'] == 'waiting' and not cubes.still(ps, h)
                          and not new_coadds.still(ps, h)), key=_order_key)
        behind = {}                                # an hour that waits holds the later ones back, front ends and chains separately
        for i, h in enumerate(waiting):
            if inflight >= cap:
                why = f'window: {inflight} of {cap} {tier} hours in flight'
                for w in waiting[i:]:
                    if w.get('waiting_reason') != why:
                        w['waiting_reason'] = why
                        ps.changed.add(w['epoch'])
                break
            part = 'front' if front.wanted(h) else 'chain'
            if part in behind:
                if h.get('waiting_reason') != behind[part]:
                    h['waiting_reason'] = behind[part]
                    ps.changed.add(h['epoch'])
            elif start_hour(ps, hours, h):
                inflight += 1
            elif pinned_node(h) or (h.get('waiting_reason') or '').startswith((front.NO_RECORD, front.NO_CROSS_TALK, front.OFF, new_hours.INCOMPLETE)):
                continue                           # it waits for its own node, its night's calibration or recording, its last sets or the front end: only it
            else:
                behind[part] = f'behind {h["epoch"]} ({h["waiting_reason"]})'


# ---------------------------------------------------------------------------------------------------------------------
# discovery, requests, accounting, periodic jobs
# ---------------------------------------------------------------------------------------------------------------------

def phase2_ready(lst, date, phase2_root=None):
    """(ready, phase-2 run dir or None, why): the hour's latest Phase 2 run (under phase2_root; None: paths.PHASE2_ROOT) holds
    driver.PHASE2_READY_FILE naming this hour."""
    from exopipe.phase3.core import inputs
    sci = inputs.latest_science_dir(lst, date, phase2_root) if phase2_root else inputs.latest_science_dir(lst, date)
    if not sci:
        return False, None, 'no Phase 2 run directory'
    p = os.path.join(sci, _cfg().driver.PHASE2_READY_FILE)
    if not os.path.isfile(p):
        return False, sci, f'{_cfg().driver.PHASE2_READY_FILE} absent (Phase 2 not ended in per-hour mode)'
    rec = _rjson(p, {}) or {}
    if (rec.get('lst') not in (None, lst)) or (rec.get('date') not in (None, date)):
        return False, sci, f'{p} names {rec.get("lst")} {rec.get("date")}, not this hour'
    return True, sci, None


def discover(ps, hours, known):
    """Hours whose Phase 2 ended (phase2_ready) under paths.PHASE2_ROOT, added as 'night' hours. With front.ENABLED the root is
    the front end's Phase 2 root instead (front.roots()['phase2']: the test root in the refactor window, where its Phase 2
    runs land), and the hour's chain is told that one root (h['roots'], front.chain_forward); front.ENABLED False: as
    before the front end (paths.PHASE2_ROOT, no root passed)."""
    cfg = _cfg()
    first = cfg.driver.FIRST_NIGHT
    if not first:
        return
    from exopipe.phase3.core import cells
    own = None
    if cfg.front.ENABLED:
        from exopipe.phase3.core import front
        own = front.roots()['phase2']
    p2 = own or cfg.paths.PHASE2_ROOT
    now, poll, cap = time.time(), float(cfg.driver.POLL_S), float(cfg.driver.DISCOVER_BACKOFF_MAX_S)
    for lst in cells.LSTS:
        d = os.path.join(p2, lst)
        try:
            dates = sorted(x for x in os.listdir(d) if _DATE_RE.match(x) and x >= first)
        except OSError:
            continue
        for date in dates:
            epoch = f'{lst}_{date}'
            if epoch in known:
                continue
            nxt = _NOT_READY.get(epoch)
            if nxt and now < nxt[0]:
                continue                           # not ready at the last look: looked at again after its back-off delay
            ok, sci, _ = phase2_ready(lst, date, own) if own else phase2_ready(lst, date)   # disabled: the call as before
            if not ok:
                delay = min(cap, 2 * nxt[1] if nxt else poll)
                _NOT_READY[epoch] = (now + delay, delay)
                continue
            _NOT_READY.pop(epoch, None)
            h = new_hour(epoch, 'night', 'discovered')
            h['phase2_run'] = sci
            if own:
                h['roots'] = {'phase2': own}       # its chain reads that Phase 2 root (front.chain_forward)
            hours[epoch] = h
            known.add(epoch)
            ps.changed.add(epoch)
            ps.act(f'DISCOVERED {epoch} (night): Phase 2 run {sci}')


def apply_requests(ps, hours, known):
    """Apply the request files of `drive add` / `drive retry`; returns their paths (removed by tick once the hours are
    saved, so a pass that fails before that applies them again)."""
    d = os.path.join(root(), 'requests')
    done = []
    if not os.path.isdir(d):
        return done
    for f in sorted(os.listdir(d)):
        if not f.endswith('.json'):
            continue
        p = os.path.join(d, f)
        q = _rjson(p)
        if not q:
            continue
        for epoch in q.get('epochs') or []:
            if q['action'] == 'add':
                add_hour(ps, hours, known, epoch, q.get('tier') or 'backlog', 'add', q.get('phase1_root'),
                         q.get('bp_table'))
            elif q['action'] == 'retry':
                retry_hour(ps, hours, epoch, q.get('code'), q.get('bp_table'))
            elif q['action'] == 'retention-skip':
                skip_retention(ps, hours, epoch, q)
        done.append(p)
    return done


def add_hour(ps, hours, known, epoch, tier, source, phase1_root=None, bp_table=None):
    if epoch in hours:
        ps.out(f'{epoch}: already known ({hours[epoch]["state"]}); not added')
        return
    if epoch in known:
        ps.out(f'{epoch}: ' + (f'its record {hour_path(epoch)} cannot be read; not added' if os.path.exists(hour_path(epoch)) else
                               'already finished; use `drive retry` to run it again'))
        return
    h = new_hour(epoch, tier, source)
    if phase1_root:
        h['phase1_root'] = phase1_root             # the front end starts it at the wideband step (front.start)
    if bp_table:
        h['bp_table'] = bp_table                   # its front end's Phase 1 calibrates with it (front.start)
    hours[epoch] = h
    known.add(epoch)
    ps.changed.add(epoch)
    ps.act(f'ADD {epoch} ({tier})' + (f': enters at the wideband step from the Phase 1 root {phase1_root}' if phase1_root
                                      else f': bandpass table {bp_table}' + (
                                          '' if _cfg().front.ENABLED else ' (not used while front.ENABLED is False: no '
                                          'Phase 1 runs)') if bp_table else ''))


def retry_hour(ps, hours, epoch, code=None, bp_table=None):
    """A finished hour that ended refused, failed, cells-refused or not-allowed (or whose closing steps did not finish):
    back to waiting, its retries reset; its stage records are kept, so it runs the steps resume_steps names. ``code``
    (`drive retry --code`): its runner job's steps run from that commit from now on (runner.repin_code) - an hour that
    ended not-allowed needs the commit whose allowance lets its steps write. ``bp_table`` (`drive retry --bp-table`): another
    bandpass table for its Phase 1, while that has made nothing (front.retry), else the hour is not retried; an hour still
    waiting for its first start only takes the table. A new hour that finished without some subbands, or waits for its 10-second
    cubes (cubes.still) or its LST's new co-adds (new_coadds.still) without them, runs those again (front.lost_subbands), and then a
    new chain, whose --resume skips the units whose inputs are the same."""
    from exopipe.phase3.core import cubes, front, new_coadds
    w = hours.get(epoch)
    if (w and bp_table and w['state'] == 'waiting' and w.get('source') != 'discovered'
            and not (w.get('front') or w.get('job') or w.get('phase1_root'))):
        ps.act(f'{epoch}: still waiting; its bandpass table is now {bp_table} (was {w.get("bp_table") or "not named"})')
        w['bp_table'] = bp_table
        ps.changed.add(epoch)
        return
    held = bool(w) and (cubes.still(ps, w) or new_coadds.still(ps, w))         # no job of it is live: its refused subbands may run again
    if w and not held:
        ps.out(f'{epoch}: still {w["state"]}; retry applies to finished hours')
        return
    h = w or _rjson(hour_path(epoch, finished=True))
    if not h:
        ps.out(f'{epoch}: no finished hour of the driver; nothing to retry')
        return
    lost = front.lost_subbands(ps, h) if (h.get('job') or held) and not bp_table else []
    if held and not lost:
        ps.out(f'{epoch}: {h["waiting_reason"]}; no refused subband of it can run again: nothing to retry')
        return
    if lost:
        ps.act(f'{epoch}: {"waits" if held else "finished"} without {", ".join(lost)}: they run again, then a new Phase 3 chain'
               + (f' (the last one: runner job {h["job"]})' if h.get('job') else ''))
        if held and h.get('job') and not ps.dry:                    # the chain it leaves ends here: no open item stays behind
            old = _runner().item_state(h['job'], epoch)
            close_record(_runner().load_job(h['job']), old, 'refused')
            old.update(finished=_now(), failed_reason=f'{", ".join(lost)} run again: a new chain follows')
            _write_item(h['job'], epoch, old)
        if h.get('job'):
            h.setdefault('jobs_previous', []).append(h['job'])
        h.update(job=None, node=None, counted={}, phase2_report=None)
        for x in h.get('submissions') or []:
            if x.get('kind') != 'front':
                x['superseded'] = True
    if h.get('front') and not h.get('job'):        # it ended in its front end, before its chain had a runner job
        if code:
            ps.out(f'{epoch}: --code {code[:12]} does not apply: its chain has no runner job yet, and that is made with the '
                   f'loop\'s --code')
        if not ps.dry and h.get('retention'):      # it runs again: its new end gets its own production record
            h.setdefault('retention_previous', []).append(h.pop('retention'))
        front.retry(ps, hours, h, bp_table)
        return
    if bp_table and bp_table != h.get('bp_table'):
        ps.out(f'{epoch}: not retried with --bp-table {bp_table}: its Phase 1 is done, made with the bandpass table '
               f'{h.get("bp_table") or "of an earlier run"}; `drive retry --epochs {epoch}` without --bp-table goes on with it')
        return
    r = _runner()
    rec = r.item_state(h['job'], epoch) if h.get('job') else {}
    ks = resume_steps(r.load_job(h['job']), rec) if h.get('job') else []
    ps.act(f'RETRY {epoch}: ended {h.get("outcome")}; '
           + (f'steps {",".join(str(k + 1) for k in ks)} run again (the runner\'s retry rule)' if ks else
              'every step ended done: its closing steps run again')
           + (f'; code {code[:12]}' if code and h.get('job') else ''))
    if ps.dry:
        return
    if code and h.get('job'):
        sha, _, changed = r.repin_code(h['job'], code)
        _note(h, f'code re-pinned to {sha}' if changed else f'code already {sha}')
    if ks:
        requeue(h['job'], epoch, rec, ks)
        rec['status'] = 'queued'
        for k in ('chain_status', 'finally', CLOSING_LOST, 'failed_reason', 'summary', 'refused_cells', 'refused_by_cell'):
            rec.pop(k, None)
        _write_item(h['job'], epoch, rec)
    elif rec.get('finally') is not None or rec.get(CLOSING_LOST):
        rec.pop('finally', None)
        rec.pop(CLOSING_LOST, None)
        _write_item(h['job'], epoch, rec)
    if ks and h.get('retention'):                  # its steps run again: the new end gets its own production record
        h.setdefault('retention_previous', []).append(h.pop('retention'))
    h.update(state='waiting', failures={}, fin_failures=0, outcome=None, booking={}, waiting_reason=None,
             why_next='retry requested (drive retry)')
    _note(h, 'retry requested')
    hours[epoch] = h
    _wjson(hour_path(epoch), h)
    os.unlink(hour_path(epoch, finished=True))


def account(ps, hours):
    """sacct for every submission that has ended (not live) and is not yet accounted: state, exit, elapsed time, peak
    memory, node - recorded in the hour (design requirement 8)."""
    subs = [(h, s) for h in hours.values() for s in h.get('submissions') or []
            if s.get('acct') is None and s['jobid'] not in ps.live]
    if not subs or ps.dry:
        return
    acct = slurm.accounting([s['jobid'] for _, s in subs])
    now = time.time()
    for h, s in subs:
        a = acct.get(s['jobid'])
        if a and a.get('state') and a['state'] not in ('PENDING', 'RUNNING', 'REQUEUED', 'COMPLETING', 'SUSPENDED'):
            s['acct'] = a
            ps.changed.add(h['epoch'])
        elif now - _ts(s['submitted']) > STALE_ACCT_S:
            s['acct'] = {'state': 'unknown (sacct lists no end a day after submission)'}
            ps.changed.add(h['epoch'])


def config_forward(forward):
    """The --config FILE, --set KEY=VALUE and --ruling-for KEY=ID arguments of ``forward`` (separate or with '='), in
    order."""
    out, i = [], 0
    while i < len(forward):
        a = forward[i]
        if a in ('--config', '--set', '--ruling-for') and i + 1 < len(forward):
            out += [a, forward[i + 1]]
            i += 2
            continue
        if a.startswith(('--config=', '--set=', '--ruling-for=')):
            out.append(a)
        i += 1
    return out


def periodic_argv(ps, spec):
    """A periodic job's argv after the interpreter: driver.PERIODIC's argv with {deep_run} and the other runner.CHAIN_VARS
    filled in (as in a chain), then the --config / --set / --ruling-for the driver forwards to its steps (step_forward: not
    its own driver.* --set), so the job runs with the configuration of the driver's steps."""
    return _runner()._subst_vars(spec['argv']) + config_forward(ps.step_forward)


def periodic(ps):
    """Submit each driver.PERIODIC job when due (its period since its last submission) and none of it is live; record the end
    of the last one (sacct) and print an ALARM line when it did not end COMPLETED with exit 0."""
    cfg = _cfg()
    r = _runner()
    path = os.path.join(root(), 'periodic.json')
    state = _rjson(path, {}) or {}
    changed = False
    now = time.time()
    for name, spec in sorted((cfg.driver.PERIODIC or {}).items()):
        if not spec.get('every_h'):
            continue                               # every_h 0: not scheduled
        rec = state.get(name) or {}
        live = [jid for jid, v in ps.live.items() if v['name'] == periodic_name(name)]
        if rec.get('jobid') and rec.get('acct') is None and rec['jobid'] not in ps.live and not ps.dry:
            a = slurm.accounting([rec['jobid']]).get(rec['jobid'])
            if a and a.get('state') not in (None, 'PENDING', 'RUNNING', 'REQUEUED', 'COMPLETING'):
                rec['acct'] = a
                changed = True
                if a['state'] != 'COMPLETED' or a.get('exit') != '0:0':
                    ps.out(f'ALARM periodic {name}: Slurm job {rec["jobid"]} ended {a["state"]} exit {a.get("exit")} '
                           f'(log {rec.get("log")})')
        if live:
            continue
        if rec.get('submitted') and now - _ts(rec['submitted']) < float(spec['every_h']) * 3600:
            continue
        part = ps.partition_of(spec.get('tier', 'backlog'))
        key = spec.get('site_host')              # the site key naming the job's host, else the pool's first node
        host = getattr(cfg.site, key, None) if key else None
        nodes = ([host] if host else []) if key else ps.nodes()
        if not part:
            why = 'no partition'
        elif not nodes:
            why = f'site {key} not set (the host this job runs on)' if key else 'no nodes'
        else:
            why = ps.partition_refusal(part)
        if why:
            ps.out(f'periodic {name} due but not submitted: {why}')
            continue
        log = os.path.join(root(), 'periodic', f'{name}.log')
        argv = periodic_argv(ps, spec)
        cmd = shell_command(r._pkg_root(), os.environ.get('EXOPIPE3_SITE', ''), [sys.executable] + argv)
        kw = dict(name=periodic_name(name), partition=part, time_limit=spec['time'], mem=spec['mem'], cpus=spec['cpus'],
                  output=log, chdir=r._pkg_root(), nodelist=nodes[0], dependency='singleton')
        ps.act(f'PERIODIC {name}: due (every {spec["every_h"]} h; last {rec.get("submitted") or "never"})')
        if ps.dry:
            ps.out('    ' + ' '.join(map(shlex.quote, slurm.sbatch_argv(cmd, **kw))))
            continue
        os.makedirs(os.path.dirname(log), exist_ok=True)
        try:
            jid = slurm.submit(cmd, **kw)
        except slurm.SlurmError as e:
            ps.out(f'  sbatch of periodic {name} refused: {e}')
            continue
        state[name] = {'submitted': _now(), 'jobid': jid, 'log': log, 'node': nodes[0], 'acct': None,
                       'previous': {k: rec.get(k) for k in ('submitted', 'jobid', 'acct')} if rec else None}
        changed = True
        ps.out(f'  {periodic_name(name)} -> Slurm job {jid}')
    if changed and not ps.dry:
        _wjson(path, state)


# ---------------------------------------------------------------------------------------------------------------------
# the pass
# ---------------------------------------------------------------------------------------------------------------------

def tick(ps, explicit=(), explicit_tier='backlog'):
    """One pass (module docstring). Returns the pass (its actions)."""
    from exopipe.phase3.core import calibrations, cubes, new_coadds, new_hours
    hours = load_hours()
    lost = unreadable(hours)
    for epoch in lost:
        ps.out(f'ALARM {epoch}: its record {hour_path(epoch)} cannot be read: nothing is done for the hour, and it is not taken again')
    known = set(hours) | set(lost) | finished_epochs()
    applied = apply_requests(ps, hours, known)
    for epoch in explicit or ():
        add_hour(ps, hours, known, epoch, explicit_tier, 'tick')
    discover(ps, hours, known)
    new_hours.discover(ps, hours, known)
    live = slurm.live(ps.user)
    if live is None:
        ps.out('squeue failed: no hour is advanced or submitted in this pass')
        _save(ps, hours, applied)
        return ps
    ps.live, ps.hours = live, hours
    calibrations.advance(ps)                       # before the hours: they wait for it, and it gets a GPU first
    account(ps, hours)
    for h in [x for x in hours.values() if x['state'] == 'accounting']:
        settle(ps, h)
    for h in sorted((h for h in hours.values() if h['state'] in IN_FLIGHT), key=_order_key):
        advance(ps, h)
    new_hours.watch(ps, hours)
    cubes.ask(ps, hours)                           # after front.done of this pass, before a chain starts or goes on
    submit_waiting(ps, hours)
    new_coadds.report(ps, hours)
    periodic(ps)
    calibrations.remember(ps)
    _save(ps, hours, applied)
    if not ps.dry:
        _wjson(os.path.join(root(), 'last_pass.json'), {'time': _now(), 'host': _host(), 'pid': os.getpid(),
                                                          'actions': ps.actions[-200:]})
    return ps


def _save(ps, hours, applied=()):
    if ps.dry:
        return
    for epoch in sorted(ps.changed):
        h = hours.get(epoch)
        if h and h['state'] != 'finished':
            _wjson(hour_path(epoch), h)
    for p in applied:
        try:
            os.unlink(p)
        except FileNotFoundError:
            pass


def loop(ps_factory, interval=None):
    """`drive loop`: a pass every driver.POLL_S seconds until SIGTERM or SIGINT (the current pass finishes first). An
    exception in a pass is printed and the loop goes on (the next pass starts from the records)."""
    import traceback
    stop = {'now': False}

    def _stop(signum, frame):
        stop['now'] = True
    signal.signal(signal.SIGTERM, _stop)
    signal.signal(signal.SIGINT, _stop)
    interval = float(interval or _cfg().driver.POLL_S)
    print(f'{_now()} driver loop on {_host()} pid {os.getpid()}, root {root()}; {resources_line()}', flush=True)
    while not stop['now']:
        t0 = time.time()
        try:
            tick(ps_factory())
        except (Exception, SystemExit) as e:       # noqa: BLE001 - one bad pass never stops the driver; it is printed
            print(f'{_now()} pass failed:\n{traceback.format_exc()}', flush=True)
            alarm(f'ALARM a pass of the driver failed: {type(e).__name__}: {e}')
        while not stop['now'] and time.time() - t0 < interval:
            time.sleep(1)
    print(f'{_now()} driver loop stopped', flush=True)


# ---------------------------------------------------------------------------------------------------------------------
# status
# ---------------------------------------------------------------------------------------------------------------------

def status_lines(live=None, epochs=None, finished=False):
    r = _runner()
    hours = load_hours()
    if finished:
        d = os.path.join(root(), 'finished')
        for e in sorted(finished_epochs()):
            hours.setdefault(e, _rjson(os.path.join(d, f'{e}.json')))
    out = [f'driver root {root()}', resources_line()]
    lp = _rjson(os.path.join(root(), 'last_pass.json'))
    if lp:
        out.append(f'last pass {lp["time"]} on {lp["host"]} pid {lp["pid"]}')
    from exopipe.phase3.core import calibrations, new_coadds
    out += calibrations.status_lines() + new_coadds.status_lines(hours)
    ps = Pass()
    ps.live = live or {}
    for e in sorted(hours, key=lambda x: hour_utc_range(x)[0], reverse=True):
        h = hours[e]
        if epochs and e not in epochs:
            continue
        line = f'{e:16s} {h["tier"]:8s} {h["state"]:9s} {h.get("node") or "-":11s}'
        if h.get('job'):
            try:
                j = r.load_job(h['job'])
                rec = r.item_state(h['job'], e)
                steps = rec.get('steps') or []
                n = len(j['chain_steps'])
                ndone = sum(1 for s in steps if s.get('status') in DONE_STEP)
                k = open_step(j, rec)
                line += f' steps {ndone}/{n} item {rec.get("status")}'
                if k is not None and k < len(steps):
                    line += f' at {k + 1} {steps[k].get("name")} ({steps[k].get("status")})'
            except SystemExit as ex:
                line += f' job record unreadable ({ex})'
        jobs = ps.hour_jobs(e)
        if jobs:
            line += ' live ' + ' '.join(f'{("s" + str(key + 1)) if key != "fin" else "fin"}:{jid}:{st}'
                                        + (f'({why})' if why not in ('None', '') else '')
                                        for key, js in sorted(jobs.items(), key=lambda kv: str(kv[0])) for jid, st, why in js)
        if h.get('failures'):
            line += ' failures ' + ','.join(f's{int(k) + 1}:{v}' for k, v in sorted(h['failures'].items()))
        if h.get('booking'):
            line += ' booked ' + ','.join(f'{k} {_gb(b)}' for k, b in h['booking'].items())
        if h.get('outcome'):
            line += f' outcome {h["outcome"]}'
        if h.get('retention'):
            line += f' retention {h["retention"].get("status")}'
        if h.get('front'):
            from exopipe.phase3.core import front
            line += front.status_text(h, ps.live)
        if h.get('waiting_reason') and h['state'] == 'waiting':
            line += f' waiting: {h["waiting_reason"]}'
        out.append(line)
    per = _rjson(os.path.join(root(), 'periodic.json'), {}) or {}
    for name, rec in sorted(per.items()):
        a = rec.get('acct') or {}
        out.append(f'periodic {name}: last submitted {rec.get("submitted")} job {rec.get("jobid")} '
                   + (f'ended {a.get("state")} exit {a.get("exit")}' if a else 'not ended'))
    return out
