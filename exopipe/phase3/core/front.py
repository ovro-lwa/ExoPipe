"""The per-hour front end of the driver (`exopipe3 drive`, core/driver.py): v2 Phase 1 for each subband, then the wideband
step, then Phase 2 on node-local /fast, then the copy-out of its run to the Phase 2 root, before the hour's Phase 3 chain.

WHERE IT STANDS (plan/ORCHESTRATION_DESIGN_20261117.md section 5): production CPU Phase 1 stays on ORCA/Celery. This is the
v2 path for test hours and reruns, off by default (front.ENABLED False). A production night's hour takes ORCA's Phase 1
output and enters here at the wideband step (`drive add --phase1-root <root>`: stages wb, p2, p2out).

WHICH HOURS. An hour added (`drive add`, `drive tick --epochs`) while front.ENABLED is True runs the front end from Phase 1,
decided at its first start and kept in its record (h['front']); an hour added with --phase1-root runs it from the wideband
step whatever front.ENABLED says; an hour found by discovery never does (its Phase 2 has ended).

THE ROOTS (one rule, roots()): Phase 1 writes under the Phase 1 root (in the refactor window its copies of the Jupiter-flagged
integrations too, under <Phase 1 test root>/front.JUPITER_TEST_SUBDIR); Phase 2 reads Phase 1 there and writes only under the
/fast work root of its node, as production's; the copy-out writes the Phase 2 root, which the hour's Phase 3 chain reads. The
production roots (paths.PHASE1_ROOT, PHASE2_ROOT, front.PHASE2_WORK_ROOT; the Jupiter copies where production puts them)
after the cutover (paths.PRODUCTION_WRITES), the test roots (paths.PHASE1_TEST_ROOT, PHASE2_TEST_ROOT,
front.PHASE2_WORK_TEST_ROOT) in the refactor window. Phase 1 reads its raw input under paths.RAW_ROOT. The roots are resolved
once, at the hour's first start, written into its spec and passed to every program of the hour in the environment
(exopipe/common/phase_roots), with Phase 1's models and settings (front.PHASE1_SETTINGS); the hour's Phase 3 chain then reads
them as its paths.PHASE1_ROOT / PHASE2_ROOT (chain_forward). In the refactor window a root that is, holds or lies under a
production root is refused.

THE GATES AT THE FIRST START (the hour is refused; nothing is submitted): a root as above; a subband not among
instrument.ALL_SUBBANDS; front.SUBBANDS a subset of them for a cell not listed in front.ALLOW_INCOMPLETE_CELLS_FILE (a listed
cell's Phase 2 runs with --allow_incomplete, as production's batch); front.XY_TABLE absent; front.PHASE1_SETTINGS naming a
setting Phase 1 does not take; the night's bandpass table (night_bandpass: gsi-v5.2's night_guarded.sh rule; the hour waits
for its date's calibration until front.CAL_WAIT_UNTIL_UTC, then is refused when neither the main nor the backup table
passes; no earlier date's table). With --phase1-root: no Phase 1 run <root>/<LST>/<date>/Run_* (the latest is used).

THE STAGES. One per subband of front.SUBBANDS ('p1.<subband>'), then 'wb' (post_process_science.py --defer_email over the
hour's Phase 1 run), then 'p2' (phase2_controller.py --defer_email, on /fast), then 'p2out' (the copy-out, on Phase 2's node:
--nodelist the 'p2' record's host). Each is one Slurm job <driver.JOB_PREFIX><epoch>.<stage> running `exopipe3 drive
front-stage <epoch> <stage>` (run_stage) under driver.SRUN in the hour's partition (singleton; sbatch --licenses
front.LICENSES of its kind). The subband jobs are submitted at once (each subband's setup, peel and image stay on its own
job's node, process_subband --mode hour); 'wb' once every subband stage ended done or refused; 'p2' once 'wb' is done;
'p2out' once 'p2' is done. The stage record <driver root>/front/<epoch>/<stage>.json (status, rc, started, finished, attempt,
host, Slurm job, argv, reason) is written only by the stage's job; the spec <driver root>/front/<epoch>/spec.json (roots, run
label, tables, programs, flags) by the driver before any job.

OUTCOMES (run_stage: the stage's CONTENT decides with its exit code):
  Phase 1 subband: 'done' when the exit is 0 and the archive subband directory <PHASE1 root>/<LST>/<date>/<run>/<subband>
    holds a COMPLETED.json of this job whose attempt id is that of its ATTEMPT.json; 'refused' when the exit is
    exclusions.REFUSED_EXIT_CODE (3) and the directory holds a REFUSED.json of this job of kind 'gate' (a gate's decision).
    A REFUSED.json of kind 'error' (an unexpected exception refused the subband) is an error, resubmitted; at the stage's
    attempt driver.RETRY + 1 (counted from the last `drive retry`) such a refusal stands (the subband refused, as Phase 1
    recorded it). Anything else: an error.
  wideband: 'done' when the exit is 0, its night records were written by this job (QA/refused_subbands.csv,
    missing_subbands.csv, wideband_not_formed.csv, and its report QA/wideband_email_deferred.json: no email was sent),
    refused_subbands.csv names exactly the refused subbands, missing_subbands.csv holds only its header (a cell listed in
    front.ALLOW_INCOMPLETE_CELLS_FILE: any), and wideband_not_formed.csv names only bands with a refused member (a listed
    cell: or a missing one; exclusions.wideband_bands_not_formed); 'refused' on exit 3 with no subband done (every member refused:
    post_process_science.stop_if_every_subband_refused); exit 3 with a subband done, or anything else: an error.
  Phase 2: 'done' when the exit is 0 and its run <work root>/<LST>/<date>/<label> holds QA/email_deferred.json naming this
    hour, written by this job; else an error.
  copy-out: 'done' when every file of the Phase 2 run on /fast was copied to <PHASE2 root>/<LST>/<date>/<label> with its size
    and sha1 equal to the /fast source's, file by file (manifest <driver root>/front/<epoch>/p2out_manifest.csv), the copy is
    the hour's latest Science_* there (the one discovery and Phase 3 read), and the /fast run was then removed. A copy not
    verified is removed and the stage is an error, the /fast run kept (production's batch, run_phase2_batch_rbf.sh:156-163,
    compared file counts only and deleted the /fast run all the same).

EACH PASS (advance, an hour in state 'front'): a stage with no record (or requeued) and no live job is submitted when its
turn has come. A stage whose job ended without done or refused (error, interrupted, or a 'running' record with no live job:
killed) is resubmitted, one failure counted per ended attempt (a Slurm TIMEOUT is named; the time limit stays
front.RESOURCES'). A job that wrote no record is waited for while sacct lists no end for it, counted once sacct shows it
started (it died at launch), and resubmitted uncounted when it never started (cancelled or lost while pending). After
driver.RETRY failures a stage is given up, and once no stage job of the hour is live the hour ends 'failed'. Every subband
stage refused: the hour ends 'refused' (the wideband step and Phase 2 never run). A refused wideband step ends the hour
'refused'. The copy-out done: the front end is done, and the hour goes back to 'waiting' with its Phase 2 run (phase2_run) to
start its Phase 3 chain as every hour does (booking, window). An hour that ends in its front end has no runner job and no
chain record, so no closing job (the hour's email is a closing step of the chain); it finishes with its outcome and the
reasons in its record (`drive status --all`). `drive retry` runs again every stage not done, and every later stage when a
subband, the wideband step or Phase 2 runs again (the runner's retry rule); a copy-out not done runs Phase 2 again too (its
/fast run may be gone).
"""
import json
import os
import shlex
import signal
import subprocess
import sys
import time

KINDS = ('phase1', 'wideband', 'phase2', 'copyout')
ENDED = ('done', 'refused')
SPEC = 'spec.json'
# the wideband step's records in <run>/QA/ that a done step wrote: post_process_science's night records and its deferred report
# (post_process_science.DEFERRED_EMAIL_FILE; tests/test_drive_front.py checks the name)
WIDEBAND_RECORDS = ('refused_subbands.csv', 'missing_subbands.csv', 'wideband_not_formed.csv', 'wideband_email_deferred.json')
# s: a record whose modification time is at most this much before the stage started still counts as this job's (the file
# system's clock - a Lustre server's - may lag the node's by a little). An earlier attempt's record is older by at least the
# driver's pass interval and a new job's start, far more than this.
CLOCK_SLACK_S = 2.0


def _cfg():
    from exopipe.phase3.config import CFG
    return CFG


def _drv():
    from exopipe.phase3.core import driver
    return driver


def _now():
    return time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())


def _wjson(path, obj):
    from exopipe.phase3.core.record import atomic_write_json
    os.makedirs(os.path.dirname(path), exist_ok=True)
    atomic_write_json(path, obj)


def _rjson(path, default=None):
    try:
        with open(path) as f:
            return json.load(f)
    except (FileNotFoundError, json.JSONDecodeError, NotADirectoryError):
        return default


def _under(path, root):
    real, r = os.path.realpath(path), os.path.realpath(root)
    return real == r or real.startswith(r.rstrip('/') + '/')


# ---------------------------------------------------------------------------------------------------------------------
# records: <driver root>/front/<epoch>/{spec.json, <stage>.json, logs/<stage>.log}
# ---------------------------------------------------------------------------------------------------------------------

def hour_dir(epoch):
    return os.path.join(_drv().root(), 'front', epoch)


def spec_path(epoch):
    return os.path.join(hour_dir(epoch), SPEC)


def stage_path(epoch, key):
    return os.path.join(hour_dir(epoch), f'{key}.json')


def log_path(epoch, key):
    return os.path.join(hour_dir(epoch), 'logs', f'{key}.log')


def stage_record(epoch, key):
    return _rjson(stage_path(epoch, key), {}) or {}


def job_name(epoch, key):
    return f'{_cfg().driver.JOB_PREFIX}{epoch}.{key}'


def stage_keys(spec):
    """The hour's stages in order: the subband stages (none for an hour entering at the wideband step), 'wb', 'p2', 'p2out'."""
    p1 = [f'p1.{sb}' for sb in spec['subbands']] if spec.get('entry', 'phase1') == 'phase1' else []
    return p1 + ['wb', 'p2', 'p2out']


def kind_of(key):
    return {'wb': 'wideband', 'p2': 'phase2', 'p2out': 'copyout'}.get(key, 'phase1')


def phase1_run_dir(spec):
    return os.path.join(spec['roots']['phase1'], spec['lst'], spec['date'], spec['run_label'])


def roots():
    """{'phase1', 'phase2', 'phase2_work', 'jupiter', 'raw'}: the roots of a new front-end hour (and of discovery while the
    front end is enabled) - THE ROOT RULE, its only place. After the cutover (paths.PRODUCTION_WRITES): paths.PHASE1_ROOT,
    PHASE2_ROOT, front.PHASE2_WORK_ROOT, and jupiter None (Phase 1's own: jupiter_flag_qa.JOVIAN_ROOT, where the Jovian chain
    reads); in the refactor window: paths.PHASE1_TEST_ROOT, PHASE2_TEST_ROOT, front.PHASE2_WORK_TEST_ROOT and
    <PHASE1_TEST_ROOT>/<front.JUPITER_TEST_SUBDIR>. The raw root paths.RAW_ROOT either way. (Not a config.Derived key: a
    derived key must change with each of its inputs, and the root not selected does not change it.)"""
    p, fr = _cfg().paths, _cfg().front
    prod = bool(p.PRODUCTION_WRITES)
    return {'phase1': p.PHASE1_ROOT if prod else p.PHASE1_TEST_ROOT, 'phase2': p.PHASE2_ROOT if prod else p.PHASE2_TEST_ROOT,
            'phase2_work': fr.PHASE2_WORK_ROOT if prod else fr.PHASE2_WORK_TEST_ROOT,
            'jupiter': None if prod else os.path.join(p.PHASE1_TEST_ROOT, fr.JUPITER_TEST_SUBDIR), 'raw': p.RAW_ROOT}


WRITE_ROOTS = ('phase1', 'phase2', 'phase2_work', 'jupiter')


def production_roots():
    """The roots no write of the refactor window may touch: paths.PHASE1_ROOT, PHASE2_ROOT, front.PHASE2_WORK_ROOT and every
    paths.PRODUCTION_ROOTS entry."""
    p = _cfg().paths
    return [p.PHASE1_ROOT, p.PHASE2_ROOT, _cfg().front.PHASE2_WORK_ROOT] + list(p.PRODUCTION_ROOTS)


def root_refusal(rts):
    """Why the roots must not be written, or None: in the refactor window (paths.PRODUCTION_WRITES False) a write root
    (WRITE_ROOTS, those set) that is, holds or lies under a production_roots() entry."""
    if _cfg().paths.PRODUCTION_WRITES:
        return None
    for name in WRITE_ROOTS:
        if not rts.get(name):
            continue
        for r in production_roots():
            if _under(rts[name], r) or _under(r, rts[name]):
                return (f'refactor window (paths.PRODUCTION_WRITES False): the {name} root {rts[name]} is or overlaps the '
                        f'production root {r} (a write root of the window must be a test root)')
    return None


# ---------------------------------------------------------------------------------------------------------------------
# the driver's side
# ---------------------------------------------------------------------------------------------------------------------

def wanted(h):
    """Does the hour run (or go on with) its front end before its Phase 3 chain? Decided at its first start (front.ENABLED,
    or an hour added with --phase1-root; never an hour found by discovery) and kept in its record."""
    f = h.get('front')
    if f is not None:
        return f.get('outcome') != 'done'
    return ((bool(_cfg().front.ENABLED) or bool(h.get('phase1_root'))) and not h.get('job')
            and h.get('source') != 'discovered')


def chain_forward(h):
    """The --set arguments that make the hour's Phase 3 chain read the hour's own roots (an hour run by the front end or found
    by discovery, h['roots']) where they differ from the configured paths.PHASE1_ROOT / PHASE2_ROOT; [] otherwise."""
    rts = h.get('roots') or {}
    p = _cfg().paths
    out = []
    for name, key in (('phase1', 'PHASE1_ROOT'), ('phase2', 'PHASE2_ROOT')):
        if rts.get(name) and os.path.normpath(rts[name]) != os.path.normpath(getattr(p, key)):
            out += ['--set', f'paths.{key}={rts[name]}']
    return out


def allow_incomplete(lst, date):
    """(listed, note): is the cell "<lst> <date>" a whole line of front.ALLOW_INCOMPLETE_CELLS_FILE (production's batch:
    `grep -qx "<lst> <date>" allow_incomplete_cells.txt`, run_phase2_batch_rbf.sh)? An unreadable file lists none (note says
    why)."""
    path = _cfg().front.ALLOW_INCOMPLETE_CELLS_FILE
    if not path:
        return False, 'front.ALLOW_INCOMPLETE_CELLS_FILE is not set'
    try:
        with open(path) as fh:
            lines = fh.read().splitlines()
    except OSError as e:
        return False, f'{path} unreadable: {e}'
    return f'{lst} {date}' in lines, None


def _config_refusal(rts, subbands, lst, date, entry):
    """(why a new front-end hour cannot start - a gate of the configuration - or None, the cell's allow-incomplete listing)."""
    from exopipe.common import phase_roots
    cfg = _cfg()
    fr = cfg.front
    why = root_refusal(rts)
    if why:
        return why, False
    allow, note = allow_incomplete(lst, date)
    if entry != 'phase1':
        return None, allow
    full = list(cfg.instrument.ALL_SUBBANDS)
    unknown = [sb for sb in subbands if sb not in full]
    if not subbands or unknown:
        return f'front.SUBBANDS: {unknown or "none"} not among instrument.ALL_SUBBANDS', False
    if set(subbands) != set(full) and not allow:
        return (f'front.SUBBANDS is {len(subbands)} of the {len(full)} subbands (not {sorted(set(full) - set(subbands))}) '
                f'and the cell "{lst} {date}" is not listed in front.ALLOW_INCOMPLETE_CELLS_FILE '
                f'({fr.ALLOW_INCOMPLETE_CELLS_FILE}' + (f'; {note})' if note else ')')), False
    if not fr.XY_TABLE:
        return 'front.XY_TABLE is not set: Phase 1 needs --xy_table (pipeline_controller.pre_flight_audit)', False
    if not os.path.exists(fr.XY_TABLE):
        return f'front.XY_TABLE = {fr.XY_TABLE} does not exist', False
    bad = sorted(set(fr.PHASE1_SETTINGS or {}) - set(phase_roots.SETTINGS_KEYS))
    if bad:
        return f'front.PHASE1_SETTINGS: {bad} are not Phase 1 settings (phase_roots.SETTINGS_KEYS)', False
    return None, allow


# ---------------------------------------------------------------------------------------------------------------------
# the night's bandpass table (gsi-v5.2 deploy/nightly/night_guarded.sh)
# ---------------------------------------------------------------------------------------------------------------------

def cal_dir():
    """<driver root>/front/calibration: the dates' decisions (<date>.json: the accepted table, so the last accepted table is
    read here by every driver node: _cal_reference), the checks' plots and, by default, the copy of the watcher's states."""
    return os.path.join(_drv().root(), 'front', 'calibration')


def cal_state_dir():
    """front.CAL_STATE_DIR, None = <cal_dir()>/watch_state: the calibration watch states every driver node reads."""
    return _cfg().front.CAL_STATE_DIR or os.path.join(cal_dir(), 'watch_state')


def _cal_state(date, role, dry=False):
    """The path of the date's calibration watch state for role that the driver reads: <cal_state_dir()>/<date>_<role>.json.
    The watcher writes it on its own node's /fast (front.CAL_WATCH_DIR); a driver pass on a node that can read that
    directory first refreshes the shared copy from it: only a complete state (a JSON object with a status; a state being
    written is left for the next pass), by an atomic replace, only when the bytes differ, never deleted (a copy that cannot
    be written: OSError). A dry run writes nothing and reads the watcher's state where it can."""
    name = f'{date}_{role}.json'
    shared = os.path.join(cal_state_dir(), name)
    watch = _cfg().front.CAL_WATCH_DIR
    src = os.path.join(watch, name) if watch else None
    if not src or os.path.realpath(src) == os.path.realpath(shared):
        return shared
    try:
        with open(src, 'rb') as f:
            data = f.read()
        st = json.loads(data.decode())
    except (OSError, ValueError):
        return shared
    if not isinstance(st, dict) or 'status' not in st:
        return shared
    if dry:
        return src
    try:
        with open(shared, 'rb') as f:
            if f.read() == data:
                return shared
    except OSError:
        pass
    from exopipe.phase3.core import tempnames
    os.makedirs(os.path.dirname(shared), exist_ok=True)
    tmp = tempnames.name(shared)
    try:
        with open(tmp, 'wb') as f:
            f.write(data)
        os.replace(tmp, shared)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise
    return shared


def _cal_reference(date):
    """The reference table of a date's check: the table the front end accepted for the latest earlier date, else
    front.CAL_REFERENCE_TABLE (night_guarded.sh's REF; daily_guarded.sh passes the last good table)."""
    d = cal_dir()
    try:
        names = sorted((x for x in os.listdir(d) if x.endswith('.json') and x[:-5] < date), reverse=True)
    except OSError:
        names = []
    for x in names:
        rec = _rjson(os.path.join(d, x), {}) or {}
        if rec.get('decided') and rec.get('table'):
            return rec['table']
    return _cfg().front.CAL_REFERENCE_TABLE


def _cal_check(state, ref, date, role):
    """(the check's line 'OK <table> | ...' or 'REJECT ...', None) or (None, why it did not run): front.CAL_CHECK (night_guarded
    .sh's embedded Python) run with front.PYTHON in the gsi deploy's environment (GSI_HOME, its src/ on PYTHONPATH)."""
    fr = _cfg().front
    prog = list(fr.CAL_CHECK)
    path = prog[0] if os.path.isabs(prog[0]) else os.path.join(_drv()._runner()._pkg_root(), prog[0])
    out_dir = os.path.join(cal_dir(), f'bpcheck_{date}_{role}')
    ramp = os.path.join(fr.CAL_GSI_HOME, 'deploy', 'nightly', 'bp_ramp.py')
    env = dict(os.environ, GSI_HOME=fr.CAL_GSI_HOME, PYTHONPATH=os.path.join(fr.CAL_GSI_HOME, 'src'))
    argv = [fr.PYTHON or sys.executable, path] + prog[1:] + [state, ref, out_dir, ramp]
    try:
        r = subprocess.run(argv, stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True, env=env,
                           stdin=subprocess.DEVNULL, timeout=3600)
    except (OSError, subprocess.TimeoutExpired) as e:
        return None, f'the calibration check {" ".join(argv)} did not run: {e}'
    lines = [x for x in r.stdout.splitlines() if x.startswith(('OK ', 'REJECT'))]
    if r.returncode != 0 or not lines:
        tail = ' '.join((r.stderr or r.stdout).strip().splitlines()[-3:])[:400]
        return None, f'the calibration check of {state} ended {r.returncode} with no OK/REJECT line: {tail}'
    return lines[-1], None


def night_bandpass(ps, date):
    """The bandpass table of the hour's observing date (the epoch's date: its UTC date; run_nightly_lst.night_windows keys a
    night by the UTC date of its minutes, so an hour after 00 UTC belongs to that UTC date's night): gsi-v5.2's
    night_guarded.sh rule. For role main, then backup: wait until <cal_state_dir()>/<date>_<role>.json (_cal_state: the copy
    every driver node reads, refreshed from front.CAL_WATCH_DIR where readable) holds a status, at most until
    front.CAL_WAIT_UNTIL_UTC of the date; a state then checked (_cal_check: successful, 15 bands in frequency
    order each under 50% flagged, run_nightly_lst.check_table against _cal_reference, bp_ramp.py); the first OK is the
    night's table. Neither: refused (no earlier date's table). Returns ('ok', table, the check's line), ('wait', why) or
    ('refused', why). A date's decision, and each role's check, is kept in <cal_dir()>/<date>.json; a check that did not run
    refuses the hour and is not kept (`drive retry` checks again)."""
    fr = _cfg().front
    path = os.path.join(cal_dir(), f'{date}.json')
    rec = _rjson(path, {}) or {}
    if rec.get('decided'):
        return ('ok', rec['table'], rec['detail']) if rec.get('table') else ('refused', rec['reason'])
    rec.update(date=date)
    rec.setdefault('roles', {})
    import datetime
    deadline = datetime.datetime.strptime(f'{date} {fr.CAL_WAIT_UNTIL_UTC}', '%Y-%m-%d %H:%M').replace(
        tzinfo=datetime.timezone.utc).timestamp()
    ref = _cal_reference(date)
    if not ref:
        return 'refused', 'no reference bandpass table (front.CAL_REFERENCE_TABLE unset and no earlier date accepted)'
    for role in ('main', 'backup'):
        try:
            state = _cal_state(date, role, ps.dry)
        except OSError as e:
            return 'refused', f'the {date} {role} calibration state could not be copied under {cal_state_dir()}: {e}'
        st = _rjson(state)
        if not isinstance(st, dict) or 'status' not in st:
            if time.time() <= deadline:
                if not ps.dry:
                    _wjson(path, rec)
                return 'wait', (f'the {date} {role} calibration state {state} holds no status yet (waiting until '
                                f'{fr.CAL_WAIT_UNTIL_UTC} UTC of {date}, as night_guarded.sh)')
            rec['roles'][role] = f'no calibration state by {fr.CAL_WAIT_UNTIL_UTC} UTC'
            continue
        line = rec['roles'].get(role) or ''
        if not line.startswith(('OK ', 'REJECT')):
            if ps.dry:
                return 'ok', f'<the {date} {role} table, if its check passes>', 'DRY-RUN: not checked'
            line, err = _cal_check(state, ref, date, role)
            if err:
                return 'refused', err
            rec['roles'][role] = line
        if line.startswith('OK '):
            rec.update(decided=_now(), table=line.split()[1], role=role, reference=ref, detail=line, state=state)
            if not ps.dry:
                _wjson(path, rec)
            ps.act(f'BANDPASS {date}: {role} {line}')
            return 'ok', rec['table'], line
    rec.update(decided=_now(), table=None, reference=ref,
               reason=f'no good calibration for {date} (night_guarded.sh rule): '
                      + '; '.join(f'{r}: {rec["roles"].get(r)}' for r in ('main', 'backup')))
    if not ps.dry:
        _wjson(path, rec)
    return 'refused', rec['reason']


def external_run(root, lst, date):
    """(run label, None) of the latest Phase 1 run <root>/<lst>/<date>/Run_*, or (None, why there is none)."""
    import glob
    runs = sorted(x for x in glob.glob(os.path.join(root, lst, date, 'Run_*')) if os.path.isdir(x))
    if not runs:
        return None, f'no Phase 1 run {os.path.join(root, lst, date, "Run_*")} (drive add --phase1-root)'
    return os.path.basename(runs[-1]), None


def new_spec(h, rts, subbands, entry, run_label, bp_table, allow):
    cfg = _cfg()
    fr = cfg.front
    r = _drv()._runner()
    lst, _, date = h['epoch'].partition('_')
    p2_flags = list(fr.PHASE2_FLAGS) + (['--allow_incomplete'] if allow and '--allow_incomplete' not in fr.PHASE2_FLAGS
                                         else [])
    return {'epoch': h['epoch'], 'lst': lst, 'date': date, 'made': _now(), 'entry': entry,
            'run_label': run_label or 'Run_' + time.strftime('%Y%m%d_%H%M%S', time.gmtime()), 'roots': dict(rts),
            'subbands': list(subbands), 'allow_incomplete': bool(allow),
            'python': fr.PYTHON or sys.executable, 'pkg_root': r._pkg_root(),
            'site_file': os.environ.get('EXOPIPE3_SITE', ''),
            'phase1': ({'program': list(fr.PHASE1_PROGRAM), 'flags': list(fr.PHASE1_FLAGS), 'bp_table': bp_table,
                        'xy_table': os.path.abspath(fr.XY_TABLE), 'settings': json.loads(json.dumps(fr.PHASE1_SETTINGS))}
                       if entry == 'phase1' else None),
            'wideband': {'program': list(fr.WIDEBAND_PROGRAM), 'flags': list(fr.WIDEBAND_FLAGS)},
            'phase2': {'program': list(fr.PHASE2_PROGRAM), 'flags': p2_flags}}


def start(ps, hours, h):
    """The hour's front end starts (or, after `drive retry`, goes on): its spec is written at the first start, it enters
    state 'front' (a window place of its tier) and its stages are submitted (advance). True when it started or ended (a gate
    refused it); False when it must wait (the reason recorded: no partition, or its night's calibration not decided yet)."""
    drv = _drv()
    epoch = h['epoch']
    part = ps.partition_of(h['tier'])
    if not part:
        h['waiting_reason'] = f'no Slurm partition for tier {h["tier"]} (driver.PARTITIONS; --partition)'
        return False
    f = h.get('front')
    spec = _rjson(spec_path(epoch)) if f else None
    if spec is None:
        cfg = _cfg()
        lst, _, date = epoch.partition('_')
        rts = roots()
        entry = 'wideband' if h.get('phase1_root') else 'phase1'
        run_label = bp = None
        if entry == 'wideband':
            rts.update(phase1=h['phase1_root'], jupiter=None)           # no Phase 1 runs: no Jupiter copies
            subbands = list(cfg.instrument.ALL_SUBBANDS)
        else:
            subbands = list(cfg.front.SUBBANDS or cfg.instrument.ALL_SUBBANDS)
        why, allow = _config_refusal(rts, subbands, lst, date, entry)
        if not why and entry == 'wideband':
            run_label, why = external_run(rts['phase1'], lst, date)
        if not why and entry == 'phase1':
            got = night_bandpass(ps, date)
            if got[0] == 'wait':
                h['waiting_reason'] = got[1]
                return False
            if got[0] == 'ok':
                bp = got[1]
            else:
                why = f'the night\'s bandpass table: {got[1]}'
        if why:
            h['front'] = {'outcome': None, 'started': _now(), 'refused_at_start': True}
            end(ps, h, 'refused', f'front end not started: {why}')
            return True
        spec = new_spec(h, rts, subbands, entry, run_label, bp, allow)
        if not ps.dry:
            _wjson(spec_path(epoch), spec)
        f = {'started': _now(), 'entry': entry, 'run_label': spec['run_label'], 'subbands': spec['subbands'], 'stages': {},
             'failures': {}, 'counted': {}, 'given_up': {}, 'refused': {}, 'outcome': None, 'reason': None}
        h['front'] = f
    else:
        why = root_refusal(spec['roots'])
        if why:
            end(ps, h, 'refused', f'front end not resumed: {why}')
            return True
    h['roots'] = {k: spec['roots'][k] for k in ('phase1', 'phase2')}
    h.update(state='front', waiting_reason=None)
    hours[epoch] = h
    ps.changed.add(epoch)
    rt = spec['roots']
    first = (f'Phase 1 x {len(spec["subbands"])} subbands (bandpass {spec["phase1"]["bp_table"]}), '
             if spec.get('entry', 'phase1') == 'phase1' else 'from the wideband step (Phase 1 run of --phase1-root), ')
    ps.act(f'FRONT {epoch} ({h["tier"]}): {first}wideband, Phase 2 --defer_email on /fast, copy-out; run '
           f'{spec["run_label"]}; Phase 1 root {rt["phase1"]}, Phase 2 work root {rt.get("phase2_work")}, Phase 2 root '
           f'{rt["phase2"]}, raw {rt["raw"]}' + (' (allow-incomplete cell)' if spec.get('allow_incomplete') else ''))
    drv._persist(ps, h)
    advance(ps, h, spec)
    return True


def live_jobs(ps, epoch, spec):
    """{stage: [(job id, state, reason)]} of the hour's live front-end jobs."""
    names = {job_name(epoch, k): k for k in stage_keys(spec)}
    out = {}
    for jid, v in ps.live.items():
        k = names.get(v['name'])
        if k:
            out.setdefault(k, []).append((jid, v['state'], v['reason']))
    return out


def _last_submission(h, key):
    subs = [x for x in h.get('submissions') or [] if x.get('kind') == 'front' and x.get('step') == key]
    return subs[-1] if subs else None


def _started(acct):
    """Did the ended job of this sacct record start? Nodes assigned or time elapsed; an end sacct never listed (account():
    'unknown' after driver.STALE_ACCT_S) counts as started (it may have)."""
    st = str(acct.get('state') or '')
    if st.startswith('unknown'):
        return True
    nodes = str(acct.get('nodes') or '').strip()
    el = str(acct.get('elapsed') or '').strip()
    return (nodes not in ('', 'None', 'None assigned')) or (el not in ('', '0', '00:00:00', '0:00'))


def _timeout_note(h, key):
    """'; ...' naming a Slurm TIMEOUT of the stage's last job (resubmitted with the same front.RESOURCES time), or ''."""
    last = _last_submission(h, key)
    a = (last or {}).get('acct') or {}
    if a.get('state') != 'TIMEOUT':
        return ''
    t = _cfg().front.RESOURCES[kind_of(key)]['time']
    return (f'; Slurm job {last["jobid"]} timed out at its {t} limit (front.RESOURCES[{kind_of(key)!r}]); resubmitted with '
            f'the same limit')


def _plan(ps, h, recs, live, keys):
    """(to submit [(stage, why)], given up [stage]) among ``keys``: the driver's resubmission rule for the front stages
    (module docstring, EACH PASS)."""
    f = h['front']
    rtry = int(_cfg().driver.RETRY)
    sub, gone = [], []

    def failed(k, attempt, why):
        n = int(f['failures'].get(k, 0)) + (f['counted'].get(k) != attempt)
        why += _timeout_note(h, k)
        if not ps.dry:
            f['failures'][k], f['counted'][k] = n, attempt
        if n > rtry:
            if not ps.dry:
                f['given_up'][k] = f'{why}; {n - 1} resubmissions used (driver.RETRY {rtry})'
            gone.append(k)
        else:
            sub.append((k, f'{why}; resubmission {n} of {rtry}'))

    for k in keys:
        rec = recs.get(k) or {}
        s = rec.get('status')
        if s in ENDED or live.get(k):
            continue
        if k in f.get('given_up', {}):
            gone.append(k)
            continue
        last = _last_submission(h, k)
        silent = last is not None and str(rec.get('slurm_job')) != str(last['jobid'])
        if s == 'queued':                           # `drive retry`: silent only when a job was submitted since
            silent = silent and bool(rec.get('queued_at')) and _ts(last['submitted']) >= _ts(rec['queued_at'])
        if silent:
            # the stage's last job wrote no record of its own: sacct decides
            a = last.get('acct')
            if a is None:
                continue                            # sacct lists no end yet: wait (account(), driver.STALE_ACCT_S)
            if _started(a):
                failed(k, f'sacct|{last["jobid"]}', f'stage {k}: Slurm job {last["jobid"]} started (nodes '
                       f'{a.get("nodes")}, elapsed {a.get("elapsed")}) and ended {a.get("state")} without a stage record '
                       f'(it died at launch)')
            else:
                sub.append((k, f'no live job and Slurm job {last["jobid"]} never started ({a.get("state")}: cancelled or '
                               f'lost while pending)'))
        elif s == 'queued':
            sub.append((k, 'run again (drive retry)'))
        elif s in ('error', 'interrupted', 'running'):
            what = s if s != 'running' else 'without recording an end (killed)'
            failed(k, f'{rec.get("slurm_job")}|{rec.get("started")}',
                   f'stage {k} ended {what}' + (f': {rec["reason"]}' if rec.get('reason') else ''))
        else:
            sub.append((k, 'first submission'))
    return sub, gone


def _ts(text):
    return _drv()._ts(text)


def submit_stage(ps, h, spec, key, why):
    """Submit one stage's Slurm job; False when sbatch refused it (retried at the next pass, not counted). The copy-out runs
    on Phase 2's node (its /fast run is there): --nodelist the 'p2' record's host."""
    cfg = _cfg()
    drv = _drv()
    r = drv._runner()
    epoch = h['epoch']
    part = ps.partition_of(h['tier'])
    kind = kind_of(key)
    res = dict(cfg.front.RESOURCES[kind])
    node = None
    if kind == 'copyout':
        node = stage_record(epoch, 'p2').get('host')
        if not node:
            ps.out(f'  {epoch} front stage {key}: the p2 record names no host; not submitted')
            return False
    argv = [sys.executable, '-m', 'exopipe.phase3', 'drive', 'front-stage', epoch, key, '--cores', 'none',
            '--set', f'runner.JOBS_ROOT={r.jobs_root()}'] + list(ps.forward)
    cmd = drv.shell_command(spec['pkg_root'], spec.get('site_file'), argv, cpus=res['cpus'])
    lic = (cfg.front.LICENSES or {}).get(kind, cfg.driver.LICENSES) or None
    kw = dict(name=job_name(epoch, key), partition=part, time_limit=res['time'], mem=res['mem'], cpus=res['cpus'],
              output=log_path(epoch, key), chdir=spec['pkg_root'], nodelist=node, dependency='singleton', licenses=lic)
    ps.act(f'SUBMIT {epoch} front stage {key} ({kind}; partition {part}' + (f'; node {node}' if node else '')
           + (f'; licenses {lic}' if lic else '') + f'): {why}')
    if ps.dry:
        ps.out('    ' + ' '.join(map(shlex.quote, drv.slurm.sbatch_argv(cmd, **kw))))
        return True
    os.makedirs(os.path.dirname(log_path(epoch, key)), exist_ok=True)
    try:
        jid = drv.slurm.submit(cmd, **kw)
    except drv.slurm.SlurmError as e:
        drv._note(h, f'sbatch of front stage {key} refused: {e}')
        ps.out(f'  sbatch of {epoch} front stage {key} refused: {e}')
        return False
    h['submissions'].append({'kind': 'front', 'step': key, 'jobid': jid, 'submitted': _now(), 'why': why,
                             'partition': part, 'node': node, 'acct': None})
    drv._persist(ps, h)
    ps.out(f'  {job_name(epoch, key)} -> Slurm job {jid}')
    ps.changed.add(epoch)
    return True


def _submit_all(ps, h, spec, plan):
    for k, why in plan:
        if not submit_stage(ps, h, spec, k, why):
            break


def advance(ps, h, spec=None):
    """One pass for an hour in state 'front' (module docstring, EACH PASS)."""
    epoch = h['epoch']
    f = h['front']
    spec = spec or _rjson(spec_path(epoch))
    if spec is None:
        end(ps, h, 'failed', f'the front end\'s spec {spec_path(epoch)} is unreadable')
        return
    keys = stage_keys(spec)
    recs = {k: stage_record(epoch, k) for k in keys}
    live = live_jobs(ps, epoch, spec)
    if not ps.dry:
        f['stages'] = {k: recs[k].get('status') for k in keys if recs[k]}
    p1 = [k for k in keys if kind_of(k) == 'phase1']
    sub, gone = _plan(ps, h, recs, live, p1)
    if gone:
        if live:
            return                                  # the other jobs of the hour end first (their work is kept)
        end(ps, h, 'failed', 'Phase 1 given up: ' + '; '.join(f'{k}: {f["given_up"].get(k, "retries used")}' for k in gone))
        return
    if sub:
        _submit_all(ps, h, spec, sub)
        return
    if any(recs[k].get('status') not in ENDED for k in p1):
        return                                      # subband jobs pending or running
    refused = {k[3:]: recs[k].get('reason') or 'refused' for k in p1 if recs[k].get('status') == 'refused'}
    if not ps.dry:
        f['refused'] = refused
    if p1 and len(refused) == len(p1):
        end(ps, h, 'refused', f'Phase 1 refused every subband ({len(p1)}): '
            + '; '.join(f'{sb}: {why}' for sb, why in sorted(refused.items())))
        return
    for key in ('wb', 'p2', 'p2out'):
        rec = recs[key]
        if rec.get('status') == 'done':
            continue
        if rec.get('status') == 'refused':
            end(ps, h, 'refused', f'the {kind_of(key)} step refused the hour: {rec.get("reason")}')
            return
        sub, gone = _plan(ps, h, recs, live, [key])
        if gone:
            if not live:
                end(ps, h, 'failed', f'{kind_of(key)} given up: {f["given_up"].get(key, "retries used")}')
            return
        _submit_all(ps, h, spec, sub)
        return
    done(ps, h, recs['p2out'])


def done(ps, h, rec):
    """The copy-out ended done: the front end is done; the hour waits to start its Phase 3 chain (booking, window)."""
    f = h['front']
    what = (f'{len(f["subbands"]) - len(f.get("refused") or {})} of {len(f["subbands"])} subbands, '
            f'{len(f.get("refused") or {})} refused' if f.get('entry', 'phase1') == 'phase1'
            else 'entered at the wideband step')
    ps.act(f'FRONT DONE {h["epoch"]}: Phase 2 run {rec.get("run_dir")} (copied out, verified); {what}; the Phase 3 chain '
           f'waits for its start')
    if ps.dry:
        return
    f.update(outcome='done', finished=_now())
    h.update(state='waiting', phase2_run=rec.get('run_dir'), booking={}, waiting_reason=None,
             why_next='front end done')
    _drv()._note(h, f'front end done: Phase 2 run {rec.get("run_dir")}')
    _drv()._persist(ps, h)
    ps.changed.add(h['epoch'])


def end(ps, h, outcome, why):
    """The hour ends in its front end ('refused' or 'failed'): no runner job, no closing job; it finishes (driver.finish)."""
    drv = _drv()
    h['outcome'] = outcome
    ps.act(f'FRONT END {h["epoch"]}: {outcome}: {why}')
    if not ps.dry:
        h['front'].update(outcome=outcome, reason=why, finished=_now())
        drv._note(h, f'front end {outcome}: {why}')
    ps.changed.add(h['epoch'])
    drv.finish(ps, h, why)


def retry(ps, hours, h):
    """`drive retry` of an hour that ended before its Phase 3 chain started (no runner job): every front stage not done runs
    again, and every later stage when a subband, the wideband step or Phase 2 runs again; a copy-out not done runs Phase 2
    again too (its /fast run may be gone); its failure counts are reset. An hour refused before its spec was written starts
    afresh (its night's bandpass decision is kept: <cal_dir()>/<date>.json). Back to waiting."""
    drv = _drv()
    epoch = h['epoch']
    f = h.get('front') or {}
    spec = _rjson(spec_path(epoch)) if f else None
    again = []
    if spec:
        keys = stage_keys(spec)
        recs = {k: stage_record(epoch, k) for k in keys}
        again = [k for k in keys if recs[k].get('status') != 'done']
        if any(kind_of(k) == 'phase1' for k in again) or 'wb' in again:
            again = list(dict.fromkeys(again + ['wb', 'p2', 'p2out']))
        elif 'p2' in again or 'p2out' in again:
            again = list(dict.fromkeys(again + ['p2', 'p2out']))
        again = [k for k in keys if k in again]
    ps.act(f'RETRY {epoch}: ended {h.get("outcome")} before its Phase 3 chain; '
           + (f'front stages {", ".join(again)} run again' if again else
              ('its front end starts afresh' if f and f.get('outcome') != 'done' else 'its Phase 3 chain starts')))
    if ps.dry:
        return
    for k in again:
        rec = stage_record(epoch, k)
        if rec and rec.get('status') != 'queued':
            rec['previous_status'], rec['status'] = rec.get('status'), 'queued'
        if rec:
            rec['queued_at'] = _now()
            rec['retry_base'] = int(rec.get('attempt', 0))  # a kind-'error' refusal stands at attempt driver.RETRY + 1 after it
            _wjson(stage_path(epoch, k), rec)
    if f and not spec:
        h.pop('front', None)
    elif f and f.get('outcome') != 'done':
        f.update(failures={}, counted={}, given_up={}, outcome=None, reason=None)
    h.update(state='waiting', failures={}, fin_failures=0, outcome=None, booking={}, waiting_reason=None,
             why_next='retry requested (drive retry)')
    drv._note(h, 'retry requested')
    hours[epoch] = h
    drv._wjson(drv.hour_path(epoch), h)
    os.unlink(drv.hour_path(epoch, finished=True))


def status_text(h, live=None):
    """One status fragment of the hour's front end ('' when it has none)."""
    f = h.get('front')
    if not f:
        return ''
    st = f.get('stages') or {}
    p1 = [v for k, v in st.items() if k.startswith('p1.')]
    n = len(f.get('subbands') or [])
    txt = (f' front {f.get("outcome") or "open"}: ' + (f'Phase 1 {sum(1 for v in p1 if v == "done")}/{n} done, '
                                                      f'{sum(1 for v in p1 if v == "refused")} refused'
                                                      if f.get('entry', 'phase1') == 'phase1' else 'from the wideband step')
           + f'; wideband {st.get("wb") or "-"}; Phase 2 {st.get("p2") or "-"}; copy-out {st.get("p2out") or "-"}')
    if f.get('reason'):
        txt += f' ({f["reason"]})'
    pre = f'{_cfg().driver.JOB_PREFIX}{h["epoch"]}.'
    mine = sorted((v['name'][len(pre):], jid, v['state']) for jid, v in (live or {}).items()
                  if v['name'].startswith(pre) and (v['name'][len(pre):] in ('wb', 'p2', 'p2out')
                                                    or v['name'][len(pre):].startswith('p1.')))
    if mine:
        txt += ' live ' + ' '.join(f'{k}:{jid}:{st}' for k, jid, st in mine)
    return txt


# ---------------------------------------------------------------------------------------------------------------------
# the stage job's side (`exopipe3 drive front-stage <epoch> <stage>`)
# ---------------------------------------------------------------------------------------------------------------------

def _program(spec, kind):
    """[python, -u, <program path>, <its fixed arguments>...] and the program's directory."""
    prog = spec[kind]['program']
    path = prog[0] if os.path.isabs(prog[0]) else os.path.join(spec['pkg_root'], prog[0])
    return [spec['python'], '-u', path] + list(prog[1:]), os.path.dirname(path)


def _env(spec, prog_dir):
    """The program's environment: the runner's step environment (the package root first on PYTHONPATH, EXOPIPE3_SITE), the
    program's directory first on PYTHONPATH (as Phase 1's sbatch wraps export it), the hour's roots and Phase 1's settings
    (exopipe/common/phase_roots; a root the spec leaves unset is removed from the environment)."""
    from exopipe.common import phase_roots as pr
    r = _drv()._runner()
    env = r._child_env({'pkg_root': spec['pkg_root'], 'site_file': spec.get('site_file')})
    env['PYTHONPATH'] = os.pathsep.join([prog_dir] + [p for p in env['PYTHONPATH'].split(os.pathsep) if p != prog_dir])
    rts = spec['roots']
    for var, name in ((pr.PHASE1_ROOT_ENV, 'phase1'), (pr.PHASE2_ROOT_ENV, 'phase2'),
                      (pr.PHASE2_WORK_ROOT_ENV, 'phase2_work'), (pr.JUPITER_ROOT_ENV, 'jupiter'), (pr.RAW_ROOT_ENV, 'raw')):
        if rts.get(name):
            env[var] = rts[name]
        else:
            env.pop(var, None)
    if (spec.get('phase1') or {}).get('settings'):
        env[pr.SETTINGS_ENV] = json.dumps(spec['phase1']['settings'])
    else:
        env.pop(pr.SETTINGS_ENV, None)
    return env


def _mtime(path):
    try:
        return os.path.getmtime(path)
    except OSError:
        return None


def phase2_work_dir(spec, label):
    return os.path.join(spec['roots']['phase2_work'], spec['lst'], spec['date'], label)


def phase2_dest_dir(spec, label):
    return os.path.join(spec['roots']['phase2'], spec['lst'], spec['date'], label)


def manifest_path(epoch):
    return os.path.join(hour_dir(epoch), 'p2out_manifest.csv')


def _subband_states(spec):
    """(refused subbands, done subbands), sorted: from the subband stage records (an hour run from Phase 1), or from the Phase
    1 run's directories (an hour entering at the wideband step: a directory with a REFUSED.json and no later image is
    refused, exclusions.phase1_refusal; one with an image, done)."""
    from exopipe.common import exclusions as ex
    if spec.get('entry', 'phase1') == 'phase1':
        st = {k[3:]: stage_record(spec['epoch'], k).get('status') for k in stage_keys(spec) if kind_of(k) == 'phase1'}
        return sorted(sb for sb, v in st.items() if v == 'refused'), sorted(sb for sb, v in st.items() if v == 'done')
    run_dir = phase1_run_dir(spec)
    refused, done = [], []
    for sb in spec['subbands']:
        d = os.path.join(run_dir, sb)
        if not os.path.isdir(d):
            continue
        if ex.phase1_refusal(d):
            refused.append(sb)
        elif ex.phase1_has_images(d):
            done.append(sb)
    return sorted(refused), sorted(done)


def _command(spec, key, t0):
    """(argv, env, check) of a stage; check(rc) -> (status, reason, extra record fields), judged on the stage's content
    (module docstring, OUTCOMES). t0: the stage's start (s since 1970): a record older than it (less CLOCK_SLACK_S) is
    an earlier attempt's."""
    t0 = t0 - CLOCK_SLACK_S
    from exopipe.common import exclusions as ex
    kind = kind_of(key)
    lst, date = spec['lst'], spec['date']
    run_dir = phase1_run_dir(spec)
    if kind == 'copyout':
        p2 = stage_record(spec['epoch'], 'p2')
        src, label = p2.get('run_dir'), p2.get('label')
        if p2.get('status') != 'done' or not src or not label:
            raise ValueError(f'the p2 record names no done Phase 2 run on /fast ({p2.get("status")}, {src})')
        if p2.get('host') != _drv()._host():
            raise ValueError(f'the Phase 2 run {src} is on {p2.get("host")}, not on this node {_drv()._host()}')
        dst = phase2_dest_dir(spec, label)
        argv = [sys.executable, '-u', '-m', 'exopipe.phase3.core.front_copyout', src, dst, manifest_path(spec['epoch'])]
        r = _drv()._runner()
        env = r._child_env({'pkg_root': spec['pkg_root'], 'site_file': spec.get('site_file')})
        ready_rel = _cfg().driver.PHASE2_READY_FILE

        def check(rc):
            out = {'run_dir': dst, 'source': src, 'manifest': manifest_path(spec['epoch'])}
            if rc != 0:
                return 'error', f'exit {rc} (the copy was not verified or not made; the /fast run is kept)', out
            t = _mtime(manifest_path(spec['epoch']))
            if t is None or t < t0:
                return 'error', f'exit 0 but its manifest {manifest_path(spec["epoch"])} was not written by this job', out
            if os.path.isdir(src):
                return 'error', f'exit 0 but the /fast run {src} is still there', out
            rec = _rjson(os.path.join(dst, ready_rel))
            if not rec or (rec.get('lst'), rec.get('date')) != (lst, date):
                return 'error', f'the copy {dst} holds no {ready_rel} naming this hour', out
            from exopipe.phase3.core import inputs
            latest = inputs.latest_science_dir(lst, date, spec['roots']['phase2'])
            if os.path.normpath(latest or '') != os.path.normpath(dst):
                return 'error', f'{dst} is not the hour\'s latest Phase 2 run ({latest})', out
            return 'done', None, out
        return argv, env, check
    argv, prog_dir = _program(spec, kind)
    env = _env(spec, prog_dir)
    if kind == 'phase1':
        sb = key[3:]
        p1 = spec['phase1']
        argv += ['--subband', sb, '--lst_label', lst, '--hour_date', date, '--run_label', spec['run_label'],
                 '--bp_table', p1['bp_table'], '--xy_table', p1['xy_table']] + list(p1['flags'])
        sb_dir = os.path.join(run_dir, sb)
        log_dir = os.path.join(sb_dir, 'logs')
        os.makedirs(log_dir, exist_ok=True)
        env['CASA_USE_NO_LOCKING'] = '1'                                    # as pipeline_controller's worker wrap
        env['CASALOGFILE'] = os.path.join(log_dir, 'casa_pipeline_init.log')
        prev = stage_record(spec['epoch'], key)              # the job's record is written after this: the previous attempt's
        attempt = int(prev.get('attempt', 0)) + 1 - int(prev.get('retry_base', 0))   # the attempt since the last drive retry
        last = int(_cfg().driver.RETRY) + 1

        def check(rc):
            if rc == ex.REFUSED_EXIT_CODE:
                t = _mtime(os.path.join(sb_dir, ex.REFUSAL_RECORD))
                why = ex.phase1_refusal(sb_dir)
                if t is None or t < t0 or not why:
                    return 'error', (f'exit {rc} (a refusal) but {sb_dir} holds no {ex.REFUSAL_RECORD} of this job'), {}
                kind_ = (_rjson(os.path.join(sb_dir, ex.REFUSAL_RECORD), {}) or {}).get('kind')
                if kind_ == 'error' and attempt < last:
                    return 'error', (f'refused by an unexpected error ({ex.REFUSAL_RECORD} kind \'error\', attempt '
                                     f'{attempt} of {last}): {why}'), {'refusal_kind': 'error'}
                if kind_ == 'error':
                    return 'refused', f'{why} (kind \'error\', standing at attempt {attempt} of {last})', \
                        {'refusal_kind': 'error'}
                return 'refused', why, {'refusal_kind': kind_ or 'gate'}
            if rc != 0:
                return 'error', f'exit {rc}', {}
            att = (_rjson(os.path.join(sb_dir, ex.ATTEMPT_RECORD), {}) or {}).get('attempt_id')
            comp = os.path.join(sb_dir, ex.COMPLETED_RECORD)
            got = (_rjson(comp, {}) or {}).get('attempt_id')
            t = _mtime(comp)
            if att and got == att and t is not None and t >= t0:
                return 'done', None, {'attempt_id': att, 'subband_dir': sb_dir}
            return 'error', (f'exit 0 but {sb_dir} holds no completed attempt of this job ({ex.ATTEMPT_RECORD} '
                             f'{att or "absent"}, {ex.COMPLETED_RECORD} {got or "absent"})'), {}
        return argv, env, check
    if kind == 'wideband':
        argv += ['--run_dir', run_dir, '--defer_email'] + list(spec['wideband']['flags'])
        refused, done_sbs = _subband_states(spec)
        allow = bool(spec.get('allow_incomplete'))

        def check(rc):
            if rc == ex.REFUSED_EXIT_CODE:
                if done_sbs:
                    return 'error', (f'exit 3 (every member refused) but subband(s) {", ".join(done_sbs)} are done'), {}
                return 'refused', 'the wideband step found every member subband refused (exit 3)', {}
            if rc != 0:
                return 'error', f'exit {rc}', {}
            recs = {n: os.path.join(run_dir, 'QA', n) for n in WIDEBAND_RECORDS}
            old = [n for n, p in recs.items() if (_mtime(p) or 0) < t0]
            if old:
                return 'error', f'exit 0 but its record(s) {", ".join(old)} were not written by this job', {}
            named = _csv_subbands(recs['refused_subbands.csv'])
            if named != refused:
                return 'error', (f'exit 0 but QA/refused_subbands.csv names {named or "none"} refused, the subband '
                                 f'stages {refused or "none"}'), {}
            missing = _csv_subbands(recs['missing_subbands.csv'])
            if missing and not allow:
                return 'error', (f'exit 0 but QA/missing_subbands.csv names {missing} missing (only its header is '
                                 f'accepted: the cell is not listed in front.ALLOW_INCOMPLETE_CELLS_FILE)'), {}
            may = ex.wideband_bands_not_formed(set(refused) | set(missing or ()))
            bands = sorted(set(_csv_subbands(recs['wideband_not_formed.csv']) or ()))
            extra = [b for b in bands if b not in may]
            if extra:
                return 'error', (f'exit 0 but QA/wideband_not_formed.csv names {extra} not formed, though none of their '
                                 f'members was refused' + (' or missing' if allow else '')), {}
            return 'done', None, {'run_dir': run_dir, 'bands_not_formed': bands}
        return argv, env, check
    label = 'Science_' + time.strftime('%Y%m%d_%H%M%S', time.gmtime())
    argv += ['--lst', lst, '--date', date, '--run_label', label, '--defer_email'] + list(spec['phase2']['flags'])
    p2_dir = phase2_work_dir(spec, label)
    ready_rel = _cfg().driver.PHASE2_READY_FILE

    def check(rc):
        out = {'run_dir': p2_dir, 'label': label}
        if rc != 0:
            return 'error', f'exit {rc}', out
        ready = os.path.join(p2_dir, ready_rel)
        rec = _rjson(ready)
        t = _mtime(ready)
        if rec is None or t is None or t < t0:
            return 'error', f'exit 0 but {ready} was not written by this job', out
        if (rec.get('lst'), rec.get('date')) != (lst, date):
            return 'error', f'{ready} names {rec.get("lst")} {rec.get("date")}, not this hour', out
        return 'done', None, out
    return argv, env, check


def _csv_subbands(path):
    """Sorted first-column values (subbands, or bands) of a night record (header line skipped); None when unreadable."""
    import csv
    try:
        with open(path, newline='') as f:
            rows = list(csv.reader(f))
    except OSError:
        return None
    return sorted(r[0] for r in rows[1:] if r and r[0])


def _prerequisite(spec, key):
    """Why the stage must not run yet (the driver submits it only when it may), or None."""
    keys = stage_keys(spec)
    st = {k: stage_record(spec['epoch'], k).get('status') for k in keys}
    p1 = [k for k in keys if kind_of(k) == 'phase1']
    if key == 'wb':
        open_ = [k for k in p1 if st[k] not in ENDED]
        if open_:
            return f'subband stage(s) {", ".join(open_)} not ended done or refused'
        if p1 and all(st[k] == 'refused' for k in p1):
            return 'every subband stage was refused'
    if key == 'p2' and st['wb'] != 'done':
        return f'the wideband stage is {st["wb"] or "not run"}'
    if key == 'p2out' and st['p2'] != 'done':
        return f'the Phase 2 stage is {st["p2"] or "not run"}'
    return None


def _term_class():
    """driver._Term, passing SIGTERM to the program's whole process group (its own session): Phase 1 runs its peel and image
    processes as children in that group (process_subband --mode hour), and they stop with it."""
    base = _drv()._Term

    class _GroupTerm(base):
        def forward(self):
            if self.got and self.child is not None and not self.sent:
                self.sent = True
                try:
                    os.killpg(self.child, signal.SIGTERM)
                except ProcessLookupError:
                    pass
    return _GroupTerm


def run_stage(epoch, key):
    """The body of a front stage's Slurm job: run the stage's program and record its outcome, judged on its content
    (module docstring). Exit 0 done, 2 refused, 143 interrupted, 1 otherwise. Requeue-safe: a stage its record shows done or
    refused is not run again."""
    drv = _drv()
    spec = _rjson(spec_path(epoch))
    if not spec or key not in stage_keys(spec):
        print(f'drive front-stage: no stage {key!r} in {spec_path(epoch)}', flush=True)
        return 1
    path = stage_path(epoch, key)
    prev = stage_record(epoch, key)
    tag = f'{epoch} front stage {key}'
    if prev.get('status') in ENDED:
        print(f'===== {_now()} {tag}: already {prev["status"]} (record); nothing to run', flush=True)
        return 0 if prev['status'] == 'done' else 2
    t0 = time.time()
    entry = {'stage': key, 'kind': kind_of(key), 'status': 'running', 'started': _now(), 'host': drv._host(),
             'attempt': int(prev.get('attempt', 0)) + 1, 'slurm_job': os.environ.get('SLURM_JOB_ID'),
             'slurm_restart': int(os.environ.get('SLURM_RESTART_COUNT') or 0)}
    if prev.get('status'):
        entry['previous_status'] = prev.get('status') if prev.get('status') != 'queued' else prev.get('previous_status')
    if prev.get('retry_base'):
        entry['retry_base'] = prev['retry_base']        # the attempts before the last `drive retry` (a kind-'error' refusal)

    def close(status, rc, reason, extra=None):
        entry.update(status=status, rc=rc, finished=_now())
        if reason:
            entry['reason'] = reason
        entry.update(extra or {})
        _wjson(path, entry)
        print(f'===== {_now()} {tag}: {status} (exit {rc})' + (f' - {reason}' if reason else ''), flush=True)
        return {'done': 0, 'refused': 2, 'interrupted': 143}.get(status, 1)

    why = _prerequisite(spec, key)
    if why:
        return close('error', None, f'not run: {why}')
    cores, why = drv.stage_cores()
    if cores is None:
        return close('error', None, f'placement: {why}')
    from exopipe.phase3.core.env import parse_cores
    try:
        argv, env, check = _command(spec, key, t0)
    except Exception as e:                          # noqa: BLE001 - a stage that cannot be built is recorded, not lost
        return close('error', None, f'the command could not be built: {type(e).__name__}: {e}')
    entry.update(argv=argv, cores=cores)
    _wjson(path, entry)
    print(f'\n===== {_now()} {drv._host()} slurm job {entry["slurm_job"]} attempt {entry["attempt"]} {tag}: '
          f'{" ".join(map(shlex.quote, argv))}', flush=True)
    term = _term_class()()
    old = signal.signal(signal.SIGTERM, term)
    cpus = parse_cores(cores)
    try:
        p = subprocess.Popen(argv, stdin=subprocess.DEVNULL, cwd=spec['pkg_root'], env=env, start_new_session=True,
                             preexec_fn=lambda: os.sched_setaffinity(0, cpus))
        term.child = p.pid
        term.forward()
        entry['pid'] = p.pid
        _wjson(path, entry)
        rc = p.wait()
    finally:
        signal.signal(signal.SIGTERM, old)
    if term.got:
        return close('interrupted', rc, 'SIGTERM (cancelled, preempted or timed out)')
    status, reason, extra = check(rc)
    return close(status, rc, reason, extra)
