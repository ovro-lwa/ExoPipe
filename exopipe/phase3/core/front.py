"""The per-hour front end of the driver (`exopipe3 drive`, core/driver.py): v2 Phase 1 for each subband, then the wideband
step, then Phase 2 on node-local /fast, then the copy-out of its run to the Phase 2 root, before the hour's Phase 3 chain.

WHERE IT STANDS (plan/ORCHESTRATION_DESIGN_20261117.md section 5): production CPU Phase 1 stays on ORCA/Celery. This is the
v2 path for test hours and reruns, off by default (front.ENABLED False). A production night's hour takes ORCA's Phase 1
output and enters here at the wideband step (`drive add --phase1-root <root>`: stages wb, p2, p2out).

WHICH HOURS. An hour added (`drive add`, `drive tick --epochs`; or by the driver itself, core/new_hours.py: an hour that the array has
just recorded) while front.ENABLED is True runs the front end from Phase 1, decided at its first start and kept in its record
(h['front']); an hour added with --phase1-root runs it from the wideband step whatever front.ENABLED says; an hour
found by discovery never does (its Phase 2 has ended).

THE ROOTS (one rule, roots()): Phase 1 writes under the Phase 1 root (in the refactor window its copies of the Jupiter-flagged
integrations too, under <Phase 1 test root>/front.JUPITER_TEST_SUBDIR); Phase 2 reads Phase 1 there and writes only under the
/fast work root of its node, as production's; the copy-out writes the Phase 2 root, which the hour's Phase 3 chain reads. The
production roots (paths.PHASE1_ROOT, PHASE2_ROOT, front.PHASE2_WORK_ROOT; the Jupiter copies where production puts them)
after the cutover (paths.PRODUCTION_WRITES), the test roots (paths.PHASE1_TEST_ROOT, PHASE2_TEST_ROOT,
front.PHASE2_WORK_TEST_ROOT) in the refactor window. Phase 1 reads its raw input where new_hours.raw_root says (the recorders' own
place for a new hour, the archive for an older one). The roots are resolved
once, at the hour's first start, written into its spec and passed to every program of the hour in the environment
(exopipe/common/phase_roots), with Phase 1's models and settings (front.PHASE1_SETTINGS); the hour's Phase 3 chain then reads
them as its paths.PHASE1_ROOT / PHASE2_ROOT (chain_forward). In the refactor window a root that is, holds or lies under a
production root is refused.

THE GATES AT THE FIRST START (the hour is refused; nothing is submitted): a root as above; a subband not among
instrument.ALL_SUBBANDS (GPU route: nor 13 MHz, exopipe/common/imaged_subbands.py); front.SUBBANDS without one of
instrument.ALL_SUBBANDS for a cell not listed in front.ALLOW_INCOMPLETE_CELLS_FILE (a listed cell's Phase 2 runs with
--allow_incomplete, as production's batch); no usable bandpass table (below); front.XY_TABLE absent; front.PHASE1_SETTINGS naming
a setting Phase 1 does not take. With --phase1-root (no Phase 1 runs, so no bandpass table): no Phase 1 run
<root>/<LST>/<date>/Run_* (the latest is used). An hour that goes on after `drive retry` is checked again for its roots and,
while a subband stage has not ended, for its bandpass table and (CPU route) for turned antennas.

THE BANDPASS TABLE. GPU route: the one that the calibration's own record of the night names, in the folder front.CAL_RECORDS
(night_plan.calibration_record). While the night has no record the hour waits, and lets the hours behind it go first. A record
that names no table, does not hold for the whole hour, or does not say which antennas are turned (they stay out of Stokes V)
refuses the hour. The record is written into the hour's spec: all its subbands have one table and one set of antennas. CPU route:
ExoPipe V1's rule (pipeline_controller.pre_flight_audit: --bp_table and --xy_table are required and must exist): the operator names
it (`drive add --bp-table PATH`); no default table, no waiting for one, no check of its quality. It cannot leave antennas out of
Stokes V, so it makes no hour of a night whose record names turned ones, or that has no record (cpu_refusal).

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
    cell: or a missing one; exclusions.wideband_bands_not_formed) and products that the imager's recipe refused for a member; 'refused' on exit 3 with no subband done (every member refused:
    post_process_science.stop_if_every_subband_refused); exit 3 with a subband done, or anything else: an error.
  plan (GPU route): 'done' when the exit is 0 and its night_plan.json names exactly the hour's subbands, at least one planned;
    'refused' on exit 3 with a night_plan.json that plans none of them (its reasons are the hour's); anything else: an error.
  Phase 2: 'done' when the exit is 0 and its run <work root>/<LST>/<date>/<label> holds QA/email_deferred.json naming this
    hour, written by this job; else an error.
  copy-out: 'done' when every file of the Phase 2 run on /fast was copied to <PHASE2 root>/<LST>/<date>/<label> with its size
    and sha1 equal to the /fast source's, file by file (manifest <driver root>/front/<epoch>/p2out_manifest.csv), the copy is
    the hour's latest Science_* there (the one discovery and Phase 3 read), and the /fast run was then removed. A copy not
    verified is removed and the stage is an error, the /fast run kept (production's batch, run_phase2_batch_rbf.sh:156-163,
    compared file counts only and deleted the /fast run all the same).

THE GPU ROUTE (front.PHASE1_ROUTE 'gpu' at the hour's first start, kept in its spec; off by default). A stage 'plan' comes first
(night_plan.py: which sets, tables and flags each subband takes); each attempt of it writes a new folder <driver
root>/front/<epoch>/plan/<attempt>, since a plan is never rewritten. A subband job then runs engine_step.py --gate: the GPU engine
on that plan and the engine gate, judged as above by the same records in the archive; a subband that the plan leaves out writes
its own refusal there. Each of these jobs goes to one node (--nodelist) of the site's pool NODE_POOLS[front.GPU_POOL]: the one
with the fewest live GPU jobs of all hours, never more than the pool's number (gpu_node); when all are full the stage waits for
the next pass. One that is pending on a node that Slurm reports down or drained is cancelled and submitted again, uncounted, to
another. Waiting is not failing: a job that finds a recording node busy (front.RECORDER_IDLE_CMD, asked before anything is
read), or no free GPU, no turn to load raw data or raw data that the file system does not give (exit 75; the plan also: the last), ends
'waiting', is submitted again uncounted, and its node is left alone for front.GPU_PAUSE_S. After every front.WAITS_ALARM waits of one stage in a row the driver writes an ALARM with the reason.
Refused at the first start besides the gates above: no pool; a node of it, or of the calibrations' (front.CAL_POOL), without its GPUs
(GPU_PCI_BUS) or their locks (GPU_LOCKS) in the site file, or with more jobs at a time than GPUs; no engine named (front.ENGINE_FLAGS).
`drive retry` with a subband not done plans the hour again.

EACH PASS (advance, an hour in state 'front'): a stage with no record (or requeued) and no live job is submitted when its
turn has come. A stage whose job ended without done or refused (error, interrupted, or a 'running' record with no live job:
killed) is resubmitted, one failure counted per ended attempt (a Slurm TIMEOUT is named; the time limit stays
front.RESOURCES'). A job that wrote no record is waited for while sacct lists no end for it, counted once sacct shows it
started (it died at launch), and resubmitted uncounted when it never started (cancelled or lost while pending). A job that Slurm
preempts is requeued by Slurm itself (sbatch --requeue): it stays live under its number and runs again, uncounted. After
driver.RETRY failures a stage is given up, and once no stage job of the hour is live the hour ends 'failed'. Every subband
stage refused: the hour ends 'refused' (the wideband step and Phase 2 never run). A refused wideband step ends the hour
'refused'. The copy-out done: the front end is done, and the hour goes back to 'waiting' with its Phase 2 run (phase2_run) to
start its Phase 3 chain as every hour does (booking, window). An hour that ends in its front end has no runner job and no
chain record, so no closing job (the hour's email is a closing step of the chain); it finishes with its outcome and the
reasons in its record (`drive status --all`). `drive retry` runs again every stage not done, and every later stage when a
subband, the wideband step or Phase 2 runs again (the runner's retry rule); a copy-out not done runs Phase 2 again too (its
/fast run may be gone). `drive retry --bp-table PATH` with another table than the spec's: while no subband is done and the
Phase 1 run holds no image, the front end starts afresh with it (a new spec and run label; the old spec and stage records are
kept in <driver root>/front/<epoch>.superseded_<UTC>); else refused, nothing runs. So does `drive retry` of an hour of the GPU
route when another calibration record counts for it than its spec's; once Phase 1 has made something, it goes on with its own record,
and the subbands not done are refused if that one's table no longer holds for them (night_plan.check_inputs).

`drive retry` AND THE RAW DATA. While no subband is done, the hour's raw data are looked for anew: in the recorders' folder or, once they
are deleted there, in the archive (new_hours.raw_root). Once one is done the hour keeps its folder; when that was the recorders' and it is
deleted, its refused subbands stay refused. A new hour that has finished with refused subbands is run again by `drive retry` with those
subbands, the wideband step, Phase 2 and a new Phase 3 chain while their raw data can still be had (lost_subbands); else, as an hour of
`drive add` always, only its chain steps that did not end done run again.
"""
import json
import os
import shlex
import signal
import subprocess
import sys
import time
import types

KINDS = ('plan', 'phase1', 'wideband', 'phase2', 'copyout')
NO_RECORD = 'no calibration record of its night that counts for it'
NO_CROSS_TALK = 'no usable cross-talk record of its night'
OFF = 'front.ENABLED is False'                        # a new hour (source 'raw') that has not started waits while it is
ROUTES = ('cpu', 'gpu')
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
    """The hour's stages in order: 'plan' (GPU route) and the subband stages (neither for an hour entering at the wideband step),
    'wb', 'p2', 'p2out'."""
    p1 = [f'p1.{sb}' for sb in spec['subbands']] if spec.get('entry', 'phase1') == 'phase1' else []
    return (['plan'] if p1 and on_gpu(spec) else []) + p1 + ['wb', 'p2', 'p2out']


def on_gpu(spec):
    """Does the hour (its spec, or its record h['front']) run Phase 1 on GPUs?"""
    return spec.get('route') == 'gpu'


def resource_kind(spec, key):
    """The entry of front.RESOURCES and front.LICENSES that a stage takes: its kind, 'engine' for a subband on a GPU."""
    return 'engine' if kind_of(key) == 'phase1' and on_gpu(spec) else kind_of(key)


def kind_of(key):
    return {'plan': 'plan', 'wb': 'wideband', 'p2': 'phase2', 'p2out': 'copyout'}.get(key, 'phase1')


def phase1_run_dir(spec):
    return os.path.join(spec['roots']['phase1'], spec['lst'], spec['date'], spec['run_label'])


ALLOW_KEY = 'front:epoch'                             # the front end's key in paths.PRODUCTION_WRITES_ALLOWED (not entered yet)


def roots():
    """{'phase1', 'phase2', 'phase2_work', 'jupiter'}: the roots of a new front-end hour (and of discovery while the
    front end is enabled) - THE ROOT RULE, its only place. After the cutover (paths.PRODUCTION_WRITES) and before it once ALLOW_KEY
    is entered: paths.PHASE1_ROOT, PHASE2_ROOT, front.PHASE2_WORK_ROOT and front.JUPITER_ROOT (Phase 1's own,
    jupiter_flag_qa.JOVIAN_ROOT, where the Jovian chain reads; None after the cutover); else, in the refactor window:
    paths.PHASE1_TEST_ROOT, PHASE2_TEST_ROOT, front.PHASE2_WORK_TEST_ROOT and <PHASE1_TEST_ROOT>/<front.JUPITER_TEST_SUBDIR>.
    The raw root is the hour's own (new_hours.raw_root). (Not a config.Derived key: a derived key must change with
    each of its inputs, and the root not selected does not change it.)"""
    p, fr = _cfg().paths, _cfg().front
    keyed = ALLOW_KEY in (p.PRODUCTION_WRITES_ALLOWED or {})
    prod = bool(p.PRODUCTION_WRITES or keyed)
    return {'phase1': p.PHASE1_ROOT if prod else p.PHASE1_TEST_ROOT, 'phase2': p.PHASE2_ROOT if prod else p.PHASE2_TEST_ROOT,
            'phase2_work': fr.PHASE2_WORK_ROOT if prod else fr.PHASE2_WORK_TEST_ROOT,
            'jupiter': (None if p.PRODUCTION_WRITES else fr.JUPITER_ROOT if keyed
                        else os.path.join(p.PHASE1_TEST_ROOT, fr.JUPITER_TEST_SUBDIR))}


WRITE_ROOTS = ('phase1', 'phase2', 'phase2_work', 'jupiter')


def production_roots():
    """The roots no write of the refactor window may touch: paths.PHASE1_ROOT, PHASE2_ROOT, front.PHASE2_WORK_ROOT, the working
    folder of the Phase 2 that runs until the cutover (front.PHASE2_WORK_BEFORE) and every paths.PRODUCTION_ROOTS entry."""
    p, f = _cfg().paths, _cfg().front
    return [p.PHASE1_ROOT, p.PHASE2_ROOT, f.PHASE2_WORK_ROOT, f.PHASE2_WORK_BEFORE] + list(p.PRODUCTION_ROOTS)


def root_refusal(rts):
    """Why the roots must not be written, or None: in the refactor window (paths.PRODUCTION_WRITES False) a write root
    (WRITE_ROOTS, those set) that is, holds or lies under a production_roots() entry and is not opened to ALLOW_KEY."""
    if _cfg().paths.PRODUCTION_WRITES:
        return None
    for name in WRITE_ROOTS:
        if not rts.get(name) or _cfg().writes_allowed(ALLOW_KEY, rts[name]):
            continue
        for r in production_roots():
            if _under(rts[name], r) or _under(r, rts[name]):
                return (f'refactor window (paths.PRODUCTION_WRITES False): the {name} root {rts[name]} is or overlaps the '
                        f'production root {r} (a write root of the window must be a test root, or one that '
                        f'paths.PRODUCTION_WRITES_ALLOWED opens to {ALLOW_KEY!r})')
    return None


# ---------------------------------------------------------------------------------------------------------------------
# the driver's side
# ---------------------------------------------------------------------------------------------------------------------

def wanted(h):
    """Does the hour run (or go on with) its front end before its Phase 3 chain? Decided at its first start (front.ENABLED,
    or an hour added with --phase1-root, or a new hour of new_hours.py; never an hour found by discovery) and kept in its record."""
    f = h.get('front')
    if f is not None:
        return f.get('outcome') != 'done'
    return ((bool(_cfg().front.ENABLED) or bool(h.get('phase1_root')) or h.get('source') == 'raw') and not h.get('job')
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


def hour_subbands(route):
    """The subbands of a new hour: instrument.ALL_SUBBANDS, and on the GPU route 13 MHz too (exopipe/common/imaged_subbands.py)."""
    from exopipe.common.imaged_subbands import IMAGED_ONLY
    return (list(IMAGED_ONLY) if route == 'gpu' else []) + list(_cfg().instrument.ALL_SUBBANDS)


def table_refusal(lst, date, bp_table):
    """Why the CPU route cannot use the bandpass table that the operator named for the hour, or None."""
    name_it = f'name one with `drive retry --epochs {lst}_{date} --bp-table PATH`'
    if not bp_table:
        return ('no bandpass table was named (`drive add --bp-table PATH`): Phase 1 needs --bp_table '
                f'(pipeline_controller.pre_flight_audit); {name_it}')
    if not os.path.exists(bp_table):
        return f'the bandpass table {bp_table} (--bp-table) does not exist; {name_it}'
    return None


def _config_refusal(rts, subbands, lst, date, entry, no_table):
    """(why a new front-end hour cannot start - a gate of the configuration - or None, the cell's allow-incomplete listing).
    no_table: why the hour has no usable bandpass table, or None."""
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
    known = hour_subbands(fr.PHASE1_ROUTE)
    unknown = [sb for sb in subbands if sb not in known]
    if not subbands or unknown:
        return f'front.SUBBANDS: {unknown or "none"} not among {", ".join(known)}', False
    if set(full) - set(subbands) and not allow:              # an hour without 13 MHz is complete
        return (f'front.SUBBANDS is {len(set(full) & set(subbands))} of the {len(full)} subbands (not {sorted(set(full) - set(subbands))}) '
                f'and the cell "{lst} {date}" is not listed in front.ALLOW_INCOMPLETE_CELLS_FILE '
                f'({fr.ALLOW_INCOMPLETE_CELLS_FILE}' + (f'; {note})' if note else ')')), False
    if no_table:
        return no_table, False
    if not fr.XY_TABLE:
        return 'front.XY_TABLE is not set: Phase 1 needs --xy_table (pipeline_controller.pre_flight_audit)', False
    if not os.path.exists(fr.XY_TABLE):
        return f'front.XY_TABLE = {fr.XY_TABLE} does not exist', False
    bad = sorted(set(fr.PHASE1_SETTINGS or {}) - set(phase_roots.SETTINGS_KEYS))
    if bad:
        return f'front.PHASE1_SETTINGS: {bad} are not Phase 1 settings (phase_roots.SETTINGS_KEYS)', False
    if fr.PHASE1_ROUTE not in ROUTES:
        return f'front.PHASE1_ROUTE = {fr.PHASE1_ROUTE!r} is none of {ROUTES}', False
    why = gpu_refusal() if fr.PHASE1_ROUTE == 'gpu' else cpu_refusal(lst, date)
    return why, allow and not why


def gpu_pool(name=None):
    """[(host, jobs at a time)] of the GPU jobs: the site file's NODE_POOLS[name], of front.GPU_POOL unless told otherwise; [] when it
    names none."""
    name = name or _cfg().front.GPU_POOL
    return _drv()._runner().parse_nodes(name) if (_cfg().site.NODE_POOLS or {}).get(name) else []


def not_ended(h):
    """How many subbands of the hour, whose front end has started, have not ended."""
    return sum(1 for sb in h['front'].get('subbands') or () if h['front']['stages'].get(f'p1.{sb}') not in ENDED)


def open_subbands(hours):
    """How many subbands of the hours under way on the GPU route have not ended."""
    return sum(not_ended(h) for h in hours.values() if h.get('state') == 'front' and on_gpu(h.get('front') or {}))


def no_room(hours):
    """Why the file system of the Phase 1 root cannot take another hour of the GPU route (front.ENGINE_SUBBAND_BYTES per subband),
    or None. The GPU hours that are under way have booked theirs until each subband has ended."""
    from exopipe.phase3.core import space
    fr = _cfg().front
    if fr.PHASE1_ROUTE != 'gpu':
        return None
    need = fr.ENGINE_SUBBAND_BYTES * len(fr.SUBBANDS or hour_subbands('gpu'))
    ok, text, _, codes = space.check([roots()['phase1']], need_bytes=need, booked_bytes=fr.ENGINE_SUBBAND_BYTES * open_subbands(hours))
    return None if ok else space.refusal_text(text, codes)


def gpu_refusal():
    """Why no hour can run on GPUs with this configuration and site file, or None."""
    from exopipe.phase3.lib.flow import steps_common as flow
    fr, site = _cfg().front, _cfg().site
    pool = gpu_pool()
    if not pool:
        return f'front.PHASE1_ROUTE is gpu, but the site file names no node for it (NODE_POOLS[{fr.GPU_POOL!r}])'
    for name in (fr.GPU_POOL, fr.CAL_POOL):                          # no pool at all for the calibrations: calibrations.submit says so
        for host, most in gpu_pool(name):
            cards = (getattr(site, 'GPU_PCI_BUS', None) or {}).get(host) or {}
            if not cards:
                return f'the site file names no GPU (GPU_PCI_BUS) of {host}, in its pool {name}'
            if most > len(cards):
                return f'the site file has {most} jobs at a time on {host} in its pool {name}, but names {len(cards)} GPU(s) of it (GPU_PCI_BUS)'
            bare = [str(g) for g in sorted(cards) if not flow.site_gpu_locks(g, host)]
            if bare:
                return f'the site file names no lock (GPU_LOCKS) of GPU {", ".join(bare)} of {host}, in its pool {name}'
    if not fr.ENGINE_FLAGS:
        return 'front.ENGINE_FLAGS names no engine (--gsi <checkout> --ttcalx <checkout>)'
    return None


def calibration(lst, date):
    """(the calibration record that counts for the hour, night_plan.calibration_record; its turned antennas; why there is none that can
    be used). (None, None, None): the calibration has written no record of the hour's night yet, or not its last (calibrations.py)."""
    import datetime
    from exopipe.common import exclusions as ex
    from exopipe.phase1 import night_plan
    from exopipe.phase3.core import calibrations
    folder = _cfg().front.CAL_RECORDS
    if not folder:
        return None, None, 'front.CAL_RECORDS names no folder: the calibration record of the hour\'s night cannot be read'
    begin = ex.lst_hour_starts(lst, date)[0]
    start, night = datetime.datetime.utcfromtimestamp(begin), calibrations.night_of(begin)
    first = night_plan.record_of_night(folder, start)
    if calibrations.waits(night, begin + ex.SIDEREAL_HOUR_UTC_S) or not os.path.exists(night_plan.night_records(first)[0]):
        return None, None, None
    try:
        cal = night_plan.calibration_record(first, start, start + datetime.timedelta(seconds=ex.SIDEREAL_HOUR_UTC_S))
        return cal, night_plan.turned_antennas(cal)['correlator_numbers'], None
    except ex.SubbandRefusal as e:
        wait = isinstance(e, night_plan.NoTableYet) and calibrations.more_to_come(night)
        return None, None, None if wait else str(e)


def cross_talk_wait(lst, date):
    """Why the hour must wait for the record of its night's cross-talk recording (phase1/cross_talk.py), or None."""
    from exopipe.common import exclusions as ex
    from exopipe.phase1 import cross_talk
    from exopipe.phase3.core import calibrations
    fr = _cfg().front
    why = cross_talk.waits(fr.CROSS_TALK_ROOT, calibrations.night_of(ex.lst_hour_starts(lst, date)[0]), fr.CROSS_TALK_UNTIL_H) \
        if fr.CROSS_TALK_ROOT else None
    return why and f'{NO_CROSS_TALK}: {why}'


def cpu_refusal(lst, date):
    """Why Phase 1 on CPUs cannot make the hour, or None: its images of Stokes I and V hold the same antennas, and those that the
    night's own calibration found turned stay out of Stokes V (Gregg 2026-12-29)."""
    cal, turned, why = calibration(lst, date)
    if not cal:
        return why or f'{NO_RECORD} in {_cfg().front.CAL_RECORDS}, so whether antennas were turned is not known'
    return (f"front.PHASE1_ROUTE is cpu, which cannot leave the turned antennas {', '.join(map(str, turned))} (correlator numbers) out "
            'of Stokes V') if turned else None


def external_run(root, lst, date):
    """(run label, None) of the latest Phase 1 run <root>/<lst>/<date>/Run_*, or (None, why there is none)."""
    import glob
    runs = sorted(x for x in glob.glob(os.path.join(root, lst, date, 'Run_*')) if os.path.isdir(x))
    if not runs:
        return None, f'no Phase 1 run {os.path.join(root, lst, date, "Run_*")} (drive add --phase1-root)'
    return os.path.basename(runs[-1]), None


def new_spec(h, rts, subbands, entry, run_label, bp_table, allow, cal_record=None):
    from exopipe.phase1 import engine_settings
    cfg = _cfg()
    fr = cfg.front
    r = _drv()._runner()
    lst, _, date = h['epoch'].partition('_')
    gpu = entry == 'phase1' and fr.PHASE1_ROUTE == 'gpu'
    program, flags = (fr.ENGINE_PROGRAM, fr.ENGINE_FLAGS) if gpu else (fr.PHASE1_PROGRAM, fr.PHASE1_FLAGS)
    plan_flags = list(fr.PLAN_FLAGS)
    if fr.CROSS_TALK_ROOT:
        plan_flags += ['--cross_talk_root', fr.CROSS_TALK_ROOT, '--cross_talk_without_own', fr.CROSS_TALK_WITHOUT_OWN]
    p2_flags = list(fr.PHASE2_FLAGS) + (['--allow_incomplete'] if allow and '--allow_incomplete' not in fr.PHASE2_FLAGS
                                         else [])
    return {'epoch': h['epoch'], 'lst': lst, 'date': date, 'made': _now(), 'entry': entry,
            'route': 'gpu' if gpu else 'cpu',
            'run_label': run_label or 'Run_' + time.strftime('%Y%m%d_%H%M%S', time.gmtime()), 'roots': dict(rts),
            'subbands': list(subbands), 'allow_incomplete': bool(allow),
            'python': fr.PYTHON or sys.executable, 'pkg_root': r._pkg_root(),
            'site_file': os.environ.get('EXOPIPE3_SITE', ''),
            'plan': {'program': list(fr.PLAN_PROGRAM), 'flags': plan_flags} if gpu else None,
            'phase1': ({'program': list(program), 'flags': list(flags), 'bp_table': bp_table, 'cal_record': cal_record,
                        'xy_table': os.path.abspath(fr.XY_TABLE), 'xy_from': 'record' if engine_settings.XY_CURVE_TABLES else 'fixed',
                        'settings': json.loads(json.dumps(fr.PHASE1_SETTINGS))}
                       if entry == 'phase1' else None),
            'wideband': {'program': list(fr.WIDEBAND_PROGRAM), 'flags': list(fr.WIDEBAND_FLAGS)},
            'phase2': {'program': list(fr.PHASE2_PROGRAM), 'flags': p2_flags}}


def start(ps, hours, h):
    """The hour's front end starts (or, after `drive retry`, goes on): its spec is written at the first start, it enters
    state 'front' (a window place of its tier) and its stages are submitted (advance). True when it started or ended (a gate
    refused it); False when it must wait (the reason recorded: no partition, no room for its Phase 1, its last sets)."""
    from exopipe.phase3.core import new_hours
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
        entry = 'wideband' if h.get('phase1_root') else 'phase1'
        run_label, bp, record, no_table = None, h.get('bp_table') or '', None, None
        why = no_room(hours) if entry == 'phase1' else None
        why = why and f'no room for its Phase 1: {why}'
        if h.get('source') == 'raw' and not cfg.front.ENABLED:
            why = OFF
        if entry == 'phase1' and cfg.front.PHASE1_ROUTE == 'gpu':
            h.pop('bp_table', None)
            cal, _, no_table = calibration(lst, date)
            if cal:
                bp, record = cal['record']['table'], cal['path']
            elif not no_table and why != OFF:                   # nothing else is needed from the hours before it: they go on
                why = f'{NO_RECORD} in {cfg.front.CAL_RECORDS}'
            why = why or not no_table and cross_talk_wait(lst, date) or None
        elif entry == 'phase1':
            no_table = table_refusal(lst, date, bp)
        if entry == 'phase1' and not why and new_hours.raw_root(epoch) == cfg.paths.RAW_BUFFER_ROOT:
            why = new_hours.incomplete(epoch)
        if why:
            if h.get('waiting_reason') != why:
                ps.out(f'{epoch} waits: {why}')
                ps.changed.add(epoch)
            h['waiting_reason'] = why
            return False
        rts = dict(roots(), raw=new_hours.set_raw_root(h))
        if entry == 'wideband':
            rts.update(phase1=h['phase1_root'], jupiter=None)           # no Phase 1 runs: no Jupiter copies
            subbands = list(cfg.instrument.ALL_SUBBANDS)
        else:
            subbands = list(cfg.front.SUBBANDS or hour_subbands(cfg.front.PHASE1_ROUTE))
        why, allow = _config_refusal(rts, subbands, lst, date, entry, no_table)
        if not why and entry == 'wideband':
            run_label, why = external_run(rts['phase1'], lst, date)
        if why:
            h['front'] = {'outcome': None, 'started': _now(), 'refused_at_start': True}
            end(ps, h, 'refused', f'front end not started: {why}')
            return True
        spec = new_spec(h, rts, subbands, entry, run_label, bp, allow, record)
        if not ps.dry:
            _wjson(spec_path(epoch), spec)
        f = {'started': _now(), 'entry': entry, 'route': spec['route'], 'run_label': spec['run_label'],
             'subbands': spec['subbands'], 'stages': {}, 'failures': {}, 'counted': {}, 'given_up': {}, 'refused': {},
             'outcome': None, 'reason': None}
        h['front'] = f
    else:
        why = root_refusal(spec['roots'])
        bp = (spec.get('phase1') or {}).get('bp_table')
        if not why and bp and any(
                kind_of(k) == 'phase1' and stage_record(epoch, k).get('status') not in ENDED for k in stage_keys(spec)):
            if not os.path.exists(bp):
                why = f'the bandpass table {bp} of its spec does not exist; put it back' + (
                    '' if on_gpu(spec) else f', or name another with `drive retry --epochs {epoch} --bp-table PATH`')
            elif not on_gpu(spec):
                why = cpu_refusal(spec['lst'], spec['date'])
        if why:
            end(ps, h, 'refused', f'front end not resumed: {why}')
            return True
    h['roots'] = {k: spec['roots'][k] for k in ('phase1', 'phase2')}
    h.update(state='front', waiting_reason=None)
    hours[epoch] = h
    ps.changed.add(epoch)
    rt = spec['roots']
    first = (f'Phase 1 {"on GPUs " if on_gpu(spec) else ""}x {len(spec["subbands"])} subbands '
             f'(bandpass {spec["phase1"]["bp_table"]}'
             + (f', calibration record {spec["phase1"]["cal_record"]}' if spec['phase1'].get('cal_record') else '') + '), '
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
    subs = [x for x in h.get('submissions') or [] if x.get('kind') == 'front' and x.get('step') == key
            and not x.get('superseded')]                        # a job of a spec given up for another table (retry)
    return subs[-1] if subs else None


def _attempt(rec):
    """The name under which the driver counts the failure of the attempt that wrote this stage record"""
    return f'{rec.get("slurm_job")}|{rec.get("started")}'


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
    kind = resource_kind(h['front'], key)
    t = _cfg().front.RESOURCES[kind]['time']
    return (f'; Slurm job {last["jobid"]} timed out at its {t} limit (front.RESOURCES[{kind!r}]); resubmitted with '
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
        elif s == 'waiting':                        # not a failure: its node was busy (gpu_node leaves it alone for a while)
            sub.append((k, f'waited ({rec.get("host")}: {rec.get("reason")})'))
        elif s in ('error', 'interrupted', 'running'):
            what = s if s != 'running' else 'without recording an end (killed)'
            failed(k, _attempt(rec),
                   f'stage {k} ended {what}' + (f': {rec["reason"]}' if rec.get('reason') else ''))
        else:
            sub.append((k, 'first submission'))
    return sub, gone


def _ts(text):
    return _drv()._ts(text)


def _why_sent_away(sb_dir, spec, sb, t0):
    """Why engine_step.py ended with exit 75: the error in this attempt's own record (no turn to load, no free GPU, too little free
    memory, with its numbers); without that record what the exit status means"""
    from exopipe.common import exclusions as ex
    from exopipe.phase1 import engine_step
    lst, date = spec['epoch'].split('_')
    att = (_rjson(os.path.join(sb_dir, ex.ATTEMPT_RECORD), {}) or {}).get('attempt_id')
    run = os.path.join(engine_step.attempts_folder(spec['roots']['phase1'], lst, date, spec['run_label'], sb), str(att), engine_step.RUN_RECORD)
    error = (_rjson(run, {}) or {}).get('error') if att and (_mtime(run) or 0) >= t0 else None
    return f'{_drv()._host()}: {error.split(": ", 1)[-1]}' if error else \
        f'{_drv()._host()} had no free GPU or no turn to load raw data (the job\'s log says which)'


def left_alone(ps):
    """The nodes that sent a job away as busy within the last front.GPU_PAUSE_S"""
    from exopipe.phase3.core import calibrations
    sent = [(h.get('front') or {}).get('waited', {}) for h in ps.hours.values()] + [calibrations.waited()]
    return {host for x in sent for host, t in x.items() if time.time() - _ts(t) < _cfg().front.GPU_PAUSE_S}


def cpu_exclude(ps):
    """(nodes, None): where a stage without a GPU must not run (sbatch --exclude): every node of Slurm outside front.CPU_POOL ('' = none)
    and those left alone (left_alone); or (None, why it must wait)."""
    pool, alone = _cfg().front.CPU_POOL, left_alone(ps)
    if not pool and not alone:
        return [], None
    every = ps.all_nodes()
    if every is None:
        return None, 'sinfo failed'
    use = every & {host for host, _ in gpu_pool(pool)} if pool else every
    if not use - alone:
        return None, (f'{", ".join(sorted(use))} had no room within the last {_cfg().front.GPU_PAUSE_S:.0f} s' if use else
                      f'the site file names no node (NODE_POOLS[{pool!r}])')
    return sorted(every - (use - alone)), None


def gpu_node(ps, pool=None):
    """(host, None): where the next GPU job goes, the node of the pool (front.GPU_POOL unless told otherwise) with the fewest live
    GPU jobs of all hours and calibrations (the first of equals); or (None, why it must wait)."""
    from exopipe.phase3.core import calibrations
    fr, fronts = _cfg().front, [h for h in ps.hours.values() if h.get('front')]
    if ps.gpu_jobs is None:
        ps.gpu_jobs = {}
        for x in calibrations.jobs() + [x for h in fronts for x in h.get('submissions') or [] if x.get('gpu')]:
            if x['jobid'] in ps.live:
                ps.gpu_jobs[x['node']] = ps.gpu_jobs.get(x['node'], 0) + 1
    alone = left_alone(ps)
    why, free = [], []
    for i, (host, most) in enumerate(gpu_pool(pool)):
        n = ps.gpu_jobs.get(host, 0)
        if n >= most:
            why.append(f'{host} has {n} of {most} jobs')
        elif host in alone:
            why.append(f'{host} was busy within the last {fr.GPU_PAUSE_S:.0f} s')
        elif not _drv()._usable(ps, host):
            why.append(f'{host} is {ps.node_state(host)}')
        else:
            free.append((n, i, host))
    if free:
        return min(free)[2], None
    return None, '; '.join(why) or f'the site file names no node (NODE_POOLS[{pool or fr.GPU_POOL!r}])'


def submit_stage(ps, h, spec, key, why):
    """Submit one stage's Slurm job; False when sbatch refused it or no GPU node is free (retried at the next pass, not
    counted). The copy-out runs on Phase 2's node (its /fast run is there): --nodelist the 'p2' record's host. A GPU job
    runs on the node gpu_node names."""
    cfg = _cfg()
    drv = _drv()
    r = drv._runner()
    epoch = h['epoch']
    part = ps.partition_of(h['tier'])
    kind = resource_kind(spec, key)
    res = dict(cfg.front.RESOURCES[kind])
    node, exclude = None, None
    lic = (cfg.front.LICENSES or {}).get(kind, cfg.driver.LICENSES) or None
    wait = drv.license_wait(ps, lic)
    if not wait and kind not in ('engine', 'copyout'):
        exclude, wait = cpu_exclude(ps)
    if wait:
        ps.out(f'  {epoch} front stage {key}: waits: {wait}')
        return False
    if kind == 'engine':
        node, busy = gpu_node(ps)
        if not node:
            ps.out(f'  {epoch} front stage {key}: waits for a GPU node: {busy}')
            return False
    if kind == 'copyout':
        node = stage_record(epoch, 'p2').get('host')
        if not node:
            ps.out(f'  {epoch} front stage {key}: the p2 record names no host; not submitted')
            return False
    argv = [sys.executable, '-m', 'exopipe.phase3', 'drive', 'front-stage', epoch, key, '--cores', 'none',
            '--set', f'runner.JOBS_ROOT={r.jobs_root()}'] + list(ps.forward)
    cmd = drv.shell_command(spec['pkg_root'], spec.get('site_file'), argv, cpus=res['cpus'])
    kw = dict(name=job_name(epoch, key), partition=part, time_limit=res['time'], mem=res['mem'], cpus=res['cpus'],
              output=log_path(epoch, key), chdir=spec['pkg_root'], nodelist=node, exclude=exclude, dependency='singleton',
              licenses=drv.slurm_licenses(lic))
    ps.act(f'SUBMIT {epoch} front stage {key} ({kind}; partition {part}' + (f'; node {node}' if node else '')
           + (f'; licenses {lic}' if lic else '') + f'): {why}')
    if ps.dry:
        if kind == 'engine':
            ps.gpu_jobs[node] = ps.gpu_jobs.get(node, 0) + 1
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
                             'partition': part, 'node': node, 'licenses': lic, 'acct': None})
    ps.submitted.add(jid)
    if kind == 'engine':
        h['submissions'][-1]['gpu'] = True
        ps.gpu_jobs[node] = ps.gpu_jobs.get(node, 0) + 1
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
    _leave_node(ps, h, recs, live)
    if not ps.dry:
        f['stages'] = {k: recs[k].get('status') for k in keys if recs[k]}
        for x in h['submissions']:                  # the nodes that sent a job away as busy, and when (left_alone)
            rec = recs.get(x.get('step')) or {}
            if rec.get('status') == 'waiting' and str(rec.get('slurm_job')) == str(x['jobid']):
                waited, node = f.setdefault('waited', {}), x['node'] or rec['host']
                waited[node] = max(waited.get(node, ''), rec['finished'])
                ps.changed.add(epoch)
                sent = f.setdefault('sent_away', {}).setdefault(x['step'], [])
                if x['jobid'] not in sent:
                    sent.append(x['jobid'])
                    if len(sent) % _cfg().front.WAITS_ALARM == 0:
                        ps.out(f'ALARM {epoch}: {x["step"]} was sent away {len(sent)} times in a row, last by {node}: {rec.get("reason")}')
        for k in [k for k in f.get('sent_away', {}) if (recs.get(k) or {}).get('status') in ENDED + ('error', 'interrupted')]:
            del f['sent_away'][k]                   # it ran: counted again from the start
    if 'plan' in keys and not _one(ps, h, spec, recs, live, 'plan'):
        return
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
    if all(_one(ps, h, spec, recs, live, key) for key in ('wb', 'p2', 'p2out')):
        done(ps, h, recs['p2out'])


def _leave_node(ps, h, recs, live):
    """GPU jobs that are pending on a node that Slurm cannot use would wait there for ever: they are cancelled, and _plan submits them
    again, to another node (gpu_node), without counting a failure. (A copy-out waits: Phase 2's run lies on that node.)"""
    for k, jobs in list(live.items()):
        last = _last_submission(h, k) or {}
        node, ids = last.get('node'), [jid for jid, _, _ in jobs]
        if not last.get('gpu') or any(state != 'PENDING' for _, state, _ in jobs) or _drv()._usable(ps, node):
            continue
        _drv()._cancel(ps, h, ids, f'{k} is pending on {node}, which Slurm reports {ps.node_state(node)}')
        if not ps.dry:
            del live[k]
            if str(recs[k].get('slurm_job')) in ids:         # it had run there and was requeued: that was no failure either
                h['front']['counted'][k] = _attempt(recs[k])


def _one(ps, h, spec, recs, live, key):
    """One pass for a stage on which every later one waits: True when it is done; else it is submitted when its turn has come, or
    the hour ends with it."""
    rec = recs[key]
    if rec.get('status') == 'done':
        return True
    if rec.get('status') == 'refused':
        end(ps, h, 'refused', f'the {kind_of(key)} step refused the hour: {rec.get("reason")}')
        return False
    sub, gone = _plan(ps, h, recs, live, [key])
    if not gone:
        _submit_all(ps, h, spec, sub)
    elif not live:
        end(ps, h, 'failed', f'{kind_of(key)} given up: {h["front"]["given_up"].get(key, "retries used")}')
    return False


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
    if h.get('source') == 'raw' and f.get('refused'):
        until = f' (until {h["raw_until"]})' if h.get('raw_until') else ''
        ps.out(f'ALARM new hour {h["epoch"]} goes on without {len(f["refused"])} of its {len(f["subbands"])} subbands; `drive retry` runs them '
               f'again while their raw data are there{until}: now, if the hour waits for its LST\'s new co-adds or its 10-second cubes, '
               f'else once it has finished: '
               + '; '.join(f'{sb}: {why}' for sb, why in sorted(f['refused'].items())))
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
    if h.get('source') == 'raw':
        ps.out(f'ALARM new hour {h["epoch"]} {outcome}: {why}')
    ps.changed.add(h['epoch'])
    drv.finish(ps, h, why)


def raw_gone(epoch, spec):
    """Does the hour's Phase 1 read from the recorders' folder, and are its raw data deleted there?"""
    from exopipe.phase3.core import new_hours
    root = _cfg().paths.RAW_BUFFER_ROOT
    return spec['roots'].get('raw') == root and new_hours.raw_root(epoch) != root


def stay_refused(ps, epoch, spec):
    """The refused subband stages that `drive retry` leaves as they are, since their raw data are gone; says so"""
    keys = [k for k in stage_keys(spec) if kind_of(k) == 'phase1' and stage_record(epoch, k).get('status') == 'refused']
    if not keys or not raw_gone(epoch, spec):
        return []
    ps.out(f'{epoch}: {", ".join(keys)} stay refused: the raw data in {spec["roots"]["raw"]} are deleted')
    return keys


def lost_subbands(ps, h):
    """The refused subbands of a new hour whose chain has ended or stands still, which `drive retry` runs again: none once their
    raw data are gone."""
    spec = _rjson(spec_path(h['epoch'])) if h.get('source') == 'raw' else None
    if not spec or stay_refused(ps, h['epoch'], spec):
        return []
    return [sb for sb in spec['subbands'] if stage_record(h['epoch'], f'p1.{sb}').get('status') == 'refused']


def retry(ps, hours, h, bp_table=None):
    """`drive retry` of an hour that has no runner job (it ended before its Phase 3 chain started; or driver.retry_hour took the job
    from it, since refused subbands run again): every front stage not done runs
    again (on the GPU route the plan too when a subband does), and every later stage when a subband, the wideband step or Phase 2
    runs again; a copy-out not done runs Phase 2 again too (its /fast run may be gone); its failure counts are reset. An hour
    refused before its spec was written starts afresh, with bp_table (`drive retry --bp-table`) as its bandpass table when given.
    So does an hour whose spec names another
    table (GPU route: another calibration record than the one that counts now), while Phase 1 made nothing with that one: its old
    records are renamed, never read again. With a subband done, or an image in its Phase 1 run, an hour of the CPU route is not retried
    with another table, and one of the GPU route goes on with its own (one hour never mixes two tables). Back to waiting."""
    drv = _drv()
    epoch = h['epoch']
    f = h.get('front') or {}
    spec = _rjson(spec_path(epoch)) if f else None
    again = []
    old = ((spec or {}).get('phase1') or {}).get('bp_table')
    gpu = bool(old) and on_gpu(spec)
    if gpu:
        bp_table = None                                         # the record of the night names it
        cal = calibration(spec['lst'], spec['date'])[0]
        another = not cal or cal['path'] != spec['phase1']['cal_record']
    else:
        another = bp_table and old and bp_table != old
    if another:
        from exopipe.common import exclusions
        run = phase1_run_dir(spec)
        made = [sb for sb in spec['subbands'] if stage_record(epoch, f'p1.{sb}').get('status') == 'done'
                or exclusions.phase1_has_images(os.path.join(run, sb))]
        if made and not gpu:
            ps.out(f'{epoch}: not retried with --bp-table {bp_table}: {len(made)} of {len(spec["subbands"])} subbands of its '
                   f'Phase 1 run {run} are done or hold images, made with the bandpass table {old}; `drive retry --epochs '
                   f'{epoch}` without --bp-table goes on with that one')
            return
        if not made:
            aside = f'{hour_dir(epoch)}.superseded_{time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())}'
            ps.act(f'{epoch}: Phase 1 made nothing with the bandpass table {old}; its spec and stage records are kept in {aside}')
            if not ps.dry:
                os.rename(hour_dir(epoch), aside)
            spec = None
    if spec:
        keys = stage_keys(spec)
        recs = {k: stage_record(epoch, k) for k in keys}
        if spec.get('entry', 'phase1') == 'phase1' and not any(kind_of(k) == 'phase1' and recs[k].get('status') == 'done' for k in keys):
            from exopipe.phase3.core import new_hours
            root = new_hours.set_raw_root(h)
            if root != spec['roots'].get('raw'):
                ps.act(f'{epoch}: no subband is done, and its raw data are now looked for in {root} (before: {spec["roots"].get("raw")})')
                spec['roots']['raw'] = root
                if not ps.dry:
                    _wjson(spec_path(epoch), spec)
        stay = stay_refused(ps, epoch, spec)
        again = [k for k in keys if recs[k].get('status') != 'done' and k not in stay]
        if any(kind_of(k) == 'phase1' for k in again) and not raw_gone(epoch, spec):
            again += ['plan']                               # what it refused or left out may be possible now
        if any(kind_of(k) == 'phase1' for k in again) or 'wb' in again:
            again = list(dict.fromkeys(again + ['wb', 'p2', 'p2out']))
        elif 'p2' in again or 'p2out' in again:
            again = list(dict.fromkeys(again + ['p2', 'p2out']))
        again = [k for k in keys if k in again]
    if bp_table and h.get('phase1_root'):
        ps.out(f'{epoch}: --bp-table {bp_table} does not apply: it enters at the wideband step (--phase1-root)')
    elif bp_table:
        h['bp_table'] = bp_table
    ps.act(f'RETRY {epoch}: {"ended " + h["outcome"] if h.get("outcome") else "not ended"}{"" if h.get("jobs_previous") else " before its Phase 3 chain"}; '
           + (f'front stages {", ".join(again)} run again' if again else
              ('its front end starts afresh' + (f' with the bandpass table {h["bp_table"]}' if h.get('bp_table') else '')
               if f and f.get('outcome') != 'done' else 'its Phase 3 chain starts')))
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
        for x in h.get('submissions') or []:       # the old spec's jobs are not attempts of the new one (_last_submission)
            if x.get('kind') == 'front':
                x['superseded'] = True
    elif f and (again or f.get('outcome') != 'done'):
        f.update(failures={}, counted={}, given_up={}, outcome=None, reason=None)
        f['stages'] = {k: s for k, s in (f.get('stages') or {}).items() if k not in again}
    h.pop('late_alarm', None)
    h.update(state='waiting', failures={}, fin_failures=0, outcome=None, booking={}, waiting_reason=None,
             why_next='retry requested (drive retry)')
    drv._note(h, 'retry requested')
    hours[epoch] = h
    drv._wjson(drv.hour_path(epoch), h)
    if os.path.exists(drv.hour_path(epoch, finished=True)):      # not there for an hour that waited for its 10-second cubes
        os.unlink(drv.hour_path(epoch, finished=True))


def status_text(h, live=None):
    """One status fragment of the hour's front end ('' when it has none)."""
    f = h.get('front')
    if not f:
        return ''
    st = f.get('stages') or {}
    p1 = [v for k, v in st.items() if k.startswith('p1.')]
    n = len(f.get('subbands') or [])
    txt = (f' front {f.get("outcome") or "open"}: ' + (f'plan {st.get("plan") or "-"}; ' if on_gpu(f) else '')
           + (f'Phase 1 {sum(1 for v in p1 if v == "done")}/{n} done, '
                                                      f'{sum(1 for v in p1 if v == "refused")} refused'
                                                      if f.get('entry', 'phase1') == 'phase1' else 'from the wideband step')
           + f'; wideband {st.get("wb") or "-"}; Phase 2 {st.get("p2") or "-"}; copy-out {st.get("p2out") or "-"}')
    if f.get('reason'):
        txt += f' ({f["reason"]})'
    pre = f'{_cfg().driver.JOB_PREFIX}{h["epoch"]}.'
    mine = sorted((v['name'][len(pre):], jid, v['state']) for jid, v in (live or {}).items()
                  if v['name'].startswith(pre) and (v['name'][len(pre):] in ('plan', 'wb', 'p2', 'p2out')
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
    from exopipe.common.imaged_subbands import IMAGED_ONLY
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
    if kind == 'plan':
        p1, attempt = spec['phase1'], int(stage_record(spec['epoch'], key).get('attempt', 0)) + 1
        out = os.path.join(hour_dir(spec['epoch']), 'plan', str(attempt))
        night = os.path.join(out, lst, date, spec['run_label'], 'night_plan.json')
        argv += ['--date', date, '--lst', lst, '--run_label', spec['run_label'], '--cal_record', p1['cal_record'], '--xy_table',
                 p1['xy_table'], '--xy_from', p1.get('xy_from', 'fixed'), '--out', out, '--work_root', _cfg().front.ENGINE_WORK_ROOT,
                 '--subbands'] + list(spec['subbands']) + list(spec['plan']['flags'])

        def check(rc):
            if rc == os.EX_TEMPFAIL:
                said = (_rjson(os.path.join(os.path.dirname(night), 'waiting.json'), {}) or {}).get('reason')
                return 'waiting', said or f'exit {rc}: the raw data cannot be read', {}
            if rc not in (0, ex.REFUSED_EXIT_CODE):
                return 'error', f'exit {rc}', {}
            rec = _rjson(night, {}) or {}
            rows, xy = rec.get('subbands') or {}, rec.get('xy_calibration') or {}
            planned = sorted(sb for sb, r in rows.items() if r.get('status') == 'planned')
            if set(rows) != set(spec['subbands']) or bool(planned) != (rc == 0):
                return 'error', (f'exit {rc}, but {night} plans {planned or "nothing"} and names '
                                 f'{sorted(rows) or "no subband"} (the hour has {sorted(spec["subbands"])})'), {}
            left = {}
            for sb, r in sorted(rows.items()):
                if r.get('status') != 'planned':
                    left.setdefault(f'{r.get("status")}: {r.get("reason")}', []).append(sb)
            why = '; '.join(f'{", ".join(sbs)} {text}' for text, sbs in left.items())
            if planned and xy.get('switched_on') and xy.get('curve') == 'fixed':
                why += ('; ' if why else '') + f'fixed X-Y table, no leakage correction: {xy.get("reason")}'
            other = {}
            for sb in planned:
                if rows[sb].get('cross_talk'):
                    other.setdefault(rows[sb]['cross_talk'], []).append(sb)
            if other:
                why += ('; ' if why else '') + 'cross-talk files not of this night: ' + ', '.join(
                    f'{n} for {" ".join(sbs)}' for n, sbs in sorted(other.items()))
            return ('done' if planned else 'refused'), why or None, {'night': night, 'planned': planned}
        return argv, env, check
    if kind == 'phase1':
        sb = key[3:]
        p1 = spec['phase1']
        sb_dir = os.path.join(run_dir, sb)
        if on_gpu(spec):
            fr = _cfg().front
            argv += ['--night', stage_record(spec['epoch'], 'plan')['night'], '--subband', sb, '--out', spec['roots']['phase1'],
                     '--work_root', fr.ENGINE_WORK_ROOT, '--gpu_wait_s', str(fr.GPU_WAIT_S)] + list(p1['flags'])
        else:
            argv += ['--subband', sb, '--lst_label', lst, '--hour_date', date, '--run_label', spec['run_label'],
                     '--bp_table', p1['bp_table'], '--xy_table', p1['xy_table']] + list(p1['flags'])
            log_dir = os.path.join(sb_dir, 'logs')
            os.makedirs(log_dir, exist_ok=True)
            env['CASA_USE_NO_LOCKING'] = '1'                                    # as pipeline_controller's worker wrap
            env['CASALOGFILE'] = os.path.join(log_dir, 'casa_pipeline_init.log')
        prev = stage_record(spec['epoch'], key)              # the job's record is written after this: the previous attempt's
        attempt = int(prev.get('attempt', 0)) + 1 - _not_counted(prev)      # the attempt since the last drive retry
        last = int(_cfg().driver.RETRY) + 1

        def check(rc):
            if rc == os.EX_TEMPFAIL and on_gpu(spec):
                return 'waiting', _why_sent_away(sb_dir, spec, sb, t0), {}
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
                members = [sb for sb in done_sbs if sb not in IMAGED_ONLY]
                if members:
                    return 'error', (f'exit 3 (every member refused) but subband(s) {", ".join(members)} are done'), {}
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
            rows = [(r + ['', ''])[:3] for r in _csv_rows(recs['wideband_not_formed.csv']) or ()]
            shared, shared_rows = _slot_collisions(run_dir, rows)
            rows = [r for r in rows if tuple(r) not in shared_rows]
            products = [f'{b} {product}' for b, product, _ in rows if b not in may and _recipe_refused(run_dir, b, product)]
            extra = sorted({b for b, product, _ in rows if b not in may and f'{b} {product}' not in products})
            products += [p for b, p in shared if b not in may]
            if extra:
                return 'error', (f'exit 0 but QA/wideband_not_formed.csv names {extra} not formed, though none of their '
                                 f'members was refused' + (' or missing' if allow else '')), {}
            return 'done', None, {'run_dir': run_dir, 'bands_not_formed': sorted({b for b, *_ in rows if b in may}),
                                  'products_not_formed': products}
        return argv, env, check
    env.update(_cfg().front.PHASE2_ENV)
    label = 'Science_' + time.strftime('%Y%m%d_%H%M%S', time.gmtime())
    argv += ['--lst', lst, '--date', date, '--run_label', label, '--defer_email'] + list(spec['phase2']['flags'])
    also = [sb for sb in spec['subbands'] if sb in IMAGED_ONLY]
    if also:                                                 # no Master, so no Phase 3 photometry: Phase 2 measures the targets
        ph, lists = _cfg().photometry, _cfg().paths.CLV15_ROOT
        argv += ['--imaged_only'] + also + ['--targets'] + [os.path.join(lists, ph.SAMPLE_FILES[s]) for s in ph.SAMPLES_CUT]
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
        lost = [sb for sb in also if os.path.isdir(os.path.join(p2_dir, sb))
                and not os.path.exists(os.path.join(p2_dir, sb, f'photometry_{sb}.csv'))]
        return 'done', (f'no photometry of {", ".join(lost)}: see the log' if lost else None), out
    return argv, env, check


def _csv_rows(path):
    """The rows of a night record that name something (header line skipped); None when unreadable."""
    import csv
    try:
        with open(path, newline='') as f:
            return [r for r in list(csv.reader(f))[1:] if r and r[0]]
    except OSError:
        return None


def _csv_subbands(path):
    """Sorted first-column values (subbands, or bands) of a night record; None when unreadable."""
    rows = _csv_rows(path)
    return rows if rows is None else sorted(r[0] for r in rows)


def _recipe_refused(run_dir, band, product):
    """Can the band's product ('I deep NoTaper Robust-0') not be formed because the imager's recipe refused that image of a member, by
    the records of the engine gate? Such a subband is done: its other images are good."""
    from exopipe.common import exclusions as ex
    name = product.replace(' deep ', ' Deep ').replace(' ', '-')

    def has(sb):
        return name not in ((_rjson(os.path.join(run_dir, sb, ex.COMPLETED_RECORD), {}) or {}).get('recipe_refused') or {})
    return bool(ex.wideband_gaps(band, [sb for sb in ex.wideband_members(band) if has(sb)]))


def _slot_collisions(run_dir, rows):
    """([(band, line)], {row}): the rows (band, product, reason) of wideband_not_formed.csv that the 10-minute slots explain. The imager
    splits the sets an hour has into six equal intervals, so in an hour short by some minutes two images of a subband can lie in one
    slot of the LST hour; exclusions.slots_of_paths then admits neither, and the band has no image of that slot. Counted: such an
    image, and the slot t<k> that lacks exactly members with such images in that very product. Every other reason (no time in the
    name, an image outside the hour, a member without the image) stays an error of the step."""
    import re
    images, slots, by = [], [], {}
    for r in rows:
        m = re.match(r'(.+): in no 10-minute slot, not stacked: slot collision: ', r[2])
        if m:
            images.append(r)
            by.setdefault((r[0], m.group(1)), set()).add(os.path.relpath(r[1], run_dir).split(os.sep)[0])
    for r in rows:
        m = re.match(r'(.+) t\d{4}$', r[1])
        gaps = re.search(r'image from member\(s\) (.+)$', r[2])
        if m and gaps and set(gaps.group(1).split()) <= by.get((r[0], m.group(1)), set()):
            slots.append(r)
    lines = [(b, f'{b} {product}: two images in one 10-minute slot, none admitted ({" ".join(sorted(sbs))})')
             for (b, product), sbs in sorted(by.items())] + [(r[0], f'{r[0]} {r[1]}') for r in slots]
    return lines, {tuple(r) for r in images + slots}


def _prerequisite(spec, key):
    """Why the stage must not run yet (the driver submits it only when it may), or None."""
    keys = stage_keys(spec)
    st = {k: stage_record(spec['epoch'], k).get('status') for k in keys}
    p1 = [k for k in keys if kind_of(k) == 'phase1']
    if key in p1 and st.get('plan', 'done') != 'done':
        return f'the plan of the hour is {st["plan"] or "not made"}'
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


def _ask_node(cmd):
    return subprocess.run(cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True,
                          timeout=_cfg().front.RECORDER_ASK_S)


def has_recorder():
    """Does a data recorder run on this node: does it hold cores (runner.FREE_CORES_CMD)? Unreadable means yes."""
    from exopipe.phase3.core.env import parse_cores
    free = _ask_node(_cfg().runner.FREE_CORES_CMD)
    return not (free.returncode == 0 and set(range(os.cpu_count())) <= parse_cores(free.stdout))


def recorder_busy():
    """(must wait, why): may heavy work start on this node now? On a node with a data recorder front.RECORDER_IDLE_CMD decides:
    exit 0 yes, 1 not now, any other status raises. A test that does not answer in time (a heavily loaded node) means: wait."""
    try:
        if not has_recorder():
            return False, None
        r = _ask_node(_cfg().front.RECORDER_IDLE_CMD)
    except subprocess.TimeoutExpired as e:
        return True, f'no answer within {e.timeout:g} s from {e.cmd}'
    said = (r.stdout or r.stderr).strip()[-300:]
    if r.returncode not in (0, 1):
        raise RuntimeError(f'front.RECORDER_IDLE_CMD ended with status {r.returncode}: {said}')
    return r.returncode == 1, said


def no_work_room(spec, kind):
    """Why the node's own disk has no room for the files that a stage writes while it runs (front.WORK_BYTES), or None"""
    from exopipe.phase3.core import space
    fr = _cfg().front
    need = (fr.WORK_BYTES or {}).get(kind)
    if not need:
        return None
    ok, text, _, codes = space.local(fr.ENGINE_WORK_ROOT if kind == 'engine' else spec['roots']['phase2_work'],
                                     types.SimpleNamespace(LOCAL_MIN_FREE_BYTES=fr.WORK_FLOOR_BYTES), need_bytes=need)
    return None if ok else space.refusal_text(text, codes)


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


def _not_counted(prev):
    """How many attempts of the stage do not count when it judges a refusal of kind 'error': those before the last `drive retry`
    (retry_base), and the last one if Slurm itself ended this job and started it again (preempted, or its node failed)"""
    requeued = prev.get('status') in ('running', 'interrupted') and prev.get('slurm_job') and prev['slurm_job'] == os.environ.get('SLURM_JOB_ID')
    return int(prev.get('retry_base', 0)) + bool(requeued)


def run_stage(epoch, key):
    """The body of a front stage's Slurm job: run the stage's program and record its outcome, judged on its content
    (module docstring). Exit 0 done, 2 refused, 75 waiting, 143 interrupted, 1 otherwise. Requeue-safe: a stage its record shows
    done or refused is not run again."""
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
    if _not_counted(prev):
        entry['retry_base'] = _not_counted(prev)

    def close(status, rc, reason, extra=None):
        entry.update(status=status, rc=rc, finished=_now())
        if status == 'waiting':
            entry['attempt'] -= 1                       # no attempt: nothing was tried
        if reason:
            entry['reason'] = reason
        entry.update(extra or {})
        _wjson(path, entry)
        print(f'===== {_now()} {tag}: {status} (exit {rc})' + (f' - {reason}' if reason else ''), flush=True)
        return {'done': 0, 'refused': 2, 'waiting': os.EX_TEMPFAIL, 'interrupted': 143}.get(status, 1)

    why = _prerequisite(spec, key)
    if why:
        return close('error', None, f'not run: {why}')
    kind = resource_kind(spec, key)
    why = no_work_room(spec, kind)
    if why:
        return close('waiting', None, f'no room for its files on this node: {why}')
    if kind == 'engine':                            # before the cores: a node that does not answer is a wait, not a failure
        try:
            wait, said = recorder_busy()
        except Exception as e:                      # noqa: BLE001 - recorded, not lost
            return close('error', None, f'the recorder test failed: {type(e).__name__}: {e}')
        if wait:
            return close('waiting', None, f'heavy work must wait on this recording node: {said}')
    cores, why = drv.stage_cores()
    if cores is None:
        return close('error', None, f'placement: {why}')
    from exopipe.phase3.core.env import parse_cores
    least = (_cfg().front.MIN_CORES or {}).get(kind, 1)
    if len(parse_cores(cores)) < least:
        return close('waiting', None, f'the job may use the cores {cores} (the others are the data recorder\'s) and needs {least} '
                                      '(front.MIN_CORES)')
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
