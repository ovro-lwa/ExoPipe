"""The per-hour front end of the driver (`exopipe3 drive`, core/driver.py): v2 Phase 1 for each subband, then the wideband
step, then Phase 2 with --defer_email, before the hour's Phase 3 chain.

WHICH HOURS. An hour added (`drive add`, `drive tick --epochs`) while front.ENABLED is True runs the front end, decided at its
first start and kept in its record (h['front']); an hour found by discovery never does (its Phase 2 has ended).

THE ROOTS (one rule, roots(), over config/shared.py paths): Phase 1 writes under the Phase 1 write root, Phase 2 reads Phase 1
there and writes under the Phase 2 write root, and the driver's discovery reads that same root - the production roots
(paths.PHASE1_ROOT, PHASE2_ROOT) after the cutover (paths.PRODUCTION_WRITES), the test roots (PHASE1_TEST_ROOT,
PHASE2_TEST_ROOT) in the refactor window. Phase 1 reads its raw input under paths.RAW_ROOT. The roots are resolved once, at the
hour's first start, written into its spec and passed to every program of the hour in the environment (exopipe/common/
phase_roots: PHASE1_ROOT_ENV, PHASE2_ROOT_ENV, RAW_ROOT_ENV); the hour's Phase 3 chain then reads them as its paths.PHASE1_ROOT /
PHASE2_ROOT (chain_forward). In the refactor window a test root that holds or lies under a production root is refused.

THE STAGES. One per subband of front.SUBBANDS ('p1.<subband>'), then 'wb' (post_process_science.py over the hour's Phase 1
run), then 'p2' (phase2_controller.py --defer_email). Each is one Slurm job <driver.JOB_PREFIX><epoch>.<stage> running
`exopipe3 drive front-stage <epoch> <stage>` (run_stage) under driver.SRUN, on a node Slurm chooses in the hour's partition
(singleton; no node is pinned: a subband's work stays on its own job's node, process_subband --mode hour running setup, peel
and image in that one job). The subband jobs are submitted at once; 'wb' once every subband stage ended done or refused; 'p2'
once 'wb' is done. The stage record <driver root>/front/<epoch>/<stage>.json (status, rc, started, finished, attempt, host,
Slurm job, argv, reason) is written only by the stage's job; the spec <driver root>/front/<epoch>/spec.json (roots, run label,
programs, flags) by the driver before any job.

OUTCOMES (run_stage: the stage's CONTENT decides with its exit code):
  Phase 1 subband: 'done' when the exit is 0 and the archive subband directory <PHASE1 root>/<LST>/<date>/<run>/<subband>
    holds a COMPLETED.json of this job whose attempt id is that of its ATTEMPT.json; 'refused' when the exit is
    exclusions.REFUSED_EXIT_CODE (3) and the directory holds a REFUSED.json of this job (exclusions.phase1_refusal gives the
    reason recorded); anything else is an error. (Phase 1's exit 3 is a refusal, never the runner's 'no-input'.)
  wideband: 'done' when the exit is 0, its night records QA/refused_subbands.csv and QA/missing_subbands.csv were written by
    this job, and refused_subbands.csv names exactly the subbands whose stages were refused; 'refused' on exit 3 (every member
    refused: post_process_science.stop_if_every_subband_refused); else an error.
  Phase 2: 'done' when the exit is 0 and its run <PHASE2 root>/<LST>/<date>/<label> holds QA/email_deferred.json naming this
    hour, written by this job, and that run is the hour's latest Science_* (the one discovery and Phase 3 read); else an error.

EACH PASS (advance, an hour in state 'front'): a stage with no record (or requeued) and no live job is submitted when its
turn has come; a stage whose job ended without done or refused (error, interrupted, or a 'running' record with no live job:
killed) is resubmitted, one failure counted per ended attempt; after driver.RETRY failures it is given up, and once no stage
job of the hour is live the hour ends 'failed'. A stage whose job never started (cancelled or lost while pending) is
resubmitted without counting. Every subband stage refused: the hour ends 'refused' (the wideband step and Phase 2 never run).
A refused wideband step ends the hour 'refused'. Phase 2 done: the front end is done, and the hour goes back to 'waiting'
with its Phase 2 run (phase2_run) to start its Phase 3 chain as every hour does (booking, window). An hour that ends in its
front end has no runner job and no chain record, so no closing job (the hour's email is a closing step of the chain); it
finishes with its outcome and the reasons in its record (`drive status --all`). `drive retry` runs again every stage not
done, and every later stage when a subband or the wideband step runs again (the runner's retry rule).
"""
import json
import os
import shlex
import signal
import subprocess
import sys
import time

KINDS = ('phase1', 'wideband', 'phase2')
ENDED = ('done', 'refused')
SPEC = 'spec.json'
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
    """The hour's stages in order: the subband stages, then 'wb', then 'p2'."""
    return [f'p1.{sb}' for sb in spec['subbands']] + ['wb', 'p2']


def kind_of(key):
    return 'phase1' if key.startswith('p1.') else ('wideband' if key == 'wb' else 'phase2')


def phase1_run_dir(spec):
    return os.path.join(spec['roots']['phase1'], spec['lst'], spec['date'], spec['run_label'])


def roots():
    """{'phase1', 'phase2', 'raw'}: the roots of a new front-end hour and of discovery - THE ROOT RULE, its only place:
    paths.PHASE1_ROOT / PHASE2_ROOT when paths.PRODUCTION_WRITES (after the cutover), else paths.PHASE1_TEST_ROOT /
    PHASE2_TEST_ROOT (the refactor window); the raw root paths.RAW_ROOT either way. (Not a config.Derived key: a derived key
    must change with each of its inputs, and the root not selected does not change it.)"""
    p = _cfg().paths
    prod = bool(p.PRODUCTION_WRITES)
    return {'phase1': p.PHASE1_ROOT if prod else p.PHASE1_TEST_ROOT, 'phase2': p.PHASE2_ROOT if prod else p.PHASE2_TEST_ROOT,
            'raw': p.RAW_ROOT}


def root_refusal(rts):
    """Why the roots must not be written, or None: in the refactor window (paths.PRODUCTION_WRITES False) a Phase 1 or
    Phase 2 root that holds or lies under paths.PHASE1_ROOT, paths.PHASE2_ROOT or a paths.PRODUCTION_ROOTS entry."""
    p = _cfg().paths
    if p.PRODUCTION_WRITES:
        return None
    prod = [p.PHASE1_ROOT, p.PHASE2_ROOT] + list(p.PRODUCTION_ROOTS)
    for name in ('phase1', 'phase2'):
        for r in prod:
            if _under(rts[name], r) or _under(r, rts[name]):
                return (f'refactor window (paths.PRODUCTION_WRITES False): the {name} root {rts[name]} is or overlaps the '
                        f'production root {r} (paths.{name.upper()}_TEST_ROOT must be a test root)')
    return None


# ---------------------------------------------------------------------------------------------------------------------
# the driver's side
# ---------------------------------------------------------------------------------------------------------------------

def wanted(h):
    """Does the hour run (or go on with) its front end before its Phase 3 chain? Decided at its first start (front.ENABLED,
    an hour not found by discovery) and kept in its record."""
    f = h.get('front')
    if f is not None:
        return f.get('outcome') != 'done'
    return bool(_cfg().front.ENABLED) and not h.get('job') and h.get('source') != 'discovered'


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


def _config_refusal(rts, subbands):
    """Why a new front-end hour cannot start (a gate of the configuration), or None."""
    cfg = _cfg()
    why = root_refusal(rts)
    if why:
        return why
    unknown = [sb for sb in subbands if sb not in cfg.instrument.ALL_SUBBANDS]
    if not subbands or unknown:
        return f'front.SUBBANDS: {unknown or "none"} not among instrument.ALL_SUBBANDS'
    for key in ('BP_TABLE', 'XY_TABLE'):
        v = getattr(cfg.front, key)
        if not v:
            return (f'front.{key} is not set: Phase 1 needs --bp_table and --xy_table (pipeline_controller.pre_flight_audit); '
                    f'which calibration tables a night uses is not settled')
        if not os.path.exists(v):
            return f'front.{key} = {v} does not exist'
    return None


def new_spec(h, rts):
    cfg = _cfg()
    r = _drv()._runner()
    lst, _, date = h['epoch'].partition('_')
    return {'epoch': h['epoch'], 'lst': lst, 'date': date, 'made': _now(),
            'run_label': 'Run_' + time.strftime('%Y%m%d_%H%M%S', time.gmtime()), 'roots': dict(rts),
            'subbands': list(cfg.front.SUBBANDS or cfg.instrument.ALL_SUBBANDS),
            'python': cfg.front.PYTHON or sys.executable, 'pkg_root': r._pkg_root(),
            'site_file': os.environ.get('EXOPIPE3_SITE', ''),
            'phase1': {'program': list(cfg.front.PHASE1_PROGRAM), 'flags': list(cfg.front.PHASE1_FLAGS),
                       'bp_table': os.path.abspath(cfg.front.BP_TABLE), 'xy_table': os.path.abspath(cfg.front.XY_TABLE)},
            'wideband': {'program': list(cfg.front.WIDEBAND_PROGRAM), 'flags': list(cfg.front.WIDEBAND_FLAGS)},
            'phase2': {'program': list(cfg.front.PHASE2_PROGRAM), 'flags': list(cfg.front.PHASE2_FLAGS)}}


def start(ps, hours, h):
    """The hour's front end starts (or, after `drive retry`, goes on): its spec is written at the first start, it enters
    state 'front' (a window place of its tier) and its stages are submitted (advance). True when it started or ended (a gate
    of the configuration refused it); False when it must wait (the reason recorded)."""
    drv = _drv()
    epoch = h['epoch']
    part = ps.partition_of(h['tier'])
    if not part:
        h['waiting_reason'] = f'no Slurm partition for tier {h["tier"]} (driver.PARTITIONS; --partition)'
        return False
    f = h.get('front')
    spec = _rjson(spec_path(epoch)) if f else None
    if spec is None:
        rts = roots()
        subbands = list(_cfg().front.SUBBANDS or _cfg().instrument.ALL_SUBBANDS)
        why = _config_refusal(rts, subbands)
        if why:
            h['front'] = {'outcome': None, 'started': _now(), 'refused_at_start': True}
            end(ps, h, 'refused', f'front end not started: {why}')
            return True
        spec = new_spec(h, rts)
        if not ps.dry:
            _wjson(spec_path(epoch), spec)
        f = {'started': _now(), 'run_label': spec['run_label'], 'subbands': spec['subbands'], 'stages': {},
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
    ps.act(f'FRONT {epoch} ({h["tier"]}): Phase 1 x {len(spec["subbands"])} subbands, wideband, Phase 2 --defer_email; '
           f'run {spec["run_label"]}; Phase 1 root {spec["roots"]["phase1"]}, Phase 2 root {spec["roots"]["phase2"]}, raw '
           f'{spec["roots"]["raw"]}')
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


def _plan(ps, h, recs, live, keys):
    """(to submit [(stage, why)], given up [stage]) among ``keys``: the driver's resubmission rule for the front stages."""
    f = h['front']
    rtry = int(_cfg().driver.RETRY)
    sub, gone = [], []
    for k in keys:
        rec = recs.get(k) or {}
        s = rec.get('status')
        if s in ENDED or live.get(k):
            continue
        if k in f.get('given_up', {}):
            gone.append(k)
            continue
        if s in ('error', 'interrupted', 'running'):
            attempt = f'{rec.get("slurm_job")}|{rec.get("started")}'
            n = int(f['failures'].get(k, 0)) + (f['counted'].get(k) != attempt)
            what = s if s != 'running' else 'without recording an end (killed)'
            why = f'stage {k} ended {what}' + (f': {rec["reason"]}' if rec.get('reason') else '')
            if not ps.dry:
                f['failures'][k], f['counted'][k] = n, attempt
            if n > rtry:
                if not ps.dry:
                    f['given_up'][k] = f'{why}; {n - 1} resubmissions used (driver.RETRY {rtry})'
                gone.append(k)
                continue
            sub.append((k, f'{why}; resubmission {n} of {rtry}'))
        elif s == 'queued':
            sub.append((k, 'run again (drive retry)'))
        elif any(x['kind'] == 'front' and x['step'] == k for x in h['submissions']):
            sub.append((k, 'no live job and never started (cancelled or lost while pending)'))
        else:
            sub.append((k, 'first submission'))
    return sub, gone


def submit_stage(ps, h, spec, key, why):
    """Submit one stage's Slurm job; False when sbatch refused it (retried at the next pass, not counted)."""
    cfg = _cfg()
    drv = _drv()
    r = drv._runner()
    epoch = h['epoch']
    part = ps.partition_of(h['tier'])
    res = dict(cfg.front.RESOURCES[kind_of(key)])
    argv = [sys.executable, '-m', 'exopipe.phase3', 'drive', 'front-stage', epoch, key, '--cores', 'none',
            '--set', f'runner.JOBS_ROOT={r.jobs_root()}'] + list(ps.forward)
    cmd = drv.shell_command(spec['pkg_root'], spec.get('site_file'), argv, cpus=res['cpus'])
    kw = dict(name=job_name(epoch, key), partition=part, time_limit=res['time'], mem=res['mem'], cpus=res['cpus'],
              output=log_path(epoch, key), chdir=spec['pkg_root'], nodelist=None, dependency='singleton',
              licenses=cfg.driver.LICENSES or None)
    ps.act(f'SUBMIT {epoch} front stage {key} ({kind_of(key)}; partition {part}): {why}')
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
                             'partition': part, 'node': None, 'acct': None})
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
    if len(refused) == len(p1):
        end(ps, h, 'refused', f'Phase 1 refused every subband ({len(p1)}): '
            + '; '.join(f'{sb}: {why}' for sb, why in sorted(refused.items())))
        return
    for key in ('wb', 'p2'):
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
    done(ps, h, recs['p2'])


def done(ps, h, rec):
    """Phase 2 ended done: the front end is done; the hour waits to start its Phase 3 chain (booking, window)."""
    f = h['front']
    ps.act(f'FRONT DONE {h["epoch"]}: Phase 2 run {rec.get("run_dir")}; '
           f'{len(f["subbands"]) - len(f.get("refused") or {})} of {len(f["subbands"])} subbands, '
           f'{len(f.get("refused") or {})} refused; the Phase 3 chain waits for its start')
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
    again, and every later stage when a subband or the wideband step runs again; its failure counts are reset. An hour
    refused before its spec was written starts afresh. Back to waiting."""
    drv = _drv()
    epoch = h['epoch']
    f = h.get('front') or {}
    spec = _rjson(spec_path(epoch)) if f else None
    again = []
    if spec:
        keys = stage_keys(spec)
        recs = {k: stage_record(epoch, k) for k in keys}
        again = [k for k in keys if recs[k].get('status') != 'done']
        if any(kind_of(k) == 'phase1' for k in again):
            again = list(dict.fromkeys(again + ['wb', 'p2']))
        elif 'wb' in again:
            again = list(dict.fromkeys(again + ['p2']))
    ps.act(f'RETRY {epoch}: ended {h.get("outcome")} before its Phase 3 chain; '
           + (f'front stages {", ".join(again)} run again' if again else
              ('its front end starts afresh' if f and f.get('outcome') != 'done' else 'its Phase 3 chain starts')))
    if ps.dry:
        return
    for k in again:
        rec = stage_record(epoch, k)
        if rec and rec.get('status') != 'queued':
            rec['previous_status'], rec['status'] = rec.get('status'), 'queued'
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
    txt = (f' front {f.get("outcome") or "open"}: Phase 1 {sum(1 for v in p1 if v == "done")}/{n} done, '
           f'{sum(1 for v in p1 if v == "refused")} refused; wideband {st.get("wb") or "-"}; Phase 2 {st.get("p2") or "-"}')
    if f.get('reason'):
        txt += f' ({f["reason"]})'
    pre = f'{_cfg().driver.JOB_PREFIX}{h["epoch"]}.'
    mine = sorted((v['name'][len(pre):], jid, v['state']) for jid, v in (live or {}).items()
                  if v['name'].startswith(pre) and (v['name'][len(pre):] in ('wb', 'p2')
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
    program's directory first on PYTHONPATH (as Phase 1's sbatch wraps export it), and the hour's roots."""
    from exopipe.common import phase_roots as pr
    r = _drv()._runner()
    env = r._child_env({'pkg_root': spec['pkg_root'], 'site_file': spec.get('site_file')})
    env['PYTHONPATH'] = os.pathsep.join([prog_dir] + [p for p in env['PYTHONPATH'].split(os.pathsep) if p != prog_dir])
    env[pr.PHASE1_ROOT_ENV] = spec['roots']['phase1']
    env[pr.PHASE2_ROOT_ENV] = spec['roots']['phase2']
    env[pr.RAW_ROOT_ENV] = spec['roots']['raw']
    return env


def _mtime(path):
    try:
        return os.path.getmtime(path)
    except OSError:
        return None


def _command(spec, key, t0):
    """(argv, env, check) of a stage; check(rc) -> (status, reason, extra record fields), judged on the stage's content
    (module docstring, OUTCOMES). t0: the stage's start (s since 1970): a record older than it (less CLOCK_SLACK_S) is
    an earlier attempt's."""
    t0 = t0 - CLOCK_SLACK_S
    from exopipe.common import exclusions as ex
    kind = kind_of(key)
    argv, prog_dir = _program(spec, kind)
    env = _env(spec, prog_dir)
    lst, date = spec['lst'], spec['date']
    run_dir = phase1_run_dir(spec)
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

        def check(rc):
            if rc == ex.REFUSED_EXIT_CODE:
                t = _mtime(os.path.join(sb_dir, ex.REFUSAL_RECORD))
                why = ex.phase1_refusal(sb_dir)
                if t is not None and t >= t0 and why:
                    return 'refused', why, {}
                return 'error', (f'exit {rc} (a refusal) but {sb_dir} holds no {ex.REFUSAL_RECORD} of this job'), {}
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
        argv += ['--run_dir', run_dir] + list(spec['wideband']['flags'])
        refused = sorted(k[3:] for k in stage_keys(spec) if kind_of(k) == 'phase1'
                         and stage_record(spec['epoch'], k).get('status') == 'refused')

        def check(rc):
            if rc == ex.REFUSED_EXIT_CODE:
                return 'refused', 'the wideband step found every member subband refused (exit 3)', {}
            if rc != 0:
                return 'error', f'exit {rc}', {}
            recs = {n: os.path.join(run_dir, 'QA', n) for n in ('refused_subbands.csv', 'missing_subbands.csv')}
            old = [n for n, p in recs.items() if (_mtime(p) or 0) < t0]
            if old:
                return 'error', f'exit 0 but its night record(s) {", ".join(old)} were not written by this job', {}
            named = _csv_subbands(recs['refused_subbands.csv'])
            if named != refused:
                return 'error', (f'exit 0 but QA/refused_subbands.csv names {named or "none"} refused, the subband '
                                 f'stages {refused or "none"}'), {}
            return 'done', None, {'run_dir': run_dir}
        return argv, env, check
    label = 'Science_' + time.strftime('%Y%m%d_%H%M%S', time.gmtime())
    argv += ['--lst', lst, '--date', date, '--run_label', label, '--defer_email'] + list(spec['phase2']['flags'])
    p2_dir = os.path.join(spec['roots']['phase2'], lst, date, label)
    ready_rel = _cfg().driver.PHASE2_READY_FILE

    def check(rc):
        if rc != 0:
            return 'error', f'exit {rc}', {'run_dir': p2_dir}
        ready = os.path.join(p2_dir, ready_rel)
        rec = _rjson(ready)
        t = _mtime(ready)
        if rec is None or t is None or t < t0:
            return 'error', f'exit 0 but {ready} was not written by this job', {'run_dir': p2_dir}
        if (rec.get('lst'), rec.get('date')) != (lst, date):
            return 'error', f'{ready} names {rec.get("lst")} {rec.get("date")}, not this hour', {'run_dir': p2_dir}
        from exopipe.phase3.core import inputs
        latest = inputs.latest_science_dir(lst, date, spec['roots']['phase2'])
        if os.path.normpath(latest or '') != os.path.normpath(p2_dir):
            return 'error', f'{p2_dir} is not the hour\'s latest Phase 2 run ({latest})', {'run_dir': p2_dir}
        return 'done', None, {'run_dir': p2_dir}
    return argv, env, check


def _csv_subbands(path):
    """Sorted subband names of the first column of a night record (header line skipped)."""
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
        if all(st[k] == 'refused' for k in p1):
            return 'every subband stage was refused'
    if key == 'p2' and st['wb'] != 'done':
        return f'the wideband stage is {st["wb"] or "not run"}'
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
