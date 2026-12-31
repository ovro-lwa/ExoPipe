#!/usr/bin/env python3
"""STANDING TEST: the deep search runs cells in parallel (search_run.UNIT_WORKERS, --workers; deep_step.run_cells_parallel)
with the serial run's products, records and register rows (data-free).

Each cell's units run in one forked cell worker, in turn (V before I, each under the cell lock); different cells run at once.
The engine is replaced by a synthetic unit (run_unit stubbed) that does what a unit does to shared state: it checks its cell
lock, appends rows to published_<S>.csv through register_row, reaches a fallback site in the unit, in a forked pool worker
(as the fit stage's pool) and through a plain subprocess's refused memory map, writes an output and marks its Stokes
published; the cell's hygiene reaches a fallback site outside every unit.

Checks:
 1. parity, workers 1 vs 3 (4 cells x V, I): every unit record equal but for its times and the run's identity (run_id,
    started, finished, wall_s; paths under each run's own --out), the register rows equal (per cell in order, 200 per unit),
    the run's units in run order with their planned outputs and refused items, the run summaries equal, each fallback event
    counted once in its unit (the pool worker's and the subprocess's map refusal included) and the hygiene's outside the
    units, the cells' flow work removed, no cell worker's map refusal file left.
 2. parallel: with 3 workers cells overlap in time, each cell's units run in one worker other than the step's process, V ends
    before I starts in every cell, and every unit held its cell lock.
 3. register appends: 8 units x 200 rows appended under the lock from 3 processes: every row intact, none lost or repeated.
 4. an error in one cell: its I unit never runs, no further cell starts, the cell running beside it finishes and is kept, the
    step raises the error (exit 1), as the serial loop stops at its error.
 5. exit order (DESIGN 11.5, as Run.exit_code ranks): an error beats a refusal of a cell earlier in run order (exit 1), a
    refusal beats a no-input (exit 2); a refusal outside a unit, SpaceRefused (the space gate before a unit) and
    UpstreamRefused are raised as their own class (exit 2), a no-input outside a unit as NoInput (exit 3); every unit
    no-input: no exception, exit 3, the serial run's statuses.
 6. a cell worker killed (SIGKILL, as by the OOM killer): with a unit open, the unit is recorded 'error' / 'interrupted' by
    the step's process (a record of it that cannot be read is left as it is, and the log says so), and the engine child and
    forked descendant it left (one holding its pipe open) are ended by the step (cli._end_descendants, its lines tagged
    ORPHANS), none left alive, while the other cell's engine child runs on and ends by itself; after its unit recorded
    itself (killed in the hygiene), that record is kept; the other cell finishes and is kept, the step raises RuntimeError
    (exit 1), the killed worker's map refusal file is removed. A worker whose channel broke (a message that cannot be read)
    gets SIGTERM: its unit rolls back and records itself 'interrupted', the units it reported before are kept, no process is
    left; a rollback that outlasts the broken channel's grace is cut by SIGKILL and the unit it had open is recorded 'error'
    / 'interrupted' by the step, over an earlier run's 'done' record. The step's child subreaper setting is as before the
    run (off, and on).
    Reruns over 'done' records (--resume, and the per-hour rerun where a unit stands): a channel that breaks before the
    message of the skipped or standing V unit arrives, I open or not yet: V's record is unchanged, still valid for
    record.resume_check / deep_step.perhour_done, and V is 'skipped-valid' in the run; I is recorded 'interrupted' by its
    worker, or by the step when SIGKILL cut its rollback; the first message lost before any unit opened: no record changes.
 7. SIGTERM under the CLI's handler (a fresh interpreter; the signal to the step's process only, as the driver sends it):
    the step ends with Terminated, no further unit starts, each running unit is recorded 'interrupted' (status error) in its
    record and in the step's run, no worker, unit child or map refusal file is left. The step's handler leaves the workers'
    trees to their own handlers: with an engine child that ignores SIGTERM (the worker's handler SIGKILLs it after
    cli._CHILD_TERM_S) and with a 7 s rollback, each worker records its own unit; a worker whose rollback outlasts the stop
    (deep_step._STOP_S, shortened here) is ended with SIGKILL and its unit recorded by the step's process. A channel that
    broke just before the SIGTERM: the other worker gets its SIGTERM at once and the broken one keeps its grace, both
    rollbacks run at once and record their units; with rollbacks that outlast a shortened stop and leave a child that ignores
    SIGTERM, the whole stop (the broken channel's grace and the end of what the killed workers left included) ends within
    deep_step._STOP_S, real waits. Ctrl-C to the step, then SIGTERM during its wait for the workers: the stop starts at
    once; SIGTERM, then Ctrl-C during the stop: the stop goes on; either way each worker records its unit. The stop is counted
    from the SIGTERM's arrival: a stray child of the step's own that ignores SIGTERM (ended by the step's handler first, 5 s)
    does not lengthen it. A channel that breaks after the step sent its worker the SIGTERM: the worker keeps its grace and
    records its unit. Ctrl-C while the step waits out a broken channel: the other worker keeps its _SIGINT_WAIT_S; then a
    SIGTERM: the stop starts at once, without a further wait. Ctrl-C while the workers killed at the stop's end are joined:
    their units are still recorded, within the stop.
 8. memory: the first cell always starts; a further one only while the node's MemAvailable (stubbed) >=
    search_run.UNIT_WORKERS_MIN_AVAIL_GIB + search_run.UNIT_PEAK_GIB x the cells running: below the floor, and above it
    but below floor + one peak, one cell at a time; at floor + one peak, two at once; at most one start per look
    (deep_step._ADMIT_S apart); the MemAvailable parse (/proc/meminfo is in kB).
 9. unit_workers: a plan (--dry-run, --stages preflight) and a cell in two groups run serially; --workers above 6 or below 1
    is refused; the default is the config's search_run.UNIT_WORKERS; never more workers than cells; the whole stop
    (deep_step._STOP_S) at most 25 s, inside Slurm's KillWait (30 s).
10. registrations (cli.own_tree): a cell worker holds none of the step's (cli.own_tree_end at its start); a registration
    whose start time is not the process's (a pid taken again) does not exempt it from cli._end_descendants.

Run standalone: python tests/test_search_deep_parallel.py
"""
import contextlib
import fcntl
import io
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import types

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
os.environ.setdefault('NUMPY_MADVISE_HUGEPAGE', '0')

ROOT = os.environ.get('TDP_ROOT') or os.path.join(tempfile.gettempdir(), f'exopipe3_test_deep_parallel_{os.getpid()}')
CELLS = ('00h_18MHz', '00h_23MHz', '00h_27MHz', '00h_Blue')
ROWS = 200
MAP_LINE = 'NO-LUSTRE-MAP: synthetic map of /lustre/x.fits refused in pid 1 R-GREGG-20261117-NO-MMAP-OF-LUSTRE-FILES-READ-OR-WRITE'


def _log(path, row):
    with open(path, 'a') as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        fh.write(json.dumps(row) + '\n')
        fh.flush()
        fcntl.flock(fh, fcntl.LOCK_UN)


def _read_log(path):
    if not os.path.exists(path):
        return []
    return [json.loads(ln) for ln in open(path) if ln.strip()]


def _key():
    from exopipe.phase3.core import fallback
    return sorted(k for k, v in fallback.all_keys().items() if v == 'fallback')[0]


def _pool_site(x):
    from exopipe.phase3.core import fallback
    fallback.site(_key(), f'pool worker {x}')
    return x


def fake_run_unit(u, it, stages, ctx):
    """A unit as it touches shared state (module docstring)."""
    import multiprocessing as mp
    from exopipe.phase3.core import fallback
    from exopipe.phase3.lib.search import deep_step as DS
    beh = ctx['behavior'].get(it.name, {})
    lk = os.path.join(ctx['flow_root'], f'.{it.cell}.search.lock')
    with open(lk, 'a') as fh:              # another open file description of the lock: refused while the unit holds it
        try:
            fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
            fcntl.flock(fh, fcntl.LOCK_UN)
            held = False
        except BlockingIOError:
            held = True
    _log(ctx['log'], ['start', it.name, os.getpid(), time.time(), held])
    from exopipe.phase3 import cli
    _log(ctx['log'], ['trees', it.name, sorted(cli._OWN_TREES)])      # a cell worker: none of the step's registrations
    if beh.get('grandchild_s'):            # a forked descendant that holds the worker's pipe open (killed-worker test)
        q = os.fork()
        if q == 0:
            time.sleep(beh['grandchild_s'])
            os._exit(0)
        _log(ctx['log'], ['grandchild', it.name, q])
    # SIGTERM tests: an engine child (one that ignores SIGTERM), a slow rollback, an idle fork pool (a fit stage's) meanwhile
    with (mp.get_context('fork').Pool(2) if beh.get('idle_pool') else contextlib.nullcontext()) as pool:
        if pool is not None:
            pool.map(abs, [1, 2])
            _log(ctx['log'], ['pool', it.name, [w.pid for w in pool._pool]])
        if beh.get('child_s'):
            cmd = (['bash', '-c', f'trap "" TERM; exec sleep {beh["child_s"]}'] if beh.get('child_ignores_term')
                   else ['sleep', str(beh['child_s'])])
            p = subprocess.Popen(cmd)
            _log(ctx['log'], ['child', it.name, p.pid])
            try:
                if beh.get('breaks'):           # the worker's channel breaks while this unit is open: bytes that are no message
                    CHAN['conn'].send_bytes(b'junk')        # (inside the try: the step's SIGTERM may follow at once)
                p.wait()
                _log(ctx['log'], ['child-end', it.name, p.returncode])
            except KeyboardInterrupt:
                if beh.get('rollback_s'):
                    _log(ctx['log'], ['rollback', it.name, os.getpid(), time.time()])
                    if beh.get('breaks_rollback'):      # its channel breaks after the step's SIGTERM
                        CHAN['conn'].send_bytes(b'junk')
                    q = None
                    if beh.get('rollback_child'):       # a child of the rollback that ignores SIGTERM (the stop's budget)
                        q = subprocess.Popen(['bash', '-c', 'trap "" TERM; exec sleep 60'])
                        _log(ctx['log'], ['rollback-child', it.name, q.pid])
                    time.sleep(beh['rollback_s'])
                    if q is not None:
                        q.kill()
                        q.wait()
                    _log(ctx['log'], ['rollback-end', it.name, os.getpid(), time.time()])
                raise
            finally:
                if p.poll() is None:
                    p.kill()
                    p.wait()
    time.sleep(beh.get('sleep', 0.4))
    if beh.get('error'):
        raise RuntimeError(f'synthetic engine error in {it.name}')
    if beh.get('noinput'):
        from exopipe.phase3.core.record import NoInput
        raise NoInput(f'synthetic: no input for {it.name}')
    fallback.site(_key(), f'{it.name} in the unit')
    with mp.get_context('fork').Pool(2) as pool:      # as the fit stage's pool, forked by the unit's process
        pool.map(_pool_site, [f'{it.name}-0', f'{it.name}-1'])
    if beh.get('map'):                     # a plain subprocess's refused map: its line lands in the step's map refusal file
        subprocess.run([sys.executable, '-c', 'import os, sys; open(os.environ["EXOPIPE3_MAP_REFUSAL_LOG"], "a")'
                        '.write(sys.argv[1] + "\\n")', MAP_LINE], check=True)
    for k in range(ctx['rows']):
        DS.register_row(ctx['out'], it, f'{it.name}_{k:04d}')
    p = os.path.join(ctx['out'], 'products', f'{it.name}.txt')
    os.makedirs(os.path.dirname(p), exist_ok=True)
    if beh.get('plan'):                    # planned outputs, one refused by a gate (the run keeps both: run.units)
        extra = os.path.join(ctx['out'], 'products', f'{it.name}_extra.txt')
        u.plan(p, 'csv_table')
        u.plan(extra, 'csv_table')
        u.refuse_item(extra, 'synthetic gate: 1 < 2', gate='synthetic')
    with open(p, 'w') as fh:
        fh.write(f'{it.cell},{it.stokes}\n')
    u.add_output(p, 'csv_table', test=False)
    ctx.setdefault('published', {}).setdefault(it.cell, set()).add(it.stokes)
    _log(ctx['log'], ['end', it.name, os.getpid(), time.time()])
    return {}


def _setup(tag, behavior=None, cells=CELLS, rows=ROWS, keep=False, night=None):
    from exopipe.phase3.config import CFG
    from exopipe.phase3.core import record
    from exopipe.phase3.lib.search import deep_step as DS
    base = os.path.join(ROOT, tag)
    if not keep:                           # keep: a further run over the same --out (an earlier run's records stay)
        shutil.rmtree(base, ignore_errors=True)
    out, fr = os.path.join(base, 'out'), os.path.join(base, 'flow')
    for c in cells:
        os.makedirs(os.path.join(fr, c), exist_ok=True)
    os.makedirs(out, exist_ok=True)
    ctx = dict(out=out, flow_root=fr, attempts=os.path.join(base, 'attempts'), tmp=os.path.join(base, 'tmp'), dry_run=False,
               keep_work=False, label='P3S5', log=os.path.join(base, 'log.jsonl'), behavior=behavior or {}, rows=rows)
    os.makedirs(ctx['attempts'], exist_ok=True)
    items = [DS.Item(c, s, 'incremental', dates=[night], base='published') if night else DS.Item(c, s, 'bulk')
             for c in cells for s in ('V', 'I')]
    run = record.Run('search', ['exopipe3 search', '--tier', 'deep'], out, CFG)
    run.commit = 'abc1234'                 # a clean tree's: --resume adopts no record of a '-dirty' one
    return run, ctx, items


CHAN = {}                                  # in a cell worker: its channel to the step ('conn')
MEM = {'gib': 1000.0}                      # the node's MemAvailable as the dispatcher reads it (a CI runner has less than the floor)
REAL = {}                                  # the functions _patch replaced
ADMIT_S = 0.05                             # deep_step._ADMIT_S here: a further cell starts 0.05 s after the last (30 s in the step)
STEP_LIMIT_S = 150                         # a step under _go that has not ended by then is hung: StepHang ends the test


class StepHang(BaseException):
    """The step under _go did not end within STEP_LIMIT_S (a dispatcher that never returns); not an Exception, so
    neither the step nor _go takes it for the step's own error."""


def _patch():
    from exopipe.phase3.core import fallback
    from exopipe.phase3.core import record as R
    from exopipe.phase3.lib.search import deep_step as DS
    DS.run_unit = fake_run_unit
    DS._ADMIT_S = ADMIT_S
    if getattr(DS.hygiene, '_test', False):
        return
    REAL['mem'], real, worker = DS.mem_available_gib, DS.hygiene, DS._cell_worker

    def cell_worker(conn, *a):             # a unit's behavior 'unsent': its outcome never reaches the step
        ctx, send = [x for x in a if isinstance(x, dict)][0], conn.send
        conn.send = lambda m: None if m[0] == 'unit' and ctx['behavior'].get(m[1]['name'], {}).get('unsent') else send(m)
        CHAN['conn'] = conn
        worker(conn, *a)
    DS._cell_worker = cell_worker
    DS.mem_available_gib = lambda path=None: MEM['gib']

    def hygiene(ctx, cell):                # a fallback site outside every unit (in the cell's worker); an outcome outside
        fallback.site(_key(), f'hygiene {cell}')   # a unit, or the worker killed after its last unit recorded itself
        x = ctx['behavior'].get(f'hygiene:{cell}')
        if x == 'SIGKILL':
            os.kill(os.getpid(), signal.SIGKILL)
        if x:
            raise getattr(R, x)(f'synthetic {x} outside a unit ({cell})')
        real(ctx, cell)
    hygiene._test = True
    DS.hygiene = hygiene


def _reaper():
    """This process's child subreaper setting (prctl PR_GET_CHILD_SUBREAPER): 1 or 0."""
    import ctypes
    v = ctypes.c_int(-1)
    assert ctypes.CDLL(None, use_errno=True).prctl(37, ctypes.byref(v), 0, 0, 0) == 0, ctypes.get_errno()
    return v.value


def _go(workers, tag, behavior=None, cells=CELLS, rows=ROWS, gate=None, keep=False, reaper=None, resume=False, night=None):
    """One run of the step's units (``workers`` > 1: run_cells_parallel); ``reaper``: this process's child subreaper setting
    during the run (as under the CLI's handler: on), which the run must leave as it found it; ``resume``: --resume; ``night``:
    the per-hour chain's own units of that night, into the 'production' roots (deep_step.perhour_done applies)."""
    from exopipe.phase3 import cli
    from exopipe.phase3.lib.search import deep_step as DS
    run, ctx, items = _setup(tag, behavior, cells, rows, keep, night)
    run.resume, roots = resume, 'production' if night else 'scratch'
    pre = None if reaper is None else cli._child_subreaper(bool(reaper))
    before = _reaper()
    if gate is not None:
        run.space_gate = gate
    groups = DS.cell_groups(items)
    err = None
    t0 = time.time()

    def hang(_sig, _frame):
        raise StepHang(f'{tag}: the step did not end within {STEP_LIMIT_S} s')
    old = signal.signal(signal.SIGALRM, hang)
    signal.alarm(STEP_LIMIT_S)
    try:
        if workers > 1:
            DS.run_cells_parallel(run, ctx, groups, ['preflight', 'detect', 'fit', 'verify', 'publish'], roots, workers)
        else:
            for g in groups:
                DS.run_cell(run, ctx, g, ['preflight', 'detect', 'fit', 'verify', 'publish'], roots)
    except Exception as e:                 # noqa: BLE001 - the step's exception, checked by the caller
        err = e
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, old)
        DS._ADMIT_S = ADMIT_S
        after = _reaper()
        if pre is not None:
            cli._child_subreaper(bool(pre))
    assert after == before, (tag, 'child subreaper', before, after)     # restored only when the run had set it
    dt = time.time() - t0
    summ = run.write_summary()
    return run, ctx, items, err, dt, summ, run.fallback_outside()   # before the next run's events


def _norm_record(rec, out):
    rec = json.loads(json.dumps(rec).replace(out, '<OUT>'))
    for k in ('run_id', 'started', 'finished', 'wall_s', 'pid', 'code', 'code_files'):
        rec.pop(k, None)
    return rec


def _cli_exit(run, err):
    """The step's exit code as cli.main gives it: a Refusal (SpaceRefused, UpstreamRefused) 2, a NoInput 3, another exception
    1, else the run's (Run.exit_code)."""
    from exopipe.phase3.core import record as R
    if err is None:
        return run.exit_code()
    return R.EXIT_REFUSED if isinstance(err, R.Refusal) else R.EXIT_NO_INPUT if isinstance(err, R.NoInput) else R.EXIT_ERROR


def _maps_left(pids):
    """The map refusal files (core.fallback.own_events) of these processes still in the temporary directory."""
    import glob
    return [f for q in pids for f in glob.glob(os.path.join(tempfile.gettempdir(), f'exopipe3_maprefusal_step_{q}_*'))]


def _units(run):
    return [(u.name, u.status, u.reason) for u in run.units]


def _alive(pid):
    try:
        with open(f'/proc/{pid}/stat') as fh:
            return fh.read().rsplit(')', 1)[1].split()[0] not in 'ZX'
    except OSError:
        return False


def _end_left(pids):
    """The processes among ``pids`` still alive (a failed check's): listed, then ended by pid after a check of their command
    line, so a failure leaves nothing behind."""
    left = [q for q in pids if _alive(q)]
    for q in left:
        try:
            c = open(f'/proc/{q}/cmdline').read()
        except OSError:
            continue
        if 'sleep' in c or 'test_search_deep_parallel' in c:
            os.kill(q, signal.SIGKILL)
    return left


def _register(out, s):
    p = os.path.join(out, f'published_{s}.csv')
    return open(p).read().split('\n')[:-1] if os.path.exists(p) else []


def test_parity_and_parallel():
    from exopipe.phase3.core import record
    beh = {'00h_23MHz_V': {'map': True}, '00h_Blue_V': {'sleep': 1.2}, '00h_27MHz_I': {'plan': True}}
    r1, c1, items, e1, dt1, s1, o1 = _go(1, 'serial', beh)
    r3, c3, _i, e3, dt3, s3, o3 = _go(3, 'parallel', beh)
    assert e1 is None and e3 is None, (e1, e3)
    names = [it.name for it in items]
    assert [u.name for u in r1.units] == names and [u.name for u in r3.units] == names, [u.name for u in r3.units]
    st1 = [(u.name, u.status, u.reason) for u in r1.units]
    st3 = [(u.name, u.status, u.reason) for u in r3.units]
    assert st1 == st3, (st1, st3)
    want = {n: ('refused' if n == '00h_23MHz_V' else 'done') for n in names}
    assert {n: s for n, s, _r in st3} == want, st3
    # what the run keeps of each unit beyond its status (the runner's step outcome reads it): planned outputs, refused items
    pl1 = [json.loads(json.dumps([u.name, u.planned, u.refused_items, u.meta]).replace(c1['out'], '<OUT>')) for u in r1.units]
    pl3 = [json.loads(json.dumps([u.name, u.planned, u.refused_items, u.meta]).replace(c3['out'], '<OUT>')) for u in r3.units]
    assert pl1 == pl3, [(a, b) for a, b in zip(pl1, pl3) if a != b]
    u27 = [u for u in r3.units if u.name == '00h_27MHz_I'][0]
    assert len(u27.planned) == 2 and [x['gate'] for x in u27.refused_items] == ['synthetic'], (u27.planned, u27.refused_items)
    # every record equal but for the times and the run identity
    for n in names:
        a = _norm_record(record.load_record(c1['out'], 'search', n), c1['out'])
        b = _norm_record(record.load_record(c3['out'], 'search', n), c3['out'])
        assert a == b, (n, {k: (a.get(k), b.get(k)) for k in set(a) | set(b) if a.get(k) != b.get(k)})
        assert (b.get('fallbacks') or {}) == {_key(): 3}, (n, b.get('fallbacks'))   # its own site and its 2 pool workers'
        if n == '00h_23MHz_V':
            assert b['map_refusals'] == [MAP_LINE] and 'NO-LUSTRE-MAP' in b['reason'], (b.get('map_refusals'), b['reason'])
        else:
            assert 'map_refusals' not in b, b.get('map_refusals')
    # the run's own count: the hygiene's site of each cell, outside every unit; no refusal outside the units
    assert o1 == o3 and o3[0] == [] and o3[1] == {_key(): len(CELLS)}, (o1, o3)
    j1, j3 = json.load(open(s1)), json.load(open(s3))
    for k in ('summary', 'units', 'fallbacks_outside_units', 'reason'):
        assert j1.get(k) == j3.get(k), (k, j1.get(k), j3.get(k))
    assert r1.exit_code() == r3.exit_code() == record.EXIT_REFUSED
    # register rows: the same rows, per cell in order, every line intact
    for s in ('V', 'I'):
        a, b = _register(c1['out'], s), _register(c3['out'], s)
        assert sorted(a) == sorted(b), s
        for c in CELLS:
            assert [x for x in a if x.startswith(c + ',')] == [x for x in b if x.startswith(c + ',')], (s, c)
        assert len(b) == ROWS * len(CELLS) and len(set(b)) == len(b), (s, len(b))
        assert all(len(x.split(',')) == 3 and x.split(',')[2].startswith(x.split(',')[0]) for x in b), s
    # hygiene ran at every cell's end, in its worker (the synthetic unit marks its Stokes published, as after_detect)
    assert not any(os.path.isdir(os.path.join(c['flow_root'], x)) for c in (c1, c3) for x in CELLS)
    print(f'PASS parity: {len(names)} unit records equal (times and run identity aside), register rows equal '
          f'({len(_register(c3["out"], "V")) + len(_register(c3["out"], "I"))} rows), run order kept, summaries equal, '
          f'fallback events in their units (pool worker and map refusal included) and {o3[1]} outside; '
          f'serial {dt1:.1f} s, 3 workers {dt3:.1f} s')
    # parallel: overlap, one worker per cell, V before I, the lock held
    log = _read_log(c3['log'])
    st = {r[1]: r for r in log if r[0] == 'start'}
    en = {r[1]: r for r in log if r[0] == 'end'}
    assert all(r[4] for r in st.values()), [r for r in st.values() if not r[4]]
    trees = [r for r in log if r[0] == 'trees']
    assert len(trees) == len(names) and all(r[2] == [] for r in trees), trees     # cli.own_tree_end at each worker's start
    me = os.getpid()
    for c in CELLS:
        v, i = f'{c}_V', f'{c}_I'
        assert st[v][2] == st[i][2] != me, (c, st[v][2], st[i][2], me)
        if v in en:
            assert en[v][3] <= st[i][3], (c, en[v][3], st[i][3])
    pids = {st[f'{c}_V'][2] for c in CELLS}
    assert len(pids) == len(CELLS), pids
    iv = sorted((st[n][3], en[n][3]) for n in en)
    overlap = max(sum(1 for a, b in iv if a <= t < b) for t, _ in iv)
    assert overlap >= 2, iv
    assert all(not os.path.exists(f'/proc/{p}') or open(f'/proc/{p}/stat').read().split(')')[1].split()[0] == 'Z'
               for p in pids), 'a cell worker left'
    assert not _maps_left(pids), _maps_left(pids)          # each worker removed its own (core.fallback.end_own_events)
    print(f'PASS parallel: {overlap} units at once, one worker per cell ({len(pids)} pids, none the step\'s), V before I in '
          f'every cell, the cell lock held in every unit, no worker\'s map refusal file left')


def test_error_stops_dispatch():
    beh = {'00h_18MHz_V': {'error': True, 'sleep': 0.2}, '00h_23MHz_V': {'sleep': 1.5}}
    run, ctx, items, err, dt, _s, _o = _go(2, 'error', beh, rows=5)
    assert isinstance(err, RuntimeError) and '00h_18MHz' in str(err) and 'synthetic engine error' in str(err), repr(err)
    got = [(u.name, u.status) for u in run.units]
    assert got == [('00h_18MHz_V', 'error'), ('00h_23MHz_V', 'done'), ('00h_23MHz_I', 'done')], got
    started = [r[1] for r in _read_log(ctx['log']) if r[0] == 'start']
    assert sorted(started) == ['00h_18MHz_V', '00h_23MHz_I', '00h_23MHz_V'], started
    assert run.exit_code() == 1
    print(f'PASS error: the failing cell\'s I unit and the cells after it never started; the running cell finished and is '
          f'kept; the step raised {type(err).__name__}')


def _overlap(ctx):
    log = _read_log(ctx['log'])
    st = {r[1]: r[3] for r in log if r[0] == 'start'}
    en = {r[1]: r[3] for r in log if r[0] == 'end'}
    iv = sorted((st[n], en[n]) for n in en)
    return max(sum(1 for a, b in iv if a <= t < b) for t, _ in iv), st


def test_memory_hold():
    from exopipe.phase3.config import CFG
    from exopipe.phase3.lib.search import deep_step as DS
    import io, contextlib
    floor, peak = CFG.search_run.UNIT_WORKERS_MIN_AVAIL_GIB, CFG.search_run.UNIT_PEAK_GIB
    got = {}
    try:
        for tag, gib, want in (('below the floor', floor - 0.5, 1), ('above the floor, below floor + one peak', floor + 0.5, 1),
                               ('floor + one peak', floor + peak + 0.5, 2)):
            MEM['gib'] = gib
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                run, ctx, items, err, dt, _s, _o = _go(3, 'memhold', {f'{c}_{x}': {'sleep': 0.8} for c in CELLS for x in 'VI'},
                                                       rows=2)
            assert err is None and [u.status for u in run.units] == ['done'] * len(items), (tag, err, _units(run))
            n, _st = _overlap(ctx)
            assert n == want, (tag, gib, n)
            assert 'no further cell starts until it is back' in buf.getvalue(), (tag, buf.getvalue()[-1000:])
            got[tag] = n
        MEM['gib'] = 1000.0                # one start per look: further cells start deep_step._ADMIT_S apart
        DS._ADMIT_S = 0.6
        run, ctx, items, err, dt, _s, _o = _go(3, 'memlook', {f'{c}_{x}': {'sleep': 1.5} for c in CELLS for x in 'VI'}, rows=2)
        assert err is None, err
        _n, st = _overlap(ctx)
        t = sorted(st[f'{c}_V'] for c in CELLS[:3])
        assert t[1] - t[0] >= 0.5 and t[2] - t[1] >= 0.5, [round(b - a, 2) for a, b in zip(t, t[1:])]
    finally:
        MEM['gib'] = 1000.0
        DS._ADMIT_S = ADMIT_S
    # the MemAvailable parse: /proc/meminfo is in kB
    d = os.path.join(ROOT, 'meminfo')
    os.makedirs(d, exist_ok=True)
    f = os.path.join(d, 'meminfo')
    with open(f, 'w') as fh:
        fh.write('MemTotal:       791266400 kB\nMemFree:         1048576 kB\nMemAvailable:   62914560 kB\nBuffers: 0 kB\n')
    assert REAL['mem'](f) == 60.0, REAL['mem'](f)
    with open(f, 'w') as fh:
        fh.write('MemTotal:       791266400 kB\n')
    assert REAL['mem'](f) is None and REAL['mem'](os.path.join(d, 'absent')) is None
    assert isinstance(REAL['mem'](), float)
    print(f'PASS memory: {got} units at once by MemAvailable (floor {floor} GiB, peak {peak} GiB per running cell; the hold '
          f'printed); further cells started {[round(b - a, 2) for a, b in zip(t, t[1:])]} s apart (one per look, 0.6 s); '
          f'62914560 kB parsed as 60.0 GiB')


def test_exit_order():
    import multiprocessing as mp
    from exopipe.phase3.core import record as R
    two = CELLS[:2]                        # 00h_18MHz first in run order, 00h_23MHz second; both start (2 workers)
    slow = {f'{c}_{x}': {'sleep': 0.6} for c in two for x in 'VI'}
    cases = []
    # an error in a unit of the second cell, a refusal outside a unit in the first: the error (exit 1)
    beh = dict(slow, **{'00h_23MHz_V': {'error': True, 'sleep': 0.2}, 'hygiene:00h_18MHz': 'Refusal'})
    run, ctx, items, err, *_x = _go(2, 'order1', beh, cells=two, rows=1)
    assert type(err) is RuntimeError and 'synthetic engine error' in str(err), repr(err)
    assert _cli_exit(run, err) == 1 and run.exit_code() == 1
    assert _units(run)[:3] == [('00h_18MHz_V', 'done', ''), ('00h_18MHz_I', 'done', ''),
                               ('00h_23MHz_V', 'error', 'RuntimeError: synthetic engine error in 00h_23MHz_V')], _units(run)
    cases.append('error beats an earlier refusal: exit 1')
    # a no-input outside a unit in the first cell, a refusal outside a unit in the second: the refusal (exit 2)
    beh = dict(slow, **{'hygiene:00h_18MHz': 'NoInput', 'hygiene:00h_23MHz': 'Refusal'})
    run, ctx, items, err, *_x = _go(2, 'order2', beh, cells=two, rows=1)
    assert type(err) is R.Refusal and 'synthetic Refusal outside a unit (00h_23MHz)' in str(err), repr(err)
    assert _cli_exit(run, err) == 2 and [u.status for u in run.units] == ['done'] * 4, _units(run)
    cases.append('refusal beats an earlier no-input: exit 2')
    # each alone: its own class
    for x, code in (('Refusal', 2), ('UpstreamRefused', 2), ('NoInput', 3)):
        run, ctx, items, err, *_x = _go(2, f'alone_{x}', dict(slow, **{'hygiene:00h_23MHz': x}), cells=two, rows=1)
        assert type(err) is getattr(R, x) and f'synthetic {x} outside a unit (00h_23MHz)' in str(err), (x, repr(err))
        assert _cli_exit(run, err) == code and [u.status for u in run.units] == ['done'] * 4, (x, _units(run))
        cases.append(f'{x} outside a unit: {x}, exit {code}')

    def before_unit():                     # the space gate (core/space.Gate) below its floor in the second cell's worker
        if mp.current_process().name == 'deep-search-cell-00h_23MHz':
            raise R.Refusal('synthetic: /lustre below its space floor')
    run, ctx, items, err, *_x = _go(2, 'space', slow, cells=two, rows=1, gate=types.SimpleNamespace(before_unit=before_unit))
    assert type(err) is R.SpaceRefused and 'below its space floor' in str(err), repr(err)
    assert _cli_exit(run, err) == 2
    got = _units(run)
    assert got[:2] == [('00h_18MHz_V', 'done', ''), ('00h_18MHz_I', 'done', '')] and got[2][:2] == ('00h_23MHz_V', 'refused') \
        and len(got) == 3, got
    assert R.load_record(ctx['out'], 'search', '00h_23MHz_V')['status'] == 'refused'
    cases.append('SpaceRefused: SpaceRefused, exit 2, its unit recorded refused')
    # every unit no-input: no exception, exit 3, the serial run's statuses
    beh = {f'{c}_{x}': {'noinput': True} for c in two for x in 'VI'}
    r1, _c, _i, e1, *_x = _go(1, 'noin1', beh, cells=two, rows=1)
    r2, _c, _i, e2, *_x = _go(2, 'noin2', beh, cells=two, rows=1)
    assert e1 is None and e2 is None and _units(r1) == _units(r2) and {u.status for u in r2.units} == {'no-input'}, \
        (e1, e2, _units(r2))
    assert _cli_exit(r2, e2) == _cli_exit(r1, e1) == 3
    cases.append('all no-input: exit 3')
    print('PASS exit order: ' + '; '.join(cases))


def test_killed_worker():
    import threading
    from exopipe.phase3.core import record as R
    from exopipe.phase3.lib.search import deep_step as DS
    two = CELLS[:2]
    # killed with its unit open (the OOM killer): the step's process records the unit; the other cell finishes
    # (the other cell's engine child runs meanwhile: it is not the step's to end; and a record of the killed unit that cannot
    # be read is left as it is, which the log says, and does not stop the step's accounting)
    beh = {'00h_18MHz_V': {'child_s': 60, 'grandchild_s': 20}, '00h_23MHz_V': {'child_s': 10, 'sleep': 0.1},
           '00h_23MHz_I': {'sleep': 0.3}}
    run, ctx, items = _setup('killed', beh, cells=two, rows=1)
    gone = []
    recp = R.record_path(ctx['out'], 'search', '00h_18MHz_V')

    def killer():
        t_end = time.time() + 30
        while time.time() < t_end:
            rows = _read_log(ctx['log'])
            if [r for r in rows if r[0] == 'child' and r[1] == '00h_18MHz_V']:
                time.sleep(0.3)
                w = [r for r in rows if r[0] == 'start' and r[1] == '00h_18MHz_V'][0][2]
                gone.append(w)
                os.kill(w, signal.SIGKILL)        # the cell worker (its start row's pid), not yet reaped
                os.makedirs(os.path.dirname(recp), exist_ok=True)
                with open(recp, 'w') as fh:
                    fh.write('{"status": "do')      # truncated
                return
            time.sleep(0.05)
    th = threading.Thread(target=killer, daemon=True)
    th.start()
    err = None
    t0 = time.time()
    buf, ebuf = io.StringIO(), io.StringIO()
    reaper0 = _reaper()
    try:
        with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(ebuf):
            DS.run_cells_parallel(run, ctx, DS.cell_groups(items), ['detect'], 'scratch', 2)
    except Exception as e:                 # noqa: BLE001
        err = e
    dt = time.time() - t0
    th.join()
    assert _reaper() == reaper0 == 0, (reaper0, _reaper())
    # the engine child and the forked descendant (it held the killed worker's pipe open) it left: ended by the step
    orphans = [r[2] for r in _read_log(ctx['log']) if r[0] in ('child', 'grandchild') and r[1] == '00h_18MHz_V']
    left = _end_left(orphans)
    assert len(orphans) == 2 and not left, (orphans, left, buf.getvalue()[-2000:])
    assert 'the processes it left are ended' in buf.getvalue(), buf.getvalue()[-2000:]
    assert 'ORPHANS: exopipe3 search: ' in ebuf.getvalue() and 'SIGTERM: exopipe3' not in ebuf.getvalue(), ebuf.getvalue()
    sib = [r for r in _read_log(ctx['log']) if r[0] == 'child-end' and r[1] == '00h_23MHz_V']
    assert [r[2] for r in sib] == [0], (sib, ebuf.getvalue())     # the other cell's engine child ended by itself
    assert type(err) is RuntimeError and 'without its end message' in str(err) and 'exit code -9' in str(err), repr(err)
    assert _cli_exit(run, err) == 1 and dt < 16, dt        # its exit seen though a descendant holds its pipe (20 s)
    assert [x[:2] for x in _units(run)] == [('00h_18MHz_V', 'error'), ('00h_23MHz_V', 'done'), ('00h_23MHz_I', 'done')] \
        and _units(run)[0][2].startswith('interrupted; its record cannot be read'), _units(run)
    assert open(recp).read() == '{"status": "do' and '00h_18MHz_V: its record cannot be read' in buf.getvalue(), \
        (open(recp).read(), buf.getvalue()[-2000:])
    assert R.load_record(ctx['out'], 'search', '00h_18MHz_I') is None      # never opened: no record, as after an error
    # so is one whose file cannot even be looked at (a link to itself: neither there nor absent), opened or not
    os.remove(recp)
    os.symlink(recp, recp)
    noted = dict(name='00h_18MHz_V', status='running', t0=time.time())
    with contextlib.redirect_stdout(io.StringIO()):
        got = [DS._killed_unit(run, items[0], d, 1, -9) for d in (noted, None)]
    assert got[1] is None and got[0].status == 'error' and 'cannot be read' in got[0].reason and os.path.islink(recp), got
    assert gone and not _maps_left(gone), _maps_left(gone)
    # killed after its last unit recorded itself (in the hygiene): that record is kept
    beh = {'00h_23MHz_V': {'sleep': 1.0}, 'hygiene:00h_18MHz': 'SIGKILL'}
    run, ctx, items, err, *_x = _go(2, 'killed2', beh, cells=two, rows=1, reaper=1)    # a subreaper before: still one after
    assert type(err) is RuntimeError and 'without its end message' in str(err), repr(err)
    assert [u.status for u in run.units] == ['done'] * 4, _units(run)
    rec = R.load_record(ctx['out'], 'search', '00h_18MHz_I')
    assert rec['status'] == 'done' and not rec['notes'], rec
    pid2 = {r[2] for r in _read_log(ctx['log']) if r[0] == 'start' and r[1].startswith('00h_18MHz')}
    assert not _maps_left(pid2), _maps_left(pid2)
    # its channel broke with its I unit open: SIGTERM, the unit rolls back and records itself; its V unit kept as reported
    beh = {'00h_18MHz_I': {'child_s': 30, 'rollback_s': 1, 'breaks': True}, '00h_23MHz_V': {'sleep': 1.0}}
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        run, ctx, items, err, dt3, *_x = _go(2, 'broke', beh, cells=two, rows=1)
    rows = _read_log(ctx['log'])
    kids = [r[2] for r in rows if r[0] in ('child', 'grandchild')]
    left = _end_left(kids + [r[2] for r in rows if r[0] == 'start'])
    assert not left, (left, buf.getvalue()[-2000:])
    assert [r[1] for r in rows if r[0] == 'rollback-end'] == ['00h_18MHz_I'] and dt3 < 15, (rows, dt3)   # SIGTERM, not SIGKILL
    assert _units(run) == [('00h_18MHz_V', 'done', ''), ('00h_18MHz_I', 'error', 'interrupted'), ('00h_23MHz_V', 'done', ''),
                           ('00h_23MHz_I', 'done', '')], _units(run)
    assert type(err) is RuntimeError and 'without its end message' in str(err) and _cli_exit(run, err) == 1, repr(err)
    rec = R.load_record(ctx['out'], 'search', '00h_18MHz_I')
    assert rec['status'] == 'error' and rec['reason'] == 'interrupted' and rec['run_id'] == run.header()['run_id'] \
        and not any("recorded by the step's process" in x for x in rec['notes']), rec       # recorded by its own worker
    w3 = {r[2] for r in rows if r[0] == 'start'}
    assert not _maps_left(w3), _maps_left(w3)
    assert 'its channel broke' in buf.getvalue() and 'SIGTERM, SIGKILL after' in buf.getvalue(), buf.getvalue()[-2000:]
    # the same, its rollback longer than the grace (3 s here), over an earlier run's 'done' records: SIGKILL cuts the rollback;
    # the unit it had open, without a record of this run, is recorded by the step
    _x, ctx, *_y = _go(2, 'broke_long', {}, cells=two, rows=1)
    old = R.load_record(ctx['out'], 'search', '00h_18MHz_I')
    assert old['status'] == 'done', old
    _next_run_id(old)
    beh = {'00h_18MHz_I': {'child_s': 30, 'rollback_s': 20, 'breaks': True}, '00h_23MHz_V': {'sleep': 1.0}}
    grace, DS._BROKE_GRACE_S = DS._BROKE_GRACE_S, 3.0
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf):
            run, ctx, items, err, dt4, *_x = _go(2, 'broke_long', beh, cells=two, rows=1, keep=True)
    finally:
        DS._BROKE_GRACE_S = grace
    rows = _read_log(ctx['log'])
    kids = [r[2] for r in rows if r[0] in ('child', 'grandchild')]
    left = _end_left(kids + [r[2] for r in rows if r[0] == 'start'])
    assert not left, (left, buf.getvalue()[-2000:])
    rb = [r[1] for r in rows if r[0] == 'rollback']                    # the earlier run's units had no engine child
    assert rb == ['00h_18MHz_I'] and not [r for r in rows if r[0] == 'rollback-end'] and dt4 < 12, (rows, dt4)   # cut at 3 s
    assert _units(run) == [('00h_18MHz_V', 'done', ''), ('00h_18MHz_I', 'error', 'interrupted'), ('00h_23MHz_V', 'done', ''),
                           ('00h_23MHz_I', 'done', '')], _units(run)
    rec = R.load_record(ctx['out'], 'search', '00h_18MHz_I')
    assert rec['status'] == 'error' and rec['reason'] == 'interrupted' and rec['run_id'] == run.header()['run_id'] \
        and rec['run_id'] != old['run_id'] and rec['meta']['cell'] == '00h_18MHz' \
        and any("recorded by the step's process" in x for x in rec['notes']), rec
    assert type(err) is RuntimeError and _cli_exit(run, err) == 1, repr(err)
    print(f'PASS killed worker: its open unit recorded interrupted by the step ({dt:.1f} s), the engine child and forked '
          f'descendant it left ended by the step, the other cell kept, RuntimeError (exit 1), its map refusal file removed; '
          f'killed after its unit recorded itself: that record kept; its channel broken: SIGTERM, the unit rolled back and '
          f'recorded by its worker ({dt3:.1f} s), nothing left; its rollback cut by SIGKILL after the grace: the unit recorded by '
          f'the step over an earlier run\'s record ({dt4:.1f} s); the other cell\'s engine child left alone; a record that '
          f'cannot be read left as it is; the child subreaper setting restored (off, on)')


def _next_run_id(rec):
    """Waits until a further run of this process has an id of its own (the step, the second, the host and the pid)."""
    while time.strftime('%Y%m%dT%H%M%SZ', time.gmtime()) in rec['run_id']:
        time.sleep(0.05)


def test_earlier_records():
    """The channel of 18 MHz's worker breaks, V's outcome unsent, in a rerun over an earlier run's records: the units that do
    not open in the rerun keep theirs (deep_step._read_notes says which opened)."""
    from exopipe.phase3.config import CFG
    from exopipe.phase3.core import record as R
    from exopipe.phase3.lib.search import deep_step as DS
    two, night, res = CELLS[:2], '2026-12-12', []
    V, I = '00h_18MHz_V', '00h_18MHz_I'
    saved = DS.preflight, DS.input_paths, DS._BROKE_GRACE_S, DS._last_register_row, getattr(CFG, 'allow_key', None)
    block = []                             # units whose --resume probe waits: nothing has opened when the channel breaks

    def preflight(it, ctx, **kw):
        if it.name in block:
            CHAN['conn'].send_bytes(b'junk')
            time.sleep(60)
        if it.name == I and ctx['behavior'].get(I):
            raise R.Refusal('synthetic: its inputs changed')     # I is not resumed: it runs again
        return dict(admitted=None)
    DS.preflight, DS.input_paths = preflight, lambda it, pf: ([], [])
    DS._last_register_row = lambda p, cell: saved[3](p, cell) if p.startswith(ROOT + os.sep) else None    # no production register

    def case(tag, beh, grace=None, perhour=False):
        """The rerun: (its run, {unit: its record's text (before, after)}), V's record checked."""
        kw = dict(cells=two, rows=1, night=night if perhour else None)
        run, ctx, items, err, *_x = _go(2, tag, {}, **kw)
        assert err is None and {u.status for u in run.units} == {'done'}, (tag, err, _units(run))
        if perhour:                        # each unit's published attempt holds image rows of its night
            for it in items:
                att = DS._last_register_row(os.path.join(ctx['out'], f'published_{it.stokes}.csv'), it.cell)[1]
                d = os.path.join(ctx['out'], 'attempts', f'{it.cell}_{it.stokes}_{att}', 'transients', 'Run_P3S5')
                os.makedirs(d)
                with open(os.path.join(d, 'v_deep_images.csv'), 'w') as fh:
                    fh.write(f'date,stokes\n{night},{it.stokes}\n')
            os.remove(R.record_path(ctx['out'], 'search', items[1].name))        # I: never reached by the hour's first run
        paths = {it.name: R.record_path(ctx['out'], 'search', it.name) for it in items}
        text = {n: open(p).read() if os.path.exists(p) else None for n, p in paths.items()}
        _next_run_id(json.loads(text[items[0].name]))
        DS._BROKE_GRACE_S = grace or saved[2]
        buf = io.StringIO()
        try:
            with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
                run, ctx, items, err, dt, *_x = _go(2, tag, beh, keep=True, resume=not perhour, **kw)
        finally:
            DS._BROKE_GRACE_S = saved[2]
        left = _end_left([r[2] for r in _read_log(ctx['log']) if r[0] == 'child'])
        assert not left and type(err) is RuntimeError and 'without its end message' in str(err), (tag, left, repr(err))
        workers = [int(ln.rsplit(' ', 1)[1]) for ln in buf.getvalue().splitlines() if ' on cell worker pid ' in ln]
        assert workers and not _maps_left(workers), (tag, workers, _maps_left(workers))
        now = {n: open(p).read() if os.path.exists(p) else None for n, p in paths.items()}
        v = items[0]
        assert now[v.name] == text[v.name], (tag, 'the done record of a unit that did not open was overwritten', now[v.name])
        if perhour:
            assert DS.perhour_done(v, ctx['out'], 'P3S5'), tag           # a further per-hour rerun lets it stand again
        else:
            ok, why = run.resume_check(v.name, inputs=[], admitted=None)
            assert ok, (tag, why)
        res.append(f'{tag} {dt:.1f} s')
        return run, {n: (text[n], now[n]) for n in text}

    try:
        own, by_step = {'child_s': 30, 'rollback_s': 0.5, 'breaks': True}, {'child_s': 30, 'rollback_s': 20, 'breaks': True}
        # V skipped by --resume; I open, rolled back and recorded by its worker; then I's rollback cut by SIGKILL; then a
        # per-hour rerun: V stands. Each: V in the run as the worker had it, I 'interrupted', this run's record of I
        for tag, beh, kw in (('resume', own, {}), ('resume_cut', by_step, {'grace': 1.0}),
                             ('perhour', own, {'perhour': True}), ('perhour_cut', by_step, {'perhour': True, 'grace': 1.0})):
            CFG.allow_key = DS.PERHOUR_KEY if kw.get('perhour') else saved[4]
            i = f'{I}_{night}' if kw.get('perhour') else I
            v = f'{V}_{night}' if kw.get('perhour') else V
            run, recs = case(tag, {v: {'unsent': True}, i: beh}, **kw)
            got = _units(run)
            assert [x[:2] for x in got[:2]] == [(v, 'skipped-valid'), (i, 'error')] and got[1][2] == 'interrupted', (tag, got)
            assert got[0][2].startswith('done by the hour' if kw.get('perhour') else 'record done'), (tag, got[0])
            assert {x[1] for x in got[2:]} <= {'skipped-valid'}, (tag, got)      # the other cell's, when it had started
            rec = json.loads(recs[i][1])
            assert rec['run_id'] == run.run_id and rec['status'] == 'error' and rec['reason'] == 'interrupted', (tag, rec)
            assert any("recorded by the step's process" in x for x in rec['notes']) == (beh is by_step), (tag, rec['notes'])
        CFG.allow_key = saved[4]
        # the worker's first message unreadable while nothing has opened: at V's probe (nothing to say of V or I), at I's
        # (V skipped): no record touched
        for tag, unit, want in (('first_message', V, []), ('first_message_I', I, [(V, 'skipped-valid')])):
            block[:] = [unit]
            run, recs = case(tag, {V: {'unsent': True}})
            assert recs[I][0] == recs[I][1], (tag, recs[I])
            assert [x[:2] for x in _units(run) if x[0] in (V, I)] == want, (tag, _units(run))
    finally:
        DS.preflight, DS.input_paths, DS._BROKE_GRACE_S, DS._last_register_row, CFG.allow_key = saved
    print(f'PASS earlier records: a broken channel in a rerun over done records: the unit that --resume skips or that stands in '
          f'the per-hour rerun keeps its done record (still valid) and is in the run as skipped-valid, the open one is '
          f'recorded interrupted by its worker or, its rollback cut, by the step; nothing opened: no record touched '
          f'({", ".join(res)})')


STEP = r'''
import json, os, signal, subprocess, sys, time
signal.signal(signal.SIGINT, signal.default_int_handler)   # Ctrl-C raises, also when the harness started it ignored
sys.path.insert(0, sys.argv[1])
sys.path.insert(0, os.path.join(sys.argv[1], 'tests'))
import test_search_deep_parallel as T
from exopipe.phase3 import cli
from exopipe.phase3.core import fallback
from exopipe.phase3.lib.search import deep_step as DS
fallback.export_env()
T._patch()
if os.environ.get('TDP_STOP'):
    DS._STOP_S = float(os.environ['TDP_STOP'])
if os.environ.get('TDP_SIGINT_WAIT'):
    DS._SIGINT_WAIT_S = float(os.environ['TDP_SIGINT_WAIT'])
beh = {f'{c}_V': dict(child_s=120, **json.loads(os.environ['TDP_BEH'])) for c in T.CELLS}
run, ctx, items = T._setup(os.environ['TDP_TAG'], beh, rows=1)
if os.environ.get('TDP_BROKE'):
    unit, when = os.environ['TDP_BROKE'].split(':')
    beh[unit][when] = True
if os.environ.get('TDP_HOOK') == 'stray':        # a child of the step's own that ignores SIGTERM: its handler ends it, by SIGKILL
    T._log(ctx['log'], ['stray', '', subprocess.Popen(['bash', '-c', 'trap "" TERM; exec sleep 120']).pid])
if os.environ.get('TDP_HOOK') == 'late':         # found catching SIGTERM just before its handler ran, sent the step's just after
    DS._term_caught = lambda pid: time.sleep(1.5) or True
if os.environ.get('TDP_HOOK') == 'sigint_orphans':       # Ctrl-C once the first SIGKILLed worker's orphans are ended
    real, seen = cli._end_descendants, []

    def _end_descendants(*a, **kw):
        real(*a, **kw)
        if kw.get('tag') == 'ORPHANS' and not seen:
            seen.append(1)
            print('CTRL-C', flush=True)
            os.kill(os.getpid(), signal.SIGINT)
    cli._end_descendants = _end_descendants
print('READY', os.getpid(), ctx['log'], flush=True)
try:
    with cli._sigterm_interrupts('search'):
        DS.run_cells_parallel(run, ctx, DS.cell_groups(items), ['detect'], 'scratch', 2)
    print('NOT INTERRUPTED', flush=True)
except KeyboardInterrupt as e:
    print('EXC', type(e).__name__, flush=True)
print('UNITS', json.dumps([(u.name, u.status, u.reason) for u in run.units]), flush=True)
'''


def _sig_mask(pid, field):
    try:
        with open(f'/proc/{pid}/status') as fh:
            return int([ln for ln in fh if ln.startswith(field + ':')][0].split()[1], 16)
    except (OSError, IndexError, ValueError):
        return 0


def _sigterm_case(tag, beh, stop=None, sig=signal.SIGTERM, group=False, sigint_wait=None, broke=None, then=None, hook=None):
    """The step (STEP, a fresh interpreter, 2 cell workers) interrupted by one signal ``sig`` - to its own process, or to its
    whole process group (``group``: as Slurm or a terminal's Ctrl-C sends it) - once both running units' engine children run;
    ``then``: (seconds, signal) a second signal to the step's process that long after the first; ``broke``: '<unit>:breaks'
    or '<unit>:breaks_rollback', the unit whose worker's channel breaks once its engine child runs, or in its rollback;
    ``hook``: STEP's; ``stop``: deep_step._STOP_S: (seconds from the first signal to its end, its stdout, its stderr, its log
    rows, its --out, its pid, the time of the first signal)."""
    env = dict(os.environ, TDP_ROOT=ROOT, TDP_TAG=tag, PYTHONPATH=REPO, TDP_BEH=json.dumps(beh))
    if stop is not None:
        env['TDP_STOP'] = str(stop)
    if broke is not None:
        env['TDP_BROKE'] = broke
    if hook is not None:
        env['TDP_HOOK'] = hook
    if sigint_wait is not None:
        env['TDP_SIGINT_WAIT'] = str(sigint_wait)
    p = subprocess.Popen([sys.executable, '-c', STEP, REPO], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                         env=env, start_new_session=True)
    first = p.stdout.readline().split()
    assert first and first[0] == 'READY', (first, p.stderr.read() if p.poll() is not None else '')
    log = first[2]
    t_end = time.time() + 60
    while time.time() < t_end and len([r for r in _read_log(log) if r[0] == 'child']) < 2:
        time.sleep(0.1)
    rows = _read_log(log)
    kids = [r[2] for r in rows if r[0] == 'child']
    assert len(kids) == 2, rows
    time.sleep(0.5)
    if hook == 'stray':
        kids = [r[2] for r in rows if r[0] == 'stray']
    if beh.get('child_ignores_term') or hook == 'stray':   # these ignore SIGTERM (bash's trap "" TERM, then exec sleep)
        t_end = time.time() + 10
        while time.time() < t_end and not all(_sig_mask(k, 'SigIgn') >> (signal.SIGTERM - 1) & 1 for k in kids):
            time.sleep(0.05)
        assert all(_sig_mask(k, 'SigIgn') >> (signal.SIGTERM - 1) & 1 for k in kids), kids
    t0 = time.time()
    if group:
        os.killpg(p.pid, sig)              # the step leads its own process group (start_new_session)
    else:
        os.kill(p.pid, sig)                # the step's process only, as the driver forwards SIGTERM (core/driver.py _Term)
    if then is not None:
        time.sleep(then[0])
        os.kill(p.pid, then[1])
    out, err = p.communicate(timeout=90)
    return time.time() - t0, out, err, _read_log(log), os.path.join(ROOT, tag, 'out'), p.pid, t0


def test_sigterm():
    from exopipe.phase3.core import record
    res = []
    T, I = signal.SIGTERM, signal.SIGINT
    for tag, beh, kw in (('sigterm', {}, {}), ('sigterm_ignore', {'child_ignores_term': True}, {}),
                         ('sigterm_rollback', {'rollback_s': 7}, {}), ('sigterm_grace', {'rollback_s': 30}, {'stop': 8.0}),
                         ('sigterm_pool', {'idle_pool': True}, {}), ('sigterm_group', {'rollback_s': 3}, {'group': True}),
                         ('sigterm_group_late', {'rollback_s': 6}, {'group': True, 'hook': 'late'}),
                         ('sigint_group', {}, {'sig': I, 'group': True}), ('sigint_step', {}, {'sig': I, 'sigint_wait': 1.0}),
                         ('sigterm_stray', {'rollback_s': 30}, {'hook': 'stray', 'stop': 10.0}),
                         ('sigterm_broke', {'rollback_s': 4}, {'broke': '00h_23MHz_V:breaks'}),
                         ('sigterm_breaks', {'rollback_s': 4}, {'broke': '00h_23MHz_V:breaks_rollback'}),
                         ('sigterm_broke_budget', {'rollback_s': 30, 'rollback_child': True},
                          {'broke': '00h_23MHz_V:breaks', 'stop': 10.0}),
                         ('sigterm_sigint_last', {'rollback_s': 30}, {'hook': 'sigint_orphans', 'stop': 8.0}),
                         ('sigint_broke', {'rollback_s': 2}, {'broke': '00h_23MHz_V:breaks', 'sig': I, 'sigint_wait': 2.0}),
                         ('sigint_sigterm_broke', {'rollback_s': 30}, {'broke': '00h_23MHz_V:breaks', 'sig': I,
                                                                       'sigint_wait': 30.0, 'then': (1.0, T), 'stop': 10.0}),
                         ('sigint_then_sigterm', {'rollback_s': 2}, {'sig': I, 'sigint_wait': 20.0, 'then': (1.0, T)}),
                         ('sigterm_then_sigint', {'rollback_s': 3}, {'then': (1.0, I)})):
        dt, out, err, rows, outd, step, t0 = _sigterm_case(tag, beh, **kw)
        starts = sorted(r[1] for r in rows if r[0] == 'start')
        assert starts == ['00h_18MHz_V', '00h_23MHz_V'], (tag, starts, err[-2000:])
        exc = 'KeyboardInterrupt' if kw.get('sig') == I else 'Terminated'
        assert f'EXC {exc}' in out, (tag, out, err[-2000:])
        units = json.loads([ln for ln in out.splitlines() if ln.startswith('UNITS ')][0][6:])
        assert sorted(units) == [['00h_18MHz_V', 'error', 'interrupted'], ['00h_23MHz_V', 'error', 'interrupted']], (tag, units)
        # the workers SIGKILLed at the end of the (shortened) stop: the step records their units
        by_step = tag in ('sigterm_grace', 'sigterm_stray', 'sigterm_broke_budget', 'sigterm_sigint_last', 'sigint_sigterm_broke')
        for n in ('00h_18MHz_V', '00h_23MHz_V'):
            rec = record.load_record(outd, 'search', n)
            assert rec['status'] == 'error' and rec['reason'] == 'interrupted', (tag, n, rec['status'], rec['reason'])
            assert any("recorded by the step's process" in x for x in rec['notes']) == by_step, (tag, n, rec['notes'], err[-3000:])
        ends = [r for r in rows if r[0] == 'rollback-end']
        if tag in ('sigterm_rollback', 'sigterm_group', 'sigterm_group_late', 'sigint_then_sigterm', 'sigterm_then_sigint'):
            assert len(ends) == 2 and dt < 30, (tag, ends, dt)
        elif tag == 'sigterm_broke':       # both rollbacks at once (4 s each), the broken one's within its grace
            assert len(ends) == 2 and dt < 6.5 and 'its channel broke' in out, (tag, ends, dt, out[-1500:])
        elif tag == 'sigterm_breaks':      # the step's SIGTERM came before: the rollback has its grace all the same
            assert len(ends) == 2 and dt < 7 and 'SIGTERM sent before, SIGKILL after' in out, (tag, ends, dt, out[-1500:])
        elif tag == 'sigterm_stray':       # the handler's 5 s for the step's own stray child are inside the 10 s stop
            assert not ends and 7 <= dt < 11.5 and 'SIGKILL' in out, (tag, ends, dt, out[-1500:], err[-3000:])
        elif tag == 'sigterm_sigint_last':    # Ctrl-C while the SIGKILLed workers are joined: both are, and the stop's own end
            assert not ends and 'CTRL-C' in out and 5 <= dt < 9.5, (tag, ends, dt, out[-1500:])
        elif tag == 'sigint_broke':        # Ctrl-C is no SIGTERM: the other worker gets its own after the grace + _SIGINT_WAIT_S
            t = [r[3] for r in rows if r[0] == 'rollback' and r[1] == '00h_18MHz_V'][0] - t0
            assert len(ends) == 2 and 2.5 < t < 10, (tag, ends, t, dt, out[-1500:])
        elif tag == 'sigint_sigterm_broke':   # the stop starts at the SIGTERM (1 s): no further _SIGINT_WAIT_S (30 s) after it
            assert not ends and 8 <= dt < 12.5, (tag, ends, dt, out[-1500:])
        elif tag == 'sigterm_broke_budget':   # SIGKILL 8 s after the SIGTERM, then what they left: all within the 10 s stop
            assert not ends and 7 <= dt < 11.5 and 'its channel broke' in out, (tag, ends, dt, out[-1500:], err[-3000:])
        elif tag == 'sigterm_grace':
            assert not ends and 'SIGKILL' in out and 5 <= dt < 20, (tag, ends, dt, out[-1500:])
        elif tag == 'sigterm_ignore':
            assert 4.5 <= dt < 20, (tag, dt)           # the worker's handler: SIGTERM, then SIGKILL after cli._CHILD_TERM_S
        elif tag == 'sigint_step':                     # the workers did not get it: SIGTERM after _SIGINT_WAIT_S
            assert out.count('SIGTERM to the cell worker') == 2 and 1 <= dt < 20, (tag, dt, out[-1500:])
        else:
            assert dt < 20, (tag, dt)
        if tag == 'sigterm_group_late':    # both workers were in their rollbacks when the step's own SIGTERM came
            assert out.count('SIGTERM to the cell worker') == 2, (tag, out[-1500:])
        if tag in ('sigterm', 'sigterm_pool', 'sigterm_group', 'sigterm_group_late', 'sigint_group'):
            assert 'SIGKILL' not in out, (tag, out[-1500:])
        workers = {r[2] for r in rows if r[0] == 'start'}
        kids = {r[2] for r in rows if r[0] in ('child', 'rollback-child', 'stray')} | {q for r in rows if r[0] == 'pool' for q in r[2]}
        assert kw.get('hook') != 'stray' or [r for r in rows if r[0] == 'stray'], (tag, rows)
        if tag == 'sigterm_broke_budget':
            assert len([r for r in rows if r[0] == 'rollback-child']) == 2, (tag, rows)
        time.sleep(0.5)
        left = [q for q in workers | kids if os.path.exists(f'/proc/{q}')
                and open(f'/proc/{q}/stat').read().rsplit(')', 1)[1].split()[0] != 'Z']
        assert not left, (tag, left)
        assert not _maps_left(workers | {step}), (tag, _maps_left(workers | {step}))      # the step's own as well
        res.append(f'{tag} {dt:.1f} s')
    print(f'PASS sigterm: Terminated (KeyboardInterrupt after Ctrl-C); 2 units started, none after; both recorded interrupted '
          f'(record and run) by their worker (an engine child ignoring SIGTERM, a 7 s rollback, an idle fork pool, the signal '
          f'to the whole group, also with the step\'s own SIGTERM after the worker\'s handler has run, Ctrl-C to the group or to the step only, a broken channel just before or in the rollback, '
          f'Ctrl-C then SIGTERM, SIGTERM then Ctrl-C), by the step at the end of the stop (also with a stray child of the '
          f'step\'s that ignores SIGTERM, a broken channel and children that ignore SIGTERM, Ctrl-C while the killed workers '
          f'are joined: within the stop); no worker, child, pool worker or map file left ({", ".join(res)})')


def test_unit_workers():
    from exopipe.phase3.config import CFG
    from exopipe.phase3.core.record import Refusal
    from exopipe.phase3.lib.search import deep_step as DS
    items = [DS.Item(c, s, 'bulk') for c in CELLS for s in ('V', 'I')]
    g = DS.cell_groups(items)
    assert [[it.name for it in x] for x in g] == [[f'{c}_V', f'{c}_I'] for c in CELLS]
    run = types.SimpleNamespace(dry_run=False)
    a = types.SimpleNamespace(workers=None)
    dflt = CFG.search_run.UNIT_WORKERS
    assert 1 <= dflt <= DS.UNIT_WORKERS_MAX and DS.unit_workers(a, run, ['detect'], g) == min(dflt, len(g))
    CFG.search_run.UNIT_WORKERS = 2                                 # without --workers the default is the config's
    try:
        assert DS.unit_workers(a, run, ['detect'], g) == 2
    finally:
        CFG.search_run.UNIT_WORKERS = dflt
    assert DS.unit_workers(types.SimpleNamespace(workers=5), run, ['detect'], g) == 4      # never more than the cells
    assert DS.unit_workers(types.SimpleNamespace(workers=3), types.SimpleNamespace(dry_run=True), ['detect'], g) == 1
    assert DS.unit_workers(types.SimpleNamespace(workers=3), run, ['preflight'], g) == 1
    assert DS.unit_workers(types.SimpleNamespace(workers=3), run, ['detect'], g[:1]) == 1
    two = DS.cell_groups(items[:2] + items[2:4] + items[:2])
    assert DS.unit_workers(types.SimpleNamespace(workers=3), run, ['detect'], two) == 1
    for bad in (7, 0, -1, 'x'):
        try:
            DS.unit_workers(types.SimpleNamespace(workers=bad), run, ['detect'], g)
            raise AssertionError(f'--workers {bad} not refused')
        except Refusal:
            pass
    from exopipe.phase3 import cli
    assert DS._STOP_S <= 25 and cli._CHILD_TERM_S < DS._STOP_S - DS._KILL_S and DS._KILL_S >= 1, (DS._STOP_S, DS._KILL_S)
    print(f'PASS unit_workers: plans and a cell in two groups serial; 1..6; the default is the config\'s ({dflt}); at most one '
          f'worker per cell; the whole stop within {DS._STOP_S:.0f} s (Slurm\'s KillWait: 30 s)')


OWN_TREE = r'''
import subprocess, sys
sys.path.insert(0, sys.argv[1])
from exopipe.phase3 import cli
a, b = subprocess.Popen(['sleep', '30']), subprocess.Popen(['sleep', '30'])
cli.own_tree(a.pid)
cli.own_tree(b.pid)
cli._OWN_TREES[b.pid] -= 1      # b's pid registered with another start time: the pid of a process that has since ended
cli._end_descendants('test', 'registration check')
print('ALIVE', a.poll() is None, b.poll() is None, flush=True)
a.kill()
a.wait()
b.wait()
'''


def test_own_tree():
    r = subprocess.run([sys.executable, '-c', OWN_TREE, REPO], capture_output=True, text=True, timeout=60)
    assert r.returncode == 0 and 'ALIVE True False' in r.stdout, (r.stdout, r.stderr[-2000:])
    print('PASS own_tree: a registered process is left alone by cli._end_descendants; one whose start time differs (its pid '
          'taken again) is not')


def main():
    os.makedirs(ROOT, exist_ok=True)
    from exopipe.phase3.core import fallback
    fallback.export_env()                  # as cli.main: the step's policies and its own map refusal file
    _patch()
    try:
        test_unit_workers()
        test_own_tree()
        test_parity_and_parallel()
        test_error_stops_dispatch()
        test_exit_order()
        test_killed_worker()
        test_earlier_records()
        test_memory_hold()
        test_sigterm()
    finally:
        shutil.rmtree(ROOT, ignore_errors=True)
    print('ALL 9 PASSED')


def test_all():                            # pytest
    main()


if __name__ == '__main__':
    main()
