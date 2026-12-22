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
    the run's units in run order, the run summaries equal, each fallback event counted once in its unit (the pool worker's and
    the subprocess's map refusal included) and the hygiene's outside the units, the cells' flow work removed.
 2. parallel: with 3 workers cells overlap in time, each cell's units run in one worker other than the step's process, V ends
    before I starts in every cell, and every unit held its cell lock.
 3. register appends: 8 units x 200 rows appended under the lock from 3 processes: every row intact, none lost or repeated.
 4. an error in one cell: its I unit never runs, no further cell starts, the cell running beside it finishes and is kept, the
    step raises the error (exit 1), as the serial loop stops at its error.
 5. SIGTERM under the CLI's handler (a fresh interpreter): the step ends with Terminated within seconds, no further unit
    starts, each running unit is recorded 'interrupted' (status error) in its record and in the step's run, and no worker or
    unit child process is left.
 6. memory: while the node's MemAvailable (stubbed) is below search_run.UNIT_WORKERS_MIN_AVAIL_GIB no further cell starts
    (one cell at a time, every unit done); the other checks stub it above.
 7. unit_workers: a plan (--dry-run, --stages preflight) and a cell in two groups run serially; --workers above 6 or below 1
    is refused; the default is the config's search_run.UNIT_WORKERS; never more workers than cells.

Run standalone: python tests/test_search_deep_parallel.py
"""
import fcntl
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
    if beh.get('child_s'):                 # an engine child: SIGTERM test
        p = subprocess.Popen(['sleep', str(beh['child_s'])])
        _log(ctx['log'], ['child', it.name, p.pid])
        try:
            p.wait()
        finally:
            if p.poll() is None:
                p.kill()
                p.wait()
    time.sleep(beh.get('sleep', 0.4))
    if beh.get('error'):
        raise RuntimeError(f'synthetic engine error in {it.name}')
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
    with open(p, 'w') as fh:
        fh.write(f'{it.cell},{it.stokes}\n')
    u.add_output(p, 'csv_table', test=False)
    ctx.setdefault('published', {}).setdefault(it.cell, set()).add(it.stokes)
    _log(ctx['log'], ['end', it.name, os.getpid(), time.time()])
    return {}


def _setup(tag, behavior=None, cells=CELLS, rows=ROWS):
    from exopipe.phase3.config import CFG
    from exopipe.phase3.core import record
    from exopipe.phase3.lib.search import deep_step as DS
    base = os.path.join(ROOT, tag)
    shutil.rmtree(base, ignore_errors=True)
    out, fr = os.path.join(base, 'out'), os.path.join(base, 'flow')
    for c in cells:
        os.makedirs(os.path.join(fr, c), exist_ok=True)
    os.makedirs(out, exist_ok=True)
    ctx = dict(out=out, flow_root=fr, attempts=os.path.join(base, 'attempts'), tmp=os.path.join(base, 'tmp'), dry_run=False,
               keep_work=False, label='P3S5', log=os.path.join(base, 'log.jsonl'), behavior=behavior or {}, rows=rows)
    os.makedirs(ctx['attempts'], exist_ok=True)
    items = [DS.Item(c, s, 'bulk') for c in cells for s in ('V', 'I')]
    run = record.Run('search', ['exopipe3 search', '--tier', 'deep'], out, CFG)
    return run, ctx, items


MEM = {'gib': 1000.0}                      # the node's MemAvailable as the dispatcher reads it (a CI runner has less than the floor)


def _patch():
    from exopipe.phase3.core import fallback
    from exopipe.phase3.lib.search import deep_step as DS
    DS.run_unit = fake_run_unit
    DS.mem_available_gib = lambda: MEM['gib']
    real = DS.hygiene

    def hygiene(ctx, cell):                # a fallback site outside every unit (in the cell's worker)
        fallback.site(_key(), f'hygiene {cell}')
        real(ctx, cell)
    if not getattr(DS.hygiene, '_test', False):
        hygiene._test = True
        DS.hygiene = hygiene


def _go(workers, tag, behavior=None, cells=CELLS, rows=ROWS):
    from exopipe.phase3.lib.search import deep_step as DS
    run, ctx, items = _setup(tag, behavior, cells, rows)
    groups = DS.cell_groups(items)
    err = None
    t0 = time.time()
    try:
        if workers > 1:
            DS.run_cells_parallel(run, ctx, groups, ['preflight', 'detect', 'fit', 'verify', 'publish'], 'scratch', workers)
        else:
            for g in groups:
                DS.run_cell(run, ctx, g, ['preflight', 'detect', 'fit', 'verify', 'publish'], 'scratch')
    except Exception as e:                 # noqa: BLE001 - the step's exception, checked by the caller
        err = e
    dt = time.time() - t0
    summ = run.write_summary()
    return run, ctx, items, err, dt, summ, run.fallback_outside()   # before the next run's events


def _norm_record(rec, out):
    rec = json.loads(json.dumps(rec).replace(out, '<OUT>'))
    for k in ('run_id', 'started', 'finished', 'wall_s', 'pid', 'code', 'code_files'):
        rec.pop(k, None)
    return rec


def _register(out, s):
    p = os.path.join(out, f'published_{s}.csv')
    return open(p).read().split('\n')[:-1] if os.path.exists(p) else []


def test_parity_and_parallel():
    from exopipe.phase3.core import record
    beh = {'00h_23MHz_V': {'map': True}, '00h_Blue_V': {'sleep': 1.2}}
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
    print(f'PASS parallel: {overlap} units at once, one worker per cell ({len(pids)} pids, none the step\'s), V before I in '
          f'every cell, the cell lock held in every unit')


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


def test_memory_hold():
    from exopipe.phase3.config import CFG
    from exopipe.phase3.lib.search import deep_step as DS
    import io, contextlib
    floor = CFG.search_run.UNIT_WORKERS_MIN_AVAIL_GIB
    MEM['gib'] = floor - 0.5
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf):
            run, ctx, items, err, dt, _s, _o = _go(3, 'memhold', {}, rows=2)
    finally:
        MEM['gib'] = 1000.0
    assert err is None and [u.status for u in run.units] == ['done'] * len(items), (err, [u.status for u in run.units])
    log = _read_log(ctx['log'])
    st = {r[1]: r[3] for r in log if r[0] == 'start'}
    en = {r[1]: r[3] for r in log if r[0] == 'end'}
    iv = sorted((st[n], en[n]) for n in en)
    overlap = max(sum(1 for a, b in iv if a <= t < b) for t, _ in iv)
    assert overlap == 1, iv
    assert 'no further cell starts until it is back' in buf.getvalue(), buf.getvalue()[-1000:]
    print(f'PASS memory: MemAvailable below search_run.UNIT_WORKERS_MIN_AVAIL_GIB ({floor} GiB): one cell at a time, every '
          f'unit done, the hold printed once')


STEP = r'''
import json, os, sys
sys.path.insert(0, sys.argv[1])
sys.path.insert(0, os.path.join(sys.argv[1], 'tests'))
import test_search_deep_parallel as T
from exopipe.phase3 import cli
from exopipe.phase3.core import fallback
from exopipe.phase3.lib.search import deep_step as DS
fallback.export_env()
T._patch()
beh = {f'{c}_V': {'child_s': 120} for c in T.CELLS}
run, ctx, items = T._setup(os.environ['TDP_TAG'], beh, rows=1)
print('READY', os.getpid(), ctx['log'], flush=True)
try:
    with cli._sigterm_interrupts('search'):
        DS.run_cells_parallel(run, ctx, DS.cell_groups(items), ['detect'], 'scratch', 2)
    print('NOT INTERRUPTED', flush=True)
except KeyboardInterrupt as e:
    print('EXC', type(e).__name__, flush=True)
print('UNITS', json.dumps([(u.name, u.status, u.reason) for u in run.units]), flush=True)
'''


def test_sigterm():
    from exopipe.phase3.core import record
    tag = 'sigterm'
    env = dict(os.environ, TDP_ROOT=ROOT, TDP_TAG=tag, PYTHONPATH=REPO)
    p = subprocess.Popen([sys.executable, '-c', STEP, REPO], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                         env=env, start_new_session=True)
    first = p.stdout.readline().split()
    assert first and first[0] == 'READY', (first, p.stderr.read() if p.poll() is not None else '')
    log = first[2]
    t_end = time.time() + 60
    while time.time() < t_end and len([r for r in _read_log(log) if r[0] == 'child']) < 2:
        time.sleep(0.1)
    rows = _read_log(log)
    assert len([r for r in rows if r[0] == 'child']) == 2, rows
    time.sleep(0.5)
    t0 = time.time()
    os.kill(p.pid, signal.SIGTERM)
    out, err = p.communicate(timeout=60)
    dt = time.time() - t0
    rows = _read_log(log)
    starts = sorted(r[1] for r in rows if r[0] == 'start')
    assert starts == ['00h_18MHz_V', '00h_23MHz_V'], (starts, err[-2000:])
    assert 'EXC Terminated' in out, (out, err[-2000:])
    units = json.loads([ln for ln in out.splitlines() if ln.startswith('UNITS ')][0][6:])
    assert sorted(units) == [['00h_18MHz_V', 'error', 'interrupted'], ['00h_23MHz_V', 'error', 'interrupted']], units
    outd = os.path.join(ROOT, tag, 'out')
    for n in ('00h_18MHz_V', '00h_23MHz_V'):
        rec = record.load_record(outd, 'search', n)
        assert rec['status'] == 'error' and rec['reason'] == 'interrupted', (n, rec['status'], rec['reason'])
    workers = {r[2] for r in rows if r[0] == 'start'}
    kids = {r[2] for r in rows if r[0] == 'child'}
    time.sleep(0.5)
    left = [q for q in workers | kids if os.path.exists(f'/proc/{q}')
            and open(f'/proc/{q}/stat').read().rsplit(')', 1)[1].split()[0] != 'Z']
    assert not left, left
    assert dt < 20, dt
    print(f'PASS sigterm: ended {dt:.1f} s after the signal with Terminated; 2 units started, none after; both recorded '
          f'interrupted (record and run); no worker or child left')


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
    print(f'PASS unit_workers: plans and a cell in two groups serial; 1..6; the default is the config\'s ({dflt}); at most one '
          f'worker per cell')


def main():
    os.makedirs(ROOT, exist_ok=True)
    from exopipe.phase3.core import fallback
    fallback.export_env()                  # as cli.main: the step's policies and its own map refusal file
    _patch()
    try:
        test_unit_workers()
        test_parity_and_parallel()
        test_error_stops_dispatch()
        test_memory_hold()
        test_sigterm()
    finally:
        shutil.rmtree(ROOT, ignore_errors=True)
    print('ALL 5 PASSED')


def test_all():                            # pytest
    main()


if __name__ == '__main__':
    main()
