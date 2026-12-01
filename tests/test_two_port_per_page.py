#!/usr/bin/env python3
"""Tests of the two-port server's fix of the 2026-12-01 hub outage (lib/serve/two_port.py, lib/serve/page_index_guard.py):
data-free, plain checks, runnable with python, about a minute.

    NUMPY_MADVISE_HUGEPAGE=0 /opt/devel/pipeline/envs/py38_orca_nkosogor/bin/python3 tests/test_two_port_per_page.py

The outage: one backend process per code tree; the build of p8987 held its process-wide build lock for more than 8 h while it
read 630,931 folders one by one (its folder index was stale), every other page of the tree queued behind it, and requests
ended at the front's 900 s forward timeout with 502.

1. One backend per page (front + real backend processes on a private socket directory, no TCP port): while one page builds
   slowly, another page answers 200 at once; the slow page answers 503 "being built, since <UTC>" with Retry-After within the
   build wait, its build goes on and it answers 200 once built; a POST to it meanwhile is 503 with nothing recorded. The cap:
   past max_backends the least recently used idle backend is stopped; when every backend is in use (a build under way) the
   request is 503 "busy", never a hang; once the build ended the request is served. Idle backends are stopped after idle_s
   and started again on the next request; a building backend is never stopped. A render longer than the forward timeout is
   answered 504 (an HTML page), never a hang.
2. The labels lock is a FILE lock in the labels directory (flock, held for the whole read-modify-write): two OS processes
   writing labels concurrently, each through post_lock, lose no line and a reader that takes the lock never sees a partial
   file; the same writers without the lock lose or break lines (the control: the test can see the defect it guards). Through
   the front: two pages of one labels directory in two backend processes, concurrent POSTs, every label written whole. A POST
   that cannot get its lock within LABEL_LOCK_WAIT_S is answered 503, nothing recorded.
3. Requests never hang (in-process Store): a page being built answers 503 within build_wait_s; a built page answers at once
   while its rebuild runs (stale-while-rebuild), and a fresh GET then is 503 within the wait, 200 once rebuilt.
4. The page-index guard (a synthetic page with production's _page_index interface, a fake index builder beside it): a page
   whose index leaves at most SERIAL_MAX folders to read one by one is built unchanged, no builder run; one that leaves more
   has the builder run once (--run, --workers 6, --catalog-dir, --out under P3_PAGE_INDEX_ROOT) and builds on the new index;
   two pages of one run rebuild it once; a builder that fails, an index still stale after a rebuild and a missing builder are
   refused with 503 naming the index and the command that rebuilds it, and a refused index is not rebuilt again within
   RETRY_S; the page never reads more than SERIAL_MAX folders one by one.
5. GET /_twoport_status on the listeners: per page and listener its state (cold, building since T, built at T, failed with the
   error), its backend's pid and memory (MiB); /_status keeps the build-state protocol (backends with page and tree).
"""
import contextlib
import csv
import fcntl
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import types

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
TMP = os.path.join(tempfile.gettempdir(), 'ex3_tp_pp')   # TMPDIR decides (a cluster run: /fast); short: socket paths in it
# the server's lock and socket directories (XDG_RUNTIME_DIR/two_port_locks ...) inside TMP, for this process and the backends
# it starts: no test touches the node's real ones
os.environ['XDG_RUNTIME_DIR'] = os.path.join(TMP, 'xdg')

from exopipe.phase3.lib.serve import page_index_guard as G   # noqa: E402
from exopipe.phase3.lib.serve import two_port as TP          # noqa: E402

FAILS, N = [], [0]


def check(what, ok, detail=''):
    N[0] += 1
    if not ok:
        FAILS.append(f'{what}: {detail}')
        print('FAIL ', what, detail, flush=True)
    else:
        print('PASS ', what, flush=True)


# a label write as slow and as divisible as it can be: the journal line appended in two pieces, the CSV read, then rewritten
# in place in two pieces - without a lock across writers lines are broken and rows lost
LABEL_WRITE = r'''
def write_label(labels, sid, conf):
    import json, os, time
    os.makedirs(labels, exist_ok=True)
    line = json.dumps({'source_id': sid, 'confidence': conf, 'pad': 'x' * 200}) + '\n'
    with open(os.path.join(labels, 'judgements.jsonl'), 'a') as f:
        f.write(line[:len(line) // 2])
        f.flush()
        time.sleep(0.002)
        f.write(line[len(line) // 2:])
    cp = os.path.join(labels, 'judgements.csv')
    rows = open(cp).read().splitlines() if os.path.exists(cp) else ['source_id,confidence']
    time.sleep(0.002)
    rows.append(f'{sid},{conf}')
    text = '\n'.join(rows) + '\n'
    with open(cp, 'w') as f:
        f.write(text[:len(text) // 2])
        f.flush()
        time.sleep(0.002)
        f.write(text[len(text) // 2:])
'''
exec(LABEL_WRITE)

PAGE = r'''
import argparse, csv, html, json, os, time, urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
INSPECT = False
''' + LABEL_WRITE + r'''

class _Idx:
    def __init__(self, recs):
        self.recs = recs

def _page_index(run_dir, cat_files):
    root = os.environ.get('P3_PAGE_INDEX_ROOT')
    idir = os.path.join(root, os.path.basename(run_dir)) if root else os.path.join(run_dir, 'page_index')
    p = os.path.join(idir, 'state.json')
    if not os.path.exists(p):
        return None
    return _Idx({k: b'r' for k in json.load(open(p))})

class App:
    TITLE = ''
    def __init__(self, labels, serial, n_idx):
        self.labels, self.serial, self.n_idx = labels, serial, n_idx

class Handler(BaseHTTPRequestHandler):
    app = None
    def _send(self, body, code=200):
        self.send_response(code); self.send_header('Content-Type', 'text/html; charset=utf-8')
        self.send_header('Content-Length', str(len(body))); self.end_headers(); self.wfile.write(body)
    def do_GET(self):
        p = urllib.parse.urlparse(self.path).path
        if p == '/sleep':
            time.sleep(3)
        self._send((f'<html><body><h1>{html.escape(App.TITLE)}</h1> pid={os.getpid()} serial={self.app.serial} '
                    f'indexed={self.app.n_idx}</body></html>').encode())
    def do_POST(self):
        if INSPECT:
            self.send_response(403); self.end_headers(); return
        n = int(self.headers.get('Content-Length', 0))
        form = urllib.parse.parse_qs(self.rfile.read(n).decode())
        write_label(self.app.labels, form['source_id'][0], form.get('confidence', [''])[0])
        self.send_response(303); self.send_header('Location', '/'); self.end_headers()
    def log_message(self, *a):
        pass

def main():
    global INSPECT
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', required=True); ap.add_argument('--labels-dir'); ap.add_argument('--title', default='')
    ap.add_argument('--port', type=int, default=1); ap.add_argument('--inspect', action='store_true')
    ap.add_argument('--fail', action='store_true'); ap.add_argument('--slow', type=float, default=0)
    a = ap.parse_args()
    if a.fail:
        raise SystemExit('REFUSING: this page cannot start')
    sf = os.path.join(a.run, 'slow.txt')
    time.sleep(float(open(sf).read()) if os.path.exists(sf) else a.slow)
    cd = os.path.join(a.run, 'catalogs')
    cats = sorted(os.path.join(cd, f) for f in os.listdir(cd)) if os.path.isdir(cd) else []
    serial = n_idx = 0
    if cats:
        idx = _page_index(a.run, cats)            # a module global, looked up at the call (as classify_transients.py)
        need = {r['review_dir'] for c in cats for r in csv.DictReader(open(c))}
        serial = sum(1 for k in need if idx is None or k not in idx.recs)    # the folders it would read one by one
        n_idx = len(idx.recs) if idx is not None else 0
    INSPECT = a.inspect
    App.TITLE = a.title
    Handler.app = App(a.labels_dir or os.path.join(a.run, 'judgements'), serial, n_idx)
    ThreadingHTTPServer(('127.0.0.1', a.port), Handler).serve_forever()
'''

# a stand-in of build_detections_index.py beside the page code: records its argv, removes the manifest, writes the index of
# every folder the catalogs of its --catalog-dir name (atomically) and the manifest last - or fails / writes a partial index
# when the run says so
BUILDER = r'''
import csv, json, os, sys, time
a = sys.argv[1:]
run = a[a.index('--run') + 1]
out = a[a.index('--out') + 1] if '--out' in a else os.path.join(run, 'page_index')
with open(os.path.join(run, 'builder_calls.jsonl'), 'a') as f:
    f.write(json.dumps(a) + '\n')
if os.path.exists(os.path.join(out, 'manifest.json')):
    os.unlink(os.path.join(out, 'manifest.json'))
time.sleep(0.3)
if os.path.exists(os.path.join(run, 'builder_fail')):
    print('REFUSING: the publish marker stands'); sys.exit(2)
dirs = [a[i + 1] for i, x in enumerate(a) if x == '--catalog-dir']
need = sorted({r['review_dir'] for d in dirs for c in sorted(os.listdir(d)) for r in csv.DictReader(open(os.path.join(d, c)))})
if os.path.exists(os.path.join(run, 'builder_partial')):
    need = need[:1]
os.makedirs(out, exist_ok=True)
with open(os.path.join(out, 'state.json.tmp'), 'w') as f:
    json.dump(need, f)
os.replace(os.path.join(out, 'state.json.tmp'), os.path.join(out, 'state.json'))
with open(os.path.join(out, 'manifest.json'), 'w') as f:
    json.dump({'built': time.time()}, f)
print(f'index: {len(need)} folders')
'''


def write_registry(path, pages):
    with open(path + '.tmp', 'w') as f:
        json.dump({'pages': pages}, f)
    os.replace(path + '.tmp', path)
    t = time.time() + 2 * (N[0] + 1)                     # a later modification time at every write (whole seconds kept)
    os.utime(path, (t, t))


def make_run(name, n_folders=0, indexed=None):
    run = os.path.join(TMP, name)
    os.makedirs(run)
    if n_folders:
        os.makedirs(os.path.join(run, 'catalogs'))
        with open(os.path.join(run, 'catalogs', 'I_sources_survivors.csv'), 'w') as f:
            f.write('source_id,review_dir\n' + ''.join(f'J{i},candidates/I/J{i}\n' for i in range(n_folders)))
        if indexed is not None:
            os.makedirs(os.path.join(run, 'page_index'))
            with open(os.path.join(run, 'page_index', 'state.json'), 'w') as f:
                json.dump([f'candidates/I/J{i}' for i in range(indexed)], f)
    return run


def entry(pid, code, run, **kw):
    argv = ['--run', run, '--title', pid] + kw.pop('argv', [])
    return dict({'id': pid, 'kind': 'review', 'code': code, 'argv': argv}, **kw)


def builder_calls(run):
    p = os.path.join(run, 'builder_calls.jsonl')
    return [json.loads(x) for x in open(p)] if os.path.exists(p) else []


# ------------------------------------------------------------------------------------------------------------------------
# 2. the labels lock: two OS processes
# ------------------------------------------------------------------------------------------------------------------------


def writer_main(labels, who, n, locked):
    """A writer process (this file run with --writer): 3 threads of n labels each, every one under post_lock or not."""
    def one(t):
        for i in range(n):
            ctx = TP.post_lock(labels) if locked else contextlib.nullcontext()
            with ctx:
                write_label(labels, f'{who}-{t}-{i}', 'fp')
    ts = [threading.Thread(target=one, args=(t,)) for t in range(3)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    return 0


def read_labels(labels):
    """(journal lines, of them not one whole JSON object, CSV rows, CSV rows not 'id,conf')."""
    jl = open(os.path.join(labels, 'judgements.jsonl')).read().splitlines() if os.path.exists(
        os.path.join(labels, 'judgements.jsonl')) else []
    bad = 0
    for x in jl:
        try:
            json.loads(x)['source_id']
        except (ValueError, KeyError, TypeError):
            bad += 1
    rows = open(os.path.join(labels, 'judgements.csv')).read().splitlines()[1:] if os.path.exists(
        os.path.join(labels, 'judgements.csv')) else []
    badr = sum(1 for r in rows if len(r.split(',')) != 2 or not r.endswith(',fp'))
    return jl, bad, rows, badr


def run_writers(labels, locked, n=15):
    os.makedirs(labels, exist_ok=True)
    stop, seen = threading.Event(), {'reads': 0, 'partial': 0, 'detail': None}

    def monitor():                         # a reader that follows the lock protocol: it never sees a half-written file
        while not stop.is_set():
            with TP.post_lock(labels):
                jl, bad, rows, badr = read_labels(labels)
            seen['reads'] += 1
            if bad or badr or len(rows) != len(jl):
                seen['partial'] += 1
                seen['detail'] = (len(jl), bad, len(rows), badr)
            time.sleep(0.01)
    m = threading.Thread(target=monitor)
    if locked:
        m.start()
    ps = [subprocess.Popen([sys.executable, os.path.abspath(__file__), '--writer', labels, who, str(n), str(int(locked))])
          for who in ('A', 'B')]
    rc = [p.wait(120) for p in ps]
    stop.set()
    if locked:
        m.join()
    return rc, read_labels(labels), seen


def test_labels_lock():
    lab = os.path.join(TMP, 'labels_locked')
    rc, (jl, bad, rows, badr), seen = run_writers(lab, True)
    want = {f'{w}-{t}-{i}' for w in 'AB' for t in range(3) for i in range(15)}
    got_j = {json.loads(x)['source_id'] for x in jl if not bad}
    got_c = {r.split(',')[0] for r in rows}
    check('labels lock: two writer processes x 3 threads x 15 labels under post_lock - all 90 journal lines whole, none lost',
          rc == [0, 0] and len(jl) == 90 and bad == 0 and got_j == want, (rc, len(jl), bad))
    check('labels lock: ... and the read-modify-write CSV has all 90 rows (no row lost to a concurrent rewrite)',
          len(rows) == 90 and badr == 0 and got_c == want, (len(rows), badr))
    check('labels lock: a reader under the lock never saw a partial file (journal lines whole, CSV rows = journal lines)',
          seen['reads'] >= 3 and seen['partial'] == 0, seen)
    check('labels lock: the lock is a file in the labels directory', os.path.exists(os.path.join(lab, TP.LABELS_LOCK_NAME)))
    ctl = os.path.join(TMP, 'labels_unlocked')
    rc, (jl, bad, rows, badr), _ = run_writers(ctl, False)
    check('labels lock (control): the same writers without the lock break journal lines or lose CSV rows',
          rc == [0, 0] and (bad > 0 or len(jl) != 90 or len(rows) < 90 or badr > 0), (len(jl), bad, len(rows), badr))
    # a POST that cannot get its lock within LABEL_LOCK_WAIT_S: 503, nothing recorded
    code = os.path.join(TMP, 'code_lock', 'page.py')
    os.makedirs(os.path.dirname(code))
    open(code, 'w').write(PAGE)
    run = make_run('run_busy')
    labels = os.path.join(run, 'judgements')
    os.makedirs(labels)
    reg = os.path.join(TMP, 'reg_busy.json')
    write_registry(reg, [entry('pbusy', code, run)])
    st = TP.Store(reg)
    s0, _, _ = TP.serve_request(st, False, 'GET', '/p/pbusy/', {})
    fd = TP.open_lock(TP.labels_lock_path(os.path.realpath(labels)))
    fcntl.flock(fd, fcntl.LOCK_EX)                            # another writer holds it
    real = TP.LABEL_LOCK_WAIT_S
    TP.LABEL_LOCK_WAIT_S = 0.5
    try:
        t0 = time.time()
        s, h, b = TP.serve_request(st, False, 'POST', '/p/pbusy/label', {}, b'source_id=J1&confidence=fp')
        dt = time.time() - t0
    finally:
        TP.LABEL_LOCK_WAIT_S = real
        fcntl.flock(fd, fcntl.LOCK_UN)
        os.close(fd)
    check('labels lock: a POST whose lock is held past LABEL_LOCK_WAIT_S is answered 503 with Retry-After, nothing recorded',
          s0 == 200 and s == 503 and b'nothing was recorded' in b and dict(h).get('Retry-After') and dt < 3
          and not os.path.exists(os.path.join(labels, 'judgements.jsonl')), (s0, s, b[:200], dt))
    s, h, b = TP.serve_request(st, False, 'POST', '/p/pbusy/label', {}, b'source_id=J1&confidence=fp')
    check('labels lock: ... and once it is free the POST is written', s == 303 and read_labels(labels)[0], (s, b[:100]))


# ------------------------------------------------------------------------------------------------------------------------
# 3. requests never hang (in-process Store)
# ------------------------------------------------------------------------------------------------------------------------


def test_never_hang():
    code = os.path.join(TMP, 'code_hang', 'page.py')
    os.makedirs(os.path.dirname(code))
    open(code, 'w').write(PAGE)
    run_s, run_o = make_run('run_hang_s'), make_run('run_hang_o')
    reg = os.path.join(TMP, 'reg_hang.json')
    pages = [entry('hs', code, run_s), entry('ho', code, run_o)]
    write_registry(reg, pages)
    st = TP.Store(reg, build_wait_s=1.0)
    st.REBUILD_GRACE_S, st.REBUILD_QUIET_S = 0.2, 0.0
    open(os.path.join(run_s, 'slow.txt'), 'w').write('4')
    t0 = time.time()
    s, h, b = TP.serve_request(st, False, 'GET', '/p/hs/', {})
    dt = time.time() - t0
    hd = dict(h)
    check('never hang: a page not built within the build wait is answered 503 at once, its build going on',
          s == 503 and 0.9 <= dt < 3 and hd.get('Retry-After') == str(TP.RETRY_AFTER_S) and hd.get(TP.BUILDING_HEADER)
          and b'This page is being built, since ' in b and b'reload in a minute' in b and ('hs', False) in st.building,
          (s, dt, hd, b[:300]))
    s, h, b = TP.serve_request(st, False, 'POST', '/p/hs/label', {}, b'source_id=J1')
    check('never hang: a POST to a page being built is 503, nothing recorded', s == 503 and b'Nothing was recorded' in b,
          (s, b[:300]))
    deadline = time.time() + 30
    while time.time() < deadline and ('hs', False) not in st.pages:
        time.sleep(0.1)
    s, h, b = TP.serve_request(st, False, 'GET', '/p/hs/', {})
    check('never hang: the build went on without a request waiting; then the page answers 200', s == 200 and b'>hs<' in b,
          (s, b[:200]))
    # stale-while-rebuild: a registry change rebuilds the page slowly; meanwhile GETs are answered at once from the build
    # before, and a fresh GET within the build wait
    pages.append(entry('hnew', code, run_o))
    write_registry(reg, pages)
    st.reload()
    t1 = time.time()
    while time.time() - t1 < 10 and ('hs', False) not in st.building:
        time.sleep(0.05)
    rebuilding = ('hs', False) in st.building
    t0 = time.time()
    s, h, b = TP.serve_request(st, False, 'GET', '/p/hs/', {})
    dt = time.time() - t0
    check('stale-while-rebuild: during its slow rebuild a built page answers at once from its build before (stale header)',
          rebuilding and s == 200 and dt < 0.5 and dict(h).get(TP.STALE_HEADER), (rebuilding, s, dt, h))
    t0 = time.time()
    s, h, b = TP.serve_request(st, False, 'GET', '/p/hs/', {TP.FRESH_HEADER: '1'})
    dt = time.time() - t0
    check('stale-while-rebuild: a fresh GET during the rebuild is 503 "being built" within the build wait',
          s == 503 and dt < 3 and dict(h).get(TP.BUILDING_HEADER), (s, dt))
    deadline = time.time() + 30
    while time.time() < deadline and ('hs', False) in st.stale:
        time.sleep(0.1)
    s, h, b = TP.serve_request(st, False, 'GET', '/p/hs/', {TP.FRESH_HEADER: '1'})
    check('stale-while-rebuild: once rebuilt a fresh GET is 200, not stale', s == 200 and not dict(h).get(TP.STALE_HEADER),
          (s, h))
    states = st.states()
    check('status (Store.states): the built page reports "built" with its time',
          states.get(('hs', False), {}).get('state') == 'built' and states[('hs', False)].get('at'), states)


# ------------------------------------------------------------------------------------------------------------------------
# 4. the page-index guard
# ------------------------------------------------------------------------------------------------------------------------


def test_guard():
    real_max = G.SERIAL_MAX
    G.SERIAL_MAX = 10                                     # production 20,000; the runs here name 40 folders
    gdir = os.path.join(TMP, 'code_guard')
    os.makedirs(gdir)
    code = os.path.join(gdir, 'page.py')
    open(code, 'w').write(PAGE)
    open(os.path.join(gdir, G.BUILDER), 'w').write(BUILDER)
    nob = os.path.join(TMP, 'code_guard_nobuilder')
    os.makedirs(nob)
    code_nob = os.path.join(nob, 'page.py')
    open(code_nob, 'w').write(PAGE)
    r_small = make_run('run_g_small', 40, indexed=32)           # 8 folders to read one by one: under SERIAL_MAX
    r_stale = make_run('run_g_stale', 40, indexed=0)            # an index that holds none of them (a stale shard)
    r_none = make_run('run_g_none', 40)                         # no index at all
    r_fail = make_run('run_g_fail', 40, indexed=0)
    r_part = make_run('run_g_part', 40, indexed=0)
    r_root = make_run('run_g_root', 40)
    r_nob = make_run('run_g_nob', 40, indexed=0)
    open(os.path.join(r_fail, 'builder_fail'), 'w').close()
    open(os.path.join(r_part, 'builder_partial'), 'w').close()
    iroot = os.path.join(TMP, 'pidx_root')
    reg = os.path.join(TMP, 'reg_guard.json')
    write_registry(reg, [entry('gsmall', code, r_small), entry('gstale', code, r_stale), entry('gnone', code, r_none),
                         entry('gfail', code, r_fail), entry('gpart', code, r_part), entry('gnob', code_nob, r_nob),
                         entry('groot', code, r_root, env={'P3_PAGE_INDEX_ROOT': iroot})])
    st = TP.Store(reg, build_wait_s=60)
    try:
        s, _, b = TP.serve_request(st, False, 'GET', '/p/gsmall/', {})
        check('guard: an index leaving at most SERIAL_MAX folders to read one by one - the page builds on it, no builder run',
              s == 200 and b'serial=8 ' in b and not builder_calls(r_small), (s, b[:200], builder_calls(r_small)))
        for pid, run in (('gstale', r_stale), ('gnone', r_none)):
            s, _, b = TP.serve_request(st, False, 'GET', f'/p/{pid}/', {})
            calls = builder_calls(run)
            a = calls[0] if calls else []
            check(f'guard ({pid}): more than SERIAL_MAX folders unread - the index builder beside the page runs once, '
                  f'--run <run> --workers 6 --catalog-dir <the page\'s catalogs>, and the page builds on the new index '
                  f'(nothing read one by one)',
                  s == 200 and b'serial=0 ' in b and b'indexed=40' in b and len(calls) == 1 and a[:4] == ['--run', run,
                  '--workers', '6'] and a[a.index('--catalog-dir') + 1] == os.path.join(run, 'catalogs') and '--out' not in a,
                  (s, b[:200], calls))
        check('guard: the builder\'s workers are the production limit (6)', G.WORKERS == 6)
        s, _, b = TP.serve_request(st, False, 'GET', '/p/groot/', {})
        a = (builder_calls(r_root) or [[]])[0]
        check('guard: a page reading its index from P3_PAGE_INDEX_ROOT has it rebuilt there (--out <root>/<run name>)',
              s == 200 and b'serial=0 ' in b and '--out' in a and a[a.index('--out') + 1] == os.path.join(iroot, 'run_g_root'),
              (s, b[:200], a))
        for pid, run, why in (('gfail', r_fail, b'the index rebuild failed (exit 2): REFUSING: the publish marker stands'),
                              ('gpart', r_part, b'still not in a current index'),
                              ('gnob', r_nob, b'no index builder beside the page code')):
            s, h, b = TP.serve_request(st, False, 'GET', f'/p/{pid}/', {})
            check(f'guard ({pid}): refused - 503 saying the page index is stale, why, and the command that rebuilds it',
                  s == 503 and b'page index is stale' in b and why in b and b'--workers 6' in b
                  and os.path.join(run, 'page_index').encode() in b and dict(h).get('Retry-After'), (s, b[:600]))
        n_fail = len(builder_calls(r_fail))
        t0 = time.time()
        s, h, b = TP.serve_request(st, False, 'GET', '/p/gfail/', {})
        check('guard: a refused index is refused again at once within RETRY_S, its builder not run again',
              s == 503 and b'page index is stale' in b and len(builder_calls(r_fail)) == n_fail == 1 and time.time() - t0 < 1,
              (s, n_fail, len(builder_calls(r_fail))))
        stt = st.states().get(('gfail', False)) or {}
        check('guard: the refused page\'s state is "failed" with the error, index_stale and the command',
              stt.get('state') == 'failed' and stt.get('index_stale') and '--workers 6' in (stt.get('command') or '')
              and 'stale' in stt.get('error', ''), stt)
        # two pages of one run, built at once in two threads (two backends): the index is rebuilt once
        r_two = make_run('run_g_two', 40, indexed=0)
        lock_dir = os.path.join(TMP, 'guard_locks')
        mods, out, calls = [], [], []

        def page_module():
            ns = {}
            exec(compile(PAGE, code, 'exec'), ns)
            m = types.SimpleNamespace(_page_index=lambda run, cats, f=ns['_page_index']: calls.append(1) or f(run, cats))
            G.install(m, code, lock_dir, TP.open_lock, log=lambda *a, **k: None)
            return m
        mods = [page_module(), page_module()]
        cats = [os.path.join(r_two, 'catalogs', 'I_sources_survivors.csv')]
        ts = [threading.Thread(target=lambda m=m: out.append(len(m._page_index(r_two, cats).recs))) for m in mods]
        for t in ts:
            t.start()
        for t in ts:
            t.join()
        check('guard: two pages of one run with a stale index at once - one rebuild (the rebuild lock), both read the new index '
              '(the one that waited reads the manifest its peer wrote)',
              out == [40, 40] and len(builder_calls(r_two)) == 1 and len(calls) in (3, 4), (out, builder_calls(r_two), len(calls)))
        r_one = make_run('run_g_one', 40, indexed=0)
        del calls[:]
        n = len(page_module()._page_index(r_one, [os.path.join(r_one, 'catalogs', 'I_sources_survivors.csv')]).recs)
        check('guard: a rebuild alone reads the index twice (before and after the builder), not a third time under the lock',
              n == 40 and len(calls) == 2 and len(builder_calls(r_one)) == 1, (n, len(calls)))
    finally:
        G.SERIAL_MAX = real_max


# ------------------------------------------------------------------------------------------------------------------------
# 1 and 5. one backend per page, the cap, idle stop, status (front + real backend processes)
# ------------------------------------------------------------------------------------------------------------------------


def wait_for(cond, timeout=30, step=0.1):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if cond():
            return True
        time.sleep(step)
    return False


def test_backends():
    code = os.path.join(TMP, 'code_be', 'page.py')
    os.makedirs(os.path.dirname(code))
    open(code, 'w').write(PAGE)
    run_slow, run_fast, run_c = make_run('run_be_slow'), make_run('run_be_fast'), make_run('run_be_c')
    shared = os.path.join(TMP, 'shared_labels')
    reg = os.path.join(TMP, 'reg_be.json')
    write_registry(reg, [
        entry('slow', code, run_slow, greenlit=True), entry('fast', code, run_fast, greenlit=True),
        entry('c1', code, run_c), entry('c2', code, run_c), entry('c3', code, run_c),
        entry('cold', code, run_c), entry('broken', code, run_c, argv=['--fail']),
        entry('la', code, run_c, argv=['--labels-dir', shared]), entry('lb', code, run_c, argv=['--labels-dir', shared]),
    ])
    st = TP.Store(reg, builds=False)
    socks = os.path.join(TMP, 's')
    be = TP.Backends(reg, sock_dir=socks, python=sys.executable, build_wait_s=1.0, idle_s=3600, max_backends=24,
                     forward_timeout=1.5)

    def go(pid, path='/', inspect=False, method='GET', body=b'', headers=None):
        t0 = time.time()
        r = TP.front_request(st, be, inspect, method, f'/p/{pid}{path}', headers or {}, body)
        return r + (time.time() - t0,)
    try:
        open(os.path.join(run_slow, 'slow.txt'), 'w').write('8')
        res = {}
        t = threading.Thread(target=lambda: res.setdefault('slow', go('slow')))
        t.start()
        time.sleep(0.3)
        sf, _, bf, dtf = go('fast')
        t.join(20)
        ss, hs, bs, dts = res['slow']
        check('per page: while one page builds slowly another page answers 200 at once (its own backend)',
              sf == 200 and b'>fast<' in bf and dtf < 8, (sf, dtf, bf[:100]))
        check('per page: the slow page answers 503 "being built, since <UTC>" with Retry-After within the build wait, '
              'through the front', ss == 503 and dts < 6 and b'This page is being built, since ' in bs
              and dict(hs).get('Retry-After') == str(TP.RETRY_AFTER_S), (ss, dts, bs[:300]))
        check('per page: two pages, two backend processes', len({be.procs['slow'].proc.pid, be.procs['fast'].proc.pid}) == 2)
        s, h, b, _ = go('slow', '/label', method='POST', body=b'source_id=J1&confidence=fp')
        check('per page: a POST to the page being built is 503, nothing recorded',
              s == 503 and b'Nothing was recorded' in b and not os.path.exists(os.path.join(run_slow, 'judgements')), (s, b[:200]))
        # status while the slow page builds; a page never requested is cold; a failed page shows its error
        s, _, b, _ = go('broken')
        check('per page: a page that fails to build is a 500 with its error (its own backend; nothing else affected)',
              s == 500 and b'cannot start' in b, (s, b[:200]))
        s, h, b = TP.front_request(st, be, False, 'GET', TP.STATUS_PATH, {})
        rep = json.loads(b)
        P = rep['pages']
        sl, fa = P['slow'], P['fast']
        check('/_twoport_status: the slow page is "building" since T (review listener), with its backend pid and memory',
              sl['review'].get('state') == 'building' and sl['review'].get('since', '').endswith('Z')
              and sl['backend']['pid'] == be.procs['slow'].proc.pid and sl['backend'].get('rss_mib', 0) > 0, sl)
        check('/_twoport_status: the fast page is "built" at T; its inspection listener (greenlit, not requested) is cold',
              fa['review'].get('state') == 'built' and fa['review'].get('at', '').endswith('Z')
              and fa['inspection'].get('state') == 'cold' and fa['backend'].get('rss_mib', 0) > 0, fa)
        check('/_twoport_status: a page never requested is cold, with no backend',
              P['cold'] == dict(P['cold'], backend=None) and P['cold']['review'] == {'state': 'cold'}, P['cold'])
        check('/_twoport_status: a failed page is "failed" with its error',
              P['broken']['review'].get('state') == 'failed' and 'cannot start' in P['broken']['review'].get('error', ''),
              P['broken'])
        check('/_twoport_status: the front reports the cap, the idle stop, the build wait and its own memory',
              rep['max_backends'] == 24 and rep['idle_s'] == 3600 and rep['build_wait_s'] == 1.0
              and rep['front_memory'].get('rss_mib', 0) > 0 and rep['live_backends'] == 3, rep)
        s, _, b = TP.front_request(st, be, True, 'GET', TP.STATUS_PATH, {})
        check('/_twoport_status: answered on the inspection listener as well', s == 200 and 'pages' in json.loads(b))
        s, _, b = TP.front_request(st, be, False, 'GET', '/_status', {})
        rep = json.loads(b)
        bs_ = {x['page']: x for x in rep['backends']}
        check('/_status: the build-state protocol per backend, now with its page (register.wait_built reads it)',
              rep['build_state'] == TP.BUILD_STATE and set(bs_) == {'slow', 'fast', 'broken'}
              and all(x.get('build_state') == TP.BUILD_STATE for x in bs_.values()) and 'slow' in bs_['slow']['building']
              and 'fast' in bs_['fast']['built'] and 'broken' in bs_['broken']['errors'], rep)
        check('per page: the slow page is built in the end and answers 200',
              wait_for(lambda: go('slow')[0] == 200, 20), go('slow')[:2])
        # a render longer than the forward timeout: 504, never a hang
        s, h, b, dt = go('fast', '/sleep')
        check('never hang: a render longer than the forward timeout is a 504 page, not a hang',
              s == 504 and dt < 5 and b'did not answer' in b, (s, dt, b[:200]))
        # labels from two pages of one labels directory, in two backend processes at once
        check('labels lock through the front: both pages built first', all(wait_for(lambda p=p: go(p)[0] == 200, 20)
                                                                           for p in ('la', 'lb')))
        res = []

        def poster(pid, k):
            for i in range(10):
                res.append(go(pid, '/label', method='POST', body=f'source_id={pid}{k}-{i}&confidence=fp'.encode())[0])
        ts = [threading.Thread(target=poster, args=(pid, k)) for pid in ('la', 'lb') for k in range(2)]
        for t in ts:
            t.start()
        for t in ts:
            t.join()
        jl, bad, rows, badr = read_labels(shared)
        check('labels lock through the front: two pages of one labels directory in two backends, 40 concurrent POSTs - '
              'every journal line and CSV row whole, none lost',
              res == [303] * 40 and len(jl) == 40 and bad == 0 and len(rows) == 40 and badr == 0
              and be.procs['la'].proc.pid != be.procs['lb'].proc.pid, (res, len(jl), bad, len(rows), badr))
        # respawn on death
        old = be.procs['fast'].proc
        old.kill()
        old.wait()
        s, _, b, _ = go('fast')
        check('per page: a dead backend is started again on the next request',
              s == 200 and be.procs['fast'].proc.pid != old.pid, (s, b[:100]))
    finally:
        be.stop_all()

    # the cap: past max_backends the least recently used idle backend is stopped; all in use -> 503 busy
    be = TP.Backends(reg, sock_dir=socks, python=sys.executable, build_wait_s=1.0, idle_s=3600, max_backends=2)
    try:
        for pid in ('c1', 'c2'):
            go(pid)
        p1 = be.procs['c1'].proc
        s, _, b, _ = go('c3')
        check('cap: past max_backends the least recently used idle backend is stopped for the new page',
              s == 200 and set(be.procs) == {'c2', 'c3'} and p1.poll() is not None and 'cap' in be.stopped['c1'][1],
              (s, list(be.procs), be.stopped))
        s, _, b, _ = go('c1')
        check('cap: the stopped page is started again on its next request (stopping the next least recently used)',
              s == 200 and set(be.procs) == {'c3', 'c1'}, (s, list(be.procs)))
    finally:
        be.stop_all()
    be = TP.Backends(reg, sock_dir=socks, python=sys.executable, build_wait_s=1.0, idle_s=3600, max_backends=1)
    try:
        open(os.path.join(run_slow, 'slow.txt'), 'w').write('5')
        s1, _, _, _ = go('slow')
        s, h, b, dt = go('fast')
        check('cap: every backend in use (a build under way) - the request is 503 "busy" with Retry-After, never a hang',
              s1 == 503 and s == 503 and b'busy' in b and dict(h).get('Retry-After') and dt < 15 and list(be.procs) == ['slow'],
              (s1, s, dt, b[:300]))
        check('cap: ... and once that build ended the request is served (the idle backend stopped for it)',
              wait_for(lambda: go('fast')[0] == 200, 30, 0.5) and list(be.procs) == ['fast'], list(be.procs))
    finally:
        be.stop_all()
    # idle stop
    be = TP.Backends(reg, sock_dir=socks, python=sys.executable, build_wait_s=1.0, idle_s=1.0, max_backends=4)
    try:
        open(os.path.join(run_slow, 'slow.txt'), 'w').write('4')
        go('c1')
        p1 = be.procs['c1'].proc
        go('slow')
        ps = be.procs['slow'].proc
        stopped = wait_for(lambda: p1.poll() is not None, 10)
        check('idle: a backend without a request for idle_s is stopped', stopped and 'c1' not in be.procs
              and 'no request' in be.stopped['c1'][1], (stopped, list(be.procs)))
        check('idle: a backend whose page is being built is not stopped', ps.poll() is None and 'slow' in be.procs)
        s, _, b, _ = go('c1')
        check('idle: the page is started again on its next request', s == 200 and be.procs['c1'].proc.pid != p1.pid, s)
    finally:
        be.stop_all()


def main():
    if len(sys.argv) > 1 and sys.argv[1] == '--writer':
        return writer_main(sys.argv[2], sys.argv[3], int(sys.argv[4]), sys.argv[5] == '1')
    shutil.rmtree(TMP, ignore_errors=True)
    os.makedirs(TMP)
    t0 = time.time()
    try:
        test_labels_lock()
        test_never_hang()
        test_guard()
        test_backends()
    finally:
        shutil.rmtree(TMP, ignore_errors=True)
    print(f'{N[0] - len(FAILS)} of {N[0]} checks passed ({time.time() - t0:.0f} s)')
    return 1 if FAILS else 0


def test_all():
    assert main() == 0


if __name__ == '__main__':
    sys.exit(main())
