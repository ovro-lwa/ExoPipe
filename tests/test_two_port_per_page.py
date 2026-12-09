#!/usr/bin/env python3
"""Tests of the two-port server's fix of the 2026-12-01 hub outage (lib/serve/two_port.py, lib/serve/page_index_guard.py):
data-free, plain checks, runnable with python, about two minutes.

    NUMPY_MADVISE_HUGEPAGE=0 /opt/devel/pipeline/envs/py38_orca_nkosogor/bin/python3 tests/test_two_port_per_page.py

The outage: one backend process per code tree; the build of p8987 held its process-wide build lock for more than 8 h while it
read 630,931 folders one by one (its folder index was stale), every other page of the tree queued behind it, and requests
ended at the front's 900 s forward timeout with 502.

1. One backend per page (front + real backend processes on a private socket directory, no TCP port), every registered page
   built in the background without a request: while one page builds slowly another answers 200 at once; the slow page, never
   built, answers 503 "being built, since <UTC>" with Retry-After within the build wait and 200 once built; a POST to it
   meanwhile is 503 with nothing recorded; a page that fails to build answers 500 with its error. No idle stop, no eviction: a
   served backend runs until its page leaves the registry. A render longer than the forward timeout is answered 504 (an HTML
   page), never a hang.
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
5. GET /_twoport_status on the listeners: per page its backend (pid, memory), its candidate (a build under way), its last swap
   and failure, and per listener its state (building since T, built at T, failed with the error); the memory budget and the
   node's MemAvailable; /_status keeps the build-state protocol (register.page_state reads it).
6. BLUE-GREEN (Gregg 2026-12-01: "These pages should be built in the background and only swapped in when ready. THere should
   be no downtime"): requests every 20 ms on both listeners of a built page while it is rebuilt after a registry change, a
   change of its code and its run's page index rebuilt - every one answered 200 (no 503, no 504), by the old process until the
   swap, then the new one, the old one stopped once drained; register.page_state reads "building", then "built". A rebuild
   that fails leaves the old process serving (200 throughout) and is reported, and is not tried again until what it is built
   from changes. The memory budget (or the node's MemAvailable below the reserve) defers a rebuild - the old version answers
   200 throughout, the reason is reported - until it fits. Its run's page index being rebuilt (the manifest removed) is no
   rebuild, its manifest back is one; its run renamed away is no change, another directory renamed in at its path is one
   rebuild (a run that is not versioned, replaced: no page-index change to see).
7. A backend killed (SIGKILL) is replaced from its page's saved state (page_state, node-local) and the request waiting for it
   is answered 200 within seconds, rendering as the build did. Backends outlive their front: a new front adopts them (the same
   pids, nothing rebuilt); a second front on the same socket directory follows (routes from the state file) and supervises
   once the first ends. Over TCP: a restart - a second front on the same ports and socket directory takes the first one's
   listening sockets over and the first one ends - answers every request 200 by the same backend; the first cutover from a
   front that cannot hand its sockets over (prebuild on a new socket directory, a new front waiting for the ports) is measured.
8. page_state: a built page saved and loaded in another process renders the same; a change of its code refuses the load, and
   so does a registry entry other than the one it was saved from.
9. A label POST after its run was switched to another version: the old backend refuses it (nothing recorded), the front has
   the page rebuilt on the new version, waits for the swap and sends the POST there - the old version's form is answered 409
   (reload), the reloaded form is recorded in the served journal by the page of the new version.
10. The first cutover's script (hub_cutover.py) against a stand-in of the live front of one backend per code tree (no
   SO_REUSEPORT, no handoff): the dry run reads only and plans; a pid that is not a front of these ports and the old front's own
   socket directory are refused; --execute prebuilds and verifies every page beside the old front, starts the new front,
   ends the old one (SIGKILL) and its backend, and the new front serves every page on both ports; the report records the gap.
   The plan names SIGKILL, the liveness path and the cold rollback; the new front's command is register.server_argv's (one
   source of the hub's socket, state and lists directories).
11. The review of 2026-12-08 (test_review_fixes): a serving backend that answers no report is replaced as a crash; a crash
   during a rebuild is restored beside it; a rebuild the memory guard stops is deferred, not failed; a build has a time
   limit; a page just greenlit answers 503 "being built" on the inspection listener; a retired backend is stopped only once
   no request is in flight in it (another front's too); a registry that cannot be read, or an entry that fails its checks,
   leaves the registry before serving and crashes replaced; saved states pruned, a failed save deletes the older state; a
   backend whose report is late is adopted; a front refused its ports stops the backends it started.
12. The cutover's automatic rollbacks (test_hub_cutover_rollback): a prebuild whose result does not parse is refused and its
   backends stopped; a new front not serving on the ports after the switch is stopped and the old front started again
   (rc 5), its backends stopped by the rollback, not before the decision; a page failing the check after the switch rolls
   back (rc 6, the pages listed); a SIGTERM to the script after the switch began rolls back (rc 7).
13. The deploy review of 2026-12-08 (test_deploy_fixes): a build waiting on its run's page-index rebuild longer than the
   build's time limit is not stopped (the wait is not counted); a front restarted while a page's entry is refused adopts the
   page's backend and keeps its saved states (a crash of it is restored on its entry of before), until the entry is valid
   again or leaves a valid registry; a promotion that fails deletes the older saved state.
14. Version holds (test_version_holds; the daily retire, drive.py PERIODIC): a page built on version A keeps A through a
   retire after B is published, and a crash replacement restores A's saved state and finds A; once the page is rebuilt on B
   and its state replaced, retire deletes A; a stale hold (its backend ended, no saved state) never keeps a version; an
   adopted backend of older code is held by the new front (every version while it runs, then its saved state's), or stopped
   and replaced when it cannot be held (test_version_holds_builds: fail closed). The rules (test_version_holds_rules):
   holds/ group-writable, a bounded wait on the versions lock, retire's apply refusing a hold taken after its dry run, the
   lease of another host's hold, the expiry of a hold kept only by its saved state, pid reuse, a --sibling path. Builds
   (test_version_holds_builds): a switch during a build, a version retired during a build, a hold that cannot be written.
"""
import collections
import contextlib
import csv
import fcntl
import http.client
import json
import os
import pickle
import pwd
import re
import shutil
import signal
import socket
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

# The memory budget's look at the node (MemAvailable, the cgroup's room) depends on the host: a GitHub runner has about 15 GiB
# available, less than the production reserve (16 GiB) plus one page's default expectation (2 GiB), so there every build was
# deferred and every page answered 503 "waits for memory" (run 46585328882). Every backend and front of these tests gets a small
# reserve and expectation; the budget's own checks (test_blue_green) set the budget and MemAvailable they test.
HOST_MEM = dict(mem_reserve_gib=0.25, page_mib_default=64.0)
HOST_MEM_ARGS = ['--mem-reserve-gib', str(HOST_MEM['mem_reserve_gib'])]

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
        if os.path.exists(os.path.join(App.RUN, 'fail_get')):         # a page that fails its requests from now on
            return self._send(b'failing (test)', 500)
        hg = os.path.join(App.RUN, 'hang_get')                       # ... or answers each only after this many s
        if os.path.exists(hg):
            time.sleep(float(open(hg).read() or 0))
        self._send((f'<html><body><h1>{html.escape(App.TITLE)}</h1> pid={os.getpid()} serial={self.app.serial} '
                    f'indexed={self.app.n_idx} inspect={INSPECT}</body></html>').encode())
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
    if a.fail or os.path.exists(os.path.join(a.run, 'fail_build')):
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
    App.RUN = a.run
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
_sl = os.path.join(run, 'builder_sleep.txt')                 # a slow rebuild (the build-timeout test)
time.sleep(float(open(_sl).read()) if os.path.exists(_sl) else 0.3)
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
# 1, 5, 6, 7, 8. the supervisor: one backend per page, built in the background, swapped in when ready (front + real
# backend processes on a private socket directory)
# ------------------------------------------------------------------------------------------------------------------------


def wait_for(cond, timeout=30, step=0.1):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if cond():
            return True
        time.sleep(step)
    return False


def pid_in(body):
    """The pid a toy page rendered with (its backend process), or None."""
    m = re.search(rb'pid=(\d+)', body or b'')
    return int(m.group(1)) if m else None


class Hammer:
    """GET requests in a loop (``fn`` -> (status, headers, body)), every one recorded: (status, pid in the body, seconds)."""

    def __init__(self, fn, gap=0.02):
        self.fn, self.gap, self.out, self.stop = fn, gap, [], threading.Event()
        self.t = threading.Thread(target=self.run, daemon=True)
        self.t.start()

    def run(self):
        while not self.stop.is_set():
            t0 = time.time()
            try:
                s, _h, b = self.fn()[:3]
            except Exception as exc:                          # noqa: BLE001 - recorded: a failed request
                s, b = f'{type(exc).__name__}: {exc}', b''
            self.out.append((s, pid_in(b), round(time.time() - t0, 3)))
            time.sleep(self.gap)

    def end(self):
        self.stop.set()
        self.t.join(30)
        return self.out


def statuses(out):
    return collections.Counter(s for s, _p, _t in out)


def test_backends():
    code = os.path.join(TMP, 'code_be', 'page.py')
    os.makedirs(os.path.dirname(code))
    open(code, 'w').write(PAGE)
    run_slow, run_fast, run_c = make_run('run_be_slow'), make_run('run_be_fast'), make_run('run_be_c')
    shared = os.path.join(TMP, 'shared_labels')
    reg = os.path.join(TMP, 'reg_be.json')
    pages = [entry('slow', code, run_slow, greenlit=True), entry('fast', code, run_fast, greenlit=True),
             entry('broken', code, run_c, argv=['--fail']),
             entry('la', code, run_c, argv=['--labels-dir', shared]), entry('lb', code, run_c, argv=['--labels-dir', shared])]
    open(os.path.join(run_slow, 'slow.txt'), 'w').write('8')
    write_registry(reg, pages)
    st = TP.Store(reg, builds=False)
    socks = os.path.join(TMP, 's')
    be = TP.Backends(reg, sock_dir=socks, python=sys.executable, build_wait_s=1.0, forward_timeout=1.5, max_builds=8,
                     tick_s=0.1, report_s=0.3, retire_grace_s=0.3, store=st, **HOST_MEM)

    def go(pid, path='/', inspect=False, method='GET', body=b'', headers=None):
        t0 = time.time()
        r = TP.front_request(st, be, inspect, method, f'/p/{pid}{path}', headers or {}, body)
        return r + (time.time() - t0,)
    try:
        check('eager: every registered page gets a backend that builds in the background, no request needed',
              wait_for(lambda: 'fast' in be.active and 'la' in be.active and 'lb' in be.active, 30), list(be.active))
        sf, _, bf, dtf = go('fast')
        ss, hs, bs, dts = go('slow')
        check('per page: while one page builds slowly another page answers 200 at once (its own backend)',
              sf == 200 and b'>fast<' in bf and dtf < 1, (sf, dtf, bf[:100]))
        check('a page never built answers 503 "being built, since <UTC>" with Retry-After within the build wait',
              ss == 503 and dts < 4 and b'This page is being built, since ' in bs
              and dict(hs).get('Retry-After') == str(TP.RETRY_AFTER_S), (ss, dts, bs[:300]))
        check('per page: two pages, two backend processes',
              pid_in(bf) == be.active['fast'].pid and be.cands['slow'].pid != be.active['fast'].pid)
        s, h, b, _ = go('slow', '/label', method='POST', body=b'source_id=J1&confidence=fp')
        check('per page: a POST to a page never built is 503, nothing recorded',
              s == 503 and b'Nothing was recorded' in b and not os.path.exists(os.path.join(run_slow, 'judgements')),
              (s, b[:200]))
        check('a page that fails to build is a 500 with its error (its own backend; nothing else affected)',
              wait_for(lambda: 'broken' in be.failures, 20) and go('broken')[0] == 500 and b'cannot start' in go('broken')[2],
              go('broken')[:3])
        s, h, b = TP.front_request(st, be, False, 'GET', TP.STATUS_PATH, {})
        rep = json.loads(b)
        P = rep['pages']
        sl, fa = P['slow'], P['fast']
        check('/_twoport_status: the slow page is "building" since T (never built), with its candidate pid and memory',
              sl['review'].get('state') == 'building' and sl['review'].get('since', '').endswith('Z')
              and sl['backend'] is None and sl['candidate']['pid'] == be.cands['slow'].pid
              and sl['candidate'].get('rss_mib', 0) > 0, sl)
        check('/_twoport_status: the fast page is "built" at T on both listeners, with its backend pid and memory',
              fa['review'].get('state') == 'built' and fa['review'].get('at', '').endswith('Z')
              and fa['inspection'].get('state') == 'built' and fa['backend']['pid'] == be.active['fast'].pid
              and fa['backend'].get('rss_mib', 0) > 0 and fa['last_swap']['why'] == 'not built yet', fa)
        check('/_twoport_status: a failed page is "failed" with its error and its log',
              P['broken']['review'].get('state') == 'failed' and 'cannot start' in P['broken']['review'].get('error', '')
              and os.path.exists(P['broken']['failure']['log']), P['broken'])
        check('/_twoport_status: the front reports the memory budget, MemAvailable, the backends\' memory, its role',
              rep['mem_budget_mib'] == TP.MEM_BUDGET_GIB * 1024 and rep['mem_available_mib'] > 0
              and rep['backends_rss_mib'] > 0 and rep['role'] == 'supervisor' and rep['build_wait_s'] == 1.0
              and rep['front_memory'].get('rss_mib', 0) > 0, {k: v for k, v in rep.items() if k != 'pages'})
        s, _, b = TP.front_request(st, be, True, 'GET', TP.STATUS_PATH, {})
        check('/_twoport_status: answered on the inspection listener as well', s == 200 and 'pages' in json.loads(b))
        s, _, b = TP.front_request(st, be, False, 'GET', '/_status', {})
        rep = json.loads(b)
        bs_ = {}
        for x in rep['backends']:
            bs_.setdefault(x['page'], []).append(x)
        check('/_status: the build-state protocol - a candidate lists its listeners "building", a served page "built", a '
              'failed one its error with the entry it was built from (register.page_state reads it)',
              rep['build_state'] == TP.BUILD_STATE and all(x.get('build_state') == TP.BUILD_STATE for v in bs_.values()
                                                          for x in v)
              and set(bs_['slow'][0]['building']) == {'slow', 'slow:inspection'}
              and set(bs_['fast'][0]['built']) == {'fast', 'fast:inspection'}
              and bs_['broken'][0]['errors']['broken']['entry'] == TP.entry_md5(pages[2]), rep)
        check('the slow page is built in the end and answers 200 (both listeners)',
              wait_for(lambda: go('slow')[0] == 200 and go('slow', inspect=True)[0] == 200, 20), go('slow')[:2])
        s, h, b, dt = go('fast', '/sleep')
        check('never hang: a render longer than the forward timeout is a 504 page, not a hang',
              s == 504 and dt < 5 and b'did not answer' in b, (s, dt, b[:200]))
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
              and be.active['la'].pid != be.active['lb'].pid, (res, len(jl), bad, len(rows), badr))
        # no idle stop, no eviction: nothing stops a served backend but its page leaving the registry
        pids = {p: b.pid for p, b in be.active.items()}
        time.sleep(1.0)
        check('no idle stop, no eviction: every served backend still serves, unchanged, without requests',
              {p: b.pid for p, b in be.active.items()} == pids and all(b.alive() for b in be.active.values()), pids)
        lb = be.active['lb']
        write_registry(reg, [x for x in pages if x['id'] != 'lb'])
        check('a page that leaves the registry has its backend stopped; the other pages serve on',
              wait_for(lambda: 'lb' not in be.active and TP.proc_start_ticks(lb.pid) is None, 20)
              and all(go(p)[0] == 200 for p in ('fast', 'la', 'slow')), list(be.active))
    finally:
        be.stop_all()


def test_run_identity():
    """The run directory a page is built on (two_port.run_identity) and Store.replaced."""
    d = os.path.join(TMP, 'rid')
    run = os.path.join(d, 'Run_X')
    os.makedirs(run)
    e = {'argv': ['--run', run]}
    ino = TP.run_identity(e)

    def replaced(rid):
        return TP.Store.replaced(None, types.SimpleNamespace(run_id=rid, entry=e))
    check('run identity: the inode number of the resolved --run; None for an entry without --run',
          ino == os.stat(run).st_ino and TP.run_identity({'argv': ['--title', 'x']}) is None, ino)
    check('run identity: the same directory is not replaced; a page without --run is never replaced',
          not replaced(ino) and not replaced(None))
    os.rename(run, run + '.old')
    check('run identity: a run that cannot be stat\'ed is RUN_UNKNOWN and no change (between the two renames of a swap)',
          TP.run_identity(e) == TP.RUN_UNKNOWN and not replaced(ino), TP.run_identity(e))
    os.makedirs(run)
    check('run identity: another directory at the path is a replacement', replaced(ino) and TP.run_identity(e) != ino)
    check('run identity: a page built when its run could not be stat\'ed (or restored from a state saved by older code) is '
          'replaced at the first stat that succeeds', replaced(TP.RUN_UNKNOWN))
    link = os.path.join(d, 'Run_L')
    os.symlink(run, link)
    check('run identity: a symlinked --run is its target', TP.run_identity({'argv': ['--run', link]}) == os.stat(run).st_ino)


def test_blue_green():
    """6. A built page answers 200 throughout its rebuild - after a registry change, a code change, a run's page index
    rebuilt; a failed rebuild keeps the old version; the memory budget refuses a build and the old version serves on."""
    code = os.path.join(TMP, 'code_bg', 'page.py')
    os.makedirs(os.path.dirname(code))
    open(code, 'w').write(PAGE)
    other = os.path.join(TMP, 'code_bg2', 'page.py')
    os.makedirs(os.path.dirname(other))
    open(other, 'w').write(PAGE)
    run_a, run_b = make_run('run_bg_a', 40, indexed=40), make_run('run_bg_b')
    reg = os.path.join(TMP, 'reg_bg.json')
    pages = [entry('a', code, run_a, greenlit=True), entry('b', other, run_b)]
    write_registry(reg, pages)
    st = TP.Store(reg, builds=False)
    be = TP.Backends(reg, sock_dir=os.path.join(TMP, 'sb'), python=sys.executable, build_wait_s=1.0, max_builds=4,
                     tick_s=0.1, report_s=0.3, code_check_s=0.3, retire_grace_s=0.3, store=st, **HOST_MEM)
    from exopipe.phase3.lib.serve import register as R

    def go(pid, inspect=False, headers=None):
        return TP.front_request(st, be, inspect, 'GET', f'/p/{pid}/', headers or {})

    def through(trigger, what, slow='3', want_new=True, timeout=40, where=None):
        """Hammer both listeners of page a while ``trigger()`` makes it be rebuilt (slow s, written in ``where``: the run, or
        the directory that becomes it); (old pid, new pid, results)."""
        open(os.path.join(where or run_a, 'slow.txt'), 'w').write(slow)
        old = be.active['a'].pid
        hs = [Hammer(lambda: go('a')), Hammer(lambda: go('a', True))]
        trigger()
        swapped = wait_for(lambda: be.active['a'].pid != old, timeout) if want_new else not wait_for(
            lambda: be.active['a'].pid != old, timeout)
        time.sleep(0.5)
        out = hs[0].end() + hs[1].end()
        new = be.active['a'].pid
        gone = wait_for(lambda: TP.proc_start_ticks(old) is None, 10) if want_new else None
        print(f'      {what}: {len(out)} requests, {dict(statuses(out))}, pids {sorted({p for _s, p, _t in out})}, '
              f'slowest {max(t for _s, _p, t in out):.2f} s', flush=True)
        return old, new, out, swapped, gone
    try:
        check('blue-green: both pages built', wait_for(lambda: {'a', 'b'} <= set(be.active), 30), list(be.active))
        t0 = time.time()
        want = TP.entry_md5(pages[0])

        def reg_change():
            pages.append(entry('c', other, run_b))
            write_registry(reg, pages)
        seen = []
        stop = threading.Event()

        def watch():                                     # register.page_state on /_status while it is rebuilt
            while not stop.is_set():
                seen.append(R.page_state(json.loads(TP.front_request(st, be, False, 'GET', '/_status', {})[2]), 'a',
                                         want, t0 + 0.001)[0])
                time.sleep(0.1)
        w = threading.Thread(target=watch, daemon=True)
        w.start()
        old, new, out, swapped, gone = through(reg_change, 'registry change')
        stop.set()
        w.join(10)
        check('blue-green, registry change: the page is rebuilt in a new process and swapped in (new pid), the old one '
              'stopped once drained', swapped and new != old and gone, (old, new))
        check('blue-green, registry change: every request on both listeners answered 200 throughout (no 503, no 504), '
              'from the old process until the swap, then the new one',
              out and statuses(out) == {200: len(out)} and {p for _s, p, _t in out} == {old, new}, statuses(out))
        check('blue-green: register.page_state reads "building" while the rebuild runs, then "built" (the swapped page)',
              'building' in seen and seen[-1] == 'built' and 'waiting' not in seen[seen.index('building'):], seen)
        s, h, b = go('a', headers={TP.FRESH_HEADER: '1'})
        check('blue-green: a fresh GET after the swap gets the new page, not stale', s == 200 and pid_in(b) == new
              and not dict(h).get(TP.STALE_HEADER), (s, h))

        def code_change():
            with open(code, 'a') as f:
                f.write('\n# a change of the page code\n')
        old, new, out, swapped, gone = through(code_change, 'code change')
        check('blue-green, code change: the page is rebuilt from the new code and swapped in; 200 throughout',
              swapped and gone and statuses(out) == {200: len(out)} and be.swaps['a']['why'].startswith('its page code'),
              (statuses(out), be.swaps['a']))

        def index_change():
            with open(os.path.join(run_a, 'page_index', 'manifest.json'), 'w') as f:
                f.write('{"built": 1}')
        old, new, out, swapped, gone = through(index_change, 'page index rebuilt')
        check('blue-green, data change (its run\'s page index rebuilt): rebuilt and swapped in; 200 throughout',
              swapped and gone and statuses(out) == {200: len(out)} and 'page index' in be.swaps['a']['why'],
              (statuses(out), be.swaps['a']))

        # its page index being rebuilt (build_detections_index.py removes the manifest at its start and writes it last): no
        # rebuild while the manifest is gone, one when it is back - not two (FINDING-20261208-HUB-INDEX-BUILD-DOUBLE-REBUILD)
        man = os.path.join(run_a, 'page_index', 'manifest.json')
        old, new, out, swapped, gone = through(lambda: os.unlink(man), 'page index being rebuilt', slow='0', want_new=False,
                                               timeout=3)
        b_a = ((be.active['a'].report or {}).get('built') or {}).get('a') or {}
        check('page index being rebuilt (its manifest removed): not rebuilt - the same process answers 200 throughout, no '
              'candidate; its report shows the manifest gone (index_now None) beside the one it was built on',
              swapped and new == old and statuses(out) == {200: len(out)} and not be.cands and 'index_now' in b_a
              and b_a['index_now'] is None and b_a.get('index_built') is not None, (statuses(out), be.cands, b_a))

        def index_back():
            with open(man, 'w') as f:
                f.write('{"built": 2}')
        old, new, out, swapped, gone = through(index_back, 'page index rebuilt (its manifest back)')
        check('page index rebuilt (its manifest back): rebuilt and swapped in, 200 throughout',
              swapped and gone and statuses(out) == {200: len(out)} and 'page index' in be.swaps['a']['why'],
              (statuses(out), be.swaps['a']))
        check('page index rebuilt: one rebuild for the index build, not a second',
              not wait_for(lambda: bool(be.cands) or be.active['a'].pid != new, 2), (be.cands, be.swaps['a']))

        # a run that is not versioned, replaced by a rename (2026-12-08 23:42Z: the forced pages served their old runs, as
        # nothing the hub watched changed): the run renamed away is no change (between the two renames of a swap); another
        # directory renamed in at its path is a rebuild - here with no page-index change to see (its manifest absent)
        twin, aside = run_a + '.new', run_a + '.old'
        shutil.copytree(run_a, twin)
        os.unlink(os.path.join(twin, 'page_index', 'manifest.json'))
        old = be.active['a'].pid

        def run_now():
            return (((be.active['a'].report or {}).get('built') or {}).get('a') or {}).get('run_now')
        os.rename(run_a, aside)
        seen = wait_for(lambda: run_now() == TP.RUN_UNKNOWN, 10)       # a check round after the rename has run
        quiet = not wait_for(lambda: bool(be.cands) or be.active['a'].pid != old, 2.5)
        s, _h, b = go('a')
        check('run renamed away (between the two renames of a swap): no change - its checks see the run gone (run_now '
              'unknown), it is not rebuilt, the same process answers 200',
              seen and quiet and s == 200 and pid_in(b) == old, (run_now(), be.cands, s, b[:200]))
        old, new, out, swapped, gone = through(lambda: os.rename(twin, run_a), 'another run renamed in', where=twin)
        check('another directory renamed in at the run\'s path (no page-index change): rebuilt and swapped in, 200 '
              'throughout, the reason naming the replaced run directory',
              swapped and gone and statuses(out) == {200: len(out)}
              and be.swaps['a']['why'] == 'its run directory was replaced (another directory at its path)',
              (statuses(out), be.swaps['a']))
        check('another run renamed in: not rebuilt a second time (the new build holds the new directory)',
              not wait_for(lambda: bool(be.cands) or be.active['a'].pid != new, 2), (be.cands, be.swaps['a']))

        # a label POST right after another swap: the page of the old directory never records it (refused: MOVED); the front
        # waits for the page built on the new directory and sends it there, where it is recorded once
        twin2 = run_a + '.new2'
        shutil.copytree(run_a, twin2)
        open(os.path.join(twin2, 'slow.txt'), 'w').write('1')
        jn, jn2 = (os.path.join(r, 'judgements', 'judgements.jsonl') for r in (run_a, twin2))
        n0 = sum(1 for _ in open(jn2)) if os.path.exists(jn2) else 0     # the journal that will be at the run's path
        old, real_wait = be.active['a'].pid, be.build_wait_s
        be.build_wait_s = 30.0
        try:
            os.rename(run_a, run_a + '.old2')
            os.rename(twin2, run_a)
            body = b'source_id=J9&confidence=fp'
            s, _h, b = TP.front_request(st, be, False, 'POST', '/p/a/label', {'Content-Length': str(len(body))}, body)
            at_answer = be.active['a'].pid
        finally:
            be.build_wait_s = real_wait
        got = [json.loads(x) for x in open(jn)] if os.path.exists(jn) else []
        check('a label POST right after its run was replaced: not recorded by the page of the old directory - answered once '
              'the page built on the new one serves, which records it once',
              s == 303 and at_answer != old and len(got) == n0 + 1 and got[-1].get('source_id') == 'J9',
              (s, b[:300], at_answer, old, len(got), n0, be.swaps.get('a')))

        # a rebuild after a replacement that fails (its page cannot be built) leaves the old page serving; the run replaced
        # again is a change of what the build is made from - tried again at once, not only after failed_retry_s
        bad, good = run_a + '.bad', run_a + '.good'
        shutil.copytree(run_a, bad)
        shutil.copytree(run_a, good)
        open(os.path.join(bad, 'fail_build'), 'w').close()
        old = be.active['a'].pid
        os.rename(run_a, run_a + '.old3')
        os.rename(bad, run_a)
        failed = wait_for(lambda: 'a' in be.failures, 30)
        s, _h, b = go('a')
        check('a run replaced by one whose page cannot be built: the rebuild fails and is reported, the old page serves on '
              '(same pid, 200)', failed and be.active['a'].pid == old and s == 200 and pid_in(b) == old,
              (be.failures.get('a'), s))
        check('... not tried again while the run stays the same', not wait_for(lambda: 'a' in be.cands, 2), be.cands)

        def index_now():
            return (((be.active['a'].report or {}).get('built') or {}).get('a') or {}).get('index_now')
        i0 = index_now()
        with open(os.path.join(run_a, 'page_index', 'manifest.json'), 'w') as f:      # as a stale-index build's own index
            f.write('{"built": 3}')                                                    # rebuild writes it (page_index_guard)
        seen = wait_for(lambda: index_now() not in (None, i0), 10)
        check('... nor when its run\'s page index changes after the failure (a page refused as a stale index rebuilds the '
              'index itself: retried on each manifest it would loop, a full index rebuild each time - review of PR #220)',
              seen and not wait_for(lambda: 'a' in be.cands, 2.5), (i0, index_now(), be.cands))
        os.rename(run_a, run_a + '.bad_old')
        os.rename(good, run_a)
        check('... replaced again by a run whose page builds: tried again at once (not after failed_retry_s), swapped in, '
              'the failure cleared', wait_for(lambda: be.active['a'].pid != old and 'a' not in be.failures, 30),
              (be.failures.get('a'), be.swaps.get('a')))

        def fail_rebuild():
            open(os.path.join(run_a, 'fail_build'), 'w').close()
            pages.append(entry('d', other, run_b))
            write_registry(reg, pages)
        old, new, out, swapped, gone = through(fail_rebuild, 'failed rebuild', slow='0', want_new=False, timeout=6)
        f = be.failures.get('a') or {}
        rep = json.loads(TP.front_request(st, be, False, 'GET', TP.STATUS_PATH, {})[2])['pages']['a']
        check('blue-green, failed rebuild: the old version keeps serving (same pid, 200 throughout)',
              swapped and new == old and statuses(out) == {200: len(out)} and {p for _s, p, _t in out} == {old},
              statuses(out))
        check('blue-green, failed rebuild: the failure is reported (/_twoport_status: its error, its log; the page '
              'built before still "built")', 'cannot start' in f.get('error', '') and 'cannot start' in
              rep.get('failure', {}).get('error', '') and rep['review']['state'] == 'built' and rep['backend']['pid'] == old,
              rep)
        check('blue-green, failed rebuild: not tried again while what it is built from is unchanged',
              not wait_for(lambda: 'a' in be.cands, 2), be.cands)
        os.unlink(os.path.join(run_a, 'fail_build'))
        old, new, out, swapped, gone = through(lambda: (pages.append(entry('e', other, run_b)), write_registry(reg, pages)),
                                               'rebuild after the failure')
        check('blue-green: once what it is built from changes it is tried again, swapped in, the failure cleared',
              swapped and statuses(out) == {200: len(out)} and 'a' not in be.failures, (statuses(out), be.failures))

        # the memory budget: a build that does not fit is not started; the old version serves on
        real_budget, real_avail = be.budget_mib, be.mem_available
        be.budget_mib = 1.0
        old, new, out, swapped, gone = through(lambda: (pages.append(entry('f', other, run_b)), write_registry(reg, pages)),
                                               'memory budget', slow='0', want_new=False, timeout=3)
        rep = json.loads(TP.front_request(st, be, False, 'GET', TP.STATUS_PATH, {})[2])['pages']['a']
        check('memory budget: the rebuild is not started (deferred, the reason in /_twoport_status); the old version '
              'answers 200 throughout', swapped and new == old and statuses(out) == {200: len(out)} and not be.cands
              and 'the memory budget' in rep.get('deferred', {}).get('why', '') and rep.get('rebuild_due'), rep)
        be.budget_mib = real_budget
        be.mem_available = lambda: 100.0
        check('memory budget: the node\'s MemAvailable below the reserve also defers it',
              wait_for(lambda: 'the node\'s memory' in (be.deferred.get('a') or {}).get('why', ''), 5) and not be.cands,
              be.deferred)
        be.mem_available = real_avail
        check('memory budget: once it fits the rebuild runs and is swapped in',
              wait_for(lambda: be.active['a'].pid != old, 30) and 'a' not in be.deferred, be.deferred)
    finally:
        be.stop_all()


def test_crash_and_adoption():
    """7, 8. A backend that dies is replaced from its saved state in seconds; a new front adopts the live backends."""
    code = os.path.join(TMP, 'code_cr', 'page.py')
    os.makedirs(os.path.dirname(code))
    open(code, 'w').write(PAGE)
    run_a = make_run('run_cr_a', 40, indexed=40)
    reg = os.path.join(TMP, 'reg_cr.json')
    write_registry(reg, [entry('a', code, run_a, greenlit=True), entry('b', code, run_a)])
    socks, sdir = os.path.join(TMP, 'sc'), os.path.join(TMP, 'state_cr')
    kw = dict(sock_dir=socks, python=sys.executable, build_wait_s=15.0, tick_s=0.1, report_s=0.3, retire_grace_s=0.3,
              state_dir=sdir, **HOST_MEM)
    st = TP.Store(reg, builds=False)
    be = TP.Backends(reg, store=st, **kw)

    def go(b_, pid, inspect=False):
        return TP.front_request(st, b_, inspect, 'GET', f'/p/{pid}/', {})
    try:
        check('crash: both pages built and their states saved',
              wait_for(lambda: {'a', 'b'} <= set(be.active), 30)
              and wait_for(lambda: all(os.path.exists(TP.state_path(sdir, k)) for k in
                                       (('a', False), ('a', True), ('b', False))), 10), sorted(os.listdir(sdir)))
        before = {i: go(be, 'a', i)[2] for i in (False, True)}

        def run_built():
            return (((be.active['a'].report or {}).get('built') or {}).get('a') or {}).get('run_built')
        wait_for(run_built, 10)
        rb0 = run_built()
        old = be.active['a'].pid
        os.kill(old, 9)
        t0 = time.time()
        s, _h, b = go(be, 'a')
        dt = time.time() - t0
        sw = be.swaps.get('a') or {}
        rep = be.active['a'].report or {}
        print(f'      crash: replaced from its saved state; first request answered {s} after {dt:.2f} s; swap {sw}',
              flush=True)
        check('crash: a backend killed (SIGKILL) is replaced from its saved state; the next request waits for it and is '
              'answered 200 within seconds', s == 200 and pid_in(b) not in (None, old) and dt < 10 and sw.get('restore')
              and sorted(rep.get('restored_keys') or []) == ['a', 'a:inspection'], (s, dt, sw, rep.get('restored')))
        check('crash: the page loaded from its saved state keeps the run directory its build started on (run_built: '
              'its inode number), so a run replaced later is still seen', rb0 is not None and run_built() == rb0
              and rb0 == TP.run_identity({'argv': ['--run', run_a]}), (rb0, run_built()))
        after = {i: go(be, 'a', i)[2] for i in (False, True)}
        check('crash: the page loaded from its saved state renders as built (both listeners, the pid aside)',
              all(re.sub(rb'pid=\d+', b'', after[i]) == re.sub(rb'pid=\d+', b'', before[i]) for i in (False, True)),
              (before, after))
        # adoption: this front ends, its backends serve on; a new front adopts them, builds nothing
        pids = {p: b_.pid for p, b_ in be.active.items()}
        be.close()
        check('front end: the backends serve on after their front ended (its state file names them)',
              all(TP.proc_start_ticks(p) is not None for p in pids.values())
              and set(json.load(open(os.path.join(socks, TP.STATE_FILE)))['active']) == {'a', 'b'}, pids)
        st2 = TP.Store(reg, builds=False)
        be2 = TP.Backends(reg, store=st2, **kw)
        try:
            s, _h, b = TP.front_request(st2, be2, False, 'GET', '/p/a/', {})
            check('adoption: a new front adopts the live backends (same pids) and answers at once',
                  be2.role == 'supervisor' and {p: b_.pid for p, b_ in be2.active.items()} == pids and s == 200
                  and pid_in(b) == pids['a'], ({p: b_.pid for p, b_ in be2.active.items()}, s))
            check('adoption: nothing is rebuilt (no candidate) when nothing changed',
                  not wait_for(lambda: bool(be2.cands), 2), be2.cands)
            # a second front on the same socket directory follows (routes from the state file) until the first ends
            st3 = TP.Store(reg, builds=False)
            be3 = TP.Backends(reg, store=st3, **kw)
            try:
                s3 = TP.front_request(st3, be3, False, 'GET', '/p/b/', {})[0]
                check('a second front on the same socket directory is a follower and serves from the routes',
                      be3.role == 'follower' and s3 == 200, (be3.role, s3))
                be2.close()
                check('the follower supervises once the first front ended',
                      wait_for(lambda: be3.role == 'supervisor', 10) and {p: b_.pid for p, b_ in be3.active.items()} == pids,
                      be3.role)
            finally:
                be3.stop_all()
        finally:
            be2.close()
        check('stop_all: every backend stopped', all(TP.proc_start_ticks(p) is None for p in pids.values())
              or wait_for(lambda: all(TP.proc_start_ticks(p) is None for p in pids.values()), 10), pids)
    finally:
        be.stop_all()


def test_review_fixes():
    """11. The fixes of the review of 2026-12-08: a backend that answers no report (SIGSTOP) is replaced as a crash; a crash
    during a rebuild is restored beside it; the memory guard defers, it does not fail; a build has a time limit; a page
    just greenlit answers 503 "being built" on the inspection listener; a retired backend is stopped only once no request
    (another front's too) is in flight; a registry that cannot be read, or an entry that fails its checks, leaves the
    registry before serving (crashes still replaced); saved states are pruned and a failed save deletes the older one; a
    new front adopts a backend whose report is late."""
    code = os.path.join(TMP, 'code_rf', 'page.py')
    os.makedirs(os.path.dirname(code))
    open(code, 'w').write(PAGE)
    run_a, run_b, run_c = (make_run(f'run_rf_{x}', 40, indexed=40) for x in 'abc')
    slow = {x: os.path.join(r, 'slow.txt') for x, r in zip('abc', (run_a, run_b, run_c))}
    reg = os.path.join(TMP, 'reg_rf.json')

    def regs(title_c, green_b=False, bad_b=False):
        eb = entry('b', code, run_b, greenlit=green_b)
        if bad_b:
            eb['kind'] = 'bogus'
        write_registry(reg, [entry('a', code, run_a, greenlit=True), eb, entry('c', code, run_c, title=title_c)])
    regs('c0')
    socks, sdir = os.path.join(TMP, 'srf'), os.path.join(TMP, 'state_rf')
    kw = dict(sock_dir=socks, python=sys.executable, build_wait_s=8.0, tick_s=0.1, report_s=0.3, retire_grace_s=1.0,
              state_dir=sdir, hung_s=2.0, **HOST_MEM)
    status_timeout = TP.Backends.STATUS_TIMEOUT_S
    TP.Backends.STATUS_TIMEOUT_S = 1.0                    # a stopped backend's report times out in 1 s
    st = TP.Store(reg, builds=False)
    be = TP.Backends(reg, store=st, **kw)
    be2 = None

    def go(pid, inspect=False, path='/'):
        return TP.front_request(st, be, inspect, 'GET', f'/p/{pid}{path}', {})

    def pid_of(page):
        b = be.active.get(page)
        return b.pid if b is not None else None
    try:
        check('review fixes: every page built and its states saved',
              wait_for(lambda: {'a', 'b', 'c'} <= set(be.active), 30)
              and wait_for(lambda: all(os.path.exists(TP.state_path(sdir, k)) for k in
                                       (('a', False), ('a', True), ('b', False), ('c', False))), 15), sorted(os.listdir(sdir)))
        # item 4: hung
        old_c = pid_of('c')
        os.kill(old_c, signal.SIGSTOP)
        t0 = time.time()
        ok = wait_for(lambda: pid_of('c') not in (None, old_c) and (be.swaps.get('c') or {}).get('restore'), 30)
        dt = time.time() - t0
        s = go('c')[0]
        print(f'      hung: replaced after {dt:.1f} s', flush=True)
        check('hung (review item 4): a serving backend that answers no report (SIGSTOP) is replaced from its saved state '
              'after HUNG_REPORTS reports missed and hung_s, and stopped; the page answers 200',
              ok and s == 200 and wait_for(lambda: not TP.proc_start_ticks(old_c), 15), (ok, s, be.swaps.get('c')))
        # item 3: a crash during a rebuild
        with open(slow['a'], 'w') as f:
            f.write('8')
        regs('c1')
        ok1 = wait_for(lambda: 'a' in be.cands and be.cands['a'].state in ('starting', 'building'), 20)
        old_a = pid_of('a')
        os.kill(old_a, 9)
        t0 = time.time()
        s, _h, body = go('a')
        dt = time.time() - t0
        during, sw = 'a' in be.cands, dict(be.swaps.get('a') or {})
        print(f'      crash during a rebuild: answered {s} after {dt:.1f} s; rebuild still under way: {during}', flush=True)
        check('crash during a rebuild (review item 3): the backend of a page being rebuilt killed (SIGKILL) is restored from '
              'its saved state beside the rebuild, which goes on; the page answers 200 within seconds',
              ok1 and s == 200 and pid_in(body) not in (None, old_a) and dt < 8 and sw.get('restore') and during,
              (ok1, s, dt, sw, during))
        ok2 = wait_for(lambda: (be.swaps.get('a') or {}).get('restore') is False, 30)
        check('... and the rebuild swaps in once built', ok2 and go('a')[0] == 200, be.swaps.get('a'))
        os.unlink(slow['a'])
        # item 6: the memory guard
        with open(slow['b'], 'w') as f:
            f.write('10')
        regs('c2')
        ok1 = wait_for(lambda: list(be.cands) == ['b'] and be.cands['b'].state == 'building' and not be.restoring, 30)
        cb, old_b = be.cands.get('b'), pid_of('b')
        be.mem_available = lambda: 64.0                    # below half the reserve (HOST_MEM: 256 MiB)
        ok2 = wait_for(lambda: 'b' not in be.cands and 'stopped' in (be.deferred.get('b') or {}), 15)
        s, _h, body = go('b')
        check('memory guard (review item 6): a rebuild the memory guard stops is deferred, not failed (no backoff); the '
              'version built before serves on', ok1 and ok2 and 'b' not in be.failures and s == 200
              and pid_in(body) == old_b and cb is not None and wait_for(lambda: not TP.proc_start_ticks(cb.pid), 15),
              (ok1, ok2, be.deferred.get('b'), be.failures.get('b'), s))
        be.mem_available = TP.mem_available_mib
        os.unlink(slow['b'])
        check('... and it is built again as soon as it fits', wait_for(lambda: pid_of('b') not in (None, old_b), 30)
              and go('b')[0] == 200, (be.deferred.get('b'), be.failures.get('b')))
        # item 4: the build timeout
        be.build_timeout = 2.0
        with open(slow['c'], 'w') as f:
            f.write('30')
        old_c = pid_of('c')
        regs('c3')
        ok = wait_for(lambda: 'did not end within' in str((be.failures.get('c') or {}).get('error')), 20)
        s, _h, body = go('c')
        check('build timeout (review item 4): a build not ended within build_timeout_s fails (stopped); the version built '
              'before serves on', ok and s == 200 and pid_in(body) == old_c, be.failures.get('c'))
        be.build_timeout = 1800.0
        os.unlink(slow['c'])
        # item 10: a page just greenlit
        with open(slow['b'], 'w') as f:
            f.write('8')
        be.build_wait_s = 2.0
        regs('c4', green_b=True)
        wait_for(lambda: (st.reg.get('b') or {}).get('greenlit'), 10)
        s, _h, body = go('b', True)
        check('just greenlit (review item 10): its inspection listener answers 503 "being built" while its backend with both '
              'listeners is built (not 500 "not built by this backend")', s == 503 and b'being built' in body,
              (s, body[:300]))
        be.build_wait_s = 8.0
        os.unlink(slow['b'])
        check('... and 200 once built', wait_for(lambda: go('b', True)[0] == 200, 30))
        # item 12: a retired backend with a request in flight another front forwarded
        old = be.active['a']
        regs('c5', green_b=True)
        ok1 = wait_for(lambda: any(x is old for x in be.retiring), 30, step=0.01)
        res = {}

        def direct():
            try:
                res['r'] = TP._uds_request(old.sock, 'GET', '/p/a/sleep', {TP.LISTENER_HEADER: 'review'}, timeout=30)
            except Exception as exc:                       # noqa: BLE001
                res['r'] = (f'{type(exc).__name__}: {exc}',)
        t = threading.Thread(target=direct)
        t.start()
        t.join(30)
        s = res.get('r', (None,))[0]
        check('retired backend (review item 12): a request in flight that its front did not forward (another front\'s, '
              'during a restart) is answered 200 before the backend is stopped', ok1 and s == 200
              and wait_for(lambda: not old.alive(), 15), (ok1, s))
        # item 5: a registry that cannot be read, an entry that fails its checks
        with open(reg + '.tmp', 'w') as f:
            f.write('{"pages": [')
        os.replace(reg + '.tmp', reg)
        ok1 = wait_for(lambda: st.reg_error is not None, 10)
        fs = TP.front_status(st, be)
        sa = [go(p)[0] for p in 'abc']
        check('broken registry (review item 5): a registry that cannot be parsed is not taken; every page serves on (200) '
              'with the registry read before; the error is in the front\'s status', ok1 and sa == [200] * 3
              and 'JSONDecodeError' in str((fs.get('registry_error') or {}).get('error')), (sa, fs.get('registry_error')))
        old_b = pid_of('b')
        os.kill(old_b, 9)
        s = go('b')[0]

        def restored_b():
            b = be.active.get('b')
            r = (b.report or {}) if b is not None else {}
            return (b is not None and b.pid != old_b and sorted(r.get('restored_keys') or []) == ['b', 'b:inspection']
                    and bool((r.get('registry_error') or {}).get('fallback')))
        check('... a backend that dies meanwhile is replaced all the same (from its saved state, its front\'s registry '
              'snapshot read in place of the registry) and answers 200', s == 200 and wait_for(restored_b, 15),
              (s, (be.active['b'].report or {}).get('registry_error') if 'b' in be.active else None))
        regs('c6', green_b=True, bad_b=True)
        ok1 = wait_for(lambda: [x['id'] for x in ((st.reg_error or {}).get('refused') or [])] == ['b'], 10)
        r = st.reg_error or {}
        check('an entry that fails its checks is left out alone: its entry of before serves on (200), the other entries are '
              'taken, the refusal reported', ok1 and r['refused'][0]['entry_before_serves'] and go('b')[0] == 200
              and st.reg['c'].get('title') == 'c6' and st.reg['b']['kind'] == 'review', r)
        regs('c7', green_b=True)
        check('... and a good registry clears the error', wait_for(lambda: st.reg_error is None, 10), st.reg_error)
        # item 8: saved states pruned; a failed save deletes the older state
        junk = [os.path.join(sdir, f) for f in ('zz_review.pkl', 'zz_inspection.77.pkl', 'c_inspection.pkl')]
        for f in junk:
            open(f, 'w').write('x')
        ok = wait_for(lambda: not any(os.path.exists(f) for f in junk), 10)
        check('saved states (review item 8): the states of a page that left the registry, and the inspection state of a page '
              'not greenlit, are deleted (in a state directory this registry owns); the others stay', ok
              and all(os.path.exists(TP.state_path(sdir, k)) for k in (('a', False), ('a', True), ('b', False), ('b', True)))
              and open(os.path.join(sdir, TP.STATE_OWNER)).read().strip() == reg, sorted(os.listdir(sdir)))
        p = TP.state_path(sdir, ('c', False))
        ok = wait_for(lambda: os.path.exists(p), 15)
        out = be._promote('c', types.SimpleNamespace(report={'saved': {'c': {'error': 'OSError: No space left on device'}}}))
        check('a failed save (review item 8): the saved state of the version it replaced is deleted (a crash then builds '
              'the page, never loads an older version)', ok and not os.path.exists(p) and out['c'].get('removed') == p, out)
        # item 2: adoption of a backend whose report is late
        pids = {x: b.pid for x, b in be.active.items()}
        be.close()
        os.kill(pids['b'], signal.SIGSTOP)
        try:
            st2 = TP.Store(reg, builds=False)
            be2 = TP.Backends(reg, store=st2, **kw)
        finally:
            os.kill(pids['b'], signal.SIGCONT)
        check('adoption (review item 2): a live backend of ours whose report is late (stopped while the front adopts) is '
              'adopted, not stopped, and reports again', {x: b.pid for x, b in be2.active.items()} == pids
              and wait_for(lambda: be2.active['b'].missed == 0 and be2.active['b'].report_t > time.time() - 5, 10),
              ({x: b.pid for x, b in be2.active.items()}, pids))
    finally:
        TP.Backends.STATUS_TIMEOUT_S = status_timeout
        for x in (be2, be):
            if x is not None:
                for b in list(x.active.values()) + list(x.cands.values()) + list(x.restoring.values()):
                    if b.alive():
                        os.kill(b.pid, signal.SIGCONT)
                x.stop_all()


def test_deploy_fixes():
    """13. The fixes of the deploy review of 2026-12-08 (items 2, 4, 8): the time a build waits on its run's page-index
    rebuild is not counted in the build's time limit; a front restarted while a page's entry is refused adopts the page's
    backend and keeps its saved states (its entry of before, from the registry snapshot, serves on - a crash of it is
    restored), until the entry is valid again or leaves a valid registry; a saved state whose promotion fails deletes the
    older state. The inspection listener's /_status and STATUS_PATH give a refused entry, and a failed build, only by name
    and error class (third and fourth rounds)."""
    gdir = os.path.join(TMP, 'code_df')
    os.makedirs(gdir)
    code = os.path.join(gdir, 'page.py')
    open(code, 'w').write(PAGE)
    open(os.path.join(gdir, G.BUILDER), 'w').write(BUILDER)
    run_a, run_b = make_run('run_df_a', 40, indexed=40), make_run('run_df_b', 40, indexed=40)
    big = make_run('run_df_big', G.SERIAL_MAX + 1, indexed=0)   # more folders unread than SERIAL_MAX: its index is rebuilt
    with open(os.path.join(big, 'builder_sleep.txt'), 'w') as f:
        f.write('10')
    reg = os.path.join(TMP, 'reg_df.json')
    ea, eb, eg = entry('a', code, run_a, greenlit=True), entry('b', code, run_b), entry('g', code, big)
    write_registry(reg, [ea, eb])
    socks, sdir = os.path.join(TMP, 'sdf'), os.path.join(TMP, 'state_df')
    kw = dict(sock_dir=socks, python=sys.executable, build_wait_s=8.0, tick_s=0.1, report_s=0.3, retire_grace_s=1.0,
              state_dir=sdir, **HOST_MEM)
    st = TP.Store(reg, builds=False)
    be = TP.Backends(reg, store=st, **kw)
    be2 = None

    def go(st_, be_, pid):
        return TP.front_request(st_, be_, False, 'GET', f'/p/{pid}/', {})
    try:
        check('deploy fixes: every page built and its states saved', wait_for(lambda: {'a', 'b'} <= set(be.active), 30)
              and wait_for(lambda: all(os.path.exists(TP.state_path(sdir, k)) for k in
                                       (('a', False), ('a', True), ('b', False))), 15), sorted(os.listdir(sdir)))
        # item 4: the build's time limit and the page-index rebuild it waits on
        be.build_timeout = 5.0
        t0 = time.time()
        write_registry(reg, [ea, eb, eg])
        ok = wait_for(lambda: 'g' in be.active or 'g' in be.failures, 60)
        dt = time.time() - t0
        rep = (be.active['g'].report or {}) if 'g' in be.active else {}
        s, _h, body = go(st, be, 'g')
        print(f'      build timeout: built in {dt:.1f} s, of which {rep.get("index_wait_s")} s waiting on the index rebuild',
              flush=True)
        check('build timeout (item 4): a build that waits on its run\'s page-index rebuild (10 s, more than the build\'s '
              'limit of 5 s) is not stopped: the wait is not counted (its report\'s index_wait_s); it swaps in and serves '
              'the rebuilt index', ok and 'g' in be.active and 'g' not in be.failures and dt > 10
              and (rep.get('index_wait_s') or 0) >= 9.5 and s == 200 and b'serial=0 ' in body
              and len(builder_calls(big)) == 1, (ok, round(dt, 1), be.failures.get('g'), rep.get('index_wait_s'), s))
        be.build_timeout = TP.BUILD_TIMEOUT_S
        # item 8: a promotion that fails deletes the older state
        p = TP.state_path(sdir, ('g', False))
        ok = wait_for(lambda: os.path.exists(p), 15)
        out = be._promote('g', types.SimpleNamespace(report={'saved': {'g': {'path': os.path.join(sdir, 'gone.pkl'),
                                                                                 'bytes': 1}}}))
        check('a failed promotion (item 8): the new saved state not renamed into place - the older state is deleted (a '
              'crash then builds the page, never loads an older version)', ok and 'not promoted' in
              str(out['g'].get('error')) and out['g'].get('removed') == p and not os.path.exists(p), out)
        # item 2: a front restarted while an entry is refused
        pid_b = be.active['b'].pid
        states_b = sorted(f for f in os.listdir(sdir) if f.startswith('b_'))
        be.close()                                         # the front ends; its backends serve on
        write_registry(reg, [ea, dict(eb, argv=5), eg])
        st2 = TP.Store(reg, builds=False)
        be2 = TP.Backends(reg, store=st2, **kw)
        time.sleep(2.0)                                    # rounds of reports and of state pruning (report_s 0.3 s)
        r = st2.reg_error or {}
        ref = (r.get('refused') or [{}])[0]
        b2 = be2.active.get('b')
        check('front restart with a refused entry (item 2): the page\'s running backend is adopted (the same pid), not '
              'retired, and serves 200; its saved states are kept; the refusal is reported, its entry of before (from the '
              'registry snapshot) serving on', b2 is not None and b2.pid == pid_b and go(st2, be2, 'b')[0] == 200
              and not any(x.pid == pid_b for x in be2.retiring) and states_b == ['b_review.pkl']
              and sorted(f for f in os.listdir(sdir) if f.startswith('b_')) == states_b and ref.get('id') == 'b'
              and ref.get('entry_before_serves') is True and st2.reg['b']['argv'] == eb['argv'] and 'b' in st2.refused_kept,
              (sorted(be2.active), b2 and b2.pid, pid_b, r, states_b, sorted(os.listdir(sdir))))
        sti, srv = (json.loads(TP.front_request(st2, be2, x, 'GET', '/_status', {})[2]) for x in (True, False))
        fsi, fsr = (json.loads(TP.front_request(st2, be2, x, 'GET', TP.STATUS_PATH, {})[2]) for x in (True, False))
        pub = [x.get('registry_error') for x in (sti, fsi)] + [b['registry_error'] for b in sti.get('backends', [])
                                                                if b.get('registry_error')]
        check('the inspection listener\'s /_status and STATUS_PATH (review of 2026-12-08, third round, nit e): a refused '
              'entry gives only its name and error class, as the banner - no message, entry contents or registry path; the '
              'review listener\'s give the full text', all(set(x) <= {'at', 'error_class', 'refused'} for x in pub)
              and all(x.get('refused') == [{'id': 'b', 'error_class': 'RegistryError', 'entry_before_serves': True}]
                      for x in pub[:2]) and 'registry' not in sti and 'registry' not in fsi
              and (fsi.get('pages') or {}).get('b', {}).get('entry_refused') == 'RegistryError'
              and srv.get('registry') == reg and ((srv.get('registry_error') or {}).get('refused') or [{}])[0].get('error')
              and len(str((fsr.get('pages') or {}).get('b', {}).get('entry_refused'))) > len('RegistryError'),
              (pub, (srv.get('registry_error') or {}).get('refused'), (fsr.get('pages') or {}).get('b', {}).get(
                  'entry_refused')))
        # fourth round, item 4: a failed build (here one set by hand on page g) - on the inspection listener only its
        # name and error class, in each backend's errors and states of /_status and in STATUS_PATH; the full text on the
        # review listener
        secret = 'g: 4242: ValueError: /x/private/path.log entry argv=[secret]'
        with be2.lock:
            be2.failures['g'] = {'at': time.time(), 'error': secret, 'pid': None, 'log': '/x/private/g.log', 'why': 'test',
                                 'sig': be2._sig('g'), 'entry': 'md5-of-g', 't': time.time(), 'key': 'g',
                                 'index_stale': True, 'command': 'rebuild /x/private'}
        try:
            sti, srv = (TP.front_request(st2, be2, x, 'GET', '/_status', {})[2].decode() for x in (True, False))
            fsi, fsr = (TP.front_request(st2, be2, x, 'GET', TP.STATUS_PATH, {})[2].decode() for x in (True, False))
        finally:
            with be2.lock:
                be2.failures.pop('g', None)
        fail_i = [b for b in json.loads(sti)['backends'] if b.get('role') == 'failed' and b.get('page') == 'g']
        fs_g = json.loads(fsi)['pages'].get('g', {})
        states_err = TP.state_public({'state': 'failed', 'error': secret, 'at': 'T', 'command': 'c'})
        check('the inspection listener\'s /_status and STATUS_PATH (review of 2026-12-08, fourth round, item 4): a failed '
              'build gives only its page\'s name and error class there - no message, entry, log path or command; the '
              'review listener\'s give the full text', '/x/private' not in sti and '/x/private' not in fsi
              and fail_i and fail_i[0].get('errors') == {'g': {'error_class': 'ValueError'}}
              and fs_g.get('failure', {}).get('error_class') == 'ValueError' and set(fs_g['failure']) == {'error_class', 'at'}
              and states_err == {'state': 'failed', 'at': 'T', 'error_class': 'ValueError'}
              and TP.error_public({'error': 'its backend (pid 1) did not answer within 30 s'}) == {'error_class': 'error'}
              and secret in srv and '/x/private/g.log' in srv and secret in fsr and '/x/private/g.log' in fsr,
              (fail_i, fs_g.get('failure'), states_err))
        os.kill(pid_b, 9)

        def restored():
            x = be2.active.get('b')
            return x is not None and x.pid != pid_b and 'b' in ((x.report or {}).get('restored_keys') or [])
        ok = wait_for(restored, 20)
        check('... a crash of that backend meanwhile is restored from its saved state (the backend takes the entry of '
              'before from its front\'s registry snapshot) and serves 200', ok and go(st2, be2, 'b')[0] == 200,
              (sorted(be2.active), be2.failures.get('b'), (be2.active['b'].report or {}).get('restored')
               if 'b' in be2.active else None))
        pid_b = be2.active['b'].pid if ok else None
        write_registry(reg, [ea, eb, eg])
        ok = wait_for(lambda: st2.reg_error is None and not st2.refused_kept, 10)
        ok2 = wait_for(lambda: (be2.active.get('b') or types.SimpleNamespace(pid=pid_b)).pid not in (None, pid_b)
                       and 'b' not in be2.cands, 30)
        check('... once the entry is valid again, the page is handled as every other: rebuilt for the registry change and '
              'swapped in, serving 200', ok and ok2 and go(st2, be2, 'b')[0] == 200,
              (st2.reg_error, sorted(be2.cands), be2.swaps.get('b'), be2.failures.get('b')))
        pid_b = be2.active['b'].pid if ok2 else None
        write_registry(reg, [ea, dict(eb, argv=5), eg])
        wait_for(lambda: 'b' in st2.refused_kept, 10)
        write_registry(reg, [ea, eg])
        ok = wait_for(lambda: 'b' not in be2.active and not any(f.startswith('b_') for f in os.listdir(sdir)), 15)
        check('... and once a valid registry no longer has it, its backend is retired and its saved states are deleted',
              ok and wait_for(lambda: not TP.proc_start_ticks(pid_b), 15), (sorted(be2.active), sorted(os.listdir(sdir))))
    finally:
        for x in (be2, be):
            if x is not None:
                x.stop_all()


def test_page_state():
    """8 (the save itself). A built page saved and loaded in another process renders the same; a change of its code since
    the save refuses the load (then it is built instead)."""
    code = os.path.join(TMP, 'code_ps', 'page.py')
    os.makedirs(os.path.dirname(code))
    open(code, 'w').write(PAGE)
    run = make_run('run_ps', 40, indexed=40)
    reg = os.path.join(TMP, 'reg_ps.json')
    write_registry(reg, [entry('a', code, run, greenlit=True)])
    st = TP.Store(reg, build_wait_s=None)
    pg = st.get('a', True)
    path = os.path.join(TMP, 'ps', 'a.pkl')
    from exopipe.phase3.lib.serve import page_state as PS
    info = PS.save(path, pg.mod, {'code': code, 'helpers': {}, 'env': pg.env, 'entry': pg.entry, 'inspect': True,
                                  'built': pg.built})
    want = TP.run_request(pg, 'GET', '/', {})[2]
    prog = ('import sys, json; sys.path.insert(0, %r); from exopipe.phase3.lib.serve import two_port as TP, page_state as PS\n'
            'TP.install_env()\n'
            'try:\n'
            '    meta, mod = PS.load(%r, TP._ENV.use, TP.prepare_module)\n'
            '    pg = TP.Page(meta["entry"], meta["inspect"], mod, meta["env"])\n'
            '    print(json.dumps({"body": TP.run_request(pg, "GET", "/", {})[2].decode(), "load_s": meta["load_s"]}))\n'
            'except PS.StateRefused as e:\n'
            '    print(json.dumps({"refused": str(e)}))\n') % (REPO, path)
    out = json.loads(subprocess.run([sys.executable, '-c', prog], capture_output=True, text=True, timeout=60).stdout)
    check('page_state: a built page saved and loaded by another process renders the same (but its pid)',
          info['bytes'] > 0 and 'body' in out and re.sub(r'pid=\d+', '', out['body']) == re.sub(r'pid=\d+', '', want.decode()),
          (info, out))
    sd = os.path.join(TMP, 'ps_state')
    os.makedirs(sd)
    st._save(('a', True), pg, sd)
    os.replace(TP.save_path(sd, ('a', True)), TP.state_path(sd, ('a', True)))

    def restore():
        try:
            st._restore(('a', True), TP._Build(fg=False), sd)
            return 'loaded'
        except PS.StateRefused as exc:
            return str(exc)
    r1 = restore()
    write_registry(reg, [entry('a', code, run, greenlit=True, argv=['--slow', '0'])])
    st.reload()
    r2 = restore()
    check('page_state: a saved state passes the entry check for the registry entry it was saved from (in this process its '
          'load then stops at the module built here), and is refused for another (its entry changed, or its page id used '
          'again by another page)', 'another registry entry' not in r1 and 'already loaded in this process' in r1
          and 'another registry entry' in r2, (r1, r2))
    with open(code, 'a') as f:
        f.write('\n# changed\n')
    out = json.loads(subprocess.run([sys.executable, '-c', prog], capture_output=True, text=True, timeout=60).stdout)
    check('page_state: a change of the page code since the save refuses the load', 'changed since the save' in
          out.get('refused', ''), out)


def free_ports(n=2, lo=18700, hi=18800):
    """n consecutive free TCP ports on 127.0.0.1 within [lo, hi) (the private range of these tests)."""
    for p in range(lo, hi - n + 1):
        ok = True
        for q in range(p, p + n):
            s = socket.socket()
            try:
                s.bind(('127.0.0.1', q))
            except OSError:
                ok = False
            finally:
                s.close()
        if ok:
            return list(range(p, p + n))
    raise RuntimeError('no free ports')


def http_get(port, path, timeout=10):
    c = http.client.HTTPConnection('127.0.0.1', port, timeout=timeout)
    try:
        c.request('GET', path)
        r = c.getresponse()
        return r.status, r.getheaders(), r.read()
    finally:
        c.close()


def test_front_restart():
    """7 over TCP. A front restarted (a second front started on the same ports and socket directory, SO_REUSEPORT; then
    the first one SIGTERMed) - every request answered 200, by the same page backends. And the first cutover from a front
    without SO_REUSEPORT: prebuild on a new socket directory, a new front that waits for the ports; the gap measured."""
    code = os.path.join(TMP, 'code_fr', 'page.py')
    os.makedirs(os.path.dirname(code))
    open(code, 'w').write(PAGE)
    run_a = make_run('run_fr_a', 40, indexed=40)
    reg = os.path.join(TMP, 'reg_fr.json')
    write_registry(reg, [entry('a', code, run_a, greenlit=True), entry('b', code, run_a)])
    socks, sdir = os.path.join(TMP, 'sf'), os.path.join(TMP, 'state_fr')
    p1, p2 = free_ports()
    env = dict(os.environ, PYTHONPATH=REPO)
    logs = []

    def front(*extra):
        log = open(os.path.join(TMP, f'front_{len(logs)}.log'), 'w')
        logs.append(log.name)
        return subprocess.Popen([sys.executable, '-m', 'exopipe.phase3.lib.serve.two_port', 'serve', reg, '--review-port',
                                 str(p1), '--inspection-port', str(p2), '--sock-dir', socks, '--state-dir', sdir,
                                 '--build-wait-s', '10'] + HOST_MEM_ARGS + list(extra), cwd=REPO, env=env, stdout=log,
                                stderr=subprocess.STDOUT)

    def ok(port, path):
        try:
            return http_get(port, path)[0] == 200
        except OSError:
            return False
    fa = fb = fc = None
    try:
        fa = front()
        check('front restart: the first front serves both pages on both listeners',
              wait_for(lambda: ok(p1, '/p/a/') and ok(p2, '/p/a/') and ok(p1, '/p/b/'), 60), open(logs[0]).read()[-2000:])
        pids = {p: pid_in(http_get(p1, f'/p/{p}/')[2]) for p in ('a', 'b')}
        # a front of ANOTHER socket directory on the same ports: SO_REUSEPORT would let it bind (the kernel allows it to this
        # user: the control below) and split the connections between two fronts; it is refused, nothing built
        ctl = socket.socket()
        try:
            ctl.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEPORT, 1)
            ctl.bind(('127.0.0.1', p1))                    # bound, never listening: it takes no connection
            shareable = True
        except OSError:
            shareable = False
        finally:
            ctl.close()
        other, other2 = os.path.join(TMP, 'sf_other'), os.path.join(TMP, 'sf_other2')

        def other_front(sock, *extra, timeout=30):
            """A front on ``sock`` and the same ports, run to its end: one that serves (not refused) is ended at the
            timeout, its returncode None."""
            try:
                return subprocess.run([sys.executable, '-m', 'exopipe.phase3.lib.serve.two_port', 'serve', reg,
                                       '--review-port', str(p1), '--inspection-port', str(p2), '--sock-dir', sock]
                                      + HOST_MEM_ARGS + list(extra), cwd=REPO, env=env, capture_output=True, text=True,
                                      timeout=timeout)
            except subprocess.TimeoutExpired as exc:
                err = exc.stderr.decode(errors='replace') if isinstance(exc.stderr, bytes) else (exc.stderr or '')
                return types.SimpleNamespace(returncode=None, stderr=err)
        r = other_front(other)
        TP.stop_backends(other)                            # none, unless it was not refused
        check('front of another socket directory on the same ports: refused before anything is built (the control: the '
              'kernel would let it share the port with SO_REUSEPORT)', shareable and r.returncode not in (0, None)
              and 'REFUSED' in r.stderr and 'no front supervises' in r.stderr
              and not os.path.exists(os.path.join(other, TP.STATE_FILE)) and ok(p1, '/p/a/'), (shareable, r.returncode,
                                                                                               r.stderr[-800:]))
        t0 = time.time()
        r = other_front(other2, '--wait-for-ports-s', '2')
        left = TP.stop_backends(other2)                    # what it started while it waited for the ports: stopped by it
        check('... and with --wait-for-ports-s: it waits for the port to be free, then is refused (never shares it), and '
              'stops the backends it started meanwhile (none left running)',
              r.returncode not in (0, None) and 'REFUSED' in r.stderr and time.time() - t0 >= 2.0 and ok(p1, '/p/a/')
              and pid_in(http_get(p1, '/p/a/')[2]) == pids['a'] and left == []
              and 'stopped the backends this front started' in r.stdout + r.stderr,
              (r.returncode, left, r.stderr[-800:]))
        hs = [Hammer(lambda: http_get(p1, '/p/a/')), Hammer(lambda: http_get(p2, '/p/a/'))]
        time.sleep(0.5)
        fb = front()                                       # the restart: a second front on the same directory and ports
        rc = fa.wait(60)                                   # the first one ends by itself once the second serves
        time.sleep(1.0)
        out = hs[0].end() + hs[1].end()
        print(f'      front restart: {len(out)} requests, {dict(statuses(out))}', flush=True)
        check('front restart: the second front takes the first one\'s listening sockets (handed over) and the first one ends',
              rc == 0 and 'listening sockets handed over by front' in open(logs[1]).read()
              and 'serves on this front\'s listening sockets now' in open(logs[0]).read(),
              (rc, open(logs[0]).read()[-800:], open(logs[1]).read()[-800:]))
        check('front restart: every request on both listeners answered 200 throughout, by the same page backend (no '
              'rebuild, no connection refused or reset)', out and statuses(out) == {200: len(out)}
              and {p for _s, p, _t in out} == {pids['a']}, (statuses(out), open(logs[1]).read()[-1500:]))
        check('front restart: the second front supervises now (it adopted the backends)',
              wait_for(lambda: json.loads(http_get(p1, TP.STATUS_PATH)[2])['role'] == 'supervisor', 10)
              and json.loads(http_get(p1, TP.STATUS_PATH)[2])['pages']['b']['backend']['pid'] == pids['b'])
        fb.send_signal(signal.SIGTERM)
        fb.wait(60)
        fb = None
        check('front end: the page backends serve on after the front ended', all(TP.proc_start_ticks(p) for p in
                                                                                 pids.values()), pids)
        # the first cutover: an old front without SO_REUSEPORT holds the ports (a stand-in); the backends are built on a
        # new socket directory before (prebuild); a new front adopts them and waits for the ports
        TP.stop_backends(socks)
        from http.server import BaseHTTPRequestHandler, HTTPServer

        class Old(BaseHTTPRequestHandler):
            def do_GET(self):
                self.send_response(200)
                self.send_header('Content-Length', '3')
                self.end_headers()
                self.wfile.write(b'old')

            def log_message(self, *a):
                pass
        olds = [HTTPServer(('127.0.0.1', p), Old) for p in (p1, p2)]
        ots = [threading.Thread(target=o.serve_forever, daemon=True) for o in olds]
        for t in ots:
            t.start()
        socks2 = os.path.join(TMP, 'sf2')
        r = subprocess.run([sys.executable, '-m', 'exopipe.phase3.lib.serve.two_port', 'prebuild', reg, '--sock-dir', socks2,
                            '--state-dir', sdir] + HOST_MEM_ARGS, cwd=REPO, env=env, capture_output=True, text=True,
                           timeout=300)
        pre = json.loads(r.stdout) if r.returncode == 0 else {}
        check('cutover: prebuild builds and verifies every page on a new socket directory, then ends leaving them serving',
              r.returncode == 0 and {p: x['state'] for p, x in pre['pages'].items()} == {'a': 'served', 'b': 'served'}
              and all(TP.proc_start_ticks(x['pid']) for x in pre['pages'].values()), (r.returncode, r.stdout[-800:],
                                                                                       r.stderr[-800:]))
        hs = [Hammer(lambda: http_get(p1, '/p/a/'), gap=0.005)]
        socks = socks2
        fc = subprocess.Popen([sys.executable, '-m', 'exopipe.phase3.lib.serve.two_port', 'serve', reg, '--review-port',
                               str(p1), '--inspection-port', str(p2), '--sock-dir', socks2, '--state-dir', sdir,
                               '--wait-for-ports-s', '60'] + HOST_MEM_ARGS, cwd=REPO, env=env,
                              stdout=open(os.path.join(TMP, 'front_c.log'), 'w'), stderr=subprocess.STDOUT)
        time.sleep(3.0)                                    # it starts and adopts, the ports still taken
        t_close = time.time()
        for o in olds:
            o.shutdown()
            o.server_close()
        check('cutover: the new front serves the prebuilt pages once the old front released the ports',
              wait_for(lambda: ok(p1, '/p/a/') and ok(p2, '/p/a/'), 30), open(os.path.join(TMP, 'front_c.log')).read()[-1500:])
        time.sleep(0.5)
        out = hs[0].end()
        olds_n = sum(1 for s, p, _t in out if s == 200 and p is None)
        news = [i for i, (s, p, _t) in enumerate(out) if s == 200 and p == pre['pages']['a']['pid']]
        last_old = max(i for i, (s, p, _t) in enumerate(out) if s == 200 and p is None)
        gap_n = news[0] - last_old - 1 if news else None
        bad = [s for s, _p, _t in out[last_old + 1:news[0]]] if news else []
        print(f'      cutover: {olds_n} answers by the old front, then {gap_n} failed requests (at 5 ms intervals) before '
              f'the first answer of the new front: {collections.Counter(bad)}', flush=True)
        check('cutover: the gap between the old front\'s last answer and the new front\'s first is under 2 s, and the new '
              'front serves the prebuilt backend (no rebuild)', news and out[news[0]][0] == 200 and gap_n is not None
              and sum(t for _s, _p, t in out[last_old + 1:news[0]]) + 0.005 * gap_n < 2.0
              and {p for s, p, _t in out[news[0]:]} == {pre['pages']['a']['pid']}, (gap_n, bad[:5]))
        TEST_GAP.append(dict(failed=gap_n, kinds=dict(collections.Counter(bad)), at=t_close))
    finally:
        for f in (fa, fb, fc):
            if f is not None and f.poll() is None:
                f.send_signal(signal.SIGTERM)
                f.wait(60)
        for d in (os.path.join(TMP, 'sf'), os.path.join(TMP, 'sf2'), os.path.join(TMP, 'sf_other'),
                  os.path.join(TMP, 'sf_other2')):
            try:
                TP.stop_backends(d)
            except RuntimeError:
                pass


# A stand-in of the live front of one backend per code tree (two_port at dcbd9dd, the front hub_cutover.py replaces): its
# command line is a two_port front's (hub_cutover.old_front checks it), it binds both ports WITHOUT SO_REUSEPORT and cannot
# hand them over, its /_status has no "role" (the cutover's probe tells the old front from the new one by it), it has one
# child process (its "backend"), and on SIGTERM it stops that child, then ends (dcbd9dd's serve: stop_all, then exit).
OLD_FRONT = r'''
import os, signal, subprocess, sys, threading, time
from http.server import BaseHTTPRequestHandler, HTTPServer
_d = os.environ.get('OLD_FRONT_DELAY_FILE')
if _d and os.path.exists(_d):                       # a slow start: a rollback waits for it (signals sent meanwhile)
    time.sleep(float(open(_d).read()))
a = sys.argv[1:]
ports = [int(a[a.index('--review-port') + 1]), int(a[a.index('--inspection-port') + 1])]
kid = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(600)'])
_f = os.environ.get('OLD_FRONT_FAIL_FILE')
class H(BaseHTTPRequestHandler):
    def do_GET(self):
        body = b'{"backends": []}' if self.path == '/_status' else b'old'
        fail = self.path.startswith('/p/') and _f and os.path.exists(_f)    # its pages fail (the rollback's page probe)
        self.send_response(503 if fail else 200); self.send_header('Content-Length', str(len(body))); self.end_headers()
        self.wfile.write(body)
    def log_message(self, *x):
        pass
srv = [HTTPServer(('127.0.0.1', p), H) for p in ports]
for s in srv:
    threading.Thread(target=s.serve_forever, daemon=True).start()
print('old front serving', flush=True)
stop = threading.Event()
signal.signal(signal.SIGTERM, lambda *x: stop.set())
stop.wait()
kid.terminate()
kid.wait()
'''


def test_hub_cutover():
    """10. The first cutover's script (lib/serve/hub_cutover.py) against a stand-in of the live front (OLD_FRONT) on private
    ports: the dry run (the default) reads only and plans; a pid that is not a two_port front of these ports, and the old
    front's own socket directory, are refused before anything is built; --execute prebuilds and verifies every page on a new
    socket directory, starts the new front, sends SIGTERM to the old one, and the new front serves every page on both ports;
    the old front and its backend are gone and the report records each step and the gap. The lock directory (third round,
    should-fix 2): <$XDG_RUNTIME_DIR, else /run/user/<uid>>/two_port_locks unless given; the new front gets it explicitly;
    the preflight refuses one that does not exist or is not the old front's."""
    code = os.path.join(TMP, 'code_hc', 'page.py')
    os.makedirs(os.path.dirname(code))
    open(code, 'w').write(PAGE)
    run_a = make_run('run_hc_a', 40, indexed=40)
    reg = os.path.join(TMP, 'reg_hc.json')
    write_registry(reg, [entry('a', code, run_a, greenlit=True), entry('b', code, run_a)])
    p1, p2 = free_ports()
    old_sock, new_sock = os.path.join(TMP, 'hco'), os.path.join(TMP, 'hcn')
    sdir, lists = os.path.join(TMP, 'state_hc'), os.path.join(TMP, 'lists_hc')
    report = os.path.join(TMP, 'cutover_hc.json')
    env = dict(os.environ, PYTHONPATH=REPO)
    lock_dir = os.path.join(os.environ['XDG_RUNTIME_DIR'], 'two_port_locks')     # the stand-in old front's (and the default)
    os.makedirs(lock_dir, exist_ok=True)
    old = subprocess.Popen([sys.executable, '-c', OLD_FRONT, 'serve', reg, 'fake_two_port', '--review-port', str(p1),
                            '--inspection-port', str(p2), '--sock-dir', old_sock], stdout=subprocess.PIPE, text=True)
    new_pid = None

    def cutover(*extra, old_pid=None, sock=new_sock):
        r = subprocess.run([sys.executable, '-m', 'exopipe.phase3.lib.serve.hub_cutover', '--old-pid',
                            str(old.pid if old_pid is None else old_pid), '--registry', reg, '--review-port', str(p1),
                            '--inspection-port', str(p2), '--sock-dir', sock, '--state-dir', sdir, '--lists-dir', lists,
                            '--python', sys.executable, '--tree', REPO, '--report', report] + HOST_MEM_ARGS + list(extra),
                           cwd=REPO, env=env, capture_output=True, text=True, timeout=600)
        try:
            out = json.loads(r.stdout)
        except ValueError:
            out = {}
        return r.returncode, out, r.stderr

    def ok_steps(rep):
        return {s['step']: s['ok'] for s in rep.get('steps', [])}

    def children(pid):
        out = []
        for x in os.listdir('/proc'):
            try:
                if x.isdigit() and int(open(f'/proc/{x}/stat').read().rsplit(')', 1)[1].split()[1]) == pid:
                    out.append(int(x))
            except (OSError, ValueError, IndexError):
                pass
        return out
    try:
        from exopipe.phase3.config import CFG
        from exopipe.phase3.lib.serve import hub_cutover as HC, register
        S = CFG.serve
        a = HC.parse_args(['--old-pid', '1'])
        pre, front, env_c = HC.commands(a)
        want = register.server_argv(os.path.join(S.TWO_PORT_DIR, S.TWO_PORT_REGISTRY), S.HUB_PORT, S.INSPECTION_HUB_PORT,
                                    python=HC.PYTHON)
        src = open(HC.__file__).read()
        check('cutover script (review of 2026-12-08, item 7): its new front\'s command is register.server_argv\'s (the one '
              'source of the hub\'s socket, state and lists directories: serve.TWO_PORT_SOCK_NAME under TWO_PORT_RUN_DIR, '
              'TWO_PORT_STATE_DIR, LISTS_DIR), between nice -n<TWO_PORT_NICE> and the wait for the ports; its prebuild uses '
              'the same socket and state directories; its environment serve.TWO_PORT_SERVER_ENV; no directory literal of '
              'its own', front == ['nice', f'-n{S.TWO_PORT_NICE}'] + want + ['--wait-for-ports-s', '120']
              and want[want.index('--sock-dir') + 1] == os.path.join(S.TWO_PORT_RUN_DIR, f'two_port_{S.HUB_PORT}')
              and want[want.index('--state-dir') + 1] == S.TWO_PORT_STATE_DIR
              and want[want.index('--lists-dir') + 1] == S.LISTS_DIR
              and pre[pre.index('--sock-dir') + 1] == a.sock_dir and pre[pre.index('--state-dir') + 1] == a.state_dir
              and all(env_c.get(k) == v for k, v in S.TWO_PORT_SERVER_ENV.items())
              and S.TWO_PORT_RUN_DIR not in src and S.TWO_PORT_STATE_DIR not in src
              and register.sock_dir(29765) == os.path.join(S.TWO_PORT_RUN_DIR, 'two_port_29765')
              and '--state-dir' not in register.server_argv('r.json', 29765, 29795, python='py'), (front, want, pre))
        saved = {k: os.environ.get(k) for k in (TP.LOCK_DIR_ENV, 'XDG_RUNTIME_DIR')}
        try:
            os.environ[TP.LOCK_DIR_ENV] = '/x/locks'
            r1 = TP.lock_dir()
            del os.environ[TP.LOCK_DIR_ENV]
            os.environ['XDG_RUNTIME_DIR'] = '/x/run'
            r2 = TP.lock_dir()
            del os.environ['XDG_RUNTIME_DIR']
            r3 = TP.lock_dir()
        finally:
            for k, v in saved.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v
        run = f'/run/user/{os.getuid()}'
        check('cutover script (review of 2026-12-08, third round, should-fix 2): the lock directory is $TWO_PORT_LOCK_DIR '
              'when given, else <$XDG_RUNTIME_DIR, else /run/user/<uid> when it exists (not /tmp)>/two_port_locks - where '
              'every legacy label writer locks; the cutover gives it to the new front explicitly (its environment)',
              r1 == '/x/locks' and r2 == '/x/run/two_port_locks'
              and r3 == os.path.join(run if os.path.isdir(run) else '/tmp', 'two_port_locks')
              and a.lock_dir == TP.LOCK_DIR and env_c.get(TP.LOCK_DIR_ENV) == a.lock_dir, (r1, r2, r3, a.lock_dir))
        real_fs = HC.fs_type
        try:
            HC.fs_type = lambda p: ('lustre', '/lustre')
            on_lustre = HC.sock_dir_check(os.path.join(TMP, 'hc_lustre'))[0]
        finally:
            HC.fs_type = real_fs
        check('cutover script (review of 2026-12-08, second round, item 6): the hub\'s socket directory (its sockets, '
              'supervisor lock and registry snapshot) is on node-local persistent storage - serve.TWO_PORT_RUN_DIR, not '
              '/run/user/<uid> (removed at the last logout) -, and the preflight refuses one under /run/user or on Lustre',
              not S.TWO_PORT_RUN_DIR.startswith('/run/') and not S.TWO_PORT_RUN_DIR.startswith('/lustre')
              and '/run/user' in str(HC.sock_dir_check(f'/run/user/{os.getuid()}/two_port_x')[0])
              and 'lustre' in str(on_lustre) and HC.sock_dir_check(os.path.join(TMP, 'hc_new', 'x'))[0] is None,
              (S.TWO_PORT_RUN_DIR, on_lustre))

        class Reentrant:                                  # stderr while a signal's line is printed inside another line's
            def write(self, x):
                raise RuntimeError("reentrant call inside <_io.BufferedWriter name='<stderr>'>")

            def flush(self):
                pass
        real_err, real_log, lp = sys.stderr, dict(HC._LOG), os.path.join(TMP, 'hc_log_test.log')
        raised = None
        try:
            sys.stderr, HC._LOG['path'] = Reentrant(), lp
            HC.log('a line (test)')
        except BaseException as exc:                      # noqa: BLE001 - what the fix prevents
            raised = exc
        finally:
            sys.stderr = real_err
            HC._LOG.update(real_log)
        check('cutover script (second round, must-fix 1): log() never raises - a line it cannot print (here "reentrant '
              'call": a signal\'s line printed inside another) is swallowed, and the log file has it',
              raised is None and 'a line (test)' in open(lp).read(), raised)
        check('cutover script: the stand-in old front serves both ports', old.stdout.readline().strip() == 'old front serving'
              and http_get(p1, '/p/a/')[2] == b'old' and http_get(p2, '/p/a/')[2] == b'old')
        kid = [k for k in children(old.pid) if TP.proc_cmdline(k)[-1:] == ['import time; time.sleep(600)']]
        rc, rep, err = cutover()
        check('cutover script: the dry run (the default) passes every preflight step and prints the plan (prebuild, verify, '
              'new front, switch, check, rollbacks), building, starting and stopping nothing',
              rc == 0 and rep.get('mode') == 'dry-run' and rep.get('steps') and all(ok_steps(rep).values())
              and len(rep.get('plan', [])) == 7 and 'prebuild' in rep.get('prebuild_command', '')
              and f'--sock-dir {new_sock}' in rep.get('front_command', '') and old.poll() is None
              and not os.path.exists(os.path.join(new_sock, TP.STATE_FILE)) and not os.path.exists(report),
              (rc, rep, err[-1500:]))
        plan = rep.get('plan') or [''] * 7
        check('cutover script (review of 2026-12-08, item 6d): the plan names the signal the switch sends (SIGKILL), the '
              'liveness path its probe asks, and that a rollback restarts the old code cold',
              f'4. switch: SIGKILL to pid {old.pid}' in plan[3] and 'SIGTERM to pid' not in plan[3]
              and TP.LIVE_PATH in plan[3] and 'COLD' in plan[6], plan)
        sd = next((x for x in rep.get('steps', []) if x['step'] == 'the new socket directory'), {})
        check('cutover script (second round, items 2, 4, 6): the plan\'s check asks LIVE_PATH (not /_status) and asks a '
              'failing page again (3 attempts); a signal before the switch refuses (rc 9); the dry run checks the new '
              'socket directory - its filesystem, to be created - and creates nothing',
              TP.LIVE_PATH in plan[4] and '/_status' not in plan[4] and '3 attempts' in plan[4] and 'rc 9' in plan[5]
              and sd.get('ok') and sd.get('fs_type') and sd.get('create') is True and not os.path.exists(new_sock), sd)
        shm = f'/dev/shm/ex3_hc_{os.getpid()}'
        rc, rep2, err = cutover(sock=shm)
        sd = next((x for x in rep2.get('steps', []) if x['step'] == 'the new socket directory'), {})
        check('cutover script (second round, item 6): a new socket directory on a tmpfs (/dev/shm; /run/user is one) is '
              'refused (rc 2), nothing created', rc == 2 and sd.get('ok') is False and sd.get('fs_type') == 'tmpfs'
              and 'tmpfs' in str(sd.get('why')) and not os.path.exists(shm), (rc, sd))
        rc, rep2, err = cutover('--lock-dir', os.path.join(TMP, 'hc_no_locks'))
        lk = next((x for x in rep2.get('steps', []) if x['step'] == 'the lock directory'), {})
        os.makedirs(os.path.join(TMP, 'hc_other_locks'), exist_ok=True)
        rc2, rep3, err = cutover('--lock-dir', os.path.join(TMP, 'hc_other_locks'))
        lk2 = next((x for x in rep3.get('steps', []) if x['step'] == 'the lock directory'), {})
        check('cutover script (third round, should-fix 2): the preflight refuses a lock directory that does not exist, '
              'and one that is not the old front\'s (rc 2, naming the old front\'s); the dry run of the default passed it',
              rc == 2 and lk.get('ok') is False and 'does not exist' in str(lk.get('why')) and rc2 == 2
              and lk2.get('ok') is False and lk2.get('old_front_lock_dir') == lock_dir
              and f'--lock-dir {lock_dir}' in str(lk2.get('why'))
              and f'{TP.LOCK_DIR_ENV}={lock_dir} ' in rep.get('front_command', ''), (rc, lk, rc2, lk2))
        rc, rep, err = cutover(old_pid=os.getpid())
        check('cutover script: a pid that is not a two_port front of these ports is refused (rc 2), nothing built',
              rc == 2 and ok_steps(rep) == {'the old front': False} and not os.path.exists(new_sock), (rc, rep))
        rc, rep, err = cutover(sock=old_sock)
        check('cutover script: the old front\'s own socket directory as the new one is refused (rc 2)',
              rc == 2 and ok_steps(rep).get('the new socket directory') is False, (rc, rep))
        rc, rep, err = cutover('--execute')
        new_pid = (rep.get('new_front') or {}).get('pid')
        sw = rep.get('switch') or {}
        print(f'      cutover script: switch {json.dumps(sw)[:400]}', flush=True)
        check('cutover script: --execute runs every step (the old front, the code tree, the registry, the new socket '
              'directory, the state directory, prebuild, verify, new front, switch, check) and reports it',
              rc == 0 and rep.get('mode') == 'execute' and all(ok_steps(rep).values())
              and {'prebuild', 'verify', 'new front', 'switch', 'check'} <= set(ok_steps(rep))
              and rep.get('prebuild', {}).get('states', {}).get('served') and json.load(open(report)).get('rc') == 0,
              (rc, rep, err[-2500:]))
        check('cutover script: the switch is measured (the old front\'s last answer, the new front\'s first, the gap); the '
              'old front was ended by SIGKILL (its ports closed at once), its backend by its exact pid',
              sw.get('first_new_answer') and sw.get('last_old_answer') and sw.get('gap_s') is not None
              and sw.get('signal') == 'SIGKILL' and sw.get('old_front_running') is False
              and old.wait(10) == -signal.SIGKILL and list(sw.get('old_backends_stopped', {}).values()) == [True], sw)
        check('cutover script: the new front serves every page on both ports (the inspection port for the greenlit page), '
              'the old front\'s backend gone', http_get(p1, '/p/a/')[0] == 200 and http_get(p2, '/p/a/')[0] == 200
              and http_get(p1, '/p/b/')[0] == 200 and b'"role"' in http_get(p1, '/_status')[2]
              and kid and not any(TP.proc_start_ticks(k) for k in kid), kid)
        ck = next((x for x in rep.get('steps', []) if x['step'] == 'check'), {})
        check('cutover script (second round, items 2, 6): --execute created the new socket directory (mode 0700); its check '
              'asked LIVE_PATH (the front\'s role) in one attempt; its log file holds every step',
              os.path.isdir(new_sock) and (os.stat(new_sock).st_mode & 0o777) == 0o700
              and (ck.get('front_live') or {}).get('role') and len(ck.get('attempts') or []) == 1
              and rep.get('log') and os.path.exists(rep['log']) and 'check: OK' in open(rep['log']).read(), ck)
        env_new = (HC.proc_environ(new_pid) or {}) if new_pid else {}
        check('cutover script (third round, should-fix 1, 2): the new front runs with the lock directory given explicitly; '
              'the check asked the pages at most --check-workers at once within its deadline',
              env_new.get(TP.LOCK_DIR_ENV) == lock_dir and ck.get('deadline_s') == S.TWO_PORT_CUTOVER_CHECK_DEADLINE_S
              and 0 < ((ck.get('attempts') or [{}])[0].get('most_at_once') or 0) <= S.TWO_PORT_CUTOVER_CHECK_WORKERS,
              (env_new.get(TP.LOCK_DIR_ENV), ck))
    finally:
        if old.poll() is None:
            old.send_signal(signal.SIGTERM)
            old.wait(30)
        if (new_pid and TP.proc_start_ticks(new_pid) and open(f'/proc/{new_pid}/comm').read().startswith('python')
                and 'serve' in TP.proc_cmdline(new_pid) and new_sock in TP.proc_cmdline(new_pid)):
            os.kill(new_pid, signal.SIGTERM)
            wait_for(lambda: not TP.proc_start_ticks(new_pid), 60)
        try:
            TP.stop_backends(new_sock)
        except (RuntimeError, OSError):
            pass


WRAP_BAD_PREBUILD = r'''#!/bin/bash
# a --python whose prebuild runs, but prints what is not its JSON (review item 1)
for x in "$@"; do
  if [ "$x" = prebuild ]; then "%(py)s" "$@" > /dev/null; echo 'not json'; exit 0; fi
done
exec "%(py)s" "$@"
'''
WRAP_OTHER_PORTS = r'''#!/bin/bash
# a --python whose front serves on other ports than it is given: it never answers on the hub's ports (review item 7)
args=(); next=
for x in "$@"; do
  if [ -n "$next" ]; then args+=("$next"); next=; continue; fi
  case "$x" in
    --review-port) args+=("$x"); next=%(p3)d;;
    --inspection-port) args+=("$x"); next=%(p4)d;;
    *) args+=("$x");;
  esac
done
exec "%(py)s" "${args[@]}"
'''
WRAP_FAIL_CHECK = r'''#!/bin/bash
# a --python whose front, once started, makes page a fail its requests: the check after the switch fails (review of
# 2026-12-08, item 6a)
for x in "$@"; do
  if [ "$x" = serve ]; then touch "%(fail)s"; fi
done
exec "%(py)s" "$@"
'''
WRAP_SLOW_FRONT = r'''#!/bin/bash
# a --python whose front starts 60 s late: the cutover waits for its adoption (review of 2026-12-08, second round, item 4)
for x in "$@"; do
  if [ "$x" = serve ]; then
    exec "%(py)s" -c 'import os, sys, time; time.sleep(60); os.execv(sys.argv[1], sys.argv[1:])' "%(py)s" "$@"
  fi
done
exec "%(py)s" "$@"
'''
WRAP_HANG_CHECK = r'''#!/bin/bash
# a --python whose front, once started, makes the pages of run_a answer each request only after 4 s: the check after the
# switch misses its deadline (review of 2026-12-08, third round, should-fix 1)
for x in "$@"; do
  if [ "$x" = serve ]; then echo 4 > "%(hang)s"; fi
done
exec "%(py)s" "$@"
'''
# the cutover with a signal sent to itself right after it started the prebuild (inside the step that starts and records
# it), or right after the old front's SIGKILL (inside the step that sends and records it): third round, nit a
SIG_IN_POPEN = ('import os, signal, subprocess, sys, types\nfrom exopipe.phase3.lib.serve import hub_cutover as HC\n'
                'class P(subprocess.Popen):\n'
                '    def __init__(self, args, *a, **kw):\n'
                '        super().__init__(args, *a, **kw)\n'
                '        if "prebuild" in args:\n'
                '            os.kill(os.getpid(), signal.SIGTERM)\n'
                'HC.subprocess = types.SimpleNamespace(**dict(vars(subprocess), Popen=P))\n'
                'sys.exit(HC.main(sys.argv[1:]))\n')
SIG_IN_KILL = ('import os, signal, sys\nfrom exopipe.phase3.lib.serve import hub_cutover as HC\n'
               'def kill(pid):\n'
               '    os.kill(os.getpid(), signal.SIGTERM)\n'
               '    os.kill(pid, signal.SIGKILL)\n'
               'HC.kill_old = kill\nsys.exit(HC.main(sys.argv[1:]))\n')
# ... and a SIGTERM sent to itself while it records the check's outcome (third round, nit a: ignored, the report written)
END_SIGNAL = ('import os, signal, sys\nfrom exopipe.phase3.lib.serve import hub_cutover as HC\n_log = HC.log\n'
              'def log(msg):\n'
              '    _log(msg)\n'
              '    if msg.startswith("check: OK"):\n'
              '        os.kill(os.getpid(), signal.SIGTERM)\n'
              'HC.log = log\nsys.exit(HC.main(sys.argv[1:]))\n')
# the cutover with the switch's SIGKILL taken away (it is sent, but the old front runs on - as one in D state would) and
# short waits (review of 2026-12-08, second round, item 3)
NO_KILL = ('import sys\nfrom exopipe.phase3.lib.serve import hub_cutover as HC\nHC.kill_old = lambda pid: None\n'
           'HC.OLD_END_S = 2.0\nHC.ROLLBACK_OLD_WAIT_S = 2.0\nsys.exit(HC.main(sys.argv[1:]))\n')
# the cutover whose stop of the new backends takes 6 s (stuck in a Lustre stall: minutes) and whose old front, started
# again, has 3 s to serve (fourth round, item 1)
SLOW_STOP = ('import sys, time\nfrom exopipe.phase3.lib.serve import hub_cutover as HC\n_stop = HC.TP.stop_backends\n'
             'def stop(*x, **k):\n'
             '    time.sleep(6)\n'
             '    return _stop(*x, **k)\n'
             'HC.TP.stop_backends = stop\nHC.ROLLBACK_SERVE_S = 3.0\nsys.exit(HC.main(sys.argv[1:]))\n')


def test_hub_cutover_rollback():
    """12. The cutover script's automatic refusals and rollbacks (review items 1, 7; review of 2026-12-08, items 6a-c and
    the second round): a prebuild whose result does not parse is refused whatever its exit code, the backends it built
    stopped, the old front untouched; a SIGTERM during the prebuild, or a SIGINT while the new front is adopted, refuses the
    cutover (rc 9): the prebuild, the new front and every backend they started stopped, the old front untouched; a new front
    that does not serve on the hub's ports after the switch is stopped with its backends and the old front is started again
    as it ran, and serves (rc 5); pages that still fail the check after the switch roll back (rc 6) - a SIGINT and a SIGHUP
    sent during that rollback are ignored and it completes; a SIGTERM after the switch rolls back (rc 7), and so does a
    hangup (SIGHUP) with the script's stdout and stderr closed - its report and log still written; an old front still
    running after its SIGKILL is reported so (the rollback not ok, rc 10), never as untouched; a page that fails one attempt
    of the check and then answers is no reason to roll back (rc 0). Third round: a rollback whose old front cannot start
    again (its port taken by another process, which answers) is HUB DOWN (rc 10, the last line, what still runs); a check
    that misses its deadline rolls back, asking at most --check-workers pages at once; a signal inside the step that starts
    the prebuild, or the one that sends the old front its SIGKILL, takes effect once it is done (no orphan, no false STILL
    RUNNING); a signal once the check's outcome is decided is ignored and the report written; a SIGHUP ignored at the start
    (nohup) stays ignored; the rollback starts the old front before it stops the new backends. Fourth round: the old
    front's time to serve counts from the end of the new backends' stop (a slow stop is no HUB DOWN); one page is asked of
    the old front once it serves (a WARNING when it fails, the rc unchanged); the printed command to start the old front
    starts it as a rollback does (its environment, detached, its log)."""
    code = os.path.join(TMP, 'code_hr', 'page.py')
    os.makedirs(os.path.dirname(code))
    open(code, 'w').write(PAGE)
    run_a = make_run('run_hr_a', 40, indexed=40)
    reg = os.path.join(TMP, 'reg_hr.json')
    write_registry(reg, [entry('a', code, run_a, greenlit=True), entry('b', code, run_a)])
    p1, p2, p3, p4 = free_ports(4)
    socks = {k: os.path.join(TMP, f'hrn{k}') for k in range(1, 15)}
    sdir, lists, report = os.path.join(TMP, 'state_hr'), os.path.join(TMP, 'lists_hr'), os.path.join(TMP, 'cutover_hr.json')
    wraps = {}
    fail_get, hang_get = os.path.join(run_a, 'fail_get'), os.path.join(run_a, 'hang_get')
    delay, old_fail = os.path.join(TMP, 'old_front_delay'), os.path.join(TMP, 'old_front_fail')
    os.makedirs(os.path.join(os.environ['XDG_RUNTIME_DIR'], 'two_port_locks'), exist_ok=True)   # the old front's locks
    for name, text in (('bad_prebuild', WRAP_BAD_PREBUILD), ('other_ports', WRAP_OTHER_PORTS),
                       ('fail_check', WRAP_FAIL_CHECK), ('slow_front', WRAP_SLOW_FRONT), ('hang_check', WRAP_HANG_CHECK)):
        wraps[name] = os.path.join(TMP, f'wrap_{name}.sh')
        with open(wraps[name], 'w') as f:
            f.write(text % {'py': sys.executable, 'p3': p3, 'p4': p4, 'fail': fail_get, 'hang': hang_get})
        os.chmod(wraps[name], 0o755)
    env = dict(os.environ, PYTHONPATH=REPO)
    old = subprocess.Popen([sys.executable, '-c', OLD_FRONT, 'serve', reg, 'fake_two_port', '--review-port', str(p1),
                            '--inspection-port', str(p2), '--sock-dir', os.path.join(TMP, 'hro')], stdout=subprocess.PIPE,
                           env=dict(os.environ, OLD_FRONT_DELAY_FILE=delay, OLD_FRONT_FAIL_FILE=old_fail), text=True)
    restarted, new_fronts, olds, squat = [], [], [old], []
    logs = iter(range(1, 100))

    def cutover(python, sock, *extra, old_pid=None, during=None, closed=False, script=None, wrap=()):
        logp = os.path.join(TMP, f'cutover_hr_{next(logs)}.log')
        args = ['--old-pid', str(old.pid if old_pid is None else old_pid), '--registry', reg, '--review-port', str(p1),
                '--inspection-port', str(p2), '--sock-dir', sock, '--state-dir', sdir, '--lists-dir', lists, '--python',
                python, '--tree', REPO, '--report', report, '--log', logp, '--execute', '--check-retry-s', '1'] \
            + HOST_MEM_ARGS + list(extra)
        if os.path.exists(report):
            os.unlink(report)
        head = ['-c', script] if script else ['-m', 'exopipe.phase3.lib.serve.hub_cutover']
        p = subprocess.Popen(list(wrap) + [sys.executable] + head + args, cwd=REPO, env=env, stdout=subprocess.PIPE,
                             stderr=subprocess.PIPE, text=True)
        if during is not None:
            during(p, logp)
        if closed:                                        # its terminal is gone: nothing reads what it writes
            p.wait(timeout=600)
            se = open(logp).read() if os.path.exists(logp) else ''
            out = json.load(open(report)) if os.path.exists(report) else {}
        else:
            so, se = p.communicate(timeout=600)
            try:
                out = json.loads(so)
            except ValueError:
                out = {}
        for x in out.get('steps', []):
            if x['step'] == 'rollback' and x.get('pid'):
                restarted.append(x['pid'])
        if (out.get('new_front') or {}).get('pid'):
            new_fronts.append(out['new_front']['pid'])
        return p.returncode, {x['step']: x for x in out.get('steps', [])}, se, logp

    def in_log(p, logp, text, timeout=300):
        """True once ``text`` is in the log ``logp`` of the cutover ``p`` (False when it ended without it)"""
        wait_for(lambda: p.poll() is not None or (os.path.exists(logp) and text in open(logp).read()), timeout, step=0.05)
        return os.path.exists(logp) and text in open(logp).read()

    def procs_of(sock):
        """the live processes whose command line names a socket of ``sock`` (its backends)"""
        out = []
        for x in os.listdir('/proc'):
            if x.isdigit() and any(sock + '/' in arg for arg in TP.proc_cmdline(int(x))) and TP.proc_start_ticks(int(x)):
                out.append(int(x))
        return out

    def refused(port):
        try:
            http_get(port, '/_status', timeout=3)
            return False
        except OSError:
            return True
    try:
        check('cutover rollback: the stand-in old front serves both ports', old.stdout.readline().strip() == 'old front '
              'serving' and http_get(p1, '/p/a/')[2] == b'old')
        rc, stp, err, _l = cutover(wraps['bad_prebuild'], socks[1])
        cl = stp.get('stop the new front and backends') or {}
        left = TP.stop_backends(socks[1])
        check('cutover refusal (review items 1, 7): a prebuild whose result does not parse is refused (rc 3) though it '
              'exited 0; the backends it built are stopped at once; the old front untouched, serving',
              rc == 3 and (stp.get('prebuild') or {}).get('ok') is False
              and 'not the prebuild' in str(stp['prebuild'].get('why')) and cl.get('ok') and cl.get('stopped_backends')
              and left == [] and old.poll() is None and http_get(p1, '/p/a/')[2] == b'old', (rc, stp, left, err[-1500:]))
        # second round, item 4: a signal before the switch refuses the cutover and stops what it started
        slow = os.path.join(run_a, 'slow.txt')
        open(slow, 'w').write('30')                       # the pages build for 30 s: the prebuild is under way

        def term_in_prebuild(p, logp):
            if wait_for(lambda: p.poll() is not None or (os.path.isdir(socks[5]) and any(
                    f.endswith('.log') for f in os.listdir(socks[5]))), 120, step=0.05) and p.poll() is None:
                time.sleep(0.5)
                p.send_signal(signal.SIGTERM)
        rc, stp, err, _l = cutover(sys.executable, socks[5], during=term_in_prebuild)
        os.unlink(slow)
        bs, cl, sp = stp.get('before the switch') or {}, stp.get('stop the new front and backends') or {}, \
            stp.get('stop the prebuild') or {}
        check('cutover refusal (review of 2026-12-08, second round, item 4): a SIGTERM during the prebuild refuses the '
              'cutover (rc 9): the prebuild is sent SIGINT and ends, the backends it started (still building) are stopped, '
              'no process of the new socket directory is left; the old front untouched, serving',
              rc == 9 and bs.get('ok') is False and 'Interrupted: signal SIGTERM' in str(bs.get('why')) and sp.get('ok')
              and cl.get('ok') and cl.get('stopped_backends') and procs_of(socks[5]) == []
              and 'prebuild' not in stp and old.poll() is None and http_get(p1, '/p/a/')[2] == b'old',
              (rc, bs, sp, cl, procs_of(socks[5]), err[-2500:]))
        rc, stp, err, logp = cutover(sys.executable, socks[10], script=SIG_IN_POPEN)
        bs, cl, sp = stp.get('before the switch') or {}, stp.get('stop the new front and backends') or {}, \
            stp.get('stop the prebuild') or {}
        log_text = open(logp).read() if os.path.exists(logp) else ''
        check('cutover refusal (review of 2026-12-08, third round, nit a): a SIGTERM that arrives while the prebuild is '
              'started (inside the step that starts and records it) takes effect once that step is done: the prebuild is '
              'recorded, sent SIGINT and ends; no process of the new socket directory is left (no orphan); rc 9; the old '
              'front untouched, serving', rc == 9 and 'signal SIGTERM deferred' in log_text
              and 'deferred' in str(bs.get('why')) and sp.get('ok') and cl.get('ok') and procs_of(socks[10]) == []
              and old.poll() is None and http_get(p1, '/p/a/')[2] == b'old',
              (rc, bs, sp, cl, procs_of(socks[10]), log_text[-1500:], err[-1500:]))
        front_log = os.path.join(TMP, 'front_hr6.log')

        def int_in_adoption(p, logp):
            if wait_for(lambda: p.poll() is not None or os.path.exists(front_log), 300, step=0.05) and p.poll() is None:
                time.sleep(1.0)
                p.send_signal(signal.SIGINT)
        rc, stp, err, _l = cutover(wraps['slow_front'], socks[6], '--front-log', front_log, during=int_in_adoption)
        bs, cl = stp.get('before the switch') or {}, stp.get('stop the new front and backends') or {}
        check('cutover refusal (review of 2026-12-08, second round, item 4): a SIGINT while the new front is awaited (its '
              'adoption) refuses the cutover (rc 9): the new front and the prebuilt backends stopped; the old front '
              'untouched, serving', rc == 9 and bs.get('ok') is False and 'Interrupted: signal SIGINT' in str(bs.get('why'))
              and (stp.get('prebuild') or {}).get('ok') and 'new front' not in stp and cl.get('ok')
              and (cl.get('new_front') or {}).get('rc') is not None and len(cl.get('stopped_backends') or []) == 2
              and procs_of(socks[6]) == [] and old.poll() is None and http_get(p1, '/p/a/')[2] == b'old',
              (rc, bs, cl, err[-2500:]))
        rc, stp, err, logp = cutover(wraps['other_ports'], socks[2], '--switch-timeout-s', '5')
        rb = stp.get('rollback') or {}
        cl, nf = stp.get('stop the new backends') or {}, stp.get('stop the new front') or {}
        check('cutover rollback (review item 7): a new front that does not serve on the hub\'s ports after the switch (here: '
              'it took other ports) is stopped with its backends, and the old front is started again as it ran and serves '
              '(rc 5)', rc == 5 and (stp.get('switch') or {}).get('ok') is False and (stp.get('new front') or {}).get('ok')
              and rb.get('ok') and cl.get('ok') and nf.get('ok') and old.wait(10) == -signal.SIGKILL
              and http_get(p1, '/p/a/')[2] == b'old'
              and http_get(p2, '/p/a/')[2] == b'old' and refused(p3) and TP.stop_backends(socks[2]) == []
              and 'fake_two_port' in TP.proc_cmdline(rb['pid']), (rc, stp, err[-2500:]))
        check('cutover rollback (review of 2026-12-08, item 6c): the old front\'s backends are stopped only after the serving '
              'decision - here by the rollback, before the old front is started again (cold: its code cannot adopt them)',
              list((rb.get('old_backends_stopped') or {}).values()) == [True] and 'switch' in stp
              and 'old_backends_stopped' not in stp['switch'] and 'cold' in rb, rb)
        lt = open(logp).read()
        order = [lt.find(x) for x in ('stop the new front: OK', 'rollback: the old front started again',
                                      'stop the new backends: OK', 'rollback: OK')]
        check('cutover rollback (third round, nits c, d): the old front is started again as soon as its ports are free - '
              'after the new front stopped, before the new backends are stopped - and is confirmed serving by its own pid '
              'listening on both ports and an answer on the review port', min(order) >= 0 and order == sorted(order)
              and rb.get('listening') == {str(p1): True, str(p2): True} and rb.get('answer') == 200
              and (rb.get('page_probe') or {}).get('status') == 200 and 'WARNING' not in lt, (order, rb))
        # item 6a: pages that still fail the check after the switch roll back; signals during the rollback are ignored
        old_pid = rb.get('pid')
        open(delay, 'w').write('6')                       # the old front, started again, takes 6 s to serve

        def signals_in_rollback(p, logp):
            if in_log(p, logp, 'rolling back'):
                p.send_signal(signal.SIGINT)
                time.sleep(0.5)
                p.send_signal(signal.SIGHUP)
        rc, stp, err, logp = cutover(wraps['fail_check'], socks[3], old_pid=old_pid, during=signals_in_rollback)
        os.unlink(delay)
        rb = stp.get('rollback') or {}
        ck = stp.get('check') or {}
        check('cutover rollback (review of 2026-12-08, item 6a; second round, item 2): pages that still do not answer 200 '
              'at the check after the switch - asked 3 times (here pages a and b of run_a: 500) - roll back: the new front '
              'and its backends stopped, the old front started again and serving - rc 6, the failing pages listed (per '
              'port)', rc == 6 and ck.get('ok') is False and len(ck.get('attempts') or []) == 3
              and ck.get('failing_pages') == sorted([f'a:{p1}', f'a:{p2}', f'b:{p1}']) and rb.get('ok')
              and not TP.proc_start_ticks(old_pid) and http_get(p1, '/p/a/')[2] == b'old' and TP.stop_backends(socks[3]) == [],
              (rc, ck, rb, err[-2500:]))
        log_text = open(logp).read()
        check('cutover rollback (review of 2026-12-08, second round, must-fix 1): a SIGINT and a SIGHUP sent while the '
              'rollback runs are ignored - it completes (the old front started again, serving) and the report is written',
              rc == 6 and rb.get('ok') and 'signal SIGINT ignored' in log_text and 'signal SIGHUP ignored' in log_text
              and json.load(open(report)).get('rc') == 6 and 'after the rollback' not in stp, log_text[-1500:])
        os.unlink(fail_get)
        # item 6b: an exception or a signal of the script after the switch began rolls back
        old_pid = rb.get('pid')
        ticks = TP.proc_start_ticks(old_pid) if old_pid else None

        def term_after_kill(p, logp):
            if wait_for(lambda: ticks is not None and TP.proc_start_ticks(old_pid) != ticks, 300, step=0.005):
                p.send_signal(signal.SIGTERM)
        rc, stp, err, _l = cutover(sys.executable, socks[4], old_pid=old_pid, during=term_after_kill)
        rb = stp.get('rollback') or {}
        ex = stp.get('after the switch') or {}
        check('cutover rollback (review of 2026-12-08, item 6b): a SIGTERM to the script after the switch began (the old front '
              'killed) rolls back - the new front and its backends stopped, the old front started again and serving - rc 7',
              rc == 7 and ex.get('ok') is False and 'Interrupted' in str(ex.get('why')) and rb.get('ok')
              and http_get(p1, '/p/a/')[2] == b'old' and TP.stop_backends(socks[4]) == [], (rc, ex, rb, err[-2500:]))
        old_pid = rb.get('pid')
        rc, stp, err, logp = cutover(sys.executable, socks[11], old_pid=old_pid, script=SIG_IN_KILL)
        rb = stp.get('rollback') or {}
        ex = stp.get('after the switch') or {}
        log_text = open(logp).read() if os.path.exists(logp) else ''
        check('cutover rollback (third round, nit a): a SIGTERM that arrives while the old front is sent its SIGKILL (inside '
              'the step that sends and records it) takes effect once both are done: rolled back (rc 7) - the old front '
              'started again and serving - never a false STILL RUNNING', rc == 7 and 'signal SIGTERM deferred' in log_text
              and 'deferred' in str(ex.get('why')) and rb.get('ok') and 'STILL RUNNING' not in str(rb)
              and not TP.proc_start_ticks(old_pid) and http_get(p1, '/p/a/')[2] == b'old'
              and TP.stop_backends(socks[11]) == [], (rc, ex, rb, log_text[-1500:], err[-1500:]))
        # second round, must-fix 1: an ssh hangup - stdout and stderr gone, then SIGHUP - after the switch
        old_pid = rb.get('pid')
        ticks = TP.proc_start_ticks(old_pid) if old_pid else None

        def hangup_after_kill(p, logp):
            if wait_for(lambda: ticks is not None and TP.proc_start_ticks(old_pid) != ticks, 300, step=0.005):
                p.stdout.close()                          # every later write to them fails (EPIPE)
                p.stderr.close()
                p.send_signal(signal.SIGHUP)
        rc, stp, err, logp = cutover(sys.executable, socks[7], old_pid=old_pid, during=hangup_after_kill, closed=True)
        rb = stp.get('rollback') or {}
        ex = stp.get('after the switch') or {}
        check('cutover rollback (review of 2026-12-08, second round, must-fix 1): a hangup after the switch began - its '
              'stdout and stderr closed, then SIGHUP - rolls back all the same: rc 7 (its exit status, not 120), the old '
              'front started again and serving, the new front\'s backends stopped; the report and the log are written',
              rc == 7 and ex.get('ok') is False and 'SIGHUP' in str(ex.get('why')) and rb.get('ok')
              and 'rollback: OK' in err and http_get(p1, '/p/a/')[2] == b'old' and TP.stop_backends(socks[7]) == []
              and procs_of(socks[7]) == [], (rc, ex, rb, err[-2500:]))
        # second round, item 3: the old front still running after its SIGKILL is reported so, never as untouched
        old_pid = rb.get('pid')
        rc, stp, err, logp = cutover(sys.executable, socks[8], '--switch-timeout-s', '3', old_pid=old_pid, script=NO_KILL)
        rb = stp.get('rollback') or {}
        hd = (json.load(open(report)) if os.path.exists(report) else {}).get('hub_down') or {}
        last = (open(logp).read().strip().splitlines() or [''])[-1]
        check('cutover rollback (review of 2026-12-08, second round, item 3; third round, must-fix): an old front still '
              'running after its SIGKILL (here the signal taken away; in life, D state) is reported so - the rollback not '
              'ok, nothing started over its ports, the command to start it given - never "untouched: it serves on"; rc 10 '
              '(no front confirmed serving), the last line of the log and of stderr HUB DOWN naming the old front still '
              'running; the new front and its backends stopped', rc == 10 and rb.get('ok') is False
              and 'STILL RUNNING' in str(rb.get('old_front')) and 'HUB DOWN' in last
              and f'the old front pid {old_pid}' in last and 'HUB DOWN' in (err.strip().splitlines() or [''])[-1]
              and (hd.get('old_front') or {}).get('running') is True and hd.get('start_the_old_front')
              and 'untouched' not in str(rb) and rb.get('command') and not rb.get('pid')
              and TP.proc_start_ticks(old_pid) and TP.stop_backends(socks[8]) == [] and procs_of(socks[8]) == [],
              (rc, rb, err[-2500:]))
        # the command to start the old front, as printed (HUB DOWN, the plan, the report): one line that bash -n takes;
        # pasted into bash it starts the old front as a rollback does - here a multi-line ``python -c`` script. cd, setsid,
        # nohup and env are stood in for, to read back what each gets (fourth round, item 2)
        from exopipe.phase3.lib.serve import hub_cutover as HC
        rs = ((json.load(open(report)) if os.path.exists(report) else {}).get('old_front') or {}).get('restart') or {}
        cmd, got_f = rs.get('command') or '', os.path.join(TMP, 'restart_got')
        stub = (f'cd() {{ printf "%s" "$1" > {got_f}.cwd; }}; setsid() {{ echo setsid > {got_f}.via; "$@"; }}; '
                f'nohup() {{ echo nohup >> {got_f}.via; "$@"; }}; env() {{ printf "%s\\0" "$@" > {got_f}; '
                f'readlink /proc/$BASHPID/fd/0 /proc/$BASHPID/fd/1 /proc/$BASHPID/fd/2 > {got_f}.fds; }}; ')
        syntax = subprocess.run(['bash', '-n', '-c', cmd]).returncode if cmd else None
        if cmd:
            subprocess.run(['bash', '-c', stub + cmd + '\nwait'], timeout=60)
        words = open(got_f, 'rb').read().split(b'\0')[:-1] if os.path.exists(got_f) else []
        cut = next((i for i, w in enumerate(words) if i and b'=' not in w), len(words))
        env_got = dict(w.decode().split('=', 1) for w in words[1:cut])
        hidden = rs.get('env_not_printed')
        env_want = {k: v for k, v in (HC.proc_environ(old_pid) or {}).items() if k not in (hidden or [])}
        rd = lambda f: open(f).read() if os.path.exists(f) else ''      # noqa: E731
        check('cutover rollback (third round, must-fix; fourth round, item 2): the printed command to start the old front '
              'is one line (the HUB DOWN line stays the last line) that bash -n takes, and pasted into bash it starts the '
              'old front as a rollback does - in its directory, setsid nohup, its environment alone (env -i; variables '
              'named like secrets left out and named), its niceness, its argv (here a multi-line python -c script), '
              'output appended to its log, stdin /dev/null, in the background', '\n' not in cmd and syntax == 0
              and cmd.endswith(' &') and rd(got_f + '.cwd') == rs.get('cwd') and rd(got_f + '.via').split() == ['setsid',
                                                                                                         'nohup']
              and words[:1] == [b'-i'] and env_got == env_want and len(env_want) > 5 and isinstance(hidden, list)
              and all(any(x in k.upper() for x in HC.SECRET_NAME_PARTS) for k in hidden)
              and words[cut:] == [b'nice', b'-n', str(rs.get('nice_inc')).encode()] + [x.encode() for x in rs['argv']]
              and any('\n' in x for x in rs['argv'])
              and rd(got_f + '.fds').split('\n')[:3] == ['/dev/null'] + [os.path.realpath(rs.get('log') or '/')] * 2,
              (cmd[:600], rs, words[cut:cut + 4], sorted(set(env_got) ^ set(env_want)), rd(got_f + '.fds')))
        # third round, must-fix and nit c: a rollback whose old front cannot start again - its review port taken meanwhile
        # by another process, which answers every request - ends HUB DOWN, never "rolled back"
        from http.server import BaseHTTPRequestHandler, HTTPServer

        class Squat(BaseHTTPRequestHandler):
            def do_GET(self):
                self.send_response(200)
                self.send_header('Content-Length', '8')
                self.end_headers()
                self.wfile.write(b'squatter')

            def log_message(self, *x):
                pass

        def squat_in_rollback(p, logp):
            if in_log(p, logp, 'rolling back'):
                t_end = time.time() + 120
                while time.time() < t_end and not squat and p.poll() is None:
                    try:
                        squat.append(HTTPServer(('127.0.0.1', p1), Squat))
                    except OSError:
                        time.sleep(0.005)
                if squat:
                    threading.Thread(target=squat[0].serve_forever, daemon=True).start()
        open(delay, 'w').write('3')                       # the old front, started again, binds its ports after 3 s
        rc, stp, err, logp = cutover(wraps['fail_check'], socks[12], '--check-attempts', '1', old_pid=old_pid,
                                     during=squat_in_rollback)
        rb = stp.get('rollback') or {}
        hd = (json.load(open(report)) if os.path.exists(report) else {}).get('hub_down') or {}
        last = (open(logp).read().strip().splitlines() or [''])[-1]
        me = os.getpid()
        check('cutover rollback (third round, must-fix; nit c): the old front started again cannot serve - its review port '
              'taken meanwhile by another process (here this test) that answers every request: the rollback is not ok (an '
              'answer of another process is not the old front\'s) and the cutover ends HUB DOWN - rc 10, the last line of '
              'the log and of stderr naming the process that holds the port', rc == 10 and rb.get('ok') is False
              and 'exited' in str(rb.get('why')) and squat and http_get(p1, '/x')[2] == b'squatter'
              and (rb.get('port_holders') or {}).get(str(p1)) == [me] and 'HUB DOWN' in last
              and f'port {p1}: pids [{me}]' in last and 'HUB DOWN' in (err.strip().splitlines() or [''])[-1]
              and (hd.get('listening') or {}).get(str(p1)) == [me]
              and not (hd.get('old_front_started_again') or {}).get('running') and TP.stop_backends(socks[12]) == [],
              (rc, rb, hd, last, err[-1500:]))
        if squat:
            squat[0].shutdown()
            squat[0].server_close()
        for f in (fail_get, delay):
            if os.path.exists(f):
                os.unlink(f)
        old2 = subprocess.Popen([sys.executable, '-c', OLD_FRONT, 'serve', reg, 'fake_two_port', '--review-port', str(p1),
                                 '--inspection-port', str(p2), '--sock-dir', os.path.join(TMP, 'hro')],
                                stdout=subprocess.PIPE, env=dict(os.environ, OLD_FRONT_DELAY_FILE=delay,
                                                                 OLD_FRONT_FAIL_FILE=old_fail), text=True)
        olds.append(old2)
        ok2 = old2.stdout.readline().strip() == 'old front serving'
        # third round, should-fix 1: the check asks --check-workers pages at once and ends within its deadline
        rc, stp, err, _l = cutover(wraps['hang_check'], socks[13], '--check-workers', '2', '--check-deadline-s', '6',
                                   old_pid=old2.pid)
        if os.path.exists(hang_get):
            os.unlink(hang_get)
        rb, ck = stp.get('rollback') or {}, stp.get('check') or {}
        att = (ck.get('attempts') or [{}])[0]
        check('cutover check (third round, should-fix 1): the check asks at most --check-workers pages at once (here 2 of '
              '3) and ends within its deadline (here 6 s; each page answers only after 4 s): it missed it and rolled back '
              '(rc 6) - the old front started again and serving', ok2 and rc == 6 and ck.get('ok') is False
              and ck.get('deadline_missed') is True and att.get('asked') == 3 and att.get('most_at_once') == 2
              and (ck.get('took_s') or 99) < 9 and rb.get('ok') and http_get(p1, '/p/a/')[2] == b'old'
              and TP.stop_backends(socks[13]) == [], (ok2, rc, ck, rb, err[-2000:]))
        old_pid = rb.get('pid')
        # fourth round, item 1: the old front's time to serve counts from the end of the new backends' stop (stuck in a
        # Lustre stall, they take minutes to stop); item 3: one page is asked of it, a WARNING when that fails
        open(old_fail, 'w').write('')                     # the old front, started again, answers its pages 503
        rc, stp, err, logp = cutover(wraps['fail_check'], socks[14], '--check-attempts', '1', old_pid=old_pid,
                                     script=SLOW_STOP)
        os.unlink(old_fail)
        rb, nb = stp.get('rollback') or {}, stp.get('stop the new backends') or {}
        pr, log_text = rb.get('page_probe') or {}, open(logp).read() if os.path.exists(logp) else ''
        check('cutover rollback (fourth round, item 1): the old front\'s time to serve (here 3 s) counts from the end of the '
              'new backends\' stop (here 6 s, as stuck backends): the old front started again and serving gives rc 6, '
              'never HUB DOWN', rc == 6 and rb.get('ok') and nb.get('ok') and 'HUB DOWN' not in log_text
              and http_get(p1, '/p/a/')[2] == b'old' and TP.stop_backends(socks[14]) == [], (rc, rb, nb, err[-2000:]))
        check('cutover rollback (fourth round, item 3): one page is asked of the old front once it is confirmed serving and '
              'the answer recorded (status, seconds); here it answers 503: a WARNING line naming the page, the rollback '
              'ok and the rc unchanged', pr.get('page') == 'a' and pr.get('status') == 503
              and isinstance(pr.get('seconds'), float) and rc == 6 and rb.get('ok')
              and 'WARNING: the old front serves again, but its page a did not answer 200' in log_text, (pr, log_text[-1500:]))
        if os.path.exists(fail_get):
            os.unlink(fail_get)
        old_pid = rb.get('pid')
        # second round, item 2: a page that fails one attempt of the check and then answers is no reason to roll back;
        # third round, nits a, b: run under nohup, a SIGHUP is kept ignored; a SIGTERM once the outcome is decided too

        def hup_then_heal(p, logp):
            if in_log(p, logp, 'SIGHUP ignored when this script started'):
                p.send_signal(signal.SIGHUP)
            if in_log(p, logp, 'check: attempt 1/3'):
                os.unlink(fail_get)
        rc, stp, err, logp = cutover(wraps['fail_check'], socks[9], '--check-retry-s', '4', old_pid=old_pid,
                                     during=hup_then_heal, script=END_SIGNAL, wrap=['nohup'])
        ck = stp.get('check') or {}
        att = ck.get('attempts') or [{}, {}]
        check('cutover check (review of 2026-12-08, second round, item 2): pages that fail the first attempt of the check '
              'and answer at the second do not roll back: rc 0, the new front serves them',
              rc == 0 and ck.get('ok') and len(att) == 2 and att[0].get('not_200') and not att[1].get('not_200')
              and 'rollback' not in stp and http_get(p1, '/p/a/')[0] == 200 and http_get(p2, '/p/a/')[0] == 200,
              (rc, ck, err[-2500:]))
        out = json.load(open(report)) if os.path.exists(report) else {}
        log_text = open(logp).read() if os.path.exists(logp) else ''
        check('cutover script (third round, nits a, b): started under nohup, its SIGHUP stays ignored - one sent during the '
              'prebuild changes nothing; a SIGTERM while the check\'s outcome is recorded is ignored: rc 0, the report '
              'written', rc == 0 and out.get('rc') == 0 and out.get('signals') == {'handled': ['SIGINT', 'SIGTERM'],
                                                                                   'ignored_from_the_start': ['SIGHUP']}
              and 'signal SIGTERM ignored: the outcome is decided' in log_text and 'signal SIGHUP' not in log_text,
              (out.get('signals'), log_text[-1500:]))
    finally:
        for f in (fail_get, hang_get, delay, old_fail, os.path.join(run_a, 'slow.txt')):
            if os.path.exists(f):
                os.unlink(f)
        if squat:
            squat[0].server_close()
        for o in olds:
            if o.poll() is None:
                o.send_signal(signal.SIGTERM)
                o.wait(30)
        for pid in restarted + new_fronts:
            try:
                comm = open(f'/proc/{pid}/comm').read()
            except OSError:
                continue
            if comm.startswith('python') and ('fake_two_port' in TP.proc_cmdline(pid)
                                              or any(s in TP.proc_cmdline(pid) for s in socks.values())):
                os.kill(pid, signal.SIGTERM)
                wait_for(lambda: not TP.proc_start_ticks(pid), 60)
        for sock in socks.values():
            try:
                TP.stop_backends(sock)
            except (RuntimeError, OSError):
                pass


# a review page that records the run version its build resolved (--run realpath'd once, as classify_transients.py), as
# test_publish_pointer.PAGE_V
PAGE_VERSION = r'''
import argparse, json, os, urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
INSPECT = False

class App:
    def __init__(self, run_dir, labels):
        self.run_dir, self.labels = run_dir, labels
    def handle_label(self, form):
        with open(os.path.join(self.labels, 'judgements.jsonl'), 'a') as f:
            f.write(json.dumps(dict({k: v[0] for k, v in form.items()}, page_version=os.path.basename(
                os.path.dirname(self.run_dir)))) + '\n')
        return '/source/' + urllib.parse.quote(form.get('source_id', [''])[0])

class Handler(BaseHTTPRequestHandler):
    app = None
    def do_GET(self):
        body = ('version=' + os.path.basename(os.path.dirname(self.app.run_dir)) + f' pid={os.getpid()}'
                '<form method="POST" action="/label"><input name="source_id" value="J7"><button>fp</button></form>').encode()
        self.send_response(200); self.send_header('Content-Type', 'text/html; charset=utf-8')
        self.send_header('Content-Length', str(len(body))); self.end_headers(); self.wfile.write(body)
    def do_POST(self):
        n = int(self.headers.get('Content-Length', 0))
        dest = self.app.handle_label(urllib.parse.parse_qs(self.rfile.read(n).decode()))
        self.send_response(303); self.send_header('Location', dest); self.end_headers()
    def log_message(self, *a):
        pass

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', required=True); ap.add_argument('--labels-dir'); ap.add_argument('--title', default='')
    ap.add_argument('--port', type=int, default=1); ap.add_argument('--inspect', action='store_true')
    a = ap.parse_args()
    run_dir = os.path.realpath(a.run)
    Handler.app = App(run_dir, a.labels_dir or os.path.join(run_dir, 'judgements'))
    ThreadingHTTPServer(('127.0.0.1', a.port), Handler).serve_forever()
'''


def test_moved():
    """A label POST to a pinned page whose versioned run was switched to another version since its build: its backend refuses
    it (MOVED_HEADER, nothing recorded); the front has the page rebuilt on the new version, waits for the swap and sends the
    POST there - where the old version's form is answered 409 (reload), nothing recorded in either journal; the reloaded
    form is recorded by the page of the new version, in the served journal."""
    from exopipe.phase3.config import CFG
    from exopipe.phase3.lib.serve import versions
    J = CFG.serve.SUBLST_JOURNALS[0]
    d = os.path.join(TMP, 'mv')
    U = os.path.join(d, 'Run_SLSTB')
    os.makedirs(d)

    def version(tag):
        v = versions.begin(U, note=f'test {tag}')
        os.makedirs(os.path.join(v.run, J))
        with open(os.path.join(v.run, 'a.txt'), 'w') as f:
            f.write(tag * 100)
        cur = os.path.join(U, J, 'judgements.jsonl')
        if os.path.exists(cur):
            shutil.copy2(cur, os.path.join(v.run, J, 'judgements.jsonl'))
        else:
            with open(os.path.join(v.run, J, 'judgements.jsonl'), 'w') as f:
                f.write('{"source_id": "J0", "action": "classify"}\n')
        return v

    def lines(path):
        with open(path) as f:
            return [json.loads(x) for x in f if x.strip()]
    v1 = version('A')
    versions.publish(U, v1)
    code = os.path.join(d, 'page_v.py')
    with open(code, 'w') as f:
        f.write(PAGE_VERSION)
    reg = os.path.join(d, 'reg.json')
    write_registry(reg, [{'id': 'pv', 'kind': 'review', 'code': code,
                          'argv': ['--run', U, '--labels-dir', os.path.join(U, J), '--title', 'V']}])
    st = TP.Store(reg, builds=False)
    be = TP.Backends(reg, sock_dir=os.path.join(TMP, 'sm'), python=sys.executable, store=st, build_wait_s=20.0, tick_s=0.1,
                     report_s=600.0, retire_grace_s=0.3, **HOST_MEM)   # the supervisor's own look at the reports: not before the POST
    tok_re = re.compile(TP.PAGE_TOKEN_FIELD.encode() + rb'" value="([0-9a-f]+)"')

    def post(tok):
        body = f'source_id=J7&confidence=fp&{TP.PAGE_TOKEN_FIELD}={tok}'.encode()
        return TP.front_request(st, be, False, 'POST', '/p/pv/label', {'Content-Length': str(len(body))}, body)
    try:
        check('moved: the page of the versioned run is built', wait_for(lambda: 'pv' in be.active, 30), be.failures)
        s, _h, b = TP.front_request(st, be, False, 'GET', '/p/pv/', {})
        t1 = (tok_re.findall(b) or [b''])[0].decode()
        old = be.active['pv'].pid
        check('moved: the page answers on version 1 with that version\'s token', s == 200 and f'version={v1.vid}'.encode() in b
              and t1, b[:200])
        v2 = version('B')
        rec2 = versions.seal(v2)
        with versions.journal_locks(U, [J]):
            versions.switch(U, v2, record=rec2)
        n_before = (len(lines(os.path.join(U, J, 'judgements.jsonl'))), len(lines(os.path.join(v1.run, J, 'judgements.jsonl'))))
        s, h, b = post(t1)
        n_after = (len(lines(os.path.join(U, J, 'judgements.jsonl'))), len(lines(os.path.join(v1.run, J, 'judgements.jsonl'))))
        sw = be.swaps.get('pv') or {}
        check('moved: a POST of version 1\'s form after the switch - refused by the old backend, the page rebuilt on version 2 '
              'and swapped in, the POST sent there and answered 409 (reload), nothing recorded in either journal',
              s == 409 and be.active['pv'].pid != old and sw.get('why') == 'its run was switched to another version'
              and n_after == n_before, (s, b[:200], sw, n_before, n_after))
        s, _h, b = TP.front_request(st, be, False, 'GET', '/p/pv/', {})
        t2 = (tok_re.findall(b) or [b''])[0].decode()
        s2, _h, _b = post(t2)
        got = lines(os.path.join(U, J, 'judgements.jsonl'))
        check('moved: the reloaded form (version 2\'s token) is recorded by the page of version 2, in the served journal',
              s == 200 and f'version={v2.vid}'.encode() in b and t2 != t1 and s2 == 303 and got[-1].get('source_id') == 'J7'
              and got[-1].get('page_version') == v2.vid and os.path.realpath(U) == v2.run
              and not any(x.get('source_id') == 'J7' for x in lines(os.path.join(v1.run, J, 'judgements.jsonl'))),
              (s, s2, got[-1:]))
    finally:
        be.stop_all()


def _vh_journal():
    from exopipe.phase3.config import CFG
    return CFG.serve.SUBLST_JOURNALS[0]


def _vh_version(U, tag, first=False):
    """A new version of the versioned run U (a file and a journal in it), published (first) or sealed and switched to."""
    from exopipe.phase3.lib.serve import versions
    J = _vh_journal()
    v = versions.begin(U, note=f'test {tag}')
    os.makedirs(os.path.join(v.run, J))
    with open(os.path.join(v.run, 'a.txt'), 'w') as f:
        f.write(tag * 100)
    with open(os.path.join(v.run, J, 'judgements.jsonl'), 'w') as f:
        f.write('{"source_id": "J0", "action": "classify"}\n')
    if first:
        versions.publish(U, v)
    else:
        rec = versions.seal(v)
        with versions.journal_locks(U, [J]):
            versions.switch(U, v, record=rec)
    return v


def _vh_holds(v, front=None):
    """The page hold files in version v (front: only the front's (True) or only the backends' own (False))."""
    d = os.path.join(v.dir, 'holds')
    fs = sorted(f for f in os.listdir(d) if f.startswith('page_')) if os.path.isdir(d) else []
    return [f for f in fs if front is None or f.endswith('_front.json') == front]


def _vh_name(page, pid, front=False, listener='review'):
    return TP.hold_name({'host': socket.gethostname(), 'page': page, 'listener': listener, 'pid': pid,
                         'start': TP.proc_start_ticks(pid), 'front': front})


def _vh_plan(U, keep=1):
    from exopipe.phase3.lib.serve import versions
    return {v.vid: (act, why) for v, act, why in versions.retention(U, keep=keep)}


def _vh_retire(U, keep=1):
    from exopipe.phase3.lib.serve import versions
    return versions.retire(U, keep=keep, plan=versions.retire(U, keep=keep)['plan'])


def _dead_pid():
    p = subprocess.Popen([sys.executable, '-c', 'pass'])
    p.wait()
    return p.pid


def test_version_holds():
    """14. The daily retire of old run versions (drive.py PERIODIC every_h 24) never deletes a version a built page reads: a
    page backend holds the version it built on (R/<vid>/holds/page_*.json) while it runs or its page's saved state references
    the version. A page built on A stays served after B is published and retire runs (A kept); a crash replacement loads the
    saved state of A and finds A; once the page is rebuilt on B and its state replaced, the replaced backend's hold is
    released when it stops (the front's sweep is off here), and retire deletes A; a stale hold (its backend ended, no saved
    state) never keeps a version; a backend adopted by a new front whose report has no holds (older code, or none yet) is held
    by the front: every version of its run while it runs, then only the version its saved state references."""
    from exopipe.phase3.lib.serve import page_state
    from exopipe.phase3.lib.serve import versions
    J = _vh_journal()
    d = os.path.join(TMP, 'vh')
    U = os.path.join(d, 'Run_SLSTB')
    os.makedirs(d)
    vA = _vh_version(U, 'A', first=True)
    R = os.path.realpath(vA.root)
    code = os.path.join(d, 'page_v.py')
    with open(code, 'w') as f:
        f.write(PAGE_VERSION)
    reg, sdir = os.path.join(d, 'reg.json'), os.path.join(TMP, 'state_vh')

    def pages(title):
        return [{'id': 'vh', 'kind': 'review', 'code': code,
                 'argv': ['--run', U, '--labels-dir', os.path.join(U, J), '--title', title]}]
    write_registry(reg, pages('V'))
    st = TP.Store(reg, builds=False)
    be = TP.Backends(reg, sock_dir=os.path.join(TMP, 'svh'), python=sys.executable, store=st, build_wait_s=20.0, tick_s=0.1,
                     report_s=600.0, retire_grace_s=0.3, state_dir=sdir, hold_sweep_s=1e9, **HOST_MEM)   # one round, no sweep
    sp = TP.state_path(be.state_dir, ('vh', False))              # the page's saved state (the review listener)

    def get():
        s, _h, b = TP.front_request(st, be, False, 'GET', '/p/vh/', {})
        return s, b
    try:
        check('holds: the page of the versioned run is built on A and its state saved',
              wait_for(lambda: 'vh' in be.active, 30) and wait_for(lambda: os.path.exists(sp), 10), be.failures)
        b1 = be.active['vh'].pid
        s, b = get()
        h1 = _vh_name('vh', b1)
        meta = page_state.read_meta(sp)
        check('holds: the backend holds A (a page hold named by its pid and start time, naming the page\'s saved state); the '
              'saved state references A', s == 200 and f'version={vA.vid}'.encode() in b and _vh_holds(vA) == [h1]
              and json.load(open(os.path.join(vA.dir, 'holds', h1))).get('state') == sp
              and meta.get('versions') == [[R, vA.vid]], (s, b[:80], _vh_holds(vA), h1, meta.get('versions')))
        # a stale hold: its backend ended (a dead pid), its saved state does not exist - never keeps A
        ghost = {'kind': TP.HOLD_KIND, 'page': 'ghost', 'listener': 'review', 'host': socket.gethostname(),
                 'pid': _dead_pid(), 'start': 1, 'state': os.path.join(sdir, 'ghost_review.pkl'),
                 'utc': '2026-12-08T00:00:00Z', 'note': 'test'}
        with open(os.path.join(TP.holds_dir(vA.dir), 'ghost.json'), 'w') as f:
            json.dump(ghost, f)
        check('holds: a hold whose backend ended and whose saved state does not exist is stale',
              TP.page_hold_live(ghost, R, vA.vid, os.path.join(vA.dir, 'holds', 'ghost.json')) is False)
        vB = _vh_version(U, 'B')
        rows = _vh_plan(U)
        out = _vh_retire(U)
        s, b = get()
        check('holds: B published, the page still served on A: retire (keep 1) keeps A - its reason names the page, the hold '
              'file and the saved state - deletes nothing, and the page answers on A', rows[vA.vid][0] == 'keep'
              and 'review page vh' in rows[vA.vid][1] and h1 in rows[vA.vid][1] and sp in rows[vA.vid][1]
              and not out['retired'] and os.path.isdir(vA.dir) and s == 200 and f'version={vA.vid}'.encode() in b
              and be.active['vh'].pid == b1, (rows, out, s, b[:80]))
        # a crash: the backend killed; its hold stays live through the saved state; the replacement loads A's state
        p1 = os.path.join(vA.dir, 'holds', h1)
        os.kill(b1, signal.SIGKILL)
        check('holds: the hold of the killed backend stays live while the page\'s saved state references A',
              wait_for(lambda: TP.proc_start_ticks(b1) is None, 10)
              and TP.page_hold_live(json.load(open(p1)), R, vA.vid, p1), _vh_holds(vA))
        s, b = get()
        b2 = be.active['vh'].pid if 'vh' in be.active else None
        h2 = _vh_name('vh', b2) if b2 else None
        rows = _vh_plan(U)
        check('holds: a crash replacement restores the saved state of A after B was published - it finds A, answers on A '
              'and holds A itself; retire still keeps A', s == 200 and f'version={vA.vid}'.encode() in b
              and b2 not in (None, b1) and (be.swaps.get('vh') or {}).get('restore') and h2 in _vh_holds(vA)
              and rows[vA.vid][0] == 'keep', (s, b[:80], be.swaps.get('vh'), _vh_holds(vA), rows))
        # the page rebuilt on B (its entry changed) and swapped in: its state now references B; A's holds go stale
        write_registry(reg, pages('V2'))
        check('holds: the page rebuilt on B is swapped in and its saved state references B',
              wait_for(lambda: 'vh' in be.active and be.active['vh'].pid not in (b1, b2), 30)
              and wait_for(lambda: f'version={vB.vid}'.encode() in get()[1], 10)
              and wait_for(lambda: TP.state_versions(sp) == {(R, vB.vid)}, 10), (be.swaps.get('vh'), be.failures))
        b3 = be.active['vh'].pid
        check('holds: the replaced backend\'s hold of A is released when it is stopped (its report named it; no sweep runs '
              'here); the killed backend\'s, stale now, stays until a sweep; B is held by the new backend',
              wait_for(lambda: TP.proc_start_ticks(b2) is None, 15) and wait_for(lambda: h2 not in _vh_holds(vA), 10)
              and h1 in _vh_holds(vA) and _vh_name('vh', b3) in _vh_holds(vB), (_vh_holds(vA), _vh_holds(vB)))
        swept = TP.sweep_page_holds({R})
        rows = _vh_plan(U)
        out = _vh_retire(U)
        s, b = get()
        check('holds: the sweep removes the stale hold; retire then deletes A - the stale hold left in it (its backend '
              'ended, no saved state) does not keep it, and the reason names it - and the page answers on B',
              [os.path.basename(x) for x in swept] == [h1] and rows[vA.vid][0] == 'retire' and 'ghost.json' in rows[vA.vid][1]
              and out['retired'] == [vA.vid] and not os.path.exists(vA.dir) and s == 200
              and f'version={vB.vid}'.encode() in b, (swept, rows, out, s, b[:80]))
        try:
            TP.take_holds('vh', 'review', sp, versions={(R, vA.vid)})
            gone = False
        except TP.VersionGone:
            gone = True
        check('holds: holding a retired version (a saved state of it restored) raises VersionGone - the restore is refused and '
              'the page built - and writes no hold', gone and not os.path.exists(vA.dir))
    finally:
        be.stop_all()

    # backends adopted by a new front whose reports have no 'holds' (older code; a report not come): the front holds for them
    U2 = os.path.join(d, 'old', 'Run_SLSTB')
    os.makedirs(os.path.dirname(U2))
    vX = _vh_version(U2, 'X', first=True)
    vY = _vh_version(U2, 'Y')
    vZ = _vh_version(U2, 'Z')
    R2 = os.path.realpath(vX.root)
    sdir2 = os.path.join(TMP, 'state_vh2')
    st2 = TP.state_path(sdir2, ('old', False))
    os.makedirs(sdir2)
    with open(st2, 'wb') as f:                                 # the META of a page saved by older code: no 'versions'
        pickle.dump({'format': page_state.FORMAT, 'entry': entry('old', code, U2),
                     'labels_real': os.path.realpath(os.path.join(vX.run, J))}, f)
    proc = subprocess.Popen(['sleep', '120'])
    try:
        def adopted(page, report):                             # entry: what a front records (the entry's md5)
            b_ = TP._Backend(page, None, ['review'], f'{page}.sock', f'{page}.log', proc.pid, TP.proc_start_ticks(proc.pid),
                             entry=TP.entry_md5(regd[page]))
            b_.report = report
            return b_
        plain = os.path.join(d, 'plain', 'Run_PLAIN')             # an unversioned run
        os.makedirs(plain)
        regd = dict({p: entry(p, code, U2) for p in ('old', 'new', 'late')}, plain=entry('plain', code, plain))
        bo = adopted('old', {'page': 'old', 'pid': proc.pid})
        bn = adopted('new', {'page': 'new', 'pid': proc.pid, 'holds': {}})
        bl = adopted('late', None)
        unheld = []
        front = types.SimpleNamespace(state_dir=sdir2, _unheld=lambda b_, why: unheld.append((b_.page, why)))
        TP.Backends._holds_round(front, [bo, bn, bl], regd)
        ho, hl = _vh_name('old', proc.pid, front=True), _vh_name('late', proc.pid, front=True)
        rows = _vh_plan(U2)
        check('holds: a new front holds every version of an adopted backend whose report has no \'holds\' (older code) or has '
              'not come (a retiring one is never asked), in its name (..._front); none for one of this code',
              all(_vh_holds(v) == sorted([hl, ho]) for v in (vX, vY, vZ)) and all(a == 'keep' for a, _w in rows.values())
              and not unheld, ([_vh_holds(v) for v in (vX, vY, vZ)], rows, unheld))
        bl.report = {'page': 'late', 'pid': proc.pid, 'holds': {}}
        TP.Backends._holds_round(front, [bo, bn, bl], regd)
        check('holds: once the late report shows the backend holds what it reads (this code), the front\'s holds for it go',
              all(_vh_holds(v) == [ho] for v in (vX, vY, vZ)), [_vh_holds(v) for v in (vX, vY, vZ)])
        bu = adopted('plain', {'page': 'plain', 'pid': proc.pid})
        TP.Backends._holds_round(front, [bu], regd)
        got = TP.take_holds('plain', 'review', None, paths=TP.entry_paths(regd['plain']), every=True)
        check('holds: an adopted backend of older code serving an unversioned page - the round writes no hold, does not '
              'stop it (no _unheld), and it serves on', got == ([], {}) and not unheld and proc.poll() is None
              and not any('plain' in f for v in (vX, vY, vZ) for f in _vh_holds(v))
              and not os.path.exists(os.path.join(plain, 'holds')), (got, unheld))
        proc.kill()
        proc.wait()
        rows = _vh_plan(U2)
        other = TP.meta_versions({'entry': entry('old', code, U2), 'labels_real': os.path.join(U, J)})
        check('holds: once that backend ended, only the version its saved state references (older code: its labels_real, '
              'a version of the root its entry\'s paths resolve into - another root\'s is none) stays held',
              rows[vX.vid][0] == 'keep' and 'review page old' in rows[vX.vid][1] and rows[vY.vid][0] == 'retire'
              and other == set(), (rows, other))
        os.unlink(st2)
        rows = _vh_plan(U2)
        swept = TP.sweep_page_holds({R2})
        check('holds: its saved state deleted, nothing keeps X; the sweep removes the three stale holds',
              rows[vX.vid][0] == 'retire' and rows[vY.vid][0] == 'retire' and len(swept) == 3
              and not any(_vh_holds(v) for v in (vX, vY, vZ)), (rows, swept))
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()


def test_version_holds_rules():
    """14 (continued). The hold rules, without a server: new versions have holds/ group-writable (0o2775); a hold waits for
    the versions lock at most HOLD_LOCK_WAIT_S, then fails naming the lock and its holder; retire's apply refuses when a hold
    appears after its dry run; a hold of another host keeps a version while its lease is fresh, not once it expired; a hold
    kept only by its saved state expires after HOLD_STATE_MAX_S (the reason names the hold and the state file); a pid used
    again by another process names another hold file, and the old one is not live for it."""
    from exopipe.phase3.lib.serve import page_state
    from exopipe.phase3.lib.serve import versions
    d = os.path.join(TMP, 'vhr')
    U = os.path.join(d, 'Run_SLSTB')
    os.makedirs(d)
    vA = _vh_version(U, 'A', first=True)
    vB = _vh_version(U, 'B')
    R = os.path.realpath(vA.root)
    mode = os.stat(os.path.join(vB.dir, 'holds')).st_mode & 0o7777
    check('holds rules: a new version has holds/ made group-writable (0o2775) by its creator', mode == 0o2775, oct(mode))
    # the versions lock held by another process: the hold waits at most HOLD_LOCK_WAIT_S, then fails naming the holder
    lk = os.path.join(R, '.lock')
    locker = subprocess.Popen([sys.executable, '-c', 'import fcntl, sys, time; f = open(sys.argv[1], "a"); '
                               'fcntl.flock(f, fcntl.LOCK_EX); print("locked", flush=True); time.sleep(60)', lk],
                              stdout=subprocess.PIPE)
    try:
        locker.stdout.readline()
        wait0, TP.HOLD_LOCK_WAIT_S = TP.HOLD_LOCK_WAIT_S, 0.5
        t0 = time.time()
        try:
            TP.take_holds('t', 'review', None, versions={(R, vB.vid)})
            err = None
        except TP.HoldFailed as exc:
            err = str(exc)
        finally:
            TP.HOLD_LOCK_WAIT_S = wait0
        check('holds rules: a hold waits for the versions lock at most HOLD_LOCK_WAIT_S, then fails naming the lock and its '
              'holder (pid)', err is not None and lk in err and f'pid {locker.pid}' in err and time.time() - t0 < 5
              and not _vh_holds(vB), err)
    finally:
        locker.kill()
        locker.wait()
    # retire's dry run plans A; a hold of A taken before its apply makes the apply refuse (nothing deleted)
    res = versions.retire(U, keep=1)
    got, _s = TP.take_holds('t', 'review', None, versions={(R, vA.vid)})
    try:
        versions.retire(U, keep=1, plan=res['plan'])
        refused = None
    except versions.Refusal as exc:
        refused = str(exc)
    check('holds rules: a hold taken between retire\'s dry run and its apply makes the apply refuse (it re-derives the plan '
          'under the versions lock), nothing deleted', [x['version'] for x in res['retire']] == [vA.vid]
          and refused is not None and 'no longer to be retired' in refused and os.path.isdir(vA.dir), (res, refused))
    TP.release_holds([p for _r, _v, p in got])
    # another host: live while its lease is fresh
    vC = _vh_version(U, 'C')
    far = {'kind': TP.HOLD_KIND, 'page': 'far', 'listener': 'review', 'host': 'another-host.invalid', 'pid': 1, 'start': 1,
           'state': '/nowhere/far_review.pkl', 'utc': '2026-12-08T00:00:00Z'}
    pf = os.path.join(TP.holds_dir(vA.dir), TP.hold_name(far))
    with open(pf, 'w') as f:
        json.dump(far, f)
    fresh = _vh_plan(U)[vA.vid]
    old = time.time() - TP.HOLD_LEASE_S - 60
    os.utime(pf, (old, old))
    stale = _vh_plan(U)[vA.vid]
    check('holds rules: a hold of another host keeps its version while its lease is fresh (the reason names the hold and its '
          'state file), not once the lease expired (the retire reason names it)', fresh[0] == 'keep' and pf in fresh[1]
          and '/nowhere/far_review.pkl' in fresh[1] and stale[0] == 'retire' and 'lease expired' in stale[1]
          and pf in stale[1], (fresh, stale))
    # this host, its backend ended, only its saved state references B: live, then expired after HOLD_STATE_MAX_S
    sp = os.path.join(d, 'state', 'only_review.pkl')
    os.makedirs(os.path.dirname(sp))
    with open(sp, 'wb') as f:
        pickle.dump({'format': page_state.FORMAT, 'entry': entry('only', 'x.py', U), 'versions': [[R, vB.vid]]}, f)
    so = {'kind': TP.HOLD_KIND, 'page': 'only', 'listener': 'review', 'host': socket.gethostname(), 'pid': _dead_pid(),
          'start': 1, 'state': sp, 'utc': '2026-12-08T00:00:00Z'}
    ps = os.path.join(TP.holds_dir(vB.dir), TP.hold_name(so))
    with open(ps, 'w') as f:
        json.dump(so, f)
    live = _vh_plan(U)[vB.vid]
    old = time.time() - TP.HOLD_STATE_MAX_S - 60
    os.utime(ps, (old, old))
    gone = _vh_plan(U)[vB.vid]
    check('holds rules: a hold whose backend ended keeps its version while its saved state references it, and expires '
          'HOLD_STATE_MAX_S after its last refresh - the retire reason names the hold and the state file',
          live[0] == 'keep' and sp in live[1] and gone[0] == 'retire' and 'expired' in gone[1] and ps in gone[1]
          and sp in gone[1], (live, gone))
    # a pid used again: a hold of this pid with another start time is another process's - another file, not live for it
    g1, _s = TP.take_holds('reuse', 'review', None, versions={(R, vC.vid)}, start=12345)
    g2, _s = TP.take_holds('reuse', 'review', None, versions={(R, vC.vid)})
    p1, p2 = g1[0][2], g2[0][2]
    check('holds rules: a pid used again names another hold file (the start time is in the name); the earlier process\'s '
          'hold is not live for this one', p1 != p2 and '_12345' in p1 and os.path.exists(p1) and os.path.exists(p2)
          and not TP.page_hold_live(json.load(open(p1)), R, vC.vid, p1) and TP.page_hold_live(json.load(open(p2)), R,
                                                                                               vC.vid, p2), (p1, p2))
    TP.release_holds([p1, p2])
    # a page whose only versioned path is in a compound argument: --sibling PORT:/path:LABEL holds that path's version
    plain = os.path.join(d, 'plain_run')
    os.makedirs(plain)
    e = entry('sib', 'x.py', plain, argv=['--sibling', f'8786:{U}:a sibling page', '--note', 'T: a/b'])
    got, _s = TP.take_holds('sib', 'review', None, paths=TP.entry_paths(e))
    check('holds rules: a page whose only versioned path is a --sibling PORT:/path:LABEL argument holds the version that '
          'path resolves into (the label is no path)', TP.entry_paths(e) == [plain, U]
          and [(r, v) for r, v, _p in got] == [(R, vC.vid)] and os.path.exists(got[0][2]), (TP.entry_paths(e), got))
    TP.release_holds([p for _r, _v, p in got])


PAGE_VERSION_SLOW = PAGE_VERSION.replace(
    "    a = ap.parse_args()\n    run_dir = os.path.realpath(a.run)\n",
    "    ap.add_argument('--sleep', type=float, default=0)\n    a = ap.parse_args()\n    import time\n    time.sleep(a.sleep)\n"
    "    run_dir = os.path.realpath(a.run)\n")


def test_version_holds_builds():
    """14 (continued). Holds around builds, with a server: a switch during a build - the page reads the new version, which
    its backend holds at the build's end; a version switched to during a build and retired before its end fails the build
    (the old build serves on); a hold that cannot be written fails the build (the old build serves on, the error names the
    path and the uid); an adopted backend whose versions the front cannot hold is stopped and replaced (fail closed)."""
    assert PAGE_VERSION_SLOW != PAGE_VERSION
    J = _vh_journal()
    d = os.path.join(TMP, 'vhb')
    U = os.path.join(d, 'Run_SLSTB')
    os.makedirs(d)
    vA = _vh_version(U, 'A', first=True)
    code = os.path.join(d, 'page_s.py')
    with open(code, 'w') as f:
        f.write(PAGE_VERSION_SLOW)
    reg, sdir = os.path.join(d, 'reg.json'), os.path.join(TMP, 'state_vhb')

    def pages(title, sleep):
        return [{'id': 'sw', 'kind': 'review', 'code': code, 'argv': ['--run', U, '--labels-dir', os.path.join(U, J),
                                                                     '--title', title, '--sleep', str(sleep)]}]
    write_registry(reg, pages('S', 4))
    st = TP.Store(reg, builds=False)
    be = TP.Backends(reg, sock_dir=os.path.join(TMP, 'svhb'), python=sys.executable, store=st, build_wait_s=30.0, tick_s=0.1,
                     report_s=600.0, retire_grace_s=0.3, state_dir=sdir, hold_sweep_s=1e9, **HOST_MEM)

    def get():
        s, _h, b = TP.front_request(st, be, False, 'GET', '/p/sw/', {})
        return s, b
    try:
        ok = wait_for(lambda: 'sw' in be.cands and _vh_holds(vA), 20)
        vC = _vh_version(U, 'C')                              # switched while the build sleeps, before its page resolves
        check('holds builds: a switch during the build - the page built on the new version C; its backend held A at the '
              'build\'s start and holds C (logged since) at its end', ok and wait_for(lambda: 'sw' in be.active, 30)
              and f'version={vC.vid}'.encode() in get()[1]
              and _vh_name('sw', be.active['sw'].pid) in _vh_holds(vA)
              and _vh_name('sw', be.active['sw'].pid) in _vh_holds(vC), (be.failures, _vh_holds(vA), _vh_holds(vC)))
        b1 = be.active['sw'].pid
        # a rebuild: during its build C -> D -> E, and D (not held: never built on) retired before the build ends
        write_registry(reg, pages('S2', 4))
        ok = wait_for(lambda: 'sw' in be.cands and any(not f.endswith(f'_{b1}_{TP.proc_start_ticks(b1)}.json')
                                                       for f in _vh_holds(vC)), 20)
        vD = _vh_version(U, 'D')
        vE = _vh_version(U, 'E')
        out = _vh_retire(U)
        check('holds builds: a version switched to during a build and retired before it ends fails the build (VersionGone) '
              '- the old build serves on, on C', ok and out['retired'] == [vD.vid]
              and wait_for(lambda: 'sw' not in be.cands and 'VersionGone' in str(be.failures.get('sw')), 30)
              and be.active['sw'].pid == b1 and f'version={vC.vid}'.encode() in get()[1], (out, be.failures, be.cands))
        if os.geteuid() != 0:                                  # root writes anyway
            hd = os.path.realpath(os.path.join(vE.dir, 'holds'))
            os.chmod(hd, 0o555)
            try:
                write_registry(reg, pages('S3', 0))
                failed = wait_for(lambda: 'uid' in str(be.failures.get('sw')) and hd in str(be.failures.get('sw')), 30)
                s, b = get()
            finally:
                os.chmod(hd, 0o2775)
            err = str(be.failures.get('sw'))
            check('holds builds: a hold that cannot be written fails the build - the error names the path, the uid, and the '
                  'directory\'s owner, group and mode - and the old build serves on', failed and 'mode 0o555' in err
                  and f'owner {pwd.getpwuid(os.geteuid()).pw_name}' in err and 'group ' in err and s == 200
                  and be.active['sw'].pid == b1
                  and f'version={vC.vid}'.encode() in b, (be.failures.get('sw'), s, b[:80]))
        # fail closed: an adopted backend whose report has no 'holds' and whose versions cannot be held is stopped and
        # replaced (from its saved state, by this code, which holds what it loads)
        b_ = be.active['sw']
        b_.report = {k: v for k, v in (b_.report or {}).items() if k != 'holds'}
        b_.adopted = True
        hf = _vh_name('sw', b1, front=True)
        be._holds_t = 0.0                                      # the next tick runs a round (real holds)
        check('holds builds: an adopted backend whose report has no \'holds\' is held by the front (..._front, every '
              'version of its run) and serves on', wait_for(lambda: all(hf in _vh_holds(v) for v in (vA, vC, vE)), 10)
              and be.active['sw'].pid == b1, [_vh_holds(v) for v in (vA, vC, vE)])
        calls, orig, orig_unheld = [], TP.take_holds, be._unheld

        def no_holds(*a, **kw):
            raise TP.HoldFailed('test: the holds directory cannot be written')

        def unheld(b2_, why):
            calls.append((b2_.pid, why))
            return orig_unheld(b2_, why)
        TP.take_holds, be._unheld = no_holds, unheld
        try:
            be._holds_t = 0.0                                  # the next tick runs a round
            stopped = wait_for(lambda: calls and TP.proc_start_ticks(b1) is None, 20)
        finally:
            TP.take_holds = orig
        s, b = get()
        b3 = be.active['sw'].pid if 'sw' in be.active else None
        on = re.search(rb'version=(\S+)', b)
        on = os.path.join(vC.root, on.group(1).decode()) if on else None
        check('holds builds: fail closed - an adopted backend whose versions the front cannot hold is stopped (the reason '
              'logged) and replaced by this code - from its saved state, or built as its entry changed since (here) - which '
              'holds the version it reads', stopped and calls[0][0] == b1 and 'HoldFailed' in calls[0][1]
              and s == 200 and b3 not in (None, b1)
              and on and _vh_name('sw', b3) in _vh_holds(types.SimpleNamespace(dir=on)), (calls, s, b[:80], b3, on))
    finally:
        be.stop_all()

TEST_GAP = []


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
        test_page_state()
        test_backends()
        test_run_identity()
        test_blue_green()
        test_crash_and_adoption()
        test_review_fixes()
        test_deploy_fixes()
        test_moved()
        test_version_holds()
        test_version_holds_rules()
        test_version_holds_builds()
        test_front_restart()
        test_hub_cutover()
        test_hub_cutover_rollback()
    finally:
        shutil.rmtree(TMP, ignore_errors=True)
    print(f'{N[0] - len(FAILS)} of {N[0]} checks passed ({time.time() - t0:.0f} s)')
    return 1 if FAILS else 0


def test_all():
    assert main() == 0


# pytest collects test_all alone: it runs every test in the order main does. The other test_* functions are steps of it - some
# take arguments, some depend on the ones before, and the page-index guard remembers a refused index for RETRY_S (a second run
# in one process would skip its builder) - so pytest does not collect them on their own.
for _name, _fn in list(globals().items()):
    if _name.startswith('test_') and _name != 'test_all' and callable(_fn):
        _fn.__test__ = False


if __name__ == '__main__':
    sys.exit(main())
