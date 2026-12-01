"""The first cutover of the review hub from the front of one backend per code tree (two_port at dcbd9dd, started by
run_two_port.sh) to the front of one backend per page, built in the background and swapped in when ready (two_port.Backends).

The old front cannot hand its listening sockets over (no SO_REUSEPORT, no handoff), so the new front binds the ports once the
old one has ended. Everything that takes time happens before, while the old front serves:

  1. PREBUILD: every review page of the registry is built in the background on a NEW socket directory (two_port prebuild:
     one backend per page, each verified - a GET of its main path answers 200 on each of its listeners - its state saved to
     the state directory); prebuild ends leaving the backends serving, routed by <new sock dir>/front_state.json.
  2. VERIFY: every built page's main path is asked again of its backend on each listener: 200.
  3. NEW FRONT: started (its own session, nohup) on the new socket directory with --wait-for-ports-s: it adopts the prebuilt
     backends at once and waits for the ports.
  4. SWITCH: the old front is sent SIGTERM (its exact pid, its command line checked); it stops its four per-tree backends and
     ends, the new front binds the ports within 20 ms of that. A probe asks GET /_status of the review port every 20 ms
     throughout and measures the gap: from the last answer of the old front to the first answer of the new one.
  5. CHECK: every page served by the prebuild is asked of the new front on both ports (the inspection port for a greenlit
     page): 200; the old front's backends are gone (their pids).

--dry-run (the default) reads only: the old front's process (/proc), the registry, the new socket directory, the state
directory, the node's memory; it prints every step's command and what it would check, and builds, starts and stops nothing.
--execute runs it; a step that fails stops it before the switch (the old front untouched; `two_port stop-backends --sock-dir
<new>` then stops the prebuilt backends), and a new front that is not serving 60 s after the switch is reported with the
command that starts the old front again (run_two_port.sh). The report (JSON) goes to stdout, and with --execute to
--report as well.

After the cutover, run_two_port.sh must start the new front the same way (the command printed under 'front_command'): a later
restart is then a second front started on the same socket directory and ports - it takes the listening sockets over and the
running front ends (two_port._Handoff): no refused or reset connection, no page rebuilt."""
import argparse
import http.client
import json
import os
import signal
import subprocess
import sys
import threading
import time

from exopipe.phase3.lib.serve import two_port as TP

REPO_ROOT = TP.REPO_ROOT
ENV = {'NUMPY_MADVISE_HUGEPAGE': '0', 'OMP_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1',
       'NUMEXPR_NUM_THREADS': '1'}                     # as run_two_port.sh
LIVE = dict(registry='/lustre/gh/main/phase3/serve/registry.json', review_port=8765, inspection_port=8795,
            old_sock_dir='/run/user/1008/two_port_main', sock_dir='/run/user/1008/two_port_hub',
            state_dir='/fast/gh/two_port_state', lists_dir='/data07/gh/phase3/transients/review_lists',
            python='/opt/devel/pipeline/envs/py38_orca_nkosogor/bin/python3')


def _utc(t=None):
    return time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime(time.time() if t is None else t))


def log(msg):
    print(f'{_utc()} hub_cutover: {msg}', file=sys.stderr, flush=True)


def old_front(pid, ports):
    """The old front's process: its command line must be a two_port front serving these ports. (info, None) or (None, why)."""
    try:
        with open(f'/proc/{pid}/comm') as f:
            comm = f.read().strip()
    except OSError:
        return None, f'pid {pid} does not run'
    a = TP.proc_cmdline(pid)
    if not comm.startswith('python') or 'serve' not in a or not any(x.endswith('two_port') for x in a):
        return None, f'pid {pid} is not a two_port front: comm {comm!r}, command line {" ".join(a)[:300]}'
    for opt, port in (('--review-port', ports[0]), ('--inspection-port', ports[1])):
        if TP._opt(a, opt) != str(port):
            return None, f'pid {pid} does not serve {opt} {port}: {" ".join(a)[:300]}'
    kids = []
    for d in os.listdir('/proc'):
        if not d.isdigit():
            continue
        try:
            with open(f'/proc/{d}/stat') as f:
                st = f.read()
            if int(st[st.rindex(')') + 2:].split()[1]) == pid:
                kids.append({'pid': int(d), 'ticks': TP.proc_start_ticks(int(d)),
                             'cmdline': ' '.join(TP.proc_cmdline(int(d)))[:300], **TP.proc_memory(int(d))})
        except (OSError, ValueError, IndexError):
            continue
    return {'pid': pid, 'ticks': TP.proc_start_ticks(pid), 'comm': comm, 'cmdline': a,
            'cwd': os.path.realpath(f'/proc/{pid}/cwd'), 'backends': kids, **TP.proc_memory(pid)}, None


def http_get(port, path, timeout=10.0, host='127.0.0.1'):
    c = http.client.HTTPConnection(host, port, timeout=timeout)
    try:
        c.request('GET', path)
        r = c.getresponse()
        return r.status, r.read()
    finally:
        c.close()


class GapProbe:
    """GET /_status of the review port every ``gap`` s: each answer recorded (when, the status or the error, and whether the
    new front answered - its /_status has 'role')."""

    def __init__(self, port, gap=0.02):
        self.port, self.gap, self.out, self.halt = port, gap, [], threading.Event()
        self.t = threading.Thread(target=self.run, daemon=True)
        self.t.start()

    def run(self):
        while not self.halt.is_set():
            t = time.time()
            try:
                s, b = http_get(self.port, '/_status', timeout=5.0)
                new = s == 200 and b'"role"' in b
                self.out.append((t, s, new))
            except Exception as exc:                          # noqa: BLE001 - a failed request is what is measured
                self.out.append((t, f'{type(exc).__name__}', None))
            time.sleep(self.gap)

    def stop(self):
        self.halt.set()
        self.t.join(10)
        last_old = max((t for t, s, new in self.out if s == 200 and new is False), default=None)
        first_new = min((t for t, s, new in self.out if s == 200 and new), default=None)
        fails = [(t, s) for t, s, _n in self.out if s != 200]
        kinds = {}
        for _t, s in fails:
            kinds[str(s)] = kinds.get(str(s), 0) + 1
        return {'requests': len(self.out), 'failed': len(fails), 'failed_kinds': kinds,
                'last_old_answer': _utc(last_old) if last_old else None,
                'first_new_answer': _utc(first_new) if first_new else None,
                'gap_s': round(first_new - last_old, 3) if first_new and last_old else None}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    g = ap.add_mutually_exclusive_group()
    g.add_argument('--dry-run', action='store_true', default=True, help='read only, print the plan (the default)')
    g.add_argument('--execute', action='store_true', help='run the cutover')
    ap.add_argument('--old-pid', type=int, required=True, help='the old front (its command line is checked)')
    ap.add_argument('--registry', default=LIVE['registry'])
    ap.add_argument('--review-port', type=int, default=LIVE['review_port'])
    ap.add_argument('--inspection-port', type=int, default=LIVE['inspection_port'])
    ap.add_argument('--sock-dir', default=LIVE['sock_dir'], help='the NEW socket directory (another than the old front\'s)')
    ap.add_argument('--state-dir', default=LIVE['state_dir'], help='node-local directory of the pages\' saved states')
    ap.add_argument('--lists-dir', default=LIVE['lists_dir'])
    ap.add_argument('--python', default=LIVE['python'])
    ap.add_argument('--tree', default=REPO_ROOT, help='the code tree the new front runs from (default: this one)')
    ap.add_argument('--front-log', help='the new front\'s log (default <state dir>/front_<UTC>.log)')
    ap.add_argument('--report', help='the report of --execute (JSON; default <state dir>/cutover_<UTC>.json)')
    ap.add_argument('--prebuild-timeout-s', type=float, default=4 * 3600.0)
    ap.add_argument('--mem-budget-gib', type=float)
    ap.add_argument('--mem-reserve-gib', type=float)
    ap.add_argument('--max-builds', type=int)
    ap.add_argument('--allow-failed', type=int, default=0,
                    help='pages that may fail to build before the switch is refused (a page that cannot be built: its 500 '
                         'error is served as in the old hub)')
    a = ap.parse_args(argv)
    ex = bool(a.execute)
    ports = [a.review_port, a.inspection_port]
    stamp = time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())
    front_log = a.front_log or os.path.join(a.state_dir, f'front_{stamp}.log')
    report_path = a.report or os.path.join(a.state_dir, f'cutover_{stamp}.json')
    rep = {'mode': 'execute' if ex else 'dry-run', 'started': _utc(), 'steps': []}
    env = dict(os.environ, **ENV)
    env['PYTHONPATH'] = a.tree
    opts = (['--state-dir', a.state_dir] + (['--mem-budget-gib', str(a.mem_budget_gib)] if a.mem_budget_gib else [])
            + (['--mem-reserve-gib', str(a.mem_reserve_gib)] if a.mem_reserve_gib else [])
            + (['--max-builds', str(a.max_builds)] if a.max_builds else []))
    pre_cmd = ['nice', '-n10', a.python, '-m', 'exopipe.phase3.lib.serve.two_port', 'prebuild', a.registry, '--sock-dir',
               a.sock_dir, '--timeout-s', str(a.prebuild_timeout_s)] + opts
    front_cmd = ['nice', '-n10', a.python, '-m', 'exopipe.phase3.lib.serve.two_port', 'serve', a.registry, '--review-port',
                 str(a.review_port), '--inspection-port', str(a.inspection_port), '--sock-dir', a.sock_dir, '--lists-dir',
                 a.lists_dir, '--wait-for-ports-s', '120'] + opts
    rep['prebuild_command'] = f'cd {a.tree} && ' + ' '.join(f'{k}={v}' for k, v in ENV.items()) + ' ' + ' '.join(pre_cmd)
    rep['front_command'] = f'cd {a.tree} && ' + ' '.join(f'{k}={v}' for k, v in ENV.items()) + ' ' + ' '.join(front_cmd)

    def step(name, ok, **info):
        rep['steps'].append(dict(info, step=name, ok=bool(ok), at=_utc()))
        log(f'{name}: {"OK" if ok else "REFUSED"} {json.dumps(info)[:600]}')
        return ok

    def finish(rc):
        rep['ended'] = _utc()
        rep['rc'] = rc
        text = json.dumps(rep, indent=1)
        print(text)
        if ex:
            os.makedirs(os.path.dirname(report_path), exist_ok=True)
            with open(report_path, 'w') as f:
                f.write(text)
        return rc

    # -- 0. preflight (both modes; read only) ---------------------------------------------------------------------------
    old, why = old_front(a.old_pid, ports)
    if not step('the old front', old is not None, pid=a.old_pid, why=why,
                backends=[{k: b[k] for k in ('pid', 'rss_mib') if k in b} for b in (old or {}).get('backends', [])]):
        return finish(2)
    rep['old_front'] = {k: old[k] for k in ('pid', 'ticks', 'cwd', 'rss_mib') if k in old}
    rep['old_front']['backends'] = old['backends']
    if os.path.realpath(a.sock_dir) == os.path.realpath(TP._opt(old['cmdline'], '--sock-dir') or a.sock_dir + '/x'):
        step('the new socket directory', False, why='it is the old front\'s socket directory: give another')
        return finish(2)
    tp = os.path.join(a.tree, 'exopipe', 'phase3', 'lib', 'serve', 'two_port.py')
    try:
        with open(tp) as f:
            src = f.read()
        has = 'HANDOFF_SOCK' in src and 'def prebuild(' in src
    except OSError:
        has = False
    if not step('the code tree', has, tree=a.tree, two_port=tp, md5=TP.md5_file(tp) if os.path.exists(tp) else None):
        return finish(2)
    try:
        reg = TP.load_registry(a.registry)
    except Exception as exc:                                  # noqa: BLE001
        step('the registry', False, why=f'{type(exc).__name__}: {exc}')
        return finish(2)
    pages = [e for e in reg.values() if e['kind'] == 'review']
    greenlit = [e['id'] for e in pages if e.get('greenlit')]
    lock = os.path.join(a.sock_dir, TP.SUPERVISOR_LOCK)
    busy = False
    if os.path.exists(lock):
        import fcntl
        fd = os.open(lock, os.O_RDWR)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            busy = True
        finally:
            os.close(fd)
    if not step('the new socket directory', not busy, sock_dir=a.sock_dir, exists=os.path.isdir(a.sock_dir),
                why='a front supervises it already' if busy else None):
        return finish(2)
    try:
        st = os.statvfs(a.state_dir if os.path.isdir(a.state_dir) else os.path.dirname(a.state_dir.rstrip('/')))
        free_gib = st.f_bavail * st.f_frsize / 2 ** 30
    except OSError as exc:
        free_gib = None
        step('the state directory', False, why=str(exc))
        return finish(2)
    need_gib = 0.25 * (len(pages) + len(greenlit))            # a saved listener: 0.15-0.24 GB (measured 2026-12-01)
    if not step('the state directory', free_gib > 4 * need_gib, state_dir=a.state_dir, free_gib=round(free_gib, 1),
                expected_gib=round(need_gib, 1)):
        return finish(2)
    step('the registry', True, review_pages=len(pages), greenlit=len(greenlit),
         memory={'available_mib': round(TP.mem_available_mib() or 0), 'cgroup_room_mib': TP.cgroup_headroom_mib(),
                 'old_hub_rss_mib': round(old.get('rss_mib', 0) + sum(b.get('rss_mib', 0) for b in old['backends']))})
    if not ex:
        rep['plan'] = [
            f'1. prebuild: {rep["prebuild_command"]}  (every review page built in the background on {a.sock_dir}, each '
            f'verified; ends leaving them serving)',
            '2. verify: GET /p/<page>/ of each built page on its backend\'s socket, per listener: 200',
            f'3. new front: (cd {a.tree} && setsid nohup env '
            + ' '.join(f'{k}={v}' for k, v in ENV.items()) + ' ' + ' '.join(front_cmd)
            + f' > {front_log} 2>&1 < /dev/null &)  (adopts the prebuilt backends; waits up to 120 s for the ports)',
            f'4. switch: SIGTERM to pid {a.old_pid} (command line checked again); the new front binds the ports when it ends; '
            f'GET /_status every 20 ms measures the gap',
            f'5. check: every built page on port {a.review_port} (and {a.inspection_port} when greenlit): 200; the old '
            f'front\'s backends {[b["pid"] for b in old["backends"]]} gone',
            f'rollback before 4: {a.python} -m exopipe.phase3.lib.serve.two_port stop-backends --sock-dir {a.sock_dir}',
            'rollback after 4 (new front not serving): bash /lustre/gh/main/phase3/serve/run_two_port.sh (the old front)']
        return finish(0)

    # -- 1. prebuild ------------------------------------------------------------------------------------------------------
    t0 = time.time()
    r = subprocess.run(pre_cmd, cwd=a.tree, env=env, stdout=subprocess.PIPE, stderr=sys.stderr, text=True)
    try:
        pre = json.loads(r.stdout)
    except ValueError:
        pre = {'pages': {}}
    states = {}
    for p, x in pre['pages'].items():
        states.setdefault(x['state'], []).append(p)
    failed = states.get('failed', [])
    other = {k: v for k, v in states.items() if k not in ('served', 'failed')}
    rep['prebuild'] = {'took_s': round(time.time() - t0, 1), 'rc': r.returncode, 'states': states,
                       'failed': {p: pre['pages'][p].get('error', '')[:500] for p in failed}}
    if not step('prebuild', not other and len(failed) <= a.allow_failed, served=len(states.get('served', [])),
                failed=failed, other=other):
        log(f'stopping here; the old front serves on. Stop the prebuilt backends: {a.python} -m '
            f'exopipe.phase3.lib.serve.two_port stop-backends --sock-dir {a.sock_dir}')
        return finish(3)

    # -- 2. verify --------------------------------------------------------------------------------------------------------
    bad = {}
    for p in states.get('served', []):
        x = pre['pages'][p]
        for lst in ['review'] + (['inspection'] if p in greenlit else []):
            try:
                s = TP._uds_request(x['socket'], 'GET', f'/p/{p}/', {TP.LISTENER_HEADER: lst}, timeout=600)[0]
            except Exception as exc:                          # noqa: BLE001
                s = f'{type(exc).__name__}: {exc}'
            if s != 200:
                bad[f'{p}:{lst}'] = s
    if not step('verify', not bad, not_200=bad):
        return finish(3)

    # -- 3. the new front -------------------------------------------------------------------------------------------------
    os.makedirs(os.path.dirname(front_log), exist_ok=True)
    with open(front_log, 'a') as lf:
        front = subprocess.Popen(front_cmd, cwd=a.tree, env=env, stdout=lf, stderr=subprocess.STDOUT,
                                 stdin=subprocess.DEVNULL, start_new_session=True)
    t_end = time.time() + 120
    adopted = False
    while time.time() < t_end and front.poll() is None:
        with open(front_log) as f:
            text = f.read()
        if 'adopted ' in text:
            adopted = True
            break
        time.sleep(0.2)
    rep['new_front'] = {'pid': front.pid, 'log': front_log}
    if not step('new front', adopted and front.poll() is None, pid=front.pid, log=front_log):
        if front.poll() is None:
            front.send_signal(signal.SIGTERM)
        return finish(4)

    # -- 4. the switch ----------------------------------------------------------------------------------------------------
    old2, why = old_front(a.old_pid, ports)
    if old2 is None or old2['ticks'] != old['ticks']:
        step('switch', False, why=why or 'the old pid is another process now')
        return finish(4)
    probe = GapProbe(a.review_port)
    time.sleep(1.0)
    t_sig = time.time()
    os.kill(a.old_pid, signal.SIGTERM)
    while time.time() - t_sig < 60 and TP.proc_start_ticks(a.old_pid) == old['ticks']:
        time.sleep(0.01)
    t_old_end = time.time()
    serving = False
    while time.time() - t_old_end < 60:
        if any(new for _t, s, new in probe.out[-5:] if s == 200):
            serving = True
            break
        time.sleep(0.05)
    time.sleep(2.0)
    gap = probe.stop()
    rep['switch'] = dict(gap, sigterm=_utc(t_sig), old_front_ended_s=round(t_old_end - t_sig, 3),
                         old_front_running=TP.proc_start_ticks(a.old_pid) == old['ticks'])
    if not step('switch', serving, **rep['switch']):
        log('THE NEW FRONT IS NOT SERVING: start the old front again: bash /lustre/gh/main/phase3/serve/run_two_port.sh')
        return finish(5)

    # -- 5. check every page again ----------------------------------------------------------------------------------------
    bad = {}
    for p in states.get('served', []):
        for port in [a.review_port] + ([a.inspection_port] if p in greenlit else []):
            try:
                s = http_get(port, f'/p/{p}/', timeout=120)[0]
            except Exception as exc:                          # noqa: BLE001
                s = f'{type(exc).__name__}: {exc}'
            if s != 200:
                bad[f'{p}:{port}'] = s
    left = [b['pid'] for b in old['backends'] if TP.proc_start_ticks(b['pid']) == b['ticks']]
    step('check', not bad and not left, pages=len(states.get('served', [])), not_200=bad, old_backends_running=left)
    return finish(0 if not bad and not left else 6)


if __name__ == '__main__':
    sys.exit(main())
