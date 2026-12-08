"""The first cutover of the review hub from the front of one backend per code tree (two_port at dcbd9dd, started by
run_two_port.sh) to the front of one backend per page, built in the background and swapped in when ready (two_port.Backends).

The old front cannot hand its listening sockets over (no SO_REUSEPORT, no handoff), so the new front binds the ports once the
old one has ended. Everything that takes time happens before, while the old front serves:

  1. PREBUILD: every review page of the registry is built in the background on a NEW socket directory (two_port prebuild:
     one backend per page, each verified - a GET of its main path answers 200 on each of its listeners - its state saved to
     the state directory); prebuild ends leaving the backends serving, routed by <new sock dir>/front_state.json. Its result
     must parse, its exit code be 0 or 1, and every review page of the registry (read again) have a state in it: served, or
     failed for at most --allow-failed pages.
  2. VERIFY: every built page's main path is asked again of its backend on each listener: 200.
  3. NEW FRONT: started (its own session, nohup) on the new socket directory with --wait-for-ports-s: it adopts the prebuilt
     backends at once and waits for the ports.
  4. SWITCH: the old front is sent SIGKILL (its exact pid, its start time and command line checked): its listening
     sockets close at once (on SIGTERM dcbd9dd's front calls shutdown() but not server_close() and stops its per-tree
     backends one after another, up to 10 s each, with the ports still bound). The new front binds the ports within 20 ms.
     A probe asks GET two_port.LIVE_PATH of the review port every 20 ms throughout and measures the gap: from the last
     answer of the old front (any HTTP answer: it does not know the path) to the first answer of the new one (200 with its
     marker). LIVE_PATH is the new front's own liveness, answered without asking a backend or reading a file; its /_status
     asks every backend's report (up to two_port.status_timeout_s) and is no liveness probe (review of 2026-12-08, item 5).
     Once the new front serves - the decision - the old front's backends (its children when checked just before) are
     stopped by their exact pids (SIGTERM, SIGKILL after 10 s).
  5. CHECK: every page served by the prebuild is asked of the new front on both ports (the inspection port for a greenlit
     page): 200; its /_status answers within the time its fan-out may take (two_port.status_timeout_s) with its role; the
     old front's backends are gone (their pids). A page that does not answer 200 ROLLS BACK (rc 6; the pages listed).

--dry-run (the default) reads only: the old front's process (/proc), the registry, the new socket directory, the state
directory, the node's memory; it prints every step's command and what it would check, and builds, starts and stops nothing.
--execute runs it. A step that fails before the switch stops it there: the old front untouched, the new front (when
started) and the prebuilt backends stopped (`two_port stop-backends --sock-dir <new>`), as they would hold memory beside
the old hub. From the switch on, the cutover is ROLLED BACK when the new front is not serving --switch-timeout-s after the
old front ended (rc 5), when a page does not answer 200 at the check (rc 6), and on any exception or SIGINT/SIGTERM/SIGHUP
of this script (rc 7; review of 2026-12-08, item 6): the new front and its backends are stopped, the old front's backends
too, and the old front is started again as it ran (its command line, directory, environment and niceness, read from /proc
before the switch; its output to the file its standard output was, else <state dir>/old_front_restart_<UTC>.log), then it
must answer on the review port. A rollback restarts the old code COLD: dcbd9dd's front cannot adopt running backends (its
Backends.get starts a backend of its own on the tree's socket, whose serve_backend removes the socket path and binds it
again), so keeping its backends alive through the switch would buy nothing - they are stopped, and its pages are built
again on their first request, as at any restart of the old hub. A rollback that is itself refused is reported (its step
'rollback' not ok) with the same rc. rc 8: the new front serves every page but an old backend could not be stopped (its
pid is listed; nothing rolled back). The report (JSON) goes to stdout, and with --execute to --report as well.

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
import traceback

from exopipe.phase3.lib.serve import register
from exopipe.phase3.lib.serve import two_port as TP

REPO_ROOT = TP.REPO_ROOT
PYTHON = '/opt/devel/pipeline/envs/py38_orca_nkosogor/bin/python3'      # run_two_port.sh's interpreter (--python)


class Interrupted(BaseException):
    """SIGTERM or SIGHUP to this script from the switch on: raised so that the cutover rolls back (item 6). A BaseException,
    as KeyboardInterrupt: the handlers of one request's failure (except Exception) do not take it."""


def _S():
    from exopipe.phase3.config import CFG
    return CFG.serve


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


def running(pid, ticks):
    """True while process ``pid`` is the one that started at ``ticks`` (a zombie is not running)."""
    return ticks is not None and TP.proc_start_ticks(pid) == ticks


def stop_pid(pid, ticks, wait_s=10.0):
    """Stop the process (pid, ticks) - its exact pid while it has that start time and a python command: SIGTERM, then SIGKILL
    after wait_s. True when it is not running after."""
    try:
        with open(f'/proc/{pid}/comm') as f:
            comm = f.read().strip()
    except OSError:
        return True
    if not running(pid, ticks) or not comm.startswith('python'):
        return not running(pid, ticks)
    for sig, wait in ((signal.SIGTERM, wait_s), (signal.SIGKILL, 5.0)):
        try:
            os.kill(pid, sig)
        except ProcessLookupError:
            return True
        t_end = time.time() + wait
        while time.time() < t_end and running(pid, ticks):
            time.sleep(0.05)
        if not running(pid, ticks):
            return True
    return False


def proc_environ(pid):
    """The environment of process ``pid`` ({name: value}), or None when it cannot be read."""
    try:
        with open(f'/proc/{pid}/environ', 'rb') as f:
            raw = f.read()
    except OSError:
        return None
    out = {}
    for x in raw.split(b'\0'):
        k, sep, v = x.decode(errors='replace').partition('=')
        if sep:
            out[k] = v
    return out


def proc_nice(pid):
    """The niceness of process ``pid`` (/proc/<pid>/stat field 19), 0 when it cannot be read."""
    try:
        with open(f'/proc/{pid}/stat') as f:
            st = f.read()
        return int(st[st.rindex(')') + 2:].split()[16])
    except (OSError, ValueError, IndexError):
        return 0


def proc_stdout(pid):
    """The regular file process ``pid`` writes its standard output to, or None (a pipe, a terminal, /dev/null)."""
    try:
        p = os.readlink(f'/proc/{pid}/fd/1')
    except OSError:
        return None
    return p if p.startswith('/') and not p.startswith('/dev/') and os.path.isfile(p) else None


def http_get(port, path, timeout=10.0, host='127.0.0.1'):
    c = http.client.HTTPConnection(host, port, timeout=timeout)
    try:
        c.request('GET', path)
        r = c.getresponse()
        return r.status, r.read()
    finally:
        c.close()


class GapProbe:
    """GET two_port.LIVE_PATH of the review port every ``gap`` s: each answer recorded (when, the status or the error, and
    whether the new front answered - 200 with its marker 'twoport_alive'; any other HTTP answer is the old front's, which does
    not know the path). The new front answers it alone - no backend asked - so a slow backend never delays it."""

    def __init__(self, port, gap=0.02):
        self.port, self.gap, self.out, self.halt = port, gap, [], threading.Event()
        self.t = threading.Thread(target=self.run, daemon=True)
        self.t.start()

    def run(self):
        while not self.halt.is_set():
            t = time.time()
            try:
                s, b = http_get(self.port, TP.LIVE_PATH, timeout=5.0)
                new = s == 200 and b'"twoport_alive"' in b
                self.out.append((t, s, new))
            except Exception as exc:                          # noqa: BLE001 - a failed request is what is measured
                self.out.append((t, f'{type(exc).__name__}', None))
            time.sleep(self.gap)

    def stop(self):
        self.halt.set()
        self.t.join(10)
        last_old = max((t for t, s, new in self.out if new is False), default=None)
        first_new = min((t for t, s, new in self.out if new), default=None)
        fails = [(t, s) for t, s, new in self.out if new is None]
        kinds = {}
        for _t, s in fails:
            kinds[str(s)] = kinds.get(str(s), 0) + 1
        return {'requests': len(self.out), 'failed': len(fails), 'failed_kinds': kinds,
                'last_old_answer': _utc(last_old) if last_old else None,
                'first_new_answer': _utc(first_new) if first_new else None,
                'gap_s': round(first_new - last_old, 3) if first_new and last_old else None}


def parse_args(argv=None):
    """The cutover's options. The registry, the ports and the new front's socket, state and lists directories default to the
    hub's, from the configuration (serve.TWO_PORT_DIR/TWO_PORT_REGISTRY, HUB_PORT, INSPECTION_HUB_PORT, register.hub_dirs) -
    the same source as register.server_argv: no directory of its own (review of 2026-12-08, item 7)."""
    S = _S()
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    g = ap.add_mutually_exclusive_group()
    g.add_argument('--dry-run', action='store_true', default=True, help='read only, print the plan (the default)')
    g.add_argument('--execute', action='store_true', help='run the cutover')
    ap.add_argument('--old-pid', type=int, required=True, help='the old front (its command line is checked)')
    ap.add_argument('--registry', default=os.path.join(S.TWO_PORT_DIR, S.TWO_PORT_REGISTRY))
    ap.add_argument('--review-port', type=int, default=int(S.HUB_PORT))
    ap.add_argument('--inspection-port', type=int, default=int(S.INSPECTION_HUB_PORT))
    ap.add_argument('--sock-dir', help='the NEW socket directory (another than the old front\'s; default register.hub_dirs: '
                                       '<runtime dir>/serve.TWO_PORT_SOCK_NAME)')
    ap.add_argument('--state-dir', help='node-local directory of the pages\' saved states (default serve.TWO_PORT_STATE_DIR '
                                        'for the hub\'s review port; required for another)')
    ap.add_argument('--lists-dir', help='default serve.LISTS_DIR for the hub\'s review port, none for another')
    ap.add_argument('--python', default=PYTHON)
    ap.add_argument('--tree', default=REPO_ROOT, help='the code tree the new front runs from (default: this one)')
    ap.add_argument('--front-log', help='the new front\'s log (default <state dir>/front_<UTC>.log)')
    ap.add_argument('--report', help='the report of --execute (JSON; default <state dir>/cutover_<UTC>.json)')
    ap.add_argument('--prebuild-timeout-s', type=float, default=4 * 3600.0)
    ap.add_argument('--mem-budget-gib', type=float)
    ap.add_argument('--mem-reserve-gib', type=float)
    ap.add_argument('--max-builds', type=int)
    ap.add_argument('--switch-timeout-s', type=float, default=60.0,
                    help='the new front must serve within this after the old front ended, else the switch is rolled back')
    ap.add_argument('--allow-failed', type=int, default=0,
                    help='pages that may fail to build before the switch is refused (a page that cannot be built: its 500 '
                         'error is served as in the old hub)')
    a = ap.parse_args(argv)
    d = register.hub_dirs(a.review_port)
    a.sock_dir = a.sock_dir or d['sock_dir']
    a.state_dir = a.state_dir or d['state_dir']
    a.lists_dir = a.lists_dir or d['lists_dir']
    if not a.state_dir:
        ap.error(f'--state-dir is required for a review port other than the hub\'s ({S.HUB_PORT})')
    return a


def commands(a):
    """(the prebuild's argv, the new front's argv, the environment both run with) of the options ``a``. The front's argv is
    register.server_argv's - the command run_two_port.sh must run after the cutover - with nice (serve.TWO_PORT_NICE) before
    it and the wait for the ports and the memory options after; the environment serve.TWO_PORT_SERVER_ENV."""
    S = _S()
    nice = ['nice', f'-n{int(S.TWO_PORT_NICE)}']
    mem = ((['--mem-budget-gib', str(a.mem_budget_gib)] if a.mem_budget_gib else [])
           + (['--mem-reserve-gib', str(a.mem_reserve_gib)] if a.mem_reserve_gib else [])
           + (['--max-builds', str(a.max_builds)] if a.max_builds else []))
    pre_cmd = nice + [a.python, '-m', 'exopipe.phase3.lib.serve.two_port', 'prebuild', a.registry, '--sock-dir', a.sock_dir,
                      '--timeout-s', str(a.prebuild_timeout_s), '--state-dir', a.state_dir] + mem
    front_cmd = nice + register.server_argv(a.registry, a.review_port, a.inspection_port, a.sock_dir, python=a.python,
                                            state_dir=a.state_dir, lists_dir=a.lists_dir) + ['--wait-for-ports-s', '120'] + mem
    env = dict(os.environ, **S.TWO_PORT_SERVER_ENV)
    env['PYTHONPATH'] = a.tree
    return pre_cmd, front_cmd, env


def main(argv=None):
    a = parse_args(argv)
    server_env = _S().TWO_PORT_SERVER_ENV
    ex = bool(a.execute)
    ports = [a.review_port, a.inspection_port]
    stamp = time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())
    front_log = a.front_log or os.path.join(a.state_dir, f'front_{stamp}.log')
    report_path = a.report or os.path.join(a.state_dir, f'cutover_{stamp}.json')
    rep = {'mode': 'execute' if ex else 'dry-run', 'started': _utc(), 'steps': []}
    pre_cmd, front_cmd, env = commands(a)
    rep['prebuild_command'] = f'cd {a.tree} && ' + ' '.join(f'{k}={v}' for k, v in server_env.items()) + ' ' + ' '.join(pre_cmd)
    rep['front_command'] = f'cd {a.tree} && ' + ' '.join(f'{k}={v}' for k, v in server_env.items()) + ' ' + ' '.join(front_cmd)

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
    restart = {'argv': list(old['cmdline']), 'cwd': old['cwd'], 'nice': proc_nice(a.old_pid), 'log': proc_stdout(a.old_pid)}
    rep['old_front']['restart'] = dict(restart, command=f'cd {old["cwd"]} && nice -n {restart["nice"]} '
                                                        + ' '.join(old['cmdline']), env='its environment, read at the switch')
    if os.path.realpath(a.sock_dir) == os.path.realpath(TP._opt(old['cmdline'], '--sock-dir') or a.sock_dir + '/x'):
        step('the new socket directory', False, why='it is the old front\'s socket directory: give another')
        return finish(2)
    tp = os.path.join(a.tree, 'exopipe', 'phase3', 'lib', 'serve', 'two_port.py')
    try:
        with open(tp) as f:
            src = f.read()
        has = 'HANDOFF_SOCK' in src and 'def prebuild(' in src and 'LIVE_PATH' in src    # the switch probe's path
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
            + ' '.join(f'{k}={v}' for k, v in server_env.items()) + ' ' + ' '.join(front_cmd)
            + f' > {front_log} 2>&1 < /dev/null &)  (adopts the prebuilt backends; waits up to 120 s for the ports)',
            f'4. switch: SIGKILL to pid {a.old_pid} (command line checked again; its listening sockets close at once); the '
            f'new front binds the ports when it ends; GET {TP.LIVE_PATH} every 20 ms measures the gap; once the new front '
            f'serves, the old front\'s backends {[b["pid"] for b in old["backends"]]} are stopped by their exact pids '
            f'(SIGTERM, SIGKILL after 10 s)',
            f'5. check: every built page on port {a.review_port} (and {a.inspection_port} when greenlit): 200; GET /_status '
            f'answers with the new front\'s role within {TP.status_timeout_s(len(pages)):.0f} s (its fan-out to '
            f'{len(pages)} backends); the old front\'s backends gone',
            f'rollback before 4 (automatic on a refusal): {a.python} -m exopipe.phase3.lib.serve.two_port stop-backends '
            f'--sock-dir {a.sock_dir} (the new front stopped first)',
            f'rollback from 4 on (automatic when the new front is not serving within {a.switch_timeout_s:.0f} s, when a page '
            f'does not answer 200 at the check, on any exception or signal of this script): the new front and its backends '
            f'stopped, the old front\'s backends too, and the old front started again COLD (its code cannot adopt running '
            f'backends: its pages are built on their first request): {rep["old_front"]["restart"]["command"]}']
        return finish(0)

    def stop_new(front=None):
        """Stop the new front (when started: SIGTERM to its exact pid, a child of this script) and then the backends of the
        new socket directory (two_port.stop_backends): what a refusal leaves would hold memory beside the old hub. Never
        raises: what it could not stop is reported with the command to run."""
        out, ok = {}, True
        try:
            if front is not None and front.poll() is None:
                front.send_signal(signal.SIGTERM)
                try:
                    front.wait(90)
                except subprocess.TimeoutExpired:
                    front.kill()
                    front.wait(10)
            if front is not None:
                out['new_front'] = {'pid': front.pid, 'rc': front.returncode}
        except Exception as exc:                              # noqa: BLE001 - reported; the backends are stopped still
            out['new_front'] = {'pid': getattr(front, 'pid', None), 'why': f'{type(exc).__name__}: {exc}'}
            ok = False
        try:
            out['stopped_backends'] = TP.stop_backends(a.sock_dir)
        except Exception as exc:                              # noqa: BLE001 - reported with the command to run
            out.update(why=f'{type(exc).__name__}: {exc}', command=f'{a.python} -m exopipe.phase3.lib.serve.two_port '
                                                                   f'stop-backends --sock-dir {a.sock_dir}')
            ok = False
        return step('stop the new front and backends', ok, **out)

    def refuse(rc, front=None):
        log('refused before the switch: the old front serves on, untouched; the new front and the prebuilt backends are '
            'stopped')
        stop_new(front)
        return finish(rc)

    def rollback(front, env_old, kids=()):
        """From the switch on, the new front does not serve (or a page fails, or this script failed): it and its backends are
        stopped, the old front's backends ``kids`` too, and the old front is started again as it ran - COLD: its code
        (dcbd9dd) cannot adopt running backends, so its pages are built again on their first request - and it must answer on
        the review port (any HTTP answer to LIVE_PATH: the old front does not know the path, its answer is its own). While
        the old front still runs (this script failed before its SIGKILL), it serves on: only the new front is stopped. Never
        raises: its step reports what it did."""
        try:
            stop_new(front)
            if running(a.old_pid, old['ticks']):
                return step('rollback', True, old_front='running, untouched (it was not ended): it serves on')
            stopped = {str(b['pid']): stop_pid(b['pid'], b['ticks']) for b in kids}
            logp = restart['log'] or os.path.join(a.state_dir, f'old_front_restart_{stamp}.log')
            nice = restart['nice']

            def renice():
                if nice > os.getpriority(os.PRIO_PROCESS, 0):
                    os.setpriority(os.PRIO_PROCESS, 0, nice)
            info = {'command': rep['old_front']['restart']['command'], 'log': logp, 'old_backends_stopped': stopped,
                    'cold': 'the old front starts its backends anew; its pages are built on their first request',
                    'env': 'the old front\'s' if env_old is not None else 'this script\'s (the old front\'s was not '
                                                                          'readable)'}
            try:
                with open(logp, 'a') as lf:
                    p = subprocess.Popen(restart['argv'], cwd=restart['cwd'], env=env_old if env_old is not None else env,
                                         stdout=lf, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                         start_new_session=True, preexec_fn=renice)
            except OSError as exc:
                return step('rollback', False, why=f'the old front could not be started: {exc}', **info)
            info['pid'] = p.pid
            t_end, ok = time.time() + 120, False
            while time.time() < t_end and p.poll() is None and not ok:
                try:
                    http_get(a.review_port, TP.LIVE_PATH, timeout=5.0)
                    ok = True                                 # an answer, whatever its status: the old front serves
                except Exception:                             # noqa: BLE001 - not serving yet
                    time.sleep(0.5)
            info['exited'] = p.poll()
            return step('rollback', ok, **info)
        except Exception as exc:                              # noqa: BLE001 - reported; the rc says rolled back or not
            return step('rollback', False, why=f'{type(exc).__name__}: {exc}', traceback=traceback.format_exc()[-2000:])

    # -- 1. prebuild ------------------------------------------------------------------------------------------------------
    t0 = time.time()
    r = subprocess.run(pre_cmd, cwd=a.tree, env=env, stdout=subprocess.PIPE, stderr=sys.stderr, text=True)
    why = None
    try:
        pre = json.loads(r.stdout)
        if not isinstance(pre, dict) or not isinstance(pre.get('pages'), dict):
            raise ValueError('no "pages" object')
    except ValueError as exc:
        pre, why = {'pages': {}}, f'its result is not the prebuild\'s JSON ({exc}): {r.stdout[-300:]!r}'
    try:
        now_pages = [e['id'] for e in TP.load_registry(a.registry).values() if e['kind'] == 'review']
    except Exception as exc:                                  # noqa: BLE001
        now_pages, why = [], why or f'the registry cannot be read again: {type(exc).__name__}: {exc}'
    states = {}
    for p, x in pre['pages'].items():
        states.setdefault(x.get('state', '?'), []).append(p)
    failed = states.get('failed', [])
    other = {k: v for k, v in states.items() if k not in ('served', 'failed')}
    missing = [p for p in now_pages if p not in pre['pages']]
    if why is None and r.returncode not in (0, 1):
        why = f'it exited with {r.returncode}'
    rep['prebuild'] = {'took_s': round(time.time() - t0, 1), 'rc': r.returncode, 'states': states,
                       'failed': {p: (pre['pages'][p].get('error') or '')[:500] for p in failed}}
    if not step('prebuild', why is None and not missing and not other and len(failed) <= a.allow_failed,
                why=why, rc=r.returncode, served=len(states.get('served', [])), failed=failed, other=other,
                registry_pages_without_state=missing):
        return refuse(3)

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
        return refuse(3)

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
        return refuse(4, front)

    # -- 4. the switch ----------------------------------------------------------------------------------------------------
    # From here on any exception, SIGINT, SIGTERM or SIGHUP of this script rolls back (item 6): the old front may be gone.
    old2, why = old_front(a.old_pid, ports)
    gone = old2 is None or old2['ticks'] != old['ticks']
    if gone and running(a.old_pid, old['ticks']):             # the same process, but no longer a front of these ports
        step('switch', False, why=why)
        return refuse(4, front)
    kids = [b for b in (old2 or old)['backends']]
    env_old = None if gone else proc_environ(a.old_pid)

    rolling = []                                              # set once a rollback runs: a signal then does not stop it

    def interrupted(signum, _frame):
        if rolling:
            log(f'signal {signal.Signals(signum).name} ignored: the rollback runs')
            return
        raise Interrupted(f'signal {signal.Signals(signum).name}')
    handlers = {sg: signal.signal(sg, interrupted) for sg in (signal.SIGTERM, signal.SIGHUP)}
    probe = None
    try:
        probe = GapProbe(a.review_port)
        time.sleep(1.0)
        t_sig = time.time()
        if gone:
            log('the old front ended by itself before the switch; the new front takes the ports')
        else:
            os.kill(a.old_pid, signal.SIGKILL)                # its listening sockets close at once
        while time.time() - t_sig < 60 and running(a.old_pid, old['ticks']):
            time.sleep(0.01)
        t_old_end = time.time()
        serving = False
        while time.time() - t_old_end < a.switch_timeout_s:
            if any(new for _t, s, new in probe.out[-5:] if s == 200):
                serving = True
                break
            time.sleep(0.05)
        time.sleep(2.0)
        gap = probe.stop()
        rep['switch'] = dict(gap, signal=None if gone else 'SIGKILL', sent=_utc(t_sig),
                             old_front_ended_s=round(t_old_end - t_sig, 3),
                             old_front_running=running(a.old_pid, old['ticks']))
        if not step('switch', serving, **rep['switch']):
            log('THE NEW FRONT IS NOT SERVING: rolling back (the new front and its backends stopped, the old front started '
                'again, cold)')
            rolling.append(5)
            rollback(front, env_old, kids)
            return finish(5)
        # the decision is made: the new front serves - only now the old front's backends are stopped (item 6c)
        stopped = {}

        def stop_kid(b):
            stopped[b['pid']] = stop_pid(b['pid'], b['ticks'])
        ts = [threading.Thread(target=stop_kid, args=(b,), daemon=True) for b in kids]
        for t in ts:
            t.start()

        # -- 5. check every page again ------------------------------------------------------------------------------------
        bad = {}
        for p in states.get('served', []):
            for port in [a.review_port] + ([a.inspection_port] if p in greenlit else []):
                try:
                    s = http_get(port, f'/p/{p}/', timeout=120)[0]
                except Exception as exc:                      # noqa: BLE001
                    s = f'{type(exc).__name__}: {exc}'
                if s != 200:
                    bad[f'{p}:{port}'] = s
        st_timeout = TP.status_timeout_s(len(states.get('served', [])))
        try:
            s, b = http_get(a.review_port, '/_status', timeout=st_timeout)
            role = json.loads(b).get('role') if s == 200 else None
        except Exception as exc:                              # noqa: BLE001
            s, role = f'{type(exc).__name__}: {exc}', None
        for t in ts:
            t.join(20)
        rep['switch']['old_backends_stopped'] = {str(k): v for k, v in stopped.items()}
        left = [b['pid'] for b in kids if running(b['pid'], b['ticks'])]
        status = {'status': s, 'role': role, 'timeout_s': st_timeout}
        if bad or not role:
            step('check', False, pages=len(states.get('served', [])), not_200=bad, failing_pages=sorted(bad),
                 front_status=status, old_backends_running=left)
            log(f'PAGES FAIL ON THE NEW FRONT ({sorted(bad) or "its /_status"}): rolling back (the new front and its '
                f'backends stopped, the old front started again, cold)')
            rolling.append(6)
            rollback(front, env_old, kids)
            return finish(6)
        step('check', not left, pages=len(states.get('served', [])), not_200=bad, front_status=status,
             old_backends_running=left, why=f'old backends still running: stop them by pid {left}' if left else None)
        return finish(0 if not left else 8)
    except (Exception, KeyboardInterrupt, Interrupted) as exc:   # noqa: BLE001 - any failure from the switch on rolls back
        if rolling:                                           # the rollback itself failed: reported by its step
            raise
        rolling.append(7)
        step('after the switch', False, why=f'{type(exc).__name__}: {exc}', traceback=traceback.format_exc()[-3000:])
        log(f'THE CUTOVER FAILED AFTER THE SWITCH BEGAN ({type(exc).__name__}: {exc}): rolling back')
        if probe is not None:
            probe.halt.set()
        rollback(front, env_old, kids)
        return finish(7)
    finally:
        for sg, h in handlers.items():
            signal.signal(sg, h)


if __name__ == '__main__':
    sys.exit(main())
