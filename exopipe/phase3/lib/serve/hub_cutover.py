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
     page): 200; LIVE_PATH answers with its role (not /_status: it asks every backend and reads the registry on Lustre, and
     a stall there is no failure of the front); the old front's backends are gone (their pids). What fails is asked again,
     up to --check-attempts attempts --check-retry-s apart (3, 60 s); a page that still does not answer 200 ROLLS BACK (rc
     6; the pages listed) - one transient non-200 does not (review of 2026-12-08, second round, item 2). The pages are asked
     --check-workers at once (serve.TWO_PORT_CUTOVER_CHECK_WORKERS, 8), each within --page-timeout-s (the verify's too:
     serve.TWO_PORT_CUTOVER_PAGE_TIMEOUT_S, 120 s), and the whole check, retries included, ends within --check-deadline-s
     (serve.TWO_PORT_CUTOVER_CHECK_DEADLINE_S, 600 s): a check that misses it ROLLS BACK (rc 6) - a stalled new front never
     leaves the pages unserved for longer (third round, should-fix 1).

--dry-run (the default) reads only: the old front's process (/proc), the registry, the new socket directory (it must lie
on node-local persistent storage - not under /run/user, removed at the user's last logout, not a tmpfs, Lustre or
another network filesystem - and be this user's: sock_dir_check; --execute creates it, mode 0700), the lock directory
(--lock-dir: it must exist and be the old front's, where every legacy label writer locks; it is given to the new front
explicitly, $TWO_PORT_LOCK_DIR in its command, never taken from the operator's environment - review of 2026-12-08, third
round), the state directory, the node's memory; it prints every step's command and what it would check, and builds,
starts and stops nothing. --execute runs it, every line of its log also written to --log (a hung-up terminal loses none;
a write to it that fails never stops the cutover). A step that fails before the switch stops it there: the old front
untouched, the new front (when started) and the prebuilt backends stopped (`two_port stop-backends --sock-dir <new>`),
as they would hold memory beside the old hub; so does any exception or SIGINT/SIGTERM/SIGHUP of this script before the
switch (rc 9; the prebuild under way is sent SIGINT first, so its supervisor records every backend it started). From the
switch on, the cutover is ROLLED BACK when the new front is not serving --switch-timeout-s after the old front ended (rc
5), when a page still does not answer 200 at the check or the check misses its deadline (rc 6), and on any exception or
SIGINT/SIGTERM/SIGHUP of this script (rc 7; review of 2026-12-08, item 6): the new front and its backends are stopped,
the old front's backends too, and the old front is started again as it ran (its command line, directory, environment and
niceness, read from /proc before the switch; its output to the file its standard output was, else <state
dir>/old_front_restart_<UTC>.log), then it must answer on the review port. A second signal, and any signal while a
refusal or rollback runs, is ignored: neither is ever left half done (second round, must-fix 1). An old front still
running ROLLBACK_OLD_WAIT_S after the switch gave up on it (its SIGKILL sent; uninterruptible, D state) is reported so -
the rollback not ok, nothing started over its ports. A signal that arrives while a process is started and recorded, or
while the old front is sent its SIGKILL and that is recorded, takes effect once that step is done; from the check's
outcome on, a signal is ignored; a SIGHUP ignored when the script started (nohup) stays ignored (third round, nits a,
b). The rollback starts the old front as soon as its ports are free: the new front stopped, the old front's backends
stopped, the old front started, then the new backends stopped (it needs nothing they hold); it is confirmed serving only
when its own pid listens on both ports and the review port answers LIVE_PATH (nits c, d). A rollback restarts the old
code COLD: dcbd9dd's front cannot adopt running backends (its Backends.get starts a backend of its own on the tree's
socket, whose serve_backend removes the socket path and binds it again), so keeping its backends alive through the
switch would buy nothing - they are stopped, and its pages are built again on their first request, as at any restart of
the old hub. A rollback that fails - neither front confirmed serving - is rc 10, its report's 'hub_down' naming what
still runs and which processes hold the ports, and the last line of the log and of stderr says HUB DOWN (third round,
must-fix). rc 8: the new front serves every page but an old backend could not be stopped (its pid is listed; nothing
rolled back). The report (JSON) goes to --report (with --execute) and then to stdout; it is written after the refusal or
rollback, outside it: a report that cannot be written never rolls back a cutover.

After the cutover, run_two_port.sh must start the new front the same way (the command printed under 'front_command'): a later
restart is then a second front started on the same socket directory and ports - it takes the listening sockets over and the
running front ends (two_port._Handoff): no refused or reset connection, no page rebuilt."""
import argparse
import contextlib
import http.client
import json
import os
import shlex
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


OLD_END_S = 60.0              # s the switch waits for the old front to end after its SIGKILL
ROLLBACK_OLD_WAIT_S = 30.0    # s more a rollback waits for an old front still running after its SIGKILL (in D state)
ROLLBACK_SERVE_S = 120.0      # s the old front started again by a rollback has to listen on the hub's ports and answer,
#                               counted once the new backends are stopped (stuck in a Lustre stall, that may take minutes)
ROLLBACK_PAGE_PROBE_S = 30.0  # s one page may take to answer the old front confirmed serving again (recorded; never fails it)
# variables named like secrets: left out of the printed command to start the old front (restart_command)
SECRET_NAME_PARTS = ('TOKEN', 'SECRET', 'PASSW', 'API_KEY', 'APIKEY', 'CREDENTIAL', 'PRIVATE_KEY')
RC_HUB_DOWN = 10              # the rollback failed: neither front is confirmed serving (the report's 'hub_down')
# filesystems that are no node-local persistent storage for the hub's socket directory (sock_dir_check)
NOT_LOCAL_PERSISTENT = ('tmpfs', 'ramfs', 'lustre', 'nfs', 'nfs4', 'cifs', 'smb3', 'smbfs', 'gpfs', 'beegfs', 'ceph',
                        'cephfs', 'glusterfs', 'fuse.glusterfs', 'fuse.sshfs', 'panfs', 'afs')
_LOG = {'path': None}         # the cutover's own log (--log, with --execute): every line goes there as well as to stderr


class Interrupted(BaseException):
    """SIGINT, SIGTERM or SIGHUP to this script (--execute): raised once - before the switch the cutover is refused, from the
    switch on it is rolled back; a second signal, and any signal while a refusal or rollback runs, is ignored (review of
    2026-12-08, item 6; second round, must-fix 1). A BaseException, as KeyboardInterrupt: the handlers of one request's
    failure (except Exception) do not take it."""


def _S():
    from exopipe.phase3.config import CFG
    return CFG.serve


def _utc(t=None):
    return time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime(time.time() if t is None else t))


def _quiet(fd):
    """Point file descriptor ``fd`` (1, 2) at /dev/null: its terminal hung up (ssh: EIO) or its reader is gone (EPIPE), and
    every later write - and the interpreter's flush at its exit, which would make the exit status 120 - would fail."""
    try:
        n = os.open(os.devnull, os.O_WRONLY)
        try:
            os.dup2(n, fd)
        finally:
            os.close(n)
    except OSError:
        pass


def log(msg):
    """One line to the cutover's log file (_LOG, with --execute) and to stderr. Never raises (review of 2026-12-08, second
    round, must-fix 1: after an ssh hangup a write to stderr raised OSError, errno 5, and a rollback under way stopped
    half done): stderr is then pointed at /dev/null, and the line reaches the log file - else syslog."""
    line = f'{_utc()} hub_cutover: {msg}'
    filed = False
    if _LOG['path']:
        try:
            with open(_LOG['path'], 'a') as f:
                f.write(line + '\n')
            filed = True
        except Exception:                                     # noqa: BLE001 - stderr and syslog remain
            pass
    try:
        print(line, file=sys.stderr, flush=True)
    except (OSError, ValueError):
        _quiet(2)
        if not filed:
            try:
                import syslog
                syslog.syslog(syslog.LOG_WARNING, line[:2000])
            except Exception:                                 # noqa: BLE001 - nowhere left to write it
                pass
    except Exception:                                         # noqa: BLE001 - a line logged by the signal handler while
        pass                                                  # another is printed: "reentrant call" (RuntimeError)


def fs_type(path):
    """(the type of the filesystem ``path`` lies on, its mount point) - the longest mount point of /proc/self/mounts that holds
    its real path, the last one mounted there - or (None, None)."""
    real = os.path.realpath(path)
    best = (None, None)
    try:
        with open('/proc/self/mounts') as f:
            for line in f:
                x = line.split()
                if len(x) < 3:
                    continue
                mp = x[1].replace('\\040', ' ').replace('\\011', '\t').replace('\\012', '\n').replace('\\134', '\\')
                if (real == mp or real.startswith(mp.rstrip('/') + '/')) and (best[1] is None or len(mp) >= len(best[1])):
                    best = (x[2], mp)
    except OSError:
        pass
    return best


def sock_dir_check(sock_dir):
    """(why the directory ``sock_dir`` cannot hold the hub's sockets, its supervisor lock and its registry snapshot, or None;
    what was found). It must lie on node-local PERSISTENT storage - not under /run/user (removed at the user's last logout
    unless the user lingers: every socket of a running hub would go with it), not on a tmpfs, Lustre or another network
    filesystem - and be, or be creatable as, a directory of this user (review of 2026-12-08, second round, item 6)."""
    real = os.path.realpath(sock_dir)
    fs, mp = fs_type(real)
    info = {'real_path': real, 'fs_type': fs, 'mount': mp, 'exists': os.path.isdir(real)}
    if real == '/run/user' or real.startswith('/run/user/'):
        return 'it lies under /run/user, removed at the user\'s last logout (unless the user lingers)', info
    if fs is None:
        return 'its filesystem is not found in /proc/self/mounts', info
    if fs in NOT_LOCAL_PERSISTENT:
        return f'it lies on {fs} ({mp}): not node-local persistent storage', info
    if os.path.lexists(real) and not os.path.isdir(real):
        return 'it is not a directory', info
    if info['exists'] and os.stat(real).st_uid != os.geteuid():
        return f'it belongs to uid {os.stat(real).st_uid}, not to this user ({os.geteuid()})', info
    d = real
    while not os.path.isdir(d):
        d = os.path.dirname(d)
    if not os.access(d, os.W_OK | os.X_OK):
        return f'{d} is not writable by this user', info
    info['create'] = not info['exists']
    return None, info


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


def kill_old(pid):
    """The switch: SIGKILL to the old front - its listening sockets close at once."""
    os.kill(pid, signal.SIGKILL)


def proc_state(pid):
    """The state letter of process ``pid`` (/proc/<pid>/stat field 3: R, S, D - uninterruptible, waiting on a filesystem -,
    Z ...), or None."""
    try:
        with open(f'/proc/{pid}/stat') as f:
            st = f.read()
        return st[st.rindex(')') + 2:].split()[0]
    except (OSError, ValueError, IndexError):
        return None


def shell_word(s):
    """``s`` as one bash word on one line, so a printed command can be pasted (and the HUB DOWN line stays one line):
    shlex quoting, or $'...' with escapes when ``s`` holds a control character such as a newline."""
    if not any(ord(c) < 32 or ord(c) == 127 for c in s):
        return shlex.quote(s)
    esc = {'\\': '\\\\', "'": "\\'", '\n': '\\n', '\t': '\\t'}
    return "$'" + ''.join(esc.get(c) or (f'\\x{ord(c):02x}' if ord(c) < 32 or ord(c) == 127 else c) for c in s) + "'"


def restart_command(cwd, nice_inc, argv, env, log_path):
    """(The command that starts the old front again from an ssh session as a rollback does - in ``cwd``, with its
    environment ``env`` alone, its niceness, detached: its own session, SIGHUP ignored, stdin /dev/null, its output appended
    to ``log_path`` - on one line, shell-quoted; the names of the variables left out of it because they are named like
    secrets (SECRET_NAME_PARTS)) (review of 2026-12-08, fourth round)."""
    hidden = sorted(k for k in env if any(x in k.upper() for x in SECRET_NAME_PARTS))
    words = (['env', '-i'] + [shell_word(f'{k}={v}') for k, v in env.items() if k not in hidden]
             + ['nice', '-n', str(nice_inc)] + [shell_word(x) for x in argv])
    return (f'cd {shell_word(cwd)} && setsid nohup {" ".join(words)} >> {shell_word(log_path)} 2>&1 < /dev/null &',
            hidden)


def listening_inodes(port):
    """The inodes of the TCP sockets listening on ``port`` (/proc/net/tcp and tcp6: state 0A), as strings."""
    out = set()
    for f in ('/proc/net/tcp', '/proc/net/tcp6'):
        try:
            with open(f) as fh:
                for line in list(fh)[1:]:
                    x = line.split()
                    if len(x) > 9 and x[3] == '0A' and int(x[1].rsplit(':', 1)[1], 16) == int(port):
                        out.add(x[9])
        except (OSError, ValueError, IndexError):
            continue
    return out


def _socket_inodes(pid):
    """The inodes of the sockets process ``pid`` holds open (its /proc/<pid>/fd links 'socket:[N]'); empty when unreadable."""
    out = set()
    try:
        fds = os.listdir(f'/proc/{pid}/fd')
    except OSError:
        return out
    for fd in fds:
        try:
            x = os.readlink(f'/proc/{pid}/fd/{fd}')
        except OSError:
            continue
        if x.startswith('socket:['):
            out.add(x[8:-1])
    return out


def holds_port(pid, port):
    """True when process ``pid`` holds a socket listening on TCP ``port`` - the listener is its own, not another process's."""
    ino = listening_inodes(port)
    return bool(ino and ino & _socket_inodes(pid))


def port_holders(port):
    """The pids of this user's processes that hold a socket listening on TCP ``port`` (what the hub's ports are held by)."""
    ino = listening_inodes(port)
    out = []
    for d in os.listdir('/proc') if ino else []:
        if d.isdigit() and ino & _socket_inodes(int(d)):
            out.append(int(d))
    return out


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


def ask_pages(targets, deadline, workers, page_timeout):
    """GET /p/<page>/ of every (page, port) of ``targets``, ``workers`` at once, each within ``page_timeout`` s and none past
    ``deadline`` (epoch s): ({'page:port': its status, or the error}, the most asked at once, True when the deadline left
    some unanswered - 'no answer by the deadline'). Its threads are daemons that never take a signal of the cutover (the
    review of 2026-12-08, third round, should-fix 1: one page at a time, 120 s each, 3 attempts could leave the pages
    unserved for hours behind a stalled front)."""
    res, lock, todo, flight = {}, threading.Lock(), list(targets), [0, 0]     # flight: asked now, the most at once

    def work():
        _no_signals()
        while True:
            with lock:
                if not todo or time.time() >= deadline:
                    return
                pg, port = todo.pop(0)
                flight[0] += 1
                flight[1] = max(flight[1], flight[0])
            try:
                st = http_get(port, f'/p/{pg}/', timeout=max(0.1, min(page_timeout, deadline - time.time())))[0]
            except Exception as exc:                          # noqa: BLE001 - a failed request is what is recorded
                st = f'{type(exc).__name__}: {exc}'
            with lock:
                flight[0] -= 1
                res[f'{pg}:{port}'] = st
    ts = [threading.Thread(target=work, daemon=True) for _ in range(max(1, min(int(workers), len(targets))))]
    for t in ts:
        t.start()
    for t in ts:
        t.join(max(0.0, deadline - time.time()) + 1.0)
    with lock:
        out = dict(res)
        late = [f'{pg}:{port}' for pg, port in targets if f'{pg}:{port}' not in out]
        out.update({k: 'no answer by the deadline' for k in late})
        return out, flight[1], bool(late)


def _no_signals():
    """A helper thread of the cutover blocks its signals: they reach the main thread only, whose handler (main) decides."""
    try:
        signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGINT, signal.SIGTERM, signal.SIGHUP})
    except (AttributeError, ValueError, OSError):
        pass


class GapProbe:
    """GET two_port.LIVE_PATH of the review port every ``gap`` s: each answer recorded (when, the status or the error, and
    whether the new front answered - 200 with its marker 'twoport_alive'; any other HTTP answer is the old front's, which does
    not know the path). The new front answers it alone - no backend asked - so a slow backend never delays it."""

    def __init__(self, port, gap=0.02):
        self.port, self.gap, self.out, self.halt = port, gap, [], threading.Event()
        self.t = threading.Thread(target=self.run, daemon=True)
        self.t.start()

    def run(self):
        _no_signals()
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
    ap.add_argument('--lock-dir', default=TP.LOCK_DIR,
                    help='the label and page-index lock directory of the new front, given to it explicitly '
                         f'(${TP.LOCK_DIR_ENV}); it must exist and be the old front\'s (default two_port.lock_dir(): '
                         '<$XDG_RUNTIME_DIR, else /run/user/<uid>>/two_port_locks, where every legacy label writer locks)')
    ap.add_argument('--python', default=PYTHON)
    ap.add_argument('--tree', default=REPO_ROOT, help='the code tree the new front runs from (default: this one)')
    ap.add_argument('--front-log', help='the new front\'s log (default <state dir>/front_<UTC>.log)')
    ap.add_argument('--report', help='the report of --execute (JSON; default <state dir>/cutover_<UTC>.json)')
    ap.add_argument('--log', help='the log of --execute (default <state dir>/cutover_<UTC>.log): every line also goes there - '
                                  'a hung-up terminal loses none')
    ap.add_argument('--prebuild-timeout-s', type=float, default=4 * 3600.0)
    ap.add_argument('--mem-budget-gib', type=float)
    ap.add_argument('--mem-reserve-gib', type=float)
    ap.add_argument('--max-builds', type=int)
    ap.add_argument('--switch-timeout-s', type=float, default=60.0,
                    help='the new front must serve within this after the old front ended, else the switch is rolled back')
    ap.add_argument('--check-attempts', type=int, default=3,
                    help='a page (or the new front\'s liveness) that does not answer 200 at the check after the switch is '
                         'asked again, up to this many attempts in all, before the cutover is rolled back')
    ap.add_argument('--check-retry-s', type=float, default=60.0, help='s between the attempts of the check')
    ap.add_argument('--check-workers', type=int, default=int(S.TWO_PORT_CUTOVER_CHECK_WORKERS),
                    help='pages asked at once at the check (default serve.TWO_PORT_CUTOVER_CHECK_WORKERS)')
    ap.add_argument('--check-deadline-s', type=float, default=float(S.TWO_PORT_CUTOVER_CHECK_DEADLINE_S),
                    help='the check ends within this, its retries included, else the cutover is rolled back (default '
                         'serve.TWO_PORT_CUTOVER_CHECK_DEADLINE_S)')
    ap.add_argument('--page-timeout-s', type=float, default=float(S.TWO_PORT_CUTOVER_PAGE_TIMEOUT_S),
                    help='s one page may take to answer at the verify and at the check (default '
                         'serve.TWO_PORT_CUTOVER_PAGE_TIMEOUT_S)')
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
    it and the wait for the ports and the memory options after; the environment serve.TWO_PORT_SERVER_ENV and the lock
    directory ($TWO_PORT_LOCK_DIR = --lock-dir), given explicitly: it never depends on the operator's environment (review of
    2026-12-08, third round, should-fix 2)."""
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
    env[TP.LOCK_DIR_ENV] = a.lock_dir
    env['PYTHONPATH'] = a.tree
    return pre_cmd, front_cmd, env


def main(argv=None):
    a = parse_args(argv)
    server_env = dict(_S().TWO_PORT_SERVER_ENV, **{TP.LOCK_DIR_ENV: a.lock_dir})   # as the commands run (commands())
    ex = bool(a.execute)
    ports = [a.review_port, a.inspection_port]
    stamp = time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())
    front_log = a.front_log or os.path.join(a.state_dir, f'front_{stamp}.log')
    report_path = a.report or os.path.join(a.state_dir, f'cutover_{stamp}.json')
    log_path = a.log or os.path.join(a.state_dir, f'cutover_{stamp}.log')
    rep = {'mode': 'execute' if ex else 'dry-run', 'started': _utc(), 'steps': []}
    if ex:
        rep['log'] = log_path
    pre_cmd, front_cmd, env = commands(a)
    rep['prebuild_command'] = f'cd {a.tree} && ' + ' '.join(f'{k}={v}' for k, v in server_env.items()) + ' ' + ' '.join(pre_cmd)
    rep['front_command'] = f'cd {a.tree} && ' + ' '.join(f'{k}={v}' for k, v in server_env.items()) + ' ' + ' '.join(front_cmd)

    def step(name, ok, **info):
        rep['steps'].append(dict(info, step=name, ok=bool(ok), at=_utc()))
        log(f'{name}: {"OK" if ok else "REFUSED"} {json.dumps(info, default=str)[:600]}')
        return ok

    def finish(rc):
        """The report - to --report first (--execute), then to stdout. Never raises: a report that cannot be written is
        logged; a stdout whose reader is gone or whose terminal hung up is pointed at /dev/null (the report is in the file)."""
        rep['ended'] = _utc()
        rep['rc'] = rc
        text = json.dumps(rep, indent=1, default=str)
        if ex:
            try:
                os.makedirs(os.path.dirname(report_path) or '.', exist_ok=True)
                with open(report_path, 'w') as f:
                    f.write(text)
            except OSError as exc:
                log(f'the report {report_path} could not be written: {exc}')
        try:
            print(text, flush=True)
        except (OSError, ValueError):
            _quiet(1)
            log(f'the report could not be printed (stdout closed); it is in {report_path if ex else "no file (a dry run)"}')
        return rc

    # -- 0. preflight (both modes; read only) ---------------------------------------------------------------------------
    old, why = old_front(a.old_pid, ports)
    if not step('the old front', old is not None, pid=a.old_pid, why=why,
                backends=[{k: b[k] for k in ('pid', 'rss_mib') if k in b} for b in (old or {}).get('backends', [])]):
        return finish(2)
    rep['old_front'] = {k: old[k] for k in ('pid', 'ticks', 'cwd', 'rss_mib') if k in old}
    rep['old_front']['backends'] = old['backends']
    restart = {'argv': list(old['cmdline']), 'cwd': old['cwd'], 'nice': proc_nice(a.old_pid),
               'log': proc_stdout(a.old_pid) or os.path.join(a.state_dir, f'old_front_restart_{stamp}.log')}
    restart['nice_inc'] = max(0, restart['nice'] - os.getpriority(os.PRIO_PROCESS, 0))   # nice -n adds to this script's
    env_pre = proc_environ(a.old_pid)                         # its environment (read again at the switch, for the restart)
    cmd, hidden = restart_command(old['cwd'], restart['nice_inc'], old['cmdline'], env if env_pre is None else env_pre,
                                  restart['log'])
    rep['old_front']['restart'] = dict(restart, command=cmd, env='its environment, read at the switch',
                                       env_not_printed=hidden)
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
    sock_why, sock_info = sock_dir_check(a.sock_dir)
    lock = os.path.join(a.sock_dir, TP.SUPERVISOR_LOCK)
    busy = False
    if sock_why is None and os.path.exists(lock):
        import fcntl
        fd = os.open(lock, os.O_RDWR)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            busy = True
        finally:
            os.close(fd)
    if not step('the new socket directory', not busy and sock_why is None, sock_dir=a.sock_dir, **sock_info,
                why='a front supervises it already' if busy else sock_why):
        return finish(2)
    # the lock directory: the new front's, given to it explicitly, must exist and be the old front's - where every legacy
    # label writer locks (its code, dcbd9dd: <$XDG_RUNTIME_DIR, else /tmp>/two_port_locks; newer code: $TWO_PORT_LOCK_DIR)
    # (review of 2026-12-08, third round, should-fix 2)
    env_lock = env_pre
    old_lock = None if env_lock is None else (env_lock.get(TP.LOCK_DIR_ENV) or os.path.join(
        env_lock.get('XDG_RUNTIME_DIR') or '/tmp', 'two_port_locks'))
    lock_why = None
    if not os.path.isdir(a.lock_dir):
        lock_why = ('it does not exist: no legacy label writer locks there - the wrong directory, or /run/user/<uid> removed '
                    'at the user\'s last logout (the hub host keeps it with loginctl enable-linger)')
    elif old_lock is not None and os.path.realpath(old_lock) != os.path.realpath(a.lock_dir):
        lock_why = f'the old front locks its labels in {old_lock}: give --lock-dir {old_lock}'
    if not step('the lock directory', lock_why is None, lock_dir=a.lock_dir, old_front_lock_dir=old_lock, why=lock_why):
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
            f'1. prebuild: {rep["prebuild_command"]}  (the socket directory {a.sock_dir} created first, mode 0700, when it '
            f'does not exist; every review page built in the background there, each verified; ends leaving them serving)',
            '2. verify: GET /p/<page>/ of each built page on its backend\'s socket, per listener: 200',
            f'3. new front: (cd {a.tree} && setsid nohup env '
            + ' '.join(f'{k}={v}' for k, v in server_env.items()) + ' ' + ' '.join(front_cmd)
            + f' > {front_log} 2>&1 < /dev/null &)  (adopts the prebuilt backends; waits up to 120 s for the ports)',
            f'4. switch: SIGKILL to pid {a.old_pid} (command line checked again; its listening sockets close at once); the '
            f'new front binds the ports when it ends; GET {TP.LIVE_PATH} every 20 ms measures the gap; once the new front '
            f'serves, the old front\'s backends {[b["pid"] for b in old["backends"]]} are stopped by their exact pids '
            f'(SIGTERM, SIGKILL after 10 s)',
            f'5. check: every built page on port {a.review_port} (and {a.inspection_port} when greenlit), {a.check_workers} '
            f'at once, {a.page_timeout_s:.0f} s each: 200, and GET {TP.LIVE_PATH} answers with the new front\'s role; what '
            f'fails is asked again, up to {a.check_attempts} attempts {a.check_retry_s:.0f} s apart, all within '
            f'{a.check_deadline_s:.0f} s (else a rollback); the old front\'s backends gone',
            f'rollback before 4 (automatic on a refusal, and on any exception or SIGINT/SIGTERM/SIGHUP of this script - '
            f'rc 9 -, the prebuild under way sent SIGINT first): the new front stopped, then {a.python} -m '
            f'exopipe.phase3.lib.serve.two_port stop-backends --sock-dir {a.sock_dir}',
            f'rollback from 4 on (automatic when the new front is not serving within {a.switch_timeout_s:.0f} s, when a page '
            f'still does not answer 200 at the check or the check misses its deadline, on any exception or signal of this '
            f'script; a second signal while it runs is ignored): the new front stopped, the old front\'s backends too, the '
            f'old front started again COLD (its code cannot adopt running backends: its pages are built on their first '
            f'request) - {rep["old_front"]["restart"]["command"]} - then the new backends stopped; it must listen on both '
            f'ports (its own pid) and answer {TP.LIVE_PATH}, else rc {RC_HUB_DOWN} and a last line HUB DOWN naming what '
            f'still runs']
        return finish(0)

    # -- --execute: from here on any exception, SIGINT, SIGTERM or SIGHUP of this script is handled - before the switch the
    # cutover is refused (the prebuild under way, the new front and the prebuilt backends stopped; rc 9), from the switch on
    # it is rolled back (rc 7); a second signal, and any signal while the refusal or rollback runs or once the outcome is
    # decided, is ignored (review of 2026-12-08, second round: must-fix 1, should-fix 4). A signal that arrives while a
    # process is started and recorded, or while the old front is sent its SIGKILL and that is recorded, takes effect once
    # that step is done; a SIGHUP ignored when this script started (nohup) stays ignored (third round, nits a, b). Every line
    # also goes to the log file: a hung-up terminal loses none.
    _LOG['path'] = log_path
    try:
        os.makedirs(os.path.dirname(log_path) or '.', exist_ok=True)
    except OSError:
        pass
    phase = ['run']                    # 'run'; 'cleanup' (a refusal or rollback runs); 'decided' (the outcome is); 'done'
    cleaned = []                       # the rc of the refusal or rollback that ran (RC_HUB_DOWN when the rollback failed)
    deferred, holding = [], [False]    # the signals that arrived during a step that must not be cut (held())
    ctx = {'prebuild': None, 'front': None, 'env_old': None, 'kids': [], 'probe': None, 'switched': False,
           'killed': False, 'restarted': None, 'new_backends_stopped': False}

    def interrupted(signum, _frame):
        name = signal.Signals(signum).name
        if phase[0] != 'run':
            log(f'signal {name} ignored: ' + {'cleanup': 'the refusal or rollback runs',
                                              'decided': 'the outcome is decided; the report is written'}.get(
                                                  phase[0], 'the cutover ends'))
            return
        if holding[0]:
            deferred.append(name)
            log(f'signal {name} deferred to the end of a step that must not be cut (a process started and recorded, or '
                f'the old front\'s SIGKILL sent and recorded)')
            return
        phase[0] = 'cleanup'                                  # a second signal is ignored from here on
        raise Interrupted(f'signal {name}')

    @contextlib.contextmanager
    def held():
        """A step that a signal must not cut: a signal that arrives meanwhile is raised once it is done (Interrupted) - no
        child process started but not recorded (orphaned), no SIGKILL sent but not recorded (a false STILL RUNNING). Not
        a blocked signal mask (pthread_sigmask): a child inherits it - CPython 3.8 keeps it across fork and exec - and the
        prebuild and the new front would then ignore the SIGINT and SIGTERM that stop them."""
        holding[0] = True
        try:
            yield
        finally:
            holding[0] = False
        if deferred and phase[0] == 'run':
            phase[0] = 'cleanup'
            name = deferred[0]
            del deferred[:]
            raise Interrupted(f'signal {name} (deferred to the end of a step that must not be cut)')
    ign = [signal.SIGHUP] if signal.getsignal(signal.SIGHUP) == signal.SIG_IGN else []    # nohup: a hangup stays ignored
    handlers = {sg: signal.signal(sg, interrupted) for sg in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)
                if sg not in ign}
    rep['signals'] = {'handled': [sg.name for sg in handlers], 'ignored_from_the_start': [sg.name for sg in ign]}
    if ign:
        log('SIGHUP ignored when this script started (nohup): kept ignored')

    def stop_prebuild():
        """The prebuild under way: SIGINT - its supervisor writes its state file as it ends, so stop_backends finds every
        backend it started -, SIGKILL after 120 s. Never raises."""
        p = ctx['prebuild']
        if p is None or p.poll() is not None:
            return
        try:
            p.send_signal(signal.SIGINT)
            try:
                p.communicate(timeout=120)
            except subprocess.TimeoutExpired:
                p.kill()
                p.communicate(timeout=30)
            step('stop the prebuild', True, pid=p.pid, rc=p.returncode)
        except BaseException as exc:                          # noqa: BLE001 - reported; the backends are stopped still
            step('stop the prebuild', False, pid=p.pid, why=f'{type(exc).__name__}: {exc}')

    def stop_new_front(front):
        """Stop the new front (when started: SIGTERM to its exact pid, a child of this script; SIGKILL after 90 s): its
        ports are free once it ended. Never raises (it catches BaseException): its step reports what it did."""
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
        except BaseException as exc:                          # noqa: BLE001 - reported
            out['new_front'] = {'pid': getattr(front, 'pid', None), 'why': f'{type(exc).__name__}: {exc}'}
            ok = False
        return ok, out

    def stop_new_backends():
        """Stop the backends of the new socket directory (two_port.stop_backends): they would hold memory beside the old
        hub. Never raises: what it could not stop is reported with the command to run."""
        ctx['new_backends_stopped'] = True
        try:
            return True, {'stopped_backends': TP.stop_backends(a.sock_dir)}
        except BaseException as exc:                          # noqa: BLE001 - reported with the command to run
            return False, {'why': f'{type(exc).__name__}: {exc}', 'command': f'{a.python} -m exopipe.phase3.lib.serve.'
                                                                             f'two_port stop-backends --sock-dir {a.sock_dir}'}

    def new_backends_step():
        ok, out = stop_new_backends()
        return step('stop the new backends', ok, **out)

    def stop_new(front=None):
        """A refusal: the new front stopped, then the new backends. Never raises."""
        ok1, out1 = stop_new_front(front)
        ok2, out2 = stop_new_backends()
        return step('stop the new front and backends', ok1 and ok2, **out1, **out2)

    def refuse(rc, front=None):
        phase[0] = 'cleanup'
        cleaned.append(rc)
        if ctx['probe'] is not None:
            ctx['probe'].halt.set()
        log('refused before the switch: the old front serves on, untouched; the prebuild under way, the new front and the '
            'prebuilt backends are stopped')
        stop_prebuild()
        stop_new(front)
        return rc

    def rollback(front, env_old, kids=()):
        """From the switch on, the new front does not serve (or a page fails, or this script failed): the old front is
        started again as it ran, as soon as its ports are free - the new front stopped, the old front's backends ``kids``
        stopped (its code would take one still running for its own: its Backends.get finds the backend's socket path
        answering), the old front started, and only then the new backends stopped: the old front needs nothing they hold
        (their socket directory is another, checked at the preflight; a label lock is held by one request at a time) (review
        of 2026-12-08, third round, nit d). It starts COLD: its code (dcbd9dd) cannot adopt running backends, so its pages
        are built again on their first request. It must then listen on both hub ports itself (its own pid holds the
        listening sockets) and answer on the review port (any HTTP answer to LIVE_PATH: the old front does not know the
        path): another process's answer on the port is no rollback (nit c). An old front never sent its SIGKILL (this
        script failed before) serves on: only the new front and its backends are stopped. An old front that still runs
        ROLLBACK_OLD_WAIT_S after its SIGKILL (uninterruptible, D state) is reported so - not ok, nothing started (second
        round, item 3). Never raises (it catches BaseException: a hung-up terminal or a second signal never leaves it half
        done). True when the old front is confirmed serving; its step reports what it did."""
        ok_f, out_f = stop_new_front(front)
        step('stop the new front', ok_f, **out_f)
        try:
            if running(a.old_pid, old['ticks']):
                if not ctx['killed']:
                    new_backends_step()
                    return step('rollback', True, old_front='running, untouched (this script failed before its SIGKILL): it '
                                                            'serves on')
                t_end = time.time() + ROLLBACK_OLD_WAIT_S
                while time.time() < t_end and running(a.old_pid, old['ticks']):
                    time.sleep(0.1)
                if running(a.old_pid, old['ticks']):
                    new_backends_step()
                    return step('rollback', False, old_front=f'STILL RUNNING {OLD_END_S + ROLLBACK_OLD_WAIT_S:.0f} s after '
                                f'its SIGKILL (state {proc_state(a.old_pid)}; D: uninterruptible, waiting on a filesystem): '
                                f'it may hold the hub\'s ports; nothing started - start it again by hand once it has ended',
                                command=rep['old_front']['restart']['command'])
            stopped = {}

            def stop_kid(b):
                _no_signals()
                try:
                    stopped[str(b['pid'])] = stop_pid(b['pid'], b['ticks'])
                except BaseException as exc:                  # noqa: BLE001 - reported; the old front is started still
                    stopped[str(b['pid'])] = f'{type(exc).__name__}: {exc}'
            ts = [threading.Thread(target=stop_kid, args=(b,), daemon=True) for b in kids]
            for t in ts:
                t.start()
            for t in ts:
                t.join(20)
            logp = restart['log']
            argv = ['nice', '-n', str(restart['nice_inc'])] + restart['argv']    # its niceness, in the command
            info = {'command': rep['old_front']['restart']['command'], 'log': logp, 'old_backends_stopped': stopped,
                    'cold': 'the old front starts its backends anew; its pages are built on their first request',
                    'env': 'the old front\'s' if env_old is not None else 'this script\'s (the old front\'s was not '
                                                                          'readable)'}
            try:
                with open(logp, 'a') as lf:
                    p = ctx['restarted'] = subprocess.Popen(argv, cwd=restart['cwd'], env=env_old if env_old is not None
                                                            else env, stdout=lf, stderr=subprocess.STDOUT,
                                                            stdin=subprocess.DEVNULL, start_new_session=True)
            except OSError as exc:
                new_backends_step()
                return step('rollback', False, why=f'the old front could not be started: {exc}', **info)
            info['pid'] = p.pid
            log(f'rollback: the old front started again, pid {p.pid}; the new backends are stopped next')
            new_backends_step()      # the old front started: it needs nothing they hold
            t_end = time.time() + ROLLBACK_SERVE_S    # from now: a stop of stuck backends may take minutes (fourth round)
            ok, listening, answer = False, {}, None
            while time.time() < t_end and p.poll() is None and not ok:
                listening = {str(port): holds_port(p.pid, port) for port in ports}
                if all(listening.values()):
                    try:
                        answer = http_get(a.review_port, TP.LIVE_PATH, timeout=5.0)[0]
                        ok = p.poll() is None and holds_port(p.pid, a.review_port)    # its answer, its own listener
                    except Exception as exc:                  # noqa: BLE001 - not serving yet
                        answer = f'{type(exc).__name__}: {exc}'
                if not ok:
                    time.sleep(0.5)
            info.update(listening=listening, answer=answer, exited=p.poll())
            if ok and pages:                          # one page asked: recorded, a WARNING if it fails - never the rc
                pg, t0 = pages[0]['id'], time.time()
                try:
                    st = http_get(a.review_port, f'/p/{pg}/', timeout=ROLLBACK_PAGE_PROBE_S)[0]
                except Exception as exc:              # noqa: BLE001 - recorded; the rollback stands
                    st = f'{type(exc).__name__}: {exc}'
                info['page_probe'] = {'page': pg, 'port': a.review_port, 'status': st, 'seconds': round(time.time() - t0, 1)}
                if st != 200:
                    log(f'WARNING: the old front serves again, but its page {pg} did not answer 200 within '
                        f'{ROLLBACK_PAGE_PROBE_S:.0f} s ({st}): check /p/{pg}/ on port {a.review_port}')
            if not ok:
                info['why'] = (f'the old front started again exited with {p.returncode}' if p.poll() is not None else
                               f'the old front started again does not listen on both ports and answer within '
                               f'{ROLLBACK_SERVE_S:.0f} s')
                info['port_holders'] = {str(port): port_holders(port) for port in ports}
            return step('rollback', ok, **info)
        except BaseException as exc:                          # noqa: BLE001 - reported; the rc says rolled back or not
            if not ctx['new_backends_stopped']:
                new_backends_step()
            return step('rollback', False, why=f'{type(exc).__name__}: {exc}', traceback=traceback.format_exc()[-2000:])

    def new_backends_running():
        """The live processes whose command line names a path in the new socket directory (its backends)."""
        out, pre = [], a.sock_dir.rstrip('/') + '/'
        for d in os.listdir('/proc'):
            if d.isdigit() and any(x.startswith(pre) for x in TP.proc_cmdline(int(d))) and TP.proc_start_ticks(int(d)):
                out.append(int(d))
        return out

    def hub_down():
        """What still runs once the rollback failed - neither front confirmed serving: the report's 'hub_down' and the last
        line HUB DOWN (review of 2026-12-08, third round, must-fix)."""
        nf, r = ctx['front'], ctx['restarted']
        return {'old_front': {'pid': a.old_pid, 'running': running(a.old_pid, old['ticks']), 'state': proc_state(a.old_pid)},
                'old_front_started_again': None if r is None else {'pid': r.pid, 'running': r.poll() is None,
                                                                   'rc': r.returncode},
                'new_front': None if nf is None else {'pid': nf.pid, 'running': nf.poll() is None},
                'old_backends_running': [b['pid'] for b in ctx['kids'] if running(b['pid'], b['ticks'])],
                'new_backends_running': new_backends_running(),
                'listening': {str(port): port_holders(port) for port in ports},
                'start_the_old_front': rep['old_front']['restart']['command']}

    def down_line(h):
        runs = ([f'the old front pid {a.old_pid} (state {h["old_front"]["state"]})'] if h['old_front']['running'] else []) \
            + ([f'the old front started again, pid {h["old_front_started_again"]["pid"]}, not serving']
               if (h['old_front_started_again'] or {}).get('running') else []) \
            + ([f'the new front pid {h["new_front"]["pid"]}'] if (h['new_front'] or {}).get('running') else []) \
            + ([f'old backends {h["old_backends_running"]}'] if h['old_backends_running'] else []) \
            + ([f'new backends {h["new_backends_running"]}'] if h['new_backends_running'] else [])
        held_by = '; '.join(f'port {port}: pids {v}' for port, v in h['listening'].items() if v) or 'nothing'
        return (f'HUB DOWN: the rollback failed - neither front is confirmed serving on ports {a.review_port} and '
                f'{a.inspection_port}. Still running: {", ".join(runs) or "no process of the cutover"}. Listening on the '
                f'ports: {held_by}. Start the old front: {h["start_the_old_front"]}')

    def roll(rc, msg):
        """Roll back (rollback): ``rc`` when the old front is confirmed serving again, else RC_HUB_DOWN."""
        phase[0] = 'cleanup'
        cleaned.append(rc)
        log(msg)
        if ctx['probe'] is not None:
            ctx['probe'].halt.set()
        if not rollback(ctx['front'], ctx['env_old'], ctx['kids']):
            rc = cleaned[-1] = RC_HUB_DOWN
            rep['hub_down'] = hub_down()
        return rc

    def steps():
        # -- 1. prebuild --------------------------------------------------------------------------------------------------
        try:
            if not os.path.isdir(os.path.dirname(os.path.realpath(a.sock_dir))):
                os.makedirs(os.path.dirname(os.path.realpath(a.sock_dir)), mode=0o700)
            os.makedirs(a.sock_dir, mode=0o700, exist_ok=True)
        except OSError as exc:
            step('the new socket directory', False, sock_dir=a.sock_dir, why=f'it cannot be created: {exc}')
            return refuse(2)
        t0 = time.time()
        with held():                                          # started and recorded, or neither: no orphan (nit a)
            p = ctx['prebuild'] = subprocess.Popen(pre_cmd, cwd=a.tree, env=env, stdout=subprocess.PIPE, stderr=sys.stderr,
                                                   text=True, start_new_session=True)    # a terminal's signals reach this
        out, _ = p.communicate()
        ctx['prebuild'] = None
        why = None
        try:
            pre = json.loads(out)
            if not isinstance(pre, dict) or not isinstance(pre.get('pages'), dict):
                raise ValueError('no "pages" object')
        except ValueError as exc:
            pre, why = {'pages': {}}, f'its result is not the prebuild\'s JSON ({exc}): {out[-300:]!r}'
        try:
            now_pages = [e['id'] for e in TP.load_registry(a.registry).values() if e['kind'] == 'review']
        except Exception as exc:                              # noqa: BLE001
            now_pages, why = [], why or f'the registry cannot be read again: {type(exc).__name__}: {exc}'
        states = {}
        for pg, x in pre['pages'].items():
            states.setdefault(x.get('state', '?'), []).append(pg)
        failed = states.get('failed', [])
        other = {k: v for k, v in states.items() if k not in ('served', 'failed')}
        missing = [pg for pg in now_pages if pg not in pre['pages']]
        if why is None and p.returncode not in (0, 1):
            why = f'it exited with {p.returncode}'
        rep['prebuild'] = {'took_s': round(time.time() - t0, 1), 'rc': p.returncode, 'states': states,
                           'failed': {pg: (pre['pages'][pg].get('error') or '')[:500] for pg in failed}}
        if not step('prebuild', why is None and not missing and not other and len(failed) <= a.allow_failed,
                    why=why, rc=p.returncode, served=len(states.get('served', [])), failed=failed, other=other,
                    registry_pages_without_state=missing):
            return refuse(3)

        # -- 2. verify ----------------------------------------------------------------------------------------------------
        bad = {}
        for pg in states.get('served', []):
            x = pre['pages'][pg]
            for lst in ['review'] + (['inspection'] if pg in greenlit else []):
                try:
                    s = TP._uds_request(x['socket'], 'GET', f'/p/{pg}/', {TP.LISTENER_HEADER: lst},
                                        timeout=a.page_timeout_s)[0]
                except Exception as exc:                      # noqa: BLE001
                    s = f'{type(exc).__name__}: {exc}'
                if s != 200:
                    bad[f'{pg}:{lst}'] = s
        if not step('verify', not bad, not_200=bad):
            return refuse(3)

        # -- 3. the new front ---------------------------------------------------------------------------------------------
        os.makedirs(os.path.dirname(front_log), exist_ok=True)
        with held(), open(front_log, 'a') as lf:              # started and recorded, or neither: no orphan (nit a)
            start = os.path.getsize(front_log)                # its adoption is read from the lines of this run only
            front = ctx['front'] = subprocess.Popen(front_cmd, cwd=a.tree, env=env, stdout=lf, stderr=subprocess.STDOUT,
                                                    stdin=subprocess.DEVNULL, start_new_session=True)
        t_end = time.time() + 120
        adopted = False
        while time.time() < t_end and front.poll() is None:
            with open(front_log) as f:
                f.seek(start)
                text = f.read()
            if 'adopted ' in text:
                adopted = True
                break
            time.sleep(0.2)
        rep['new_front'] = {'pid': front.pid, 'log': front_log}
        if not step('new front', adopted and front.poll() is None, pid=front.pid, log=front_log):
            return refuse(4, front)

        # -- 4. the switch ------------------------------------------------------------------------------------------------
        old2, why = old_front(a.old_pid, ports)
        gone = old2 is None or old2['ticks'] != old['ticks']
        if gone and running(a.old_pid, old['ticks']):         # the same process, but no longer a front of these ports
            step('switch', False, why=why)
            return refuse(4, front)
        ctx['kids'] = [b for b in (old2 or old)['backends']]
        ctx['env_old'] = None if gone else proc_environ(a.old_pid)
        probe = ctx['probe'] = GapProbe(a.review_port)
        time.sleep(1.0)
        ctx['switched'] = True                                # from here on a failure rolls back
        t_sig = time.time()
        if gone:
            log('the old front ended by itself before the switch; the new front takes the ports')
        else:
            with held():                                      # sent and recorded, or neither: no false STILL RUNNING (nit a)
                ctx['killed'] = True                          # a rollback never takes it as untouched
                kill_old(a.old_pid)                           # its listening sockets close at once
        while time.time() - t_sig < OLD_END_S and running(a.old_pid, old['ticks']):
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
                             old_front_running=running(a.old_pid, old['ticks']), old_front_state=proc_state(a.old_pid))
        if not step('switch', serving, **rep['switch']):
            return roll(5, 'THE NEW FRONT IS NOT SERVING: rolling back (the new front and its backends stopped, the old '
                           'front started again, cold)')
        # the decision is made: the new front serves - only now the old front's backends are stopped (item 6c)
        stopped = {}

        def stop_kid(b):
            _no_signals()
            stopped[b['pid']] = stop_pid(b['pid'], b['ticks'])
        ts = [threading.Thread(target=stop_kid, args=(b,), daemon=True) for b in ctx['kids']]
        for t in ts:
            t.start()

        # -- 5. check every page again, and the new front's liveness (LIVE_PATH: no backend asked, no file read; its
        # /_status asks every backend and reads the registry on Lustre - a stall there is no failure of the front); what
        # fails is asked again, up to --check-attempts attempts --check-retry-s apart (review of 2026-12-08, second round,
        # item 2: one transient non-200 rolled the hub back, cold); --check-workers pages at once, each within
        # --page-timeout-s, the whole check within --check-deadline-s, else a rollback (third round, should-fix 1) ---------
        served = states.get('served', [])
        targets = [(pg, port) for pg in served for port in [a.review_port] + ([a.inspection_port] if pg in greenlit else [])]
        t_check = time.time()
        deadline = t_check + a.check_deadline_s
        todo, attempts, bad, live, late = targets, [], {}, {}, False
        n_att = max(1, a.check_attempts)
        for i in range(1, n_att + 1):
            t_a = time.time()
            got, most, late = ask_pages(todo, deadline, a.check_workers, a.page_timeout_s)
            bad = {k: x for k, x in got.items() if x != 200}
            left_s = deadline - time.time()
            role = None
            if left_s > 0:
                try:
                    s, b = http_get(a.review_port, TP.LIVE_PATH, timeout=max(0.1, min(10.0, left_s)))
                    role = json.loads(b).get('role') if s == 200 and b'"twoport_alive"' in b else None
                except Exception as exc:                      # noqa: BLE001
                    s = f'{type(exc).__name__}: {exc}'
            else:
                s, late = 'no answer by the deadline', True
            live = {'status': s, 'role': role}
            attempts.append({'at': _utc(t_a), 'asked': len(todo), 'most_at_once': most,
                             'took_s': round(time.time() - t_a, 1), 'not_200': bad, 'live': live})
            if not bad and role:
                break
            todo = [(pg, port) for pg, port in targets if f'{pg}:{port}' in bad]
            what = sorted(bad) if bad else 'the new front\'s liveness'
            if late:
                break
            if i < n_att:
                if time.time() + a.check_retry_s >= deadline:
                    late = True
                    log(f'check: attempt {i}/{n_att}: {what} not answering 200; no time for another attempt before the '
                        f'deadline ({a.check_deadline_s:.0f} s)')
                    break
                log(f'check: attempt {i}/{n_att}: {what} not answering 200; asked again in {a.check_retry_s:.0f} s')
                time.sleep(a.check_retry_s)
        phase[0] = 'decided'                                  # from here a signal is ignored: the outcome is decided (nit a)
        for t in ts:
            t.join(20)
        rep['switch']['old_backends_stopped'] = {str(k): v for k, v in stopped.items()}
        left = [b['pid'] for b in ctx['kids'] if running(b['pid'], b['ticks'])]
        took = round(time.time() - t_check, 1)
        if bad or not live.get('role'):
            step('check', False, pages=len(served), attempts=attempts, not_200=bad, failing_pages=sorted(bad),
                 front_live=live, deadline_s=a.check_deadline_s, deadline_missed=late, took_s=took,
                 old_backends_running=left)
            what = sorted(bad) or 'its liveness'
            if late:
                return roll(6, f'THE CHECK MISSED ITS DEADLINE ({a.check_deadline_s:.0f} s; {len(attempts)} attempts; '
                               f'{what} not answering 200): rolling back (the new front stopped, the old front started '
                               f'again, cold)')
            return roll(6, f'PAGES FAIL ON THE NEW FRONT AFTER {len(attempts)} ATTEMPTS ({what}): rolling back (the new '
                           f'front stopped, the old front started again, cold)')
        step('check', not left, pages=len(served), attempts=attempts, not_200=bad, front_live=live,
             deadline_s=a.check_deadline_s, took_s=took, old_backends_running=left,
             why=f'old backends still running: stop them by pid {left}' if left else None)
        return 0 if not left else 8

    def failed(exc):
        """Any exception or signal during steps 1-5: refused before the switch (rc 9), rolled back from it on (rc 7); after a
        refusal or rollback that ran already, what failed is reported and nothing is run again. Never raises."""
        phase[0] = 'cleanup'
        what = f'{type(exc).__name__}: {exc}'
        tb = traceback.format_exc()[-3000:]
        if cleaned:
            step('after the ' + ('rollback' if ctx['switched'] else 'refusal'), False, why=what, traceback=tb)
            return cleaned[-1]
        if not ctx['switched']:
            step('before the switch', False, why=what, traceback=tb)
            log(f'THE CUTOVER FAILED BEFORE THE SWITCH ({what})')
            return refuse(9, ctx['front'])
        step('after the switch', False, why=what, traceback=tb)
        return roll(7, f'THE CUTOVER FAILED AFTER THE SWITCH BEGAN ({what}): rolling back')

    try:
        rc = steps()
    except BaseException as exc:                              # noqa: BLE001 - refused before the switch, rolled back after it
        try:
            rc = failed(exc)
        except Interrupted as exc2:                           # a signal in the instant before failed() set the phase
            rc = failed(exc2)
    phase[0] = 'done'                                         # a signal while the report is written is ignored
    try:
        return finish(rc)                                     # outside the try: a report not written never rolls back
    finally:
        if rc == RC_HUB_DOWN:                                 # the last line, on stderr and in the log (must-fix)
            log(down_line(rep['hub_down']))
        for sg, h in handlers.items():
            signal.signal(sg, h)


if __name__ == '__main__':
    sys.exit(main())
