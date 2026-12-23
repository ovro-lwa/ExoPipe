"""The two-port review server (Gregg 2026-10-17, INTERFACE_REQUIREMENTS section 1 "TWO PORTS FOR EVERYTHING"; design:
refactor_20261012/plan/serve/TWO_PORT_SERVER_DESIGN.md, "Implementation approach").

Two listeners: REVIEW (every page, with the classification interface; Gregg only) and INSPECTION (the same pages without it,
greenlit entries only, every write refused but a page's per-person review lists - INSPECTION_WRITES, Gregg 2026-10-27). A page is published by adding it to the registry (registry.json); the server
re-reads the registry when it changes - no new port, no restart.

One backend process per PAGE (2026-12-01, after the hub outage: one backend per code tree held a process-wide build lock for
more than 8 h while p8987 read 630,931 folders one by one, and every other page of its tree queued behind it until the front's
900 s forward timeout answered 502). The page's process serves both its listeners (review and inspection), so a slow or hung
build blocks only its own page; and it imports only its own code tree, so pages of different trees never share helper
modules of the same name (review_filters, source_localization ...; found 2026-10-18: a frozen 19h tree's review_filters
served the deep pages without that morning's filters). The listeners' process (the front) builds no page: it serves the hub,
the static sites and the refusals, and forwards every review-page request to the page's backend over a Unix socket (a static
site that keeps lists has its list routes answered by the front: static_list_request).
NO DOWNTIME (Gregg 2026-12-01: "These pages should be built in the background and only swapped in when ready. THere should be
no downtime"; Backends): every registered page is built in the background when the front starts or the page is registered.
A page that serves is never rebuilt in place: its rebuild (its entry, listeners, code or the server's code changed, the
registry changed, its run was switched to another version or replaced (another directory renamed in at its path), its
run's page index was rebuilt - once per index build) is a NEW backend process that
builds both listeners; once a GET of the page's main path answers 200 on each of them the route is switched to it in one
assignment, and the old backend is stopped once its requests in flight are answered. A rebuild that fails leaves the old
backend serving (the failure is reported). Nothing stops a serving backend but its page leaving the registry - no idle stop,
no eviction; builds start within a MEMORY BUDGET (the backends' resident memory and the node's MemAvailable, or the room left
in the cgroup), and one that does not fit waits while the old version serves. A built page is saved to node-local disk
(lib/serve/page_state.py, --state-dir); a backend that dies is replaced from it in seconds. Backends run in their own sessions
and OUTLIVE THE FRONT: a new front adopts them from <sock_dir>/STATE_FILE, and a restart (a second front on the same socket
directory and ports) takes the running front's listening sockets over (_Handoff) - no connection refused, no page rebuilt.
REQUESTS NEVER HANG: a built page answers at once, also while its rebuild runs. Only a page never built (or a backend being
replaced after it died) answers, after BUILD_WAIT_S, 503 with a short page "this page is being built, since <UTC time>; reload
in a minute" and Retry-After. A label POST waits at most LABEL_LOCK_WAIT_S for its labels lock, then is answered 503 with
nothing recorded. A page whose run's folder index is stale has it rebuilt in parallel before it builds, or is refused naming the
command that rebuilds it - never read folder by folder for hours (lib/serve/page_index_guard.py). GET /_twoport_status on
either listener reports, per registered review page, its backend (pid, memory, when built and swapped in, its saved state),
its rebuild under way or due (deferred by the memory budget, with the reason), its last swap and last failure, and per listener
its state (built at T, building since T, failed with the error). GET /_status keeps the build-state protocol below: every
backend's page, tree and, per built page, the md5 of its code and of every helper module of its tree it imported.

The review-page code is NOT forked. Each page is today's classify_transients.py, unchanged, hosted as:
- its own module instance (a private module name per page and listener), built by the module's own main() with the page's
  argv and ThreadingHTTPServer stubbed, so every page keeps its own module globals (INSPECT, LOC_DIR, LOCOFF, App attributes);
- its own environment, as a per-thread overlay on os.environ (ThreadEnv): the pages differ today in P3_DEEP_XTIER,
  P3_TENMIN_XTIER, P3_XTIER_FRAME, P3_XTIER_SUBBAND_STACK_PREFIXES, P3_LOC_COMMON_LINKS and P3_QUEUE_BAND_ALIAS;
- its own Handler: each request runs through the page module's Handler class on a fake socket whose server_port is the
  page's legacy port (the filter cookie stays per page), so routing, inspection refusals and redirects are production's;
- with its responses rewritten (rewrite_body / rewrite_location): the page's absolute routes gain /p/<page_id>, the URL of
  every registered legacy port becomes that page's path, the two hub URLs become the listener's own '/'.
Writes (POST) are serialized per labels directory, since pages share journals, by a FILE lock held for the whole
read-modify-write (post_lock: the pages of a run are separate processes): <labels-dir>/LABELS_LOCK_NAME, or for a versioned run
its journal lock (one file for every version). For a VERSIONED run (lib/serve/versions.py: --run
a pointer switched to a new version by one rename) a POST is answered only by a page built on the version the pointer names
when the label is written (Store.get current, Store.moved, under the run's journal lock that the switch holds), so a page of
the previous version never writes its page ids into the new version's journal. And a label form is accepted only from the
version that rendered it: every label form of a page whose labels directory lies in a version carries that version's token
(PAGE_TOKEN_FIELD, added here to the page's HTML); a label POST whose token is missing or names another version is answered
409 and nothing is recorded (a form loaded before a switch or a rebuild - its page ids may be the old version's) - unless the
form carries its identity's stable ID and that identity maps onto the new build (lib/serve/label_identity.py mappable: its own
page, renamed, or merged into another): then run_request resolves it onto that identity's page now. Lock files
are group-writable (open_lock); one that cannot be opened is answered 503 naming the file and its owner.
VERSION HOLDS (the daily retire of old run versions, drive.py PERIODIC): a page backend holds the versions its page reads
(every versioned root its entry's path arguments resolve into) - taken under the versions roots' locks before the build reads
anything, also the versions a switch during the build pointed at, and a restored state's versions; a hold that cannot be
taken fails the build or the restore - and a hold stays live while its backend runs or, for at most HOLD_STATE_MAX_S, the
page's saved state references the version (take_holds, page_hold_status), so retire never deletes a version a served,
swapped-in or saved page reads. A backend of older code adopted by a front restart is held by the front, or stopped when it
cannot be (Backends._holds_round, _unheld: fail closed).
At a registry change every built page is rebuilt (a new backend, above); until it is swapped in the page built before answers
requests (STALE_HEADER says so), and only a GET carrying FRESH_HEADER waits (at most BUILD_WAIT_S) for the rebuilt page. A build
also builds the page's indices (its App.prime), so its first source page is as fast as the next (WEB SPEED step 2, 2026-10-30).
A registry change is a change of the file's inode, size OR modification time (registry_state): Lustre keeps whole seconds, so by
the time alone a second write within the same second looked unchanged and its page answered 404 (B6A p9024, 2026-10-22; FOLD_IN
row 10-22 22:0x: production's register_page.py leaves the time strictly later, this server no longer depends on it).
THE PUBLISH HOLD - an OPTION (serve --publish-hold; off by default = production: a page rebuilt while its run holds the marker
shows the marker's text as a banner, exopipe_ops 4a39c6b, and nothing else changes; not ruled, an amendment option; FOLD_IN row
10-30 23:3x): with it, while <run>/HOLD_FILE (PUBLISH_IN_PROGRESS.txt, the marker production's deep publish writes and its
re-registration removes) exists, the built pages of that run are not rebuilt at a registry change: the page built before keeps
answering (STALE_HEADER and HELD_HEADER say so), a fresh GET included, until the hold is lifted - then its next request or the
next registry change rebuilds it.
GET /_status reports the BUILD STATE protocol (BUILD_STATE) and the hold option, and per built page what it was built from
(entry: the md5 of its build_key), when its build started, whether it is stale or held, the builds under way, the rebuild
queue, the builds finished and the last build failure per page - what exopipe3 serve waits on after it registers a page
(lib/serve/register.wait_built; a server whose /_status lacks BUILD_STATE is refused before anything is registered).
"""
import array
import collections
import concurrent.futures
import contextlib
import email.message
import errno
import fcntl
import hashlib
import html
import http.client
import importlib.util
import io
import json
import os
import re
import signal
import socket
import socketserver
import struct
import subprocess
import sys
import threading
import time
import urllib.parse
from collections.abc import MutableMapping

from exopipe.phase3.lib.serve import audit_note
from exopipe.phase3.lib.serve import label_identity
from exopipe.phase3.lib.serve import page_index_guard
from exopipe.phase3.lib.serve import page_state
from exopipe.phase3.lib.serve import stokes_banner

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
_RUNTIME = os.environ.get('XDG_RUNTIME_DIR') or '/tmp'
SOCK_DIR = os.path.join(_RUNTIME, 'two_port')          # backends' sockets and logs (default)
LOCK_DIR_ENV = 'TWO_PORT_LOCK_DIR'                      # the lock directory given explicitly (hub_cutover's front command)


def lock_dir():
    """The node-local lock directory - the page-index rebuild locks; the labels locks of older hub code (post_lock also takes
    one when it exists): $TWO_PORT_LOCK_DIR when given, else <$XDG_RUNTIME_DIR, else /run/user/<this process's uid> when it
    exists, else /tmp>/two_port_locks - the directory of every legacy label writer started from a login session, also for a
    front started without one (cron, a script). Review of 2026-12-08, third round: with /tmp as the fallback such a front's
    label writes no longer excluded the older hub's."""
    x = os.environ.get(LOCK_DIR_ENV)
    if x:
        return x
    run = os.environ.get('XDG_RUNTIME_DIR')
    if not run:
        run = f'/run/user/{os.getuid()}'
        run = run if os.path.isdir(run) else '/tmp'
    return os.path.join(run, 'two_port_locks')


LOCK_DIR = lock_dir()
STATUS_PATH = '/_twoport_status'                        # a backend's own report on its socket; on the listeners the front's
                                                        # report per page (front_status)
LISTENER_HEADER = 'X-Two-Port-Listener'                 # set by the front: 'review' or 'inspection'
FRESH_HEADER = 'X-Two-Port-Fresh'                       # '1': wait for the page rebuilt since the last registry change
STALE_HEADER = 'X-Two-Port-Stale'                       # a response from a page older than the registry: its build time
HELD_HEADER = 'X-Two-Port-Held'                         # ... kept on that build by its run's publish hold: the hold file
VERSIONS_SUFFIX = '.versions'                           # serve.RUN_VERSIONS_SUFFIX (lib/serve/versions.py; a backend does not
                                                        # import the refactor's config - tests/test_publish_pointer pins them)
VERSION_ID_RE = re.compile(r'^\d{8}T\d{6}Z(-\d+)?(-adopted)?$')   # versions._VID_RE (pinned by the same test)
PAGE_TOKEN_FIELD = '_twoport_page'                      # the hidden field of a label form: the version that rendered it
POST_VERSION_TRIES = 3                                  # a POST whose page's run version was switched under it is retried on
                                                        # the page built on the served version this many times
RETIRED_FILE = 'retired_pages.json'                     # beside the registry: the pages a serve retired (register.retired_file)
HOLD_FILE = 'PUBLISH_IN_PROGRESS.txt'                   # a run's publish hold (the publish marker, classify_transients.py:1242)
BUILD_STATE = 1                                         # the /_status build-state protocol (entry, build_start, errors, ...)
SOCK_PATH_MAX = 107                                     # bytes of a Unix socket path (sun_path 108 with its NUL)
BUILD_WAIT_S = 20.0                                     # s a request waits for its page's build; then 503 "being built"
RETRY_AFTER_S = 60                                      # s, the Retry-After of a 503 (a reload in a minute)
LABEL_LOCK_WAIT_S = 20.0                                # s a POST waits for its labels lock; then 503, nothing recorded
LABELS_LOCK_NAME = '.judgements.lock'                   # the labels lock of a labels directory outside a versioned run
FORWARD_TIMEOUT_S = 900                                 # s, a forwarded request: a backstop for a built page's render only (a
                                                        # build is answered by BUILD_WAIT_S); answered 504, never a hang
BUILDING_HEADER = 'X-Two-Port-Building'                 # a 503 for a page being built: when its build started
STATE_FILE = 'front_state.json'          # in the socket directory: the routes (page -> backend), written at every change
STATE_FORMAT = 1
SUPERVISOR_LOCK = 'supervisor.lock'      # in the socket directory: the front that holds it supervises the backends
HANDOFF_SOCK = 'front_listeners.sock'    # in the socket directory: a front hands its listening sockets to the next one there
MAX_BUILDS = 3                           # page builds at once (a restore from a saved state is not counted)
MEM_BUDGET_GIB = 96.0                    # GiB, the page backends' resident memory together, the builds' expectations included
MEM_RESERVE_GIB = 16.0                   # GiB of the node's MemAvailable a build may never take
PAGE_MIB_DEFAULT = 2048.0                # MiB a build of a page is expected to take when none of its backends was measured
PEAK_MARGIN = 1.25                       # a build is expected to take this times the peak memory of the page's last backend
FAILED_RETRY_S = 3600                    # s, a failed build is not tried again sooner unless what it is built from changed
BUILD_TIMEOUT_S = 1800                   # s, a candidate not built (and saved) within this is stopped: failed (builds: 5-340 s).
                                         # The time it waits on its run's page-index rebuild is not counted: that wait has its
                                         # own limit, page_index_guard.BUILD_TIMEOUT_S (its report's index_wait_s)
HUNG_REPORTS = 3                         # a serving backend that missed this many reports in a row ...
HUNG_S = 300.0                           # ... and answered none for this long is hung: stopped, replaced as a crash
CHECKS_STALE_REPORTS = HUNG_REPORTS      # a backend's file checks older than this many of its rounds are reported stale
REG_SNAPSHOT = 'registry_last_good.json'   # in the socket directory: the registry the front serves (a backend's start reads it
                                         # when the registry file cannot be read)
STATE_OWNER = 'OWNER'                    # in the state directory: the registry whose pages' states it keeps (_prune_states)
_STATE_RE = re.compile(r'^(.+)_(review|inspection)(?:\.(\d+))?\.pkl$')   # state_path / save_path file names
START_TIMEOUT_S = 120                    # s, a new backend answers its report within this, or it failed
VERIFY_TIMEOUT_S = 600                   # s, one verification GET of a built candidate
RETIRE_GRACE_S = 5.0                     # s a replaced backend is kept at least (a second front reads the new route meanwhile)
TICK_S = 0.5                             # s between the supervisor's rounds
REPORT_S = 10.0                          # s between the reports of the serving backends (rebuild reasons, memory); a backend
                                         # makes its report's file checks as often, off its reply path (start_checks)
REPORT_WORKERS = 16                      # backends' reports asked at once (Backends._reports; status_timeout_s)
LIVE_PATH = '/_twoport_alive'            # the front's own liveness answer: no backend asked, no file read (front_request)
CODE_CHECK_S = 30.0                      # s, a code file's (inode, size, mtime) is looked at again (md5 when they changed)
EXIT_DRAIN_S = 30.0                      # s a stopping front waits for its requests in flight
MOVED_HEADER = 'X-Two-Port-Moved'        # a backend's 503 to a label POST after its run was switched to another version

# ---------------------------------------------------------------------------------------------------------------------------
# the per-thread environment
# ---------------------------------------------------------------------------------------------------------------------------


class ThreadEnv(MutableMapping):
    """os.environ for a process hosting many pages: reads consult the calling thread's page environment (use(env)), else
    the process environment. Writes go to the same mapping a read would consult. Threads started while an overlay is active
    inherit it (install patches threading.Thread)."""

    def __init__(self, base):
        self._base = dict(base)
        self._tl = threading.local()

    def _cur(self):
        env = getattr(self._tl, 'env', None)
        return self._base if env is None else env

    def current_overlay(self):
        return getattr(self._tl, 'env', None)

    @contextlib.contextmanager
    def use(self, env):
        prev = getattr(self._tl, 'env', None)
        self._tl.env = env
        try:
            yield
        finally:
            self._tl.env = prev

    def __getitem__(self, k):
        return self._cur()[k]

    def __setitem__(self, k, v):
        self._cur()[k] = v

    def __delitem__(self, k):
        del self._cur()[k]

    def __iter__(self):
        return iter(dict(self._cur()))

    def __len__(self):
        return len(self._cur())

    def copy(self):
        return dict(self._cur())


_ENV = None
_ORIG_THREAD_INIT = None


def install_env():
    """Replace os.environ by a ThreadEnv (once per process) and make new threads inherit their creator's overlay."""
    global _ENV, _ORIG_THREAD_INIT
    if _ENV is not None:
        return _ENV
    _ENV = ThreadEnv(os.environ)
    os.environ = _ENV
    _ORIG_THREAD_INIT = threading.Thread.__init__

    def _init(self, *a, **k):
        _ORIG_THREAD_INIT(self, *a, **k)
        ov = _ENV.current_overlay()
        if ov is not None:
            run = self.run

            def _run():
                with _ENV.use(ov):
                    run()
            self.run = _run
    threading.Thread.__init__ = _init
    return _ENV


def page_env(base, overrides):
    """The environment a page ran under: the process environment without any P3_* variable, plus the page's own."""
    env = {k: v for k, v in base.items() if not k.startswith('P3_')}
    env.update(overrides or {})
    return env


# ---------------------------------------------------------------------------------------------------------------------------
# the registry
# ---------------------------------------------------------------------------------------------------------------------------

REQUIRED = ('id', 'kind')
KINDS = ('review', 'static')


class RegistryError(RuntimeError):
    pass


def load_registry(path):
    """{page_id: entry}. An entry: id, kind ('review' | 'static'), and for a review page code (the classify_transients.py it
    runs), argv (its arguments as today, without --port and --inspect), env (its P3_* variables), legacy_port (the port it was
    served on: cookie key and link mapping), greenlit (shown on the inspection listener), title; for a static site root (a
    directory), greenlit and, for a site whose pages carry the per-person list buttons, lists = {"run": the run name its rows
    carry, "ids": the site's file (relative to root) of the source ids it serves, {source id: {"ra", "dec", "title"}}}
    (static_list_request). Refuses a malformed registry rather than serving part of it."""
    with open(path) as f:
        reg = json.load(f)
    return check_registry(reg, path)


def registry_state(st):
    """(inode, size, modification time in ns) of a registry file's os.stat result. Any of them changed = the registry
    changed: the time alone misses a second write within the same second on Lustre (whole seconds); every writer replaces
    the file (a new inode: register_page.py, registry_merge.py + mv, lib/serve/register.py)."""
    return (st.st_ino, st.st_size, st.st_mtime_ns)


def read_registry(path, bad=None):
    """(registry_state, {page_id: entry}) of one open of the file: the state is the state of the bytes read. ``bad``: see
    check_registry."""
    with open(path) as f:
        state = registry_state(os.fstat(f.fileno()))
        reg = json.load(f)
    return state, check_registry(reg, path, bad)


def check_registry(reg, path, bad=None):
    """load_registry's checks on a parsed registry ({'pages': [...]}); ``path`` names it in the refusals. With ``bad`` (a
    list), an entry that fails a check is left out and (its id or None, the refusal) appended to ``bad``, instead of a
    RegistryError for the whole file: a running server takes the other entries (Store.reload). ANY failure of one entry's
    checks refuses that entry, as a RegistryError does: a value of the wrong JSON type ("argv": 5, a static "root": ["x"],
    "legacy_port": [1]) raised TypeError, which no caller caught - every request on both listeners failed (review of
    2026-12-08, item 1)."""
    if not isinstance(reg, dict) or not isinstance(reg.get('pages', []), list):
        raise RegistryError(f'{path}: not a registry ({{"pages": [...]}})')
    out = collections.OrderedDict()
    for e in reg.get('pages', []):
        try:
            _check_entry(e, path, out)
        except Exception as exc:                               # noqa: BLE001 - one entry refused, whatever its fault
            eid = e.get('id') if isinstance(e, dict) and isinstance(e.get('id'), str) else None
            why = str(exc) if isinstance(exc, RegistryError) else f'{path}: {eid}: {type(exc).__name__}: {exc}'[:1000]
            if bad is None:
                raise RegistryError(why) from exc
            bad.append((eid, why, 'RegistryError' if isinstance(exc, RegistryError) else type(exc).__name__))
            continue
        out[e['id']] = e
    ports = collections.Counter(e.get(k) for e in out.values() for k in ('legacy_port', 'inspection_legacy_port') if e.get(k))
    dup = [p for p, n in ports.items() if n > 1]
    if dup and bad is None:
        raise RegistryError(f'{path}: legacy ports used twice: {dup}')
    if dup:                                                    # the first entry of a port is taken, a later one left out
        seen = set()
        for pid, e in list(out.items()):
            ps = [e.get(k) for k in ('legacy_port', 'inspection_legacy_port') if e.get(k)]
            if any(p in seen for p in ps):
                out.pop(pid)
                bad.append((pid, f'{path}: {pid}: legacy port {[p for p in ps if p in seen]} used by an entry before it',
                            'RegistryError'))
            else:
                seen.update(ps)
    return out


def _check_entry(e, path, out):
    """check_registry's checks of one entry (``out``: the entries taken before it); RegistryError when it fails one."""
    if not isinstance(e, dict) or not isinstance(e.get('id', ''), str):
        raise RegistryError(f'{path}: an entry is not an object with a text id: {e!r}'[:500])
    missing = [k for k in REQUIRED if not e.get(k)]
    if missing:
        raise RegistryError(f'{path}: an entry lacks {missing}: {e}')
    if e['kind'] not in KINDS:
        raise RegistryError(f'{path}: {e["id"]}: kind {e["kind"]!r} not in {KINDS}')
    if not re.match(r'^[A-Za-z0-9_.-]+$', e['id']):
        raise RegistryError(f'{path}: page id {e["id"]!r}: letters, digits, _ . - only')
    if e['id'] in out:
        raise RegistryError(f'{path}: page id {e["id"]!r} twice')
    for k in ('legacy_port', 'inspection_legacy_port'):       # the types the server uses them as (port_map, _port_for)
        v = e.get(k)
        if v is not None and (isinstance(v, bool) or not isinstance(v, int)):
            raise RegistryError(f'{path}: {e["id"]}: {k} {v!r} is not a port number')
    for k in ('title', 'inspection_title'):
        if e.get(k) is not None and not isinstance(e[k], str):
            raise RegistryError(f'{path}: {e["id"]}: {k} {e[k]!r} is not text')
    for k in ('greenlit', 'inspection_only'):                 # taken as truth values: "greenlit": "false" served the page on
        if e.get(k) is not None and not isinstance(e[k], bool):    # the inspection listener (review of 2026-12-08, item 5)
            raise RegistryError(f'{path}: {e["id"]}: {k} {e[k]!r} is not true or false')
    if e['kind'] == 'review':
        for k in ('code', 'argv'):
            if not e.get(k):
                raise RegistryError(f'{path}: {e["id"]}: a review page needs {k}')
        if not isinstance(e['code'], str):
            raise RegistryError(f'{path}: {e["id"]}: code {e["code"]!r} is not a path')
        if not isinstance(e['argv'], list) or not all(isinstance(a, str) for a in e['argv']):
            raise RegistryError(f'{path}: {e["id"]}: argv {e["argv"]!r} is not a list of texts')
        env = e.get('env')
        if env is not None and (not isinstance(env, dict) or not all(isinstance(k, str) and isinstance(v, str)
                                                                     for k, v in env.items())):
            raise RegistryError(f'{path}: {e["id"]}: env {env!r} is not an object of texts')
        if any(a in ('--port', '--inspect', '--host') for a in e['argv']):
            raise RegistryError(f'{path}: {e["id"]}: argv carries --port/--inspect/--host (the server sets them)')
        if 'lists' in e:
            raise RegistryError(f'{path}: {e["id"]}: "lists" is a static site\'s (a review page writes its lists itself)')
    else:
        if not e.get('root') or not isinstance(e['root'], str) or not os.path.isdir(e['root']):
            raise RegistryError(f'{path}: {e["id"]}: static root {e.get("root")!r} is not a directory')
        if 'lists' in e:
            ls = e['lists']
            if (not isinstance(ls, dict) or not re.fullmatch(r'[A-Za-z0-9_.-]+', str(ls.get('run') or ''))
                    or not isinstance(ls.get('ids'), str) or not ls['ids']):
                raise RegistryError(f'{path}: {e["id"]}: "lists" must be {{"run": a plain name, "ids": a file of the site}}: {ls!r}')
            rel = os.path.normpath(ls['ids'])
            if os.path.isabs(rel) or rel == '..' or rel.startswith('..' + os.sep):
                raise RegistryError(f'{path}: {e["id"]}: lists "ids" {ls["ids"]!r} is not a path inside the site')


# ---------------------------------------------------------------------------------------------------------------------------
# response rewriting
# ---------------------------------------------------------------------------------------------------------------------------

ROUTES = ('source/', 'band/', 'img', 'metrics.json', 'label', 'list')
HUB_URLS = ('http://localhost:8765/', 'http://localhost:8795/')
# Gregg 2026-10-27: the per-person review lists ("Add to Prioritized transient", "Add to Visibility Data Required") are written from
# the inspection listener as well - a page's POST /list and POST /list/user, and those of a static site that keeps lists
# (serve_request, static_list_request; Gregg 2026-11-19); every other write stays refused there
INSPECTION_WRITES = ('/list', '/list/user')


def inspection_write_ok(method, path):
    m = re.match(r'^/p/[A-Za-z0-9_.-]+(/[^?]*)$', path.split('?', 1)[0])
    return method == 'POST' and m is not None and m.group(1) in INSPECTION_WRITES


def _route_re():
    # an absolute path of one of the page's routes inside a quoted attribute or string: "/source/..", '/img?..', "/label";
    # a route that is a bare name must end there ('/img' not '/imgs/...')
    alt = '|'.join(re.escape(r) if r.endswith('/') else re.escape(r) + r'(?=[?"\'#/])' for r in ROUTES)
    return re.compile(r'(["\'])/(' + alt + r')')


_ROUTE_RE = _route_re()
_ROOT_RE = re.compile(r'(href=|action=)(["\'])/(["\'?#])')          # href="/", action='/', href="/?x" - the page's index
_PORT_RE = re.compile(r'http://(?:localhost|127\.0\.0\.1):(\d+)/')


# the filters script keys its cookie and its saved settings by the browser's port (review_filters.py: "var PORT = location.port
# || '80', LS = 'filters_v1', COOK = 'flt_' + PORT"); under one listener every page would share them and the server, which
# reads flt_<legacy port>, would never see a page's filters - so they are keyed by the page's legacy port instead
JS_PORT = "location.port || '80'"
JS_LS = "LS = 'filters_v1'"


class RewriteError(RuntimeError):
    pass


def rewrite_body(text, base, port_map, hub='/', legacy_port=None):
    """The page's HTML as served under base ('/p/<page_id>'): absolute paths of its routes and its index gain base, the URL of
    every registered legacy port becomes that page's path, the hub URLs become hub, and the filters script is keyed by the
    page's legacy port. Nothing else changes. Refuses a filters script it cannot key (the page code changed under it)."""
    if legacy_port is not None and 'flt_' in text:
        if JS_PORT not in text or JS_LS not in text:
            raise RewriteError(f'{base}: the filters script no longer reads {JS_PORT!r} / {JS_LS!r}: cannot key it per page')
        text = text.replace(JS_PORT, f"'{int(legacy_port)}'").replace(JS_LS, f"LS = 'filters_v1_{int(legacy_port)}'")
    def _port(m):
        pid = port_map.get(int(m.group(1)))
        return f'/p/{pid}/' if pid else m.group(0)
    text = _PORT_RE.sub(_port, text)
    text = _ROUTE_RE.sub(lambda m: f'{m.group(1)}{base}/{m.group(2)}', text)
    text = _ROOT_RE.sub(lambda m: f'{m.group(1)}{m.group(2)}{base}/{m.group(3)}', text)
    for h in HUB_URLS:                          # last: the hub's '/' is not the page's index
        text = text.replace(h, hub)
    return text


def rewrite_location(loc, base, port_map, hub='/'):
    if loc.startswith('/'):
        return base + loc
    return rewrite_body(loc, base, port_map, hub)


def rewrite_links(text, port_map, hub='/'):
    """A static page's HTML: only the URLs of registered legacy ports and the hub URLs change (its own links are relative)."""
    for h in HUB_URLS:
        text = text.replace(h, hub)
    return _PORT_RE.sub(lambda m: f'/p/{port_map[int(m.group(1))]}/' if int(m.group(1)) in port_map else m.group(0), text)


# ---------------------------------------------------------------------------------------------------------------------------
# pages: one module instance each, built by its own main()
# ---------------------------------------------------------------------------------------------------------------------------


class _Stop(Exception):
    pass


class _NoServer:
    def __init__(self, *a, **k):
        raise _Stop()


_BUILD_LOCK = threading.Lock()         # sys.argv and sys.path are process-wide during a build


def _port_for(entry, inspect):
    """The port the page ran on today: the inspection twin's port for the inspection listener when it had one."""
    return int((entry.get('inspection_legacy_port') if inspect else None) or entry.get('legacy_port') or 0)


def _argv_for(entry, inspect):
    """The page's argv; for the inspection listener with the inspection twin's title (added when the review server has none)."""
    a = list(entry['argv'])
    if inspect and entry.get('inspection_title'):
        if '--title' in a:
            a[a.index('--title') + 1] = entry['inspection_title']
        else:
            a += ['--title', entry['inspection_title']]
    return a


def build_key(entry):
    """What of a registry entry its build depends on: all of it but the hub's title and the inspection listener's greenlight
    (the server's own business)."""
    return json.dumps({k: v for k, v in (entry or {}).items() if k not in ('title', 'greenlit')}, sort_keys=True)


def entry_md5(entry):
    """The identity of what a page is built from: the md5 of its build_key (reported per page by /_status)."""
    return hashlib.md5(build_key(entry).encode()).hexdigest()


def hold_path(entry):
    """<run>/HOLD_FILE of a review page's entry (its --run), or None for an entry without --run."""
    a = (entry or {}).get('argv') or []
    i = a.index('--run') + 1 if '--run' in a else len(a)
    return os.path.join(a[i], HOLD_FILE) if i < len(a) else None


def hold_of(entry):
    """The page's publish hold: hold_path when the file exists (followed: a link to a lifted hold is no hold), else None."""
    p = hold_path(entry)
    return p if p and os.path.exists(p) else None


class Page:
    """A built page: its module instance, its App and its environment."""

    def __init__(self, entry, inspect, mod, env):
        self.entry, self.inspect, self.mod, self.env = entry, inspect, mod, env
        self.id = entry['id']
        self.base = f'/p/{self.id}'
        self.legacy_port = _port_for(entry, inspect)
        self.built = time.time()
        self.last_used = self.built
        self.build_s = self.prime_s = None
        self.build_start = None               # when its build started (Store._build): the build read the files after it
        self.gen = None                       # the registry generation its build started at (Store._build)
        self.labels_real = None               # its labels directory resolved when its build started (Store._build): a run
                                              # version switched since makes it no longer current for a POST (Store.moved)
        self.run_id = None                    # its run directory (--run, resolved) when its build started (run_identity; None:
                                              # no --run; RUN_UNKNOWN: not stat'ed then): another one at that path since
                                              # replaces it (Store.replaced)
        self.versions = None                  # [(R, vid)] of its run a page backend held for it (take_holds; its saved META)


_BUILDS = iter(range(1, 1 << 62))            # every build's module name is its own: a rebuilt page and the one it replaces coexist


def prepare_module(mod, code):
    """What a page module gets between its import and its main() - or, loaded from a saved state (page_state.load), before its
    state is read: the server stub, and its run's folder index guarded (page_index_guard.install)."""
    mod.ThreadingHTTPServer = _NoServer
    page_index_guard.install(mod, code, LOCK_DIR, open_lock)


def host_files():
    """{path relative to REPO_ROOT: md5} of the server's own modules this process loaded from its tree (two_port.py among them):
    a page backend reports them, and its front rebuilds it when its own tree's files differ (Backends._code_changed)."""
    out = {}
    root = os.path.realpath(REPO_ROOT) + os.sep
    for m in list(sys.modules.values()):
        f = getattr(m, '__file__', None) or ''
        rf = os.path.realpath(f) if f else ''
        if rf.startswith(root) and rf.endswith('.py'):
            try:
                out[os.path.relpath(rf, root)] = md5_file(rf)
            except OSError:
                pass
    return out


def build_page(entry, inspect, base_env):
    """Build one page exactly as its process starts today: module instance, the page's environment, main() with its argv. Its
    run's folder index is guarded (page_index_guard.install, between the import and main(): a stale index is rebuilt in parallel
    or the build refused with PageIndexStale, never read folder by folder)."""
    env = page_env(base_env, entry.get('env'))
    code = entry['code']
    name = f'_twoport_{entry["id"].replace("-", "_").replace(".", "_")}_{"i" if inspect else "r"}_{next(_BUILDS)}'
    with _BUILD_LOCK, _ENV.use(env):
        spec = importlib.util.spec_from_file_location(name, code)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        cdir = os.path.dirname(os.path.abspath(code))
        added = cdir not in sys.path
        if added:
            sys.path.insert(0, cdir)
        saved = sys.argv
        ok = False
        try:
            try:
                spec.loader.exec_module(mod)
            except SystemExit as exc:            # ... nor one that refuses on import: a build failure, never the end of a thread
                raise RuntimeError(f'{entry["id"]}: the page refused to load: {exc}') from None
            prepare_module(mod, code)
            sys.argv = [os.path.basename(code)] + _argv_for(entry, inspect) + (['--inspect'] if inspect else []) + \
                ['--port', str(_port_for(entry, inspect) or 1)]
            try:
                mod.main()
                raise RuntimeError(f'{entry["id"]}: main() returned without reaching its server')
            except _Stop:
                pass
            except SystemExit as exc:            # a page that refuses to start (sys.exit('REFUSING: ...')) never exits the server
                raise RuntimeError(f'{entry["id"]}: the page refused to start: {exc}') from None
            if getattr(getattr(mod, 'Handler', None), 'app', None) is None:
                raise RuntimeError(f'{entry["id"]}: built, but its Handler has no app')
            ok = True
        finally:
            sys.argv = saved
            if added:
                try:
                    sys.path.remove(cdir)
                except ValueError:
                    pass
            if not ok:                           # a failed build leaves no module behind (every build's name is its own)
                sys.modules.pop(name, None)
    return Page(entry, inspect, mod, env)


def prime_page(pg):
    """The indices a page builds on its first source request, built now (the page's App.prime, when its code has one), under the
    page's environment as a request runs (WEB SPEED step 2, 2026-10-30: the 1-minute combined Stokes V view spent 40 s of its first
    source page in the sibling and rejected-source indices). A failure is reported and the page still serves: the index is then
    built on first use, as before."""
    fn = getattr(getattr(pg.mod.Handler, 'app', None), 'prime', None)
    if fn is None:
        return
    t = time.time()
    try:
        with _ENV.use(pg.env):
            fn()
    except (Exception, SystemExit) as exc:                 # noqa: BLE001 - the page serves without its indices built
        print(f'two-port: {pg.id}: prime failed ({type(exc).__name__}: {exc}); its indices build on first use', flush=True)
    pg.prime_s = round(time.time() - t, 1)


# ---------------------------------------------------------------------------------------------------------------------------
# one request through the page's own Handler
# ---------------------------------------------------------------------------------------------------------------------------


class _FakeServer:
    def __init__(self, port):
        self.server_port = port
        self.server_address = ('127.0.0.1', port)


def run_request(page, method, path, headers, body=b''):
    """(status, [(header, value)], body bytes) of the page module's Handler for one request, on a fake socket. Under design B a
    POST is first read against this build's identities and a served page's forms carry the identity's stable ID
    (lib/serve/label_identity.py: a label lands on the identity it was made on, or is refused with nothing recorded), and a
    source page opens with its cross-Stokes link (lib/serve/stokes_banner.py)."""
    maps = label_identity.page_maps(page)
    if method == 'POST' and maps[0]:
        sent = body
        cp = label_identity.conflicts_path(page)
        body, refused, _what = label_identity.resolve(
            path, body, maps, merges=label_identity.merge_map(page), held=lambda sid: label_identity.held_verdicts(page, sid),
            record=(lambda rec: label_identity.append_conflict(cp, rec)) if cp else None)
        if refused is not None:
            return refused
        if body is not sent:                     # source_id rewritten: the Handler reads Content-Length bytes
            headers = {k: v for k, v in (headers or {}).items() if k.lower() != 'content-length'}
    H = page.mod.Handler
    h = H.__new__(H)
    h.server = _FakeServer(page.legacy_port)
    h.client_address = ('127.0.0.1', 0)
    h.command, h.path, h.request_version = method, path, 'HTTP/1.1'
    h.requestline = f'{method} {path} HTTP/1.1'
    h.close_connection = True
    msg = email.message.Message()
    for k, v in (headers or {}).items():
        msg[k] = v
    if body and 'Content-Length' not in msg:
        msg['Content-Length'] = str(len(body))
    h.headers = msg
    h.rfile, h.wfile = io.BytesIO(body), io.BytesIO()
    with _ENV.use(page.env):
        getattr(h, 'do_' + method)()
        if hasattr(h, '_headers_buffer') and h._headers_buffer:
            h.flush_headers()
    raw = h.wfile.getvalue()
    head, _, payload = raw.partition(b'\r\n\r\n')
    lines = head.decode('iso-8859-1').split('\r\n')
    status = int(lines[0].split()[1])
    hdrs = [tuple(x.split(': ', 1)) for x in lines[1:] if ': ' in x]
    if maps[0] and method == 'GET' and dict((k.lower(), v) for k, v in hdrs).get('content-type', '').startswith('text/html'):
        text = payload.decode('utf-8')
        if status == 200:
            text = stokes_banner.insert(page, path, text, maps[0], first=(label_identity.ambiguous_html, audit_note.html_for))
        stamped = label_identity.stamp(text, maps[0]).encode('utf-8')
        if stamped != payload:
            payload = stamped
            hdrs = [(k, str(len(payload)) if k.lower() == 'content-length' else v) for k, v in hdrs]
    return status, hdrs, payload


# ---------------------------------------------------------------------------------------------------------------------------
# code trees
# ---------------------------------------------------------------------------------------------------------------------------


def tree_of(entry):
    """A review page's code tree: the directory of its code, symlinks resolved."""
    return os.path.dirname(os.path.realpath(entry['code']))


def md5_file(path):
    h = hashlib.md5()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


_PY_ROOTS = tuple(sorted({os.path.realpath(x) + os.sep for x in (sys.prefix, sys.base_prefix, sys.exec_prefix)}))


def project_modules():
    """{name: realpath} of every module in sys.modules loaded from a .py file outside the Python installation - the project
    code a page imported (its tree's helpers, clv15, the exopipe package) - the page modules themselves excluded."""
    out = {}
    for name, mod in list(sys.modules.items()):
        f = getattr(mod, '__file__', None) or ''
        if not f or name.startswith('_twoport_') or name in ('__main__', '__mp_main__'):
            continue
        rf = os.path.realpath(f)
        if rf.startswith(_PY_ROOTS) or not rf.endswith('.py'):
            continue
        out[name] = rf
    return out


class LockPermissionError(PermissionError):
    """A lock file this process may not open (open_lock): the message names the file, its owner, group and mode."""


def _owner(path):
    try:
        import grp
        import pwd
        st = os.stat(path)
        try:
            u = pwd.getpwuid(st.st_uid).pw_name
        except KeyError:
            u = str(st.st_uid)
        try:
            g = grp.getgrgid(st.st_gid).gr_name
        except KeyError:
            g = str(st.st_gid)
        return f'{path} owned by {u}:{g}, mode {oct(st.st_mode & 0o7777)}'
    except OSError as e:
        return f'{path} ({e.strerror})'


def open_lock(p):
    """A descriptor of the lock file ``p`` (O_RDWR, close-on-exec), created GROUP-WRITABLE: mode 0o664 set explicitly (the
    umask does not decide it), its directory created setgid (0o2775) so the file takes the directory's group - the serve and
    the review hub may run as different users of one group. LockPermissionError naming the file (or the directory that
    refuses it) and its owner when it cannot be opened."""
    d = os.path.dirname(p)
    try:
        if not os.path.isdir(d):
            os.makedirs(d, exist_ok=True)
            with contextlib.suppress(OSError):
                if os.stat(d).st_uid == os.geteuid():
                    os.chmod(d, 0o2775)
        fd = os.open(p, os.O_RDWR | os.O_CREAT | os.O_CLOEXEC, 0o664)
    except PermissionError as e:
        who = _owner(p if os.path.exists(p) else d)
        raise LockPermissionError(f'lock {p} cannot be opened by {_whoami()} ({e.strerror}): {who} - the lock files of the '
                                  f'judgement journals must be writable by the serve and the review hub '
                                  f'(group-writable)') from None
    with contextlib.suppress(OSError):
        st = os.fstat(fd)
        if st.st_uid == os.geteuid() and (st.st_mode & 0o777) != 0o664:
            os.fchmod(fd, 0o664)
    return fd


def _whoami():
    try:
        import pwd
        return pwd.getpwuid(os.geteuid()).pw_name
    except (ImportError, KeyError):
        return str(os.geteuid())


def journal_lock_file(R, rel):
    """The journal lock of the labels directory ``rel`` (relative to the run) of every version under versions root R."""
    return os.path.join(R, 'locks', 'journal_' + '__'.join(p for p in os.path.normpath(rel).split(os.sep) if p) + '.lock')


def in_version(path):
    """(versions root R, vid, path relative to the run) when ``path`` resolves into a version of a versioned run
    (<R>/<vid>/<name>/<rel>, R = <name>VERSIONS_SUFFIX), else None."""
    parts = os.path.realpath(path).split(os.sep)
    for i in range(1, len(parts) - 2):
        if parts[i] == parts[i + 2] + VERSIONS_SUFFIX and VERSION_ID_RE.match(parts[i + 1]):
            return os.sep.join(parts[:i + 1]), parts[i + 1], os.sep.join(parts[i + 3:])
    return None


def page_token(labels_real):
    """The token of the version a page was built on (its labels directory resolved at its build), or None for a page whose
    labels directory is not in a version (no token: its forms are not stamped)."""
    if not labels_real or in_version(labels_real) is None:
        return None
    return hashlib.md5(labels_real.encode()).hexdigest()[:16]


_LABEL_FORM_RE = re.compile(r'(<form\b[^>]*\baction="[^"]*/label(?:\?[^"]*)?"[^>]*>)', re.I)
_TOKEN_RE = re.compile(r'(?:^|&)' + PAGE_TOKEN_FIELD + r'=([^&]*)')


def stamp_label_forms(text, token):
    """The page HTML with the hidden field PAGE_TOKEN_FIELD=token in every label form (action .../label)."""
    if not token:
        return text
    field = f'<input type="hidden" name="{PAGE_TOKEN_FIELD}" value="{token}">'
    return _LABEL_FORM_RE.sub(lambda m: m.group(1) + field, text)


def split_page_token(body):
    """(token or None, the form body without it) of an urlencoded label POST."""
    try:
        text = (body or b'').decode('ascii')
    except UnicodeDecodeError:
        return None, body
    m = _TOKEN_RE.search(text)
    if not m:
        return None, body
    rest = (text[:m.start()] + text[m.end():]).lstrip('&')
    return urllib.parse.unquote_plus(m.group(1)), rest.encode('ascii')


def journal_lock_path(labels_dir):
    """The journal lock of a labels directory of a VERSIONED run (lib/serve/versions.py), or None: for a directory inside a
    version, <R>/<vid>/<name>/<rel> with R = <name>VERSIONS_SUFFIX, and for one inside a run whose versions root R =
    <run>VERSIONS_SUFFIX exists beside it (a legacy run its first switch adopts), journal_lock_file(R, rel) - ONE file for
    every version of the run, the file versions.journal_locks holds across a switch and the catch-up of the old version's
    lines."""
    iv = in_version(labels_dir)
    if iv is not None and iv[2]:
        return journal_lock_file(iv[0], iv[2])
    parts = os.path.realpath(labels_dir).split(os.sep)
    for k in range(len(parts) - 1, 1, -1):
        R = os.sep.join(parts[:k]) + VERSIONS_SUFFIX
        if os.path.isdir(R):
            return journal_lock_file(R, os.sep.join(parts[k:]))
    return None


class LabelsBusy(RuntimeError):
    """A labels lock not obtained within the POST's wait (post_lock): the message names the lock file."""


def labels_lock_path(labels_dir):
    """THE LABELS LOCK of a labels directory, the file every writer of its judgement journal locks for the whole
    read-modify-write: for a versioned run its journal lock (journal_lock_path: one file for every version, the file the
    pointer switch and the catch-up hold - a file inside a version would also be a file its sealed manifest does not list);
    else <labels-dir>/LABELS_LOCK_NAME, beside the journal (classify_transients' review lists lock <lists-dir>/.lock the same
    way)."""
    return journal_lock_path(labels_dir) or os.path.join(labels_dir, LABELS_LOCK_NAME)


def _flock_within(fd, path, wait_s):
    """flock(fd, LOCK_EX), waiting at most wait_s (None: no limit); LabelsBusy past it."""
    if wait_s is None:
        fcntl.flock(fd, fcntl.LOCK_EX)
        return
    t_end = time.time() + wait_s
    while True:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return
        except BlockingIOError:
            if time.time() >= t_end:
                raise LabelsBusy(f'the labels lock {path} is held by another writer for more than {wait_s:.0f} s') from None
            time.sleep(0.05)


@contextlib.contextmanager
def post_lock(labels_dir, wait_s=None):
    """POSTs to one labels directory, one at a time across every process (the pages of a run are separate backends) and every
    thread (an flock is held per open file description): the labels lock (labels_lock_path), then, when it exists on this node,
    the LEGACY lock named by the directory in LOCK_DIR (the lock of a hub running older code: both exclude it). Held for the
    whole read-modify-write of the journal (run_request: the identity check reads the journal's verdicts, the page appends).
    Each lock is waited for at most wait_s (None: no limit), then LabelsBusy. Yields the journal lock path (None: not a
    versioned run). LockPermissionError when a lock cannot be opened."""
    p = journal_lock_path(labels_dir)
    legacy = os.path.join(LOCK_DIR, hashlib.md5(labels_dir.encode()).hexdigest() + '.lock')
    paths = [labels_lock_path(labels_dir)] + ([legacy] if os.path.exists(legacy) else [])
    fds = []
    try:
        for q in paths:
            fd = open_lock(q)
            fds.append(fd)
            _flock_within(fd, q, wait_s)
        yield p
    finally:
        for fd in reversed(fds):
            with contextlib.suppress(OSError):
                fcntl.flock(fd, fcntl.LOCK_UN)
            os.close(fd)


# ---------------------------------------------------------------------------------------------------------------------------
# the version holds of the built pages (lib/serve/versions.py HOLDS, RETENTION: retire never deletes a held version)
# ---------------------------------------------------------------------------------------------------------------------------
# A page backend holds every version its page reads - in every versioned root a path argument of its entry resolves into
# (entry_paths: --run, --labels-dir, --sibling, ...) - with R/<vid>/holds/page_<host>_<page>_<listener>_<pid>_<start>.json
# (take_holds), a record of kind HOLD_KIND naming the backend (pid, start time) and the page's saved state (state_path). The
# hold is LIVE (page_hold_status) while that backend runs, or while that saved state references the version (a crash
# replacement loads it) for at most HOLD_STATE_MAX_S after the hold's last refresh; a hold of another host is live while its
# lease is fresh (HOLD_LEASE_S: each front's sweep refreshes the holds of the running backends of its host). So a page built
# on version A keeps A after B is published, until a rebuild on B is swapped in, its state replaces A's (or the state is
# deleted) and the backend that built on A has ended. A hold is taken under the versions root's lock (waited for at most
# HOLD_LOCK_WAIT_S), the lock retire's apply re-derives its plan and renames under: retire's apply sees the hold, or the hold
# is taken on a version still there (VersionGone otherwise). A stale hold never becomes live again by itself: the pid with
# its start time names one process, and a later state that references the version is written by a backend that held it
# under the lock first. Expiry is safe: a restore whose version is gone is refused (VersionGone) and the page built instead.
HOLD_KIND = 'page'                       # versions.retention: a hold of this kind is judged by page_hold_status
HOLD_SWEEP_S = 300.0                     # s between the front's rounds over the page holds (Backends._holds_round)
HOLD_LOCK_WAIT_S = 120.0                 # s a hold waits for the versions root's lock (a switch verifies under it); then the
                                         # build or restore fails naming the lock's holder (the old build serves on)
HOLD_LEASE_S = 3600.0                    # s a hold of another host stays live after its last refresh (its front's sweep)
HOLD_STATE_MAX_S = 7 * 86400.0           # s a hold kept only by its saved state (its backend ended) stays live after its
                                         # last refresh


class VersionGone(RuntimeError):
    """A version a page would read (a saved state's) is no longer under its versions root (retired), or a path names none."""


class HoldFailed(RuntimeError):
    """A hold could not be taken: the versions root's lock not obtained within HOLD_LOCK_WAIT_S, or permission denied."""


def entry_paths(entry):
    """The absolute paths in a review page's entry (its argv): what its page may read. An argument that is a path; '--x=/p';
    and the path parts of a compound argument whose parts are separated by ':' (--sibling PORT:/path:LABEL)."""
    out = []
    for a in (entry.get('argv') if isinstance(entry, dict) else None) or []:
        a = str(a)
        a = a.split('=', 1)[1] if a.startswith('-') and '=' in a else a
        for p in [a] if a.startswith(os.sep) else a.split(':'):
            if p.startswith(os.sep) and p not in out:
                out.append(p)
    return out


def version_of(path):
    """(versions root R, vid) of the version ``path`` resolves into now (in_version), or None (not a versioned run)."""
    iv = in_version(path) if path else None
    return (iv[0], iv[1]) if iv else None


def entry_versions(entry):
    """{(R, vid)} the path arguments of ``entry`` resolve into now."""
    return {v for v in map(version_of, entry_paths(entry)) if v}


def meta_versions(meta):
    """{(R, vid)} a saved page reads, from its META: 'versions' (what its build held), else - a page saved by a backend that
    held nothing (before page holds) - the version of its labels directory resolved at its build ('labels_real'), when its
    entry's path arguments resolve into that versions root only (else none: a restore of it is refused, Store._restore)."""
    if meta.get('versions') is not None:
        return {(str(r), str(v)) for r, v in meta['versions']}
    v = version_of(meta.get('labels_real'))
    return {v} if v and {R for R, _v in entry_versions(meta.get('entry'))} == {v[0]} else set()


_STATE_VERSIONS = {}                     # state file -> ((inode, size, mtime ns), its meta_versions)


def state_versions(path):
    """meta_versions of the saved page ``path``: set() when there is none or it is no saved page (a load would refuse it);
    None when it exists but cannot be read here (counted as referencing: page_hold_status keeps the version)."""
    try:
        st = os.stat(path)
    except FileNotFoundError:
        return set()
    except OSError:
        return None
    sig = (st.st_ino, st.st_size, st.st_mtime_ns)
    hit = _STATE_VERSIONS.get(path)
    if hit is not None and hit[0] == sig:
        return hit[1]
    try:
        out = meta_versions(page_state.read_meta(path))
    except FileNotFoundError:
        return set()
    except OSError:
        return None
    except Exception:                                          # noqa: BLE001 - not a saved page: nothing loads it
        out = set()
    if len(_STATE_VERSIONS) > 4096:
        _STATE_VERSIONS.clear()
    _STATE_VERSIONS[path] = (sig, out)
    return out


def _hold_runs(h):
    """True when the backend of the page hold ``h`` runs (this host: its pid with its start time)."""
    pid, start = h.get('pid'), h.get('start')
    return h.get('host') == socket.gethostname() and pid is not None and start is not None and proc_start_ticks(pid) == start


def page_hold_status(h, R, vid, path=None):
    """(live, why) of the page hold ``h`` (its file ``path``, whose modification time is its last refresh) of version vid of
    versions root R. Live: its backend runs (this host); or, for HOLD_STATE_MAX_S after its last refresh, its saved state
    references the version (state_versions; a state that cannot be read here counts); a hold of another host while its
    lease is fresh (HOLD_LEASE_S). ``why`` names what decided."""
    try:
        age = time.time() - os.stat(path).st_mtime if path else 0.0
    except OSError:
        return False, f'its hold file {path} is gone'
    host = h.get('host')
    if host != socket.gethostname():
        if age < HOLD_LEASE_S:
            return True, f'a backend on {host}, its lease refreshed {age:.0f} s ago'
        return False, (f'a backend on {host} whose lease expired ({age:.0f} s since its last refresh, more than '
                       f'{HOLD_LEASE_S:.0f} s)')
    if _hold_runs(h):
        return True, f'its backend pid {h.get("pid")} runs'
    st = h.get('state')
    vs = state_versions(st) if st else set()
    if vs is None or (os.path.realpath(R), vid) in {(os.path.realpath(r), v) for r, v in vs}:
        what = f'its saved state {st} ' + ('cannot be read here' if vs is None else 'references it')
        if age < HOLD_STATE_MAX_S:
            return True, f'its backend ended; {what}'
        return False, f'expired: its backend ended and {what}, unrefreshed for {age / 86400:.1f} d'
    return False, f'stale: its backend ended and its saved state {st} does not reference it'


def page_hold_live(h, R, vid, path=None):
    """page_hold_status's verdict alone."""
    return page_hold_status(h, R, vid, path)[0]


def holds_dir(vdir):
    """<vdir>/holds, created group-writable (setgid 0o2775, as open_lock's directories: the serve, the hub and the retire may
    run as different users of one group, and retire deletes the directory with its version). HoldFailed naming the path and
    this process's uid when it cannot be created."""
    d = os.path.join(vdir, 'holds')
    if not os.path.isdir(d):
        try:
            os.makedirs(d, exist_ok=True)
        except PermissionError as exc:
            raise HoldFailed(f'{d} cannot be created by uid {os.geteuid()}: {exc.strerror}; {_dir_text(vdir)}') from None
        with contextlib.suppress(OSError):
            if os.stat(d).st_uid == os.geteuid():
                os.chmod(d, 0o2775)
    return d


def _dir_text(d):
    """'<d>: owner NAME (uid), group NAME (gid), mode 0oNNNN; this process's groups [...]' - for a permission error."""
    import grp
    import pwd
    try:
        st = os.stat(d)
    except OSError as exc:
        return f'{d}: {exc.strerror}'
    u, g = '?', '?'
    with contextlib.suppress(KeyError):
        u = pwd.getpwuid(st.st_uid).pw_name
    with contextlib.suppress(KeyError):
        g = grp.getgrgid(st.st_gid).gr_name
    return (f'{d}: owner {u} ({st.st_uid}), group {g} ({st.st_gid}), mode {oct(st.st_mode & 0o7777)}; this process\'s '
            f'groups {sorted(os.getgroups())}')


def lock_holders(path):
    """Who holds the flock on ``path`` on this host (/proc/locks): 'pid N (its command)', or that none is seen here."""
    try:
        st = os.stat(path)
        key = f'{os.major(st.st_dev):02x}:{os.minor(st.st_dev):02x}:{st.st_ino}'
        with open('/proc/locks') as f:
            pids = sorted({int(p[4]) for p in (x.split() for x in f) if len(p) > 5 and p[1] == 'FLOCK' and p[5] == key})
    except (OSError, ValueError):
        pids = []
    if not pids:
        return 'a process not seen on this host (/proc/locks)'
    return ', '.join(f'pid {p} ({" ".join(proc_cmdline(p))[:160] or "?"})' for p in pids)


@contextlib.contextmanager
def _root_lock(R, wait_s=None):
    """R/.lock exclusive (versions._lock: switch and retire's apply hold it), waited for at most wait_s (default
    HOLD_LOCK_WAIT_S); HoldFailed past it, naming the lock's holder."""
    if not os.path.isdir(R):
        raise VersionGone(f'versions root {R} does not exist')
    path = os.path.join(R, '.lock')
    wait_s = HOLD_LOCK_WAIT_S if wait_s is None else float(wait_s)
    fd = open_lock(path)
    try:
        t_end = time.time() + wait_s
        while True:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if time.time() >= t_end:
                    raise HoldFailed(f'the versions lock {path} is held for more than {wait_s:.0f} s by '
                                     f'{lock_holders(path)}') from None
                time.sleep(0.1)
        yield
    finally:
        with contextlib.suppress(OSError):
            fcntl.flock(fd, fcntl.LOCK_UN)
        os.close(fd)


def hold_name(rec):
    """The hold file name of the hold record ``rec``: host, page, listener, pid and the process's start time (a pid used again
    by another process names another file), '_front' when the front holds for an adopted backend (Backends._holds_round)."""
    s = f'page_{rec["host"]}_{rec["page"]}_{rec["listener"]}_{rec["pid"]}_{rec["start"]}'
    return re.sub(r'[^A-Za-z0-9._-]', '_', s) + ('_front' if rec.get('front') else '') + '.json'


def _write_hold(R, vid, rec):
    """The hold file of ``rec`` in version vid (under R's lock); an existing one of the same name - the same process - is kept.
    Returns (its path, whether it was written now)."""
    vdir = os.path.join(R, vid)
    if not os.path.isdir(vdir):
        raise VersionGone(f'version {vid} of {R} is no longer there (retired)')
    d = holds_dir(vdir)
    name = hold_name(rec)
    path = os.path.join(d, name)
    if os.path.exists(path):
        return path, False
    tmp = os.path.join(d, f'.{name}.{os.getpid()}.tmp')        # a dot name: versions.Version.holds never reads it
    try:
        with open(tmp, 'w') as f:
            json.dump(rec, f, sort_keys=True)
            f.flush()
            os.fsync(f.fileno())
        with contextlib.suppress(OSError):
            os.chmod(tmp, 0o664)
        os.replace(tmp, path)
    except PermissionError as exc:
        raise HoldFailed(f'{path} cannot be written by uid {os.geteuid()}: {exc.strerror}; {_dir_text(d)}') from None
    finally:
        with contextlib.suppress(OSError):
            os.unlink(tmp)
    return path, True


def _log_size(R):
    try:
        return os.path.getsize(os.path.join(R, 'POINTER_LOG.jsonl'))
    except OSError:
        return 0


def take_holds(page, listener, state, paths=(), versions=None, every=False, since=None, pid=None, start=None, front=False):
    """Hold, under each versions root's lock (_root_lock: the lock retire's apply decides and renames under - a hold is seen
    by it or taken on a version still there), for the page backend ``pid`` (default this process; ``start``: its start time)
    and its page's saved state ``state``: the versions the path arguments ``paths`` resolve into now; with ``since`` ({R: an
    offset of R/POINTER_LOG.jsonl} an earlier call returned) also every version a switch logged since then pointed at; with
    ``every``, every version of their roots; or each of ``versions`` ({(R, vid)}: a saved state's). VersionGone when one is
    gone; HoldFailed when the lock is not obtained in time or a hold cannot be written. ``front``: the front holds for an
    adopted backend. Returns ([(R, vid, hold file)], {R: the log's size now}) - ([], {}) when no path is versioned. No hold this
    call wrote is left when it raises."""
    rec = {'kind': HOLD_KIND, 'page': page, 'listener': listener, 'state': state, 'host': socket.gethostname(),
           'pid': os.getpid() if pid is None else pid, 'utc': _utc(time.time()), 'front': bool(front),
           'note': f'two-port page {page} ({listener})' + (f', held by its front pid {os.getpid()}' if front else '')}
    rec['start'] = proc_start_ticks(rec['pid']) if start is None else start
    if versions is not None:
        roots = sorted({R for R, _v in versions})
    else:
        roots = sorted({v[0] for v in map(version_of, paths) if v})
    out, new, sizes = [], [], {}
    try:
        for R in roots:
            with _root_lock(R):
                if versions is not None:
                    want = {vid for r, vid in versions if r == R}
                elif every:
                    want = {x for x in os.listdir(R) if VERSION_ID_RE.match(x) and os.path.isdir(os.path.join(R, x))}
                else:
                    want = {v[1] for v in map(version_of, paths) if v and v[0] == R}
                    if since is not None and R in since:
                        with contextlib.suppress(FileNotFoundError):
                            with open(os.path.join(R, 'POINTER_LOG.jsonl')) as f:
                                f.seek(since[R])
                                for line in f:
                                    with contextlib.suppress(ValueError):
                                        want.add(json.loads(line).get('to'))
                    want.discard(None)
                    if not want:
                        raise VersionGone(f'no path of page {page} names a version of {R} now')
                for vid in sorted(want):
                    path, made = _write_hold(R, vid, rec)
                    out.append((R, vid, path))
                    new += [path] if made else []
                sizes[R] = _log_size(R)
    except BaseException:
        release_holds(new)
        raise
    return out, sizes


def release_holds(paths, stale_only=False):
    """Remove hold files (``stale_only``: only those no longer live, page_hold_status). Returns the paths removed."""
    gone = []
    for p in paths:
        try:
            if stale_only:
                with open(p) as f:
                    h = json.load(f)
                vdir = os.path.dirname(os.path.dirname(p))
                if h.get('kind') != HOLD_KIND or page_hold_live(h, os.path.dirname(vdir), os.path.basename(vdir), p):
                    continue
            os.unlink(p)
            gone.append(p)
        except (OSError, ValueError):
            continue
    return gone


def _host_holds(roots, pre):
    """[(R, vid, hold file)] of the page holds of this host whose names start with ``pre`` in every version of ``roots``."""
    pre, out = re.sub(r'[^A-Za-z0-9._-]', '_', f'page_{socket.gethostname()}_{pre}'), []
    for R in sorted(roots):
        try:
            vids = [x for x in os.listdir(R) if VERSION_ID_RE.match(x)]
        except OSError:
            continue
        for vid in vids:
            d = os.path.join(R, vid, 'holds')
            with contextlib.suppress(OSError):
                out += [(R, vid, os.path.join(d, f)) for f in os.listdir(d) if f.startswith(pre) and f.endswith('.json')]
    return out


def sweep_page_holds(roots):
    """This host's page holds in every version of the versions roots ``roots``: a hold whose backend runs is refreshed (its
    lease, HOLD_LEASE_S: its file's modification time), one no longer live is removed. Returns the paths removed."""
    gone = []
    for R, vid, p in _host_holds(roots, ''):
        try:
            with open(p) as f:
                h = json.load(f)
        except (OSError, ValueError):
            continue
        if h.get('kind') != HOLD_KIND:
            continue
        if _hold_runs(h):
            with contextlib.suppress(OSError):
                os.utime(p)
        elif not page_hold_live(h, R, vid, p):
            with contextlib.suppress(OSError):
                os.unlink(p)
                gone.append(p)
    return gone


def drop_front_holds(roots, page, listeners, pid, start):
    """Remove the holds the front took for the backend (page, pid, start) - its report shows it holds what it reads itself.
    Returns the paths removed."""
    names = {hold_name({'host': socket.gethostname(), 'page': page, 'listener': lst, 'pid': pid, 'start': start,
                        'front': True}) for lst in listeners}
    gone = []
    for _R, _vid, p in _host_holds(roots, f'{page}_'):
        if os.path.basename(p) in names:
            with contextlib.suppress(OSError):
                os.unlink(p)
                gone.append(p)
    return gone


# ---------------------------------------------------------------------------------------------------------------------------
# the page store
# ---------------------------------------------------------------------------------------------------------------------------


class Building(Exception):
    """The page is being built and was not ready within the request's wait (Store.get): .since is when its build started."""

    def __init__(self, pid, since):
        super().__init__(f'{pid}: being built since {_utc(since)}')
        self.pid, self.since = pid, since


class Moved(RuntimeError):
    """A label POST to a pinned page whose run was switched to another version since its build (Store.moved): nothing is
    written; its front builds the page of the new version in a new backend."""

    def __init__(self, pid):
        super().__init__(f'{pid}: its run was switched to another version (or replaced) since this page was built')
        self.pid = pid


def state_path(state_dir, key):
    """The saved state of the page that serves key = (page id, inspect): <state_dir>/<page>_<review|inspection>.pkl."""
    return os.path.join(state_dir, f'{key[0]}_{"inspection" if key[1] else "review"}.pkl')


def save_path(state_dir, key):
    """Where a backend saves key after its build: state_path with its own pid (promoted to state_path by its front when it
    serves, Backends._swap; a backend that never serves leaves the page's saved state as it was)."""
    return state_path(state_dir, key)[:-len('.pkl')] + f'.{os.getpid()}.pkl'


def index_sig(pg):
    """The page's run's page-index manifest now (page_index_guard._manifest_sig: inode, size, mtime ns), or None for a page
    without an index (its module has no _page_index, or its argv no --run)."""
    if not callable(getattr(pg.mod, '_page_index', None)):
        return None
    a = pg.entry.get('argv') or []
    if '--run' not in a:
        return None
    run = os.path.realpath(a[a.index('--run') + 1])
    sig = page_index_guard._manifest_sig(page_index_guard.index_dir(run, pg.env))
    return list(sig) if sig else None


RUN_UNKNOWN = 'unknown'                      # run_identity of a run that cannot be stat'ed


def has_run(entry):
    return '--run' in (entry.get('argv') or [])


def run_identity(entry):
    """The entry's run directory (its --run, resolved): its inode number (st_ino; the device number is left out, as it can
    change across a remount); None for an entry without --run; RUN_UNKNOWN when the run cannot be stat'ed now (absent between
    the two renames of a swap, gone, or a file-system error)."""
    a = entry.get('argv') or []
    if '--run' not in a:
        return None
    try:
        return os.stat(os.path.realpath(a[a.index('--run') + 1])).st_ino
    except OSError:
        return RUN_UNKNOWN


class BuildFailed(RuntimeError):
    """The page's build failed (Store.get): the text of the failure; .index_stale when its run's folder index is stale
    (page_index_guard.PageIndexStale), .command what rebuilds it."""

    def __init__(self, text, index_stale=False, command=''):
        super().__init__(text)
        self.index_stale, self.command = index_stale, command


def _utc(t):
    return time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime(t)) if t else None


class _Build:
    """One build under way: its event (set when it ended), when it started, whether a request started it, and the page it
    built (given to the request that started it, also when its entry changed meanwhile and nobody else may have it)."""

    def __init__(self, fg):
        self.ev, self.t, self.fg, self.result = threading.Event(), time.time(), fg, None


class Store:
    """Pages built on first request and kept while used. A page requested within keep_s is never evicted; past max_pages the
    least recently used page goes. At a registry change every built page is rebuilt; until its rebuild is done, the page built
    before answers its requests, unless its own entry changed (reload). A request's build runs in a builder thread: the request
    waits for it at most build_wait_s, then Building (answered 503) while the build goes on.
    A PINNED store (``pinned``: a page backend, serve_backend) builds its page's listeners ONCE, when it starts (build_eager),
    and never again: a registry change, a version switch or new code never drops, rebuilds or evicts what it built - its front
    starts a new backend for the page, builds it in the background and swaps it in when it answers (Backends). A request it
    cannot answer from its builds gets Building (still being built), BuildFailed, or Moved (a label POST after its run was
    switched to another version)."""

    REBUILD_GRACE_S = 30.0                    # the rebuild thread starts this long after a registry change (see _rebuild_loop)
    REBUILD_QUIET_S = 10.0                    # ... and this long after the last build a request waited for

    def __init__(self, registry_path, base_env=None, max_pages=80, keep_s=1800, tree=None, builds=True, publish_hold=False,
                 lists_dir=None, page=None, build_wait_s=BUILD_WAIT_S, pinned=False, fallback=None):
        install_env()
        self.fallback = fallback              # a backend's: its front's registry snapshot (REG_SNAPSHOT), read when the registry
                                              # file cannot be read at its start
        self.before = fallback                # the registry snapshot that holds the entry of before of an entry refused with
                                              # none read before (a backend's start; a front's: Backends, take_before)
        self.refused_kept = set()             # pages whose entry is refused now, served on their entry of before (no rebuild)
        self.checks = {}                      # key -> {'moved', 'replaced', 'index_now'}: a backend's file checks, made off its
                                              # reply path
        self.checks_t = None                  # ... when the last round of them ended (check_now)
        self.checks_s = None                  # ... how long it took
        self.checks_start = None              # ... when the round under way started (None: none under way)
        self.check_every_s = None             # ... s between two rounds (start_checks)
        self.lists_dir = lists_dir            # the per-person lists a static site with "lists" writes (None: those routes answer 503)
        self.publish_hold = bool(publish_hold)                 # the publish hold option (off: production, a banner only)
        self.tree = os.path.realpath(tree) if tree else None   # a backend builds the pages of this code tree only
        self.page = page                                       # ... and of this page only (a backend per page)
        self.builds = builds                                   # the front builds none
        self.build_wait_s = build_wait_s      # s a request waits for a build (None: until it ends - an in-process caller)
        self.pinned = bool(pinned)            # builds once, never rebuilds (a page backend; see the class docstring)
        self.want = []                        # the keys it builds (build_eager)
        self.saved = {}                       # key -> its saved state (page_state.save: path, bytes, save_s) or its error
        self.restored = {}                    # key -> how it was loaded from a saved state (load_s, from), or why not
        self.state_dir = None                 # where a pinned store saves its pages (build_eager): its holds name the state
        self.holds = {}                       # key -> [(R, vid, hold file)]: a pinned store's version holds (take_holds), kept
                                              # until the process ends (live after it while its saved state references them)
        self.index_sig = {}                   # key -> its run's page-index manifest when its build ended (page_index_guard)
        self.reg_built = {}                   # key -> the registry state (registry_state) its build read its entry from
        self.host = {}                        # the server's own files this process runs ({path in REPO_ROOT: md5}, host_files)
        self.code_report = {}                 # (page_id, inspect) -> {'code': [path, md5], 'helpers': {name: [path, md5]}}
        self._mod_md5 = {}                    # id(module) -> (module, path, md5) when first seen: the bytes it was imported from
        self.registry_path = registry_path
        self.base_env = dict(base_env if base_env is not None else _ENV._base)
        self.max_pages, self.keep_s = max_pages, keep_s
        self.lock = threading.RLock()
        self.pages = {}                       # (page_id, inspect) -> Page
        self.building = {}                    # (page_id, inspect) -> _Build under way
        self.errors = {}                      # (page_id, inspect) -> text of the last build failure
        self.error_info = {}                  # (page_id, inspect) -> {'t', 'entry'}: when, and the entry_md5 it was built from;
                                              # 'index_stale' and 'command' for a stale folder index (page_index_guard)
        self.gen = 0                          # the registry generation: one more at every registry change
        self.stale = set()                    # built pages older than the registry: they answer requests until rebuilt
        self.held = set()                     # stale pages kept on their build by their run's publish hold (hold_of)
        self.builds_done = 0                  # build_page calls finished (built or failed): the builds' progress
        self.rebuild_q = collections.deque()  # stale pages, rebuilt one at a time by the rebuild thread, most recently used first
        self._rebuilder = None
        self.reload_t = 0.0                   # when the registry last changed
        self.fg_pending = 0                   # builds a request is waiting for (get): the rebuild thread lets them go first
        self.fg_last_t = 0.0                  # when the last of them ended
        self.reg_error = None                 # the last registry not taken (or its entries left out): when, why (the report)
        self._bad_state = None                # ... its registry_state: not read again until the file changes
        self._retired = (None, {})            # (registry_state, pages) of the retired pages file (retired_pages)
        self.inflight = 0                     # requests being answered (a page backend's report: its front drains by it)
        self.reg, self.reg_mtime, self.reg_state = collections.OrderedDict(), None, None
        self.reload()

    def reload(self):
        """Re-read the registry when it changed. Every built page is rebuilt: a page builds its cross-tier and sibling links from
        the other runs' catalogues when it starts, so a run published or replaced must reach the pages already built (the
        2026-10-17 parity found live pages days old without the 10-minute LSTs published since).
        Until its rebuild is done, the page built before answers requests - a POST too: it goes to the page that showed its form,
        so labels are written in the order they are sent - and only a GET carrying FRESH_HEADER waits for the rebuilt page (WEB
        SPEED step 2, Gregg 2026-10-30 "proceed on all steps": a registry change dropped every page, and the large ones then took
        minutes on their next request - the 10-s combined Stokes I view 394 s). The rebuilds run one at a time in this process's
        rebuild thread, the most recently used page first, after the pages requests are waiting for (_rebuild_loop). A page
        whose OWN entry changed (build_key: a new run, title, code or environment), left the registry or no longer belongs to
        this tree is dropped now: its next request builds it, as before, so nobody is shown the page an entry replaced (a
        serve's identity check after it registers a page reads the new page).
        A change is a change of the file's inode, size or modification time (registry_state; one stat per request, the file
        read only when it changed). A stale page whose run holds the publish hold (hold_of) is not queued: it keeps its build
        while the hold stands (self.held).
        A registry that cannot be read or parsed is not taken: the registry read before serves on, every page with it, and
        the error is kept in self.reg_error (the front's report, STATUS_PATH); at a server's start (nothing read before) it
        raises. An entry that fails its checks is left out of what is taken, and when it was in the registry read before,
        its entry of before serves on (self.reg_error names each) - at a start (nothing read before) the entry of the registry
        snapshot (self.before: the one its front served, REG_SNAPSHOT) - and its page is not rebuilt meanwhile (refused_kept):
        a page whose entry is refused keeps its backend and its saved states untouched until the entry is valid again or
        leaves a valid registry (review of 2026-12-08, item 2). ANY failure of the read or the checks keeps the registry read
        before (item 1: a TypeError of an entry's value escaped this and failed every request)."""
        st = None
        try:
            st = registry_state(os.stat(self.registry_path))
            if st == self.reg_state or st == self._bad_state:
                return
            bad = []
            state, reg = read_registry(self.registry_path, bad)
        except Exception as exc:                               # noqa: BLE001 - the registry read before serves on
            if self.reg_state is None and not self._take_fallback(exc):    # nothing read before: a server's start refuses it
                raise
            self._bad_state = st
            if self.reg_error is not None and self.reg_error.get('fallback'):
                return
            self.reg_error = {'at': _utc(time.time()), 'error': f'{type(exc).__name__}: {exc}'[:2000],
                              'error_class': type(exc).__name__, 'serving': 'the registry read before',
                              'registry_state': list(self.reg_state)}
            print(f'two-port: registry {self.registry_path} not taken ({self.reg_error["error"][:300]}); the registry read '
                  f'before serves on', flush=True)
            return
        kept, snap = [], {}
        if any(pid and pid not in self.reg for pid, _w, _c in bad):
            snap = self._snapshot_entries()
        for pid, _why, _cls in bad:                            # an entry that fails its checks: its entry of before serves on
            if pid and pid not in reg and (pid in self.reg or pid in snap):
                reg[pid] = self.reg[pid] if pid in self.reg else snap[pid]
                kept.append(pid)
        self._bad_state = None
        self.refused_kept = set(kept)
        self.reg_error = None if not bad else {
            'at': _utc(time.time()), 'error': f'{len(bad)} entries refused', 'registry_state': list(state),
            'refused': [dict({'id': p, 'error': w[:1000], 'error_class': c, 'entry_before_serves': p in kept},
                             **({'entry_before_from': self.before} if p in kept and p not in self.reg else {}))
                        for p, w, c in bad]}
        if bad:
            print(f'two-port: registry {self.registry_path}: {len(bad)} entries refused, the others taken; the entry of before '
                  f'serves on for {kept}: {"; ".join(w for _p, w, _c in bad)[:600]}', flush=True)
        if self.pinned:                       # the registry of now (links, port map); never a rebuild of what it built
            with self.lock:
                self.gen += 1
                self.reg, self.reg_mtime, self.reg_state = reg, state[2] / 1e9, state
            return
        with self.lock:
            self.gen += 1
            self.reload_t = time.time()
            for key in sorted(self.pages, key=lambda k: -self.pages[k].last_used):
                e = reg.get(key[0])
                if e is None or e['kind'] != 'review' or (self.tree is not None and tree_of(e) != self.tree) \
                        or (self.page is not None and key[0] != self.page) \
                        or build_key(e) != build_key(self.pages[key].entry):
                    self._drop(key)
                else:
                    self.stale.add(key)
                    if not self._held(key, e):
                        self._queue(key)
            # the page code's helper modules (review_filters and the like, imported once and shared by every page) are reloaded
            # too, so new page code reaches the rebuilt pages: a deploy is a registry change (touch registry.json). A page built
            # before keeps the helper objects it imported until it is replaced.
            dirs = {os.path.dirname(os.path.realpath(e['code'])) + os.sep for e in reg.values() if e['kind'] == 'review'}
            for name, mod in list(sys.modules.items()):
                f = getattr(mod, '__file__', None) or ''
                if f and any(os.path.realpath(f).startswith(d) for d in dirs) and not name.startswith('exopipe.'):
                    sys.modules.pop(name, None)
            importlib.invalidate_caches()
            self._mod_md5.clear()
            self.reg, self.reg_mtime, self.reg_state = reg, state[2] / 1e9, state

    def _snapshot_entries(self):
        """{page id: entry} of the registry snapshot self.before (REG_SNAPSHOT: the registry its front served) when it is a
        snapshot of this registry, each entry passing the checks; {} when there is none."""
        if not self.before:
            return {}
        try:
            with open(self.before) as f:
                snap = json.load(f)
            if os.path.abspath(str(snap.get('registry'))) != os.path.abspath(self.registry_path):
                return {}
            return dict(check_registry({'pages': snap['pages']}, self.before, []))
        except Exception:                                      # noqa: BLE001 - no snapshot to take an entry from
            return {}

    def take_before(self, path):
        """A front's store: ``path`` (its socket directory's REG_SNAPSHOT) holds the entries of before. An entry refused at
        this store's first read (a front restart: nothing read before) takes its entry there now, as a later read does
        (reload) - so the page's adopted backend is neither retired nor its saved states deleted (review of 2026-12-08,
        item 2)."""
        self.before = path
        err = self.reg_error or {}
        want = [r['id'] for r in err.get('refused') or [] if r.get('id') and not r.get('entry_before_serves')]
        if not want:
            return
        snap = self._snapshot_entries()
        with self.lock:
            reg = collections.OrderedDict(self.reg)
            took = [p for p in want if p in snap and p not in reg]
            for p in took:
                reg[p] = snap[p]
            self.reg = reg
            self.refused_kept |= set(took)
        for r in err.get('refused') or []:
            if r.get('id') in took:
                r.update(entry_before_serves=True, entry_before_from=path)
        if took:
            print(f'two-port: registry {self.registry_path}: the entries of {took} are refused; their entries of before '
                  f'(the registry snapshot {path}) serve on', flush=True)

    def reload_safe(self):
        """reload() on a request's path: it never fails the request. A failure reload() does not take itself (it keeps the
        registry read before for any failure of the read and the checks) is reported the same way (reg_error)."""
        try:
            self.reload()
        except Exception as exc:                               # noqa: BLE001 - the registry read before serves on
            why = f'{type(exc).__name__}: {exc}'[:2000]
            known = (self.reg_error or {}).get('error') == why
            self.reg_error = {'at': _utc(time.time()), 'error': why, 'error_class': type(exc).__name__,
                              'serving': 'the registry read before',
                              'registry_state': list(self.reg_state) if self.reg_state else None}
            if not known:                                      # once per error, not once per request
                print(f'two-port: registry {self.registry_path} not taken ({why[:300]}); the registry read before serves on',
                      flush=True)

    def check_now(self, keys=None):
        """A backend's file checks, made OFF its report's reply path (start_checks; after each build): the registry read again
        (reload), and per built page whether its run was switched to another version (moved), whether another directory is
        at its run's path now (replaced) and its run's page-index manifest now (index_sig). Its report (backend_status)
        returns them with their age, so a file system that stalls makes them stale - reported - and never a report missed:
        liveness measures the process, not Lustre (review of 2026-12-08, item 3: a Lustre stall of 300 s marked a live
        backend hung and its front killed it). ``keys``: these pages only, no registry read (after a build or a restore)."""
        t = time.time()
        if keys is None:
            with self.lock:
                self.checks_start = t
        try:
            if keys is None:
                try:
                    self.reload()
                except Exception:                              # noqa: BLE001 - kept in reg_error by reload; checked again
                    pass
            with self.lock:
                mine = [(k, pg) for k, pg in self.pages.items() if keys is None or k in keys]
            out = {}
            for key, pg in mine:
                try:
                    run_now = run_identity(pg.entry)
                    out[key] = {'moved': self.moved(pg), 'replaced': self.replaced(pg, run_now), 'run_now': run_now,
                                'index_now': index_sig(pg)}
                except Exception as exc:                       # noqa: BLE001 - reported, never a failed report
                    out[key] = {'moved': None, 'replaced': None, 'index_now': f'{type(exc).__name__}: {exc}',
                                'run_now': (self.checks.get(key) or {}).get('run_now')}     # as before: no memo change
            with self.lock:
                for key, v in out.items():
                    if self.pages.get(key) is dict(mine).get(key):     # not rebuilt meanwhile
                        self.checks[key] = v
                if keys is None:
                    self.checks_t, self.checks_s = time.time(), round(time.time() - t, 3)
        finally:
            if keys is None:
                with self.lock:
                    self.checks_start = None

    def _take_fallback(self, exc):
        """A backend started while its registry file cannot be read (a crash replacement then): its front's registry snapshot
        (``fallback``, Backends._snapshot_registry) is taken, with the registry state its front read it at - so its build
        matches the registry its front serves. False when there is none."""
        if not self.fallback:
            return False
        try:
            with open(self.fallback) as f:
                snap = json.load(f)
            reg = check_registry({'pages': snap['pages']}, self.fallback)
            state = tuple(snap['state'])
            mtime = state[2] / 1e9
        except (OSError, ValueError, KeyError, TypeError, IndexError, RegistryError):
            return False
        with self.lock:
            self.gen += 1
            self.reg, self.reg_mtime, self.reg_state = reg, mtime, state
        self.reg_error = {'at': _utc(time.time()), 'error': f'{type(exc).__name__}: {exc}'[:2000],
                          'error_class': type(exc).__name__, 'fallback': self.fallback,
                          'serving': 'its front\'s registry snapshot', 'registry_state': list(state)}
        print(f'two-port: registry {self.registry_path} cannot be read ({self.reg_error["error"][:300]}); its front\'s '
              f'snapshot {self.fallback} taken', flush=True)
        return True

    def _held(self, key, entry):
        """True when the stale page ``key`` is held now by its run's publish hold (the option on and the file there: it is
        looked at now); keeps self.held current (under self.lock)."""
        if self.publish_hold and hold_of(entry):
            self.held.add(key)
            return True
        self.held.discard(key)
        return False

    def _drop(self, key):
        """Forget a built page (under self.lock)."""
        pg = self.pages.pop(key, None)
        if pg is not None:
            sys.modules.pop(pg.mod.__name__, None)
        self.stale.discard(key)
        self.held.discard(key)
        self.code_report.pop(key, None)
        self.checks.pop(key, None)

    def _queue(self, key):
        """Queue a stale page for the rebuild thread and start the thread when none runs (under self.lock)."""
        if key not in self.rebuild_q:
            self.rebuild_q.append(key)
        if self._rebuilder is None or not self._rebuilder.is_alive():
            self._rebuilder = threading.Thread(target=self._rebuild_loop, name='two-port-rebuild', daemon=True)
            self._rebuilder.start()

    def _rebuild_loop(self):
        """Rebuild the queued stale pages one at a time. A build holds the process's build lock, so the pages requests are waiting
        for go first: the thread starts REBUILD_GRACE_S after a registry change (a registration's new or changed pages - dropped,
        not stale - are requested by its warm-up meanwhile, one after the other) and REBUILD_QUIET_S after the last build a
        request waited for, and never starts a rebuild while one is pending. A request that comes while a rebuild runs waits for
        the rest of that one build (at most its build wait). (A PINNED store - a page backend - has no rebuild thread: its front
        replaces the whole backend instead, Backends.)"""
        while True:
            while True:
                with self.lock:
                    now = time.time()
                    wait = max(self.reload_t + self.REBUILD_GRACE_S - now, self.fg_last_t + self.REBUILD_QUIET_S - now,
                               0.2 if self.fg_pending else 0.0)
                if wait <= 0:
                    break
                time.sleep(min(wait, 1.0))
            with self.lock:
                if not self.rebuild_q:
                    self._rebuilder = None
                    return
            with self.lock:
                if not self.rebuild_q:
                    continue
                key = self.rebuild_q.popleft()
                if key not in self.stale or key not in self.pages or key in self.building:
                    continue                  # rebuilt meanwhile (a request that waited for it), dropped, or being built now
                if self._held(key, self.pages[key].entry):
                    continue                  # its run's publish hold was set after it was queued: it keeps its build
                b = self.building[key] = _Build(fg=False)
            try:
                self._build(key, b)
            except (Exception, SystemExit) as exc:     # noqa: BLE001 - recorded in self.errors; the next request retries
                print(f'two-port: rebuild of {key[0]}{":inspection" if key[1] else ""} failed: {exc}', flush=True)

    def retired_pages(self):
        """{page id: _retired_record} of RETIRED_FILE beside the registry (lib/serve/register.retired_file), read again only
        when the file changed. {} without the file; one that cannot be read
        or is not in that form keeps what was read before (a line on stderr): a link to a retired page never fails another
        request."""
        path = os.path.join(os.path.dirname(os.path.abspath(self.registry_path)), RETIRED_FILE)
        try:
            st = registry_state(os.stat(path))
        except OSError:
            return {}
        if st == self._retired[0]:
            return self._retired[1]
        pages = self._retired[1]
        try:
            with open(path) as f:
                got = json.load(f)['pages']
            pages = {str(k): _retired_record(v) for k, v in got.items()}
        except Exception as exc:                               # noqa: BLE001 - what was read before serves on
            print(f'two-port: {path} not taken ({type(exc).__name__}: {str(exc)[:300]})', file=sys.stderr, flush=True)
        self._retired = (st, pages)
        return pages

    def port_map(self):
        # a retired page's ports map to its own path (answered by retired_reply), unless a registered page holds the port
        out = {p: pid for pid, r in self.retired_pages().items() for p in r['legacy_ports'] if pid not in self.reg}
        for e in self.reg.values():
            for k in ('legacy_port', 'inspection_legacy_port'):
                if e.get(k):
                    out[int(e[k])] = e['id']
        return out

    def entry(self, pid):
        return self.reg.get(pid)

    def labels_dir(self, entry):
        a = entry.get('argv') or []
        if '--labels-dir' in a:
            return os.path.realpath(a[a.index('--labels-dir') + 1])
        run = a[a.index('--run') + 1] if '--run' in a else ''
        return os.path.realpath(os.path.join(run, 'judgements'))

    def moved(self, pg):
        """True when the page's labels directory resolves now to another directory than when its build started: its run is a
        versioned run (lib/serve/versions.py) switched to another version since. Its journal path (the entry's, through the
        pointer) now names the served version's journal, while its sources and page ids are its own version's."""
        return pg.labels_real is not None and self.labels_dir(pg.entry) != pg.labels_real

    def replaced(self, pg, now=None):
        """True when another directory is at the page's run path now than when its build started (run_identity; ``now``: its
        value just taken): a run that is not versioned, replaced by a rename (2026-12-08 23:42Z: the forced pages served
        their old runs, since no registry, code or page-index change followed the swap). A run that cannot be stat'ed now is
        no change (between the two renames of a swap); one that could not be stat'ed when its build started (or a page
        restored from a state saved by older code) is replaced at the first stat that succeeds - one rebuild. A versioned
        run switched to another version is replaced too (moved says so first). It stats the run: never under self.lock
        (backend_status takes it - a Lustre stall there would make the backend miss its reports)."""
        if pg.run_id is None:
            return False
        if now is None:
            now = run_identity(pg.entry)
        return now not in (None, RUN_UNKNOWN) and now != pg.run_id

    def get(self, pid, inspect, fresh=False, current=False):
        """The page to answer a request: its current build; a page built before the last registry change answers too unless
        fresh (a GET carrying FRESH_HEADER), which waits for the rebuilt page. A page held by its run's publish hold answers
        from its build, fresh or not; once the hold is lifted its rebuild is queued here. ``current`` (a POST): a page whose run
        was switched to another version since its build (moved) never answers - the request waits for the page built on the
        served version, so a label is written by a page of the version whose journal it goes to (its ids and the journal's
        agree). A page to build is built in a builder thread (_start); the request waits for it at most build_wait_s, then
        Building (the build goes on); a failed build raises BuildFailed."""
        key = (pid, bool(inspect))
        e = self.reg.get(pid)
        if e is None or e['kind'] != 'review':
            return None
        if not self.builds:
            raise RuntimeError(f'{pid}: the front builds no page (a backend per page does)')
        if self.page is not None and pid != self.page:
            raise RuntimeError(f'{pid}: not this backend\'s page ({self.page})')
        if self.pinned:                                        # what it built, whatever its entry is now
            return self._get_pinned(key, current)
        if self.tree is not None and tree_of(e) != self.tree:
            raise RuntimeError(f'{pid}: code tree {tree_of(e)} is not this backend\'s ({self.tree})')
        t_end = None if self.build_wait_s is None else time.time() + self.build_wait_s
        mine = None                                            # the build this request started
        while True:
            gone = None
            if current:                                        # its run replaced: stat'ed outside the lock (Store.replaced)
                pg0 = self.pages.get(key)
                if pg0 is not None and self.replaced(pg0):
                    gone = pg0
            with self.lock:
                pg = self.pages.get(key)
                moved = current and pg is not None and (self.moved(pg) or pg is gone)
                if moved:
                    self.stale.add(key)                        # its rebuild reads the served version
                held = pg is not None and not moved and key in self.stale and self._held(key, pg.entry)
                if pg is not None and not moved and (held or not (fresh and key in self.stale)):
                    pg.last_used = time.time()
                    if key in self.stale and not held and key not in self.building and key not in self.rebuild_q:
                        self._queue(key)                       # never left stale: its rebuild is queued
                    return pg
                b = self.building.get(key)
                info = self.error_info.get(key) or {}
                if b is None and key in self.errors and info.get('index_stale') and \
                        time.time() - info.get('failed_t', 0) < page_index_guard.RETRY_S:
                    # a stale folder index that could not be rebuilt: refused again at once, no new build, until RETRY_S
                    raise BuildFailed(self.errors[key], True, info.get('command') or '')
                if b is None:
                    b = mine = self._start(key)
            left = None if t_end is None else max(0.0, t_end - time.time())
            if not b.ev.wait(left):
                raise Building(pid, b.t)
            if b is mine and b.result is not None:             # the build it asked for, also when its entry changed since
                b.result.last_used = time.time()
                return b.result
            with self.lock:
                if key in self.errors and key not in self.pages:
                    info = self.error_info.get(key) or {}
                    raise BuildFailed(self.errors[key], bool(info.get('index_stale')), info.get('command') or '')

    def _get_pinned(self, key, current):
        """get() of a pinned store: its build of key (Moved for a label POST after a version switch); else the build under
        way, waited for at most build_wait_s (then Building); else BuildFailed - a key it was not started to build included."""
        pid = key[0]
        t_end = None if self.build_wait_s is None else time.time() + self.build_wait_s
        while True:
            gone = None
            if current:                                        # its run replaced: stat'ed outside the lock (Store.replaced)
                pg0 = self.pages.get(key)
                if pg0 is not None and self.replaced(pg0):
                    gone = pg0
            with self.lock:
                pg = self.pages.get(key)
                if pg is not None:
                    if current and (self.moved(pg) or pg is gone):
                        raise Moved(pid)
                    pg.last_used = time.time()
                    return pg
                b = self.building.get(key)
                if b is None:
                    if key in self.errors:
                        info = self.error_info.get(key) or {}
                        raise BuildFailed(self.errors[key], bool(info.get('index_stale')), info.get('command') or '')
                    mine = ', '.join(_k(*k) for k in self.want)
                    raise BuildFailed(f'{_k(*key)} is not built by this backend (pid {os.getpid()}: it builds {mine})')
            left = None if t_end is None else max(0.0, t_end - time.time())
            if not b.ev.wait(left):
                raise Building(pid, b.t)

    def build_eager(self, keys, state_dir=None, restore=False):
        """A pinned store's builds: each of ``keys`` in turn, in one builder thread, started now. With ``restore``, a key is
        first loaded from its saved state in ``state_dir`` (page_state.load; a load refused - code changed since, no file - is
        recorded and the key is built). With ``state_dir``, each key built is saved there after its build (page_state.save,
        to save_path; its front promotes the file once the backend serves). Returns the thread."""
        with self.lock:
            self.want = list(keys)
            self.state_dir = state_dir
            bs = {k: self.building.setdefault(k, _Build(fg=False)) for k in keys}

        def run():
            for k in keys:
                if restore and state_dir:
                    try:
                        self._restore(k, bs[k], state_dir)
                        self.check_now(keys=[k])              # its run's version and page index now (its report's checks)
                        continue
                    except Exception as exc:                   # noqa: BLE001 - refused (StateRefused) or failed: built
                        with self.lock:
                            self.restored[k] = {'refused': str(exc)[:500]}
                        print(f'two-port: {k[0]}{":inspection" if k[1] else ""}: not loaded from its saved state ({exc}); '
                              f'building it', flush=True)
                try:
                    pg = self._build(k, bs[k])
                except (Exception, SystemExit) as exc:         # noqa: BLE001 - recorded in self.errors
                    print(f'two-port: build of {k[0]}{":inspection" if k[1] else ""} failed: {exc}', flush=True)
                    continue
                if state_dir:
                    self._save(k, pg, state_dir)
        t = threading.Thread(target=run, name='two-port-eager', daemon=True)
        t.start()
        return t

    def _save(self, key, pg, state_dir):
        """Save the page built for key (page_state.save) to save_path(state_dir, key); the outcome in self.saved."""
        path = save_path(state_dir, key)
        meta = {'code': pg.entry['code'], 'helpers': (self.code_report.get(key) or {}).get('helpers') or {}, 'env': pg.env,
                'entry': pg.entry, 'inspect': key[1], 'built': pg.built, 'build_s': pg.build_s, 'prime_s': pg.prime_s,
                'build_start': pg.build_start, 'labels_real': pg.labels_real, 'run_id': pg.run_id,
                'index_sig': self.index_sig.get(key),
                'registry': self.reg_built.get(key),
                'versions': None if pg.versions is None else [list(x) for x in pg.versions]}
        try:
            info = dict(page_state.save(path, pg.mod, meta), path=path, at=_utc(time.time()))
        except Exception as exc:                               # noqa: BLE001 - not saved: a crash then rebuilds the page
            info = {'error': f'{type(exc).__name__}: {exc}'[:500]}
            print(f'two-port: {key[0]}{":inspection" if key[1] else ""}: not saved: {info["error"]}', flush=True)
        with self.lock:
            self.saved[key] = info

    def _restore(self, key, b, state_dir):
        """Load key from its saved state (state_path) in place of a build; page_state.StateRefused when it cannot be. A page
        backend (pinned) first holds the versions the state reads (meta_versions; take_holds), and refuses a state whose
        version is gone (retired) or, of a versioned run, that names none."""
        pid, inspect = key
        path = state_path(state_dir, key)
        pg = vers = None
        try:
            if not os.path.isfile(path):
                raise page_state.StateRefused(f'no saved state {path}')
            try:
                meta0 = page_state.read_meta(path)
                saved_entry = meta0.get('entry')
            except page_state.StateRefused:
                raise
            except Exception as exc:                           # noqa: BLE001 - a file that cannot be read is refused
                raise page_state.StateRefused(f'{path}: {type(exc).__name__}: {exc}') from None
            cur = self.reg.get(pid)
            if cur is None or build_key(saved_entry) != build_key(cur):     # a page id used again (p<port>), an entry changed
                raise page_state.StateRefused(f'{path} was saved from another registry entry than {pid}\'s now')
            if self.pinned:
                vers = meta_versions(meta0)
                if not vers and entry_versions(cur):
                    raise page_state.StateRefused(f'{path} names no version of the versioned runs its page reads')
                try:
                    if vers:
                        self._hold(key, versions=vers)
                except (VersionGone, HoldFailed, OSError) as exc:          # gone (retired), or not held: built instead
                    raise page_state.StateRefused(f'{path}: {type(exc).__name__}: {exc}') from None
            with _BUILD_LOCK:                                  # sys.path, as a build
                meta, mod = page_state.load(path, _ENV.use, prepare_module)
            pg = Page(meta['entry'], inspect, mod, meta.get('env') or {})
            pg.versions = sorted(vers) if vers is not None else None
            pg.built, pg.build_s, pg.prime_s = meta['built'], meta.get('build_s'), meta.get('prime_s')
            pg.build_start, pg.labels_real, pg.gen = meta.get('build_start'), meta.get('labels_real'), self.gen
            pg.run_id = meta['run_id'] if 'run_id' in meta else (RUN_UNKNOWN if has_run(pg.entry) else None)
                                                               # a state saved by older code: replaced at the first stat
            with self.lock:
                self.pages[key] = pg
                self.code_report[key] = {'code': [meta['code'], meta['code_md5']], 'helpers': meta.get('helpers') or {}}
                self.index_sig[key] = meta.get('index_sig')
                self.reg_built[key] = meta.get('registry')
                self.restored[key] = {'from': path, 'load_s': meta.get('load_s'), 'saved': _utc(meta.get('saved'))}
                self.builds_done += 1
        finally:
            if pg is not None:
                with self.lock:
                    b.result = pg
                    self.building.pop(key, None)
                b.ev.set()
            elif self.pinned:
                self._unhold(key)                              # not loaded: built instead, which holds what it reads

    def _hold(self, key, **kw):
        """A page backend's (pinned store's) holds for key's page, naming its saved state (take_holds with ``kw``), kept in
        self.holds[key]. Returns take_holds's result."""
        st = state_path(self.state_dir, key) if self.state_dir else None
        got, size = take_holds(key[0], 'inspection' if key[1] else 'review', st, **kw)
        with self.lock:
            have = self.holds.setdefault(key, [])
            have += [x for x in got if x not in have]
        return got, size

    def _unhold(self, key, keep=()):
        """Release key's holds but those of the versions ``keep`` ({(R, vid)})."""
        with self.lock:
            have = self.holds.get(key) or []
            drop = [x for x in have if (x[0], x[1]) not in keep]
            self.holds[key] = [x for x in have if (x[0], x[1]) in keep]
        release_holds(sorted({p for _r, _v, p in drop}))

    def _start(self, key):
        """Start the build of key in a builder thread, for a request (under self.lock). Returns its _Build."""
        b = self.building[key] = _Build(fg=True)
        self.fg_pending += 1

        def run():
            try:
                self._build(key, b)
            except (Exception, SystemExit) as exc:             # noqa: BLE001 - recorded in self.errors; reported to the request
                print(f'two-port: build of {key[0]}{":inspection" if key[1] else ""} failed: {exc}', flush=True)
            finally:
                with self.lock:
                    self.fg_pending -= 1
                    self.fg_last_t = time.time()
        threading.Thread(target=run, name=f'two-port-build-{key[0]}', daemon=True).start()
        return b

    def _build(self, key, b):
        """Build the page of key - its _Build b is this thread's - with its indices (prime_page), from the registry entry of
        now; it then replaces the page built before, if any. A failed build drops the page built before, so the next request
        builds it again and shows the failure, as a first build does. A build whose entry changed while it ran is given to the
        request that asked for it (b.result) and to nobody else."""
        pid, inspect = key
        pg = e = out = None
        t = time.time()
        try:
            with self.lock:
                e, gen, rstate = self.reg.get(pid), self.gen, self.reg_state
            if e is None or e['kind'] != 'review' or (self.tree is not None and tree_of(e) != self.tree):
                raise RuntimeError(f'{pid}: no longer a review page of this tree in the registry')
            t = time.time()
            # a page backend holds the versions its page reads BEFORE it reads them (under the versions roots' locks: retire
            # keeps them); a hold that cannot be taken fails the build (the old build serves on)
            held, since = self._hold(key, paths=entry_paths(e)) if self.pinned else ([], {})
            labels_real = self.labels_dir(e)          # before the page code resolves its --run (moved compares with it)
            run_id = run_identity(e)                  # ... and before it reads the run (replaced compares with it)
            try:
                pg = build_page(e, inspect, self.base_env)
            finally:
                with self.lock:
                    self.builds_done += 1             # a build of the process finished (its page's report follows at once)
            pg.build_s, pg.gen, pg.build_start, pg.labels_real = round(time.time() - t, 1), gen, t, labels_real
            pg.run_id = run_id if run_id != RUN_UNKNOWN else run_identity(e)    # not stat'ed at its start: as after it
            prime_page(pg)
            if since:                                 # the page resolved its paths during its build (and prime): a switch
                held += self._hold(key, paths=entry_paths(e), since=since)[0]    # logged since - it may read any of those
            pg.versions = sorted({(R, v) for R, v, _p in held}) if self.pinned else None
            report = self._report(e)
            isig = index_sig(pg)
            with self.lock:
                self.index_sig[key] = isig
                self.checks[key] = {'moved': False, 'replaced': False, 'run_now': pg.run_id, 'index_now': isig}   # as now
                                                                                       # (check_now looks again)
                self.reg_built[key] = list(rstate) if rstate else None
                cur = self.reg.get(pid)
                if not self.pinned and (cur is None or cur['kind'] != 'review' or build_key(cur) != build_key(e)):
                    self.errors.pop(key, None)                 # its waiters build the new entry; no failure of an older one
                    self.error_info.pop(key, None)
                    sys.modules.pop(pg.mod.__name__, None)     # the asking request holds the page; nothing else keeps it
                    out = pg
                    return pg
                old = self.pages.get(key)
                if old is not None:                            # a rebuild keeps the page's own last use (eviction, rebuild order)
                    sys.modules.pop(old.mod.__name__, None)
                    pg.last_used = old.last_used
                self.pages[key] = pg
                self.code_report[key] = report
                self.errors.pop(key, None)
                self.error_info.pop(key, None)
                if gen == self.gen or self.pinned:
                    self.stale.discard(key)
                    self.held.discard(key)
                else:                                          # the registry changed again while this page was built
                    self.stale.add(key)
                    self._queue(key)
                if not self.pinned:
                    self._evict()
            out = pg
            return pg
        except Exception as exc:                               # one page's failure never takes down the process
            stale_index = isinstance(exc, page_index_guard.PageIndexStale)
            if self.pinned:
                self._unhold(key)                              # a failed build serves nothing: its holds go
            with self.lock:
                self.errors[key] = f'{pid}: {type(exc).__name__}: {exc}'
                self.error_info[key] = dict({'t': t, 'entry': entry_md5(e) if e else None, 'failed_t': time.time()},
                                            **({'index_stale': True, 'command': exc.command} if stale_index else {}))
                if not self.pinned:
                    self._drop(key)
                if pg is not None and self.pages.get(key) is not pg:
                    sys.modules.pop(pg.mod.__name__, None)
            raise
        finally:
            with self.lock:
                b.result = out
                self.building.pop(key, None)
            b.ev.set()

    def states(self):
        """{key: the state of its page now}: 'building' since T (the build under way; 'stale_built' the build that answers
        meanwhile), 'built' at T (stale or held when so), 'failed' with the error (and when), or 'cold' (none of these)."""
        out = {}
        with self.lock:
            keys = set(self.pages) | set(self.building) | set(self.errors)
            for key in keys:
                pg, b = self.pages.get(key), self.building.get(key)
                if b is not None:
                    st = {'state': 'building', 'since': _utc(b.t)}
                    if pg is not None:
                        st['stale_built'] = _utc(pg.built)
                elif pg is not None:
                    st = {'state': 'built', 'at': _utc(pg.built), 'build_s': pg.build_s, 'stale': key in self.stale,
                          'held': key in self.held}
                else:
                    info = self.error_info.get(key) or {}
                    st = {'state': 'failed', 'error': self.errors[key], 'at': _utc(info.get('t'))}
                    if info.get('index_stale'):
                        st.update(index_stale=True, command=info.get('command'))
                out[key] = st
        return out

    def _report(self, e):
        """The code a page was built from: its own file and every project module in this process (project_modules), each with
        the md5 of the bytes it was imported from (recorded when the module is first seen). Never under _BUILD_LOCK: that lock
        is held for a page's whole main() (sys.argv, sys.path), so a finished page waiting for it could not be served while any
        other page built - the 2026-11-20 hub hang (a cold 10-minute build held every page for two hours). So the report can
        run while another build imports: a module still executing its import (spec._initializing) is left out, as it was when
        the report ran between builds; and a cache entry holds its module, so a reload that clears the cache while a report
        hashes cannot leave an entry whose id a new module reuses (the entry keeps the old module alive; the new one gets a
        new id and its own md5)."""
        helpers = {}
        for name, path in sorted(project_modules().items()):
            mod = sys.modules.get(name)
            if mod is None or getattr(getattr(mod, '__spec__', None), '_initializing', False):
                continue
            rec = self._mod_md5.get(id(mod))
            if rec is None or rec[0] is not mod:
                rec = (mod, path, md5_file(path))
                self._mod_md5[id(mod)] = rec
            helpers[name] = [rec[1], rec[2]]
        return {'code': [os.path.realpath(e['code']), md5_file(e['code'])], 'helpers': helpers}

    def _evict(self):
        now = time.time()
        if len(self.pages) <= self.max_pages:
            return
        for key, pg in sorted(self.pages.items(), key=lambda kv: kv[1].last_used):
            if len(self.pages) <= self.max_pages:
                break
            if now - pg.last_used > self.keep_s:
                self._drop(key)


# ---------------------------------------------------------------------------------------------------------------------------
# the listeners
# ---------------------------------------------------------------------------------------------------------------------------


def _html_reply(status, title, text, extra=(), refresh=False):
    meta = f'<meta http-equiv="refresh" content="{RETRY_AFTER_S}">' if refresh else ''
    body = (f'<!doctype html><html><head><meta charset="utf-8">{meta}'
            f'<title>{html.escape(title)}</title></head><body><h1>{html.escape(title)}</h1><p>{html.escape(text)}</p>'
            f'</body></html>').encode('utf-8')
    return status, [('Content-Type', 'text/html; charset=utf-8'), ('Retry-After', str(RETRY_AFTER_S))] + list(extra), body


def building_reply(pid, since, post=False):
    """503 for a page not built within BUILD_WAIT_S of the request (its build goes on in its builder thread)."""
    text = f'This page is being built, since {_utc(since)} (UTC); reload in a minute.'
    if post:
        text += ' Nothing was recorded; send it again once the page is shown.'
    return _html_reply(503, f'{pid}: being built', text, [(BUILDING_HEADER, _utc(since))], refresh=True)


def index_stale_reply(pid, why, command, post=False):
    """503 for a page refused because its run's folder index is stale and could not be rebuilt (page_index_guard)."""
    text = f'This page is not built: its run\'s page index is stale. {why}. Rebuild it with: {command}'
    if post:
        text += ' Nothing was recorded.'
    return _html_reply(503, f'{pid}: page index stale', text)


def _retired_record(v):
    """A record of the retired pages file in the form retired_reply reads: 'sources' {source id: {'pos': (RA deg, Dec deg) or
    None, 'bands': {band: {'chain': [names on the successor in its multiples chain sample], 'page': [names outside it]}}}}
    (lib/serve/retired.placements). Raises for a record not in that form."""
    src = {}
    for sid, x in (v.get('sources') or {}).items():
        src[str(sid)] = {'pos': (float(x['ra']), float(x['dec'])) if 'ra' in x else None,
                         'bands': {str(b): {k: [str(n) for n in on[k]] for k in ('chain', 'page')} for b, on in x['bands'].items()}}
    return dict(v, successor=str(v['successor']), legacy_ports=[int(p) for p in v.get('legacy_ports') or ()], sources=src)


def _retired_source_lines(r, sid, page, path):
    """[HTML line] of retired_reply for the source ``sid`` of the retired page's record ``r``: per band, where the page ``page``
    (its links under ``path``) showed it when the record was made - in the multiples chain sample, outside it, or not. Each
    link carries the source's position: a page that does not hold the name lists its sources nearest to that position
    (classify_transients.page_moved_source). Every source of the retired page was on that page before (in its multiples chain
    sample): one that is not there has left it."""
    esc, s = html.escape, r['sources'].get(sid)
    q = '?' + urllib.parse.urlencode({'ra': s['pos'][0], 'dec': s['pos'][1], 'was': r.get('was') or ''}) if s and s['pos'] else ''

    def link(name, text):
        return f'<a href="{path}/source/{urllib.parse.quote(name)}{esc(q)}">{esc(text)}</a>'
    if s is None:
        return [('The retired page held no source of this name when it was retired. ' if r['sources'] else '')
                + link(sid, f'{sid} on page {page}')]
    out, day = [], esc(str(r.get('as_of') or r.get('since') or '?'))
    for band, on in sorted(s['bands'].items()):
        where = [f'{what} as ' + ', '.join(link(n, n) for n in on[k])
                 for k, what in (('chain', 'in the "multiples chain" sample'), ('page', 'outside the "multiples chain" sample'))
                 if on[k]]
        out.append(f'{esc(sid)}, {esc(band)}: on {day} its detections were ' + (f'on page {esc(page)}, {"; ".join(where)}.' if where
                   else f'no longer on page {esc(page)}.'))
    if q and not all(on['chain'] or on['page'] for on in s['bands'].values()):
        out.append(link(sid, f'The sources of page {page} nearest to the position of {sid}'))
    return out


def retired_reply(store, inspect, method, pid, rest):
    """The answer to a link of a page a serve retired (Store.retired_pages): 410 with a page that names its successor, and, for
    /source/<id>, says where the source is on it (_retired_source_lines). None for a page that is not retired
    or whose successor this listener does not serve (then: unknown page). A POST records nothing."""
    r = store.retired_pages().get(pid)
    e = store.entry(r['successor']) if r else None
    if e is None or (inspect and not e.get('greenlit')):
        return None
    esc, succ = html.escape, f'/p/{e["id"]}'
    lines = [f'{esc(str(r.get("text") or "This page was retired."))} (since {esc(str(r.get("since") or "?"))})']
    if method != 'GET':
        lines.append('Nothing was recorded; judge the source on the page below.')
    m = re.match(r'^/source/([^/]+)$', rest)
    if m:
        lines += _retired_source_lines(r, urllib.parse.unquote(m.group(1)), e['id'], succ)
    lines.append(f'<a href="{succ}/">Page {esc(e["id"])}: {esc(str(e.get("title") or ""))}</a>')
    title = f'{pid}: retired'
    body = (f'<!doctype html><html><head><meta charset="utf-8"><title>{esc(title)}</title></head><body><h1>{esc(title)}</h1>'
            + ''.join(f'<p>{x}</p>' for x in lines) + '</body></html>').encode('utf-8')
    return 410, [('Content-Type', 'text/html; charset=utf-8')], body


def serve_request(store, inspect, method, path, headers, body=b''):
    """(status, headers, body) for one request to a listener: '/' the hub, /p/<id>/... a review page, /s/<id>/... a static
    site. The inspection listener serves greenlit entries only and refuses every write. While the registry or an entry of it
    is not taken, the hub page carries a banner saying so (registry_banner)."""
    store.reload_safe()
    if path == '/' or path.startswith('/?'):
        hub = store.entry('hub_inspection' if inspect else 'hub')
        if hub is not None and hub['kind'] == 'static':          # today's hub site, its port links rewritten
            status, hdrs, data = static_file(hub, '/', store.port_map())
            banner = registry_banner(store, inspect)
            if banner and status == 200 and dict(hdrs).get('Content-Type', '').startswith('text/html'):
                text = data.decode('utf-8', errors='replace')
                text, n = re.subn(r'<body\b[^>]*>', lambda m: m.group(0) + banner, text, count=1, flags=re.I)
                data = (text if n else banner + text).encode('utf-8')
            return status, hdrs, data
        return 200, [('Content-Type', 'text/html; charset=utf-8')], hub_page(store, inspect).encode()
    m = re.match(r'^/(p|s)/([A-Za-z0-9_.-]+)(/.*)?$', path.split('?', 1)[0])
    if not m:
        # every other path is a file of the listener's hub site (the pages, reports and folders the plain server on the hub
        # port served beside index.html: data_processing.html, nights/, periodicity_*/ ...), its port links rewritten
        hub = store.entry('hub_inspection' if inspect else 'hub')
        if hub is not None and hub['kind'] == 'static':
            return static_file(hub, path, store.port_map())
        return 404, [('Content-Type', 'text/plain')], b'not found'
    kind, pid, rest = m.group(1), m.group(2), m.group(3) or '/'
    e = store.entry(pid)
    if e is None and kind == 'p':
        gone = retired_reply(store, inspect, method, pid, rest)
        if gone is not None:
            return gone
    if e is None or (inspect and not e.get('greenlit')):
        return 404, [('Content-Type', 'text/plain')], b'unknown page'
    site_lists = kind == 's' and e['kind'] == 'static' and bool(e.get('lists'))     # a static site that keeps lists
    if inspect and method != 'GET' and not (inspection_write_ok(method, path) or
                                            (site_lists and method == 'POST' and rest in INSPECTION_WRITES)):
        return 403, [('Content-Type', 'text/plain; charset=utf-8')], b'inspection mode: this view is read-only and records nothing'
    query = path[len(f'/{kind}/{pid}') + len(rest):] if '?' in path else ''
    if kind == 's':
        if e['kind'] != 'static':
            return 404, [('Content-Type', 'text/plain')], b'unknown page'
        if site_lists and rest in STATIC_LIST_ROUTES:
            return static_list_request(e, store.lists_dir, method, rest, query, body)
        return static_file(e, rest, store.port_map())
    if e['kind'] != 'review':
        return 404, [('Content-Type', 'text/plain')], b'unknown page'
    fresh = method == 'GET' and any(k.lower() == FRESH_HEADER.lower() and v.strip() == '1' for k, v in (headers or {}).items())
    post = method == 'POST'
    sub = rest + (('?' + path.split('?', 1)[1]) if '?' in path else '')
    label_post = post and rest == '/label'
    token = None
    if label_post:                                              # the version that rendered the form, taken out of the body
        token, body = split_page_token(body)
        headers = {k: v for k, v in (headers or {}).items() if k.lower() != 'content-length'}
        headers['Content-Length'] = str(len(body))
    # A POST is answered by a page built on the run version its labels directory names now (get(current=True)), and that is
    # checked again under the POST lock - for a versioned run the run's journal lock, which the pointer switch and the
    # catch-up of the old version's journal lines hold (versions.journal_locks): a label is either written before the switch
    # (to the old version, whose lines the catch-up carries) or by a page of the new version, never in between.
    for _ in range(POST_VERSION_TRIES if post else 1):
        try:
            pg = store.get(pid, inspect, fresh=fresh, current=post)
        except Building as exc:                                 # not built within the build wait: its build goes on
            return building_reply(pid, exc.since, post)
        except Moved:                                           # a page backend's: its front builds the new version's page
            return _html_reply(503, f'{pid}: its run was switched', 'Its run was switched to a new version (or replaced) since '
                               'this page was built; the page of the new version is being built. Nothing was recorded; send it '
                               'again in a minute.', [(MOVED_HEADER, '1')], refresh=False)
        except BuildFailed as exc:
            if exc.index_stale:                                 # its run's folder index is stale and could not be rebuilt
                return index_stale_reply(pid, str(exc), exc.command, post)
            return 500, [('Content-Type', 'text/plain; charset=utf-8')], f'page {pid} could not be built: {exc}'.encode()
        except Exception as exc:                                # the page's error page, the process carries on
            return 500, [('Content-Type', 'text/plain; charset=utf-8')], f'page {pid} could not be built: {exc}'.encode()
        if not post:
            status, hdrs, payload = run_request(pg, method, sub, headers, body)
            break
        try:
            with post_lock(store.labels_dir(pg.entry), wait_s=LABEL_LOCK_WAIT_S):
                if store.moved(pg) or store.replaced(pg):
                    continue
                want = page_token(pg.labels_real)
                # a form of another version whose stable identity maps onto this build (lib/serve/label_identity.py:
                # renamed or merged) is resolved by run_request; only an unmappable stale form is refused here
                if label_post and token != want and (want is not None or token is not None) and \
                        not label_identity.mappable(pg, body):
                    return 409, [('Content-Type', 'text/plain; charset=utf-8')], (
                        'the page changed since you loaded it; reload and judge again; nothing was recorded').encode()
                status, hdrs, payload = run_request(pg, method, sub, headers, body)
                break
        except (LockPermissionError, LabelsBusy) as exc:
            return 503, [('Content-Type', 'text/plain; charset=utf-8'), ('Retry-After', str(RETRY_AFTER_S))], \
                f'page {pid}: {exc}; nothing was recorded; send it again'.encode()
    else:
        return 503, [('Content-Type', 'text/plain; charset=utf-8')], (
            f'page {pid}: its run was switched to a new version {POST_VERSION_TRIES} times while this was sent - nothing was '
            f'recorded; send it again').encode()
    stale_built = pg.built if pg.gen is not None and pg.gen != store.gen else None    # a page older than the registry
    held = hold_path(pg.entry) if stale_built is not None and (pid, bool(inspect)) in store.held else None
    pm = store.port_map()
    out = []
    for k, v in hdrs:
        if k.lower() == 'location':
            v = rewrite_location(v, pg.base, pm)
        if k.lower() == 'content-length':
            continue
        out.append((k, v))
    if stale_built is not None:
        out.append((STALE_HEADER, time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime(stale_built))))
    if held:
        out.append((HELD_HEADER, held))
    ctype = dict((k.lower(), v) for k, v in hdrs).get('content-type', '')
    if ctype.startswith('text/html'):
        text = rewrite_body(payload.decode('utf-8'), pg.base, pm, legacy_port=pg.legacy_port)
        if not inspect:
            text = stamp_label_forms(text, page_token(pg.labels_real))
        payload = text.encode('utf-8')
    return status, out, payload


# A static site's per-person list buttons (Gregg 2026-11-19, the Jovian event pages: "I want the same \"Add to Visibility Data
# Required\" Button that we have for the transients pages"): the routes of an entry with "lists" (load_registry), answered by the
# front. They write the review pages' list files (lib/serve/lists.py; the lists directory of serve --lists-dir).
STATIC_LIST_ROUTES = ('/list', '/list/user', '/list/state')
_SITE_IDS = {}                              # ids file -> ((inode, size, mtime ns), {source id: {ra, dec, title}})
_SITE_IDS_LOCK = threading.Lock()


def site_ids(entry):
    """{source id: {'ra', 'dec', 'title'}} of a static site's ids file (its "lists" "ids"), parsed again only when the file changed
    (inode, size or modification time)."""
    p = os.path.normpath(os.path.join(os.path.realpath(entry['root']), entry['lists']['ids']))
    st = os.stat(p)
    key = (st.st_ino, st.st_size, st.st_mtime_ns)
    with _SITE_IDS_LOCK:
        hit = _SITE_IDS.get(p)
        if hit is not None and hit[0] == key:
            return hit[1]
    with open(p) as f:
        ids = json.load(f)
    if not isinstance(ids, dict) or not all(isinstance(v, dict) for v in ids.values()):
        raise ValueError(f'{p}: not a JSON object of source id -> {{"ra", "dec", "title"}}')
    with _SITE_IDS_LOCK:
        _SITE_IDS[p] = (key, ids)
    return ids


def _plain(status, text):
    return status, [('Content-Type', 'text/plain; charset=utf-8')], text.encode('utf-8')


def _json_reply(obj, extra=()):
    return 200, [('Content-Type', 'application/json')] + list(extra), json.dumps(obj).encode('utf-8')


def static_list_request(entry, lists_dir, method, rest, query, body=b''):
    """(status, headers, body) of a static site's list route: GET <site>/list/state?source_id= ({"users": [{"slug", "name"}],
    "state": {slug: {list: on}}}), POST <site>/list (source_id, which, on = 1 | 0, user = an existing person's slug), POST
    <site>/list/user (name: adds the person, sets the rl_user cookie the review pages use). Only a site with "lists" has them; a
    source id must be in the site's ids file, which gives the row's ra, dec and title (the client never does); the row's run is
    the entry's "lists" "run" and its labels are empty. Refusals: 404 (no lists here), 405 (method), 400 (source, list or person
    unknown, or a name that is not a plain name), 503 (no lists directory, the ids file unreadable, or the lists not readable or
    writable)."""
    try:
        return _static_list_request(entry, lists_dir, method, rest, query, body)
    except OSError as exc:
        return _plain(503, f'the lists could not be read or written: {exc}')


def _static_list_request(entry, lists_dir, method, rest, query, body):
    from exopipe.phase3.lib.serve import lists as L
    ls = entry.get('lists')
    if not ls:
        return _plain(404, 'this site keeps no lists')
    want = 'GET' if rest == '/list/state' else 'POST'
    if method != want:
        return _plain(405, f'{rest} takes {want} only')
    if not lists_dir:
        return _plain(503, 'this server has no lists directory')
    form = urllib.parse.parse_qs(body.decode('utf-8', errors='replace') if method == 'POST' else query.lstrip('?'))

    def get(k, default=''):
        return (form.get(k) or [default])[0]
    if rest == '/list/user':
        slug = L.add_user(lists_dir, get('name'))
        if slug is None:
            return _plain(400, L.BAD_NAME)
        name = next((u.get('name') or u['slug'] for u in L.users(lists_dir) if u['slug'] == slug), slug)
        return _json_reply({'ok': True, 'slug': slug, 'name': name},
                           [('Set-Cookie', f'rl_user={slug}; Path=/; Max-Age=31536000; SameSite=Lax')])
    try:
        ids = site_ids(entry)
    except (OSError, ValueError) as exc:
        return _plain(503, f'the site\'s source ids cannot be read: {exc}')
    sid = get('source_id')
    if sid not in ids:
        return _plain(400, 'no such source on this site')
    us = L.users(lists_dir)
    if rest == '/list/state':
        return _json_reply({'users': [{'slug': u['slug'], 'name': u.get('name') or u['slug']} for u in us],
                            'state': {u['slug']: {w: (ls['run'], sid) in L.members(lists_dir, w, u['slug']) for w in L.LIST_FILES}
                                      for u in us}})
    which, user, on = get('which'), get('user'), get('on', '1') == '1'
    if which not in L.LIST_FILES or not any(u['slug'] == user for u in us):
        return _plain(400, 'pick whose lists first (a name above the list buttons), then the list button')
    meta = ids[sid]
    num = lambda v: f'{v:.5f}' if isinstance(v, (int, float)) and not isinstance(v, bool) else ('' if v is None else str(v))
    L.toggle(lists_dir, which, ls['run'], sid, on, user, dict(labels='', ra=num(meta.get('ra')), dec=num(meta.get('dec')),
                                                               title=str(meta.get('title') or '')))
    return _json_reply({'ok': True, 'user': user, 'which': which, 'on': on,
                        'name': next((u.get('name') or u['slug'] for u in us if u['slug'] == user), user)})


def static_file(entry, rest, port_map=None):
    root = os.path.realpath(entry['root'])
    rel = urllib.parse.unquote(rest.split('?', 1)[0]).lstrip('/') or '.'      # the root: its index.html, else its listing
    # The path as written must stay inside the site ('..' never leaves it); a symlink the site itself holds is then followed, as
    # the plain hub server (python -m http.server) did. The data-processing page's QA images and movies are such links into Lustre
    # (review_hub/qa_assets/*) and answered 404 from the move to two ports until 2026-10-27 (Gregg: that page on both listeners).
    lexical = os.path.normpath(os.path.join(root, rel))
    if not (lexical == root or lexical.startswith(root + os.sep)):
        return 404, [('Content-Type', 'text/plain')], b'not found'
    full = os.path.realpath(lexical)
    if os.path.isdir(full):
        if not os.path.isfile(os.path.join(full, 'index.html')):    # a folder without an index: listed, as the plain server did
            names = sorted(os.listdir(full))
            rows = ''.join(f'<li><a href="{urllib.parse.quote(n)}{"/" if os.path.isdir(os.path.join(full, n)) else ""}">'
                           f'{html.escape(n)}</a></li>' for n in names)
            body = f'<!doctype html><html><body><h1>{html.escape(rel)}</h1><ul>{rows}</ul></body></html>'
            return 200, [('Content-Type', 'text/html; charset=utf-8')], body.encode()
        full = os.path.join(full, 'index.html')
    if not os.path.isfile(full):
        return 404, [('Content-Type', 'text/plain')], b'not found'
    ext = os.path.splitext(full)[1].lower()
    ctype = {'.html': 'text/html; charset=utf-8', '.png': 'image/png', '.jpg': 'image/jpeg', '.css': 'text/css',
             '.js': 'application/javascript', '.json': 'application/json', '.csv': 'text/csv', '.txt': 'text/plain',
             '.svg': 'image/svg+xml', '.gif': 'image/gif', '.pdf': 'application/pdf'}.get(ext, 'application/octet-stream')
    with open(full, 'rb') as f:
        data = f.read()
    if ext == '.html' and port_map is not None:
        data = rewrite_links(data.decode('utf-8', errors='replace'), port_map).encode('utf-8')
    return 200, [('Content-Type', ctype)], data


def hub_page(store, inspect):
    """A plain index of the registry (the 2026-09-12 hub layout is rendered by the hub builder from the same registry)."""
    rows = []
    for e in store.reg.values():
        if inspect and not e.get('greenlit'):
            continue
        href = f'/{"p" if e["kind"] == "review" else "s"}/{e["id"]}/'
        rows.append(f'<li><a href="{href}">{html.escape(e.get("title") or e["id"])}</a></li>')
    title = 'Inspection hub' if inspect else 'Review hub'
    return (f'<!doctype html><html><head><title>{title}</title></head><body><h1>{title}</h1>{registry_banner(store, inspect)}'
            f'<ul>{"".join(rows)}</ul></body></html>')


def reg_error_public(err):
    """Store.reg_error as the inspection listener (the team's) gives it in /_status and STATUS_PATH: when, the error's class
    and each refused entry's name and error class - no message, path, entry contents or environment, as registry_banner;
    the full text stays in the review listener's reports and in the front's log (review of 2026-12-08, third round)."""
    if not err:
        return err
    out = {'at': err.get('at'), 'error_class': err.get('error_class') or ('RegistryError' if err.get('refused') else None)}
    if err.get('refused'):
        out['refused'] = [{'id': r.get('id'), 'error_class': r.get('error_class') or 'error',
                           'entry_before_serves': bool(r.get('entry_before_serves'))} for r in err['refused']]
    return out


_ERROR_CLASS = re.compile(r'\b([A-Z][A-Za-z0-9_]*(?:Error|Exception|Failed|Exit|Interrupt))\b')


def error_public(x):
    """A build failure (a dict with 'error') as the inspection listener gives it in /_status and STATUS_PATH: its error's
    class only (the first exception name in its text, else 'error') - no message, entry, log path or command, as
    registry_banner (review of 2026-12-08, fourth round)."""
    m = _ERROR_CLASS.search(str((x or {}).get('error') or ''))
    return {'error_class': m.group(1) if m else 'error'}


def state_public(st):
    """A listener's state as the inspection listener gives it: a failed one's error as its class only (error_public)."""
    if not isinstance(st, dict) or 'error' not in st:
        return st
    return dict({k: v for k, v in st.items() if k not in ('error', 'command')}, **error_public(st))


def registry_banner(store, inspect=False):
    """The hub page's banner while the registry is not taken, or entries of it are refused (Store.reg_error): when, why and
    what serves meanwhile - on the page itself, not only in /_status and STATUS_PATH (review of 2026-12-08, item 1). '' when
    the registry was taken whole. On the inspection listener (``inspect``: the team's) it names only each refused entry and
    its error's class - no entry contents, paths or environment; the full text stays in /_status of the review listener and
    in the front's log (review of 2026-12-08, second round)."""
    err = store.reg_error
    if not err:
        return ''
    if inspect:
        if err.get('refused'):
            head = f'{len(err["refused"])} registry entries refused; the other entries are served.'
            rows = ''.join(f'<li>{html.escape(str(r.get("id") or "(an entry without an id)"))}: '
                           f'{html.escape(str(r.get("error_class") or "error"))}'
                           f'{" - its entry of before serves on" if r.get("entry_before_serves") else " - not served"}</li>'
                           for r in err['refused'])
        else:
            head = (f'The registry is not taken ({err.get("error_class") or "error"}); the registry read before is '
                    f'served.')
            rows = ''
    elif err.get('refused'):
        head = (f'The registry {store.registry_path} (read {err.get("at")} UTC): {len(err["refused"])} entries refused; '
                f'the other entries are served.')
        rows = ''.join(f'<li>{html.escape(str(r.get("id") or "(an entry without an id)"))}: '
                       f'{html.escape(str(r.get("error"))[:400])}'
                       f'{" - its entry of before serves on" if r.get("entry_before_serves") else " - not served"}</li>'
                       for r in err['refused'])
    else:
        head = (f'The registry {store.registry_path} is not taken ({err.get("at")} UTC): {str(err.get("error"))[:600]}. '
                f'Serving {err.get("serving") or "the registry read before"}.')
        rows = ''
    return (f'<div id="twoport-registry-error" style="background:#fde8e8;border:2px solid #b00020;color:#000;padding:8px 12px;'
            f'margin:8px 0;font-family:sans-serif"><b>Registry error.</b> {html.escape(head)}'
            f'{"<ul>" + rows + "</ul>" if rows else ""}</div>')


def make_handler(fn):
    """A request handler class answering every GET and POST with fn(method, path, headers, body) -> (status, headers, body)."""
    from http.server import BaseHTTPRequestHandler

    class Router(BaseHTTPRequestHandler):
        def _go(self, method):
            n = int(self.headers.get('Content-Length') or 0)
            body = self.rfile.read(n) if n else b''
            hdrs = {k: v for k, v in self.headers.items()}
            status, out, payload = fn(method, self.path, hdrs, body)
            self.send_response(status)
            for k, v in out:
                self.send_header(k, v)
            self.send_header('Content-Length', str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def do_GET(self):
            self._go('GET')

        def do_POST(self):
            self._go('POST')

        def address_string(self):           # a Unix-socket client has no address
            return 'local'

        def log_message(self, fmt, *args):
            pass
    return Router


# ---------------------------------------------------------------------------------------------------------------------------
# a backend: one page (both its listeners), on a Unix socket
# ---------------------------------------------------------------------------------------------------------------------------


def backend_status(store):
    """The backend's report: per built page the code it was built from ('pages'); per built page its build and index times and
    whether it is older than the registry ('built': stale pages answer requests until their rebuild, queued in 'rebuild_queue')
    or held by its run's publish hold ('held'). The BUILD STATE of a page (lib/serve/register.wait_built): 'built' also names
    what the page was built from ('entry': entry_md5) and when its build started ('build_start', epoch s); 'building' = the
    builds under way or waiting for the build lock; 'errors' = the last failed build per page (its text, the entry it was
    built from, when it started); 'builds_done' = the builds finished so far (a page is 'built' once its report is made, right
    after its build: the report does not take the build lock). 'page' = the page this backend serves; 'states' = per page and
    listener its state now (Store.states: building since T, built at T, failed with the error, cold).
    A PINNED store's (a page backend's) report also names, per built page, the registry state its build read ('registry'),
    whether its run was switched to another version since ('moved'), whether another directory is at its run's path since
    ('replaced'; its run directory - run_identity - at its build: 'run_built', now: 'run_now'), its run's page-index
    manifest at its build and now ('index_built', 'index_now'); and the listeners it builds ('listeners'), their saved
    states ('saved'), the ones loaded from a saved state ('restored_keys', 'restored'), the server's own files it runs
    ('host'): what its front decides a rebuild by (Backends._reasons); and its version holds ('holds': per page and listener
    the hold files, take_holds - a report without it is a backend of older code, which its front holds for:
    Backends._holds_round).
    The report reads NO file (review of 2026-12-08, item 3: it stat'ed the registry, the labels directory and the page-index
    manifest on its reply path, so a Lustre stall made a live backend miss its reports and be killed as hung): 'moved',
    'replaced', 'run_now' and 'index_now' are the values of its last file checks (Store.check_now, made off the reply path:
    start_checks), absent until the first; 'checks' says when they were made ('at', 'age_s'), how long they took ('took_s'),
    a round under way ('running_s') and whether they are 'stale' (older than CHECKS_STALE_REPORTS rounds). 'index_wait_s':
    the seconds its builds waited on their run's page-index rebuild (page_index_guard.waited_s; not counted in the build's
    time limit)."""
    now = time.time()
    with store.lock:
        pages = {_k(*key): store.code_report.get(key) for key in store.pages}
        built = {_k(*key): {'built': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime(pg.built)), 'build_s': pg.build_s,
                            'prime_s': pg.prime_s, 'stale': key in store.stale, 'held': key in store.held,
                            'entry': entry_md5(pg.entry), 'build_start': pg.build_start,
                            'registry': store.reg_built.get(key), 'index_built': store.index_sig.get(key),
                            'run_built': pg.run_id}
                 for key, pg in store.pages.items()}
        mine = list(store.pages.items())
        queue = [_k(*key) for key in store.rebuild_q]
        building = sorted(_k(*key) for key in store.building)
        errors = {_k(*key): dict(store.error_info.get(key) or {}, error=text) for key, text in store.errors.items()}
        held = sorted(_k(*key) for key in store.held)
        state = list(store.reg_state) if store.reg_state else None
        done = store.builds_done
        for key, _pg in mine:                              # the last file checks (check_now), never made here
            built[_k(*key)].update(store.checks.get(key) or {})
        every = getattr(store, 'check_every_s', None) or REPORT_S
        last, running = store.checks_t, store.checks_start
        checks = {'at': _utc(last), 'age_s': round(now - last, 1) if last else None, 'took_s': store.checks_s,
                  'running_s': round(now - running, 1) if running else None, 'every_s': every}
        checks['stale'] = bool((last is None and running is not None and now - running > CHECKS_STALE_REPORTS * every)
                               or (last is not None and now - last > CHECKS_STALE_REPORTS * every))
    states = {_k(*key): st for key, st in store.states().items()}
    with store.lock:
        extra = {'inflight': store.inflight, 'registry_error': store.reg_error,
                 'pinned': store.pinned, 'listeners': ['inspection' if k[1] else 'review' for k in store.want],
                 'saved': {_k(*k): v for k, v in store.saved.items()},
                 'restored_keys': [_k(*k) for k, v in store.restored.items() if 'from' in v],
                 'restored': {_k(*k): v for k, v in store.restored.items()}, 'host': store.host, 'host_root': REPO_ROOT,
                 'checks': checks, 'index_wait_s': round(page_index_guard.waited_s(now), 1),
                 'holds': {_k(*k): [p for _r, _v, p in v] for k, v in store.holds.items()}}
    return dict(extra, **{'page': store.page, 'tree': store.tree, 'pid': os.getpid(), 'build_state': BUILD_STATE,
            'publish_hold': store.publish_hold, 'states': states,
            'registry_mtime': store.reg_mtime, 'registry_state': state, 'gen': store.gen, 'pages': pages, 'built': built,
            'rebuild_queue': queue, 'building': building, 'held': held, 'errors': errors, 'builds_done': done})


def backend_request(store, method, path, headers, body=b''):
    """One forwarded request: the listener it came to is in LISTENER_HEADER (set by the front, never by a browser)."""
    if path == STATUS_PATH:                      # no file read on its reply path: the registry is read by its checks
        return 200, [('Content-Type', 'application/json')], json.dumps(backend_status(store), indent=1).encode()
    who = next((v for k, v in headers.items() if k.lower() == LISTENER_HEADER.lower()), None)
    inspect = who != 'review'                                     # anything but the front's 'review' is the read-only listener
    hdrs = {k: v for k, v in headers.items() if k.lower() != LISTENER_HEADER.lower()}
    return serve_request(store, inspect, method, path, hdrs, body)


class _UnixHTTPServer(socketserver.ThreadingMixIn, socketserver.UnixStreamServer):
    daemon_threads = True


def start_checks(store, every_s=REPORT_S):
    """A backend's checker thread: Store.check_now every ``every_s`` s (its front's report interval), off the report's reply
    path. Returns the thread."""
    store.check_every_s = float(every_s)

    def run():
        while True:
            try:
                store.check_now()
            except Exception as exc:                           # noqa: BLE001 - the next round tries again
                print(f'two-port: file checks failed: {type(exc).__name__}: {exc}', flush=True)
            time.sleep(store.check_every_s)
    t = threading.Thread(target=run, name='two-port-checks', daemon=True)
    t.start()
    return t


def serve_backend(registry_path, page, tree, socket_path, publish_hold=False, build_wait_s=BUILD_WAIT_S, listeners=('review',),
                  state_dir=None, restore=False, registry_fallback=None, check_s=REPORT_S):
    """Serve one page of one code tree on a Unix socket until killed: a PINNED store that builds the page's ``listeners`` once,
    at its start, in the background (its report answers at once), and never rebuilds them (its front starts another backend
    for that: Backends). With ``state_dir`` each listener built is saved there (page_state); with ``restore`` each is first
    loaded from its page's saved state - a crash replacement - and built when that is refused. Its file checks (the
    registry, its run's version and page index) are made every ``check_s`` s by a thread of their own (start_checks), never
    on its report's reply path."""
    host = host_files()                                    # before the package is unbound below
    # the page code imports production's exopipe package (classify_transients: from exopipe.common import phase2_config); this
    # process was started from the refactor's tree, whose package is also named exopipe - unbound here, so the page code
    # resolves the name exactly as its own process does today
    for name in [n for n in sys.modules if n == 'exopipe' or n.startswith('exopipe.')]:
        sys.modules.pop(name, None)
    sys.path[:] = [x for x in sys.path if os.path.realpath(x or '.') != os.path.realpath(REPO_ROOT)]
    importlib.invalidate_caches()
    store = Store(registry_path, tree=tree, page=page, publish_hold=publish_hold, build_wait_s=build_wait_s, pinned=True,
                  fallback=registry_fallback)
    store.host = host
    try:
        os.unlink(socket_path)
    except FileNotFoundError:
        pass
    def handle(m, p, h, b):
        if p == STATUS_PATH:
            return backend_request(store, m, p, h, b)
        with store.lock:
            store.inflight += 1                            # its front stops it once replaced only when none is in flight
        try:
            return backend_request(store, m, p, h, b)
        finally:
            with store.lock:
                store.inflight -= 1
    srv = _UnixHTTPServer(socket_path, make_handler(handle))
    os.chmod(socket_path, 0o600)
    print(f'two-port backend {os.getpid()}: page {page} ({", ".join(listeners)}) of code tree {store.tree} on {socket_path}'
          + (f'; loading its saved state from {state_dir}' if restore and state_dir else ''), flush=True)
    store.build_eager([(page, x == 'inspection') for x in listeners], state_dir=state_dir, restore=restore)
    start_checks(store, check_s)
    srv.serve_forever()


class _UDSConnection(http.client.HTTPConnection):
    def __init__(self, path, timeout=900):
        super().__init__('localhost', timeout=timeout)
        self._path = path

    def connect(self):
        s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        s.settimeout(self.timeout)
        s.connect(self._path)
        self.sock = s


def _uds_get(path, url, timeout=30):
    c = _UDSConnection(path, timeout=timeout)
    try:
        c.request('GET', url)
        r = c.getresponse()
        return r.status, r.read()
    finally:
        c.close()


# ---------------------------------------------------------------------------------------------------------------------------
# the front: the two listeners, and the supervisor of the page backends (built in the background, swapped in when ready)
# ---------------------------------------------------------------------------------------------------------------------------


def proc_memory(pid):
    """{'rss_mib': resident memory, 'peak_mib': its peak} of process ``pid`` in MiB (/proc/<pid>/status VmRSS, VmHWM), or {}."""
    out = {}
    try:
        with open(f'/proc/{pid}/status') as f:
            for line in f:
                k, _, v = line.partition(':')
                if k in ('VmRSS', 'VmHWM'):
                    out['rss_mib' if k == 'VmRSS' else 'peak_mib'] = round(int(v.split()[0]) / 1024.0, 1)
    except (OSError, ValueError, IndexError):
        pass
    return out


def proc_start_ticks(pid):
    """When process ``pid`` started (clock ticks after boot, /proc/<pid>/stat field 22), or None when it does not run (a zombie
    included). With the pid it names one process: a pid is reused, its start time is not."""
    try:
        with open(f'/proc/{pid}/stat') as f:
            s = f.read()
        rest = s[s.rindex(')') + 2:].split()
        return None if rest[0] in ('Z', 'X') else int(rest[19])
    except (OSError, ValueError, IndexError):
        return None


def proc_cmdline(pid):
    try:
        with open(f'/proc/{pid}/cmdline', 'rb') as f:
            return [x.decode(errors='replace') for x in f.read().split(b'\0') if x]
    except OSError:
        return []


def cgroup_headroom_mib(cg_root='/sys/fs/cgroup'):
    """The least memory (MiB) any cgroup (v2) of this process and its parents may still take (memory.max - memory.current;
    a user session's slice is capped), or None when none is capped."""
    try:
        with open('/proc/self/cgroup') as f:
            path = next((x.split(':', 2)[2].strip() for x in f if x.startswith('0::')), None)
    except OSError:
        return None
    out = None
    while path:
        d = os.path.join(cg_root, path.lstrip('/'))
        try:
            with open(os.path.join(d, 'memory.max')) as f:
                mx = f.read().strip()
            if mx != 'max':
                with open(os.path.join(d, 'memory.current')) as f:
                    room = (int(mx) - int(f.read().strip())) / 1048576.0
                out = room if out is None else min(out, room)
        except (OSError, ValueError):
            pass
        if path in ('/', ''):
            break
        path = os.path.dirname(path.rstrip('/'))
    return out


def mem_available_mib():
    """The memory (MiB) this front's backends may still take: the node's MemAvailable (/proc/meminfo), or the room left in
    its cgroup when less (cgroup_headroom_mib); None when neither is known."""
    avail = None
    try:
        with open('/proc/meminfo') as f:
            for line in f:
                if line.startswith('MemAvailable:'):
                    avail = int(line.split()[1]) / 1024.0
                    break
    except (OSError, ValueError, IndexError):
        pass
    room = cgroup_headroom_mib()
    if room is not None:
        avail = room if avail is None else min(avail, room)
    return avail


class ForwardTimeout(RuntimeError):
    """A forwarded request got no answer within the forward timeout."""


class _NotSent(OSError):
    """A backend's socket refused the connection: nothing of the request reached it (it may be sent elsewhere)."""


def _uds_request(sock_path, method, url, headers=None, body=b'', timeout=30.0):
    """(status, headers, body) of one HTTP request to the Unix socket ``sock_path``. _NotSent when it cannot be connected to."""
    c = _UDSConnection(sock_path, timeout=timeout)
    try:
        try:
            c.connect()
        except OSError as exc:
            raise _NotSent(f'{type(exc).__name__}: {exc}') from None
        c.request(method, url, body=body or None, headers=headers or {})
        r = c.getresponse()
        payload = r.read()
        out = [(k, v) for k, v in r.getheaders()
               if k.lower() not in ('content-length', 'connection', 'date', 'server', 'transfer-encoding')]
        return r.status, out, payload
    finally:
        c.close()


def _k(pid, insp):
    return f'{pid}{":inspection" if insp else ""}'


def write_json(path, obj, indent=None, sync=False):
    """Write ``obj`` to ``path`` through <path>.part<pid> and one rename. The temporary files an earlier write left (one that
    failed, or a process that died while writing: <path>.part*) are removed first - only the supervising front writes these
    files (STATE_FILE, REG_SNAPSHOT; stop_backends when no front supervises) - and one that fails now is removed at once
    (review of 2026-12-08, item 8)."""
    d, base = os.path.split(os.path.abspath(path))
    try:
        names = os.listdir(d)
    except OSError:
        names = []
    for f in names:
        if f.startswith(base + '.part'):
            try:
                os.unlink(os.path.join(d, f))
            except OSError:
                pass
    tmp = f'{path}.part{os.getpid()}'
    try:
        with open(tmp, 'w') as f:
            json.dump(obj, f, indent=indent)
            if sync:
                f.flush()
                os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


class _Backend:
    """One backend process of a page: its socket and log, its pid and start time (together its identity: an adopted backend
    is no child of this front), the listeners it builds, why it was started; and, here in the front, its role ('starting',
    'building', 'verifying': a candidate; 'active': the page's route; 'retiring': replaced, stopped once drained), its
    requests in flight and its last report."""

    FIELDS = ('page', 'tree', 'keys', 'sock', 'log', 'pid', 'ticks', 'why', 'restore', 'entry', 'started', 'built_at')

    def __init__(self, page, tree, keys, sock, log, pid, ticks, proc=None, why='', restore=False, entry=None):
        self.page, self.tree, self.keys, self.sock, self.log = page, tree, list(keys), sock, log
        self.pid, self.ticks, self.proc, self.why, self.restore, self.entry = pid, ticks, proc, why, bool(restore), entry
        self.started = time.time()
        self.built_at = None
        self.state = 'starting'
        self.inflight = 0
        self.report = None
        self.retired_t = None
        self.retire_why = None
        self.verify = None
        self.saved = {}
        self.adopted = proc is None
        self.dead = False
        self.missed = 0                     # reports asked in a row without an answer (a serving backend: hung, _refresh)
        self.report_t = time.time()         # when it last answered its report

    def to_state(self):
        return {k: getattr(self, k) for k in self.FIELDS}

    @classmethod
    def from_state(cls, rec):
        b = cls(rec['page'], rec['tree'], rec['keys'], rec['sock'], rec['log'], int(rec['pid']), rec['ticks'],
                why=rec.get('why') or '', restore=rec.get('restore'), entry=rec.get('entry'))
        b.started, b.built_at = rec.get('started') or b.started, rec.get('built_at')
        return b

    def alive(self):
        if self.dead:
            return False
        if self.proc is not None:
            if self.proc.poll() is not None:
                self.dead = True
        elif self.ticks is None or proc_start_ticks(self.pid) != self.ticks:
            self.dead = True
        return not self.dead

    def ours(self):
        """True when pid is still this backend: the same start time, and a two_port backend's command line on its socket."""
        a = proc_cmdline(self.pid)
        return (self.ticks is not None and proc_start_ticks(self.pid) == self.ticks and 'backend' in a and self.sock in a
                and any(x.endswith('two_port') or x.endswith('two_port.py') for x in a))

    def stop(self, wait_s=10.0):
        """Stop it - its exact pid, only while ours(): SIGTERM, SIGKILL after wait_s - and remove its socket file."""
        if self.alive() and self.ours():
            try:
                os.kill(self.pid, signal.SIGTERM)
                os.kill(self.pid, signal.SIGCONT)              # a stopped (hung) process handles it too
            except ProcessLookupError:
                pass
            t_end = time.time() + wait_s
            while time.time() < t_end and self.alive():
                time.sleep(0.05)
            if self.alive() and self.ours():
                try:
                    os.kill(self.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                t_end = time.time() + 5.0
                while time.time() < t_end and self.alive():
                    time.sleep(0.05)
        if self.proc is not None:
            try:
                self.proc.wait(5)
            except subprocess.TimeoutExpired:
                pass
        self.dead = True
        try:
            os.unlink(self.sock)
        except OSError:
            pass

    def log_tail(self, n=1500):
        try:
            with open(self.log, 'rb') as f:
                f.seek(0, 2)
                f.seek(max(0, f.tell() - n))
                return f.read().decode('utf-8', 'replace')
        except OSError:
            return ''


class Backends:
    """THE SUPERVISOR of the page backends: one process per page (both its listeners), built in the background and swapped
    in when ready (Gregg 2026-12-01, after the hub was offline for most of a day: "These pages should be built in the
    background and only swapped in when ready. THere should be no downtime").
    - Every registered review page gets a backend, built in the background: at the front's start and when it is registered
      (a page requested first; eager=False: only pages requested).
    - A page that serves is never rebuilt in place. Its rebuild - its entry or its listeners changed, the registry changed (a
      page builds its cross-tier and sibling links from the other runs: Store.reload), its code or the server's changed, its
      run was switched to another version or replaced (another directory at its path: Store.replaced), its run's page index
      changed (not while it is rebuilt: its manifest absent after a build on one) - starts a NEW backend (a candidate) that
      builds both listeners. Once built (and saved), a GET of the page's main path on each listener must answer 200; only then is
      the route switched (one assignment under the lock: the next request goes to the new backend), and the old backend is
      stopped once its requests in flight are answered (drained). A candidate that fails (its start, its build, its
      verification) is stopped: the old backend keeps serving and the failure is reported (front_status); it is tried again
      when what it is built from changes, or after FAILED_RETRY_S.
    - A backend that serves is stopped only when its page leaves the registry (no idle stop, no eviction). A build starts only
      within the MEMORY BUDGET (_fits): the resident memory of every backend, plus what the builds under way are still
      expected to take, plus this build's expectation, within budget_mib; and the node's MemAvailable less those within it
      stays above reserve_mib. A build that does not fit is deferred - the old backend serves - and the reason is reported.
      A build is expected to take PEAK_MARGIN x the peak memory (VmHWM) of the page's last backend (page_mib_default when
      none was measured); a build under way while MemAvailable falls below half the reserve is stopped (_mem_guard).
    - A backend that dies, or answers no report for hung_s (HUNG_REPORTS asked in a row: hung, then stopped), is replaced
      at once: from its page's saved state (state_dir; page_state, node-local) in seconds - beside a rebuild under way, which
      goes on - or built again when none can be loaded. A restore is never held back by a failed build nor stopped by the
      memory guard. Requests wait for it up to build_wait_s, then 503 "being rebuilt". A build that has not ended within
      build_timeout_s fails. The saved states of pages that left the registry are deleted (_prune_states).
    - BACKENDS OUTLIVE THE FRONT: each runs in its own session; the front keeps its routes in <sock_dir>/STATE_FILE, and a
      new front adopts the live backends of that file (pid, start time, command line and report checked) instead of
      building them again; a backend in the socket directory that no route names is stopped. One front supervises a socket
      directory (an flock of <sock_dir>/SUPERVISOR_LOCK); a second front started on it (a restart, both listening on
      SO_REUSEPORT listeners for a moment) routes from the state file until the lock is free, then supervises."""

    STATUS_TIMEOUT_S = 10.0                   # s, one backend's report

    def __init__(self, registry_path, sock_dir=None, python=None, publish_hold=False, forward_timeout=None, build_wait_s=None,
                 state_dir=None, mem_budget_gib=None, mem_reserve_gib=None, max_builds=None, store=None, eager=True,
                 start_timeout=None, page_mib_default=None, tick_s=None, report_s=None, code_check_s=None,
                 retire_grace_s=None, failed_retry_s=None, build_timeout_s=None, hung_s=None, hold_sweep_s=None):
        self.registry_path = os.path.abspath(registry_path)
        self.sock_dir = os.path.abspath(sock_dir or SOCK_DIR)
        longest = self.sock_for('x', 1 << 28)
        if len(longest.encode()) > SOCK_PATH_MAX:      # a backend could never bind it
            raise ValueError(f'socket directory {self.sock_dir} is too long: {longest} has {len(longest.encode())} bytes, a Unix '
                             f'socket path at most {SOCK_PATH_MAX} - give a shorter --sock-dir')
        os.makedirs(self.sock_dir, exist_ok=True)
        self.state_dir = os.path.abspath(state_dir) if state_dir else None
        if self.state_dir:
            os.makedirs(self.state_dir, exist_ok=True)
        self.python = python or sys.executable
        self.publish_hold = bool(publish_hold)
        self.forward_timeout = FORWARD_TIMEOUT_S if forward_timeout is None else float(forward_timeout)
        self.build_wait_s = BUILD_WAIT_S if build_wait_s is None else float(build_wait_s)
        self.budget_mib = 1024.0 * (MEM_BUDGET_GIB if mem_budget_gib is None else float(mem_budget_gib))
        self.reserve_mib = 1024.0 * (MEM_RESERVE_GIB if mem_reserve_gib is None else float(mem_reserve_gib))
        self.max_builds = MAX_BUILDS if max_builds is None else int(max_builds)
        self.page_mib_default = PAGE_MIB_DEFAULT if page_mib_default is None else float(page_mib_default)
        self.start_timeout = START_TIMEOUT_S if start_timeout is None else float(start_timeout)
        self.tick_s = TICK_S if tick_s is None else float(tick_s)
        self.report_s = REPORT_S if report_s is None else float(report_s)
        self.code_check_s = CODE_CHECK_S if code_check_s is None else float(code_check_s)
        self.retire_grace_s = RETIRE_GRACE_S if retire_grace_s is None else float(retire_grace_s)
        self.failed_retry_s = FAILED_RETRY_S if failed_retry_s is None else float(failed_retry_s)
        self.build_timeout = BUILD_TIMEOUT_S if build_timeout_s is None else float(build_timeout_s)
        self.hung_s = HUNG_S if hung_s is None else float(hung_s)
        self.hold_sweep_s = HOLD_SWEEP_S if hold_sweep_s is None else float(hold_sweep_s)
        self._holds_t = 0.0                 # when the last round over the page holds started (_holds_round)
        self._holds_th = None               # ... its thread (never two at once)
        self.eager = bool(eager)
        self.store = store if store is not None else Store(self.registry_path, builds=False)
        self.store.take_before(os.path.join(self.sock_dir, REG_SNAPSHOT))   # an entry refused now: its entry of before
        self.mem_available = mem_available_mib          # replaceable (tests)
        self.state_file = os.path.join(self.sock_dir, STATE_FILE)
        self.lock = threading.RLock()
        self.cv = threading.Condition(self.lock)
        self.active = {}                    # page -> its _Backend that answers (the route)
        self.cands = {}                     # page -> its _Backend being started, built or verified
        self.restoring = {}                 # page -> its restore from its saved state (its backend died), beside self.cands
        self.retiring = []                  # replaced backends, stopped once drained
        self.pending = {}                   # page -> why its active backend is to be replaced (the last reasons found)
        self.failures = {}                  # page -> its last failed candidate: when, the error, its log, what it was made of
        self.deferred = {}                  # page -> why its build waits for memory (the budget)
        self.queued = {}                    # page -> why it waits for one of the max_builds build slots
        self.requested = {}                 # page -> when a request found it without a backend (built first)
        self.crashed = {}                   # page -> its active backend that died (being replaced)
        self.swaps = {}                     # page -> its last swap: when, from and to which pid, why, the verification
        self.held = set()                   # pages kept on their build by their run's publish hold (the option)
        self.peaks = {}                     # page -> the peak memory (MiB) of its last backend
        self.role = None                    # 'supervisor' or 'follower'
        self._lock_fd = None
        self._spawn_n = iter(range(1, 1 << 62))
        self._md5 = {}                      # path -> (checked at, (inode, size, mtime ns), md5)
        self._halt = threading.Event()
        self._wake = threading.Event()
        self._dirty = False
        self._guard_stopping = []           # builds the memory guard stopped, until their processes ended
        self._own_states = bool(self.state_dir) and self._own_state_dir()
        self._report_t = 0.0
        self._state_sig = None
        self._seen_reg = None
        fd = os.open(os.path.join(self.sock_dir, SUPERVISOR_LOCK), os.O_RDWR | os.O_CREAT | os.O_CLOEXEC, 0o600)
        self._lock_fd = fd
        if self._try_lock():
            self.role = 'supervisor'
            self._adopt()
        else:
            self.role = 'follower'
            print(f'two-port: another front supervises {self.sock_dir}; this one routes from {self.state_file} until it ends',
                  flush=True)
            self._follow()
        self._thread = threading.Thread(target=self._loop, name='two-port-supervisor', daemon=True)
        self._thread.start()

    # -- identity, state file, adoption ------------------------------------------------------------------------------------
    def sock_for(self, page, n):
        return os.path.join(self.sock_dir, f'tp_{hashlib.md5(page.encode()).hexdigest()[:8]}_{os.getpid():x}_{n:x}.sock')

    @staticmethod
    def _keys(e):
        return ['review'] + (['inspection'] if e.get('greenlit') else [])

    def _slot(self, c):
        """The dict of a candidate: self.restoring (a restore) or self.cands (a build)."""
        return self.restoring if c.restore else self.cands

    def _own_state_dir(self):
        """True when this front's registry owns state_dir (<state_dir>/STATE_OWNER names it; written when missing): only then
        are the saved states of pages that left the registry deleted (_prune_states), never another registry's."""
        p = os.path.join(self.state_dir, STATE_OWNER)
        try:
            with open(p) as f:
                return f.read().strip() == self.registry_path
        except FileNotFoundError:
            try:
                with open(p, 'x') as f:
                    f.write(self.registry_path + '\n')
                return True
            except OSError:
                return False
        except OSError:
            return False

    def _try_lock(self):
        try:
            fcntl.flock(self._lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return True
        except BlockingIOError:
            return False

    def _read_state(self):
        try:
            with open(self.state_file) as f:
                st = json.load(f)
            return st if isinstance(st, dict) and st.get('format') == STATE_FORMAT else None
        except (OSError, ValueError):
            return None

    def _write_state(self):
        with self.lock:
            obj = {'format': STATE_FORMAT, 'front_pid': os.getpid(), 'written': _utc(time.time()),
                   'registry': self.registry_path, 'state_dir': self.state_dir,
                   'active': {p: b.to_state() for p, b in self.active.items()},
                   'candidates': {p: b.to_state() for p, b in self.cands.items()},
                   'restoring': {p: b.to_state() for p, b in self.restoring.items()},
                   'retiring': [b.to_state() for b in self.retiring], 'peaks': dict(self.peaks)}
        write_json(self.state_file, obj, indent=1, sync=True)

    def _adopt(self):
        """Adopt the backends of the state file (the front before this one): alive and the same process (start time, command
        line with its socket and page); one whose report is late (a slow file system) is adopted too, its report asked again
        in the next rounds (a serving one that answers none for hung_s is replaced, _refresh). A report that names another
        page refuses it. The retiring ones are stopped once drained (the front before may still forward to them); every
        other backend in the socket directory (a socket no route names) is stopped, and the sockets nothing answers are
        removed."""
        st = self._read_state() or {}
        self.peaks.update({k: float(v) for k, v in (st.get('peaks') or {}).items()})
        known, adopted = set(), []
        recs = [('active', p, r) for p, r in (st.get('active') or {}).items()] + \
               [('candidate', p, r) for p, r in (st.get('candidates') or {}).items()] + \
               [('restore', p, r) for p, r in (st.get('restoring') or {}).items()]
        bs = []
        for role, page, rec in recs:
            try:
                b = _Backend.from_state(rec)
            except (KeyError, TypeError, ValueError):
                continue
            known.add(b.sock)
            bs.append((role, page, b))
        reps = self._reports([b for _r, _p, b in bs])
        for (role, page, b), rep in zip(bs, reps):
            mine = b.alive() and b.ours() and _opt(proc_cmdline(b.pid), '--page') == page
            if not mine or (rep is not None and rep.get('page') != page):
                why = ('not running' if not b.alive() else 'not that process' if not mine else
                       f'its report names page {rep.get("page")}')
                print(f'two-port: not adopted: the {role} backend of {page} (pid {b.pid}): {why}', flush=True)
                if b.alive() and b.ours():
                    self._stop_async(b, keep_log=True)
                continue
            if rep is None:                                    # ours and alive, its report late: adopted, asked again
                b.missed = 1
                print(f'two-port: {page}: the {role} backend (pid {b.pid}) did not report within {self.STATUS_TIMEOUT_S:.0f} '
                      f's; adopted, its report asked again', flush=True)
            b.report = rep
            with self.lock:
                if role == 'active':
                    b.state = 'active'
                    self.active[page] = b
                elif page not in self._slot(b):
                    b.state = 'building'
                    self._slot(b)[page] = b
            adopted.append(f'{page}:{b.pid}' + ('' if role == 'active' else f'({role})'))
        for rec in st.get('retiring') or []:
            try:
                b = _Backend.from_state(rec)
            except (KeyError, TypeError, ValueError):
                continue
            known.add(b.sock)
            if b.alive() and b.ours():                         # stopped once drained (_drain), as a backend this front retired
                b.state, b.retired_t, b.retire_why = 'retiring', time.time(), 'retiring under the front before this one'
                with self.lock:
                    self.retiring.append(b)
        for f in sorted(os.listdir(self.sock_dir)):
            p = os.path.join(self.sock_dir, f)
            if f.startswith('tp_') and f.endswith('.sock') and p not in known:
                self._orphan(p)
        if adopted:
            print(f'two-port: adopted {len(adopted)} backends from {self.state_file}: {" ".join(adopted)}', flush=True)
        self._dirty = True

    def _orphan(self, path):
        """A socket in the socket directory that no route names: its backend (its report's pid, checked) is stopped; a socket
        nothing answers on is removed."""
        try:
            st, _h, body = _uds_request(path, 'GET', STATUS_PATH, timeout=5.0)
            rep = json.loads(body) if st == 200 else {}
        except _NotSent:
            rep = None
        except Exception:                                      # noqa: BLE001 - it answers, but not a report: left alone
            return
        if rep is None:
            try:
                os.unlink(path)
            except OSError:
                pass
            return
        pid = rep.get('pid')
        if isinstance(pid, int):
            b = _Backend(rep.get('page') or '?', rep.get('tree') or '', [], path, path[:-5] + '.log', pid,
                         proc_start_ticks(pid))
            if b.ours():
                print(f'two-port: stopping a backend no route names: {rep.get("page")} pid {pid} ({path})', flush=True)
                self._stop_async(b, keep_log=False)

    def _follow(self):
        """A follower's routes: the state file's active backends (re-read when it changed), their requests in flight kept."""
        try:
            sig = registry_state(os.stat(self.state_file))
        except OSError:
            return
        if sig == self._state_sig:
            return
        st = self._read_state() or {}
        self._state_sig = sig
        with self.lock:
            new = {}
            for page, rec in (st.get('active') or {}).items():
                try:
                    b = _Backend.from_state(rec)
                except (KeyError, TypeError, ValueError):
                    continue
                cur = self.active.get(page)
                new[page] = cur if cur is not None and (cur.pid, cur.ticks) == (b.pid, b.ticks) else b
                new[page].state = 'active'
            self.active = new
            self.cv.notify_all()

    # -- the supervisor's rounds -------------------------------------------------------------------------------------------
    def _loop(self):
        while not self._halt.is_set():
            try:
                if self.role == 'follower':
                    if self._try_lock():
                        self.role = 'supervisor'
                        print(f'two-port: the front before this one ended; this one supervises {self.sock_dir} now', flush=True)
                        self._adopt()
                    else:
                        self._follow()
                if self.role == 'supervisor':
                    self._tick()
            except Exception as exc:                           # noqa: BLE001 - a round that failed; the next one tries again
                print(f'two-port: supervisor round failed: {type(exc).__name__}: {exc}', flush=True)
            self._wake.wait(self.tick_s)
            self._wake.clear()

    def _tick(self):
        now = time.time()
        try:
            self.store.reload()
        except Exception as exc:                               # noqa: BLE001 - the registry read before serves on (reload)
            print(f'two-port: registry not read ({exc}); the registry read before serves on', flush=True)
        reg = collections.OrderedDict((e['id'], e) for e in self.store.reg.values() if e['kind'] == 'review')
        with self.cv:
            for page in [p for p in self.active if p not in reg]:
                self._retire(self.active.pop(page), 'its page left the registry')
            for page in [p for p in self.cands if p not in reg]:
                self._discard(self.cands.pop(page), 'its page left the registry')
            for page in [p for p in self.restoring if p not in reg]:
                self._discard(self.restoring.pop(page), 'its page left the registry')
            for d in (self.failures, self.deferred, self.queued, self.requested, self.crashed, self.pending, self.swaps):
                for p in [p for p in d if p not in reg]:
                    d.pop(p)
            self.held &= set(reg)
            for page, b in list(self.active.items()):
                if not b.alive():
                    self.active.pop(page)
                    self.crashed[page] = {'at': now, 'pid': b.pid, 'log': b.log, 'built_at': b.built_at}
                    self._dirty = True
                    print(f'two-port: {page}: its backend (pid {b.pid}) is gone; replacing it '
                          f'{"from its saved state" if self.state_dir else "by a new build"} (log {b.log})', flush=True)
                    self.cv.notify_all()
        for page, c in list(self.cands.items()) + list(self.restoring.items()):
            self._advance(page, c, now)
        reg_sig = self.store.reg_state
        if reg_sig != self._seen_reg:
            self._snapshot_registry()
        if now - self._report_t >= self.report_s or reg_sig != self._seen_reg:
            self._report_t, self._seen_reg = now, reg_sig
            self._refresh(reg)
            self._prune_states(reg)
        if now - self._holds_t >= self.hold_sweep_s and not (self._holds_th and self._holds_th.is_alive()):
            self._holds_t = now
            with self.lock:
                bs = list(self.active.values()) + list(self.cands.values()) + list(self.restoring.values()) + \
                    list(self.retiring)
            self._holds_th = threading.Thread(target=self._holds_round, args=(bs, dict(reg)), name='two-port-holds',
                                              daemon=True)
            self._holds_th.start()
        self._schedule(reg, now)
        self._drain(now)
        self._mem_guard()
        if self._dirty:
            self._dirty = False
            self._write_state()

    def _advance(self, page, c, now):
        """One round of a candidate: failed when its process ended or never answered, or a listener's build failed; once every
        listener is built (and saved), verified and swapped in by a thread of its own."""
        if c.state == 'verifying':
            return
        if not c.alive():
            return self._fail(page, c, f'its backend (pid {c.pid}) exited: ...{c.log_tail(600)}')
        waited = float((c.report or {}).get('index_wait_s') or 0.0)   # on its run's page-index rebuild: not counted
        if now - c.started - waited > self.build_timeout:
            return self._fail(page, c, f'its build did not end within {self.build_timeout:.0f} s (pid {c.pid}; '
                                       f'{waited:.0f} s more waiting on its run\'s page-index rebuild not counted): stopped')
        rep = self._report(c, timeout=5.0)
        if rep is None:
            if c.state == 'starting' and now - c.started > self.start_timeout:
                self._fail(page, c, f'its backend (pid {c.pid}) did not answer within {self.start_timeout:.0f} s')
            return
        c.report, c.state = rep, 'building'
        keys = [_k(page, x == 'inspection') for x in c.keys]
        built, errors, building = rep.get('built') or {}, rep.get('errors') or {}, set(rep.get('building') or [])
        bad = [k for k in keys if k in errors and k not in building and k not in built]
        if bad:
            return self._fail(page, c, f'{bad[0]}: {errors[bad[0]].get("error")}', dict(errors[bad[0]], key=bad[0]))
        done = set(rep.get('saved') or {}) | set(rep.get('restored_keys') or [])
        if all(k in built for k in keys) and (not self.state_dir or all(k in done for k in keys)):
            c.state = 'verifying'
            threading.Thread(target=self._verify_swap, args=(page, c), name=f'two-port-verify-{page}', daemon=True).start()

    def _verify_swap(self, page, c):
        """A GET of the page's main path on each listener of the candidate must answer 200; then it is swapped in."""
        res, ok = {}, True
        for lst in c.keys:
            t = time.time()
            try:
                st = _uds_request(c.sock, 'GET', f'/p/{page}/', {LISTENER_HEADER: lst}, timeout=VERIFY_TIMEOUT_S)[0]
            except Exception as exc:                           # noqa: BLE001 - a failed verification
                st = f'{type(exc).__name__}: {exc}'
            res[lst] = {'status': st, 's': round(time.time() - t, 2)}
            ok = ok and st == 200
        if not ok:
            return self._fail(page, c, 'verification: GET /p/{}/ answered {}'.format(
                page, ', '.join(f'{k} {v["status"]}' for k, v in res.items())))
        self._swap(page, c, res)

    def _swap(self, page, c, res):
        with self.cv:
            slot = self._slot(c)
            if slot.get(page) is not c:                        # its page left, or another candidate replaced it
                self._discard(c, 'no longer the page\'s candidate')
                return
            now = time.time()
            old = self.active.get(page)
            slot.pop(page)
            if not c.restore and page in self.restoring:       # the rebuild came in before the restore started beside it
                self._discard(self.restoring.pop(page), 'the page\'s rebuild was swapped in first')
            c.state, c.built_at, c.verify = 'active', now, res
            c.missed, c.report_t = 0, now                     # serving from now: its reports counted from now (_refresh)
            self.active[page] = c                              # THE SWAP: the next request goes to c
            self.swaps[page] = {'at': _utc(now), 'to_pid': c.pid, 'from_pid': old.pid if old else None, 'why': c.why,
                                'took_s': round(now - c.started, 1), 'verify': res, 'restore': c.restore}
            for d in (self.failures, self.deferred, self.queued, self.requested, self.crashed, self.pending):
                d.pop(page, None)
            if old is not None:
                self._retire(old, f'replaced by pid {c.pid} ({c.why})')
            self._dirty = True
            self.cv.notify_all()
        c.saved = self._promote(page, c)
        m = proc_memory(c.pid)
        if m.get('peak_mib'):
            self.peaks[page] = m['peak_mib']
        self._wake.set()
        ver = ' '.join(f'{k} {v["status"]}' for k, v in res.items())
        print(f'two-port: {page}: pid {c.pid} swapped in ({c.why}; {now - c.started:.0f} s; verified {ver})'
              + (f', replacing pid {old.pid}' if old else ''), flush=True)

    def _promote(self, page, c):
        """The candidate's saved states (its own file names) become the page's (state_path): a crash replacement loads them."""
        out = {}
        for k, info in ((c.report or {}).get('saved') or {}).items():
            src = info.get('path')
            if not self.state_dir or not src:
                out[k] = info
                if self.state_dir and info.get('error'):      # not saved: the saved state is the replaced version's - gone,
                    dst = state_path(self.state_dir, (page, k.endswith(':inspection')))     # a crash then builds the page
                    try:
                        os.unlink(dst)
                        out[k] = dict(info, removed=dst)
                    except OSError:
                        pass
                continue
            dst = state_path(self.state_dir, (page, k.endswith(':inspection')))
            try:
                os.replace(src, dst)
                out[k] = dict(info, path=dst)
            except OSError as exc:                             # as a failed save: the state of the version it replaced is
                out[k] = dict(info, error=f'not promoted: {exc}')     # deleted (a crash then builds the page, never loads
                try:                                                   # an older version; review of 2026-12-08, item 8)
                    os.unlink(dst)
                    out[k]['removed'] = dst
                except OSError:
                    pass
                try:
                    os.unlink(src)
                except OSError:
                    pass
        return out

    def _fail(self, page, c, error, info=None):
        info = info or {}
        with self.cv:
            slot = self._slot(c)
            if slot.get(page) is c:
                slot.pop(page)
            if c.restore:                                      # a failed restore: the page is built instead (_schedule)
                cr = self.crashed.get(page)
                if cr is not None:
                    cr['restore_error'] = str(error)[:1000]
                self._dirty = True
                self.cv.notify_all()
                print(f'two-port: {page}: the restore in pid {c.pid} failed: {str(error)[:300]}; the page is built instead '
                      f'(log {c.log})', flush=True)
                self._stop_async(c, keep_log=True)
                return
            prev = self.failures.get(page)
            self.failures[page] = {'at': time.time(), 'error': str(error)[:4000], 'pid': c.pid, 'log': c.log, 'why': c.why,
                                   'sig': self._sig(page), 'entry': info.get('entry') or c.entry, 't': time.time(),
                                   'key': info.get('key') or _k(page, False), 'index_stale': bool(info.get('index_stale')),
                                   'command': info.get('command') or ''}
            self._dirty = True
            self.cv.notify_all()
        if prev and prev.get('log') and prev['log'] != c.log:
            try:
                os.unlink(prev['log'])
            except OSError:
                pass
        print(f'two-port: {page}: the build in pid {c.pid} ({c.why}) failed; '
              f'{"the page built before serves on" if page in self.active else "the page is not served"}: '
              f'{str(error)[:300]} (log {c.log})', flush=True)
        self._stop_async(c, keep_log=True)

    def _retire(self, b, why):
        """(under self.lock) b answers no new request; it is stopped once its requests in flight are answered (_drain)."""
        b.state, b.retired_t, b.retire_why = 'retiring', time.time(), why
        self.retiring.append(b)
        self._dirty = True

    def _discard(self, c, why):
        print(f'two-port: {c.page}: candidate pid {c.pid} stopped: {why}', flush=True)
        self._stop_async(c, keep_log=False)
        self._dirty = True

    def _stop_async(self, b, keep_log):
        def run():
            b.stop()
            if self.state_dir:                                  # its own saved states that were never promoted
                for k in b.keys:
                    p = state_path(self.state_dir, (b.page, k == 'inspection'))[:-len('.pkl')] + f'.{b.pid}.pkl'
                    try:
                        os.unlink(p)
                    except OSError:
                        pass
            # its version holds, now that it ended: released unless the page's saved state still references them
            release_holds([p for ps in ((b.report or {}).get('holds') or {}).values() for p in ps], stale_only=True)
            if not keep_log:
                try:
                    os.unlink(b.log)
                except OSError:
                    pass
        threading.Thread(target=run, name=f'two-port-stop-{b.pid}', daemon=True).start()

    def _drain(self, now):
        """Stop the retired backends that are drained: none of this front's requests in flight past retire_grace_s, and none
        in the backend's own count (its report: requests another front - a follower during a restart - forwards to it); at
        most forward_timeout after it was retired."""
        with self.lock:
            due = [b for b in self.retiring if not b.alive() or now - b.retired_t > self.forward_timeout
                   or (b.inflight == 0 and now - b.retired_t >= self.retire_grace_s)]
        go = []
        for b in due:
            if b.alive() and now - b.retired_t <= self.forward_timeout:
                rep = self._report(b, timeout=2.0)
                if rep is not None and (rep.get('inflight') or 0) > 0:
                    continue
            go.append(b)
        if go:
            with self.lock:
                self.retiring = [b for b in self.retiring if b not in go]
                self._dirty = True
        for b in go:
            self._stop_async(b, keep_log=False)

    def _mem_guard(self):
        """A build under way while the node's MemAvailable is below half the reserve is stopped (the largest), its peak kept,
        and recorded as deferred by the memory budget, not failed: it starts again when it fits (_schedule). A restore (a
        page with no serving backend: self.restoring) is never stopped. After a stop the guard looks again only once the
        stopped process has ended (its memory freed)."""
        self._guard_stopping = [b for b in self._guard_stopping if b.alive()]
        if self._guard_stopping:
            return
        avail = self.mem_available()
        if avail is None or avail >= self.reserve_mib / 2:
            return
        with self.lock:
            building = [c for c in self.cands.values() if c.state in ('starting', 'building')]
        if not building:
            return
        mems = [(proc_memory(c.pid), c) for c in building]
        m, big = max(mems, key=lambda x: x[0].get('rss_mib', 0.0))
        self.peaks[big.page] = max(self.peaks.get(big.page, 0.0), m.get('peak_mib', 0.0))
        why = (f'its build (pid {big.pid}, {m.get("rss_mib", 0.0):.0f} MiB resident) was stopped: the node\'s MemAvailable '
               f'({avail:.0f} MiB) fell below half the reserve ({self.reserve_mib / 2:.0f} MiB)')
        with self.cv:
            if self.cands.get(big.page) is big:
                self.cands.pop(big.page)
            self.deferred[big.page] = {'since': _utc(time.time()), 'why': why, 'rebuild': big.why, 'stopped': why}
            self._dirty = True
            self.cv.notify_all()
        print(f'two-port: {big.page}: {why}; deferred until it fits', flush=True)
        self._guard_stopping.append(big)
        self._stop_async(big, keep_log=False)

    # -- why a page is rebuilt -------------------------------------------------------------------------------------------
    def _md5_now(self, path):
        """The md5 of ``path`` now (None: missing), from its (inode, size, mtime) looked at once per code_check_s."""
        now = time.time()
        rec = self._md5.get(path)
        if rec is not None and now - rec[0] < self.code_check_s:
            return rec[2]
        try:
            st = os.stat(path)
            sig = (st.st_ino, st.st_size, st.st_mtime_ns)
        except OSError:
            self._md5[path] = (now, None, None)
            return None
        h = rec[2] if rec is not None and rec[1] == sig else None
        if h is None:
            try:
                h = md5_file(path)
            except OSError:
                h = None
        self._md5[path] = (now, sig, h)
        return h

    def _code_changed(self, rep):
        """What of a backend's code differs now from what it runs (its page code, every project module it imported, the
        server's own files compared with this front's), or None."""
        for cr in (rep.get('pages') or {}).values():
            if not cr:
                continue
            path, h = cr['code']
            if self._md5_now(path) != h:
                return f'its page code changed ({path})'
            for name, (path, h) in sorted((cr.get('helpers') or {}).items()):
                if self._md5_now(path) != h:
                    return f'its module {name} changed ({path})'
        for rel, h in sorted((rep.get('host') or {}).items()):
            if self._md5_now(os.path.join(REPO_ROOT, rel)) != h:
                return f'the server code changed ({rel})'
        return None

    def _code_now(self, page, e):
        paths = {e['code']} if e.get('code') else set()
        b = self.active.get(page)
        for cr in (((b.report or {}).get('pages') or {}).values() if b is not None else []):
            if cr:
                paths.add(cr['code'][0])
                paths.update(p for p, _h in (cr.get('helpers') or {}).values())
        return hashlib.md5(json.dumps(sorted((p, self._md5_now(p)) for p in paths)).encode()).hexdigest()

    def _sig(self, page, e=None):
        """What a page's build is made from now: a failed build is tried again (before failed_retry_s) when it changed."""
        e = e or self.store.entry(page) or {}
        return [entry_md5(e), self._keys(e), list(self.store.reg_state or []), self._code_now(page, e), self._files_now(page)]

    def _files_now(self, page):
        """The serving backend's last check of page's run directory, per listener (a failed rebuild is tried again when its
        run is replaced again, not only after failed_retry_s). Not its page-index manifest: a page refused as a stale index
        has the index rebuilt by its own build (page_index_guard), so the manifest changes with every attempt - each a full
        index rebuild, in a loop (review of PR #220, round 2)."""
        b = self.active.get(page)
        built = ((b.report or {}).get('built') or {}) if b is not None else {}
        return [[k, x.get('run_now')] for k, x in sorted(built.items())]

    def _reasons(self, page, b, e):
        """Why the active backend ``b`` of ``page`` (registry entry ``e``) is to be replaced now, or None."""
        rep = b.report or {}
        if tree_of(e) != b.tree:
            return 'its code tree changed'
        if sorted(self._keys(e)) != sorted(b.keys):
            return 'its listeners changed (its greenlight)'
        built = rep.get('built') or {}
        if not built:
            return None
        if any(x.get('entry') != entry_md5(e) for x in built.values()):
            return 'its registry entry changed'
        if any(x.get('moved') for x in built.values()):
            return 'its run was switched to another version'
        if any(x.get('replaced') for x in built.values()):
            return 'its run directory was replaced (another directory at its path)'
        # its index being rebuilt is no change: build_detections_index.py removes the manifest at its start and writes it last,
        # so a manifest gone after a build on one waits for its return - one rebuild per index build, not two (the first on no
        # index: FINDING-20261208-HUB-INDEX-BUILD-DOUBLE-REBUILD)
        if any('index_now' in x and x['index_now'] != x.get('index_built')                      # once checked
               and not (x['index_now'] is None and x.get('index_built') is not None) for x in built.values()):
            return 'its run\'s page index changed'
        why = self._code_changed(rep)
        if why:
            return why
        cur = list(self.store.reg_state) if self.store.reg_state else None
        if any(x.get('registry') != cur for x in built.values()):
            if self.publish_hold and hold_of(e):
                self.held.add(page)
                return None
            self.held.discard(page)
            return 'the registry changed'
        self.held.discard(page)
        return None

    def _refresh(self, reg):
        """The reports of the serving backends: their rebuild reasons (pending) and their memory peaks."""
        with self.lock:
            bs = [(p, b) for p, b in self.active.items() if p in reg]
        reps = self._reports([b for _p, b in bs])
        for (page, b), rep in zip(bs, reps):
            if rep is not None:
                b.report, b.missed, b.report_t = rep, 0, time.time()
            else:
                b.missed += 1
                if b.missed >= HUNG_REPORTS and time.time() - b.report_t >= self.hung_s and b.alive():
                    self._hung(page, b)
                    continue
            m = proc_memory(b.pid)
            if m.get('peak_mib'):
                self.peaks[page] = m['peak_mib']
            # a page whose entry is refused serves on its entry of before, untouched (no rebuild) until it is valid again
            why = None if page in self.store.refused_kept else self._reasons(page, b, reg[page])
            with self.lock:
                if self.active.get(page) is not b:
                    continue
                if why:
                    self.pending[page] = why
                else:
                    self.pending.pop(page, None)

    def _snapshot_registry(self):
        """<sock_dir>/REG_SNAPSHOT: the registry this front serves now and the state it read it at - what a backend started
        while the registry file cannot be read takes (Store._take_fallback)."""
        st = self.store.reg_state
        if not st:
            return
        obj = {'registry': self.registry_path, 'state': list(st), 'written': _utc(time.time()),
               'pages': list(self.store.reg.values())}
        p = os.path.join(self.sock_dir, REG_SNAPSHOT)
        try:
            write_json(p, obj)
        except OSError as exc:
            print(f'two-port: registry snapshot {p} not written: {exc}', flush=True)

    def _hung(self, page, b):
        """A serving backend that answered no report for hung_s (HUNG_REPORTS asked in a row): replaced as a crash (from its
        saved state) and stopped - a request waiting on it gets an error now instead of a 504 after FORWARD_TIMEOUT_S."""
        with self.cv:
            if self.active.get(page) is not b:
                return
            self.active.pop(page)
            quiet = time.time() - b.report_t
            self.crashed[page] = {'at': time.time(), 'pid': b.pid, 'log': b.log, 'built_at': b.built_at,
                                  'hung': f'no report for {quiet:.0f} s ({b.missed} asked)'}
            self._dirty = True
            self.cv.notify_all()
        print(f'two-port: {page}: its backend (pid {b.pid}) answered no report for {quiet:.0f} s: hung; stopped and replaced '
              f'{"from its saved state" if self.state_dir else "by a new build"} (log {b.log})', flush=True)
        self._stop_async(b, keep_log=True)
        self._wake.set()

    def _prune_states(self, reg):
        """Delete the saved states of pages no longer in the registry ``reg`` (and the inspection state of a page no longer
        greenlit): a page id used again (p<port>) never finds another page's state (Store._restore compares the entry as
        well). Only in a state directory this front's registry owns (_own_state_dir)."""
        if not self._own_states:
            return
        try:
            names = os.listdir(self.state_dir)
        except OSError:
            return
        for f in names:
            m = _STATE_RE.match(f)
            if not m:
                continue
            e = reg.get(m.group(1))
            if e is not None and (m.group(2) == 'review' or e.get('greenlit')):
                continue
            try:
                os.unlink(os.path.join(self.state_dir, f))
                print(f'two-port: saved state {f} deleted: its page ' + ('is no longer greenlit' if e is not None else
                                                                         'left the registry'), flush=True)
            except OSError:
                pass

    def _holds_round(self, bs, reg):
        """One round over the page holds (every hold_sweep_s, the first at this front's first tick - after it adopted the
        backends - in a thread of its own: it waits on the versions roots' locks).
        (1) A backend this front adopted whose report has no 'holds' - older code, which holds nothing, or a report not come
        (a retiring backend is never asked) - is held here in its name (pid, start time; hold files ..._front) and its
        page's saved state: EVERY version of every versioned root its entry's path arguments (its registry entry's, and its
        saved state's: the entry it was built from) resolve into, as it may read any; once it ended, only what its saved state
        references stays held. Once its report shows 'holds' (this code: it holds what it reads) they are dropped. A backend
        that cannot be held is not left serving (_unheld: fail closed).
        (2) sweep_page_holds over the versioned roots of the registered pages: this host's holds whose backend runs refreshed
        (their lease), those no longer live removed."""
        roots = set()
        for e in reg.values():
            roots.update(R for R, _v in entry_versions(e))
        for b in bs:
            if not b.alive():
                continue
            if b.report is not None and 'holds' in b.report:
                drop_front_holds(roots, b.page, b.keys, b.pid, b.ticks)
                continue
            if not b.adopted:                                  # started by this front: this code, it holds what it reads
                continue
            for lst in b.keys:
                st = state_path(self.state_dir, (b.page, lst == 'inspection')) if self.state_dir else None
                ents = [reg.get(b.page)]                       # (b.entry is the entry's md5: no paths)
                with contextlib.suppress(Exception):
                    ents.append(page_state.read_meta(st).get('entry') if st and os.path.isfile(st) else None)
                try:
                    got, _s = take_holds(b.page, lst, st, paths=sorted({p for e in ents for p in entry_paths(e)}),
                                         every=True, pid=b.pid, start=b.ticks, front=True)
                    roots.update(R for R, _v, _p in got)
                except Exception as exc:                       # noqa: BLE001 - fail closed: it does not serve unheld
                    self._unheld(b, f'{type(exc).__name__}: {exc}')
                    break
        try:
            gone = sweep_page_holds(roots)
        except Exception as exc:                               # noqa: BLE001 - tried again next round
            print(f'two-port: page holds not swept: {type(exc).__name__}: {exc}', flush=True)
            return
        if gone:
            print(f'two-port: {len(gone)} stale page holds removed (their backends ended, their saved states reference '
                  f'other versions, are gone or expired)', flush=True)

    def _unheld(self, b, why):
        """FAIL CLOSED: an adopted backend whose versions this front cannot hold (_holds_round) is not left serving with
        nothing held while retire may run. It is stopped: an active one replaced as a crash (from its saved state, by this
        code, which holds what it loads - or refuses the state and builds the page, failing loudly when it cannot hold
        either), a candidate or a restore discarded (started again), a retiring one stopped now. The front's status shows
        why (crashed: 'unheld')."""
        page, msg = b.page, f'its versions could not be held for it: {why}'
        with self.cv:
            if self.active.get(page) is b:
                self.active.pop(page)
                self.crashed[page] = {'at': time.time(), 'pid': b.pid, 'log': b.log, 'built_at': b.built_at, 'unheld': msg}
            elif self.cands.get(page) is b:
                self.cands.pop(page)
            elif self.restoring.get(page) is b:
                self.restoring.pop(page)
            elif b in self.retiring:
                self.retiring.remove(b)
            else:
                return
            self._dirty = True
            self.cv.notify_all()
        print(f'two-port: {page}: backend pid {b.pid} stopped (fail closed) - {msg}', flush=True)
        self._stop_async(b, keep_log=True)
        self._wake.set()

    # -- starting builds -------------------------------------------------------------------------------------------------
    def expected_mib(self, page):
        p = self.peaks.get(page)
        return PEAK_MARGIN * p if p else self.page_mib_default

    def _fits(self, page):
        """(True, None) when a build of ``page`` fits the memory budget now, else (False, why)."""
        exp = self.expected_mib(page)
        with self.lock:
            live = list(self.active.values()) + list(self.cands.values()) + list(self.restoring.values()) + list(self.retiring)
            building = {id(c) for c in list(self.cands.values()) + list(self.restoring.values())
                        if c.state in ('starting', 'building')}
        used = growth = 0.0
        for b in live:
            rss = proc_memory(b.pid).get('rss_mib', 0.0)
            used += rss
            if id(b) in building:
                growth += max(0.0, self.expected_mib(b.page) - rss)
        if used + growth + exp > self.budget_mib:
            return False, (f'the memory budget: {used:.0f} MiB resident in the page backends + {growth:.0f} MiB still '
                           f'expected of the builds under way + {exp:.0f} MiB expected of this one > the budget of '
                           f'{self.budget_mib:.0f} MiB')
        avail = self.mem_available()
        if avail is not None and avail - growth - exp < self.reserve_mib:
            return False, (f'the node\'s memory: MemAvailable {avail:.0f} MiB - {growth:.0f} MiB still expected of the builds '
                           f'under way - {exp:.0f} MiB expected of this one < the reserve of {self.reserve_mib:.0f} MiB')
        return True, None

    def _schedule(self, reg, now):
        """Start the builds due: the restore of a page whose backend died (from its saved state, at once and beside a rebuild
        under way, never counted among the builds, never held back by a failed build); then a page requested or crashed
        (built: no saved state, or its restore failed), then a page never built, then the rebuilds (pending), at most
        max_builds at once; each within the memory budget. A crashed page whose build is held back by its failure shows the
        failure."""
        want = []
        with self.lock:
            n_builds = len(self.cands)
            for page, e in reg.items():
                b, cr = self.active.get(page), self.crashed.get(page)
                if b is None and cr is not None and self.state_dir and not cr.get('restore_error'):
                    if page not in self.restoring:
                        want.append((0, cr['at'], page, e, 'its backend crashed', True))
                    continue
                if page in self.cands or page in self.restoring:
                    continue
                if page in self.store.refused_kept and cr is None:  # its entry refused: nothing built for it but a crash's
                    continue
                if b is None:
                    if not (self.eager or page in self.requested or cr is not None):
                        continue
                    why = 'its backend crashed' if cr is not None else 'not built yet'
                    prio = 0 if (page in self.requested or cr is not None) else 1
                else:
                    why, prio = self.pending.get(page), 2
                    if not why:
                        continue
                want.append((prio, self.requested.get(page, 0.0), page, e, why, False))
        want.sort(key=lambda x: (x[0], x[1], x[2]))
        queued = {}
        for _prio, _t, page, e, why, restore in want:
            f = self.failures.get(page)
            if not restore and f is not None and now - f['at'] < self.failed_retry_s and f['sig'] == self._sig(page, e):
                with self.cv:                                  # failed with what it is made from now: not tried again yet
                    if page not in self.active and self.crashed.pop(page, None) is not None:
                        self.cv.notify_all()
                continue
            if not restore and n_builds >= self.max_builds:
                queued[page] = why
                continue
            fit, why_not = self._fits(page)
            if not fit:
                with self.lock:
                    d = self.deferred.setdefault(page, {'since': _utc(now)})
                    d.update(why=why_not, rebuild=why)
                continue
            with self.lock:
                self.deferred.pop(page, None)
            self._spawn(page, e, why, restore)
            n_builds += 0 if restore else 1
        with self.lock:
            self.queued = queued

    def _spawn(self, page, e, why, restore):
        n = next(self._spawn_n)
        sock = self.sock_for(page, n)
        log = sock[:-5] + '.log'
        keys = self._keys(e)
        argv = [self.python, '-m', 'exopipe.phase3.lib.serve.two_port', 'backend', self.registry_path, '--page', page,
                '--tree', tree_of(e), '--socket', sock, '--listeners', ','.join(keys),
                '--build-wait-s', str(self.build_wait_s)] + \
            (['--publish-hold'] if self.publish_hold else []) + (['--state-dir', self.state_dir] if self.state_dir else []) + \
            (['--restore'] if restore else []) + ['--registry-fallback', os.path.join(self.sock_dir, REG_SNAPSHOT),
                                                  '--check-s', str(self.report_s)]
        env = dict(_ENV._base) if _ENV is not None else dict(os.environ)
        try:
            with open(log, 'a') as lf:
                proc = subprocess.Popen(argv, cwd=REPO_ROOT, env=env, stdout=lf, stderr=subprocess.STDOUT,
                                        stdin=subprocess.DEVNULL, start_new_session=True)
        except OSError as exc:
            with self.cv:
                self.failures[page] = {'at': time.time(), 'error': f'its backend could not be started: {exc}', 'pid': None,
                                       'log': log, 'why': why, 'sig': self._sig(page, e), 'entry': entry_md5(e),
                                       't': time.time(), 'key': _k(page, False), 'index_stale': False, 'command': ''}
                self.cv.notify_all()
            return
        c = _Backend(page, tree_of(e), keys, sock, log, proc.pid, proc_start_ticks(proc.pid), proc=proc, why=why,
                     restore=restore, entry=entry_md5(e))
        with self.cv:
            (self.restoring if restore else self.cands)[page] = c
            self._dirty = True
        print(f'two-port: {page}: pid {proc.pid} started ({why}{"; from its saved state" if restore else ""}); log {log}',
              flush=True)

    # -- reports ---------------------------------------------------------------------------------------------------------
    def _report(self, b, timeout=None):
        try:
            st, _h, body = _uds_request(b.sock, 'GET', STATUS_PATH, timeout=timeout or self.STATUS_TIMEOUT_S)
            return json.loads(body) if st == 200 else None
        except Exception:                                      # noqa: BLE001 - no report (yet)
            return None

    def _reports(self, bs):
        if not bs:
            return []
        with concurrent.futures.ThreadPoolExecutor(min(REPORT_WORKERS, len(bs))) as ex:
            return list(ex.map(self._report, bs))

    # -- the request path ------------------------------------------------------------------------------------------------
    def route(self, page, fresh=False, t_end=None):
        """The backend that answers ``page`` now, one more request counted in flight (release() it after). With none, the
        request waits until t_end for one (its build is asked for first); ``fresh`` also waits for a rebuild under way to be
        swapped in, then takes the page built before. None when there is none by t_end."""
        t_end = time.time() if t_end is None else t_end
        with self.cv:
            while True:
                b = self.active.get(page)
                live = b is not None and b.alive()
                if live and not (fresh and (page in self.cands or page in self.pending) and time.time() < t_end):
                    b.inflight += 1
                    return b
                if not live and self.role == 'supervisor' and page not in self.requested:
                    self.requested[page] = time.time()
                    self._wake.set()
                left = t_end - time.time()
                if left <= 0:
                    if live:
                        b.inflight += 1
                        return b
                    return None
                self.cv.wait(min(left, 0.25))

    def release(self, b):
        with self.cv:
            b.inflight -= 1
            self.cv.notify_all()

    def _await_swap(self, page, old, t_end):
        """Wait until t_end for ``page`` to be served by another backend than ``old``; True when it is."""
        with self.cv:
            while True:
                b = self.active.get(page)
                if b is not None and b is not old and b.alive():
                    return True
                left = t_end - time.time()
                if left <= 0:
                    return False
                self.cv.wait(min(left, 0.25))

    def not_served(self, page, post=False):
        """The answer for a page no backend answers (yet): being built (a page never built, or its backend being replaced after
        it died), deferred by the memory budget, failed, or (a follower front) the hub restarting."""
        nothing = ' Nothing was recorded; send it again.' if post else ''
        with self.lock:
            c, f, d = self.restoring.get(page) or self.cands.get(page), self.failures.get(page), self.deferred.get(page)
            cr, q = self.crashed.get(page), self.queued.get(page)
        if self.role == 'follower':
            return _html_reply(503, f'{page}: the review hub is restarting', f'Reload in a minute.{nothing}', refresh=True)
        if cr is not None:
            return _html_reply(503, f'{page}: being rebuilt', f'Its server process stopped at {_utc(cr["at"])} (UTC); it is '
                               f'being replaced{" from its saved state" if c is not None and c.restore else ""}; reload in a '
                               f'minute.{nothing}', [(BUILDING_HEADER, _utc(c.started if c else cr['at']))], refresh=True)
        if c is not None:
            return building_reply(page, c.started, post)
        if f is not None:
            if f.get('index_stale'):
                return index_stale_reply(page, f['error'], f.get('command') or '', post)
            return 500, [('Content-Type', 'text/plain; charset=utf-8')], \
                f'page {page} could not be built: {f["error"]} (log {f.get("log")}){nothing}'.encode()
        if d is not None:
            return _html_reply(503, f'{page}: not built yet', f'Its build waits for memory: {d["why"]}. Its state is at '
                               f'{STATUS_PATH}. Reload later.{nothing}', refresh=True)
        with self.lock:
            since = self.requested.get(page, time.time())
        return building_reply(page, since, post) if q is None else _html_reply(
            503, f'{page}: being built', f'This page waits for a build slot (requested {_utc(since)} UTC); reload in a '
                                         f'minute.{nothing}', [(BUILDING_HEADER, _utc(since))], refresh=True)

    def forward(self, entry, inspect, method, path, headers, body=b''):
        """One request for a review page, to its page's backend: a built page answers at once - while it is rebuilt too (the
        rebuild is another process). A page with no backend yet waits up to build_wait_s, then not_served. A label POST its
        backend refuses because the run was switched to another version (MOVED_HEADER) waits up to build_wait_s for the page
        of the new version and goes to it."""
        page = entry['id']
        fresh = method == 'GET' and any(k.lower() == FRESH_HEADER.lower() and v.strip() == '1' for k, v in headers.items())
        t_end = time.time() + self.build_wait_s
        hdrs = {k: v for k, v in headers.items()
                if k.lower() not in (LISTENER_HEADER.lower(), 'content-length', 'connection', 'host', 'transfer-encoding')}
        hdrs[LISTENER_HEADER] = 'inspection' if inspect else 'review'
        while True:
            b = self.route(page, fresh, t_end)
            if b is None:
                return self.not_served(page, method == 'POST')
            if inspect and 'inspection' not in b.keys:         # newly greenlit: its backend built the review listener only
                self.release(b)
                self._wake.set()
                if self._await_swap(page, b, t_end):
                    continue
                with self.lock:
                    c = self.cands.get(page)
                return building_reply(page, c.started if c is not None else time.time(), method == 'POST')
            try:
                status, out, payload = _uds_request(b.sock, method, path, hdrs, body, timeout=self.forward_timeout)
            except _NotSent:                                   # gone before it took the request: the next backend takes it
                b.alive()
                self._wake.set()
                if time.time() >= t_end:
                    with self.lock:
                        cur = self.active.get(page)
                    if cur is b or cur is None:
                        return self.not_served(page, method == 'POST')
                time.sleep(0.05)
                continue
            except socket.timeout:
                raise ForwardTimeout(f'no answer within {self.forward_timeout:.0f} s from its backend (pid {b.pid})') from None
            except (ConnectionError, http.client.HTTPException) as exc:
                if method == 'GET' and time.time() < t_end:    # it died while answering: a GET is asked again
                    b.alive()
                    self._wake.set()
                    time.sleep(0.05)
                    continue
                return 502, [('Content-Type', 'text/plain; charset=utf-8')], (
                    f'page {page}: its server process (pid {b.pid}) failed while answering ({type(exc).__name__}: {exc})'
                    + ('; the label may or may not be recorded - reload the page to see' if method == 'POST' else '')).encode()
            finally:
                self.release(b)
            if status == 503 and any(k.lower() == MOVED_HEADER.lower() for k, _v in out) and self.role == 'supervisor':
                with self.cv:
                    if self.active.get(page) is b:
                        self.pending[page] = 'its run was switched to another version'
                self._wake.set()
                if self._await_swap(page, b, t_end):
                    continue
            if page in self.held:
                out.append((HELD_HEADER, hold_path(entry) or ''))
            return status, out, payload

    # -- reports for the listeners ---------------------------------------------------------------------------------------
    def status(self):
        """The /_status 'backends' (the BUILD STATE protocol, lib/serve/register.page_state): every serving backend's report
        (a page with a rebuild under way or due is 'stale' there; 'held' by the publish hold), every candidate with all its
        listeners 'building' until it is swapped in, and every failed candidate with its error ('errors': its entry, when)."""
        with self.lock:
            acts, cands = list(self.active.items()), list(self.cands.items()) + list(self.restoring.items())
            fails, pending, held = dict(self.failures), dict(self.pending), set(self.held)
        reps = self._reports([b for _p, b in acts] + [c for _p, c in cands])
        out = []
        for (page, b), rep in zip(acts, reps[:len(acts)]):
            r = dict(rep or {'error': 'no report'}, page=page, tree=b.tree, pid=b.pid, role='active', memory=proc_memory(b.pid))
            stale = page in pending or any(p == page for p, _c in cands)
            if 'built' in r:
                r['built'] = {k: dict(x, stale=bool(stale or x.get('stale')), held=page in held) for k, x in r['built'].items()}
            out.append(r)
        for (page, c), rep in zip(cands, reps[len(acts):]):
            rep = rep or {}
            out.append({'page': page, 'tree': c.tree, 'pid': c.pid, 'role': 'candidate', 'build_state': BUILD_STATE,
                        'why': c.why, 'since': _utc(c.started), 'state': c.state, 'built': {},
                        'building': [_k(page, x == 'inspection') for x in c.keys], 'errors': rep.get('errors') or {},
                        'builds_done': rep.get('builds_done', 0), 'memory': proc_memory(c.pid)})
        for page, f in fails.items():
            out.append({'page': page, 'role': 'failed', 'build_state': BUILD_STATE, 'built': {}, 'building': [],
                        'builds_done': 0, 'errors': {f['key']: {'error': f['error'], 'entry': f['entry'], 't': f['t'],
                                                                'log': f['log'], 'index_stale': f['index_stale'],
                                                                'command': f['command']}}})
        return out

    def page_report(self, page, e, rep):
        """front_status's entry of one page (``rep``: its serving backend's report or None)."""
        with self.lock:
            b, c, r = self.active.get(page), self.cands.get(page), self.restoring.get(page)
            f, d, q = self.failures.get(page), self.deferred.get(page), self.queued.get(page)
            sw, cr, why, held = self.swaps.get(page), self.crashed.get(page), self.pending.get(page), page in self.held
        info = {'title': e.get('title'), 'tree': tree_of(e), 'backend': None, 'candidate': None}
        if b is not None:
            info['backend'] = dict({'pid': b.pid, 'started': _utc(b.started),
                                    'built_at': _utc(b.built_at) if b.built_at else None,
                                    'why': b.why, 'adopted': b.adopted, 'requests_in_flight': b.inflight,
                                    'socket': b.sock, 'log': b.log, 'saved': self.saved_states(page, e),
                                    'restored': (rep or {}).get('restored') or {},
                                    'checks': (rep or {}).get('checks')}, **proc_memory(b.pid))
            if rep is not None:
                info['backend']['code'] = {k: cr_ for k, cr_ in (rep.get('pages') or {}).items()}
        if c is not None:
            info['candidate'] = dict({'pid': c.pid, 'since': _utc(c.started), 'why': c.why, 'state': c.state,
                                      'from_saved_state': c.restore, 'log': c.log}, **proc_memory(c.pid))
        if r is not None:
            info['restore'] = dict({'pid': r.pid, 'since': _utc(r.started), 'why': r.why, 'state': r.state, 'log': r.log},
                                   **proc_memory(r.pid))
        if why:
            info['rebuild_due'] = why
        if page in self.store.refused_kept:                    # served on its entry of before, not rebuilt
            info['entry_refused'] = next((r.get('error') for r in (self.store.reg_error or {}).get('refused') or []
                                          if r.get('id') == page), True)
        if held:
            info['held'] = hold_path(e)
        if sw:
            info['last_swap'] = sw
        if f:
            info['failure'] = {k: v for k, v in f.items() if k != 'sig'}
            info['failure']['at'] = _utc(f['at'])
        if d:
            info['deferred'] = d
        if q:
            info['queued'] = q
        if cr:
            info['crashed'] = dict(cr, at=_utc(cr['at']))
        info['expected_mib'] = round(self.expected_mib(page), 1)
        for lst in self._keys(e):
            key = _k(page, lst == 'inspection')
            if b is not None:
                st = ((rep or {}).get('states') or {}).get(key) or {'state': 'unknown', 'error': 'no report'}
                if c is not None:
                    st = dict(st, rebuild={'state': c.state, 'since': _utc(c.started), 'why': c.why})
            elif c is not None or r is not None:
                x = r or c
                st = {'state': 'building', 'since': _utc(x.started), 'why': x.why}
            elif f is not None:
                st = {'state': 'failed', 'error': f['error'], 'at': _utc(f['at'])}
                if f.get('index_stale'):
                    st.update(index_stale=True, command=f.get('command'))
            elif d is not None:
                st = {'state': 'deferred', 'why': d['why']}
            else:
                st = {'state': 'queued'}
            info[lst] = st
        return info

    def saved_states(self, page, e):
        """{listener: its saved state file (path, bytes, when written)} of ``page`` in state_dir (what a crash loads)."""
        out = {}
        for lst in (self._keys(e) if self.state_dir else []):
            p = state_path(self.state_dir, (page, lst == 'inspection'))
            try:
                st = os.stat(p)
                out[lst] = {'path': p, 'bytes': st.st_size, 'written': _utc(st.st_mtime)}
            except OSError:
                out[lst] = None
        return out

    # -- the end of a front ----------------------------------------------------------------------------------------------
    def close(self, stop_started=False):
        """This front ends; its backends serve on (a next front adopts them). The state file is written, the lock released.
        ``stop_started`` (a front that could not take its ports, serve): the backends this front started are stopped first;
        the ones it adopted serve on."""
        self._halt.set()
        self._wake.set()
        self._thread.join(10)
        if self.role == 'supervisor' and stop_started:
            with self.lock:
                bs = [b for b in list(self.active.values()) + list(self.cands.values()) + list(self.restoring.values())
                      + list(self.retiring) if not b.adopted]
                for d in (self.active, self.cands, self.restoring):
                    for p in [p for p, b in d.items() if not b.adopted]:
                        d.pop(p)
                self.retiring = [b for b in self.retiring if b.adopted]
            ts = [threading.Thread(target=b.stop, daemon=True) for b in bs]
            for t in ts:
                t.start()
            for t in ts:
                t.join(20)
            if bs:
                print(f'two-port: stopped the backends this front started: {sorted(b.pid for b in bs)}', flush=True)
        if self.role == 'supervisor':
            try:
                self._write_state()
            except OSError as exc:
                print(f'two-port: state file not written: {exc}', flush=True)
        try:
            os.close(self._lock_fd)
        except OSError:
            pass

    def stop_all(self):
        """This front ends AND stops every backend it supervises (tests; serve --stop-backends-on-exit)."""
        self._halt.set()
        self._wake.set()
        self._thread.join(10)
        if self.role == 'supervisor':
            with self.lock:
                bs = list(self.active.values()) + list(self.cands.values()) + list(self.restoring.values()) + \
                    list(self.retiring)
                self.active, self.cands, self.restoring, self.retiring = {}, {}, {}, []
            ts = [threading.Thread(target=b.stop, daemon=True) for b in bs]
            for t in ts:
                t.start()
            for t in ts:
                t.join(20)
            try:
                self._write_state()
            except OSError:
                pass
        try:
            os.close(self._lock_fd)
        except OSError:
            pass


def stop_backends(sock_dir):
    """Stop every backend of the state file of ``sock_dir`` (exact pids, checked; their sockets removed) when no front
    supervises it - the end of a hub, or a test's. Returns the pids stopped. RuntimeError while a front holds the lock."""
    path = os.path.join(sock_dir, SUPERVISOR_LOCK)
    if not os.path.exists(path):
        return []
    fd = os.open(path, os.O_RDWR | os.O_CLOEXEC)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError(f'a front supervises {sock_dir}: stop that front first (its backends then serve on until this '
                               f'is run)') from None
        try:
            with open(os.path.join(sock_dir, STATE_FILE)) as f:
                st = json.load(f)
        except (OSError, ValueError):
            st = {}
        recs = list((st.get('active') or {}).values()) + list((st.get('candidates') or {}).values()) + \
            list((st.get('restoring') or {}).values()) + list(st.get('retiring') or [])
        done = []
        for rec in recs:
            try:
                b = _Backend.from_state(rec)
            except (KeyError, TypeError, ValueError):
                continue
            if b.alive() and b.ours():
                b.stop()
                done.append(b.pid)
        st.update(active={}, candidates={}, restoring={}, retiring=[])
        write_json(os.path.join(sock_dir, STATE_FILE), st, indent=1)
        return done
    finally:
        os.close(fd)


def front_status(store, backends, inspect=False):
    """THE PER-PAGE REPORT (GET STATUS_PATH on either listener): per registered review page its serving backend (pid, memory in
    MiB, when it started and was swapped in, why it was built, its code, its saved state), the rebuild under way (its
    candidate: pid, since, why, state) or due (rebuild_due; deferred by the memory budget with the reason; queued for a build
    slot), the last swap and the last failure; per listener (review; inspection for a greenlit page) its state - 'built' at T
    (with 'rebuild' while one is under way), 'building' since T (never built yet), 'failed' with the error (and the command
    for a stale page index), 'deferred' (memory), 'queued'. Top level: the memory budget, the node's MemAvailable, the
    backends' memory together, and this front's role. On the inspection listener (``inspect``) the registry's error gives
    only when, its class and each refused entry's name and class (reg_error_public), no registry path, and a failed build
    only its class (error_public)."""
    with backends.lock:
        acts = dict(backends.active)
    pages_e = [e for e in store.reg.values() if e['kind'] == 'review']
    reps = dict(zip([p for p in acts], backends._reports(list(acts.values()))))
    pages = collections.OrderedDict()
    for e in pages_e:
        pages[e['id']] = backends.page_report(e['id'], e, reps.get(e['id']))
    with backends.lock:
        live = list(backends.active.values()) + list(backends.cands.values()) + list(backends.retiring)
    used = sum(proc_memory(b.pid).get('rss_mib', 0.0) for b in live)
    out = {'registry': store.registry_path, 'now': _utc(time.time()), 'front_pid': os.getpid(), 'role': backends.role,
           'front_memory': proc_memory(os.getpid()), 'sock_dir': backends.sock_dir, 'state_dir': backends.state_dir,
           'backends': len(live), 'backends_rss_mib': round(used, 1), 'mem_budget_mib': backends.budget_mib,
           'mem_reserve_mib': backends.reserve_mib, 'mem_available_mib': backends.mem_available(),
           'max_builds': backends.max_builds, 'build_wait_s': backends.build_wait_s, 'registry_error': store.reg_error,
           'pages': pages}
    if inspect:                                                # the team's listener: the refusal's name and class only
        out.pop('registry')
        out['registry_error'] = reg_error_public(store.reg_error)
        cls = {r.get('id'): r.get('error_class') or 'error' for r in (store.reg_error or {}).get('refused') or []}
        for pid, info in pages.items():
            if 'entry_refused' in info:
                info['entry_refused'] = cls.get(pid, 'error')
            if info.get('failure'):                           # a failed build: its class only (error_public)
                info['failure'] = dict(error_public(info['failure']), at=info['failure'].get('at'))
            for lst in ('review', 'inspection'):
                if lst in info:
                    info[lst] = state_public(info[lst])
    return out


def status_timeout_s(n_backends):
    """Seconds a GET /_status (or STATUS_PATH) of a front may take with ``n_backends`` page backends and candidates: it asks
    their reports REPORT_WORKERS at once, each within Backends.STATUS_TIMEOUT_S - a client's timeout for it (hub_cutover's
    check). A liveness probe asks LIVE_PATH instead."""
    return (-(-max(1, int(n_backends)) // REPORT_WORKERS) + 1) * Backends.STATUS_TIMEOUT_S


def front_request(store, backends, inspect, method, path, headers, body=b''):
    """One request to a listener: review pages go to their page's backend; the hub, static sites, unknown pages and the
    inspection listener's refusals are answered here; GET /_status reports the registry and every backend, GET STATUS_PATH
    every page (front_status). GET LIVE_PATH is the front's own liveness: answered by the front alone - no backend asked,
    no file read - so a slow backend never makes a live front look dead (hub_cutover's switch probe; review of 2026-12-08,
    item 5). A registry read that fails never fails a request (Store.reload_safe: the registry read before serves on)."""
    if path.split('?', 1)[0] == LIVE_PATH:
        return 200, [('Content-Type', 'application/json')], json.dumps(
            {'twoport_alive': True, 'front_pid': os.getpid(), 'role': backends.role}).encode()
    store.reload_safe()
    if path.split('?', 1)[0] == '/_status':
        rep = {'registry': store.registry_path, 'build_state': BUILD_STATE, 'publish_hold': backends.publish_hold,
               'registry_mtime': store.reg_mtime, 'registry_state': list(store.reg_state) if store.reg_state else None,
               'role': backends.role, 'registry_error': store.reg_error, 'backends': backends.status()}
        if inspect:                                            # the team's listener: as its banner (registry_banner)
            rep.pop('registry')
            rep['registry_error'] = reg_error_public(store.reg_error)
            for b in rep['backends']:                          # each backend's report: its own registry error too
                if 'registry_error' in b:
                    b['registry_error'] = reg_error_public(b['registry_error'])
                if b.get('errors'):                            # and its failed builds: their class only (fourth round)
                    b['errors'] = {k: error_public(v) for k, v in b['errors'].items()}
                if b.get('states'):
                    b['states'] = {k: state_public(v) for k, v in b['states'].items()}
        return 200, [('Content-Type', 'application/json')], json.dumps(rep, indent=1).encode()
    if path.split('?', 1)[0] == STATUS_PATH:
        return 200, [('Content-Type', 'application/json')], json.dumps(front_status(store, backends, inspect),
                                                                       indent=1).encode()
    m = re.match(r'^/p/([A-Za-z0-9_.-]+)(/.*)?$', path.split('?', 1)[0])
    if m:
        e = store.entry(m.group(1))
        if e is not None and e['kind'] == 'review' and not (inspect and (not e.get('greenlit') or
                                                                         (method != 'GET' and not inspection_write_ok(method, path)))):
            nothing = ' Nothing was recorded; send it again.' if method == 'POST' else ''
            try:
                return backends.forward(e, inspect, method, path, headers, body)
            except ForwardTimeout as exc:
                return _html_reply(504, f'{e["id"]}: no answer', f'The page did not answer: {exc}. Its state is at '
                                                                 f'{STATUS_PATH}.{nothing}')
            except Exception as exc:                           # noqa: BLE001 - one page's failure never takes down the front
                return 502, [('Content-Type', 'text/plain; charset=utf-8')], f'page {e["id"]}: its backend failed: {exc}'.encode()
    return serve_request(store, inspect, method, path, headers, body)


def _server_class():
    from http.server import ThreadingHTTPServer

    class _Server(ThreadingHTTPServer):
        """A listener: SO_REUSEPORT; a non-blocking accept (two fronts share one listening socket while one hands it to the
        next: the one that loses the race for a connection goes on, never blocks); its connections counted from their
        accept until answered (a front ends once its count is 0)."""
        daemon_threads = True
        request_queue_size = 128

        def __init__(self, *a, **kw):
            self.conns = 0
            self._conns_lock = threading.Lock()
            super().__init__(*a, **kw)

        def server_bind(self):
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEPORT, 1)
            socketserver.TCPServer.server_bind(self)
            self.server_name, self.server_port = self.server_address[0], self.server_address[1]

        def server_activate(self):
            socketserver.TCPServer.server_activate(self)
            self.socket.setblocking(False)

        def get_request(self):
            conn, addr = self.socket.accept()
            conn.setblocking(True)
            return conn, addr

        def process_request(self, request, client_address):
            with self._conns_lock:
                self.conns += 1
            super().process_request(request, client_address)

        def shutdown_request(self, request):
            try:
                super().shutdown_request(request)
            finally:
                with self._conns_lock:
                    self.conns -= 1
    return _Server


class PortTaken(OSError):
    """A listener port held by something that is not a front of this front's socket directory."""


def port_taken(host, port):
    """True when something listens on (host, port): a plain bind (SO_REUSEADDR, as the listeners; no SO_REUSEPORT) is
    refused."""
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        s.bind((host, port))
        return False
    except OSError as exc:
        if exc.errno == errno.EADDRINUSE:
            return True
        raise
    finally:
        s.close()


def supervised(sock_dir):
    """True when a front supervises ``sock_dir`` now (it holds <sock_dir>/SUPERVISOR_LOCK). Not for a process that holds
    the lock itself (flock: another open file of the same process conflicts as well)."""
    try:
        fd = os.open(os.path.join(sock_dir, SUPERVISOR_LOCK), os.O_RDWR | os.O_CLOEXEC)
    except OSError:
        return False
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        fcntl.flock(fd, fcntl.LOCK_UN)
        return False
    except BlockingIOError:
        return True
    finally:
        os.close(fd)


def _port_taken_msg(ports, sock_dir):
    return (f'port {" and ".join(str(p) for p in ports)} has a listener and no front supervises {sock_dir}: another server or '
            f'a front of another socket directory holds it. SO_REUSEPORT would let this front share the port silently (the '
            f'kernel splitting the connections between the two fronts, each with its own backends). A restart is a front on '
            f'the same --sock-dir (it takes the listening sockets over); the first cutover waits for the port '
            f'(--wait-for-ports-s, hub_cutover.py)')


def _listener(host, port, handler, wait_s=0.0, sock=None, exclusive=False):
    """A threading HTTP server on (host, port) - on ``sock``, a listening socket handed over by the front before this one, or
    bound here with SO_REUSEPORT, the bind tried again for wait_s while the port is taken (a front before this one that
    cannot hand its sockets over ends meanwhile). ``exclusive`` (this front supervises its socket directory, so no front of
    that directory holds the port): bound only once NOTHING listens on the port, PortTaken after wait_s - never shared with
    a listener of another socket directory or another server."""
    cls = _server_class()
    if sock is not None:
        srv = cls((host, port), handler, bind_and_activate=False)
        srv.socket.close()
        srv.socket = sock
        sock.setblocking(False)
        srv.server_address = sock.getsockname()
        srv.server_name, srv.server_port = srv.server_address[0], srv.server_address[1]
        return srv
    t_end = time.time() + wait_s
    while True:
        try:
            if exclusive and port_taken(host, port):
                raise PortTaken(errno.EADDRINUSE, f'port {port} has a listener that is not a front of this socket directory')
            return cls((host, port), handler)
        except OSError as exc:
            if exc.errno != errno.EADDRINUSE or time.time() >= t_end:
                raise
            time.sleep(0.02)


class _Handoff:
    """A front's listening sockets handed to the next front (a restart without one refused connection): this front serves
    <sock_dir>/HANDOFF_SOCK (mode 0600, this user's peers only). A next front on the same socket directory and ports asks for
    them and gets them (SCM_RIGHTS: the same listening sockets, their queued connections included); once it serves on them it
    says 'release' and this front ends (on_release): it stops accepting, answers what it accepted, and closes its copies -
    the sockets stay open in the next front, so no connection is refused or reset."""

    def __init__(self, sock_dir, servers, ports, on_release):
        self.path = os.path.join(sock_dir, HANDOFF_SOCK)
        self.servers, self.ports, self.on_release = servers, list(ports), on_release
        tmp = f'{self.path}.{os.getpid()}'
        with contextlib.suppress(OSError):
            os.unlink(tmp)
        self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.sock.bind(tmp)
        os.chmod(tmp, 0o600)
        self.sock.listen(4)
        os.replace(tmp, self.path)                            # the newest front answers at the name
        self.ino = os.stat(self.path).st_ino
        self.closed = False
        threading.Thread(target=self._loop, name='two-port-handoff', daemon=True).start()

    def _loop(self):
        while not self.closed:
            try:
                conn, _a = self.sock.accept()
            except OSError:
                return
            threading.Thread(target=self._one, args=(conn,), daemon=True).start()

    def _one(self, conn):
        with conn:
            try:
                conn.settimeout(30.0)
                cred = conn.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, struct.calcsize('3i'))
                peer_pid, uid, _gid = struct.unpack('3i', cred)
                req = json.loads(conn.recv(4096) or b'{}')
                if uid != os.getuid() or req.get('want') != 'listeners' or list(req.get('ports') or []) != self.ports:
                    conn.sendall(json.dumps({'error': f'this front (pid {os.getpid()}) listens on {self.ports}'}).encode())
                    return
                fds = array.array('i', [s.socket.fileno() for s in self.servers])
                conn.sendmsg([json.dumps({'pid': os.getpid(), 'ports': self.ports}).encode()],
                             [(socket.SOL_SOCKET, socket.SCM_RIGHTS, fds)])
                conn.settimeout(300.0)
                ack = conn.recv(64)
            except (OSError, ValueError) as exc:
                print(f'two-port: a listener handoff failed: {type(exc).__name__}: {exc}', flush=True)
                return
            if ack.strip() == b'release':
                print(f'two-port server {os.getpid()}: front {peer_pid} serves on this front\'s listening sockets now; this '
                      f'front ends', flush=True)
                self.on_release()

    def close(self):
        self.closed = True
        with contextlib.suppress(OSError):
            if os.stat(self.path).st_ino == self.ino:          # still this front's name (no next front took it over)
                os.unlink(self.path)
        with contextlib.suppress(OSError):
            self.sock.close()


def take_listeners(sock_dir, ports, timeout=30.0):
    """The listening sockets of the front serving ``sock_dir`` on the same ``ports``, handed over (_Handoff): (connection,
    [review socket, inspection socket], its pid) - send b'release' on the connection once serving on them - or None (no such
    front, or it refused)."""
    path = os.path.join(sock_dir, HANDOFF_SOCK)
    if not os.path.exists(path):
        return None
    c = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    c.settimeout(timeout)
    fds = array.array('i')
    try:
        c.connect(path)
        c.sendall(json.dumps({'want': 'listeners', 'ports': list(ports), 'pid': os.getpid()}).encode())
        msg, anc, _flags, _addr = c.recvmsg(4096, socket.CMSG_LEN(4 * fds.itemsize))
        for level, typ, data in anc:
            if level == socket.SOL_SOCKET and typ == socket.SCM_RIGHTS:
                fds.frombytes(data[:len(data) - len(data) % fds.itemsize])
        rep = json.loads(msg or b'{}')
    except (OSError, ValueError) as exc:
        for fd in fds:
            os.close(fd)
        c.close()
        print(f'two-port: no listeners handed over by {path}: {type(exc).__name__}: {exc}', flush=True)
        return None
    socks = [socket.socket(fileno=fd) for fd in fds]
    if rep.get('error') or len(socks) != len(ports) or [s.getsockname()[1] for s in socks] != list(ports):
        for s in socks:
            s.close()
        c.close()
        print(f'two-port: no listeners handed over by {path}: {rep.get("error") or "not the ports asked for"}', flush=True)
        return None
    return c, socks, rep.get('pid')


def serve(registry_path, review_port, inspection_port, host='127.0.0.1', sock_dir=None, publish_hold=False, lists_dir=None,
          build_wait_s=None, state_dir=None, mem_budget_gib=None, mem_reserve_gib=None, max_builds=None, wait_ports_s=0.0,
          stop_backends_on_exit=False):
    """Run both listeners until SIGTERM, an interrupt, or a next front took them over. The backends are adopted from the
    socket directory's state file (a front before this one) or built in the background (Backends); they serve on after this
    front ends (stop_backends_on_exit: stopped with it). lists_dir: the per-person lists the static sites with "lists" write
    (the review pages' own, serve.LISTS_DIR).
    A RESTART is a second front started on the same socket directory and ports: it adopts the backends, takes this front's
    listening sockets (_Handoff) and serves on them, and this front ends - no connection refused or reset. Without a front
    that hands its sockets over (another socket directory, a front of an older version), the ports are bound with
    SO_REUSEPORT, the bind tried again for wait_ports_s while the old front holds them (the first cutover, hub_cutover.py).
    A port is shared (SO_REUSEPORT) only with a front of the same socket directory: a port held by anything else while no
    front supervises sock_dir is refused (PortTaken) - before anything is built when wait_ports_s is 0, else once
    wait_ports_s has passed - never silently split with another front.
    On its end (SIGTERM, or handed over) a front stops accepting, answers every connection it accepted (at most
    EXIT_DRAIN_S), and ends."""
    sd = os.path.abspath(sock_dir or SOCK_DIR)
    if not wait_ports_s and not supervised(sd):
        taken = [p for p in (review_port, inspection_port) if port_taken(host, p)]
        if taken:
            raise PortTaken(errno.EADDRINUSE, _port_taken_msg(taken, sd))
    store = Store(registry_path, builds=False, lists_dir=lists_dir)
    backends = Backends(registry_path, sock_dir, publish_hold=publish_hold, build_wait_s=build_wait_s, state_dir=state_dir,
                        mem_budget_gib=mem_budget_gib, mem_reserve_gib=mem_reserve_gib, max_builds=max_builds, store=store)
    ports = [review_port, inspection_port]
    stop = threading.Event()

    def handler(inspect):
        return make_handler(lambda m, p, h, b: front_request(store, backends, inspect, m, p, h, b))
    took = take_listeners(backends.sock_dir, ports)
    try:
        if took is not None:
            srv = [_listener(host, port, handler(i == 1), sock=sk) for i, (port, sk) in enumerate(zip(ports, took[1]))]
        else:
            excl = backends.role == 'supervisor'           # no front of this socket directory holds the ports
            srv = [_listener(host, review_port, handler(False), wait_ports_s, exclusive=excl),
                   _listener(host, inspection_port, handler(True), wait_ports_s, exclusive=excl)]
    except OSError:
        backends.close(stop_started=True)                  # refused: what it started is stopped, what it adopted serves on
        raise
    ts = [threading.Thread(target=s.serve_forever, daemon=True) for s in srv]
    for t in ts:
        t.start()
    hand = _Handoff(backends.sock_dir, srv, ports, stop.set)
    how = 'bound'
    if took is not None:
        try:
            took[0].sendall(b'release')                        # serving on them: the front before this one ends now
            how = f'handed over by front {took[2]}'
        except OSError as exc:
            how = f'handed over by front {took[2]} (its release not sent: {exc})'
        took[0].close()
    print(f'two-port server {os.getpid()}: review http://{host}:{review_port}/  inspection http://{host}:{inspection_port}/  '
          f'({len(store.reg)} registry entries; one backend per page, built in the background and swapped in when ready, '
          f'{backends.role}; listening sockets {how}; sockets and routes in {backends.sock_dir}; saved pages in '
          f'{backends.state_dir}; memory budget {backends.budget_mib / 1024:.0f} GiB, reserve '
          f'{backends.reserve_mib / 1024:.0f} GiB; static-site lists in {lists_dir}'
          + ('; the publish hold ON' if publish_hold else '') + ')', flush=True)

    def _term(*_a):
        stop.set()
    signal.signal(signal.SIGTERM, _term)
    signal.signal(signal.SIGINT, _term)
    try:
        while not stop.wait(1.0):
            pass
    finally:
        hand.close()
        for s in srv:              # no new connection is accepted here (a next front's copy of a handed-over socket stays open)
            s.shutdown()
            s.server_close()
        t_end = time.time() + EXIT_DRAIN_S
        while time.time() < t_end and any(s.conns for s in srv):     # every connection accepted is answered
            time.sleep(0.05)
        if stop_backends_on_exit:
            backends.stop_all()
        else:
            backends.close()
        tail = '' if stop_backends_on_exit else f'; its backends serve on (routes in {backends.state_file})'
        print(f'two-port server {os.getpid()}: ended{tail}', flush=True)


def prebuild(registry_path, sock_dir, state_dir=None, timeout_s=4 * 3600.0, build_wait_s=None, mem_budget_gib=None,
             mem_reserve_gib=None, max_builds=None, publish_hold=False, log=print, poll_s=2.0):
    """Build every review page of the registry in the background on ``sock_dir`` (a supervisor without listeners: Backends),
    each verified (a GET of its main path answers 200 on each listener) before it is a route; end when no build is under way
    or due (every page served, failed, or deferred by the memory budget), or after timeout_s. The backends serve on, routed
    by <sock_dir>/STATE_FILE, for a front started on ``sock_dir`` to adopt - the first cutover (hub_cutover.py). Returns
    {'pages': {page: {'state': 'served'|'failed'|'deferred'|'building'|'not built', ...}}, 'took_s'}. RuntimeError when a
    front supervises sock_dir."""
    t0 = time.time()
    be = Backends(registry_path, sock_dir, publish_hold=publish_hold, build_wait_s=build_wait_s, state_dir=state_dir,
                  mem_budget_gib=mem_budget_gib, mem_reserve_gib=mem_reserve_gib, max_builds=max_builds)
    if be.role != 'supervisor':
        be.close()
        raise RuntimeError(f'a front supervises {sock_dir}: prebuild on another socket directory')
    last = 0.0
    try:
        while time.time() - t0 < timeout_s:
            time.sleep(poll_s)
            with be.lock:
                pages = [e['id'] for e in be.store.reg.values() if e['kind'] == 'review']
                served = [p for p in pages if p in be.active and p not in be.pending]
                busy = bool(be.cands) or bool(be.restoring) or bool(be.queued) or any(p in be.pending for p in be.active)
                rest = [p for p in pages if p not in served and p not in be.failures and p not in be.deferred]
            if time.time() - last > 60:
                last = time.time()
                log(f'two-port prebuild: {len(served)}/{len(pages)} pages served; {len(be.cands)} builds under way; '
                    f'{len(be.failures)} failed; {len(be.deferred)} deferred ({time.time() - t0:.0f} s)')
            if not busy and not rest and time.time() - t0 > 3 * be.tick_s:
                break
    finally:
        with be.lock:
            out = {}
            for e in be.store.reg.values():
                if e['kind'] != 'review':
                    continue
                p = e['id']
                b = be.active.get(p)
                if b is not None:
                    out[p] = dict({'state': 'served', 'pid': b.pid, 'socket': b.sock, 'verify': b.verify,
                                   'swap': be.swaps.get(p)}, **proc_memory(b.pid))
                elif p in be.cands or p in be.restoring:
                    c = be.cands.get(p) or be.restoring[p]
                    out[p] = {'state': 'building', 'pid': c.pid, 'since': _utc(c.started)}
                elif p in be.failures:
                    f = be.failures[p]
                    out[p] = {'state': 'failed', 'error': f['error'], 'log': f['log']}
                elif p in be.deferred:
                    out[p] = dict(be.deferred[p], state='deferred')
                else:
                    out[p] = {'state': 'not built'}
        be.close()
    return {'pages': out, 'took_s': round(time.time() - t0, 1), 'sock_dir': be.sock_dir, 'state_file': be.state_file}


# ---------------------------------------------------------------------------------------------------------------------------
# seeding the registry from the servers running today
# ---------------------------------------------------------------------------------------------------------------------------


def _proc_args(pid):
    with open(f'/proc/{pid}/cmdline', 'rb') as f:
        a = [x.decode() for x in f.read().split(b'\0') if x]
    with open(f'/proc/{pid}/environ', 'rb') as f:
        env = dict(x.decode(errors='replace').split('=', 1) for x in f.read().split(b'\0') if b'=' in x)
    cwd = os.readlink(f'/proc/{pid}/cwd')
    return a, env, cwd


def _opt(argv, name):
    return argv[argv.index(name) + 1] if name in argv else None


SEED_NEVER = '/tmp'          # a server whose code or run lies here was started by a test


def _not_a_page(cwd, code, run):
    """Why a running server is no page of the registry, None when it is one: its code or its --run directory lies under
    SEED_NEVER or does not exist. (2026-12-22: a server a test had started on its scratch run was seeded, and pinned: a page
    nobody asked for, and one rebuild of every page.)"""
    for what, p in (('its code', code), ('its --run', run)):
        if p is None:
            continue
        p = os.path.normpath(os.path.join(cwd, p))
        if any(q == SEED_NEVER or q.startswith(SEED_NEVER + '/') for q in (p, os.path.realpath(p))):
            return f'{what} {p} lies under {SEED_NEVER}'
        if not os.path.exists(p):
            return f'{what} {p} does not exist'
    return None


def seed_from_proc(script='classify_transients.py'):
    """Registry entries for every review server running now: its code (absolute), argv (without --port / --inspect / --host),
    P3_* environment and port; an --inspect twin of the same argv marks its page greenlit and is not an entry of its own. A
    server that is no page (_not_a_page) is left out and named on stderr."""
    import glob
    found = []
    for d in glob.glob('/proc/[0-9]*'):
        try:
            a, env, cwd = _proc_args(os.path.basename(d))
        except OSError:
            continue
        i = next((k for k, x in enumerate(a) if x.endswith(script)), None)
        if i is None or not a[0].endswith(('python', 'python3')) and 'python' not in os.path.basename(a[0]):
            continue
        code = a[i] if os.path.isabs(a[i]) else os.path.realpath(os.path.join(cwd, a[i]))
        argv, skip = [], False
        rest = a[i + 1:]
        for k, x in enumerate(rest):
            if skip:
                skip = False
                continue
            if x in ('--port', '--host'):
                skip = True
                continue
            if x == '--inspect':
                continue
            argv.append(x)
        why = _not_a_page(cwd, code, next((x[len('--run='):] for x in rest if x.startswith('--run=')), _opt(rest, '--run')))
        if why:
            print(f'two-port seed: the server {os.path.basename(d)} (port {_opt(rest, "--port")}) is not entered: {why}',
                  file=sys.stderr, flush=True)
            continue
        found.append(dict(code=code, argv=argv, env={k: v for k, v in env.items() if k.startswith('P3_')},
                          port=int(_opt(rest, '--port') or 0), inspect='--inspect' in rest))
    def _key(f):                                   # a twin differs only in --inspect, its port and its title
        a = list(f['argv'])
        if '--title' in a:
            k = a.index('--title')
            del a[k:k + 2]
        return json.dumps([f['code'], a, sorted(f['env'].items())])
    pages, twins = [], {}
    for f in found:
        if f['inspect']:
            twins[_key(f)] = f
    for f in sorted(found, key=lambda x: x['port']):
        if f['inspect']:
            continue
        tw = twins.pop(_key(f), None)
        pages.append(dict(id=f'p{f["port"]}', kind='review', code=f['code'], argv=f['argv'], env=f['env'],
                          legacy_port=f['port'], greenlit=tw is not None,
                          inspection_legacy_port=tw['port'] if tw else None,
                          inspection_title=_opt(tw['argv'], '--title') if tw else None,
                          title=_opt(f['argv'], '--title') or os.path.basename(_opt(f['argv'], '--run') or '')))
    for f in twins.values():                        # an inspection server with no review twin is a page of its own
        pages.append(dict(id=f'p{f["port"]}', kind='review', code=f['code'], argv=f['argv'], env=f['env'],
                          legacy_port=f['port'], greenlit=True, inspection_only=True,
                          title=_opt(f['argv'], '--title') or os.path.basename(_opt(f['argv'], '--run') or '')))
    return pages


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(description='The two-port review server: seed a registry from the running servers, or serve one.')
    sub = ap.add_subparsers(dest='cmd', required=True)
    s1 = sub.add_parser('seed', help='print a registry of every review server running now (JSON)')
    s1.add_argument('--hub', help='the review hub site directory (static entry "hub")')
    s1.add_argument('--inspection-hub', help='the inspection hub site directory (static entry "hub_inspection")')
    s2 = sub.add_parser('serve', help='serve a registry on two ports')
    s2.add_argument('registry')
    s2.add_argument('--review-port', type=int, required=True)
    s2.add_argument('--inspection-port', type=int, required=True)
    s2.add_argument('--sock-dir', help=f'the backends\' sockets and logs (default {SOCK_DIR})')
    s2.add_argument('--lists-dir', help='the per-person lists a static site with "lists" writes: production passes serve.LISTS_DIR '
                                        '(the review pages\' own), a parity server its <out>/review_lists; none = those routes answer '
                                        '503 (no default: a test server never writes the production lists)')
    s2.add_argument('--build-wait-s', type=float, default=None,
                    help=f'seconds a request for a page never built waits before 503 "being built" (default {BUILD_WAIT_S})')
    s2.add_argument('--publish-hold', action='store_true',
                    help='keep a run\'s built pages on their builds while <run>/' + HOLD_FILE + ' exists (an amendment option; '
                         'off = production: a page rebuilt meanwhile shows the marker\'s text)')
    s2.add_argument('--wait-for-ports-s', type=float, default=0.0,
                    help='seconds a listener port taken by the front before this one is tried again (a restart: this front '
                         'adopts the backends, then binds as soon as the old one ends)')
    s2.add_argument('--stop-backends-on-exit', action='store_true',
                    help='stop the page backends when this front ends (default: they serve on, for the next front to adopt)')
    s4 = sub.add_parser('prebuild', help='build every review page of a registry in the background on a socket directory, '
                                         'verify each, and end leaving the backends serving for a front to adopt (a cutover)')
    s4.add_argument('registry')
    s4.add_argument('--timeout-s', type=float, default=4 * 3600.0, help='end after this long in any case (default 4 h)')
    s5 = sub.add_parser('stop-backends', help='stop every page backend of a socket directory no front supervises')
    s5.add_argument('--sock-dir', required=True)
    for sp in (s2, s4):
        if sp is s4:
            sp.add_argument('--sock-dir', required=True, help='the backends\' sockets, logs and routes (state file)')
            sp.add_argument('--build-wait-s', type=float, default=None)
            sp.add_argument('--publish-hold', action='store_true')
        sp.add_argument('--state-dir', help='node-local directory of the pages\' saved states (page_state; a crashed backend '
                                            'is replaced from it in seconds); none = a crashed backend is built again')
        sp.add_argument('--mem-budget-gib', type=float, default=None,
                        help=f'GiB the page backends may hold together, builds included (default {MEM_BUDGET_GIB:g})')
        sp.add_argument('--mem-reserve-gib', type=float, default=None,
                        help=f'GiB of the node\'s MemAvailable a build may never take (default {MEM_RESERVE_GIB:g})')
        sp.add_argument('--max-builds', type=int, default=None, help=f'page builds at once (default {MAX_BUILDS})')
    s3 = sub.add_parser('backend', help='serve one page (its listeners) on a Unix socket (started by serve)')
    s3.add_argument('registry')
    s3.add_argument('--page', required=True)
    s3.add_argument('--tree', required=True)
    s3.add_argument('--socket', required=True)
    s3.add_argument('--listeners', default='review', help='review, or review,inspection (a greenlit page)')
    s3.add_argument('--build-wait-s', type=float, default=BUILD_WAIT_S)
    s3.add_argument('--publish-hold', action='store_true')
    s3.add_argument('--state-dir')
    s3.add_argument('--restore', action='store_true', help='load each listener from its page\'s saved state first')
    s3.add_argument('--registry-fallback', help='its front\'s registry snapshot, read when the registry cannot be read')
    s3.add_argument('--check-s', type=float, default=REPORT_S,
                    help=f's between its file checks, made off its report\'s reply path (default {REPORT_S:g}: its front\'s '
                         f'report interval)')
    a = ap.parse_args(argv)
    if a.cmd == 'backend':
        serve_backend(a.registry, a.page, a.tree, a.socket, publish_hold=a.publish_hold, build_wait_s=a.build_wait_s,
                      listeners=[x for x in a.listeners.split(',') if x], state_dir=a.state_dir, restore=a.restore,
                      registry_fallback=a.registry_fallback, check_s=a.check_s)
        return 0
    if a.cmd == 'stop-backends':
        try:
            print(json.dumps({'stopped': stop_backends(a.sock_dir)}))
        except RuntimeError as e:
            sys.exit(f'two-port stop-backends REFUSED: {e}')
        return 0
    if a.cmd == 'prebuild':
        try:
            with contextlib.redirect_stdout(sys.stderr):      # the progress on stderr; stdout: the result (JSON) alone
                res = prebuild(a.registry, a.sock_dir, state_dir=a.state_dir, timeout_s=a.timeout_s,
                               build_wait_s=a.build_wait_s, mem_budget_gib=a.mem_budget_gib, mem_reserve_gib=a.mem_reserve_gib,
                               max_builds=a.max_builds, publish_hold=a.publish_hold)
        except (RuntimeError, ValueError) as e:
            sys.exit(f'two-port prebuild REFUSED: {e}')
        print(json.dumps(res, indent=1))
        return 0 if all(x['state'] == 'served' for x in res['pages'].values()) else 1
    if a.cmd == 'seed':
        pages = seed_from_proc()
        if a.hub:
            pages.append(dict(id='hub', kind='static', root=a.hub, greenlit=False))
        if a.inspection_hub:
            pages.append(dict(id='hub_inspection', kind='static', root=a.inspection_hub, greenlit=True))
        print(json.dumps({'pages': pages}, indent=1))
        return 0
    try:
        serve(a.registry, a.review_port, a.inspection_port, sock_dir=a.sock_dir, publish_hold=a.publish_hold,
              lists_dir=a.lists_dir, build_wait_s=a.build_wait_s, state_dir=a.state_dir, mem_budget_gib=a.mem_budget_gib,
              mem_reserve_gib=a.mem_reserve_gib, max_builds=a.max_builds, wait_ports_s=a.wait_for_ports_s,
              stop_backends_on_exit=a.stop_backends_on_exit)
    except (ValueError, PortTaken) as e:     # a socket directory too long, a port another front holds: refused
        sys.exit(f'two-port server REFUSED: {e}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
