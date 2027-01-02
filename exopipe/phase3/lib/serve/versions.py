"""Run versions and the served-run pointer (plan/CUTOVER_REMAINING_20261124.md row 8; the design item of 2026-11-15 in
plan/CUTOVER_READINESS.md:333-344; plan/ORCHESTRATION_DESIGN_20261117.md section 5.3 "Publishing": "Run versions plus an atomic
pointer").

A served run U - the path every registry entry names in --run, --queue, --labels-dir and --catalog-dir, and the path the
cross-tier links read (classify_transients.py builds /data07/gh/phase3/transients/<run>/source_catalogs_<S>) - is a POINTER: a
symbolic link to one complete, sealed VERSION of the run. A build writes a new version beside the served one; the pointer is
switched by one atomic rename (a new link written under a temporary name, os.replace over U), so a reader that opens U/<file>
gets the old version or the new one, never a run half written. The registry, its entries and the served URLs (/p/<id>/) do not
change: U keeps its path.

LAYOUT (name = basename(U); R = the VERSIONS ROOT, <dir>/<name><serve.RUN_VERSIONS_SUFFIX>, beside the run's real directory):
  R/<vid>/<name>/          the run of version <vid> (vid = the UTC time it was begun, %Y%m%dT%H%M%SZ, '-2', '-3' ... when two
                           begin in one second; an adopted legacy run: the time of its directory, '-adopted'). The run directory
                           keeps the run's NAME, so a reader that takes os.path.realpath(U) - classify_transients.py main (the
                           page's run_dir, whose basename keys every judgement row), build_detections_index.py,
                           page_context_tenmin.py - sees the name it always saw.
  R/<vid>/BUILDING.json    begin(): who builds it (pid, process start, host, UTC)
  R/<vid>/MANIFEST.tsv     seal(): every file and link of the run - kind (f / l), relative path, size in bytes, mtime in ns,
                           link target, the file's sha256 (CONTENT; empty when not hashed) - sorted by path; but the
                           REVIEW STATE the pages and the serve append to while the version is served
                           (serve.RUN_VERSIONS_MUTABLE, recorded in VERSION.json: the judgement journals, their conflicts
                           and carry reports, the run's incremental.log, the page index's DIRTY marker, a publish
                           marker), so a version stays verifiable after it was served
  R/<vid>/VERSION.json     seal(), written LAST and atomically: THE COMPLETION RECORD (name, version, sealed UTC, file and byte
                           counts, the manifest's sha256, the required paths and the caller's content checks with their results)
  R/<vid>/holds/<id>.json  hold(): a reader of the version (a build that reads it); retire() never deletes a held version.
                           page_<host>_<page>_<listener>_<pid>_<start>[_front].json: a review-server page backend's
                           (two_port.take_holds, kind 'page'; HOLDS). holds/ is made group-writable with the version
  R/POINTER_LOG.jsonl      one line per switch (UTC, from, to, the switcher)
  R/CATCHUP_OWED.json      a switch whose catch-up of the old version's journal lines failed (owe_catchup) or did not end
                           (switch's ``owe``): every later begin/place/switch of U refuses and the old version is retained
                           until catchup_done removes it
  R/RETIRE_LOG.jsonl       per retired or discarded version: 'retiring' (logged before it is renamed out), 'retired'
                           (after its deletion); 'leftover': a .retiring_<vid> whose deletion did not finish, found by a
                           later retire
  R/retire_plans/          the dry runs of retire()
  R/locks/journal_<J>.lock flock of the judgement journal directory <J> of every version (journal_locks; the two-port server's
                           POST lock of a labels directory in a version, two_port.journal_lock_path): one file across versions
  R/.lock                  flock: switch() and retire() exclusive
  R/<vid>/SOURCE_MANIFEST.tsv  snapshot(): the manifest of the cloned source (the work directory), read under the writer lock;
                           the seal tests the clone against it
  R/work/<name>/           the WORK DIRECTORY of a converted run (WORK): every writer step of the run writes it
  <dir>/.<name><suffix>.writer.lock  THE WRITER LOCK (writer_lock_file; beside R, so it exists before a conversion): writer
                           steps hold it shared while they run, a snapshot or a conversion exclusive (G32: a wait is bounded)
  Lock files are created group-writable (0o664 set explicitly; R/locks setgid, so they take its group: the serve and the hub
  may run as different users of one group); a lock that cannot be opened is a Refusal naming the file and its owner.
U -> <name><suffix>/<vid>/<name> (relative when R is beside U, else absolute).

COMPLETION. A version is complete only when seal() wrote its VERSION.json, and seal() writes it only when the run directory
holds at least one file, every required path exists (a file non-empty), every content check passed and no path holds a tab or
a newline. switch() REFUSES (Refusal: nothing switched, the served version untouched) a version without a completion record,
whose record or manifest does not parse or does not match (sha256), or whose run on disk differs from its manifest - a file
missing, added, of another size or modification time (verify(): one walk of the run; a caller that sealed the version itself
passes the record seal() returned, and its walk stands for the switch's: the record and manifest are checked, the run is not
walked again). Names, counts or a marker alone never make a version complete.

ADOPTION. adopt() adopts alone (U pointed at its adopted version, the content unchanged): the sub-LST serve does so
before its first switch while a registered page is pinned to that version (lib/serve/sublst_build.repoint_stage).
The first switch of a run that is still a plain directory (today's Run_SLSTB) or a link to one (Run_P3S5 ->
/fast/gh/main/phase3/Run_P3S5) first moves that directory into R as version <its mtime>-adopted (a rename on its own file
system; R lies beside the real directory; an empty run directory is refused, nothing moved), then switches. Between the
rename and the switch, about a millisecond once per run, U does not exist; a page already built keeps its own realpath (the
page code resolves --run once) and reads on. Any failure after the rename and before U points at the new version moves the
run back to where it was (U as before) and removes the adopted version; after a kill there the next serve of the run does so
before anything else (drop_unmoved). The adopted version's record (state 'adopted') is
written only after the rename;
seal_adopted() then gives it a manifest (state 'sealed', the adoption kept in the record), so it can be switched back to like
any other version - publish() does so after the switch, outside the lock (one walk of the old run).

LEASES. A holder or builder record (me()) carries lease_until (UTC seconds, serve.RUN_VERSIONS_LEASE_S ahead) and lease_s. On
this host a record is alive while its pid runs with the same start time; on another host until TWICE its lease has passed
(lease_until + lease_s: a renewal delayed by a slow file system is not taken for a death), and a record without lease_until
(written before leases, or unreadable) counts as alive - it is never retired or moved back automatically. hold(), a placed or
begun version's BUILDING.json and the coalescing builder renew their lease in this process (a renewer thread, every quarter
lease: the new record written and fsynced outside the renewer's lock, only its rename under it) until they end, so a reader
or builder on another node is never taken for gone while it runs, and a dead one is not kept for ever. renew_stop(path) returns
only after a renewal of that path in flight has ended (its temporary file removed; the caller then removes or moves the
directory), waiting for it outside the lock: a slow fsync delays only the stop of its own path.

CONTENT. Names, sizes, modification times or markers never prove completion: the content test reads content. The seal
hashes (sha256) every file of a text type (serve.RUN_VERSIONS_HASH_TEXT: queues, catalogs, page indexes, pages, records) and
every other file up to serve.RUN_VERSIONS_HASH_SMALL_BYTES (16 MiB) not of a binary type - every file the seal's checks read
among them - and of the BINARIES (serve.RUN_VERSIONS_HASH_BINARY types - the panels - of any size, and any other file over
16 MiB) all (serve.RUN_VERSIONS_HASH_LARGE 'all') or their stable sample only ('sample'). The stable sample: the binaries whose
path's sha256 falls in the first serve.RUN_VERSIONS_SAMPLE_FRACTION (2%) of its range, at least serve.RUN_VERSIONS_SAMPLE_MIN
(20) of them (all when fewer). The rules are recorded in VERSION.json (hash_rules), so a later content test applies the seal's.
verify() without the seal's record (the content tests) walks the run and re-hashes every file that is not a binary, the
sample of the binaries and every file whose size or mtime differs from the manifest; a file whose content differs, or one
changed with no hash to compare, fails it, as does any file missing or added.

OWED CATCH-UP. A switch is followed by the catch-up of the journal lines written on the old version (sublst_build). switch()
with ``owe`` records it as owed BEFORE it moves the pointer (R/CATCHUP_OWED.json: the old and new versions, the marks, 'begun'),
and the caller removes the record when the catch-up has ended: a process killed at any moment in between leaves it. A
catch-up that fails records its error there (owe_catchup). Until catchup_done() removes it, begin(), place() and switch() of U
refuse and retention keeps the old version. The next serve of the run (sub-LST or deep) completes the owed catch-up before it
builds. A 'begun' record whose version U does not name is of a switch that never moved the pointer: drop_unmoved() removes it,
after it has moved back the run that a killed first switch had adopted.

RETENTION (retire). Kept: the version the pointer names (and any version another link in U's directory names), the newest
serve.RUN_VERSIONS_KEEP sealed versions (an adopted version without its manifest cannot be switched back to: it is not one of
them, and it is kept until seal_adopted gives it one), every version with a live hold (LEASES; a review page's: HOLDS) or a
live builder (LEASES), the old version of an owed catch-up, every version a page of the two-port registry reads at
its fixed path (registered_readers: a page pinned to a version, as the 10-minute FP ground-truth samples are to the
adopted Run_SLSTB; kept while it is registered - also by a reviewed plan, which retire derives again under the lock;
a registry that cannot be read keeps every version). Everything else - older versions and abandoned unsealed
builds - is retired, ONLY through a dry run first: retire(U) writes the plan (R/retire_plans/RETIRE_PLAN_<UTC>.json: the versions and
their sizes) and deletes nothing; retire(U, plan=<that file>) re-derives the plan under the lock and refuses (nothing deleted)
unless every planned version is still to be retired; each one is logged, then renamed out of R's names (R/.retiring_<vid>)
under the lock, and deleted after the lock is released, so a half-deleted version is never taken for a version; a later
retire finishes (and logs) a .retiring_<vid> whose deletion did not. The unattended retire (serve --retire-apply) also keeps
every adopted legacy run (keep_adopted); only a reviewed plan retires one.

HOLDS. A build that reads other runs resolves each pointer ONCE (hold(): the version it names, held until the build ends) and
reads that version's directory, so a switch during the build cannot mix two versions in it (CUTOVER_READINESS.md:333-344 (b),
(d)). The review server's page backends hold the versions their pages read for as long as a page built on them is served or
saved (lib/serve/two_port.py, "the version holds of the built pages"): a hold of kind 'page' names its backend (pid, start
time) and the page's saved state, and is live while the backend runs, or while the saved state references the version (a
crash replacement loads it) for at most two_port.HOLD_STATE_MAX_S after the hold's last refresh; a hold of another host is
live while its lease is fresh (two_port.HOLD_LEASE_S; its front refreshes it) - two_port.page_hold_status. So a page built
on version A keeps A after B is published, until its rebuild on B is swapped in and A's saved state is replaced or deleted;
a page hold whose backend ended and whose state references another version is stale, an expired one no longer counts
either (a restore whose version is gone is refused and the page built), and retention names both in a retire reason, the
hold and its state file with them.
"""
import contextlib
import fcntl
import fnmatch
import hashlib
import json
import os
import sys
import re
import shutil
import socket
import subprocess
import threading
import time

from exopipe.phase3.core import placement
from exopipe.phase3.core.record import Refusal

FORMAT = 2                         # 2: MANIFEST.tsv carries each file's sha256 and VERSION.json its hash_rules (CONTENT)
_VID_RE = re.compile(r'^\d{8}T\d{6}Z(-\d+)?(-adopted)?$')
_BAD_NAME = re.compile(r'[\t\n\r]')


def _S():
    from exopipe.phase3.config import CFG
    return CFG.serve


def _guard(path, what):
    from exopipe.phase3.lib.serve import register
    register.guard(path, what)


def _utc(t=None):
    return time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime(time.time() if t is None else t))


def _atomic_json(path, obj, *, place):
    """``obj`` written durably and atomically (core/record.atomic_write_json). ``place`` (keyword, always given): True for
    VERSION.json, the completion record of a version (placed by core/placement: the replaced record's group, mode and ACL, or
    the directory's rule for a new one); False for the lease and state records (BUILDING.json and the holds, rewritten by the
    lease renewer's own rename every quarter lease; CATCHUP_OWED.json; the retire plans)."""
    from exopipe.phase3.core.record import atomic_write_json
    atomic_write_json(path, obj, durable=True, place=place)


def _append_jsonl(path, obj):
    with open(path, 'a') as f:
        f.write(json.dumps(obj, sort_keys=True) + '\n')


# ---- who is running -------------------------------------------------------------------------------------------------
def _proc_start(pid):
    """The process's start time in clock ticks since boot (/proc/<pid>/stat field 22), or None when it does not run."""
    try:
        with open(f'/proc/{int(pid)}/stat') as f:
            s = f.read()
        return int(s[s.rindex(')') + 2:].split()[19])
    except (OSError, ValueError, IndexError):
        return None


def _lease_s():
    return float(_S().RUN_VERSIONS_LEASE_S)


def me(note=''):
    """The calling process as a holder or builder: pid, its start time, host, UTC, note, and its lease (lease_until, UTC
    seconds: serve.RUN_VERSIONS_LEASE_S ahead; renewed by renew() while the hold or build lasts)."""
    pid = os.getpid()
    return {'pid': pid, 'start': _proc_start(pid), 'host': socket.gethostname(), 'utc': _utc(), 'note': str(note)[:300],
            'lease_until': round(time.time() + _lease_s(), 3), 'lease_s': _lease_s()}


def alive(who):
    """True when the holder/builder ``who`` (a me() dict) may still run: on this host, its pid runs with the same start time;
    on another host, until twice its lease has passed (lease_until + lease_s); a record from another host without
    lease_until (from before leases, or unreadable) counts as alive - nothing removes it automatically (LEASES)."""
    if not who:
        return False
    if who.get('host') != socket.gethostname():
        if who.get('lease_until') is None:
            return True
        try:
            return time.time() < float(who['lease_until']) + float(who.get('lease_s') or _lease_s())
        except (TypeError, ValueError):
            return True
    st = _proc_start(who.get('pid', -1))
    return st is not None and (who.get('start') is None or st == who.get('start'))


# ---- lease renewal ----------------------------------------------------------------------------------------------------
_RENEW = {}                        # path of a holder/builder JSON -> stop test (callable -> True when the lease may end)
_RENEW_LOCK = threading.Lock()     # held while a renewed lease file is renamed into place (never during its write or fsync)
_RENEWER = [None]
_RENEW_WAKE = threading.Event()   # set by renew(): a new lease is renewed on the period of now, not of the last sleep
_INFLIGHT = {}                     # path -> Event set when the renewal of it in progress has ended (renew_stop waits for it)


def _renewer_after_fork():
    """In a forked child: the renewer thread stayed in the parent, whose leases are its own - no renewal is in progress here"""
    global _RENEW_LOCK, _RENEW_WAKE
    _RENEW_LOCK, _RENEW_WAKE, _RENEWER[0] = threading.Lock(), threading.Event(), None
    _RENEW.clear()
    _INFLIGHT.clear()


os.register_at_fork(after_in_child=_renewer_after_fork)


def _renew_one(path, done):
    """One renewal of ``path``: read, written to a temporary file beside it and fsynced OUTSIDE _RENEW_LOCK (a slow file
    system never blocks renew_stop), renamed over ``path`` under the lock only while ``path`` is still renewed with this
    stop test (after renew_stop() the file is never rewritten). While it runs it is in _INFLIGHT, so renew_stop(path) waits
    until its temporary file is gone."""
    tmp = os.path.join(os.path.dirname(path), f'.{os.path.basename(path)}.lease.{os.getpid()}')
    with _RENEW_LOCK:
        if _RENEW.get(path) is not done:
            return                                    # stopped (or renewed anew) since the renewer's snapshot
        ev = _INFLIGHT[path] = threading.Event()
    try:
        if done() or not os.path.exists(path):
            with _RENEW_LOCK:
                if _RENEW.get(path) is done:
                    _RENEW.pop(path, None)
            return
        with open(path) as f:
            rec = json.load(f)
        rec['lease_until'] = round(time.time() + _lease_s(), 3)
        rec['lease_s'] = _lease_s()
        with open(tmp, 'w') as f:
            json.dump(rec, f, sort_keys=True)
            f.flush()
            os.fsync(f.fileno())
        with _RENEW_LOCK:
            if _RENEW.get(path) is done and os.path.exists(path):
                os.replace(tmp, path)
    except (OSError, ValueError):
        with _RENEW_LOCK:
            if _RENEW.get(path) is done:
                _RENEW.pop(path, None)       # gone or unreadable: nothing left to renew
    finally:
        with contextlib.suppress(OSError):
            os.unlink(tmp)
        with _RENEW_LOCK:
            if _INFLIGHT.get(path) is ev:
                del _INFLIGHT[path]
        ev.set()


def _renew_loop():
    while True:
        _RENEW_WAKE.wait(max(_lease_s() / 4.0, 0.05))
        _RENEW_WAKE.clear()
        with _RENEW_LOCK:
            if not _RENEW:
                _RENEWER[0] = None
                return
            todo = list(_RENEW.items())
        for path, done in todo:
            _renew_one(path, done)


def renew(path, done=lambda: False):
    """Renew the lease of the holder/builder record ``path`` (written by this process) every quarter lease until ``done()``
    or the file is gone or renew_stop(path)."""
    with _RENEW_LOCK:
        _RENEW[path] = done
        if _RENEWER[0] is None or not _RENEWER[0].is_alive():
            _RENEWER[0] = threading.Thread(target=_renew_loop, name='versions-lease', daemon=True)
            _RENEWER[0].start()
    _RENEW_WAKE.set()


def renew_stop(path):
    """Stop renewing ``path``; returns after any renewal of it in progress has ended, its temporary file removed (a caller
    then removes or moves it, or its directory, safely). The wait is outside _RENEW_LOCK: other paths are never held up."""
    with _RENEW_LOCK:
        _RENEW.pop(path, None)
        ev = _INFLIGHT.get(path)
    if ev is not None and threading.current_thread() is not _RENEWER[0]:
        ev.wait()


# ---- where ----------------------------------------------------------------------------------------------------------
class Version:
    """One version of a run: root R, vid, dir R/<vid>, run R/<vid>/<name>."""

    def __init__(self, root, vid, name):
        self.root, self.vid, self.name = root, vid, name
        self.dir = os.path.join(root, vid)
        self.run = os.path.join(self.dir, name)

    def path(self, what):
        return os.path.join(self.dir, what)

    def record(self):
        """The completion record (VERSION.json) or None."""
        try:
            with open(self.path('VERSION.json')) as f:
                return json.load(f)
        except (OSError, ValueError):
            return None

    def builder(self):
        try:
            with open(self.path('BUILDING.json')) as f:
                return json.load(f)
        except (OSError, ValueError):
            return None

    def holds(self):
        """[(hold file, holder)] of the version (a hold that cannot be read counts as alive: alive() of a record without a
        lease)."""
        d, out = self.path('holds'), []
        for f in sorted(n for n in os.listdir(d) if not n.startswith('.')) if os.path.isdir(d) else ():
            try:
                with open(os.path.join(d, f)) as fh:
                    out.append((os.path.join(d, f), json.load(fh)))
            except (OSError, ValueError):
                out.append((os.path.join(d, f), {'unreadable': True, 'host': None}))
        return out

    def __repr__(self):
        return f'Version({self.run})'


def _suffix():
    return _S().RUN_VERSIONS_SUFFIX


def parse_target(U, target=None):
    """The Version a link target names when it has the pointer form <R>/<vid>/<name> with R = <dir>/<name><suffix>, else
    None. ``target`` defaults to os.readlink(U)."""
    name = os.path.basename(os.path.normpath(U))
    if target is None:
        if not os.path.islink(U):
            return None
        target = os.readlink(U)
    full = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(U)), target))
    vdir, run_name = os.path.split(full)
    root, vid = os.path.split(vdir)
    if run_name != name or os.path.basename(root) != name + _suffix() or not _VID_RE.match(vid):
        return None
    return Version(os.path.realpath(root), vid, name)


def is_pointer(U):
    return parse_target(U) is not None


def root_of(U):
    """The versions root R of U: the pointer's own when U is one; else beside U's real directory (a run that is a link to a
    directory elsewhere, like Run_P3S5 -> /fast/gh/main/phase3/Run_P3S5, keeps its versions on that file system)."""
    v = parse_target(U)
    if v is not None:
        return v.root
    name = os.path.basename(os.path.normpath(U))
    real = os.path.realpath(U) if os.path.lexists(U) else os.path.join(os.path.realpath(os.path.dirname(os.path.abspath(U))),
                                                                        name)
    return os.path.join(os.path.dirname(real), name + _suffix())


def served(U):
    """The Version U names now (None when U is not a pointer)."""
    return parse_target(U)


def all_versions(U):
    """Every Version under U's versions root, oldest first (vid order)."""
    R, name = root_of(U), os.path.basename(os.path.normpath(U))
    if not os.path.isdir(R):
        return []
    return [Version(R, v, name) for v in sorted(os.listdir(R)) if _VID_RE.match(v) and os.path.isdir(os.path.join(R, v))]


def _open_lock(p):
    """two_port.open_lock (group-writable, close-on-exec), its permission failure a Refusal naming the file and owner."""
    from exopipe.phase3.lib.serve import two_port
    try:
        return two_port.open_lock(p)
    except two_port.LockPermissionError as e:
        raise Refusal(str(e)) from None


@contextlib.contextmanager
def _lock(R):
    os.makedirs(R, exist_ok=True)
    fd = _open_lock(os.path.join(R, '.lock'))
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        fcntl.flock(fd, fcntl.LOCK_UN)
        os.close(fd)


# ---- a new version ----------------------------------------------------------------------------------------------------
def _new_vid_dir(R, stamp):
    os.makedirs(R, exist_ok=True)
    for n in range(1, 1000):
        vid = stamp if n == 1 else f'{stamp}-{n}'
        try:
            os.mkdir(os.path.join(R, vid))
        except FileExistsError:
            continue
        _holds_dir(os.path.join(R, vid))
        return vid
    raise Refusal(f'no free version name under {R} for {stamp}')


def _holds_dir(vdir):
    """vdir/holds, created group-writable (two_port.holds_dir, 0o2775) with the version: the review server's page backends
    may run as another user of the group (HOLDS)."""
    from exopipe.phase3.lib.serve import two_port
    return two_port.holds_dir(vdir)


def begin(U, note=''):
    """A new, empty, unsealed version of U: R/<vid>/<name>/ and its BUILDING.json (this process). Returns the Version."""
    _guard(U, 'a new version of')
    refuse_owed(U, 'no new version begun')
    R, name = root_of(U), os.path.basename(os.path.normpath(U))
    vid = _new_vid_dir(R, time.strftime('%Y%m%dT%H%M%SZ', time.gmtime()))
    v = Version(R, vid, name)
    os.mkdir(v.run)
    _atomic_json(v.path('BUILDING.json'), dict(me(note), format=FORMAT, name=name, version=vid, pointer=os.path.abspath(U)),
                 place=False)
    _renew_build(v)
    return v


def _renew_build(v):
    """Renew the lease of v's BUILDING.json while v is unsealed (LEASES)."""
    renew(v.path('BUILDING.json'), done=lambda: os.path.exists(v.path('VERSION.json')))


def place(U, B, note=''):
    """A new unsealed version of U whose run is the finished build directory ``B``, moved in by one rename (B must lie on the
    versions root's file system; nothing is copied). Returns the Version."""
    _guard(U, 'a new version of')
    if not os.path.isdir(B) or os.path.islink(B):
        raise Refusal(f'no build directory {B} to place as a version of {U}')
    refuse_owed(U, f'{B} not placed')
    R, name = root_of(U), os.path.basename(os.path.normpath(U))
    os.makedirs(R, exist_ok=True)
    if os.stat(B).st_dev != os.stat(R).st_dev:
        raise Refusal(f'{B} is not on the file system of the versions root {R}: a version is placed by a rename, never a copy')
    vid = _new_vid_dir(R, time.strftime('%Y%m%dT%H%M%SZ', time.gmtime()))
    v = Version(R, vid, name)
    _atomic_json(v.path('BUILDING.json'), dict(me(note), format=FORMAT, name=name, version=vid, pointer=os.path.abspath(U),
                                               placed_from=os.path.abspath(B)), place=False)
    os.rename(B, v.run)
    _renew_build(v)
    return v


def ever_served(v):
    """True when R/POINTER_LOG.jsonl records a switch to ``v`` or its adoption (the run that was served before the first
    switch), or a link names it now (a version readers may have seen). No log: no switch was ever made under R (the first switch writes it), so not served by a switch. A log that exists and
    cannot be read or parsed: Refusal (it cannot be decided)."""
    log = os.path.join(v.root, 'POINTER_LOG.jsonl')
    try:
        with open(log) as f:
            if any(v.vid in (e.get('to'), e.get('adopted')) for e in (json.loads(x) for x in f if x.strip())):
                return True
    except FileNotFoundError:
        pass
    except (OSError, ValueError) as e:
        raise Refusal(f'{log} cannot be read ({e}): whether version {v.vid} was served is not known') from None
    U = (v.builder() or {}).get('pointer') or os.path.join(os.path.dirname(v.root), v.name)
    return v.vid in _linked_vids(U, v.root)


def served_since(U, v):
    """[(Version, UTC of the switch to it)]: what U served since version ``v`` was last left, in order, from the pointer log.
    A switch that ended between the pointer's move and its line (killed; the line could not be written) is not in the log: the
    version it served is the next line's 'from', or the one U names now, and it counts from the line before. Refusal when the
    log does not say when it was left, or when one of them is no longer on disk (its labels with it)."""
    log = os.path.join(root_of(U), 'POINTER_LOG.jsonl')
    try:
        with open(log) as f:
            sw = [e for e in (json.loads(x) for x in f if x.strip()) if 'from' in e and e.get('to')]
    except (OSError, ValueError) as e:
        raise Refusal(f'{log} cannot be read ({e}): what was served since version {v.vid} is not known') from None
    now, whole = served(U), []
    for e in sw + ([{'from': now.vid, 'to': None}] if now is not None else []):
        if whole and e['from'] != whole[-1]['to']:         # (an adoption's line names no version left)
            whole.append({'from': whole[-1]['to'], 'to': e['from'] or e['to'], 'utc': whole[-1]['utc']})
        if e['to'] and whole[-1:] != [e] and not (whole and e['from'] is None and whole[-1]['to'] == e['to']):
            whole.append(e)
    sw = whole
    left = [i for i, e in enumerate(sw) if e['from'] == v.vid]
    if not left:
        raise Refusal(f'{log} records no switch from version {v.vid}: what was served since is not known')
    have = {x.vid: x for x in all_versions(U)}
    since = sw[left[-1]:]
    gone = sorted({e['to'] for e in since} - set(have))
    if gone:
        raise Refusal(f'version(s) {", ".join(gone)}, served since version {v.vid}, are no longer on disk: the labels given '
                      f'on their pages cannot be carried back')
    return [(have[e['to']], e['utc']) for e in since if e['to'] != v.vid]


def unplace(v, B, sealed=False):
    """Undo place(): the version's run moved back to the build directory ``B`` and the version removed (a switch that was
    refused leaves the build where the next attempt looks for it). A sealed version only with ``sealed`` (a seal that passed
    and a switch that then refused, or a swap killed between them) and only when it was never served (ever_served): its
    completion record is removed first, so it is never taken for complete again. Refusal otherwise, and for an existing
    ``B``."""
    _guard(v.run, 'a placed version of')
    if v.record() is not None:
        if not sealed:
            raise Refusal(f'version {v.vid} is sealed: it stays a version')
        if ever_served(v):
            raise Refusal(f'version {v.vid} was served (POINTER_LOG.jsonl or a link): it stays a version')
    if os.path.lexists(B):
        raise Refusal(f'{B} exists: version {v.vid} not moved back')
    renew_stop(v.path('BUILDING.json'))
    for f in ('VERSION.json', 'MANIFEST.tsv'):
        with contextlib.suppress(FileNotFoundError):
            os.unlink(v.path(f))
    os.rename(v.run, B)
    shutil.rmtree(v.dir)


def placed_abandoned(U, B):
    """The newest version of U placed from ``B`` whose placing process is gone and that was never served - unsealed (a swap
    killed between its place and its seal) or sealed (killed between its seal and its switch, or a switch refused after the
    seal) - or None. unplace(v, B, sealed=True) moves it back."""
    for v in reversed(all_versions(U)):
        b = v.builder() or {}
        if b.get('placed_from') == os.path.abspath(B) and not alive(b) and os.path.isdir(v.run) \
                and (v.record() is None or ((v.record() or {}).get('state') == 'sealed' and not ever_served(v))):
            return v
    return None


# ---- the manifest and the completion record ---------------------------------------------------------------------------
def walk(run, mutable=(), without=()):
    """[(kind, relative path, size, mtime_ns, link target)] of every file ('f') and link ('l') under ``run`` (links not
    followed) whose relative path matches no pattern of ``mutable`` (fnmatch), sorted by path; ``without``: names directly under
    ``run`` that are not entered at all. Refuses a path holding a tab or a newline (the manifest is tab-separated)."""
    out = []
    for d, dirs, files in os.walk(run):
        dirs.sort()
        if d == run:
            dirs[:], files = ([n for n in x if n not in without] for x in (dirs, files))
        for n in list(dirs):
            p = os.path.join(d, n)
            if os.path.islink(p):                       # a link to a directory: an entry, never walked into
                dirs.remove(n)
                files.append(n)
        for n in files:
            p = os.path.join(d, n)
            rel = os.path.relpath(p, run)
            if any(fnmatch.fnmatchcase(rel, m) for m in mutable):
                continue
            if _BAD_NAME.search(rel):
                raise Refusal(f'{p}: a tab or newline in a path - the manifest cannot record it')
            st = os.lstat(p)
            if os.path.islink(p):
                out.append(('l', rel, 0, 0, os.readlink(p)))
            else:
                out.append(('f', rel, st.st_size, st.st_mtime_ns, ''))
    out.sort(key=lambda e: e[1])
    return out


def _manifest_text(entries):
    return ''.join(f'{k}\t{rel}\t{size}\t{mt}\t{tgt}\t{sha}\n' for k, rel, size, mt, tgt, sha in entries)


def _read_manifest(path):
    out = []
    with open(path, newline='\n') as f:
        for ln in f:
            k, rel, size, mt, tgt, sha = ln.rstrip('\n').split('\t')
            out.append((k, rel, int(size), int(mt), tgt, sha))
    return out


def hash_rules():
    """The CONTENT rules of a new seal (from the serve configuration), recorded in its VERSION.json."""
    S = _S()
    large = str(S.RUN_VERSIONS_HASH_LARGE)
    if large not in ('all', 'sample'):
        raise Refusal(f'serve.RUN_VERSIONS_HASH_LARGE = {large!r}: not all or sample')
    return {'small_bytes': int(S.RUN_VERSIONS_HASH_SMALL_BYTES), 'text': [str(x).lower() for x in S.RUN_VERSIONS_HASH_TEXT],
            'binary': [str(x).lower() for x in S.RUN_VERSIONS_HASH_BINARY], 'large': large,
            'sample_fraction': float(S.RUN_VERSIONS_SAMPLE_FRACTION), 'sample_min': int(S.RUN_VERSIONS_SAMPLE_MIN)}


def is_small(rel, size, rules):
    """A file every content test re-hashes (not a binary): one of the rules' text types, or up to its small_bytes and not of
    one of its binary types."""
    low = rel.lower()
    return low.endswith(tuple(rules['text'])) or (size <= rules['small_bytes'] and not low.endswith(tuple(rules['binary'])))


def large_sample(rels, rules):
    """The stable sample of the binaries ``rels`` (relative paths): those whose path's sha256 falls in the first
    sample_fraction of its range, topped up to sample_min by the smallest path hashes (all of them when fewer). It depends
    only on the paths, so the seal and every later content test choose the same files."""
    keyed = sorted((hashlib.sha256(r.encode()).hexdigest(), r) for r in rels)
    cut = int(rules['sample_fraction'] * 16 ** 16)
    n = max(sum(1 for k, _ in keyed if int(k[:16], 16) < cut), min(rules['sample_min'], len(keyed)))
    return {r for _, r in keyed[:n]}


def sha256_file(p):
    """sha256 of the file ``p``: ordinary 1 MiB reads, never a memory map."""
    return _sha256_scan(p, ())[0]


def _sha256_scan(p, scan):
    """(sha256 of the file ``p``, the byte strings of ``scan`` it contains): the same 1 MiB reads, each searched with the end of
    the one before it (a string across two reads is found)."""
    d, found, tail = hashlib.sha256(), set(), b''
    keep = max((len(n) for n in scan), default=1) - 1
    with open(p, 'rb') as f:
        while True:
            b = f.read(1 << 20)
            if not b:
                return d.hexdigest(), found
            d.update(b)
            if scan:
                buf = tail + b
                found.update(n for n in scan if n not in found and n in buf)
                tail = buf[-keep:] if keep else b''


def _needles(paths):
    """The byte strings a scan for ``paths`` looks for: each path as given and as its realpath, longest first."""
    out = set()
    for q in paths:
        out.update(x.encode() for x in (os.path.abspath(q), os.path.realpath(q)))
    return tuple(sorted(out, key=len, reverse=True))


def served_read(rel):
    """The class of serve.SERVED_READS the run-relative path ``rel`` belongs to (the files the served pages and the two-port
    server read: queues, page JSON/CSV, HTML, the merge links), or None - always None for a log (serve.SERVED_READS_NEVER:
    a log records what its writer was given and is never served)."""
    S = _S()
    base = os.path.basename(rel)
    if any(fnmatch.fnmatchcase(base, g) for g in S.SERVED_READS_NEVER):
        return None
    for cls, globs in S.SERVED_READS.items():
        if any(fnmatch.fnmatchcase(rel, g) for g in globs):
            return cls
    return None


def links_into(run, entries, roots):
    """The relative paths of the links of ``entries`` (a manifest of ``run``) whose target resolves into one of ``roots``
    (the work directory): the target taken as written, absolute or from the link's directory (normpath); a link whose
    target leaves the run is resolved again on disk (realpath: through other links), one that stays in the run needs no
    second look - a link it passes through is an entry of its own."""
    base = os.path.realpath(run)
    rr = {os.path.abspath(r) for r in roots} | {os.path.realpath(r) for r in roots}
    under = (lambda p: any(p == r or p.startswith(r.rstrip('/') + '/') for r in rr))
    out = []
    for e in entries:
        if e[0] != 'l':
            continue
        t = os.path.normpath(e[4] if os.path.isabs(e[4]) else os.path.join(base, os.path.dirname(e[1]), e[4]))
        if under(t) or (not (t == base or t.startswith(base + '/')) and under(os.path.realpath(os.path.join(run, e[1])))):
            out.append(e[1])
    return out


def _manifest(run, mutable, rules, what, scan=(), without=()):
    """(entries with their sha256, statistics, found): the walk of ``run`` and the sha256 of every file the rules hash (CONTENT).
    Refusal when a hashed file changed (size or mtime) or vanished while it was read. ``scan`` (byte strings, _needles): found
    = the relative paths of the files of the served reads (served_read; each is a text type, read whole) holding one of them -
    the same reads, nothing read twice; every other file is not searched. ``without``: walk's."""
    t0 = time.time()
    entries = walk(run, mutable, without)
    walk_s = time.time() - t0
    files = [e for e in entries if e[0] == 'f']
    large = [e[1] for e in files if not is_small(e[1], e[2], rules)]
    todo = {e[1] for e in files if is_small(e[1], e[2], rules)}
    todo |= set(large) if rules['large'] == 'all' else large_sample(large, rules)
    out, n, nb, found, nscan = [], 0, 0, [], 0
    t1 = time.time()
    for e in entries:
        sha = ''
        if e[0] == 'f' and e[1] in todo:
            p = os.path.join(run, e[1])
            try:
                if scan and is_small(e[1], e[2], rules) and served_read(e[1]):
                    nscan += 1
                    sha, hit = _sha256_scan(p, scan)
                    if hit:
                        found.append(e[1])
                else:
                    sha = sha256_file(p)
                st = os.lstat(p)
            except FileNotFoundError:
                raise Refusal(f'{p} vanished while {what} read it - not sealed') from None
            if (st.st_size, st.st_mtime_ns) != (e[2], e[3]):
                raise Refusal(f'{p} changed while {what} read it (size or modification time) - not sealed')
            n, nb = n + 1, nb + e[2]
        out.append(tuple(e) + (sha,))
    return out, {'walk_s': round(walk_s, 1), 'hash_s': round(time.time() - t1, 1), 'n_hashed': n, 'hashed_bytes': nb,
                 'n_binaries': len(large), 'n_binaries_hashed': sum(1 for r in large if r in todo),
                 **({'n_served_reads_scanned': nscan} if scan else {})}, found


def _write_manifest(v, entries, name='MANIFEST.tsv'):
    """The manifest of ``v`` (beside its run, not in it) through a temporary file (flushed and fsynced), placed
    (core/placement.atomic: the replaced manifest's group, mode and ACL, or the directory's rule for a new one; a refusal -
    PlacementRefusal, a record.Refusal - renames nothing and removes the temporary file). A killed earlier write's temporary
    file is removed first (placement.sweep). Returns the text's sha256."""
    text = _manifest_text(entries).encode()
    mpath = v.path(name)
    placement.sweep([mpath])
    with placement.atomic(mpath) as tmp, open(tmp, 'wb') as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    return hashlib.sha256(text).hexdigest()


def seal(v, required=(), checks=(), note='', forbid=(), source_strict=False):
    """Seal version ``v``: its manifest, then its completion record, written only when the run is complete:
    - the run directory exists, is not a link, holds at least one file;
    - every path of ``required`` (absolute, or relative to the run) exists inside the run, a file non-empty;
    - every check of ``checks`` - (name, callable(run) -> (ok, detail)) - passes;
    - GATE G33 (``forbid``: paths, the run's work directory): no file the served pages or the two-port server read
      (served_read: the classes of serve.SERVED_READS - queues, page JSON/CSV, HTML, the merge links; never a log) names one
      of them, and no link resolves into one (links_into) - a served page never reads the work directory a writer step
      changes later. Logs and every other file nothing serves are left as their writers wrote them;
    - a version made by snapshot(): THE CLONE IS ITS SOURCE - every file whose size and modification time are the source
      manifest's (SOURCE_MANIFEST.tsv, read under the writer lock) has its sha256 wherever both hashed it; the files the
      publish wrote since the snapshot (another size or modification time), removed or added are counted, not compared -
      with ``source_strict`` (nothing written since the snapshot: a conversion) any of them refuses too.
    Refusal (nothing written) otherwise, and for a version already sealed. Returns the record."""
    _guard(v.run, 'the seal of')
    if v.record() is not None:
        raise Refusal(f'version {v.vid} of {v.name} is already sealed ({v.path("VERSION.json")})')
    if not os.path.isdir(v.run) or os.path.islink(v.run):
        raise Refusal(f'version {v.vid}: no run directory {v.run}')
    bad, req = [], []
    for p in required:
        a = p if os.path.isabs(p) else os.path.join(v.run, p)
        rel = os.path.relpath(a, v.run)
        req.append(rel)
        if rel.startswith('..'):
            bad.append(f'{p} lies outside the run')
        elif not os.path.exists(a):
            bad.append(f'{rel} missing')
        elif os.path.isfile(a) and os.path.getsize(a) == 0:
            bad.append(f'{rel} empty')
    if bad:
        raise Refusal(f'version {v.vid} of {v.name} is not complete - not sealed: ' + '; '.join(bad)[:800])
    results = []
    for name, fn in checks:
        ok, detail = fn(v.run)
        results.append({'name': name, 'passed': bool(ok), 'detail': str(detail)[:500]})
        if not ok:
            raise Refusal(f'version {v.vid} of {v.name}: content check {name} failed ({str(detail)[:400]}) - not sealed')
    mutable, rules = list(_S().RUN_VERSIONS_MUTABLE), hash_rules()
    entries, stats, found = _manifest(v.run, mutable, rules, 'the seal', scan=_needles(forbid))
    if not any(e[0] == 'f' for e in entries):
        raise Refusal(f'version {v.vid} of {v.name}: the run directory holds no file - not sealed')
    links = links_into(v.run, entries, forbid) if forbid else []
    if found or links:
        what = [f'{len(found)} served files name it' + (f' ({", ".join(f"{r} [{served_read(r)}]" for r in found[:3])})'
                                                         if found else ''),
                f'{len(links)} links resolve into it' + (f' ({", ".join(links[:3])})' if links else '')]
        raise Refusal(f'G33 work path: version {v.vid} of {v.name} - {"; ".join(what)} - work directory '
                      f'{", ".join(forbid)}: a served page never reads the work directory (serve.SERVED_READS) - not sealed')
    if os.path.exists(v.path(SOURCE_MANIFEST)):
        ok, detail, stats['source_check'] = _source_check(_read_manifest(v.path(SOURCE_MANIFEST)), entries, source_strict)
        if not ok:
            raise Refusal(f'version {v.vid} of {v.name}: the clone is not its source - {detail} - not sealed')
    rec = {'format': FORMAT, 'name': v.name, 'version': v.vid, 'state': 'sealed', 'sealed_utc': _utc(),
           'sealed_by': me(note), 'builder': v.builder(), 'n_files': sum(1 for e in entries if e[0] == 'f'),
           'n_links': sum(1 for e in entries if e[0] == 'l'), 'n_bytes': sum(e[2] for e in entries),
           'manifest': 'MANIFEST.tsv', 'manifest_sha256': _write_manifest(v, entries), 'mutable': mutable, 'required': req,
           'checks': results, 'hash_rules': rules, **stats}
    renew_stop(v.path('BUILDING.json'))
    _atomic_json(v.path('VERSION.json'), rec, place=True)
    return rec


def verify(v, record=None, stats=None):
    """(ok, detail): ``v`` holds a completion record of this format and name, its manifest's sha256 is the recorded one, and
    the run on disk is its manifest IN CONTENT (CONTENT): every file and link present, nothing added (the record's mutable
    paths left out), every link's target, and the sha256 re-read of every file not a binary, of the stable sample of the
    binaries and of every file whose size or mtime differs from the manifest; a file changed without a hash to compare fails.
    One walk and those reads - unless ``record`` is the record seal() returned to the caller (its walk and reads made the
    manifest): then the record on disk must equal it and the manifest match it, and the run is not read again. ``stats``
    (a dict) receives the counts and the bytes read."""
    rec = v.record()
    if rec is None:
        return False, f'version {v.vid}: no completion record {v.path("VERSION.json")} (not sealed: a build not finished)'
    if rec.get('format') != FORMAT or rec.get('name') != v.name or rec.get('version') != v.vid:
        return False, f'version {v.vid}: completion record of format {rec.get("format")}, name {rec.get("name")}, version ' \
                      f'{rec.get("version")}'
    mpath = v.path(rec.get('manifest') or 'MANIFEST.tsv')
    try:
        with open(mpath, 'rb') as f:
            text = f.read()
    except OSError as e:
        return False, f'version {v.vid}: manifest unreadable ({e})'
    if hashlib.sha256(text).hexdigest() != rec.get('manifest_sha256'):
        return False, f'version {v.vid}: manifest sha256 differs from its completion record'
    if record is not None:
        if record != rec:
            return False, f'version {v.vid}: the completion record on disk is not the one its seal returned'
        return True, (f'version {v.vid}: {rec.get("n_files")} files, {rec.get("n_bytes")} bytes, sealed {rec.get("sealed_utc")} '
                      f'by this process (its manifest walk of {rec.get("walk_s")} s and {rec.get("hashed_bytes")} bytes '
                      f'hashed; not read again)')
    rules = rec.get('hash_rules')
    if not isinstance(rules, dict):
        return False, f'version {v.vid}: its record holds no hash_rules (CONTENT) - its content cannot be tested'
    try:
        want = _read_manifest(mpath)
        have = walk(v.run, rec.get('mutable') or ())
    except (OSError, ValueError, Refusal) as e:
        return False, f'version {v.vid}: manifest or run unreadable ({e})'
    w, h = {e[1]: e for e in want}, {e[1]: e for e in have}
    missing = sorted(set(w) - set(h))
    added = sorted(set(h) - set(w))
    common = sorted(set(w) & set(h))
    links = [p for p in common if w[p][0] != h[p][0] or (w[p][0] == 'l' and w[p][4] != h[p][4])]
    files = [p for p in common if w[p][0] == 'f' and h[p][0] == 'f']
    meta = {p for p in files if w[p][2:4] != h[p][2:4]}
    small = {p for p in files if is_small(p, w[p][2], rules)}
    large = [p for p, e in w.items() if e[0] == 'f' and not is_small(p, e[2], rules)]
    sample = large_sample(large, rules) & set(files)
    todo = sorted(small | sample | meta)
    nohash = [p for p in todo if not w[p][5]]
    differ, nbytes, t0 = [], 0, time.time()
    for p in todo:
        if not w[p][5]:
            continue
        try:
            got = sha256_file(os.path.join(v.run, p))
        except OSError as e:
            return False, f'version {v.vid}: {p} unreadable ({e})'
        nbytes += h[p][2]
        if got != w[p][5]:
            differ.append(p)
    st = {'n_files': len(files), 'n_rehashed': len(todo) - len(nohash), 'bytes_read': nbytes, 'n_small': len(small),
          'n_binaries': len(large), 'n_sample': len(sample), 'n_meta_changed': len(meta), 'hash_s': round(time.time() - t0, 1)}
    if stats is not None:
        stats.update(st)
    if missing or added or links or differ or nohash:
        return False, (f'version {v.vid}: the run differs from its manifest - {len(missing)} missing (e.g. {missing[:3]}), '
                       f'{len(added)} added (e.g. {added[:3]}), {len(links)} links changed (e.g. {links[:3]}), '
                       f'{len(differ)} with other content (sha256; e.g. {differ[:3]}), {len(nohash)} changed in size or '
                       f'modification time with no sha256 to compare (e.g. {nohash[:3]})')
    return True, (f'version {v.vid}: {len(files)} files and the links as sealed {rec.get("sealed_utc")}; content re-read '
                  f'(sha256): {len(small)} files not binaries, {len(sample)} of {len(large)} binaries (the stable '
                  f'sample), {len(meta)} with a changed size or modification time (same content) - {st["n_rehashed"]} files, '
                  f'{nbytes} bytes')


def unchanged(v, record):
    """(ok, detail): version ``v`` still holds the completion record ``record`` (the one seal() returned to its caller; its
    manifest's sha256 the recorded one) and its run the manifest's files and links with their sizes, modification times and
    targets (one walk, no file read): a content check the seal ran on it may stand for the run now."""
    ok, detail = verify(v, record)
    if not ok:
        return False, detail
    want = {e[1]: tuple(e[:5]) for e in _read_manifest(v.path(record.get('manifest') or 'MANIFEST.tsv'))}
    have = {e[1]: tuple(e) for e in walk(v.run, record.get('mutable') or ())}
    diff = sorted(set(want) ^ set(have)) + sorted(p for p in set(want) & set(have) if want[p] != have[p])
    if diff:
        return False, (f'{len(diff)} files or links differ from the manifest in name, size, modification time or target (e.g. '
                       f'{diff[:3]})')
    return True, (f'the record and its manifest (sha256 {record.get("manifest_sha256", "")[:16]}) as sealed; the walk of '
                  f'{len(have)} files and links equals the manifest')


def _source_check(src, have, strict):
    """(ok, detail, counts): the manifest ``have`` of a clone against its SOURCE manifest ``src`` (seal())."""
    a, b = {e[1]: e for e in src}, {e[1]: e for e in have}
    missing, added = sorted(set(a) - set(b)), sorted(set(b) - set(a))
    both = sorted(set(a) & set(b))
    kinds = [p for p in both if a[p][0] != b[p][0] or (a[p][0] == 'l' and a[p][4] != b[p][4])]
    files = [p for p in both if a[p][0] == b[p][0] == 'f']
    written = [p for p in files if a[p][2:4] != b[p][2:4]]
    compared = [p for p in files if a[p][2:4] == b[p][2:4] and a[p][5] and b[p][5]]
    differ = [p for p in compared if a[p][5] != b[p][5]]
    counts = {'n_source': len(a), 'n_compared': len(compared), 'differ': len(differ), 'written': len(written),
              'removed': len(missing), 'added': len(added), 'links_or_kinds': len(kinds), 'strict': bool(strict)}
    bad = bool(differ) or (strict and bool(missing or added or kinds or written))
    detail = (f'{len(differ)} of {len(compared)} files with the source\'s size and modification time have other content '
              f'(sha256; e.g. {differ[:3]}); since the snapshot {len(written)} written (e.g. {written[:3]}), {len(missing)} '
              f'removed (e.g. {missing[:3]}), {len(added)} added (e.g. {added[:3]}), {len(kinds)} links or kinds changed (e.g. '
              f'{kinds[:3]})' + (' - none may differ in a conversion' if strict else ''))
    return not bad, detail, counts


# ---- the switch -------------------------------------------------------------------------------------------------------
def _link_target(U, v):
    """The pointer's link text: relative when the versions root lies beside U, else absolute."""
    d = os.path.realpath(os.path.dirname(os.path.abspath(U)))
    return os.path.relpath(v.run, d) if os.path.dirname(v.root) == d else v.run


def _has_file(d):
    """True when the directory tree ``d`` holds at least one file or link (stops at the first)."""
    for top, dirs, files in os.walk(d):
        if files or any(os.path.islink(os.path.join(top, n)) for n in dirs):
            return True
    return False


def _unadopt(v, real):
    """Undo _adopt: the adopted run moved back to ``real`` (U's directory, or the directory U links to) and the adopted
    version removed. Returns None, or the text of what could not be undone."""
    try:
        os.rename(v.run, real)
    except OSError as e:
        return (f'the legacy run could not be moved back: it is {v.run} (adopted version {v.vid}); move it back to {real} '
                f'by hand ({e})')
    with contextlib.suppress(OSError):
        os.unlink(v.path('VERSION.json'))
    with contextlib.suppress(OSError):
        os.rmdir(v.path('holds'))                      # made with the version (_holds_dir), empty: never held
    with contextlib.suppress(OSError):
        os.rmdir(v.dir)
    return None


def _adopt(U, R):
    """Move the legacy run U (a directory, or a link to one) into R as an adopted version; returns (Version, the link U was or
    None, the directory it was moved from). The caller holds R's lock and writes the pointer right after (os.replace over U:
    over the link U was, now dangling, or where the directory was); a failure before U points at the new version calls
    _unadopt. Refusal, nothing moved: not a directory, another file system, an empty run, no free version name. The record
    (state 'adopted') is written only after the rename; a failed rename removes the empty version directory and refuses, a
    failed record moves the run back and refuses."""
    name = os.path.basename(os.path.normpath(U))
    was_link = os.readlink(U) if os.path.islink(U) else None
    real = os.path.realpath(U)
    if not os.path.isdir(real):
        raise Refusal(f'{U} is neither a pointer nor a run directory - nothing switched')
    if os.stat(real).st_dev != os.stat(R).st_dev:
        raise Refusal(f'{real} is not on the file system of the versions root {R} - nothing switched')
    if not _has_file(real):
        raise Refusal(f'{real} holds no file: an empty run is not adopted as a version - nothing switched')
    stamp = time.strftime('%Y%m%dT%H%M%SZ', time.gmtime(os.stat(real).st_mtime))
    vid = None
    for n in range(1, 1000):
        cand = f'{stamp}-adopted' if n == 1 else f'{stamp}-{n}-adopted'
        try:
            os.mkdir(os.path.join(R, cand))
            _holds_dir(os.path.join(R, cand))
            vid = cand
            break
        except FileExistsError:
            continue
    if vid is None:
        raise Refusal(f'no free version name under {R} for {stamp}-adopted (999 taken) - nothing switched')
    v = Version(R, vid, name)
    try:
        os.rename(real, v.run)                         # U itself is left for the caller's os.replace
    except OSError as e:
        with contextlib.suppress(OSError):
            os.rmdir(v.path('holds'))                  # made with the version (_holds_dir), empty: never held
        with contextlib.suppress(OSError):
            os.rmdir(v.dir)
        raise Refusal(f'{real} could not be moved into {v.run} ({e}) - nothing switched, {U} unchanged') from None
    try:
        _atomic_json(v.path('VERSION.json'), {'format': FORMAT, 'name': name, 'version': vid, 'state': 'adopted',
                                              'adopted_utc': _utc(), 'adopted_by': me(), 'adopted_from': real,
                                              'pointer_was_link': was_link, 'manifest': None}, place=True)
    except BaseException as e:
        undo = _unadopt(v, real)
        if not isinstance(e, Exception):               # an interrupt stays an interrupt; what was not undone is printed
            if undo:
                print(f'versions: {undo}', file=sys.stderr, flush=True)
            raise
        raise Refusal(f'the adoption record of {v.vid} could not be written ({e}) - '
                      + (undo or f'the run moved back to {real}, nothing switched')) from None
    return v, was_link, real


def seal_adopted(v, note=''):
    """Give the adopted version ``v`` its manifest: a walk of its run and the sha256 of its files (CONTENT), MANIFEST.tsv,
    then its record rewritten (atomically) as state 'sealed' with the adoption kept (adopted_utc, adopted_by, adopted_from,
    pointer_was_link). Afterwards verify() and switch() treat it as any sealed version. The adoption required a run holding a
    file; one holding only review state (the mutable paths) gets an empty manifest. Refusal for a version not in state
    'adopted'. Returns the record."""
    _guard(v.run, 'the seal of')
    old = v.record() or {}
    if old.get('state') != 'adopted' or old.get('version') != v.vid:
        raise Refusal(f'version {v.vid}: state {old.get("state")!r}, not adopted - not sealed as adopted')
    mutable, rules = list(_S().RUN_VERSIONS_MUTABLE), hash_rules()
    entries, stats, _ = _manifest(v.run, mutable, rules, 'the seal of the adopted run')
    rec = {k: old[k] for k in ('adopted_utc', 'adopted_by', 'adopted_from', 'pointer_was_link') if k in old}
    rec.update({'format': FORMAT, 'name': v.name, 'version': v.vid, 'state': 'sealed', 'adopted': True, 'sealed_utc': _utc(),
                'sealed_by': me(note), 'builder': None, 'n_files': sum(1 for e in entries if e[0] == 'f'),
                'n_links': sum(1 for e in entries if e[0] == 'l'), 'n_bytes': sum(e[2] for e in entries),
                'manifest': 'MANIFEST.tsv', 'manifest_sha256': _write_manifest(v, entries), 'mutable': mutable,
                'required': [], 'checks': [], 'hash_rules': rules, **stats})
    _atomic_json(v.path('VERSION.json'), rec, place=True)
    return rec


def switch(U, v, note='', record=None, to_work=False, owe=None):
    """Point U at version ``v`` atomically: verify(v, record) (a refusal switches nothing; ``record``: the record seal()
    returned to this caller, whose walk stands for the switch's), then a new link under a temporary name renamed over U. The
    first switch of a legacy run adopts it first (see ADOPTION; the caller then calls seal_adopted, outside the lock) - or,
    with ``to_work`` (CONVERSION, WORK), moves it to U's work directory instead (``v`` is then its clone). ``owe`` (OWED
    CATCH-UP: what the catch-up after this switch needs - design_b, marks, journals, note; from_run when it is not the run U
    names) is recorded as owed just before the pointer moves and removed when it did not move; the caller removes it with
    settled() when its catch-up has ended. Returns {'previous': Version or None, 'current': Version, 'adopted': Version or
    None, 'verify': detail, 'converted': the work directory or None, 'owed': the owed record or None}. Refusal when ``v`` is
    not a version of U's root."""
    _guard(U, 'the pointer')
    name = os.path.basename(os.path.normpath(U))
    if v.name != name:
        raise Refusal(f'version {v.run} is not a version of {U}')
    with _lock(v.root):
        if os.path.realpath(root_of(U)) != os.path.realpath(v.root):
            raise Refusal(f'version {v.run} is not under the versions root of {U} ({root_of(U)})')
        refuse_owed(U, 'not switched')
        ok, detail = verify(v, record)
        if not ok:
            raise Refusal(f'not switched: {detail} - {U} still names {os.path.realpath(U) if os.path.lexists(U) else "nothing"}')
        prev, adopted = served(U), None
        if prev is not None and prev.vid == v.vid:
            raise Refusal(f'{U} already names version {v.vid}')
        converted = owed = None
        if prev is None and os.path.lexists(U):
            if to_work:                                # CONVERSION: the legacy run becomes U's work directory
                real = converted = _to_work(U, v.root)
            else:
                adopted, _, real = _adopt(U, v.root)
                prev = adopted
        tmp = os.path.join(os.path.dirname(os.path.abspath(U)), f'.{name}.pointer.{os.getpid()}')
        try:
            if os.path.lexists(tmp):
                os.unlink(tmp)
            os.symlink(_link_target(U, v), tmp)
            old = (owe or {}).get('from_run') or (work_path(U) if converted else prev.run if prev else None)
            if owe is not None and old:
                owe_catchup(U, dict(owe, from_version=prev.vid if prev else None, from_run=old, to_version=v.vid, begun=True,
                                    error='begun by the switch; its end is not recorded'))
                owed = owed_catchup(U)
            os.replace(tmp, U)
        except BaseException as e:                     # U does not point at v: an adopted run goes back where it was
            with contextlib.suppress(OSError):
                os.unlink(tmp)
            now = served(U)
            if now is not None and now.vid == v.vid:   # an interrupt after the rename: U names v, the catch-up stays owed
                raise
            with contextlib.suppress(OSError, Refusal):  # (one left behind goes with the next drop_unmoved)
                _drop_unmoved(U)
            undo = _unadopt(adopted, real) if adopted is not None else (_unwork(U, v.root, real) if converted else None)
            if not isinstance(e, Exception):           # an interrupt stays an interrupt; what was not undone is printed
                if undo:
                    print(f'versions: {undo}', file=sys.stderr, flush=True)
                raise
            if undo is not None or not isinstance(e, Refusal):
                raise Refusal(f'not switched: the pointer could not be written ({e})'
                              + (f' - AND {undo}' if undo else f' - {U} unchanged')) from e
            raise
        _append_jsonl(os.path.join(v.root, 'POINTER_LOG.jsonl'),
                      {'utc': _utc(), 'pointer': os.path.abspath(U), 'from': prev.vid if prev else None, 'to': v.vid,
                       'adopted': adopted.vid if adopted else None, 'by': me(note),
                       **({'converted_from': converted, 'work': work_path(U)} if converted else {})})
    return {'previous': prev, 'current': v, 'adopted': adopted, 'verify': detail,
            'converted': work_path(U) if converted else None, 'owed': owed}


def _write_pointer(U, v):
    """U made a link to version ``v``: a new link under a temporary name beside U, renamed over U (one atomic rename);
    the temporary link removed when that fails."""
    tmp = os.path.join(os.path.dirname(os.path.abspath(U)), f'.{v.name}.pointer.{os.getpid()}')
    try:
        if os.path.lexists(tmp):
            os.unlink(tmp)
        os.symlink(_link_target(U, v), tmp)
        os.replace(tmp, U)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(tmp)
        raise


def adopt(U, note=''):
    """THE ADOPTION ALONE: the legacy run U (a directory, or a link to one) moved into its versions root as its adopted
    version (ADOPTION, _adopt) and U pointed at THAT version - the run's content unchanged, now at a fixed path
    (R/<vid>-adopted/<name>) that no later switch of U moves. The sub-LST serve adopts this way before its first switch
    when a registered page is pinned to the adopted version (lib/serve/sublst_build.repoint_stage): that page is
    re-registered at the fixed path while U and the fixed path still name the same files, and only then is U switched.
    The caller holds the journal locks of U's journals (journal_locks) and calls seal_adopted afterwards, outside the
    lock. A failure before U points at the adopted version moves the run back (U as before). Refusal when U is already a
    pointer or not a run directory (nothing moved). Returns the adopted Version."""
    _guard(U, 'the pointer')
    R = root_of(U)
    with _lock(R):
        refuse_owed(U, 'not adopted')
        if served(U) is not None:
            raise Refusal(f'{U} is already a pointer (to {os.readlink(U)}) - nothing adopted')
        if not os.path.lexists(U):
            raise Refusal(f'{U} does not exist - nothing adopted')
        a, _, real = _adopt(U, R)
        try:
            _write_pointer(U, a)
        except BaseException as e:
            undo = _unadopt(a, real)
            if not isinstance(e, Exception):
                if undo:
                    print(f'versions: {undo}', file=sys.stderr, flush=True)
                raise
            raise Refusal(f'not adopted: the pointer could not be written ({e})'
                          + (f' - AND {undo}' if undo else f' - {U} unchanged')) from e
        _append_jsonl(os.path.join(R, 'POINTER_LOG.jsonl'),
                      {'utc': _utc(), 'pointer': os.path.abspath(U), 'from': None, 'to': a.vid, 'adopted': a.vid,
                       'by': me(note)})
    return a


def adopted_run(U):
    """The run directory of U's adopted legacy version (R/<vid>-adopted/<name>, ADOPTION) when U is a pointer; U itself
    when U is not a pointer (the legacy run before its adoption: the same files); None when U is a pointer and has no
    adopted version, or more than one (it cannot be told which)."""
    if served(U) is None:
        return U
    ad = [v for v in all_versions(U) if _is_adopted(v)]
    return ad[0].run if len(ad) == 1 else None


def publish(U, v, required=(), checks=(), note='', switch_guard=None):
    """seal(v) then switch(U, v, record): the version complete, then served (one walk: the seal's); an adopted legacy run
    then gets its manifest (seal_adopted; the switch is done by then, so a refusal of that seal is returned as
    'adopted_error' - the version stays 'adopted', kept by retention - not raised). ``switch_guard``: a context-manager
    factory entered after the seal and held around the switch alone (the caller's last check of what the version
    stands on; an exception it raises switches nothing). Returns switch()'s dict with the record (and 'adopted_record'
    or 'adopted_error') added."""
    rec = seal(v, required=required, checks=checks, note=note)
    with (switch_guard() if switch_guard else contextlib.nullcontext()):
        out = switch(U, v, note=note, record=rec)
    out['record'] = rec
    if out['adopted'] is not None:
        try:
            out['adopted_record'] = seal_adopted(out['adopted'], note=note)
        except (Refusal, OSError) as e:
            out['adopted_record'], out['adopted_error'] = None, str(e)
    return out


# ---- the work directory and its writers (WORK) ------------------------------------------------------------------------
WORK = 'work'                      # R/work/<name>: the work directory of a run whose steps write it over many invocations
_WRITER = {}                       # versions root -> descriptor of the writer lock this writer process holds SHARED until it ends
_EXCL = {}                         # versions root -> descriptor of the writer lock a snapshot or conversion holds EXCLUSIVE


def work_path(U):
    """R/<WORK>/<name>, the work directory of U (whether or not it exists)."""
    return os.path.join(root_of(U), WORK, os.path.basename(os.path.normpath(U)))


def work_root(path):
    """The versions root R when ``path`` is the work directory R/<WORK>/<name> of a run (R = <dir>/<name><suffix>, an existing
    directory), by its own path or by its real path (a link to the work directory under any name takes the run's writer
    lock too: review of #278 round 4, S1), else None."""
    for p in (os.path.normpath(os.path.abspath(path)), os.path.realpath(path)):
        d, name = os.path.split(p)
        R = os.path.dirname(d)
        if os.path.basename(d) == WORK and os.path.basename(R) == name + _suffix() and os.path.isdir(R):
            return R
    return None


def writer_lock_file(R):
    """THE WRITER LOCK of the run whose versions root is R: <dir of R>/.<name><suffix>.writer.lock, BESIDE R, never in it - the
    same file before a conversion makes R and after it, so the writer steps of the legacy run and of its work directory, the
    conversion and every snapshot lock one file. A writer step holds it SHARED until it ends (writer steps never exclude one
    another, as before); a snapshot or a conversion holds it EXCLUSIVE for its block (no writer step writes the run while it is
    read, cloned or moved)."""
    R = os.path.realpath(R)
    return os.path.join(os.path.dirname(R), '.' + os.path.basename(R) + '.writer.lock')


def _flock_wait(fd, mode, path, what):
    """flock ``fd`` (LOCK_SH or LOCK_EX), waiting at most serve.WRITER_LOCK_WAIT_S and saying so when it has to wait; then
    GATE G32 (Refusal; the caller closes ``fd``)."""
    try:
        fcntl.flock(fd, mode | fcntl.LOCK_NB)
        return
    except BlockingIOError:
        pass
    wait = float(_S().WRITER_LOCK_WAIT_S)
    holder = 'a snapshot or a conversion' if mode == fcntl.LOCK_SH else 'a writer step'
    print(f'versions: {what} waits up to {wait:.0f} s for the writer lock {path} ({holder} holds it)', file=sys.stderr,
          flush=True)
    end = time.time() + wait
    while True:
        try:
            fcntl.flock(fd, mode | fcntl.LOCK_NB)
            return
        except BlockingIOError:
            left = end - time.time()
            if left <= 0:
                raise Refusal(f'G32 writer lock: {what} waited {wait:g} s (serve.WRITER_LOCK_WAIT_S) for the writer lock '
                              f'{path}, which {holder} still holds - nothing written') from None
            time.sleep(min(0.5, left))


def _lock_place(path):
    """REFUSES the writer lock file ``path`` when its directory lies inside a versions root but outside its work
    directory (sealed_out): no writer lock is ever made inside a version (review of #278 round 4, S1: a sealed version's
    path given as a writer's --out made one in <R>/<vid>/ before cli's check of the --out refused it)."""
    why = sealed_out(os.path.dirname(path))
    if why:
        raise Refusal(f'the writer lock {path} would be made inside a version ({why}) - no lock made, nothing written')


def hold_writer(R):
    """A WRITER STEP's lock of the run whose versions root is R: its writer lock (writer_lock_file) SHARED, taken once and kept
    until this process ends; G32 after serve.WRITER_LOCK_WAIT_S. Close-on-exec (two_port.open_lock): the step's child processes
    write while the step waits for them; none inherits it. Returns the lock file. Refusal for a lock inside a version
    (_lock_place)."""
    R = os.path.realpath(R)
    path = writer_lock_file(R)
    if R not in _WRITER:
        _lock_place(path)
        fd = _open_lock(path)
        try:
            _flock_wait(fd, fcntl.LOCK_SH, path, f'the writer step pid {os.getpid()}')
        except BaseException:
            os.close(fd)
            raise
        _WRITER[R] = fd
    return path


@contextlib.contextmanager
def writer_lock(U, what=None):
    """U's writer lock EXCLUSIVE for the block (a snapshot, a conversion): it waits for the writer steps to end (G32 after
    serve.WRITER_LOCK_WAIT_S) and none starts meanwhile. Nested in this process: the outer block's. Refusal in a process that
    holds the lock shared (a writer step does not also snapshot its own run)."""
    R = os.path.realpath(root_of(U))
    if R in _EXCL:
        yield
        return
    if R in _WRITER:
        raise Refusal(f'this process is a writer step of {U} (it holds its writer lock shared): it does not also snapshot or '
                      f'convert the run')
    path = writer_lock_file(R)
    _lock_place(path)
    fd = _open_lock(path)
    try:
        _flock_wait(fd, fcntl.LOCK_EX, path, what or f'the snapshot of {U}')
    except BaseException:
        os.close(fd)
        raise
    _EXCL[R] = fd
    try:
        yield
    finally:
        del _EXCL[R]
        with contextlib.suppress(OSError):
            fcntl.flock(fd, fcntl.LOCK_UN)
        os.close(fd)


def writable(U, lock=True):
    """THE DIRECTORY A WRITER OF RUN U WRITES, and reads its own products from (WORK): when U is a pointer, its work directory
    (Refusal when it has none: a run its builder places - Run_SLSTB, the per-LST runs - is never written in place); else U
    itself (a legacy run, written in place as before; serve --tier deep --stages convert makes the deep run a versioned one).
    With ``lock`` the writer lock is taken SHARED first and kept until this process ends (hold_writer: the same file before and
    after a conversion), and U is resolved after it: a writer step that waited for a conversion writes the work directory the
    conversion made, never the version U names now. Another path to a run of the deep served-run root (root_entry) is
    resolved, and locked, as the root's entry."""
    U = root_entry(U) or U                             # S1: one run, one writer lock, whatever path names it

    def no_work():
        if is_pointer(U) and not os.path.isdir(work_path(U)):
            raise Refusal(f'{U} is a versioned run without a work directory {work_path(U)}: its versions are placed whole by '
                          f'its builder and never written in place - nothing written')
    no_work()                                          # before any lock
    if lock:
        hold_writer(work_root(U) or root_of(U))
        no_work()
    return work_path(U) if is_pointer(U) else os.path.abspath(U)


def reads(U):
    """The directory a step that writes run U reads U's own earlier products from: writable(U) without its lock."""
    return writable(U, lock=False)


def _deep_root():
    """paths[serve.RUN_ROOT_KEY['deep']], the deep served-run root (None when the configuration names none)."""
    from exopipe.phase3.config import CFG
    key = (_S().RUN_ROOT_KEY or {}).get('deep')
    return getattr(CFG.paths, key, None) if key else None


def root_entry(out):
    """THE ENTRY OF THE DEEP SERVED-RUN ROOT that ``out`` is another path to, else None (review of #278 round 4, S1): an
    entry <root>/<name> of paths[serve.RUN_ROOT_KEY['deep']] whose real path is ``out``'s - never a pointer (its real
    path is a sealed version, never written: a path into it stays refused by sealed_out) nor a versions root: another
    link to the run under any name (as deep_current -> the root's run) or the directory a root entry links to (Run_P3S5
    -> /fast/gh/main/phase3/Run_P3S5). A writer of ``out`` is resolved, and locked, as that entry (writable, writer_out,
    writer_lock_of): the writer lock is named after the run's name (writer_lock_file), so a second name took a lock of
    its own that no snapshot's or conversion's exclusive lock held off. An entry is its own (None).
    TWO ENTRIES OF THE ROOT WITH ONE REAL PATH (a link in the root to another entry, or two links to one directory;
    review of #278, NIT 1: a path directly in the root was never resolved, so such a link took a lock of its own): the
    entry that is a directory is the run's; a link among them as the path, or a path to them when none of them is a
    directory, is REFUSED (Refusal) - one run, one writer lock, never a lock under a second name."""
    root = _deep_root()
    if not root:
        return None
    real = os.path.realpath(out)
    try:
        names = sorted(os.listdir(root))
    except OSError:
        return None
    me = os.path.abspath(out)
    in_root = os.path.realpath(os.path.dirname(me)) == os.path.realpath(root)
    mine = os.path.basename(os.path.normpath(me)) if in_root else None      # the name of a path directly in the root
    same = [n for n in names if not n.endswith(_suffix()) and os.path.realpath(os.path.join(root, n)) == real
            and not is_pointer(os.path.join(root, n))]
    if len(same) > 1:
        dirs = [n for n in same if not os.path.islink(os.path.join(root, n))]
        if len(dirs) != 1 or (mine in same and mine != dirs[0]):
            raise Refusal(f'{out}: the entries {", ".join(same)} of the deep served-run root {root} name one run (real '
                          f'path {real}) - '
                          + (f'{mine} is a link to it, not the run\'s own entry {dirs[0]}' if len(dirs) == 1 else
                             'none of them is the run\'s own directory')
                          + ': a writer would take a writer lock under a second name - remove the extra link; nothing '
                            'written')
        same = dirs
    if not same or mine == same[0]:
        return None
    return os.path.join(root, same[0])


def convertible(out):
    """True when ``out`` is a run that is, or may become, a versioned run with a work directory: one whose versions root or
    writer lock file exists, or a run of the deep served-run root (paths[serve.RUN_ROOT_KEY['deep']]: the runs serve
    --tier deep converts) by ANY path to it - a run directly in the root, or another path to a root entry that is not a
    pointer (root_entry: the directory a run of the root links to, as Run_P3S5 -> /fast/gh/main/phase3/Run_P3S5, or
    another link to it under any name; review of #278, R3-1: a second path to a served run passed). A path into a sealed
    version is not, though its real path is a pointer entry's (review of #278 round 4, S1: a sealed sub-LST version
    .../Run_SLST02B.versions/<vid>/Run_SLST02B was, and cli made its writer lock inside the version). Its writer steps
    take its writer lock whether or not it is converted yet. A path whose name ends in the versions suffix (a versions
    root, or a path that would be one) is not (review of #278, NIT 2: <root>/<run><suffix> was convertible, being
    directly in the deep root, and cli took a writer lock beside it before the sealed check refused it)."""
    if os.path.basename(os.path.normpath(os.path.abspath(out))).endswith(_suffix()):
        return False
    entry = root_entry(out)                 # first: a second name of one run of the root refuses here too (NIT 1)
    R = root_of(out)
    if os.path.isdir(R) or os.path.exists(writer_lock_file(R)):
        return True
    root = _deep_root()
    if not root:
        return False
    if os.path.realpath(os.path.dirname(os.path.abspath(out))) == os.path.realpath(root):
        return True
    return entry is not None


def writer_lock_of(out):
    """The writer lock file (writer_lock_file) a writer step with the output directory ``out`` takes (writer_out), else None.
    The injected-run guard allows that one file (cli, core/injected.begin): it lies beside the run, outside its --out.
    Another path to a run of the root: the root entry's (root_entry)."""
    out = root_entry(out) or out
    if is_pointer(out) or work_root(out) or convertible(out):
        return writer_lock_file(work_root(out) or root_of(out))
    return None


def sealed_out(out):
    """The words why ``out`` is never a writer's output directory: its real path lies inside a versions root R (a
    directory <dir>/<name><suffix>) but outside R's work directory R/<WORK>/<name> - in a version (sealed, or being
    built by its builder) or among the root's own files. None for every other directory (a work directory, and any
    directory outside a versions root). cli.main refuses such an --out before the run is made and writes no run
    summary there."""
    real = os.path.realpath(out)
    sfx = _suffix()
    p = real
    while True:
        b = os.path.basename(p)
        if b.endswith(sfx) and len(b) > len(sfx) and os.path.isdir(p):
            w = os.path.realpath(os.path.join(p, WORK, b[:-len(sfx)]))
            if real != w and not real.startswith(w + os.sep):
                return (f'{out} (real path {real}) lies inside the versions root {p} but outside its work '
                        f'directory {w}: a version is never written in place - a writer writes the work directory only')
        q = os.path.dirname(p)
        if q == p:
            return None
        p = q


def writer_out(out, lock=True):
    """A writer step's output directory (cli.main, before its record is made): a versioned run's pointer is written through
    its work directory (Refusal for a pointer without one); a work directory given as the output, and a run that may be
    converted (convertible), take the writer lock (writable); any other directory is returned unchanged. ``lock`` False (a dry
    run, and cli's resolution before its guards): the directory only. Another path to a run of the deep served-run root
    is convertible and resolved by writable as the root's entry (root_entry): every guard of cli checks, and the step
    writes, that entry."""
    if is_pointer(out) or work_root(out) or convertible(out):
        return writable(out, lock=lock)
    return out


def _probe_reflink(d):
    """True when the file system of directory ``d`` makes copy-on-write clones (cp --reflink=always of a probe file)."""
    a = os.path.join(d, f'.reflink_probe_{os.getpid()}')
    b = a + '.clone'
    try:
        with open(a, 'wb') as f:
            f.write(b'\0' * 4096)
        r = subprocess.run(['cp', '--reflink=always', a, b], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        return r.returncode == 0
    finally:
        for p in (a, b):
            with contextlib.suppress(OSError):
                os.unlink(p)


def clone(src, dst, without=()):
    """Copy the run directory ``src`` into the empty directory ``dst``: a COPY-ON-WRITE CLONE (cp -a --reflink=always: each
    file its own inode sharing src's data blocks until one of them is written, so a later write to either never reaches the
    other; no data is copied) where the file system makes them; elsewhere a full copy (cp -a) only of a run of at most
    serve.RUN_VERSIONS_COPY_MAX_BYTES, else Refusal (nothing copied: a large run is never duplicated in full). Modes,
    modification times and hard links within the run are kept. ``without``: names directly under ``src`` that are left out.
    Returns {'method', 'seconds', 'bytes' (a full copy)}."""
    if not os.path.isdir(src) or os.listdir(dst):
        raise Refusal(f'clone {src} -> {dst}: no source directory, or the destination is not empty')
    t0, out = time.time(), {}
    what = [src.rstrip('/') + '/.']
    if set(without) & set(os.listdir(src)):
        what = ['--'] + [os.path.join(src, n) for n in sorted(os.listdir(src)) if n not in without]
    if _probe_reflink(dst):
        cmd = ['cp', '-a', '--reflink=always'] + what + [dst.rstrip('/') + '/']
        out['method'] = 'reflink'
    else:
        cap = int(_S().RUN_VERSIONS_COPY_MAX_BYTES)
        n = sum(e[2] for e in walk(src, without=without) if e[0] == 'f')
        if n > cap:
            raise Refusal(f'{dst} is on a file system without copy-on-write clones and {src} holds {n} bytes, over '
                          f'serve.RUN_VERSIONS_COPY_MAX_BYTES ({cap} bytes): it is not copied in full - nothing cloned')
        cmd = ['cp', '-a'] + what + [dst.rstrip('/') + '/']
        out.update(method='copy', bytes=n)
    r = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, universal_newlines=True)
    if r.returncode != 0:
        raise Refusal(f'clone {src} -> {dst} failed ({" ".join(cmd[:3])}, rc {r.returncode}): {r.stdout[-400:]}')
    out['seconds'] = round(time.time() - t0, 1)
    return out


def same_content(src, run, exclude=(), stats=None):
    """(ok, detail): ``run`` holds exactly the files and links of ``src`` (relative paths matching a pattern of ``exclude``
    left out on both sides, and the mutable review state of RUN_VERSIONS_MUTABLE), every link with src's target, every file
    with src's size, and the same sha256 in both for every file the content rules re-hash (CONTENT): every file not a
    binary and the stable sample of the binaries. Reads both. ``stats`` receives the counts and the bytes read."""
    rules = hash_rules()
    skip = tuple(exclude) + tuple(_S().RUN_VERSIONS_MUTABLE)
    a, b = {e[1]: e for e in walk(src, skip)}, {e[1]: e for e in walk(run, skip)}
    missing, added = sorted(set(a) - set(b)), sorted(set(b) - set(a))
    both = sorted(set(a) & set(b))
    kinds = [p for p in both if a[p][0] != b[p][0] or (a[p][0] == 'l' and a[p][4] != b[p][4])]
    files = [p for p in both if a[p][0] == b[p][0] == 'f']
    sizes = [p for p in files if a[p][2] != b[p][2]]
    small = {p for p in files if is_small(p, a[p][2], rules)}
    sample = large_sample([p for p in files if p not in small], rules)
    differ, nbytes = [], 0
    for p in sorted((small | sample) - set(sizes)):
        if sha256_file(os.path.join(src, p)) != sha256_file(os.path.join(run, p)):
            differ.append(p)
        nbytes += 2 * a[p][2]
    st = {'n_files': len(files), 'n_small': len(small), 'n_sample': len(sample), 'n_binaries': len(files) - len(small),
          'bytes_read': nbytes}
    if stats is not None:
        stats.update(st)
    if missing or added or kinds or sizes or differ:
        return False, (f'{run} is not {src}: {len(missing)} missing (e.g. {missing[:3]}), {len(added)} added (e.g. '
                       f'{added[:3]}), {len(kinds)} links or kinds differ (e.g. {kinds[:3]}), {len(sizes)} sizes differ (e.g. '
                       f'{sizes[:3]}), {len(differ)} with other content (sha256; e.g. {differ[:3]})')
    return True, (f'{run} holds the {len(files)} files and the links of {src}; sha256 equal for {len(small)} files not '
                  f'binaries and the stable sample of {len(sample)} of {len(files) - len(small)} binaries ({nbytes} bytes '
                  f'read)')


SOURCE_MANIFEST = 'SOURCE_MANIFEST.tsv'      # R/<vid>/: the manifest of a snapshot's source, read under the writer lock


def add_failure(e, text):
    """Add ``text`` to the message of the exception ``e`` (re-raised by the caller: the original failure is never masked)."""
    if isinstance(e, OSError) and e.strerror is not None:     # OSError's text is errno + strerror, not its args
        e.strerror = f'{e.strerror}{text}'
    elif e.args and isinstance(e.args[0], str):
        e.args = (e.args[0] + text,) + tuple(e.args[1:])
    else:
        e.args = (f'{e}{text}',)


def snapshot(U, src, note='', without=()):
    """A new unsealed version of U whose run is a clone of ``src`` (U's work directory, or the legacy run being converted).
    Under U's writer lock EXCLUSIVE (writer_lock: no writer step writes ``src`` meanwhile): ONE read of ``src`` - its manifest
    (CONTENT: the walk and the sha256 of every file the rules hash) - and the clone; then the lock is released. That manifest
    is the version's SOURCE_MANIFEST.tsv, and the version's seal tests the clone against it (seal(): the clone is its source),
    so ``src`` is read once, under the lock, and the clone once, by the seal. The clone is never rewritten: a log or another
    file nothing serves keeps what its writer wrote (the work directory's path included; the coordinator, PR 170), and the
    seal's G33 refuses a version in which what the pages read names it (SERVED_READS). ``without``: names directly under ``src``
    that are neither read nor cloned (the per-hour nights' own directories: work no page reads, more of it every night).
    Returns (Version, {'clone', 'source': the read's statistics, 'lock_wait_s', 'lock_s'}). Any failure discards the version;
    a discard that fails too is added to the failure's text (add_failure), never in its place."""
    v = begin(U, note)
    try:
        t0 = time.time()
        with writer_lock(U):
            t1 = time.time()
            entries, st, _ = _manifest(src, list(_S().RUN_VERSIONS_MUTABLE), hash_rules(), 'the snapshot', without=without)
            info = {'clone': clone(src, v.run, without)}
            t2 = time.time()
        info.update(source=st, lock_wait_s=round(t1 - t0, 1), lock_s=round(t2 - t1, 1))
        _write_manifest(v, entries, SOURCE_MANIFEST)
    except BaseException as e:
        try:
            discard(v, note=f'{note}: the snapshot failed')
        except Exception as e2:                        # noqa: BLE001 - added to the failure, which is raised
            add_failure(e, f' - AND version {v.vid} could not be discarded ({e2}): retention retires it')
        raise
    return v, info


def discard(v, note=''):
    """Remove a version that was never served - a snapshot or placement whose build refused: unsealed, or sealed and never
    switched to (ever_served). It is renamed out of R's names first (R/.retiring_<vid>), then deleted, and logged in
    R/RETIRE_LOG.jsonl. Refusal for a version that was served."""
    _guard(v.run, 'a version of')
    if v.record() is not None and ever_served(v):
        raise Refusal(f'version {v.vid} was served (POINTER_LOG.jsonl or a link): it stays a version')
    renew_stop(v.path('BUILDING.json'))
    gone = os.path.join(v.root, f'.retiring_{v.vid}')
    log, who = os.path.join(v.root, 'RETIRE_LOG.jsonl'), me(note)
    _append_jsonl(log, {'utc': _utc(), 'event': 'retiring', 'version': v.vid, 'discarded': True, 'by': who})
    os.rename(v.dir, gone)
    _rmtree_racing(gone)
    _append_jsonl(log, {'utc': _utc(), 'event': 'retired', 'version': v.vid, 'discarded': True, 'by': who})


def _to_work(U, R):
    """CONVERSION (switch with to_work): move the legacy run U (a directory, or a link to one) to its work directory
    R/<WORK>/<name>; returns the directory it was moved from. The caller holds R's lock and writes the pointer right after;
    _unwork undoes it. Refusal, nothing moved: not a directory, another file system, a work directory already there."""
    real = os.path.realpath(U)
    W = os.path.join(R, WORK, os.path.basename(os.path.normpath(U)))
    if not os.path.isdir(real):
        raise Refusal(f'{U} is neither a pointer nor a run directory - nothing switched')
    if os.path.lexists(W):
        raise Refusal(f'{W} exists already: {U} is not converted twice - nothing switched')
    os.makedirs(os.path.dirname(W), exist_ok=True)
    if os.stat(real).st_dev != os.stat(os.path.dirname(W)).st_dev:
        raise Refusal(f'{real} is not on the file system of the versions root {R} - nothing switched')
    try:
        os.rename(real, W)
    except OSError as e:
        raise Refusal(f'{real} could not be moved to {W} ({e}) - nothing switched, {U} unchanged') from None
    return real


def _unwork(U, R, real):
    """Undo _to_work: the work directory moved back to ``real``. Returns None, or the text of what could not be undone."""
    W = os.path.join(R, WORK, os.path.basename(os.path.normpath(U)))
    try:
        os.rename(W, real)
    except OSError as e:
        return f'the legacy run could not be moved back: it is {W}; move it back to {real} by hand ({e})'
    return None


def unshare_mutable(run):
    """Give every file of ``run`` matching serve.RUN_VERSIONS_MUTABLE (the review state appended in place while a version is
    served) its own inode when it is hard-linked (a placement's --link-dest): an append to it then never reaches another
    version. Each copy is placed (core/placement.atomic, tag 'unshare'): it ends with the product's own group, mode and ACL
    (those of the file it replaces), never what copy2 or the writer's group would give it; a refusal leaves the shared file in
    place and no temporary file. Returns the relative paths copied."""
    pats, out = tuple(_S().RUN_VERSIONS_MUTABLE), []
    for dp, _dn, fns in os.walk(run):
        for fn in fns:
            p = os.path.join(dp, fn)
            rel = os.path.relpath(p, run)
            if not any(fnmatch.fnmatchcase(rel, m) for m in pats) or os.path.islink(p) or os.lstat(p).st_nlink < 2:
                continue
            with placement.atomic(p, tag='unshare') as tmp:
                shutil.copy2(p, tmp)
            out.append(rel)
    return sorted(out)


def stamp(U):
    """What U is now, for a reader that reads U by its name over a while (a script given the path) and must know afterwards
    that it read one version: (link target or 'dir', inode, change time in ns) of U itself (lstat); every switch writes a new
    link (a new inode), so any switch in between - also away and back - changes it. None when U does not exist. A directory
    (a legacy run): ('dir', inode, None) - its change time moves whenever an entry is made in it (a log), which is no switch;
    its adoption (a link in its place) changes the stamp."""
    try:
        st = os.lstat(U)
    except FileNotFoundError:
        return None
    if not os.path.islink(U):
        return ('dir', st.st_ino, None)
    return (os.readlink(U), st.st_ino, st.st_ctime_ns)


@contextlib.contextmanager
def pinned(Us, note='', read_only=False):
    """Hold the version each run of ``Us`` names (hold) for the block: yields {U: (run directory held, stamp)}. The stamp is
    taken after the hold and must name the held run (else the hold is taken again; Refusal after three tries: U is being
    switched without pause). With moved() the caller learns afterwards whether any U was switched in the block - a reader
    that read U by its name then read more than one version.
    ``read_only`` (a parity run, which writes nothing outside its own roots, core/guard.py): no hold is written, the run
    directory and the stamp alone. retire() never deletes the version a run names, so a U that moved() does not list was
    whole for the block; the caller must refuse when it lists one."""
    with contextlib.ExitStack() as st:
        out = {}
        if read_only:
            for U in Us:
                s = stamp(U)
                d = os.path.realpath(U)
                if not os.path.isdir(d) or stamp(U) != s:
                    raise Refusal(f'{U} names no run directory, or was switched while it was read - not pinned')
                out[U] = (d, s)
            yield out
            return
        for U in Us:
            for _ in range(3):
                held = contextlib.ExitStack()
                d = held.enter_context(hold(U, note=note))
                s = stamp(U)
                if os.path.realpath(U) == os.path.realpath(d):
                    st.push(held.pop_all())
                    out[U] = (d, s)
                    break
                held.close()
            else:
                raise Refusal(f'{U} was switched three times while its version was held - not pinned')
        yield out


def moved(pins):
    """[U] of ``pins`` (pinned()'s dict) whose pointer changed since it was pinned (stamp)."""
    return [U for U, (_d, s) in pins.items() if stamp(U) != s]


def journal_dirs(*runs):
    """The judgement journal directories (relative to the run) of ``runs``: every directory of the journal patterns of
    serve.RUN_VERSIONS_MUTABLE (those naming a judgements.jsonl) that holds one in any of them, sorted."""
    pats = [m for m in _S().RUN_VERSIONS_MUTABLE if m.endswith('/judgements.jsonl')]
    out = set()
    for r in runs:
        if not r or not os.path.isdir(r):
            continue
        for d in os.listdir(r):
            if os.path.isfile(os.path.join(r, d, 'judgements.jsonl')) and \
                    any(fnmatch.fnmatchcase(f'{d}/judgements.jsonl', m) for m in pats):
                out.add(d)
    return sorted(out)


# ---- holds ------------------------------------------------------------------------------------------------------------
@contextlib.contextmanager
def hold(U, note='', kind=None):
    """Resolve U ONCE and hold the version it names for the block: yields the run directory to read (that version's; U itself
    when U is not a pointer - a legacy run, nothing to hold). retire() never deletes a held version.
    ``kind``: the holder's kind, written in the hold; retention names a hold of a kind whose holder no longer runs (a
    crash left it)."""
    v = served(U)
    if v is None:
        yield os.path.abspath(U)
        return
    with _lock(v.root):                                # retire() decides and deletes under the same lock: the hold is
        v = served(U)                                  # either seen by it or made after it (then on the version U names)
        if v is None or not os.path.isdir(v.dir):
            raise Refusal(f'{U} names no version to hold now ({os.readlink(U) if os.path.islink(U) else "not a pointer"})')
        d = _holds_dir(v.dir)                          # group-writable: the review server's page backends hold here too
        who = dict(me(note), **({'kind': kind} if kind else {}))
        path = os.path.join(d, f'{who["host"]}_{who["pid"]}_{time.time_ns()}.json')
        _atomic_json(path, who, place=False)
    try:
        renew(path)                                    # LEASES: a holder on another node stays alive while it holds
        yield v.run
    finally:
        renew_stop(path)
        with contextlib.suppress(OSError):
            os.unlink(path)


# ---- the judgement journals across a switch ---------------------------------------------------------------------------
@contextlib.contextmanager
def journal_locks(U, journals):
    """Hold the journal lock of every journal directory ``journals`` (relative to the run) of U's versions: R/locks/
    journal_<J>.lock, the file the two-port server's POST to a labels directory of this run locks (two_port.journal_lock_path;
    the same file for every version, so it excludes across a switch). A switch and the catch-up of the lines written on the
    old version run inside it: no label write is in flight across the switch, and the old version's journals cannot grow
    after the catch-up read them."""
    from exopipe.phase3.lib.serve import two_port
    R = root_of(U)
    fds = []
    try:
        for J in sorted(set(journals)):
            fd = _open_lock(two_port.journal_lock_file(R, J))      # group-writable, close-on-exec
            fds.append(fd)
            fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        for fd in reversed(fds):
            with contextlib.suppress(OSError):
                fcntl.flock(fd, fcntl.LOCK_UN)
            os.close(fd)


# ---- an owed catch-up -------------------------------------------------------------------------------------------------
OWED_FILE = 'CATCHUP_OWED.json'


def owed_catchup(U):
    """The owed catch-up record of U (R/CATCHUP_OWED.json) or None. A record that exists and cannot be read: Refusal."""
    p = os.path.join(root_of(U), OWED_FILE)
    try:
        with open(p) as f:
            return json.load(f)
    except FileNotFoundError:
        return None
    except (OSError, ValueError) as e:
        raise Refusal(f'{p} exists and cannot be read ({e}): an owed journal catch-up of {U} - resolve it first') from None


def refuse_owed(U, what):
    """Refusal when U owes a journal catch-up (OWED CATCH-UP)."""
    rec = owed_catchup(U)
    if rec is not None:
        raise Refusal(f'{what}: {U} owes the catch-up of the journal lines of version '
                      f'{rec.get("from_version") or rec.get("from_run")} into '
                      f'{rec.get("to_version")} (failed {rec.get("utc")}: {str(rec.get("error"))[:200]}; '
                      f'{os.path.join(root_of(U), OWED_FILE)}) - the next serve of the run (--tier sublst or deep) retries it first')


def owe_catchup(U, rec):
    """Record an owed catch-up (rec: from_version, from_run, to_version, the marks, the error). Returns its path."""
    p = os.path.join(root_of(U), OWED_FILE)
    _atomic_json(p, dict(rec, format=FORMAT, utc=_utc(), by=me(rec.get('note', ''))), place=False)
    return p


def settled(U, owed):
    """The catch-up of a switch has ended: remove the record switch() made before it moved the pointer (its 'owed'). A record
    that is no longer that one stays (a failure recorded since)."""
    if owed is not None and owed_catchup(U) == owed:
        os.unlink(os.path.join(root_of(U), OWED_FILE))


def drop_unmoved(U):
    """Remove the record of a switch that was killed before it moved the pointer ('begun', and U does not name its version):
    nothing was switched, so nothing is owed. Under the lock a switch holds from the record to the rename. A first switch killed
    there has left U naming nothing: the run it adopted, with its labels, is moved back first (_restore_unmoved)."""
    if (owed_catchup(U) or {}).get('begun') or (os.path.isdir(root_of(U)) and not os.path.lexists(os.path.realpath(U))):
        with _lock(root_of(U)):
            _restore_unmoved(U)
            _drop_unmoved(U)


def _restore_unmoved(U):
    """The run a killed first switch adopted (ADOPTION) moved back to where it was: U names nothing, and one adopted version is
    in no line of the pointer log (a switch logs the version it adopted once the pointer has moved)."""
    real = os.path.realpath(U)
    if served(U) is not None:
        return
    log = os.path.join(root_of(U), 'POINTER_LOG.jsonl')
    logged = set()
    if os.path.exists(log):
        with open(log) as f:
            logged = {json.loads(x).get('adopted') for x in f if x.strip()}
    left = [v for v in all_versions(U) if v.vid.endswith('-adopted') and v.vid not in logged and os.path.isdir(v.run)]
    if left and os.path.lexists(real):
        raise Refusal(f'{real} was made again after a first switch was killed: the run it adopted, with its labels, is '
                      f'{", ".join(v.run for v in left)} - move what is at {real} aside, keep any label in it, and run the serve '
                      f'again')
    if len(left) > 1:
        raise Refusal(f'{U} names nothing and {len(left)} adopted versions were never switched from '
                      f'({", ".join(v.vid for v in left)}): move the right one back to {real} by hand')
    if left:
        _guard(U, 'the pointer')
        undo = _unadopt(left[0], real)
        if undo:
            raise Refusal(undo)
        print(f'versions: {U} named nothing, a first switch was killed before it moved the pointer: the run {left[0].vid} '
              f'moved back to {real}', file=sys.stderr, flush=True)


def _drop_unmoved(U):
    rec, now = owed_catchup(U) or {}, served(U)
    if rec.get('begun') and (now is None or now.vid != rec.get('to_version')):
        os.unlink(os.path.join(root_of(U), OWED_FILE))


def catchup_done(U, rec):
    """Remove the owed catch-up record ``rec`` (it must still be the one on disk)."""
    p = os.path.join(root_of(U), OWED_FILE)
    if owed_catchup(U) != rec:
        raise Refusal(f'{p} changed since it was read - not removed')
    os.unlink(p)
    _append_jsonl(os.path.join(root_of(U), 'POINTER_LOG.jsonl'),
                  {'utc': _utc(), 'pointer': os.path.abspath(U), 'catchup_done': rec.get('from_version'),
                   'to': rec.get('to_version'), 'by': me()})


# ---- retention --------------------------------------------------------------------------------------------------------
def _linked_vids(U, R):
    """The vids named by a link in U's directory or in R's parent (the pointer and any other link to a version; not the
    temporary link of a switch killed before its rename, which never named what is served)."""
    out, unmoved = set(), f'.{os.path.basename(os.path.normpath(U))}.pointer.'
    for d in {os.path.dirname(os.path.abspath(U)), os.path.dirname(R)}:
        try:
            names = os.listdir(d)
        except OSError:
            continue
        for n in names:
            p = os.path.join(d, n)
            if os.path.islink(p) and not n.startswith(unmoved):
                real = os.path.realpath(p)
                if real.startswith(R + os.sep):
                    out.add(os.path.relpath(real, R).split(os.sep)[0])
    return out


def _bytes(v):
    rec = v.record() or {}
    if rec.get('n_bytes') is not None:
        return int(rec['n_bytes'])
    n = 0
    for d, _, files in os.walk(v.dir):
        for f in files:
            with contextlib.suppress(OSError):
                n += os.lstat(os.path.join(d, f)).st_size
    return n


def _is_adopted(v):
    return v.vid.endswith('-adopted') or bool((v.record() or {}).get('adopted'))


def _hold_status(h, v, path):
    """(live, why) of the hold ``h`` (its file ``path``) of version ``v``: a review page backend's (kind 'page') by
    two_port.page_hold_status (HOLDS: its backend runs, its saved state references v, its lease); any other while its holder
    is alive (LEASES)."""
    if isinstance(h, dict) and h.get('kind') == 'page':
        from exopipe.phase3.lib.serve import two_port
        return two_port.page_hold_status(h, v.root, v.vid, path)
    return alive(h), ''


def _hold_text(path, h, why):
    """A hold named for a retention reason: whose (its kind when it has one), why it decided, its file and (a page's)
    its saved state."""
    if h.get('kind') == 'page':
        return (f'review page {h.get("page")} ({h.get("listener")}), pid {h.get("pid")} on {h.get("host")} - {why}; hold '
                f'{path}, state {h.get("state")}')
    return f'{h["kind"] + " " if h.get("kind") else ""}pid {h.get("pid")} on {h.get("host")}; hold {path}'


def entry_paths(e):
    """The absolute paths a registry entry names: its strings starting with '/' (argv, env values, root, code)."""
    if isinstance(e, str):
        return [e] if e.startswith('/') else []
    if isinstance(e, dict):
        return [p for x in e.values() for p in entry_paths(x)]
    if isinstance(e, (list, tuple)):
        return [p for x in e for p in entry_paths(x)]
    return []


def registered_readers(R):
    """{vid: [page id]}: the versions of the versions root R that a page of the two-port registry READS AT ITS FIXED
    PATH - an entry of registry.json or registered_pages.json in serve.TWO_PORT_DIR whose path names <R>/<vid>/<name>
    itself (read lexically: a page pinned to that version, e.g. the 10-minute FP ground-truth samples p9413 / p9414 on
    the adopted legacy run of Run_SLSTB; a path through the pointer U is not one: it reads whatever U names). Raises
    OSError / ValueError when a registry file exists and cannot be read (the caller keeps every version)."""
    S = _S()
    real = os.path.realpath(R)
    suf = _suffix()
    out = {}
    for f in (S.TWO_PORT_REGISTRY, S.TWO_PORT_REGISTERED):
        try:
            with open(os.path.join(S.TWO_PORT_DIR, f)) as fh:
                pages = json.load(fh).get('pages') or []
        except FileNotFoundError:
            continue
        for e in pages:
            for p in entry_paths(e):
                parts = os.path.normpath(p).split(os.sep)
                for i in range(1, len(parts) - 2):
                    if parts[i] == parts[i + 2] + suf and _VID_RE.match(parts[i + 1]) and \
                            os.path.realpath(os.sep.join(parts[:i + 1])) == real:
                        ids = out.setdefault(parts[i + 1], [])
                        if e.get('id') not in ids:
                            ids.append(e.get('id'))
                        break
    return out


def retention(U, keep=None, keep_adopted=False):
    """[(Version, 'keep' | 'retire', why)] for every version of U, oldest first (see RETENTION). ``keep_adopted``: every
    adopted legacy run is kept too (the unattended retire, serve --retire-apply)."""
    keep = int(_S().RUN_VERSIONS_KEEP if keep is None else keep)
    if keep < 1:
        raise Refusal(f'keep {keep}: at least the newest version is kept')
    R = root_of(U)
    vs = all_versions(U)
    cur = served(U)
    linked = _linked_vids(U, R)
    try:
        readers, unread = registered_readers(R), None
    except (OSError, ValueError) as e:
        readers, unread = {}, f'{type(e).__name__}: {str(e)[:200]}'
    owed = (owed_catchup(U) or {}).get('from_version')
    done = [v for v in vs if (v.record() or {}).get('state') == 'sealed']     # switchable: a manifest to verify against
    newest = {v.vid for v in done[-keep:]}
    out = []
    for v in vs:
        hs = [(p, h) + tuple(_hold_status(h, v, p)) for p, h in v.holds()]
        live_holds = [(p, h, why) for p, h, live, why in hs if live]
        ignored = [(p, h, why) for p, h, live, why in hs if not live and h.get('kind') == 'page']
        gone = [(p, h, why) for p, h, live, why in hs if not live and h.get('kind') not in (None, 'page')]
        b = v.builder()
        state = (v.record() or {}).get('state') or 'unsealed'
        if cur is not None and v.vid == cur.vid:
            out.append((v, 'keep', 'the pointer names it'))
        elif v.vid in linked:
            out.append((v, 'keep', 'a link names it'))
        elif v.vid in readers:
            out.append((v, 'keep', f'read at its fixed path by the registered page(s) '
                                   f'{", ".join(map(str, readers[v.vid]))} ({_S().TWO_PORT_DIR})'))
        elif unread is not None:
            out.append((v, 'keep', f'the two-port registry in {_S().TWO_PORT_DIR} could not be read ({unread}): a '
                                   f'registered page may read this version at its fixed path'))
        elif v.vid == owed:
            out.append((v, 'keep', f'its journal lines are owed to the served version ({OWED_FILE})'))
        elif live_holds:
            out.append((v, 'keep', f'held by {len(live_holds)} reader(s), e.g. {_hold_text(*live_holds[0])}'))
        elif state == 'unsealed' and alive(b):
            out.append((v, 'keep', f'being built by pid {b.get("pid")} on {b.get("host")}'))
        elif v.vid in newest:
            out.append((v, 'keep', f'one of the newest {keep} complete versions'))
        elif keep_adopted and _is_adopted(v):
            out.append((v, 'keep', 'an adopted legacy run: never retired unattended (serve --retire-apply); a reviewed plan '
                                   '(--retire-plan) can retire it'))
        elif state == 'adopted':                     # the legacy run: never deleted before it has a manifest
            out.append((v, 'keep', 'adopted without a manifest - not one of the newest complete versions (it cannot be '
                                   'switched back to); seal_adopted gives it one, then it is retained as any version'))
        else:
            why = ('an abandoned build (never sealed, its builder gone)' if state == 'unsealed' else
                   f'{state}, older than the newest {keep} complete versions')
            if ignored:                              # page holds that no longer keep it (stale, expired), named
                why += (f'; {len(ignored)} page hold(s) no longer keep it, e.g. ' + '; '.join(_hold_text(*x) for x in
                                                                                          ignored[:3]))
            if gone:                                 # a hold of another kind whose holder no longer runs (a crash
                why += (f'; {len(gone)} hold(s) whose holder no longer runs, e.g. '      # left it: a deep conform
                        + '; '.join(_hold_text(*x) for x in gone[:3]))                    # check's), named
            out.append((v, 'retire', why))
    return out


def _rmtree_racing(path):
    """Deletes a version's directory at no more than serve.RETIRE_FILES_PER_S files a second; tolerates entries another process
    removes at the same time (FileNotFoundError)."""
    def _err(func, p, exc_info):
        if not issubclass(exc_info[0], FileNotFoundError):
            raise exc_info[1]
    rate, n, t0 = float(_S().RETIRE_FILES_PER_S), 0, time.monotonic()
    for top, _dirs, files in os.walk(path):                    # links are not followed
        for f in files:
            with contextlib.suppress(FileNotFoundError):
                os.unlink(os.path.join(top, f))
            n += 1
            ahead = n / rate - (time.monotonic() - t0)
            if ahead > 0.2:
                time.sleep(ahead)
    shutil.rmtree(path, onerror=_err)                          # the directories, links to directories, what came since


def _retiring_state(R):
    """{vid: the last RETIRE_LOG.jsonl entry about R/.retiring_<vid>} (event 'retiring', 'retired' or 'leftover')."""
    last = {}
    with contextlib.suppress(FileNotFoundError):
        with open(os.path.join(R, 'RETIRE_LOG.jsonl')) as f:
            for line in f:
                try:
                    e = json.loads(line)
                except ValueError:
                    continue
                if e.get('version'):
                    last[e['version']] = e
    return last


def retire(U, keep=None, plan=None, note='', keep_adopted=False):
    """THE DRY RUN FIRST. Without ``plan``: write R/retire_plans/RETIRE_PLAN_<UTC>.json (what would be retired, with sizes)
    and delete nothing; returns {'plan': path, 'retire': [...], 'keep': [...]}. With ``plan`` (that file): under R's lock
    (a) every leftover R/.retiring_<vid> - a deletion that did not finish - is found and logged ('leftover'), unless the
    RETIRE_LOG entry that renamed it names a process still running (its deletion is in progress: not touched); (b) the plan
    is derived again, and a planned version no longer to be retired - or a plan of another pointer or keep - refuses
    (nothing renamed or deleted; run the dry run again); (c) each planned version is logged ('retiring', before anything is
    changed) and renamed to R/.retiring_<vid>. Then, OUTSIDE the lock, each renamed version and each leftover is deleted and
    logged ('retired'). Deleting outside the lock is safe: a renamed directory has no version name (_VID_RE does not match
    '.retiring_*'), so no pointer, link, hold, build, switch or retention can name or reach it after the rename, which
    happens under the lock after the plan is re-derived there; a second retire that finds it while it is being deleted sees the live
    process in the log and leaves it, and the deletion tolerates entries removed under it. ``keep_adopted`` (the unattended
    retire): adopted legacy runs are kept, in the dry run and in the plan's re-derivation (the plan records it). Returns
    {'retired': [...], 'bytes': n, 'leftovers': [vid, ...]}."""
    _guard(U, 'the versions of')
    R = root_of(U)
    keep = int(_S().RUN_VERSIONS_KEEP if keep is None else keep)
    if plan is None:
        rows = retention(U, keep, keep_adopted=keep_adopted)
        doc = {'format': FORMAT, 'pointer': os.path.abspath(U), 'root': R, 'keep': keep, 'utc': _utc(), 'by': me(note),
               'keep_adopted': bool(keep_adopted), 'serves': (served(U).vid if served(U) else None),
               'retire': [{'version': v.vid, 'why': why, 'bytes': _bytes(v)} for v, act, why in rows if act == 'retire'],
               'keep_versions': [{'version': v.vid, 'why': why} for v, act, why in rows if act == 'keep']}
        os.makedirs(os.path.join(R, 'retire_plans'), exist_ok=True)
        path = os.path.join(R, 'retire_plans', f'RETIRE_PLAN_{time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())}.json')
        _atomic_json(path, doc, place=False)
        return {'plan': path, 'retire': doc['retire'], 'keep': doc['keep_versions']}
    with open(plan) as f:
        doc = json.load(f)
    if doc.get('format') != FORMAT or os.path.normpath(doc.get('pointer') or '') != os.path.normpath(os.path.abspath(U)) \
            or os.path.normpath(doc.get('root') or '') != os.path.normpath(R) or int(doc.get('keep', -1)) != keep:
        raise Refusal(f'retire plan {plan} is for pointer {doc.get("pointer")}, root {doc.get("root")}, keep {doc.get("keep")} - '
                      f'not for {U}, {R}, keep {keep}: nothing deleted')
    keep_adopted = bool(keep_adopted or doc.get('keep_adopted'))
    log = os.path.join(R, 'RETIRE_LOG.jsonl')
    who = me(note)
    renamed, leftovers = [], []
    with _lock(R):
        last = _retiring_state(R)
        for name in sorted(os.listdir(R)):
            if not name.startswith('.retiring_') or not os.path.isdir(os.path.join(R, name)):
                continue
            vid = name[len('.retiring_'):]
            e = last.get(vid) or {}
            if e.get('event') in ('retiring', 'leftover') and alive(e.get('by')):
                continue                                   # being deleted now by that process
            leftovers.append(vid)
            _append_jsonl(log, {'utc': _utc(), 'event': 'leftover', 'pointer': os.path.abspath(U), 'version': vid,
                                'found': os.path.join(R, name), 'renamed_by': e.get('by'), 'by': who})
        now = {v.vid: (v, act, why) for v, act, why in retention(U, keep, keep_adopted=keep_adopted)}
        stale = [p['version'] for p in doc.get('retire', []) if p['version'] not in now or now[p['version']][1] != 'retire']
        if stale:
            why = ', '.join(f'{s}: ' + (now[s][2] if s in now else 'gone') for s in stale[:5])
            raise Refusal(f'retire plan {plan}: {len(stale)} planned version(s) are no longer to be retired ({why}) - nothing '
                          f'deleted; run the dry run again')
        for p in doc.get('retire', []):
            v = now[p['version']][0]
            nb = int(p.get('bytes') or 0)
            _append_jsonl(log, {'utc': _utc(), 'event': 'retiring', 'pointer': os.path.abspath(U), 'version': v.vid,
                                'bytes': nb, 'plan': os.path.abspath(plan), 'by': who})
            try:
                os.rename(v.dir, os.path.join(R, f'.retiring_{v.vid}'))
            except PermissionError as e:
                raise Refusal(f'{v.dir} cannot be renamed to .retiring_{v.vid} by uid {os.geteuid()} ({e.strerror}) - not '
                              f'retired') from e
            renamed.append((v.vid, nb))
    retired, freed = [], 0
    for vid, nb, left in [(v, n, False) for v, n in renamed] + [(v, None, True) for v in leftovers]:
        try:
            _rmtree_racing(os.path.join(R, f'.retiring_{vid}'))
        except PermissionError as e:
            raise Refusal(f'{e.filename or os.path.join(R, ".retiring_" + vid)} cannot be deleted by uid {os.geteuid()} '
                          f'({e.strerror}): R/.retiring_{vid} is left (the next retire finishes it)') from e
        _append_jsonl(log, {'utc': _utc(), 'event': 'retired', 'pointer': os.path.abspath(U), 'version': vid, 'bytes': nb,
                            'leftover': left, 'plan': os.path.abspath(plan), 'by': who})
        if not left:
            retired.append(vid)
            freed += nb
    return {'retired': retired, 'bytes': freed, 'leftovers': leftovers}


def describe(U):
    """Dry-run lines: what U is (pointer, legacy directory, nothing) and its versions."""
    out = []
    v = served(U)
    if v is not None:
        out.append(f'  pointer {U} -> version {v.vid} ({(v.record() or {}).get("state", "unsealed")})')
    elif os.path.lexists(U):
        out.append(f'  {U} is a legacy run (no pointer yet): the first switch adopts it as a version under {root_of(U)}')
    else:
        out.append(f'  {U} does not exist: the first switch creates the pointer')
    vs = all_versions(U)
    out.append(f'  versions under {root_of(U)}: {len(vs)} ({", ".join(x.vid for x in vs[-5:])}{" ..." if len(vs) > 5 else ""}); '
               f'retention keeps the newest {_S().RUN_VERSIONS_KEEP} complete versions (serve --stages retire: a dry run first)')
    return out
