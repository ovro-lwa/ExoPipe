"""The page-index guard of a review page hosted by the two-port server (two_port.build_page; the 2026-12-01 hub outage).

classify_transients.py reads its run's folder index (build_detections_index.py: one gzip shard per parent directory of the
review folders, a manifest written last) through its module function _page_index(run_dir, cat_files). That function returns
the index when it is current, else None; and a shard that fails the page's checks (its file changed, its folder count, or one
folder of a fresh random sample of 2000 changed since the build) contributes no record. Every folder the returned index does
not hold is then read one by one. On 2026-11-30 the 10-second combined Stokes I page (p8987, Run_SNAPCOMB_20261127) read
630,931 folders that way for more than 8 hours, after a panel patch rewrote the folders of its shard without marking the index
dirty, and every other page of its backend waited behind it.

The guard wraps the page module's _page_index, installed between the module's import and its main(), like the server's other
stubs (the page code is not forked). After the page's own call it counts the folders the page's catalogs name (their
review_dir column, as the page reads it) that the returned index does not hold: the folders the page would read one by one.
- Up to SERIAL_MAX of them: the page's index is returned unchanged (a small run, or a few unreadable folders).
- More: under the index's rebuild lock (one rebuild of an index at a time on this node; a page of the same run that waits for
  it then reads the index that rebuild wrote) the page's own call is made again when the index's manifest changed meanwhile
  (another page rebuilt it; an unchanged manifest is not read twice); still more than SERIAL_MAX, the index builder
  beside the page code runs (build_detections_index.py --run <run> --workers 6, with --out when the page reads its index from
  P3_PAGE_INDEX_ROOT, and --catalog-dir for each catalog directory of the page and of the index's previous manifest). It reads
  every folder with at most 6 reader threads, writes each shard to a temporary file and renames it, verifies, and writes the
  manifest last. The page's own call is then made again and reads the new index.
- Still more than SERIAL_MAX after the rebuild, the builder refused or failed (a publish in progress, folders changing, no
  write permission), or no builder beside the page: PageIndexStale. The page is not built; the server answers 503 with the
  reason and the command that rebuilds the index (two_port.serve_request). A failed rebuild of an index is not tried again for
  RETRY_S: each build in that time gets the same refusal at once.
The page never falls back to reading more than SERIAL_MAX folders one by one.
The time a build waits on a rebuild - for the rebuild lock, and for its own rebuild - is recorded (waited_s): the page's
front leaves it out of the build's own time limit (two_port.BUILD_TIMEOUT_S), each wait counted up to BUILD_TIMEOUT_S here.
"""
import contextlib
import csv
import fcntl
import hashlib
import json
import os
import shlex
import subprocess
import sys
import threading
import time

SERIAL_MAX = 20000          # folders a page may read one by one: the 2026-11-30 page read 630,931 in more than 8 h (< 22 folders
                            # per second), so this is at most about 15 minutes at that rate; the index builder reads 811,009
                            # folders of the same run in 385 s with 6 readers (its manifest of 2026-11-29)
WORKERS = 6                 # the builder's reader threads (its own MAX_WORKERS; the /data07 reader limit)
BUILD_TIMEOUT_S = 7200      # s, one rebuild (the 811,009-folder run built in 553 s)
RETRY_S = 900               # s, a failed rebuild of an index is not tried again for this long
BUILDER = 'build_detections_index.py'   # beside the page code (the builder of the index format that page reads)


class PageIndexStale(RuntimeError):
    """The page would read more than SERIAL_MAX folders one by one and its index could not be rebuilt; .command rebuilds it."""

    def __init__(self, msg, command=''):
        super().__init__(msg)
        self.command = command


_FAILED = {}                # index directory -> (time, refusal text, command) of its last failed rebuild in this process
_FAILED_LOCK = threading.Lock()
_WAITS = []                 # [start, end or None] of every wait of this process on an index rebuild (waited_s)
_WAITS_LOCK = threading.Lock()


@contextlib.contextmanager
def _waiting():
    rec = [time.time(), None]
    with _WAITS_LOCK:
        _WAITS.append(rec)
    try:
        yield
    finally:
        rec[1] = time.time()


def waited_s(now=None):
    """Seconds this process waited on index rebuilds: for the rebuild lock (another page of the run rebuilding its index)
    and for its own rebuild, each wait counted up to BUILD_TIMEOUT_S - a rebuild's own limit. A page backend reports it
    (two_port.backend_status 'index_wait_s'), and its front leaves it out of the build's own limit
    (two_port.BUILD_TIMEOUT_S, Backends._advance): a build waiting on a slow rebuild was stopped at 30 min while the rebuild
    may take 2 h (review of 2026-12-08, item 4)."""
    now = time.time() if now is None else now
    with _WAITS_LOCK:
        return sum(min((end or now) - start, BUILD_TIMEOUT_S) for start, end in _WAITS)


def index_dir(run_dir, env=None):
    """Where the page reads the run's index (classify_transients._page_index): P3_PAGE_INDEX_ROOT/<run name>/, else
    <run>/page_index/."""
    root = (os.environ if env is None else env).get('P3_PAGE_INDEX_ROOT')
    return os.path.join(root, os.path.basename(run_dir)) if root else os.path.join(run_dir, 'page_index')


def named_folders(cat_files):
    """The review folders the catalogs name: every row's value of the last review_dir column (as _PageIndex.prepare reads
    them)."""
    need = set()
    for c in cat_files:
        with open(c, newline='') as f:
            rd = csv.reader(f)
            head = next(rd, [])
            if 'review_dir' not in head:
                continue
            i = len(head) - 1 - head[::-1].index('review_dir')
            need.update(r[i] for r in rd if len(r) > i)
    return need


def unread(idx, need):
    """The folders of ``need`` that the page's index ``idx`` (None: no current index) holds no record of."""
    if idx is None:
        return set(need)
    recs = getattr(idx, 'recs', None)
    if not isinstance(recs, dict):
        raise RuntimeError('page index guard: the page\'s index object has no dict "recs" - the page code changed under the guard, '
                           'which cannot count the folders it would read one by one')
    return {k for k in need if k not in recs}


def _manifest_sig(idir):
    """(inode, size, mtime_ns) of the index's manifest.json, or None: changes when a build removes or writes it."""
    try:
        st = os.stat(os.path.join(idir, 'manifest.json'))
        return st.st_ino, st.st_size, st.st_mtime_ns
    except OSError:
        return None


def _catalog_dirs(cat_files, idir):
    dirs = {os.path.dirname(c) for c in cat_files}
    try:
        with open(os.path.join(idir, 'manifest.json')) as f:
            dirs.update(os.path.dirname(c) for c in (json.load(f).get('catalogs') or {}))
    except (OSError, ValueError, AttributeError):
        pass
    return sorted(dirs)


def builder_command(builder, run_dir, idir, cat_files, env):
    """The builder's argv for this page's run."""
    cmd = [sys.executable, builder, '--run', run_dir, '--workers', str(WORKERS)]
    if env.get('P3_PAGE_INDEX_ROOT'):
        cmd += ['--out', idir]
    for d in _catalog_dirs(cat_files, idir):
        cmd += ['--catalog-dir', d]
    return cmd


@contextlib.contextmanager
def _rebuild_lock(lock_dir, idir, open_lock):
    fd = open_lock(os.path.join(lock_dir, 'pidx_' + hashlib.md5(os.path.realpath(idir).encode()).hexdigest() + '.lock'))
    try:
        with _waiting():                          # another page of the run may be rebuilding the index
            fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        with contextlib.suppress(OSError):
            fcntl.flock(fd, fcntl.LOCK_UN)
        os.close(fd)


def install(mod, code, lock_dir, open_lock, log=print):
    """Wrap ``mod._page_index`` (the hosted page module of ``code``) with the guard. A page code without _page_index (one that
    reads no folder index) is left as it is. Returns True when installed."""
    orig = getattr(mod, '_page_index', None)
    if orig is None or not callable(orig):
        return False
    builder = os.path.join(os.path.dirname(os.path.realpath(code)), BUILDER)

    def guarded(run_dir, cat_files):
        env = dict(os.environ)                    # the page's environment (the build runs in its overlay)
        idir = index_dir(run_dir, env)
        sig = _manifest_sig(idir)
        idx = orig(run_dir, cat_files)
        need = named_folders(cat_files)
        n = len(unread(idx, need))
        if n <= SERIAL_MAX:
            return idx
        cmd = builder_command(builder, run_dir, idir, cat_files, env)
        text = ' '.join(shlex.quote(x) for x in cmd)
        log(f'page index guard: {n} of the {len(need)} folders this page names are not in a current index of {idir} (more than '
            f'{SERIAL_MAX} to read one by one); rebuilding it', flush=True)
        with _rebuild_lock(lock_dir, idir, open_lock):
            if _manifest_sig(idir) != sig:        # a page of the same run rebuilt it meanwhile (or is rebuilding it)
                idx = orig(run_dir, cat_files)
                n = len(unread(idx, need))
                if n <= SERIAL_MAX:
                    log(f'page index guard: {idir} rebuilt meanwhile; {n} folders read one by one', flush=True)
                    return idx
            with _FAILED_LOCK:
                f = _FAILED.get(idir)
            if f is not None and time.time() - f[0] < RETRY_S:
                raise PageIndexStale(f[1] + f' (its rebuild failed at {time.strftime("%H:%M:%SZ", time.gmtime(f[0]))}, not tried '
                                     f'again for {RETRY_S} s)', f[2])
            why = None
            if not os.path.isfile(builder):
                why = f'no index builder beside the page code ({builder})'
            else:
                t = time.time()
                try:
                    with _waiting():
                        res = subprocess.run(cmd, env=env, cwd=os.path.dirname(builder), stdin=subprocess.DEVNULL,
                                             stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=BUILD_TIMEOUT_S)
                    out = res.stdout.decode('utf-8', 'replace')
                    rc = res.returncode
                except subprocess.TimeoutExpired as exc:
                    out = (exc.output or b'').decode('utf-8', 'replace')
                    rc = f'killed after {BUILD_TIMEOUT_S} s'
                for line in out.splitlines():
                    log(f'  [{BUILDER}] {line}', flush=True)
                last = (out.strip().splitlines() or [''])[-1][:400]
                log(f'page index guard: {BUILDER} exit {rc} after {time.time() - t:.0f} s', flush=True)
                if rc != 0:
                    why = f'the index rebuild failed (exit {rc}): {last}'
                else:
                    idx = orig(run_dir, cat_files)
                    n = len(unread(idx, need))
                    if n <= SERIAL_MAX:
                        with _FAILED_LOCK:
                            _FAILED.pop(idir, None)
                        log(f'page index guard: {idir} rebuilt; {n} folders read one by one', flush=True)
                        return idx
                    why = (f'rebuilt, but {n} of the {len(need)} folders this page names are still not in a current index '
                           f'(the page\'s own check of the new index failed; its log says why)')
            msg = (f'the page index {idir} is stale: {n} of the {len(need)} folders this page names would be read one by one '
                   f'(more than {SERIAL_MAX}); {why}')
            with _FAILED_LOCK:
                _FAILED[idir] = (time.time(), msg, text)
            raise PageIndexStale(msg, text)

    guarded.__wrapped__ = orig
    mod._page_index = guarded
    return True
