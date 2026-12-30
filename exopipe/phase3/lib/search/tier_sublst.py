"""exopipe3 search --tier sublst - the 10-minute (sub-LST) search, one unit per (LST-band cell, Stokes).

Called by steps/search.py (the tier dispatcher) through add_arguments(p) and run(args, run).

Unit of work: an LST-band cell <LST>_<band> (the deep-cell grammar; band = one of the 15 subbands or Red/Green/Blue - this
tier has no Full) and one Stokes; record _records/search/sublst-<arm>_<cell>_<S>[_<night>].json (the arm is in the unit name
so the A, B and BI searches of one cell never share a record, spec K11). Items (--cells): an LST-band cell 09h_18MHz (every
night; patterns 09h_* match the 18 bands), a unit name 09h_18MHz_V / sublst-B_09h_18MHz_V (that Stokes), or a NIGHT CELL
(core.cells.parse_night_cell) 09h_2025-01-02 (every band, that night) / 09h_2025-01-02_18MHz (one band, that night); --lsts
09h = every band of the LST; --epochs 09h_2025-01-02 (the common per-hour selector) = every band of that night (with
--cells/--lsts also given, those only filter the bands); --scopes / --stokes / --exclude-cells filter.

Two operating modes (DESIGN 12):
- intermittent (a search pass over an LST, today's sublst_search_pass.sh B): every night's windows of the cell are searched;
  the pass starts clean (NOCAT:62-68): an existing published <cell>_<S>/ refuses unless --fresh, which moves it to
  <out>/_superseded/ first.
- per hour (a night cell or --epochs <LST>_<date>): that night's windows only, run_deep_cell included_dates = the night's
  window keys (every admission gate still runs on the whole cell), appended to a copy of the cell's PUBLISHED records
  (catalogue, ledgers, refusal records, persisted sigma-stack maps); the publish is transactional (the replaced cumulative
  files are backed up under <out>/_superseded/, the published cell is verified - the files the append wrote by their
  content tests, every other file by proof that it is unchanged since its tests last passed (verify_append) - and a
  failure rolls it back). Needs the
  cell's full search published first; a night already in the published image ledger refuses - except in a rerun of the
  per-hour chain's own step (the key PERHOUR_KEY, not --fresh: `run retry` of an hour), where a unit whose last record is
  the hour's own done search, and whose night's windows are ALL in the published image ledger, stands (skipped-valid,
  nothing written: perhour_own_done, stand); some but not all of them there still refuses. A night IN the window
  Masters of the band (lib/masters/sublst_nonmember.band_member; a group when any member subband is) ends no-input
  (gate epoch.not_in_window_masters): the cell's full search is its search (Gregg 2026-11-13). search_sublst.EPOCHS_MODE =
  'refuse' turns per-hour mode off (spec G4). Two searches of ONE published cell and Stokes (per-hour or full) never
  overlap: each holds the cell's lease (held_cell_lease) from before its seed until after its publish, and plans again
  once it holds the lease, from the cell as the last search left it. At the publish the unit must still hold its lease,
  and in per-hour mode the published records must still be the ones the attempt
  was seeded from (seed_changed), or the unit refuses and publishes nothing: the publish copies the attempt's cumulative
  files over the published ones, so a publish over records another writer has appended to would drop that writer's rows.

Stages (search_sublst.STAGES; --stages/--from/--until of the step pick a subset, run in this order):
  preflight  inputs present and current: the arm's residual tree (NO_WINDOWS.txt = nothing to search, exit 3), >= MIN_EPOCHS
             windows (else the engine's P3-POLICY-SKIP: exit 3), the co-add copy's I master (R0) and its COADDOP (and the V
             master's) = MASTER_GEN, residuals_provisional.csv, the v110 null tables (V, md5-pinned), the engine interpreter;
             the admitted night set (core.exclusions; excluded windows are dropped inside the engine, E9, and listed in the
             record); the lease (search_sublst.LEASE: per-node memory lease, or 'lst-mutex' = today's one-LST search slot);
             free space on the attempt filesystem (FAST_MIN_FREE_GB: a node condition = error, retried by the runner).
  detect     lib/search/deep_search.run_deep_cell(lst, band, label='SLST<hh><arm>', stokes=S, cadence='10min') IN PLACE in a
             fresh child process run by core.legacy.run (site PYTHON['default']; module mode, this file's --engine-child
             entry, its arguments in <attempt>/.engine_spec.json; the parity guard and the child's code fingerprint come with it) whose environment is built from config:
             every inherited P3_* variable cleared, then P3_TENMIN_ROOT, P3_COADD_ROOT, P3_MASTER_GEN, P3_TABLE_PREFIX=sublst_search,
             P3_TABLE_RECORD_ONLY=1, P3_REFINE_OFF=1, P3_ARCHIVE_WRITE=0, P3_FLOW_ROOT/P3_STAGING_ROOT/P3_[IV]RESID_ROOT in
             the attempt dir, and the engine's tunables (search_sublst). Log: <attempt>/<cell>.log.
  fit        the FITTED position of every catalogue row on the frame the search wrote (core.fitting.detection_position,
             tier sublst, K = fitting.K_TEMPLATE[sublst,S]; deep systematic blanked = error model A; '0.0' written as '0.1')
             -> sidecar fit_positions.csv + fit_positions_summary.json (content test F1-F3 of
             sublst_fit_positions.py; its F4, rows on a pixel centre, is counted here and refused at the LST pool
             by the catalog step, lib/catalog/tier_sublst.fit_on_centre_pool: production's S-G14 scope).
             The catalogue keeps the peak position; catalog's fitpos stays the operative fit in the window (spec K14).
  verify     the content test of every product (pre-publish): catalogue, gate ledger (zero in-search 'table' removals -
             the record-only rule, SP:49-50), image ledger, refusal records, sigma-stack maps, search frames, stamps.
             Per-hour mode verifies the published cell after the publish (verify_append): nothing but the publish's own
             files changed (else refused, rolled back); every cumulative record and the night's frames and stamps are
             tested; an older search frame or stamp is not read again when the cell before the publish is, entry for
             entry (inode, size, mtime, ctime), the state a done record verified with the same tests, settings and code
             (search_sublst.VERIFY_SCOPE; 'full' tests every product), except a rotating 1/VERIFY_REREAD_EVERY share of
             them, re-read at each append. The products are recorded with those results. An error in that verify, as a
             failed test, rolls the publish back.
  publish    copy Run_<label>/, transients/, <cell>.log, catdir/, v110_out/ (+ the fit sidecar) to
             <out>/search_<arm>/<cell>_<S>/ (SP:53-55) and record every product there; the attempt is removed on success
             (SP:57), kept on any failure.
  gate-backfill  (on request, alone) the frozen gate populations of a published attempt searched before the search recorded
             them, reconstructed and accepted only when they reproduce its recorded refusals (gate_backfill; lib/search/
             gate_population.backfill_tenmin_attempt): report only under --out unless --gate-backfill-write.

Inputs:  <paths.SUBLST_ROOT>/<TREE_SUBDIRS[arm]>/<cell>/{subtracted/<YYYY-MM-DDTkk>_<S>_sub_<band>.fits, bin_masters/,
         frames.csv, NO_WINDOWS.txt}; <paths.SUBLST_ROOT>/coadd_<LST>/<cell>/{coadd_final/{I_deep_Taper_R0,I_deep_Taper_R075,V_deep_Taper_R0,PB_deep}_<band>.fits,
         coadd_final/weights.csv, residuals_provisional.csv}; data_decisions.csv; the bright-parent table file (record-only);
         the v110 null tables (V).
Outputs (product classes): transients/Run_<label>/master_catalog.csv (detections), v_deep_ledger.csv (gate_ledger),
         v_deep_images.csv (image_ledger), refusals/<cell>_<kind>_excluded.csv (refusal_record), sigstack/*.fits
         (noise_map), Run_<label>/{iresid,vresid}/<cell>/*_redo_resid[_pbcorr]_<band>.fits (search_frame),
         transients/Run_<label>/candidates/ (candidate_stamps), catdir/master_R075_<cell>.gaul.csv (master_catalog, masters' class),
         v110_out/V_top100_fp_gate_p3.csv (fp_gate_verdicts, V), fit_positions.csv (detection_positions); --replay-attempt
         or a run without publish also writes verify_report.json (sublst_verify_report); <cell>.log (sublst_search_log).
Failure modes: exit 3 = no window (NO_WINDOWS.txt) / fewer than MIN_EPOCHS windows / incremental night with no window;
         exit 2 = a gate refused (the engine's REFUSING/REFUSED RuntimeError, a missing master or table, COADDOP, a pinned
         md5, an in-search table removal, a content test, an override of an engine-locked key, a production --out while
         paths.PRODUCTION_WRITES is False); exit 1 = engine error (traceback in <attempt>/<cell>.log; the attempt is kept),
         too little free disk, a lease not obtained within LEASE_WAIT_S.
"""
import contextlib
from astropy.io import fits as _fits_nommap   # noqa: E402
_fits_nommap.conf.use_memmap = False   # never memory-map a Lustre file, also when run by path (R-GREGG-20261117-NO-MMAP-OF-LUSTRE-FILES-READ-OR-WRITE)
import csv
import datetime
import glob
import hashlib
import json
import math
import os
import re
import shutil
import socket
import subprocess
import sys
import threading
import time
import uuid

TIER = 'sublst'
CONFIG = ('search_sublst', 'fitting', 'runner')       # the sections this tier reads (plus config.SHARED_SECTIONS)
PERHOUR_KEY = 'search:sublst:epoch'     # cli._perhour_key of the per-hour chain's sub-LST search (config/shared.py allowances)
_CELL_RE = re.compile(r'^(?:sublst-(?P<arm>A|B|BI)_)?(?P<lst>\d\dh)_(?P<band>\d+MHz|Red|Green|Blue|Full)'
                      r'(?:_(?P<stokes>[IV]))?(?:_(?P<date>\d{4}-\d\d-\d\d))?$')
_SUMMARY_RE = re.compile(r'^\s*(\d\dh) (\S+): (\d+) epochs -> (\d+) candidates', re.M)
# the engine modules whose source is the code of a detect (sha1 recorded as inputs: DESIGN 11.5 code identity)
ENGINE_SOURCES = ('lib/search/deep_search.py', 'lib/search/identification.py', 'lib/search/search_i.py',
                  'lib/search/search_v.py', 'lib/search/veto.py', 'lib/search/candidates.py',
                  'lib/search/parent_curve_table.py', 'lib/search/c50.py', 'tenmin_frames.py', 'phase3_tenmin.py',
                  'core/fitting.py', 'core/residuals.py', 'lib/search/size_rule.py')
REFUSAL_COLUMNS = {'phase2': 5, 'nightimage': 4, 'epochgate': 4, 'sanity': 6, 'sanity_I': 6, 'sanity_V': 6, 'searchtier': 8,
                   'stale_input': 5, 'beam': 6, 'extraction_I': 7, 'extraction_V': 7}     # deep_search.py:1109-1585
# (searchtier: the rule column before the attempt tag since 2026-10-30, production exopipe 702dd68 - 7 before; the content test
# lib/search/tests.refusal_record accepts both forms)


# =====================================================================================================================
# shared helpers (tier_snapshot imports these)
# =====================================================================================================================

def cfg():
    from exopipe.phase3.config import CFG
    return CFG


def pkg_root():
    """The repository root holding the exopipe package this module runs from."""
    return os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))


def phase3_dir():
    return os.path.join(pkg_root(), 'exopipe', 'phase3')


def refusal(msg):
    from exopipe.phase3.core.record import Refusal
    return Refusal(msg)


def no_input(msg):
    from exopipe.phase3.core.record import NoInput
    return NoInput(msg)


def utc_stamp():
    return time.strftime('%Y%m%dT%H%M%S', time.gmtime())


def stage_list(args, order, optional=(), tier=''):
    """The stages to run, in ``order``: --stages a,b (any of order + optional), else ``order``; then --from / --until.
    Reads the step's shared flags under the dests stages, from_stage (or from_/stage_from), until (or until_stage)."""
    allowed = tuple(order) + tuple(optional)
    full = list(order) + [s for s in optional if s not in order]
    spec = getattr(args, 'stages', None)
    if spec:
        want = [s.strip() for s in str(spec).split(',') if s.strip()]
        bad = [s for s in want if s not in allowed]
        if bad:
            raise refusal(f'--stages {",".join(bad)}: not a stage of tier {tier} (stages: {", ".join(allowed)})')
        out = [s for s in full if s in want]
    else:
        out = list(order)
    frm = next((getattr(args, n) for n in ('from_stage', 'from_', 'stage_from', 'frm') if getattr(args, n, None)), None)
    until = next((getattr(args, n) for n in ('until', 'until_stage', 'stage_until') if getattr(args, n, None)), None)
    for name, v in (('--from', frm), ('--until', until)):
        if v and v not in allowed:
            raise refusal(f'{name} {v}: not a stage of tier {tier} (stages: {", ".join(allowed)})')
    if frm:
        out = [s for s in out if full.index(s) >= full.index(frm)]
    if until:
        out = [s for s in out if full.index(s) <= full.index(until)]
    if not out:
        raise refusal(f'no stage selected for tier {tier} (--stages/--from/--until)')
    return out


def check_overrides(section, tier):
    """Refuse an override of a <tier> entry of another search section, which this tier does not read (it would be a
    silent no-op): the tier's values live in its own section. (Engine-hard-coded keys and pinned inputs are the section's
    PROTECTED_KEYS, which config.py itself refuses to override.)"""
    c = cfg()
    for o in c.overrides:
        key = o[0]
        sec = key.split('[', 1)[0].partition('.')[0]
        if sec.startswith('search') and sec != section and f'[{tier}' in key:
            raise refusal(f'{key}: the {tier} tier reads its values from config section {section}, not {sec} - override '
                          f'{section}.<KEY> instead (exopipe3 config --section {section})')


def production_guard(out, extra_roots, run_dry):
    """While paths.PRODUCTION_WRITES is False, refuse an --out under a production root (paths.PRODUCTION_ROOTS and this
    tier's own production trees, spec G3/K3 - e.g. paths.SNAPSHOT_FLEET_OUT is not in PRODUCTION_ROOTS) - unless the run's
    own allowance key opens it (CFG.run_writes_allowed: a per-hour chain step's key in paths.PRODUCTION_WRITES_ALLOWED; no
    key = the flag alone). A dry run writes nothing and is allowed."""
    c = cfg()
    if run_dry or c.paths.PRODUCTION_WRITES or c.run_writes_allowed(out):
        return
    real = os.path.realpath(out)
    for root in tuple(c.paths.PRODUCTION_ROOTS) + tuple(extra_roots):
        r = os.path.realpath(root)
        if real == r or real.startswith(r.rstrip('/') + '/'):
            raise refusal(f'--out {out} is under the production root {root}, paths.PRODUCTION_WRITES is False '
                          f'(refactor window) and paths.PRODUCTION_WRITES_ALLOWED does not open it to {c.allow_key!r}: '
                          f'pass --out to a parity/scratch root')


def site_python(key):
    """The site interpreter of ``key`` (core.legacy.interpreter; vocabulary default/flow/py36/casa/tess); refuses when the
    key is unset or the interpreter is not on this node."""
    from exopipe.phase3.core import legacy
    py = legacy.interpreter(key)
    if not os.path.exists(py):
        raise refusal(f'site PYTHON[{key!r}] = {py} does not exist on {socket.gethostname()}')
    return py


def free_gb(path):
    p = path
    while p and not os.path.exists(p):
        p = os.path.dirname(p)
    st = os.statvfs(p or '/')
    return st.f_bavail * st.f_frsize / 2 ** 30


def wait_free(path, need_gb, wait_s, what):
    """A node condition: free space on ``path``'s filesystem >= need_gb, waiting up to wait_s; else an ERROR (retryable,
    never a refusal or a done state - INCIDENT-FAST-FULL-SILENT-SHIPPING-FAILURES)."""
    t0 = time.time()
    while True:
        f = free_gb(path)
        if f >= need_gb:
            return f
        if time.time() - t0 >= wait_s:
            raise RuntimeError(f'{what}: only {f:.0f} GB free on the filesystem of {path} (need {need_gb} GB) - a node '
                               f'condition, not a result: retry on a node with room')
        time.sleep(min(60, max(1, wait_s)))


_MD5 = {}


def md5_file(path):
    st = os.stat(path)
    key = (path, st.st_size, st.st_mtime_ns)
    if key not in _MD5:
        h = hashlib.md5()
        with open(path, 'rb') as f:
            for blk in iter(lambda: f.read(1 << 20), b''):
                h.update(blk)
        _MD5[key] = h.hexdigest()
    return _MD5[key]


def git_head(path):
    try:
        return subprocess.run(['git', '-C', path, 'rev-parse', '--short', 'HEAD'], capture_output=True, text=True,
                              timeout=20).stdout.strip() or 'unknown'
    except Exception:
        return 'unknown'


def has_tests(cls):
    from exopipe.phase3.core import validate
    try:
        validate.tests_for(cls)
        return True
    except KeyError:
        return False


def _untested(u, cls, path, n=1):
    """A product of a class with no registered content test REFUSES the unit (README 4: every class written has a content
    test; review 2026-10-13 - was a note, so a missing test module passed silently)."""
    u.meta.setdefault('untested_products', []).append({'path': os.path.abspath(path), 'class': cls, 'n': n})
    u.check(f'content_test_registered:{cls}', False, value=n, cls=cls, path=path,
            detail=f'no content test registered for product class {cls!r} ({n} file(s), e.g. {path})')


def record_output(u, path, cls, **ctx):
    """add_output when the class has a registered content test; otherwise the unit is refused (_untested)."""
    if has_tests(cls):
        return u.add_output(path, cls, **ctx)
    _untested(u, cls, path)
    return None


def record_outputs(u, paths, cls, **ctx):
    """record_output for many files of one class; without a registered test the unit is refused (one check)."""
    paths = list(paths)
    if not paths:
        return 0
    if has_tests(cls):
        for p in paths:
            u.add_output(p, cls, **ctx)
        return len(paths)
    _untested(u, cls, paths[0], n=len(paths))
    return len(paths)


def precheck(u, path, cls, label='pre-publish'):
    """Run the class's content tests on a file without recording it as an output (the verify stage, before publish)."""
    from exopipe.phase3.core import validate
    if not has_tests(cls):
        _untested(u, cls, path)
        return False
    ok = True
    for r in validate.run(cls, path):
        u.check(f"{label}:{r['name']}", r['passed'], value=r['value'], detail=r['detail'], cls=cls, path=path)
        ok = ok and r['passed']
    return ok


def record_failure(run, name, exc, **meta):
    """A unit that raised BEFORE its record was opened (preflight: an unreadable header, the exclusion list, no scratch root)
    is recorded with that outcome - refused (Refusal), no-input (NoInput) or error - so the run's exit code and records show
    it (README 3-4). Before the review fix (2026-10-13) it was only printed: the unit was missing from the run and the exit
    code ignored it (0 when the other units were done, 3 when it was the only one)."""
    if any(u.name == name for u in list(run.units)):
        return
    try:
        with run.unit(name, **meta):
            raise exc
    except Exception:                    # errors re-raise from the record's __exit__ (status 'error', record written)
        pass


def dry_exit(run, what='unit(s)'):
    """Exit code of a dry run (the plan): 2 when any planned unit would be refused by a gate, 3 when every unit has no
    input, else 0 - the same rule as record.Run.exit_code, with 'planned' counted as done."""
    by = {}
    for u in run.units:
        by[u.status] = by.get(u.status, 0) + 1
    print(f'\ndry run: {len(run.units)} {what}: ' + ', '.join(f'{k} {v}' for k, v in sorted(by.items())))
    st = [u.status for u in run.units]
    if not st or all(x == 'no-input' for x in st):
        return 3
    return 2 if 'refused' in st else 0


def legacy_call(target, args, python, env, log, unit=None, cwd=None, module=False):
    """core.legacy.run (the ONE child runner: site interpreter, inherited P3_* cleared, parity guard, child code
    fingerprint into the unit record) with ``env`` (None values dropped). The outcome is decided by the caller from the
    files and the exit status, never from log text (refusal_text=())."""
    from exopipe.phase3.core import legacy
    if log:
        os.makedirs(os.path.dirname(os.path.abspath(log)), exist_ok=True)
    return legacy.run(target, list(args), python=python, module=module,
                      env={k: str(v) for k, v in env.items() if v is not None}, cwd=cwd, log=log, unit=unit,
                      refusal_codes=(), refusal_text=())


def log_tail(path, n=5):
    try:
        with open(path, 'rb') as f:
            f.seek(0, 2)
            f.seek(max(0, f.tell() - 20000))
            lines = f.read().decode('utf-8', 'replace').strip().splitlines()
        return ' | '.join(lines[-n:])
    except OSError:
        return ''


def copy_tree(src, dst):
    """rsync -a semantics for one item: a directory is merged into dst (files replaced, extra files kept), a file replaced;
    file mtimes preserved. Every file goes through core/placement: copied to a temporary file beside its destination, its
    size and md5 checked against its source, then placed with the replaced file's group, mode and ACL or the directory's
    rule for a new one (not src's mode, as rsync -a would keep it); a new directory takes its parent's rule
    (placement.copy_tree). A copy that differs (CopyNotVerified) or a placement refusal (PlacementRefusal) leaves no
    temporary file; in a directory it removes what the copy made (new directories and files) and names the files it had
    already replaced."""
    from exopipe.phase3.core import placement
    if os.path.isdir(src):
        placement.copy_tree(src, dst, times=True, merge=True)
    else:
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        placement.sweep([dst])          # a killed earlier copy's temporary file (not modified for an hour)
        placement.copy(src, dst, times=True)


# ---------------------------------------------------------------------------------------------------------------------
# Leases (DESIGN 11.7 "named leases declared per step in config"; the runner has none yet, so the step holds them)
# ---------------------------------------------------------------------------------------------------------------------

def mem_total_gb():
    with open('/proc/meminfo') as f:
        for line in f:
            if line.startswith('MemTotal:'):
                return int(line.split()[1]) / 2 ** 20
    return 0.0


def lease_root(out_root):
    """Where lease files live: search_sublst.LEASE_ROOT, else <runner.JOBS_ROOT>/_leases; in a parity run (write guard
    active) <out>/_leases, the only shared place the guard allows."""
    c = cfg()
    root = c.search_sublst.LEASE_ROOT or os.path.join(c.runner.JOBS_ROOT, '_leases')
    try:
        from exopipe.phase3.core import guard
        if guard.active() and not guard.is_allowed(root):
            root = os.path.join(os.path.realpath(out_root), '_leases')    # one place for every spelling of --out
    except Exception:
        pass
    return root


class Lease:
    """A named lease held by one unit, with heartbeats; holders are files <root>/<name>/holders/<id>.json written under a
    mkdir lock (atomic on Lustre). Modes:
      'node-memory': at most ``capacity`` live holders (a per-node counting lease, name carries the host);
      'lst-mutex'  : every live holder has the same ``group`` (today's search slot: one LST's searches at a time).
    A holder is stale when, on this host, its pid is gone, or when its heartbeat is older than stale_s; stale holders
    are removed by the next taker (NOCAT:41-42 reclaimed a slot whose owner process was gone)."""

    def __init__(self, root, name, mode, group='', capacity=1, poll_s=120, wait_s=0, heartbeat_s=60, stale_s=900,
                 info=None):
        self.dir = os.path.join(root, name)
        self.hdir = os.path.join(self.dir, 'holders')
        self.mode, self.group, self.capacity = mode, group, int(capacity)
        self.poll_s, self.wait_s, self.heartbeat_s, self.stale_s = poll_s, wait_s, heartbeat_s, stale_s
        self.host = socket.gethostname()
        self.id = f'{self.host}_{os.getpid()}_{utc_stamp()}_{uuid.uuid4().hex[:8]}'
        self.path = os.path.join(self.hdir, f'{self.id}.json')
        self.info = dict(info or {})
        self._stop = threading.Event()
        self._thread = None
        self.waited_s = 0.0

    # -- lock ----------------------------------------------------------------------------------------------------------
    @contextlib.contextmanager
    def _lock(self):
        os.makedirs(self.hdir, exist_ok=True)
        lk = os.path.join(self.dir, '.lock')
        t0 = time.time()
        while True:
            try:
                os.mkdir(lk)
                break
            except FileExistsError:
                try:
                    if time.time() - os.stat(lk).st_mtime > 120:      # a lock older than 2 min is a dead taker's
                        os.rmdir(lk)
                        continue
                except FileNotFoundError:
                    continue
                if time.time() - t0 > 600:
                    raise RuntimeError(f'lease lock {lk} held for more than 600 s')
                time.sleep(0.2)
        try:
            yield
        finally:
            try:
                os.rmdir(lk)
            except OSError:
                pass

    def _holders(self):
        out = []
        for p in glob.glob(os.path.join(self.hdir, '*.json')):
            try:
                with open(p) as f:
                    h = json.load(f)
                h['_path'], h['_mtime'] = p, os.stat(p).st_mtime
            except (OSError, ValueError):
                continue
            out.append(h)
        return out

    def _stale(self, h):
        if h.get('host') == self.host:
            try:
                os.kill(int(h.get('pid', -1)), 0)
            except ProcessLookupError:
                return True
            except (PermissionError, ValueError, OverflowError):
                pass
        return time.time() - h['_mtime'] > self.stale_s

    def _admit(self, live):
        if self.mode == 'node-memory':
            return len(live) < self.capacity
        if self.mode == 'lst-mutex':
            return all(h.get('group') == self.group for h in live)
        return True

    def try_acquire(self):
        with self._lock():
            live = []
            for h in self._holders():
                if self._stale(h):
                    try:
                        os.remove(h['_path'])
                    except OSError:
                        pass
                else:
                    live.append(h)
            if not self._admit(live):
                return False, live
            rec = dict(self.info, host=self.host, pid=os.getpid(), group=self.group, mode=self.mode,
                       taken=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()))
            tmp = self.path + '.tmp'
            with open(tmp, 'w') as f:
                json.dump(rec, f)
            os.replace(tmp, self.path)
            return True, live

    def acquire(self, say=print):
        t0 = time.time()
        said = False
        while True:
            ok, live = self.try_acquire()
            if ok:
                self.waited_s = time.time() - t0
                self._thread = threading.Thread(target=self._beat, daemon=True)
                self._thread.start()
                return self
            if not said:
                say(f'lease {os.path.basename(self.dir)} ({self.mode}{", group " + self.group if self.group else ""}): '
                    f'waiting - held by {", ".join(sorted(h.get("unit", "?") + "@" + h.get("host", "?") for h in live))}')
                said = True
            if self.wait_s and time.time() - t0 >= self.wait_s:
                raise RuntimeError(f'lease {self.dir} not obtained within {self.wait_s} s (holders: '
                                   f'{", ".join(h.get("unit", "?") for h in live)})')
            time.sleep(self.poll_s)

    def _beat(self):
        while not self._stop.wait(self.heartbeat_s):
            try:
                os.utime(self.path)
            except OSError:
                pass

    def release(self):
        self._stop.set()
        try:
            os.remove(self.path)
        except OSError:
            pass

    def __enter__(self):
        return self.acquire()

    def __exit__(self, *exc):
        self.release()
        return False


def make_lease(section, out_root, unit, lst, reserve_gb=None):
    """The lease of one unit from a config section with LEASE, MEM_RESERVE_GB, NODE_MEM_MARGIN_GB, LEASE_* keys."""
    s = getattr(cfg(), section)
    mode = s.LEASE
    if mode == 'none':
        return None
    if mode not in ('node-memory', 'lst-mutex'):
        raise refusal(f'{section}.LEASE = {mode!r}: node-memory, lst-mutex or none')
    reserve = float(reserve_gb if reserve_gb is not None else s.MEM_RESERVE_GB)
    host = socket.gethostname()
    if mode == 'node-memory':
        cap = int(max(0.0, mem_total_gb() - s.NODE_MEM_MARGIN_GB) // reserve) if reserve > 0 else 10 ** 6
        if cap < 1:
            raise refusal(f'{host}: {mem_total_gb():.0f} GB of memory less the {s.NODE_MEM_MARGIN_GB} GB margin holds no '
                          f'{reserve:.0f} GB unit ({section}.MEM_RESERVE_GB)')
        name = f'{section}-mem-{host}'
    else:
        cap = 1
        name = f'{section}-slot'
    return Lease(lease_root(out_root), name, mode, group=lst, capacity=cap, poll_s=s.LEASE_POLL_S, wait_s=s.LEASE_WAIT_S,
                 heartbeat_s=s.LEASE_HEARTBEAT_S, stale_s=s.LEASE_STALE_S, info={'unit': unit, 'reserve_gb': reserve})


# =====================================================================================================================
# the sub-LST tier
# =====================================================================================================================

def add_arguments(p):
    g = p.add_argument_group('tier sublst (search --tier sublst)')
    g.add_argument('--sublst-arm', choices=('A', 'B', 'BI'), default=None,
                   help='residual tree searched: A = tenmin_root, B = tenmin_root_x2 (the production set), BI = B with '
                        'injections (default search_sublst.ARM); sets the label SLST<hh><arm> and <out>/search_<arm>/')
    g.add_argument('--sublst-keep-attempt', action='store_true',
                   help='keep the node-local attempt dir after a published success (default: removed, as SP:57)')
    g.add_argument('--promote-plan', default=None, metavar='DIR',
                   help='the 10-minute switch (--stages promote, or promote-plan to carry unchanged md5s): the directory '
                        'of a promote-plan run, its files checked by sha256 (lib/search/sublst_switch)')


def default_out(args):
    return cfg().paths.SUBLST_ROOT            # published copies under <root>/search_<arm>/ (SP:24)


def _arm(args):
    return getattr(args, 'sublst_arm', None) or cfg().search_sublst.ARM


def _label(lst, arm):
    return cfg().search_sublst.RUN_LABEL.format(hh=lst[:2], arm=arm, lst=lst)


def _unit_name(arm, cell, stokes, date=None):
    return f'sublst-{arm}_{cell}_{stokes}' + (f'_{date}' if date else '')


def tree_root(arm):
    c = cfg()
    return os.path.join(c.paths.SUBLST_ROOT, c.search_sublst.TREE_SUBDIRS[arm])


def coadd_root(lst):
    c = cfg()
    return os.path.join(c.paths.SUBLST_ROOT, c.search_sublst.COADD_SUBDIR.format(lst=lst))


def expand_units(args):
    """[(cell, lst, band, stokes, date_or_None)] in pass order (LST, night, SEARCH_ORDER, STOKES_ORDER).

    --cells tokens: an LST-band cell 09h_18MHz (every night: the intermittent pass; patterns 09h_* over the 18 bands), a unit
    name 09h_18MHz_V / sublst-B_09h_18MHz_V (that Stokes), or a NIGHT CELL (core.cells.parse_night_cell) 09h_2025-01-02 (every
    band, that night) / 09h_2025-01-02_18MHz (one band, that night) = the per-hour, incremental search. --lsts 09h = every band
    of the LST. --epochs 09h_2025-01-02 (the common per-hour selector, core.cells.expand_epochs) = every band of that night;
    with --cells/--lsts also given, those only filter the bands. --scopes / --stokes / --exclude-cells filter."""
    from exopipe.phase3.core import cells as C
    s = cfg().search_sublst
    bands = tuple(s.BANDS)
    universe = tuple(f'{l}_{b}' for l in C.LSTS for b in bands)
    scopes = set(C.expand(getattr(args, 'scopes', None))) if getattr(args, 'scopes', None) else None
    stokes_all = tuple(s.STOKES_ORDER)
    want_st = [x.strip() for x in str(getattr(args, 'stokes', None) or '').replace('VI', 'V,I').replace('IV', 'I,V')
               .split(',') if x.strip()]
    for x in want_st:
        if x not in ('I', 'V'):
            raise refusal(f'--stokes {x}: I or V')
    excl = set(C.expand(getattr(args, 'exclude_cells', None), universe=universe, kind='cell')) \
        if getattr(args, 'exclude_cells', None) else set()

    def need_epochs():
        if s.EPOCHS_MODE != 'incremental':
            raise refusal(f'per-hour sub-LST search (a night cell or --epochs): search_sublst.EPOCHS_MODE = '
                          f'{s.EPOCHS_MODE!r} (spec G4); "incremental" searches one night of a cell appended to its '
                          f'published attempt')

    def band_ok(tok, band):
        if band not in bands:
            raise refusal(f'{tok}: band {band} is not searched in the sub-LST tier (bands: {", ".join(bands)})')

    items = []           # (cell, stokes or None, date or None)
    for tok in (C.expand(args.cells, universe=universe, kind='sub-LST cell') if getattr(args, 'cells', None) else []):
        m = _CELL_RE.match(tok)
        if m:
            band_ok(tok, m['band'])
            if m['date']:
                need_epochs()
            items.append((f'{m["lst"]}_{m["band"]}', m['stokes'], m['date']))
            continue
        try:
            lst, date, sb = C.parse_night_cell(tok)
        except ValueError:
            raise refusal(f'{tok!r}: not a sub-LST item (<LST>_<band>[_<S>], or a night cell <LST>_<YYYY-MM-DD>[_<band>]; '
                          f'bands {", ".join(bands)})')
        need_epochs()
        if sb:
            band_ok(tok, sb)
        for b in ([sb] if sb else bands):
            items.append((f'{lst}_{b}', None, date))
    if getattr(args, 'lsts', None):
        for lst in C.expand(args.lsts, universe=C.LSTS, kind='LST'):
            for b in bands:
                items.append((f'{lst}_{b}', None, None))
    if getattr(args, 'epochs', None):
        need_epochs()
        filt = {}
        for cell, st, d in items:
            if d is None:
                filt.setdefault(cell, set()).add(st)
        items = [it for it in items if it[2] is not None]
        for tok in C.expand_epochs(args.epochs):
            lst, date = C.parse_epoch(tok)
            for b in bands:
                cell = f'{lst}_{b}'
                if filt and cell not in filt:
                    continue
                for st in sorted(filt.get(cell, {None}), key=str):
                    items.append((cell, st, date))
    if not items:
        raise refusal('tier sublst needs --cells, --lsts or --epochs (nothing selected)')
    out, seen = [], set()
    for cell, st, date in items:
        lst, band = cell.split('_', 1)
        if cell in excl or (scopes and band not in scopes):
            continue
        for S in ([st] if st else stokes_all):
            if want_st and S not in want_st:
                continue
            key = (cell, S, date)
            if key not in seen:
                seen.add(key)
                out.append((cell, lst, band, S, date))
    order = {b: i for i, b in enumerate(s.SEARCH_ORDER)}
    sto = {x: i for i, x in enumerate(s.STOKES_ORDER)}
    out.sort(key=lambda t: (t[1], t[4] or '', order.get(t[2], 99), sto.get(t[3], 9)))
    return out


def _windows(tree_cell, band, stokes):
    keys = []
    for p in sorted(glob.glob(os.path.join(tree_cell, 'subtracted', f'*_{stokes}_sub_{band}.fits'))):
        m = re.search(r'(\d{4}-\d\d-\d\d(?:T\d\d)?)_[IV]_sub_', os.path.basename(p))
        if m:
            keys.append(m.group(1))
    return keys


def _cards(path, *keys):
    from exopipe.phase3.core import record
    c = record.fits_primary_cards(path)
    return {k: c.get(k) for k in keys}


def perhour_own_record(run, unit):
    """In a rerun of the per-hour chain's own sub-LST search step (this run holds PERHOUR_KEY, not --fresh): ``unit``'s last
    record under this --out when it is that step's own 'done' (a run holding PERHOUR_KEY), else None. A unit the hour
    refused, failed or never reached has no done record and is judged as in a first run; a unit published without a done
    record (a crash between the publish and the record) still refuses (fail closed). preflight stands the unit only when,
    in addition, every window of its night is in the published image ledger and perhour_stand_refusal finds nothing."""
    if run.fresh or getattr(cfg(), 'allow_key', None) != PERHOUR_KEY:
        return None
    from exopipe.phase3.core import record as R
    try:
        rec = R.load_record(run.out_root, run.step, unit)
    except (OSError, ValueError):
        return None
    if rec is None or rec.get('status') != 'done' or rec.get('allow_key') != PERHOUR_KEY:
        return None
    return rec


def perhour_own_done(run, unit):
    """The run id of perhour_own_record(run, unit), or None."""
    rec = perhour_own_record(run, unit)
    return (rec.get('run_id') or '(no run id)') if rec else None


# THE GROUPED-NIGHT GATE of a per-hour append (the refactor chat 2026-12-22, PR 295; Gregg's standing rule that a new night
# does not change earlier verdicts: a grouped night is judged again only by the audit pass, ruling 4 of
# R-GREGG-20261112-PER-HOUR-STEPS-SIX-RULINGS, not built). The append of night N of LST L to the cell C (<cell>_<Stokes>)
# REFUSES when the present 10-minute grouping holds N of L from a night directory whose night pass read windows of N from C
# (its night view's manifest, lib/catalog/night_view.py: image rows of N in C's view) while C's published image ledger holds
# no window of N: the cell was replaced since (the 10-minute switch), and the append would put into it a night the grouping
# already holds from its night directory. A cell the night pass read no window of N from (refused or not searched then; a
# retry of the hour searches it late) appends as before, and its unit's record carries meta late_for_grouping (every night
# directory of the night with its view manifest's path and sha256) so the audit pass can list the late searches; the
# grouping takes their rows only at that pass. The grouping's record is one file (Run_SLSTB.group.json) that every group
# run overwrites: a record whose latest run is not done does not stop the search of every LST - the night is then judged
# by the record's input_nights (when it lists them) together with the LST's own night directory of the night on disk.
GROUPED_GATE = 'epoch.not_grouped_elsewhere'
_GROUPED_CACHE = {}


def _grouping_nights(gdir):
    """{Stokes: dict(status, path, nights=[(LST, night directory), ...])} of the LATEST group run of each Stokes recorded
    under <gdir>/_records/catalog (status: the run's, any; nights: meta input_nights, [] when the record lists none - a
    grouping of the all-nights catalogs only, or a run that stopped before its input), or raises ValueError naming what
    cannot be read: an unreadable record file (never skipped: the latest run could be the one skipped), a Stokes with no
    group run while the other has one, an input_nights that is present but not a list of [LST, directory] pairs. {} when
    the directory holds no group record (no grouping)."""
    rdir = os.path.join(gdir, '_records', 'catalog')
    files = sorted(glob.glob(os.path.join(rdir, '*.json')))
    stamp = tuple((p, os.stat(p).st_mtime_ns, os.stat(p).st_size) for p in files)
    if _GROUPED_CACHE.get(gdir, (None,))[0] == stamp:
        return _GROUPED_CACHE[gdir][1]
    from exopipe.phase3.lib.catalog import grouping_stage as GS
    latest = {}
    for p in files:
        try:
            with open(p) as f:
                r = json.load(f)
            meta = r.get('meta') or {}
        except (OSError, ValueError, AttributeError) as e:
            raise ValueError(f'the grouping record {p} cannot be read ({type(e).__name__}: {e})')
        if meta.get('stage') != GS.STAGE:
            continue
        for S in meta.get('stokes') or ():
            k = (r.get('finished') or '', p)
            if S in ('I', 'V') and k > latest.get(S, (('', ''),))[0]:
                latest[S] = (k, r)
    if not latest:
        out = {}
    elif sorted(latest) != ['I', 'V']:
        raise ValueError(f'{rdir} records a group run of Stokes {", ".join(sorted(latest))} only')
    else:
        out = {}
        for S, ((fin, p), r) in latest.items():
            nights = (r.get('meta') or {}).get('input_nights')
            if nights is None:
                nights = []                   # listed none (grouping_stage writes the key only with night directories)
            if not isinstance(nights, list) or not all(isinstance(x, (list, tuple)) and len(x) == 2
                                                       and all(isinstance(y, str) and y for y in x) for x in nights):
                raise ValueError(f'the latest group run of Stokes {S} ({p}) records input_nights that are not a list of '
                                 f'[LST, night directory] pairs: {str(nights)[:200]}')
            out[S] = dict(status=r.get('status'), path=p, nights=[tuple(x) for x in nights])
    _GROUPED_CACHE[gdir] = (stamp, out)
    return out


def grouped_night_refusal(lst, night, arm, ledger, job):
    """(refusal or None, detail, late) of the gate GROUPED_GATE for the per-hour append of ``night`` of ``lst`` to the
    published cell ``job`` (<cell>_<Stokes>) whose image ledger ``ledger`` holds no window of the night (the caller's
    epoch.not_yet_searched passed). Every LST, no list. The night directories that hold the night: those the 10-minute
    grouping's latest run of either Stokes recorded (meta input_nights; the I and V lists may differ) whose gate record
    frozen_state.json names this night, and - when that latest run is not done - also the LST's own night directory of the
    night on disk (catalog_sublst.NIGHT_DIR). It REFUSES when the night pass of ANY of them read image rows of the night from
    ``job`` (its night view manifest <night dir>/_side/night_view/night_view.json: jobs[job].records['v_deep_images.csv'] =
    [rows, rows of the night]), and when that cannot be told: paths.TRANSIENTS_ROOT not visible on this node, a grouping
    record that cannot be read or is malformed (_grouping_nights), a recorded night directory of the LST whose gate record
    cannot be read, a night directory of the night whose view manifest cannot be read or is not the view of this night, or
    no grouping record while night directories of the LST exist.
    It PASSES, for a named reason, when: the search arm is not the catalog's (catalog_sublst.ARM: no grouping reads its
    cells); NO GROUPING YET - the grouping directory holds no group record at all and the LST has no night directory (no
    night of it can be grouped); no night directory holds the night (the grouping holds other nights of the LST, or none:
    its all-nights catalog only); every night directory of the night read no window of it from ``job`` (absent from the
    view, or no image row of the night in it) - a LATE search: ``late`` is then [dict(night_dir, manifest,
    manifest_sha256, view_rows)] for the unit's record (meta late_for_grouping), else []."""
    c = cfg()
    from exopipe.phase3.lib.catalog import grouping_stage as GS
    cs = c.catalog_sublst
    if arm != cs.ARM:
        return None, f'arm {arm} is not the catalog\'s arm {cs.ARM}: no 10-minute grouping reads its cells', []
    troot = c.paths.TRANSIENTS_ROOT
    gdir = GS.sublst_dir(c)
    head = f'{GROUPED_GATE}: the per-hour append of {lst} {night} (published image ledger {ledger}, no window of the night)'
    if not os.path.isdir(troot):
        return (f'{head}: paths.TRANSIENTS_ROOT {troot} is not visible on {socket.gethostname()}, so whether the 10-minute '
                f'grouping holds the night cannot be read - REFUSING'), None, []
    own = sorted(glob.glob(cs.NIGHT_DIR.format(transients_root=troot, lst=lst, arm=cs.ARM, night='*')))
    try:
        by_s = _grouping_nights(gdir)
    except (OSError, ValueError) as e:
        return f'{head}: the 10-minute grouping {gdir} cannot be read: {e} - REFUSING', None, []
    if not by_s:
        if own:
            return (f'{head}: the 10-minute grouping {gdir} holds no group record, but {len(own)} night director(ies) of '
                    f'{lst} exist ({", ".join(own[:3])}{" ..." if len(own) > 3 else ""}): a grouping is expected and cannot '
                    f'be read - REFUSING'), None, []
        return None, (f'no grouping yet: {gdir} holds no group record and {lst} has no night directory '
                      f'({cs.NIGHT_DIR}): no night of {lst} can be grouped'), []
    undone = sorted(f'{S}: {x["status"]!r} ({x["path"]})' for S, x in by_s.items() if x['status'] != 'done')
    src = (f'the 10-minute grouping {gdir}' if not undone else
           f'the 10-minute grouping {gdir} (latest run not done - {"; ".join(undone)}: judged by its recorded '
           f'input_nights and the night directory of the night on disk)')
    dirs = sorted({D for x in by_s.values() for L, D in x['nights'] if L == lst})
    holding = []
    for D in dirs:
        try:
            with open(os.path.join(D, 'frozen_state.json')) as f:       # incremental_sublst.GATE_RECORD
                held = json.load(f).get('night')
        except (OSError, ValueError, AttributeError) as e:
            return (f'{head}: {src} holds a night of {lst} from {D}, whose gate record frozen_state.json cannot be read '
                    f'({type(e).__name__}: {e}): which night it holds cannot be told - REFUSING'), None, []
        if held == night:
            holding.append(D)
    mine = cs.NIGHT_DIR.format(transients_root=troot, lst=lst, arm=cs.ARM, night=night)
    if undone and os.path.isdir(mine) and os.path.realpath(mine) not in {os.path.realpath(D) for D in holding}:
        holding.append(mine)
    from exopipe.phase3.lib.catalog import night_view as NV
    late = []
    for D in holding:
        mp = os.path.join(D, '_side', 'night_view', NV.MANIFEST)     # catalog/tier_sublst.py Stage.src: <night dir>/_side/night_view
        try:
            with open(mp, 'rb') as f:
                raw = f.read()
            man = json.loads(raw)
            if man.get('night') != night or man.get('mode') != 'night' or not isinstance(man.get('jobs'), dict):
                raise ValueError(f'not the night view of {night} (night {man.get("night")!r}, mode {man.get("mode")!r}, '
                                 f'jobs {type(man.get("jobs")).__name__})')
            got = man['jobs'].get(job)
            rows = None if got is None else got['records']['v_deep_images.csv']
            if rows is not None and not (isinstance(rows, list) and len(rows) == 2 and all(isinstance(x, int) for x in rows)):
                raise ValueError(f'jobs[{job!r}] records v_deep_images.csv {rows!r}: not [rows, rows of the night]')
        except (OSError, ValueError, AttributeError, KeyError, TypeError) as e:
            return (f'{head}: {src} holds the night {night} of {lst} from {D}, whose night view manifest {mp} cannot be '
                    f'read ({type(e).__name__}: {e}): whether its night pass read {job} cannot be told - REFUSING'), None, []
        if rows and rows[1] > 0:
            return (f'{head}: {src} holds the night {night} of {lst} from the night directory {D}, whose night pass read '
                    f'{rows[1]} image row(s) of the night from {job} ({mp}), and the published image ledger {ledger} holds '
                    f'no window of it (the published cell was replaced since the night was grouped): appending it would '
                    f'put into the cell a night the grouping already holds. A grouped night is judged again only by the '
                    f'audit pass (ruling 4 of R-GREGG-20261112-PER-HOUR-STEPS-SIX-RULINGS, not built) - REFUSING'), None, []
        late.append(dict(night_dir=D, manifest=mp, manifest_sha256=hashlib.sha256(raw).hexdigest(), view_rows=rows))
    if late:
        return None, (f'{src} holds the night {night} of {lst} from {len(late)} night director(ies) '
                      f'({", ".join(x["night_dir"] for x in late)}), but no night pass of them read a window of it from '
                      f'{job} (' + '; '.join(f'{"absent from" if x["view_rows"] is None else "no image row of the night in"} '
                                             f'{x["manifest"]}' for x in late)
                      + '): a late search of the cell (refused or not searched then); recorded as meta late_for_grouping '
                        'for the audit pass, which alone takes its rows into the grouping'), late
    tail = '' if not undone else f'; {lst} has no night directory of {night} on disk ({mine})'
    return None, ((f'{src} holds {len(dirs)} night director(ies) of {lst}, none of them of {night}' if dirs else
                   f'{src} holds no night of {lst} (its all-nights catalog only)') + tail), []


def _coadd_inputs(coadd, band):
    """The co-add files a search of the cell reads: the I R0 / R075 and V R0 Masters, the primary beam (a cell with the empirical
    beam: all its maps), the weights and the search-tier table (residuals_provisional.csv)."""
    from exopipe.phase3.lib.masters import pb_apply as PB
    cf = os.path.join(coadd, 'coadd_final')
    new = [PB.deep_pb_name(band, 'R0', 'V')] + [PB.peak_pb_name(band, r) for r in ('R0', 'R075')]
    pbs = [PB.deep_pb_name(band, 'R0')] + [n for n in new if os.path.exists(os.path.join(cf, n))]
    return [os.path.join(cf, f'I_deep_Taper_R0_{band}.fits'), os.path.join(cf, f'I_deep_Taper_R075_{band}.fits'),
            os.path.join(cf, f'V_deep_Taper_R0_{band}.fits')] + [os.path.join(cf, n) for n in pbs] + [
            os.path.join(cf, 'weights.csv'), os.path.join(coadd, 'residuals_provisional.csv')]


def perhour_stand_refusal(run, rec, plan):
    """Why the night of a per-hour unit whose last record is the hour's own done search (``rec``) must NOT stand in a rerun,
    or None. The published rows are the night's search only while what it was searched from is unchanged (PR 254 review):
      - the night is admitted now (a night excluded since its search refuses: exclusion is total, Gregg's standing rule);
      - no full search of the cell (the unit without a date) holds a record newer than ``rec`` (a --fresh run republished
        the cell: its rows are no longer the hour's);
      - the night's inputs now are exactly the recorded ones, each with its recorded fingerprint (record.same_fingerprint):
        the night's residuals (for Stokes V, its V and I residuals), the window Masters (bin_masters/), the co-add files
        (_coadd_inputs) and, for Stokes V, the v110 null tables. A frames rerun that rewrote a residual, a window Master
        installed since, or a reinstalled Master refuses. The cell's other nights (another per-hour item of the LST adds
        its residuals to the same tree), frames.csv, data_decisions.csv (the exclusion is checked above) and the code (a
        retry runs on the code of a fix by design) are not compared."""
    from exopipe.phase3.core import record as R
    date, stokes, band = plan['date'], plan['stokes'], plan['band']
    if date not in (plan['admitted'] or []):
        return (f'{date} is excluded now, or refused by Phase 2 (not in the admitted nights of {plan["lst"]} {band})')
    try:
        full = R.load_record(run.out_root, run.step, _unit_name(plan['arm'], plan['cell'], stokes))
    except (OSError, ValueError) as e:
        return f'the record of the full search of {plan["cell"]} {stokes} cannot be read ({e})'
    if full is not None and str(full.get('finished', '')) > str(rec.get('finished', '')):
        return (f'the full search {full.get("run_id")} of {plan["cell"]} {stokes} ({full.get("status")}, finished '
                f'{full.get("finished")}) is newer than the hour\'s own search')
    sub = os.path.abspath(os.path.join(plan['tree'], 'subtracted'))
    bm = os.path.abspath(os.path.join(plan['tree'], 'bin_masters'))
    pols = ('I',) if stokes == 'I' else ('V', 'I')
    pat = re.compile(rf'{re.escape(date)}T\d\d_([IV])_sub_{re.escape(band)}\.fits')
    s = cfg().search_sublst
    fixed = {os.path.abspath(p) for p in _coadd_inputs(plan['coadd'], band)
             + ([s.V110_NULL_TRIALS, s.V110_PA_NULL] if stokes == 'V' else [])}

    def nights_own(p):
        d, m = os.path.dirname(p), pat.fullmatch(os.path.basename(p))
        return p in fixed or d == bm or (d == sub and m is not None and m.group(1) in pols)
    now = {os.path.abspath(p) for p in glob.glob(os.path.join(sub, f'{date}T*_sub_{band}.fits'))
           + glob.glob(os.path.join(bm, '*.fits')) if nights_own(os.path.abspath(p))}
    now |= {p for p in fixed if os.path.exists(p)}
    recorded = {os.path.abspath(p): fp for p, fp in (rec.get('inputs') or {}).items()}
    was = {p for p in recorded if nights_own(p)}
    if now != was:
        return (f'the night\'s inputs differ from those of the hour\'s own search: new {sorted(now - was)[:3]}, gone '
                f'{sorted(was - now)[:3]}')
    for p in sorted(now):
        if not R.same_fingerprint(recorded[p], R.fingerprint(p)):
            return f'{p} changed since the hour\'s own search'
    return None


def stand(run, unit, plan):
    """Record ``unit`` skipped-valid WITHOUT opening it: no record is written (its done record stays as it is), the space gate
    is not consulted and no attempt or seed work is done. run_unit calls it after planning the unit again under the cell's
    lease (so a standing unit waits behind a search holding that lease; the lease file is written and removed), which is
    the only thing written for it."""
    from exopipe.phase3.core.record import UnitRecord
    u = UnitRecord(run, unit, dict(tier=TIER, cell=plan['cell'], stokes=plan['stokes'], arm=plan['arm'],
                                   label=plan['label'], date=plan['date']))
    u.status, u.reason = 'skipped-valid', plan['stand']
    run.units.append(u)
    return u


def preflight(args, run, cell, lst, band, stokes, date):
    """The plan of one unit: paths, windows, admitted nights, inputs, and the first gate that stops it (refuse / no-input).
    Reads only headers and directory listings."""
    from exopipe.phase3.core import exclusions
    c = cfg()
    s = c.search_sublst
    arm = _arm(args)
    if arm not in s.TREE_SUBDIRS:
        raise refusal(f'arm {arm}: no tree in search_sublst.TREE_SUBDIRS ({", ".join(s.TREE_SUBDIRS)})')
    label = _label(lst, arm)
    tree = os.path.join(tree_root(arm), cell)
    coadd = os.path.join(coadd_root(lst), cell)
    pub = os.path.join(run.out_root, s.PUBLISH_SUBDIR.format(arm=arm), f'{cell}_{stokes}')
    plan = dict(cell=cell, lst=lst, band=band, stokes=stokes, arm=arm, label=label, tree=tree, coadd=coadd, publish=pub,
                date=date, inputs=[], gates=[], refuse=None, noinput=None, stand=None, included_dates=None, nonmember_nights=None,
                windows=[],
                admitted=[], excluded_nights=[], phase2_refused={})

    def gate(name, ok, detail):
        plan['gates'].append((name, bool(ok), detail))
        return ok

    nowin = os.path.join(tree, 'NO_WINDOWS.txt')
    if os.path.exists(nowin):
        with open(nowin) as f:
            first = f.readline().strip()
        plan['noinput'] = f'NO_WINDOWS.txt: {first}'
        gate('tree.has_windows', False, plan['noinput'])
        return plan
    keys = _windows(tree, band, 'I')     # the engine's epoch list: the Stokes I windows (deep_search.py:1019-1022)
    plan['windows'] = keys
    if not gate('E5.epochs_found', bool(keys), f'{len(keys)} windows in {tree}/subtracted'):
        plan['refuse'] = (f'E5: ZERO epochs found under {tree}/subtracted (inputs missing/unshipped) - the engine refuses '
                          f'a 0-epoch cell')
        return plan
    if not gate('E6.min_epochs', len(keys) >= s.MIN_EPOCHS, f'{len(keys)} windows, minimum {s.MIN_EPOCHS}'):
        plan['noinput'] = f'P3-POLICY-SKIP: only {len(keys)} windows (minimum {s.MIN_EPOCHS}, cadence 10min)'
        return plan
    nights = sorted({k[:10] for k in keys})
    ex = exclusions.admission('sublst')
    plan['admitted'] = ex.admitted(lst, band, nights)
    plan['excluded_nights'] = ex.listed.excluded_constituents(lst, band, nights)
    plan['phase2_refused'] = {n: why for n in nights for why in [ex.refusal(lst, band, n)] if why}
    mI = os.path.join(coadd, 'coadd_final', f'I_deep_Taper_R0_{band}.fits')
    if not gate('E1.master_I', os.path.exists(mI), mI):
        plan['refuse'] = f'E1: no I master at {mI} - inputs missing or unshipped (the engine refuses the silent no-op)'
        return plan
    op = _cards(mI, 'COADDOP')['COADDOP']
    if not gate('E2.coaddop_I', op == s.MASTER_GEN, f'COADDOP={op!r}, required {s.MASTER_GEN!r}'):
        plan['refuse'] = f'E2: {mI} has COADDOP={op!r}, expected {s.MASTER_GEN!r} (superseded master generation)'
        return plan
    mV = os.path.join(coadd, 'coadd_final', f'V_deep_Taper_R0_{band}.fits')
    if os.path.exists(mV):
        opv = _cards(mV, 'COADDOP')['COADDOP']
        if not gate('E2.coaddop_V', opv == s.MASTER_GEN, f'COADDOP={opv!r}, required {s.MASTER_GEN!r}'):
            plan['refuse'] = f'E2: {mV} has COADDOP={opv!r}, expected {s.MASTER_GEN!r}'
            return plan
    elif stokes == 'V':
        gate('E33.master_V', False, f'no V master {mV}')
        plan['refuse'] = (f'E33: no V master at {mV} - no Stokes V residual can be built, and the engine refuses a run in '
                          f'which epochs entered the search and no image row was written (deep_search.py:2083-2091)')
        return plan
    rp = os.path.join(coadd, 'residuals_provisional.csv')
    if not gate('E14.search_tier_table', os.path.exists(rp), rp):
        plan['refuse'] = f'E14: residuals_provisional.csv missing at {rp} - the search-tier gate refuses the cell'
        return plan
    if stokes == 'V':
        nt = s.V110_NULL_TRIALS
        if not gate('G2.v110_null_trials', os.path.exists(nt), nt):
            plan['refuse'] = (f'G2/E30: v110 null-trial table {nt} missing on {socket.gethostname()} - the frozen V FP '
                              f'gate would crash and refuse the cell (K6)')
            return plan
        m = md5_file(nt)
        if not gate('G2.v110_null_trials_md5', m == s.V110_NULL_TRIALS_MD5, f'md5 {m}'):
            plan['refuse'] = f'G2: {nt} md5 {m} != pinned {s.V110_NULL_TRIALS_MD5} (a pin changes only by calibrate install)'
            return plan
        pa = s.V110_PA_NULL
        if os.path.exists(pa):
            m = md5_file(pa)
            if not gate('G2.v110_pa_null_md5', m == s.V110_PA_NULL_MD5, f'md5 {m}'):
                plan['refuse'] = f'G2: {pa} md5 {m} != pinned {s.V110_PA_NULL_MD5}'
                return plan
        else:
            gate('v110_pa_null', not s.PA_NULL_REQUIRED, f'{pa} missing: the PA term of v110 is dropped (B-68, today)')
            if s.PA_NULL_REQUIRED:
                plan['refuse'] = f'G2: {pa} missing and search_sublst.PA_NULL_REQUIRED is True'
                return plan
    from exopipe.phase3.lib.search import size_rule as SZ     # the LST's size / axis rule: search_sublst.SIZE_RULE_BY_LST,
    try:                                                      # the one mapping of the tier (R-GREGG-20261217-TENMIN-RESEARCH-
        rule = SZ.lst_rule(lst)                               # 9-LSTS-UNDER-ENVELOPE-SIZE-RULE)
        ok_, why_ = True, f'{SZ.lst_key(lst)} = {rule!r}'
    except RuntimeError as e:
        rule, ok_, why_ = None, False, str(e)
    plan['size_rule'] = rule
    if not gate('G2.size_rule_of_the_lst', ok_, why_):
        plan['refuse'] = f'G2: the size / axis rule of {lst} cannot be read: {why_}'
        return plan
    if rule == 'envelope':                # the size / axis rule's 10-minute calibration product (R-GREGG-20261022-ALL-APPROVED-...),
        try:                              # its floors and the imaging configuration it was calibrated on
            SZ.step_env_for('10min', size_rule_frames(arm), lst=lst, stokes=stokes)
            env_path, env_md5 = SZ.product('10min', stokes)
            ok_, why_ = True, f'{SZ.resolve(env_path)} md5 {env_md5}, frames {size_rule_frames(arm)}'
        except RuntimeError as e:
            ok_, why_ = False, str(e)
        if not gate('G2.size_envelope', ok_, why_):
            plan['refuse'] = f'G2: the size / axis rule cannot be applied: {why_}'
            return plan
    if date:                              # per-hour (incremental) mode
        inc = [k for k in keys if k[:10] == date]
        plan['included_dates'] = inc
        prev_led = os.path.join(pub, 'transients', f'Run_{label}', 'v_deep_images.csv')
        # a night IN the window Masters of the band (a group: of any member subband) is the batch chain's: its search is
        # the cell's full run (Gregg 2026-11-13). No-input only when the published image ledger shows that run searched
        # every window of the night; otherwise the full search owes it, and this refuses.
        from exopipe.phase3.lib.masters import sublst_nonmember as NM
        bm = NM.band_member(c.paths.SUBLST_ROOT, lst, band, date)
        if bm:
            why = NM.band_member_why(lst, date, band, bm)
            searched = set()
            if os.path.exists(prev_led):
                with open(prev_led, newline='') as f:
                    searched = {r['date'] for r in csv.DictReader(f)
                                if r.get('stokes') == stokes and str(r.get('date', ''))[:10] == date}
            left = sorted(set(inc) - searched)
            if not gate('epoch.member_searched_by_full_run', bool(searched) and not left,
                        f'{len(searched)} windows of {date} in {prev_led}' + (f'; not in it: {left}' if left else '')):
                plan['refuse'] = (f'{why}; but the published image ledger {prev_led} does not hold '
                                  + (f'its windows {left}' if searched else 'any window of the night')
                                  + ': the cell\'s full search (batch chain) has not covered the night - run it')
                return plan
            gate('epoch.not_in_window_masters', False, why)
            plan['noinput'] = f'{why}; its {len(searched)} windows are in the published image ledger {prev_led}'
            return plan
        gate('epoch.not_in_window_masters', True, 'the night is in no window Master of the band')
        if not gate('epoch.windows', bool(inc), f'{len(inc)} windows of {date}'):
            plan['noinput'] = f'no window of {date} in {tree}/subtracted (per-hour item {lst}_{date})'
            return plan
        from exopipe.phase3.core import v_state as VS
        if stokes == 'V' and VS.night_state(c.paths.SUBLST_ROOT, lst, date):     # its Stokes V waited: made after its Stokes I
            left = [k for k in inc if not os.path.exists(os.path.join(tree, 'subtracted', f'{k}_V_sub_{band}.fits'))]
            if not gate('epoch.stokes_v_made', not left, f'windows without a Stokes V residual: {left}'):
                plan['refuse'] = (f'windows {left} of {date} have no Stokes V residual in {tree}: the night\'s Stokes V waited '
                                  f'for a co-add and has not been made since (chain epoch-v)')
                return plan
        if not gate('epoch.published_attempt', os.path.exists(prev_led), prev_led):
            plan['refuse'] = (f'per-hour mode appends to the published attempt of {cell} {stokes}; none at {pub} - run the '
                              f'full search of the cell first')
            return plan
        with open(prev_led, newline='') as f:
            done = {r['date'] for r in csv.DictReader(f) if r.get('stokes') == stokes}
        dup = sorted(set(inc) & done)
        rec = perhour_own_record(run, _unit_name(arm, cell, stokes, date)) if dup and set(dup) == set(inc) else None
        if rec:                           # a rerun of the hour's own step: the night is in the published cell already
            own = rec.get('run_id') or '(no run id)'
            why = perhour_stand_refusal(run, rec, plan)
            if not gate('epoch.searched_by_this_hour', why is None,
                        why or f'all {len(inc)} windows of {date} are in {prev_led}; the unit\'s last record is the hour\'s '
                               f'own done search {own}; the night is admitted and its inputs are unchanged'):
                plan['untouched'] = date in plan['admitted']     # (a night excluded since: its done record does not stay)
                plan['refuse'] = (f'windows {dup} of {date} are already in the published attempt {pub} (the hour\'s own '
                                  f'search {own}), but {why}: a re-search of a night is a full run of the cell (--fresh), '
                                  f'never a second append')
                return plan
            plan['stand'] = (f'done by the hour\'s own sub-LST search {own}: the published image ledger {prev_led} holds '
                             f'all {len(inc)} windows of {date} (Stokes {stokes}), the night is admitted and its inputs are '
                             f'unchanged - a rerun of the hour\'s chain step does not append them again')
            return plan
        if not gate('epoch.not_yet_searched', not dup, f'already in the published image ledger: {dup}'):
            # every window is published and the night is admitted: a done record of the unit is still true, and stays
            plan['untouched'] = set(dup) == set(inc) and date in plan['admitted']
            plan['refuse'] = (f'windows {dup} of {date} are already in the published attempt {pub}: a re-search of a night '
                              f'is a full run of the cell (--fresh), never a second append')
            return plan
        why, detail, late = grouped_night_refusal(lst, date, arm, prev_led, f'{cell}_{stokes}')   # the ledger lacks the night
        if not gate(GROUPED_GATE, why is None, why or detail):
            plan['refuse'] = why
            return plan
        if late:                          # a late search of a grouped night: the unit's record names it for the audit pass
            plan['late_for_grouping'] = late
        from exopipe.phase3.lib.search.deep_step import base_size_refusal     # one attempt, one size / axis rule
        why = base_size_refusal(pub, label, cadence='10min', lst=lst, stokes=stokes)   # the LST's rule (SIZE_RULE_BY_LST)
        if not gate('epoch.size_rule_of_the_base', why is None, why or f'{rule}, as the published attempt'):
            plan['refuse'] = why
            return plan
        why = gate_population_refusal(os.path.join(pub, 'transients', f'Run_{label}'), lst, band)   # before the work, not after
        if not gate('epoch.frozen_gate_populations', why is None, why or 'the published attempt records the populations its '
                                                                         'gates judged by'):
            plan['refuse'] = why
            return plan
        nm = nonmember_admission(run.out_root, coadd, cell, lst, band, date)             # a night outside the window Masters
        if nm is not None:
            if not gate('epoch.nonmember_tree_entry', nm['entry_ok'], nm['entry']):
                plan['refuse'] = (f'{date} is not in the window Masters of {cell} and has no finished tree entry '
                                  f'({nm["entry"]}): run frames --tier sublst --epochs {lst}_{date} --stages tree-nonmember '
                                  f'first; a night is never searched on a deep verdict')
                return plan
            if not gate('epoch.nonmember_i_sanity_value', nm['value'] is not None, nm['value_text']):
                plan['refuse'] = (f'{date} is not in the window Masters of {cell}: its Stokes I sanity gates need the night\'s '
                                  f'alignment rms, and {nm["value_text"]}. A missing measurement, not a deep veto: the '
                                  f'deep admit of the night (masters --tier deep --stages admit) records it whatever its '
                                  f'verdict')
                return plan
            plan['nonmember_nights'] = {date: nm['value']}
        why = append_header_refusal(os.path.join(pub, 'transients', f'Run_{label}'))     # refuse before the work, not after
        if not gate('epoch.appended_headers', why is None, why or 'the published ledgers and the table\'s record carry the '
                                                                  'engine\'s columns (or do not exist yet)'):
            plan['refuse'] = why
            return plan
    # inputs (fingerprinted at run time; listed here for the plan)
    ins = [p for p in sorted(glob.glob(os.path.join(tree, 'subtracted', f'*_{stokes}_sub_{band}.fits')))]
    if stokes == 'V':
        ins += sorted(glob.glob(os.path.join(tree, 'subtracted', f'*_I_sub_{band}.fits')))   # the epoch list is I's
    ins += sorted(glob.glob(os.path.join(tree, 'bin_masters', '*.fits')))
    ins += [os.path.join(tree, 'frames.csv')]
    ins += _coadd_inputs(coadd, band) + [c.paths.DATA_DECISIONS,          # [mI, R075, mV, PB, weights, rp] + ...
                                         os.path.join(phase3_dir(), '..', 'common', 'parent_curve_tables.json')]
    if stokes == 'V':
        ins += [s.V110_NULL_TRIALS, s.V110_PA_NULL]
    if rule == 'envelope':
        ins += [SZ.resolve(SZ.product('10min', stokes)[0])]
    ins += [os.path.join(phase3_dir(), x) for x in ENGINE_SOURCES]
    plan['inputs'] = [os.path.normpath(p) for p in ins if os.path.exists(p)]
    return plan


def size_rule_frames(arm):
    """This 10-minute search's imaging configuration, in the keys of search_sublst.SIZE_ENVELOPE_FRAMES (size_rule.check_frames):
    the arm searched, the per-window x2 refinement, the master generation."""
    s = cfg().search_sublst
    return {'ARM': arm, 'REFINE_X2': bool(s.REFINE_X2), 'MASTER_GEN': s.MASTER_GEN}


def engine_env(plan, attempt, tmpdir=None):
    """search.md 7.3 (sub-LST rows): the engine environment, built from config only. ``tmpdir``: the child's TMPDIR (detect
    passes a short one, deep_step.engine_tmpdir: AF_UNIX socket paths); default <attempt>/tmp."""
    from exopipe.phase3.lib.search.deep_step import ephemeris_time
    from exopipe.phase3.lib.search import size_rule as SZ
    from exopipe.phase3.core.record import Refusal
    s = cfg().search_sublst
    label = plan['label']
    try:                                    # the LST's size / axis rule (search_sublst.SIZE_RULE_BY_LST) and its 10-minute
        size_env = SZ.step_env_for('10min', size_rule_frames(plan['arm']), lst=plan['lst'],   # product, checked (floors, frames)
                                   stokes=plan.get('stokes', 'IV'))
    except RuntimeError as e:
        raise Refusal(str(e))
    return dict({
        'XLA_PYTHON_CLIENT_PREALLOCATE': 'true' if s.XLA_PREALLOCATE else 'false',
        'EXOPIPE3_EPHEMERIS_TIME': ephemeris_time(s.EPHEMERIS_TIME, 'search_sublst.EPHEMERIS_TIME'),   # WAVE2 B-30
        'P3_TENMIN_ROOT': tree_root(plan['arm']),
        'P3_COADD_ROOT': coadd_root(plan['lst']),
        'P3_MASTER_GEN': s.MASTER_GEN,
        'P3_TABLE_RECORD_ONLY': '1' if s.TABLE_RECORD_ONLY else None,
        'P3_TABLE_PREFIX': s.TABLE_PREFIX or None,
        'P3_REFINE_OFF': None if s.REFINE_X2 else '1',
        'P3_ARCHIVE_WRITE': '1' if s.ARCHIVE_WRITE else '0',
        'P3_FLOW_ROOT': os.path.join(attempt, 'flow'),
        'P3_STAGING_ROOT': attempt,
        'P3_VRESID_ROOT': os.path.join(attempt, f'Run_{label}', 'vresid'),
        'P3_IRESID_ROOT': os.path.join(attempt, f'Run_{label}', 'iresid'),
        'P3_TENMIN_MIN_ELEVATION': repr(float(s.MIN_ELEVATION_DEG)),
        'P3_MIN_EPOCHS': str(int(s.MIN_EPOCHS)),
        'P3_SIZE_FLOOR_BEAMS': repr(float(s.SIZE_FLOOR_BEAMS)),
        'P3_AXIS_REMOVE': repr(float(s.AXIS_REMOVE)),
        'P3_SANITY_I_X': repr(float(s.SANITY_I_X)),
        'P3_SEARCH_TIER_RATIO': repr(float(s.SEARCH_TIER_RATIO)),
        'P3_BEAM_GATE_RATIO': repr(float(s.BEAM_GATE_RATIO)),
        'P3_SANITY_MIN_NIGHTS': str(int(s.SANITY_MIN_NIGHTS)),
        'P3_SEARCH_TIER_MIN': str(int(s.SEARCH_TIER_MIN)),
        'P3_BEAM_GATE_MIN_NIGHTS': str(int(s.BEAM_GATE_MIN_NIGHTS)),
        'P3_V110_TIMEOUT': str(int(s.V110_TIMEOUT_S)),
        'DEEP_SEARCH_THREADS': str(int(s.SEARCH_THREADS)),
        'DEEP_IDENT_PROCS': str(int(s.IDENT_PROCS)),
        'P3_TABLE_ELEV': '1' if s.TABLE_ELEV else '0',
        'P3_TABLE_ELEV_BANDS': s.TABLE_ELEV_BANDS,
        'P3_TABLE_XM_EXEMPT': '1' if s.TABLE_XM_EXEMPT else '0',
        'TMPDIR': tmpdir or os.path.join(attempt, 'tmp'),
    }, **size_env)


# The child process (core.legacy.run, module mode: `python -m exopipe.phase3.lib.search.tier_sublst --engine-child SPEC`):
# one call of the engine exactly as SP:44-48 (sys.argv=['sublst']), from the branch, with the legacy roots appended and the
# old-name finder installed (core.env.legacy; MOVE_LOG decision 1). It writes a result record; exit 0 done, 2 refused, 1 error.
# SPEC is the path of a JSON file in the attempt (review 2026-10-13): core.legacy.run writes the argv as the log's header line,
# and an inline JSON carried the refusal markers ('REFUSING') into <cell>.log, so the sublst_search_log content test (SP:51:
# no REFUSING line) refused every completed search. An inline JSON object is still accepted.
def engine_child(argj):
    import traceback
    if argj.lstrip().startswith('{'):
        a = json.loads(argj)
    else:
        with open(argj) as f:
            a = json.load(f)
    sys.argv = ['sublst']

    def _w(o):
        with open(a['result'] + '.tmp', 'w') as f:
            json.dump(o, f)
        os.replace(a['result'] + '.tmp', a['result'])
    try:
        from exopipe.phase3.core import env as _env
        _env.legacy()
        from exopipe.phase3.lib.search.deep_search import run_deep_cell
        kw = dict(label=a['label'], stokes=a['stokes'], cadence=a['cadence'])
        if a['included_dates']:
            kw['included_dates'] = a['included_dates']
        if a.get('nonmember_nights'):
            kw['nonmember_nights'] = a['nonmember_nights']
        rc = run_deep_cell(a['lst'], a['band'], **kw)
        print('SUBLST-SEARCH-DONE %s %s' % (a['cell'], a['stokes']), flush=True)
        _w({'ok': True, 'rc': rc})
        return 0
    except BaseException as e:
        if isinstance(e, SystemExit) and e.code in (0, None):
            raise
        msg = str(e)
        from exopipe.phase3.core.record import Refusal
        # WAVE2 B-30: a Refusal (a fallback site, core/fallback.py) is refused, exit 2, as in deep_step._child
        refused = isinstance(e, Refusal) or (isinstance(e, RuntimeError) and any(m in msg for m in a['markers']))
        traceback.print_exc()
        sys.stdout.flush()
        _w({'ok': False, 'type': type(e).__name__, 'message': msg[:4000], 'refusal': refused})
        return 2 if refused else 1


def seed_parent_catalog(src, dst):
    """Copy the published parent catalogue (the .gaul.csv files and their .gen.json records; never a lock file) into the
    attempt's work directory, each file compared with its source after the copy. Returns what was done, in words; on any
    difference the copies are removed and the engine builds the catalogue itself."""
    names = sorted(n for n in os.listdir(src) if n.endswith(('.gaul.csv', '.gaul.csv.gen.json')) and os.path.isfile(os.path.join(src, n)))
    if not names:
        return ''
    os.makedirs(dst, exist_ok=True)
    for n in names:
        shutil.copyfile(os.path.join(src, n), os.path.join(dst, n))
        with open(os.path.join(src, n), 'rb') as a, open(os.path.join(dst, n), 'rb') as b:
            same = a.read() == b.read()
        if not same:
            shutil.rmtree(dst, ignore_errors=True)
            return f'NOT seeded - the copy of {n} differs from {src} (the engine builds the catalogue)'
    return f'{len(names)} files from {src}'


def _run_root(attempt, label):
    return os.path.join(attempt, 'transients', f'Run_{label}')


def nonmember_admission(out_root, coadd, cell, lst, band, date):
    """PER-HOUR, a night OUTSIDE the cell's window Masters (R-GREGG-20261112-PER-HOUR-STEPS-SIX-RULINGS (3): "run the deep and
    10-minute searches on them as non-members against the frozen Masters"). None for a night of the co-add copy's record
    (coadd_final/weights.csv: its provenance and its Stokes I sanity value are the build's) and without that record (the
    engine's own rule for it stands). Else a dict: entry_ok / entry = the night's own tree-entry record of the band (frames
    stage tree-nonmember, status done) - the night is admitted to the search by that record, never by a deep verdict; value /
    value_text = the night's alignment rms in mJy (qa3_rms_mjy) from the deep cell's coadd_final/admissions.csv row of the
    night, whatever that row's verdict - the same kind of value a build night has in weights.csv; None when there is no row,
    when the row was made into another Master than the installed one (reference_constdig, reference_md5), or when the row
    holds no value (a night refused at alignment; every night of a deep cell that carries the master dewarp, which the deep
    admit refuses whole: named, so a census can count it)."""
    from exopipe.phase3.core import record
    from exopipe.phase3.lib.frames import sublst_tree_nonmember as TN
    from exopipe.phase3.lib.masters import admit as A
    wcsv = os.path.join(coadd, 'coadd_final', 'weights.csv')
    if not os.path.exists(wcsv):
        return None
    with open(wcsv, newline='') as f:
        if date in {r.get('date') for r in csv.DictReader(f)}:
            return None
    unit = TN.unit_name(lst, band, date)
    rec = record.load_record(out_root, 'frames', unit)
    st = rec.get('status') if rec else 'no record'
    out = dict(entry_ok=st == 'done', entry=f'frames record {record.record_path(out_root, "frames", unit)}: {st}',
               value=None, value_text='')
    deep = os.path.join(cfg().paths.COADD_SB_ROOT, cell)
    adm = os.path.join(deep, 'coadd_final', A.ADMISSIONS)
    rows = [r for r in A._rows(adm) if r.get('date') == date] if os.path.exists(adm) else []
    if not rows:
        try:
            dewarped = any(e['mdwarp'] for e in A.installed_reference(cell, deep, read_data=False))
        except Exception:
            dewarped = False
        out['value_text'] = (f'{adm} has no row of {date}'
                             + (' - DEEP CELL WITH THE MASTER DEWARP (MDWARP): the deep admit refuses the whole cell '
                                '(admit.mdwarp), so no night of it has a row' if dewarped else ''))
        return out
    # a row counts only when it was made into the INSTALLED Master (admit.master_identity: its CONSTDIG and data md5 - the
    # rule of admit.admitted_rows and admitted_nights): a value measured against an earlier Master is not one to compare
    # with this build's nights (code review of pull request 30)
    ident = A.master_identity(deep)
    mine = [r for r in rows if ident[0] and (r.get('reference_constdig'), r.get('reference_md5')) == ident]
    if not mine:
        o = rows[-1]
        out['value_text'] = (f'the row of {date} in {adm} was made into another Master than the installed one (row: CONSTDIG '
                             f'{o.get("reference_constdig")!r}, data md5 {str(o.get("reference_md5") or "")[:12]!r}; '
                             f'installed: {ident[0]!r}, {ident[1][:12]!r}): a value measured against another Master is '
                             f'not read')
        return out
    r = mine[-1]
    try:
        v = float(r.get('qa3_rms_mjy') or 'nan')
    except ValueError:
        v = float('nan')
    if not (math.isfinite(v) and v > 0):
        out['value_text'] = (f'the row of {date} in {adm} holds no qa3_rms_mjy (verdict {r.get("verdict")!r}, reason '
                             f'{r.get("reason")!r})')
        return out
    out.update(value=v, value_text=f'qa3_rms_mjy {v:.2f} mJy from the row of {date} in {adm} (verdict {r.get("verdict")!r})')
    return out


def gate_population_refusal(run_dir, lst, band):
    """Why a per-hour search cannot append to the published run directory ``run_dir``, or None: the whole-cell search that
    wrote it must have recorded the populations of the search-tier gate (both Stokes: every job computes both) and of the beam
    gate (lib/search/gate_population, "the 10-minute cadence"). The engine checks each row it reads against its own rule and
    refuses too; this refuses before the seed and the engine start. The V sanity row is the engine's to require (written only
    by a search that had V frames)."""
    from exopipe.phase3.lib.search import gate_population as GP
    try:
        miss = [g for g in (GP.TIER_GATES['I'], GP.TIER_GATES['V'], 'beam') if GP.read(run_dir, lst, band, g) is None]
    except RuntimeError as e:
        return f'per-hour mode: {e}'
    if miss:
        return (f'per-hour mode judges the night by the populations the cell was searched with (R-GREGG-20261112-PER-HOUR-STEPS-'
                f'SIX-RULINGS (2)); the published attempt records none for {", ".join(miss)} ({os.path.join(run_dir, GP.FILE)}): '
                f'it was searched before the search recorded them - backfill them (--stages {GP.BACKFILL_STAGE}, '
                f'--gate-backfill-write) or run the full search of the cell first')
    return None


def published_attempt(run, arm, cell, stokes):
    """The published attempt of (cell, Stokes) a backfill reads: <--out>/search_<arm>/<cell>_<S>/ when this run's --out holds
    one (a copy of the published cell), else production's <paths.SUBLST_ROOT>/search_<arm>/<cell>_<S>/; None when neither
    exists."""
    c = cfg()
    sub = c.search_sublst.PUBLISH_SUBDIR.format(arm=arm)
    for root in (run.out_root, c.paths.SUBLST_ROOT):
        d = os.path.join(root, sub, f'{cell}_{stokes}')
        if os.path.isdir(d):
            return d
    return None


def gate_backfill_write_refusal(run_dir):
    """Why --gate-backfill-write may not append to ``run_dir`` (gate G3), or None: a directory under a production root
    (_production_root) is written only while paths.PRODUCTION_WRITES is True or the run holds an allowance key whose roots
    take it (CFG.run_writes_allowed; the one-time backfill key search:sublst:gate-backfill, cli.PERHOUR_BACKFILLS)."""
    c = cfg()
    hit = _production_root(run_dir)
    if not hit or c.paths.PRODUCTION_WRITES or c.run_writes_allowed(run_dir):
        return None
    return (f'{run_dir} is under the production root {hit} and paths.PRODUCTION_WRITES is False (gate G3), and this run '
            f'has no allowance key for it (the one-time backfill key search:sublst:gate-backfill is this stage with '
            f'--gate-backfill-write over a cell selection): backfill a copy under --out')


def _production_root(path):
    """The production root holding ``path`` (paths.PRODUCTION_ROOTS and paths.SUBLST_ROOT, production_guard's set), or None."""
    c = cfg()
    real = os.path.realpath(path)
    for root in tuple(c.paths.PRODUCTION_ROOTS) + (c.paths.SUBLST_ROOT,):
        r = os.path.realpath(root)
        if real == r or real.startswith(r.rstrip('/') + '/'):
            return root
    return None


def gate_backfill(args, run):
    """`search --tier sublst --stages gate-backfill` (on request, alone): for each selected (cell, Stokes), the frozen gate
    populations of its published attempt (published_attempt) - search tier per Stokes, beam, and V sanity for a V job -
    reconstructed and checked by lib/search/gate_population.backfill_tenmin_attempt, so a per-hour append can be judged by them
    (R-GREGG-20261112-PER-HOUR-STEPS-SIX-RULINGS (2); gate_population_refusal). The rows are accepted only when the
    reconstruction reproduces the attempt's recorded refusals exactly and the attempt's own archived residuals (iresid/,
    vresid/) pin every population; anything else refuses the unit with the reason (search the cell whole again). Report only
    unless --gate-backfill-write: then the rows are appended to the attempt's
    transients/Run_<label>/gate_population.csv - one under a production root refuses while paths.PRODUCTION_WRITES is False
    (gate G3) unless the run has the one-time backfill key search:sublst:gate-backfill (cli.PERHOUR_BACKFILLS, entered
    2026-12-14), else a write goes to a copy of the attempt under --out (<out>/search_<arm>/<cell>_<S>/). Report only: the rows
    are written under --out (gate_backfill/<cell>_<S>/gate_population.csv, content-tested), the attempt untouched. An attempt
    that already holds every row is left as it is ('present'); one holding some of them refuses. One unit per (cell,
    Stokes), named gate-backfill_sublst-<arm>_<cell>_<S>: done (accepted; meta = the rows and the reconstruction's counts),
    refused, no-input (no published attempt); a unit refused where an earlier run left its report under --out renames that
    report .stale-<UTC>. The units run in turn; --workers windows are read at once (default 4, more than
    GP.BACKFILL_MAX_READERS refuses); the I and V jobs of a cell share the measured values (each window is read once per
    cell); a transient read error (OSError) is retried, then recorded as the unit's error. --dry-run: the reconstruction
    only, nothing written."""
    from exopipe.phase3.core.exclusions import refuse_frame_overrides
    from exopipe.phase3.core.record import NoInput, Refusal
    from exopipe.phase3.lib.masters.coadd import snapshot_exclusion_test
    from exopipe.phase3.lib.search import gate_population as GP
    from exopipe.phase3.tenmin_frames import key_date
    c = cfg()
    s = c.search_sublst
    arm = _arm(args)
    write = bool(getattr(args, 'gate_backfill_write', False)) and not run.dry_run
    units = expand_units(args)
    nights = sorted({f'{cell}_{d}' for cell, _, _, _, d in units if d})
    if nights:
        raise Refusal(f'--stages {GP.BACKFILL_STAGE} backfills a whole published cell: night cells / --epochs {nights[:3]} '
                      f'name an append - select cells (--cells <LST>_<band>[_<S>], --lsts)')
    keys = ('SEARCH_TIER_RATIO', 'SEARCH_TIER_MIN', 'BEAM_GATE_RATIO', 'BEAM_GATE_MIN_NIGHTS', 'SANITY_I_X', 'SANITY_MIN_NIGHTS',
            'MIN_ELEVATION_DEG')
    ov = [o[0] for o in getattr(c, 'overrides', []) if o[0].split('[')[0] in tuple(f'search_sublst.{k}' for k in keys)]
    if write and ov:                    # a published attempt's rows freeze the ruled factors and minimums only
        raise Refusal(f'--gate-backfill-write with {ov} overridden in this run: the rows would freeze another gate rule into '
                      f'the published attempt - REFUSED')
    tier = (float(s.SEARCH_TIER_RATIO), int(s.SEARCH_TIER_MIN))
    beam = (float(s.BEAM_GATE_RATIO), int(s.BEAM_GATE_MIN_NIGHTS))
    vsan = (float(s.SANITY_I_X), int(s.SANITY_MIN_NIGHTS))
    refuse_frame_overrides()            # the engine's 10-minute exclusion test (deep_search.run_deep_cell, cadence '10min')
    xt = snapshot_exclusion_test()
    threads = max(1, int(getattr(args, 'workers', None) or 4))
    if threads > GP.BACKFILL_MAX_READERS:
        raise Refusal(f'--workers {threads}: the backfill reads at most {GP.BACKFILL_MAX_READERS} windows at once (at most 6 '
                      f'Lustre-heavy workers) - REFUSED')
    print(f'search --tier sublst --stages {GP.BACKFILL_STAGE}: {len(units)} unit(s), arm {arm}, out {run.out_root}'
          + ('' if write else ' (report only)'), flush=True)
    counts, caches = {}, {}
    v_cells = {u[0] for u in units if u[3] == 'V'}
    for cell, lst, band, S, _ in units:
        name = f'{GP.BACKFILL_STAGE}_{_unit_name(arm, cell, S)}'
        cache = caches.setdefault(cell, {})
        for old in [k for k in caches if k != cell]:
            caches.pop(old)             # units come cell by cell (expand_units): one cell's values are kept at a time
        if run.upstream_refused(name, tier=TIER, cell=cell, stokes=S, stage=GP.BACKFILL_STAGE):
            continue   # refused by an earlier step of the chain item: recorded, never opened
        rp = os.path.join(run.out_root, 'gate_backfill', f'{cell}_{S}')
        prior = os.path.join(rp, GP.FILE)
        u = None
        try:
            with run.unit(name, tier=TIER, cell=cell, stokes=S, stage=GP.BACKFILL_STAGE) as u:
                att = published_attempt(run, arm, cell, S)
                if not att:
                    raise NoInput(f'{cell} {S}: no published attempt (search_{arm}/{cell}_{S} under {run.out_root} or '
                                  f'{c.paths.SUBLST_ROOT})')
                u.add_input(att)
                runs = sorted(glob.glob(os.path.join(att, 'transients', 'Run_*')))
                rd = runs[0] if len(runs) == 1 else None
                due = [GP.TIER_GATES['I'], GP.TIER_GATES['V'], 'beam'] + (['v_sanity'] if S == 'V' else [])
                if rd and os.path.exists(os.path.join(rd, GP.FILE)):
                    have = [g for g in due if GP.read(rd, lst, band, g) is not None]
                    if len(have) != len(due):
                        u.refuse(f'{cell} {S}: {rd}/{GP.FILE} holds the rows of {have} only (due: {due}) - a partial record '
                                 f'is not completed by a backfill; search the cell whole again')
                    counts['present'] = counts.get('present', 0) + 1
                    u.note(f'{rd}/{GP.FILE}: every row is present ({", ".join(due)})')
                    u.add_output(os.path.join(rd, GP.FILE), 'gate_population', cell=cell)
                    continue
                tree = os.path.join(tree_root(arm), cell)
                cf = os.path.join(coadd_root(lst), cell, 'coadd_final')
                mI, mV = (os.path.join(cf, f'{x}_deep_Taper_R0_{band}.fits') for x in ('I', 'V'))
                t0 = time.time()
                rows, rep = GP.backfill_tenmin_attempt(
                    att, cell, S, tree, (mI, mV),
                    GP.tenmin_measure(tree, band, mI, mV, float(s.MIN_ELEVATION_DEG), threads=threads, cache=cache,
                                      vu_all=cell in v_cells),
                    lambda k, _l=lst, _b=band: xt(_l, _b, key_date(k)), tier, beam, vsan,
                    GP.tenmin_archived(mI, float(s.MIN_ELEVATION_DEG), threads=threads),
                    min_elevation=float(s.MIN_ELEVATION_DEG))
                rep['seconds'] = round(time.time() - t0, 1)
                u.meta['gate_backfill'] = dict(rep, rows=rows)
                if rows is None:
                    counts['refused'] = counts.get('refused', 0) + 1
                    if os.path.exists(prior) and not run.dry_run:      # an earlier run's report of this unit is stale now
                        _set_aside_stale(prior)
                        u.note(f'{prior}: an earlier accepted report, renamed .stale-<UTC> (this run refuses the unit)')
                    u.refuse(f'{cell} {S}: {att}: {rep["refused"]}')
                key = 'accepted' + (' (a population holds a frame excluded now)' if rep.get('excluded_now_in_population')
                                    else '')
                summary = '; '.join(f'{r[2]} {r[7]} n {r[3]} median {r[4] or "-"}' for r in rows)
                if run.dry_run:             # nothing written
                    counts[key] = counts.get(key, 0) + 1
                    u.note(f'dry run: {summary} (nothing written)')
                    continue
                if not write:               # the report: the rows under --out (content-tested), the attempt untouched
                    if os.path.exists(prior):
                        os.remove(prior)
                    os.makedirs(rp, exist_ok=True)
                    GP.append(rp, rows)
                    counts[key] = counts.get(key, 0) + 1
                    u.add_output(prior, 'gate_population', cell=cell)
                    u.note(f'report only: {summary} (--gate-backfill-write appends them to {rd})')
                    continue
                why = gate_backfill_write_refusal(rd)
                if why:
                    counts['refused'] = counts.get('refused', 0) + 1
                    u.refuse(why)
                GP.append(rd, rows)
                counts[key] = counts.get(key, 0) + 1
                u.add_output(os.path.join(rd, GP.FILE), 'gate_population', cell=cell)
                u.note(f'written: {summary}')
        except Refusal:
            raise                           # raised outside a unit (the space gate): the step stops
        except Exception as e:              # recorded as the unit's error (exit 1); the other units still run
            record_failure(run, name, e, tier=TIER)
            print(f'[{name}] ERROR {type(e).__name__}: {e}', flush=True)
        if u is not None and u.status != 'done' and not run.dry_run and os.path.exists(prior):
            stale = _set_aside_stale(prior)     # any other outcome than done: an earlier run's report of the unit is stale
            print(f'[{name}] {u.status}: the earlier report {prior} renamed {stale}', flush=True)
    print(f'{GP.BACKFILL_STAGE}: ' + '; '.join(f'{k} {v}' for k, v in sorted(counts.items()))
          + ('' if write else ' (report only)'), flush=True)
    if run.dry_run:
        return dry_exit(run, 'unit(s)')
    return None


def _set_aside_stale(path):
    """A gate backfill's earlier report renamed <path>.stale-<UTC> when a rerun does not accept the unit; returns the name."""
    stale = f'{path}.stale-{time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())}'
    os.replace(path, stale)
    return stale


def per_hour_seed_names():
    """What the per-hour (incremental) mode copies from the published attempt's run directory (transients/Run_<label>/)
    into the new attempt before the engine runs. The engine APPENDS the night's rows to the three ledgers and to the
    table's record, and the publish then copies the attempt's files over the published ones - so every cumulative record
    the engine appends to must be seeded, or the publish would replace it with one night's rows:
      master_catalog.csv, v_deep_ledger.csv, v_deep_images.csv   the cumulative catalog and ledgers
      sigstack/, refusals/                                       the cell's sigma-stack maps and refusal records
      size_rule.RUN_RECORD (size_rule.json)                      the size / axis rule the published ledger was searched
          under. Without it the engine reads the seeded ledger as production's rule and refuses every cell searched
          under the envelope rule ('one rule per run', size_rule.write_run_record) - the defect of 2026-11-11.
      search_table_record.csv                                    every verdict of the search's bright-source table
          (deep_search.STR_COLS); without it a per-hour publish left the cell with one night's rows.
      gate_population.FILE (gate_population.csv)                 the populations the whole-cell search judged its frames by
          (search-tier gate per Stokes, beam gate, V sanity gate); the engine judges the night by them and refuses a
          run directory without them (R-GREGG-20261112-PER-HOUR-STEPS-SIX-RULINGS (2)), and the publish must not drop
          them from the cell."""
    from exopipe.phase3.lib.search import gate_population as GP, size_rule as SZ
    return ('master_catalog.csv', 'v_deep_ledger.csv', 'v_deep_images.csv', 'sigstack', 'refusals', SZ.RUN_RECORD,
            'search_table_record.csv', GP.FILE)


def _short_copies(src, dst):
    """Files of ``src`` (a file, or a directory walked) whose copy under ``dst`` is missing or has another size."""
    if os.path.isdir(src):
        pairs = [(os.path.join(dp, f), os.path.join(dst, os.path.relpath(os.path.join(dp, f), src)))
                 for dp, _dn, fn in os.walk(src) for f in fn]
    else:
        pairs = [(src, dst)]
    return [b for a, b in pairs if not os.path.isfile(b) or os.path.getsize(a) != os.path.getsize(b)]


def _seed_copy(a, b):
    """copy_tree(a, b); returns the files of the copy that are short (_short_copies) - a file whose copy core/placement found
    not verified (CopyNotVerified: not placed) is short."""
    from exopipe.phase3.core import placement
    try:
        copy_tree(a, b)
    except placement.CopyNotVerified:
        return [b]
    return _short_copies(a, b)


def seed_attempt(src, dst):
    """Copy the items of per_hour_seed_names() that exist under the published run directory ``src`` into the new attempt's
    run directory ``dst`` (copy_tree: a file replaced, a directory merged). Every copy is checked against its source's
    size (Lustre has made silent short copies, and a short ledger would be appended to and published over the full
    one); a copy that is still short after one more try REFUSES. Returns the names copied."""
    os.makedirs(dst, exist_ok=True)
    done = []
    for name in per_hour_seed_names():
        a, b = os.path.join(src, name), os.path.join(dst, name)
        if not os.path.exists(a):
            continue
        if _seed_copy(a, b):
            short = _seed_copy(a, b)
            if short:
                raise refusal(f'per-hour seed: {len(short)} file(s) of {a} copied short twice (e.g. {short[0]}): the published '
                              f'records are not appended to from a partial copy - run the unit again')
        done.append(name)
    return done


def _own_rows(path, windows):
    """(the lines of the refusal record ``path`` that are of other windows, those of the ``windows``), as they are written."""
    with open(path, newline='') as f:
        lines = f.read().splitlines(True)
    rows = list(csv.reader(lines))
    if len(rows) != len(lines):
        raise refusal(f'{path}: a row over more than one line')
    own = [len(r) > 2 and r[2] in windows for r in rows]
    return [x for x, o in zip(lines, own) if not o], [x for x, o in zip(lines, own) if o]


def drop_own_refusals(run_dir, cell, windows, left_out):
    """Take the ``windows`` that this append judges itself out of the refusal records in the attempt's copy ``run_dir``
    (refusals/<cell>_<kind>_excluded.csv); a record without another row is removed. Returns {kind: rows taken out}. A search
    of the whole cell writes a night's windows down as refused while the night has no record beside the window Masters yet
    ("stale_input"); once it has, the append searches them, and a reader that found the old rows would hold them for refused
    (23h 2026-12-11: 36 of 36 searches refused at their content test). What the append refuses it writes down itself. The
    rows of every other window stay as they are, and so do the records of what data_decisions.csv excluded
    (tests.RECORD_ONLY_KINDS). Refuses when an older search's rows would become the newest and the engine would carry one of
    them on as a present refusal (gate_population.newest_search_tag, CARRIED_GATES; a window of a night in
    ``left_out``, those data_decisions.csv excludes or Phase 2 refused, is not carried)."""
    from exopipe.phase3.core import placement
    from exopipe.phase3.lib.search import gate_population as GP
    from exopipe.phase3.lib.search import tests as ST
    refdir, windows, taken = os.path.join(run_dir, 'refusals'), set(windows), {}
    before = GP.newest_search_tag(refdir, cell)
    for p in sorted(glob.glob(os.path.join(refdir, f'{cell}_*_excluded.csv'))):
        kind = os.path.basename(p)[len(cell) + 1:-len('_excluded.csv')]
        others, own = _own_rows(p, windows) if kind not in ST.RECORD_ONLY_KINDS else ([], [])
        if not own:
            continue
        taken[kind] = len(own)
        if not others:
            os.remove(p)
            continue
        with placement.atomic(p) as tmp, open(tmp, 'w', newline='') as f:
            f.writelines(others)
    after = GP.newest_search_tag(refdir, cell)
    old = []
    if taken and after not in (None, before):
        old = [r[2] for k in GP.CARRIED_GATES for r in GP.carried_refusals(
            refdir, cell, k, lambda w: w not in windows and w[:10] not in left_out, '~', base_tag=after)]
    if old:
        raise refusal(f'per-hour seed: the refusals of the search {before} in {refdir} are of {sorted(windows)} only, those of '
                      f'{sorted(set(old))[:6]} of an older search {after} - search the cell whole again (--fresh)')
    return taken


def emptied_refusals(plan, attempt):
    """The published refusal records that a per-hour publish removes: those the attempt, seeded with all of them, no longer
    has (drop_own_refusals). Refuses one that holds a row of another window."""
    if not plan.get('date'):
        return []
    pub, new = (os.path.join(_run_root(d, plan['label']), 'refusals') for d in (plan['publish'], attempt))
    gone = [p for p in sorted(glob.glob(os.path.join(pub, f'{plan["cell"]}_*_excluded.csv')))
            if not os.path.exists(os.path.join(new, os.path.basename(p)))]
    for p in gone:
        others, _own = _own_rows(p, set(plan['included_dates']))
        if others:
            raise refusal(f'publish: {p} holds {len(others)} refusal(s) of other windows and is missing in the attempt '
                          f'{attempt} - nothing is published')
    return gone


def seed_state(run_dir):
    """{name: md5, or None when absent} of the cumulative FILES of per_hour_seed_names() in a run directory (the two
    directories, sigstack/ and refusals/, are not compared: every publish that changes them also appends to the image
    ledger). Taken of the attempt's copies right after the seed - what the night's rows are appended to - and compared with
    the published run directory at the publish (seed_changed)."""
    def digest(path):                    # read now: never md5_file's cache (keyed by size and mtime) for this comparison
        h = hashlib.md5()
        with open(path, 'rb') as f:
            for blk in iter(lambda: f.read(1 << 20), b''):
                h.update(blk)
        return h.hexdigest()
    out = {}
    for name in per_hour_seed_names():
        p = os.path.join(run_dir, name)
        if not os.path.isdir(p):
            out[name] = digest(p) if os.path.isfile(p) else None
    return out


def seed_changed(run_dir, state):
    """Why the published run directory ``run_dir`` is no longer what the attempt was seeded from (``state``, seed_state of
    the attempt's copies), or None. The per-hour publish copies the attempt's cumulative files over the published ones: if
    a published record changed after the seed (another per-hour search of the cell published, or the file was edited),
    that copy would drop the rows added meanwhile."""
    if state is None:
        return 'this attempt holds no record of what it was seeded from'
    now = seed_state(run_dir)
    for name, was in state.items():
        if now.get(name) != was:
            what = ('did not exist when this attempt was seeded and exists now' if was is None else
                    'existed when this attempt was seeded and is gone' if now.get(name) is None else
                    'changed after this attempt was seeded from it')
            return (f'{os.path.join(run_dir, name)} {what} (another search of this cell published meanwhile, or the '
                    f'record was edited)')
    return None


def cell_lease(root, plan, unit):
    """The lease of ONE published cell and Stokes (capacity 1: a mutex across processes and nodes; the Lease class's
    heartbeat and stale rules). Its name carries a digest of the published directory (symbolic links resolved: two
    spellings of one directory are one lease), so searches publishing to different roots do not wait for each other."""
    s = cfg().search_sublst
    key = hashlib.md5(os.path.realpath(plan['publish']).encode()).hexdigest()[:10]
    return Lease(root, f'search_sublst-cell-{plan["cell"]}_{plan["stokes"]}-{key}', 'node-memory', capacity=1,
                 poll_s=s.LEASE_POLL_S, wait_s=s.LEASE_WAIT_S, heartbeat_s=s.LEASE_HEARTBEAT_S, stale_s=s.LEASE_STALE_S,
                 info={'unit': unit, 'publish': plan['publish']})


@contextlib.contextmanager
def held_cell_lease(run, plan, unit, stages):
    """Hold cell_lease for a unit that will search the cell (a real run with the detect stage and a plan that neither
    refuses nor lacks input), per-hour or full; yields the Lease, or None when no lease is needed. Held from before the
    seed until the unit ends, so the seed of one search never reads a cell another search is publishing to, two per-hour
    searches of one cell publish one after the other, each onto the other's result, and a full pass never replaces a
    cell a per-hour search appended to after the pass planned (that night would vanish without a refusal)."""
    if run.dry_run or 'detect' not in stages or plan['refuse'] or plan['noinput']:
        yield None
        return
    lease = cell_lease(lease_root(run.out_root), plan, unit)
    lease.acquire(say=lambda m: print(f'[{unit}] {m}', flush=True))
    try:
        yield lease
    finally:
        lease.release()


def appended_headers(run_dir):
    """{file name: the columns the engine appends under} for the three records of a run directory it appends to through
    deep_search._append_locked: the gate ledger (with the size rule's columns exactly when the run directory was searched
    under the envelope rule - the per-hour search applies the same rule, gate epoch.size_rule_of_the_base), the image
    ledger and the table's record. The lists are the content tests' literals (lib/search/tests.py), which
    tests/test_search_sublst_perhour_seed.py compares with the engine's own."""
    from exopipe.phase3.lib.search import size_rule as SZ
    from exopipe.phase3.lib.search import tests as ST
    envelope = SZ.read_run_record(run_dir)['rule'] == 'envelope'
    return {'v_deep_ledger.csv': list(ST.GLED_COLS) + (list(ST.GLED_COLS_SIZE) if envelope else []),
            'v_deep_images.csv': list(ST.GIMG_COLS), 'search_table_record.csv': list(ST.STR_COLS)}


def upgradable_headers():
    """{file name: [(older header, the engine's header it is upgraded to)]} for the per-hour seed (upgrade_seeded_headers):
    an older header whose columns all appear in the engine's, once each and in the same order; the added columns are new
    columns, appended or inserted. The gate ledger written before 2026-10-17 lacks the 10 columns of the bright-parent
    table's inputs (GLED_COLS_TABLE) that the engine writes since, after GLED_COLS_V1:
      - GLED_COLS_V1 (28 columns): every published 10-minute search, by production's engine under production's size rule;
        the engine's header is GLED_COLS (the 10 columns appended at the end);
      - GLED_COLS_V1 + GLED_COLS_SIZE (36 columns): every published deep search (Run_P3S5, all 912 searched under the
        envelope rule, size-rule-3 in 912 of 912); the engine's header is GLED_COLS + GLED_COLS_SIZE (46), the 10 columns INSERTED
        between the two (refactor chat 2026-12-15, the scratch first-hour check of the per-hour deep search: every append
        onto an adopted deep attempt refused at the engine's _append_locked).
    The old rows keep every value under its own column name and get the 10 columns empty (not recorded then); the night's
    rows get them filled. Only these exact pairs are upgraded; any other header refuses (append_header_refusal). The pairs
    are the same for both tiers: a 10-minute ledger with the 36-column header under the envelope rule (none is published:
    a published 10-minute ledger has 28 columns, 38 after a per-hour append; 864 of 864 had 28 on 2026-12-15) would be upgraded by name too, where before 2026-12-15 it refused."""
    from exopipe.phase3.lib.search import tests as ST
    return {'v_deep_ledger.csv': [(list(ST.GLED_COLS_V1), list(ST.GLED_COLS)),
                                  (list(ST.GLED_COLS_V1) + list(ST.GLED_COLS_SIZE),
                                   list(ST.GLED_COLS) + list(ST.GLED_COLS_SIZE))]}


def in_order(have, cols):
    """True when ``have`` is a subsequence of ``cols``: each column of ``have`` appears in ``cols``, neither list names a column
    twice, and the order of ``have`` is kept."""
    have, cols = list(have), list(cols)
    return (len(set(have)) == len(have) and len(set(cols)) == len(cols) and set(have) <= set(cols)
            and [c for c in cols if c in set(have)] == have)


def _upgradable(name, have, cols):
    return any(have == old and cols == new and in_order(have, cols) for old, new in upgradable_headers().get(name, []))


def upgrade_seeded_headers(run_dir):
    """Rewrite each per-hour SEED copy under ``run_dir`` (the attempt's run directory, never the published one) whose header
    is an upgradable older one (upgradable_headers) under the engine's header, every row's values placed by column name and
    the added columns empty; a row with another field count than its old header REFUSES (the file is not what its header
    says). The 10-minute tier calls it after seed_state, so the publish still compares the published record with what was
    seeded (seed_changed); the publish then replaces the published record and backs the old one up under <out>/_superseded/
    (publish). The deep tier calls it on the staged copy of the base attempt, after the adoption overlay is laid
    (deep_step.stage_detect); the archived or published base is never written. Returns
    [(name, old column count, new column count, rows)]."""
    done = []
    for name, cols in appended_headers(run_dir).items():
        p = os.path.join(run_dir, name)
        if not os.path.exists(p):
            continue
        with open(p, newline='') as f:
            rows = list(csv.reader(f))
        if not rows or not _upgradable(name, rows[0], cols):
            continue
        have = rows[0]
        bad = [i for i, r in enumerate(rows[1:], 2) if len(r) != len(have)]
        if bad:
            raise refusal(f'per-hour seed: {p} has {len(bad)} row(s) whose field count is not its header\'s {len(have)} '
                          f'(first: line {bad[0]}): its header is not upgraded and nothing is appended')
        from exopipe.phase3.core import placement           # the copy's group, mode and ACL kept; a failure removes the temp
        with placement.atomic(p) as tmp, open(tmp, 'w', newline='') as f:
            w = csv.writer(f)
            w.writerow(cols)
            at = [have.index(c) if c in have else None for c in cols]      # each value under its own column name
            w.writerows([r[i] if i is not None else '' for i in at] for r in rows[1:])
        done.append((name, len(have), len(cols), len(rows) - 1))
    return done


def append_header_refusal(run_dir):
    """Why the per-hour mode cannot append the night's rows to the published records of ``run_dir``, or None. The engine
    appends under each file's own header and refuses, at the END of the search, a header that does not describe its rows
    (deep_search._append_locked: a record written by older code with another column set); an EMPTY file would receive
    rows without any header. The same test here refuses before the work. A file that does not exist is not a refusal: the
    engine starts it. An upgradable older header (upgradable_headers) is not a refusal: the seed copy is upgraded
    (upgrade_seeded_headers) before the engine appends - unless a row's field count is not the header's (a blank line
    counts), which the upgrade refuses: counted here in the same read, so it refuses before the work too."""
    for name, cols in appended_headers(run_dir).items():
        p = os.path.join(run_dir, name)
        if not os.path.exists(p):
            continue
        bad = []
        with open(p, newline='') as f:
            rd = csv.reader(f)
            have = next(rd, None)
            if have is not None and have != cols and _upgradable(name, have, cols):
                bad = [i for i, r in enumerate(rd, 2) if len(r) != len(have)]
        if bad:
            return (f'{p}: {len(bad)} row(s) whose field count is not its header\'s {len(have)} (first: line {bad[0]}): '
                    f'its header cannot be upgraded by column name - restore the published record or re-search the cell '
                    f'(--fresh)')
        if have is None:
            return (f'{p} is empty (no header): the engine would append the night\'s rows without one - restore the '
                    f'published record or re-search the cell (--fresh)')
        if have != cols and not _upgradable(name, have, cols):
            return (f'{p}: its header has {len(have)} columns, the engine writes {len(cols)} ({cols[-1]!r} last): the '
                    f'night\'s rows cannot be appended to a record written with another column set - re-search the cell '
                    f'(--fresh)')
    return None


def _read_csv(path):
    if not os.path.exists(path) or os.path.getsize(path) == 0:
        return []
    with open(path, newline='') as f:
        return list(csv.DictReader(f))


def detect(run, u, plan, attempt):
    """The engine call in a child process (core.legacy.run). Returns the facts dict; raises Refusal / NoInput /
    RuntimeError."""
    c = cfg()
    s = c.search_sublst
    site_python(s.ENGINE_PYTHON)
    os.makedirs(os.path.join(attempt, 'tmp'), exist_ok=True)
    if plan['date']:                     # per-hour: seed the attempt with the published attempt's cumulative records
        src = _run_root(plan['publish'], plan['label'])
        dst = _run_root(attempt, plan['label'])
        seeded = seed_attempt(src, dst)
        if 'v_deep_images.csv' not in seeded:     # the plan saw it (epoch.published_attempt): the cell was moved since
            u.refuse(f'per-hour seed: the published image ledger {os.path.join(src, "v_deep_images.csv")} is gone since '
                     f'the plan (the published cell was moved or removed): the engine would start new ledgers and the '
                     f'publish would leave a one-night cell - nothing is searched; run the unit again')
        plan['seed_state'] = seed_state(dst)      # compared with the published records at the publish (seed_changed)
        up = upgrade_seeded_headers(dst)          # AFTER seed_state: an older published header, upgraded in the copy only
        if up:
            u.meta['upgraded_headers'] = [{'file': n, 'columns_before': a, 'columns_after': b, 'rows': k} for n, a, b, k in up]
            for n, a, b, k in up:
                u.note(f'per-hour seed: {n} upgraded from {a} to {b} columns in the attempt ({k} published rows kept, the '
                       f'{b - a} added columns empty for them); the publish backs the published file up under _superseded/')
        # SPEED-UP 2026-11-11: the published parent catalogue of the cell (PyBDSF on the Robust -0.75 Master, about a minute
        # per job) is put where the engine looks for it. The engine decides: it reuses the catalogue only when its .gen.json
        # carries the md5 of the Master being searched, and rebuilds it otherwise (deep_search.py, CAT1/CAT2). The publish
        # keeps the catalogue as <publish>/catdir (_publish_files: the item's base name). Each file is copied and compared
        # with its source byte for byte (Lustre has made silent short copies); a copy that differs is removed, so the engine
        # builds the catalogue itself, as before
        cat_src = os.path.join(plan['publish'], 'catdir')
        cat_dst = os.path.join(attempt, 'flow', f'{plan["cell"]}_10min', 'catdir')
        seeded_cat = ''
        if s.SEED_PARENT_CATALOG and os.path.isdir(cat_src) and not os.path.exists(cat_dst):
            seeded_cat = seed_parent_catalog(cat_src, cat_dst)
        taken = drop_own_refusals(dst, plan['cell'], plan['included_dates'],       # AFTER seed_state, in the copy only
                                  {*plan['excluded_nights'], *plan['phase2_refused']})
        if taken:
            u.meta['own_refusals_dropped'] = taken
            u.note('per-hour seed: refusals an earlier search recorded for the windows searched now, taken out of the attempt: '
                   + ', '.join(f'{k} {n}' for k, n in sorted(taken.items())))
        absent = [n for n in per_hour_seed_names() if n not in seeded]
        u.note(f'per-hour mode: attempt seeded from {src}: ' + (', '.join(seeded) or 'nothing')
               + (f' (not in the published cell: {", ".join(absent)})' if absent else '')
               + (f'; parent catalog: {seeded_cat}' if seeded_cat else ''))
    log = os.path.join(attempt, f'{plan["cell"]}.log')
    result = os.path.join(attempt, '.engine_result.json')
    a = dict(lst=plan['lst'], band=plan['band'], cell=plan['cell'], label=plan['label'], stokes=plan['stokes'],
             cadence=s.CADENCE, included_dates=plan['included_dates'], nonmember_nights=plan.get('nonmember_nights'),
             markers=list(s.REFUSAL_MARKERS), result=result)
    from exopipe.phase3.lib.search.deep_step import engine_tmpdir
    etmp = engine_tmpdir(s.ENGINE_TMP_ROOT, f'{plan["cell"]}_{plan["stokes"]}')     # short: AF_UNIX socket paths
    env = dict(engine_env(plan, attempt, etmp), PYTHONPATH=pkg_root())
    u.meta['engine'] = dict(python_key=s.ENGINE_PYTHON, cwd=attempt, log=log,
                            env={k: v for k, v in sorted(env.items()) if v is not None})
    spec = os.path.join(attempt, '.engine_spec.json')      # never inline: the argv is the log's header line (engine_child)
    with open(spec + '.tmp', 'w') as f:
        json.dump(a, f)
    os.replace(spec + '.tmp', spec)
    try:
        res_p = legacy_call('exopipe.phase3.lib.search.tier_sublst', ['--engine-child', spec], s.ENGINE_PYTHON, env,
                            log, unit=u, cwd=attempt, module=True)
    finally:
        shutil.rmtree(etmp, ignore_errors=True)
    u.meta['engine'].update(exit=res_p.rc, wall_s=res_p.wall_s)
    res = None
    if os.path.exists(result):
        with open(result) as f:
            res = json.load(f)
    if res is None:
        raise RuntimeError(f'engine process ended with status {res_p.rc} and no result record (killed? out of memory?); '
                           f'attempt kept: {attempt}; log tail: {log_tail(log)}')
    if not res.get('ok'):
        if res.get('refusal'):
            raise refusal(f'{res["message"]} (engine refusal; attempt kept: {attempt})')
        raise RuntimeError(f'engine {res.get("type")}: {res.get("message")} (attempt kept: {attempt}; log {log})')
    rr = _run_root(attempt, plan['label'])
    imgs = [r for r in _read_csv(os.path.join(rr, 'v_deep_images.csv')) if r.get('stokes') == plan['stokes']]
    if plan['date']:
        imgs = [r for r in imgs if r.get('date', '')[:10] == plan['date']]
    txt = ''
    try:
        with open(log, errors='replace') as f:
            txt = f.read()
    except OSError:
        pass
    summ = _SUMMARY_RE.findall(txt)
    facts = dict(rc=res.get('rc'), image_rows=len(imgs), summary=(' '.join(summ[-1]) if summ else ''))
    u.meta['engine'].update(facts)
    if res.get('rc') == 0 and not imgs:
        skip = re.findall(r'(P3-POLICY-SKIP[^\n]*|INCREMENTAL - nothing admitted[^\n]*)', txt)
        raise no_input(f'the engine searched no image of {plan["cell"]} {plan["stokes"]}: '
                       f'{skip[-1] if skip else "no image row written"} (attempt {attempt})')
    return facts


# ---------------------------------------------------------------------------------------------------------------------
# fit stage (port of exopipe_ops/sublst_fit_positions.py as a sidecar; spec 1.4 row 4, 7.2 'fit')
# ---------------------------------------------------------------------------------------------------------------------

FIT_EXTRA = ['frame', 'frame_sha1', 'fit_frac_px']       # the detection_positions schema: cand_id + DET_COLS + these


def frame_rel(label, r):
    sub = 'iresid' if r['stokes'] == 'I' else 'vresid'
    return f"Run_{label}/{sub}/{r['lst']}_{r['band']}/{r['date']}_{r['stokes']}_redo_resid_{r['band']}.fits"


def cutout_check(d, w, cut_path, ra, dec, half=None):
    """'' when the search's own residual cutout of this detection equals the frame's pixels at its location (NaN as 0,
    value for value) and is the window the search cuts around the detection (with half; else the detection's peak pixel
    is the cutout's centre, +- 1 px); else the reason (SFP:74-119).
    The cutout's grid is placed on the frame's through its CENTRE pixel, where the detection is, not through its corner
    (0, 0) as SFP does: a detection near the horizon has a cutout whose corner lies off the sky, where the projection gives
    no position (NaN), and SFP's int(round(NaN)) raised (10h Red I 2026-12-12, per-hour scratch run 2026-12-14). On a grid
    that is the frame's, both give the same offset. The centre fixes the grid's offset only, so its scale and orientation
    are tested too: a step of s = max(1, half the cutout's half-width) pixels along each cutout axis (either direction,
    else one pixel, the first on the sky) must be the same step on the frame (review of PR 232, finding 4).
    half: the search's cutout half-size on this frame (candidates.cutout_half_pix of its header). The search cuts
    [x - half, x + half] around the detection's pixel on each axis, clipped at the frame's edges (candidates._cutout),
    so a detection within half pixels of an edge has a narrower cutout whose centre is not the detection: with half
    given, the cutout must be exactly the search's window around the detection's pixel (07h 36-50 MHz I 2026-12-12:
    101 x 103 px cutouts of detections 49 columns from the right edge of a 2358 px frame, refused as off centre).
    Without it, the cutout's centre (SFP)."""
    import numpy as np
    from astropy.io import fits
    from astropy.wcs import WCS
    if not os.path.exists(cut_path):
        return 'no search cutout'
    with fits.open(cut_path, memmap=False) as hc:
        cdat = np.squeeze(hc[0].data).astype(np.float64)
        wc = WCS(hc[0].header).celestial
    ny, nx = cdat.shape
    cx, cy = (nx - 1) // 2, (ny - 1) // 2
    rac, dec_c = [float(v) for v in wc.pixel_to_world_values(cx, cy)]
    xc, yc = [float(v) for v in w.world_to_pixel_values(rac, dec_c)]
    if not all(math.isfinite(v) for v in (xc, yc)):
        return 'the cutout centre has no position on the frame (off the sky)'
    xci, yci = int(round(xc)), int(round(yc))
    if not (abs(xc - xci) < 1e-3 and abs(yc - yci) < 1e-3):
        return f'cutout grid is not the frame grid (offset {xc - xci:+.4f}, {yc - yci:+.4f} px)'
    s = max(1, min(cx, cy) // 2)                            # the grid's scale and orientation (the centre fixes its offset only)
    for ex, ey in ((1, 0), (0, 1)):
        for sg in (s, -s, 1, -1):
            r2, d2 = [float(v) for v in wc.pixel_to_world_values(cx + sg * ex, cy + sg * ey)]
            x2, y2 = [float(v) for v in w.world_to_pixel_values(r2, d2)]
            if math.isfinite(x2) and math.isfinite(y2):
                break
        else:
            return f'the cutout grid cannot be tested along its axis {1 if ex else 2}: no step from its centre is on the sky'
        if not (abs(x2 - xc - sg * ex) < 1e-3 and abs(y2 - yc - sg * ey) < 1e-3):
            return (f'cutout grid is not the frame grid (a step of {sg * ex}, {sg * ey} px on the cutout is '
                    f'{x2 - xc:+.4f}, {y2 - yc:+.4f} px on the frame)')
    xi, yi = xci - cx, yci - cy
    H, W = d.shape
    ref = np.full((ny, nx), np.nan)
    ys, xs, ye, xe = max(0, yi), max(0, xi), min(H, yi + ny), min(W, xi + nx)
    if ye <= ys or xe <= xs:
        return 'cutout lies outside the frame'
    ref[ys - yi:ye - yi, xs - xi:xe - xi] = d[ys:ye, xs:xe]
    if not np.array_equal(np.nan_to_num(ref), np.nan_to_num(cdat)):
        return (f'cutout pixels differ from the frame (max |diff| '
                f'{float(np.nanmax(np.abs(np.nan_to_num(ref) - np.nan_to_num(cdat)))):.4g})')
    xd, yd = [float(v) for v in w.world_to_pixel_values(ra, dec)]
    if half is not None:            # candidates._cutout: [x - half, x + half] clipped to [0, n) on both axes,
        if not (math.isfinite(xd) and math.isfinite(yd)):                         # n its frame's first axis
            return 'the detection has no position on the frame (off the sky)'
        n, X, Y = H, int(round(xd)), int(round(yd))
        want = (max(0, X - half), min(n, X + half + 1), max(0, Y - half), min(n, Y + half + 1))
        if (xi, xi + nx, yi, yi + ny) != want:
            return (f'the detection is not where the search cut its cutout (the cutout is x {xi}-{xi + nx - 1}, y '
                    f'{yi}-{yi + ny - 1} on the frame; around the detection, pixel {X}, {Y}, the search cuts x '
                    f'{want[0]}-{want[1] - 1}, y {want[2]}-{want[3] - 1})')
        return ''
    if abs((xd - xi) - (nx - 1) / 2.0) > 1.0 or abs((yd - yi) - (ny - 1) / 2.0) > 1.0:
        return (f'the detection is not where the search cut its cutout ({xd - xi:.1f}, {yd - yi:.1f} px in a '
                f'{nx} x {ny} cutout, not at its centre)')
    return ''


def frac_px(w, ra, dec):
    x, y = [float(t) for t in w.world_to_pixel_values(float(ra), float(dec))]
    return math.hypot(x - round(x), y - round(y))


def _fit_frame(job):
    """One frame (SFP fit_frame): memory-mapped, its LST at MJD-MID, every detection's cutout checked and fitted."""
    root, rel, cutroot, rows, how = job
    import numpy as np
    from astropy.io import fits
    from astropy.wcs import WCS
    from astropy.time import Time
    import astropy.units as au
    from exopipe.phase3.core import fitting
    from exopipe.phase3.lib.search.candidates import cutout_half_pix
    s = cfg().search_sublst
    path = os.path.join(root, rel)
    h1 = hashlib.sha1()
    with open(path, 'rb') as f:
        for blk in iter(lambda: f.read(1 << 22), b''):
            h1.update(blk)
    sha = h1.hexdigest()
    out = []
    with fits.open(path, memmap=False) as hd:
        h = hd[0].header
        d = np.squeeze(hd[0].data)
        w = WCS(h).celestial
        half = cutout_half_pix(h)                       # the search's own cutout half-size on this frame
        lstd = Time(h['MJD-MID'], format='mjd').sidereal_time('apparent', longitude=s.FIT_LST_LON_DEG * au.deg).deg
        for i, r in rows:
            ra, dec, snr = float(r['ra']), float(r['dec']), float(r['snr'])
            cp_rel = f"transients/Run_{how['label']}/candidates/{r['cand_id']}/{r['cand_id']}_resid.fits"
            chk = cutout_check(d, w, os.path.join(cutroot, cp_rel), ra, dec, half=half)
            v, sg = fitting.forced_value_rms(d, w, ra, dec)       # verbatim deep_forced_radio.forced_value_rms (1d5d559)
            if how['function'] == 'legacy':
                import deep_forced_radio as DFR                     # exopipe_ops in place (spec Q11 fallback)
                o = DFR.detection_position(d, w, h, ra, dec, v, sg, snr, r['band'], r['stokes'], lstd,
                                           k_template=tuple(how['k'][r['stokes']]))
            else:
                o = fitting.detection_position(d, w, h, ra, dec, v, sg, snr, r['band'], r['stokes'], lstd,
                                               k=tuple(how['k'][r['stokes']]), tier='sublst')
            for col in s.FIT_BLANKED:
                o[col] = ''
            floor = ''
            for col in ('pos_stat_maj_arcsec', 'pos_stat_min_arcsec'):
                if o['pos_kind'] in ('gaussian', 'template') and o[col] == '0.0':
                    o[col] = s.FIT_STAT_FLOOR
                    floor = f'stat below 0.05 arcsec written as {s.FIT_STAT_FLOOR}'
            fpx = f"{frac_px(w, o['pos_ra'], o['pos_dec']):.4f}" if o['pos_kind'] in ('gaussian', 'template') else ''
            out.append((i, dict(cand_id=r['cand_id'], stokes=r['stokes'], frame=rel, frame_sha1=sha, fit_frac_px=fpx,
                                _cutout=cp_rel, _check=chk or 'equal', _in_frac=frac_px(w, ra, dec), _floor=floor, **o)))
    return out


def fit_sidecar(root, label, out_dir, prev_dir=None, only_dates=None, nproc=None, say=print):
    """Fit every row of <root>/transients/Run_<label>/master_catalog.csv on its frame under <root> (frames of rows not
    re-fitted are taken from prev_dir's sidecar, per-hour mode). Writes <out_dir>/fit_positions.csv and
    fit_positions_summary.json; returns (csv path, json path, summary). Content test F1-F3 refuse. F4 (fitted rows
    within FIT_ON_CENTRE_PX of a pixel centre) does not refuse a unit: the summary records fitted_rows and
    fitted_on_pixel_centre, and the 10-minute catalog step sums them over the LST's units and refuses there
    (tier_sublst.fit_on_centre_pool in lib/catalog). Production's sublst_fit_positions.py ran F4 once per pooled LST
    catalog (S-G14; 15h: 6 of 4,007 fitted rows, passed); a unit of tens of rows meets chance pairs (2 of 42,
    15h 36 MHz V, 2026-12-18)."""
    from exopipe.phase3.core import fitting
    c = cfg()
    s = c.search_sublst
    cat = os.path.join(_run_root(root, label), 'master_catalog.csv')
    with open(cat, newline='') as f:
        rd = csv.reader(f)
        hdr = next(rd)
        raw = [x for x in rd]
    if 'pos_kind' in hdr:
        raise refusal(f'{cat} already carries pos_kind - the fit stage fits the peak-position record once')
    ix = {k: hdr.index(k) for k in ('cand_id', 'lst', 'date', 'band', 'stokes', 'ra', 'dec', 'snr')}
    rows = [{k: x[j] for k, j in ix.items()} for x in raw]
    if any(len(x) != len(hdr) for x in raw):
        raise refusal(f'{cat} has rows whose length is not the header\'s')
    prev = {}
    if prev_dir and os.path.exists(os.path.join(prev_dir, 'fit_positions.csv')):
        prev = {r['cand_id']: r for r in _read_csv(os.path.join(prev_dir, 'fit_positions.csv'))}
    k = {S: fitting.k_template('sublst', S) for S in ('I', 'V')}
    how = dict(label=label, function=s.FIT_FUNCTION, k=k)
    if s.FIT_FUNCTION not in ('core', 'legacy'):
        raise refusal(f'search_sublst.FIT_FUNCTION = {s.FIT_FUNCTION!r}: core or legacy')
    byf, missing, res = {}, [], {}
    for i, r in enumerate(rows):
        if only_dates is not None and r['date'] not in only_dates and r['cand_id'] in prev:
            res[i] = dict({kk: prev[r['cand_id']].get(kk, '') for kk in ['cand_id'] + fitting.DET_COLS + FIT_EXTRA},
                          stokes=r['stokes'], _check='equal (previous fit kept)', _floor='', _in_frac=1.0)
            continue
        rel = frame_rel(label, r)
        base = root if os.path.exists(os.path.join(root, rel)) else (prev_dir if prev_dir and
                                                                     os.path.exists(os.path.join(prev_dir, rel)) else None)
        if base is None:
            missing.append(f"{r['cand_id']}: no frame {rel}")
            continue
        byf.setdefault((base, rel), []).append((i, r))
    if missing:
        raise refusal(f'F1: {len(missing)} detection(s) without the frame their search wrote, e.g. {missing[:3]}')
    jobs = sorted(((b, rel, b, rs, how) for (b, rel), rs in byf.items()), key=lambda j: -len(j[3]))
    t0 = time.time()
    n = nproc or s.FIT_NPROC
    if jobs:
        if n > 1 and len(jobs) > 1:
            import multiprocessing as mp
            with mp.get_context('fork').Pool(min(n, len(jobs))) as pool:
                for out in pool.imap_unordered(_fit_frame, jobs, chunksize=1):
                    for i, rec in out:
                        res[i] = rec
        else:
            for j in jobs:
                for i, rec in _fit_frame(j):
                    res[i] = rec
    bad = []
    if sorted(res) != list(range(len(rows))):
        bad.append(f'F2: {len(res)} fitted records for {len(rows)} rows')
    nocut = [res[i]['cand_id'] + ': ' + res[i]['_check'] for i in sorted(res) if not res[i]['_check'].startswith('equal')]
    if nocut:
        bad.append(f'F1: {len(nocut)} detection(s) whose frame is not the frame the search read, e.g. {nocut[:3]}')
    f3 = []
    for i in sorted(res):
        o, r = res[i], rows[i]
        if o['pos_kind'] not in ('gaussian', 'template', 'peak'):
            f3.append(f"{o['cand_id']}: pos_kind {o['pos_kind']!r}")
            continue
        try:
            sm, sn = float(o['pos_stat_maj_arcsec']), float(o['pos_stat_min_arcsec'])
        except ValueError:
            sm = sn = float('nan')
        if not (math.isfinite(sm) and math.isfinite(sn) and sm > 0 and sn > 0):
            f3.append(f"{o['cand_id']}: statistical error {o['pos_stat_maj_arcsec']!r}/{o['pos_stat_min_arcsec']!r}")
        if any(o.get(col, '') != '' for col in s.FIT_BLANKED):
            f3.append(f"{o['cand_id']}: the deep systematic was not blanked")
        if abs(float(o['peak_ra']) - float(r['ra']) % 360.0) > 1e-5 or abs(float(o['peak_dec']) - float(r['dec'])) > 1e-5:
            f3.append(f"{o['cand_id']}: peak_ra/peak_dec {o['peak_ra']},{o['peak_dec']} is not the input {r['ra']},{r['dec']}")
    if f3:
        bad.append(f'F3: {len(f3)} row(s), e.g. {f3[:3]}')
    # F4 counted, not refused here: the catalog step refuses at the LST pool (sublst_fit_positions.py F4 / S-G14 scope)
    fp = [float(res[i]['fit_frac_px']) for i in res if res[i].get('fit_frac_px') not in ('', None)]
    on_ctr = sum(1 for x in fp if x < s.FIT_ON_CENTRE_PX)
    if fitting.on_centre_excess(on_ctr, len(fp), s.FIT_ON_CENTRE_MAX_FRAC):
        say(f'F4 at this unit alone: {on_ctr} of {len(fp)} fitted rows within {s.FIT_ON_CENTRE_PX} px of a pixel '
            f'centre - recorded; the catalog step tests the LST pool')
    kinds, per_frame = {}, {}
    for i in res:
        kk = f"{res[i]['stokes']}:{res[i]['pos_kind']}"
        kinds[kk] = kinds.get(kk, 0) + 1
        pf = per_frame.setdefault(res[i]['frame'], [0, 0])
        pf[0] += 1
        pf[1] += res[i]['pos_kind'] == 'peak'
    summ = dict(stage='search fit (sublst sidecar)', catalogue=cat, rows=len(rows), frames=len(byf),
                fit_function=s.FIT_FUNCTION, k_template={S: list(v) for S, v in k.items()}, kinds=dict(sorted(kinds.items())),
                fitted_rows=len(fp), fitted_on_pixel_centre=on_ctr,
                stat_written_at_record_precision=sum(1 for i in res if res[i].get('_floor')),
                cutouts_equal=len(res) - len(nocut),
                input_rows_on_pixel_centre=sum(1 for i in res if res[i].get('_in_frac', 1.0) < s.FIT_ON_CENTRE_PX),
                attempt=root,
                peak_fallback_fraction_per_frame={fr: round(v[1] / v[0], 4) for fr, v in sorted(per_frame.items())},
                peak_fallback_fraction=(round(sum(v[1] for v in per_frame.values()) /
                                              max(1, sum(v[0] for v in per_frame.values())), 4)),
                refitted_dates=sorted(only_dates) if only_dates is not None else 'all', seconds=round(time.time() - t0, 1),
                refused=bad)
    if bad:
        raise refusal('fit content test failed (sidecar not written): ' + '; '.join(bad))
    os.makedirs(out_dir, exist_ok=True)
    out_csv = os.path.join(out_dir, 'fit_positions.csv')
    out_json = os.path.join(out_dir, 'fit_positions_summary.json')
    cols = ['cand_id'] + fitting.DET_COLS + FIT_EXTRA
    # the sidecar and its summary placed together (core/placement.atomic_many: the replaced files' group, mode and ACL, or the
    # directory's rule for new ones), the CSV renamed first. An attribute refusal places neither; a failed second rename leaves
    # the CSV placed and names it. Either is a PlacementRefusal (a record.Refusal): the unit's refusal
    from exopipe.phase3.core import placement
    placement.sweep([out_csv, out_json])        # a killed earlier write's temporary files
    with placement.atomic_many([out_csv, out_json]) as tmps:
        with open(tmps[out_csv], 'w', newline='') as f:
            wr = csv.DictWriter(f, fieldnames=cols, extrasaction='ignore')
            wr.writeheader()
            wr.writerows(res[i] for i in sorted(res))
        with open(tmps[out_json], 'w') as f:
            json.dump(summ, f, indent=1)
    say(f"fit: {len(rows)} detections on {len(byf)} frames: {summ['kinds']}; {len(fp)} fitted, {on_ctr} on a pixel "
        f"centre; peak-fallback fraction {summ['peak_fallback_fraction']}")
    return out_csv, out_json, summ


# ---------------------------------------------------------------------------------------------------------------------
# products of an attempt / published dir, by class
# ---------------------------------------------------------------------------------------------------------------------

def products(root, plan):
    """[(path, class, ctx)] of the products under an attempt or published dir (published layout = attempt layout). ctx
    tells the class tests the tier, unit and the master a parent catalogue was made on; the two tests that judge the row
    dates against data_decisions are also told the night a per-hour append adds (``appended``: search/tests._excluded_since)."""
    label, cell, S, band = plan['label'], plan['cell'], plan['stokes'], plan['band']
    unit = dict(tier=TIER, stokes=S, cell=cell)
    dated = dict(unit, appended=plan['date']) if plan.get('date') else unit
    rr = _run_root(root, label)
    out = []
    from exopipe.phase3.lib.search import gate_population as GP
    for name, cls in (('master_catalog.csv', 'detections'), ('v_deep_ledger.csv', 'gate_ledger'),
                      (GP.FILE, 'gate_population'),            # the frozen populations: tested here as in the deep step
                      ('v_deep_images.csv', 'image_ledger'), ('search_table_record.csv', 'search_table_record')):   # the table's
        p = os.path.join(rr, name)                                                                                # record: 55b0263
        if os.path.exists(p):
            out.append((p, cls, dated if cls in ('detections', 'image_ledger') else unit))
    for p in sorted(glob.glob(os.path.join(rr, 'refusals', '*_excluded.csv'))):
        out.append((p, 'refusal_record', unit))
    for p in sorted(glob.glob(os.path.join(rr, 'sigstack', '*_sigstack.fits'))):
        out.append((p, 'noise_map', unit))
    sub = 'iresid' if S == 'I' else 'vresid'
    for p in sorted(glob.glob(os.path.join(root, f'Run_{label}', sub, cell, f'*_{S}_redo_resid*_{band}.fits'))):
        out.append((p, 'search_frame', unit))
    if os.path.isdir(os.path.join(rr, 'candidates')) and os.listdir(os.path.join(rr, 'candidates')):
        out.append((os.path.join(rr, 'candidates'), 'candidate_stamps', unit))
    master = os.path.join(plan['coadd'], 'coadd_final', f'I_deep_Taper_R075_{band}.fits')
    for cand in (os.path.join(root, 'catdir'), os.path.join(root, 'flow', f'{cell}_10min', 'catdir')):
        g = sorted(glob.glob(os.path.join(cand, '*.gaul.csv')))
        if g:
            out += [(p, 'master_catalog', dict(master=master, tier=TIER)) for p in g]
            break
    for cand in (os.path.join(root, 'v110_out'), os.path.join(root, 'flow', f'{cell}_10min', 'v110_out')):
        p = os.path.join(cand, 'V_top100_fp_gate_p3.csv')
        if os.path.exists(p):
            out.append((p, 'fp_gate_verdicts', dict(unit, catalog=os.path.join(rr, 'master_catalog.csv'))))
            break
    p = os.path.join(root, 'fit_positions.csv')
    if os.path.exists(p):
        out.append((p, 'detection_positions', dict(unit, attempt=root)))
    for p in sorted(glob.glob(os.path.join(root, f'{cell}.log')) + glob.glob(os.path.join(root, f'{cell}_????-??-??.log'))):
        out.append((p, 'sublst_search_log', {}))
    return out


def verify(u, root, plan, label='verify', prods=None, unchanged=frozenset(), stamps_only=None):
    """The content test of every product under root (precheck: recorded as checks, not as outputs). A per-hour append's
    verify (verify_append) passes the products it listed, the search frames ``unchanged`` (paths) whose tests are not run
    again, and ``stamps_only``: the cand_ids whose stamps are read (the candidate_stamps test still matches the stamp
    directories against every catalogue row); see verify_append for when a file may be left out."""
    from exopipe.phase3.core import validate
    ok = True
    n = 0
    for p, cls, ctx in (products(root, plan) if prods is None else prods):
        n += 1
        if not has_tests(cls):
            _untested(u, cls, p)
            ok = False
            continue
        if p in unchanged:
            continue
        if cls == 'candidate_stamps' and stamps_only is not None:
            ctx = dict(ctx, only=stamps_only)
        for r in validate.run(cls, p, **ctx):
            u.check(f"{label}:{r['name']}", r['passed'], value=r['value'], detail=r['detail'], cls=cls, path=p)
            ok = ok and r['passed']
    u.check(f'{label}:products_found', n > 0, value=n, detail=f'products under {root}')
    return ok and n > 0


# ---------------------------------------------------------------------------------------------------------------------
# the verify of a per-hour append: the files the append wrote are tested; every other file of the published cell is
# proven unchanged, by its inode, size and times, since a content test of the whole cell passed
# ---------------------------------------------------------------------------------------------------------------------

SKIPPABLE = ('search_frame', 'candidate_stamps')    # the classes whose older files a per-hour verify may leave unread


def _entry_state(path):
    """The state cell_manifest keeps of one non-directory entry (os.lstat; never follows a link)."""
    import stat
    try:
        st = os.lstat(path)
    except OSError as e:
        return ('unreadable', type(e).__name__)
    if stat.S_ISREG(st.st_mode):
        if st.st_size == 0 and path.endswith('.lock'):
            return ('lock', st.st_ino)          # an empty lock file: a writer's open() changes its times, never its bytes
        return ('f', st.st_size, st.st_mtime_ns, st.st_ino, st.st_ctime_ns)
    return ('o', st.st_mode, st.st_ino, st.st_ctime_ns)   # a link or special file: never changed but by a new inode


def cell_manifest(root, threads=1):
    """{path relative to ``root``: state} of every entry under ``root`` ({} when there is no ``root``): a directory
    ('d', inode); a file ('f', size, mtime_ns, inode, ctime_ns); an empty *.lock file ('lock', inode); anything else (a
    symbolic link: never followed) ('o', mode, inode, ctime_ns); an entry that cannot be listed or stat'ed
    ('unreadable', error). Directories are listed level by level and files stat'ed by ``threads`` threads: a cold stat
    on Lustre is a round trip to the servers (~50 ms measured on lwacalim07, 2026-12-21)."""
    from concurrent.futures import ThreadPoolExecutor
    if not os.path.isdir(root):
        return {}
    out, files = {}, []

    def listing(d):
        try:
            with os.scandir(d) as it:
                return [(e.path, e.is_dir(follow_symlinks=False), e.inode()) for e in it], None
        except OSError as e:
            return [], type(e).__name__
    with ThreadPoolExecutor(max(1, int(threads))) as ex:
        level = [root]
        while level:
            nxt = []
            for d, (ents, err) in zip(level, ex.map(listing, level)):
                if err:
                    out[os.path.relpath(d, root)] = ('unreadable', err)
                for p, isdir, ino in ents:
                    if isdir:
                        out[os.path.relpath(p, root)] = ('d', ino)
                        nxt.append(p)
                    else:
                        files.append(p)
            level = nxt
        for p, st in zip(files, ex.map(_entry_state, files)):
            out[os.path.relpath(p, root)] = st
    return out


def manifest_digest(man):
    """sha256 (hex) of a cell_manifest."""
    return hashlib.sha256(json.dumps(sorted(man.items()), separators=(',', ':')).encode()).hexdigest()


def products_digest(prods, root):
    """sha256 (hex) of a product list (products(root, plan)): each product's path relative to ``root``, class and test
    context, without the night the append adds (``appended``: it differs for every append to one cell, and the digest of one
    append is compared by the next)."""
    items = sorted((os.path.relpath(p, root), cls,
                    json.dumps({k: v for k, v in ctx.items() if k != 'appended'}, sort_keys=True, default=str))
                   for p, cls, ctx in prods)
    return hashlib.sha256(json.dumps(items).encode()).hexdigest()


def window_changes(pre, post, written, removed=()):
    """What changed in a published cell between ``pre`` and ``post`` (its cell_manifest right before and right after a
    publish) that the publish of ``written`` (paths relative to the cell) does not explain: [text], empty when nothing.
    The publish writes only the files of ``written``, each copied to a temporary name beside it and renamed over it
    (copy_tree -> core/placement.copy), makes the directories they need, and sweeps its own files' stale temporary names
    (placement.sweep), and removes the files of ``removed`` (emptied_refusals). Every written file must be a file
    afterwards, every removed one gone; every other entry must be exactly as it was. An
    entry that cannot be listed or stat'ed, before or after, is a change (nothing proves it unchanged): so a manifest
    that holds one is never recorded as verified."""
    from exopipe.phase3.core import tempnames
    made = set()
    for w in written:
        d = os.path.dirname(w)
        while d and d not in made:
            made.add(d)
            d = os.path.dirname(d)
    bad = []
    for rel in sorted(set(pre) | set(post)):
        a, b = pre.get(rel), post.get(rel)
        if 'unreadable' in ((a or ('',))[0], (b or ('',))[0]):
            bad.append(f'{rel}: unreadable {list(a) if a else None} -> {list(b) if b else None}')
            continue
        if rel in written:
            if not b or b[0] not in ('f', 'lock'):
                bad.append(f'{rel}: written by the publish but not a file after it ({b})')
            continue
        if rel in removed:
            if b:
                bad.append(f'{rel}: to be removed by the publish but there after it')
            continue
        if a == b:
            continue
        if a is None and rel in made:
            continue                                # a directory the publish made for its files (a written file is in it)
        prod = tempnames.product_of(os.path.basename(rel))
        if b is None and prod and os.path.join(os.path.dirname(rel), prod) in written:
            continue                                # a written file's stale temporary file, swept by the publish
        bad.append(f'{rel}: ' + ('added' if a is None else 'missing' if b is None else f'changed {list(a)} -> {list(b)}'))
    return bad


def _catalog_rows(pub, label):
    """({cand_id: (header, row)}, '') of the cell's master_catalog.csv as read from disk (a cand_id on two rows keeps the
    last: the candidate_stamps test refuses such a catalogue whatever it reads, its directories never match the rows);
    (None, why) when it cannot be read as UTF-8 CSV (UnicodeError, csv.Error - a NUL byte -, OSError): no proof of which
    rows changed, so the append tests every product and the content tests say what is wrong."""
    p = os.path.join(_run_root(pub, label), 'master_catalog.csv')
    rows = {}
    if not os.path.exists(p):
        return rows, ''
    try:
        with open(p, newline='', encoding='utf-8') as f:
            rd = csv.reader(f)
            head = tuple(next(rd, []))
            i = head.index('cand_id') if 'cand_id' in head else None
            for row in rd:
                rows[row[i] if i is not None and i < len(row) else None] = (head, tuple(row))
    except (UnicodeError, csv.Error, OSError) as e:
        return None, f'{p} cannot be read as CSV ({type(e).__name__}: {e})'
    return rows, ''


def _plain_frame(rel):
    """The plain search frame of a frame path (a pbcorr frame's plain partner; a plain frame itself)."""
    return rel.replace('_redo_resid_pbcorr_', '_redo_resid_', 1)


_FRAME_NIGHT = re.compile(r'(\d{4})-(\d\d)-(\d\d)(?:T(\d\d))?_')


def _reread_share(key, every):
    """The re-read share (0 .. every-1) of an older search frame or stamp, keyed by its plain search frame's path
    relative to the cell (_plain_frame; a stamp: the frame it is compared with), so a frame, its pbcorr partner and its
    stamps are re-read together. The share is (the day number of the frame's night + its 10-minute window) mod every,
    read from the <YYYY-MM-DD>[T<NN>]_ that opens the frame's name (tests.frame_path; T00 to T05: the six 10-minute
    windows of the hour searched): the window frames of a night take consecutive shares and each next night starts one
    share later, so the frames of consecutive nights fill the shares evenly and an append opens about 1/every of them
    (a hash of the path spread them unevenly: 10 to 32 of 149 frames per share on 06h Red I). A name that does not open
    with a date: sha1 of the key. Fixed per file, so the share an append re-reads, advancing by one at each append,
    reaches every older file within ``every`` appends."""
    m = _FRAME_NIGHT.match(os.path.basename(str(key)))
    if m:
        try:
            day = datetime.date(int(m.group(1)), int(m.group(2)), int(m.group(3))).toordinal()
            return (day + int(m.group(4) or 0)) % every
        except ValueError:                      # not a calendar date: the hash below
            pass
    return int.from_bytes(hashlib.sha1(str(key).encode()).digest()[:8], 'big') % every


def verify_context(plan):
    """(sha256, parts) of what the content tests of an older search frame or stamp read besides the published cell and
    the code: the tests' names (core/validate.tests_for of the SKIPPABLE classes), the engine values they read
    (lib/frames/deep_engine.engine_values, this tier's and 'deep'), the PB maps the pbcorr test may resolve
    (lib/frames/tests._resolve_pb: the co-add root table's root of the cell, every <root>/<cell>/coadd_final/PB_* with
    its size, times and inode) and the numpy and astropy versions. When any of these differs from the record that
    verified the cell, the append tests every product (verify_append). The code is the verified state's code map
    (verified_link: record.code_current, DESIGN 11.5)."""
    import astropy
    import numpy
    from exopipe.phase3.core import validate
    from exopipe.phase3.lib.frames.deep_engine import engine_values
    names = {cls: sorted(n for n, _fn in validate.tests_for(cls)) for cls in SKIPPABLE}
    try:
        from exopipe.phase3.lib.frames.deep_cells import roots_table
        root = roots_table().get(plan['cell'])
    except Exception as e:                      # noqa: BLE001 - the pbcorr test then resolves no map either
        root = f'unreadable: {type(e).__name__}'
    pb = {}
    if root and not root.startswith('unreadable'):
        d = os.path.join(root, plan['cell'], 'coadd_final')
        try:
            pb = {n: _entry_state(os.path.join(d, n)) for n in sorted(os.listdir(d)) if n.startswith('PB_')}
        except OSError as e:
            pb = {'unreadable': type(e).__name__}
    parts = dict(tests=names, engine_values={t: engine_values(t) for t in (TIER, 'deep')}, pb_root=root,
                 pb_maps=pb, numpy=numpy.__version__, astropy=astropy.__version__)
    return hashlib.sha256(json.dumps(parts, sort_keys=True, default=str).encode()).hexdigest(), parts


def verified_link(out_root, plan, manifest, prods, context, threads=1):
    """The record that verified the published cell in the state whose cell_manifest digest is ``manifest``: (unit name,
    '', its meta.verified_cell) or (None, why not, {}). The search records of this cell and Stokes
    (<out>/_records/search/<unit>[_<night>].json) are read newest first; the first done one that verified the cell
    (meta.verified_cell, written by verify_append) decides: it must name this published dir, this manifest, this product
    list (products_digest) and this verify_context, and the code map it names (verified_cell.code: the code that ran in
    that verify, merged with its own link's map for the modules it did not load - every link of the chain of scoped
    verifies back to the last full one) must be the code this process would run (record.code_current, the --resume rule
    of DESIGN 11.5: every module in the map has, on disk now, the hash of the code that ran; append_window has checked
    that no module this process loaded changed on disk since).
    Its manifest holds every file's inode and change time (ctime, set by the kernel on every change and never settable by
    a writer): a cell changed since, by anyone, has another manifest, and the append then tests every product."""
    from concurrent.futures import ThreadPoolExecutor
    from exopipe.phase3.core import record
    d = os.path.join(out_root, '_records', 'search')
    base = _unit_name(plan['arm'], plan['cell'], plan['stokes'])
    pat = re.compile(re.escape(base) + r'(_\d{4}-\d\d-\d\d)?\.json')
    try:
        names = [n for n in os.listdir(d) if pat.fullmatch(n)]
    except OSError:
        names = []

    def mtime(n):
        try:
            return os.lstat(os.path.join(d, n)).st_mtime_ns
        except OSError:
            return -1
    with ThreadPoolExecutor(max(1, int(threads))) as ex:
        order = sorted(zip(ex.map(mtime, names), names), reverse=True)
    for _t, n in order:
        try:
            with open(os.path.join(d, n)) as f:
                rec = json.load(f)
        except (OSError, ValueError):
            continue
        vc = (rec.get('meta') or {}).get('verified_cell') or {}
        if rec.get('status') != 'done' or not vc:
            continue
        unit = n[:-len('.json')]
        if os.path.realpath(vc.get('dir') or '') != os.path.realpath(plan['publish']):
            return None, f'the last record that verified the cell, {unit}, names another published dir ({vc.get("dir")})', {}
        if vc.get('manifest') != manifest:
            return None, (f'the published cell is not in the state {unit} verified (a file or directory changed, appeared '
                          f'or vanished since)'), {}
        if vc.get('products') != prods:
            return None, f'the product list differs from the one {unit} verified', {}
        if vc.get('context') != context:
            return None, (f'the content tests or their settings differ from those {unit} verified the cell with '
                          f'(verify_context)'), {}
        code = vc.get('code')
        if not isinstance(code, dict) or not code:
            return None, f'the state {unit} verified names no code map (verified_cell.code)', {}
        same, why = record.code_current(dict(code=code, code_files=vc.get('code_files') or {}))
        if not same:
            return None, f'the code is not the code that verified the cell ({unit} and its links): {why}', {}
        return unit, '', vc
    return None, f'no done record of {base} ({len(names)} record(s)) verified the published cell', {}


def append_window(run, plan, attempt):
    """Taken under the cell's lease right before a per-hour publish (after seed_changed): the files the publish will
    write (paths relative to the published cell), the cell's catalogue rows and then its cell_manifest (in that order: a
    catalogue changed after its rows were read is in the manifest), the verify_context, and the record that verified the
    cell in this very state (verified_link; None = the append tests every product, 'why' says why) with the re-read
    share this append takes (its 'reread.next'). verify_append reads it after the publish."""
    from exopipe.phase3.core import record
    s = cfg().search_sublst
    if s.VERIFY_SCOPE not in ('append', 'full'):
        raise refusal(f"search_sublst.VERIFY_SCOPE {s.VERIFY_SCOPE!r} is neither 'append' nor 'full'")
    every = s.VERIFY_REREAD_EVERY
    if isinstance(every, bool) or not isinstance(every, int) or every < 1:
        raise refusal(f'search_sublst.VERIFY_REREAD_EVERY {every!r} is not a whole number >= 1')
    pub, t0 = plan['publish'], time.time()
    rows, rows_why = _catalog_rows(pub, plan['label'])
    w = dict(pub=pub, written={os.path.relpath(dst, pub) for _src, dst in _publish_files(plan, attempt)}, rows=rows,
             removed={os.path.relpath(p, pub) for p in emptied_refusals(plan, attempt)},
             link=None, link_code=({}, {}), reread_every=every, reread_slice=0)
    w['pre'] = cell_manifest(pub, s.VERIFY_STAT_THREADS)
    w['context'], _parts = verify_context(plan)
    changed = {}
    record.code_fingerprint(changed)
    if s.VERIFY_SCOPE == 'full':
        w['why'] = "search_sublst.VERIFY_SCOPE = 'full'"
    elif changed:
        w['why'] = f'code this process loaded was edited on disk since: {", ".join(sorted(changed)[:5])}'
    elif rows is None:
        w['why'] = f'the published catalogue before the publish: {rows_why}'
    else:
        prods = products(pub, plan) if os.path.isdir(pub) else []
        w['link'], w['why'], vc = verified_link(run.out_root, plan, manifest_digest(w['pre']),
                                                products_digest(prods, pub), w['context'], s.VERIFY_STAT_THREADS)
        try:
            w['reread_slice'] = int((vc.get('reread') or {}).get('next') or 0) % every
        except (TypeError, ValueError):
            w['reread_slice'] = 0
        if w['link']:
            w['link_code'] = (dict(vc['code']), dict(vc.get('code_files') or {}))
    w['seconds'] = round(time.time() - t0, 1)
    return w


def _unchanged_since_verified(pub, plan, prods, w):
    """(search frames not to read again, cand_ids whose stamps are read, number of catalogue rows, {'frames', 'stamps':
    how many older ones are re-read as this append's share}, '') of a per-hour append whose published cell was, before
    the publish, the state record w['link'] verified; (None, None, 0, {}, why) when the catalogue after the publish
    cannot be read (the append then tests every product). A search frame is read when the publish wrote it or its plain
    partner (the pbcorr test reads both); a stamp when its catalogue row is new, changed (any byte of the header or the
    row), when the publish wrote a file of its directory, or when it wrote the frame the stamp is compared with. Every
    other frame and stamp is read when the _reread_share of its plain frame is the append's w['reread_slice'] (a check
    below the file system: a lost or silently corrupted object keeps its inode and times)."""
    from exopipe.phase3.lib.search import tests as ST
    written, label, every, share = w['written'], plan['label'], w['reread_every'], w['reread_slice']
    after, why = _catalog_rows(pub, label)
    if after is None:
        return None, None, 0, {}, f'the published catalogue after the publish: {why}'
    frames, reread = set(), dict(frames=0, stamps=0)
    for p, cls, _ctx in prods:
        if cls == 'search_frame':
            rel = os.path.relpath(p, pub)
            if rel not in written and _plain_frame(rel) not in written:
                if _reread_share(_plain_frame(rel), every) == share:
                    reread['frames'] += 1
                else:
                    frames.add(p)
    before = w['rows']
    pre = os.path.join(os.path.relpath(_run_root(pub, label), pub), 'candidates') + os.sep
    stamped = {x[len(pre):].split(os.sep, 1)[0] for x in written if x.startswith(pre)}
    only = set()
    for c, row in after.items():
        if c in stamped or before.get(c) != row:
            only.add(c)
            continue
        r = dict(zip(row[0], row[1]))
        fr = ST.frame_path(pub, label, *(str(r.get(k, '')) for k in ('lst', 'band', 'date', 'stokes')))
        if os.path.relpath(fr, pub) in written:
            only.add(c)
        elif _reread_share(os.path.relpath(fr, pub), every) == share:
            only.add(c)
            reread['stamps'] += 1
    return frames, frozenset(only), len(after), reread, ''


def verify_append(u, plan, w):
    """The verify of a per-hour append, on the published cell right after the publish (``w`` = append_window, taken right
    before it). Returns (passed, the products tested or proven unchanged). run_unit rolls the publish back when it does
    not pass or raises.

    1. The publish changed nothing but its own files: the cell's cell_manifest now and before the publish differ only in
       the files written, the directories made for them and their swept temporary files (window_changes); anything else
       changed, missing, added or unreadable refuses (check verify:older_files_unchanged), as a failed content test does.
    2. When record w['link'] verified the cell in the state it was in before the publish (verified_link: same inodes,
       sizes and times, product list, verify_context and code), the content tests of every product run except those of
       the older search frames and stamps that nothing written touches and that are not this append's re-read share
       (_unchanged_since_verified): every cumulative record, log and map, the night's frames, the stamps of new or
       changed rows and 1/VERIFY_REREAD_EVERY of the older frames and stamps are tested, and the candidate_stamps test
       still matches the stamp directories against every catalogue row. Otherwise (or when the catalogue cannot be read)
       every product is tested (the verify before this change), with a note saying why.
    3. When the tests pass, the cell's state after the publish (its manifest, taken BEFORE the tests, its product list,
       its verify_context, the next re-read share and its code map: the code this run executed, merged - after a scoped
       verify - with the link's map for the modules this run did not load) is recorded as verified (meta.verified_cell)
       for the next append - unless code this process loaded was edited on disk during the run
       (record.code_fingerprint), or a module this run loaded has another hash than the link's map names for it (a
       module the run had not loaded when verified_link checked the map, edited before its first import): then nothing
       is recorded and the next append tests every product. A file changed after the manifest was taken - while the
       tests ran or at any time later - has another inode or ctime, so the next append finds no verified state and tests
       every product.

    Limit: Lustre keeps a file's times in whole seconds, taken from the clock of the node that writes. A write in place
    that keeps the size and lands in the same second as the file's last change - or, with clocks that differ between
    nodes, within that offset of it - leaves (inode, size, mtime, ctime) as they were; the rotating re-read reads such a
    file again within VERIFY_REREAD_EVERY appends. `lfs data_version` (a data version the storage servers keep per file,
    changed by every write) would tell such a write apart without clocks; it is not used here."""
    from exopipe.phase3.core import record
    s = cfg().search_sublst
    pub, threads, t0 = w['pub'], s.VERIFY_STAT_THREADS, time.time()
    post = cell_manifest(pub, threads)
    removed = w.get('removed') or set()
    bad = window_changes(w['pre'], post, w['written'], removed)
    older = sum(1 for r in w['pre'] if r not in w['written'] and r not in removed)
    u.check('verify:older_files_unchanged', not bad, value=len(bad) if bad else older,
            detail=(f'{len(bad)} change(s) the publish does not explain: ' + '; '.join(bad[:5]) +
                    (' ...' if len(bad) > 5 else '')) if bad else
            f'{older} older entries of {pub} as before the publish; {len(w["written"])} file(s) written')
    scope = dict(mode='append' if w['link'] else 'full', why=w.get('why') or '', verified_by=w['link'],
                 written=len(w['written']), entries=len(post), window_s=w.get('seconds'))
    u.meta['verify_scope'] = scope
    if bad:
        return False, []
    prods = products(pub, plan)
    frames, only = frozenset(), None
    if w['link']:
        fr, on, n_rows, reread, why = _unchanged_since_verified(pub, plan, prods, w)
        if why:
            scope.update(mode='full', why=why)
        else:
            frames, only = fr, on
            n_frames = sum(1 for _p, c, _x in prods if c == 'search_frame')
            scope.update(frames_tested=n_frames - len(frames), frames_unchanged=len(frames), stamps_tested=len(only),
                         rows=n_rows, reread=dict(reread, share=w['reread_slice'], every=w['reread_every']))
            u.check('verify:unchanged_since_verified', True, value=len(frames) + n_rows - len(only),
                    detail=f'{len(frames)} search frame(s) and {n_rows - len(only)} stamp(s) not read again: unchanged '
                           f'(inode, size, mtime, ctime) since {w["link"]} verified the cell; {n_frames - len(frames)} '
                           f'frame(s) and {len(only)} stamp(s) tested, of which {reread["frames"]} and '
                           f'{reread["stamps"]} older ones as re-read share {w["reread_slice"]} of {w["reread_every"]}')
    if only is None:
        u.note(f'verify: every product of the published cell tested: {scope["why"]}')
    t1 = time.time()
    ok = verify(u, pub, plan, label='verify', prods=prods, unchanged=frames, stamps_only=only)
    scope.update(post_s=round(t1 - t0, 1), tests_s=round(time.time() - t1, 1))
    if ok:
        changed, files = {}, {}
        code = record.code_fingerprint(changed, files)
        # the link's map (a scoped verify: the files proven unchanged were tested by the links' code); a module this run
        # loaded with another hash than the map names was edited between verified_link's check and its first import
        link_code, link_files = w['link_code'] if only is not None else ({}, {})
        drift = sorted(m for m, h in code.items() if m in link_code and link_code[m] != h)
        if changed:
            u.note(f'verify: no verified state recorded: code this process loaded was edited on disk during the run '
                   f'({", ".join(sorted(changed)[:5])}); the next append tests every product')
        elif drift:
            u.note(f'verify: no verified state recorded: code this run loaded after the check before the publish is '
                   f'not the code its link verified with ({", ".join(drift[:5])}: edited on disk in between); the next '
                   f'append tests every product')
        else:
            nxt = (w['reread_slice'] + 1) % w['reread_every'] if only is not None else 0
            code_map, files_map = dict(link_code), dict(link_files)
            code_map.update(code)
            files_map.update(files)
            u.meta['verified_cell'] = dict(dir=pub, manifest=manifest_digest(post), entries=len(post),
                                           products=products_digest(prods, pub), context=w['context'],
                                           reread=dict(every=w['reread_every'], next=nxt), code=code_map,
                                           code_files=files_map)
    return ok, prods


def _publish_files(plan, attempt):
    """[(src file, dst file)] of a publish (PUBLISH_ITEMS + the fit sidecar), rsync -a layout (SP:53-55)."""
    s = cfg().search_sublst
    pub = plan['publish']
    pairs = []
    items = [it.format(label=plan['label'], cell=plan['cell'], arm=plan['arm']) for it in s.PUBLISH_ITEMS]
    items += ['fit_positions.csv', 'fit_positions_summary.json']
    for rel in items:
        src = os.path.join(attempt, rel)
        dst = os.path.join(pub, os.path.basename(rel))
        if plan['date'] and rel == f"{plan['cell']}.log":
            dst = os.path.join(pub, f"{plan['cell']}_{plan['date']}.log")     # a per-hour append keeps the pass's log
        if os.path.isdir(src):
            for dp, _dn, fn in os.walk(src):
                for f in fn:
                    sp = os.path.join(dp, f)
                    pairs.append((sp, os.path.join(dst, os.path.relpath(sp, src))))
        elif os.path.exists(src):
            pairs.append((src, dst))
    return pairs


def publish(u, run, plan, attempt):
    """Copy the attempt's products to <out>/search_<arm>/<cell>_<S>/ (SP:53-55). Returns (pub, rollback) - rollback()
    restores the published dir as it was before this publish (per-hour mode: the published cumulative files are backed up
    under <out>/_superseded/<unit>_<UTC>/ first; new files are removed, then the directories made for them, deepest
    first, each only when empty). A file that cannot be placed (copy_tree: PlacementRefusal) rolls the publish back here
    and refuses, saying whether the rollback succeeded (_undo_publish); any other error in the copies (an OSError, a
    kill) rolls it back too, is noted in the record with what the rollback did, and is raised."""
    from exopipe.phase3.core import placement
    pub = plan['publish']
    pairs, gone = _publish_files(plan, attempt), emptied_refusals(plan, attempt)
    backup = os.path.join(run.out_root, '_superseded', f'{plan["unit"]}_{utc_stamp()}')
    saved, created, made, seen = [], [], [], set()

    def rollback():
        for b, dst in saved:
            copy_tree(b, dst)
        for dst in created:
            try:
                os.remove(dst)
            except OSError:
                pass
        for d in sorted(made, key=lambda x: x.count(os.sep), reverse=True):    # the directories this publish made,
            try:                                                                # deepest first, each only when empty
                os.rmdir(d)
            except OSError:
                pass
    try:
        for src, dst in pairs:
            if os.path.lexists(dst):            # the published file kept first: a verified copy, placed by the
                b = os.path.join(backup, os.path.relpath(dst, pub))     # backup directory's rule (core/placement.copy);
                os.makedirs(os.path.dirname(b), exist_ok=True)          # a dangling link is not new: its copy fails
                placement.copy(dst, b, times=True)                      # and the publish rolls back, the link kept
                saved.append((b, dst))
            else:
                created.append(dst)
                d = os.path.dirname(dst)
                while d and d not in seen and not os.path.isdir(d):    # the directories the copy will make for it
                    made.append(d)
                    seen.add(d)
                    d = os.path.dirname(d)
                seen.add(d)
            copy_tree(src, dst)
        for dst in gone:                        # a refusal record without a row left (drop_own_refusals): kept, then removed
            b = os.path.join(backup, os.path.relpath(dst, pub))
            os.makedirs(os.path.dirname(b), exist_ok=True)
            placement.copy(dst, b, times=True)
            saved.append((b, dst))
            os.remove(dst)
    except BaseException as e:                  # a file not placed, an OSError, a kill: the publish is undone
        refused = isinstance(e, placement.PlacementRefusal)
        if refused and saved and saved[-1][1] == dst:   # the refused file itself is as it was: not restored or removed
            saved.pop()
        elif refused and created and created[-1] == dst:
            created.pop()
        n = len(saved) + len(created)
        of = f'the {n} file(s) published before it' if refused else f'the publish ({n} file(s) placed or being placed)'
        done, what = _undo_publish(u, rollback, pub, backup if saved else None, of)
        if done:
            what = f'{of} rolled back (' + (f'replaced ones restored from {backup}, ' if saved else '') + \
                'new ones removed)'
        if refused:
            raise placement.PlacementRefusal(f'publish: {e} - {what}; attempt kept: {attempt}') from e
        u.note(f'publish raised ({type(e).__name__}: {e}): {what}; attempt kept: {attempt}')
        raise                                   # the error itself, whether or not the rollback succeeded
    u.meta['published'] = dict(dir=pub, files=len(pairs), replaced=len(saved), backup=backup if saved else None)
    return pub, rollback


def _undo_publish(u, rollback, pub, backup, of='the publish'):
    """publish's rollback() of a publish that raised or of a per-hour append whose verify failed or raised: what
    happened, to say in the record - rolled back, or the rollback of ``of`` FAILED (it raised; the published cell
    ``pub`` may then hold a partial publish), with where the replaced files are (``backup``; None: no file was
    replaced). Returns (rolled back, text). A kill during the rollback (KeyboardInterrupt, SystemExit) is noted here
    and raised."""
    try:
        rollback()
        return True, 'publish rolled back'
    except BaseException as e:                  # noqa: B902 - the record says what is on disk either way
        what = (f'the rollback of {of} FAILED ({type(e).__name__}: {e}) - {pub} may hold a partial publish; the '
                f'replaced files are in {backup or "(none: no file was replaced)"}')
        if not isinstance(e, Exception):        # a second Ctrl-C, a kill: said in the record, then raised
            u.note(what)
            raise
        return False, what


def _write_report(u, out_dir, root, plan):
    os.makedirs(out_dir, exist_ok=True)
    p = os.path.join(out_dir, 'verify_report.json')
    rep = dict(root=root, unit=u.name, tier=TIER, written=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
               tests=[{k: t.get(k) for k in ('name', 'passed', 'value', 'detail', 'path', 'cls')} for t in u.tests])
    from exopipe.phase3.core import placement
    placement.sweep([p])                        # a killed earlier write's temporary file
    with placement.atomic(p) as tmp, open(tmp, 'w') as f:    # placed (core/placement.atomic); a refusal: the unit's
        json.dump(rep, f, indent=1, default=str)            # (keys in their order: not atomic_write_json's sorted keys)
    return p


def _print_plan(plan, stages, attempt):
    print(f"\n[{plan['unit']}] {plan['cell']} Stokes {plan['stokes']} arm {plan['arm']} label {plan['label']}"
          + (f" per-hour night {plan['date']}" if plan['date'] else ' (every night)'))
    print(f"  stages: {', '.join(stages)}")
    print(f"  tree {plan['tree']}  ({len(plan['windows'])} windows; nights {len({k[:10] for k in plan['windows']})}, "
          f"admitted {len(plan['admitted'])}, excluded now {plan['excluded_nights'] or 'none'}, refused by Phase 2 "
          f"{plan['phase2_refused'] or 'none'})")
    if plan['included_dates']:
        print(f"  included windows: {', '.join(plan['included_dates'])}")
    if plan.get('nonmember_nights'):
        print(f"  night(s) outside the window Masters, with the alignment rms (mJy) of the Stokes I sanity gates: "
              f"{plan['nonmember_nights']}")
    print(f"  co-add copy {plan['coadd']}")
    for name, ok, det in plan['gates']:
        print(f"  gate {'PASS' if ok else 'STOP'} {name}: {det}")
    if plan['refuse']:
        print(f"  -> REFUSED: {plan['refuse']}")
    elif plan.get('stand'):
        print(f"  -> WOULD STAND: {plan['stand']}")
    elif plan['noinput']:
        print(f"  -> NO-INPUT: {plan['noinput']}")
    else:
        print(f"  inputs: {len(plan['inputs'])} files fingerprinted")
        print(f"  attempt {attempt}")
        print(f"  engine (core.legacy.run, site PYTHON[{cfg().search_sublst.ENGINE_PYTHON!r}]): run_deep_cell("
              f"{plan['lst']!r}, {plan['band']!r}, label={plan['label']!r}, stokes={plan['stokes']!r}, cadence='10min'"
              + (f", included_dates=<{len(plan['included_dates'])} windows>" if plan['included_dates'] else '') + ')')
        print(f"  lease: {cfg().search_sublst.LEASE} ({cfg().search_sublst.MEM_RESERVE_GB} GB per unit)")
        if 'publish' in stages:
            print(f"  publish -> {plan['publish']}" + (' (exists: --fresh moves it to _superseded)'
                                                      if os.path.isdir(plan['publish']) and not plan['date'] else ''))


def _prior_attempt(run, unit):
    from exopipe.phase3.core import record
    rec = record.load_record(run.out_root, run.step, unit)
    if not rec:
        return None, None
    m = rec.get('meta') or {}
    if m.get('attempt') and os.path.isdir(m['attempt']) and not m.get('attempt_removed'):
        return m['attempt'], rec
    pub = (m.get('published') or {}).get('dir')
    if pub and os.path.isdir(pub):
        return pub, rec
    return None, rec


def attempt_dir(work_root, arm, cell, stokes, date):
    """The path of a NEW attempt directory: <scratch>/<WORK_SUBDIR>/<cell>_<S>[_<night>]_<UTC to the second>. A per-hour
    attempt carries its night, and a name already taken (an attempt kept by a unit of the same cell that started in the
    same second) gets this process's id: no unit ever seeds into, or appends its log to, another unit's attempt."""
    p = os.path.join(work_root, cfg().search_sublst.WORK_SUBDIR.format(arm=arm),
                     '_'.join(x for x in (cell, stokes, date, utc_stamp()) if x))
    return f'{p}_p{os.getpid()}' if os.path.exists(p) else p


def stokes_v_waits(lst, band, night):
    """Why the Stokes V search of the night's windows waits in ``band`` (its note, core/v_state.py), or None."""
    from exopipe.phase3.core import v_state as VS
    d = VS.read_note(cfg().paths.SUBLST_ROOT, lst, night) or {}
    if d.get('state') != VS.WAITING:
        return None
    why = d.get('reasons') or {}
    return why.get(band) or why.get(f'{lst}_{band}') or next(iter(why.values()), f'{VS.CODE}: {VS.note_path("", lst, night)}')


def run_unit(args, run, cell, lst, band, stokes, date, stages, work_root):
    s = cfg().search_sublst
    arm = _arm(args)
    unit = _unit_name(arm, cell, stokes, date)
    replay = getattr(args, 'replay_attempt', None)
    wait = stokes_v_waits(lst, band, date) if stokes == 'V' and date else None
    if wait:                              # before any gate or lease: nothing of the published cell is read or written
        return run.waits(unit, wait, tier=TIER, cell=cell, stokes=stokes, arm=arm, date=date)

    def planned():
        plan = preflight(args, run, cell, lst, band, stokes, date)
        plan['unit'] = unit
        # an intermittent pass starts clean (NOCAT:62-68): a published dir of an earlier search would be merged into silently
        if not date and 'publish' in stages and os.path.isdir(plan['publish']) and not run.fresh and not plan['refuse'] \
                and not plan['noinput']:
            plan['gates'].append(('publish.starts_clean', False, f'{plan["publish"]} exists'))
            plan['untouched'] = True
            plan['refuse'] = (f'{plan["publish"]} holds the published search of an earlier run: a pass starts clean '
                              f'(NOCAT:62-68) - --fresh moves it to {run.out_root}/_superseded/ first, or search one '
                              f'night with --epochs')
        return plan

    def resume_skip(plan):
        if not (run.resume and 'detect' in stages and not plan['refuse'] and not plan['noinput']):
            return False
        ok, why = run.resume_check(unit, plan['inputs'], plan['admitted'])
        if ok:
            u = run.unit(unit, tier=TIER)
            u.status, u.reason = 'skipped-valid', why
            print(f'[{unit}] resume: {why}')
        return ok

    plan = planned()
    attempt = attempt_dir(work_root, arm, cell, stokes, date)
    if run.dry_run:
        _print_plan(plan, stages, attempt)
        if replay:
            print(f'  replay attempt (read-only): {replay}')
        u = run.unit(unit, tier=TIER)
        u.status = 'refused' if plan['refuse'] else ('no-input' if plan['noinput'] else
                                                     'skipped-valid' if plan.get('stand') else 'planned')
        u.reason = plan['refuse'] or plan['noinput'] or plan.get('stand') or ''
        return
    if resume_skip(plan):
        return
    # the cell's lease, from before the seed until the unit ends (held_cell_lease). The plan above read the published cell
    # BEFORE the lease was held: another search of the cell may have published since (during a wait for the lease, or in
    # the seconds between that plan and the lease). So under the lease the resume check is made again (the same unit, run
    # twice, is skipped the second time, never refused over the first's record), the unit plans again (the gates on the
    # published cell: night not yet searched, size rule, appended headers), and only then is the attempt directory named
    if run.upstream_refused(unit, tier=TIER, cell=cell, stokes=stokes):   # refused upstream (core/record.py)
        return
    held = contextlib.ExitStack()
    try:
        clease = held.enter_context(held_cell_lease(run, plan, unit, stages))
        if clease is not None:
            if resume_skip(plan):
                held.close()
                return
            plan = planned()
            attempt = attempt_dir(work_root, arm, cell, stokes, date)
    except BaseException:
        held.close()
        raise
    if plan.get('stand'):                 # judged on the plan made under the lease (the cell as the last search left it)
        held.close()
        stand(run, unit, plan)
        print(f'[{unit}] per-hour rerun: stands ({plan["stand"]})', flush=True)
        return
    with held, run.unit(unit, tier=TIER, cell=cell, stokes=stokes, arm=arm, label=plan['label'], date=date) as u:
        if clease is not None:
            u.meta['cell_lease'] = dict(dir=clease.dir, waited_s=round(clease.waited_s, 1), planned_under_lease=True)
        u.meta.update(stages=stages, tree=plan['tree'], coadd=plan['coadd'], windows=len(plan['windows']),
                      excluded_nights=plan['excluded_nights'], phase2_refused=plan['phase2_refused'], gates=plan['gates'],
                      included_dates=plan['included_dates'])
        if plan.get('late_for_grouping'):     # GROUPED_GATE: what the audit pass lists (a late search of a grouped night)
            u.meta['late_for_grouping'] = plan['late_for_grouping']
        for name, ok, det in plan['gates']:
            if ok or not (plan['noinput'] and not plan['refuse']):
                u.check(f'preflight:{name}', ok, detail=det)
        if plan['refuse']:
            # already searched: the published cell is as it was, and so is a done record of the unit (RefusedUntouched)
            u.refuse(plan['refuse'], untouched=plan.get('untouched', False))
        if plan['noinput']:
            raise no_input(plan['noinput'])
        u.set_admitted(plan['admitted'])
        if 'detect' in stages:
            for p in plan['inputs']:
                u.add_input(p)
        if plan['excluded_nights']:
            u.note(f"data_decisions-excluded nights {plan['excluded_nights']}: their windows are dropped inside the engine "
                   f"(E9; printed, written to no refusal file - recorded here, UNACCOUNTED_EPOCHS='record')")
        if plan['phase2_refused']:
            u.note(f"nights Phase 2 refused, dropped inside the engine: {plan['phase2_refused']}")
        # ---- where the stages read from ---------------------------------------------------------------------------
        root = None
        if replay:
            if 'detect' in stages or 'publish' in stages:
                u.refuse('--replay-attempt runs fit and/or verify on an existing attempt read-only: drop detect/publish '
                         'from --stages')
            root = os.path.abspath(replay)
            if not os.path.isdir(_run_root(root, plan['label'])):
                u.refuse(f'--replay-attempt {root}: no transients/Run_{plan["label"]}/ (not an attempt of this label)')
            u.add_input(os.path.join(_run_root(root, plan['label']), 'master_catalog.csv'))
        elif 'detect' not in stages:
            root, _rec = _prior_attempt(run, unit)
            if root is None:
                u.refuse(f'stages {",".join(stages)} without detect need the previous detect record of {unit} under '
                         f'{run.out_root}/_records/search/ naming its attempt or published dir (none found)')
            u.note(f'stages read the attempt named by the previous record: {root}')
        lease = None
        if 'detect' in stages:
            wait_free(work_root, s.FAST_MIN_FREE_GB, s.DISK_WAIT_S, f'{unit}')
            lease = make_lease('search_sublst', run.out_root, unit, lst)
            if lease is not None:
                lease.acquire(say=lambda m: print(f'[{unit}] {m}', flush=True))
                u.meta['lease'] = dict(mode=lease.mode, dir=lease.dir, capacity=lease.capacity,
                                       waited_s=round(lease.waited_s, 1))
        try:
            if 'detect' in stages:
                os.makedirs(attempt, exist_ok=True)
                u.meta['attempt'] = attempt
                print(f'[{unit}] detect: attempt {attempt}', flush=True)
                facts = detect(run, u, plan, attempt)
                print(f"[{unit}] detect: {facts['summary'] or 'engine returned ' + str(facts['rc'])}; "
                      f"{facts['image_rows']} image rows", flush=True)
                root = attempt
        finally:
            if lease is not None:
                lease.release()
        own = root == attempt                      # this run's own attempt (else a replay / earlier attempt: read only)
        side = attempt if own else os.path.join(run.out_root, 'replay' if replay else 'restage', unit)
        if 'fit' in stages:
            cat = os.path.join(_run_root(root, plan['label']), 'master_catalog.csv')
            if not os.path.exists(cat):
                # the engine creates master_catalog.csv with its first candidate row (candidates.py:277-282): a search with
                # 0 candidates has none (01h_50MHz V, published 2026-10-08: '3 epochs -> 0 candidates'). Nothing to fit -
                # never an error; but a catalogue missing after the engine reported candidates refuses (review 2026-10-13)
                n_eng = (u.meta.get('engine') or {}).get('rc')
                if n_eng:
                    u.refuse(f'fit: no {cat} although the engine reported {n_eng} candidate(s)')
                u.note(f'fit: no master_catalog.csv under {root} (0 detections) - nothing to fit, no sidecar written')
            else:
                fit_sidecar(root, plan['label'], side, prev_dir=plan['publish'] if date else None,
                            only_dates=set(plan['included_dates']) if date else None,
                            say=lambda m: print(f'[{unit}] {m}', flush=True))
                if not own:
                    record_output(u, os.path.join(side, 'fit_positions.csv'), 'detection_positions', tier=TIER,
                                  stokes=stokes, cell=cell, attempt=root)
        if 'verify' in stages and not (own and date and 'publish' in stages):
            # per-hour mode verifies AFTER the transactional publish (the attempt holds only the new night's frames):
            # append_window before it, verify_append after it
            ok = verify(u, root, plan, label='verify')
            if not own or 'publish' not in stages:
                record_output(u, _write_report(u, side, root, plan), 'sublst_verify_report')
            if not ok:
                u.note(f'verify failed: nothing published; attempt kept: {root}')
                return
        if 'publish' in stages:
            if not own:
                u.refuse('publish copies this run\'s own attempt only')
            if clease is not None and not os.path.exists(clease.path):
                u.refuse(f'publish: this unit no longer holds the lease of the cell ({clease.path} is gone: reclaimed '
                         f'as stale after a long gap in its heartbeat) - another search of the cell may have started: '
                         f'nothing is published; run the unit again; attempt kept: {attempt}')
            from exopipe.phase3.core import outside_code
            outside_code.refuse_changed(f'nothing is published; attempt kept: {attempt}', u._loaded_code())
            if not date and os.path.isdir(plan['publish']):          # --fresh (checked in the plan): move the old one aside
                old = os.path.join(run.out_root, '_superseded', f'{unit}_{utc_stamp()}')
                os.makedirs(os.path.dirname(old), exist_ok=True)
                os.rename(plan['publish'], old)
                u.note(f'--fresh: the earlier published search moved to {old}')
            if date:
                why = seed_changed(_run_root(plan['publish'], plan['label']), plan.get('seed_state'))
                if why:
                    u.refuse(f'publish: {why}: the night\'s rows are NOT published (the copy would drop the rows added '
                             f'meanwhile) - run the unit again; attempt kept: {attempt}')
            window = append_window(run, plan, attempt) if date and 'verify' in stages else None
            pub, rollback = publish(u, run, plan, attempt)
            if window is not None:
                backup = u.meta['published']['backup']
                try:
                    ok, verified = verify_append(u, plan, window)
                except BaseException:           # an error in the verify (a catalogue it cannot read, a kill) is no pass
                    _done, what = _undo_publish(u, rollback, pub, backup)
                    u.note(f'verify of the published cell raised after the per-hour append: {what}; attempt kept: '
                           f'{attempt}')
                    raise                       # the verify's own error, whether or not the rollback succeeded
                if not ok:
                    done, what = _undo_publish(u, rollback, pub, backup)
                    if not done:
                        u.refuse(f'verify of the published cell failed after the per-hour append ('
                                 f'{"; ".join(t["name"] for t in u.failed_tests()[:3])}), and {what}; attempt kept: '
                                 f'{attempt}')
                    u.note(f'verify of the published cell failed after the per-hour append: {what}; attempt kept: '
                           f'{attempt}')
                    return
                for p, cls, ctx in verified:        # tested (or proven unchanged) by verify_append: recorded, not re-run
                    u.add_output(p, cls, test=False, **ctx)
            else:
                for p, cls, ctx in products(pub, plan):
                    record_output(u, p, cls, **ctx)
            print(f'[{unit}] published -> {pub}', flush=True)
            if not u.failed_tests() and not (getattr(args, 'sublst_keep_attempt', False) or s.KEEP_ATTEMPT_ON_SUCCESS):
                shutil.rmtree(attempt, ignore_errors=True)
                u.meta['attempt_removed'] = True
        elif own:
            for p, cls, ctx in products(attempt, plan):
                record_output(u, p, cls, **ctx)


def run(args, run):
    """Tier sublst: one unit per (cell, Stokes) - see the module docstring."""
    c = cfg()
    check_overrides('search_sublst', TIER)
    if getattr(args, 'inject', None):
        raise refusal('--inject on tier sublst: the injected residual tree is built outside this step (OPS sublst_inject.py, '
                      'not in MOVE_PLAN; spec Q9) - search an injected tree with --sublst-arm BI')
    production_guard(run.out_root, (c.paths.SUBLST_ROOT,), run.dry_run)
    from exopipe.phase3.lib.search import gate_population as GP
    listed = [x.strip() for x in str(getattr(args, 'stages', None) or '').split(',') if x.strip()]
    if GP.BACKFILL_STAGE in listed:     # on request, alone: the frozen gate populations of published attempts
        if listed != [GP.BACKFILL_STAGE]:
            raise refusal(f'--stages {GP.BACKFILL_STAGE} runs alone; also listed: '
                          f'{[x for x in listed if x != GP.BACKFILL_STAGE]}')
        return gate_backfill(args, run)
    if getattr(args, 'gate_backfill_write', False):
        raise refusal(f'--gate-backfill-write is a switch of --stages {GP.BACKFILL_STAGE} only; this run lists '
                      f'{listed or "all stages"}')
    from exopipe.phase3.lib.search import sublst_switch as SW
    sw = [x for x in listed if x in SW.STAGES]
    if sw:                              # the 10-minute switch's promotion (docs/specs/tenmin_switch.md step P), alone
        if listed != sw[:1]:
            raise refusal(f'--stages {sw[0]} runs alone; also listed: {[x for x in listed if x != sw[0]]}')
        sel = [f'--{a.replace("_", "-")}' for a in ('cells', 'lsts', 'scopes', 'exclude_cells', 'stokes', 'epochs')
               if getattr(args, a, None)]
        if sel:
            raise refusal(f'--stages {sw[0]} acts on every unit of the switch together (search_sublst.SWITCH_LSTS); '
                          f'it takes none of {sel}')
        return SW.run_stage(sw[0], args, run)
    if getattr(args, 'promote_plan', None):
        raise refusal(f'--promote-plan is an argument of --stages {SW.STAGE_APPLY} / {SW.STAGE_PLAN} only; this run lists '
                      f'{listed or "all stages"}')
    stages = stage_list(args, c.search_sublst.STAGES, tier=TIER)
    workers = max(1, int(getattr(args, 'workers', None) or 1))
    if workers > 1 and 'fit' in stages and int(c.search_sublst.FIT_NPROC or 1) > 1:
        # the fit stage forks a process pool (fit_sidecar); forked while another unit's thread holds a lock (astropy's
        # lazyproperty lock inside a FITS read), the children wait on it forever - the scratch run of 2026-12-14 hung 50
        # minutes in fit with --workers 2. Production runs one unit at a time (the chain passes no --workers).
        raise refusal(f'--workers {workers}: the fit stage forks {c.search_sublst.FIT_NPROC} processes per unit, which '
                      f'deadlocks under concurrent unit threads; run one unit per process (--workers 1, the default; a '
                      f'scratch run may split --cells over several processes - a per-hour chain run passes no --cells)')
    units = expand_units(args)
    from exopipe.phase3.core import fitsio
    if run.dry_run:
        work_root = getattr(args, 'work', None) or (c.site.SCRATCH_ROOT or {}).get(socket.gethostname()) \
            or '<node-local scratch: --work or site SCRATCH_ROOT>'
    else:
        work_root = fitsio.scratch_root(getattr(args, 'work', None))
    print(f'search --tier sublst: {len(units)} unit(s), arm {_arm(args)}, stages {",".join(stages)}, out {run.out_root}, '
          f'lease {c.search_sublst.LEASE}', flush=True)
    jobs = [(args, run, cell, lst, band, S, date, stages, work_root) for cell, lst, band, S, date in units]
    def one(j):
        name = _unit_name(_arm(args), j[2], j[5], j[6])
        try:
            run_unit(*j)
        except Exception as e:                  # recorded as the unit's error (exit 1); the other units still run
            record_failure(run, name, e, tier=TIER)
            print(f'[{name}] ERROR {type(e).__name__}: {e}', flush=True)
    if workers == 1 or run.dry_run:
        for j in jobs:
            one(j)
    else:
        from exopipe.phase3.core.runner import UnitPool
        with UnitPool(max_workers=workers) as ex:
            list(ex.map(one, jobs))
    if run.dry_run:
        return dry_exit(run, 'unit(s)')
    return None


if __name__ == '__main__':          # the engine child of detect (core.legacy.run module mode); never a user command
    if len(sys.argv) == 3 and sys.argv[1] == '--engine-child':
        sys.exit(engine_child(sys.argv[2]))
    sys.exit('this module is run through `exopipe3 search --tier sublst`')
