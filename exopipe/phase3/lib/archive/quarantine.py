"""Pre-search quarantine of a deep (cell, Stokes)'s earlier archive search frames (`exopipe3 archive quarantine`; the search
step's `quarantine` stage calls ``quarantine_for_search``; crosscheck group 10: archive owns this function).

Production: ops/p3s5_quarantine_frames.py <cell> <S> <launch epoch>, run by the deep search fleet before every FRESH attempt
(p3s5_search_fleet.sh:194-197, never when a completed attempt is adopted), from /lustre/gh/main/exopipe, with P3S5_QROUND
from the launch (p3s5_launch.sh:22-23) and P3_COADD_ROOT unset (:197-198). It
  1. checks the membership rulings of the cell's master (membership.verify + verify_products) and moves NOTHING when they fail
     or when no cell root holds coadd_final/weights.csv (:34-49; gate G7);
  2. selects every archive file of <root>/<LST>/*/<run>/<scope>/<S>/deep/ whose name has '_msub' and whose mtime is before the
     launch epoch (:50-51; archive_quarantine.SELECT_RULE - deep defect D2 kept);
  3. renames each to <root>/Run_SEARCH_QUARANTINE_<round>/<same relative path> (G4 destination free, G5 inode + size), one
     manifest row each in p3s5_state/frame_quarantine/<cell>_<S>.csv (path, dest, bytes, md5, cell, stokes, moved_at) (:52-67).

Here (refactor window, DESIGN 11.1): the PLAN (selection, destinations, G4, G3, md5) is evaluated in this process with the
helper's literal rule; the membership precheck runs production's code in a child (core.legacy.run, '-c' with sys.path[0] =
the production repo exactly as :37-39 - an in-process import would resolve the worktree's moved membership module); every
APPLY - on the production archive (paths.PRODUCTION_WRITES) as on a mirror archive root (--archive-root) - moves with the
port of the helper's move loop (common.quarantine_move, :58-67). The helper itself is never run: it writes its manifest
under paths.OPS_ROOT (p3s5_state/frame_quarantine, :18), which v2 never writes. A NEW round's manifest of record is
<archive.SEARCH_QUARANTINE_RECORDS_DIR>/<cell>_<S>.csv, one directory per round under archive.RECORDS_ROOT, with the round's
record (its launch epoch); a round production used, or a round of another launch epoch, refuses (round_gate). The old
p3s5_state manifests stay where they are, read only (the refactor chat's decision of 2026-11-27, cutover row 64 step 2).
"""
import csv
import fcntl
import glob
import io
import json
import math
import os
import re
import time

from exopipe.phase3.core.record import NoInput, Refusal
from exopipe.phase3.lib.archive import common as K

_PRECHECK = r'''
import os, sys
sys.path.insert(0, %(repo)r)
os.environ.setdefault('NUMPY_MADVISE_HUGEPAGE', '0')
from exopipe.phase3 import membership as _MB
cell = sys.argv[1]
roots = %(roots)r
marker = %(marker)r
cands = ["%%s/%%s" %% (os.environ.get('P3_COADD_ROOT', roots[0]), cell)] + ["%%s/%%s" %% (r, cell) for r in roots[1:]]
base = next((b for b in cands if os.path.exists("%%s/%%s" %% (b, marker))), None)
if base is None:
    print("PRECHECK-NO-INPUTS %%s: no cell inputs to judge the membership rulings - NOTHING quarantined - STOPPED" %% cell)
    sys.exit(4)
_vm = _MB.verify(base)
_vp = _MB.verify_products(base)
v = _vm + _vp
if len(sys.argv) > 2:          # D-ADMIT: the violations, for the parent's reading of the cell's admitted nights
    import json
    with open(sys.argv[2], 'w') as _f:
        json.dump({'base': base, 'membership': _vm, 'products': _vp}, _f)
if v:
    print("PRECHECK-FAIL %%s: master fails the membership rulings (%%s%%s) - the search would refuse it; NOTHING quarantined - STOPPED"
          %% (cell, v[0][:160], " ..." if len(v) > 1 else ""))
    sys.exit(5)
print("PRECHECK-OK %%s %%s" %% (cell, base))
'''


# the narrow allowance key of the v2 deep search's archive writes (paths.PRODUCTION_WRITES_ALLOWED): its quarantine round, its
# archive frames and the launch file begin_launch writes
ALLOW_KEY = 'archive:search_deep'


def _q():
    return K.sec('archive_quarantine')


def launch_epoch(value=None):
    """The launch epoch (UTC s): --launch-epoch, else the content of archive_quarantine.LAUNCH_EPOCH_FILE (written by
    begin_launch, `exopipe3 archive quarantine --begin-launch`). Required: the fleet refuses an unset launch epoch
    (p3s5_search_fleet.sh:37)."""
    if value not in (None, ''):
        try:
            x = float(value)
        except (TypeError, ValueError):
            x = float('nan')
        if not math.isfinite(x):
            raise Refusal(f'--launch-epoch {value!r}: not a finite number (UTC s) - REFUSED')
        return x
    p = K.expand(_q().LAUNCH_EPOCH_FILE)
    try:
        x = float(open(p).read().strip())
    except (OSError, ValueError) as e:
        raise Refusal(f'launch epoch unset: no --launch-epoch and {p} unreadable ({e}); the fleet refuses an unset launch '
                      f'epoch (p3s5_search_fleet.sh:37)')
    if not math.isfinite(x):
        raise Refusal(f'launch epoch {x} in {p} is not a finite number - REFUSED')
    return x


def quarantine_root(archive_root, round_name):
    return os.path.join(archive_root, f'{_q().RUN_PREFIX}{round_name}')


def round_for(launch, configured):
    """The quarantine round: 'launch-date' = the UTC date of the launch epoch (YYYYMMDD; production named its rounds so,
    P3S5_QROUND 20261004 ... 20261113), else the literal round. A round that is not a plain name refuses."""
    rnd = time.strftime('%Y%m%d', time.gmtime(float(launch))) if configured == 'launch-date' else str(configured or '')
    if not re.fullmatch(r'[A-Za-z0-9_.-]+', rnd):
        raise Refusal(f'quarantine round {rnd!r} (search_run.QUARANTINE_ROUND {configured!r}): a plain name, e.g. launch-date')
    return rnd


def round_records_dir(archive_root, round_name, out=None):
    """Where a round's manifest of record and round record live: archive.SEARCH_QUARANTINE_RECORDS_DIR (under
    archive.RECORDS_ROOT) for the production archive, <out>/manifests/frame_quarantine/<run> for a mirror archive root."""
    run = f'{_q().RUN_PREFIX}{round_name}'
    C = K.cfg()
    if os.path.realpath(os.path.abspath(archive_root)) == os.path.realpath(C.paths.PHASE3_ARCHIVE_ROOT):
        return K.expand(K.sec().SEARCH_QUARANTINE_RECORDS_DIR, run=run)
    return os.path.join(out or '.', 'manifests', 'frame_quarantine', run)


def records_root():
    """The directory of every round's records directory and of the launch file (archive.SEARCH_QUARANTINE_RECORDS_DIR's parent):
    what a run that quarantines production frames must be able to write beside the archive."""
    return os.path.dirname(K.expand(K.sec().SEARCH_QUARANTINE_RECORDS_DIR, run='any'))


def under_ops_root(path):
    """paths.OPS_ROOT when ``path`` is under it (production's state and manifests, never written by v2), else None."""
    ops = os.path.realpath(K.cfg().paths.OPS_ROOT).rstrip('/')
    real = os.path.realpath(os.path.abspath(path))
    return ops if real == ops or real.startswith(ops + '/') else None


def record_epoch(rec, where):
    """The launch epoch (UTC s) a round record names: a finite number, else a Refusal naming ``where`` (a record without one,
    null, or not a number is never compared as NaN or raised as a TypeError)."""
    v = rec.get('launch_epoch') if isinstance(rec, dict) else None
    try:
        x = float(v)
    except (TypeError, ValueError):
        x = float('nan')
    if not math.isfinite(x):
        raise Refusal(f'{where}: launch_epoch {v!r} is not a finite number - REFUSED (a round record names its launch epoch)')
    return x


def read_epoch_file(p):
    """The launch epoch a launch file holds (one line, UTC s): a finite number, else a Refusal naming the file."""
    try:
        x = float(open(p).read().strip())
    except (OSError, ValueError) as e:
        raise Refusal(f'{p}: unreadable launch file ({e}) - REFUSED')
    if not math.isfinite(x):
        raise Refusal(f'{p}: launch epoch {x} is not a finite number - REFUSED')
    return x


def read_round(path):
    """A round's record. A file that cannot be read as one (empty, cut short) is a Refusal that names it, not a JSON error."""
    try:
        return K.read_json(path)
    except (OSError, ValueError) as e:
        raise Refusal(f'{path}: not a readable round record ({type(e).__name__}: {e}) - REFUSED') from e


def round_gate(archive_root, round_name, launch, rdir, create=False):
    """A NEW round (the refactor chat's decision of 2026-11-27): the round's record in ``rdir`` names this launch epoch, or
    there is no record and no quarantine Run of that name in the archive (a Run without a v2 record is a round production
    used - 20261004, ..., 20261113 - whose manifests stay under p3s5_state, read only). A launch file in ``rdir`` (the launch
    of the round retired there by begin_launch, or any file of that name) makes the round taken: its launch is over.
    ``create``: write the record (before any move; a concurrent unit's record is read and compared). Refuses: an earlier
    round, another launch's round, a retired launch's round, a record directory under paths.OPS_ROOT, a record whose launch
    epoch is not a number. Returns the record."""
    if under_ops_root(rdir):
        raise Refusal(f'quarantine round {round_name}: its records directory {rdir} is under paths.OPS_ROOT '
                      f'({under_ops_root(rdir)}), which v2 never writes - REFUSED')
    rec_path = os.path.join(rdir, _q().ROUND_RECORD)
    want = {'round': round_name, 'run': f'{_q().RUN_PREFIX}{round_name}', 'launch_epoch': float(launch)}
    retired = os.path.join(rdir, os.path.basename(K.expand(_q().LAUNCH_EPOCH_FILE)))
    if os.path.lexists(retired):
        raise Refusal(f'quarantine round {round_name}: {retired} is there - the round of a retired launch (begin-launch '
                      f'--retire-launch) is taken; a new launch needs a new round (launch date) - REFUSED')

    def compare(rec):
        if record_epoch(rec, rec_path) != float(launch):
            raise Refusal(f'quarantine round {round_name}: its record {rec_path} names launch epoch {rec.get("launch_epoch")}, '
                          f'this run {float(launch)} - one round per launch; a new launch needs a new round (launch date)')
        return rec
    if os.path.exists(rec_path):
        return compare(read_round(rec_path))
    qroot = quarantine_root(archive_root, round_name)
    if os.path.lexists(qroot):
        raise Refusal(f'quarantine round {round_name}: {qroot} exists with no v2 round record ({rec_path}) - an earlier '
                      f'round (production\'s manifests: p3s5_state/frame_quarantine, read only); a NEW round is required '
                      f'(search_run.QUARANTINE_ROUND launch-date with a new launch epoch, or --round)')
    if not create:
        return dict(want, created='')
    os.makedirs(rdir, exist_ok=True)
    rec = dict(want, created=K.utc(), host=os.uname()[1])
    try:
        link_new(rec_path, rec)
    except FileExistsError:                       # a concurrent unit of the same launch wrote it first
        return compare(read_round(rec_path))
    return rec


def link_new(path, obj):
    """Write ``obj`` (JSON) to a new file: whole or not at all, and never over another (FileExistsError). A writer killed on
    the way leaves nothing at ``path``, at most its own temporary file beside it, which nothing reads."""
    tmp = f'{path}.{os.uname()[1]}.{os.getpid()}.tmp'
    with open(tmp, 'w') as fh:
        json.dump(obj, fh, indent=1)
        fh.flush()
        os.fsync(fh.fileno())
    try:
        os.link(tmp, path)
    finally:
        os.unlink(tmp)


def select_frames(archive_root, run_name, cell, stokes, launch, supersedes=None):
    """p3s5_quarantine_frames.py:50-51: archive '_msub' files of (cell, Stokes) last modified before the launch epoch.
    ``supersedes`` is what a search that writes the archive is about to replace: 'cell' - every such file of the (cell,
    Stokes), whatever its time (a fresh search writes the whole cell again, also over frames written since the launch) - or
    a list of nights (YYYY-MM-DD) - every such file of these nights, and of no other (an append writes its nights only; what
    is there comes from an earlier try that did not publish)."""
    if _q().SELECT_RULE != 'mtime-before-launch':
        raise Refusal(f'archive_quarantine.SELECT_RULE = {_q().SELECT_RULE!r}: only the production rule '
                      f"'mtime-before-launch' is implemented (deep defect D2 waits for the deep chat)")
    lst, scope = cell.split('_', 1)
    tok = K.sec().SEARCH_FRAME_TOKEN
    ps = [p for p in sorted(glob.glob(K.deep_frames_glob(archive_root, run_name, lst, scope, stokes)))
          if tok in os.path.basename(p)]
    if supersedes is None:
        return [p for p in ps if os.path.getmtime(p) < launch]
    if supersedes == 'cell':
        return ps
    nights = set(supersedes)
    return [p for p in ps if os.path.relpath(p, archive_root).split(os.sep)[1] in nights]     # EPOCH_TREE: <LST>/<date>/...


def launch_rounds(archive_root, round_name, out=None):
    """The rounds of one launch that exist, in the order they were made: ``round_name`` itself, then '<round_name>_r2',
    '_r3', ... (free_round) as far as each has a records directory or a quarantine Run in the archive."""
    rounds, k = [round_name], 2
    while True:
        r = f'{round_name}_r{k}'
        if not (os.path.lexists(round_records_dir(archive_root, r, out)) or os.path.lexists(quarantine_root(archive_root, r))):
            return rounds
        rounds.append(r)
        k += 1


def free_round(archive_root, round_name, frames, out=None):
    """The round of this launch that takes ``frames`` (archive paths): the first of launch_rounds with none of their
    destinations taken, else the next new one ('<round_name>_r2', ...). A file already in quarantine is never replaced: the
    second failed try of a night in one launch goes beside the first, not over it."""
    rounds = launch_rounds(archive_root, round_name, out)
    rel = [os.path.relpath(p, archive_root) for p in frames]
    for r in rounds:
        if not any(os.path.lexists(os.path.join(quarantine_root(archive_root, r), x)) for x in rel):
            return r
    return f'{round_name}_r{len(rounds) + 1}'


def plan_frame_quarantine(cell, stokes, launch, round_name, archive_root=None, run_name=None, checksum=True, supersedes=None):
    """The rows production would write, without moving anything: [{path, dest, bytes, md5, cell, stokes, moved_at: ''}].
    G4 (a destination exists: the helper would stop) and G3 (different filesystem) refuse here, before any move."""
    C = K.cfg()
    archive_root = archive_root or C.paths.PHASE3_ARCHIVE_ROOT
    run_name = run_name or C.paths.ARCHIVE_RUN
    qroot = quarantine_root(archive_root, round_name)
    rows = []
    for p in select_frames(archive_root, run_name, cell, stokes, launch, supersedes):
        q = os.path.join(qroot, os.path.relpath(p, archive_root))
        if os.path.lexists(q):
            raise Refusal(f'G4: {cell} {stokes}: quarantine destination exists: {q} - the helper would STOP there '
                          f'(choose another --round)')
        if K.sec().SAME_FILESYSTEM_ONLY and not K.same_filesystem(p, q):
            raise Refusal(f'G3: {p} and {q} are on different filesystems')
        rows.append({'path': p, 'dest': q, 'bytes': os.path.getsize(p), 'md5': K.checksum(p, 'md5') if checksum else '',
                     'cell': cell, 'stokes': stokes, 'moved_at': ''})
    return rows


def membership_precheck(cell, unit=None, log=None):
    """G7: production's membership verdict on the cell (child process, production code), read with the cell's admitted
    nights (D-ADMIT, masters_admit.ADMITTED_NIGHTS) and the 18 MHz exception as the search judges the master: the child also
    writes its violations to a file, and a failure that is only nights admitted into the master ('admitted, rebuild pending':
    lib/masters/admit.membership) or, under search_detect.MASTER_HELD_18MHZ 'keep', nights held only for their excluded
    18 MHz (admit.keep_held_18; production's p3s5_quarantine_frames.keep_held_18 since 2026-11-08) passes - the quarantine
    never refuses a cell the search accepts (search/admitted.verify_master). Returns (ok, message)."""
    import json
    import shutil
    import tempfile
    from exopipe.phase3.core import legacy
    from exopipe.phase3.lib.masters import admit as AD
    from exopipe.phase3.lib.search import admitted as SA
    q = _q()
    code = _PRECHECK % {'repo': K.sec().LEGACY_CWD, 'roots': tuple(q.PRECHECK_CELL_ROOTS), 'marker': q.PRECHECK_CELL_MARKER}
    if log:                                   # a search unit quarantines before its engine has written any log of the run
        os.makedirs(os.path.dirname(log), exist_ok=True)
    td = tempfile.mkdtemp(prefix='exopipe3_precheck_')
    try:
        jp = os.path.join(td, 'violations.json')
        res = legacy.run('-c', [code, cell, jp], python='default', cwd=K.sec().LEGACY_CWD, log=log, unit=unit,
                         refusal_codes=(4, 5), refusal_text=('STOPPED',))
        line = next((l for l in reversed(res.tail.splitlines()) if l.startswith('PRECHECK-')), res.tail[-300:])
        if not res.ok and line.startswith('PRECHECK-FAIL') and os.path.exists(jp):
            with open(jp) as f:
                got = json.load(f)
            mv, rep18 = got['membership'], []
            if SA.step_held_18(K.cfg().search_detect.MASTER_HELD_18MHZ) == 'keep':
                mv, rep18 = AD.keep_held_18(mv)
            viol, rep = AD.membership(got['base'], mv)
            if not viol and not got['products']:
                return True, f'PRECHECK-OK {cell} {got["base"]} (' + '; '.join(rep18 + rep) + ')'
        return res.ok, line
    finally:
        shutil.rmtree(td, ignore_errors=True)


def moves_record(rdir, cell, stokes):
    """The record of a (cell, Stokes)'s moves under way in a round's records directory: every planned row with its md5, on
    disk before the first move and gone after the last. A unit killed between them leaves it (finish_moves)."""
    return os.path.join(rdir, f'{cell}_{stokes}.moving.json')


def begin_moves(rdir, cell, stokes, rows):
    """Write moves_record (never over one that is there) and return its path."""
    p = moves_record(rdir, cell, stokes)
    if os.path.lexists(p):
        raise Refusal(f'{p} is there: moves of {cell} {stokes} were not finished - REFUSED')
    try:
        link_new(p, {'cell': cell, 'stokes': stokes, 'created': K.utc(), 'host': os.uname()[1], 'rows': rows})
    except FileExistsError as e:
        raise Refusal(f'{p}: another unit began to move frames of {cell} {stokes} just now - REFUSED') from e
    return p


def whole_lines(manifest):
    """(the whole lines of a manifest, what follows its last line end), as bytes; the second is not empty when its writer
    was killed in the middle of a row."""
    if not os.path.exists(manifest):
        return b'', b''
    with open(manifest, 'rb') as fh:
        data = fh.read()
    n = data.rfind(b'\n') + 1
    return data[:n], data[n:]


def finish_moves(u, archive_root, round_name, launch, cell, stokes, out=None):
    """What an interrupted unit left (moves_record) in a round of this launch, brought to an end: a file that was moved and
    has no manifest row gets its one row, after its size and md5 are checked against the record; a file still in place is left
    to the plan that follows. A manifest row cut short by the kill is taken off and its file listed again from the record. A
    file that is in neither place, or whose copy in quarantine differs from the record, refuses. Returns the rows added."""
    added = []
    for rnd in launch_rounds(archive_root, round_name, out):
        rdir = round_records_dir(archive_root, rnd, out)
        p = moves_record(rdir, cell, stokes)
        if not os.path.lexists(p):
            continue
        round_gate(archive_root, rnd, launch, rdir, create=False)
        manifest = os.path.join(rdir, f'{cell}_{stokes}.csv')
        try:
            rows = K.read_json(p)['rows']
            whole, torn = whole_lines(manifest)
            listed = {r['dest'] for r in csv.DictReader(io.StringIO(whole.decode(), newline=''))}
            todo = [r for r in rows if os.path.lexists(r['dest']) and r['dest'] not in listed]
            gone = [r['path'] for r in rows if not os.path.lexists(r['dest']) and not os.path.lexists(r['path'])]
        except (KeyError, TypeError, ValueError) as e:
            raise Refusal(f'{p}: not a readable record of moves under way ({type(e).__name__}: {e}) - REFUSED')
        if gone:
            raise Refusal(f'{p}: {len(gone)} file(s) are neither in the archive nor in quarantine, e.g. {gone[0]} - REFUSED')
        for r in todo:
            size, md5 = os.path.getsize(r['dest']), K.checksum(r['dest'], 'md5')
            if size != int(r['bytes']) or (r['md5'] and md5 != r['md5']):
                raise Refusal(f"{r['dest']}: {size} bytes, md5 {md5}; its record {p} has {r['bytes']}, {r['md5']} - REFUSED")
        if torn:                                  # the record holds this row in full: its file is in ``todo``
            tmp = f'{manifest}.{os.uname()[1]}.{os.getpid()}.tmp'
            with open(tmp, 'wb') as fh:
                fh.write(whole)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp, manifest)
            u.note(f'{manifest}: a row cut short by an interrupted unit taken off, its file listed again: {torn!r}')
        with K.CsvAppender(manifest, K.sec().QUARANTINE_COLUMNS) as w:
            for r in todo:
                # the rename's own time (the file's change time), not that of this listing
                added.append(dict(r, moved_at=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime(os.stat(r['dest']).st_ctime))))
                w.write(added[-1])
        os.unlink(p)
        u.note(f'{cell} {stokes}: an earlier unit stopped while it moved frames to {quarantine_root(archive_root, rnd)}: '
               f'{len(todo)} moved file(s) without a manifest row listed now')
    return added


def refuse_shut(archive_root, rdir):
    """G2: the archive root and the records directory of the round are open to this run - paths.PRODUCTION_WRITES, or its own
    allowance key (CFG.run_writes_allowed) - or are no production path; else a Refusal. Nothing is moved half-allowed."""
    C = K.cfg()
    if C.paths.PRODUCTION_WRITES:
        return
    for p in (archive_root, rdir):
        if K.production_like(p) and not C.run_writes_allowed(p):
            raise Refusal(f'G2: quarantine apply would write under the production tree {K.production_like(p)} ({p}) '
                          f'and paths.PRODUCTION_WRITES is False (refactor window: plan only, or a mirror --archive-root) and '
                          f'paths.PRODUCTION_WRITES_ALLOWED does not open it to this run\'s key ({C.allow_key!r}) - REFUSED')


def quarantine_for_search(u, cell, stokes, launch, round_name, apply=False, archive_root=None, run_name=None,
                          out=None, precheck=True, checksum=True, check_writer=True, log=None, approved_manifest=None,
                          supersedes=None):
    """The whole pre-search quarantine of one (cell, Stokes), recorded in unit ``u`` (an archive or a search unit).

    Plan (apply False): G7 precheck, the round gate (read only), plan rows, written to
    <out>/manifests/frame_quarantine/<cell>_<S>_plan_<UTC>.csv (class quarantine_manifest; moved_at empty) when ``out`` is
    given. Apply: G2, G12 (concurrent writer), the round gate (the round's record written), then the rename primitive, rows
    appended to the round's manifest of record (production archive: archive.SEARCH_QUARANTINE_RECORDS_DIR/<cell>_<S>.csv
    under archive.RECORDS_ROOT; mirror: <out>/manifests/frame_quarantine/<run>/<cell>_<S>.csv). Never under paths.OPS_ROOT.

    ``supersedes`` (the search's own call; select_frames): the frames the search is about to replace, 'cell' or a list of
    nights. They go to the first round of this launch whose destinations are free (free_round). With a list of nights and
    none of their frames in place - an append's first try - nothing is checked, made or moved. An apply first ends what an
    interrupted unit left (finish_moves). Returns the rows."""
    C = K.cfg()
    archive_root = os.path.abspath(archive_root or C.paths.PHASE3_ARCHIVE_ROOT)
    run_name = run_name or C.paths.ARCHIVE_RUN
    production = os.path.realpath(archive_root) == os.path.realpath(C.paths.PHASE3_ARCHIVE_ROOT)
    u.meta.update(cell=cell, stokes=stokes, launch_epoch=launch, round=round_name, archive_root=archive_root)
    if apply:
        refuse_shut(archive_root, round_records_dir(archive_root, round_name, out))
    left = [r for r in launch_rounds(archive_root, round_name, out)                # rounds with moves an earlier unit did not end
            if os.path.lexists(moves_record(round_records_dir(archive_root, r, out), cell, stokes))]
    if supersedes not in (None, 'cell') and not left \
            and not select_frames(archive_root, run_name, cell, stokes, launch, supersedes):
        u.meta.update(n_planned=0, bytes_planned=0)
        u.note(f'{cell} {stokes}: no archived search frame of {", ".join(supersedes)} in place - nothing to quarantine')
        return []
    if precheck:
        ok, msg = membership_precheck(cell, unit=u, log=log)
        u.check('archive.G7_membership_precheck', ok, detail=msg)
        u.note(f'G7 (production membership code): {msg}')
        if not ok:
            raise Refusal(f'G7: {msg}')
    else:
        u.note('G7 membership precheck skipped (--no-membership-precheck with a ruling)')
    rdir = round_records_dir(archive_root, round_name, out)
    round_gate(archive_root, round_name, launch, rdir, create=False)      # an earlier round refuses at the plan already
    if left and apply:
        finish_moves(u, archive_root, round_name, launch, cell, stokes, out)
    elif left:
        u.note(f'{cell} {stokes}: moves of an earlier unit were not finished (round(s) {", ".join(left)}); an apply ends them '
               f'first')
    if supersedes is not None:
        round_name = free_round(archive_root, round_name, select_frames(archive_root, run_name, cell, stokes, launch, supersedes),
                                out)
        rdir = round_records_dir(archive_root, round_name, out)
        round_gate(archive_root, round_name, launch, rdir, create=False)
        u.meta.update(round=round_name)
    u.meta.update(round_records=rdir)
    rows = plan_frame_quarantine(cell, stokes, launch, round_name, archive_root, run_name, checksum=checksum,
                                 supersedes=supersedes)
    u.meta['n_planned'] = len(rows)
    u.meta['bytes_planned'] = sum(int(r['bytes']) for r in rows)
    if approved_manifest:
        _, man = K.read_csv(approved_manifest)
        man = [r for r in man if r.get('cell', cell) == cell and r.get('stokes', stokes) == stokes]
        diffs = K.compare_to_manifest({r['path']: r['bytes'] for r in rows}, man, 'path', 'bytes',
                                      'md5' if checksum else None, sums={r['path']: r['md5'] for r in rows})
        u.check('archive.G11_manifest_equal', not diffs, len(diffs), '; '.join(diffs[:3]) or 'plan = approved manifest')
        if diffs:
            raise Refusal('G11: the plan re-derived now differs from --manifest: ' + '; '.join(diffs[:3]))
    if not apply:
        if out:
            p = os.path.join(out, 'manifests', 'frame_quarantine', f'{cell}_{stokes}_plan_{K.stamp()}.csv')
            K.write_csv(p, K.sec().QUARANTINE_COLUMNS, rows)
            u.add_output(p, 'quarantine_manifest')
        u.note(f'{cell} {stokes}: {len(rows)} earlier search frames would be quarantined '
               f'({u.meta["bytes_planned"] / 1e9:.2f} GB) to {quarantine_root(archive_root, round_name)}')
        return rows
    # ---- apply
    manifest = os.path.join(rdir, f'{cell}_{stokes}.csv')
    if under_ops_root(manifest):
        raise Refusal(f'G2: the quarantine manifest of record {manifest} is under paths.OPS_ROOT, which v2 never writes '
                      f'(production\'s p3s5_state manifests are read only) - REFUSED')
    if check_writer and production:              # the fleet's claims name production cells; a mirror has no such writer
        live, owner = K.writer_claim(cell, stokes)
        if live:
            raise Refusal(f'G12: the search fleet holds a live claim of {cell} {stokes} ({owner}) - a concurrent writer')
    t0 = K.utc()
    rec = round_gate(archive_root, round_name, launch, rdir, create=True)
    u.note(f'quarantine round {rec["run"]} (launch epoch {rec["launch_epoch"]}); manifest of record {manifest}')
    # the port of the helper's move loop (p3s5_quarantine_frames.py:52-67), for the production archive as for a mirror:
    # the helper writes its manifest under paths.OPS_ROOT. Its membership check (:34-49) is G7 above (production's code in a
    # child, read with the cell's admitted nights and the 18 MHz exception as the search judges the master)
    moving = begin_moves(rdir, cell, stokes, rows) if rows else None      # on disk before the first move
    with K.CsvAppender(manifest, K.sec().QUARANTINE_COLUMNS) as w:
        for r in rows:
            b, m, t = K.quarantine_move(r['path'], r['dest'], 'md5', what=f'{cell} {stokes}: quarantine',
                                        planned=(r['bytes'], r['md5']))
            w.write(dict(r, bytes=b, md5=m, moved_at=t))
    if moving:
        os.unlink(moving)
    u.add_output(manifest, 'quarantine_manifest', since=t0)
    u.note(f'{cell} {stokes}: {len(rows)} earlier search frames quarantined')
    return rows


def newest_round_epoch():
    """(epoch, where) of the newest launch v2 has recorded - every round record (ROUND.json) and retired launch file under
    archive.SEARCH_QUARANTINE_RECORDS_DIR, and the live launch file - or (None, None). A record or file whose epoch is not a
    number refuses (record_epoch, read_epoch_file)."""
    q = _q()
    lf = K.expand(q.LAUNCH_EPOCH_FILE)
    found = []
    for d in sorted(glob.glob(K.expand(K.sec().SEARCH_QUARANTINE_RECORDS_DIR, run=q.RUN_PREFIX + '*'))):
        rp, fp = os.path.join(d, q.ROUND_RECORD), os.path.join(d, os.path.basename(lf))
        if os.path.exists(rp):
            found.append((record_epoch(read_round(rp), rp), rp))
        if os.path.lexists(fp):
            found.append((read_epoch_file(fp), fp))
    if os.path.lexists(lf):
        found.append((read_epoch_file(lf), lf))
    return max(found) if found else (None, None)


def search_locks_held(root=None):
    """The deep search's cell locks (<work root>/.<cell>.search.lock, deep_step.cell_lock: held by a live search for the whole
    unit) that a process holds now: a non-blocking flock probe of each, released at once. ``root``: the production fleet's
    work root, search_run.PRODUCTION_WORK_ROOT (its flow root, where its cell locks live)."""
    root = root or K.cfg().search_run.PRODUCTION_WORK_ROOT
    held = []
    for p in sorted(glob.glob(os.path.join(root, '.*.search.lock'))):
        try:
            fh = open(p, 'rb')
        except OSError:
            continue
        with fh:
            try:
                fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                held.append(p)
                continue
            fcntl.flock(fh, fcntl.LOCK_UN)
    return held


def begin_launch(u, epoch=None, retire=False, apply=False):
    """`exopipe3 archive quarantine --begin-launch [--launch-epoch UTC_S] [--retire-launch] --apply`: the operator step that
    starts a v2 deep-search launch (the refactor chat's decision (1) of 2026-11-27) - archive_quarantine.LAUNCH_EPOCH_FILE
    written with the launch epoch (UTC s; default now), which every deep search run reads once at its start.

    Before anything is written (fix round 2, 2026-11-27): the epoch must be a finite number, not later than now plus
    archive_quarantine.LAUNCH_EPOCH_MAX_AHEAD_S, and not earlier than the newest launch v2 has recorded (newest_round_epoch);
    the new launch's round (ROUND_DEFAULT 'launch-date': Run_SEARCH_QUARANTINE_<its UTC date>) must be free (round_gate, read
    only). An existing launch file refuses, named, unless ``retire``: then it moves into its own round's records directory,
    beside that round's ROUND.json (round_records_dir of its launch date), which closes that round - refused when that round is
    the new launch's (two launches on one UTC date), when the round's record names another launch epoch, when a retired file
    is already there, and while a deep search holds a cell lock of the production work root (search_locks_held).

    Apply, in this order: the new file written to a temporary file opened O_EXCL and synced; the old file retired (a link that
    never replaces, then the unlink); the new file linked into place (a link never replaces: a concurrent writer's file
    refuses). When that last link fails, the retired file is restored in place. The file is read back; both files are outputs of
    the unit (content test launch_epoch.launch_epoch_file). Refused under paths.OPS_ROOT, for an injected run, and under a
    production tree while paths.PRODUCTION_WRITES is False unless the narrow allowance opens it to ALLOW_KEY. Returns the plan."""
    from exopipe.phase3.core import injected
    C = K.cfg()
    q = _q()
    p = K.expand(q.LAUNCH_EPOCH_FILE)
    now = time.time()
    new = launch_epoch(epoch) if epoch not in (None, '') else round(now, 3)       # a non-finite --launch-epoch refuses
    if new > now + float(q.LAUNCH_EPOCH_MAX_AHEAD_S):
        raise Refusal(f'begin-launch: --launch-epoch {new} ({time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(new))}) is later '
                      f'than now plus {q.LAUNCH_EPOCH_MAX_AHEAD_S} s - REFUSED (nothing written)')
    newest, where = newest_round_epoch()
    if newest is not None and new < newest:
        raise Refusal(f'begin-launch: launch epoch {new} is earlier than the newest recorded launch {newest} ({where}) - '
                      f'REFUSED (nothing written)')
    arch = C.paths.PHASE3_ARCHIVE_ROOT
    rnd = round_for(new, q.ROUND_DEFAULT)
    round_gate(arch, rnd, new, round_records_dir(arch, rnd), create=False)     # the new launch's round is free
    plan = {'launch_file': p, 'launch_epoch': new, 'round': rnd, 'retired_to': None,
            'launch_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime(new))}
    old = None
    if os.path.lexists(p):
        old = read_epoch_file(p)
        if not retire:
            raise Refusal(f'begin-launch: {p} exists (launch epoch {old}, '
                          f'{time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(old))}) - a launch is under way or was not '
                          f'retired; a new launch first moves it into its round\'s directory (--retire-launch)')
        ornd = round_for(old, q.ROUND_DEFAULT)
        if ornd == rnd:
            raise Refusal(f'begin-launch: the launch in {p} ({old}) has round {rnd}, the new launch\'s - two launches on one '
                          f'UTC date would share a quarantine round; REFUSED')
        odir = round_records_dir(arch, ornd)
        orec = os.path.join(odir, q.ROUND_RECORD)
        oepoch = record_epoch(read_round(orec), orec) if os.path.exists(orec) else old
        if oepoch != old:
            raise Refusal(f'begin-launch: the round record {orec} names launch epoch {oepoch}, the launch file {old} - REFUSED')
        plan['retired_to'] = os.path.join(odir, os.path.basename(p))
        if os.path.lexists(plan['retired_to']):
            raise Refusal(f'begin-launch: {plan["retired_to"]} exists - the launch of round {ornd} was retired already; '
                          f'REFUSED')
        left = [p for r in launch_rounds(arch, ornd) for p in sorted(glob.glob(moves_record(round_records_dir(arch, r), '*', '*')))]
        if left:
            raise Refusal(f'begin-launch --retire-launch: {len(left)} record(s) of moves not finished in the rounds of the launch '
                          f'{old}, e.g. {left[0]} - a search of that (cell, Stokes) ends them; REFUSED (nothing written)')
        held = search_locks_held()
        if held:
            raise Refusal(f'begin-launch --retire-launch: {len(held)} deep search cell lock(s) held now ({held[:3]}) - a '
                          f'search of the launch {old} is running; REFUSED (nothing written)')
    u.meta.update(begin_launch=plan)
    if not apply:
        u.note(f'begin-launch (plan): {p} <- {new} ({plan["launch_utc"]}, round Run_SEARCH_QUARANTINE_{rnd})'
               + (f'; the launch {old} moved first to {plan["retired_to"]}' if old is not None else ''))
        return plan
    targets = [p] + ([plan['retired_to']] if old is not None else [])
    injected.check_all(targets, 'archive quarantine --begin-launch')
    for t in targets:
        if under_ops_root(t):
            raise Refusal(f'G2: begin-launch would write {t} under paths.OPS_ROOT ({under_ops_root(t)}), which v2 never writes '
                          f'- REFUSED')
        if K.production_like(t) and not C.writes_allowed(ALLOW_KEY, t):
            raise Refusal(f'G2: begin-launch would write {t} under the production tree {K.production_like(t)} and '
                          f'paths.PRODUCTION_WRITES is False and paths.PRODUCTION_WRITES_ALLOWED does not open it to '
                          f'{ALLOW_KEY!r} - REFUSED')
    # 1. the new file, written and synced first (nothing moved yet)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    tmp = f'{p}.{os.uname()[1]}.{os.getpid()}.tmp'
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    try:
        with os.fdopen(fd, 'w') as fh:
            fh.write(f'{new!r}\n')
            fh.flush()
            os.fsync(fh.fileno())
        # 2. the old file retired into its round's records directory
        if old is not None:
            os.makedirs(os.path.dirname(plan['retired_to']), exist_ok=True)
            try:
                os.link(p, plan['retired_to'])
            except FileExistsError:
                raise Refusal(f'begin-launch: {plan["retired_to"]} appeared meanwhile - REFUSED (nothing moved)')
            try:
                os.unlink(p)
            except OSError as e:
                os.unlink(plan['retired_to'])
                raise Refusal(f'begin-launch: {p} could not be unlinked ({e}) - REFUSED (nothing moved)')
        # 3. the new file linked into place; on failure the retired file goes back
        try:
            os.link(tmp, p)
        except OSError as e:
            back = ''
            if old is not None:
                try:
                    os.link(plan['retired_to'], p)
                    os.unlink(plan['retired_to'])
                    back = f'; the launch file {old} restored in place'
                except OSError as e2:
                    back = f'; the launch file {old} could NOT be restored ({e2}): it is at {plan["retired_to"]}'
            raise Refusal(f'begin-launch: linking the new launch file {p} failed ({e}){back} - REFUSED')
    finally:
        if os.path.lexists(tmp):
            os.unlink(tmp)
    if old is not None:
        u.note(f'begin-launch: the launch {old} retired to {plan["retired_to"]}')
        u.add_output(plan['retired_to'], 'launch_epoch', epoch=old)
    if launch_epoch() != new:
        raise Refusal(f'begin-launch: {p} reads back {launch_epoch()}, written {new}')
    u.add_output(p, 'launch_epoch', epoch=new)           # its content test (lib/archive/tests.launch_epoch_file), never waivable
    u.note(f'begin-launch: {p} = {new} ({plan["launch_utc"]}); round Run_SEARCH_QUARANTINE_{rnd}')
    return plan


def run_begin_launch(ctx, args, unit_fn):
    """`archive quarantine --begin-launch`: one unit, begin_launch (no --cells: the launch is the fleet's)."""
    unit_fn('begin_launch', lambda u: begin_launch(u, getattr(args, 'launch_epoch', None),
                                                   retire=bool(getattr(args, 'retire_launch', False)),
                                                   apply=ctx.apply and not ctx.dry),
            describe=lambda plan: f'{plan["launch_file"]} <- {plan["launch_epoch"]} (round {plan["round"]})'
            + (f'; the earlier launch to {plan["retired_to"]}' if plan['retired_to'] else ''))


def run_action(ctx, items, stokes, args, unit_fn):
    """`archive quarantine --tier deep --cells C --stokes S`: one unit per (cell, Stokes)."""
    launch = launch_epoch(getattr(args, 'launch_epoch', None))
    round_name = round_for(launch, args.round or _q().ROUND_DEFAULT)
    precheck = _q().MEMBERSHIP_PRECHECK and not args.no_membership_precheck
    if args.no_membership_precheck:
        K.require_ruling(args.apply_ruling, '--no-membership-precheck')
    for cell in items:
        for st in stokes:
            def body(u, cell=cell, st=st):
                return quarantine_for_search(u, cell, st, launch, round_name, apply=ctx.apply and not ctx.dry,
                                             archive_root=ctx.archive_root, run_name=ctx.gen_run,
                                             out=None if ctx.dry else ctx.out, precheck=precheck, checksum=not ctx.dry,
                                             approved_manifest=args.manifest, log=ctx_log(ctx, f'quarantine_{cell}_{st}'))
            unit_fn(f'quarantine_{cell}_{st}', body, describe=lambda rows: f'{len(rows)} frame(s) to '
                    f'{quarantine_root(ctx.archive_root, round_name)}')


def ctx_log(ctx, unit):
    if ctx.dry:
        return None
    p = os.path.join(ctx.out, 'logs', 'archive', f'{unit}.log')
    os.makedirs(os.path.dirname(p), exist_ok=True)
    return p


__all__ = ['ALLOW_KEY', 'launch_epoch', 'begin_launch', 'newest_round_epoch', 'search_locks_held', 'record_epoch',
           'read_epoch_file', 'select_frames', 'launch_rounds', 'free_round', 'moves_record', 'finish_moves',
           'plan_frame_quarantine', 'membership_precheck', 'quarantine_for_search', 'quarantine_root', 'round_for',
           'round_records_dir', 'records_root', 'round_gate', 'under_ops_root', 'NoInput']
