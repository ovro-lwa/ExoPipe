"""The 10-minute switch's promotion of the re-searched cells (docs/specs/tenmin_switch.md, step P; route R1 item (d); the
refactor chat's decisions of 2026-12-22 on PR 295: 6(i)-(iii), O2-O4, and the three answers on (d) with the census of
links into the cells).

The 324 cells of the nine LSTs searched again whole under the envelope size rule (R-GREGG-20261217-TENMIN-RESEARCH-9-LSTS-
UNDER-ENVELOPE-SIZE-RULE: search_sublst.SWITCH_LSTS x search_sublst.BANDS x Stokes I and V, under
search_sublst.SWITCH_RESEARCH_ROOT) replace production's cells of the same names (paths.SUBLST_ROOT/search_<arm>). Each
production cell is first moved whole into the switch's quarantine Run (paths.SUBLST_ROOT/_quarantine/
<search_sublst.SWITCH_RUN>); then the research cell is renamed into its place. Both are renames on one file system, never
copies and never symbolic links (O4). Nothing is deleted.

THREE STAGES (`exopipe3 search --tier sublst --stages <stage>`, each run alone):
  promote-plan   Read-only on production. It writes only under --out, a scratch directory, and makes:
                   - the checks below, as of now;
                   - the link census;
                   - the before-manifests: the md5 of every file the promotion moves or copies.
                 Its plan.json names each file with its sha256; `promote` reads them through --promote-plan. Given
                 --promote-plan <an earlier plan>, a file whose inode, size, mtime_ns and ctime_ns are unchanged keeps the
                 earlier plan's md5 (marked 'carried'; a time-saver, never the proof).
  promote        The promotion. Key search:sublst:promote (cli.PERHOUR_BACKFILLS); --out must be paths.SUBLST_ROOT itself.
                 It runs every check again, then steps A-F below, then the stage's content test.
  promote-audit  Read-only. Every file of the promoted cells, of the quarantined cells, of the catalogue directories and of
                 the night copies is read again and compared with the md5 recorded before the move, and every entry must
                 have its manifest row. The promotion itself reads no moved file again (promotion.json 'reread': "owed by
                 promote-audit"), so this stage must pass BEFORE the feeder restarts and before the serve (the refactor
                 chat 2026-12-29); it may run beside the steps between. audit.json names the promotion it read by the
                 sha256 of its promotion.json. Writes under --out only.

THE GO FILE (the refactor chat 2026-12-29). `promote` makes every check and the full check of every tree still to move,
changes nothing, prints one line READY: ... with its run id, and waits for search_sublst.SWITCH_GO_FILE:
{"run": <the run id>, "counts": <the counts' summary.json>}. The check may so run beside the counts and the last per-hour
items. The file counts only when it was made after the full check ended, at most SWITCH_GO_MAX_H hours after it, and
names this run (go_problem). Then these are asked (ready_problem): the STOP file, no legacy writer, no per-hour item that
has not ended, the leases still held, the counts' gate passed, the free space, the two locks. Whatever fails is said in
the log (GO REFUSED: ...) and the run goes on waiting, unchanged, for a new file; without a valid one it refuses after
SWITCH_GO_MAX_H hours. After a valid go, and before the first change, the checks below run once more (an input file whose
inode, size, mtime and ctime are as this run read them is not read again), the census is made again, and the names, kinds
and link targets of every tree still to move are listed again; a difference refuses the run. Nothing of a check is kept
for a later start: a killed run checks again and needs a new go file.

CHECKS (each refuses before any write; `promote` runs them all again, before the wait and after the go):
  - The research search is complete by its own ledgers, never by done markers (O3; research_complete):
      - the record is done, and it published the research cell itself (published.dir is never respelled);
      - the envelope rule was in force (size_rule.json and the engine's environment), at the configured elevation floor;
      - every recorded input outside the code is unchanged now (record.same_fingerprint). Exceptions:
          - data_decisions.csv is judged by its effect: the nights it excludes now, among the record's windows, must equal
            the record's excluded_nights (exclusion is total);
          - at an LST of search_sublst.SWITCH_ADDED_NIGHTS only, the tree tables a night pass rewrites
            (search_sublst.SWITCH_NIGHT_PASS_INPUTS) may differ, when they were rewritten after the search and frames.csv
            still lists every window of the record and adds only windows of the allowed nights;
      - every input window of the band is accounted for: an image-ledger row of the Stokes, a refusal row, or the cell
        log's provenance refusal ('not a constituent');
      - windows in the tree that the record never read ("added") exist only for the (LST, night)s of
        search_sublst.SWITCH_ADDED_NIGHTS.
    Anything else refuses.
  - The cells: all 648 cell directories (324 production, 324 research) are real directories, never links. Each cell is
    in one of the three states of a resumable promotion (initial; quarantined; promoted); any other combination refuses.
  - The leases and locks (O4):
      - every cell lease of the 324 cells (search_sublst-cell-<cell>_<S>-*: any existing publish digest, plus the digests
        of the production and the research cell) is taken here, before the full check, and held to the end. A live holder
        refuses the stage, and no search of these cells can start while it runs or waits;
      - the node's heavy-stage lock and the 10-minute items' lock are taken without waiting, after the go file.
  - search_sublst.SWITCH_STOP_FILE exists (the feeder submits nothing: O2).
  - No process on this node runs a legacy writer of the cells (search_sublst.SWITCH_LEGACY_WRITERS). The hazard is
    exopipe_ops staged_20261011_frozen_code/sublst_run_lst.sh:48: between a cell's quarantine and its promotion, its
    clean-start test would pass. Other nodes are not seen; the runbook checks them.
  - The link census (census). Its roots are search_sublst.SWITCH_CENSUS_ROOTS, the moved trees and the research cells.
    It records every symbolic link that resolves into a tree the promotion moves (a production cell, a catalogue
    directory of the nine LSTs, a night directory set aside) or into a research cell, and every relative link inside a
    moved tree that resolves outside it. Each such link gets one fate:
      - 'repoint': it belongs to a tree the promotion moves, or to a tree search_sublst.SWITCH_LINK_FATES names. After its
        target moves, it is re-pointed to the target's new place; the old target goes in the manifest;
      - 'copy': a link of a self-contained night (search_sublst.SWITCH_SELF_CONTAIN) into a production cell;
      - 'inside': a relative link inside a moved tree into the same tree; it moves with the tree;
      - 'absolutize': a relative link in a moved tree that resolves outside it; it is made absolute before the move.
    A link with no fate refuses. So does any link from outside a research cell into it, and any link inside a research
    cell that is absolute or leaves it.
  - Space: after the copies of step A, at least search_sublst.SWITCH_MIN_FREE_TB terabytes stay free on their file
    system.

STEPS of `promote`. Each step is resumable: re-run on a finished part, it leaves that part as it is. A run stopped between
a rename and its manifest row is completed too: the next run adds the row (of a moved tree, from its before-manifest).
  A  Self-contain the night directories of search_sublst.SWITCH_SELF_CONTAIN. Each link into a production cell is
     replaced by a copy of its target. Each file is copied once and verified (placement.copy_verified), with its times
     kept; every later link to the same file becomes a hard link to that copy. Each copy's md5 must equal the
     before-manifest's. Rows: link, old target, md5, bytes.
  B  Set aside the night directories of search_sublst.SWITCH_NIGHTS_ASIDE. Each is renamed to sublst_nights/_superseded/
     <LST>_<arm>/<night>.<Run> and kept. Refused when the present grouping record lists the directory.
  C  Move the catalogue generation of the nine LSTs (catalog_, collect_ and state_<SFX> under catalog_sublst.CAT_ROOT;
     19h: catalog_B, collect_B, state_B) into search_sublst.SWITCH_CAT_QUARANTINE/<Run>. A rename on /fast; no copy.
  D  For each cell:
       1. the production cell is renamed into the quarantine Run;
       2. every census link into it is re-pointed there (a symbolic link at a temporary name, then a rename over the
          link);
       3. the research cell is renamed into its place.
     Before the first change of a run, every tree still to move (cells and catalogue directories) must equal its
     before-manifest: inode, size, mtime_ns and ctime_ns of every entry are listed, search_sublst.SWITCH_READERS trees at
     once; an md5 is carried only when the four are unchanged, otherwise the file is read again. When a tree moves, its
     names, kinds and link targets are listed again and must equal the before-manifest; its manifest rows are those of the
     full check of the same run.
  E  Records:
       - the production records of the 324 units (the 23h per-hour records of 2026-12-08..12) move into the quarantine
         Run's _records/search;
       - the 324 research records are copied into paths.SUBLST_ROOT/_records/search with their modification times.
         perhour_stand_refusal compares the records' 'finished' fields, not file times;
       - sha256 is taken of both sides.
  F  The census runs again. No link outside a promoted cell resolves into it, and every re-pointed link resolves to an
     existing path. The contents of the promoted cells are read by `promote-audit`.
Manifests, in the quarantine Run:
  - manifest_cells.csv (cell, path_before, path_after, md5, bytes, reason, how);
  - manifest_catalog.csv;
  - manifest_links.csv;
  - manifest_nightcopy.csv (link, old_target, md5, bytes, files, how);
  - manifest_nights_aside.csv;
  - manifest_records.csv;
  - census_before.csv, census_after.csv, completeness.csv; census_not_listed.csv (the trees no census read);
  - content_test.jsonl;
  - promotion.json: the content-tested summary, with each manifest's sha256 and the counts."""
import csv
import fnmatch
import glob
import hashlib
import json
import os
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor

ALLOW_KEY = 'search:sublst:promote'
STAGE_PLAN, STAGE_APPLY, STAGE_AUDIT = 'promote-plan', 'promote', 'promote-audit'
STAGES = (STAGE_PLAN, STAGE_APPLY, STAGE_AUDIT)
MAX_READERS = 6               # Lustre-heavy readers at most (the standing rule; search_sublst.SWITCH_READERS may be lower)
STOKES = ('I', 'V')
CAT_KINDS = ('catalog', 'collect', 'state')
BEFORE_COLS = ('tree', 'root', 'rel', 'kind', 'md5', 'bytes', 'ino', 'mtime_ns', 'ctime_ns', 'target', 'how')
CENSUS_COLS = ('link', 'stored', 'resolved', 'into', 'own', 'fate', 'why')
CELL_COLS = ('cell', 'path_before', 'path_after', 'md5', 'bytes', 'reason', 'how')
LINK_COLS = ('link', 'stored_before', 'resolved_before', 'new_target', 'fate', 'into')
COPY_COLS = ('link', 'old_target', 'md5', 'bytes', 'files', 'how')
ASIDE_COLS = ('path_before', 'path_after', 'files', 'bytes', 'digest')
RECORD_COLS = ('record', 'path_before', 'path_after', 'sha256', 'bytes', 'mtime_ns', 'reason')
REREAD_COLS = ('side', 'cell', 'files', 'bytes', 'links', 'mismatches', 'first')
COMPLETE_COLS = ('cell', 'ok', 'status', 'published', 'rule', 'env_rule', 'floor', 'inputs', 'changed', 'night_pass',
                 'excluded_rec', 'excluded_now', 'windows', 'in_ledger', 'refused', 'by_log', 'unexplained', 'added',
                 'added_nights', 'catalog', 'why')
CATALOG_PRESENT, CATALOG_ZERO, CATALOG_MISSING = 'present', 'searched, 0 kept', 'missing'      # completeness 'catalog'
APPENDED = ('manifest_cells.csv', 'manifest_catalog.csv', 'manifest_links.csv', 'manifest_nightcopy.csv',
            'manifest_nights_aside.csv', 'manifest_records.csv')
MANIFESTS = APPENDED + ('census_before.csv', 'census_after.csv', 'census_not_listed.csv', 'completeness.csv')
REREAD_OWED = f'owed by {STAGE_AUDIT}'      # promotion.json 'reread': the contents of the moved files are read by the audit only
SUMMARY, PLAN, AUDIT, TESTS = 'promotion.json', 'plan.json', 'audit.json', 'content_test.jsonl'
WHY_CAT = 'quarantined: the 10-minute catalogue generation of a re-searched LST'
WHY_QUARANTINED = 'quarantined: superseded by the research search under the envelope size rule'
WHY_PROMOTED = 'promoted: the research cell renamed into production'
_WIN = re.compile(r'(\d{4}-\d\d-\d\dT\d\d)_I_sub_')


def cfg():
    from exopipe.phase3.config import CFG
    return CFG


def refusal(msg):
    from exopipe.phase3.core.record import Refusal
    return Refusal(msg)


def utc():
    return time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())


# ---- layout ---------------------------------------------------------------------------------------------------------
def layout():
    """Every root the promotion reads or writes, from the configuration."""
    c = cfg()
    s = c.search_sublst
    arm = s.ARM
    sub = s.PUBLISH_SUBDIR.format(arm=arm)
    qrun = os.path.join(c.paths.SUBLST_ROOT, '_quarantine', s.SWITCH_RUN)
    return dict(arm=arm, run=s.SWITCH_RUN, P=os.path.join(c.paths.SUBLST_ROOT, sub),
                R=os.path.join(s.SWITCH_RESEARCH_ROOT, sub), QRUN=qrun, Q=os.path.join(qrun, sub),
                PREC=os.path.join(c.paths.SUBLST_ROOT, '_records', 'search'),
                RREC=os.path.join(s.SWITCH_RESEARCH_ROOT, '_records', 'search'),
                QREC=os.path.join(qrun, '_records', 'search'),
                CAT=c.catalog_sublst.CAT_ROOT, CATQ=os.path.join(s.SWITCH_CAT_QUARANTINE, s.SWITCH_RUN),
                NIGHTS=os.path.join(c.paths.TRANSIENTS_ROOT, 'sublst_nights'))


def cells():
    """The 324 units '<LST>_<band>_<S>' of the switch."""
    s = cfg().search_sublst
    return [f'{L}_{b}_{S}' for L in s.SWITCH_LSTS for b in s.BANDS for S in STOKES]


def cat_names(arm):
    """[catalog_<SFX>, collect_<SFX>, state_<SFX>] of the nine LSTs (19h: SFX 'B', catalog_sublst.sfx_of)."""
    from exopipe.phase3.lib.catalog.tier_sublst import sfx_of
    return [f'{k}_{sfx_of(L, arm)}' for L in cfg().search_sublst.SWITCH_LSTS for k in CAT_KINDS]


def cat_dirs(lay):
    """[(old, new)] of the catalogue generation of the nine LSTs that exists now, at either place."""
    out = []
    for n in cat_names(cfg().catalog_sublst.ARM):
        old, new = os.path.join(lay['CAT'], n), os.path.join(lay['CATQ'], n)
        if os.path.lexists(old) or os.path.lexists(new):
            out.append((old, new))
    return out


def night_dir(lst, night):
    c = cfg()
    return c.catalog_sublst.NIGHT_DIR.format(transients_root=c.paths.TRANSIENTS_ROOT, lst=lst, arm=c.catalog_sublst.ARM,
                                             night=night)


def aside_dirs(lay):
    """[(old, new)] of the night directories set aside (step B)."""
    arm = cfg().catalog_sublst.ARM
    return [(night_dir(L, n), os.path.join(lay['NIGHTS'], '_superseded', f'{L}_{arm}', f'{n}.{lay["run"]}'))
            for L, ns in sorted(cfg().search_sublst.SWITCH_NIGHTS_ASIDE.items()) for n in ns]


def self_contained():
    return [night_dir(L, n) for L, ns in sorted(cfg().search_sublst.SWITCH_SELF_CONTAIN.items()) for n in ns]


def moves(lay):
    """[(kind, old, new)] of every tree the promotion moves: the nights set aside, the catalogue directories, the
    production cells ('cell') and the research cells ('rcell'), in the promotion's order."""
    return ([('night', o, n) for o, n in aside_dirs(lay)] + [('cat', o, n) for o, n in cat_dirs(lay)]
            + [('cell', os.path.join(lay['P'], c), os.path.join(lay['Q'], c)) for c in cells()]
            + [('rcell', os.path.join(lay['R'], c), os.path.join(lay['P'], c)) for c in cells()])


# ---- small helpers --------------------------------------------------------------------------------------------------
def md5_file(path):
    """(md5 hex, bytes) of a file read whole with ordinary reads (never a memory map)."""
    h, n = hashlib.md5(), 0
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 22), b''):
            h.update(b)
            n += len(b)
    return h.hexdigest(), n


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 22), b''):
            h.update(b)
    return h.hexdigest()


def _under(path, root):
    return path == root or path.startswith(root.rstrip('/') + '/')


def walk(root, stat=True):
    """[(rel, kind, stat, link target)] of every entry under ``root``, links not followed; kind 'file', 'dir', 'link' or
    'other'. ``stat`` False: names, kinds and link targets only, from the directories themselves (stat is None): on Lustre
    one call to the storage servers per entry less. os.lstat, not DirEntry.stat, which holds Python's lock during the call:
    threads that list several trees would wait for each other."""
    out, stack = [], ['']
    while stack:
        rel = stack.pop()
        with os.scandir(os.path.join(root, rel) if rel else root) as it:
            for e in it:
                r = os.path.join(rel, e.name) if rel else e.name
                st = os.lstat(e.path) if stat else None
                if e.is_symlink():
                    out.append((r, 'link', st, os.readlink(e.path)))
                elif e.is_dir(follow_symlinks=False):
                    out.append((r, 'dir', st, ''))
                    stack.append(r)
                elif e.is_file(follow_symlinks=False):
                    out.append((r, 'file', st, ''))
                else:
                    out.append((r, 'other', st, ''))
    return sorted(out, key=lambda x: x[0])


def is_version(run):
    """Whether ``run`` is by its name the run directory of a page version (lib/serve/versions.py: <name>.versions/<version>/<name>)."""
    vdir, name = os.path.split(run)
    return os.path.basename(os.path.dirname(vdir)) == name + cfg().serve.RUN_VERSIONS_SUFFIX


def sealed_links(run):
    """{path relative to ``run``} of the links of the page version ``run``, from its manifest, which lists every file and link
    outside serve.RUN_VERSIONS_MUTABLE; None (its directories must be read) for a version not sealed, one served now, and one
    whose record or manifest cannot be read or whose manifest is not the one its record names."""
    vdir, name = os.path.split(run)
    if os.path.realpath(os.path.join(os.path.dirname(os.path.dirname(vdir)), name)) == os.path.realpath(run):
        return None
    try:
        with open(os.path.join(vdir, 'VERSION.json')) as f:
            rec = json.load(f)
        with open(os.path.join(vdir, 'MANIFEST.tsv'), 'rb') as f:
            text = f.read()
    except (OSError, ValueError):
        return None
    if rec.get('state') != 'sealed' or hashlib.sha256(text).hexdigest() != rec.get('manifest_sha256'):
        return None
    links = {ln.split('\t')[1] for ln in text.decode().split('\n') if ln.startswith('l\t')}
    return links if len(links) == rec.get('n_links') else None


def links_under(roots, workers, keep=(), gone=None, versions=None):
    """[(root, rel, link target)] of every symbolic link under ``roots``, links not followed, sorted within each root. Only the
    directories are read (the kind of an entry stands in its directory), by up to ``workers`` threads, 64 directories at a
    time. ``gone``: a list that takes the directories and links that were there when their directory was read and are not when
    their turn comes (the attempt directories of a search that runs beside it, 2026-12-29); one of ``roots``, one under a tree
    of ``keep``, and any without ``gone``, raises FileNotFoundError. Every other error of a reading is raised as it is.
    ``versions``: {a page version: whether its links were taken from its manifest (sealed_links)}, filled here. Of such a one only
    the directories that change after the seal are read, and each link the manifest names is read on the disk (2026-12-29: 760
    versions of 2,700 directories each). A link added elsewhere in it after its seal is not seen. Without it all are listed."""
    changing = tuple(m.split('/')[0] for m in cfg().serve.RUN_VERSIONS_MUTABLE if '/' in m)

    def lost(path, rel):
        if gone is None or not rel or any(_under(path, k) for k in keep):
            raise FileNotFoundError(f'{path} was there when its directory was read and is gone')
        gone.append(path)

    def some(dirs):
        sub, links = [], []
        for root, rel in dirs:
            d = os.path.join(root, rel) if rel else root
            try:
                with os.scandir(d) as it:
                    ents = list(it)
            except (FileNotFoundError, NotADirectoryError):
                lost(d, rel)
                continue
            known = None
            if versions is not None and is_version(d):
                known = sealed_links(d)
                versions[d] = known is not None
            for r in sorted((known or set()) | {e.name for e in ents if e.is_symlink()}):
                try:
                    links.append((root, os.path.join(rel, r), os.readlink(os.path.join(d, r))))
                except FileNotFoundError:
                    lost(os.path.join(d, r), os.path.join(rel, r))
            sub += [(root, os.path.join(rel, e.name)) for e in ents if e.is_dir(follow_symlinks=False)
                    and (known is None or any(fnmatch.fnmatchcase(e.name, m) for m in changing))]
        return sub, links
    todo, out = [(r, '') for r in roots], []
    with ThreadPoolExecutor(max(1, int(workers))) as ex:
        while todo:
            now, todo = todo[-16384:], todo[:-16384]
            n = min(64, max(1, len(now) // (4 * max(1, int(workers)))))
            for sub, links in ex.map(some, [now[i:i + n] for i in range(0, len(now), n)]):
                todo += sub
                out += links
    order = {r: k for k, r in enumerate(roots)}
    return sorted(out, key=lambda x: (order[x[0]], x[1]))


def in_parallel(fn, items, workers):
    """[fn(item)] in the order of ``items``, up to ``workers`` at once; the first failure ends it: what has not started is not
    started."""
    with ThreadPoolExecutor(max(1, int(workers))) as ex:
        fs = [ex.submit(fn, x) for x in items]
        try:
            return [f.result() for f in fs]
        except BaseException:
            for f in fs:
                f.cancel()
            raise


def write_csv(path, cols, rows, append=False):
    """A table written whole through placement, or appended to (the manifests a resumed run extends)."""
    from exopipe.phase3.core import placement
    if append and os.path.exists(path):
        with open(path, 'a', newline='') as f:
            w = csv.writer(f, lineterminator='\n')
            for r in rows:
                w.writerow([r.get(k, '') for k in cols])
            f.flush()
            os.fsync(f.fileno())
        return path
    placement.make_dirs(os.path.dirname(path))
    with placement.atomic(path) as tmp, open(tmp, 'w', newline='') as f:
        w = csv.writer(f, lineterminator='\n')
        w.writerow(cols)
        for r in rows:
            w.writerow([r.get(k, '') for k in cols])
    return path


def read_csv(path):
    if not os.path.exists(path):
        return []
    with open(path, newline='') as f:
        return list(csv.DictReader(f))


def whole_lines(path):
    """A last line without its end (a run stopped while it appended) cut from a table, before anything reads it."""
    if not os.path.exists(path):
        return
    with open(path, 'rb+') as f:
        b = f.read()
        if not b.endswith(b'\n'):
            f.truncate(b.rfind(b'\n') + 1)


def write_json(path, obj):
    from exopipe.phase3.core import placement
    placement.make_dirs(os.path.dirname(path))
    with placement.atomic(path) as tmp, open(tmp, 'w') as f:
        json.dump(obj, f, indent=1, sort_keys=True)
    return path


def readers():
    """The number of reader threads: search_sublst.SWITCH_READERS, at most MAX_READERS."""
    w = int(cfg().search_sublst.SWITCH_READERS)
    if not 1 <= w <= MAX_READERS:
        raise refusal(f'search_sublst.SWITCH_READERS = {w}: from 1 to {MAX_READERS} Lustre readers')
    return w


# ---- completeness of the research search (O3) -----------------------------------------------------------------------
def _night_pass_input(path, tree, band):
    """True for a tree table a night pass rewrites (search_sublst.SWITCH_NIGHT_PASS_INPUTS, relative to the tree)."""
    rel = os.path.relpath(path, tree) if _under(path, tree) else None
    return rel is not None and any(fnmatch.fnmatchcase(rel, p.format(band=band))
                                   for p in cfg().search_sublst.SWITCH_NIGHT_PASS_INPUTS)


def _frames_keys(path):
    with open(path, newline='') as f:
        return {r['key'] for r in csv.DictReader(f) if r.get('key')}


def _epoch(stamp):
    try:
        import calendar
        return calendar.timegm(time.strptime(str(stamp), '%Y-%m-%dT%H:%M:%SZ'))
    except (TypeError, ValueError):
        return float('inf')            # no 'finished' time: nothing counts as rewritten after it


def _ledger_rows(path, S, cols):
    """The rows of one Stokes of a search ledger, ``cols`` only - ValueError when a column is missing or a row is short."""
    out = []
    with open(path, newline='') as f:
        rd = csv.DictReader(f)
        gone = [c for c in ('stokes',) + tuple(cols) if c not in (rd.fieldnames or ())]
        if gone:
            raise ValueError(f'{path} has no column {gone}')
        for r in rd:
            if r['stokes'] == S:
                if any(r[c] is None for c in cols):
                    raise ValueError(f'{path}: a short row')
                out.append(tuple(r[c] for c in cols))
    return out


def catalog_state(run_dir, S, production_run_dir, excluded):
    """(CATALOG_PRESENT | CATALOG_ZERO | CATALOG_MISSING, [reasons]) of one searched cell's run directory.

    The search writes no master_catalog.csv when it keeps no detection, so a cell without one is either a zero result or an
    incomplete search. It is a zero result only when the cell's own files prove it (ledger FINDING-20261222-TENMIN-16H-
    73MHZ-STOKES-I-HAS-NO-CATALOG-BECAUSE-NO-DETECTION-PASSED):
      - v_deep_images.csv has one row per searched window, each with n_final = 0;
      - the windows are those the production cell (``production_run_dir``) searched, the nights data_decisions excludes
        left out of both (``excluded(nights)`` returns the excluded ones);
      - v_deep_ledger.csv has, in every window, the image list's number of detections (n_raw_floor: a cut file does not
        pass), and none with final = 1.
    Every reason why not is returned with CATALOG_MISSING."""
    if os.path.exists(os.path.join(run_dir, 'master_catalog.csv')):
        return CATALOG_PRESENT, []
    why = []
    try:
        img = _ledger_rows(os.path.join(run_dir, 'v_deep_images.csv'), S, ('date', 'n_final', 'n_raw_floor'))
        led = _ledger_rows(os.path.join(run_dir, 'v_deep_ledger.csv'), S, ('date', 'final'))
        old = _ledger_rows(os.path.join(production_run_dir, 'v_deep_images.csv'), S, ('date',))
    except (OSError, ValueError) as e:
        return CATALOG_MISSING, [f'a ledger cannot be read ({e})']
    wins = [d for d, _n, _r in img]
    if not wins:
        why.append('the image list has no window')
    twice = sorted({d for d in wins if wins.count(d) > 1})
    if twice:
        why.append(f'windows listed more than once: {twice[:3]}')
    kept = sorted(d for d, n, _r in img if n != '0')
    if kept:
        why.append(f'{len(kept)} window(s) with n_final other than 0: {kept[:3]}')
    prod = {d for d, in old}
    out = set(excluded(sorted({d[:10] for d in set(wins) | prod})))
    a, b = ({d for d in s if d[:10] not in out} for s in (set(wins), prod))
    if a != b:
        why.append(f'{len(a)} windows, the production cell {len(b)} (excluded nights left out); only in the production '
                   f'cell {sorted(b - a)[:3]}, only here {sorted(a - b)[:3]}')
    n = {}
    for d, _f in led:
        n[d] = n.get(d, 0) + 1
    short = sorted(d for d, _n, r in img if str(n.get(d, 0)) != r)
    if short or set(n) - set(wins):
        why.append(f'the detection ledger does not hold the image list\'s detections: {len(short)} window(s) with another '
                   f'number {short[:3]}, {len(set(n) - set(wins))} window(s) not in the list')
    fin = sum(f != '0' for _d, f in led)
    if fin:
        why.append(f'{fin} detection(s) with final other than 0 in the ledger')
    return (CATALOG_MISSING, why) if why else (CATALOG_ZERO, [])


def _judged_inputs(rec):
    """The recorded inputs of a search whose files must be unchanged now: all but code and data_decisions.csv (judged by its
    effect)."""
    dd = os.path.abspath(cfg().paths.DATA_DECISIONS)
    return {p: v for p, v in (rec.get('inputs') or {}).items() if not p.endswith('.py') and os.path.abspath(p) != dd}


def research_complete(name, rec, cell_dir, research_cell, excluded_now=None, production_cell=None, now=None):
    """O3 for one unit '<LST>_<band>_<S>': (ok, row) from its research record ``rec`` and the cell's files at ``cell_dir``
    (the research cell, or the promoted cell after step D). Every reason is listed in row['why'].
    ``excluded_now(lst, band, nights)``: the nights data_decisions excludes now (default: core.exclusions, tier sublst).
    ``production_cell``: the cell this one replaces, where it is now (the windows of a cell without a catalog are compared
    with its windows, catalog_state).
    ``now``: {input path: its fingerprint now}, taken once for all units (completeness); default: taken here."""
    from exopipe.phase3.core.record import fingerprint, same_fingerprint
    s = cfg().search_sublst
    lst, rest = name.split('_', 1)
    band, S = rest.rsplit('_', 1)
    m = rec.get('meta') or {}
    why = []
    row = dict(cell=name, status=rec.get('status'))
    if rec.get('status') != 'done':
        why.append(f'record status {rec.get("status")!r}, not done')
    pub = (m.get('published') or {}).get('dir')
    row['published'] = pub
    if pub != research_cell:
        why.append(f'published.dir {pub!r} is not the research cell {research_cell}')
    rd = os.path.join(cell_dir, 'transients', f'Run_{m.get("label")}')
    try:
        with open(os.path.join(rd, 'size_rule.json')) as f:
            srec = json.load(f)
        rule, md5 = srec.get('rule'), srec.get('md5')
    except (OSError, ValueError):
        rule = md5 = None
    env = (m.get('engine') or {}).get('env') or {}
    row.update(rule=rule, env_rule=env.get('EXOPIPE3_SIZE_RULE'), floor=env.get('P3_TENMIN_MIN_ELEVATION'))
    if rule != 'envelope' or env.get('EXOPIPE3_SIZE_RULE') != 'envelope':
        why.append(f'size rule {rule!r} (size_rule.json), {env.get("EXOPIPE3_SIZE_RULE")!r} (engine environment): not the '
                   f'envelope rule')
    from exopipe.phase3.lib.search import size_rule as SZ
    want = SZ.product('10min', S)[1]
    if rule == 'envelope' and md5 != want:
        why.append(f'searched under the size product {md5!r} (size_rule.json); the present one of Stokes {S} is {want} - search '
                   f'the cell again')
    try:
        floor_ok = float(env.get('P3_TENMIN_MIN_ELEVATION')) == float(s.MIN_ELEVATION_DEG)
    except (TypeError, ValueError):
        floor_ok = False
    if not floor_ok:
        why.append(f'elevation floor {env.get("P3_TENMIN_MIN_ELEVATION")!r} in the engine environment, not '
                   f'{s.MIN_ELEVATION_DEG}')
    tree = m.get('tree') or ''
    if not tree:
        why.append('the record names no tree (meta.tree)')
    ins = rec.get('inputs') or {}
    sub = os.path.join(tree, 'subtracted')
    frames = sorted(p for p in ins if os.path.dirname(p) == sub and p.endswith(f'_I_sub_{band}.fits'))
    wins = [_WIN.search(os.path.basename(p)).group(1) for p in frames]
    allowed = set(s.SWITCH_ADDED_NIGHTS.get(lst, ()))
    # every recorded input but code: unchanged; data_decisions.csv by its effect; a night pass's tables only where allowed
    changed, night_pass = [], []
    for p, v in sorted(_judged_inputs(rec).items()):
        if same_fingerprint(v, fingerprint(p) if now is None else now[p]):
            continue
        if allowed and _night_pass_input(p, tree, band) and os.path.exists(p) \
                and os.stat(p).st_mtime > _epoch(rec.get('finished')):
            night_pass.append(p)
        else:
            changed.append(p)
    nights = sorted({w[:10] for w in wins})
    if excluded_now is None:
        from exopipe.phase3.core import exclusions
        excluded_now = exclusions.for_tier('sublst').excluded_constituents
    exn = sorted(excluded_now(lst, band, nights))
    exr = sorted(m.get('excluded_nights') or [])
    row.update(inputs=len(ins), changed=len(changed), night_pass=len(night_pass), excluded_rec=' '.join(exr),
               excluded_now=' '.join(exn))
    if changed:
        why.append(f'{len(changed)} recorded input(s) differ now, e.g. {changed[:3]}')
    if exn != exr:
        why.append(f'data_decisions excludes now {exn} of the record\'s nights; the search excluded {exr}')
    fr = os.path.join(tree, 'frames.csv')
    if fr in night_pass:
        keys = _frames_keys(fr)
        lost = sorted(set(wins) - keys)
        extra = sorted({k[:10] for k in keys - set(wins)} - allowed)
        if lost or extra:
            why.append(f'{fr} was rewritten after the search: windows of the record no longer listed {lost[:3]}; windows '
                       f'of nights not allowed {extra[:3]}')
    added = sorted(p for p in glob.glob(os.path.join(sub, f'*_I_sub_{band}.fits')) if p not in ins)
    added_nights = sorted({_WIN.search(os.path.basename(p)).group(1)[:10] for p in added})
    row.update(windows=len(wins), added=len(added), added_nights=' '.join(added_nights))
    bad = [n for n in added_nights if n not in allowed]
    if bad:
        why.append(f'windows added to the tree after the search on nights {bad} (allowed only {sorted(allowed) or "none"} '
                   f'at {lst}: search_sublst.SWITCH_ADDED_NIGHTS)')
    try:
        with open(os.path.join(rd, 'v_deep_images.csv'), newline='') as f:
            img = {r['date'] for r in csv.DictReader(f) if r.get('stokes') == S}
    except (OSError, KeyError) as e:
        img = set()
        why.append(f'the image ledger of {rd} cannot be read ({e})')
    ref = set()
    for p in glob.glob(os.path.join(rd, 'refusals', '*_excluded.csv')):
        with open(p, newline='') as f:
            ref |= {r[2] for r in csv.reader(f) if len(r) > 2}
    try:
        with open(os.path.join(cell_dir, f'{lst}_{band}.log'), errors='replace') as f:
            log = f.read()
    except OSError:
        log = ''
    prov = set(re.findall(r"\('(\d{4}-\d\d-\d\dT\d\d)', 'not a constituent", log))
    left = [w for w in wins if w not in img]
    by_ref = [w for w in left if w in ref]
    by_log = [w for w in left if w not in ref and w in prov]
    unexpl = [w for w in left if w not in ref and w not in prov]
    stray = sorted(img - set(wins))
    row.update(in_ledger=len(wins) - len(left), refused=len(by_ref), by_log=len(by_log), unexplained=len(unexpl))
    if unexpl:
        why.append(f'{len(unexpl)} input window(s) neither in the image ledger, a refusal row nor the log\'s provenance '
                   f'refusal: {unexpl[:3]}')
    if stray:
        why.append(f'image-ledger windows that are no recorded input: {stray[:3]}')
    if not wins:
        why.append('the record holds no input window of the band')
    row['catalog'], no = catalog_state(rd, S, os.path.join(production_cell or '', 'transients', f'Run_{m.get("label")}'),
                                       lambda ns: excluded_now(lst, band, ns))
    if no:
        why.append('no master_catalog.csv, and the cell\'s ledgers do not show a search that kept nothing: ' + '; '.join(no))
    row['why'] = '; '.join(why)
    row['ok'] = not why
    return not why, row


def completeness(lay, state, workers=1, seen=None):
    """[row] of research_complete over the 324 units, each read where its research cell is now (``state``). An input file that
    several units read is fingerprinted once; ``workers`` files, then units, at a time. ``seen`` ({path: (inode, size,
    mtime_ns and ctime_ns, fingerprint)}, filled here): given again by the same run, an input whose four are unchanged is not
    read again."""
    from exopipe.phase3.core.record import fingerprint
    seen = {} if seen is None else seen

    def identity(p):
        try:
            st = os.stat(p)
        except OSError:
            seen.pop(p, None)
            return fingerprint(p)
        key = (st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns)       # before the file is read
        if seen.get(p, (None,))[0] != key:
            seen[p] = (key, fingerprint(p))
        return seen[p][1]

    def load(c):
        rp = os.path.join(lay['RREC'], f'sublst-{lay["arm"]}_{c}.json')
        try:
            with open(rp) as f:
                return json.load(f), None
        except (OSError, ValueError) as e:
            return None, dict(cell=c, ok=False, why=f'the research record {rp} cannot be read ({e})')
    recs = dict(zip(cells(), in_parallel(load, cells(), workers)))
    paths = sorted({p for rec, _no in recs.values() if rec for p in _judged_inputs(rec)})
    now = dict(zip(paths, in_parallel(identity, paths, workers)))

    def one(c):
        rec, no = recs[c]
        if no:
            return no
        where = os.path.join(lay['P'] if state.get(c) == 'promoted' else lay['R'], c)
        old = os.path.join(lay['P'] if state.get(c) == 'initial' else lay['Q'], c)
        return research_complete(c, rec, where, os.path.join(lay['R'], c), production_cell=old, now=now)[1]
    return in_parallel(one, cells(), workers)


def zero_note(rows):
    """The run note naming the units searched with no detection kept (no master_catalog.csv, a zero result)."""
    z = [r['cell'] for r in rows if r.get('catalog') == CATALOG_ZERO]
    return f'{len(z)} unit(s) searched with no detection kept (no catalog file): {", ".join(z) or "none"}'


# ---- the cells' states ----------------------------------------------------------------------------------------------
def cell_states(lay):
    """({name: 'initial' | 'quarantined' | 'promoted'}, [problems]). P, Q and R must be real directories (never links),
    in exactly one of the three combinations P+R, Q+R or P+Q."""
    st, bad = {}, []
    for c in cells():
        p, q, r = (os.path.join(lay[k], c) for k in ('P', 'Q', 'R'))
        links = [x for x in (p, q, r) if os.path.islink(x)]
        if links:
            bad.append(f'{c}: {links} is a symbolic link')
            continue
        have = tuple(os.path.isdir(x) for x in (p, q, r))
        s = {(True, False, True): 'initial', (False, True, True): 'quarantined', (True, True, False): 'promoted'}.get(have)
        if s is None:
            bad.append(f'{c}: production {have[0]}, quarantine {have[1]}, research {have[2]}: no state of the promotion')
        else:
            st[c] = s
    return st, bad


def done_moves(lay):
    """[(old, new)] of the trees a stopped promotion already moved: a night set aside or a catalogue directory at its new
    place only, a production cell quarantined (its state 'quarantined' or 'promoted')."""
    st, _bad = cell_states(lay)
    out = []
    for k, o, n in moves(lay):
        if k == 'cell' and st.get(os.path.basename(o)) in ('quarantined', 'promoted'):
            out.append((o, n))
        elif k in ('night', 'cat') and not os.path.lexists(o) and os.path.lexists(n):
            out.append((o, n))
    return out


# ---- the link census ------------------------------------------------------------------------------------------------
def _fmt(pattern, lay):
    c = cfg()
    return pattern.format(transients_root=c.paths.TRANSIENTS_ROOT, sublst_root=c.paths.SUBLST_ROOT, cat_root=lay['CAT'],
                          cat_parent=os.path.dirname(lay['CAT']))


def census_roots(lay):
    """The configured census roots (globs expanded; one that is itself a link is left out: what it names is read where it
    stands). A pattern that matches nothing, or links alone, refuses: a census never skips a root it was told to read (e.g. on a node without
    the transients tree)."""
    out = []
    for pat in cfg().search_sublst.SWITCH_CENSUS_ROOTS:
        got = [p for p in sorted(glob.glob(_fmt(pat, lay))) if not os.path.islink(p)]
        if not got:
            raise refusal(f'the census root {_fmt(pat, lay)} (search_sublst.SWITCH_CENSUS_ROOTS) does not exist on '
                          f'{os.uname()[1]}: the census would miss its links')
        out += got
    return out


def census_not_listed(lay):
    """[path] of the directories right under the transients root that no census reads: outside every census root and moved
    tree. A clean census says nothing of them; go by their names in its note and in census_not_listed.csv."""
    read = census_roots(lay) + [p for _k, o, n in moves(lay) for p in (o, n)]
    with os.scandir(cfg().paths.TRANSIENTS_ROOT) as it:
        return sorted(e.path for e in it if e.is_dir(follow_symlinks=False)
                      and not any(_under(e.path, r) or _under(r, e.path) for r in read))


def link_fate(link, lay):
    """'repoint' when the link's path lies under a tree of search_sublst.SWITCH_LINK_FATES, else None."""
    for pat in cfg().search_sublst.SWITCH_LINK_FATES:
        p = _fmt(pat, lay)
        if fnmatch.fnmatchcase(link, p) or fnmatch.fnmatchcase(link, p.rstrip('/') + '/*'):
            return 'repoint'
    return None


def _within(path, root):
    """True when a walk of ``root``, links not followed, reaches ``path`` under the same name (no link on the way)."""
    return path != root and _under(path, root) and \
        os.path.realpath(path) == os.path.realpath(root) + path[len(root.rstrip('/')):]


def census(lay, extra_roots=(), workers=1, gone=None, versions=None):
    """[row] (CENSUS_COLS) of every symbolic link that matters to the promotion (see the module docstring), found under the
    census roots, the moved trees and ``extra_roots``. 'into': the moved tree its target resolves into, '<kind>:<old
    path>'; 'own': the moved tree holding the link. fate '' = unclassified (the stage refuses), with the reason in 'why'. The
    trees are listed by name only (links_under). ``gone``: takes what vanished while it was read; a directory or link of a moved
    tree, of a self-contained night or of ``extra_roots`` never may. ``versions``: as in
    links_under."""
    mv = moves(lay)
    real = [(k, os.path.realpath(o), o) for k, o, _ in mv if os.path.lexists(o)]
    at = {}
    for k, ro, o in real:
        at.setdefault(ro, (f'{k}:{o}', ro))
    selfc = [os.path.realpath(d) for d in self_contained()]

    def tree_of(path):                  # the moved tree with the longest name that holds path
        while path not in at and path != os.path.dirname(path):
            path = os.path.dirname(path)
        return at.get(path, ('', ''))
    rows, seen = [], set()
    roots = census_roots(lay) + [o for _k, _ro, o in real if os.path.isdir(o) and not os.path.islink(o)] \
        + list(extra_roots)
    roots = [r for r in dict.fromkeys(roots) if os.path.isdir(r)]
    listed = census_roots(lay)
    roots = [r for r in roots if not any(_within(r, q) for q in listed)]       # a root inside another is listed once
    keep = {p for _k, o, n in mv for p in (o, n)} | set(self_contained()) | set(extra_roots)
    keep |= {os.path.realpath(p) for p in keep}
    for root, rel, tgt in links_under(roots, workers, sorted(keep), gone, versions):
        path = os.path.join(root, rel)
        if path in seen:
            continue
        seen.add(path)
        res = os.path.realpath(path)
        into, _ = tree_of(res)
        own, own_real = tree_of(os.path.realpath(os.path.dirname(path)))
        relative = not os.path.isabs(tgt)
        escape = bool(own) and not _under(res, own_real)
        if not into and not (escape and relative):
            continue
        fate, why = '', ''
        if own.startswith('rcell:'):
            if into == own and relative:
                fate = 'inside'
            else:
                why = 'a link of a research cell that is absolute or leaves the cell: it would change meaning at the rename'
        elif into.startswith('rcell:'):
            why = 'a link into a research cell from outside it'
        elif into.startswith('cell:') and any(_under(os.path.realpath(os.path.dirname(path)), d) for d in selfc):
            fate = 'copy'
        elif into and into == own:
            fate = 'inside' if relative else 'repoint'      # an absolute link to its own tree follows the tree
        else:
            fates = []
            if escape and relative:
                fates.append('absolutize')
            if into:
                if own or link_fate(path, lay):
                    fates.append('repoint')
                else:
                    why = 'a link outside every tree of search_sublst.SWITCH_LINK_FATES into a moved tree'
            fate = '+'.join(fates) if not why else ''
        rows.append(dict(link=path, stored=tgt, resolved=res, into=into, own=own, fate=fate, why=why))
    return rows


def census_refusal(rows):
    bad = [r for r in rows if not r['fate']]
    if not bad:
        return None
    return (f'{len(bad)} link(s) of the census have no fate, e.g. '
            + '; '.join(f'{r["link"]} -> {r["resolved"]} ({r["why"]})' for r in bad[:4]))


# ---- before-manifests -----------------------------------------------------------------------------------------------
def tree_rows(tree, root, carry=None, workers=1, read=True):
    """[row] (BEFORE_COLS) of every entry under ``root``. A file's md5 is read (how 'read'), or carried from ``carry``
    ({(root, rel): row}) when inode, size, mtime_ns and ctime_ns are unchanged (how 'carried'). A link's target is
    recorded. ``read`` False: stat only."""
    def one(e):
        rel, kind, st, tgt = e
        r = dict(tree=tree, root=root, rel=rel, kind=kind, bytes=st.st_size if kind == 'file' else '', ino=st.st_ino,
                 mtime_ns=st.st_mtime_ns, ctime_ns=st.st_ctime_ns, target=tgt, md5='', how='')
        if kind != 'file' or not read:
            return r
        old = (carry or {}).get((root, rel))
        if old and old.get('md5') and [str(x) for x in (st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns)] == \
                [str(old.get(k)) for k in ('ino', 'bytes', 'mtime_ns', 'ctime_ns')]:
            r.update(md5=old['md5'], how='carried')
        else:
            m, n = md5_file(os.path.join(root, rel))
            if n != st.st_size:
                raise refusal(f'{os.path.join(root, rel)}: {n} bytes read, {st.st_size} by stat (it changed while read)')
            r.update(md5=m, how='read')
        return r
    with ThreadPoolExecutor(max(1, int(workers))) as ex:
        return list(ex.map(one, walk(root)))


def same_tree(now, want, fields=('kind', 'bytes', 'md5', 'target')):
    """[differences] between a tree's rows now and its before-manifest rows: the same entries, with the same ``fields``."""
    a = {r['rel']: r for r in now}
    b = {r['rel']: r for r in want}
    out = [f'{k}: new since the plan' for k in sorted(set(a) - set(b))] + \
          [f'{k}: gone since the plan' for k in sorted(set(b) - set(a))]
    for k in sorted(set(a) & set(b)):
        x, y = a[k], b[k]
        for f in fields:
            if str(x.get(f, '')) != str(y.get(f, '')):
                out.append(f'{k}: {f} {x.get(f)!r}, the plan {y.get(f)!r}')
                break
    return out


def dir_digest(rows):
    """(files, bytes, md5 over the sorted 'rel kind md5-or-target' lines) of a tree's rows."""
    h = hashlib.md5()
    n = b = 0
    for r in sorted(rows, key=lambda r: r['rel']):
        h.update(f'{r["rel"]}\t{r["kind"]}\t{r["md5"] or r["target"]}\n'.encode())
        if r['kind'] == 'file':
            n += 1
            b += int(r['bytes'])
    return n, b, h.hexdigest()


# ---- leases and locks -----------------------------------------------------------------------------------------------
class LeaseSet:
    """Every cell lease of the switch's cells held at once (tier_sublst.Lease.try_acquire each; one heartbeat thread)."""

    def __init__(self, run, lay):
        from exopipe.phase3.lib.search import tier_sublst as TS
        s = cfg().search_sublst
        self.root = TS.lease_root(run.out_root)
        names = set()
        for c in cells():
            for base in (lay['P'], lay['R']):
                key = hashlib.md5(os.path.realpath(os.path.join(base, c)).encode()).hexdigest()[:10]
                names.add(f'search_sublst-cell-{c}-{key}')
            names |= {os.path.basename(d) for d in glob.glob(os.path.join(self.root, f'search_sublst-cell-{c}-*'))}
        self.leases = [TS.Lease(self.root, n, 'node-memory', capacity=1, poll_s=s.LEASE_POLL_S, wait_s=0,
                                heartbeat_s=s.LEASE_HEARTBEAT_S, stale_s=s.LEASE_STALE_S,
                                info={'unit': f'{STAGE_APPLY} (the 10-minute switch)', 'publish': ''})
                       for n in sorted(names)]
        self.held, self._stop, self.beat_s = [], threading.Event(), s.LEASE_HEARTBEAT_S

    def take(self):
        for L in self.leases:
            ok, live = L.try_acquire()
            if not ok:
                self.release()
                raise refusal(f'the cell lease {os.path.basename(L.dir)} has a live holder '
                              f'({", ".join(str(h.get("unit", "?")) + "@" + str(h.get("host", "?")) for h in live)}): a '
                              f'search of a switched cell runs; the promotion waits for none (O4)')
            self.held.append(L)
        threading.Thread(target=self._beat, daemon=True).start()
        return len(self.held)

    def _beat(self):
        while not self._stop.wait(self.beat_s):
            for L in list(self.held):
                try:
                    os.utime(L.path)
                except OSError:
                    pass

    def lost(self):
        """[name] of the leases taken here whose holder file is gone (a taker held them for stale: this process stood still)."""
        return [os.path.basename(L.dir) for L in self.held if not os.path.exists(L.path)]

    def release(self):
        self._stop.set()
        for L in self.held:
            L.release()
        self.held = []


def heavy_lock_nowait(path):
    """The node's heavy-stage lock (catalog tier_sublst.heavy_lock) taken without waiting: the open file, or None when the
    lock file does not exist (it is never created here: catalog tier_sublst.heavy_lock_refusal). Refuses when held."""
    import fcntl
    if not os.path.exists(path):
        return None
    fh = open(path, 'a')
    try:
        fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except (BlockingIOError, PermissionError):
        fh.close()
        raise refusal(f'the heavy-stage lock {path} is held: a catalogue chain runs on this node')
    return fh


def legacy_writers():
    """[(pid, command)] of the processes on this node that run a legacy writer of the cells (the basename of one of their
    first three arguments matches search_sublst.SWITCH_LEGACY_WRITERS); this process left out."""
    pats = tuple(cfg().search_sublst.SWITCH_LEGACY_WRITERS)
    out = []
    for d in glob.glob('/proc/[0-9]*'):
        pid = int(os.path.basename(d))
        if pid == os.getpid():
            continue
        try:
            with open(os.path.join(d, 'cmdline'), 'rb') as f:
                argv = [a.decode('utf-8', 'replace') for a in f.read().split(b'\0') if a]
        except OSError:
            continue
        if any(fnmatch.fnmatchcase(os.path.basename(a), p) for a in argv[:3] for p in pats):
            out.append((pid, ' '.join(argv)[:200]))
    return out


# ---- the checks and the plan ----------------------------------------------------------------------------------------
def checks(lay, plan_only, workers=1, seen=None):
    """The read-only checks (refusals raised): STOP file, legacy writers, cell states, completeness. ``plan_only``: every
    cell must be in its initial state, and the STOP file is not required. Returns (states, completeness rows)."""
    s = cfg().search_sublst
    if not os.path.exists(s.SWITCH_STOP_FILE) and not plan_only:
        raise refusal(f'the feeder\'s STOP file {s.SWITCH_STOP_FILE} does not exist: the promotion runs under STOP only '
                      f'(O2)')
    lw = legacy_writers()
    if lw:
        raise refusal(f'{len(lw)} legacy writer(s) of the 10-minute cells run on this node: {lw[:3]}')
    st, bad = cell_states(lay)
    if bad:
        raise refusal(f'{len(bad)} cell(s) are in no state of the promotion: {bad[:4]}')
    if plan_only and any(v != 'initial' for v in st.values()):
        raise refusal(f'{sum(v != "initial" for v in st.values())} cell(s) were moved already: a plan is made before the '
                      f'promotion')
    rows = completeness(lay, st, workers, seen)
    no = [r for r in rows if not r['ok']]
    if no:
        raise refusal(f'the research search is not complete by its own ledgers in {len(no)} cell(s) (O3): '
                      + '; '.join(f'{r["cell"]}: {r["why"]}' for r in no[:3]))
    return st, rows


def _carry_from(plan_dir):
    carry = {}
    if plan_dir:
        plan = load_plan(plan_dir)
        for k in ('before_P.csv', 'before_R.csv', 'before_cat.csv'):
            for r in read_csv(plan['files'][k]['path']):
                carry[(r['root'], r['rel'])] = r
    return carry


def plan_stage(args, run):
    """`promote-plan`: the checks, the census and the before-manifests, written under --out (read-only on production)."""
    lay = layout()
    out = os.path.realpath(run.out_root)
    if cfg().production_root_of(out) is not None or _under(out, os.path.realpath(cfg().search_sublst.SWITCH_RESEARCH_ROOT)):
        raise refusal(f'--out {run.out_root}: the plan writes only under a scratch directory, never under a production '
                      f'root or the research root')
    workers = readers()
    with run.unit(f'{STAGE_PLAN}_sublst-{lay["arm"]}', tier='sublst', stage=STAGE_PLAN) as u:
        _st, comp = checks(lay, plan_only=True, workers=workers)
        u.note(zero_note(comp))
        rows = census(lay, workers=workers)
        files = {'completeness.csv': write_csv(os.path.join(out, 'completeness.csv'), COMPLETE_COLS, comp),
                 'census.csv': write_csv(os.path.join(out, 'census.csv'), CENSUS_COLS, rows)}
        u.note(f'the census of links: {len(rows)} link(s) that matter{census_note(lay, [], {})}')
        why = census_refusal(rows)
        if why:
            u.refuse(why + f' (the census is at {files["census.csv"]})')
        carry = _carry_from(getattr(args, 'promote_plan', None))
        t0 = time.time()
        for tree, roots in (('P', [os.path.join(lay['P'], c) for c in cells()]),
                            ('R', [os.path.join(lay['R'], c) for c in cells()]),
                            ('cat', [o for o, _ in cat_dirs(lay)])):
            br = []
            for r in roots:
                br += tree_rows(tree, r, carry=carry, workers=workers)
            files[f'before_{tree}.csv'] = write_csv(os.path.join(out, f'before_{tree}.csv'), BEFORE_COLS, br)
            fl = [x for x in br if x['kind'] == 'file']
            u.note(f'before_{tree}: {len(fl)} files, {sum(int(x["bytes"]) for x in fl)} bytes, '
                   f'{sum(x["how"] == "carried" for x in fl)} md5 carried')
        plan = dict(made=utc(), commit=getattr(run, 'commit', None), run=lay['run'], layout=lay, cells=len(cells()),
                    census={f: sum(r['fate'] == f for r in rows) for f in sorted({r['fate'] for r in rows})},
                    copy_bytes=copy_need(rows), seconds=round(time.time() - t0, 1),
                    files={k: dict(path=v, sha256=sha256_file(v)) for k, v in files.items()})
        write_json(os.path.join(out, PLAN), plan)
        u.meta['promote_plan'] = {k: v for k, v in plan.items() if k != 'layout'}
        u.add_output(os.path.join(out, PLAN), 'switch_promotion_plan', cells=len(cells()))


def copy_need(rows):
    """Bytes step A copies: each target file of a 'copy' link once."""
    seen, n = set(), 0
    for r in rows:
        if r['fate'] != 'copy' or not os.path.islink(r['link']):
            continue
        t = r['resolved']
        for f in ([t] if os.path.isfile(t) else [os.path.join(t, x[0]) for x in walk(t, stat=False) if x[1] == 'file']):
            rf = os.path.realpath(f)
            if rf not in seen:
                seen.add(rf)
                n += os.path.getsize(rf)
    return n


def load_plan(path):
    """The plan.json at ``path`` (its directory or the file), every file it names checked by sha256."""
    p = os.path.join(path, PLAN) if os.path.isdir(path) else path
    with open(p) as f:
        plan = json.load(f)
    for k, v in plan['files'].items():
        if sha256_file(v['path']) != v['sha256']:
            raise refusal(f'the plan file {v["path"]} changed since the plan ({k}: sha256 differs)')
    plan['_path'] = p
    return plan


# ---- the promotion --------------------------------------------------------------------------------------------------
def apply_refusal(run, lay):
    """Why this run may not promote, or None: --out is paths.SUBLST_ROOT itself, and every production path the promotion
    writes is open to this run (CFG.run_writes_allowed)."""
    c = cfg()
    if os.path.realpath(run.out_root) != os.path.realpath(c.paths.SUBLST_ROOT):
        return f'--out {run.out_root} is not paths.SUBLST_ROOT ({c.paths.SUBLST_ROOT}): the promotion moves its cells in place'
    for p in (lay['P'], lay['QRUN'], lay['PREC'], lay['CAT'], lay['CATQ'], lay['NIGHTS']):
        if c.production_root_of(p) is not None and not c.run_writes_allowed(p):
            return (f'{p} is under the production root {c.production_root_of(p)} and this run\'s key ({c.allow_key!r}) '
                    f'does not open it (the key {ALLOW_KEY} enters paths.PRODUCTION_WRITES_ALLOWED after its check)')
    return None


def _repoint(link, new):
    """A symbolic link to ``new`` at a temporary name beside ``link``, then renamed over it (never changed in place)."""
    tmp = os.path.join(os.path.dirname(link), f'.{os.path.basename(link)}.switch.{os.getpid()}.tmp')
    if os.path.lexists(tmp):
        os.unlink(tmp)
    os.symlink(new, tmp)
    os.replace(tmp, link)


def clear_interrupted(Q):
    """The links a run stopped inside ONE link change left under a temporary name, cleared before the next run's census (every
    lease is held). Returns their number. Without this a leftover in a tree still to move refuses every later run ('new since
    the plan'), one in a moved tree refuses every audit ('quarantined without a manifest row'), and a .<name>.switch_link
    beside its finished copy gets a copy of its own.
      .<name>.switch.<pid>.tmp (_repoint): removed when it is a link to the target its row of manifest_links.csv records (the
        rows are written before the links change); any other stays, and refuses as before;
      .<name>.switch_link (_self_contain): the copy stands at <name>: removed; nothing stands there: renamed back."""
    n, made = 0, {}
    for r in read_csv(os.path.join(Q, 'manifest_links.csv')):
        d, b = os.path.split(r['link'])
        made.setdefault(d, set()).add((b, r['new_target']))
    for d, links in sorted(made.items()):
        for x in (sorted(os.listdir(d)) if os.path.isdir(d) else ()):
            m, p = re.fullmatch(r'\.(.+)\.switch\.[0-9]+\.tmp', x), os.path.join(d, x)
            if m and os.path.islink(p) and (m.group(1), os.readlink(p)) in links:
                os.unlink(p)
                n += 1
    for d in self_contained():
        for rel, kind, _st, _t in (walk(d, stat=False) if os.path.isdir(d) else ()):
            m = re.fullmatch(r'\.(.+)\.switch_link', os.path.basename(rel))
            if not m or kind != 'link':
                continue
            p = os.path.join(d, rel)
            place = os.path.join(os.path.dirname(p), m.group(1))
            if not os.path.lexists(place):
                os.rename(p, place)
            elif os.path.isdir(place) and not os.path.islink(place):
                os.unlink(p)
            else:
                continue
            n += 1
    return n


class Mover:
    """Where a path is now, after the moves done so far (the longest moved prefix)."""

    def __init__(self):
        self.done, self._new = [], {}

    def add(self, old, new):
        self.done.append((old, new))
        self._new.setdefault(old, new)

    def now(self, path):
        o = path
        while o not in self._new:
            if o == os.path.dirname(o):
                return path
            o = os.path.dirname(o)
        return self._new[o] + path[len(o):]


class LinkRows:
    """manifest_links.csv: read once at the start of a run, then kept in memory; every new row is appended to the file before its
    link changes. ``made``: {link: (its target before, its new target)}; ``have``: the census places (before every move) of
    the links that have a row, of 'absolutize' and of the fates that re-point."""

    def __init__(self, path, mover):
        self.path, self.made, self.have = path, {}, {'absolutize': set(), 'repoint': set()}
        back = Mover()
        for o, n in mover.done:
            back.add(n, o)
        for r in read_csv(path):
            self._hold(r, back.now(r['link']))

    def _hold(self, r, place):
        self.made[r['link']] = (r['stored_before'], r['new_target'])
        self.have['absolutize' if r['fate'] == 'absolutize' else 'repoint'].add(place)

    def add(self, rows, places):
        if rows:
            write_csv(self.path, LINK_COLS, rows, append=os.path.exists(self.path))
            for r, p in zip(rows, places):
                self._hold(r, p)


def apply_stage(args, run):
    """`promote`: see the module docstring (steps A-F)."""
    lay = layout()
    why = apply_refusal(run, lay)
    if why:
        raise refusal(why)
    if not getattr(args, 'promote_plan', None):
        raise refusal(f'--stages {STAGE_APPLY} needs --promote-plan <the directory of a promote-plan run>')
    plan = load_plan(args.promote_plan)
    if plan.get('run') != lay['run'] or plan.get('cells') != len(cells()):
        raise refusal(f'the plan {plan["_path"]} is of Run {plan.get("run")!r} with {plan.get("cells")} cells; this run is '
                      f'{lay["run"]!r} with {len(cells())}')
    workers = readers()
    with run.unit(f'{STAGE_APPLY}_sublst-{lay["arm"]}', tier='sublst', stage=STAGE_APPLY) as u:
        u.add_input(plan['_path'])
        leases, locks = LeaseSet(run, lay), Locks(lay)
        try:
            u.note(f'{leases.take()} cell lease(s) held')
            _apply(u, run, lay, plan, workers, leases, locks)
        finally:
            locks.release()
            leases.release()


class Locks:
    """The node's heavy-stage lock and the 10-minute items' lock, taken after the go file (the running backlog items need them
    until then) and kept to the end."""

    def __init__(self, lay):
        self.lay, self.heavy, self.night = lay, None, None

    def take(self):
        """Both, without waiting; a refusal leaves neither held. Returns the note."""
        from exopipe.phase3.lib.catalog import grouping_stage as GS
        from exopipe.phase3.lib.catalog import incremental_sublst as IS
        try:
            self.heavy = heavy_lock_nowait(os.path.join(os.path.dirname(self.lay['CAT']), 'sublst_heavy.lock'))
            lk = os.path.join(GS.sublst_dir(), IS.NIGHT_LOCK)
            if os.path.exists(lk):          # never created here (the grouping directory is not the promotion's to write)
                try:
                    self.night = GS._Lock(lk, 'the 10-minute switch\'s promotion', wait_s=0).__enter__()
                except GS.StageRefusal as e:
                    raise refusal(str(e)) from None
        except BaseException:
            self.release()
            raise
        return (f'heavy-stage lock {"held" if self.heavy else "absent"}; items\' lock '
                f'{"held" if self.night else "absent (no lock file)"}')

    def release(self):
        if self.night is not None:
            self.night.__exit__(None, None, None)
        if self.heavy is not None:
            self.heavy.close()
        self.heavy = self.night = None


# ---- the wait for the go file ---------------------------------------------------------------------------------------
def say(line):
    """One line of the wait in the run's log."""
    print(f'{utc()} {line}', flush=True)


def open_items():
    """['<job>: <state>'] of the per-hour chain's jobs (runner.CHAINS['epoch']) with an item that has not ended, a held job
    left out. A job whose files cannot be read counts as one."""
    from exopipe.phase3.core import runner
    out = []
    for j in runner.list_jobs(10 ** 6):
        try:
            if runner.load_job(j).get('chain') != 'epoch':
                continue
            state, _by = runner.job_state(j)
        except (OSError, SystemExit) as e:
            state = f'unreadable ({e})'
        if state not in ('finished', 'held'):
            out.append(f'{j}: {state}')
    return out


def counts_problem(path):
    """Why the counts' summary.json does not say that the removals gate passed, or None. The gate's own rule
    (served_removals.refusal and .answer): no loss without a rule, no page row labeled real, no unmatched approval."""
    try:
        with open(path) as f:
            c = json.load(f)
        got = {'losses without a rule': c['faults'], 'page rows labeled real': c['asks'],
               'approvals that match nothing': c['record']['unmatched_approvals']}
    except (OSError, ValueError, KeyError, TypeError) as e:
        return f'the counts\' summary {path} cannot be read as one ({type(e).__name__}: {e})'
    if not all(isinstance(v, list) for v in got.values()):
        return f'the counts\' summary {path} does not hold the gate\'s three lists'
    bad = [f'{len(v)} {k}' for k, v in got.items() if v]
    return f'the counts\' gate did not pass ({path}): {", ".join(bad)}' if bad else None


def go_problem(path, st, run_id, checked):
    """(the go file's content, None) or (None, why it does not count). ``st``: its lstat; ``checked``: the end of this run's
    full check (epoch seconds; Lustre keeps whole seconds)."""
    if not os.path.isfile(path) or os.path.islink(path):
        return None, f'{path} is not a file'
    if int(st.st_mtime) < int(checked):
        return None, (f'it was made {utc_of(st.st_mtime)}, before this run\'s full check ended ({utc_of(checked)}): an older go '
                      f'does not count')
    if st.st_mtime - checked > float(cfg().search_sublst.SWITCH_GO_MAX_H) * 3600:
        return None, f'it was made more than {cfg().search_sublst.SWITCH_GO_MAX_H} h after the full check ended ({utc_of(checked)})'
    try:
        with open(path) as f:
            go = json.load(f)
        rid, counts = go['run'], go['counts']
    except (OSError, ValueError, KeyError, TypeError) as e:
        return None, f'it cannot be read as {{"run": ..., "counts": ...}} ({type(e).__name__}: {e})'
    if rid != run_id:
        return None, f'it names the run {rid!r}; this run is {run_id!r}'
    if not isinstance(counts, str) or not os.path.isabs(counts):
        return None, f'its "counts" is no absolute path ({counts!r})'
    return dict(run=rid, counts=counts, made=utc_of(st.st_mtime)), None


def utc_of(t):
    return time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime(t))


def ready_problem(lay, go, leases, need):
    """Why the promotion may not start now although the go file is valid, or None. Asked after the go file: the STOP file,
    this node's legacy writers, the per-hour items, the leases, the counts' gate, the free space."""
    s = cfg().search_sublst
    if not os.path.exists(s.SWITCH_STOP_FILE):
        return f'the feeder\'s STOP file {s.SWITCH_STOP_FILE} does not exist'
    lw = legacy_writers()
    if lw:
        return f'{len(lw)} legacy writer(s) of the 10-minute cells run on this node: {lw[:3]}'
    it = open_items()
    if it:
        return f'{len(it)} per-hour item(s) have not ended: {it[:4]}'
    lost = leases.lost()
    if lost:
        raise refusal(f'{len(lost)} cell lease(s) of this run are gone ({lost[:3]}): a search may have written since the full '
                      f'check; start again')
    return counts_problem(go['counts']) or space_problem(lay, need)


def space_problem(lay, need):
    if not need:
        return None
    lim = float(cfg().search_sublst.SWITCH_MIN_FREE_TB)
    sv = os.statvfs(lay['NIGHTS'])
    free = sv.f_bavail * sv.f_frsize
    if free - need >= lim * 1e12:
        return None
    return (f'{lay["NIGHTS"]}: {free / 1e12:.3f} TB free; the night copies need {need / 1e12:.3f} TB and would leave less than '
            f'{lim} TB (search_sublst.SWITCH_MIN_FREE_TB)')


def wait_for_go(run, lay, checked, what, leases, locks, need):
    """Wait, nothing changed yet, until search_sublst.SWITCH_GO_FILE is a go for this run and everything the promotion requires
    holds; returns its content, the locks taken. A go file that does not count, or one that comes while something is
    missing, is refused in words in the log (GO REFUSED) and the wait goes on: a new file is needed. Refuses the run when
    SWITCH_GO_MAX_H hours have passed since the full check. One stat of the file per SWITCH_GO_POLL_S and the leases'
    heartbeats are all it asks of Lustre."""
    from exopipe.phase3.core.record import Refusal
    s = cfg().search_sublst
    path, end = s.SWITCH_GO_FILE, checked + float(s.SWITCH_GO_MAX_H) * 3600
    say(f'READY: the full check ended {utc_of(checked)}: {what}. Nothing is changed yet. Waiting until {utc_of(end)} for '
        f'{path} with {json.dumps(dict(run=run.run_id, counts="<the summary.json of the counts>"))}')
    judged, said = None, time.time()
    while True:
        try:
            st = os.lstat(path)
        except OSError:
            st = None
        now = None if st is None else (st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns)
        if now is not None and now != judged:
            judged = now
            go, why = go_problem(path, st, run.run_id, checked)
            why = why or ready_problem(lay, go, leases, need)
            if not why:
                try:
                    note = locks.take()
                    say(f'GO: {path}, made {go["made"]}, counts {go["counts"]}; {note}')
                    return dict(go, file=path, checked=utc_of(checked), counts_sha256=sha256_file(go['counts']))
                except Refusal as e:
                    why = str(e)
            say(f'GO REFUSED: {why}. Nothing is changed; the run still waits, for a NEW go file')
        if time.time() > end:
            raise refusal(f'no valid go file {path} within {s.SWITCH_GO_MAX_H} h after the full check ended ({utc_of(checked)}): '
                          f'nothing was changed; start again (the check is made again)')
        if time.time() - said >= s.SWITCH_GO_SAY_S:
            said = time.time()
            say(f'WAITING: for {path} naming {run.run_id}, until {utc_of(end)}; nothing is changed yet')
        time.sleep(s.SWITCH_GO_POLL_S)


def census_note(lay, gone, versions):
    """What the notes say of the page versions a census read, of the trees it did not list, and of what vanished meanwhile."""
    n, left = sum(versions.values()), [os.path.basename(p) for p in census_not_listed(lay)]
    return (f'; NOT listed under {cfg().paths.TRANSIENTS_ROOT}: {len(left)} tree(s) of other tiers: {", ".join(left)}' if left
            else '') + (f'; page versions: {n} by their manifests, {len(versions) - n} listed in full' if versions else '') + (
        f'; {len(gone)} director(ies) or link(s) outside the moved trees vanished while it was read, e.g. {gone[:5]}' if gone else '')


def _census_now(u, lay, Q, workers):
    """The census rows this run works on: the first census of the promotion with, in a resumed run, the links new since."""
    t0 = time.time()
    gone, versions = [], {}
    rows = census(lay, workers=workers, gone=gone, versions=versions)
    u.note(f'the census of links: {len(rows)} link(s) that matter ({time.time() - t0:.0f} s){census_note(lay, gone, versions)}')
    first = []
    if os.path.exists(os.path.join(Q, 'census_before.csv')):
        # a resumed run: the first census stands (its links found where the moves done so far left them); a link found
        # now that it does not hold, at its place before those moves, is added and must have a fate of its own
        first = read_csv(os.path.join(Q, 'census_before.csv'))
        old = {r['link'] for r in first}
        back = Mover()
        for o, n in done_moves(lay):
            back.add(n, o)
        rows = [r for r in rows if r['link'] not in old and back.now(r['link']) not in old]
    why = census_refusal(rows)
    if why:
        u.refuse(f'links new since the first census: {why}' if first else why)
    return first + rows


def _apply(u, run, lay, plan, workers, leases, locks):
    """The full check, the wait for the go file, everything asked again, then steps A-F (module docstring)."""
    Q = lay['QRUN']
    seen = {}
    t0 = time.time()
    _st, comp = checks(lay, plan_only=False, workers=workers, seen=seen)
    u.note(f'the research search is complete by its own ledgers ({len(seen)} input files read; {time.time() - t0:.0f} s)')
    for m in APPENDED:                      # leftovers of an earlier run of this promotion only
        whole_lines(os.path.join(Q, m))
    n = clear_interrupted(Q)
    if n:
        u.note(f'{n} link(s) under a temporary name, left by a run stopped inside one link change, cleared')
    rows = _census_now(u, lay, Q, workers)
    want = {}
    for k in ('before_P.csv', 'before_R.csv', 'before_cat.csv'):
        for r in read_csv(plan['files'][k]['path']):
            want.setdefault(r['root'], []).append(r)
    carry = {(root, r['rel']): r for root, rs in want.items() for r in rs}
    mover = Mover()
    for o, n in done_moves(lay):            # a resumed run: the links are where the earlier moves left them
        mover.add(o, n)
    links = LinkRows(os.path.join(Q, 'manifest_links.csv'), mover)
    # every tree still to move equals its before-manifest BEFORE the first change (its names are listed again at its move)
    t0 = time.time()
    st, _bad = cell_states(lay)
    pre = [('cat', o) for o, _n in cat_dirs(lay) if os.path.lexists(o)] \
        + [('P', os.path.join(lay['P'], c)) for c in cells() if st.get(c) == 'initial'] \
        + [('R', os.path.join(lay['R'], c)) for c in cells() if st.get(c) in ('initial', 'quarantined')]
    full = dict(zip([root for _t, root in pre],
                    in_parallel(lambda x: _checked_rows(x[0], x[1], want, carry, links), pre, workers)))
    what = (f'{len(pre)} tree(s) still to move, {sum(len(v) for v in full.values())} entries, equal their before-manifests; '
            f'{sum(r["how"] == "read" for v in full.values() for r in v)} file(s) read again ({time.time() - t0:.0f} s)')
    u.note(what)
    why = space_problem(lay, copy_need(rows))
    if why:
        u.refuse(why)
    # step B's digest of a night set aside, its files read now, not after the go (13 GB on /data07); there a file is read again
    # unless its inode, size, mtime and ctime are as here
    t0 = time.time()
    aside = {(d, r['rel']): r for d in _aside_unread(lay, Q) for r in tree_rows('night', d, workers=workers)}
    u.note(f'{len(aside)} entries of the night director(ies) to set aside read ({time.time() - t0:.0f} s)')
    checked = time.time()
    go = wait_for_go(run, lay, checked, what, leases, locks, copy_need(rows))
    u.meta['go'] = go
    u.note(f'the go file {go["file"]} of {go["made"]} names this run; counts {go["counts"]}; waited {time.time() - checked:.0f} s')
    # after the go: everything asked before the wait is asked again, then the first change
    t0 = time.time()
    now, comp = checks(lay, plan_only=False, workers=workers, seen=seen)
    if now != st:
        u.refuse(f'cells changed their state during the wait: {[c for c in cells() if now.get(c) != st.get(c)][:4]}')
    u.note(f'after the go: the STOP file, the cells\' states and the research search\'s completeness hold ({time.time() - t0:.0f} s)')
    rows = _census_now(u, lay, Q, workers)
    t0 = time.time()
    in_parallel(lambda x: _names_now(x[1], want, links), pre, workers)
    u.note(f'after the go: names, kinds and link targets of the {len(pre)} tree(s) still equal their before-manifests '
           f'({time.time() - t0:.0f} s)')
    need = copy_need(rows)
    why = space_problem(lay, need)
    if why:
        u.refuse(why)
    if not os.path.exists(os.path.join(Q, 'census_before.csv')):
        write_csv(os.path.join(Q, 'completeness.csv'), COMPLETE_COLS, comp)
        write_csv(os.path.join(Q, 'census_not_listed.csv'), ('tree',), [dict(tree=p) for p in census_not_listed(lay)])
        write_csv(os.path.join(Q, 'census_before.csv'), CENSUS_COLS, rows)      # last: with it a run counts as begun
    for step in (lambda: _self_contain(lay, rows, carry, Q),                       # A
                 lambda: _aside(lay, rows, mover, Q, links, workers, aside),              # B
                 lambda: _move_cat(lay, rows, mover, want, full, Q, links),        # C
                 lambda: _move_cells(lay, rows, mover, want, full, Q, links),      # D
                 lambda: _records(lay, Q)):                                        # E
        t0 = time.time()
        u.note(f'{step()} ({time.time() - t0:.0f} s)')
    n = _missing_rows(lay, want, Q)
    if n:
        u.note(f'{n} manifest row(s) of moves an earlier run made and did not record, added from the before-manifests')
    # F: the census again
    t0 = time.time()
    gone, versions = [], {}
    after = census(lay, extra_roots=[n for k, _o, n in moves(lay) if k in ('night', 'cat') and os.path.isdir(n)]
                   + [os.path.join(lay['Q'], c) for c in cells()], workers=workers, gone=gone, versions=versions)
    write_csv(os.path.join(Q, 'census_after.csv'), CENSUS_COLS, after)
    bad = census_after_problems(after, read_csv(os.path.join(Q, 'manifest_links.csv')))
    if bad:
        u.refuse(f'the census after the moves: {len(bad)} problem(s), e.g. {bad[:3]}')
    u.note(f'F: the census after the moves is clean, {len(after)} link(s) ({time.time() - t0:.0f} s){census_note(lay, gone, versions)}')
    summary = dict(finished=utc(), commit=getattr(run, 'commit', None), run=lay['run'], plan=plan['_path'],
                   plan_sha256=sha256_file(plan['_path']), layout=lay, cells=len(cells()),
                   reread=REREAD_OWED, go=go,
                   files={m: sha256_file(os.path.join(Q, m)) for m in MANIFESTS if os.path.exists(os.path.join(Q, m))})
    write_json(os.path.join(Q, SUMMARY), summary)
    u.meta['promotion'] = {k: v for k, v in summary.items() if k != 'layout'}
    sp = os.path.abspath(os.path.join(Q, SUMMARY))
    u.add_output(sp, 'switch_promotion', cells=len(cells()))        # the content test runs here (core/validate)
    with open(os.path.join(Q, TESTS), 'a') as f:                   # its results kept beside the manifests
        for t in u.tests:
            if t.get('path') == sp:
                f.write(json.dumps(dict(t, at=utc()), default=str) + '\n')


def census_after_problems(after, links):
    """The second census: no link outside a promoted cell resolves into it (old-generation trees into new cells), none
    into the research root's cells, and every re-pointed link resolves to an existing path."""
    bad = []
    for r in after:
        if r['into'].startswith('cell:') and r['own'] != r['into']:
            bad.append(f'{r["link"]} -> {r["resolved"]}: an old-generation link into a promoted cell')
        elif r['into'].startswith('cell:') and r['fate'] != 'inside':
            bad.append(f'{r["link"]} -> {r["resolved"]}: an absolute link inside a promoted cell')
        elif r['into'].startswith('rcell:'):
            bad.append(f'{r["link"]} -> {r["resolved"]}: a link into the research root')
    for r in links:
        if os.path.islink(r['link']) and not os.path.exists(r['link']):
            bad.append(f'{r["link"]} -> {os.readlink(r["link"])}: a re-pointed link that resolves to nothing')
    return bad


def _done(man, col):
    return {r[col] for r in read_csv(man)}


def _self_contain(lay, rows, carry, Q):
    """Step A: each 'copy' link replaced by a verified copy of its target; one row per link in manifest_nightcopy.csv."""
    from exopipe.phase3.core import placement
    man = os.path.join(Q, 'manifest_nightcopy.csv')
    done = _done(man, 'link')
    first = {}                  # realpath of a source file -> (the path of its first copy, md5)
    nl = 0
    for r in sorted((r for r in rows if r['fate'] == 'copy'), key=lambda r: r['link']):
        link = r['link']
        if link in done:
            continue
        placed_before = not os.path.islink(link)        # by a run stopped before this row: read back, never copied again
        if placed_before and not os.path.exists(link):
            raise refusal(f'the census link {link} is gone and no copy stands in its place')
        cell = r['into'].split(':', 1)[1]
        rcell = os.path.realpath(cell)
        src = r['resolved']
        isdir = os.path.isdir(src)
        ents = walk(src, stat=False) if isdir else [('', 'file', None, '')]
        files = [(os.path.join(src, e[0]) if e[0] else src, e[0]) for e in ents if e[1] == 'file']
        for f, _rel in files:
            w = carry.get((cell, os.path.relpath(os.path.realpath(f), rcell)))
            if w is None or not w.get('md5'):
                raise refusal(f'{f}: no before-manifest row under {cell}; the copy could not be proven equal')
        tmp = link if placed_before else os.path.join(os.path.dirname(link), f'.{os.path.basename(link)}.switch_copy')
        if placed_before:
            if isdir and walk(link, stat=False) != ents:
                raise refusal(f'{link} is no link any more and does not hold the entries of {src}')
        elif os.path.lexists(tmp):
            raise refusal(f'{tmp} exists: an interrupted copy; remove it after checking, then resume')
        digest, nbytes, how = hashlib.md5(), 0, set()
        if isdir and not placed_before:
            placement.make_dirs(tmp)
            for rel, kind, _s, tgt in ents:
                if kind == 'dir':
                    placement.make_dirs(os.path.join(tmp, rel))
                elif kind == 'link':
                    os.symlink(tgt, os.path.join(tmp, rel))
        placed = []
        for f, rel in sorted(files, key=lambda x: x[1]):
            dst = os.path.join(tmp, rel) if isdir else tmp
            rf = os.path.realpath(f)
            w = carry[(cell, os.path.relpath(rf, rcell))]
            if placed_before:
                m = md5_file(dst)[0]
                how.add('read back')
            elif rf in first:
                os.link(first[rf][0], dst)
                m = first[rf][1]
                how.add('hard-linked')
            else:
                m = placement.copy_verified(f, dst, times=True)
                how.add('copied')
            if m != w['md5']:
                raise refusal(f'{f}: the copy has md5 {m}, the before-manifest {w["md5"]}; {tmp} left for '
                              f'inspection')
            placed.append((rf, os.path.join(link, rel) if isdir else link, m))
            digest.update(f'{rel}\t{m}\n'.encode())
            nbytes += os.path.getsize(dst)
        if placed_before:
            pass
        elif isdir:          # the link renamed aside, the copy into its place, the aside link removed
            aside = os.path.join(os.path.dirname(link), f'.{os.path.basename(link)}.switch_link')
            os.rename(link, aside)
            os.rename(tmp, link)
            os.unlink(aside)
        else:
            os.replace(tmp, link)
        for rf, path, m in placed:
            first.setdefault(rf, (path, m))
        write_csv(man, COPY_COLS, [dict(link=link, old_target=r['stored'], md5=digest.hexdigest() if isdir else m,
                                        bytes=nbytes, files=len(files), how='+'.join(sorted(how)))],
                  append=os.path.exists(man))
        nl += 1
    prod = [os.path.realpath(os.path.join(lay['P'], c)) for c in cells()]
    for d in self_contained():
        if not os.path.isdir(d):
            continue
        left = [x for x in walk(d, stat=False) if x[1] == 'link' and any(
            _under(os.path.realpath(os.path.join(d, x[0])), p) for p in prod)]
        if left:
            raise refusal(f'{len(left)} link(s) under {d} still resolve into a production cell after the copy: '
                          f'{[x[0] for x in left[:2]]}')
    return f'A: {nl} link(s) of the self-contained nights replaced by verified copies'


def _change_links(new, change, links):
    """Links changed: their rows first (``new``: [(row, census place)]), then the links, so a run stopped in between leaves no
    changed link without a row; the next run changes what is left."""
    links.add([r for r, _p in new], [p for _r, p in new])
    for cur, target in change:
        _repoint(cur, target)
    return len(change)


def _absolutize(rows, tree_old, mover, links):
    """The relative links inside ``tree_old`` that resolve outside it, re-pointed to their resolved target (absolute)
    before the tree moves."""
    out, change = [], []
    for r in rows:
        if 'absolutize' not in r['fate'] or not r['own'] or r['own'].split(':', 1)[1] != tree_old:
            continue
        cur = mover.now(r['link'])
        if os.path.islink(cur) and not os.path.isabs(os.readlink(cur)):
            if r['link'] not in links.have['absolutize']:
                out.append((dict(link=cur, stored_before=r['stored'], resolved_before=r['resolved'],
                                 new_target=r['resolved'], fate='absolutize', into=r['into']), r['link']))
            change.append((cur, r['resolved']))
    return _change_links(out, change, links)


def _prefix_of(resolved, tree_old):
    for cand in (tree_old, os.path.realpath(tree_old)):
        if _under(resolved, cand):
            return cand
    raise refusal(f'{resolved} is not under {tree_old}')


def _repoint_into(rows, tree_old, tree_new, mover, links):
    """Every census link into ``tree_old`` whose fate holds 'repoint', re-pointed to the same place under ``tree_new``
    (the link itself found where the moves so far left it)."""
    out, change = [], []
    for r in rows:
        if 'repoint' not in r['fate'] or not r['into'] or r['into'].split(':', 1)[1] != tree_old:
            continue
        cur = mover.now(r['link'])
        new = tree_new + r['resolved'][len(_prefix_of(r['resolved'], tree_old)):]
        if not os.path.islink(cur):
            raise refusal(f'{cur}: the census link {r["link"]} is gone; it cannot be re-pointed to {new}')
        if r['link'] not in links.have['repoint']:
            out.append((dict(link=cur, stored_before=r['stored'], resolved_before=r['resolved'], new_target=new,
                             fate=r['fate'], into=r['into']), r['link']))
        if os.readlink(cur) != new:
            change.append((cur, new))
    return _change_links(out, change, links)


def _move_tree(old, new, what, rows_now, man, reason, cell=''):
    """Rename ``old`` to ``new`` (one file system); its rows (before the move) go to ``man``."""
    from exopipe.phase3.core import placement
    if os.path.lexists(new):
        raise refusal(f'{new} exists: {what} {old} cannot be moved there')
    placement.make_dirs(os.path.dirname(new))
    os.rename(old, new)
    _tree_moved(old, new, man, reason, cell, rows_now)


def _tree_moved(old, new, man, reason, cell, rows):
    write_csv(man, CELL_COLS, [dict(cell=cell or os.path.basename(old), path_before=os.path.join(old, r['rel']),
                                    path_after=os.path.join(new, r['rel']), md5=r['md5'] or r['target'],
                                    bytes=r['bytes'], reason=reason, how=r['how'] or r['kind']) for r in rows],
              append=os.path.exists(man))


def _missing_rows(lay, want, Q):
    """The manifest rows of a tree that moved in a run stopped before its rows were written: added from its before-manifest
    (the tree equalled it when it moved), so the audit reads those files back too. Returns the number added."""
    cat = [(o, n, WHY_CAT, '') for o, n in cat_dirs(lay)]
    cell = [(os.path.join(lay['P'], c), os.path.join(lay['Q'], c), WHY_QUARANTINED, c) for c in cells()] \
        + [(os.path.join(lay['R'], c), os.path.join(lay['P'], c), WHY_PROMOTED, c) for c in cells()]
    added = 0
    for name, trees in (('manifest_catalog.csv', cat), ('manifest_cells.csv', cell)):
        man = os.path.join(Q, name)
        have = _done(man, 'path_before')
        for old, new, reason, c in trees:
            rows = [r for r in want.get(old, []) if os.path.join(old, r['rel']) not in have]
            if rows:
                _tree_moved(old, new, man, reason, c, rows)
                added += len(rows)
    return added


def _as_planned(root, now, made):
    """``now`` with the target each link had before this promotion changed it (``made``, LinkRows: re-pointed because its target
    moved first, or made absolute before the tree moved), to compare with the before-manifest."""
    out = []
    for r in now:
        old, new = made.get(os.path.join(root, r['rel']), (None, None)) if r['kind'] == 'link' else (None, None)
        out.append(dict(r, target=old) if new is not None and r['target'] == new else r)
    return out


def _checked_rows(tree, root, want, carry, links):
    """The full check of one tree: its rows now (names, kinds, inodes, sizes and times listed; an md5 carried only where the four
    are unchanged, else the file is read), refused unless equal to its before-manifest."""
    now = tree_rows(tree, root, carry=carry)
    diff = same_tree(_as_planned(root, now, links.made), want.get(root, []))
    if diff:
        raise refusal(f'{root} differs from its before-manifest ({len(diff)} entries, e.g. {diff[:3]}): make the plan '
                      f'again (--promote-plan <this plan> carries the unchanged md5s)')
    return now


def _names_now(root, want, links):
    """The entries of ``root`` as listed now, by name only; refused unless names, kinds and link targets equal the before-manifest."""
    now = [dict(rel=rel, kind=kind, target=tgt) for rel, kind, _st, tgt in walk(root, stat=False)]
    diff = same_tree(_as_planned(root, now, links.made), want.get(root, []), fields=('kind', 'target'))
    if diff:
        raise refusal(f'{root} changed between this run\'s full check and its move ({len(diff)} entries, e.g. {diff[:3]}): it is '
                      f'not moved')
    return now


def _rows_at_move(root, full, want, links):
    """The rows of ``root`` for the manifest, at its move: those of this run's full check (``full``), each link with its target as
    it is now. Names, kinds and link targets are listed again, no stat, and must equal the before-manifest: every cell lease
    is held from before the full check, the feeder's STOP file is set and no legacy writer runs, and `promote-audit` reads
    the contents after the move."""
    if root not in full:
        raise refusal(f'{root} was not in this run\'s full check: it is not moved')
    now = _names_now(root, want, links)
    target = {r['rel']: r['target'] for r in now}
    return [dict(r, target=target[r['rel']]) for r in full.pop(root)]


def _rows_then_absolutized(root, rows, mover, links, want, full):
    """_rows_at_move of ``root``, then its escaping relative links made absolute (_absolutize); the rows returned carry each
    link's target as it is when the tree moves."""
    now = _rows_at_move(root, full, want, links)
    if _absolutize(rows, root, mover, links):
        for r in now:
            if r['kind'] == 'link':
                r['target'] = os.readlink(os.path.join(root, r['rel']))
    return now


def _aside_unread(lay, Q):
    """The night directories of step B, each where it is now, that manifest_nights_aside.csv does not hold yet."""
    done = _done(os.path.join(Q, 'manifest_nights_aside.csv'), 'path_before')
    return [d for d in ((o if os.path.lexists(o) else new) for o, new in aside_dirs(lay) if o not in done) if os.path.isdir(d)]


def _aside(lay, rows, mover, Q, links, workers, carry=None):
    """Step B: the night directories of search_sublst.SWITCH_NIGHTS_ASIDE renamed under sublst_nights/_superseded. ``carry``:
    their rows of this run's full check (tree_rows)."""
    from exopipe.phase3.core import placement
    from exopipe.phase3.lib.catalog import grouping_stage as GS
    man = os.path.join(Q, 'manifest_nights_aside.csv')
    n = 0
    listed = set()
    gdir = GS.sublst_dir()
    if os.path.isdir(gdir):
        for S in STOKES:
            try:
                listed |= {os.path.realpath(D) for _L, D in GS.recorded_inputs(gdir, S)[1]}
            except GS.StageRefusal as e:
                raise refusal(f'the present grouping record cannot be read ({e}): a night directory is set aside only '
                              f'when the grouping is known not to list it') from None
    for o, new in aside_dirs(lay):
        moved = not os.path.lexists(o)          # by an earlier run, stopped before or after its row and its links
        if moved and not os.path.isdir(new):
            raise refusal(f'the night directory {o} to set aside is absent and not at {new}')
        if not moved:
            if os.path.realpath(o) in listed:
                raise refusal(f'the night directory {o} is an input of the present grouping record; setting it aside would '
                              f'make the regroup refuse (its condition 3)')
            _absolutize(rows, o, mover, links)
            if os.path.lexists(new):
                raise refusal(f'{new} exists: {o} cannot be set aside there')
        if o not in _done(man, 'path_before'):
            nf, nb, dg = dir_digest(tree_rows('night', new if moved else o, carry=carry, workers=workers))
            if not moved:
                placement.make_dirs(os.path.dirname(new))
                os.rename(o, new)
            write_csv(man, ASIDE_COLS, [dict(path_before=o, path_after=new, files=nf, bytes=nb, digest=dg)],
                      append=os.path.exists(man))
        mover.add(o, new)
        _repoint_into(rows, o, new, mover, links)
        n += not moved
    return f'B: {n} night director(ies) set aside'


def _move_cat(lay, rows, mover, want, full, Q, links):
    """Step C: the catalogue generation of the nine LSTs renamed into search_sublst.SWITCH_CAT_QUARANTINE/<Run>."""
    man = os.path.join(Q, 'manifest_catalog.csv')
    n = 0
    for o, new in cat_dirs(lay):
        if os.path.lexists(o):
            now = _rows_then_absolutized(o, rows, mover, links, want, full)
            _move_tree(o, new, 'the catalogue directory', now, man, WHY_CAT)
            n += 1
        mover.add(o, new)
        _repoint_into(rows, o, new, mover, links)
    return f'C: {n} catalogue director(ies) moved into {lay["CATQ"]}'


def _move_cells(lay, rows, mover, want, full, Q, links):
    """Step D: per cell, the production cell into the quarantine, its links re-pointed, the research cell into place."""
    man = os.path.join(Q, 'manifest_cells.csv')
    st, bad = cell_states(lay)
    if bad:
        raise refusal(f'{len(bad)} cell(s) are in no state of the promotion: {bad[:3]}')
    nq = npr = 0
    for c in cells():
        p, q, r = (os.path.join(lay[k], c) for k in ('P', 'Q', 'R'))
        if st[c] == 'initial':
            now = _rows_then_absolutized(p, rows, mover, links, want, full)
            _move_tree(p, q, 'the production cell', now, man, WHY_QUARANTINED, cell=c)
            st[c] = 'quarantined'
            nq += 1
        mover.add(p, q)
        _repoint_into(rows, p, q, mover, links)
        if st[c] == 'quarantined':
            now = _rows_at_move(r, full, want, links)
            _move_tree(r, p, 'the research cell', now, man, WHY_PROMOTED, cell=c)
            st[c] = 'promoted'
            npr += 1
    return f'D: {nq} production cell(s) quarantined, {npr} research cell(s) promoted'


def _records(lay, Q):
    """Step E: the production records of the 324 units moved into the quarantine; the research records copied in with their
    modification times; sha256 of both sides."""
    from exopipe.phase3.core import placement
    man = os.path.join(Q, 'manifest_records.csv')
    done = _done(man, 'path_before')
    out = []
    names = set(cells())
    pat = re.compile(rf'sublst-{re.escape(lay["arm"])}_(\d\dh_[A-Za-z0-9]+_[IV])(_\d{{4}}-\d\d-\d\d)?\.json')

    def quarantined(f, src, dst):
        st = os.stat(dst)
        row = dict(record=f, path_before=src, path_after=dst, sha256=sha256_file(dst), bytes=st.st_size,
                   mtime_ns=st.st_mtime_ns, reason='quarantined: a per-hour record of a cell the switch replaced')
        write_csv(man, RECORD_COLS, [row], append=os.path.exists(man))
        out.append(row)
    for f in sorted(os.listdir(lay['QREC'])) if os.path.isdir(lay['QREC']) else []:
        src = os.path.join(lay['PREC'], f)
        if src not in done and not os.path.lexists(src):        # moved by a run stopped before this row
            quarantined(f, src, os.path.join(lay['QREC'], f))
    for f in sorted(os.listdir(lay['PREC'])) if os.path.isdir(lay['PREC']) else []:
        m = pat.fullmatch(f)
        if not m or m.group(1) not in names:
            continue
        src, dst = os.path.join(lay['PREC'], f), os.path.join(lay['QREC'], f)
        if src in done:
            continue
        if m.group(2) is None:      # a full record of a switched cell in production: never moved silently
            rsrc = os.path.join(lay['RREC'], f)
            if os.path.exists(rsrc) and sha256_file(rsrc) == sha256_file(src):
                continue           # the research record copied by a run that stopped before its manifest row
            raise refusal(f'{src}: a full record of a switched cell in production; no rule moves it')
        sh = sha256_file(src)
        placement.make_dirs(lay['QREC'])
        if os.path.lexists(dst):
            raise refusal(f'{dst} exists: the record {src} cannot be moved there')
        os.rename(src, dst)
        if sha256_file(dst) != sh:
            raise refusal(f'{dst}: sha256 differs from {src} before the move')
        quarantined(f, src, dst)
    for c in cells():
        f = f'sublst-{lay["arm"]}_{c}.json'
        src, dst = os.path.join(lay['RREC'], f), os.path.join(lay['PREC'], f)
        if src in done:
            continue
        sh = sha256_file(src)
        if os.path.lexists(dst):
            if sha256_file(dst) != sh:
                raise refusal(f'{dst} exists and differs from the research record {src}')
        else:
            placement.copy(src, dst, times=True)
        s0, s1 = os.stat(src), os.stat(dst)
        if sha256_file(dst) != sh or sha256_file(src) != sh or s1.st_mtime_ns != s0.st_mtime_ns:
            raise refusal(f'the copy {dst} of {src} differs (sha256 or modification time)')
        row = dict(record=f, path_before=src, path_after=dst, sha256=sh, bytes=s1.st_size, mtime_ns=s1.st_mtime_ns,
                   reason='copied: the research record of a promoted cell (published.dir not respelled)')
        write_csv(man, RECORD_COLS, [row], append=os.path.exists(man))
        out.append(row)
    return (f'E: {sum(r["reason"].startswith("quarantined") for r in out)} record(s) quarantined, '
            f'{sum(r["reason"].startswith("copied") for r in out)} copied')


# ---- the audit of the quarantine ------------------------------------------------------------------------------------
def audit_stage(args, run):
    """`promote-audit`: every promoted, quarantined and catalogue file and every night copy read again against the md5 the
    promotion recorded before it moved them. The tables go under --out: audit.json, reread.csv (one row per tree)."""
    lay = layout()
    out = os.path.realpath(run.out_root)
    if cfg().production_root_of(out) is not None:
        raise refusal(f'--out {run.out_root}: the audit writes only under a scratch directory')
    workers = readers()
    with run.unit(f'{STAGE_AUDIT}_sublst-{lay["arm"]}', tier='sublst', stage=STAGE_AUDIT) as u:
        summ = os.path.join(lay['QRUN'], SUMMARY)
        if not os.path.exists(summ):
            u.refuse(f'no promotion summary {summ}: nothing to audit')
        u.add_input(summ)
        sha = sha256_file(summ)
        with open(summ) as f:
            promotion = json.load(f)
        off = [m for m, h in sorted(promotion['files'].items())
               if not os.path.exists(os.path.join(lay['QRUN'], m)) or sha256_file(os.path.join(lay['QRUN'], m)) != h]
        if off:
            u.refuse(f'{off}: gone or changed since the promotion wrote {summ}: no recorded md5 to audit against')
        t0 = time.time()
        res, trees = audit_rows(lay, workers)
        res.update(promotion=summ, promotion_sha256=sha, promotion_finished=promotion['finished'], cells=promotion['cells'])
        write_csv(os.path.join(out, 'reread.csv'), REREAD_COLS, trees)
        write_json(os.path.join(out, AUDIT), res)
        u.note(f'{len(trees)} trees, {res["files"]} files, {res["bytes"]} bytes and {res["night_copies"]} night copies read '
               f'again ({time.time() - t0:.0f} s)')
        u.meta['promote_audit'] = {k: v for k, v in res.items() if k != 'bad'}
        u.add_output(os.path.join(out, AUDIT), 'switch_promotion_audit')


def _audit_tree(tree):
    """(REREAD_COLS row, [problems]) of one moved tree ``(side, cell, root, manifest rows)``: every file read and compared with its
    recorded md5 and size; every other entry present, of its kind; an entry without a manifest row is a problem. The target
    of a link is compared in a promoted cell only (one in the quarantine may have been re-pointed after its tree moved)."""
    side, cell, root, rows = tree
    now = {rel: (kind, tgt) for rel, kind, _st, tgt in (walk(root, stat=False) if os.path.isdir(root) else ())}
    bad, files, nbytes = [], 0, 0
    for r in rows:
        p = r['path_after']
        kind, tgt = now.pop(os.path.relpath(p, root), (None, ''))
        want = r['how'] if r['how'] in ('dir', 'other', 'link') else 'file'
        if kind is None:
            bad.append(f'{p}: missing')
        elif kind != want:
            bad.append(f'{p}: a {kind}, recorded as a {want}' if want != 'link' else f'{p}: no longer a link')
        elif want == 'link' and side == 'promoted' and tgt != r['md5']:
            bad.append(f'{p}: a link to {tgt}, recorded {r["md5"]}')
        elif want == 'file':
            try:
                m, n = md5_file(p)
            except OSError as e:
                bad.append(f'{p}: {e}')
                continue
            files, nbytes = files + 1, nbytes + n
            if (m, str(n)) != (r['md5'], str(r['bytes'])):
                bad.append(f'{p}: md5 {m}, {n} bytes; recorded {r["md5"]}, {r["bytes"]} bytes')
    bad += [f'{os.path.join(root, rel)}: {side} without a manifest row' for rel in sorted(now)]
    return dict(side=side, cell=cell, files=files, bytes=nbytes, links=sum(r['how'] == 'link' for r in rows),
                mismatches=len(bad), first=bad[0] if bad else ''), bad


def audit_rows(lay, workers):
    """(the audit's summary, [REREAD_COLS row per tree]): the promoted cells, the quarantined cells, the catalogue directories,
    then the night copies; ``workers`` trees or copies at a time."""
    Q = lay['QRUN']
    per = {}
    for m in ('manifest_cells.csv', 'manifest_catalog.csv'):
        for r in read_csv(os.path.join(Q, m)):
            per.setdefault((r['reason'].split(':')[0], r['cell']), []).append(r)
    trees = [('promoted', c, os.path.join(lay['P'], c)) for c in cells()] \
        + [('quarantined', c, os.path.join(lay['Q'], c)) for c in cells()] \
        + [('quarantined', os.path.basename(n), n) for _o, n in cat_dirs(lay)]
    trees = [(side, c, root, per.pop((side, c), [])) for side, c, root in trees]
    done = in_parallel(_audit_tree, trees, workers)
    bad = [b for _r, no in done for b in no] + [f'{k}: manifest rows of no tree of the switch' for k in sorted(per)]
    copies = read_csv(os.path.join(Q, 'manifest_nightcopy.csv'))
    mover = Mover()
    for a in read_csv(os.path.join(Q, 'manifest_nights_aside.csv')):
        mover.add(a['path_before'], a['path_after'])

    def copy_one(r):
        p = mover.now(r['link'])
        if os.path.islink(p) or not os.path.exists(p):
            return f'{p}: not a copy'
        if os.path.isfile(p):
            m, n = md5_file(p)
            return None if (m, str(n)) == (r['md5'], str(r['bytes'])) else f'{p}: md5 {m}, recorded {r["md5"]}'
        h, n = hashlib.md5(), 0
        for rel, kind, _st, _t in walk(p, stat=False):
            if kind == 'file':
                m, b = md5_file(os.path.join(p, rel))
                h.update(f'{rel}\t{m}\n'.encode())
                n += b
        return None if (h.hexdigest(), str(n)) == (r['md5'], str(r['bytes'])) else f'{p}: digest differs'
    bad += [b for b in in_parallel(copy_one, copies, workers) if b]
    rows = [r for r, _no in done]
    return dict(finished=utc(), rows=sum(len(t[3]) for t in trees), files=sum(r['files'] for r in rows),
                bytes=sum(r['bytes'] for r in rows), promoted_cells=sum(bool(t[3]) for t in trees if t[0] == 'promoted'),
                promoted_files=sum(r['files'] for r in rows if r['side'] == 'promoted'), night_copies=len(copies),
                bad=bad[:50], n_bad=len(bad)), rows


# ---- dispatch -------------------------------------------------------------------------------------------------------
def run_stage(stage, args, run):
    if getattr(args, 'sublst_arm', None) not in (None, cfg().search_sublst.ARM):
        raise refusal(f'--sublst-arm {args.sublst_arm}: the switch promotes search_sublst.ARM '
                      f'({cfg().search_sublst.ARM}) only')
    return {STAGE_PLAN: plan_stage, STAGE_APPLY: apply_stage, STAGE_AUDIT: audit_stage}[stage](args, run)
