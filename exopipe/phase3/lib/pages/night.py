"""The pages of a night (design 2.3a of plan/PER_HOUR_GAP_DESIGNS_20261111.md, stage 3): a sub-LST page run made from an LST
hour's catalog VIEW of a night pass, in which only the blocks that changed are rendered.

Two parts, both used by lib/pages/tier_sublst.py; nothing here runs a production module.

THE STAGED CATALOG DIRECTORY (stage_catalog): what production's sublst_pages_prep.py reads as "the hour's catalog directory",
as a directory of links: the view root's tables and catalogs (lib/catalog/delta_build.view_root: detection table, image
table, selected rows, window-tie table, catalogs, localizations) and, from the hour's all-nights catalog directory, the
records a night pass does not write again (pages_sublst.NIGHT_ALL_NIGHTS_FILES: the rejected-source record, the frame
times of the served detections, the page filter file, the conformance read's record and log). The detections of the nights
appended since the all-nights build have no rows in those records until the next all-nights build.

THE BLOCKS (plan, reduced, rename, link_blocks, test, the record): build_tenmin_pages.py writes one image per selection
row, <run>/candidates/<Stokes>/<page id>/rank<5 digits>_<LST>_<night>_bin<k>_<band>.png; the rank (the row's place in its
selection by falling |S/N|) is in the file name only. What a block shows depends on: its selection row (every column), the
frames of its window (the search's residual images, the leave-one-out window Master), the set's E_params.json, the
detection's window-tie row and reference-tie row, the predicted-V products and the parent catalog the run links to, the
cross-match samples, and the code. A block of an EARLIER page run of the hour is carried (a hard link under the new rank's
name) when that run can vouch for all of them:
  its record (page_blocks.json) is complete and names the same code (code_digest: the frozen tree's files with the tree's
  own root normalized, so two trees frozen from one code agree), the same cross-match samples and the same search root;
  it names, for the set, the same all-nights catalog build (frozen_id: the earlier nights' detections, and with them their
  frames, are the ones the earlier run rendered);
  the set's E_params.json is byte-identical, both runs link to the same parent catalog directory and, for the block's
  (LST, band), to the same predicted-V directory, and both hold a reference-tie table or neither does;
  the block's selection row, window-tie row and reference-tie row are equal, and the earlier run holds the image;
  the files of the block's frame (frame_ids: the searched residual images of both Stokes, the predicted-V images of the
  frame, the parent catalog of the band, and the run's leave-one-out window Masters) have the names, sizes and
  modification times the earlier run recorded before it rendered.
The leave-one-out window Masters of the earlier run are carried on the same terms (link_masters: the window stack and the
leave-one-out residual a Master is made from are the files the earlier run recorded).
Every other row is rendered, from a REDUCED selection file (those rows: the full file's lines, in its order), and the
images are then renamed to the rank each row has in the full selection (rename). A set whose earlier run cannot vouch is
rendered whole from the full selection file, as an all-nights page run is.

The ranking rule and the image name are production's (build_tenmin_pages.py:329-340, :387, :422-425), mirrored in ranked()
and block_rel(); test() holds every page run to them (an image the mirror does not expect fails it).
"""
import csv
import errno
import glob
import hashlib
import json
import math
import os
import re
import shutil
from concurrent.futures import ThreadPoolExecutor

from exopipe.phase3.core import placement

RECORD = 'page_blocks.json'                    # in a page run: what its blocks were rendered from (written once test() passed)
VERSION = 1
ROW_KEY = ('cand_id', 'member_cand_id')        # (page id, member detection) of a selection row
SELECTION = os.path.join('source_catalogs', 'tenmin_selection_{K}.csv')
REDUCED_DIR = os.path.join('source_catalogs', '_night')     # the reduced selection files (same base names: the renderer
                                                            # reads its set from the name)
VIEW_ROOT_RECORD = 'hour_view.json'            # lib/catalog/delta_build.ROOT_RECORD
VIEW_RECORD = 'catalog_view.json'              # lib/catalog/delta_build.VIEW_RECORD
FROZEN_RECORD = 'builder_frozen.json'          # lib/catalog/delta_build.FROZEN_RECORD
PERTIE = os.path.join('pertie', 'pertie_detections.csv')
LIVE_ROOT = '/lustre/gh/main'                  # the live code root a frozen tree's rewrites point away from
CODE_ROOTS = ('clv15/', 'exopipe/', 'exopipe_ops/')     # the manifest's code files (the tree's own bookkeeping names its path)
STAT_THREADS_MAX = 8                           # stat_all's pool at most (pages_sublst.FRAME_STAT_THREADS above REFUSES)


class NightRefusal(Exception):
    """A night's page run that must not be made (its message ends with REFUSING)."""


def _sha1(path):
    h = hashlib.sha1()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def _json(path):
    with open(path) as f:
        return json.load(f)


# ---- the staged catalog directory --------------------------------------------------------------------------------------
CONFORM_LOG_LINE = 'conform: window-tie table read: '      # sublst_pages_prep.py:66 (the checksum line it requires)


def stage_catalog(staging, view_root, files, conform=()):
    """Make ``staging`` (removed first when it exists: this stage's own directory) = the catalog directory
    sublst_pages_prep.py is to read, as links: every table and catalog of the complete view root ``view_root``; from the
    all-nights catalog directory its record names, the files ``files`` and every selected_*.csv and pertie/ entry the view
    root does not hold, except its conformance read: the files ``conform`` (the read of the view's merged window-tie table and
    the log holding its checksum line) come from the view root only, and a view root without any of them REFUSES. Returns
    dict(all_nights=<directory>, view=[names], carried=[names], absent=[names of ``files`` the all-nights directory does not
    hold])."""
    view_root = os.path.abspath(view_root)
    recp = os.path.join(view_root, VIEW_ROOT_RECORD)
    if not os.path.exists(recp):
        raise NightRefusal(f'{view_root} holds no {VIEW_ROOT_RECORD}: not a view root of a night pass - REFUSING')
    rec = _json(recp)
    if rec.get('complete') is not True:
        raise NightRefusal(f'{view_root}: the view root is not complete (its localizations are not in) - REFUSING')
    all_nights = rec.get('all_nights')
    if not all_nights:
        raise NightRefusal(f'{view_root}: its {VIEW_ROOT_RECORD} names no all-nights catalog directory - REFUSING')
    if not os.path.isdir(all_nights):
        raise NightRefusal(f'{view_root} stands on the all-nights catalog directory {all_nights}, which is gone - REFUSING')
    pt = os.path.join(view_root, PERTIE)
    if not os.path.exists(pt):
        raise NightRefusal(f'{view_root} holds no window-tie table ({PERTIE}) - REFUSING')
    nocf = [n for n in conform if not os.path.isfile(os.path.join(view_root, n))]
    logs = [n for n in conform if n.endswith('.log') and n not in nocf]
    if not nocf and any(CONFORM_LOG_LINE not in open(os.path.join(view_root, n)).read() for n in logs):
        nocf = [f'the checksum line ({CONFORM_LOG_LINE.strip()} ...) in {logs}']
    if nocf:
        raise NightRefusal(f'{view_root} holds no conformance read of its merged window-tie table (missing: {nocf}; '
                           f'DECISION-20261114-PR50-VIEW-ROOT-RECORDS-ITS-OWN-CONFORMANCE-READ: the all-nights read never '
                           f'stands for it) - REFUSING')
    if os.path.lexists(staging):
        shutil.rmtree(staging)
    os.makedirs(os.path.join(staging, 'pertie'))
    out = dict(all_nights=all_nights, view=[], carried=[], absent=[])
    for n in sorted(os.listdir(view_root)):
        if n == 'pertie' or n == VIEW_ROOT_RECORD or n.startswith('_') or n.endswith('.log'):
            continue                                  # the record, the view stage's side directories and logs
        os.symlink(os.path.join(view_root, n), os.path.join(staging, n))
        out['view'].append(n)
    os.symlink(pt, os.path.join(staging, PERTIE))
    out['view'].append(PERTIE)
    for n in conform:                                 # the view's own conformance read (checked above)
        if not os.path.lexists(os.path.join(staging, n)):
            os.makedirs(os.path.dirname(os.path.join(staging, n)), exist_ok=True)
            os.symlink(os.path.join(view_root, n), os.path.join(staging, n))
            out['view'].append(n)
    cf_dirs = {n.split('/')[1] for n in conform if n.startswith('pertie/') and n.count('/') >= 2}
    apt = os.path.join(all_nights, 'pertie')
    for n in (sorted(os.listdir(apt)) if os.path.isdir(apt) else []):
        if n in cf_dirs:
            continue                                  # the all-nights conformance read never stands for the view's table
        if not os.path.lexists(os.path.join(staging, 'pertie', n)):
            os.symlink(os.path.join(apt, n), os.path.join(staging, 'pertie', n))
            out['carried'].append(os.path.join('pertie', n))
    names = list(files) + sorted(os.path.basename(p) for p in glob.glob(os.path.join(all_nights, 'selected_*.csv')))
    for n in names:
        if os.path.lexists(os.path.join(staging, n)) or n in conform:
            continue
        if os.path.exists(os.path.join(all_nights, n)):
            os.symlink(os.path.join(all_nights, n), os.path.join(staging, n))
            out['carried'].append(n)
        else:
            out['absent'].append(n)
    return out


def frozen_id(cat_dir):
    """The all-nights catalog build a catalog directory stands on: the sha1 of its builder_frozen.json (an all-nights
    directory) or the frozen_record_sha1 its catalog_view.json names (a view); '' when it names neither (a build that
    predates the frozen statistics: no later page run can stand on its blocks)."""
    p = os.path.join(cat_dir, FROZEN_RECORD)
    if os.path.exists(p):
        return _sha1(p)
    p = os.path.join(cat_dir, VIEW_RECORD)
    if os.path.exists(p):
        return _json(p).get('frozen_record_sha1') or ''
    return ''


# ---- what a run was rendered with ---------------------------------------------------------------------------------------
def code_digest(tree):
    """sha1 over the code files a verified frozen tree's MANIFEST.sha256 lists (those under clv15/, exopipe/, exopipe_ops/),
    each file's bytes taken with the tree's own root replaced by the live root: two trees frozen from the same code give the
    same value. '' without a tree (code that is not pinned vouches for nothing)."""
    if not tree:
        return ''
    tree = os.path.abspath(tree)
    old, new = tree.encode(), LIVE_ROOT.encode()
    h = hashlib.sha1()
    with open(os.path.join(tree, 'MANIFEST.sha256')) as f:
        rels = sorted({ln.rstrip('\n')[66:] for ln in f if re.match(r'[0-9a-fA-F]{64}(  | \*)\S', ln)})
    n = 0
    for rel in rels:
        if not rel.startswith(CODE_ROOTS):
            continue
        with open(os.path.join(tree, rel), 'rb') as f:
            h.update(f'{rel}\t{hashlib.sha1(f.read().replace(old, new)).hexdigest()}\n'.encode())
        n += 1
    return h.hexdigest() if n else ''


def samples_id(sample_dir, samples):
    """The cross-match sample files the renderer reads ({sample: [size, mtime in ns]} of <sample_dir>/<sample>.csv; a
    sample without a file is omitted, as the renderer omits it)."""
    out = {}
    for s in samples:
        p = os.path.join(sample_dir, f'{s}.csv')
        if os.path.exists(p):
            st = os.stat(p)
            out[s] = [st.st_size, st.st_mtime_ns]
    return out


# ---- the files a frame's blocks are drawn from --------------------------------------------------------------------------
PRED_NAME = re.compile(r'VD_P3_(\d\dh)_([A-Za-z0-9]+?)_(\d{4}-\d\d-\d\dT\d\d)_')        # build_tenmin_pages.py:200
MASTER_REL = re.compile(r'^loo_masters/(\d\dh)_(\d{4}-\d\d-\d\d)/([^/]+)/([IV])/loo_master_w(\d+)\.fits$')


def frame_key(lst, night, k, band):
    return f'{lst}|{night}|{int(k)}|{band}'


def frames_of(rows):
    """{(lst, night, window, band)} of the rows the renderer renders (its frame key, build_tenmin_pages.py:341-344)."""
    return {(rows[i]['lst'], night, k, rows[i]['band']) for _rank, i, night, k in ranked(rows)}


def _size_time(path):
    """(size, modification time in ns) of a file, or None when there is none."""
    try:
        st = os.stat(path)
    except OSError:
        return None
    return st.st_size, st.st_mtime_ns


def stat_all(paths, threads=1):
    """{path: (size, modification time in ns) or None} of every distinct path of ``paths``, each stat'd once, by a pool
    of ``threads`` threads (1 to STAT_THREADS_MAX; 1: in turn). A stat of an existing Lustre file waits for a metadata
    RPC and an OST size glimpse, 15-100 ms each (measured 2026-12-18 on the frames of 07h, 14h, 16h and 22h): the pool
    overlaps those waits, with no more RPCs than one stat per distinct path. ValueError for another ``threads``."""
    if isinstance(threads, bool) or not isinstance(threads, int) or not 1 <= threads <= STAT_THREADS_MAX:
        raise ValueError(f'stat_all: threads = {threads!r}; an integer from 1 to {STAT_THREADS_MAX}')
    paths = list(dict.fromkeys(paths))
    if threads == 1 or len(paths) < 2:
        return {p: _size_time(p) for p in paths}
    with ThreadPoolExecutor(max_workers=min(threads, len(paths))) as ex:
        return dict(zip(paths, ex.map(_size_time, paths)))


def _stat(path, name=None, known=None):
    """[name, size, modification time in ns] of a file, or None when there is none; from ``known`` (stat_all) when it
    holds the path."""
    x = known[path] if known is not None and path in known else _size_time(path)
    return None if x is None else [name or path, x[0], x[1]]


def _digest(stats):
    return hashlib.sha1(json.dumps(sorted(x for x in stats if x), separators=(',', ':')).encode()).hexdigest()[:20]


def master_inputs(sub_root, lst, night, k, band, S):
    """(window stack, leave-one-out residual): the files sublst_pages_prep.py makes the frame's leave-one-out window
    Master of Stokes ``S`` from (its lines 151-153)."""
    a = os.path.join(sub_root, lst, f'{lst}_{night}', band, S, f'sublst_{lst}_{night}_{band}_{S}_w{int(k)}.fits')
    return a, a[:-5] + '_resid_loo.fits'


def master_rel(lst, night, k, band, S):
    """A frame's leave-one-out window Master of Stokes ``S``, relative to the page run."""
    return os.path.join('loo_masters', f'{lst}_{night}', band, S, f'loo_master_w{int(k)}.fits')


def masters_in(sub_root, lst, night, k, band, known=None):
    """Digest of the files sublst_pages_prep.py makes a frame's leave-one-out window Masters from (its lines 151-153: the
    night's window stack and its leave-one-out residual, both Stokes); ``known``: stat_all of them, or None."""
    st = []
    for S in ('I', 'V'):
        st += [_stat(p, known=known) for p in master_inputs(sub_root, lst, night, k, band, S)]
    return _digest(st)


def masters_made_from(run, sub_root, lst, night, k, band, known=None):
    """masters_in() when every leave-one-out window Master the run holds for the frame is not older than the files it is
    made from (so it was made from them, or carried for them); None when an input changed after its Master was written
    (a window stack rebuilt between prep and build): the record then vouches for no Master of the frame."""
    for S in ('I', 'V'):
        m = _stat(os.path.join(run, master_rel(lst, night, k, band, S)), known=known)
        if m is None:
            continue
        if any(x is not None and x[2] > m[2] for x in [_stat(p, known=known)
                                                       for p in master_inputs(sub_root, lst, night, k, band, S)]):
            return None
    return masters_in(sub_root, lst, night, k, band, known)


def _searched(d, dk, S, band, pb):
    """A searched residual image of a frame (build_tenmin_pages.py:296-300) in the search directory ``d``."""
    return os.path.join(d, f'{dk}_{S}_redo_resid_{pb}{band}.fits')


def frame_ids(run, search_root, sub_root, keys, threads=1):
    """{frame key: dict(searched, n_searched, masters_in, masters)} of the frames ``keys`` ({(lst, night, window, band)}) as
    the page run ``run`` reads them. Each value is a digest of [name, size, modification time] lists:
      searched    the search's residual images of the frame, both Stokes, with and without the primary-beam correction
                  (build_tenmin_pages.py:296-300; n_searched counts them), the predicted-V images of the frame in the
                  run's v110_products/<LST>_<band> (:199-203) and the band's parent catalog (:218);
      masters_in  masters_in() - what prep makes the frame's leave-one-out window Masters from; None when an input is newer
                  than the run's Master of it (masters_made_from: then no later run carries that Master);
      masters     the run's own leave-one-out window Masters of the frame (:307), named relative to the run.
    The directories are listed first; every file is then stat'd once (stat_all, a pool of ``threads``) and the values
    are made from those stats, frame by frame in key order."""
    keys = sorted(keys)
    rdirs, cells = {}, {}
    for lst, _night, _k, band in keys:
        for S in ('I', 'V'):
            c = (lst, band, S)
            if c not in rdirs:
                rdirs[c] = sorted(glob.glob(os.path.join(search_root, f'{lst}_{band}_{S}', 'Run_*',
                                                         'iresid' if S == 'I' else 'vresid', f'{lst}_{band}')))
        c = (lst, band)
        if c not in cells:                             # the cell's predicted-V images {night and window: [path]}, its
                                                       # parent catalog
            pv = {}
            d = os.path.realpath(os.path.join(run, 'v110_products', f'{lst}_{band}'))
            try:
                ents = list(os.scandir(d))
            except OSError:
                ents = []
            for e in ents:
                m = PRED_NAME.search(e.name) if e.name.endswith('_predicted_cutout.fits') else None
                if m and (m.group(1), m.group(2)) == c:
                    pv.setdefault(m.group(3), []).append(os.path.join(d, e.name))
            cells[c] = pv, os.path.realpath(os.path.join(run, 'parent_catalogs', f'master_R075_{lst}_{band}.gaul.csv'))
    want = [p for pv, parent in cells.values() for p in [x for v in pv.values() for x in v] + [parent]]
    for lst, night, k, band in keys:
        dk = f'{night}T{int(k):02d}'
        for S in ('I', 'V'):
            want += [_searched(d, dk, S, band, pb) for d in rdirs[(lst, band, S)] for pb in ('', 'pbcorr_')]
            want += [os.path.join(run, master_rel(lst, night, k, band, S))] + list(
                master_inputs(sub_root, lst, night, k, band, S))
    known = stat_all(want, threads)
    preds, parents, out = {}, {}, {}
    for c, (pv, parent) in cells.items():
        preds[c] = {}
        for dk, paths in pv.items():
            got = [x for x in (_stat(p, known=known) for p in paths) if x]
            if got:
                preds[c][dk] = got
        parents[c] = _stat(parent, known=known)
    for lst, night, k, band in keys:
        dk = f'{night}T{int(k):02d}'
        st, n = [], 0
        for S in ('I', 'V'):
            for d in rdirs[(lst, band, S)]:
                for pb in ('', 'pbcorr_'):
                    x = _stat(_searched(d, dk, S, band, pb), known=known)
                    if x:
                        st.append(x)
                        n += 1
        c = (lst, band)
        st += preds[c].get(dk, [])
        st.append(parents[c])
        rels = [master_rel(lst, night, k, band, S) for S in ('I', 'V')]
        out[frame_key(lst, night, k, band)] = dict(
            searched=_digest(st), n_searched=n, masters_in=masters_made_from(run, sub_root, lst, night, k, band, known),
            masters=_digest([_stat(os.path.join(run, rel), rel, known) for rel in rels]))
    return out


def run_frames(run, sets, search_root, sub_root, threads=1):
    """frame_ids of every frame the selections of ``sets`` in the page run name (``threads``: frame_ids')."""
    keys = set()
    for K in sets:
        keys |= frames_of(read_selection(os.path.join(run, SELECTION.format(K=K)))[2])
    return frame_ids(run, search_root, sub_root, keys, threads)


_RECORDS = {}                                     # read_record's cache: {path: ((size, mtime in ns), record)}


def read_record(run):
    """The page run's block record, or None (none written, or unreadable). Parsed once per file version (the base run's
    record is read by run_vouches, by plan() for every set and by link_masters); callers must not modify it."""
    p = os.path.join(run, RECORD)
    try:
        st = os.stat(p)
        ver = (st.st_size, st.st_mtime_ns)
        hit = _RECORDS.get(p)
        if hit is not None and hit[0] == ver:
            return hit[1]
        rec = _json(p)
    except (OSError, ValueError):
        return None
    _RECORDS[p] = (ver, rec)
    return rec


def write_record(run, rec):
    p = os.path.join(run, RECORD)
    # the existing record's group, mode and ACL, or the directory's rule for a new one (core/placement.atomic)
    with placement.atomic(p) as tmp, open(tmp, 'w') as f:
        json.dump(rec, f, indent=1, sort_keys=True)
        f.write('\n')
    _RECORDS.pop(p, None)
    return p


# ---- the renderer's rows, ranks and image names (mirror of build_tenmin_pages.py) ----------------------------------------
def read_selection(path):
    """(header line, data lines or None, rows) of a selection file: rows as the renderer reads them (csv.DictReader); the
    data lines (one per row, bytes kept) or None when a field spans lines or a line is blank (no reduced file can be cut)."""
    with open(path, newline='') as f:
        text = f.read()
    with open(path, newline='') as f:
        rows = list(csv.DictReader(f))
    lines = [ln[:-1] if ln.endswith('\r') else ln for ln in text.split('\n')]
    while lines and lines[-1] == '':
        lines.pop()
    head, data = (lines[0] if lines else ''), lines[1:]
    if len(data) != len(rows) or any(not ln.strip() for ln in data):
        data = None
    return head, data, rows


def _fnum(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return float('nan')


def ranked(rows):
    """[(rank, index into rows, night, bin)] of the rows build_tenmin_pages.py renders, in its page order (lines 329-340: a
    row whose date is not <night>T<digits> or whose snr is not finite is dropped; falling |snr|, equal values in file
    order; ranks count from 1)."""
    keep = []
    for i, r in enumerate(rows):
        d = r.get('date') or ''
        if 'T' not in d:
            continue
        night, b = d.split('T', 1)
        if not b.isdigit():
            continue
        s = abs(_fnum(r.get('snr')))
        if not math.isfinite(s):
            continue
        keep.append((i, night, int(b), s))
    keep.sort(key=lambda t: -t[3])
    return [(n + 1, i, night, k) for n, (i, night, k, _s) in enumerate(keep)]


def block_rel(row, rank, night, k):
    """The image of a selection row, relative to the page run (build_tenmin_pages.py:362, :387, :422-425)."""
    S = row.get('stokes') or 'V'
    sid = row.get('cand_id') or f"{row['lst']}_{row['date']}_{row['band']}_{rank:05d}"
    return os.path.join('candidates', S, sid, f"rank{rank:05d}_{row['lst']}_{night}_bin{k}_{row['band']}.png")


# ---- the plan of one set ------------------------------------------------------------------------------------------------
def _by_cand(path):
    """{cand_id: [row, ...]} of a table, or None when the run holds none."""
    if not os.path.exists(path):
        return None
    out = {}
    with open(path, newline='') as f:
        for r in csv.DictReader(f):
            out.setdefault(r.get('cand_id', ''), []).append(r)
    return out


def _link_of(path):
    """Where a link of a page run points ('' when the run holds none)."""
    return os.path.realpath(path) if os.path.lexists(path) else ''


def run_vouches(base, ident):
    """'' when the earlier page run ``base`` can vouch for blocks at all under ``ident`` (dict(code, samples, search_root)
    of the present run), else the reason."""
    if not base:
        return 'no earlier page run of the hour was named'
    if not os.path.isdir(base):
        return f'the earlier page run {base} does not exist'
    rec = read_record(base)
    if rec is None:
        return f'the earlier page run {base} holds no {RECORD} (it was not rendered by this step, or not to its end)'
    if rec.get('version') != VERSION or rec.get('complete') is not True:
        return f'the record of the earlier page run {base} is of another version or not complete'
    if not ident.get('code'):
        return 'the code of this run is not a frozen tree (code that is not pinned vouches for nothing)'
    for k, what in (('code', 'another code'), ('samples', 'other cross-match sample files'), ('search_root', 'another search root')):
        if rec.get(k) != ident.get(k):
            return f'the earlier page run {base} was rendered with {what}'
    return ''


def plan(K, run, base, ident, frames=None):
    """What the set ``K`` of the page run ``run`` needs rendered and what the earlier run ``base`` (None: none) holds
    already; ``frames`` = run_frames() of ``run`` (without it no block is carried). Returns dict(set, selection, head,
    lines, rows, blocks=[(rank, index, relative image path)], fkeys=[the frame key of each block],
    render=[positions in blocks], link=[(position in blocks, the earlier run's relative image path)], whole=<the reason the
    whole set is rendered, or ''>, why={reason: rows rendered for it})."""
    sel = os.path.join(run, SELECTION.format(K=K))
    head, lines, rows = read_selection(sel)
    rk = ranked(rows)
    blocks = [(rank, i, block_rel(rows[i], rank, night, k)) for rank, i, night, k in rk]
    fkeys = [frame_key(rows[i]['lst'], night, k, rows[i]['band']) for _rank, i, night, k in rk]
    out = dict(set=K, selection=sel, head=head, lines=lines, rows=rows, blocks=blocks, fkeys=fkeys, render=[], link=[],
               whole='', why={})

    def whole(reason):
        out.update(whole=reason, render=list(range(len(blocks))), link=[])
        return out
    why = run_vouches(base, ident)
    if why:
        return whole(why)
    bframes = (read_record(base) or {}).get('frames') or {}
    if not frames or not bframes:
        return whole('the files of the frames were not recorded (by this run or by the earlier page run)')
    cols = next(csv.reader([head])) if head else []
    if any(c not in cols for c in ROW_KEY):
        return whole(f'the selection has no {" / ".join(ROW_KEY)} columns to name a block by')
    if lines is None:
        return whole('the selection file cannot be cut by lines (a field spans lines, or a line is blank)')
    if any(not rows[i].get('cand_id') for _rank, i, _rel in blocks):
        return whole('a row has no page id (the renderer names its block, and titles it, by its rank)')
    bsel = os.path.join(base, SELECTION.format(K=K))
    if not os.path.exists(bsel):
        return whole(f'the earlier page run holds no selection of {K}')
    bhead, _bl, brows = read_selection(bsel)
    if bhead != head:
        return whole('the selection\'s columns differ from the earlier page run\'s')
    cat, bcat = os.path.join(run, f'source_catalogs_{K}'), os.path.join(base, f'source_catalogs_{K}')
    fz = frozen_id(cat)
    if not fz or fz != frozen_id(bcat):
        return whole('the catalog does not stand on the all-nights build the earlier page run\'s stands on (or names none)')
    ep, bep = os.path.join(cat, 'E_params.json'), os.path.join(bcat, 'E_params.json')
    if os.path.exists(ep) != os.path.exists(bep) or (os.path.exists(ep) and _sha1(ep) != _sha1(bep)):
        return whole('E_params.json differs from the earlier page run\'s')
    if _link_of(os.path.join(run, 'parent_catalogs')) != _link_of(os.path.join(base, 'parent_catalogs')):
        return whole('the parent catalog directory differs from the earlier page run\'s')
    pt, bpt = _by_cand(os.path.join(run, 'pertie_detections.csv')), _by_cand(os.path.join(base, 'pertie_detections.csv'))
    tie, btie = _by_cand(os.path.join(run, 'tie_members.csv')), _by_cand(os.path.join(base, 'tie_members.csv'))
    if pt is None or bpt is None:
        return whole('a page run holds no window-tie table')
    if (tie is None) != (btie is None):
        return whole('one page run holds a reference-tie table and the other does not')
    key = lambda r: tuple(r.get(c) or '' for c in ROW_KEY)      # noqa: E731
    n_new, n_old, brow, bimg = {}, {}, {}, {}
    for r in rows:
        n_new[key(r)] = n_new.get(key(r), 0) + 1
    for brank, bi, bnight, bk in ranked(brows):
        kk = key(brows[bi])
        n_old[kk] = n_old.get(kk, 0) + 1
        brow[kk], bimg[kk] = brows[bi], block_rel(brows[bi], brank, bnight, bk)
    cells = {}

    def cell_same(r):
        c = f"{r.get('lst')}_{r.get('band')}"
        if c not in cells:
            rel = os.path.join('v110_products', c)
            cells[c] = _link_of(os.path.join(run, rel)) == _link_of(os.path.join(base, rel))
        return cells[c]
    for pos, (_rank, i, _rel) in enumerate(blocks):
        r = rows[i]
        kk = key(r)
        mid = r.get('member_cand_id') or r.get('cand_id') or ''
        if n_new[kk] != 1 or n_old.get(kk, 0) > 1:
            w = 'the page and member detection name more than one row'
        elif kk not in brow:
            w = 'the row is not in the earlier page run'
        elif brow[kk] != r:
            w = 'the row changed'
        elif pt.get(mid) != bpt.get(mid):
            w = 'the window-tie row changed'
        elif tie is not None and tie.get(mid) != btie.get(mid):
            w = 'the reference-tie row changed'
        elif not cell_same(r):
            w = 'the predicted-V directory of the cell differs'
        elif (frames.get(fkeys[pos]) is None or frames[fkeys[pos]].get('masters_in') is None   # a Master older than its inputs
              or frames[fkeys[pos]] != bframes.get(fkeys[pos])):
            w = 'a file of the frame changed (searched image, predicted image, parent catalog or window Master)'
        elif not os.path.isfile(os.path.join(base, bimg[kk])):
            w = 'the earlier page run holds no image of the row'
        else:
            out['link'].append((pos, bimg[kk]))
            continue
        out['render'].append(pos)
        out['why'][w] = out['why'].get(w, 0) + 1
    return out


def reduced(pl, run):
    """Write the reduced selection file of a plan (the rows to render: the full file's header and lines, in its order) under
    <run>/source_catalogs/_night/. Returns (path, [(reduced rank, relative image path as rendered, relative image path under
    the full selection's rank)]), or (None, []) when nothing is rendered. A plan that renders the whole set, or whose
    every row needs rendered, is not reduced: (the full selection, [])."""
    if not pl['render']:
        return None, []
    if pl['whole'] or len(pl['render']) == len(pl['blocks']):
        return pl['selection'], []
    final = {i: rel for _rank, i, rel in (pl['blocks'][pos] for pos in pl['render'])}
    idx = sorted(final)
    path = os.path.join(run, REDUCED_DIR, os.path.basename(pl['selection']))
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with placement.atomic(path) as tmp, open(tmp, 'w', newline='') as f:     # placed (core/placement.atomic)
        f.write('\n'.join([pl['head']] + [pl['lines'][i] for i in idx]) + '\n')
    _h, _l, rrows = read_selection(path)
    rr = ranked(rrows)
    if len(rr) != len(idx) or rrows != [pl['rows'][i] for i in idx]:
        raise NightRefusal(f'{path}: the reduced selection does not read back as the {len(idx)} rows to render - REFUSING')
    return path, [(r, block_rel(rrows[j], r, night, k), final[idx[j]]) for r, j, night, k in rr]


def rename(run, moves):
    """Give the images rendered from a reduced selection the names of the full selection (``moves`` of reduced()). A row's
    rank in the full selection is never below its rank in the reduced one and the order is the same, so the moves are made
    from the highest reduced rank down: no image is named over one still to move. Returns (moved, [the final relative
    paths of rows without an image: their frame has no searched image])."""
    moved, none = 0, []
    for _r, src, dst in sorted(moves, reverse=True):
        a, b = os.path.join(run, src), os.path.join(run, dst)
        if not os.path.isfile(a):
            none.append(dst)
            continue
        if a != b:
            if os.path.lexists(b):
                raise NightRefusal(f'{b} exists already: the rendered image {a} cannot take its name - REFUSING')
            os.makedirs(os.path.dirname(b), exist_ok=True)
            os.rename(a, b)
        moved += 1
    return moved, none


# _link's carry: 'any' = a hard link where it can be one, else a copy; 'link' = a hard link or REFUSED
CARRY = ('any', 'link')


def _link(a, b, carry='any'):
    """Carry the earlier run's image ``a`` to the new name ``b``. A hard link shares a's inode, so b would carry a's group,
    mode and ACL: it is made only when a already carries exactly those placement gives b (core/placement.target_attrs(b),
    this run's directory rule). Otherwise - or where the hard link cannot be made (another file system) - a copy with the
    file's times, placed (the directory's rule, never a's attributes); with ``carry`` 'link' (the pages of a night:
    Fix A of DECISION-20261218-PERHOUR-PAGES-HARDLINK-STAGING-PLACE-BY-INDEX-SUPERSESSION) no copy is made: REFUSES
    (NightRefusal), nothing written at ``b``. Returns 'linked' / 'copied'."""
    if carry not in CARRY:
        raise NightRefusal(f'carry {carry!r} is not one of {CARRY} - REFUSING')
    want = placement.target_attrs(b)
    st = os.stat(a)
    have = (st.st_gid, placement.get_acl(a), st.st_mode & 0o777)
    why = ''
    if have == (want['gid'], want['acl'], want['mode']):
        try:
            os.link(a, b)
            return 'linked'
        except OSError as e:
            if e.errno not in (errno.EXDEV, errno.EPERM, errno.EMLINK):
                raise
            why = f'the hard link failed ({errno.errorcode.get(e.errno, e.errno)}: {e.strerror})'
    else:
        why = (f'its attributes (group {have[0]}, mode {oct(have[2])}, ACL {"set" if have[1] else "none"}) are not the '
               f'ones placement gives a new file there (group {want["gid"]}, mode {oct(want["mode"] or 0)}, ACL '
               f'{"set" if want["acl"] else "none"}: the directory\'s rule)')
    if carry == 'link':
        raise NightRefusal(f'{a} would be COPIED to {b}, not hard-linked: {why}. The pages of a night carry by hard '
                           f'link only (pages_sublst.NIGHT_OUT on the placed runs\' file system) - REFUSING')
    with placement.atomic(b) as tmp:
        shutil.copy2(a, tmp)
    return 'copied'


def link_probe(base, run):
    """'' when a file of the earlier page run ``base`` can be hard-linked into ``run`` (one link made and removed: its
    RECORD, page_blocks.json), else the reason - a run on another file system, or behind another mount of it, would
    copy every carried file. '' too when ``base`` holds no record (nothing is carried from it)."""
    a = os.path.join(base, RECORD)
    if not os.path.isfile(a):
        return ''
    b = os.path.join(run, f'.link_probe.{os.getpid()}')
    try:
        if os.path.lexists(b):
            os.unlink(b)
        os.link(a, b)
    except OSError as e:
        return (f'{a} cannot be hard-linked into {run} ({errno.errorcode.get(e.errno, e.errno)}: {e.strerror}): every '
                f'carried file would be a copy')
    os.unlink(b)
    return ''


def carried_test(pairs, carry='any'):
    """THE CONTENT TEST OF THE CARRIED FILES: (ok, detail, n) - every (earlier run's file, this run's file) of ``pairs``
    has the same size and modification time in ns; with ``carry`` 'link' the same inode too (device and inode: one
    file, so a hard link)."""
    bad = []
    for a, b in pairs:
        sa, sb = os.stat(a), os.stat(b)
        same = (sa.st_size, sa.st_mtime_ns) == (sb.st_size, sb.st_mtime_ns)
        if carry == 'link':
            same = same and (sa.st_dev, sa.st_ino) == (sb.st_dev, sb.st_ino)
        if not same:
            bad.append(b)
    what = 'inode, size and modification time' if carry == 'link' else 'size and modification time'
    return (not bad, f'{len(pairs) - len(bad)} of {len(pairs)} carried file(s) have the earlier run\'s {what}'
            + (f'; {len(bad)} do not, e.g. {bad[:2]}' if bad else ''), len(pairs))


def link_blocks(base, run, pl, carry='any'):
    """Carry the plan's unchanged images from the earlier run under their names in this run (``carry``: _link). Returns
    {'linked': n, 'copied': n, 'pairs': [(earlier run's file, this run's file)]}."""
    n = dict(linked=0, copied=0, pairs=[])
    for pos, brel in pl['link']:
        a, b = os.path.join(base, brel), os.path.join(run, pl['blocks'][pos][2])
        if os.path.lexists(b):
            raise NightRefusal(f'{b} exists already: the earlier run\'s image {a} cannot be carried to it - REFUSING')
        placement.make_dirs(os.path.dirname(b))
        n[_link(a, b, carry)] += 1
        n['pairs'].append((a, b))
    return n


def link_masters(base, run, ident, sub_root, carry='any', threads=1):
    """Carry the earlier run's leave-one-out window Masters into ``run`` (before sublst_pages_prep.py, which writes only
    the Masters a run does not hold): every Master whose inputs (masters_in: the night's window stack and leave-one-out
    residual) are the files the earlier run recorded for the frame (``carry``: _link). The inputs of every frame the
    record names a masters_in for are stat'd first, once each (stat_all, a pool of ``threads``). Returns dict(carried,
    linked, copied, not_carried, why=<the reason nothing is carried, or ''>, pairs=[(earlier run's file, this run's
    file)])."""
    out = dict(carried=0, linked=0, copied=0, not_carried=0, why=run_vouches(base, ident), pairs=[])
    if out['why']:
        return out
    bframes = (read_record(base) or {}).get('frames') or {}
    found = []                                         # (the earlier run's file, its path relative to the run, match)
    for d, _dirs, files in os.walk(os.path.join(base, 'loo_masters')):
        for f in sorted(files):
            a = os.path.join(d, f)
            rel = os.path.relpath(a, base)
            found.append((a, rel, MASTER_REL.match(rel.replace(os.sep, '/'))))
    want = []
    for _a, _rel, m in found:
        if m:
            lst, night, band, _S, k = m.groups()
            fk = frame_key(lst, night, k, band)
            if fk in bframes and bframes[fk].get('masters_in') is not None:
                want += [p for S in ('I', 'V') for p in master_inputs(sub_root, lst, night, k, band, S)]
    known = stat_all(want, threads)
    same = {}
    for a, rel, m in found:
        if not m:
            out['not_carried'] += 1
            continue
        lst, night, band, _S, k = m.groups()
        fk = frame_key(lst, night, k, band)
        if fk not in same:
            bm = bframes[fk].get('masters_in') if fk in bframes else None
            same[fk] = bm is not None and bm == masters_in(sub_root, lst, night, k, band, known)
        b = os.path.join(run, rel)
        if not same[fk] or os.path.lexists(b):
            out['not_carried'] += 1
            continue
        placement.make_dirs(os.path.dirname(b))
        out[_link(a, b, carry)] += 1
        out['carried'] += 1
        out['pairs'].append((a, b))
    return out


# ---- the content test of a page run's blocks ----------------------------------------------------------------------------
def test(run, sets, frames=None, dropped=()):
    """(ok, detail, counts): every image under <run>/candidates is the image of exactly one row of the selections of ``sets``
    under the rank and name the renderer gives it (no image of another rank, of a row no longer selected, or of an unknown
    name); two rows never share an image name; and, with ``frames`` (run_frames), every image is of a frame this module
    finds a searched image for (the renderer draws no block without one: an image without one means frame_ids no longer
    lists the files the renderer reads). counts: {K: dict(rows, images, without_image,
    same_frame_duplicates_dropped)}; a row without an image is one whose frame has no searched image (the renderer
    skips it) and is counted, not failed.
    ``dropped``: the images (paths relative to the run) the build deleted as same-frame duplicates
    (tier_sublst.same_frame_duplicates: one panel per server key); their rows are counted under their own name, not as
    rows without an image, and a dropped image no selection row names fails like a stray one."""
    expected, dup, counts, fk_of = {}, [], {}, {}
    dropped = set(dropped)
    for K in sets:
        _h, _l, rows = read_selection(os.path.join(run, SELECTION.format(K=K)))
        counts[K] = dict(rows=0, images=0, without_image=0, same_frame_duplicates_dropped=0)
        for rank, i, night, k in ranked(rows):
            rel = block_rel(rows[i], rank, night, k)
            if rel in expected:
                dup.append(rel)
            expected[rel] = K
            fk_of[rel] = frame_key(rows[i]['lst'], night, k, rows[i]['band'])
            counts[K]['rows'] += 1
    have = {os.path.relpath(p, run) for p in glob.glob(os.path.join(run, 'candidates', '*', '*', '*'))}
    stray = sorted(have - set(expected))
    odd = sorted(dropped - set(expected))
    for rel, K in expected.items():
        kind = 'images' if rel in have else 'same_frame_duplicates_dropped' if rel in dropped else 'without_image'
        counts[K][kind] += 1
    blind = sorted(rel for rel in expected if rel in have and frames is not None
                   and not (frames.get(fk_of[rel]) or {}).get('n_searched'))
    ok = not stray and not dup and not blind and not odd
    n_img, n_none = sum(c['images'] for c in counts.values()), sum(c['without_image'] for c in counts.values())
    n_drop = sum(c['same_frame_duplicates_dropped'] for c in counts.values())
    detail = (f'{n_img} images of {len(expected)} selection rows in {len(counts)} set(s), {n_none} row(s) without an image'
              + (f', {n_drop} row(s) whose image was dropped as a same-frame duplicate (one panel per server key)'
                 if n_drop else '')
              + (f'; {len(stray)} image(s) no selection row names, e.g. {stray[:2]}' if stray else '')
              + (f'; {len(odd)} dropped image(s) no selection row names, e.g. {odd[:2]}' if odd else '')
              + (f'; {len(dup)} image name(s) shared by two rows, e.g. {dup[:2]}' if dup else '')
              + (f'; {len(blind)} image(s) of a frame without a searched image this module finds, e.g. {blind[:2]}' if blind else ''))
    return ok, detail, counts
