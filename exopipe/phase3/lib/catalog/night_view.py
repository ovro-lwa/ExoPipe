"""A view of one LST's 10-minute search jobs that holds one night's rows, or every row except one night's.

A 10-minute search job directory, <search dir>/<LST>_<band>_<Stokes>, holds the cell's CUMULATIVE records under
transients/Run_<label>/: master_catalog.csv, v_deep_ledger.csv, v_deep_images.csv and search_table_record.csv carry
every window searched so far (a per-hour search appends its night's rows and publishes the cumulative files,
lib/search/tier_sublst.py), and candidates/ holds one directory per candidate of every window. The catalog chain's merge
(production's p3s3_merge.py, in place) reads the whole of them.

A per-hour catalog job works on ONE night (Gregg 2026-11-12, R-GREGG-20261112-PER-HOUR-STEPS-SIX-RULINGS (1), (2): a
new night does not change an earlier verdict, and it is judged by frozen statistics). It is handed a VIEW: a directory
with the layout of the search directory in which

- the four record files hold their header and the rows of the chosen windows only, each kept row byte for byte;
- candidates/ holds links to the candidate directories of the chosen windows only;
- lock files and writers' temporary files (<name>.tmp, <name>.tmp.<pid>) are left out; every other entry is a link to
  the job's own.

mode 'night' chooses the windows of the night; mode 'without' chooses every other window (the earlier nights' pass of
the held-out-night test, and nothing else). The chain reads a view through catalog_sublst.SEARCH_DIR.

THE DEEP TIER (build_deep / verify_deep; the per-hour deep catalog, lib/catalog/incremental_deep.py): a published deep search
attempt has the job's layout (<attempt>/transients/Run_<label>/, plus the searched frames <attempt>/Run_<label>/ and its rules
record, linked). Its view also cuts the two records the deep check reads per frame and per decision (DEEP_RECORDS: frame noise,
the table decisions naming a pulsar) and the headerless refusal files of refusals/ (DEEP_CUT_DIRS: the date is their third
field; refusals/COLUMNS.csv, which names their columns and holds no night, is linked: CUT_DIR_LINKED). The views of
an hour's attempts form a COLLECT ROOT (<view>/<label lower>_collect_<node>/attempts/<cell>_<S>_<att>, the
node's v110_products and parent_catalogs linked) with a search state naming them (<view>/_state/published_<S>.csv), which
production's merge reads in place through P3S3_COLLECT_ROOTS and P3S3_STATE_DIR.

A NIGHT VIEW HOLDS THE ATTEMPTS WITH A FRAME OF THE NIGHT (OPTB_CATALOG_PLAN item 2e, the night-pass gap): in mode
'night' an attempt whose own run directory holds no frame of the night - no row of the night of its Stokes in its image
table or in its frame-noise record (DEEP_FRAME_RECORDS; frame_stokes): an archived attempt the night was not appended
to, an excluded cell-night, an append that ended before a frame - is left out of the view and of its state, and listed
in night_view.json under `left_out` with the words NO_FRAME (the deep check refuses an attempt whose frame noise holds
no row of its Stokes). Whether such a cell should have been searched stays with the deep omission and the search
registers. An attempt with a row in either record stays in the view, and the check judges its frame. A night with no
such attempt refuses (NoFrame). verify_deep reads both sides again: no left-out attempt holds a frame of the night,
every viewed attempt's view holds one.

Nothing here judges a row. build() refuses rather than guess: a record file without a `date` column, a row whose date is
not a night or a window (YYYY-MM-DD or YYYY-MM-DDTnn), a record that spans lines, a candidate directory whose name
carries no window. A refused or failed build leaves no partial view. verify() is the view's content test: it re-reads
the jobs and the view and compares them; it reports a defect, it does not raise on one.

A SEARCH PUBLISHING MEANWHILE: a job's four record files are read one after the other, without the search's lease of
the cell. build_job() takes each file's size, modification time and inode before the first read and after the last and
refuses when one moved; verify(), run after every job is built, then compares the view with the jobs as they are. An
append of ANOTHER night does not change the chosen night's rows, so a view of the night is right before and after it; a
search that rewrites the chosen night's rows while the view is built is caught by one of the two.

Standard library only.
"""
import csv
import glob
import json
import os
import re
import shutil
import sys
import time

RECORDS = ('master_catalog.csv', 'v_deep_ledger.csv', 'v_deep_images.csv', 'search_table_record.csv')
DEEP_RECORDS = RECORDS + ('frame_noise.csv', 'table_pulsar_decisions.csv')   # a deep attempt's run-directory records
DEEP_CUT_DIRS = {'refusals': 2}                     # a deep attempt's headerless refusal files: the night is field index 2
CUT_DIR_LINKED = ('COLUMNS.csv',)                   # in a cut directory: the refusal files' column names
                                                    # (deep_search._refusal_columns), no row of a night: linked, not cut
DEEP_NODE_LINKS = ('v110_products', 'parent_catalogs')   # a collect node's per-cell products the merge links (p3s3_merge.py)
STATE = '_state'                                    # in a deep view: the search state naming its attempts
DEEP_FRAME_RECORDS = ('v_deep_images.csv', 'frame_noise.csv')   # a deep attempt's frames: an image row or a frame noise
NO_FRAME = 'no frame of the night'                  # the words of a deep attempt left out of a night view
MODES = ('night', 'without')
MANIFEST = 'night_view.json'
_NIGHT = re.compile(r'^\d{4}-\d\d-\d\d$')
_WINDOW = re.compile(r'^(\d{4}-\d\d-\d\d)(T\d\d)?$')
_CAND = re.compile(r'^[A-Za-z0-9]+_\d\dh_(\d{4}-\d\d-\d\d)(T\d\d)?_[A-Za-z0-9]+_\d+$')
_OPEN = dict(newline='', encoding='utf-8', errors='surrogateescape')     # a kept row is written back byte for byte
_LEFT_OUT = re.compile(r'(\.lock|\.tmp(\.\d+)?|\.part\d+)$')     # a lock, a writer's temporary file (a crashed
#                                                             deep_search._refusal_columns: COLUMNS.csv.part<pid>)


class ViewRefusal(RuntimeError):
    """The view cannot be built, or it is not what its jobs say."""


class NoFrame(ViewRefusal):
    """build_deep in mode 'night': no attempt given holds a frame of the night (``left_out``: {<cell>_<S>: attempt})."""

    def __init__(self, msg, left_out):
        super().__init__(msg)
        self.left_out = left_out


def _check(night, mode):
    if not _NIGHT.match(night or ''):
        raise ViewRefusal(f'night {night!r} is not YYYY-MM-DD')
    if mode not in MODES:
        raise ViewRefusal(f'mode {mode!r} is not one of {MODES}')


def chosen(window_night, night, mode):
    """Whether a row (or a candidate) of the night ``window_night`` belongs to the view."""
    return (window_night == night) if mode == 'night' else (window_night != night)


def jobs_of(src, lst):
    """The LST's search job directories, as the merge stage lists them."""
    return sorted(d for d in glob.glob(os.path.join(src, f'{lst}_*_[IV]')) if os.path.isdir(d))


def run_dir(job, label):
    return os.path.join(job, 'transients', f'Run_{label}')


def read_record(path):
    """(header line, [(night of the row's date, raw line)]) of a record file; refuses what it cannot place."""
    with open(path, **_OPEN) as f:
        parts = f.read().split('\n')                        # lines end at a line feed only (str.splitlines knows ten more ends)
    lines = [p + '\n' for p in parts[:-1]] + ([parts[-1]] if parts[-1] else [])
    if not lines:
        return '', []
    rd = csv.reader(lines)
    try:
        hdr = next(rd)
    except (StopIteration, csv.Error) as e:
        raise ViewRefusal(f'{path}: unreadable header ({e})')
    if rd.line_num != 1:
        raise ViewRefusal(f'{path}: the header spans {rd.line_num} lines')
    if 'date' not in hdr:
        raise ViewRefusal(f'{path}: no `date` column (columns {hdr[:6]}...)')
    i, rows, at = hdr.index('date'), [], 1
    try:
        for r in rd:
            if rd.line_num != at + 1:
                raise ViewRefusal(f'{path}: the record at line {at + 1} spans {rd.line_num - at} lines')
            at = rd.line_num
            if not r:
                raise ViewRefusal(f'{path}: empty line {at}')
            m = _WINDOW.match(r[i]) if len(r) > i else None
            if not m:
                raise ViewRefusal(f'{path} line {at}: date {r[i] if len(r) > i else None!r} is not a night or a window')
            rows.append((m.group(1), lines[at - 1]))
    except csv.Error as e:
        raise ViewRefusal(f'{path}: unreadable at line {at + 1} ({e})')
    return lines[0], rows


def _cut(src, dst, night, mode):
    hdr, rows = read_record(src)
    keep = [ln for d, ln in rows if chosen(d, night, mode)]     # only the file's last line can lack its line feed
    tmp = dst + '.tmp'
    with open(tmp, 'w', **_OPEN) as f:
        f.write(hdr)
        if keep and hdr and not hdr.endswith('\n'):
            raise ViewRefusal(f'{src}: rows after a header without a newline')
        f.writelines(keep)
    os.replace(tmp, dst)
    return len(rows), len(keep)


def _cut_headerless(src, dst, idx, night, mode):
    """A headerless record (one row per line; field ``idx`` the night or window) cut to the chosen nights, kept lines byte for
    byte. Returns (rows, rows kept); refuses a row whose field is not a night or a window."""
    with open(src, **_OPEN) as f:
        parts = f.read().split('\n')
    lines = [p + '\n' for p in parts[:-1]] + ([parts[-1]] if parts[-1] else [])
    keep, n = [], 0
    for at, ln in enumerate(lines, 1):
        if not ln.strip():
            continue
        try:
            r = next(csv.reader([ln]))
        except (StopIteration, csv.Error) as e:
            raise ViewRefusal(f'{src} line {at}: unreadable ({e})')
        m = _WINDOW.match(r[idx]) if len(r) > idx else None
        if not m:
            raise ViewRefusal(f'{src} line {at}: field {idx} {r[idx] if len(r) > idx else None!r} is not a night or a window')
        n += 1
        if chosen(m.group(1), night, mode):
            keep.append(ln)
    tmp = dst + '.tmp'
    with open(tmp, 'w', **_OPEN) as f:
        f.writelines(keep)
    os.replace(tmp, dst)
    return n, len(keep)


def _cut_dir(src, dst, idx, night, mode):
    """Every file of a directory of headerless records cut (_cut_headerless); CUT_DIR_LINKED linked; lock and temporary
    files left out."""
    os.makedirs(dst)
    out = [0, 0]
    for e in sorted(os.listdir(src)):
        if _LEFT_OUT.search(e) or not os.path.isfile(os.path.join(src, e)):
            continue
        if e in CUT_DIR_LINKED:
            os.symlink(os.path.join(src, e), os.path.join(dst, e))
            continue
        n, k = _cut_headerless(os.path.join(src, e), os.path.join(dst, e), idx, night, mode)
        out = [out[0] + n, out[1] + k]
    return out


def _cand_night(name, where):
    m = _CAND.match(name)
    if not m:
        raise ViewRefusal(f'{where}: candidate directory {name!r} carries no window in its name')
    return m.group(1)


def _stat(path):
    """[size, modification time in ns, inode] of a file; None when it is not there."""
    try:
        st = os.stat(path)
    except FileNotFoundError:
        return None
    return [st.st_size, st.st_mtime_ns, st.st_ino]


def _is_link_to(path, target):
    try:
        return os.path.islink(path) and os.readlink(path) == target
    except OSError:
        return False


def build_job(job, dst, label, night, mode, records=RECORDS, cut_dirs=None):
    """The view of one job directory; returns {'records': {name: [rows, rows kept]}, 'candidates': [n, n kept], 'stat':
    {name: [size, modification time ns, inode] of the job's record file as it was read}}. REFUSES when a record file
    of the job changed between the first read and the last (a search publishing to the cell)."""
    _check(night, mode)
    job = os.path.abspath(job)
    if os.path.lexists(dst):
        raise ViewRefusal(f'{dst} exists (a view is built once, in a new directory)')
    rs = run_dir(job, label)
    out = {'records': {}, 'candidates': [0, 0]}
    if not os.path.isfile(os.path.join(rs, 'v_deep_ledger.csv')):
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        os.symlink(job, dst)                                # not a completed search: the merge skips it by name, as before
        out['linked_whole'] = True
        return out
    rd = run_dir(dst, label)
    os.makedirs(rd)
    before = {e: _stat(os.path.join(rs, e)) for e in records}
    for e in sorted(os.listdir(job)):
        if e != 'transients':
            os.symlink(os.path.join(job, e), os.path.join(dst, e))
    for e in sorted(os.listdir(os.path.join(job, 'transients'))):
        if e != f'Run_{label}':
            os.symlink(os.path.join(job, 'transients', e), os.path.join(dst, 'transients', e))
    for e in sorted(os.listdir(rs)):
        s, d = os.path.join(rs, e), os.path.join(rd, e)
        if e in records:
            out['records'][e] = list(_cut(s, d, night, mode))
        elif cut_dirs and e in cut_dirs and os.path.isdir(s):
            out.setdefault('cut_dirs', {})[e] = _cut_dir(s, d, cut_dirs[e], night, mode)
        elif e == 'candidates' and os.path.isdir(s):
            os.makedirs(d)
            names = sorted(os.listdir(s))
            keep = [n for n in names if chosen(_cand_night(n, s), night, mode)]
            for n in keep:
                os.symlink(os.path.join(s, n), os.path.join(d, n))
            out['candidates'] = [len(names), len(keep)]
        elif _LEFT_OUT.search(e):
            continue
        else:
            os.symlink(s, d)
    moved = sorted(e for e in records if _stat(os.path.join(rs, e)) != before[e])
    if moved:
        raise ViewRefusal(f'{rs}: {", ".join(moved)} changed while the view was built (a search publishing to the cell?) - '
                          f'build the view again when the search has ended')
    out['stat'] = {e: v for e, v in before.items() if v is not None}
    return out


def build(src, dst, lst, label, night, mode):
    """The view of every job of the LST under ``dst`` (a new directory); writes <dst>/night_view.json; returns it."""
    _check(night, mode)
    src, dst = os.path.abspath(src), os.path.abspath(dst)
    jobs = jobs_of(src, lst)
    if not jobs:
        raise ViewRefusal(f'no search job of {lst} in {src}')
    if os.path.lexists(dst):
        raise ViewRefusal(f'{dst} exists (a view is built once, in a new directory)')
    os.makedirs(dst)
    rec = {'night': night, 'mode': mode, 'lst': lst, 'label': label, 'search_dir': src,
           'utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), 'jobs': {}}
    try:
        for job in jobs:
            rec['jobs'][os.path.basename(job)] = build_job(job, os.path.join(dst, os.path.basename(job)), label, night, mode)
    except BaseException:                                   # a refused or failed build leaves no partial view: the next
        shutil.rmtree(dst, ignore_errors=True)              # build would refuse on it ("exists"). dst was made by this
        raise                                               # call and holds links and cut copies only (links are unlinked)
    tot = {n: [sum(j['records'].get(n, [0, 0])[k] for j in rec['jobs'].values()) for k in (0, 1)] for n in RECORDS}
    rec['rows'] = tot
    rec['candidates'] = [sum(j['candidates'][k] for j in rec['jobs'].values()) for k in (0, 1)]
    tmp = os.path.join(dst, MANIFEST + '.tmp')
    with open(tmp, 'w') as f:
        json.dump(rec, f, indent=1)
    os.replace(tmp, os.path.join(dst, MANIFEST))
    return rec


def _parsed(path):
    with open(path, **_OPEN) as f:
        rows = list(csv.reader(f))
    return (rows[0] if rows else []), rows[1:]


def verify(dst):
    """The view's content test: (ok, number of record rows in the view, detail). Each record file of the view holds the
    job's header and exactly the job's rows of the chosen windows, in the job's order; candidates/ holds exactly the job's
    candidate directories of the chosen windows; every other entry of the job is linked, lock files aside."""
    dst = os.path.abspath(dst)
    try:
        with open(os.path.join(dst, MANIFEST)) as f:
            rec = json.load(f)
        night, mode, src, lst, label = rec['night'], rec['mode'], rec['search_dir'], rec['lst'], rec['label']
        _check(night, mode)
    except (OSError, ValueError, KeyError, ViewRefusal) as e:
        return False, 0, f'{dst}: no readable {MANIFEST} ({e})'
    bad, nrows, nfiles, ncand = [], 0, 0, 0
    jobs = jobs_of(src, lst)
    if sorted(os.path.basename(j) for j in jobs) != sorted(e for e in os.listdir(dst) if not e.startswith(MANIFEST)):
        bad.append('the view does not hold exactly the search directory\'s jobs')
    for job in jobs:
        name = os.path.basename(job)
        try:
            nr, nf, nc = _verify_job(job, os.path.join(dst, name), name, label, night, mode, bad)
        except OSError as x:                                # a path of the job or of the view that cannot be listed or read
            bad.append(f'{name}: unreadable ({x})')
            continue
        nrows, nfiles, ncand = nrows + nr, nfiles + nf, ncand + nc
    words = 'the night' if mode == 'night' else 'every night except'
    detail = (f'{len(jobs)} jobs of {lst}, {words} {night}: {nfiles} record files with {nrows} rows, {ncand} candidate '
              f'directories' + (f'; {len(bad)} defects, e.g. {bad[:3]}' if bad else ''))
    return not bad, nrows, detail


def _verify_job(job, v, name, label, night, mode, bad, records=RECORDS, cut_dirs=None):
    """The content test of one job's view ``v``: appends its defects to ``bad``; returns (record rows in the view, record
    files, candidate directories)."""
    nrows = nfiles = ncand = 0
    rs, rv = run_dir(job, label), run_dir(v, label)
    if not os.path.isfile(os.path.join(rs, 'v_deep_ledger.csv')):
        if not _is_link_to(v, job):
            bad.append(f'{name}: not a completed search and not linked whole')
        return 0, 0, 0
    if os.path.islink(v) or not os.path.isdir(rv):
        bad.append(f'{name}: a completed search whose view is a link or holds no Run_{label}')
        return 0, 0, 0
    extra = sorted(set(os.listdir(rv)) - set(os.listdir(rs)))
    if extra:
        bad.append(f'{name}: {len(extra)} entries of the view that the job does not hold, e.g. {extra[:3]}')
    for e in sorted(os.listdir(os.path.join(job, 'transients'))):
        if e != f'Run_{label}' and not _is_link_to(os.path.join(v, 'transients', e), os.path.join(job, 'transients', e)):
            bad.append(f'{name}/transients/{e}: not a link to the job\'s')
    for e in sorted(os.listdir(rs)):
        s, d = os.path.join(rs, e), os.path.join(rv, e)
        if cut_dirs and e in cut_dirs and os.path.isdir(s):
            for f_ in sorted(os.listdir(s)):
                if _LEFT_OUT.search(f_) or not os.path.isfile(os.path.join(s, f_)):
                    continue
                if f_ in CUT_DIR_LINKED:
                    if not _is_link_to(os.path.join(d, f_), os.path.join(s, f_)):
                        bad.append(f'{name}/{e}/{f_}: not a link to the job\'s')
                    continue
                try:
                    with open(os.path.join(s, f_), **_OPEN) as fh:
                        rows_s = [r for r in csv.reader(fh) if r]
                    with open(os.path.join(d, f_), **_OPEN) as fh:
                        rows_v = [r for r in csv.reader(fh) if r]
                except (OSError, csv.Error) as x:
                    bad.append(f'{name}/{e}/{f_}: unreadable ({x})')
                    continue
                i = cut_dirs[e]
                want = [r for r in rows_s if len(r) > i and _WINDOW.match(r[i]) and chosen(r[i][:10], night, mode)]
                if rows_v != want:
                    bad.append(f'{name}/{e}/{f_}: {len(rows_v)} rows in the view, {len(want)} chosen rows in the job')
                nrows += len(rows_v)
                nfiles += 1
            extra = sorted(set(os.listdir(d)) - {f_ for f_ in os.listdir(s) if not _LEFT_OUT.search(f_)}) if os.path.isdir(d) else ['(none)']
            if extra:
                bad.append(f'{name}/{e}: {len(extra)} entries the job does not hold, e.g. {extra[:3]}')
        elif e in records:
            try:
                hs, rows_s = _parsed(s)
                hv, rows_v = _parsed(d)
            except (OSError, csv.Error) as x:
                bad.append(f'{name}/{e}: unreadable ({x})')
                continue
            i = hs.index('date') if 'date' in hs else None
            want = [r for r in rows_s if i is not None and len(r) > i and _WINDOW.match(r[i])
                    and chosen(r[i][:10], night, mode)]
            other = [r for r in rows_v if i is None or len(r) <= i or not chosen(r[i][:10], night, mode)]
            if hs != hv or rows_v != want or other:
                bad.append(f'{name}/{e}: {len(rows_v)} rows in the view, {len(want)} chosen rows in the job, '
                           f'{len(other)} of another night')
            nrows += len(rows_v)
            nfiles += 1
        elif e == 'candidates' and os.path.isdir(s):
            want = sorted(n for n in os.listdir(s) if _CAND.match(n) and chosen(_CAND.match(n).group(1), night, mode))
            got = sorted(os.listdir(d)) if os.path.isdir(d) else None
            if got != want or any(not _is_link_to(os.path.join(d, n), os.path.join(s, n)) for n in want):
                bad.append(f'{name}/candidates: {None if got is None else len(got)} in the view, {len(want)} chosen in the job')
            ncand += len(want)
        elif _LEFT_OUT.search(e):
            if os.path.lexists(d):
                bad.append(f'{name}/{e}: a lock or temporary file in the view')
        elif not _is_link_to(d, s):
            bad.append(f'{name}/{e}: not a link to the job\'s')
    for e in sorted(os.listdir(job)):
        if e != 'transients' and not _is_link_to(os.path.join(v, e), os.path.join(job, e)):
            bad.append(f'{name}/{e}: not a link to the job\'s')
    return nrows, nfiles, ncand


def deep_attempt_view(dst, low, a):
    """The view's path of a deep attempt {cell, stokes, node, att}: <dst>/<low>_collect_<node>/attempts/<cell>_<S>_<att>."""
    return os.path.join(dst, f'{low}_collect_{a["node"]}', 'attempts', f'{a["cell"]}_{a["stokes"]}_{a["att"]}')


def frame_stokes(job, label, night):
    """{record name: {Stokes}} of the rows of ``night`` in a job's DEEP_FRAME_RECORDS (its own run directory; an absent
    record holds none): the Stokes the job holds a frame of the night of. REFUSES (ViewRefusal) a record read_record
    cannot place or one without a `stokes` column."""
    out = {}
    for e in DEEP_FRAME_RECORDS:
        p = os.path.join(run_dir(job, label), e)
        if not os.path.isfile(p):
            continue
        hdr, rows = read_record(p)
        cols = next(csv.reader([hdr]))
        if 'stokes' not in cols:
            raise ViewRefusal(f'{p}: no `stokes` column (columns {cols[:6]}...)')
        i = cols.index('stokes')
        out[e] = {r[i] if len(r) > i else '' for r in csv.reader([ln for d, ln in rows if d == night])}
    return out


def has_frame(job, label, night, stokes):
    """Whether a job's own run directory holds a frame of ``night`` of ``stokes`` (frame_stokes)."""
    return any(stokes in v for v in frame_stokes(job, label, night).values())


def _left(a):
    return dict(cell=a['cell'], stokes=a['stokes'], node=a['node'], att=a['att'], dir=os.path.abspath(a['dir']),
                why=NO_FRAME)


def build_deep(attempts, dst, label, night, mode='night'):
    """The view of an hour's published deep attempts ([{cell, stokes, node, att, dir}], the shared resolver's) under
    ``dst`` (a new directory): each attempt cut to the night (build_job with DEEP_RECORDS and DEEP_CUT_DIRS), each
    node's DEEP_NODE_LINKS linked from the collect node directory that holds a viewed attempt, and the search state
    <dst>/_state/ published_<S>.csv naming the viewed attempts (one row `cell,node,att` each). In mode 'night' an
    attempt without a frame of the night (has_frame) is left out, and listed in the record's `left_out` ({<cell>_<S>:
    {cell, stokes, node, att, dir, why}}, why NO_FRAME). Writes <dst>/night_view.json; returns it. REFUSES an attempt
    given twice for a (cell, Stokes), an attempt outside <root>/<label lower>_collect_<node>/attempts/, two attempts of
    one node from different collect roots, and (NoFrame, before anything is written) a night of which no attempt holds a
    frame."""
    _check(night, mode)
    dst, low = os.path.abspath(dst), label.lower()
    if not attempts:
        raise ViewRefusal('no published attempt to view')
    keys = [(a['cell'], a['stokes']) for a in attempts]
    if len(set(keys)) != len(keys):
        raise ViewRefusal(f'an attempt given twice for a (cell, Stokes): {sorted(k for k in set(keys) if keys.count(k) > 1)[:3]}')
    nodes = {}
    for a in attempts:
        d = os.path.normpath(os.path.abspath(a['dir']))
        node_dir = os.path.dirname(os.path.dirname(d))
        if (os.path.basename(d) != f'{a["cell"]}_{a["stokes"]}_{a["att"]}' or os.path.basename(os.path.dirname(d)) != 'attempts'
                or os.path.basename(node_dir) != f'{low}_collect_{a["node"]}'):
            raise ViewRefusal(f'{d} is not <root>/{low}_collect_{a["node"]}/attempts/{a["cell"]}_{a["stokes"]}_{a["att"]}')
        if nodes.setdefault(a['node'], node_dir) != node_dir:
            raise ViewRefusal(f'node {a["node"]}: attempts in two collect roots ({nodes[a["node"]]}, {node_dir}): one view root '
                              f'cannot name both')
    if os.path.lexists(dst):
        raise ViewRefusal(f'{dst} exists (a view is built once, in a new directory)')
    left = {}
    if mode == 'night':                                     # the night-pass gap (OPTB_CATALOG_PLAN 2e)
        left = {f'{a["cell"]}_{a["stokes"]}': _left(a) for a in attempts
                if not has_frame(a['dir'], label, night, a['stokes'])}
        attempts = [a for a in attempts if f'{a["cell"]}_{a["stokes"]}' not in left]
        if not attempts:
            raise NoFrame(f'none of the {len(left)} attempts holds a frame of the night {night} ({NO_FRAME}: no row '
                          f'of the night of its Stokes in {" or ".join(DEEP_FRAME_RECORDS)})', left)
    os.makedirs(dst)
    rec = {'kind': 'deep', 'night': night, 'mode': mode, 'label': label,
           'utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), 'attempts': {}, 'left_out': left}
    viewed_nodes = {a['node'] for a in attempts}
    try:
        for node, node_dir in sorted(nodes.items()):
            if node not in viewed_nodes:
                continue
            for e in DEEP_NODE_LINKS:
                if os.path.isdir(os.path.join(node_dir, e)):
                    os.makedirs(os.path.join(dst, f'{low}_collect_{node}'), exist_ok=True)
                    os.symlink(os.path.join(node_dir, e), os.path.join(dst, f'{low}_collect_{node}', e))
        state = os.path.join(dst, STATE)
        os.makedirs(state)
        for st in ('V', 'I'):
            rows = sorted((a['cell'], a['node'], a['att']) for a in attempts if a['stokes'] == st)
            with open(os.path.join(state, f'published_{st}.csv'), 'w') as f:
                f.writelines(f'{c},{n},{t}\n' for c, n, t in rows)
        for a in sorted(attempts, key=lambda a: (a['stokes'], a['cell'])):
            v = deep_attempt_view(dst, low, a)
            j = build_job(a['dir'], v, label, night, mode, DEEP_RECORDS, DEEP_CUT_DIRS)
            rec['attempts'][f'{a["cell"]}_{a["stokes"]}'] = dict(j, cell=a['cell'], stokes=a['stokes'], node=a['node'],
                                                                 att=a['att'], dir=os.path.abspath(a['dir']), view=v)
    except BaseException:                                   # a refused or failed build leaves no partial view
        shutil.rmtree(dst, ignore_errors=True)
        raise
    rec['rows'] = {n: [sum(j['records'].get(n, [0, 0])[k] for j in rec['attempts'].values()) for k in (0, 1)]
                   for n in DEEP_RECORDS}
    rec['candidates'] = [sum(j['candidates'][k] for j in rec['attempts'].values()) for k in (0, 1)]
    tmp = os.path.join(dst, MANIFEST + '.tmp')
    with open(tmp, 'w') as f:
        json.dump(rec, f, indent=1)
    os.replace(tmp, os.path.join(dst, MANIFEST))
    return rec


def verify_deep(dst):
    """The content test of a deep view (build_deep): (ok, record rows in the view, detail). Every attempt as _verify_job
    judges a job (DEEP_RECORDS, DEEP_CUT_DIRS), and the state names exactly the viewed attempts. In mode 'night' every
    viewed attempt's view holds a frame of the night and every left-out attempt's own directory holds none (read again),
    a left-out attempt is neither viewed nor in the view's tree; in mode 'without' nothing is left out."""
    dst = os.path.abspath(dst)
    try:
        with open(os.path.join(dst, MANIFEST)) as f:
            rec = json.load(f)
        night, mode, label = rec['night'], rec['mode'], rec['label']
        _check(night, mode)
        if rec.get('kind') != 'deep':
            raise ValueError('not a deep view')
        left = rec['left_out']
        if not isinstance(left, dict):
            raise ValueError('left_out is not an object')
    except (OSError, ValueError, KeyError, ViewRefusal) as e:
        return False, 0, f'{dst}: no readable deep {MANIFEST} ({e})'
    bad, nrows, nfiles, ncand = [], 0, 0, 0
    if mode != 'night' and left:
        bad.append(f'{len(left)} attempts left out in mode {mode}')
    for name, a in sorted(rec['attempts'].items()):
        try:
            nr, nf, nc = _verify_job(a['dir'], a['view'], name, label, night, mode, bad, DEEP_RECORDS, DEEP_CUT_DIRS)
        except OSError as x:
            bad.append(f'{name}: unreadable ({x})')
            continue
        nrows, nfiles, ncand = nrows + nr, nfiles + nf, ncand + nc
        try:
            if mode == 'night' and not has_frame(a['view'], label, night, a['stokes']):
                bad.append(f'{name}: viewed without a frame of the night ({NO_FRAME})')
        except (OSError, ViewRefusal) as x:
            bad.append(f'{name}: frames unreadable ({x})')
    low = label.lower()
    for name, a in sorted(left.items()):
        try:
            if name in rec['attempts'] or name != f'{a["cell"]}_{a["stokes"]}' or a.get('why') != NO_FRAME:
                bad.append(f'{name}: left out, and viewed or misnamed')
            elif os.path.lexists(deep_attempt_view(dst, low, a)):
                bad.append(f'{name}: left out, and in the view\'s tree')
            elif has_frame(a['dir'], label, night, a['stokes']):
                bad.append(f'{name}: left out ({NO_FRAME}), and its directory holds a frame of the night now')
        except (OSError, KeyError, TypeError, AttributeError, ViewRefusal) as x:
            bad.append(f'{name}: left out, unreadable ({type(x).__name__}: {x})')
    for st in ('V', 'I'):
        try:
            with open(os.path.join(dst, STATE, f'published_{st}.csv')) as f:
                got = sorted(tuple(ln.strip().split(',')) for ln in f if ln.strip())
        except OSError as x:
            bad.append(f'state {st}: unreadable ({x})')
            continue
        want = sorted((a['cell'], a['node'], a['att']) for a in rec['attempts'].values() if a['stokes'] == st)
        if got != want:
            bad.append(f'state {st}: {len(got)} rows, {len(want)} viewed attempts')
    detail = (f'{len(rec["attempts"])} attempts, {"the night" if mode == "night" else "every night except"} {night}: {nfiles} '
              f'record files with {nrows} rows, {ncand} candidate directories; {len(left)} left out ({NO_FRAME})'
              + (f'; {len(bad)} defects, e.g. {bad[:3]}' if bad else ''))
    return not bad, nrows, detail


def main(argv):
    if len(argv) == 7 and argv[0] == 'build':
        try:
            rec = build(*argv[1:])
        except ViewRefusal as e:
            print(f'NIGHT-VIEW REFUSING: {e}')
            return 2
        print(f"NIGHT-VIEW built {argv[2]}: {len(rec['jobs'])} jobs, rows kept of rows "
              + ', '.join(f'{n} {v[1]} of {v[0]}' for n, v in rec['rows'].items())
              + f"; candidates {rec['candidates'][1]} of {rec['candidates'][0]}")
        argv = ['verify', argv[2]]
    if len(argv) == 2 and argv[0] == 'verify':
        ok, n, detail = verify(argv[1])
        print(f"NIGHT-VIEW content test {'PASS' if ok else 'FAIL'}: {detail}")
        return 0 if ok else 2
    print('usage: night_view.py build <search dir> <view dir> <LST> <label> <night YYYY-MM-DD> <night|without>\n'
          '       night_view.py verify <view dir>')
    return 2


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
