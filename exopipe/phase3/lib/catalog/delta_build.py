"""PER-HOUR 10-minute catalog build, the night's delta: the file work around the builder (Gregg 2026-11-13, answer 3 of
R-GREGG-20261113-SPEEDUP-CHECKIN-TEN-ANSWERS: "the builder runs only on the sources the new night touches, with its statistics
frozen from the last all-nights build, and writes a delta rather than a whole new catalog").

The builder itself runs through lib/catalog/wraps/builder_grouping.py in its mode `delta` (FROZEN STATISTICS there). This module
holds what lib/catalog/tier_sublst._build_delta does before and after that run, as plain functions on directories so that they
are tested without a chain (tests/test_catalog_delta_build.py):

  assemble(build_dir, frozen_from, night_dirs, keys, tag)
      the delta build directory: per key the all-nights selected_<K>.csv with the selected rows of every appended night after
      it; the all-nights v_deep_images.csv (the wrap refuses another image table than the record's); the window-tie table and,
      for the veto build, the leak-veto tables, each the all-nights rows plus the nights'.
  content_test(cat_dir, night_cands, vetoed=(), omitted=(), omission=None)
      the stage's content test on one delta catalog directory.
  key_content_test(cat_dir, build_selected, night_cands, omission, vetoed=())
      that test as the stage runs it per hour and key: the night's detections in OMIT cells of the deep omission read by the
      stage itself over the build's input, then content_test.

RULES. The all-nights rows keep their bytes and their order; the appended rows follow SORTED BY cand_id, whatever the order of the
night directories, so a delta does not depend on the order in which nights arrived (ruling (2) of
R-GREGG-20261112-PER-HOUR-STEPS-SIX-RULINGS). A detection named twice (a night that is already in the all-nights build, or a
night directory given twice) REFUSES: a night is appended once. A table whose header differs from the all-nights table's REFUSES.
Nothing here judges a detection: no row is dropped, changed or re-verdicted.
"""
import collections
import csv
import glob
import hashlib
import io
import json
import os
import shutil
import time

from exopipe.phase3.core import placement

SELECTED = 'selected_{key}.csv'
IMAGES = 'v_deep_images.csv'
PERTIE = os.path.join('pertie', 'pertie_detections.csv')
LEAKVETO = 'leakveto'
DELTA_RECORD = 'builder_delta.json'            # written by the builder wrap in its mode `delta`
FROZEN_RECORD = 'builder_frozen.json'          # written by the builder wrap in its mode `record` (the all-nights build)


class DeltaRefusal(Exception):
    """A night's delta build that must not run (its message ends with REFUSING)."""


def _lines(path):
    """(header line, data lines, line terminator, cand_id per data line) of a CSV table with one record per line."""
    with open(path, newline='') as f:
        text = f.read()
    term = '\r\n' if '\r\n' in text else '\n'
    lines = [ln[:-1] if ln.endswith('\r') else ln for ln in text.split('\n')]
    while lines and lines[-1] == '':
        lines.pop()
    if not lines:
        raise DeltaRefusal(f'{path} is empty (no header) - REFUSING')
    recs = list(csv.reader(lines))
    if len(recs) != len(lines):
        raise DeltaRefusal(f'{path}: {len(lines)} lines but {len(recs)} records (a field spans lines): the delta build appends '
                           f'whole lines - REFUSING')
    head = recs[0]
    if 'cand_id' not in head:
        raise DeltaRefusal(f'{path} has no cand_id column - REFUSING')
    i = head.index('cand_id')
    short = [n for n, r in enumerate(recs[1:], 2) if len(r) != len(head)]
    if short:
        raise DeltaRefusal(f'{path}: line {short[0]} has another number of fields than the header ({len(short)} such lines) - '
                           f'REFUSING')
    return lines[0], lines[1:], term, [r[i] for r in recs[1:]]


def _merged(base, nights, what, groups=False):
    """(text, result) of merge, nothing written. groups: a table of several lines per detection (the conformance read's frame
    table): a detection's lines are all in ONE table and keep their order there; the appended groups follow sorted by cand_id."""
    head, rows, term, ids = _lines(base)
    seen = dict.fromkeys(ids, base)
    if len(seen) != len(ids) and not groups:
        raise DeltaRefusal(f'{what}: {base} names a detection twice - REFUSING')
    add, per = [], {}
    for p in nights:
        h, r, _t, i = _lines(p)
        if h != head:
            raise DeltaRefusal(f'{what}: the header of {p} differs from the all-nights table\'s ({base}): tables of another '
                               f'code version are not appended - REFUSING')
        for c, ln in zip(i, r):
            if c in seen and not (groups and seen[c] == p):
                raise DeltaRefusal(f'{what}: detection {c} of {p} is already in {seen[c]}: a night is appended once, and a '
                                   f'night that is in the all-nights build is not appended - REFUSING')
            seen[c] = p
            add.append((c, ln))
        per[p] = len(r)
    if groups:
        add.sort(key=lambda x: x[0])                   # stable: a detection's lines keep their order
    else:
        add.sort()
    return (term.join([head] + rows + [ln for _c, ln in add]) + term,
            dict(base=len(rows), nights=per, appended=[c for c, _ln in add]))


def merge(base, nights, out, what):
    """Write ``out`` = the table ``base`` (bytes of its lines and their order kept) followed by the rows of the tables ``nights``
    sorted by cand_id. Returns dict(base=rows, nights={path: rows}, appended=[cand_id, ...]). Refuses on a header that differs
    or a cand_id named twice."""
    text, res = _merged(base, nights, what)
    _put(out, text)
    return res


def merge_keyed(base, nights, out, cols, what):
    """merge for a table without a cand_id (the image table: one row per LST, band, Stokes and window): ``out`` = the lines
    of ``base`` followed by the rows of ``nights`` sorted by their ``cols`` values. A row whose ``cols`` values an earlier
    table holds REFUSES (a window is listed once). Returns dict(base=rows, appended=rows)."""
    def read(p):
        with open(p, newline='') as f:
            text = f.read()
        term = '\r\n' if '\r\n' in text else '\n'
        lines = [ln[:-1] if ln.endswith('\r') else ln for ln in text.split('\n')]
        while lines and lines[-1] == '':
            lines.pop()
        recs = list(csv.reader(lines))
        if not lines or len(recs) != len(lines) or any(c not in recs[0] for c in cols):
            raise DeltaRefusal(f'{what}: {p} is empty, holds a field that spans lines, or lacks one of the columns {cols} - '
                               f'REFUSING')
        ix = [recs[0].index(c) for c in cols]
        return lines[0], lines[1:], term, [tuple(r[i] for i in ix) for r in recs[1:]]
    head, rows, term, keys = read(base)
    seen, add = dict.fromkeys(keys, base), []
    if len(seen) != len(keys):
        raise DeltaRefusal(f'{what}: {base} lists a row twice by {cols} - REFUSING')
    for p in nights:
        h, r, _t, k = read(p)
        if h != head:
            raise DeltaRefusal(f'{what}: the header of {p} differs from the all-nights table\'s ({base}) - REFUSING')
        for key, ln in zip(k, r):
            if key in seen:
                raise DeltaRefusal(f'{what}: the row {key} of {p} is already in {seen[key]} - REFUSING')
            seen[key] = p
            add.append((key, ln))
    add.sort()
    _put(out, term.join([head] + rows + [ln for _k, ln in add]) + term)
    return dict(base=len(rows), appended=len(add))


def _pertie_of(d):
    for p in (os.path.join(d, PERTIE), os.path.join(d, 'pertie_detections.csv')):
        if os.path.exists(p):
            return p
    raise DeltaRefusal(f'no window-tie table (pertie/pertie_detections.csv) in {d} - REFUSING')


def _plan(frozen_from, night_dirs, keys, tag):
    """The delta build directory of assemble as TEXTS, nothing written: dict(selected={key: (text, merge result)},
    images=path, pertie=(text, result), leakveto={file: (text, result)}, vetoed=[cand_id, ...], digest={key: sha1}).
    ``digest[key]`` names everything a delta build of the key reads from the directory: the key's selected rows, the
    window-tie table, the image table and (veto build) the leak-veto tables. Two delta builds with one digest, one frozen
    record and one grouping read the same input."""
    frozen_from = os.path.abspath(frozen_from)
    nights = [os.path.abspath(d) for d in night_dirs]
    if len(set(nights)) != len(nights):
        raise DeltaRefusal(f'a night directory is named twice ({nights}) - REFUSING')
    if frozen_from in nights:
        raise DeltaRefusal(f'the all-nights catalog directory {frozen_from} is named as a night directory - REFUSING')
    P = dict(selected={}, leakveto={}, vetoed=[])
    for k in keys:
        name = SELECTED.format(key=k)
        base = os.path.join(frozen_from, name)
        have = [os.path.join(d, name) for d in nights if os.path.exists(os.path.join(d, name))]
        if not os.path.exists(base):
            n = sum(len(_lines(p)[1]) for p in have)
            if n:
                raise DeltaRefusal(f'{frozen_from} holds no {name} but the appended nights hold {n} selected row(s) of that key: '
                                   f'the all-nights build made no catalog (and no frozen record) for it - build all nights '
                                   f'again - REFUSING')
            continue
        P['selected'][k] = _merged(base, have, name)
    P['images'] = os.path.join(frozen_from, IMAGES)
    if not os.path.exists(P['images']):
        raise DeltaRefusal(f'{P["images"]} is missing: the delta build reads the all-nights image table - REFUSING')
    P['pertie'] = _merged(_pertie_of(frozen_from), [_pertie_of(d) for d in nights], 'window-tie table')
    if tag == 'veto':
        base_lv = os.path.join(frozen_from, LEAKVETO)
        if not glob.glob(os.path.join(base_lv, 'leakveto_*.csv')):
            raise DeltaRefusal(f'{base_lv} holds no leak-veto table: the all-nights veto build has none to stand on - REFUSING')
        names = sorted({os.path.basename(p) for d in [frozen_from] + nights
                        for p in glob.glob(os.path.join(d, LEAKVETO, 'leakveto_*.csv'))})
        for n in names:
            src = [os.path.join(d, LEAKVETO, n) for d in [frozen_from] + nights if os.path.exists(os.path.join(d, LEAKVETO, n))]
            # a cell only a night has a table for: the night's first table is the base (nothing frozen to keep in order)
            P['leakveto'][n] = _merged(src[0], src[1:], f'leak-veto table {n}')
            P['vetoed'] += [r['cand_id'] for r in csv.DictReader(io.StringIO(P['leakveto'][n][0], newline='')) if r.get('veto')]
    sha = lambda t: hashlib.sha1(t.encode()).hexdigest()      # noqa: E731
    common = ([f'tag:{tag}', f'images:{_sha1(P["images"])}', f'pertie:{sha(P["pertie"][0])}']
              + [f'leakveto:{n}:{sha(t)}' for n, (t, _r) in sorted(P['leakveto'].items())])
    P['digest'] = {k: sha('\n'.join([f'key:{k}', f'selected:{sha(t)}'] + common)) for k, (t, _r) in P['selected'].items()}
    return P


def inputs(frozen_from, night_dirs, keys, tag):
    """What a delta build of each key would read, WITHOUT writing a build directory: {key: dict(digest, base=all-nights rows,
    appended=[cand_id of every appended selected row])} (the digest is assemble's)."""
    P = _plan(frozen_from, night_dirs, keys, tag)
    return {k: dict(digest=P['digest'][k], base=r['base'], appended=r['appended']) for k, (_t, r) in P['selected'].items()}


def assemble(build_dir, frozen_from, night_dirs, keys, tag):
    """Make the delta build directory ``build_dir`` (removed first when it exists: it is this stage's own side directory) from
    the all-nights catalog directory ``frozen_from`` and the catalog directories ``night_dirs`` of the nights appended since.
    ``keys``: the split keys to assemble (those with a selected file in the all-nights directory are written; a key the
    all-nights directory does not hold REFUSES when a night holds rows of it: there is no frozen record to judge them by).
    ``tag``: 'noveto' or 'veto' (the veto build also gets the merged leak-veto tables).
    Returns dict(selected={key: merge result}, pertie=merge result, leakveto={file: merge result}, vetoed=[cand_id, ...],
    digest={key: what the key's build reads (see _plan)})."""
    P = _plan(frozen_from, night_dirs, keys, tag)
    if os.path.lexists(build_dir):
        shutil.rmtree(build_dir)
    os.makedirs(build_dir)
    for k, (text, _r) in P['selected'].items():
        _put(os.path.join(build_dir, SELECTED.format(key=k)), text)
    shutil.copyfile(P['images'], os.path.join(build_dir, IMAGES))
    _put(os.path.join(build_dir, PERTIE), P['pertie'][0])
    for n, (text, _r) in P['leakveto'].items():
        _put(os.path.join(build_dir, LEAKVETO, n), text)
    return dict(selected={k: r for k, (_t, r) in P['selected'].items()}, pertie=P['pertie'][1],
                leakveto={n: r for n, (_t, r) in P['leakveto'].items()}, vetoed=P['vetoed'], digest=P['digest'])


def content_test(cat_dir, night_cands, vetoed=(), omitted=(), omission=None, held=()):
    """The stage's content test on one delta catalog directory (source_catalogs_<tag>_<K> of a night):
      - builder_delta.json is there and names the touched identities;
      - every source of the master tables is a source of a touched identity (no untouched source is in a delta);
      - every selected detection of the night (``night_cands``) is a member of exactly ONE source of the delta, or is in a
        removed table of the delta, or (veto build) is vetoed by the merged leak-veto tables (``vetoed``) and then a member
        of none, or lies in an OMIT cell of the deep omission the build followed (``omitted``: the stage's own reading of
        the table over the build's input, grouping_stage.omitted_in; the runner drops those rows before the builder, as
        every 10-minute design-B build does, wraps/builder_grouping.py) and then is a member of none, or was removed by the
        delta of a night appended before (``held``: the stage's own list of those, where one delta holds all the nights) and is
        named so in the record (its held) and then is a member of none: an earlier verdict stands;
      - an OMIT-cell detection is in no removed table either: the builder never reads an OMIT row, so one in a table the
        builder removed it to was read by the builder;
      - the night's detections the delta record names as dropped by the deep omission (its omission.dropped_cand_ids) are
        exactly the night's ``omitted`` detections: the builder dropped what the stage reads in the table, no more, no less;
      - with ``omission`` (the wraps/builder_grouping.Omission the stage read and handed the builder), the record's omission
        names that table and its coverage record (Omission.same): the builder dropped under the table the stage reads. A
        record without an omission (null) then fails.
    Returns (ok, detail, counts)."""
    night_cands, vetoed, omitted = set(night_cands), set(vetoed), set(omitted)
    rec = os.path.join(cat_dir, DELTA_RECORD)
    if not os.path.exists(rec):
        return False, f'no {DELTA_RECORD} in {cat_dir}', {}
    with open(rec) as f:
        dl = json.load(f)
    touched = {(b, s) for t in dl.get('touched', []) for b, s, _n in t.get('sources', [])}
    member_of, sources, untouched = {}, 0, []
    for p in sorted(glob.glob(os.path.join(cat_dir, '*_source_members.csv'))):
        band = os.path.basename(p)[:-len('_source_members.csv')]
        with open(p, newline='') as f:
            for r in csv.DictReader(f):
                member_of.setdefault(r['cand_id'], set()).add((band, r['source_id']))
    for p in sorted(glob.glob(os.path.join(cat_dir, '*_sources_master.csv'))):
        band = os.path.basename(p)[:-len('_sources_master.csv')]
        with open(p, newline='') as f:
            for r in csv.DictReader(f):
                sources += 1
                if (band, r['source_id']) not in touched:
                    untouched.append(f'{band} {r["source_id"]}')
    removed = set()
    for p in glob.glob(os.path.join(cat_dir, '*_removed.csv')):
        with open(p, newline='') as f:
            removed |= {r.get('cand_id', '') for r in csv.DictReader(f)}
    twice = sorted(c for c in night_cands if len(member_of.get(c, ())) > 1)
    back = sorted(c for c in night_cands & vetoed if c in member_of)
    omit = night_cands & omitted
    dropped = night_cands & set((dl.get('omission') or {}).get('dropped_cand_ids') or ())
    omit_member = sorted(c for c in omit if c in member_of)
    omit_removed = sorted(omit & removed)
    other_table = omission is not None and not omission.same(dl.get('omission'))
    unrecorded, undecided = sorted(omit - dropped), sorted(dropped - omit)
    earlier = night_cands & set(held) & set(dl.get('held') or {})
    held_member = sorted(c for c in earlier if c in member_of)
    lost = sorted(c for c in night_cands - vetoed - omit - earlier if c not in member_of and c not in removed)
    counts = dict(sources=sources, touched_identities=len(dl.get('touched', [])), new_detections=dl.get('new_detections'),
                  night_selected=len(night_cands), night_members=len([c for c in night_cands if c in member_of]),
                  night_removed=len([c for c in night_cands if c not in member_of and c in removed]),
                  night_vetoed=len(night_cands & vetoed), untouched_sources=len(untouched), in_two_sources=len(twice),
                  vetoed_but_member=len(back), in_neither=len(lost), night_omitted=len(omit),
                  omitted_but_member=len(omit_member), omitted_but_removed=len(omit_removed),
                  omission_mismatch=len(unrecorded) + len(undecided), omission_table_differs=int(other_table),
                  held=len(earlier), held_but_member=len(held_member))
    ok = not (untouched or twice or back or lost or held_member or omit_member or omit_removed or unrecorded or undecided or other_table)
    detail = (f'{sources} source(s) of {counts["touched_identities"]} touched identities; of the night\'s {len(night_cands)} '
              f'selected detection(s) {counts["night_members"]} are members of a delta source, {counts["night_removed"]} are in a '
              f'removed table, {counts["night_vetoed"]} are leak-vetoed, {counts["night_omitted"]} are in OMIT cells of the '
              f'deep omission (dropped before the builder)'
              + (f', {len(earlier)} were removed by the delta of an earlier night' if earlier else ''))
    if not ok:
        detail += (f'; FAILED: sources of no touched identity {untouched[:5]}, detections in two sources {twice[:5]}, vetoed '
                   f'detections that are members {back[:5]}, detections in neither a source nor a removed table {lost[:5]}, '
                   f'OMIT-cell detections that are members {omit_member[:5]}, OMIT-cell detections in a removed table '
                   f'{omit_removed[:5]}, OMIT-cell detections the delta record does not name as dropped {unrecorded[:5]}, '
                   f'detections the delta record names as dropped that are in no OMIT cell {undecided[:5]}, detections an earlier '
                   f'night\'s delta removed that are members {held_member[:5]}')
        if other_table:
            ro = dl.get('omission') or {}
            detail += (f'; the delta record\'s deep omission {ro.get("path") or "(none)"} (sha256 '
                       f'{str(ro.get("sha256") or "-")[:12]}, coverage record {str(ro.get("cells_sha256") or "-")[:12]}) is '
                       f'not the table the stage read {omission.path} (sha256 {omission.sha256[:12]}, coverage record '
                       f'{omission.cells_sha256[:12]})')
    return ok, detail, counts


def key_content_test(cat_dir, build_selected, night_cands, omission, vetoed=()):
    """The stage's content test of one delta catalog directory as tier_sublst._build_delta runs it (per hour and key, both
    tags): the night's detections ``night_cands`` that lie in OMIT cells of the deep omission ``omission`` (the
    wraps/builder_grouping.Omission the stage read and handed the builder), read by the stage itself over the build's input
    ``build_selected`` (grouping_stage.omitted_in: the row's cand_id, Stokes and LST, the test GS.covers applies), then
    content_test with them and the table. Returns content_test's (ok, detail, counts), counts with omission_refused: a
    detection of a cell the table does not decide, or a cand_id that names no cell, is ok False with that S-G28 refusal as
    the detail (counts omission_refused 1) - never a pass."""
    from exopipe.phase3.lib.catalog import grouping_stage as GS
    try:
        omitted = GS.omitted_in(build_selected, night_cands, omission)
    except GS.StageRefusal as e:
        return False, f'{e}', dict(omission_refused=1)
    ok, detail, counts = content_test(cat_dir, night_cands, vetoed=vetoed, omitted=omitted, omission=omission)
    return ok, detail, dict(counts, omission_refused=0)


# =====================================================================================================================
# THE CATALOG VIEW of an LST hour (per-hour page append, design 2.3a of PER_HOUR_GAP_DESIGNS_20261111.md, stages 1 and 2)
#
# A delta holds only the sources of the touched identities. Pages, the cumulative product and the email need the hour's WHOLE
# catalog as it stands now: the all-nights tables with every row of a touched identity replaced by the newest delta's rows (a
# delta is cumulative since the all-nights build). view_catalog writes that directory for one key, in the layout of an
# all-nights catalog directory, so every reader of a catalog directory reads a view unchanged. A key without a delta is
# viewed as the all-nights tables themselves, and only under a CERTIFICATE (certificate, below) that the present grouping
# touches none of its detections.
#
# RULES. Which row a delta replaces is decided by DETECTIONS and the present grouping table, never by names: a row is
# replaced when the identity that now holds its detection (a source row's best detection, a member row's or a removed
# detection's own) is a touched identity. A delta row of an identity that is not touched REFUSES. Rows of untouched identities
# keep every value; a survivors table is put back in the builder's order (falling |best S/N|; equal values keep the all-nights
# order, a delta row after them) and its `rank` and `review_dir` are numbered again as the builder numbers them
# (build_source_catalogs_v3.py:1103-1108), in the survivors table and in the master table's `review_dir`. A view of a
# catalog with no touched identity is byte-identical to the all-nights catalog (tested). Nothing here judges a detection.
# =====================================================================================================================
VIEW_RECORD = 'catalog_view.json'              # in a view's catalog directory: what it was made from
PROVENANCE = 'grouping_table.json'             # the builder runner's provenance (wraps/builder_grouping.PROVENANCE)
VIEW_ROWS = 'builder_view.json'                # in a view's catalog directory: its detections' grouping (a record's `rows` form)
SURVIVORS, MASTER = '_sources_survivors.csv', '_sources_master.csv'
CARRIED = ('E_params.json', 'README_source_catalogs.txt')    # the all-nights build's, carried: the frozen statistics in force


def _sha256(path):
    with open(path, 'rb') as f:
        return hashlib.sha256(f.read()).hexdigest()


def _sha1(path):
    with open(path, 'rb') as f:
        return hashlib.sha1(f.read()).hexdigest()


def read_grouping(table):
    """({cand_id: row}, {multiples_id: [rows]}, sha1, sha256) of a grouping table. ONE read: digests and rows are the same
    bytes."""
    with open(table, 'rb') as f:
        data = f.read()
    T, mg = {}, {}
    for r in csv.DictReader(io.StringIO(data.decode('utf-8'), newline='')):
        if r['cand_id'] in T:
            raise DeltaRefusal(f'{table}: cand_id {r["cand_id"]} twice - REFUSING')
        T[r['cand_id']] = r
        mg.setdefault(r['multiples_id'], []).append(r)
    return T, mg, hashlib.sha1(data).hexdigest(), hashlib.sha256(data).hexdigest()


def certificate(record, grouping, table_path, lst='', key=''):
    """Whether the build that wrote ``record`` (builder_frozen.json of an all-nights build, or builder_delta.json of a delta
    build: both hold, per input detection, the identity and the content digest of the multiples-level group it was built
    under) is UNTOUCHED by the grouping ``grouping`` (read_grouping's result for ``table_path``): every detection of the
    record is in the table, under the recorded identity, in a group whose digest (its detections with their identity,
    identity name, window, multiplicity and group name: wraps/builder_grouping.group_digest_of) is the recorded one. This is
    the builder's own test of a touched identity (its mode `delta`) made without running it; for an untouched build every
    catalog row is the row a build under this table writes. A table that holds FURTHER detections of the hour is not this
    function's business: a night's detections reach a catalog only through a delta build.
    Returns the certificate, a dict: ok, the record's path and sha1, both tables' digests, the hour and key, the counts, and up
    to 20 differing detections. A caller treats anything but ok True as 'build the delta or refuse', never as a pass."""
    with open(record, 'rb') as f:
        data = f.read()
    return _certificate(data, record, grouping, table_path, lst, key)


def _certificate(data, record, grouping, table_path, lst='', key=''):
    """certificate() on the record's bytes ``data`` (read ONCE by the caller: what is certified is what was hashed)"""
    from exopipe.phase3.lib.catalog.wraps import builder_grouping as BG
    T, mg, sha1, sha256 = grouping
    rec = json.loads(data.decode())
    rows = rec.get('rows')
    out = dict(version=1, ok=False, lst=lst, key=key, record=os.path.abspath(record),
               record_sha1=hashlib.sha1(data).hexdigest(),
               table_from=dict(rec.get('grouping_table') or {}),
               table_to=dict(path=os.path.abspath(table_path), sha1=sha1, sha256=sha256),
               detections=len(rows or ()), differing=0, examples=[])
    if not isinstance(rows, dict):
        out['why'] = 'the record holds no per-detection grouping (rows): written before the certificate existed - build again'
        return out
    digest, bad = {}, []
    for c in sorted(rows):
        was_id, was_dg = rows[c]
        e = T.get(c)
        if e is None:
            bad.append((c, 'not in the table'))
            continue
        m = e['multiples_id']
        if m not in digest:
            digest[m] = BG.group_digest_of(mg[m])
        if e['identity_id'] != was_id:
            bad.append((c, f'identity {was_id} -> {e["identity_id"]}'))
        elif digest[m] != was_dg:
            bad.append((c, f'multiples-level group of {e["identity_id"]} changed (members, a name or a multiplicity)'))
    out.update(ok=not bad, differing=len(bad), examples=[list(b) for b in bad[:20]])
    if bad:
        out['why'] = f'{len(bad)} of {len(rows)} detection(s) are grouped otherwise now'
    return out


def key_class(kind):
    """band -> True when a detection of that band belongs to the key class ``kind`` (sb | wb), by the configured split the
    builder's input is made with (catalog_select.SPLIT['sublst'], lib/catalog/tier_sublst.split): sb = the subband token in
    the band, wb = one of the wideband groups; a band of neither class is in no key."""
    from exopipe.phase3.config import CFG
    split = CFG.catalog_select.SPLIT['sublst']
    if kind == 'sb':
        return lambda b: split['sb'] in b
    return lambda b: b in tuple(split['wb'])


def standing(cat_dir, grouping, table_path, lst, key):
    """Whether the catalog directory ``cat_dir`` of LST ``lst`` (the table's `lst` value, e.g. 17h) and key ``key``
    (<Stokes>_<sb|wb>), built under ANOTHER grouping table, stands under the present one (``grouping``: read_grouping's result
    for ``table_path``). The test of the cumulative's one-table gate (lib/serve/sublst_build.grouping_mix), made here from
    the directory's own files; nothing stored is trusted but what is bound by a digest:
      1. the directory's record - builder_view.json of a view (a directory that holds catalog_view.json), builder_frozen.json
         of an all-nights build - is read ONCE, and its sha256 must be the one the directory's manifest names
         (catalog_view.json `view_record.sha256`; grouping_table.json `frozen_record_sha256`): a record of another build
         copied in, or a directory written before the binding existed, does not pass;
      2. certificate(record, present table) is ok: every detection of the record is in the present table under the recorded
         identity, in a multiples-level group of the recorded content;
      3. the populations are EQUAL: the detections the build read (the record's `rows` and `vetoed`) are exactly the present
         table's detections of this LST, Stokes and band class (key_class: the configured split of the builder's input),
         but for the table's detections the record lists in `removed` (removed before the builder by the selection or the
         ephemeris filter, with the reason; builder_grouping.removed_before_builder). A table that gained a detection of the
         hour (a new night) or lost one is not the one this directory was built from; an absence the record does not list
         refuses.
    Returns a dict: ok, the record's name, sha1 and sha256, both tables' digests, the counts of both directions, up to 3
    detections of each, and `why` when not ok. A caller treats anything but ok True as a refusal."""
    T, _mg, sha1, sha256 = grouping
    stokes, kind = key.split('_')
    view = os.path.exists(os.path.join(cat_dir, VIEW_RECORD))
    name, manifest = (VIEW_ROWS, VIEW_RECORD) if view else (FROZEN_RECORD, PROVENANCE)
    out = dict(version=1, ok=False, lst=lst, key=key, directory=os.path.abspath(cat_dir), record=name, manifest=manifest,
               table_to=dict(path=os.path.abspath(table_path), sha1=sha1, sha256=sha256))
    try:
        with open(os.path.join(cat_dir, manifest), 'rb') as f:
            m = json.loads(f.read().decode())
        want = ((m.get('view_record') or {}).get('sha256') if view else m.get('frozen_record_sha256')) or ''
        with open(os.path.join(cat_dir, name), 'rb') as f:
            data = f.read()
        rec = json.loads(data.decode())
    except (OSError, ValueError, AttributeError) as e:
        out['why'] = f'{manifest} or {name} is missing or unreadable ({e})'
        return out
    got = hashlib.sha256(data).hexdigest()
    out.update(record_sha1=hashlib.sha1(data).hexdigest(), record_sha256=got)
    if not want:
        out['why'] = (f'{manifest} names no sha256 of {name}: the directory was written before the cumulative could certify '
                      f'it')
        return out
    if got != want:
        out['why'] = f'{name} (sha256 {got[:12]}) is not the record {manifest} names (sha256 {want[:12]})'
        return out
    cert = _certificate(data, os.path.join(cat_dir, name), grouping, table_path, lst, key)
    out.update(table_from=cert['table_from'], regrouped=cert['differing'], regrouped_examples=cert['examples'][:3])
    rows, vetoed = rec.get('rows'), rec.get('vetoed')
    if not isinstance(rows, dict) or not isinstance(vetoed, list):
        out['why'] = f'{name} holds no per-detection grouping (rows) or no list of the vetoed detections'
        return out
    removed = rec.get('removed', {})
    if not isinstance(removed, dict):
        out['why'] = f'{name} holds a list of the detections removed before the builder that is not a mapping'
        return out
    known = set(rows) | set(vetoed)
    in_key = key_class(kind)
    try:
        here = {c for c, r in T.items() if r['lst'] == lst and r['stokes'] == stokes and in_key(r['band'])}
    except KeyError as e:
        out['why'] = f'the present grouping table {table_path} has no column {e} (lst, stokes and band are read)'
        return out
    # a detection of the table the build never read is accepted ONLY when the record lists it as removed before the
    # builder (selection / ephemeris, with the reason: DECISION-20261114-PR51-F4-RECORD-REMOVALS-BEFORE-BUILDER); an
    # unlisted absence refuses
    excused = sorted((here - known) & set(removed))
    only_table, only_record = sorted(here - known - set(removed)), sorted(known - here)
    out.update(record_detections=len(known), table_detections=len(here), only_in_table=len(only_table),
               only_in_record=len(only_record), only_in_table_examples=only_table[:3], only_in_record_examples=only_record[:3],
               removed_before_builder=len(excused), removed_examples=[[c, str(removed[c])[:120]] for c in excused[:3]])
    if only_table or only_record or cert.get('ok') is not True:
        out['why'] = (f'of the present table\'s {len(here)} detection(s) of {lst} {key}, {len(only_table)} are not in the '
                      f'record{" (" + ", ".join(only_table[:3]) + ")" if only_table else ""}; of the record\'s {len(known)}, '
                      f'{len(only_record)} are not among them{" (" + ", ".join(only_record[:3]) + ")" if only_record else ""}; '
                      f'{cert["differing"]} of the record\'s {cert["detections"]} kept detection(s) are missing or grouped '
                      f'otherwise now'
                      + (f' ({"; ".join(f"{c}: {w}" for c, w in cert["examples"][:3])})' if cert['examples'] else '')
                      + (f'; {cert["why"]}' if cert.get('why') and not cert['examples'] else ''))
        return out
    out['ok'] = True
    return out


def _read(path):
    """(header, rows, line terminator) of a CSV table. REFUSES a table that does not come back byte-for-byte when its parsed
    rows are written again: a view rewrites tables, and must not change a value it does not mean to change."""
    with open(path, newline='') as f:
        text = f.read()
    term = '\r\n' if '\r\n' in text else '\n'
    recs = list(csv.reader(io.StringIO(text, newline='')))
    if not recs:
        raise DeltaRefusal(f'{path} is empty (no header) - REFUSING')
    if _text(recs[0], recs[1:], term) != text:
        raise DeltaRefusal(f'{path}: its rows do not write back to the same bytes (quoting or line ends this module does not '
                           f'reproduce): not merged into a view - REFUSING')
    if any(len(r) != len(recs[0]) for r in recs[1:]):
        raise DeltaRefusal(f'{path}: a row has another number of fields than the header - REFUSING')
    return recs[0], recs[1:], term


def _text(head, rows, term):
    b = io.StringIO(newline='')
    w = csv.writer(b, lineterminator=term)
    w.writerow(head)
    w.writerows(rows)
    return b.getvalue()


def _put(path, text):
    os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
    # the directory's group and ACL, or the replaced file's (core/placement.py)
    with placement.atomic(path) as tmp, open(tmp, 'w', newline='') as f:
        f.write(text)


def _det_col(head, path):
    for c in ('best_cand_id', 'cand_id'):
        if c in head:
            return head.index(c)
    raise DeltaRefusal(f'{path}: neither a best_cand_id nor a cand_id column: a table this module cannot place by detection - '
                       f'REFUSING')


def _order_snr(head, rows, path):
    """rows in the builder's order: falling |best_snr|, equal values in the order given (a stable sort)."""
    i = head.index('best_snr')
    try:
        return sorted(rows, key=lambda r: -abs(float(r[i])))
    except ValueError:
        raise DeltaRefusal(f'{path}: a best_snr that is not a number - REFUSING')


def view_catalog(out, all_cat, delta_cat, grouping, table_path, cert=None):
    """Write the catalog directory ``out`` of one key: the all-nights catalog directory ``all_cat`` with the rows of the
    touched identities replaced by those of the delta catalog directory ``delta_cat`` (None: the key has no delta; then
    ``cert`` must be an ok certificate of the all-nights build's frozen record against this grouping, and the tables are the
    all-nights tables). ``grouping``: read_grouping(table_path): the table the delta was built with (checked by sha1), or
    a later table under which ``cert``, an ok certificate of the delta's record, says the delta build is untouched.
    Returns the view's record (also written as catalog_view.json; the provenance grouping_table.json names the present
    table and carries the certificate or the delta record's digest)."""
    T, _mg, sha1, sha256 = grouping
    if os.path.lexists(out):
        shutil.rmtree(out)
    touched, replaces, dl, dl_sha = set(), set(), None, ''
    if delta_cat is not None:
        p = os.path.join(delta_cat, DELTA_RECORD)
        if not os.path.exists(p):
            raise DeltaRefusal(f'{delta_cat} holds no {DELTA_RECORD}: not a delta build - REFUSING')
        with open(p, 'rb') as f:
            data = f.read()                 # ONE read: the record the view takes its rows from is the one it names
        dl_sha, dl = hashlib.sha1(data).hexdigest(), json.loads(data.decode())
        if dl['grouping_table']['sha1'] != sha1 and not (cert and cert.get('ok') is True and cert['table_to']['sha1'] == sha1
                                                         and cert['record_sha1'] == dl_sha):
            raise DeltaRefusal(f'{delta_cat} was built with the grouping table {dl["grouping_table"]["sha1"][:12]}, the view is '
                               f'asked for under {sha1[:12]} ({table_path}) and no certificate says that table leaves the '
                               f'delta build untouched: build the delta again - REFUSING')
        frz = os.path.join(all_cat, FROZEN_RECORD)
        if not os.path.exists(frz) or _sha1(frz) != dl['frozen_record_sha1']:
            raise DeltaRefusal(f'{delta_cat} does not stand on the all-nights build {all_cat} (its {FROZEN_RECORD} is not the '
                               f'one the delta names) - REFUSING')
        touched = {t['identity_id'] for t in dl['touched']}
        replaces = {(b, n) for t in dl['touched'] for b, n in t['replaces']}
        if not isinstance(dl.get('rows'), dict) or not isinstance(dl.get('vetoed'), list):
            raise DeltaRefusal(f'{p} names no per-detection grouping (rows) or no vetoed detections (written before the '
                               f'view carried its own record): build the delta again - REFUSING')
        # the delta build read EVERY detection of the hour and key: its rows are the view's (under a later table an ok
        # certificate says each stands as recorded)
        v_rows, v_vetoed, v_src = dl['rows'], dl['vetoed'], dict(path=os.path.abspath(p), sha1=dl_sha)
        v_removed = dl.get('removed', {})
    else:
        if not (cert and cert.get('ok') is True and cert['table_to']['sha1'] == sha1
                and os.path.exists(os.path.join(all_cat, FROZEN_RECORD))
                and cert['record_sha1'] == _sha1(os.path.join(all_cat, FROZEN_RECORD))):
            raise DeltaRefusal(f'{all_cat}: no delta and no certificate that the grouping {sha1[:12]} leaves this build '
                               f'untouched: build its delta - REFUSING')
        with open(os.path.join(all_cat, FROZEN_RECORD), 'rb') as f:
            data = f.read()
        frz_rec = json.loads(data.decode())
        if hashlib.sha1(data).hexdigest() != cert['record_sha1'] or not isinstance(frz_rec.get('vetoed'), list):
            raise DeltaRefusal(f'{all_cat}/{FROZEN_RECORD} changed since its certificate, or names no vetoed detections '
                               f'- REFUSING')
        v_rows, v_vetoed, v_src = frz_rec['rows'], frz_rec['vetoed'], dict(path=os.path.abspath(os.path.join(all_cat, FROZEN_RECORD)),
                                                                           sha1=cert['record_sha1'])
        v_removed = frz_rec.get('removed', {})
    if not isinstance(v_removed, dict):
        raise DeltaRefusal(f'{v_src["path"]}: its list of the detections removed before the builder is not a mapping - '
                           f'REFUSING')
    for c, (ident, _dg) in v_rows.items():
        if c not in T or T[c]['identity_id'] != ident:
            raise DeltaRefusal(f'{out}: detection {c} of the build\'s record is not in the grouping table {sha1[:12]} under '
                               f'its recorded identity {ident} - REFUSING')
    names = sorted({os.path.basename(p) for d in (all_cat, delta_cat) if d for p in glob.glob(os.path.join(d, '*.csv'))})
    tabs, counts, dropped = {}, dict(rows_kept=0, rows_delta=0, rows_replaced=0), set()
    for name in names:
        a, d = os.path.join(all_cat, name), (os.path.join(delta_cat, name) if delta_cat else '')
        ha, ra, ta = _read(a) if os.path.exists(a) else (None, [], None)
        hd, rd, td = _read(d) if d and os.path.exists(d) else (None, [], None)
        if ha and hd and ha != hd:
            raise DeltaRefusal(f'{name}: the delta\'s header differs from the all-nights table\'s: tables of another code '
                               f'version are not merged - REFUSING')
        head, term = ha or hd, ta or td
        i = _det_col(head, name)
        keep = []
        for r in ra:
            e = T.get(r[i])
            if e is None:
                raise DeltaRefusal(f'{name}: detection {r[i]} of the all-nights table is not in the grouping table - a stale '
                                   f'grouping - REFUSING')
            if e['identity_id'] in touched:
                counts['rows_replaced'] += 1
                if 'best_cand_id' in head and 'source_id' in head and 'band' in head:
                    dropped.add((r[head.index('band')], r[head.index('source_id')]))
            else:
                keep.append(r)
        for r in rd:
            e = T.get(r[i])
            if e is None or e['identity_id'] not in touched:
                raise DeltaRefusal(f'{name}: the delta row of detection {r[i]} is of no touched identity - REFUSING')
        counts['rows_kept'] += len(keep)
        counts['rows_delta'] += len(rd)
        tabs[name] = [head, keep + rd, term]
    if dropped != replaces:
        raise DeltaRefusal(f'{all_cat}: the source rows the grouping table replaces ({len(dropped)}) are not the ones the delta '
                           f'record names ({len(replaces)}; only here {sorted(dropped - replaces)[:3]}, only in the record '
                           f'{sorted(replaces - dropped)[:3]}) - REFUSING')
    # the builder's order and numbering: survivors by falling |best S/N| with rank and review_dir; the master's review_dir
    review = {}
    for name, (head, rows, term) in tabs.items():
        if not name.endswith(SURVIVORS):
            continue
        rows = tabs[name][1] = _order_snr(head, rows, name)
        ir, iv, ib, isrc = (head.index(c) for c in ('rank', 'review_dir', 'band', 'source_id'))
        seen = set()
        for n, r in enumerate(rows, 1):
            if r[isrc] in seen:
                raise DeltaRefusal(f'{name}: source {r[isrc]} twice after the merge - REFUSING')
            seen.add(r[isrc])
            r[ir] = f'rank{n:04d}'
            r[iv] = f'candidates/{r[ib]}/{r[ir]}_{r[ib]}_{r[isrc]}'
            review[(name[:-len(SURVIVORS)], r[isrc])] = r[iv]
    for name, (head, rows, term) in tabs.items():
        if not name.endswith(MASTER):
            continue
        rows = tabs[name][1] = _order_snr(head, rows, name)
        iv, isrc = head.index('review_dir'), head.index('source_id')
        if len({r[isrc] for r in rows}) != len(rows):
            raise DeltaRefusal(f'{name}: a source twice after the merge - REFUSING')
        for r in rows:
            r[iv] = review.get((name[:-len(MASTER)], r[isrc]), '')
    for name, (head, rows, term) in tabs.items():
        _put(os.path.join(out, name), _text(head, rows, term))
    for name in CARRIED:
        if os.path.exists(os.path.join(all_cat, name)):
            shutil.copyfile(os.path.join(all_cat, name), os.path.join(out, name))
    rec = dict(version=1, all_nights=os.path.abspath(all_cat), delta=os.path.abspath(delta_cat) if delta_cat else None,
               delta_record_sha1=dl_sha, grouping_table=dict(path=os.path.abspath(table_path), sha1=sha1, sha256=sha256),
               # the all-nights build this directory stands on (the pages of a night compare it with an earlier page run's)
               frozen_record_sha1=dl['frozen_record_sha1'] if dl else cert['record_sha1'],
               touched_identities=len(touched), sources_replaced=len(dropped), tables=len(tabs), **counts,
               kind='delta' if delta_cat else 'certificate', certificate=cert)
    prov = {}
    pa = os.path.join(delta_cat or all_cat, PROVENANCE)
    if os.path.exists(pa):
        with open(pa) as f:
            prov = json.load(f)
    # the provenance the cumulative's one-table gate reads: the present table, and how this directory stands on it
    prov.update(table=os.path.abspath(table_path), table_sha1=sha1,
                view=dict(kind=rec['kind'], all_nights=rec['all_nights'], delta_record_sha1=dl_sha, certificate=rec['certificate']))
    # the view's own per-detection record (a builder record's `rows`, `vetoed` and `removed`), named by its sha256 in both
    # manifests: what the cumulative's gate (standing) certifies a view from when the grouping table has moved on
    vtext = json.dumps(dict(version=1, kind=rec['kind'], grouping_table=dict(rec['grouping_table']), source_record=v_src,
                            rows=v_rows, vetoed=sorted(v_vetoed), removed=v_removed), indent=1, sort_keys=True) + '\n'
    rec['view_record'] = dict(name=VIEW_ROWS, sha256=hashlib.sha256(vtext.encode()).hexdigest(), detections=len(v_rows),
                              vetoed=len(v_vetoed))
    prov['view']['record_sha256'] = rec['view_record']['sha256']
    prov.pop('frozen_record_sha256', None)         # the all-nights directory's binding is not this directory's
    _put(os.path.join(out, VIEW_ROWS), vtext)      # the record first: a directory with a manifest holds its record
    for name, obj in ((PROVENANCE, prov), (VIEW_RECORD, rec)):
        _put(os.path.join(out, name), json.dumps(obj, indent=1, sort_keys=True) + '\n')
    return rec


def view_test(view_cat, all_cat, delta_cat, grouping):
    """The content test of one view catalog directory, made from the files again (not from view_catalog's own lists):
      - every row of the view is an all-nights row whose detection is of an untouched identity, or a delta row, each exactly
        once, with every value equal except a survivors table's `rank` and `review_dir` and a master table's `review_dir`;
      - no all-nights row of an untouched identity and no delta row is missing;
      - a survivors table is in falling |best S/N| order, its ranks count 1, 2, ... and its review_dir is the builder's form;
        a master row's review_dir is its survivors row's, or empty;
      - a member detection is in one source of its table only.
    Returns (ok, detail, counts)."""
    T = grouping[0]
    touched = set()
    if delta_cat:
        with open(os.path.join(delta_cat, DELTA_RECORD)) as f:
            touched = {t['identity_id'] for t in json.load(f)['touched']}
    bad, counts = [], collections.Counter()

    def table(p):
        if not p or not os.path.exists(p):
            return None, []
        with open(p, newline='') as f:
            rd = csv.reader(f)
            return next(rd), list(rd)

    names = sorted({os.path.basename(p) for d in (view_cat, all_cat, delta_cat) if d for p in glob.glob(os.path.join(d, '*.csv'))})
    for name in names:
        hv, rv = table(os.path.join(view_cat, name))
        ha, ra = table(os.path.join(all_cat, name))
        hd, rd = table(os.path.join(delta_cat, name) if delta_cat else '')
        if hv is None:
            bad.append(f'{name}: not in the view')
            continue
        i = hv.index('best_cand_id') if 'best_cand_id' in hv else hv.index('cand_id')
        free = {hv.index(c) for c in ('rank', 'review_dir') if c in hv and name.endswith((SURVIVORS, MASTER))}
        strip = lambda r: tuple(v for k, v in enumerate(r) if k not in free)      # noqa: E731
        want = collections.Counter(strip(r) for r in ra if T[r[i]]['identity_id'] not in touched)
        want.update(strip(r) for r in rd)
        got = collections.Counter(strip(r) for r in rv)
        if got != want:
            bad.append(f'{name}: {sum((got - want).values())} row(s) of the view are neither an untouched all-nights row nor '
                       f'a delta row, {sum((want - got).values())} such row(s) are missing')
        counts['rows'] += len(rv)
        counts['rows_from_delta'] += len(rd)
        if name.endswith(SURVIVORS) and rv:
            s, ir, iv, ib, isrc = (hv.index(c) for c in ('best_snr', 'rank', 'review_dir', 'band', 'source_id'))
            v = [abs(float(r[s])) for r in rv]
            if any(a < b for a, b in zip(v, v[1:])):
                bad.append(f'{name}: not in falling |best S/N| order')
            if any(r[ir] != f'rank{n:04d}' or r[iv] != f'candidates/{r[ib]}/rank{n:04d}_{r[ib]}_{r[isrc]}'
                   for n, r in enumerate(rv, 1)):
                bad.append(f'{name}: a rank or review_dir that is not the builder\'s numbering')
            hm, rm = table(os.path.join(view_cat, name[:-len(SURVIVORS)] + MASTER))
            rev = {r[isrc]: r[iv] for r in rv}
            if hm is None or any(r[hm.index('review_dir')] != rev.get(r[hm.index('source_id')], '') for r in rm):
                bad.append(f'{name}: the master table\'s review_dir is not the survivors table\'s')
            counts['survivors'] += len(rv)
        if 'cand_id' in hv and 'source_id' in hv:
            c = collections.Counter(r[hv.index('cand_id')] for r in rv)
            if any(n > 1 for n in c.values()):
                bad.append(f'{name}: a member detection in two rows')
            counts['members'] += len(rv)
    ok = not bad
    detail = (f'{counts["rows"]} rows in {len(names)} tables ({counts["rows_from_delta"]} from the delta of {len(touched)} touched '
              f'identities), {counts["survivors"]} survivors, {counts["members"]} member rows' + ('' if ok else '; FAILED: ' + '; '.join(bad[:6])))
    return ok, detail, dict(counts, tables=len(names), touched_identities=len(touched), failures=len(bad))


# =====================================================================================================================
# THE STATE OF AN LST HOUR under a grouping table, its VIEW ROOT and the pass's INDEX (design 2.3a, stages 1 and 2)
#
# After a night's incremental grouping run every LST hour of the grouping is in one of these states, per build tag and key:
#   all-nights  no night was appended for the key and the all-nights build is certified untouched: its catalog stands;
#   delta       a delta build stands: it read exactly the present input (INPUTS_RECORD digest), stands on the present
#               all-nights build (frozen record sha1) and is certified untouched by the present table;
#   build       neither: a delta build is owed (tier_sublst._build_delta runs it, for the pass's own hour and for others);
#   no-record   the all-nights build wrote no frozen record: nothing can be certified or built - build all nights again;
#   empty       the key has no selected row at all: no catalog.
# The decision is made from CONTENT at every pass (key_state), never from a pointer: an earlier pass's index only names
# the directories worth checking. A VIEW ROOT is a directory in the layout of an all-nights catalog directory for one hour
# (view_root): the catalogs of every key as view_catalog writes them, the selected rows, the window-tie table, the
# detection table and the image table of all nights, and the localizations (the all-nights rows of every name no touched
# identity carries, the rest computed again on the view: loc_side, loc_merge). An hour whose every key is `all-nights` has
# no view root: its all-nights directory is its view. The INDEX (hour_views.json in the night's directory) lists every
# hour's root, state digest and certificates under the pass's grouping tables.
# NOT in a view root: the rejected-source record, detection_ts.csv, the table filter file (a night's pages carry the all-nights
# ones, pages_sublst.NIGHT_ALL_NIGHTS_FILES). IN it, so that every shipped table is certified (view_conform, view_tie): its OWN
# conformance read of its merged window-tie table (DECISION-20261114-PR50-VIEW-ROOT-RECORDS-ITS-OWN-CONFORMANCE-READ) and the
# reference-tie table its all-nights build stood on (DECISION-20261114-PR50-VIEW-CARRIES-ITS-REFERENCE-TIE-TABLE).
# =====================================================================================================================
INPUTS_RECORD = 'delta_inputs.json'            # beside a delta catalog once its content test passed: what the build read
ROOT_RECORD = 'hour_view.json'                 # in a view root: what it was made from; complete only when `complete` is true
INDEX = 'hour_views.json'                      # in a night pass's directory
CAT = 'source_catalogs_{tag}_{key}'
DETECTIONS = 'master_catalog.csv'
IMAGE_KEY = ('lst', 'scope', 'stokes', 'date')
LOC_DIR = 'localizations_{tag}'
LOC_TABLES = ('localizations.csv', 'localization_offsets.csv')
MEMBERS = '_source_members.csv'
STANDS = ('all-nights', 'delta')
SELECTED_ALL = 'selected_all.csv'                 # the selection before its split by key: the cumulative product reads it per hour
CONFORM_LOG = 'catalogs.log'                   # a catalog directory's log: the conformance read lines (conform_inputs.READ)
TIE = 'tie_members.csv'                        # the reference tie's per-detection table (sublst_tie.py; pages_sublst.NIGHT_TIE)
TIE_SAME = ('stokes', 'band', 'snr')           # a tie row's columns that must equal its selected row's (the same build)


def _json(path):
    with open(path) as f:
        return json.load(f)


def _dump(path, obj):
    _put(path, json.dumps(obj, indent=1, sort_keys=True) + '\n')


def write_inputs(cat_dir, lst, key, tag, frozen_from, night_dirs, digest):
    """Record beside a delta catalog what its build read (after its content test passed)."""
    _dump(os.path.join(cat_dir, INPUTS_RECORD),
          dict(version=1, lst=lst, key=key, tag=tag, all_nights=os.path.abspath(frozen_from),
               nights=sorted(os.path.abspath(d) for d in night_dirs), digest=digest))


def key_state(lst, key, tag, frozen_from, inp, candidates, grouping, table_path):
    """The state of one key of one LST hour under the grouping ``grouping`` (read_grouping(table_path)); see the section
    text. ``inp``: inputs(...)[key]; ``candidates``: delta catalog directories to check, best first. Returns a dict: kind
    (all-nights | delta | build | no-record | empty), lst, key, tag, all_nights (the key's all-nights catalog directory),
    appended, digest; for a standing kind also dir (delta), record, record_sha1 and certificate; else why."""
    cat = os.path.join(os.path.abspath(frozen_from), CAT.format(tag=tag, key=key))
    st = dict(lst=lst, key=key, tag=tag, all_nights=cat, appended=len(inp['appended']), digest=inp['digest'])
    frz = os.path.join(cat, FROZEN_RECORD)
    if not os.path.exists(frz):
        if not inp['base'] and not inp['appended'] and not os.path.isdir(cat):
            return dict(st, kind='empty')
        return dict(st, kind='no-record', why=f'the all-nights build wrote no {FROZEN_RECORD} in {cat} (it predates the '
                                               f'record or made no catalog of this key): build all nights of {lst} again')
    fsha = _sha1(frz)
    if inp['appended']:
        why = f'{len(inp["appended"])} appended selected row(s)'
    else:
        c = certificate(frz, grouping, table_path, lst, key)
        if c['ok']:
            return dict(st, kind='all-nights', record=frz, record_sha1=fsha, certificate=c)
        why = f'no appended row, and the all-nights build is not untouched: {c.get("why")}'
    for d in candidates:
        rec, ir = os.path.join(d, DELTA_RECORD), os.path.join(d, INPUTS_RECORD)
        if not (os.path.exists(rec) and os.path.exists(ir)):
            continue
        i = _json(ir)
        if (i.get('digest'), i.get('lst'), i.get('key'), i.get('tag')) != (inp['digest'], lst, key, tag):
            continue
        r = _json(rec)
        if r.get('frozen_record_sha1') != fsha:
            continue
        if not isinstance(r.get('rows'), dict) or not isinstance(r.get('vetoed'), list):
            continue        # written before a delta recorded its vetoed detections: view_catalog refuses it, so build it again

        c = certificate(rec, grouping, table_path, lst, key)
        if c['ok']:
            return dict(st, kind='delta', dir=os.path.abspath(d), record=rec, record_sha1=c['record_sha1'], certificate=c)
    return dict(st, kind='build', record=frz, record_sha1=fsha,
                why=why + '; no delta build of this input stands under the grouping table')


def state_digest(states):
    """One digest of an hour's standing states ({(tag, key): key_state}): equal digests = the same view, file for file."""
    lines = sorted(f'{t}|{k}|{st["kind"]}|{st.get("record_sha1", "")}|{st["digest"]}' for (t, k), st in states.items())
    return hashlib.sha1('\n'.join(lines).encode()).hexdigest()


def _selected_all(root, frozen_from, nights, asm, keys):
    """The view root's selected_all.csv = the all-nights table followed by the appended nights' rows (merge), when the
    all-nights directory holds one; None when no directory holds one. REFUSES when only some of the directories hold it, and
    when its detections are not those of the root's keyed selected tables (every selected row is in exactly one key's table:
    an equality when every key of ``keys`` has a table in the root, else the keyed rows must all be in it and the others are
    counted as outside_keys)."""
    base = os.path.join(frozen_from, SELECTED_ALL)
    have = [d for d in nights if os.path.exists(os.path.join(d, SELECTED_ALL))]
    if not os.path.exists(base):
        if have:
            raise DeltaRefusal(f'{frozen_from} holds no {SELECTED_ALL} but the night directory {have[0]} does: the all-nights '
                               f'directory is not a whole catalog directory - REFUSING')
        return None
    lack = [d for d in nights if d not in have]
    if lack:
        raise DeltaRefusal(f'{lack[0]} holds no {SELECTED_ALL} (the all-nights directory {frozen_from} holds one): the '
                           f'night\'s selection is not whole - REFUSING')
    out = os.path.join(root, SELECTED_ALL)
    m = merge(base, [os.path.join(d, SELECTED_ALL) for d in have], out, 'selection table')
    ids = set(_lines(out)[3])
    keyed = [c for k in asm['selected'] for c in _lines(os.path.join(root, SELECTED.format(key=k)))[3]]
    kset = set(keyed)
    lost, extra = sorted(kset - ids), sorted(ids - kset)
    whole = all(k in asm['selected'] for k in keys)
    if len(kset) != len(keyed) or lost or (whole and extra):
        raise DeltaRefusal(f'{out}: its {len(ids)} detection(s) are not those of the keyed selected tables ({len(keyed)} row(s), '
                           f'{len(keyed) - len(kset)} in two tables; {len(lost)} keyed row(s) not in it, e.g. {lost[:3]}; '
                           f'{len(extra)} of its rows in no keyed table, e.g. {extra[:3]}) - REFUSING')
    return dict(base=m['base'], appended=len(m['appended']), outside_keys=len(extra))


def _whole(frozen_from, nights, name, what):
    """[every night's ``name``] when the all-nights directory holds one, None when no directory does; REFUSES when only some
    hold it (the rule of _selected_all: a view merges a table whole or not at all)."""
    have = [d for d in nights if os.path.exists(os.path.join(d, name))]
    if not os.path.exists(os.path.join(frozen_from, name)):
        if have:
            raise DeltaRefusal(f'{frozen_from} holds no {name} but the night directory {have[0]} does: the all-nights '
                               f'directory is not a whole catalog directory ({what}) - REFUSING')
        return None
    lack = [d for d in nights if d not in have]
    if lack:
        raise DeltaRefusal(f'{lack[0]} holds no {name} (the all-nights directory {frozen_from} holds one): the night\'s '
                           f'{what} is not whole - REFUSING')
    return [os.path.join(d, name) for d in nights]


def _ci_of(d):
    from exopipe.phase3.lib.catalog import conform_inputs as CI
    return os.path.join(d, 'pertie', CI.DIR)


def view_conform(root, lst, arm, frozen_from, night_dirs):
    """The view root's OWN conformance read (DECISION-20261114-PR50-VIEW-ROOT-RECORDS-ITS-OWN-CONFORMANCE-READ), in the layout
    every reader checks (conform_inputs.check; sublst_pages_prep.py and the publish and cumulative checks):
    <root>/pertie/conform_inputs/ = the keyed merge of the recorded copies of the all-nights directory and of every night
    directory (the window-tie table one line per detection, the frame table a group of lines per detection; the all-nights
    lines first, the nights' after them sorted by cand_id) and their SHA256SUMS; and <root>/catalogs.log = a header
    '<UTC> CATALOGS <arm> view <lst>', one provenance line per source (the sha256 of its recorded tables and its number of read
    lines; none starts with the read prefix) and ONE read line naming the merged copy with its sha256. It stands only on
    verified reads: a source whose own read fails conform_inputs.check REFUSES, and conform_test must pass on the result.
    Returns the root record's entry (hour_view.json 'conform')."""
    from exopipe.phase3.lib.catalog import conform_inputs as CI
    srcs = [os.path.abspath(frozen_from)] + [os.path.abspath(d) for d in night_dirs]
    prov = []
    for d in srcs:
        ok, msg = CI.check(os.path.join(d, 'pertie'), os.path.join(d, CONFORM_LOG))
        if not ok:
            raise DeltaRefusal(f'{d}: its conformance read does not verify ({msg}): a view root stands only on verified reads - '
                               f'REFUSING')
        prov.append(dict(dir=d, sha256=CI.sums(_ci_of(d)), reads=len(CI.reads(os.path.join(d, CONFORM_LOG)))))
    out = _ci_of(root)
    if os.path.lexists(out):
        shutil.rmtree(out)
    tables, sums = {}, ''
    for n in CI.FILES:
        text, r = _merged(os.path.join(_ci_of(srcs[0]), n), [os.path.join(_ci_of(d), n) for d in srcs[1:]],
                          f'conformance read {n}', groups=n != 'pertie_detections.csv')
        _put(os.path.join(out, n), text)
        tables[n] = dict(base=r['base'], appended=len(r['appended']))
        sums += f'{CI.sha256_file(os.path.join(out, n))}  {n}\n'
    _put(os.path.join(out, CI.SUMS), sums)
    sha = CI.sums(out)
    lines = [f'{time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())} CATALOGS {arm} view {lst} (the view root\'s conformance '
             f'read: the keyed merge of {len(srcs)} verified reads)']
    lines += [f'view: verified read of {p["dir"]}: ' + ', '.join(f'{n} sha256 {h}' for n, h in sorted(p['sha256'].items()))
              + f'; {p["reads"]} read line(s) in its {CONFORM_LOG}' for p in prov]
    lines.append(f'{CI.READ}{os.path.join(out, "pertie_detections.csv")} sha256 {sha["pertie_detections.csv"]}')
    _put(os.path.join(root, CONFORM_LOG), '\n'.join(lines) + '\n')
    ok, detail = conform_test(root, srcs[0], srcs[1:])
    if not ok:
        raise DeltaRefusal(f'{root}: its conformance read fails its content test: {detail} - REFUSING')
    return dict(sources=prov, tables=tables, sha256=sha, detail=detail)


def conform_test(root, frozen_from, night_dirs):
    """The content test of a view root's conformance read: (ok, detail). Each table of <root>/pertie/conform_inputs is EXACTLY
    the keyed merge of the sources' recorded copies, checked from the tables themselves: the one header of every source; the
    all-nights lines first, byte for byte and in order; then the nights' lines, cand_id never decreasing, every detection's
    lines those of its source table in their order (each line once); no detection in two sources, and the window-tie table
    names each detection once. SHA256SUMS verifies, and the root's log holds one current read line, naming this copy with its
    sha256 (conform_inputs.check, the check every reader makes)."""
    from exopipe.phase3.lib.catalog import conform_inputs as CI
    out = _ci_of(root)
    srcs = [os.path.abspath(frozen_from)] + [os.path.abspath(d) for d in night_dirs]
    counts = []
    try:
        for n in CI.FILES:
            head, rows, _t, ids = _lines(os.path.join(out, n))
            parts = [_lines(os.path.join(_ci_of(d), n)) for d in srcs]
            if any(pt[0] != head for pt in parts):
                return False, f'{n}: a source table\'s header differs from the merged one'
            nb = len(parts[0][1])
            if rows[:nb] != parts[0][1]:
                return False, f'{n}: the all-nights lines are not first, byte for byte and in order'
            tail, tids = rows[nb:], ids[nb:]
            if any(a > b for a, b in zip(tids, tids[1:])):
                return False, f'{n}: the appended lines are not in cand_id order'
            owner = {}
            for k, pt in enumerate(parts):
                for c in dict.fromkeys(pt[3]):
                    if c in owner:
                        return False, f'{n}: detection {c} is in two sources ({srcs[owner[c]]}, {srcs[k]})'
                    owner[c] = k
            want, got = collections.defaultdict(list), collections.defaultdict(list)
            for pt in parts[1:]:
                for c, ln in zip(pt[3], pt[1]):
                    want[c].append(ln)
            for c, ln in zip(tids, tail):
                got[c].append(ln)
            if got != want:
                return False, (f'{n}: the appended lines are not the nights\' lines, each once and in their order '
                               f'({len(tail)} lines, {sum(map(len, want.values()))} in the nights\' tables)')
            if n == 'pertie_detections.csv' and len(set(ids)) != len(ids):
                return False, f'{n}: a detection is named twice'
            counts.append(f'{n} {nb} + {len(tail)} lines')
    except (OSError, DeltaRefusal) as e:
        return False, str(e)
    why = CI.verify(out)
    if why:
        return False, why
    reads = CI.reads(os.path.join(root, CONFORM_LOG))
    want_ln = f'{CI.READ}{os.path.join(out, "pertie_detections.csv")} sha256 '
    if len(reads) != 1 or not reads[0].startswith(want_ln):
        return False, f'the log {os.path.join(root, CONFORM_LOG)} holds {len(reads)} current read line(s), not one naming {out}'
    ok, msg = CI.check(os.path.join(root, 'pertie'), os.path.join(root, CONFORM_LOG))
    return ok, (f'{"; ".join(counts)} from {len(srcs)} verified reads; {msg}' if ok else msg)


def tie_test(tie, frozen_from, keys):
    """(bytes, number of rows) of the reference-tie table ``tie`` after its content test against the all-nights selection of the
    catalog directory ``frozen_from`` (selected_all.csv, else the selected tables of ``keys``): every row names a selected
    detection, each once, with the selected row's TIE_SAME values; a table of another build of the hour REFUSES. Read by view_tie
    and by the page preparation of an all-nights catalog (lib/pages/tier_sublst.stage_prep; ledger
    PREAMBLE-20261231-TENMIN-REFERENCE-TIE-OF-NINE-LSTS-MEASURED-AGAIN: identifiers are reused by a later search)."""
    tie, frozen_from = os.path.abspath(tie), os.path.abspath(frozen_from)
    sa = os.path.join(frozen_from, SELECTED_ALL)
    tabs = [sa] if os.path.exists(sa) else [p for p in (os.path.join(frozen_from, SELECTED.format(key=k)) for k in keys)
                                            if os.path.exists(p)]
    sel = {}
    for p in tabs:
        with open(p, newline='') as f:
            sel.update((r['cand_id'], r) for r in csv.DictReader(f))
    with open(tie, 'rb') as f:
        data = f.read()                                # one read: the table tested is the table copied
    rd = csv.DictReader(io.StringIO(data.decode('utf-8'), newline=''))
    rows = list(rd)
    if any(c not in (rd.fieldnames or []) for c in ('cand_id',) + TIE_SAME):
        raise DeltaRefusal(f'{tie} lacks one of the columns cand_id, {", ".join(TIE_SAME)} - REFUSING')
    ids = [r['cand_id'] for r in rows]
    lost = [c for c in ids if c not in sel]
    other = [r['cand_id'] for r in rows if r['cand_id'] in sel and any(r[c] != sel[r['cand_id']].get(c) for c in TIE_SAME)]
    if len(set(ids)) != len(ids) or lost or other:
        raise DeltaRefusal(f'{tie} is not the reference tie of the all-nights build {frozen_from}: {len(ids) - len(set(ids))} '
                           f'detection(s) named twice, {len(lost)} not in its selection (e.g. {lost[:3]}), {len(other)} whose '
                           f'{"/".join(TIE_SAME)} differ from the selected row (e.g. {other[:3]}) - REFUSING')
    return data, len(rows)


def view_tie(root, tie, frozen_from, keys):
    """<root>/tie_members.csv = a byte copy of the reference-tie table ``tie`` that the all-nights build of the hour stood on
    (DECISION-20261114-PR50-VIEW-CARRIES-ITS-REFERENCE-TIE-TABLE), after its content test (tie_test). No table (``tie`` None or
    no file): none in the root, recorded as absent (the tie is an annotation: the pages say that it has not run). A night's rows
    would come only from that night's own tie run; no night pass runs one (tier_sublst.NIGHT_STAGES), so the table holds the
    all-nights rows. Returns the root record's entry (hour_view.json 'tie')."""
    if not tie or not os.path.exists(tie):
        return dict(source=tie, absent=True)
    tie = os.path.abspath(tie)
    data, n = tie_test(tie, frozen_from, keys)
    dst = os.path.join(root, TIE)
    # the directory's group and ACL, or the replaced file's (core/placement.py)
    with placement.atomic(dst) as tmp, open(tmp, 'wb') as f:
        f.write(data)
    return dict(source=tie, sha256=hashlib.sha256(data).hexdigest(), rows=n)


def view_root(root, lst, frozen_from, night_dirs, states, groupings, tags, keys, arm, tie):
    """Write the VIEW ROOT ``root`` of one LST hour (removed first when it exists) from its all-nights catalog directory, the
    catalog directories of the nights appended since, and the standing ``states`` ({(tag, key): key_state}; any other kind
    REFUSES). ``groupings``: {Stokes: (read_grouping result, table path)}. Every catalog must pass view_test or the root
    REFUSES; the root's own conformance read (view_conform, its log header naming the catalog arm ``arm``) and the all-nights
    build's reference-tie table ``tie`` (view_tie; None or no file: absent) must pass theirs. Returns the root's record (also
    written as hour_view.json, with complete false: finish_root sets it once the localizations are in)."""
    bad = sorted(f'{t}_{k} {st["kind"]}' for (t, k), st in states.items() if st['kind'] not in STANDS)
    if bad:
        raise DeltaRefusal(f'{lst}: no view while a build is owed or cannot be made ({bad}) - REFUSING')
    frozen_from = os.path.abspath(frozen_from)
    nights = [os.path.abspath(d) for d in night_dirs]
    asm = assemble(root, frozen_from, nights, keys, 'veto' if 'veto' in tags else 'noveto')
    img = merge_keyed(os.path.join(frozen_from, IMAGES), _whole(frozen_from, nights, IMAGES, 'image table'),
                      os.path.join(root, IMAGES), IMAGE_KEY, 'image table')
    det = None
    dets = _whole(frozen_from, nights, DETECTIONS, 'detection table')
    if dets is not None:
        m = merge(os.path.join(frozen_from, DETECTIONS), dets, os.path.join(root, DETECTIONS), 'detection table')
        det = dict(base=m['base'], appended=len(m['appended']))
    sel_all = _selected_all(root, frozen_from, nights, asm, keys)
    conform = view_conform(root, lst, arm, frozen_from, nights)
    tie_rec = view_tie(root, tie, frozen_from, keys)
    cats = {}
    for (tag, key), st in sorted(states.items()):
        g, table = groupings[key[0]]
        out = os.path.join(root, CAT.format(tag=tag, key=key))
        d = st['dir'] if st['kind'] == 'delta' else None
        rec = view_catalog(out, st['all_nights'], d, g, table, cert=st['certificate'])
        ok, detail, counts = view_test(out, st['all_nights'], d, g)
        if not ok:
            raise DeltaRefusal(f'{out}: the view fails its content test: {detail} - REFUSING')
        cats[f'{tag}_{key}'] = dict(kind=rec['kind'], delta=d, record_sha1=st['record_sha1'], digest=st['digest'],
                                    detail=detail, **counts)
    rec = dict(version=1, complete=False, lst=lst, all_nights=frozen_from, nights=nights, tags=list(tags),
               state_digest=state_digest(states), inputs_digest=view_inputs_digest(frozen_from, nights, tie), catalogs=cats,
               images=img, detections=det,
               selected={k: dict(base=r['base'], appended=len(r['appended'])) for k, r in asm['selected'].items()},
               selected_all=sel_all, window_tie=dict(base=asm['pertie']['base'], appended=len(asm['pertie']['appended'])),
               conform=conform, tie=tie_rec, localizations={})
    _dump(os.path.join(root, ROOT_RECORD), rec)
    return rec


def loc_side(root, tag, cats, partners=None):
    """The side directory for the localizations a view root owes for one build tag: <root>/_loc/<tag>, holding, for every
    catalog directory of the root under the glob ``cats``, the survivors rows of the NAMES to localize again and their
    bands' member tables. The names: the present name of every touched identity and the name of every source a delta
    replaced, over all the keys (a name's position is combined over every key and both Stokes, so it is computed on the
    view, never on one delta), and their cross-Stokes link partners (partners: {name: [names]}, lib/catalog/stokes_link.py
    partner_names - a linked identity is localized on both Stokes' detections, so a touched partner moves it too).
    Returns (side directory, sorted names, survivors rows written)."""
    dirs = sorted(glob.glob(os.path.join(root, cats)))
    names = set()
    for d in dirs:
        vr = _json(os.path.join(d, VIEW_RECORD))
        if vr['kind'] == 'delta':
            for t in _json(os.path.join(vr['delta'], DELTA_RECORD))['touched']:
                names.add(t['identity_name'])
                names.update(n for _b, n in t['replaces'])
    names.update(p for n in list(names) for p in (partners or {}).get(n, ()))
    side = os.path.join(root, '_loc', tag)
    if os.path.lexists(side):
        shutil.rmtree(side)
    os.makedirs(side)
    n = 0
    for d in dirs:
        for p in sorted(glob.glob(os.path.join(d, '*' + SURVIVORS))):
            head, rows, term = _read(p)
            i = head.index('identity_id') if 'identity_id' in head else head.index('source_id')
            keep = [r for r in rows if r[i] in names]
            if not keep:
                continue
            o = os.path.join(side, os.path.basename(d))
            _put(os.path.join(o, os.path.basename(p)), _text(head, keep, term))
            mp = p[:-len(SURVIVORS)] + MEMBERS
            if os.path.exists(mp):
                shutil.copyfile(mp, os.path.join(o, os.path.basename(mp)))
            n += len(keep)
    return side, sorted(names), n


def loc_merge(root, tag, names, all_loc, new_loc, cats):
    """Write <root>/localizations_<tag>: the all-nights tables (directory ``all_loc``) without the rows of ``names``, plus
    the rows computed again (directory ``new_loc``), in the localization script's order (by identity; a stable sort, so an
    identity's detection offsets keep their order). REFUSES a new row of a name that was not asked for, a header that
    differs, and a row left for a name that is no survivor of the view. Returns {table: counts}."""
    names = set(names)
    alive = set()
    for p in glob.glob(os.path.join(root, cats, '*' + SURVIVORS)):
        head, rows, _t = _read(p)
        i = head.index('identity_id') if 'identity_id' in head else head.index('source_id')
        alive.update(r[i] for r in rows)
    out, res = os.path.join(root, LOC_DIR.format(tag=tag)), {}
    for name in LOC_TABLES:
        a, n = os.path.join(all_loc, name), os.path.join(new_loc, name)
        ha, ra, ta = _read(a) if os.path.exists(a) else (None, [], None)
        hn, rn, tn = _read(n) if os.path.exists(n) else (None, [], None)
        if ha is None and hn is None:
            continue
        if ha and hn and ha != hn:
            raise DeltaRefusal(f'{name} ({tag}): the header computed now differs from the all-nights table\'s ({a}): tables of '
                               f'another code version are not merged - REFUSING')
        head, term = ha or hn, ta or tn
        i = head.index('identity_id')
        stray = sorted({r[i] for r in rn if r[i] not in names})
        if stray:
            raise DeltaRefusal(f'{name} ({tag}): rows of {stray[:3]} were computed but not asked for - REFUSING')
        keep = [r for r in ra if r[i] not in names]
        rows = sorted(keep + rn, key=lambda r: r[i])
        dead = sorted({r[i] for r in rows} - alive)
        if dead:
            raise DeltaRefusal(f'{name} ({tag}): rows of {dead[:3]} ({len(dead)} names), which are no survivors of the view - '
                               f'REFUSING')
        _put(os.path.join(out, name), _text(head, rows, term))
        res[name] = dict(kept=len(keep), new=len(rn), dropped=len(ra) - len(keep), identities=len({r[i] for r in rows}))
    return res


def finish_root(root, localizations):
    """Mark a view root complete: its record gains the localization counts ({tag: loc_merge result})."""
    p = os.path.join(root, ROOT_RECORD)
    rec = _json(p)
    rec.update(complete=True, localizations=localizations)
    _dump(p, rec)
    return rec


def view_inputs_digest(frozen_from, night_dirs, tie):
    """One digest of the tables a view root merges or carries besides the keyed ones (whose content the states' digests name):
    the image table, the detection table, the whole selection and the recorded conformance read (its SHA256SUMS) of the
    all-nights directory and of every night directory, and the all-nights build's reference-tie table ``tie``."""
    lines = []
    for d in [os.path.abspath(frozen_from)] + [os.path.abspath(x) for x in night_dirs]:
        for name in (IMAGES, DETECTIONS, SELECTED_ALL, os.path.join('pertie', 'conform_inputs', 'SHA256SUMS')):
            p = os.path.join(d, name)
            lines.append(f'{d}|{name}|{_sha1(p) if os.path.exists(p) else "-"}')
    # the tie table by content only: its place follows from the all-nights directory
    lines.append(f'tie|{_sha1(tie) if tie and os.path.exists(tie) else "-"}')
    return hashlib.sha1('\n'.join(lines).encode()).hexdigest()


def root_carries(root, digest, inputs_digest, states, groupings):
    """(True, '') when an earlier pass's view root ``root`` may be carried: root_stands for ``digest``, made from the same
    image, detection and selection tables, conformance reads and reference-tie table (view_inputs_digest), its conformance
    read passes conform_test again, its tie table is the one it recorded (or none when it recorded none), and every catalog of
    ``states`` ({(tag, key): key_state}) passes view_test again from its files under the present ``groupings`` ({Stokes:
    read_grouping result}); else (False, why). Its completion flag alone never carries it."""
    if not root_stands(root, digest):
        return False, 'not a complete root of these states'
    rec = _json(os.path.join(root, ROOT_RECORD))
    if rec.get('inputs_digest') != inputs_digest:
        return False, 'made from other image, detection or selection tables, conformance reads or reference-tie table'
    ok, why = conform_test(root, rec['all_nights'], rec['nights'])
    if not ok:
        return False, f'its conformance read: {why}'
    tp, want = os.path.join(root, TIE), (rec.get('tie') or {}).get('sha256')
    if (want is None) != (not os.path.exists(tp)) or (want and want != _sha256(tp)):
        return False, f'its {TIE} is not the table it recorded'
    for (tag, key), st in sorted(states.items()):
        ok, detail, _c = view_test(os.path.join(root, CAT.format(tag=tag, key=key)), st['all_nights'],
                                   st['dir'] if st['kind'] == 'delta' else None, groupings[key[0]])
        if not ok:
            return False, f'{tag}_{key}: {detail}'
    return True, ''


def root_stands(root, digest):
    """True when ``root`` is a complete view root of exactly the standing states ``digest`` names (state_digest)."""
    p = os.path.join(root, ROOT_RECORD)
    if not os.path.exists(p):
        return False
    rec = _json(p)
    if not (rec.get('complete') is True and rec.get('state_digest') == digest):
        return False
    # a root written before a view carried its own record (builder_view.json, named by its sha256 in catalog_view.json) is
    # not carried: the cumulative's gate (standing) could never certify it once the grouping table moves on
    for v in glob.glob(os.path.join(root, CAT.format(tag='*', key='*'), VIEW_RECORD)):
        if not ((_json(v).get('view_record') or {}).get('sha256')
                and os.path.exists(os.path.join(os.path.dirname(v), VIEW_ROWS))):
            return False
    return True


def read_indexes(night_dirs, inside=False):
    """[(night directory, its index)] of the night directories that hold one, newest written first. ``inside``: delta
    directories and view roots an index lists outside every directory of ``night_dirs`` are left out of it (they lie in a night
    directory the audit pass, lib/catalog/audit_sublst.py, has replaced: it is about to move, or has moved, aside)."""
    got, homes = [], [os.path.realpath(x) + os.sep for x in night_dirs]
    for d in dict.fromkeys(os.path.abspath(x) for x in night_dirs):
        p = os.path.join(d, INDEX)
        if os.path.exists(p):
            ix = _json(p)
            for e in (ix.get('hours') or {}).values() if inside else ():
                for rec, name in [(e, 'root')] + [(k, 'dir') for k in (e.get('keys') or {}).values()]:
                    if rec.get('kind') in ('view', 'delta') and rec.get(name) \
                            and not any((os.path.realpath(rec[name]) + os.sep).startswith(h) for h in homes):
                        rec[name] = None
            got.append((d, ix))
    return sorted(got, key=lambda x: str(x[1].get('written', '')), reverse=True)


def index_candidates(indexes, lst, tag, key):
    """Delta catalog directories earlier passes listed as standing for (hour, tag, key), newest index first, each once."""
    out = {}
    for _d, ix in indexes:
        st = ((ix.get('hours') or {}).get(lst) or {}).get('keys', {}).get(f'{tag}_{key}') or {}
        if st.get('kind') == 'delta' and st.get('dir'):
            out.setdefault(st['dir'], None)
    return list(out)


def index_roots(indexes, lst):
    """View roots earlier passes listed for the hour, newest index first, each once."""
    out = {}
    for _d, ix in indexes:
        e = (ix.get('hours') or {}).get(lst) or {}
        if e.get('root') and e.get('kind') == 'view':
            out.setdefault(e['root'], None)
    return list(out)
