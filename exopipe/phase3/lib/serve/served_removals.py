"""The served-removals gate of the deep run (OPTB_CATALOG_PLAN 2c, R-GREGG-20261211-DEEP-PERHOUR-OPTION-B-APPROVED):
what a new version of the deep run would stop serving, against the version served now, and the seal check of
`serve --tier deep`'s switch (lib/serve/deep.py switch_stage) that REFUSES the switch when anything served disappears
without an entry in catalog_conform.APPROVED_SERVED_REMOVALS. New: production served what its pass wrote.

What is compared (read with csv, no memory map; a file a run does not hold serves nothing):
- the catalog rows: the cand_ids of master_catalog.csv and of selected_all.csv (ROW_FILES);
- the served sources of each catalog of SOURCE_DIRS - the main catalogs source_catalogs_{V,I}, the forced sets
  source_catalogs_{V,I}_{fsb,fwb} the served deep pages show (pages.PAGE_SETS['deep']) and the multiples views
  views/source_catalogs_{V,I}_multi: each row of <band>_sources_survivors.csv by its source_id and identity_id, with its
  members (<band>_source_members.csv) and its served panel (the review directory of the source's pages: the page index
  the pages wrote, else the survivors row's review_dir).

A served row disappears when the new version's file lacks its cand_id. A served source is kept when the new version's
survivors of the same catalog and band hold its source_id, or else it is RENAMED (a note): its (catalog, band,
identity_id) has exactly one new source whose source_id was not served there, and that new source is the target of no
other served source (one target at most: two served sources of the identity that both disappear into one new source are
a merge; two new sources of it are a split). Otherwise it disappears, reported with its served panel, the served
catalog rows among its members that the new version's master_catalog.csv no longer holds and, when other sources carry
its identity, 'identity shared: served ...; new ...' (a merge or a split). A kept source that lost members (a row that
stays in the catalog but left the source, or an approved row removal) is a note, never a refusal. Additions pass.

What is served must be comparable (served_state): the gate passes unchecked only when U does not exist at all (a first
publish); U that exists but serves no version (a broken pointer, a plain directory where the pointer was) and a served
version without master_catalog.csv or without a source in any catalog of SOURCE_DIRS (a wrong path, not "nothing
served") REFUSE.

An entry of APPROVED_SERVED_REMOVALS is (key, ruling ID): the key is a cand_id (a row) or a source key
'<catalog>/<band>:<source_id>' (SOURCE_DIRS' catalog names); it approves that one row or source.

The seal compares the snapshot after the publish's views stage. The dry form (deep.removals_describe) reads the work
directory, whose main catalogs source_catalogs_{V,I} and multiples views the views stage has not rebuilt yet (the pass
writes the union, the tiers and the forced sets): read_state(derive=...) derives those two as the views stage writes
them (derived_views), so the dry form counts what the seal will.
"""
import csv
import os

from exopipe.phase3.core.record import Refusal

ROW_FILES = ('master_catalog.csv', 'selected_all.csv')
# (catalog, directory in the run, Stokes of its page index): the main catalogs, the forced sets, the multiples views
SOURCE_DIRS = (('V', 'source_catalogs_V', 'V'), ('I', 'source_catalogs_I', 'I'),
               ('V_fsb', 'source_catalogs_V_fsb', 'V'), ('V_fwb', 'source_catalogs_V_fwb', 'V'),
               ('I_fsb', 'source_catalogs_I_fsb', 'I'), ('I_fwb', 'source_catalogs_I_fwb', 'I'),
               ('V_multi', 'views/source_catalogs_V_multi', 'V'), ('I_multi', 'views/source_catalogs_I_multi', 'I'))
UNION_DIR = 'source_catalogs'           # the pages' index of every page set: <band>_pages_index_<set>.csv
SURVIVORS, MEMBERS, INDEX = '_sources_survivors.csv', '_source_members.csv', '_pages_index_{K}.csv'


def _rows(path, need):
    """The rows of ``path`` (csv.DictReader) - Refusal when it lacks a column of ``need``."""
    with open(path, newline='') as f:
        r = csv.DictReader(f)
        miss = [c for c in need if c not in (r.fieldnames or [])]
        if miss:
            raise Refusal(f'served removals: {path} has no column {", ".join(miss)} - its rows cannot be compared')
        return list(r)


def source_key(cat, band, sid):
    return f'{cat}/{band}:{sid}'


def _panels(run, cat, sub, st, band):
    """source_id -> the review directories its page indexes name: the catalog's own index first, then the union's. An
    index names a page by '<source_id>_<LST>_<date>_<band>' (its review directory's name): keyed by its source_id."""
    out = {}
    for p in (os.path.join(run, sub, f'{band}{INDEX.format(K=st)}'),
              os.path.join(run, UNION_DIR, f'{band}{INDEX.format(K=cat)}')):
        if os.path.isfile(p):
            for r in _rows(p, ('source_id', 'review_dir')):
                out.setdefault(r['source_id'].split('_')[0], []).append(r['review_dir'])
    return out


def _panel(run, dirs):
    """The absolute path of the first of ``dirs`` that is a directory of ``run``; else the first one, marked absent."""
    named = [d for d in dirs if d]
    for d in named:
        if os.path.isdir(os.path.join(run, d)):
            return os.path.join(run, d)
    if not named:
        return '(no page index names it)'
    return f'{os.path.join(run, named[0])} (absent from the served run)'


def _files(d, suffix):
    """The paths of the files of directory ``d`` whose name ends with ``suffix``, sorted (none when ``d`` is absent)."""
    return sorted(os.path.join(d, f) for f in os.listdir(d) if f.endswith(suffix)) if os.path.isdir(d) else []


def _members(dirs, band, keep=None):
    """source_id -> the cand_ids of the <band>_source_members.csv files of ``dirs`` together (rows whose (source_id,
    band) ``keep`` holds, when given)."""
    out = {}
    for d in dirs:
        p = os.path.join(d, f'{band}{MEMBERS}')
        if os.path.isfile(p):
            for r in _rows(p, ('source_id', 'cand_id') + (('band',) if keep is not None else ())):
                if keep is None or (r['source_id'], r['band']) in keep:
                    out.setdefault(r['source_id'], set()).add(r['cand_id'])
    return out


def derived_views(run, singles, forks):
    """The sources the publish's views stage would serve from ``run`` (read-only), as lib/serve/views.py writes them:
    the main catalog <ST> as deep_stokes_view (the union's survivors rows of that Stokes whose (source_id, band) a
    singles tier of ``singles`` holds; the tiers' members) and the multiples view <ST>_multi as deep_multi_view (the
    forced sets' rows of ``forks`` whose (J-name, band) a fork raw queue judgements/queue_p3s3_<ST>_f<t>_raw.txt names,
    queues.deep_multi_queue; of two forced-set files of one name the later in path order decides, as there). A Stokes
    without a fork raw queue: its multiples view is not derived (the publish refuses that page, G3). Returns (sources as
    read_state's, the catalogs derived)."""
    out, cats = {}, set()
    for ST in ('V', 'I'):
        tiers = [os.path.join(run, f'source_catalogs_{ST}_{t}') for t in singles]
        keep = {(r['source_id'], r['band']) for d in tiers for p in _files(d, SURVIVORS)
                for r in _rows(p, ('source_id', 'band'))}
        cats.add(ST)
        for p in _files(os.path.join(run, UNION_DIR), SURVIVORS):
            rows = _rows(p, ('source_id', 'band'))
            if rows and 'stokes' not in rows[0]:
                raise Refusal(f'G2 deep union without Stokes: {p} carries no stokes column (the views stage refuses '
                              f'it)')
            band = os.path.basename(p)[:-len(SURVIVORS)]
            mem = _members(tiers, band)
            for r in rows:
                if r['stokes'] == ST and (r['source_id'], r['band']) in keep:
                    out[(ST, band, r['source_id'])] = {'identity': r.get('identity_id') or '', 'review_dirs': [],
                                                       'members': frozenset(mem.get(r['source_id'], ()))}
        qs = [q for q in (os.path.join(run, 'judgements', f'queue_p3s3_{ST}_f{ft[1:]}_raw.txt') for ft in forks)
              if os.path.isfile(q)]
        if not qs:
            continue
        cats.add(f'{ST}_multi')
        keep = set()
        for q in qs:
            with open(q) as f:
                for line in f:
                    if not line.strip() or line.startswith('#'):
                        continue
                    parts = line.rstrip('\n').rsplit('_', 3)
                    if len(parts) != 4:
                        raise Refusal(f'served removals: {q} names {line.strip()!r}, not <J-name>_<LST>_<date>_<band>')
                    keep.add((parts[0], parts[3]))
        fdirs = [os.path.join(run, f'source_catalogs_{ST}_{ft}') for ft in forks]
        files = {}
        for p in sorted(p for d in fdirs for p in _files(d, SURVIVORS)):
            files[os.path.basename(p)] = [r for r in _rows(p, ('source_id', 'band'))
                                          if (r['source_id'], r['band']) in keep]
        for name, rows in files.items():
            band = name[:-len(SURVIVORS)]
            mem = _members(fdirs, band, keep)
            for r in rows:
                out[(f'{ST}_multi', band, r['source_id'])] = {'identity': r.get('identity_id') or '', 'review_dirs': [],
                                                              'members': frozenset(mem.get(r['source_id'], ()))}
    return out, cats


def read_state(run, derive=None):
    """What ``run`` serves: {'run', 'rows': {file: set of cand_ids}, 'sources': {(catalog, band, source_id):
    {'identity', 'members' (frozenset of cand_ids), 'review_dirs'}}}. ``derive`` (singles tiers, fork tiers): the
    main catalogs and the multiples views as the publish's views stage would rebuild them (derived_views) - the dry
    form's reading of a work directory."""
    rows = {}
    for name in ROW_FILES:
        p = os.path.join(run, name)
        rows[name] = {r['cand_id'] for r in _rows(p, ('cand_id',))} if os.path.isfile(p) else set()
    sources = {}
    for cat, sub, st in SOURCE_DIRS:
        d = os.path.join(run, sub)
        if not os.path.isdir(d):
            continue
        for fn in sorted(os.listdir(d)):
            if not fn.endswith(SURVIVORS):
                continue
            band = fn[:-len(SURVIVORS)]
            members = {}
            mp = os.path.join(d, f'{band}{MEMBERS}')
            if os.path.isfile(mp):
                for r in _rows(mp, ('source_id', 'cand_id')):
                    members.setdefault(r['source_id'], set()).add(r['cand_id'])
            idx = _panels(run, cat, sub, st, band)
            for r in _rows(os.path.join(d, fn), ('source_id',)):
                sid = r['source_id']
                sources[(cat, band, sid)] = {'identity': r.get('identity_id') or '',
                                             'members': frozenset(members.get(sid, ())),
                                             'review_dirs': idx.get(sid, []) + [r.get('review_dir') or '']}
    if derive:
        got, cats = derived_views(run, *derive)
        sources = {k: v for k, v in sources.items() if k[0] not in cats}
        sources.update(got)
    return {'run': run, 'rows': rows, 'sources': sources}


def compare(served, new):
    """What ``new`` (read_state) no longer serves of ``served``: {'rows': {cand_id: [files]}, 'sources': [lost
    source], 'notes': [text], 'kept', 'renamed', 'added_rows', 'added_sources', 'n_rows', 'n_sources'}. A lost source:
    {'key', 'catalog', 'band', 'source_id', 'identity', 'panel', 'members', 'members_gone' (served catalog rows the
    new master_catalog.csv lacks; a forced set's or a multiples view's source may also hold rows the served catalog
    removed), 'shared' (the other served and the fresh new sources of its identity - a merge or a split; '' when
    none)}."""
    lost_rows = {}
    for name in ROW_FILES:
        for c in served['rows'][name] - new['rows'][name]:
            lost_rows.setdefault(c, []).append(name)
    # (catalog, band, identity) -> the new sources whose source_id was not served (fresh); the served sources (same)
    fresh, same = {}, {}
    for (cat, band, sid), s in new['sources'].items():
        if s['identity'] and (cat, band, sid) not in served['sources']:
            fresh.setdefault((cat, band, s['identity']), []).append(sid)
    for (cat, band, sid), s in served['sources'].items():
        if s['identity']:
            same.setdefault((cat, band, s['identity']), []).append(sid)
    claims = {}                 # a new source -> the served sources that disappeared into it (its only fresh source)
    for (cat, band, sid), s in served['sources'].items():
        one = fresh.get((cat, band, s['identity']), []) if s['identity'] else []
        if (cat, band, sid) not in new['sources'] and len(one) == 1:
            claims.setdefault((cat, band, one[0]), []).append(sid)
    lost, notes, kept, renamed, matched = [], [], 0, 0, set()
    in_new, was = new['rows']['master_catalog.csv'], served['rows']['master_catalog.csv']
    for (cat, band, sid), s in sorted(served['sources'].items()):
        key = source_key(cat, band, sid)
        to = (cat, band, sid) if (cat, band, sid) in new['sources'] else None
        ik = (cat, band, s['identity'])
        cands = fresh.get(ik, []) if s['identity'] else []
        if to is None and len(cands) == 1 and claims[(cat, band, cands[0])] == [sid]:      # one target at most
            to = (cat, band, cands[0])
            renamed += 1
            notes.append(f'{key}: served as {cands[0]} now (identity {s["identity"]})')
        if to is None:
            others = sorted(x for x in same.get(ik, []) if x != sid) if s['identity'] else []
            lost.append({'key': key, 'catalog': cat, 'band': band, 'source_id': sid, 'identity': s['identity'],
                         'panel': _panel(served['run'], s['review_dirs']), 'members': sorted(s['members']),
                         'members_gone': sorted((s['members'] & was) - in_new),
                         'shared': (f'identity shared: served {", ".join(others) or "-"}; new '
                                    f'{", ".join(sorted(cands)) or "-"}' if others or cands else '')})
            continue
        kept += 1
        matched.add(to)
        left = s['members'] - new['sources'][to]['members']
        if left and s['members'] and new['sources'][to]['members']:
            notes.append(f'{key}: kept, without {len(left)} of its {len(s["members"])} members '
                         f'({", ".join(sorted(left))})')
    return {'rows': lost_rows, 'sources': lost, 'notes': notes, 'kept': kept, 'renamed': renamed,
            'added_rows': len(new['rows']['master_catalog.csv'] - served['rows']['master_catalog.csv']),
            'added_sources': len(set(new['sources']) - matched),
            'n_rows': {n: len(served['rows'][n]) for n in ROW_FILES}, 'n_sources': len(served['sources'])}


def approvals(entries):
    """{key: ruling ID} of APPROVED_SERVED_REMOVALS; Refusal for an entry that is not (key, ruling ID)."""
    out = {}
    for e in entries:
        if not (isinstance(e, (tuple, list)) and len(e) == 2 and all(isinstance(x, str) and x.strip() for x in e)):
            raise Refusal(f'catalog_conform.APPROVED_SERVED_REMOVALS: entry {e!r} is not (cand_id or source key, '
                          f'ruling ID)')
        out[e[0].strip()] = e[1].strip()
    return out


def unapproved(result, approved):
    """(rows, sources) of ``result`` that no entry of ``approved`` ({key: ruling}) names."""
    return ({c: f for c, f in result['rows'].items() if c not in approved},
            [s for s in result['sources'] if s['key'] not in approved])


def report(result, approved):
    """The lines that name every served row and source the new version no longer serves (approved ones with their
    ruling), each source with its served panel, then the notes."""
    rows, srcs = unapproved(result, approved)
    out = [f'{len(result["rows"])} served catalog rows and {len(result["sources"])} of {result["n_sources"]} served '
           f'sources not served by the new version; NOT approved: {len(rows)} rows, {len(srcs)} sources']
    by = {}
    for s in result['sources']:
        by.setdefault(s['catalog'], []).append(s)
    for cat, _, _ in SOURCE_DIRS:
        if by.get(cat):
            out.append(f'  catalog {cat}: {len(by[cat])} sources lost')
    for s in result['sources']:
        tag = f'approved ({approved[s["key"]]})' if s['key'] in approved else 'NOT APPROVED'
        out.append(f'  source {s["key"]} (identity {s["identity"] or "-"}) {tag}: served panel {s["panel"]}; '
                   f'members no longer in the catalog: {", ".join(s["members_gone"]) or "none"} '
                   f'(of {len(s["members"])})' + (f'; {s["shared"]}' if s.get('shared') else ''))
    for c in sorted(result['rows']):
        tag = f'approved ({approved[c]})' if c in approved else 'NOT APPROVED'
        out.append(f'  row {c} ({" and ".join(result["rows"][c])}) {tag}')
    out += [f'  note: {n}' for n in result['notes']]
    return out


def served_state(U, served_run):
    """read_state of the run ``U`` serves (``served_run``, versions.served(U).run, None when it serves no version), or
    None when U does not exist at all (a first publish: nothing served). REFUSES when U exists but serves no version (a
    broken pointer, or a plain directory where the pointer was) and when the served version holds no master_catalog.csv
    or no source in any catalog of SOURCE_DIRS: a served run with nothing to compare is a wrong path, not "nothing
    served"."""
    head = 'served_removals_approved: '
    if served_run is None:
        if not os.path.lexists(U):
            return None
        raise Refusal(f'{head}{U} exists but serves no version (versions.served: none - a broken pointer, or a plain '
                      f'directory where the served pointer was) - nothing to compare, not sealed, not switched')
    if not os.path.isfile(os.path.join(served_run, ROW_FILES[0])):
        raise Refusal(f'{head}the served version {served_run} of {U} holds no {ROW_FILES[0]} - a wrong path, not '
                      f'"nothing served": not sealed, not switched')
    st = read_state(served_run)
    if not st['sources']:
        raise Refusal(f'{head}the served version {served_run} of {U} holds no source in any catalog of SOURCE_DIRS '
                      f'({", ".join(sub for _, sub, _ in SOURCE_DIRS)}) - a wrong path, not "nothing served": not '
                      f'sealed, not switched')
    return st


def gate(U, served_run, entries):
    """The seal check (name 'served_removals_approved'): a callable(run) -> (True, detail) when every served row and
    source the version ``run`` no longer serves has an entry of ``entries``; else Refusal naming each, a source with its
    served panel. ``served_run``: the run U serves now (versions.served(U).run; None when it serves none - passed only
    when U does not exist, served_state)."""
    def check(run):
        approved = approvals(entries)
        st = served_state(U, served_run)
        if st is None:
            return True, f'{U} does not exist: a first publish, nothing served can disappear'
        res = compare(st, read_state(run))
        rows, srcs = unapproved(res, approved)
        lines = report(res, approved)
        if rows or srcs:
            raise Refusal(f'served_removals_approved: the version {run} stops serving what {served_run} serves '
                          f'without an approved entry (catalog_conform.APPROVED_SERVED_REMOVALS: cand_id or source '
                          f'key, ruling ID; OPTB_CATALOG_PLAN 2c) - not sealed, not switched:\n' + '\n'.join(lines))
        check.lines = lines
        return True, (f'against {served_run}: {res["n_rows"]["master_catalog.csv"]} catalog rows and '
                      f'{res["n_sources"]} sources served; {len(res["rows"])} rows and {len(res["sources"])} sources '
                      f'no longer served, each approved; {res["kept"]} sources kept ({res["renamed"]} renamed), '
                      f'{len(res["notes"])} notes; added {res["added_rows"]} rows, {res["added_sources"]} sources')
    check.lines = []
    return check
