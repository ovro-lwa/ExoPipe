"""The served-removals gate of the deep run (OPTB_CATALOG_PLAN 2c, R-GREGG-20261211-DEEP-PERHOUR-OPTION-B-APPROVED):
what a new version of the deep run would stop serving, against the version served now, and the seal check of
`serve --tier deep`'s switch (lib/serve/deep.py switch_stage) that REFUSES the switch when anything served disappears
without an entry in catalog_conform.APPROVED_SERVED_REMOVALS. New: production served what its pass wrote.

What is compared (read with csv, no memory map; a file the NEW version does not hold serves nothing):
- the catalog rows: the cand_ids of master_catalog.csv and of selected_all.csv (ROW_FILES), and the detections that only a
  source shows (its members outside master_catalog.csv: the multiples fork's own detections of 5 to 7 sigma, FI5_*, and the
  detections that the served catalog removed after the fork had taken them);
- the served sources of each catalog of SOURCE_DIRS - the main catalogs source_catalogs_{V,I}, the multiples fork's tier
  catalogs source_catalogs_{V,I}_{fsb,fwb} (lib/catalog/deep_chain._fork_one) and the multiples pages' views of them
  views/source_catalogs_{V,I}_multi: each row of <band>_sources_survivors.csv by its source_id and identity_id, with its
  members (<band>_source_members.csv) and its served panel (the review directory of the source's pages: the page index
  the pages wrote, else the survivors row's review_dir);
- the served queues of QUEUES, which drive the deep pages (judgements/queue_p3s3_{V,I}.txt and _multi.txt, serve.PAGES
  deep queue / mchain_queue; queue_strat_{V,I}.txt, the stratified pages p8791 / p8792 by their registered argv): each
  source a queue names, by its (J-name, band) from the page id '<J-name>_<LST>_<date>_<band>'. A _multi.txt queue names
  sources of the multiples view, or, once the served version holds nothing of the fork, of the main catalog
  (retired.queue_catalog): its source is then followed, and approved, as that catalog's.

A served row disappears when the new version's file lacks its cand_id. A served source is followed by its DETECTIONS, not by
its name: a regrouping renames, splits and merges sources without losing one of them (2026-12-22, a simulated switch: of
5,013 served main sources 1,316 under one other name and 324 split, 1,439 of them refused when they were followed by
name). It is kept when each of its served detections (its members) that the new version's master_catalog.csv holds is a
member of a source of the same catalog and band, under any name, and at least one is; a member the new catalog no longer
holds is a removed row, which needs its own approval as a row. So does a member outside the served master_catalog.csv that
no new source of the catalog and band holds (a detection of the multiples fork, FI5_*: the list that a source's approval
rests on need not have shown it; review of #311, 2026-12-22). One exception, for the fork's catalogs alone (FORK_CATALOGS,
never a main catalog): a member that the served version's own removal record (REMOVED_FILE) names was removed from the
served catalog before, with its reason; it needs no approval as a row WHERE THE CHECK OF THE RETIRED MULTIPLES PAGES HAS
JUDGED ITS SOURCE (the result's 'retired'), and the report counts and names each with its source. Where that check did not
run, it is a removed row as any other (assess).
Notes, never a refusal: the source is served under one other name; it is SPLIT, its detections on several new sources; the
new source also holds other served sources' detections (merged); it lost members to row removals. Otherwise it
disappears - every member removed, or (UNSHOWN) a member that the new catalog holds but no source of its catalog and band
does: a detection served today that no page would show - reported with its served panel, the served catalog rows among
its members that the new master_catalog.csv no longer holds, and why. A source of its name with other detections does not
keep it. A served source without a recorded member cannot be followed: it is kept by its own source_id alone.
A source a served queue names disappears from that queue when the new queue of the same name does not name every new source
that holds its detections (its own source_id when it is not kept), reported with the queue, its served page ids and the
source's served panel; the stratified samples (SAMPLE_QUEUES, page ids drawn once, most of them of no served source) keep
an entry that they still name. Additions pass.

What is served must be complete (served_state): the gate passes unchecked only when U does not exist at all (a first
publish); U that exists but serves no version (a broken pointer, a plain directory where the pointer was), a served
version that is not a directory or lacks master_catalog.csv, selected_all.csv, source_catalogs_V or source_catalogs_I,
and one without a source in any catalog of SOURCE_DIRS (a wrong path or an incomplete version, not "nothing served")
REFUSE. The fork's catalogs, the multiples views and the queues may be absent from a served version (none was built): the
report names each one absent, never compared.

An entry of APPROVED_SERVED_REMOVALS is (deep run label, key, ruling ID): the label names the deep run whose switch it
approves ('P3S5' or 'Run_P3S5'); the key is a cand_id (a row) or a source key '<catalog>/<band>:<source_id>'
(SOURCE_DIRS' catalog names); it approves that one row or source, and a source key also its entries in the queues. Only
the entries of the run being switched are checked; another run's entries are ignored there (approvals(entries, label)).
An entry whose key names nothing the served version serves (neither a cand_id of its row files nor of a served source's
members, a served source, or a source a served queue names) REFUSES - a stale or mistyped approval, and so does one for a
detection of REMOVED_FILE that this switch does not count as a lost row (it was removed before); one that names something
served but not lost is reported unused (a note). An entry that is not three non-empty strings (four: PER_ENTRY below), or
whose run label names no deep run under the deep served-run root (neither Run_<label> nor its versions root: a mistyped run
label, review of #278 R3-5), refuses at every run's switch.

catalog_conform.APPROVALS_REASON_CHECKED names EVERY ruling an entry may cite; an entry under another ruling ID (a mistyped
one) refuses at every run's switch. A ruling approves the removals of one rule only: the same rule for all its entries, or
(PER_ENTRY) the cause each entry records for itself as a fourth string, the rule that removed what Gregg was shown
(causes); or its value is None: no cause is checked. A loss approved under a rule passes only when the new version's
judge-again gives that rule for the row, and for a source for each served member it lost (reason_failures).
Two causes are no rule of the judge-again (OFF_PAGE; the deep tier's): they are for what no page shows any more, whether or not
the catalog holds it. SINGLES: the builder's own records name a test for single detections (the sigma-stack test, the 7 sigma
floor of a source without a promotion, the 7-8 sigma size / axis test: SinglesTests) for the detection; of a source key, for
every detection of it that no page shows any more. DETECTIONS, of a source key in a list of
rows he was shown: every detection of it that no page shows any more has an entry of its own and left by the cause that entry
records, or needs none (the former multiples chain's below 7 sigma, Gregg 2026-10-27); and its page row does not disappear with
one of his real-type labels (Labels: also one given under an older name of the row, which such a list must not hide), and is not
the nearest within one beam of a real-type label that belongs to no served row (Labels.beside; also when the row stays). Such a
source needs an entry of its own under the cause that took its detections off. AN ENTRY REMOVES NOTHING: a listed detection that
the new version still shows is a note (unused), its source passes by the others, and a detection of the source that the list
leaves out refuses when it is lost.

NOTHING PASSES BY RULE (review of #336, 2026-12-25). What the one multiples rule regroups off the pages is approved by the pinned
list of the rows and detections Gregg was shown when he answered "Accept" (approvals/deep_singles_accepted_20261225.csv). Any
other loss refuses, one of a new night included, and the report gives what he needs to rule on it (page_lines): each detection
that no page shows any more with the test that took it off, and each page row that disappears or stays with his label.

The seal compares the snapshot after the publish's views stage. The dry form (deep.removals_describe) reads the work
directory, whose main catalogs source_catalogs_{V,I}, multiples views and their queues the views stage has not rebuilt
yet (the pass writes the union, the tiers, the fork's catalogs and the tier and fork raw queues): read_state(derive=True)
derives them with the views stage's own selection code in its read-only mode (derived_views: views.deep_stokes_view /
deep_multi_view, queues.deep_multi_queue with write=False; the Stokes queue p3s3_stokes_queue.py merges the sectioned
tier queues, every id of them), so the dry form counts what the seal will.

THE RETIRED MULTIPLES PAGES (lib/serve/retired.py; the one multiples rule, Gregg 2026-10-27). A publish that is not a parity
serve holds no fork set, multiples view or fork queue, so every source of those catalogs is lost by the comparison; until
then both the retired page and the "multiples chain" sample of the main page show them. assess judges those losses
(retired.split), each source once although two of its catalogs hold it (the other source keys: 'also'; an approval of any of
them approves it). A source whose detections the main page of its Stokes shows in the same band stays,
and each of its detections that the page no longer shows is refused as a row at 7 sigma or more, or without an S/N; one with
every detection below 7 sigma leaves by the ruling; every other one is refused without an approval as any loss. The report
names every renamed source and every lost detection. The seal also refuses a version that still holds a product of the fork
(retired.leftovers).
"""
import collections
import csv
import os
import re
import socket

from exopipe.phase3.core.record import Refusal
from exopipe.phase3.lib.serve import retired

ROW_FILES = ('master_catalog.csv', 'selected_all.csv')
REMOVED_FILE = 'master_catalog_removed.csv'     # the rows a version's own catalog step removed, each with its reason
# (catalog, directory in the run, Stokes of its page index): the main catalogs, the multiples fork's, its pages' views
SOURCE_DIRS = (('V', 'source_catalogs_V', 'V'), ('I', 'source_catalogs_I', 'I'),
               ('V_fsb', 'source_catalogs_V_fsb', 'V'), ('V_fwb', 'source_catalogs_V_fwb', 'V'),
               ('I_fsb', 'source_catalogs_I_fsb', 'I'), ('I_fwb', 'source_catalogs_I_fwb', 'I'),
               ('V_multi', 'views/source_catalogs_V_multi', 'V'), ('I_multi', 'views/source_catalogs_I_multi', 'I'))
FORK_CATALOGS = tuple(cat for cat, _, st in SOURCE_DIRS if cat != st)       # all but the main catalogs V and I
REQUIRED_DIRS = ('source_catalogs_V', 'source_catalogs_I')      # with ROW_FILES: what every served version holds
# the served queues under judgements/ and the catalog whose sources each names: the deep pages' queues (serve.PAGES
# deep: queue, mchain_queue) and the stratified pages' (p8791 I, p8792 V: --queue judgements/queue_strat_<S>.txt with
# --catalog-dir source_catalogs_<S>, the serve registry)
QUEUES = (('queue_p3s3_V.txt', 'V'), ('queue_p3s3_I.txt', 'I'), ('queue_p3s3_V_multi.txt', 'V_multi'),
          ('queue_p3s3_I_multi.txt', 'I_multi'), ('queue_strat_V.txt', 'V'), ('queue_strat_I.txt', 'I'))
SAMPLE_QUEUES = ('queue_strat_V.txt', 'queue_strat_I.txt')      # a fixed sample of page ids, not the page of a catalog
QUEUE_DIR = 'judgements'
UNION_DIR = 'source_catalogs'           # the pages' index of every page set: <band>_pages_index_<set>.csv
NAME = re.compile(r'J(\d\d)(\d\d)([+-])(\d\d)(\d\d)$')      # a source's name: its position cut to 1 min of time and 1 arcmin
SURVIVORS, MEMBERS, INDEX = '_sources_survivors.csv', '_source_members.csv', '_pages_index_{K}.csv'


# what a tier's served run serves, for read_state / compare / report / served_state - each field as ROW_FILES, SOURCE_DIRS,
# QUEUES, REQUIRED_DIRS: DEEP the deep run's (the default of every function here), lib/serve/tenmin_removals.LAYOUT the
# 10-minute cumulative's
Layout = collections.namedtuple('Layout', 'row_files source_dirs queues required_dirs')
DEEP = Layout(ROW_FILES, SOURCE_DIRS, QUEUES, REQUIRED_DIRS)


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


def key_parts(key):
    """(catalog, band, source_id) of a source key (source_key)."""
    cat, _, rest = key.partition('/')
    band, _, sid = rest.partition(':')
    return cat, band, sid


def _keys(x):
    """Every source key of the lost source or queue entry ``x``: its own, and its other catalogs' (retired.split)."""
    return [x['key']] + x.get('also', [])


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


def _queue(path):
    """(J-name, band) -> the page ids '<J-name>_<LST>_<date>_<band>' the queue ``path`` names (its lines starting 'J',
    as the pages read it: common.queue_ids); Refusal for an id of another form."""
    out = {}
    with open(path) as f:
        for line in f:
            if not line.startswith('J'):
                continue
            pid = line.rstrip('\n')
            parts = pid.rsplit('_', 3)
            if len(parts) != 4:
                raise Refusal(f'served removals: {path} names {pid!r}, not <J-name>_<LST>_<date>_<band>')
            out.setdefault((parts[0], parts[3]), []).append(pid)
    return out


def _put(out, cat, files):
    """Add to ``out`` (read_state's sources) the sources of the catalog ``cat`` a view's files hold ({name: rows}, as
    views.deep_stokes_view / deep_multi_view return them with write=False)."""
    for name, rows in sorted(files.items()):
        if not name.endswith(SURVIVORS):
            continue
        band = name[:-len(SURVIVORS)]
        mem = {}
        for r in files.get(f'{band}{MEMBERS}', ()):
            if 'cand_id' not in r or 'source_id' not in r:
                raise Refusal(f'served removals: the {cat} view\'s {band}{MEMBERS} has no column source_id or cand_id')
            mem.setdefault(r['source_id'], set()).add(r['cand_id'])
        for r in rows:
            out[(cat, band, r['source_id'])] = {'identity': r.get('identity_id') or '', 'review_dirs': [],
                                                'members': frozenset(mem.get(r['source_id'], ()))}


def derived_views(run):
    """What the publish's views stage would serve from ``run`` (read-only), computed by its own selection code in the
    read-only mode (write=False): the main catalog <ST> (views.deep_stokes_view), the multiples view <ST>_multi
    (queues.deep_multi_queue, views.deep_multi_view) and their queues - queue_p3s3_<ST>.txt, every id of the sectioned
    tier queues judgements/queue_p3s3_<ST>_<t>.txt (serve.DEEP_SINGLES_TIERS; section_tier_queue keeps each id and
    p3s3_stokes_queue.py merges them), and queue_p3s3_<ST>_multi.txt. Where the multiples pages are retired
    (retired.applies) queue_p3s3_<ST>_multi.txt is the main page's multiples chain (retired.chain_queue) and no multiples
    view is derived; else a Stokes without a fork raw queue: its multiples
    view and queue are not derived (the publish refuses that page, G3; the run keeps them as they are). Returns (sources
    as read_state's, the catalogs derived, {queue name: read_state's queue}). The views code failing on the run (a
    malformed queue id, a missing column: the publish's views stage would fail there too) refuses, named."""
    try:
        return _derived_views(run)
    except (ValueError, KeyError, TypeError) as e:
        raise Refusal(f'served removals: the views stage\'s code fails on {run} ({type(e).__name__}: {e}) - the '
                      f'publish\'s views stage would fail there too') from None


def _derived_views(run):
    from exopipe.phase3.config import CFG
    from exopipe.phase3.lib.serve import common, queues, views
    out, cats, qs = {}, set(), {}
    for ST in ('V', 'I'):
        files = views.deep_stokes_view(run, ST, write=False)['files']
        _put(out, ST, files)
        cats.add(ST)
        ids = []
        for t in CFG.serve.DEEP_SINGLES_TIERS:
            qp = queues.tier_queue_path(run, f'{ST}_{t}')
            if os.path.isfile(qp):
                ids += common.queue_ids(qp)
        qs[f'queue_p3s3_{ST}.txt'] = ids
        if retired.applies():
            qs[f'queue_p3s3_{ST}_multi.txt'] = retired.chain_queue(run, ST, files, ids, write=False)[1]
            continue
        try:
            _q, keep, secs = queues.deep_multi_queue(run, ST, write=False)
        except Refusal:                 # G3: no fork raw queue of this Stokes
            continue
        _put(out, f'{ST}_multi', views.deep_multi_view(run, ST, keep, write=False)['files'])
        cats.add(f'{ST}_multi')
        qs[f'queue_p3s3_{ST}_multi.txt'] = [i for _, ids_ in secs for i in ids_]
    named = {}
    for name, ids in qs.items():
        named[name] = {}
        for pid in ids:
            if not pid.startswith('J'):         # the pages read the lines starting 'J' (common.queue_ids)
                continue
            parts = pid.rsplit('_', 3)
            if len(parts) != 4:
                raise Refusal(f'served removals: the derived {name} names {pid!r}, not <J-name>_<LST>_<date>_<band>')
            named[name].setdefault((parts[0], parts[3]), []).append(pid)
    return out, cats, named


def read_state(run, derive=False, layout=None):
    """What ``run`` serves: {'run', 'rows': {file: set of cand_ids}, 'sources': {(catalog, band, source_id):
    {'identity', 'members' (frozenset of cand_ids), 'review_dirs', 'snr' {cand_id: S/N or None}; the last not of a derived
    one}}, 'queues': {queue name: {(J-name, band): [page ids]}}, 'removed': the cand_ids of REMOVED_FILE (empty when
    the run holds none), 'absent': [the catalog directories of SOURCE_DIRS and the queues of QUEUES the run does not hold]}.
    ``derive``: the main catalogs, the multiples views and their queues as the publish's views stage would rebuild them
    (derived_views) - the dry form's reading of a work directory. ``layout``: what the run serves (Layout; default
    DEEP)."""
    lay = layout or DEEP

    def ids(name):
        p = os.path.join(run, name)
        return {r['cand_id'] for r in _rows(p, ('cand_id',))} if os.path.isfile(p) else set()
    rows, removed = {name: ids(name) for name in lay.row_files}, ids(REMOVED_FILE)
    sources, absent = {}, []
    for cat, sub, st in lay.source_dirs:
        d = os.path.join(run, sub)
        if not os.path.isdir(d):
            absent.append(sub)
            continue
        for fn in sorted(os.listdir(d)):
            if not fn.endswith(SURVIVORS):
                continue
            band = fn[:-len(SURVIVORS)]
            members, snr = {}, {}
            mp = os.path.join(d, f'{band}{MEMBERS}')
            if os.path.isfile(mp):
                for r in _rows(mp, ('source_id', 'cand_id')):
                    members.setdefault(r['source_id'], set()).add(r['cand_id'])
                    snr.setdefault(r['source_id'], {})[r['cand_id']] = retired.snr_of(r)
            idx = _panels(run, cat, sub, st, band)
            for r in _rows(os.path.join(d, fn), ('source_id',)):
                sid = r['source_id']
                sources[(cat, band, sid)] = {'identity': r.get('identity_id') or '',
                                             'members': frozenset(members.get(sid, ())),
                                             'review_dirs': idx.get(sid, []) + [r.get('review_dir') or ''],
                                             'snr': snr.get(sid, {})}
    queues = {}
    for name, _cat in lay.queues:
        p = os.path.join(run, QUEUE_DIR, name)
        if os.path.isfile(p):
            queues[name] = _queue(p)
        else:
            absent.append(os.path.join(QUEUE_DIR, name))
    if derive:
        got, cats, qs = derived_views(run)
        if retired.applies():           # the views stage removes the fork's products from the snapshot
            sources, queues = retired.drop(sources, queues)
        sources = {k: v for k, v in sources.items() if k[0] not in cats}
        sources.update(got)
        queues.update(qs)
    return {'run': run, 'rows': rows, 'sources': sources, 'queues': queues, 'removed': removed, 'absent': absent}


def _source_only(rows, row_files=ROW_FILES):
    """How many of the lost ``rows`` (compare) only a source shows: in none of the run's ``row_files`` (Layout)."""
    return sum(not set(f) & set(row_files) for f in rows.values())


def compare(served, new, layout=None):
    """What ``new`` (read_state) no longer serves of ``served``: {'rows': {cand_id: [the files that lost it; for
    a detection that only a source shows, the catalog directories]}, 'n_source_only' (how many of them only a source shows),
    'removed_before' ({cand_id: [source key]}: the members of a deep run's source of FORK_CATALOGS that no new source of
    the catalog and band holds and that the served version's own removal record names, with the served sources that show
    them; not in 'rows', see assess),
    'sources': [lost source], 'queues': [lost queue entry], 'notes': [text], 'kept', 'renamed', 'split', 'merged',
    'added_rows', 'added_sources', 'n_rows', 'n_sources', 'n_queued', 'absent' (the served side's)}. 'kept' counts every
    kept source, 'renamed' those under one other name, 'split' those under several, 'merged' the new sources that hold
    detections of several served ones. A lost source: {'key', 'catalog', 'band', 'source_id', 'identity', 'panel',
    'members', 'members_gone' (served catalog rows the new master_catalog.csv lacks; a source of FORK_CATALOGS may also
    hold rows the served catalog removed),
    'removed_before' (the members that no new source holds and REMOVED_FILE of the served version names), 'unshown'
    (its members that the new catalog holds and no source of its catalog and band does), 'why' (text: those, and what its
    name holds now; '' when the new catalog holds no member and no source has its name)}. A lost queue entry: {'key' (the
    source key of the queue's catalog), 'queue', 'pages' (the served page ids), 'panel', 'unnamed' (the source_ids the new
    queue would have to name)}. ``layout``: what the runs serve (Layout; default DEEP)."""
    lay = layout or DEEP
    lost_rows = {}
    for name in lay.row_files:
        for c in served['rows'][name] - new['rows'][name]:
            lost_rows.setdefault(c, []).append(name)
    holders = {}                # (catalog, band, cand_id) -> the new sources whose member it is
    for (cat, band, sid), s in new['sources'].items():
        for m in s['members']:
            holders.setdefault((cat, band, m), set()).add(sid)
    lost, notes, kept, renamed, split, moved, into = [], [], 0, 0, 0, {}, {}
    earlier = {}                # the members removed from the served catalog before -> the served sources that show them
    in_new, was = new['rows']['master_catalog.csv'], served['rows']['master_catalog.csv']
    subdir = {cat: sub for cat, sub, _ in lay.source_dirs}
    for (cat, band, sid), s in sorted(served['sources'].items()):
        key = source_key(cat, band, sid)
        at = {m: holders.get((cat, band, m), set()) for m in s['members']}
        names = sorted(set().union(*at.values()))
        unshown = sorted(m for m in at if not at[m] and m in in_new)
        off = {m for m in at if not at[m] and m not in in_new and m not in was}     # only its source showed it
        before = sorted(off & served.get('removed', set())) if lay is DEEP and cat in FORK_CATALOGS else []
        for m in before:
            earlier.setdefault(m, []).append(key)
        for m in off - set(before):
            if subdir[cat] not in lost_rows.setdefault(m, []):
                lost_rows[m].append(subdir[cat])
        same = new['sources'].get((cat, band, sid))
        if not s['members'] and same:                   # nothing to follow it by: its own name alone
            names = [sid]
        if not names or unshown:
            why = []
            if unshown:
                snr = s.get('snr', {})
                why.append(f'still in the catalog, in no {cat} source of {band}: '
                           + ', '.join(f'{m} ({retired._sigma(snr.get(m))})' for m in unshown)
                           + (f' (its others: {", ".join(names)})' if names else ''))
            if same and sid not in names:
                why.append(f'the new source of its name holds {", ".join(sorted(same["members"])) or "no detection"}')
            lost.append({'key': key, 'catalog': cat, 'band': band, 'source_id': sid, 'identity': s['identity'],
                         'panel': _panel(served['run'], s['review_dirs']), 'members': sorted(s['members']),
                         'members_gone': sorted((s['members'] & was) - in_new), 'removed_before': before,
                         'unshown': unshown, 'why': '; '.join(why)})
            continue
        kept += 1
        moved[(cat, band, sid)] = names
        for n in names:
            into.setdefault((cat, band, n), []).append(sid)
        if len(names) > 1:
            split += 1
            notes.append(f'{key}: split, its detections are served under {len(names)} names now: ' + '; '.join(
                f'{n} ({", ".join(sorted(m for m in at if n in at[m]))})' for n in names))
        elif names != [sid]:
            renamed += 1
            notes.append(f'{key}: served as {names[0]} now')
        left = sorted(m for m in at if not at[m])
        if left:
            notes.append(f'{key}: kept, without {len(left)} of its {len(at)} members ({", ".join(left)}: no longer in the '
                         f'catalog)' + (f', {len(before)} of them removed from the served catalog before' if before else ''))
    merged = {k: v for k, v in into.items() if len(v) > 1}
    notes += [f'{source_key(*k)}: holds detections of {len(v)} served sources: {", ".join(v)}' for k, v in sorted(merged.items())]
    lost_q, n_queued = [], 0
    for name, cat in lay.queues:
        cat = _queue_catalog(lay, name, cat, served['sources'])
        nq = new['queues'].get(name, {})                # a queue the new version does not hold names nothing
        for (j, band), pids in sorted(served['queues'].get(name, {}).items()):
            n_queued += 1
            unnamed = [n for n in moved.get((cat, band, j), [j]) if (n, band) not in nq]
            if not unnamed or (name in SAMPLE_QUEUES and (j, band) in nq):
                continue
            s = served['sources'].get((cat, band, j))
            lost_q.append({'key': source_key(cat, band, j), 'queue': name, 'pages': pids, 'unnamed': unnamed,
                           'panel': _panel(served['run'], s['review_dirs']) if s else
                           f'(not a served {cat} source: no panel of {", ".join(pids)} named)'})
    return {'rows': lost_rows, 'n_source_only': _source_only(lost_rows, lay.row_files),
            'removed_before': earlier, 'sources': lost, 'queues': lost_q, 'notes': notes, 'kept': kept, 'renamed': renamed,
            'split': split, 'merged': len(merged),
            'added_rows': len(new['rows']['master_catalog.csv'] - served['rows']['master_catalog.csv']),
            'added_sources': len(set(new['sources']) - set(into)),
            'n_rows': {n: len(served['rows'][n]) for n in lay.row_files}, 'n_sources': len(served['sources']),
            'n_queued': n_queued, 'absent': list(served.get('absent', ()))}


def run_label(label):
    """A deep run label as serve's plan holds it: 'Run_P3S5' and 'P3S5' are the same run."""
    label = (label or '').strip()
    return label[4:] if label.startswith('Run_') else label


def deep_root():
    """The deep served-run root (paths[serve.RUN_ROOT_KEY['deep']]: the runs serve --tier deep serves); Refusal when the
    configuration names none."""
    from exopipe.phase3.config import CFG
    key = (CFG.serve.RUN_ROOT_KEY or {}).get('deep')
    root = getattr(CFG.paths, key, None) if key else None
    if not root:
        raise Refusal('catalog_conform.APPROVED_SERVED_REMOVALS: no deep served-run root '
                      '(serve.RUN_ROOT_KEY[\'deep\']) to check the approvals\' run labels against')
    return root


def unknown_runs(entries):
    """The run labels of ``entries`` that name no deep run under deep_root(): neither its run directory Run_<label> (a
    directory, a link to one, or a versions pointer) nor its versions root (versions.root_of) exists. Refusal when
    there is a label to check and deep_root() is not a directory on this node (review of #278 round 4, N2: every label
    would be "unknown" - the run is on the wrong node, not the labels mistyped)."""
    from exopipe.phase3.lib.serve import versions
    root = deep_root()
    labels = {run_label(e[0]) for e in entries}
    if labels and not os.path.isdir(root):
        raise Refusal(f'catalog_conform.APPROVED_SERVED_REMOVALS: the deep served-run root {root} is not present on '
                      f'{socket.gethostname()} - the approvals\' run labels cannot be checked here: run on the node '
                      f'that holds it')
    out = set()
    for lab in labels:
        run = os.path.join(root, f'Run_{lab}')
        if not (os.path.isdir(run) or os.path.isdir(versions.root_of(run))):
            out.add(lab)
    return sorted(out)


def _is_entry(e):
    """True when ``e`` is (deep run label, key, ruling ID) or that with the entry's own cause: 3 or 4 non-empty strings."""
    return isinstance(e, (tuple, list)) and len(e) in (3, 4) and all(isinstance(x, str) and x.strip() for x in e)


def approvals(entries, label):
    """{key: ruling ID} of the APPROVED_SERVED_REMOVALS entries of the deep run ``label`` (another run's entries are
    ignored); Refusal for any entry that is not (deep run label, cand_id or source key, ruling ID[, cause]), for a (run, key)
    that repeats (in the config list, between it and an approvals file, or across files: one key, one ruling), for an entry
    whose run label names no deep run under the deep served-run root (unknown_runs: a mistyped label would approve nothing
    and be checked by no switch; every switch refuses until it is corrected), or no label."""
    if not run_label(label):
        raise Refusal('catalog_conform.APPROVED_SERVED_REMOVALS: no deep run label to select the approvals by')
    out, seen = {}, {}
    for i, e in enumerate(entries):
        if not _is_entry(e):
            raise Refusal(f'catalog_conform.APPROVED_SERVED_REMOVALS: entry {e!r} is not (deep run label, cand_id or '
                          f'source key, ruling ID) with at most its cause added')
        k = (run_label(e[0]), e[1].strip())
        if k in seen:                 # in the config list, across the list and the files, or across files (entries)
            raise Refusal(f'catalog_conform.APPROVED_SERVED_REMOVALS: {k[1]} of run {k[0]} is approved twice (entry {i}: '
                          f'{tuple(e)!r}; first: entry {seen[k][0]} {seen[k][1]!r}) - one key, one approval: REFUSING')
        seen[k] = (i, tuple(e))
        if k[0] == run_label(label):
            out[k[1]] = e[2].strip()
    unknown = unknown_runs(entries)
    if unknown:
        raise Refusal(f'catalog_conform.APPROVED_SERVED_REMOVALS: run label(s) {", ".join(unknown)} name no deep run '
                      f'under {deep_root()} (neither Run_<label> nor its versions root) - a mistyped run label; every '
                      f'switch refuses until it is corrected')
    return out


def approvals_elsewhere(entries, label):
    """{key: [(run label, ruling ID)]} of the entries of ``entries`` for OTHER deep runs than ``label`` (each a deep run
    of the root: approvals refuses an unknown label). Named beside a loss of this run that one of them would approve (an
    approval keyed to the wrong run; review of #278 round 4, N1). Malformed entries are approvals' to refuse."""
    out = {}
    for e in entries:
        if _is_entry(e) and run_label(e[0]) != run_label(label):
            out.setdefault(e[1].strip(), []).append((run_label(e[0]), e[2].strip()))
    return out


SINGLES, DETECTIONS = OFF_PAGE = ('singles', 'detections')     # causes of what no page shows any more (module text)
SINGLE_TESTS = ('sigma-stack singleton', '7-8 sigma size/axis (source)', 'source below 7 sigma, unpromoted')   # the builder's
PER_ENTRY = 'per entry'         # APPROVALS_REASON_CHECKED(_TENMIN): the ruling's entries each record their own cause
TENMIN = 'SLSTB'                # tenmin_removals.LABEL: the run whose approvals the 10-minute switch's gate checks


def causes(entries, label, checked, allowed=None):
    """{key: the one rule whose removal it approves} of the entries of the run ``label`` under a ruling that ``checked``
    (catalog_conform.APPROVALS_REASON_CHECKED) gives a rule, or PER_ENTRY: the cause the entry itself records. Refusal, for
    any run of the label's TIER, for an entry whose ruling ``checked`` does not name (a mistyped ID, whose cause nothing
    would check; a ruling without a cause check is named with None), for an entry under a PER_ENTRY ruling that records no
    cause, for a cause that no removal of the tier has (a mistyped cause), and for a cause recorded under any other ruling
    (nothing would check it). The causes an entry may have depend on the ruling AND the tier: one ruling can approve removals
    of both, each by its own tier's rules (R-GREGG-20261222-ELEVEN-ANSWERS-...: answers 1-4 the 10-minute switch, answer 8
    the deep), so the other tier's entries are not judged here but by their own gate. The deep tier: ``checked`` as above,
    ``allowed`` the judge-again's rules (conform_check.JUDGE_AGAIN_ORDER) and OFF_PAGE, the default (DETECTIONS for a source key
    alone); the 10-minute tier (run TENMIN):
    APPROVALS_REASON_CHECKED_TENMIN and tenmin_removals.CAUSES."""
    if allowed is None:
        from exopipe.phase3.lib.catalog.conform_check import JUDGE_AGAIN_ORDER
        allowed = JUDGE_AGAIN_ORDER + OFF_PAGE
    out, tenmin = {}, run_label(label) == TENMIN
    name = f'catalog_conform.APPROVALS_REASON_CHECKED{"_TENMIN" if tenmin else ""}'
    for e in entries:
        if (run_label(e[0]) == TENMIN) != tenmin:
            continue
        if e[2].strip() not in checked:
            raise Refusal(f'catalog_conform.APPROVED_SERVED_REMOVALS: entry {tuple(e)!r}: {name} does not name its ruling - a '
                          f'mistyped ruling ID, or a ruling to be added there with the cause it covers; every switch refuses')
        rule, own = checked[e[2].strip()], e[3].strip() if len(e) == 4 else None
        if (rule == PER_ENTRY) != (own is not None):
            raise Refusal(f'catalog_conform.APPROVED_SERVED_REMOVALS: entry {tuple(e)!r} '
                          + ('records no cause, and its ruling approves each entry for its own recorded cause only'
                             if own is None else 'records a cause that its ruling does not check')
                          + f' ({name} {rule!r}) - every switch refuses')
        rule = own or rule
        if rule is not None and rule not in allowed:
            raise Refusal(f'catalog_conform.APPROVED_SERVED_REMOVALS: entry {tuple(e)!r}: the cause {rule!r} is not one of '
                          f'{allowed} - every switch refuses')
        if rule == DETECTIONS and '/' not in e[1]:
            raise Refusal(f'catalog_conform.APPROVED_SERVED_REMOVALS: entry {tuple(e)!r}: the cause {rule!r} is of a source key '
                          f'alone, a detection has its own - every switch refuses')
        if rule is not None and run_label(e[0]) == run_label(label):
            out[e[1].strip()] = rule
    return out


APPROVALS_FILE_COLS = ['run', 'key', 'ruling']
APPROVALS_CAUSE_COLS = APPROVALS_FILE_COLS + ['cause']      # a file whose entries each record their own cause (PER_ENTRY)
APPROVALS_ITEM_COLS = APPROVALS_FILE_COLS + ['item', 'cause']      # and the item of the ruling's list (a record, not read)
REASON_REPORT = 'conform_judged_again.csv'     # conform_check.JUDGE_AGAIN_REPORT: the judge-again's removals, in the run


def _config_dir():
    return os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), 'config')


def file_entries(files, base=None):
    """The entries of the approvals files ``files`` ((path relative to ``base``, default exopipe/phase3/config, sha256), ...):
    each a CSV of APPROVALS_FILE_COLS, one (run, key, ruling) per row, or of APPROVALS_CAUSE_COLS or APPROVALS_ITEM_COLS, one
    (run, key, ruling, cause) per row (causes). Refusal when a file is absent, its sha256 is not the pinned one (an edit
    without its pin), its columns differ, a row is not one non-empty string per column, or a (run, key) repeats - in a file
    or across files."""
    import hashlib
    out, seen = [], {}
    for ent in files or ():
        if not (isinstance(ent, (tuple, list)) and len(ent) == 2 and all(isinstance(x, str) and x for x in ent)):
            raise Refusal(f'catalog_conform.APPROVED_SERVED_REMOVALS_FILES: entry {ent!r} is not (path, sha256)')
        rel, want = ent
        path = os.path.join(base or _config_dir(), rel)
        try:
            with open(path, 'rb') as f:
                raw = f.read()
        except OSError as e:
            raise Refusal(f'catalog_conform.APPROVED_SERVED_REMOVALS_FILES: {path} unreadable ({e}) - every switch refuses')
        got = hashlib.sha256(raw).hexdigest()
        if got != want:
            raise Refusal(f'catalog_conform.APPROVED_SERVED_REMOVALS_FILES: {path} has sha256 {got}, pinned {want} - the '
                          f'file changed without its pin; every switch refuses')
        rd = csv.reader(raw.decode('utf-8').splitlines())
        head = next(rd, None)
        if head not in (APPROVALS_FILE_COLS, APPROVALS_CAUSE_COLS, APPROVALS_ITEM_COLS):
            raise Refusal(f'catalog_conform.APPROVED_SERVED_REMOVALS_FILES: {path} columns {head}, not {APPROVALS_FILE_COLS}, '
                          f'{APPROVALS_CAUSE_COLS} or {APPROVALS_ITEM_COLS}')
        for i, r in enumerate(rd, 2):
            if len(r) != len(head) or not all(x.strip() for x in r):
                raise Refusal(f'catalog_conform.APPROVED_SERVED_REMOVALS_FILES: {path} row {i} {r!r} is not (deep run '
                              f'label, cand_id or source key, ruling ID{"".join(", " + c for c in head[3:])})')
            k = (run_label(r[0]), r[1].strip())
            if k in seen:
                raise Refusal(f'catalog_conform.APPROVED_SERVED_REMOVALS_FILES: {path} row {i}: {k[1]} of run {k[0]} '
                              f'again (first: {seen[k]})')
            seen[k] = f'{rel} row {i}'
            out.append(tuple(r[:3] + r[3:][-1:]))         # the cause is the last column, the item is not an entry's
    return out


def entries(cc=None):
    """Every approval entry: catalog_conform.APPROVED_SERVED_REMOVALS and the rows of catalog_conform.
    APPROVED_SERVED_REMOVALS_FILES and of serve.SUBLST_REMOVALS_FILES (file_entries; the latter: the 10-minute entries made
    after the staged LST builds, whose control judges the catalog step's configuration). ``cc``: the catalog_conform section
    (default: the config's; given, the serve section's files are not read). Refusal when a (run, key) repeats anywhere among them (approvals' check, run here too so that every reader refuses)."""
    more = ()
    if cc is None:
        from exopipe.phase3.config import CFG
        cc, more = CFG.catalog_conform, tuple(getattr(CFG.serve, 'SUBLST_REMOVALS_FILES', ()))
    out = tuple(cc.APPROVED_SERVED_REMOVALS) + tuple(file_entries(tuple(getattr(cc, 'APPROVED_SERVED_REMOVALS_FILES', ()))
                                                                  + more))
    seen = {}
    for i, e in enumerate(out):
        if _is_entry(e):
            k = (run_label(e[0]), e[1].strip())
            if k in seen:
                raise Refusal(f'catalog_conform.APPROVED_SERVED_REMOVALS(_FILES): {k[1]} of run {k[0]} is approved twice '
                              f'({tuple(e)!r}; first {seen[k]!r}) - one key, one approval: REFUSING')
            seen[k] = tuple(e)
    return out


def reason_checked(cc=None):
    """catalog_conform.APPROVALS_REASON_CHECKED: {ruling ID: the one rule its entries approve removals by, PER_ENTRY, or None
    (no cause checked)}."""
    if cc is None:
        from exopipe.phase3.config import CFG
        cc = CFG.catalog_conform
    return dict(getattr(cc, 'APPROVALS_REASON_CHECKED', {}) or {})


def removal_reasons(run):
    """{cand_id: the rule that removed it} of the judge-again report of the version ``run`` (REASON_REPORT): of a row
    judged by several rules, the first in production's order (conform_check.JUDGE_AGAIN_ORDER - the rule that removes it).
    Refusal when the report is absent or lacks its columns, or names a rule outside the order."""
    from exopipe.phase3.lib.catalog import conform_check as CC
    path = os.path.join(run, REASON_REPORT)
    if not os.path.isfile(path):
        raise Refusal(f'served_removals_approved: {path} absent - an approval under a reason-checked ruling '
                      f'(catalog_conform.APPROVALS_REASON_CHECKED) is checked against the judge-again\'s removals of '
                      f'the version; without them it approves nothing')
    out = {}
    for r in _rows(path, ('rule', 'cand_id')):
        if r['rule'] not in CC.JUDGE_AGAIN_ORDER:
            raise Refusal(f'served_removals_approved: {path}: rule {r["rule"]!r} is not one of {CC.JUDGE_AGAIN_ORDER}')
        c = r['cand_id']
        if c and (c not in out or CC.JUDGE_AGAIN_ORDER.index(r['rule']) < CC.JUDGE_AGAIN_ORDER.index(out[c])):
            out[c] = r['rule']
    return out


def label_rows(labels, cat_dirs):
    """{id: [page row, the nearest first]} for judgements ``labels`` {id: record} whose id is no page row of the catalog directories
    any more: every page row that such a label may belong to. One with a stored position (src_ra, src_dec): grouping_stage.rows_at, as
    the label carries place it; when none of the rows there passes its test, the nearest row within catalog_grouping.U_CAP combined
    errors. One without: its id is the position it had, cut to 1 min of right ascension and 1 arcmin, and a row belongs whose band row
    lies within U_CAP combined errors of that field (the label's error taken as the row's, as in rows_at)."""
    from exopipe.phase3.core import astrometry as A
    from exopipe.phase3.lib.catalog import grouping as G
    from exopipe.phase3.lib.catalog import grouping_stage as GS
    cap, out = G.Params().u_cap, {}
    stored = {n: j for n, j in labels.items() if not {j.get('src_ra'), j.get('src_dec')} & {None, ''}}
    for n, (rows, near) in (GS.rows_at(stored, cat_dirs) if stored else {}).items():
        rows = rows or ([near] if near and float(near['offset_sigma']) <= cap else [])
        out[n] = [r['position_row'] for r in sorted(rows, key=lambda r: float(r['sep_arcmin']))]
    band_rows = [r for d in cat_dirs for r in GS._survivor_rows(d).values()] if len(stored) < len(labels) else ()
    for n in set(labels) - set(stored):
        best = {}
        for r in band_rows:
            reach = cap * 2 ** 0.5 * float(r['pos_err_arcsec']) / 60.0
            sep = _label_sep(n, labels[n], r, reach)
            if sep is not None and sep <= best.get(GS._page_id(r), reach):
                best[GS._page_id(r)] = sep
        out[n] = sorted(best, key=best.get)
    return out


def _label_sep(name, label, r, reach):
    """arcmin between the band row ``r`` and a judgement's stored position, or without one the field of its name (label_rows); None
    beyond ``reach`` (arcmin) in declination, and for a name that is no position."""
    from exopipe.phase3.core import astrometry as A
    ra, dec = float(r['ra']), float(r['dec'])
    if not {label.get('src_ra'), label.get('src_dec')} & {None, ''}:
        ra0, low, high, wide = float(label['src_ra']), float(label['src_dec']), float(label['src_dec']), 0.0
    else:
        m = NAME.match(name)
        if not m:
            return None
        ra0, dec0, wide = 15.0 * (int(m[1]) + int(m[2]) / 60.0), int(m[4]) + int(m[5]) / 60.0, 0.25
        low, high = (dec0, dec0 + 1 / 60.0) if m[3] == '+' else (-dec0 - 1 / 60.0, -dec0)
    if not low - reach / 60.0 <= dec <= high + reach / 60.0:
        return None
    east = min(max((ra - ra0 + 180.0) % 360.0 - 180.0, 0.0), wide)
    return A.sep_arcmin(ra, dec, ra0 + east, min(max(dec, low), high))


def nearest_row(name, label, cat_dirs):
    """The page row nearest to a judgement that label_rows puts on no row, among the rows within one nominal beam of the row's band
    (_label_sep); None without one."""
    from exopipe.phase3.lib.catalog import grouping_stage as GS
    best = None
    for r in (r for d in cat_dirs for r in GS._survivor_rows(d).values()):
        beam = 2 * GS.half_beam_arcsec(r['band']) / 60.0
        sep = _label_sep(name, label, r, beam)
        if sep is not None and sep <= beam and (best is None or sep < best[0]):
            best = sep, GS._page_id(r)
    return best and best[1]


class Labels:
    """Gregg's labels of the served page rows of one Stokes (the journals of the main and of the multiples page). A journal keeps a
    label under the name its row had when he gave it; a later catalog can name that row otherwise (its mean position moved), and the
    label is then on no row of its name. Such a label counts for every row it may belong to (label_rows), so that a row he labeled
    never passes as unlabeled. ``of`` {page row: [(verdict, the name it was given under)]}; ``nowhere`` [(name, verdict, page)]: the
    labels that belong to no served row; ``beside`` {page row: [(verdict, name)]}: of these the real-type ones, by the nearest row
    within one beam (nearest_row)."""

    def __init__(self, run, S, names):
        from exopipe.phase3.lib.catalog import grouping_stage as GS
        dirs = [os.path.join(run, sub) for cat, sub, _ in SOURCE_DIRS if retired.CATALOGS.get(cat, cat) == S]
        self.of, self.nowhere, self.beside = {}, [], {}
        for page in (S, f'{S}_multi'):
            J = GS._latest_state(os.path.join(run, f'judgements_{page}', 'judgements.jsonl'))
            moved = {n: j for n, j in J.items() if n not in names}
            where = label_rows(moved, dirs) if moved else {}
            for n, j in J.items():
                verdict = j.get('judge_confidence', '')
                for row in where.get(n, [n]):
                    self.of.setdefault(row, []).append((verdict, n))
                if not where.get(n, [n]):
                    self.nowhere.append((n, verdict, page))
                    row = nearest_row(n, j, dirs) if verdict in GS.REAL_VERDICTS else None
                    if row is not None:
                        self.beside.setdefault(row, []).append((verdict, n))

    def real(self, row):
        """The words of a row's real-type labels, each with the name it was given under when that is not the row's."""
        from exopipe.phase3.lib.catalog import grouping_stage as GS
        return sorted({v if n == row else f'{v} (as {n})' for v, n in self.of.get(row, ()) if v in GS.REAL_VERDICTS})


class PageRows:
    """The rows of the served deep pages, a row one identity of a Stokes over its bands: which the pages of ``new`` (read_state)
    still show, and Gregg's labels of them."""

    def __init__(self, served, new):
        self.run, self.now, self._labels, self.at = served['run'], retired.Shown(new), {}, {}
        for (cat, band, sid), s in served['sources'].items():
            self.at.setdefault((retired.CATALOGS.get(cat, cat), s['identity'] or sid), []).append((band, sid, s['members']))

    def stays(self, S, row):
        return any(self.now.names(S, b, sid, ms) for b, sid, ms in self.at[(S, row)])

    def labels(self, S):
        if S not in self._labels:
            self._labels[S] = Labels(self.run, S, {row for s, row in self.at if s == S})
        return self._labels[S]

    def label(self, S, row):
        """The real-type labels of a served page row (Labels.real)."""
        return self.labels(S).real(row)


def _snr(served, x):
    """{cand_id: S/N} of the lost source ``x`` in the served catalogs that hold it."""
    out = {}
    for k in _keys(x):
        out.update(served['sources'].get(key_parts(k), {}).get('snr', {}))
    return out


def _below_floor(x, snr):
    """True for a detection of the former multiples chain's source ``x`` that leaves by the ruling of 2026-10-27 (below 7 sigma)."""
    from exopipe.phase3.config import CFG
    return x['catalog'] in FORK_CATALOGS and not retired._at_floor(snr, CFG.serve.DEEP_RETIRED_SNR_FLOOR)


def reason_failures(result, approved, new, run, rules, served):
    """[line] for every loss of ``result`` approved by an entry of ``rules`` ({key: rule}, causes()) that the rule did not
    make, read from the version ``run``'s judge-again (removal_reasons): a row whose removal's rule is another or none;
    a source with no served member lost, a served member the new version's master_catalog.csv (``new``, read_state) still
    holds, or a lost member removed by another rule; a queue entry whose source the result does not list as lost. Of the causes
    OFF_PAGE (module text; ``served``: read_state of the served version): a detection for which the version's builder records
    name no test for single detections; a source with such a detection that no page shows any more (SINGLES), or with one that
    has no entry of its own, or left by another cause than its entry's, or with one of his real-type labels in the way (DETECTIONS;
    module text). Empty
    when no loss is approved by such an entry (the report is then not read)."""
    def under(k):
        return k in approved and k in rules
    losses = [('row', c, None) for c in result['rows'] if under(c)] + \
             [('source', k, s) for s in result['sources'] for k in _keys(s) if under(k)] + \
             [('queue', k, q) for q in result['queues'] for k in _keys(q) if under(k)]
    if not losses:
        return []
    why = removal_reasons(run)
    kept = new['rows'].get('master_catalog.csv', set())
    lost_src = {k for s in result['sources'] for k in _keys(s)}
    out, tests, pages = [], SinglesTests(run), PageRows(served, new)

    def made(m):
        """What took the served detection ``m`` off the pages: SINGLES, a rule of the judge-again, or why neither is known."""
        if m in kept:
            test, text, shown = tests.named(m[0], m)
            return SINGLES if shown and test in SINGLE_TESTS else f'still in the catalog, {text}'
        return why.get(m) or 'not in the judge-again report'

    def off_page(x, rule):
        """Why the lost source ``x`` does not pass under ``rule``, one of OFF_PAGE."""
        S, row, snr = retired.CATALOGS.get(x['catalog'], x['catalog']), x['identity'] or x['source_id'], _snr(served, x)
        gone, bad = [m for m in x['members'] if (S, x['band'], m) not in pages.now.by], []
        for m in gone:
            if rule == DETECTIONS and m not in approved:
                if not _below_floor(x, snr.get(m)):
                    bad.append(f'{m} has no entry of its own ({made(m)})')
                continue
            want = rules.get(m) if rule == DETECTIONS else rule         # None: its ruling checks no cause
            if want is not None and made(m) != want:
                bad.append(f'{m} left not by {want!r}: {made(m)}')
        if rule == DETECTIONS and not pages.stays(S, row) and pages.label(S, row):
            bad.append(f'its page row {row} is labeled {", ".join(pages.label(S, row))} and would disappear')
        near = pages.labels(S).beside.get(row, ()) if rule == DETECTIONS else ()
        if near:
            bad.append(f'its page row {row} is the nearest within one beam of the label {", ".join(f"{v} of {n}" for v, n in sorted(near))}, '
                       'which belongs to no served row')
        return bad if gone else ['no detection of it left the page']
    for kind, k, x in losses:
        rule = rules[k]
        if kind != 'queue' and rule in OFF_PAGE:
            bad = off_page(x, rule) if kind == 'source' else [] if made(k) == rule else [made(k)]
            out += [f'  approval {k} ({approved[k]}) REASON NOT {rule!r}: {"; ".join(bad)}'] if bad else []
        elif kind == 'row':
            if why.get(k) != rule:
                out.append(f'  approval {k} ({approved[k]}) REASON NOT {rule!r}: the row\'s removal is '
                           f'{why.get(k) or "not in the judge-again report"}')
        elif kind == 'source':
            bad = [f'{m} {why.get(m) or "not in the judge-again report"}' for m in x['members_gone'] if why.get(m) != rule]
            still = sorted(set(x['members']) & kept)
            if not x['members_gone'] or bad or still:
                out.append(f'  approval {k} ({approved[k]}) REASON NOT {rule!r}: '
                           + '; '.join(w for w in ((f'no served member lost' if not x['members_gone'] else ''),
                                                    (f'members removed by another rule: {", ".join(bad)}' if bad else ''),
                                                    (f'members still in the catalog: {", ".join(still)}' if still else ''))
                                       if w))
        elif k not in lost_src:
            out.append(f'  approval {k} ({approved[k]}) REASON NOT {rule!r}: queue {x["queue"]} lost the source, which '
                       f'the new version still serves')
    return out


def approval_use(approved, served, result, layout=None, rules=None):
    """(stale, unused) keys of ``approved`` ({key: ruling}) against the served state and the comparison ``result``:
    stale - the key names nothing ``served`` serves (neither a cand_id of its row files or of a served source's members, nor a
    served source key, nor the source key of a source a served queue names), or a detection of its removal record that
    ``result`` does not count as a lost row and that no source of a deep run's multiples fork (retired.CATALOGS) shows: a stale or
    mistyped approval, refused; unused - it names something served that is no loss of its own (a note says why:
    unused_text). ``rules`` (causes()): a detection that left with a lost source under DETECTIONS is used, by that source."""
    lay = layout or DEEP
    fork = retired.CATALOGS if lay is DEEP else ()       # the 10-minute multi pages have the same names (_queue_catalog)
    keys = set().union(*(s['members'] - (set() if k[0] in fork else served.get('removed', set()))
                         for k, s in served['sources'].items()))
    keys = keys.union(result['rows'], *served['rows'].values()) | {source_key(*k) for k in served['sources']}
    keys |= {source_key(_queue_catalog(lay, name, cat, served['sources']), band, j) for name, cat in lay.queues
             for (j, band) in served['queues'].get(name, {})}
    lost = set(result['rows']) | {k for x in result['sources'] + result['queues'] for k in _keys(x)}
    lost |= {m for x in result['sources'] if any((rules or {}).get(k) == DETECTIONS for k in _keys(x)) for m in _off(x)}
    return sorted(k for k in approved if k not in keys), sorted(k for k in approved if k in keys and k not in lost)


def _queue_catalog(lay, name, cat, sources):
    """The catalog whose sources the served queue ``name`` names: ``cat`` (the layout's), and of a deep run's multiples chain
    retired.queue_catalog. The retirement is of the deep pages (serve.DEEP_RETIRED_PAGES): the 10-minute multi pages, whose
    catalogs have the same names, stay as they are."""
    return retired.queue_catalog(name, cat, sources) if lay is DEEP else cat


def _off(x):
    """The detections of the lost source ``x`` that no page shows any more: every one of a source that a retired page showed and
    the main page does not ('also': retired.split, 'other'), else those in no new source."""
    return x['members'] if 'also' in x else x['unshown'] + x['members_gone']


def unused_text(key, result):
    """What became of the source or detection an unused approval (approval_use) of ``key`` names."""
    got = result.get('retired')
    if got and (any(key in x['keys'] for x in got['below']) or any(key == x['cand_id'] for x in got['lost'])):
        return 'leaves with the former multiples chain by the ruling'
    for s in result['sources']:
        if key in _off(s):
            return f'leaves the page with its lost source {s["key"]}, which the approval of that source decides'
    return 'the new version still serves'


def assess(served, new, approved, layout=None, rules=None):
    """compare(served, new) with the approvals' use: the result's 'stale' and 'unused' keys (approval_use). Where the
    multiples pages are retired, ``served`` holds their catalogs and ``new`` none of them, their losses are judged first
    (retired.split). Unless that check judged the fork's sources (the result's 'retired'), the detections of 'removed_before'
    are lost rows as any other, each needing its approval, and a note says why. ``layout``: what the runs serve (Layout;
    default DEEP); the retirement and that exception are a deep run's alone. ``rules``: approval_use's."""
    lay = layout or DEEP
    res = compare(served, new, lay)
    was, now = (any(k[0] in retired.CATALOGS for k in st['sources']) for st in (served, new))
    if lay is DEEP and retired.applies() and was and not now:
        retired.split(res, served, new)
    if res.get('retired') is None and res['removed_before']:
        subdir = {cat: sub for cat, sub, _ in lay.source_dirs}
        res['notes'].insert(0, f'{len(res["removed_before"])} of the lost rows were removed from the served catalog before '
                               f'({REMOVED_FILE} of the served version names them): counted as rows, because no check of '
                               f'the retired multiples pages judged their sources')
        for m, keys in res['removed_before'].items():
            res['rows'][m] = res['rows'].get(m, []) + [subdir[k.split('/')[0]] for k in keys]
        res['removed_before'], res['n_source_only'] = {}, _source_only(res['rows'], lay.row_files)
    res['stale'], res['unused'] = approval_use(approved, served, res, lay, rules)
    return res


class SinglesTests:
    """Why the builder left a detection of the version ``run`` off its main pages: grouping_stage.builder_outcomes of the
    version's own builder records, read once per Stokes, with the test's values."""

    def __init__(self, run):
        self.run, self.got, self.files = run, {}, {}

    def _test(self, S, cand):
        """(the builder's outcome of the cand_id of the version, the record of its test {column: value}); the outcome is a text
        that names no test when the records cannot be read or name none."""
        from exopipe.phase3.lib.catalog import grouping_stage as GS
        dirs, selected = ([os.path.join(self.run, name.format(S, t)) for t in ('sb', 'wb')]
                          for name in ('source_catalogs_{}_{}', 'selected_{}_{}.csv'))
        if S not in self.got:
            try:
                self.got[S] = GS.builder_outcomes(dirs, selected)
            except (OSError, KeyError, ValueError) as e:
                self.got[S] = f'{type(e).__name__}: {e}'
        if isinstance(self.got[S], str):
            return f'no record of a test for singles ({self.got[S]})', {}
        what, key, _promotion = self.got[S].get(cand, ('unaccounted', None, ''))
        band = key[1] if key else cand.split('_')[3]
        if what == SINGLE_TESTS[0]:
            return what, self._record(dirs, f'{band}_sigma_stack_singleton_removed.csv', cand_id=cand)
        if what in SINGLE_TESTS:         # one row per LST run of the source: that of the detection's own LST
            name = 'sources_removed_gate78' if what == SINGLE_TESTS[1] else 'sources_master'
            return what, self._record(dirs, f'{band}_{name}.csv', key[2], source_id=key[0], band=band)
        return f'no record of a test for singles (builder outcome: {what})', {}

    def why(self, S, cand):
        """'<test> (<its values>)' for the cand_id of the version, or that no record names a test."""
        what, r = self._test(S, cand)
        if what == SINGLE_TESTS[0]:
            return f'{what} (S/N {r.get("snr")}, limit {r.get("thr")} = 7 x the local noise ratio {r.get("sstack")})'
        if what == SINGLE_TESTS[1]:
            return f'{what}: {r.get("gate_7_8")} (best S/N {r.get("best_snr")})'
        return f'{what} (best S/N {r.get("best_snr")})' if what in SINGLE_TESTS else what

    def named(self, S, cand):
        """(the builder's test or the text that none is named, why's text, True when the test's record holds values on the side
        of the test that removes: |S/N| not above the limit 7 x the local noise ratio (the record rounds both); a size or axis
        text at 7 <= |best S/N| < 8; |best S/N| < 7)."""
        what, r = self._test(S, cand)
        try:
            if what == SINGLE_TESTS[0]:
                ok = abs(float(r['snr'])) <= float(r['thr']) and abs(float(r['thr']) - 7 * float(r['sstack'])) < 0.05
            elif what == SINGLE_TESTS[1]:
                ok = bool(r['gate_7_8']) and 7 <= abs(float(r['best_snr'])) < 8
            else:
                ok = what == SINGLE_TESTS[2] and abs(float(r['best_snr'])) < 7
        except (KeyError, TypeError, ValueError):
            ok = False
        return what, self.why(S, cand), ok

    def _record(self, dirs, name, lst=None, **want):
        """The first row of the files ``name`` of ``dirs`` with the values ``want``, and of the LST ``lst`` (lst_cells), or {}."""
        cols = tuple(want)
        for p in (os.path.join(d, name) for d in dirs):
            if (p, cols) not in self.files:
                at = self.files[(p, cols)] = collections.defaultdict(list)
                for r in _rows(p, cols) if os.path.isfile(p) else ():
                    at[tuple(r[c] for c in cols)].append(r)
            for r in self.files[(p, cols)].get(tuple(want.values()), ()):
                if lst is None or 'lst_cells' not in r or lst in {x[:3] for x in r['lst_cells'].split('+')}:
                    return r
        return {}


def page_lines(result, approved, served, new, run):
    """The report's lines on the page rows (one identity of a Stokes over its bands) and on what a ruling needs: how many page rows
    disappear and how many stay with fewer detections; each of them with a real-type label of Gregg's, and the real-type labels that
    belong to no served row; then every lost source without an entry of ``approved``, each detection of it that no page shows any
    more with the test for single detections that took it off (SinglesTests), or that it left the catalog."""
    if not result['sources']:
        return []
    in_new, tests, pages, lost, open_ = new['rows'].get('master_catalog.csv', set()), SinglesTests(run), PageRows(served, new), {}, []
    for s in result['sources']:
        S = retired.CATALOGS.get(s['catalog'], s['catalog'])
        gone = [m for m in sorted(s['members']) if (S, s['band'], m) not in pages.now.by]
        lost.setdefault((S, s['identity'] or s['source_id']), set()).update(gone)
        if not any(k in approved for k in _keys(s)):
            open_.append(f'  not approved: {s["key"]} (page row {s["identity"] or s["source_id"]}): '
                         + '; '.join(f'{m} {tests.why(S, m) if m in in_new else "left the catalog"}' for m in gone))
    n = collections.Counter((S, pages.stays(S, row)) for S, row in lost)
    out = ['page rows of these sources: ' + ', '.join(f'Stokes {S}: {n[(S, False)]} disappear, {n[(S, True)]} stay with fewer detections'
                                                     for S in ('I', 'V'))]
    for (S, row), gone in sorted(lost.items()):
        if pages.label(S, row):
            out.append(f'  page row {row} (Stokes {S}), labeled {", ".join(pages.label(S, row))}, '
                       + (f'stays and loses {", ".join(sorted(gone)) or "none of its detections"}' if pages.stays(S, row) else 'disappears'))
    from exopipe.phase3.lib.catalog import grouping_stage as GS
    beside = {(S, name): row for S in ('I', 'V') for row, near in pages.labels(S).beside.items() for _v, name in near}
    out += [f'  label {v} of {name} (Stokes {page[0]}): on no served page row'
            + (f'; the nearest within one beam is {beside[(S, name)]}' if (S, name) in beside else '') for S in ('I', 'V')
            for name, v, page in sorted(pages.labels(S).nowhere) if v in GS.REAL_VERDICTS]
    return out + open_


def unapproved(result, approved):
    """(rows, sources, queue entries) of ``result`` that no entry of ``approved`` ({key: ruling}) names."""
    return ({c: f for c, f in result['rows'].items() if c not in approved},
            [s for s in result['sources'] if not any(k in approved for k in _keys(s))],
            [q for q in result['queues'] if not any(k in approved for k in _keys(q))])


def refuses(result, approved):
    """True when ``result`` (assess) holds a row, source or queue entry without an approval, or a stale approval."""
    return any(unapproved(result, approved)) or bool(result.get('stale'))


def earlier_text(removed_before):
    """The count of the members that the served version's own removal record names (compare's 'removed_before'), of their
    served sources - one of a fork catalog and of its page's view is one source: per Stokes, band and name - and what judged
    those sources."""
    n = len({(k[0], k.split('/', 1)[1]) for keys in removed_before.values() for k in keys})
    return (f'{len(removed_before)} detections of {n} served sources were removed from the served catalog before '
            f'({REMOVED_FILE} of the served version names them): no approval as rows, each named with its source below; the '
            f'check of the retired multiples pages judged their sources')


def report(result, approved, elsewhere=None, layout=None):
    """The lines that name every served row, source and queue entry the new version no longer serves (approved ones
    with their ruling; an unapproved one that an approval of another deep run names, from ``elsewhere``
    (approvals_elsewhere), with that run), each source and queue entry with its served panel; the stale and the unused
    approvals; the served side's absent catalogs and queues; then the notes. ``layout``: Layout (default DEEP)."""
    lay = layout or DEEP

    def tag(*keys):
        k = next((k for k in keys if k in approved), None)
        if k:
            return f'approved ({approved[k]})'
        return 'NOT APPROVED' + ''.join(f' - an approval keyed to Run_{r} ({ruling}) matches this loss'
                                        for r, ruling in sorted({x for k in keys for x in (elsewhere or {}).get(k, ())}))
    rows, srcs, qs = unapproved(result, approved)
    stale, got = result.get('stale', []), result.get('retired')
    only = result['n_source_only']
    out = [f'{len(result["rows"])} served catalog rows'
           + (f' ({only} of them detections that only a source shows, outside master_catalog.csv)' if only and not got else '')
           + f' and {len(result["sources"])} of {result["n_sources"]} served sources, '
           f'{len(result["queues"])} of {result["n_queued"]} served queue entries not served by the new version; '
           f'NOT approved: {len(rows)} rows, {len(srcs)} sources, {len(qs)} queue entries'
           + (f'; {only} of the rows are detections of the former multiples chain, lost from no catalog file' if only and got else '')
           + (f'; {len(stale)} STALE OR MISTYPED approvals' if stale else '')]
    if result['removed_before']:
        out.append('  ' + earlier_text(result['removed_before']))
    by = {}
    for s in result['sources']:
        by.setdefault(s['catalog'], []).append(s)
    for cat, _, _ in lay.source_dirs:
        if by.get(cat):
            out.append(f'  catalog {cat}: {len(by[cat])} sources lost')
    byq = {}
    for q in result['queues']:
        byq.setdefault(q['queue'], []).append(q)
    for name, _ in lay.queues:
        if byq.get(name):
            out.append(f'  queue {name}: {len(byq[name])} sources no longer named')
    out += retired.report(got)
    for s in result['sources']:
        out.append(f'  source {s["key"]} (identity {s["identity"] or "-"}) {tag(*_keys(s))}: served panel {s["panel"]}; '
                   + (f'members no longer in the catalog: {", ".join(s["members_gone"])} (of {len(s["members"])})'
                      if s['members_gone'] else f'members: {len(s["members"])}')
                   + (f'; removed from the served catalog before: {", ".join(s["removed_before"])}'
                      if s['removed_before'] else '')
                   + (f'; {s["why"]}' if s['why'] else ''))
    for q in result['queues']:
        out.append(f'  queue {q["queue"]}: source {q["key"]} (served pages {", ".join(q["pages"])}) '
                   f'{tag(*_keys(q))}: served panel {q["panel"]}'
                   + ('' if q['unnamed'] == [q['key'].split(':', 1)[1]] else
                      f'; the new queue does not name {", ".join(q["unnamed"])}, which holds its detections'))
    for c in sorted(result['rows']):
        out.append(f'  row {c} ({" and ".join(result["rows"][c])}) {tag(c)}')
    for k in stale:
        out.append(f'  approval {k} ({approved[k]}) STALE OR MISTYPED: neither a served cand_id of '
                   f'{" / ".join(lay.row_files)} or of a served source nor a served source key - it names nothing the '
                   f'served version serves, or a detection {REMOVED_FILE} of it names, removed before')
    if result.get('absent'):
        out.append(f'  served side: {", ".join(result["absent"])} absent from the served version - nothing of them '
                   f'served, not compared')
    out += [f'  note: approval {k} ({approved[k]}) names something served that {unused_text(k, result)}: unused'
            for k in result.get('unused', [])]
    out += [f'  note: {n}' for n in result['notes']]
    return out


def served_state(U, served_run, layout=None):
    """read_state of the run ``U`` serves (``served_run``, versions.served(U).run, None when it serves no version), or
    None when U does not exist at all (a first publish: nothing served). REFUSES when U exists but serves no version (a
    broken pointer, or a plain directory where the pointer was), when the served version is not a directory or lacks a
    file of ROW_FILES or a directory of REQUIRED_DIRS, and when it holds no source in any catalog of SOURCE_DIRS: a
    served run with nothing to compare is a wrong path or an incomplete version, not "nothing served". (The fork's
    catalogs, the multiples views and the queues may be absent: read_state's 'absent', named in the report.) ``layout``: what U serves
    (Layout; default DEEP)."""
    lay = layout or DEEP
    head = 'served_removals_approved: '
    if served_run is None:
        if not os.path.lexists(U):
            return None
        raise Refusal(f'{head}{U} exists but serves no version (versions.served: none - a broken pointer, or a plain '
                      f'directory where the served pointer was) - nothing to compare, not sealed, not switched')
    if not os.path.isdir(served_run):
        raise Refusal(f'{head}the served version {served_run} of {U} is not a directory - a wrong path, not "nothing '
                      f'served": not sealed, not switched')
    miss = ([n for n in lay.row_files if not os.path.isfile(os.path.join(served_run, n))]
            + [d for d in lay.required_dirs if not os.path.isdir(os.path.join(served_run, d))])
    if miss:
        raise Refusal(f'{head}the served version {served_run} of {U} holds no {", ".join(miss)} - a served version is '
                      f'compared whole: a wrong path or an incomplete version, not "nothing served": not sealed, not '
                      f'switched')
    st = read_state(served_run, layout=lay)
    if not st['sources']:
        raise Refusal(f'{head}the served version {served_run} of {U} holds no source in any catalog of SOURCE_DIRS '
                      f'({", ".join(sub for _, sub, _ in lay.source_dirs)}) - a wrong path, not "nothing served": not '
                      f'sealed, not switched')
    return st


def gate(U, served_run, entries, label, checked=None):
    """The seal check (name 'served_removals_approved'): a callable(run) -> (True, detail) when every served row,
    source and queue entry the version ``run`` no longer serves has an entry of ``entries`` for the deep run ``label``
    and every such entry names something served; else Refusal naming each, a source and a queue entry with its served
    panel, and each stale entry. An entry under a ruling of ``checked`` ({ruling ID: rule or PER_ENTRY}; default
    catalog_conform.APPROVALS_REASON_CHECKED) approves a loss only when its rule (causes) made it (reason_failures); else
    the Refusal names it. ``served_run``: the run U serves now (versions.served(U).run; None when it serves none - passed
    only when U does not exist, served_state)."""
    def check(run):
        approved = approvals(entries, label)
        rules = causes(entries, label, reason_checked() if checked is None else checked)
        st = served_state(U, served_run)
        if st is None:
            return True, (f'{U} does not exist: a first publish, nothing served can disappear (the approvals name '
                          f'nothing served: not checked)')
        if retired.applies():
            ok, what = retired.leftovers(run)
            if not ok:
                raise Refusal(f'served_removals_approved: the version {run}: {what} - the multiples pages are retired '
                              f'(catalog_grouping.MULTIPLES_RULE): not sealed, not switched')
        new = read_state(run)
        res = assess(st, new, approved, rules=rules)
        lines = page_lines(res, approved, st, new, run) + report(res, approved, approvals_elsewhere(entries, label))
        bad = reason_failures(res, approved, new, run, rules, st)
        if bad:
            raise Refusal(f'served_removals_approved: the version {run} loses what {served_run} serves under an '
                          f'approval whose ruling holds for one rule\'s removals only (catalog_conform.'
                          f'APPROVALS_REASON_CHECKED), and that rule did not make the loss - not sealed, not switched:\n'
                          + '\n'.join(bad + lines))
        if refuses(res, approved):
            raise Refusal(f'served_removals_approved: the version {run} stops serving what {served_run} serves '
                          f'without an approved entry, or an approval names nothing served - a stale or mistyped '
                          f'approval (catalog_conform.APPROVED_SERVED_REMOVALS of run {run_label(label)}: deep run '
                          f'label, cand_id or source key, ruling ID; '
                          f'OPTB_CATALOG_PLAN 2c) - not sealed, not switched:\n' + '\n'.join(lines))
        check.lines = lines
        return True, (f'against {served_run}: {res["n_rows"]["master_catalog.csv"]} catalog rows, '
                      f'{res["n_sources"]} sources and {res["n_queued"]} queue entries served; '
                      f'{len(res["rows"])} rows, {len(res["sources"])} sources and {len(res["queues"])} queue entries '
                      f'no longer served, each approved; {res["kept"]} sources kept ({res["renamed"]} renamed, '
                      f'{res["split"]} split; {res["merged"]} new sources hold several served ones), '
                      f'{len(res["notes"])} notes, {len(res["unused"])} unused approvals; added '
                      f'{res["added_rows"]} rows, {res["added_sources"]} sources'
                      + (f'; {earlier_text(res["removed_before"])}' if res['removed_before'] else ''))
    check.lines = []
    return check
